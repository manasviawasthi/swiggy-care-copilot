"""Single tool-using care agent with Perceive-Reason-Act-Observe loop (Part E, Tasks E2-E3)."""

import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

# Matches both valid (ORD000266) and malformed (ORD00026, ORD1234567) order IDs.
_ANY_ORDER_ID_RE = re.compile(r"\bORD\d+\b", re.IGNORECASE)
_VALID_ORDER_ID_RE = re.compile(r"^ORD\d{6}$")

_LATENESS_OR_COMP_RE = re.compile(
    r"\b(late|delay|delayed|compensation|compensate|waiting|wait|eta|promised|slow|stuck|status)\b",
    re.IGNORECASE,
)
_RECALL_RE = re.compile(
    r"\b(what did i ask|asked earlier|earlier about|previous question|previously asked|before about)\b",
    re.IGNORECASE,
)
_FACTS_RE = re.compile(
    r"\b(remind me|what is my name|my name|which order|what order|where am i from|my city|complained about)\b",
    re.IGNORECASE,
)
_GREETING_INTRO_RE = re.compile(
    r"^\s*(?:hi|hello|hey)\b.*\b(?:i am|my name is)\b",
    re.IGNORECASE,
)


def _format_memory_prompt_history(session, history_view, recalled):
    """Build history lines containing key facts, buffer view, and recalled turns."""
    lines = []
    name = session.get_fact("name", "unknown")
    city = session.get_fact("city", "unknown")
    last_oid = session.get_fact("last_order_id", "none")
    lines.append(f"Key facts: name={name}, city={city}, last_order_id={last_oid}")

    if recalled:
        rec_items = "; ".join(
            f"turn {r['turn']} (score={r['score']:.4f}): {r['text']}" for r in recalled
        )
        lines.append(f"Recalled turns: {rec_items}")
    else:
        lines.append("Recalled turns: none")

    if history_view:
        for turn in history_view:
            lines.append(f"{turn['role']}: {turn['text']}")
    else:
        lines.append("Buffer view: (empty)")

    return "\n".join(lines)


def _format_delay_chunk(order_details, comp_result, risk_result=None):
    """Build the first [P01] context chunk containing delay, INR amount, and order ID."""
    oid = order_details["order_id"]
    promised = order_details["promised_eta_min"]
    actual = order_details["actual_delivery_min"]
    delay = comp_result["delay_min"]
    comp = comp_result["compensation_inr"]

    if delay >= 30 and comp > 0:
        msg = (
            f"Order {oid} was {delay} minutes late (promised {promised} min, actual {actual} min); "
            f"compensation under P01 is INR {comp}."
        )
    elif delay > 0:
        msg = (
            f"Order {oid} was {delay} minutes late (promised {promised} min, actual {actual} min), "
            f"below the 30-minute threshold; compensation under P01 is INR 0."
        )
    else:
        msg = (
            f"Order {oid} arrived on time ({delay} minutes vs promised {promised} min); "
            f"compensation under P01 is INR 0."
        )

    if risk_result and "risk_probability" in risk_result:
        prob = risk_result["risk_probability"]
        flag = "high" if risk_result["is_high_risk"] else "low"
        msg += f" Refund risk is {prob:.2f} ({flag})."

    return {"id": "P01", "text": msg}


def _make_trace_entry(thought, action, action_input, observation):
    """Return a single Thought-Action-Observation trace dictionary."""
    return {
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation,
    }


def run_agent(message, session=None):
    """Run Perceive -> Reason -> Act -> Observe and return {'answer': str, 'trace': list}.

    Args:
        message: Raw customer message string.
        session: Optional Memory instance (created if omitted).
    """
    if session is None:
        session = Memory()

    trace = []

    # ------------------------------------------------------------ Rule 1: Empty input
    if not isinstance(message, str) or not message.strip():
        thought = "The message is empty or whitespace-only. Refuse politely with no tool calls."
        ans = "I didn't receive a message. Please share your question or order ID so I can help."
        trace.append(_make_trace_entry(thought, "none", {}, ans))
        return {"answer": ans, "trace": trace}

    raw_text = message.strip()

    # Recall BEFORE storing the current turn so it cannot retrieve itself.
    recalled = session.recall(raw_text, k=2)
    history_view, _, _ = session.history_stats()
    history_text = _format_memory_prompt_history(session, history_view, recalled)

    # ------------------------------------------------------------ Perceive
    oid_match = _ANY_ORDER_ID_RE.search(raw_text)
    found_oid = oid_match.group(0).upper() if oid_match else None
    category, confidence = classify_ticket(raw_text)
    perception = {
        "raw_text": raw_text,
        "order_id": found_oid,
        "category": category,
        "confidence": round(confidence, 4),
    }

    # ------------------------------------------------------------ Rule 2: Malformed order ID
    if found_oid is not None and not _VALID_ORDER_ID_RE.fullmatch(found_oid):
        thought = (
            f"Perceived malformed order ID '{found_oid}' (category={category}). "
            "Reject politely with zero tool calls."
        )
        ans = (
            f"Sorry, '{found_oid}' does not look like a valid order ID. "
            "Please check it and send 'ORD' followed by exactly 6 digits (for example ORD000266)."
        )
        trace.append(_make_trace_entry(thought, "none", perception, ans))
        session.add_user_turn(raw_text)
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace}

    # ------------------------------------------------------------ Rule 3: Memory questions
    is_recall_q = bool(_RECALL_RE.search(raw_text))
    is_facts_q = bool(_FACTS_RE.search(raw_text))
    if found_oid is None and (is_recall_q or is_facts_q):
        if is_recall_q and recalled:
            top = recalled[0]
            thought = (
                f"Customer is asking about a previous question (category={category}). "
                f"Answer from vector memory recall of turn {top['turn']} (score={top['score']:.4f})."
            )
            mem_chunk = {
                "id": "MEMORY",
                "text": (
                    f"Earlier in turn {top['turn']} (similarity {top['score']:.4f}), "
                    f"you asked: \"{top['text']}\""
                ),
            }
            obs = {"source": "vector_memory", "recalled": recalled}
        elif is_facts_q:
            name = session.get_fact("name", "not provided")
            city = session.get_fact("city", "not provided")
            last_oid = session.get_fact("last_order_id", "not provided")
            thought = (
                f"Customer is asking for remembered details (category={category}). "
                "Answer from key facts with no tool calls."
            )
            mem_chunk = {
                "id": "MEMORY",
                "text": (
                    f"Your name is {name}, your city is {city}, "
                    f"and the order you complained about is {last_oid}."
                ),
            }
            obs = {
                "source": "key_facts",
                "name": name,
                "city": city,
                "last_order_id": last_oid,
            }
        else:
            thought = "Customer asked about an earlier message, but vector memory is empty."
            mem_chunk = {
                "id": "MEMORY",
                "text": "I do not have any earlier messages from this session yet.",
            }
            obs = {"source": "vector_memory", "recalled": []}

        prompt = build_prompt(raw_text, chunks=[mem_chunk], history=history_text)
        ans = mock_llm(prompt)
        trace.append(_make_trace_entry(thought, "none", {"memory_query": raw_text}, obs))
        session.add_user_turn(raw_text)
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace}

    # ------------------------------------------------------------ Rule 4: Greeting / intro
    is_lateness_or_comp = bool(_LATENESS_OR_COMP_RE.search(raw_text))
    if found_oid is None and not is_lateness_or_comp and _GREETING_INTRO_RE.search(raw_text):
        session.update_key_facts(raw_text)
        name = session.get_fact("name")
        city = session.get_fact("city")
        greeting = f"Hi {name}!" if name else "Hi!"
        if city:
            greeting += f" Nice to meet you from {city}."
        greeting += " How can I help with your Swiggy order or care policy today?"
        thought = (
            f"Message is a greeting/introduction with no order ID or policy question "
            f"(category={category}). Greet politely and remember customer facts."
        )
        chunk = {"id": "MEMORY", "text": greeting}
        prompt = build_prompt(raw_text, chunks=[chunk], history=history_text)
        ans = mock_llm(prompt)
        trace.append(_make_trace_entry(thought, "none", perception, ans))
        session.add_user_turn(raw_text)
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace}

    # ------------------------------------------------------------ Rule 5: Order / delay / compensation
    remembered_oid = session.get_fact("last_order_id")
    target_oid = found_oid or (remembered_oid if is_lateness_or_comp else None)

    if target_oid is not None:
        source_note = "explicit order ID" if found_oid else f"remembered last_order_id {target_oid}"
        thought_1 = (
            f"Using {source_note} (perceived category={category}). "
            f"Call get_order_details first regardless of ticket class."
        )
        details = get_order_details(target_oid)
        trace.append(
            _make_trace_entry(thought_1, "get_order_details", {"order_id": target_oid}, details)
        )

        # If order is unknown, STOP after this single tool call and reply politely.
        if "error" in details:
            ans = (
                f"Sorry, I could not find order {target_oid}. "
                "Please double-check the order ID and try again."
            )
            session.add_user_turn(raw_text)
            session.add_ai_turn(ans)
            return {"answer": ans, "trace": trace}

        thought_2 = f"Order {target_oid} found. Check delay compensation under policy P01."
        comp = check_delay_compensation(target_oid)
        trace.append(
            _make_trace_entry(
                thought_2, "check_delay_compensation", {"order_id": target_oid}, comp
            )
        )

        thought_3 = f"Estimate refund risk for order {target_oid} using model_v2."
        risk = predict_refund_risk(target_oid)
        trace.append(
            _make_trace_entry(thought_3, "predict_refund_risk", {"order_id": target_oid}, risk)
        )

        # Tool-grounded chunk tagged P01 goes first so mock_llm cites delay, INR, and [P01].
        # MIN_SCORE is never applied to tool-grounded answers.
        first_chunk = _format_delay_chunk(details, comp, risk)
        prompt = build_prompt(raw_text, chunks=[first_chunk], history=history_text)
        ans = mock_llm(prompt)

        session.add_user_turn(raw_text)
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace}

    # ------------------------------------------------------------ Rule 6: Policy question
    thought = (
        f"No order ID applies (category={category}). "
        "Search the care policy handbook with search_policy."
    )
    policy_out = search_policy(raw_text)
    trace.append(
        _make_trace_entry(thought, "search_policy", {"query": raw_text}, policy_out)
    )

    results = policy_out.get("results", [])
    top_score = float(results[0]["score"]) if results else 0.0
    insufficient = (not results) or (top_score < MIN_SCORE)

    prompt = build_prompt(
        raw_text,
        chunks=[] if insufficient else results,
        history=history_text,
        insufficient=insufficient,
    )
    ans = mock_llm(prompt)

    session.add_user_turn(raw_text)
    session.add_ai_turn(ans)
    return {"answer": ans, "trace": trace}
