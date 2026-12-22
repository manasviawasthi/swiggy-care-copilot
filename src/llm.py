"""Prompt builder, deterministic offline mock LLM, and grounded answer pipeline (Part D)."""

import os
import re

from src.rag import IN_SCOPE_QUESTIONS, OUT_OF_SCOPE_QUESTIONS, load_store, retrieve

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
MIN_SCORE = 0.22
INSUFFICIENT_MARKER = "INSUFFICIENT_CONTEXT"
REFUSAL_TEXT = "No policy found for this question."
MAX_ANSWER_WORDS = 79  # strictly under 80 words

_SECTION_NAMES = ("Goal", "Context", "Constraint", "Format", "Example")
_TAG_LINE_RE = re.compile(r"^\[([A-Za-z0-9_-]+)\]\s*(.+)$")
_MD_HEADER_RE = re.compile(r"^##\s*[A-Za-z0-9_-]+\s*-\s*[^:.\n]+?\s+(?=[A-Z0-9])")


def _load_system_prompt(path=SYSTEM_PROMPT_PATH):
    """Read static prompt sections from prompts/system_prompt.md."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    sections = {}
    pattern = re.compile(r"^(Goal|Constraint|Format|Example):\s*$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[name] = text[start:end].strip()
    return sections


def _normalize_tag(raw_tag):
    """Normalize a source tag such as 'P05', '[P05]', 'MEMORY', or '[MEMORY]'."""
    tag = str(raw_tag).strip().strip("[]").strip()
    return tag or "POLICY"


def _format_chunk_line(chunk):
    """Format one context chunk as a single '[TAG] text' line."""
    raw_tag = chunk.get("id") or chunk.get("tag") or chunk.get("source") or "POLICY"
    tag = _normalize_tag(raw_tag)
    raw_body = str(chunk.get("text", "")).strip()
    heading_match = re.match(r"^##\s*[A-Za-z0-9_-]+\s*-\s*([^\n]+)\n(.+)$", raw_body, re.DOTALL)
    if heading_match:
        title = heading_match.group(1).strip()
        rest = re.sub(r"\s+", " ", heading_match.group(2).strip())
        body = f"{title}: {rest}"
    else:
        body = re.sub(r"\s+", " ", raw_body)
    return f"[{tag}] {body}"


def build_prompt(query, chunks, history=None, insufficient=False):
    """Build one prompt string with Goal, Context, Constraint, Format, and Example sections."""
    static = _load_system_prompt()

    if insufficient or not chunks:
        context_block = f"{INSUFFICIENT_MARKER}: No policy or evidence covers this question."
    else:
        context_lines = [_format_chunk_line(c) for c in chunks]
        context_block = "\n".join(context_lines)

    history_block = ""
    if history:
        if isinstance(history, str):
            history_block = f"\n\nConversation History:\n{history.strip()}"
        else:
            formatted = []
            for turn in history:
                if isinstance(turn, dict):
                    role = turn.get("role", "user")
                    txt = re.sub(r"\s+", " ", str(turn.get("text", "")).strip())
                    formatted.append(f"{role}: {txt}")
                else:
                    formatted.append(str(turn).strip())
            if formatted:
                history_block = "\n\nConversation History:\n" + "\n".join(formatted)

    prompt = (
        f"Goal:\n{static['Goal']}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Constraint:\n{static['Constraint']}\n\n"
        f"Format:\n{static['Format']}\n\n"
        f"Example:\n{static['Example']}"
        f"{history_block}\n\n"
        f"Question:\n{str(query).strip()}"
    )
    return prompt


def _enforce_word_limit(text, tag, max_words=MAX_ANSWER_WORDS):
    """Ensure final answer plus trailing ' [TAG]' stays strictly under 80 words."""
    tag_suffix = f"[{tag}]"
    words = text.split()
    max_body_words = max_words - 1
    if len(words) > max_body_words:
        words = words[:max_body_words]
        body = " ".join(words).rstrip(".,;:") + "..."
    else:
        body = " ".join(words)
    return f"{body} {tag_suffix}"


def mock_llm(prompt):
    """Deterministic offline LLM: answers only from the first Context chunk or refuses."""
    m = re.search(
        r"^Context:\s*\n(.*?)(?:\n\n(?:Constraint|Format|Example|Conversation History|Question):|\Z)",
        prompt,
        re.MULTILINE | re.DOTALL,
    )
    if not m:
        return REFUSAL_TEXT

    context_text = m.group(1).strip()
    if not context_text or INSUFFICIENT_MARKER in context_text:
        return REFUSAL_TEXT

    lines = [ln.strip() for ln in context_text.splitlines() if ln.strip()]
    first_match = _TAG_LINE_RE.match(lines[0])
    if not first_match:
        return REFUSAL_TEXT

    tag = first_match.group(1)
    body = first_match.group(2).strip()
    # Remove any duplicate trailing citation tag before adding canonical one
    body = re.sub(rf"\s*\[{re.escape(tag)}\]\s*$", "", body).strip()
    return _enforce_word_limit(body, tag, max_words=MAX_ANSWER_WORDS)


def answer_with_details(query, k=3, store=None, min_score=MIN_SCORE):
    """Retrieve top-k chunks, check MIN_SCORE, build prompt, call mock_llm, return metadata."""
    results = retrieve(query, k=k, store=store)
    top_id = results[0]["id"] if results else None
    top_score = float(results[0]["score"]) if results else 0.0
    insufficient = (not results) or (top_score < min_score)

    prompt = build_prompt(
        query,
        chunks=[] if insufficient else results,
        history=None,
        insufficient=insufficient,
    )
    reply = mock_llm(prompt)
    return {
        "query": query,
        "answer": reply,
        "top_id": top_id,
        "top_score": top_score,
        "insufficient": insufficient,
        "retrieved": results,
        "prompt": prompt,
    }


def answer(query, k=3, store=None, min_score=MIN_SCORE):
    """Return grounded answer string (or exact refusal string) for a policy question."""
    return answer_with_details(query, k=k, store=store, min_score=min_score)["answer"]


def run_d6_check():
    """Run Task D6 hallucination check on 12 in-scope and 3 out-of-scope questions."""
    store = load_store()
    print(f"MIN_SCORE = {MIN_SCORE}\n")
    print("=== IN-SCOPE (12 QUESTIONS) ===")
    in_correct = 0
    in_refused = 0
    for idx, (q, gold) in enumerate(IN_SCOPE_QUESTIONS, start=1):
        d = answer_with_details(q, store=store)
        cited = d["answer"].endswith(f"[{gold}]")
        refused = d["answer"] == REFUSAL_TEXT
        in_correct += int(cited)
        in_refused += int(refused)
        wc = len(d["answer"].split())
        print(
            f"Q{idx:02d} | gold={gold} | top1={d['top_id']} | score={d['top_score']:.4f} | "
            f"refused={int(refused)} | right_id={int(cited)} | words={wc} | ans={d['answer']}"
        )

    print("\n=== OUT-OF-SCOPE (3 QUESTIONS) ===")
    oos_refused = 0
    for idx, q in enumerate(OUT_OF_SCOPE_QUESTIONS, start=1):
        d = answer_with_details(q, store=store)
        refused = d["answer"] == REFUSAL_TEXT
        oos_refused += int(refused)
        print(
            f"OOS{idx} | top1={d['top_id']} | score={d['top_score']:.4f} | "
            f"refused={int(refused)} | ans={d['answer']!r} | q={q}"
        )

    print(
        f"\nSUMMARY: in_scope_right_id={in_correct}/12 | in_scope_refused={in_refused}/12 | "
        f"oos_refused={oos_refused}/3"
    )


if __name__ == "__main__":
    from src.llm import run_d6_check as _run

    _run()
