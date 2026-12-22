"""Conversation memory with buffer, key facts, and vector recall (Part E, Task E4)."""

import re

from src.rag import cosine_sim
from src.text import encode_texts

MAX_CONTEXT_TOKENS = 150

# Case-sensitive patterns accept only capitalised words so phrases like
# "I am waiting" or "debited from my account" are ignored.
_NAME_RE = re.compile(r"\b(?:I am|My name is)\s+([A-Z][a-z]+)\b")
_CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-z]+)\b")
_VALID_ORDER_ID_RE = re.compile(r"\b(ORD\d{6})\b")


def approx_tokens(text):
    """Approximate token count as the number of whitespace-separated words."""
    return len(str(text).split())


class Memory:
    """Three-part session memory: conversation buffer, key facts, and vector memory."""

    def __init__(self, max_context_tokens=MAX_CONTEXT_TOKENS):
        self.max_context_tokens = int(max_context_tokens)
        self.buffer = []  # list of {"role": "user" | "AI", "text": str}
        self.key_facts = {}  # keys: "name", "city", "last_order_id"
        self.vector_memory = []  # list of {"turn": int, "text": str, "vector": np.ndarray}
        self._user_turn_count = 0

    def get_fact(self, key, default=None):
        """Safely read a key fact using dict.get() with a default."""
        return self.key_facts.get(key, default)

    def update_key_facts(self, text):
        """Extract name, city, and valid last_order_id from a user message."""
        if not isinstance(text, str):
            return

        name_match = _NAME_RE.search(text)
        if name_match:
            self.key_facts["name"] = name_match.group(1)

        city_match = _CITY_RE.search(text)
        if city_match:
            self.key_facts["city"] = city_match.group(1)

        order_match = _VALID_ORDER_ID_RE.search(text)
        if order_match:
            self.key_facts["last_order_id"] = order_match.group(1)

    def add_user_turn(self, text):
        """Append user turn to buffer, update key facts, and embed into vector memory."""
        self._user_turn_count += 1
        turn_num = self._user_turn_count
        clean = str(text)
        self.buffer.append({"role": "user", "text": clean})
        self.update_key_facts(clean)

        if clean.strip():
            vec = encode_texts([clean])[0]
            self.vector_memory.append(
                {
                    "turn": turn_num,
                    "text": clean,
                    "vector": vec,
                }
            )
        return turn_num

    def add_ai_turn(self, text):
        """Append AI turn to the conversation buffer."""
        self.buffer.append({"role": "AI", "text": str(text)})

    def recall(self, query, k=2):
        """Return the k most similar past user turns by cosine similarity.

        Must be called before add_user_turn() for the current message so the
        current turn cannot retrieve itself.
        """
        if not self.vector_memory or not isinstance(query, str) or not query.strip():
            return []

        q_vec = encode_texts([query.strip()])[0]
        scored = []
        for entry in self.vector_memory:
            score = cosine_sim(q_vec, entry["vector"])
            scored.append(
                {
                    "turn": entry["turn"],
                    "text": entry["text"],
                    "score": float(score),
                }
            )
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self):
        """Return the most recent buffer turns that fit within MAX_CONTEXT_TOKENS.

        Older turns are dropped from this view only; buffer, key facts, and
        vector memory remain intact.
        """
        kept = []
        total_tokens = 0
        for turn in reversed(self.buffer):
            t_tokens = approx_tokens(turn["text"])
            if kept and total_tokens + t_tokens > self.max_context_tokens:
                break
            if not kept and t_tokens > self.max_context_tokens:
                # Truncate single oversized newest turn so the view never exceeds the cap.
                words = turn["text"].split()[: self.max_context_tokens]
                kept.append({"role": turn["role"], "text": " ".join(words)})
                total_tokens = len(words)
                break
            kept.append(turn)
            total_tokens += t_tokens
        kept.reverse()
        return kept

    def history_stats(self):
        """Return (history_view, buffer_view_tokens, dropped_older_flag)."""
        view = self.history_for_prompt()
        tokens = sum(approx_tokens(t["text"]) for t in view)
        dropped = len(view) < len(self.buffer)
        return view, tokens, dropped
