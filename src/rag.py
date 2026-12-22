"""Policy chunking, cosine similarity, JSON store, retrieval and evaluation (Part D)."""

import json
import os
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from src.text import EMBED_DIM, encode_texts

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
POLICY_STORE_PATH = os.path.join("data", "processed", "policy_chunks.json")
FIXED_CHUNK_SIZE = 200
_STOP_WORDS = set(ENGLISH_STOP_WORDS)

# Exact 12 labelled in-scope questions from docs/problem_statement.md (Task D4)
IN_SCOPE_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]

# Exact 3 out-of-scope questions from docs/problem_statement.md (Task D6)
OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def load_policy_text(path=POLICIES_PATH):
    """Read raw policy handbook text."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_by_section(text):
    """Split handbook into exactly 12 section chunks (P01-P12), keeping policy ID and span."""
    pattern = re.compile(r"^## (P\d{2}) - .+$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        chunks.append(
            {
                "id": m.group(1),
                "text": section_text,
                "start": start,
                "end": start + len(section_text),
            }
        )
    assert len(chunks) == 12, f"Expected 12 policy sections, got {len(chunks)}"
    return chunks


def chunk_fixed_size(text, size=FIXED_CHUNK_SIZE):
    """Cut handbook text into consecutive fixed-size character chunks with spans."""
    chunks = []
    for idx, start in enumerate(range(0, len(text), size), start=1):
        end = min(start + size, len(text))
        chunks.append(
            {
                "id": f"F{idx:02d}",
                "text": text[start:end],
                "start": start,
                "end": end,
            }
        )
    return chunks


def cosine_sim(a, b):
    """Compute cosine similarity manually from dot product and vector norms."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def verify_cosine_sim(vectors, n_pairs=24):
    """Compare manual cosine_sim against sklearn cosine_similarity on >=20 pairs."""
    mat = np.asarray(vectors, dtype=np.float64)
    n = len(mat)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
            if len(pairs) >= n_pairs:
                break
        if len(pairs) >= n_pairs:
            break

    max_diff = 0.0
    for i, j in pairs:
        manual = cosine_sim(mat[i], mat[j])
        lib = float(sk_cosine_similarity(mat[i : i + 1], mat[j : j + 1])[0, 0])
        diff = abs(manual - lib)
        if diff > max_diff:
            max_diff = diff
    assert max_diff <= 1e-6, f"cosine_sim max diff {max_diff} exceeds 1e-6"
    return len(pairs), max_diff


def build_and_save_store(policies_path=POLICIES_PATH, store_path=POLICY_STORE_PATH):
    """Build section-chunk embeddings using src.text.encode_texts and persist as one JSON file."""
    text = load_policy_text(policies_path)
    sections = chunk_by_section(text)
    embeddings = encode_texts([c["text"] for c in sections])
    assert embeddings.shape == (12, EMBED_DIM), f"Unexpected shape {embeddings.shape}"

    store = []
    for chunk, vec in zip(sections, embeddings):
        store.append(
            {
                "id": chunk["id"],
                "text": chunk["text"],
                "vector": [float(x) for x in vec],
            }
        )

    os.makedirs(os.path.dirname(store_path) or ".", exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)
    return store


def load_store(store_path=POLICY_STORE_PATH):
    """Load persisted section-chunk JSON store."""
    with open(store_path, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve(query, k=3, store=None):
    """Return top-k policy chunks sorted by descending cosine similarity."""
    if store is None:
        store = load_store()
    q_vec = encode_texts([query])[0]
    scored = []
    for entry in store:
        score = cosine_sim(q_vec, entry["vector"])
        scored.append(
            {
                "id": entry["id"],
                "text": entry["text"],
                "score": score,
            }
        )
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def _tokenize_for_keyword(text):
    """Lowercase, strip punctuation, and remove stop words."""
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    return [t for t in tokens if t not in _STOP_WORDS]


def keyword_score(query, chunk_text):
    """Score chunk by count of unique non-stopword query words contained in chunk text."""
    q_words = set(_tokenize_for_keyword(query))
    c_words = set(_tokenize_for_keyword(chunk_text))
    return len(q_words & c_words)


def _fixed_chunk_matches_policy(fixed_chunk, policy_span):
    """Return True if fixed chunk text overlaps the target policy section span."""
    return fixed_chunk["start"] < policy_span[1] and fixed_chunk["end"] > policy_span[0]


def evaluate_retrieval():
    """Run Tasks D1-D4 evaluation and print complete real outputs."""
    raw_text = load_policy_text()
    sec_chunks = chunk_by_section(raw_text)
    fix_chunks = chunk_fixed_size(raw_text, size=FIXED_CHUNK_SIZE)
    sec_spans = {c["id"]: (c["start"], c["end"]) for c in sec_chunks}
    fix_by_id = {c["id"]: c for c in fix_chunks}

    print("=== D1: CHUNKING ===")
    print(f"Section chunks: {len(sec_chunks)} (IDs: {[c['id'] for c in sec_chunks]})")
    print(f"Fixed chunks (200 chars): {len(fix_chunks)} (total chars: {len(raw_text)})")
    print("Sample fixed chunks (for inspecting mid-word/mid-sentence cuts):")
    for c in fix_chunks[:6]:
        print(f"  {c['id']} [{c['start']}:{c['end']}]: {c['text']!r}")

    print("\n=== D2: EMBEDDINGS & COSINE SIMILARITY ===")
    sec_emb = encode_texts([c["text"] for c in sec_chunks])
    fix_emb = encode_texts([c["text"] for c in fix_chunks])
    assert sec_emb.shape[1] == EMBED_DIM and fix_emb.shape[1] == EMBED_DIM
    print("Section embeddings shape:", sec_emb.shape)
    print("Fixed embeddings shape:  ", fix_emb.shape)
    n_pairs, max_diff = verify_cosine_sim(sec_emb, n_pairs=24)
    print(f"Verified {n_pairs} vector pairs vs sklearn | max_abs_diff = {max_diff:.3e}")

    print("\n=== D3: SAVE SECTION STORE ===")
    store = build_and_save_store()
    print(f"Saved {len(store)} entries to {POLICY_STORE_PATH} (vec dim={len(store[0]['vector'])})")
    probe = retrieve("refund timeline for UPI", k=3, store=store)
    print("Probe retrieve('refund timeline for UPI'):", [(r["id"], round(r["score"], 4)) for r in probe])

    print("\n=== D4: RETRIEVAL EVALUATION (12 IN-SCOPE QUESTIONS) ===")
    fix_store = [
        {"id": c["id"], "text": c["text"], "vector": [float(x) for x in v]}
        for c, v in zip(fix_chunks, fix_emb)
    ]

    hits = {
        "sec_sem": [0, 0],
        "fix_sem": [0, 0],
        "sec_kw": [0, 0],
        "fix_kw": [0, 0],
    }

    print("Q# | Gold | SecSem Top1 (score) | FixSem Top1 (ok,score) | SecKW Top1 (score) | FixKW Top1 (ok,score) | Question")
    for idx, (q, gold) in enumerate(IN_SCOPE_QUESTIONS, start=1):
        g_span = sec_spans[gold]

        # Section semantic
        rs_sem = retrieve(q, k=3, store=store)
        s_h1 = rs_sem[0]["id"] == gold
        s_h3 = any(r["id"] == gold for r in rs_sem)
        hits["sec_sem"][0] += int(s_h1)
        hits["sec_sem"][1] += int(s_h3)

        # Fixed semantic
        rf_sem = retrieve(q, k=3, store=fix_store)
        f_h1 = _fixed_chunk_matches_policy(fix_by_id[rf_sem[0]["id"]], g_span)
        f_h3 = any(_fixed_chunk_matches_policy(fix_by_id[r["id"]], g_span) for r in rf_sem)
        hits["fix_sem"][0] += int(f_h1)
        hits["fix_sem"][1] += int(f_h3)

        # Section keyword
        rs_kw = sorted(
            [(c["id"], keyword_score(q, c["text"])) for c in sec_chunks],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        sk_h1 = rs_kw[0][0] == gold
        sk_h3 = any(cid == gold for cid, _ in rs_kw)
        hits["sec_kw"][0] += int(sk_h1)
        hits["sec_kw"][1] += int(sk_h3)

        # Fixed keyword
        rf_kw = sorted(
            [(c["id"], keyword_score(q, c["text"])) for c in fix_chunks],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        fk_h1 = _fixed_chunk_matches_policy(fix_by_id[rf_kw[0][0]], g_span)
        fk_h3 = any(_fixed_chunk_matches_policy(fix_by_id[cid], g_span) for cid, _ in rf_kw)
        hits["fix_kw"][0] += int(fk_h1)
        hits["fix_kw"][1] += int(fk_h3)

        print(
            f"Q{idx:02d} | {gold} | {rs_sem[0]['id']} ({rs_sem[0]['score']:.4f}, h1={int(s_h1)}, h3={int(s_h3)}) | "
            f"{rf_sem[0]['id']} ({rf_sem[0]['score']:.4f}, h1={int(f_h1)}, h3={int(f_h3)}) | "
            f"{rs_kw[0][0]} (kw={rs_kw[0][1]}, h1={int(sk_h1)}, h3={int(sk_h3)}) | "
            f"{rf_kw[0][0]} (kw={rf_kw[0][1]}, h1={int(fk_h1)}, h3={int(fk_h3)}) | {q}"
        )

    print("\nSummary hits (out of 12):")
    for method, (h1, h3) in hits.items():
        print(f"  {method}: hit@1 = {h1}/12 ({h1/12*100:.2f}%) | hit@3 = {h3}/12 ({h3/12*100:.2f}%)")


if __name__ == "__main__":
    from src.rag import evaluate_retrieval as _eval

    _eval()
