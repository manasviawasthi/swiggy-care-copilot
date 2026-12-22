# Policy Retrieval and Grounded Answers Report (Part D)

All numbers below come directly from `python -m src.rag` and `python -m src.llm` on `data/raw/policies.md` (12 policies, `P01` to `P12`), reusing `encode_texts` from `src/text.py` (`all-MiniLM-L6-v2`, 384-dim embeddings).

## D1: Chunking (`src/rag.py`)

| Chunker | Chunk Count | Total Characters | Notes |
|---|---|---|---|
| Section chunker (`## P01` to `## P12`) | 12 | 2,929 (policy sections) | One complete policy per chunk, carrying its policy ID (`P01`–`P12`); excludes the 47-char title header and inter-section blank lines. |
| Fixed-size chunker (200 chars) | 15 | 2,976 | Non-overlapping 200-character slices across the full handbook text. |

### Three Fixed-Size Chunks That Cut Words or Sentences

1. **`F02 [200:400]`:** `...Approved refunds go back to the original paym` — cuts `"payment"` in half (`paym` / `ent` in `F03`) and splits `P02` across chunks so the timeline rule is severed from its heading.
2. **`F03 [400:600]`:** `ent method. Wallet refunds are instant, ... not when the order was pl` — cuts both `"payment"` at the start and `"placed."` at the end (`pl` / `aced` in `F04`), breaking the sentence about when refund timelines begin.
3. **`F05 [800:1000]`:** `, whichever the customer prefers.\n\n## P04 - Food Quality Complaints ... Verified complaints receive a ref` — cuts `"refund"` in half (`ref` / `und` in `F06`) and mixes the tail of `P03` with the start of `P04`, diluting the embedding with two unrelated policies.

## D2: Embeddings and Manual Cosine Similarity

Both chunk sets were embedded with `all-MiniLM-L6-v2` and asserted to have 384 columns:

- Section embeddings shape: `(12, 384)`
- Fixed-size embeddings shape: `(15, 384)`
- Manual `cosine_sim(a, b)` (dot product divided by product of L2 norms) verified against `sklearn.metrics.pairwise.cosine_similarity` on **24** vector pairs:

```text
Verified 24 vector pairs vs sklearn | max_abs_diff = 3.331e-16
```

This is well within the required `1e-6` tolerance.

## D3: Persisted Store and Retrieval

The section-chunk store is persisted in a single JSON file, `data/processed/policy_chunks.json` (Decision D1), containing 12 entries; each entry stores `id`, `text`, and its 384-number `vector`.

Probe `retrieve("refund timeline for UPI", k=3)`:

```text
[('P02', 0.5845), ('P12', 0.4025), ('P05', 0.349)]
```

Results are returned in strictly descending cosine similarity order.

## D4: Retrieval Evaluation (12 Labelled In-Scope Questions)

Keyword baseline scores each chunk by the count of unique query words contained in the chunk after lowercasing, stripping punctuation, and removing scikit-learn's `ENGLISH_STOP_WORDS`. It is reported on both chunkers. For fixed-size chunks, a chunk counts as correct if its character span overlaps the target policy section span.

### Summary Table (Counts out of 12 and Percentages)

| Method | Hit@1 | Hit@3 |
|---|---|---|
| Section + semantic (`all-MiniLM-L6-v2`) | 10/12 (83.33%) | 11/12 (91.67%) |
| Fixed 200-char + semantic (`all-MiniLM-L6-v2`) | 10/12 (83.33%) | 11/12 (91.67%) |
| Section + keyword baseline | 5/12 (41.67%) | 8/12 (66.67%) |
| Fixed 200-char + keyword baseline | 5/12 (41.67%) | 9/12 (75.00%) |

### Per-Question Top-1 Results

| # | Question | Gold | SecSem Top-1 (score) | FixSem Top-1 (ok, score) | SecKW Top-1 (kw) | FixKW Top-1 (ok, kw) |
|---|---|---|---|---|---|---|
| Q01 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.4460, miss) | F05 (0.4105, miss) | P04 (2, miss) | F05 (2, miss) |
| Q02 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.5340, hit) | F03 (0.4818, hit) | P05 (1, miss) | F06 (1, miss) |
| Q03 | They forgot to include my raita | P03 | P03 (0.3080, hit) | F04 (0.2740, hit) | P01 (0, miss) | F01 (0, miss) |
| Q04 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.2763, hit) | F05 (0.2488, hit) | P04 (1, hit) | F05 (1, hit) |
| Q05 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.5190, hit) | F06 (0.4708, hit) | P02 (2, miss) | F03 (2, miss) |
| Q06 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.5507, hit) | F08 (0.4994, hit) | P01 (1, miss) | F08 (2, hit) |
| Q07 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.4088, hit) | F09 (0.4781, hit) | P07 (3, hit) | F09 (3, hit) |
| Q08 | Can I use two coupons together? | P08 | P08 (0.4246, hit) | F10 (0.3796, hit) | P01 (0, miss) | F01 (0, miss) |
| Q09 | I got a new SIM and need to update my registered number | P09 | P09 (0.4905, hit) | F11 (0.3646, hit) | P09 (2, hit) | F11 (2, hit) |
| Q10 | The app freezes whenever I open the cart | P10 | P10 (0.5306, hit) | F13 (0.4110, hit) | P10 (1, hit) | F12 (1, hit) |
| Q11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.6623, hit) | F08 (0.4840, miss) | P11 (4, hit) | F08 (2, miss) |
| Q12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.3322, miss) | F15 (0.3044, hit) | P02 (1, miss) | F03 (1, miss) |

### Vocabulary Gaps (Keyword Fails, Semantic Succeeds)

- **Q02 (`P02`):** `"money is back in my bank account"` vs handbook wording `"approved refunds"` (and `"UPI"`/`"card"`).
- **Q03 (`P03`):** `"forgot to include my raita"` vs `"missing or incorrect item"` (0 overlapping keywords).
- **Q05 (`P05`):** `"debited ... did not go through"` vs `"deducted ... not confirmed"` (keyword latched onto `"UPI"` in `P02`).
- **Q06 (`P06`, section keyword):** `"pay by cash for a 3000 rupee order"` vs `"Cash on Delivery ... 2000 INR"` (section keyword tied at 1 match with `P01`).
- **Q08 (`P08`):** `"use two coupons together"` vs `"one promo code ... not combinable"` (0 overlapping keywords).
- **Q12 (`P12`, fixed chunker only):** `"nobody solved my issue for three days"` vs `"unresolved for 48 hours ... escalated"` (`fix_sem` matched `F15`).

### Likely Reasons for Semantic Failures

- **Q01 (`sec_sem` and `fix_sem` both returned `P04`/`F05` instead of `P01`):** The query mentions `"food"` and `"after an hour"`, which closely mirror `P04`'s `"food ... within 1 hour of delivery"`, whereas `P01` says `"order"` and `"60 minutes"`.
- **Q11 (`fix_sem` returned `F08` instead of `P11`):** Fixed 200-char slicing breaks `P11`'s header away from its body and dilutes it, letting `F08`'s `"orders above 2000"` outscore the fragmented `P11` chunk on `"small orders"`.
- **Q12 (`sec_sem` returned `P03` instead of `P12`):** `"Nobody solved my issue for three days"` uses colloquial phrasing with no mention of `"48 hours"`, `"unresolved"`, or `"escalated"`, so `P03`'s `"Care will..."` action text scored slightly higher (`0.3322`).

## D5 & D6: Prompt, `mock_llm`, `MIN_SCORE`, and Hallucination Check

Static prompt sections (`Goal`, `Constraint`, `Format`, `Example`) live in `prompts/system_prompt.md`. `build_prompt(query, chunks, history, insufficient)` in `src/llm.py` outputs all five labelled sections (`Goal`, `Context`, `Constraint`, `Format`, `Example`), prefixes each context item with its source tag (`[P05]` or `[MEMORY]`), and supports `INSUFFICIENT_CONTEXT` for refusals. `mock_llm(prompt)` is fully deterministic and offline: it reads only the first tagged Context chunk, truncates cleanly to stay strictly under 80 words, appends `[TAG]`, or returns exactly `No policy found for this question.` when insufficient.

### Choice of `MIN_SCORE`

- Lowest top-1 score among all 12 in-scope questions: **`0.2763`** (`Q04` → `P04`)
- Highest top-1 score among the 3 out-of-scope questions: **`0.1381`** (`OOS2` → `P10`)
- Clean separation gap: **`0.1382`**
- Chosen **`MIN_SCORE = 0.22`** (near the midpoint of `[0.1381, 0.2763]`, applied identically to all 15 queries).

### Top-1 Scores and Outcomes for All 15 Questions (`MIN_SCORE = 0.22`)

| # | Scope | Question | Gold | Top-1 | Score | Refused? | Right Policy ID? | Words |
|---|---|---|---|---|---|---|---|---|
| Q01 | In | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4460 | No | No (ranked P04) | 42 |
| Q02 | In | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5340 | No | Yes | 47 |
| Q03 | In | They forgot to include my raita | P03 | P03 | 0.3080 | No | Yes | 37 |
| Q04 | In | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2763 | No | Yes | 42 |
| Q05 | In | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.5190 | No | Yes | 42 |
| Q06 | In | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5507 | No | Yes | 35 |
| Q07 | In | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.4088 | No | Yes | 45 |
| Q08 | In | Can I use two coupons together? | P08 | P08 | 0.4246 | No | Yes | 31 |
| Q09 | In | I got a new SIM and need to update my registered number | P09 | P09 | 0.4905 | No | Yes | 39 |
| Q10 | In | The app freezes whenever I open the cart | P10 | P10 | 0.5306 | No | Yes | 36 |
| Q11 | In | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6623 | No | Yes | 35 |
| Q12 | In | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3322 | No | No (ranked P03) | 37 |
| OOS1 | Out | What is the capital of Australia? | — | P11 | 0.0207 | Yes | — | — |
| OOS2 | Out | Recommend a good laptop under 60000 rupees | — | P10 | 0.1381 | Yes | — | — |
| OOS3 | Out | How do I invest in mutual funds? | — | P02 | 0.0462 | Yes | — | — |

**Summary:**
- In-scope questions returning the right policy ID: **10/12** (`Q01` and `Q12` were retrieval misses, not threshold refusals).
- In-scope questions wrongly refused by `MIN_SCORE = 0.22`: **0/12**.
- Out-of-scope questions refused with exact string `No policy found for this question.`: **3/3**.

## D7: RAG vs Fine-Tuning

Care policies change frequently: thresholds such as the 30-minute and 60-minute delay credits, the 2000 INR Cash on Delivery cap, or refund timelines can be revised by operations overnight. With RAG, updating a policy only requires editing `data/raw/policies.md` and rebuilding `data/processed/policy_chunks.json`, which takes seconds on CPU and immediately removes stale rules. Every answer stays auditable because the system cites the exact policy ID (`[P01]`–`[P12]`) and refuses questions below `MIN_SCORE` instead of hallucinating. Fine-tuning bakes old numbers directly into model weights, requires expensive labelled datasets and retraining cycles after every rule edit, and cannot easily delete an outdated threshold. By contrast, **refund-risk prediction (Part B)** is far better suited to supervised ML than retrieval because predicting whether an order will end in a refund depends on subtle numeric interactions across delay, rating, tenure, and order history rather than looking up a written rule. A trained classifier (`Tuned_XGBoost`) learns those statistical patterns and outputs calibrated probabilities ready for cost-sensitive thresholding.
