Design decisions for Swiggy Care Copilot. Newest entries go at the end. Entries are never rewritten; if a decision changes, add a new entry that supersedes the old one.

## D1: Policy chunk store format
Date: 2026-12-22
Part: D
Options considered: Single JSON file; separate metadata and vector files
Chosen: Policy chunks stored in one JSON file, `data/processed/policy_chunks.json` (ID, text, vector).
Why: With only 12 policies (384 floats each), one human-readable JSON file avoids sync drift between separate metadata and numpy files and loads directly with the standard library.
Status: Decided

## D2: Unknown customer_id handling in predict_one
Date: 2026-12-22
Part: B
Options considered: Clear error; documented fallback
Chosen: `predict_one` returns a clear error for an unknown `customer_id`, with no silent fallback.
Why: Silently guessing a segment hides missing customer records and skews refund-risk scores; raising `ValueError` (verified with `C9999` in Part B) fails loudly and cleanly.
Status: Decided

## D3: Shared feature pipeline for prediction modes
Date: 2026-12-22
Part: B and F
Options considered: Share `build_features` on cleaned orders; separate feature logic or calling `clean_orders` inside prediction
Chosen: `predict_one` and `predict_batch` take cleaned orders and share `build_features`.
Why: Sharing `build_features` and `prepare_model_matrix` with fixed categories produced exact 0.000e+00 max abs diff across 20 orders in memory (8.327e-17 after CSV round-trip).
Status: Decided

## D4: Return type of clean_text
Date: 2026-12-22
Part: C
Options considered: List of tokens; space-joined string
Chosen: `clean_text` returns a list of tokens.
Why: Returning word tokens matches the brief's wording ("tokenises into words"), passed regex checks across all 900 tickets with zero leaked URLs/mentions/hashtags/order refs/punctuation/digits, and feeds `preprocess` and `tfidf_manual` directly.
Status: Decided

## D5: Logarithm and normalisation in tfidf_manual
Date: 2026-12-22
Part: C
Options considered: Natural log with no smoothing or normalisation; `TfidfVectorizer` defaults
Chosen: `tfidf_manual` uses the natural log, with no smoothing or normalisation, so it differs from `TfidfVectorizer`.
Why: Matches the brief's formula (`tf = count/len`, `idf = ln(N/df)`); on ticket `T0545` term `refund`, step-by-step arithmetic (`0.200000 * ln(900/129) = 0.388516`) matches `tfidf_manual` to 6 decimal places.
Status: Decided

## D6: Bin edges for distance_band
Date: 2026-12-22
Part: A
Options considered: Equal-width bins; quantile-inspired manual edges covering 0 to infinity
Chosen: `[0.0, 2.5, 5.0, 8.0, inf]` with labels `short`, `medium`, `long`, `very_long` (`right=True, include_lowest=True`).
Why: Actual distances span 0.4 to 14.0 km (Q1=2.4, median=3.7, Q3=5.4, p90=7.31), giving balanced bands (`short`=1155, `medium`=1668, `long`=898, `very_long`=279) with zero nulls and safe coverage for any future API distance.
Status: Decided

## D7: Imputation statistic for missing numeric columns
Date: 2026-12-22
Part: A
Options considered: Median; mean
Chosen: Fill missing `restaurant_rating` (4.1) and `customer_age` (41.0) with column medians computed after deduplication.
Why: Median is robust to skew (-0.1368 for rating) and stays on clean valid values inside `[2.5, 5.0]` and integer `[18, 65]` (mean age is 40.80).
Status: Decided

## D8: High-value order outlier handling
Date: 2026-12-22
Part: A
Options considered: Flag with `is_high_value_order`; delete IQR outlier rows
Chosen: Flag `order_value_inr` outliers outside `[-31.00, 705.00]` with boolean `is_high_value_order` instead of deleting them.
Why: The 1.5 x IQR rule flags 410 rows, far more than the 8 injected extremes (4,999-8,874 INR); flagged orders have a 12.683% refund rate vs 10.446% for others.
Status: Decided

## D9: Fixed one-hot categories and deferred scaling
Date: 2026-12-22
Part: A
Options considered: Dynamic `get_dummies` and pre-split scaling; fixed category lists and train-only scaling in Part B
Chosen: Use fixed category lists for nominal one-hot encoding and perform no scaling in `build_features`.
Why: Fixed categories ensure single-row inference produces the same 40-column schema as the 4,000-row batch table; deferring scaling to Part B prevents test-set leakage.
Status: Decided

## D10: Number of customer segments (K)
Date: 2026-12-22
Part: B
Options considered: K = 2, 3, 4, 5, 6 (K-Means with `random_state=42`)
Chosen: K = 3 (`new_casual`, `loyal_regular`, `high_value_occasional`).
Why: Inertia drops by 1007.73 from K=2 (1473.63) to K=3 (465.91) and only 103.46 to K=4 (362.45), while silhouette peaks sharply at K=3 (0.7000 vs 0.5825 at K=4).
Status: Decided

## D11: Model selection and tuning scoring metric
Date: 2026-12-22
Part: B
Options considered: `accuracy`; `roc_auc`; `f1`
Chosen: Use `roc_auc` everywhere for CV, tuning, champion selection, and permutation importance.
Why: Always-0 accuracy is 89.38% under the 10.675% refund rate; `roc_auc` measures threshold-independent ranking quality and feeds cost-sensitive threshold tuning in B6.
Status: Decided

## D12: Champion refund-risk model
Date: 2026-12-22
Part: B
Options considered: Untuned `LogisticRegression` (CV 0.7646); tuned `RandomForest` (CV 0.7626); tuned `XGBoost` (CV 0.7722)
Chosen: Tuned `XGBoost` saved as `models/model_v2.pkl` (untuned `LogisticRegression` saved as `models/model_v1.pkl`).
Why: Highest 5-fold stratified CV `roc_auc` (0.7722 vs 0.7626 tuned RF and 0.7646 untuned LR), chosen without looking at test scores.
Status: Decided

## D13: Refund-risk decision threshold
Date: 2026-12-22
Part: B
Options considered: 0.2, 0.3, 0.4, 0.5 (FP = INR 15, FN = INR 120)
Chosen: `RISK_THRESHOLD = 0.2` in `src/predict.py`.
Why: Cheapest test-set cost at INR 6,495 (vs INR 7,230 at 0.3, INR 7,965 at 0.4, INR 8,055 at 0.5); limitation noted because chosen on the test set.
Status: Decided

## D14: Offline stemming and stop-word choice
Date: 2026-12-22
Part: C
Options considered: `PorterStemmer` + scikit-learn `ENGLISH_STOP_WORDS`; NLTK WordNet lemmatiser + NLTK stop-word corpus
Chosen: `PorterStemmer` and scikit-learn's built-in `ENGLISH_STOP_WORDS`.
Why: Zero separate NLTK corpus downloads required, keeping a fresh clone offline apart from `all-MiniLM-L6-v2`, while merging variants such as `cancelled` and `cancellation` into `cancel`.
Status: Decided

## D15: First-run download of embedding model
Date: 2026-12-22
Part: C (reused in D and E)
Options considered: Download `all-MiniLM-L6-v2` once and load with `local_files_only=True`; require online hub access every run
Chosen: Cache `all-MiniLM-L6-v2` locally on first run and load offline with `local_files_only=True`.
Why: The first run downloads `all-MiniLM-L6-v2` (384-dim embeddings) from the public Hugging Face hub; subsequent runs stay completely offline and deterministic.
Status: Superseded by D17

## D16: Ticket routing classifier selection
Date: 2026-12-22
Part: C
Options considered: TF-IDF + Logistic Regression (`0.9500` macro-F1); MiniLM + PyTorch MLP (`0.9833` macro-F1)
Chosen: MiniLM + PyTorch MLP (`models/ticket_mlp_v1.pt`) via `classify_ticket(text)`.
Why: Higher test macro-F1 (`0.9833` vs `0.9500`), fewer errors (3 vs 9), and stronger semantic generalisation; limitation noted because chosen on the test set.
Status: Decided

## D17: Local-first embedding loader with download fallback
Date: 2026-12-22
Part: C (reused in D and E)
Options considered: Strict `local_files_only=True`; try local cache first then download once on miss
Chosen: Try `SentenceTransformer(model_name, local_files_only=True)` first, and fall back to downloading once if the model is not cached, reusing a module-level cache (supersedes D15).
Why: Strict `local_files_only=True` fails on a fresh clone with an empty cache; local-first with fallback keeps cached runs offline while allowing first-time setup to succeed.
Status: Decided

## D18: Keyword retrieval baseline design
Date: 2026-12-22
Part: D
Options considered: Raw substring count; unique non-stopword token overlap count
Chosen: Lowercase, strip punctuation with `[a-z0-9]+`, remove scikit-learn `ENGLISH_STOP_WORDS`, and count unique query words present in the chunk (reported for both chunkers).
Why: Reuses the same offline stop-word list as Part C, avoids substring false hits (e.g. matching short words inside unrelated tokens), and matches the brief's exact description (5/12 hit@1 on both chunkers vs 10/12 semantic).
Status: Decided

## D19: Minimum cosine similarity threshold (MIN_SCORE)
Date: 2026-12-22
Part: D
Options considered: 0.15, 0.22, 0.30, 0.35
Chosen: `MIN_SCORE = 0.22` in `src/llm.py`.
Why: Highest out-of-scope score is `0.1381` (`OOS2`) and lowest in-scope score is `0.2763` (`Q04`); `0.22` sits cleanly in the `0.1382` gap, refusing `3/3` out-of-scope queries and `0/12` in-scope queries.
Status: Decided

## D20: Context chunk ordering for mock_llm
Date: 2026-12-22
Part: E
Options considered: Always prepend memory chunk; task-specific first chunk ordering
Chosen: For delay/compensation answers put the tool result tagged `[P01]` first (containing delay in minutes and INR amount); for memory questions put `[MEMORY]` first (recalled turn or key facts); for greetings use `[CARE]`; for policy questions put the top retrieved policy first and apply `MIN_SCORE = 0.22` only to retrieved policy evidence.
Why: `mock_llm` answers strictly from the first Context chunk, so putting `[MEMORY]` first globally would break tool and policy answers, while applying `MIN_SCORE` to tool or memory answers would falsely refuse valid responses.
Status: Superseded by D23

## D21: Key-fact extraction rules in Memory
Date: 2026-12-22
Part: E
Options considered: Case-insensitive matching with city allow-list; case-sensitive capitalised-word matching with no city allow-list
Chosen: Match name after `"I am"` or `"My name is"` and city after `"from"` using case-sensitive `[A-Z][a-z]+` patterns without restricting cities to `orders.csv`; update `last_order_id` only on valid `ORD\d{6}`.
Why: Rejects false captures such as `"I am waiting"` and `"debited from my account"`, while still capturing valid names and cities (e.g., `"Aarav"` and `"Pune"`) even if a session names a city outside `orders.csv`.
Status: Decided

## D22: Polite refusal wording for invalid inputs
Date: 2026-12-22
Part: E
Options considered: Raising exceptions; generic error text; specific polite refusal messages with next-step guidance
Chosen: Empty messages ask for a question or order ID (0 tools); malformed IDs quote the bad ID and ask for `ORD` + 6 digits (0 tools); unknown valid IDs call `get_order_details` once and ask the user to double-check the ID.
Why: Prevents crashes and wasted tool calls while giving clear, actionable responses; verified on `'   '` (0 calls), `ORD00026` (0 calls), and `ORD999999` (1 call).
Status: Decided

## D23: Greeting reply uses [MEMORY] source tag
Date: 2026-12-22
Part: E
Options considered: Keep custom `[CARE]` tag; use `[MEMORY]` tag
Chosen: Greeting/intro replies use the `[MEMORY]` source tag instead of `[CARE]` (supersedes D20).
Why: The brief allows only a policy ID (`[P01]`–`[P12]`) or `[MEMORY]` as a source tag, and the greeting reply uses the customer's stored name and city.
Status: Decided

## D24: API error status codes and blank-input validation in app.py
Date: 2026-12-22
Part: F
Options considered: Catch blank inputs inside agent (HTTP 200); reject blank `/triage` and `/ask` inputs at the Pydantic boundary (HTTP 422); return HTTP 400 for unknown `customer_id`
Chosen: Return HTTP `422` for missing fields, wrong types, and blank/whitespace-only `text`, `message`, or `session_id`; return HTTP `400` with clean JSON detail for unknown `customer_id` in `/predict-risk` (while `run_agent` itself still politely refuses empty strings when called directly in Python).
Why: Ensures every POST endpoint rejects invalid payloads with a proper HTTP error status and no traceback, while preserving Phase E's direct-call `run_agent("   ", session)` polite refusal behavior.
Status: Decided

## D25: Startup preloading and in-memory session store
Date: 2026-12-22
Part: F
Options considered: Load models per request; preload once in FastAPI lifespan handler with in-memory `session_id` dict
Chosen: Preload `model_v2.pkl`, `customer_segments.csv`, `all-MiniLM-L6-v2`, and `ticket_mlp_v1.pt` once at startup in `lifespan`, and store one `Memory` per `session_id` in a module dictionary.
Why: Keeps `/predict-risk` (~25–37 ms) and `/triage` (~20–25 ms) responsive on CPU with no external database required for localhost serving; sessions reset on server restart (documented limitation).
Status: Decided
