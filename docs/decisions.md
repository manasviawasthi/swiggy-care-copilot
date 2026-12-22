Design decisions for Swiggy Care Copilot. Newest entries go at the end. Entries are never rewritten; if a decision changes, add a new entry that supersedes the old one.

## D1: Policy chunk store format
Date: 2026-12-22
Part: D
Options considered: Single JSON file; separate metadata and vector files
Chosen: Policy chunks stored in one JSON file, `data/processed/policy_chunks.json` (ID, text, vector).
Why: to be filled when decided
Status: Decided

## D2: Unknown customer_id handling in predict_one
Date: 2026-12-22
Part: B
Options considered: Clear error; documented fallback
Chosen: `predict_one` returns a clear error for an unknown `customer_id`, with no silent fallback.
Why: to be filled when decided
Status: Decided

## D3: Shared feature pipeline for prediction modes
Date: 2026-12-22
Part: B and F
Options considered: Share `build_features` on cleaned orders; separate feature logic or calling `clean_orders` inside prediction
Chosen: `predict_one` and `predict_batch` take cleaned orders and share `build_features`.
Why: to be filled when decided
Status: Decided

## D4: Return type of clean_text
Date: 2026-12-22
Part: C
Options considered: List of tokens; space-joined string
Chosen: `clean_text` returns a list of tokens.
Why: to be filled when decided
Status: Decided

## D5: Logarithm and normalisation in tfidf_manual
Date: 2026-12-22
Part: C
Options considered: Natural log with no smoothing or normalisation; `TfidfVectorizer` defaults
Chosen: `tfidf_manual` uses the natural log, with no smoothing or normalisation, so it differs from `TfidfVectorizer`.
Why: to be filled when decided
Status: Decided

## D6: Bin edges for distance_band
Date: 2026-12-22
Part: A
Options considered: to be filled when decided
Chosen: to be filled when decided
Why: to be filled when decided
Status: Pending
