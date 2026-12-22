# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is a local, Python-based care operations system built across six connected Parts (A to F) on synthetic food-delivery data: order preparation and feature engineering, customer segmentation and refund-risk prediction, ticket text classification, policy retrieval with a deterministic mock LLM, a tool-using agent with memory, and a FastAPI service.

All six Parts (A to F) run completely free on a laptop CPU with no paid service, API key, or cloud account required. Monetary values are stated in INR everywhere.

## Setup

Install Python 3.13 (or compatible Python 3) and install the pinned dependencies from the repository root:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

No paid service, API key, or cloud account is required. The first run of `python -m src.text` downloads the free `all-MiniLM-L6-v2` sentence-embedding model once into the local cache; subsequent runs load it from cache offline.

## How to reproduce

Run the following commands in order from the repository root to regenerate every file from Parts A to F:

```text
python -m src.generate_data
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.llm
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Outputs created in order:

1. `data/raw/orders.csv`, `data/raw/tickets.csv`, `data/raw/policies.md`
2. `data/processed/orders_clean.csv`
3. `data/processed/orders_features.csv`
4. `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`
5. `models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`
6. `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt` (first run downloads `all-MiniLM-L6-v2` once and caches it locally)
7. `data/processed/policy_chunks.json`
8. D6 hallucination-check output (12 in-scope and 3 out-of-scope questions using `src/llm.py` and `prompts/system_prompt.md`)
9. Local FastAPI server serving `GET /health`, `POST /predict-risk`, `POST /triage`, and `POST /ask`

(`src/predict.py`, `src/tools.py`, `src/memory.py`, and `src/agent.py` are imported by `app.py` and directly runnable via Python.)

## Repository layout

```text
<repo>/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                          # Part F: FastAPI service (/health, /predict-risk, /triage, /ask)
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (never edited)
│   └── processed/                  # orders_clean.csv, orders_features.csv, orders_model.csv,
│                                   # customer_segments.csv, policy_chunks.json
├── notebooks/                      # optional exploration (no image outputs)
├── src/
│   ├── generate_data.py            # synthetic data generator, unchanged (SEED=2604)
│   ├── data.py                     # Part A: read_orders, read_tickets, audit_orders, clean_orders
│   ├── features.py                 # Part A: build_features
│   ├── segments.py                 # Part B: K-Means customer segmentation (K=2..6, chosen K=3)
│   ├── train.py                    # Part B: split, baselines, CV, tuning, threshold, fairness, registry
│   ├── predict.py                  # Parts B and F: RISK_THRESHOLD, load_model, predict_one, predict_batch
│   ├── text.py                     # Part C: clean_text, preprocess, tfidf_manual, encode_texts, classifiers, classify_ticket
│   ├── rag.py                      # Part D: section & 200-char chunkers, cosine_sim, JSON store, retrieve
│   ├── llm.py                      # Part D: MIN_SCORE, build_prompt, mock_llm, answer
│   ├── tools.py                    # Part E: get_order_details, check_delay_compensation, predict_refund_risk, search_policy
│   ├── memory.py                   # Part E: Memory (buffer, key facts, vector recall, MAX_CONTEXT_TOKENS=150)
│   └── agent.py                    # Part E: run_agent (Perceive-Reason-Act-Observe)
├── models/
│   ├── segmenter.pkl               # Part B: scaler + K-Means (K=3)
│   ├── model_v1.pkl                # Part B: untuned Logistic Regression pipeline (best CV baseline)
│   ├── model_v2.pkl                # Part B: tuned XGBoost champion
│   ├── model_registry.md           # Part B: model version registry
│   ├── ticket_tfidf_v1.pkl         # Part C: TF-IDF + Logistic Regression pipeline
│   └── ticket_mlp_v1.pt            # Part C: MiniLM + PyTorch MLP weights
├── prompts/
│   └── system_prompt.md            # Part D: static prompt sections
└── docs/
    ├── data_audit.md               # Part A: raw audit, cleaning and feature choices
    ├── eda_findings.md             # Part A: five-number summary, IQR outliers, correlations, group rates
    ├── modelling_report.md         # Part B: segments, models, CV, tuning, threshold, importance, fairness
    ├── text_report.md              # Part C: cleaning, manual TF-IDF, classifiers, error analysis
    ├── rag_report.md               # Part D: chunking, cosine check, retrieval eval, hallucination check, RAG vs FT
    ├── agent_report.md             # Part E: tools, rule table, validation, 12-turn transcript, 8 scenarios, E7
    ├── api_log.md                  # Part F: live HTTP logs, timings, batch vs real-time benchmark
    └── decisions.md                # Design decision log (D1-D25)
```

## Versions used

| Component | Version |
|---|---|
| Python | 3.13.1 |
| fastapi | 0.168.4 |
| joblib | 1.6.0 |
| nltk | 3.10.4 |
| numpy | 2.2.1 |
| pandas | 3.0.3 |
| pydantic | 2.13.5 |
| scikit-learn | 1.10.0 |
| sentence-transformers | 6.3.0 |
| torch | 2.14.1 |
| uvicorn | 0.52.4 |
| xgboost | 3.5.0 |

Generated counts match the brief's reference run: 4,080 raw order rows (80 exact duplicates, 4,000 unique orders, 1,048 distinct customers, 427 refund requests = 10.675%), 169 missing `restaurant_rating` and 195 missing `customer_age` in raw orders (165 and 189 after deduplication), 900 tickets (150 per category), and 12 policies (`P01` to `P12`).

## Results summary

All values below are copied directly from `docs/modelling_report.md`, `docs/text_report.md`, and `docs/rag_report.md`.

| Component | Model / Method | Key Metric(s) |
|---|---|---|
| Part B (champion) | `Tuned_XGBoost` (`models/model_v2.pkl`) | CV ROC AUC `0.7722`; Test ROC AUC `0.7923`; at `thr=0.5`: P `0.9474`, R `0.2118`, F1 `0.3462` (cost INR `8,055`); at `RISK_THRESHOLD=0.2`: P `0.3750`, R `0.4588`, F1 `0.4127` (cost INR `6,495`) |
| Part C (classifier 1) | TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`) | Test macro-F1 `0.9500` (train `0.9680`) |
| Part C (classifier 2, router) | MiniLM + PyTorch MLP (`models/ticket_mlp_v1.pt`) | Test macro-F1 `0.9833` (train `0.9750`) |
| Part D (retrieval) | Section + semantic (`all-MiniLM-L6-v2`) | hit@1 `10/12 (83.33%)`, hit@3 `11/12 (91.67%)` |
| Part D (retrieval) | Fixed 200-char + semantic (`all-MiniLM-L6-v2`) | hit@1 `10/12 (83.33%)`, hit@3 `11/12 (91.67%)` |
| Part D (retrieval) | Section + keyword baseline | hit@1 `5/12 (41.67%)`, hit@3 `8/12 (66.67%)` |
| Part D (retrieval) | Fixed 200-char + keyword baseline | hit@1 `5/12 (41.67%)`, hit@3 `9/12 (75.00%)` |
| Part D (guardrail) | `answer()` with `MIN_SCORE = 0.22` | In-scope right ID `10/12`, in-scope refused `0/12`, out-of-scope refused `3/3` |

## Model card

- **Intended use:** Assist Swiggy-style care managers by flagging orders at risk of refund, routing incoming care tickets into six queues, and retrieving exact policy rules (`P01`–`P12`) with citations. Designed as a local educational decision-support prototype, not an autonomous refund-rejection engine.
- **Data:** 100% **synthetic** data generated by `src/generate_data.py` (`SEED=2604`): 4,000 unique orders (1,048 customers, 10.675% refund rate), 900 tickets (150 per class), and 12 handbook policies. No real Swiggy or customer data is used.
- **Metrics:** Refund-risk champion `Tuned_XGBoost` achieves test ROC AUC `0.7923`, F1 `0.4127` at `RISK_THRESHOLD = 0.2` (recall `0.4588`, precision `0.3750`, total cost INR `6,495`). Ticket router achieves test macro-F1 `0.9833`. Policy RAG achieves `10/12` hit@1 and `3/3` out-of-scope refusals.
- **Fairness findings (Part B, `city_tier` at `RISK_THRESHOLD = 0.2`):** Metro (`n=634`, `pos=67`): predicted-risky share `0.1151`, recall `0.4328`, precision `0.3973`. Tier-2 (`n=166`, `pos=18`): predicted-risky share `0.1867`, recall `0.5556`, precision `0.3226`. Absolute gaps: demographic parity `0.0716`, recall `0.1227`, precision `0.0747` (indicative only due to 18 Tier-2 positives).
- **Known limitations:** Synthetic data obeys simplified equations and contains policy contradictions (e.g., an outlier CoD order above 2,000 INR); `RISK_THRESHOLD = 0.2` sits at the edge of the tested grid and was selected on the test set; the routing classifier was also selected on the test set; cleaning medians, IQR fences, and K-Means segmentation were computed on all rows before splitting; the API session store is in-memory and resets on restart; and `mock_llm` is deterministic and extractive, not a generative language model.
- **Human-oversight rule:** Consistent with Policy `P12`, every order flagged as high refund risk (`risk_probability >= 0.2`) or any contested delay/compensation claim must be reviewed by a human care executive before any automatic rejection or account restriction.

## Monitoring and retraining

| Signal | What to Track | Concrete Retraining Trigger |
|---|---|---|
| Refund rate drift | Rolling 14-day share of `refund_requested == 1` vs baseline `10.675%` | Shifts by more than `±2.5` percentage points (below `8.2%` or above `13.2%`) for two consecutive weeks |
| Delivery-delay distribution drift | Weekly median and 90th-percentile `delay_min` (and share `>= 30 min`) | Median `delay_min` shifts by `>= 5` minutes or Population Stability Index (PSI) `>= 0.20` vs training distribution |
| Ticket category mix & confidence | Daily share across the 6 ticket queues and share of predictions with confidence `< 0.60` | Any class share changes by `>= 10` percentage points vs the balanced `16.7%` baseline, or low-confidence tickets exceed `15%` for 7 days |
| Out-of-policy / refusal rate | Share of `/ask` policy queries falling below `MIN_SCORE = 0.22` | Refusal rate rises above `10%` of known care queries, signalling handbook updates or new complaint phrasing |

## Versioning

- **Belongs in Git:** Source code (`src/`, `app.py`), `requirements.txt`, `.gitignore`, `prompts/system_prompt.md`, `models/model_registry.md`, `README.md`, and Markdown reports (`docs/*.md`).
- **Belongs in DVC (data and model version control):** Raw and derived datasets (`data/raw/*.csv`, `data/processed/*.csv`, `data/processed/policy_chunks.json`) and binary model artifacts (`models/*.pkl`, `models/*.pt`). *(For this self-contained graded submission, these small synthetic files are committed directly on `main` so the repository works with zero external storage.)*
- **Why code alone cannot reproduce a model:** Model weights depend on both the code and the exact training data, feature distributions, library versions, and random seeds. If orders, ticket labels, or policy rules change on disk while the code stays identical, re-running training produces different splits, scaler statistics, hyperparameters, and predictions—so data and models must be versioned alongside code.

## Responsible AI checklist

| # | Item | Status | Evidence / Reason |
|---|---|---|---|
| 1 | Data representativeness | Not met | Synthetic dataset generated from fixed distributions (`src/generate_data.py`), with only 1,048 customers and no real seasonal, regional, or edge-case traffic. |
| 2 | Missing data and outliers handled | Met | Deduplication (80 rows), median imputation (`restaurant_rating=4.1`, `customer_age=41.0`), and IQR flagging (`is_high_value_order`, 410 rows) documented in `docs/data_audit.md` and `src/data.py`. |
| 3 | Bias evaluated on all groups | Not met | Part B (`docs/modelling_report.md`, B8) evaluated only `city_tier` (`Metro` vs `Tier-2`, with just 18 Tier-2 positives). Other groups (such as city, payment mode, cuisine, age, or membership tier) were not evaluated for fairness. |
| 4 | Stability under cross-validation | Met | 5-fold stratified CV (`roc_auc`) run across all three untuned baselines and both tuning searches in `src/train.py` and reported with mean ± std in `docs/modelling_report.md`. |
| 5 | Explainability | Met | L1/L2 logistic regression sparsity, RF top-10 impurity and test permutation importance (`docs/modelling_report.md`, B7), policy ID citations (`[P01]`–`[P12]`), and Thought-Action-Observation traces (`docs/agent_report.md`). |
| 6 | Privacy | Met | All data is synthetic (`src/generate_data.py`), contains zero real personal data or secrets, and IDs/raw names are excluded from model inputs (`src/train.py`, B2). |
| 7 | Human oversight for high-risk decisions | Met | Policy `P12` and the Model card above require human care-executive review before rejecting any high refund-risk order (`risk_probability >= 0.2`). |
| 8 | Continuous monitoring | Not met (plan only) | Four concrete signals and retraining triggers are documented under Monitoring and retraining above, but no live telemetry or automated retraining pipeline is deployed in this local prototype. |
