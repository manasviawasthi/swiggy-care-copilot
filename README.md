# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is a local, Python-based care operations system built across six connected Parts (A to F) on synthetic food-delivery data: order preparation and feature engineering, refund-risk prediction, ticket text classification, policy retrieval with a deterministic mock LLM, a tool-using agent with memory, and a FastAPI service.

This repository currently implements **Parts A to D** (data audit, cleaning and feature engineering; customer segmentation and refund-risk modelling; ticket text classification; policy retrieval and grounded answers via a deterministic mock LLM). All monetary values are stated in INR.

## Setup

Install Python 3.13 (or compatible Python 3) and install the pinned dependencies from the repository root:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

No paid service, API key, or cloud account is required. The first run of `python -m src.text` downloads the free `all-MiniLM-L6-v2` sentence-embedding model once into the local cache; subsequent runs load it from cache offline.

## How to reproduce

Run the following commands in order from the repository root to regenerate every file from Parts A to D:

```text
python -m src.generate_data
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.llm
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

(`src/predict.py` is imported by Parts E and F for `load_model`, `predict_one`, and `predict_batch`.)

## Repository layout

```text
<repo>/
├── README.md
├── requirements.txt
├── .gitignore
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
│   └── llm.py                      # Part D: MIN_SCORE, build_prompt, mock_llm, answer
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
    └── decisions.md                # Design decision log (D1-D19)
```

(Modules for Parts E and F will be added at the exact paths specified in the brief.)

## Versions used

| Component | Version |
|---|---|
| Python | 3.13.1 |
| joblib | 1.6.0 |
| nltk | 3.10.4 |
| numpy | 2.2.1 |
| pandas | 3.0.3 |
| scikit-learn | 1.10.0 |
| sentence-transformers | 6.3.0 |
| torch | 2.14.1 |
| xgboost | 3.5.0 |

Generated counts match the brief's reference run: 4,080 raw order rows (80 exact duplicates, 4,000 unique orders, 1,048 distinct customers, 427 refund requests = 10.675%), 169 missing `restaurant_rating` and 195 missing `customer_age` in raw orders (165 and 189 after deduplication), 900 tickets (150 per category), and 12 policies (`P01` to `P12`).
