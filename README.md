# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is a local, Python-based care operations system built across six connected Parts (A to F) on synthetic food-delivery data: order preparation and feature engineering, refund-risk prediction, ticket text classification, policy retrieval with a deterministic mock LLM, a tool-using agent with memory, and a FastAPI service.

This repository currently implements **Part A** (repository foundation, synthetic data generation, raw data audit, exploratory data analysis, cleaning, and unscaled feature engineering). All monetary values are stated in INR.

## Setup

Install Python 3.13 (or compatible Python 3) and install the pinned dependencies from the repository root:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

No paid service, API key, cloud account, or external network call is required for Part A.

## How to reproduce

Run the following commands in order from the repository root to regenerate every Part A output:

```text
python src/generate_data.py
python src/data.py
python src/features.py
```

Outputs created in order:

1. `data/raw/orders.csv`, `data/raw/tickets.csv`, `data/raw/policies.md`
2. `data/processed/orders_clean.csv`
3. `data/processed/orders_features.csv`

## Repository layout

```text
<repo>/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (never edited)
│   └── processed/                  # orders_clean.csv, orders_features.csv
├── notebooks/                      # optional exploration (no image outputs)
├── src/
│   ├── generate_data.py            # synthetic data generator, unchanged (SEED=2604)
│   ├── data.py                     # Part A: read_orders, read_tickets, audit_orders, clean_orders
│   └── features.py                 # Part A: build_features
├── models/                         # reserved for Parts B and C
├── prompts/                        # reserved for Part D
└── docs/
    ├── data_audit.md               # Part A: raw audit, cleaning and feature choices
    ├── eda_findings.md             # Part A: five-number summary, IQR outliers, correlations, group rates
    └── decisions.md                # Design decision log
```

(Planned modules for Parts B to F will be added at the exact paths specified in the brief.)

## Versions used

| Component | Version |
|---|---|
| Python | 3.13.1 |
| numpy | 2.2.1 |
| pandas | 3.0.3 |

Generated counts match the brief's reference run: 4,080 raw order rows (80 exact duplicates, 4,000 unique orders, 1,048 distinct customers, 427 refund requests = 10.675%), 169 missing `restaurant_rating` and 195 missing `customer_age` in raw orders (165 and 189 after deduplication), 900 tickets (150 per category), and 12 policies (`P01` to `P12`).
