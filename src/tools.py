"""Plain Python agent tools for Swiggy Care Copilot (Part E, Task E1)."""

import os
import re
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
VALID_ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


def _validate_order_id(order_id):
    """Return normalized order ID string or an error dictionary."""
    if not isinstance(order_id, str):
        return None, {"error": f"Malformed order ID {order_id!r}. Expected 'ORD' followed by exactly 6 digits."}
    oid = order_id.strip()
    if not VALID_ORDER_ID_RE.fullmatch(oid):
        return None, {"error": f"Malformed order ID {oid!r}. Expected 'ORD' followed by exactly 6 digits."}
    return oid, None


def _lookup_order_row(order_id, orders_path=ORDERS_CLEAN_PATH):
    """Look up a single cleaned order row as a dict, returning (row_dict, error_dict)."""
    oid, err = _validate_order_id(order_id)
    if err is not None:
        return None, err

    try:
        df = pd.read_csv(orders_path)
    except Exception as exc:
        return None, {"error": f"Could not read orders file: {exc}"}

    matches = df[df["order_id"] == oid]
    if matches.empty:
        return None, {"error": f"Order {oid} was not found."}
    return matches.iloc[0].to_dict(), None


def get_order_details(order_id):
    """Look up a cleaned order by ID in data/processed/orders_clean.csv.

    Returns a dictionary with keys: order_id, city, payment_mode, promised_eta_min,
    actual_delivery_min, delay_min (actual minus promised), order_value_inr,
    and membership_level. Returns {"error": ...} for malformed or unknown IDs.
    """
    row, err = _lookup_order_row(order_id)
    if err is not None:
        return err

    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id):
    """Compute late-delivery compensation under policy P01.

    Policy P01: delay >= 60 min gives INR 100; delay >= 30 min gives INR 50;
    otherwise INR 0.

    Returns a dictionary with keys: delay_min, compensation_inr, and policy_id ("P01").
    Returns {"error": ...} for malformed or unknown order IDs.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay_min = int(details["delay_min"])
    if delay_min >= 60:
        compensation_inr = 100
    elif delay_min >= 30:
        compensation_inr = 50
    else:
        compensation_inr = 0

    return {
        "delay_min": delay_min,
        "compensation_inr": compensation_inr,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id):
    """Predict refund probability for a cleaned order using models/model_v2.pkl.

    Returns a dictionary with keys: risk_probability (float) and is_high_risk (bool,
    True when probability >= RISK_THRESHOLD). Returns {"error": ...} for malformed
    IDs, unknown orders, or unknown customer_id (Decision D2).
    """
    row, err = _lookup_order_row(order_id)
    if err is not None:
        return err

    row.pop("refund_requested", None)
    try:
        prob = predict_one(row, version="v2")
    except ValueError as exc:
        return {"error": str(exc)}
    except Exception as exc:
        return {"error": f"Failed to predict refund risk: {exc}"}

    return {
        "risk_probability": float(prob),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query):
    """Retrieve the top 3 care policy chunks for a query via Part D retrieval.

    Returns a dictionary with key: results (list of up to 3 dicts, each holding
    id, text, and score in descending cosine-similarity order).
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "Query must be a non-empty string."}
    try:
        results = retrieve(query.strip(), k=3)
    except Exception as exc:
        return {"error": f"Policy search failed: {exc}"}
    return {"results": results}
