"""Refund-risk prediction interface for single orders and batches (Parts B and F)."""

import os
import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.train import prepare_model_matrix

RISK_THRESHOLD = 0.2

MODEL_FILES = {
    "v1": os.path.join("models", "model_v1.pkl"),
    "v2": os.path.join("models", "model_v2.pkl"),
}
SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")


def load_model(version="v2"):
    """Load serialized refund-risk model ('v1' or 'v2') from models/."""
    if version not in MODEL_FILES:
        raise ValueError(
            f"Unknown model version {version!r}. Expected one of {sorted(MODEL_FILES)}."
        )
    path = MODEL_FILES[version]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def _load_segment_map(segments_path=SEGMENTS_PATH):
    """Load customer_id -> segment lookup dictionary from CSV."""
    seg_df = pd.read_csv(segments_path)
    return dict(zip(seg_df["customer_id"], seg_df["segment"]))


def _attach_segments_or_raise(df, seg_map):
    """Attach segment by customer_id or raise a clear ValueError for unknown IDs (D2)."""
    if "customer_id" not in df.columns:
        raise ValueError("Missing required field 'customer_id'.")
    seg = df["customer_id"].map(seg_map)
    missing_mask = seg.isna()
    if missing_mask.any():
        unknown = sorted(df.loc[missing_mask, "customer_id"].astype(str).unique())
        sample = ", ".join(unknown[:5])
        raise ValueError(
            f"Unknown customer_id not found in customer_segments.csv: {sample}"
        )
    out = df.copy()
    out["segment"] = seg
    return out


def _align_features(X, model):
    """Align numeric feature matrix to the exact training column order."""
    expected = list(getattr(model, "feature_names_in_", X.columns))
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise ValueError(f"Missing expected model feature columns: {missing}")
    return X[expected].astype(np.float64)


def predict_one(order_dict, version="v2", model=None, seg_map=None):
    """Predict refund probability for one cleaned-order dict (incl. customer_id, no target)."""
    if not isinstance(order_dict, dict):
        raise TypeError("order_dict must be a dictionary of cleaned-order fields.")
    if model is None:
        model = load_model(version)
    if seg_map is None:
        seg_map = _load_segment_map()

    row_df = pd.DataFrame([order_dict])
    if "refund_requested" in row_df.columns:
        row_df = row_df.drop(columns=["refund_requested"])

    featured = build_features(row_df)
    featured = _attach_segments_or_raise(featured, seg_map)
    X = prepare_model_matrix(featured)
    X = _align_features(X, model)

    prob = float(model.predict_proba(X)[0, 1])
    return prob


def predict_batch(input_csv, output_csv, version="v2", model=None, seg_map=None):
    """Predict refund probabilities and high-risk flags for a CSV of cleaned orders.

    Writes output_csv with risk_probability and is_high_risk columns, and returns
    a DataFrame containing those predictions in memory.
    """
    if model is None:
        model = load_model(version)
    if seg_map is None:
        seg_map = _load_segment_map()

    df = pd.read_csv(input_csv)
    featured = build_features(df)
    featured = _attach_segments_or_raise(featured, seg_map)
    X = prepare_model_matrix(featured)
    X = _align_features(X, model)

    probs = model.predict_proba(X)[:, 1].astype(np.float64)
    flags = probs >= RISK_THRESHOLD

    result = pd.DataFrame(
        {
            "order_id": df["order_id"] if "order_id" in df.columns else np.arange(len(df)),
            "customer_id": df["customer_id"],
            "risk_probability": probs,
            "is_high_risk": flags,
        }
    )
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result
