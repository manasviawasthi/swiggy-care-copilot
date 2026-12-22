"""Feature engineering helpers for Swiggy Care Copilot (Part A)."""

import os
import pandas as pd

DISTANCE_EDGES = [0.0, 2.5, 5.0, 8.0, float("inf")]
DISTANCE_LABELS = ["short", "medium", "long", "very_long"]

MEMBERSHIP_ORDER = {
    "Basic": 0,
    "Silver": 1,
    "Gold": 2,
}

FIXED_ONE_HOT_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def _parse_order_date(series):
    """Parse datetime series, DD-MM-YYYY strings, or YYYY-MM-DD CSV round-trip strings."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype(str).str.strip()
    if text.str.match(r"^\d{2}-\d{2}-\d{4}$").all():
        return pd.to_datetime(text, format="%d-%m-%Y")
    if text.str.match(r"^\d{4}-\d{2}-\d{2}").all():
        return pd.to_datetime(text, format="%Y-%m-%d")
    parsed = pd.to_datetime(text, format="%d-%m-%Y", errors="coerce")
    iso_mask = parsed.isna()
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(text.loc[iso_mask], format="%Y-%m-%d")
    return parsed


def build_features(df):
    """Build unscaled order-level model features from cleaned orders."""
    out = df.copy()
    dt = _parse_order_date(out["order_date"])

    out["order_month"] = dt.dt.month.astype(int)
    out["order_dayofweek"] = dt.dt.dayofweek.astype(int)
    out["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(
        out["delivery_distance_km"],
        bins=DISTANCE_EDGES,
        labels=DISTANCE_LABELS,
        right=True,
        include_lowest=True,
    )

    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)
    if out["membership_level_code"].isna().any():
        bad = sorted(out.loc[out["membership_level_code"].isna(), "membership_level"].astype(str).unique())
        raise ValueError(f"Unknown membership_level values: {bad}")
    out["membership_level_code"] = out["membership_level_code"].astype(int)

    nominal_cols = list(FIXED_ONE_HOT_CATEGORIES.keys())
    for col, categories in FIXED_ONE_HOT_CATEGORIES.items():
        out[col] = pd.Categorical(out[col], categories=categories)

    dummies = pd.get_dummies(out[nominal_cols], prefix=nominal_cols, dtype=int)
    out = pd.concat([out.drop(columns=nominal_cols), dummies], axis=1)

    return out


if __name__ == "__main__":
    clean_path = os.path.join("data", "processed", "orders_clean.csv")
    cleaned = pd.read_csv(clean_path)
    featured = build_features(cleaned)

    out_path = os.path.join("data", "processed", "orders_features.csv")
    featured.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("Features shape:", featured.shape)
    print("Missing distance_band:", int(featured["distance_band"].isna().sum()))
    print("Total missing values:", int(featured.isna().sum().sum()))
    print("distance_band counts:")
    print(featured["distance_band"].value_counts(sort=False).to_string())
    print("membership_level_code mapping counts:")
    print(
        pd.crosstab(featured["membership_level"], featured["membership_level_code"]).to_string()
    )
    print("Columns:", list(featured.columns))
