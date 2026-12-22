"""Data loading, auditing, and cleaning helpers for Swiggy Care Copilot (Part A)."""

import os
import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    """Load orders CSV as a pandas DataFrame."""
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    """Load tickets CSV as a pandas DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return raw order audit summary: shape, dtypes, missing counts, duplicates, and numeric describe."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing_counts": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": df.describe(),
    }


def clean_orders(df):
    """Clean raw orders: deduplicate, parse DD-MM-YYYY dates, impute nulls, and flag high-value IQR outliers."""
    cleaned = df.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # Median imputation is robust to skewness and preserves valid value ranges.
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    # Flag IQR outliers instead of deleting them so legitimate high-value orders remain modeled.
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned.reset_index(drop=True)


if __name__ == "__main__":
    raw_orders = read_orders()
    audit = audit_orders(raw_orders)
    print("Shape:", audit["shape"])
    print("Duplicate rows:", audit["duplicate_rows"])

    cleaned_orders = clean_orders(raw_orders)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    out_path = os.path.join("data", "processed", "orders_clean.csv")
    cleaned_orders.to_csv(out_path, index=False)

    print("\nSaved:", out_path)
    print("Cleaned shape:", cleaned_orders.shape)
    print("Total missing values:", int(cleaned_orders.isna().sum().sum()))
    print("Unique order_id:", int(cleaned_orders["order_id"].nunique()))
    print("order_date dtype:", cleaned_orders["order_date"].dtype)
    print("restaurant_rating median used:", float(raw_orders.drop_duplicates(keep="first")["restaurant_rating"].median()))
    print("customer_age median used:", float(raw_orders.drop_duplicates(keep="first")["customer_age"].median()))
    print("is_high_value_order True count:", int(cleaned_orders["is_high_value_order"].sum()))
    print("is_high_value_order refund rate:", round(float(cleaned_orders.loc[cleaned_orders["is_high_value_order"], "refund_requested"].mean()) * 100, 3), "%")
    print("non-high-value refund rate:", round(float(cleaned_orders.loc[~cleaned_orders["is_high_value_order"], "refund_requested"].mean()) * 100, 3), "%")
