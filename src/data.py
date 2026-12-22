"""Data loading and auditing helpers for Swiggy Care Copilot (Part A)."""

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


if __name__ == "__main__":
    raw_orders = read_orders()
    audit = audit_orders(raw_orders)
    print("Shape:", audit["shape"])
    print("Duplicate rows:", audit["duplicate_rows"])
    print("\nData types:")
    print(audit["dtypes"].to_string())
    print("\nMissing counts:")
    print(audit["missing_counts"].to_string())
    print("\nNumeric describe:")
    print(audit["numeric_describe"].to_string())
