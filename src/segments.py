"""Customer segmentation with K-Means for Swiggy Care Copilot (Part B, Task B1)."""

import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]

CHOSEN_K = 3

# Fixed category list used for deterministic one-hot encoding in train.py and predict.py.
SEGMENT_NAMES = [
    "new_casual",
    "loyal_regular",
    "high_value_occasional",
]

CLUSTER_NAME_MAP = {
    0: "new_casual",
    1: "loyal_regular",
    2: "high_value_occasional",
}


def build_customer_table(orders_features_df):
    """Build one row per customer_id with the three segmentation columns."""
    cust = (
        orders_features_df[["customer_id"] + SEGMENT_FEATURES]
        .drop_duplicates(subset=["customer_id"])
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return cust


def evaluate_k_range(customer_df, k_values=range(2, 7), random_state=42):
    """Standardise customer features and compute inertia and silhouette for each K."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_df[SEGMENT_FEATURES])

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        rows.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_scaled, labels)),
            }
        )
    return pd.DataFrame(rows)


def fit_and_assign_segments(orders_features_df, chosen_k=CHOSEN_K, random_state=42):
    """Fit final scaler + K-Means on unique customers and join named segments onto orders."""
    cust = build_customer_table(orders_features_df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust[SEGMENT_FEATURES])

    km = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
    cust["cluster"] = km.fit_predict(X_scaled)

    # Map clusters deterministically by business profile (lowest tenure, highest freq, highest AOV).
    means = cust.groupby("cluster")[SEGMENT_FEATURES].mean()
    high_value_id = int(means["avg_order_value_inr"].idxmax())
    loyal_id = int(means["orders_last_90d"].idxmax())
    remaining = [int(c) for c in means.index if int(c) not in (high_value_id, loyal_id)]
    if len(remaining) != 1 or high_value_id == loyal_id:
        name_map = CLUSTER_NAME_MAP
    else:
        new_casual_id = remaining[0]
        name_map = {
            new_casual_id: "new_casual",
            loyal_id: "loyal_regular",
            high_value_id: "high_value_occasional",
        }

    cust["segment"] = cust["cluster"].map(name_map)
    customer_segments = cust[["customer_id", "segment"]].copy()

    orders_model = orders_features_df.merge(
        customer_segments, on="customer_id", how="left"
    )

    profile = (
        cust.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
        .reindex(SEGMENT_NAMES)
    )
    order_stats = (
        orders_model.groupby("segment")["refund_requested"]
        .agg(orders="count", refunds="sum", refund_rate="mean")
        .reindex(SEGMENT_NAMES)
    )
    profile["orders"] = order_stats["orders"]
    profile["refunds"] = order_stats["refunds"]
    profile["refund_rate_pct"] = order_stats["refund_rate"] * 100.0

    bundle = {
        "scaler": scaler,
        "kmeans": km,
        "k": int(chosen_k),
        "features": SEGMENT_FEATURES,
        "name_map": name_map,
        "segment_names": SEGMENT_NAMES,
    }
    return orders_model, customer_segments, profile.reset_index(), bundle


if __name__ == "__main__":
    features_path = os.path.join("data", "processed", "orders_features.csv")
    orders_features = pd.read_csv(features_path)

    cust_df = build_customer_table(orders_features)
    k_table = evaluate_k_range(cust_df)
    print("K-Means evaluation (K=2..6):")
    print(k_table.to_string(index=False))

    orders_model, cust_segments, profile_df, bundle = fit_and_assign_segments(
        orders_features, chosen_k=CHOSEN_K, random_state=42
    )

    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    os.makedirs("models", exist_ok=True)

    orders_model_path = os.path.join("data", "processed", "orders_model.csv")
    cust_seg_path = os.path.join("data", "processed", "customer_segments.csv")
    seg_model_path = os.path.join("models", "segmenter.pkl")

    orders_model.to_csv(orders_model_path, index=False)
    cust_segments.to_csv(cust_seg_path, index=False)
    joblib.dump(bundle, seg_model_path)

    print("\nSaved:", orders_model_path, orders_model.shape)
    print("Saved:", cust_seg_path, cust_segments.shape)
    print("Saved:", seg_model_path)
    print("Name map:", bundle["name_map"])
    print("\nSegment profiles (K=3):")
    print(profile_df.round(3).to_string(index=False))
