"""Train, tune, evaluate, and version refund-risk models (Part B, Tasks B2-B9)."""

import os
from datetime import date
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import DISTANCE_LABELS
from src.segments import SEGMENT_NAMES

TARGET_COL = "refund_requested"
DROP_COLS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    TARGET_COL,
]
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
FP_COST_INR = 15
FN_COST_INR = 120
SCORING_METRIC = "roc_auc"
RANDOM_STATE = 42


def prepare_model_matrix(df):
    """Build deterministic numeric feature matrix from featured orders with segment attached.

    Fixed category lists for both distance_band and segment guarantee identical columns
    for batch training, predict_batch, and single-order predict_one.
    """
    out = df.copy()

    if "is_high_value_order" in out.columns:
        out["is_high_value_order"] = out["is_high_value_order"].astype(int)

    out["distance_band"] = pd.Categorical(
        out["distance_band"], categories=DISTANCE_LABELS
    )
    out["segment"] = pd.Categorical(out["segment"], categories=SEGMENT_NAMES)

    dist_dummies = pd.get_dummies(out["distance_band"], prefix="distance_band", dtype=int)
    seg_dummies = pd.get_dummies(out["segment"], prefix="segment", dtype=int)

    cols_to_drop = [c for c in DROP_COLS + ["distance_band", "segment"] if c in out.columns]
    base = out.drop(columns=cols_to_drop)
    X = pd.concat([base, dist_dummies, seg_dummies], axis=1)
    return X


def eval_binary(y_true, y_prob, threshold=0.5):
    """Compute confusion counts and standard binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def main():
    data_path = os.path.join("data", "processed", "orders_model.csv")
    df = pd.read_csv(data_path)
    X = prepare_model_matrix(df)
    y = df[TARGET_COL].astype(int)
    city_tier = np.where(df["city_tier_Metro"] == 1, "Metro", "Tier-2")

    # ------------------------------------------------------------ B2: Split
    X_train, X_test, y_train, y_test, tier_train, tier_test = train_test_split(
        X, y, city_tier, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print("=== B2: SPLIT ===")
    print("Feature matrix shape:", X.shape)
    print("Feature columns:", list(X.columns))
    print(
        f"Train shape: {X_train.shape} | class 0: {int((y_train == 0).sum())} "
        f"| class 1: {int((y_train == 1).sum())} ({y_train.mean() * 100:.3f}%)"
    )
    print(
        f"Test shape:  {X_test.shape} | class 0: {int((y_test == 0).sum())} "
        f"| class 1: {int((y_test == 1).sum())} ({y_test.mean() * 100:.3f}%)"
    )

    # ------------------------------------------------------------ B3 & B4: Baselines & CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    always_zero_acc = accuracy_score(y_test, np.zeros_like(y_test))
    print("\n=== B3: ALWAYS-NO-REFUND BASELINE ===")
    print(f"Always 'no refund' test accuracy: {always_zero_acc:.4f} ({always_zero_acc * 100:.2f}%)")

    baselines = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    print("\n=== B3 & B4: UNTUNED BASELINES & 5-FOLD CV (ROC AUC) ===")
    baseline_results = {}
    fitted_baselines = {}
    for name, est in baselines.items():
        cv_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring=SCORING_METRIC, n_jobs=-1)
        est.fit(X_train, y_train)
        fitted_baselines[name] = est

        train_prob = est.predict_proba(X_train)[:, 1]
        test_prob = est.predict_proba(X_test)[:, 1]
        train_auc = float(roc_auc_score(y_train, train_prob))
        tm = eval_binary(y_test, test_prob, threshold=0.5)

        baseline_results[name] = {
            **tm,
            "train_roc_auc": train_auc,
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "gap": train_auc - float(cv_scores.mean()),
        }
        print(
            f"{name}: test_P={tm['precision']:.4f} test_R={tm['recall']:.4f} "
            f"test_F1={tm['f1']:.4f} test_AUC={tm['roc_auc']:.4f} | "
            f"train_AUC={train_auc:.4f} cv_AUC={cv_scores.mean():.4f}+/-{cv_scores.std():.4f} "
            f"gap={train_auc - cv_scores.mean():.4f} | "
            f"CM=[TN={tm['tn']}, FP={tm['fp']}, FN={tm['fn']}, TP={tm['tp']}]"
        )

    best_baseline_name = max(baseline_results, key=lambda k: baseline_results[k]["cv_mean"])
    v1_model = fitted_baselines[best_baseline_name]
    print(f"Best untuned baseline (by CV {SCORING_METRIC}): {best_baseline_name} ({baseline_results[best_baseline_name]['cv_mean']:.4f})")

    # ------------------------------------------------------------ B5: Tuning
    print("\n=== B5: HYPERPARAMETER TUNING (5-FOLD CV, SCORING=roc_auc) ===")
    rf_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 10],
        "min_samples_leaf": [2, 5, 10],
    }
    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=rf_grid,
        scoring=SCORING_METRIC,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_tuned_tm = eval_binary(y_test, rf_search.best_estimator_.predict_proba(X_test)[:, 1], 0.5)
    print(
        f"RF GridSearchCV combos={len(rf_search.cv_results_['params'])} "
        f"best_cv_AUC={rf_search.best_score_:.4f} best_params={rf_search.best_params_}"
    )
    print(
        f"RF tuned test: P={rf_tuned_tm['precision']:.4f} R={rf_tuned_tm['recall']:.4f} "
        f"F1={rf_tuned_tm['f1']:.4f} AUC={rf_tuned_tm['roc_auc']:.4f}"
    )

    xgb_dist = {
        "n_estimators": [80, 120, 160, 220, 300],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.12],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 8],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=xgb_dist,
        n_iter=20,
        scoring=SCORING_METRIC,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    xgb_tuned_tm = eval_binary(y_test, xgb_search.best_estimator_.predict_proba(X_test)[:, 1], 0.5)
    print(
        f"XGB RandomizedSearchCV n_iter={len(xgb_search.cv_results_['params'])} "
        f"best_cv_AUC={xgb_search.best_score_:.4f} best_params={xgb_search.best_params_}"
    )
    print(
        f"XGB tuned test: P={xgb_tuned_tm['precision']:.4f} R={xgb_tuned_tm['recall']:.4f} "
        f"F1={xgb_tuned_tm['f1']:.4f} AUC={xgb_tuned_tm['roc_auc']:.4f}"
    )

    tuned_candidates = {
        "Tuned_RandomForest": (float(rf_search.best_score_), rf_search.best_estimator_, rf_tuned_tm, rf_search.best_params_),
        "Tuned_XGBoost": (float(xgb_search.best_score_), xgb_search.best_estimator_, xgb_tuned_tm, xgb_search.best_params_),
    }
    champion_name = max(tuned_candidates, key=lambda k: tuned_candidates[k][0])
    champ_cv, champ_model, champ_tm_05, champ_params = tuned_candidates[champion_name]
    print(f"Champion (by CV {SCORING_METRIC}): {champion_name} (cv_AUC={champ_cv:.4f}, test_AUC={champ_tm_05['roc_auc']:.4f})")

    # ------------------------------------------------------------ B6: Threshold vs Cost
    print("\n=== B6: THRESHOLD-COST TABLE (TEST SET, CHAMPION) ===")
    champ_prob_test = champ_model.predict_proba(X_test)[:, 1]
    best_thr = None
    best_cost = None
    for thr in THRESHOLDS:
        tm = eval_binary(y_test, champ_prob_test, threshold=thr)
        cost = tm["fp"] * FP_COST_INR + tm["fn"] * FN_COST_INR
        print(
            f"thr={thr:.1f}: TN={tm['tn']} FP={tm['fp']} FN={tm['fn']} TP={tm['tp']} "
            f"P={tm['precision']:.4f} R={tm['recall']:.4f} F1={tm['f1']:.4f} cost_INR={cost}"
        )
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_thr = thr
    print(f"Cheapest RISK_THRESHOLD: {best_thr} (total test cost = INR {best_cost})")

    # ------------------------------------------------------------ B7: Regularization & Importance
    print("\n=== B7: L2 VS L1 LOGISTIC REGRESSION (solver=saga, alpha=1.0) ===")
    lr_l2 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(l1_ratio=0.0, alpha=1.0, solver="saga", max_iter=3000, random_state=RANDOM_STATE)),
        ]
    ).fit(X_train, y_train)
    lr_l1 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(l1_ratio=1.0, alpha=1.0, solver="saga", max_iter=3000, random_state=RANDOM_STATE)),
        ]
    ).fit(X_train, y_train)
    coef_l2 = lr_l2.named_steps["clf"].coef_[0]
    coef_l1 = lr_l1.named_steps["clf"].coef_[0]
    zero_l2 = [c for c, v in zip(X.columns, coef_l2) if v == 0.0]
    zero_l1 = [c for c, v in zip(X.columns, coef_l1) if v == 0.0]
    print(f"L2 exact-zero count: {len(zero_l2)} / {len(X.columns)}")
    print(f"L1 exact-zero count: {len(zero_l1)} / {len(X.columns)}")
    print(f"L1 removed features: {zero_l1}")

    rf_base = fitted_baselines["RandomForest"]
    print(f"\n=== B7: RANDOM FOREST OOB SCORE & FEATURE IMPORTANCE ===")
    print(f"RF OOB score (accuracy): {rf_base.oob_score_:.4f}")
    imp_s = pd.Series(rf_base.feature_importances_, index=X.columns).sort_values(ascending=False)
    top10 = imp_s.head(10)
    print("Top-10 RF impurity importances:")
    for feat, val in top10.items():
        print(f"  {feat}: {val:.4f}")

    perm = permutation_importance(
        rf_base,
        X_test,
        y_test,
        scoring=SCORING_METRIC,
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_mean = pd.Series(perm.importances_mean, index=X.columns)
    perm_std = pd.Series(perm.importances_std, index=X.columns)
    print("Test permutation importance (scoring=roc_auc, n_repeats=15) for the same top-10:")
    for feat in top10.index:
        print(f"  {feat}: mean={perm_mean[feat]:.5f} std={perm_std[feat]:.5f}")

    # ------------------------------------------------------------ B8: Fairness Check
    print(f"\n=== B8: FAIRNESS CHECK (TEST SET, CHAMPION AT THRESHOLD={best_thr}) ===")
    y_pred_thr = (champ_prob_test >= best_thr).astype(int)
    grp_stats = {}
    for g in ["Metro", "Tier-2"]:
        mask = tier_test == g
        yt = y_test.to_numpy()[mask]
        yp = y_pred_thr[mask]
        n = int(mask.sum())
        pos = int(yt.sum())
        dp = float(yp.mean())
        rec = float(recall_score(yt, yp, zero_division=0))
        prec = float(precision_score(yt, yp, zero_division=0))
        grp_stats[g] = {"n": n, "pos": pos, "dp": dp, "recall": rec, "precision": prec}
        print(f"{g}: n={n} pos={pos} pred_risky_share={dp:.4f} recall={rec:.4f} precision={prec:.4f}")
    print(
        f"Abs gaps |Metro - Tier-2|: "
        f"dp_gap={abs(grp_stats['Metro']['dp'] - grp_stats['Tier-2']['dp']):.4f} "
        f"recall_gap={abs(grp_stats['Metro']['recall'] - grp_stats['Tier-2']['recall']):.4f} "
        f"precision_gap={abs(grp_stats['Metro']['precision'] - grp_stats['Tier-2']['precision']):.4f}"
    )

    # ------------------------------------------------------------ B9: Versioning & Registry
    os.makedirs("models", exist_ok=True)
    v1_path = os.path.join("models", "model_v1.pkl")
    v2_path = os.path.join("models", "model_v2.pkl")
    joblib.dump(v1_model, v1_path)
    joblib.dump(champ_model, v2_path)

    today = date.today().isoformat()
    v1_tm = baseline_results[best_baseline_name]
    v2_tm_thr = eval_binary(y_test, champ_prob_test, threshold=best_thr)

    v1_params = (
        "max_iter=2000, StandardScaler (Pipeline)"
        if best_baseline_name == "LogisticRegression"
        else "n_estimators=200, oob_score=True, random_state=42"
        if best_baseline_name == "RandomForest"
        else "n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8"
    )
    v2_params = ", ".join(f"{k}={v}" for k, v in champ_params.items())

    registry = f"""# Model Registry

| File name | Training data file | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|
| `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_baseline_name} (untuned baseline, best CV) | {v1_params} | {v1_tm['roc_auc']:.4f} | {v1_tm['f1']:.4f} (thr=0.5) | {today} |
| `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} (champion, best CV) | {v2_params} | {champ_tm_05['roc_auc']:.4f} | {champ_tm_05['f1']:.4f} (thr=0.5) / {v2_tm_thr['f1']:.4f} (thr={best_thr}) | {today} |
"""
    reg_path = os.path.join("models", "model_registry.md")
    with open(reg_path, "w", encoding="utf-8") as f:
        f.write(registry)

    print(f"\nSaved: {v1_path}, {v2_path}, {reg_path}")
    print(f"model_v2 test F1 at RISK_THRESHOLD={best_thr}: {v2_tm_thr['f1']:.4f}")


if __name__ == "__main__":
    main()
