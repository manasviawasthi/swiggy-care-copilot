# Modelling Report (Part B)

All numbers below come directly from `python src/segments.py`, `python -m src.train`, and `src/predict.py` on `data/processed/orders_model.csv` (4,000 unique orders, 1,048 distinct customers, `random_state=42`). Monetary values are in INR.

## B1: Customer Segmentation (`src/segments.py`)

Customer-level table has 1,048 rows (`orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days`; max unique values per `customer_id` is 1 for all three columns). Features were standardised with `StandardScaler` before running K-Means (`random_state=42`, `n_init=10`).

### Inertia and Silhouette for K = 2 to 6

| K | Inertia | Silhouette Score |
|---|---|---|
| 2 | 1473.633819 | 0.533694 |
| 3 | 465.906147 | 0.700049 |
| 4 | 362.447989 | 0.582470 |
| 5 | 305.233051 | 0.577652 |
| 6 | 260.350468 | 0.491857 |

**Choice of K = 3:** Inertia drops sharply from K=2 (1473.63) to K=3 (465.91), a reduction of 1007.73, whereas K=4 only lowers inertia by 103.46 more. Silhouette also peaks strongly at K=3 (0.7000) and falls sharply to 0.5825 at K=4 and lower thereafter. Both metrics clearly agree that three distinct customer segments fit this customer base cleanly.

### Segment Profile Table (K = 3)

| Segment | Customers | Mean `orders_last_90d` | Mean `avg_order_value_inr` | Mean `customer_tenure_days` | Orders | Refunds | Order Refund Rate (%) |
|---|---|---|---|---|---|---|---|
| `new_casual` | 366 | 2.221 | 325.948 | 60.986 | 675 | 77 | 11.407 |
| `loyal_regular` | 412 | 14.005 | 278.585 | 704.573 | 2605 | 258 | 9.904 |
| `high_value_occasional` | 270 | 5.122 | 740.004 | 510.993 | 720 | 92 | 12.778 |

Saved to `data/processed/orders_model.csv` (4000, 41), `data/processed/customer_segments.csv` (1048, 2), and `models/segmenter.pkl`.

## B2: Stratified Train/Test Split

Split on `refund_requested` (`test_size=0.2`, `random_state=42`, stratified). `segment` and `distance_band` are one-hot encoded with fixed category lists; `order_id`, `customer_id`, `order_date`, `city`, `membership_level`, and `refund_requested` are excluded from model inputs (40 numeric features total).

| Split | Total Rows | Class 0 (No Refund) | Class 1 (Refund) | Refund Rate (%) |
|---|---|---|---|---|
| Train | 3,200 | 2,858 | 342 | 10.688 |
| Test | 800 | 715 | 85 | 10.625 |

## B3 & B4: Baselines, Ensembles, and 5-Fold Cross-Validation

**Always-"no refund" baseline test accuracy:** `0.8938` (89.38%). Accuracy is a poor metric here because only 10.625% of test orders end in a refund, so a useless model that always predicts `0` scores nearly 90% accuracy. That model catches zero actual refunds (0% recall) and provides zero operational value to care managers.

**Logistic Regression confusion matrix (test set, threshold = 0.5, scaler fitted on train only inside a `Pipeline`):**

| Actual \ Predicted | 0 (No Refund) | 1 (Refund) |
|---|---|---|
| 0 (No Refund) | 713 | 2 |
| 1 (Refund) | 67 | 18 |

**All three untuned baselines (test set at threshold = 0.5, plus 5-fold stratified CV `roc_auc` on train):**

| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | Train ROC AUC | CV ROC AUC (Mean ± Std) | Train − CV Gap | Overfitting Assessment |
|---|---|---|---|---|---|---|---|---|
| `LogisticRegression` | 0.9000 | 0.2118 | 0.3429 | 0.7919 | 0.7889 | 0.7646 ± 0.0265 | 0.0244 | Minimal gap (0.0244); generalizes well without overfitting. |
| `RandomForest` (`oob_score=True`) | 0.9412 | 0.1882 | 0.3137 | 0.7469 | 1.0000 | 0.7405 ± 0.0238 | 0.2595 | Severe overfitting: memorizes train (1.0000) with a 0.2595 drop to CV. |
| `XGBoost` | 0.7826 | 0.2118 | 0.3333 | 0.7617 | 0.9680 | 0.7456 ± 0.0114 | 0.2224 | Strong overfitting: large 0.2224 gap between train and CV ROC AUC. |

**Best untuned baseline (by CV `roc_auc`, saved as `models/model_v1.pkl`):** `LogisticRegression` (CV ROC AUC = 0.7646).

## B5: Hyperparameter Tuning

**Scoring metric chosen:** `roc_auc` (used consistently across CV, `GridSearchCV`, `RandomizedSearchCV`, champion selection, and permutation importance). Accuracy fails under the 10.675% minority rate, whereas `roc_auc` evaluates ranking quality across all probability thresholds independent of class prevalence and prepares probabilities for cost-sensitive threshold selection in B6.

| Search | Combinations Tried | Best 5-Fold CV ROC AUC | Best Parameters | Test Precision (0.5) | Test Recall (0.5) | Test F1 (0.5) | Test ROC AUC |
|---|---|---|---|---|---|---|---|
| RF `GridSearchCV` | 27 | 0.7626 | `{'max_depth': 4, 'min_samples_leaf': 10, 'n_estimators': 300}` | 1.0000 | 0.1765 | 0.3000 | 0.7823 |
| XGB `RandomizedSearchCV` (`n_iter=20`) | 20 | 0.7722 | `{'subsample': 0.6, 'reg_lambda': 2.0, 'n_estimators': 300, 'min_child_weight': 5, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.6}` | 0.9474 | 0.2118 | 0.3462 | 0.7923 |

**Champion (chosen by CV `roc_auc`, not test score; saved as `models/model_v2.pkl`):** `Tuned_XGBoost` (CV ROC AUC = 0.7722 vs 0.7626 for tuned RF and 0.7646 for untuned Logistic Regression).

## B6: Decision Threshold and Cost Analysis (Test Set)

Cost model: false positive (FP) = INR 15 (proactive check), false negative (FN) = INR 120 (unprevented refund). Total cost = `15 * FP + 120 * FN`.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 650 | 65 | 46 | 39 | 0.3750 | 0.4588 | 0.4127 | 6,495 |
| 0.3 | 697 | 18 | 58 | 27 | 0.6000 | 0.3176 | 0.4154 | 7,230 |
| 0.4 | 712 | 3 | 66 | 19 | 0.8636 | 0.2235 | 0.3551 | 7,965 |
| 0.5 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | 8,055 |

**Chosen `RISK_THRESHOLD`:** `0.2` (saved in `src/predict.py`), giving the lowest test-set cost of INR 6,495. **Limitation:** This threshold was selected on the test set, so the reported cost and F1 at 0.2 are slightly optimistic and should be re-validated on a separate validation set or out-of-time orders before production use. The cheapest threshold (0.2) is also the lowest one tested, so a lower value might cost less; the brief limits the table to four thresholds.

## B7: Regularization and Feature Importance

### L2 vs L1 Logistic Regression (`scikit-learn 1.10.0`, `solver="saga"`, `alpha=1.0`, `max_iter=3000`)

(Note: `scikit-learn 1.10.0` removed the `penalty` argument and deprecated `liblinear` for L1; `l1_ratio=0.0` selects L2 and `l1_ratio=1.0` selects L1.)

| Regularization | Exact-Zero Coefficients | Total Features |
|---|---|---|
| L2 (`l1_ratio=0.0`) | 0 | 40 |
| L1 (`l1_ratio=1.0`) | 10 | 40 |

Features removed (exact zero) by L1: `promised_eta_min`, `delay_ratio`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `distance_band_medium`, `segment_loyal_regular`, `segment_high_value_occasional`.

### Random Forest OOB Score, Impurity Importance, and Test Permutation Importance

- **Untuned Random Forest OOB score (accuracy):** `0.9047` (inflated partly by the 89.3% majority class).
- Top-10 features by RF impurity importance, paired with test-set permutation importance (`scoring="roc_auc"`, `n_repeats=15`, `random_state=42`; reporting only):

| Rank | Feature | Impurity Importance | Permutation Mean (`roc_auc`) | Permutation Std | Signal Assessment |
|---|---|---|---|---|---|
| 1 | `delay_ratio` | 0.1109 | 0.04311 | 0.01545 | Real signal |
| 2 | `delay_min` | 0.0986 | 0.03437 | 0.01700 | Real signal |
| 3 | `actual_delivery_min` | 0.0907 | 0.01313 | 0.00856 | Real signal |
| 4 | `value_per_item` | 0.0558 | 0.00296 | 0.00779 | No real signal (smaller than std) |
| 5 | `avg_order_value_inr` | 0.0540 | -0.00027 | 0.00595 | No real signal (negative mean) |
| 6 | `order_value_inr` | 0.0532 | 0.00371 | 0.00805 | No real signal (smaller than std) |
| 7 | `customer_tenure_days` | 0.0513 | 0.00777 | 0.00528 | Weak positive signal |
| 8 | `restaurant_rating` | 0.0509 | 0.02495 | 0.01153 | Real signal |
| 9 | `delivery_distance_km` | 0.0501 | 0.00057 | 0.00790 | No real signal (near zero, < std) |
| 10 | `promised_eta_min` | 0.0450 | -0.00290 | 0.00931 | No real signal (negative mean) |

**Business check (2 sentences):** The top three impurity features (`delay_ratio`, `delay_min`, `actual_delivery_min`) and `restaurant_rating` make strong business sense because late deliveries and poor restaurant ratings directly drive customer refund requests. However, continuous price/distance columns (`value_per_item`, `avg_order_value_inr`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`) are ranked highly by impurity despite carrying no real signal on permutation importance (`mean <= 0` or well within one standard deviation of zero).

## B8: Fairness Check (`city_tier`, Champion at `RISK_THRESHOLD = 0.2`)

| Group | Test Sample Size (`n`) | Positives | Predicted-Risky Share (DP) | Recall | Precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.1151 | 0.4328 | 0.3973 |
| Tier-2 | 166 | 18 | 0.1867 | 0.5556 | 0.3226 |
| **Absolute Gap** | — | — | **0.0716** | **0.1227** | **0.0747** |

Because Tier-2 has only 18 positive test orders, these gaps are **indicative only**. The demographic parity gap (0.0716) is modest and reflects Tier-2's higher true refund rate (13.097% vs 10.053% in EDA due to longer delivery delays), while the recall gap (0.1227) and precision gap (0.0747) are noticeable enough that I treat the equalized-odds gap as **borderline / not fully acceptable** without monitoring. **Concrete mitigation:** collect more Tier-2 orders (or apply group-calibrated thresholds / post-processing) so proactive checks do not disproportionately flag lower-precision Tier-2 orders while maintaining recall parity.

## B9: Versioning and Prediction Parity (`src/predict.py`)

- `models/model_v1.pkl`: untuned `LogisticRegression` pipeline (best untuned CV `roc_auc` = 0.7646).
- `models/model_v2.pkl`: `Tuned_XGBoost` champion (best tuned CV `roc_auc` = 0.7722).
- `models/model_registry.md`: records both versions with all 7 required columns.
- Unknown `customer_id` test (`C9999`): raises `ValueError: Unknown customer_id not found in customer_segments.csv: C9999` (Decision D2).
- Parity check on 20 cleaned orders (`predict_one` vs `predict_batch`, `version="v2"`):

```text
Loaded v1: Pipeline | v2: XGBClassifier | RISK_THRESHOLD: 0.2
Max abs diff (in-memory): 0.000e+00
Max abs diff (CSV re-read): 8.327e-17
Within 1e-9 (in-memory): True
Within 1e-6 (CSV): True
First 3 probs: [0.223811, 0.043394, 0.037596]
Batch written cols: ['order_id', 'customer_id', 'risk_probability', 'is_high_risk']
```
