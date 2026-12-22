# Model Registry

| File name | Training data file | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|
| `models/model_v1.pkl` | `data/processed/orders_model.csv` | LogisticRegression (untuned baseline, best CV) | max_iter=2000, StandardScaler (Pipeline) | 0.7919 | 0.3429 (thr=0.5) | 2026-12-22 |
| `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned_XGBoost (champion, best CV) | subsample=0.6, reg_lambda=2.0, n_estimators=300, min_child_weight=5, max_depth=3, learning_rate=0.01, colsample_bytree=0.6 | 0.7923 | 0.3462 (thr=0.5) / 0.4127 (thr=0.2) | 2026-12-22 |
