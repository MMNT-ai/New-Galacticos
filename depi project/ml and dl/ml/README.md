# Machine Learning, Preprocessing & Decision Engine (`ml and dl/ml/`)

Contains the exact classical ML, preprocessing, evaluation, and production inference code:
- **`preprocessing.py`**: Semantic MNAR `PositionGroupImputer`, domain feature engineering, within-position quantile ranks (`*_pos_q`), and Gaussianized neural inputs clipped to `[-3.5, 3.5]`.
- **`evaluation.py`**: Holdout metrics (Top-1/Top-2 Accuracy, Macro-F1, Log-Loss, Role Overlap@5, Cosine Silhouette, ROC-AUC, PR-AUC, Brier, ECE, RMSE, R²).
- **`inference.py`**: Production ensemble inference loading persisted CatBoost, XGBoost, LightGBM, and PyTorch artifacts + Usage-Blind video path.
- **`ml_service.py`**: Partnership Decision Engine combining Tactical Fit + Breakout Upside + Sample Confidence saturation curve (`Strong Fit` / `Monitor` / `Pass`).
