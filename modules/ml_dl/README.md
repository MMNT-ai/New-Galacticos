# ML Project — Core Machine Learning & Deep Learning Engine

Production training notebooks, shared preprocessing & PyTorch neural modules, artifact builders, and persisted model bundles powering **New Galácticos**.

## Directory Structure

```text
ML Project/
├── notebooks/                          # Ordered end-to-end training & evaluation notebooks
│   ├── 01_Data_Preprocessing.ipynb     # 36-league cleaning, MNAR audit & 41-feature contract
│   ├── 02_Tactical_Role_Classifier.ipynb # Model 1: 11-role PLRNet + GBDT soft-voting ensemble
│   ├── 03_Playing_Style_Matching.ipynb # Model 2: 32-D Metric Autoencoder + 11-D Hellinger space
│   └── 04_U23_Breakout_Detector.ipynb  # Model 3: Senior-trained zero-shot U23 breakout & xRating
├── src/                                # Reusable Python package imported by both training & FastAPI
│   ├── preprocessing.py                # PositionGroupImputer (MNAR), 41-col contract & quantile ranks
│   ├── dl_models.py                    # PyTorch architectures (PLRMultiTaskRoleNet, Metric AE, BreakoutNet)
│   ├── evaluation.py                   # Holdout, calibration (Brier/ECE) & retrieval metrics
│   └── inference.py                    # Standalone batch/single-player inference wrapper
├── scripts/
│   └── build_production_artifacts.py   # Reproducible CLI script to rebuild persisted bundles
├── artifacts/                          # Persisted .joblib bundles + verified metadata.json
│   ├── tactical_role_classifier/
│   ├── playing_style_matching/
│   └── u23_breakout_detector/
└── Data/                               # Clean curated outfield corpus (7,033 players across 36 leagues)
```

## Verified Holdout Benchmarks (`artifacts/*/metadata.json`)

| Model | Split | Key Verified Metrics |
| :--- | :--- | :--- |
| **Model 1 — Tactical Role Classifier** | Holdout `n = 1,055` | Top-1 Acc `85.12%` · Top-2 Acc `98.58%` · Macro-F1 `0.8274` · Log-Loss `0.3474` |
| **Model 2 — Playing Style Matching** | Out-of-Sample `n = 7,033` | Role Overlap@5 `97.25%` · Same-Role@5 `81.95%` · Cosine Silhouette `0.5154` |
| **Model 3 — Zero-Shot U23 Breakout** | Train: Seniors `n = 5,510` · Test: U23 `n = 1,457` | ROC-AUC `0.9434` (`0.9208` Usage-Blind) · xRating RMSE `0.1081` (`R² = 0.7316`) · ECE `0.014` |
