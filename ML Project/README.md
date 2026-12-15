# Football Scouting ML & Deep Learning Suite

Production-grade scouting pipelines built on **8,697 reliable outfield players** (`>= 450 mins`, `DEF`/`MID`/`FWD`) across **36 global leagues**, combining **pretrained tabular deep learning (`TabICLv2`)**, **custom PyTorch CUDA architectures**, **gradient boosting (`LightGBM`, `XGBoost`, `CatBoost`)**, and leakage-free evaluation.

## Project Structure

```text
ML Project/
├── src/
│   ├── data.py              # Path resolution, full audit/cleaning, safe disambiguated player lookup
│   ├── preprocessing.py     # MNAR semantic imputation, domain features, fold-safe within-position quantiles
│   ├── dl_models.py         # PyTorch CUDA models (PLRMultiTaskRoleNet, TacticalMetricAutoencoder, PLRBreakoutMultiTaskNet) + TabICLv2 wrappers
│   ├── evaluation.py        # Bootstrap 95% CIs, ECE calibration, OOF threshold tuning, slice diagnostics
│   └── inference.py         # Artifact loading, schema validation, human-readable output formatters
├── tests/
│   └── test_pipeline.py     # Data hygiene, lookup disambiguation, and leakage-safety smoke tests
├── Data/
│   └── master_players_outfield_clean.csv   # Audited 8,697-player clean derived dataset
├── artifacts/               # Persisted models, preprocessors, embeddings & metadata JSONs
├── legacy_notebooks/        # Backup of the original 3 notebooks prior to refactoring
├── Tactical_Role_Classifier.ipynb
├── Playing_Style_Matching.ipynb
├── U23_Breakout_Detector.ipynb
└── requirements.txt
```

## Environment Setup (Python 3.12 + CUDA GPU)

Verified on **NVIDIA GeForce RTX 3050 6GB** (`Python 3.12.10`, `torch 2.14.1+cu126`, `tabicl 2.2.0`):

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --user --name ml-project-gpu --display-name "Python 3.12 (ML Project GPU)"
```

Run tests & notebooks from `ML Project/`:

```powershell
.venv\Scripts\python.exe tests\test_pipeline.py
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-project-gpu Tactical_Role_Classifier.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-project-gpu Playing_Style_Matching.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-project-gpu U23_Breakout_Detector.ipynb
```

## Verified Results Summary (Before vs After Upgrade)

| Project | Key Metric | Original Draft | Upgraded Pipeline (Verified Holdout) | Primary Drivers |
|---|---|---:|---:|---|
| **Tactical Role Classifier** | Top-1 Accuracy | `0.8568` (CV only) | **`0.8636`** (`0.8674` CV) | Full 8,697 data + `TabICLv2` + Within-Pos Quantiles |
| | Secondary Role Match | `0.6833` (CV only) | **`0.7257`** (`+4.24%`) | PyTorch `PLRMultiTaskRoleNet` dedicated secondary head |
| | Multi-Class Log-Loss | `0.3578` (CV only) | **`0.3254`** (`0.3168` CV) | Pretrained `TabICLv2` (`73.9%` ensemble weight) |
| **Playing-Style Matching** | Top-5 Same-Role | `0.6957` (in-sample) | **`0.8215`** (`+13.9%` out-of-sample) | PyTorch SupCon+DAE Deep Metric + NB1 Role Posteriors |
| | Top-5 Role-Overlap | — | **`0.9723`** (unseen queries) | Clean MNAR + Gaussianized + Decorrelated 43-D space |
| | Cosine Silhouette (`k=11`) | `0.0949` (in-sample) | **`0.6687`** (unseen queries) | Deep metric geometry + UMAP visualization |
| **U23 Breakout Detector** | Unseen U23 ROC-AUC | `0.9361` (leaky q80) | **`0.9509`** (`0.9515` TabICLv2) | Pretrained `TabICLv2` (`88.1%` weight), zero leakage |
| | Unseen U23 PR-AUC | `0.7550` (leaky q80) | **`0.7773`** (`0.7784` TabICLv2) | Clean senior-only cutoff + Smooth Platt calibration |
| | Unseen U23 F1 | `0.6316` (`@0.50`) | **`0.6782`** (`0.6832` TabICLv2) | OOF-tuned threshold (`0.425`) + Platt calibration (`ECE=0.0117`) |
| | Expected Rating (`xRating`) | Not modeled | **`0.1080` RMSE / `0.0785` MAE** | Pretrained `TabICLv2 Regressor` + GBDT blend ($R^2 = 0.738$) |

## Known Limitations
- **Single-season snapshot (`2024`):** U23 breakout scores identify players already playing at senior Top-20% statistical standards rather than multi-season transfer trajectory.
- **Tier-4 missingness & defender positioning:** Emerging leagues have higher API-Football null rates (`80.3%` role accuracy vs `87–88%` in Tiers 1–3), and defenders (`0.631` U23 PR-AUC vs `0.865` MID / `0.839` FWD) lack off-ball spatial/team defensive data.
- **TabICLv2 inference:** Because TabICLv2 performs in-context learning over the training matrix, production bundles save the fast GBDT + PyTorch weights for sub-millisecond serving, while the full notebook reproduces TabICLv2 predictions deterministically on GPU.
