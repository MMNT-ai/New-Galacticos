# Football Scouting AI — Condensed Technical Guide

> **Executive Summary:** An end-to-end Tabular ML + Deep Learning scouting system covering **8,697 outfield players across 36 leagues** (`ML Project/Data/master_players_outfield_clean.csv`). It predicts **primary & secondary tactical roles**, retrieves **tactical twins**, scores **U23 breakout probability + expected rating (`xRating`)**, and exposes frozen Pydantic v2 contracts (`shared/contracts.py`) for the upcoming Video-to-Scouting CV pipeline.

---

## 1. End-to-End Architecture & Directory Map

```mermaid
flowchart LR
    A["API-Football ETL — pipeline/ (38 folders)"] --> B["Data Hygiene — Data_Preprocessing.ipynb"]
    B --> C["Leakage-Free Prep — Data_Preprocessing.ipynb (109 V3 feats)"]
    C --> D["NB1: Tactical Role — Hybrid Ensemble (86.4% Top-1)"]
    C --> E["NB2: Style Matching — Hybrid 43-D + UMAP"]
    C --> F["NB3: U23 Breakout — Platt Calibrated (0.951 ROC)"]
    D --> G["shared/contracts.py — Inference & Video CV Bridge"]
    E --> G
    F --> G
```

| Path | Responsibility |
| :--- | :--- |
| `pipeline/` | Raw data ingestion (`api_football_player_pipeline.py`, `multi_key_collector.py`, `run_all_leagues.py`), database merge (`build_unified_database.py`), and CLI inference (`scout_player.py`). |
| `ML Project/src/` | Shared DL & evaluation utilities: `dl_models.py` (PyTorch PLR nets & Metric Autoencoder), `evaluation.py`, `inference.py`. |
| `ML Project/Data/` & `artifacts/` | Cleaned CSV store (`master_players_outfield_clean.csv`) and output target directory for saved scalers, checkpoints, and OOF metadata. |
| `ML Project/*.ipynb` | `Data_Preprocessing.ipynb`, `Tactical_Role_Classifier.ipynb`, `Playing_Style_Matching.ipynb`, `U23_Breakout_Detector.ipynb` (legacy `ML.ipynb` in `legacy_notebooks/`). |
| `shared/` & `docs/` | Frozen Pydantic v2 schemas (`contracts.py`, `events_mock.json`), `event_definitions.md`, changelogs, and technical guides. |

---

## 2. Evolution: Legacy Prototype -> Upgraded Production System

```mermaid
xychart-beta
    title "Core Metric Progression (%)"
    x-axis ["NB1 Role Top1", "NB1 Sec Match", "NB2 Same-Role@5", "NB2 Overlap@5", "NB3 U23 ROC"]
    y-axis "Score (%)" 50 --> 100
    bar [68.3, 68.3, 68.3, 89.5, 95.1]
    line [86.4, 72.6, 82.2, 97.2, 95.1]
```

*Bar = Baseline/Legacy reference (`68.3%` NB1 Secondary, `68.3%` Legacy Style Same-Role@5, `89.5%` Legacy Overlap@5); Line = Upgraded Production.*

| Design Upgrade ("What") | Engineering Rationale ("Why") |
| :--- | :--- |
| **Modular `Data_Preprocessing.ipynb` + `src/`** | Keeps cleaning/preprocessing interactive and executable inside a notebook, while sharing `dl_models.py` / `evaluation.py` / `inference.py` + `Pydantic` contracts. |
| **Scale & Integrity Cleaning (`Data_Preprocessing.ipynb`)** | Expanded **7,033 -> 8,697 outfielders (36 leagues)** in the full GPU dataset; fixed corrupted `age_exact = 2025.0` rows, `>100%` ratios (`non_penalty_conversion_pct` up to `300%`, `dribble_success_pct` up to `385.7%`), multi-club transfers (`team_count >= 2`, `games_minutes > 3800`), and duplicate names (`lookup_player()`, e.g., *Jude* vs *Jobe Bellingham*). |
| **Semantic MNAR Imputation (`PositionGroupImputer`)** | Raw `NaN`s encode low-event sparsity, not random noise: `tackles_blocks_per90` (`1,592` NaNs vs `10` zeros), `shots_on_per90` (`986` vs `5`), `dribbles_success_per90` (`547` vs `3`). Rate stats fill with `0.0` + `*_is_missing` flags; biometrics/ratios use fold-safe positional medians. |
| **PyTorch PLR + `TabICLv2` Foundation Model** | Continuous scalars use Periodic Linear Embeddings (`PeriodicEmbeddings`) rather than flat MLPs, paired with CUDA `TabICLv2` in-context attention. |
| **Strict Evaluation Discipline** | Holdout test sets, league-grouped generalization (`GroupKFold`), bootstrap 95% CIs, OOF probability calibration, and collinearity deduplication. |

---

## 3. Notebook 1 — `Tactical_Role_Classifier.ipynb`

**Goal:** Predict primary tactical role (11 classes) and a compatible secondary tactical role from 41 inputs expanded by `ScoutingFeatureEngineer` (+10 domain ratios) and fold-safe `WithinPositionQuantileTransformer` (`n_quantiles=400`, `uniform`) into **109 V3 features**.

```mermaid
flowchart LR
    X["109 V3 Tabular Feats + Position ID"] --> PLR["PLRMultiTaskRoleNet: Periodic 12x6D + PosEmbed 16D"]
    X --> TAB["TabICLv2 (CUDA Transformer): 0.3208 Log-Loss in 74.7s"]
    X --> GBDT["XGBoost + LightGBM + CatBoost"]
    PLR -->|"Pos-Masked Primary + Secondary Heads"| BLEND["SLSQP Blend: 0.739 TabICL + 0.133 PLR + 0.119 XGB + 0.009 LGBM"]
    TAB --> BLEND
    GBDT --> BLEND
```

- **Why `PLRMultiTaskRoleNet`?** Learns shared **64-D** tactical representations through **3x ResidualBlock (256-D)** layers; `primary_head` uses position-masked `class-weight^-0.35`, while `secondary_head` masks both position and true primary role (`secondary_loss_weight=0.50`) to prevent self-prediction.
- **Why Hybrid Blending?** `TabICLv2` delivers strong accuracy/speed (**6x faster** than CatBoost's `470.0s`), while SLSQP blends complementary tabular priors (`Secondary Match = 0.65 * PLR_p2 + 0.35 * ens_p1`).

| Holdout Metric (`n=1,305` / `7,392` Dev) | Score (95% CI) | Generalization & Slices |
| :--- | :--- | :--- |
| **Top-1 Role Accuracy** | **0.8636** `[0.8467, 0.8816]` | `GroupKFold` by league (LightGBM): `0.8493` (`Macro-F1: 0.8228`) |
| **Top-2 Role Accuracy** | **0.9862** | Tier 1: `0.8777` / Tier 2: `0.8839` / Tier 3: `0.8700` / Tier 4: `0.8026` |
| **Secondary Role Match** | **0.7257** `[0.7038, 0.7491]` (**+4.24%** vs `0.6833` legacy) | Minority `Box_To_Box_Midfielder` (`n=44`): `F1 = 0.744` |
| **Macro-F1 / Log-Loss** | **0.8437** `[0.8222, 0.8644]` / **0.3254** `[0.2945, 0.3587]` | Class balance preserved across 36 leagues |

---

## 4. Notebook 2 — `Playing_Style_Matching.ipynb`

**Goal:** Retrieve true tactical twins while fixing legacy double-counting where **8 collinear feature pairs** (`|r| > 0.85`, e.g., `on_ball_involvement_per90` vs `passes_total_per90` at `r=0.989`, `dribbles_attempts` vs `dribbles_success` at `r=0.940`, `shots_total` vs `shots_on` at `r=0.926`) skewed raw distance metrics.

```mermaid
flowchart TB
    IN["Deduplicated Stats -> QuantileTransformer (normal, clip -3.5..3.5)"] --> DAE["TacticalMetricAutoencoder (15% Denoising Mask)"]
    DAE --> L1["L2-Norm 32-D Space: MSE + 1.5x Barlow-Twins + 0.22x SupCon (t=0.15)"]
    NB1["NB1 TabICLv2 Role Posteriors -> sqrt(p) Hellinger"] --> HYB["Hybrid 43-D Embedding: 0.80 x MetricNet + 0.60 x RoleHellinger"]
    L1 --> HYB
    HYB --> IDX["Cosine Similarity + UMAP (n_neighbors=25, min_dist=0.18)"]
```

- **Why Barlow-Twins + SupCon + Hellinger?** `15%` random masking forces reconstruction robustness; **1.5x Covariance Decorrelation** stops correlated stats from dominating cosine distance; **0.22x SupCon** pulls same-role players together; **Hellinger role posteriors** give geometric role separation without collapsing statistical variation. A separate **32-D unsupervised DAE (`pure_stats_deep`)** supports cross-position discovery.

| Embedding (80% Gallery `6,957` -> `1,321` Queries `>=900` min) | Same-Pos@5 | Same-Role@5 | Overlap@5 | Stat MAE | Silhouette |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Legacy `Position-Weighted StdScaler`** | `0.9712` | `0.6830` | `0.8952` | **0.4472** | `0.1396` |
| **Upgraded `Hybrid 43-D` (`tactical_deep`)** | **1.0000** | **0.8215** | **0.9723** | `0.4887` | **0.6687** |

- **Verified Twin Examples:** *Haaland* -> *Samu* (`99.1%`), *E. Emegha* (`98.6%`); *Salah* -> *W. Bøving* (`97.8%`), *C. Tzolis* (`96.9%`), *Diego López* (`95.9%`); *Van Dijk* -> *L. Colwill* (`99.5%`), *O. Diomande* (`99.4%`).

---

## 5. Notebook 3 — `U23_Breakout_Detector.ipynb`

**Goal:** Train strictly on **6,808 Senior players (`Age > 23`, elite `20.1%`)** across 34 leagues (`8,623` valid total) and infer **zero-shot on 1,815 unseen U23 prospects (`Age <= 23`, elite `12.0%`)** — predicting breakout probability `P(elite)`, league-adjusted score, and continuous `xRating`.

```mermaid
flowchart LR
    SR["6,808 Senior Players (Age > 23, Senior pos_q80 Cutoffs)"] --> MOD["Hybrid Ensemble (no league_power): 0.881 TabICL + 0.081 Cat + 0.037 PLR"]
    MOD --> CAL["Platt Sigmoid Calibration (Senior OOF, Threshold 0.425)"]
    CAL --> U23["1,815 Unseen U23 Inference: P(elite) x (league_power / 95) x 100"]
```

- **Five Anti-Leakage & Calibration Fixes:**
  1. **Senior-only `pos_q80` cutoffs:** `DEF >= 7.050`, `FWD >= 7.096`, `MID >= 7.112` (zero U23 label contamination).
  2. **No double-counted league bias:** `league_power_rating` removed from `X` and applied once post-prediction (`power_adjusted_score = P(elite) * (league_power_rating / 95.0) * 100`).
  3. **Usage-Blind Ablation (`Per-90 Only`):** Strips team-volume bias to spotlight per-minute hidden super-subs.
  4. **Multi-Task `xRating`:** `PLRBreakoutMultiTaskNet` + `TabICLv2 Regressor` estimate continuous rating alongside breakout classification.
  5. **Platt (Sigmoid) Calibration:** Calibrates Senior log-odds on OOF predictions so probabilities reflect true real-world breakout rates.

| Unseen U23 Evaluation (`n=1,815`) | Key Metrics (95% CI) | Subgroup / Validation Highlight |
| :--- | :--- | :--- |
| **Calibrated Hybrid Ensemble** | **ROC-AUC `0.9509`** `[0.9395, 0.9623]` / **PR-AUC `0.7773`** `[0.7245, 0.8225]` | **Brier `0.0512`**, **ECE `0.0117`**, **F1@0.425 `0.6782`** `[0.6210, 0.7299]` |
| **`TabICLv2` Standalone** | **ROC `0.9515`** / **PR `0.7784`** | Strongest single classifier; anchors 88.1% blend weight |
| **`xRating` Regression** | **RMSE `0.1080`**, **MAE `0.0785`**, **$R^2$ `0.7382`** | Accurate rating forecast on players never seen during training |
| **`Usage-Blind` (`Per-90`)** | **ROC `0.9170`**, **PR `0.6906`** | Surfaces low-minute stars: *A. Şimşir*, *Miguel Rodríguez*, *W. Gnonto*, *N. Woltemade* |

- **Position & Age Slices:** `MID` (`ROC 0.9737`, `PR 0.8652`), `FWD` (`0.9729`, `0.8386`), `DEF` (`0.8947`, `0.6312`), `U19` (`0.9986`, `0.9911`).
- **Top Non-Top-5 Gems:** *Estêvão* (18, Palmeiras `88.2`), *M. Tillman* (`84.4`), *C. Tzolis* (`84.2`), *J. Breum* (`84.1`), *T. Hume* (`81.0`), *K. Lomónaco* (`78.1`).
