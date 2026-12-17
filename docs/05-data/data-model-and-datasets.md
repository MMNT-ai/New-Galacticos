# Data Architecture and Dataset Cards

New Galacticos operates without a relational database server; persistent state consists of two curated analytical CSV pools, persisted binary ML artifacts, sharded JSON photo lookup tables, and per-job filesystem directories under `backend/data/jobs/`.

---

## 1. Entity-Flow Overview

Source file: [../assets/diagrams-src/data-erd-and-pipeline.mmd](../assets/diagrams-src/data-erd-and-pipeline.mmd)

```mermaid
erDiagram
    API_FB_OUTFIELD ||--|| ML_41_CONTRACT : "41/41 observed"
    NEXTGEN_SEASON ||--o| ML_41_CONTRACT : "adapted (MNAR preserved)"
    CUSTOM_UPLOAD ||--o| ML_41_CONTRACT : "validated & adapted"
    CV_VIDEO_JOB ||--o| ML_41_CONTRACT : "per-90 scaled from active mins"
    ML_41_CONTRACT ||--|| MODEL_1_ROLE : "predicts 11 roles"
    ML_41_CONTRACT ||--|| MODEL_2_STYLE : "43-D hybrid embedding"
    ML_41_CONTRACT ||--|| MODEL_3_BREAKOUT : "xRating & U23 probability"
```

---

## 2. Exploratory Data Distributions (Measured)

![Dual-Dataset Real EDA: Age, Position Group, and Market Value Distributions](../assets/diagrams-rendered/fig01_dataset_distributions.png)

*Figure 5.1: Measured distributions from `master_players_outfield_clean.csv` and `nextgen-players-all-4830cb4d.csv`: (a) age density with U23 split at age 23; (b) position group coverage; (c) log-scale NextGen market valuation distribution (median EUR 0.50M).*

---

## 3. Dataset Card 1 — API-Football Outfield Reference Pool

| Attribute | Verified Specification |
|---|---|
| **Primary Files** | `ML Project/Data/master_players_outfield_clean.csv` (joined with `master_players_profiles.csv`) |
| **Record Count** | `7,033` clean outfield players (`DEF = 2,684`, `MID = 2,471`, `FWD = 1,878`) across `36` leagues |
| **Identifier Convention** | Negative synthetic IDs (`-10000000 - api_player_id`, e.g., `-10000154` for Lionel Messi) to avoid collisions with NextGen IDs |
| **Feature Completeness** | `41/41` observed ML contract features plus `games_rating`, `games_minutes`, `start_rate_pct`, `minutes_per_appearance`, `league_power_rating`, and `media.api-sports.io` portraits |
| **Primary Role** | Training corpus for Models 1-3, 43-D Hybrid Style-Twin gallery, and exact per-90 tactical benchmarking |
| **Known Caveats** | Pure API-Football feed omits `market_value_eur` and `foot`. `PlayerCSVRepository._build_api_football_pool()` enriches matched rows from NextGen by normalized name and club without altering observed per-90 statistics. Column `goals_assists_per90` represents **pure assists per 90** (derived from flattened `goals.assists`; see `CASE-001`). |

---

## 4. Dataset Card 2 — NextGen 2025/26 Current-Season Pool

| Attribute | Verified Specification |
|---|---|
| **Primary File** | `data/nextgen-players-all-4830cb4d.csv` |
| **Record Count** | `17,730` rows / `17,724` unique players across `54` competitions (including `321` Egyptian Premier League players and Goalkeepers `GK`) |
| **Key Differentiators** | Current-season transfer market valuations (`market_value_eur`, `17,239` positive valued rows, median EUR 0.50M), `xg_p90`, `xa_p90`, `physical_score`, and preferred `foot` |
| **Primary Role** | Broad global market exploration, Budget XI construction, market value verdict benchmarking, and filtered 32-D metric similarity |
| **Known Caveats** | Columns unavailable in the NextGen feed (such as `weight_kg`, `duels_total_per90`, and `team_*_share_pct`) are explicitly passed as `None`/`NaN` (`unavailable_imputed`) so `PositionGroupImputer` handles them during inference without fabricating numbers. |

---

## 5. Job Artifact Storage and Lifecycle (`backend/data/jobs/`)

Each video analysis job creates an isolated directory `backend/data/jobs/<job_id>/` containing:
- `status.json`: Persisted state machine snapshot, stage progress, and error details (read via RAM cache during active execution).
- `preview.mp4` and `track_<id>.jpg`: Stage 1 6-second preview clip and candidate player crops.
- `chunks_summary.json`: Per-chunk raw event counts, active minutes, homography coverage, and ReID stitch events.
- `overlay.mp4`: Browser-playable H.264 annotated video piped directly through FFmpeg (`-preset ultrafast`, hardware-scaled CRF).
- `report.json`: Complete `VideoReportResponse` payload served by `GET /api/jobs/{job_id}/report`.

Schema migrations are `Not applicable` because no relational DBMS is deployed; dataset schema evolution is governed by unit tests against `ML_INPUT_COLUMNS_41`.
