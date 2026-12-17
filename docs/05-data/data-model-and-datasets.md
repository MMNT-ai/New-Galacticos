# Data Architecture, Live Dataset Exhibition, and Dataset Cards

New Galácticos operates without an external relational database server; persistent analytical state lives in two curated CSV pools (`24,763` combined squad records / `24,757` unique IDs across two distinct schemas), persisted binary ML bundles, sharded JSON photo indexes, and per-job filesystem directories under `backend/data/jobs/`.

> **Engineering Intuition — Why Inspecting Raw Records Beats Guessing Schemas:** Never build an ML feature pipeline before reading ten real rows of your CSVs by eye. Inspecting raw records early caught three issues that automated schema checks missed: (1) `goals_assists_per90` containing pure assists rather than goals + assists, (2) `Premier League` appearing identically in NextGen for both `country = "ENG"` and `country = "EGY"`, and (3) `non_penalty_conversion_pct` being `NaN` in `1,462` rows strictly because those players attempted zero non-penalty shots.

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

## 3. Dataset Card 1 — API-Football Outfield Reference Pool (`7,033 x 63`)

| Attribute | Verified Specification |
|---|---|
| **Primary Files** | `ML Project/Data/master_players_outfield_clean.csv` (`7,033` rows x `63` cols) joined with `master_players_profiles.csv` (`17,365` profile rows) |
| **Record Breakdown** | `7,033` clean outfield players (`DEF = 2,684`, `MID = 2,471`, `FWD = 1,878`) across **`36` leagues** (including `251` Egyptian Premier League players) |
| **Identifier Convention** | Negative synthetic IDs (`-10000000 - api_player_id`, e.g., `-10000154` for Lionel Messi) to guarantee zero collision with NextGen IDs |
| **Feature Completeness** | `41/41` observed ML contract columns plus `games_rating`, `games_minutes`, `start_rate_pct`, `minutes_per_appearance`, `league_power_rating`, and `media.api-sports.io` portraits |
| **Primary Role** | Training corpus for Models 1–3, `43-D` Hybrid Style-Twin gallery, and exact per-90 tactical benchmarking |
| **Known Caveats** | Pure API-Football omits `market_value_eur` and `foot`. `PlayerCSVRepository._build_api_football_pool()` enriches matched rows from NextGen by normalized name and club without altering observed per-90 stats. `goals_assists_per90` is **pure assists per 90** (`CASE-001`). |

### 3.1 Live Record Sample (`master_players_outfield_clean.csv`)
Actual verified per-90 numbers inspected directly from disk:

| Player | Club & League | Age | Pos | Assigned Role (`Model 1` Label) | NPG/90 | Ast/90 (`goals_assists_per90`) | Shots/90 | Key Pass/90 | Succ Drib/90 | Tackles/90 | Match Rating |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| **L. Messi** | Inter Miami (`MLS`, USA) | 38 | `FWD` | `Wide_Forward_Dribbler` | 1.03 | 0.56 | 3.69 | 2.67 | 3.13 | 1.03 | **8.33** |
| **Mohamed Salah** | Liverpool (`Premier League`, ENG) | 33 | `FWD` | `Deep_Lying_Forward` | 0.53 | 0.48 | 2.77 | 2.43 | 1.52 | 0.59 | **7.79** |
| **Pedri** | Barcelona (`La Liga`, ESP) | 23 | `MID` | `Deep_Lying_Playmaker_Regista` | 0.13 | 0.16 | 0.54 | 2.15 | 1.19 | 1.83 | **7.62** |
| **E. Haaland** | Man City (`Premier League`, ENG) | 25 | `FWD` | `Poacher_Finisher` | 0.62 | 0.10 | 3.02 | 0.95 | 0.43 | 0.39 | **7.25** |
| **A. Cardozo** | Tigre (`Liga Profesional`, ARG) | 28 | `MID` | `Deep_Lying_Playmaker_Regista` | 0.053 | 0.026 | 0.37 | 0.56 | 0.50 | 1.62 | **6.96** |

> **Field Failure Proof Right in the Table:** Look at **Agustín Cardozo** in row #0 above: `non_penalty_goals_per90 = 0.052972`, while `goals_assists_per90 = 0.026486`. Because `0.0265 < 0.0530`, `goals_assists_per90` cannot mathematically be `goals + assists` — confirming at a glance why `CASE-001` fixed every adapter!

### 3.2 Class Balance Across the 11 Tactical Roles & Top Leagues (`n = 7,033`)

| Tactical Role (`primary_tactical_role`) | Group | Count | Share | Top Leagues by Volume (`36` Total) | Count |
|---|---|---:|---:|---|---:|
| `Attacking_Fullback_Wingback` | `DEF` | 1,150 | 16.4% | Major League Soccer (`USA`) | 514 |
| `Advanced_Playmaker_10` | `MID` | 888 | 12.6% | Championship (`England`) | 474 |
| `Ball_Playing_Defender` | `DEF` | 821 | 11.7% | Liga Profesional (`Argentina`) | 472 |
| `Ball_Winning_Destroyer` | `MID` | 820 | 11.7% | Serie A (`Brazil`) | 395 |
| `Stopper_Defender` | `DEF` | 713 | 10.1% | La Liga (`Spain`) | 376 |
| `Poacher_Finisher` | `FWD` | 581 | 8.3% | Serie A (`Italy`) | 370 |
| `Deep_Lying_Playmaker_Regista` | `MID` | 545 | 7.7% | Premier League (`England`) | 344 |
| `Wide_Forward_Dribbler` | `FWD` | 477 | 6.8% | Süper Lig (`Turkey`) | 333 |
| `Target_Man` | `FWD` | 460 | 6.5% | Primeira Liga (`Portugal`) | 332 |
| `Deep_Lying_Forward` | `FWD` | 360 | 5.1% | Eredivisie (`Netherlands`) | 324 |
| `Box_To_Box_Midfielder` | `MID` | 218 | 3.1% | Premier League (`Egypt` — full league sample) | 251 |

### 3.3 Observed MNAR Sparsity in Clean API-Football (`NaN` Counts Across 7,033 Players)
Even after cleaning, sparse ratio and event columns intentionally retain `NaN` rather than fabricated zeros:
- `non_penalty_conversion_pct`: `1,462` `NaN` (`20.8%` — zero non-penalty shots attempted)
- `team_goals_share_pct`: `1,306` `NaN` (`18.6%` — team recorded zero goals or player scored zero share numerator)
- `tackles_blocks_per90`: `1,256` `NaN` (`17.9%` — unattempted/unrecorded blocks in raw feed)
- `shot_on_target_pct`: `738` `NaN` (`10.5%` — zero total shots) | `weight_kg`: `613` `NaN` | `dribble_success_pct`: `406` `NaN`

---

## 4. Dataset Card 2 — NextGen 2025/26 Current-Season Pool (`17,730 x 48`)

| Attribute | Verified Specification |
|---|---|
| **Primary File** | `data/nextgen-players-all-4830cb4d.csv` (`17,730` rows / `17,724` unique `player_id`s across `49` competition strings and **`54` league-country pairs**) |
| **Country Coverage** | Top countries: `ENG` (`1,293`), `GER` (`1,051`), `JPN` (`878`), `ESP` (`855`), `ITA` (`840`), `NED` (`734`), `TUR` (`706`), `ARG` (`704`), `FRA` (`667`), `USA` (`641`); includes **`321` Egyptian Premier League (`EGY`)** players |
| **Key Differentiators** | Live transfer market values (`market_value_eur`, `17,239` positive valued rows, median **EUR 0.50M**, max **EUR 220.0M**), `xg_p90`, `xa_p90`, `physical_score`, `line_break_passes_p90`, and preferred `foot` |
| **Primary Role** | Broad market scouting, Budget XI synthesis, `Bargain / Fair Value / Premium` classification, and filtered `32-D` metric similarity |
| **Known Caveats** | Missing columns (`weight_kg`, `duels_total_per90`, `team_*_share_pct`) pass cleanly as `None`/`NaN` (`unavailable_imputed`). Top NextGen missingness: `saves_p90` (`16,905` — outfield players do not record goalkeeper saves), `assists_p90` (`9,829`), `xg_p90` (`9,117`), `xa_p90` (`8,442`). Also `league = "Premier League"` must always be disambiguated by `country` (`ENG` vs. `EGY`)! |

### 4.1 Live Record Sample (`nextgen-players-all-4830cb4d.csv`)

| Player | Club | League & Country | Pos | Age | Market Value (EUR) | `xg_p90` | `xa_p90` | Physical Score | Rating |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Erling Haaland** | Manchester City | Premier League (`ENG`) | `FW` | 26 | **220,000,000** | 0.77 | 0.07 | 69.4 | 7.69 |
| **Lamine Yamal** | Barcelona | LaLiga (`ESP`) | `FW` | 19 | **220,000,000** | 0.72 | 0.44 | 72.6 | **8.62** |
| **Kylian Mbappé** | Real Madrid | LaLiga (`ESP`) | `FW` | 27 | **200,000,000** | **1.09** | 0.22 | 47.7 | 8.11 |
| **Michael Olise** | Bayern München | Bundesliga (`GER`) | `FW` | 25 | **200,000,000** | 0.62 | **0.56** | 48.8 | 8.32 |
| **Jude Bellingham** | Real Madrid | LaLiga (`ESP`) | `MF` | 23 | **160,000,000** | 0.28 | 0.17 | **84.7** | 7.96 |
| **Zizo** *(Egypt Cohort)* | Al Ahly SC | Premier League (`EGY`) | `FW` | 30 | **3,500,000** | 0.36 | 0.23 | 16.1 | 7.60 |
| **Ahmed Sherif** *(U23 EGY)* | Zamalek SC | Premier League (`EGY`) | `FW` | 23 | **250,000** | 0.33 | 0.24 | 48.8 | 6.79 |

*(Other verified Egyptian Premier League NextGen examples inspected directly in disk index include `Achraf Bencharki` at `Al Ahly SC` (`EUR 2.2M`, `7.31` rating), `Chico Banza` at `Zamalek SC` (`EUR 800K`, `7.19`), and `Youssef Obama` at `Pyramids FC` (`EUR 350K`, `7.04`) across `321` `country == "EGY"` rows.)*

---

## 5. Job Artifact Storage and Lifecycle (`backend/data/jobs/`)

Each asynchronous video analysis job writes an isolated artifact directory `backend/data/jobs/<job_id>/`:
- `status.json`: Persisted state machine snapshot, stage progress, and error state (served from RAM during active runs to prevent Windows `WinError 5`).
- `preview.mp4` and `track_<id>.jpg`: Stage 1 `6`-second preview clip and candidate player crops.
- `chunks_summary.json`: Per-chunk raw event counts, active minutes, homography coverage, and ReID stitch events.
- `overlay.mp4`: Browser-playable H.264 annotated video piped directly through FFmpeg (`-preset ultrafast`, hardware-scaled CRF).
- `report.json`: Full `VideoReportResponse` payload returned by `GET /api/jobs/{job_id}/report`.

Schema migrations are `Not applicable` because no relational DBMS is deployed; schema compatibility across every ingestion path is guarded by automated assertions against `ML_INPUT_COLUMNS_41`.
