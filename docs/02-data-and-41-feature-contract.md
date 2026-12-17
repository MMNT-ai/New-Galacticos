# Chapter 2 — Dual Datasets & The Exact 41-Feature ML Contract

> **Status:** `Implemented` · Verified against commit `b63b4ae`  
> **Primary Source Files:** [`pitch-replay/scouting_features/contracts.py`](../pitch-replay/scouting_features/contracts.py), [`ML Project/src/preprocessing.py`](../ML%20Project/src/preprocessing.py), [`backend/app/services/csv_repository.py`](../backend/app/services/csv_repository.py)

---

## 2.1 Why Two Datasets? (Dual-Pool Architecture)

A common mistake in football analytics projects is forcing one CSV to do everything. Real scouting requires **both** rich per-90 tactical micro-stats (for accurate neural ML models) **and** broad global coverage with live transfer valuations (for budget recruitment).

![Dual-Dataset Real EDA: Age, Position Group, and Market Value Distributions](figures/10_dual_dataset_distribution.png)

### Dataset Card 1 — API Football Reference Pool (`master_players_outfield_clean.csv`)
| Field | Verified Specification |
|---|---|
| **File Path** | `ML Project/Data/master_players_outfield_clean.csv` (+ `master_players_profiles.csv`) |
| **Population** | **7,033** clean outfield players (`DEF`, `MID`, `FWD`) across **36** global leagues (including Top-5 Europe, Premier League Egypt, Saudi Pro League, Botola Pro Morocco, Stars League Qatar, Brasileirão, MLS) |
| **Feature Completeness** | **41/41 observed** ML schema features + `games_rating`, `games_minutes`, `start_rate_pct`, `minutes_per_appearance`, `league_power_rating`, and HD portraits |
| **Role in System** | Training & reference gallery for Models 1, 2, and 3; exact 43-D Hybrid Style Twins |
| **Known Caveat** | Pure API-Football feed omits `market_value_eur` and `foot`; `PlayerCSVRepository._build_api_football_pool()` enriches matched players from NextGen by name+club without altering statistical provenance. |

### Dataset Card 2 — NextGen Current-Season Pool (`nextgen-players-all-4830cb4d.csv`)
| Field | Verified Specification |
|---|---|
| **File Path** | `data/nextgen-players-all-4830cb4d.csv` |
| **Population** | **17,730** rows / **17,724** unique players across **54** competitions (including **321** Egyptian Premier League players and Goalkeepers `GK`) |
| **Key Differentiators** | Live `market_value_eur` valuations (enabling Bargain / Fair Value / Premium models and Budget XI building), `xg_p90`, `xa_p90`, `physical_score`, and `foot` |
| **Role in System** | Broad market scouting, Budget XI construction, Market Value peer benchmarking, and fast 32-D Metric Autoencoder filtered similarity |
| **Known Caveat** | Absent fields (e.g., `weight_kg`, `duels_total_per90`, `team_*_share_pct`) are passed as `None`/`NaN` (`unavailable_imputed`) so `PositionGroupImputer` handles them cleanly — **never fabricated**. |

---

## 2.2 The Exact 41-Feature ML Contract (`ML_INPUT_COLUMNS_41`)

Every data source in New Galácticos — **API Football CSV**, **NextGen CSV**, **Custom User CSV/Form**, **Web AI Scout (ESPN + Wikipedia)**, and **GPU Video Computer Vision** — must adapt its output into the exact **41 columns** in canonical order defined in `pitch-replay/scouting_features/contracts.py`.

![Exact 41-Feature Contract Breakdown and Semantic MNAR Imputation Pipeline](figures/02_exact_41_features_and_mnar.png)

### Complete Ordered 41-Column Schema & Mathematical Definitions

#### Group A — Categorical & Biometrics (4 Columns)
| # | Column Name | Type / Units | Exact Formula / Domain | MNAR Imputation Rule |
|---|---|---|---|---|
| 1 | `position_group` | Categorical | $\in \{\text{DEF}, \text{MID}, \text{FWD}\}$ | Required (GK excluded from outfield ML) |
| 2 | `height_cm` | float (cm) | Observed height in centimetres | Within-position median |
| 3 | `weight_kg` | float (kg) | Observed body mass in kg | Within-position median |
| 4 | `bmi_proxy` | float ($\text{kg/m}^2$) | $\text{BMI} = \dfrac{\text{weight\_kg}}{(\text{height\_cm}/100)^2}$ | Within-position median |

#### Group B — Efficiency & Volume Share Ratios (11 Columns)
All percentage fields (`*_pct`) are **strictly clamped to $[0.0, 100.0]$**. Whenever a denominator equals $0$, the ratio is preserved as **`None` / `NaN`** (NEVER `0.0%` and NEVER `∞`).

Let $D_{\text{sum}} = \text{tackles\_total} + \text{tackles\_interceptions} + \text{tackles\_blocks}$ and $A_{\text{tot}} = \text{passes\_total} + \text{shots\_total} + \text{dribbles\_attempts} + D_{\text{sum}}$.

| # | Column Name | Exact Formula | Bounds |
|---|---|---|---|
| 5 | `shot_on_target_pct` | $100 \cdot \text{shots\_on} / \text{shots\_total}$ | $[0, 100]$ or `NaN` |
| 6 | `non_penalty_conversion_pct` | $100 \cdot \text{non\_penalty\_goals} / \text{shots\_total}$ | $[0, 100]$ or `NaN` |
| 7 | `duel_win_pct` | $100 \cdot \text{duels\_won} / \text{duels\_total}$ | $[0, 100]$ or `NaN` |
| 8 | `dribble_success_pct` | $100 \cdot \text{dribbles\_success} / \text{dribbles\_attempts}$ | $[0, 100]$ or `NaN` |
| 9 | `passing_volume_share_pct` | $100 \cdot \text{passes\_total} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 10 | `shooting_volume_share_pct` | $100 \cdot \text{shots\_total} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 11 | `dribbling_volume_share_pct` | $100 \cdot \text{dribbles\_attempts} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 12 | `defensive_volume_share_pct` | $100 \cdot D_{\text{sum}} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 13 | `playmaking_to_shooting_ratio` | $\dfrac{\text{passes\_key}}{\text{shots\_total} + \text{passes\_key}}$ (or $0.0$ if denominator $=0$) | $[0, 1]$ |
| 14 | `key_pass_per_100_passes` | $100 \cdot \text{passes\_key} / \text{passes\_total}$ | $[0, 100]$ or `NaN` |
| 15 | `ball_retention_under_pressure_proxy` | $100 \cdot \dfrac{\text{dribbles\_success} + \text{fouls\_drawn}}{\text{dribbles\_attempts} + \text{fouls\_drawn} + \text{fouls\_committed}}$ | $[0, 100]$ or `NaN` |

#### Group C — Per-90 Action Rates (20 Columns)
For any raw event count $c \ge 0$ observed over $m > 0$ active minutes:
$$r_{90}(c, m) = c \times \frac{90.0}{m}$$

| # | Column Name | Definition |
|---|---|---|
| 16 | `on_ball_involvement_per90` | $r_{90}(\text{passes\_total} + \text{shots\_total} + \text{dribbles\_attempts}, m)$ |
| 17 | `defensive_duel_intensity_per90` | $r_{90}(D_{\text{sum}} + \text{duels\_total}, m)$ |
| 18 | `discipline_cards_weighted_per90` | $r_{90}(\text{cards\_yellow} + 2 \cdot \text{cards\_red}, m)$ |
| 19 | `non_penalty_goals_per90` | $r_{90}(\max(0, \text{goals\_total} - \text{penalty\_scored}), m)$ |
| 20 | `goals_assists_per90` | **Pure assists per 90** (API-Football names assists `goals.assists` — see [CASE-001](06-engineering-case-studies-and-postmortems.md#case-001-the-goals_assists_per90-schema-misinterpretation)!) |
| 21–22 | `shots_total_per90`, `shots_on_per90` | Total shots & shots on target per 90 |
| 23–24 | `passes_total_per90`, `passes_key_per90` | Total completed/attempted passes & key passes per 90 |
| 25–26 | `dribbles_attempts_per90`, `dribbles_success_per90` | Dribble take-ons attempted & won per 90 |
| 27–29 | `tackles_total_per90`, `tackles_interceptions_per90`, `tackles_blocks_per90` | Defensive tackles, interceptions, and blocks per 90 |
| 30–31 | `duels_total_per90`, `duels_won_per90` | Total physical duels & duels won per 90 |
| 32–33 | `fouls_drawn_per90`, `fouls_committed_per90` | Fouls suffered & committed per 90 |
| 34–35 | `penalty_scored_per90`, `cards_yellow_per90` | Penalties scored & yellow cards per 90 |

#### Group D — Team Share Percentages (6 Columns)
| # | Column Name | Exact Formula |
|---|---|---|
| 36 | `team_goals_share_pct` | $100 \cdot \text{goals\_total} / \text{team\_goals}$ |
| 37 | `team_assists_share_pct` | $100 \cdot \text{assists} / \text{team\_assists}$ |
| 38 | `team_shots_share_pct` | $100 \cdot \text{shots\_total} / \text{team\_shots}$ |
| 39 | `team_key_passes_share_pct` | $100 \cdot \text{passes\_key} / \text{team\_key\_passes}$ |
| 40 | `team_passes_share_pct` | $100 \cdot \text{passes\_total} / \text{team\_passes}$ |
| 41 | `team_goal_contributions_share_pct` | $100 \cdot (\text{goals\_total} + \text{assists}) / (\text{team\_goals} + \text{team\_assists})$ |

---

## 2.3 Why Semantic MNAR Imputation Matters (For Students & Professors)

In classical statistics (Rubin, 1976), missing data falls into three regimes:
- **MCAR** (Missing Completely at Random): sensor dropped a random packet.
- **MAR** (Missing at Random): missingness depends on observed variables.
- **MNAR** (Missing Not at Random): the value is missing *because of its own underlying mechanism*.

**Football example:** A traditional Center Back (`DEF`) takes `0` shots in a match. Therefore, `shot_on_target_pct = 0 / 0 = NaN`.
- If you naively replace `NaN` with `0.0%`, you tell the neural network that the defender is an *awful finisher* who missed every shot!
- If you replace `NaN` with the *global* median across forwards and defenders, you falsely give a Center Back a striker's shooting profile!
- **Our Solution (`PositionGroupImputer`):**
  1. Missing **action rate** columns (`*_per90`) → imputed to `0.0` (unobserved event implies zero rate).
  2. Missing **efficiency percentages & biometrics** (`*_pct`, `height_cm`, `weight_kg`) → imputed to the **within-position median** computed strictly on the training split for that player's `position_group` (`DEF`, `MID`, or `FWD`).
  3. Neural network inputs additionally pass through `QuantileTransformer(output_distribution="normal")` clipped to $[-3.5, +3.5]$ so heavy-tailed per-90 rates (like a substitute scoring 1 goal in 10 minutes = `9.0 goals/90`) can never explode gradients or corrupt cosine embeddings!

---

## 2.4 Worked Numerical Example (Pedagogical)

Suppose a 21-year-old Midfielder (`MID`, height `178 cm`, weight `72 kg`) plays **$m = 45.0$ minutes** and records:
- `passes_total = 30`, `passes_key = 2`, `shots_total = 2`, `shots_on = 1`, `goals_total = 0`, `assists = 1`, `dribbles_attempts = 0`, `tackles_total = 2`, `tackles_interceptions = 1`, `tackles_blocks = 0`.

Let's verify each formula step by step:
1. **BMI Proxy:** $\text{BMI} = 72 / (1.78)^2 = 72 / 3.1684 = \mathbf{22.7244\text{ kg/m}^2}$.
2. **Per-90 Scaling Factor:** $90 / 45 = 2.0\times \implies \text{passes\_total\_per90} = \mathbf{60.0}$, `goals_assists_per90` (pure assists) $= 1 \times 2.0 = \mathbf{2.0}$.
3. **Playmaking-to-Shooting Ratio:** $\dfrac{2}{2 + 2} = \mathbf{0.5000}$ (perfectly balanced creator/shooter).
4. **Shot on Target %:** $100 \times (1 / 2) = \mathbf{50.0\%}$.
5. **Dribble Success %:** Denominator `dribbles_attempts = 0` $\implies$ preserved as **`None` / `NaN`** (MNAR), **never** `0.0%`!
6. **Total Actions:** $D_{\text{sum}} = 2 + 1 + 0 = 3$; $A_{\text{tot}} = 30 + 2 + 0 + 3 = 35 \implies \text{passing\_volume\_share\_pct} = 100 \times 30 / 35 = \mathbf{85.7143\%}$.

---

**Next Chapter →** [Chapter 3 — The 3 Production ML/DL Models & Partnership Decision Engine](03-ml-models-mathematics-and-cards.md)
