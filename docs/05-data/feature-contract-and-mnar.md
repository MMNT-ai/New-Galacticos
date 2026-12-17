# The 41-Feature ML Contract and Semantic MNAR Imputation

**Authoritative Definition:** `pitch-replay/scouting_features/contracts.py` (`ML_INPUT_COLUMNS_41`) and `ML Project/src/preprocessing.py`.

Every ingestion path (API-Football CSV, NextGen CSV, custom manual form, batch CSV upload, ESPN/Wikipedia web lookup, and broadcast video CV) adapts its input into the exact 41 ordered columns below before calling `MLScoutingService`.

---

## 1. Canonical 41-Column Schema

Let $D_{\text{sum}} = \text{tackles\_total} + \text{tackles\_interceptions} + \text{tackles\_blocks}$, $A_{\text{tot}} = \text{passes\_total} + \text{shots\_total} + \text{dribbles\_attempts} + D_{\text{sum}}$, and for any raw event count $c \ge 0$ observed over $m > 0$ active minutes, let $r_{90}(c, m) = c \times \frac{90.0}{m}$.

All percentage columns (`*_pct`) are strictly clamped to $[0.0, 100.0]$. Whenever a denominator equals $0$, the ratio is preserved as `None` / `NaN` (never coerced to `0.0%` or $\infty$).

### Group A: Categorical and Biometrics (Columns 1-4)
| # | Column Name | Domain / Units | Formula | MNAR Imputation Rule |
|---:|---|---|---|---|
| 1 | `position_group` | $\{\text{DEF}, \text{MID}, \text{FWD}\}$ | Required outfield position | No imputation (`GK` excluded) |
| 2 | `height_cm` | $\text{cm}$ | Observed height | Within-position training median |
| 3 | `weight_kg` | $\text{kg}$ | Observed mass | Within-position training median |
| 4 | `bmi_proxy` | $\text{kg/m}^2$ | $\text{weight\_kg} / (\text{height\_cm}/100)^2$ | Within-position training median |

### Group B: Efficiency and Volume Share Ratios (Columns 5-15)
| # | Column Name | Exact Formula | Bounds |
|---:|---|---|---|
| 5 | `shot_on_target_pct` | $100 \cdot \text{shots\_on} / \text{shots\_total}$ | $[0, 100]$ or `NaN` |
| 6 | `non_penalty_conversion_pct` | $100 \cdot \text{non\_penalty\_goals} / \text{shots\_total}$ | $[0, 100]$ or `NaN` |
| 7 | `duel_win_pct` | $100 \cdot \text{duels\_won} / \text{duels\_total}$ | $[0, 100]$ or `NaN` |
| 8 | `dribble_success_pct` | $100 \cdot \text{dribbles\_success} / \text{dribbles\_attempts}$ | $[0, 100]$ or `NaN` |
| 9 | `passing_volume_share_pct` | $100 \cdot \text{passes\_total} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 10 | `shooting_volume_share_pct` | $100 \cdot \text{shots\_total} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 11 | `dribbling_volume_share_pct` | $100 \cdot \text{dribbles\_attempts} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 12 | `defensive_volume_share_pct` | $100 \cdot D_{\text{sum}} / A_{\text{tot}}$ | $[0, 100]$ or `NaN` |
| 13 | `playmaking_to_shooting_ratio` | $\text{passes\_key} / (\text{shots\_total} + \text{passes\_key})$ (`0.0` if denom $= 0$) | $[0, 1]$ |
| 14 | `key_pass_per_100_passes` | $100 \cdot \text{passes\_key} / \text{passes\_total}$ | $[0, 100]$ or `NaN` |
| 15 | `ball_retention_under_pressure_proxy` | $100 \cdot \frac{\text{dribbles\_success} + \text{fouls\_drawn}}{\text{dribbles\_attempts} + \text{fouls\_drawn} + \text{fouls\_committed}}$ | $[0, 100]$ or `NaN` |

### Group C: Per-90 Action Rates (Columns 16-35)
| # | Column Name(s) | Definition |
|---:|---|---|
| 16 | `on_ball_involvement_per90` | $r_{90}(\text{passes\_total} + \text{shots\_total} + \text{dribbles\_attempts},\, m)$ |
| 17 | `defensive_duel_intensity_per90` | $r_{90}(D_{\text{sum}} + \text{duels\_total},\, m)$ |
| 18 | `discipline_cards_weighted_per90` | $r_{90}(\text{cards\_yellow} + 2\cdot\text{cards\_red},\, m)$ |
| 19 | `non_penalty_goals_per90` | $r_{90}(\max(0, \text{goals\_total} - \text{penalty\_scored}),\, m)$ |
| 20 | `goals_assists_per90` | **Pure assists per 90** (API-Football flattened `goals.assists`; verified in `CASE-001`) |
| 21-22 | `shots_total_per90`, `shots_on_per90` | Total shots and shots on target per 90 |
| 23-24 | `passes_total_per90`, `passes_key_per90` | Total passes and key passes per 90 |
| 25-26 | `dribbles_attempts_per90`, `dribbles_success_per90` | Dribble take-ons attempted and completed per 90 |
| 27-29 | `tackles_total_per90`, `tackles_interceptions_per90`, `tackles_blocks_per90` | Defensive tackles, interceptions, and blocks per 90 |
| 30-31 | `duels_total_per90`, `duels_won_per90` | Physical duels contested and won per 90 |
| 32-33 | `fouls_drawn_per90`, `fouls_committed_per90` | Fouls suffered and committed per 90 |
| 34-35 | `penalty_scored_per90`, `cards_yellow_per90` | Penalties scored and yellow cards per 90 |

### Group D: Team Share Percentages (Columns 36-41)
| # | Column Name | Exact Formula |
|---:|---|---|
| 36 | `team_goals_share_pct` | $100 \cdot \text{goals\_total} / \text{team\_goals}$ |
| 37 | `team_assists_share_pct` | $100 \cdot \text{assists} / \text{team\_assists}$ |
| 38 | `team_shots_share_pct` | $100 \cdot \text{shots\_total} / \text{team\_shots}$ |
| 39 | `team_key_passes_share_pct` | $100 \cdot \text{passes\_key} / \text{team\_key\_passes}$ |
| 40 | `team_passes_share_pct` | $100 \cdot \text{passes\_total} / \text{team\_passes}$ |
| 41 | `team_goal_contributions_share_pct` | $100 \cdot (\text{goals\_total} + \text{assists}) / (\text{team\_goals} + \text{team\_assists})$ |

---

## 2. Semantic MNAR Imputation and Preprocessing Pipeline

Under Rubin's missing-data taxonomy (1976), missing efficiency percentages in football are Missing Not at Random (MNAR): a center back who takes zero shots yields `shot_on_target_pct = 0/0 = NaN` because of tactical role rather than sensor failure. Zero-filling efficiency percentages falsely signals poor finishing, while global median imputation assigns forward-like shooting rates to defenders.

`ML Project/src/preprocessing.py` implements a two-branch preprocessing graph fitted strictly on training splits:
1. **`PositionGroupImputer`:** Imputes missing action rates (`*_per90`) to `0.0`, and imputes missing percentages and biometrics (`*_pct`, `height_cm`, `weight_kg`, `bmi_proxy`) using within-position medians computed separately for `DEF`, `MID`, and `FWD`.
2. **`DomainFeatureEngineer`:** Appends within-position quantile ranks (`*_pos_q` in $[0,1]$) and composite shooting, creative, and defensive indices.
3. **Tree vs Neural Branches:** Gradient-boosted trees (`prep_tree`) consume raw scale plus position one-hot encoding; neural models (`prep_nn`) apply `QuantileTransformer(output_distribution="normal")` clipped to $[-3.5, +3.5]$ so short-minute per-90 outliers cannot distort gradients or cosine embeddings.

---

## 3. Worked Numerical Verification

Given a midfielder (`MID`, height `178 cm`, weight `72 kg`) observed over $m = 45.0\text{ min}$ with `passes_total=30`, `passes_key=2`, `shots_total=2`, `shots_on=1`, `goals_total=0`, `assists=1`, `dribbles_attempts=0`, `tackles_total=2`, `tackles_interceptions=1`, `tackles_blocks=0`:

1. $\text{BMI} = 72 / (1.78)^2 = 22.7244\text{ kg/m}^2$.
2. Per-90 factor $= 90.0 / 45.0 = 2.0$, yielding `passes_total_per90 = 60.0` and `goals_assists_per90 = 2.0` (pure assists).
3. `playmaking_to_shooting_ratio` $= 2 / (2 + 2) = 0.5000$.
4. `shot_on_target_pct` $= 100 \times (1 / 2) = 50.0\%$.
5. `dribble_success_pct`: denominator `dribbles_attempts = 0`, preserved as `None` / `NaN` for `PositionGroupImputer`.
6. $D_{\text{sum}} = 3$, $A_{\text{tot}} = 30 + 2 + 0 + 3 = 35$, yielding `passing_volume_share_pct` $= 100 \times (30 / 35) = 85.7143\%$.
