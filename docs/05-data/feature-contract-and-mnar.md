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

Under Rubin's missing-data taxonomy (1976), missing efficiency percentages in football are **Missing Not at Random (MNAR)**: a center back who takes zero shots yields `shot_on_target_pct = 0/0 = NaN` because of tactical role rather than sensor dropout. Zero-filling efficiency percentages falsely marks a non-shooter as a 0% finisher, whereas global median imputation leaks striker habits onto defenders.

> **Warning — Zero-Filling Efficiency vs. Event Rates:** Never collapse an entire DataFrame with `.fillna(0.0)` before running Model 1–3. Only *rate* columns (`*_per90`) safely default to `0.0` when unobserved; conditional ratios (`shot_on_target_pct`, `dribble_success_pct`, `duel_win_pct`) MUST remain `NaN` so `PositionGroupImputer` substitutes the within-position training median (`DEF`, `MID`, or `FWD`) while emitting explicit `*_is_missing` binary flags when missingness exceeds `3%`. **Where semantic imputation stops:** for multi-position hybrids deployed in unfamiliar roles (e.g., an inverted wingback fielding as a winger with zero recorded tackles), `position_group` median reflects defensive norms rather than full midfield distributions until sufficient sample minutes accumulate.

### Annotated Repository Code (`ML Project/src/preprocessing.py#L152-177`)
```python
    def fit(self, X: pd.DataFrame, y: Any = None) -> "PositionGroupImputer":
        cols = self.num_cols if self.num_cols is not None else [
            c for c in X.select_dtypes(include=[np.number]).columns if c != self.group_col
        ]
        self.cols_ = [c for c in cols if c in X.columns]
        self.zero_cols_ = set(self.zero_fill_cols if self.zero_fill_cols is not None else RATE_ZERO_FILL_COLS)
        self.group_medians_ = X.groupby(self.group_col)[self.cols_].median()
        self.global_medians_ = X[self.cols_].median()
        self.flag_cols_ = [
            c for c in MISSING_FLAG_CANDIDATES if c in self.cols_ and X[c].isna().mean() >= 0.03
        ] if self.add_missing_indicators else []
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self.add_missing_indicators and self.flag_cols_:
            for c in self.flag_cols_:
                out[f"{c}_is_missing"] = out[c].isna().astype(np.float32)

        for col in self.cols_:
            if self.semantic and col in self.zero_cols_:
                out[col] = out[col].fillna(0.0)
            else:
                fill_vals = out[self.group_col].map(self.group_medians_[col]).fillna(self.global_medians_[col])
                out[col] = out[col].fillna(fill_vals).fillna(0.0)
        return out
```

Downstream of `PositionGroupImputer`, `ScoutingFeatureEngineer` computes 10 ratio-stabilized domain features (`fe_shot_accuracy_smooth`, `fe_attack_vs_defense_logratio`, `fe_physical_duel_index`, etc.) and `WithinPositionQuantileTransformer` maps continuous features to position-conditional percentiles and $[-3.5, +3.5]$-clipped Gaussian quantiles for neural layers.

---

## 3. Worked Numerical Verification & Exercise

Given a midfielder (`MID`, height `178 cm`, weight `72 kg`) observed over $m = 45.0\text{ min}$ with `passes_total=30`, `passes_key=2`, `shots_total=2`, `shots_on=1`, `goals_total=0`, `assists=1`, `dribbles_attempts=0`, `tackles_total=2`, `tackles_interceptions=1`, `tackles_blocks=0`:

1. $\text{BMI} = 72 / (1.78)^2 = 22.7244\text{ kg/m}^2$.
2. Per-90 factor $= 90.0 / 45.0 = 2.0$, yielding `passes_total_per90 = 60.0` and `goals_assists_per90 = 2.0` (pure assists).
3. `playmaking_to_shooting_ratio` $= 2 / (2 + 2) = 0.5000$ (fixed consistently across CSV and video paths in `CASE-006`).
4. `shot_on_target_pct` $= 100 \times (1 / 2) = 50.0\%$.
5. `dribble_success_pct`: denominator `dribbles_attempts = 0`, preserved strictly as `None` / `NaN` for `PositionGroupImputer`.
6. $D_{\text{sum}} = 3$, $A_{\text{tot}} = 30 + 2 + 0 + 3 = 35$, yielding `passing_volume_share_pct` $= 100 \times (30 / 35) = 85.7143\%$.

> **Exercise (Data Hygiene Verification):** Run `python -m pytest backend/tests/test_new_galacticos_api.py -k "goals_assists" -v` from `W:\Football Project\New Galacticos` and inspect how `custom_eval.py` handles an outfield player row with `shots_total = 0` and `passes_key = 0`.
