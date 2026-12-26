"""Build the exact 41-column model input (INPUT_COLS_41) from raw Sofascore
season totals.

Raw input: one row per player x team x league-season segment, with the
count columns listed in COUNT_COLS plus identifiers, position_code
(G/D/M/F), height_cm, weight_kg and date_of_birth. Goalkeepers and
low-minute players MUST be present in the raw file: team-share
denominators are computed over every player of the team before the
>=450-minute / outfield filter is applied to the output.

Rules (from the project schema):
- position_group is DEF/MID/FWD only; goalkeepers never reach the output.
- goals_assists_per90 is assists only (API-Football naming trap).
- A percentage with a zero denominator is NaN, never 0.0 (MNAR), except
  playmaking_to_shooting_ratio which is 0.0 when shots+key passes = 0.
- *_pct columns are on a 0-100 scale; playmaking_to_shooting_ratio 0-1.
- A percentage that comes out >100 (inconsistent source data) is NaN,
  matching the training pipeline's cleaning rule.
- Count fields that Sofascore omits for a player mean 0, unless the
  field is absent for the whole league-season (no coverage), in which
  case it stays NaN for that league.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INPUT_COLS_41 = [
    "position_group",
    "height_cm", "weight_kg", "bmi_proxy",
    "shot_on_target_pct", "non_penalty_conversion_pct", "duel_win_pct",
    "dribble_success_pct",
    "passing_volume_share_pct", "shooting_volume_share_pct",
    "dribbling_volume_share_pct", "defensive_volume_share_pct",
    "playmaking_to_shooting_ratio", "key_pass_per_100_passes",
    "ball_retention_under_pressure_proxy",
    "on_ball_involvement_per90", "defensive_duel_intensity_per90",
    "discipline_cards_weighted_per90",
    "non_penalty_goals_per90", "goals_assists_per90", "shots_total_per90",
    "shots_on_per90", "passes_total_per90", "passes_key_per90",
    "dribbles_attempts_per90", "dribbles_success_per90",
    "tackles_total_per90", "tackles_interceptions_per90",
    "tackles_blocks_per90", "duels_total_per90", "duels_won_per90",
    "fouls_drawn_per90", "fouls_committed_per90",
    "team_goals_share_pct", "team_assists_share_pct", "team_shots_share_pct",
    "team_key_passes_share_pct", "team_passes_share_pct",
    "penalty_scored_per90", "cards_yellow_per90",
    "team_goal_contributions_share_pct",
]
assert len(INPUT_COLS_41) == 41

ID_COLS = [
    "league_key", "league_name", "season_label",
    "sofascore_tournament_id", "sofascore_season_id",
    "player_id", "player_name", "team_id", "team_name",
    "date_of_birth",
]
OPTIONAL_COLS = [
    "age_exact", "games_minutes", "league_power_rating",
    "start_rate_pct", "minutes_per_appearance",
    "appearances", "matches_started",
]

COUNT_COLS = [
    "appearances", "matches_started", "minutes_played",
    "goals", "assists", "penalty_goals",
    "total_shots", "shots_on_target", "key_passes", "total_passes",
    "dribbles_attempts", "dribbles_success",
    "tackles", "interceptions", "blocks",
    "duels_won", "duels_total",
    "fouls_drawn", "fouls_committed",
    "yellow_cards", "red_cards",
]

POSITION_MAP = {"D": "DEF", "M": "MID", "F": "FWD"}
AGE_REFERENCE_DATE = pd.Timestamp("2026-01-01")
MIN_MINUTES = 450


def _pct(num: pd.Series, den: pd.Series) -> pd.Series:
    out = (num / den.replace(0, np.nan)) * 100.0
    return out.where((out >= 0) & (out <= 100.0001)).clip(upper=100.0)


def _per90(count: pd.Series, minutes: pd.Series) -> pd.Series:
    return count * (90.0 / minutes.replace(0, np.nan))


def aggregate_segments(raw: pd.DataFrame) -> pd.DataFrame:
    """Sum count columns over segments of the same player/team/league
    (e.g. Liga MX Apertura + Clausura). Identifiers/biometrics keep the
    first non-null value."""
    keys = ["league_key", "player_id", "team_id"]

    def _sum_min1(s: pd.Series) -> float:
        return s.sum(min_count=1)  # all-NaN stays NaN (no coverage)

    def _first_non_null(s: pd.Series):
        nn = s.dropna()
        return nn.iloc[0] if len(nn) else np.nan

    agg: dict = {c: _sum_min1 for c in COUNT_COLS if c in raw.columns}
    for c in raw.columns:
        if c not in keys and c not in agg:
            agg[c] = _first_non_null
    return raw.groupby(keys, as_index=False, dropna=False).agg(agg)


def build(raw: pd.DataFrame) -> pd.DataFrame:
    df = aggregate_segments(raw.copy())

    for c in COUNT_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Omitted count = 0, unless the whole league-season lacks the field.
    for c in COUNT_COLS:
        league_has = df.groupby("league_key")[c].transform(
            lambda s: s.notna().any())
        df.loc[league_has & df[c].isna(), c] = 0.0

    df["position_group"] = df["position_code"].map(POSITION_MAP)

    # Biometrics with sanity ranges; anything outside is missing.
    df["height_cm"] = pd.to_numeric(df.get("height_cm"), errors="coerce")
    df["weight_kg"] = pd.to_numeric(df.get("weight_kg"), errors="coerce")
    df.loc[~df["height_cm"].between(140, 220), "height_cm"] = np.nan
    df.loc[~df["weight_kg"].between(40, 130), "weight_kg"] = np.nan
    df["bmi_proxy"] = df["weight_kg"] / (df["height_cm"] / 100.0) ** 2

    np_goals = (df["goals"] - df["penalty_goals"]).clip(lower=0)
    defensive_sum = df["tackles"] + df["interceptions"] + df["blocks"]
    total_actions = (df["total_passes"] + df["total_shots"]
                     + df["dribbles_attempts"] + defensive_sum)
    minutes = df["minutes_played"]

    df["shot_on_target_pct"] = _pct(df["shots_on_target"], df["total_shots"])
    df["non_penalty_conversion_pct"] = _pct(np_goals, df["total_shots"])
    df["duel_win_pct"] = _pct(df["duels_won"], df["duels_total"])
    df["dribble_success_pct"] = _pct(df["dribbles_success"],
                                     df["dribbles_attempts"])
    df["passing_volume_share_pct"] = _pct(df["total_passes"], total_actions)
    df["shooting_volume_share_pct"] = _pct(df["total_shots"], total_actions)
    df["dribbling_volume_share_pct"] = _pct(df["dribbles_attempts"],
                                            total_actions)
    df["defensive_volume_share_pct"] = _pct(defensive_sum, total_actions)

    playmaking_den = df["total_shots"] + df["key_passes"]
    df["playmaking_to_shooting_ratio"] = np.where(
        playmaking_den.fillna(0) == 0, 0.0,
        df["key_passes"] / playmaking_den)
    df["key_pass_per_100_passes"] = _pct(df["key_passes"], df["total_passes"])
    df["ball_retention_under_pressure_proxy"] = _pct(
        df["dribbles_success"] + df["fouls_drawn"],
        df["dribbles_attempts"] + df["fouls_drawn"] + df["fouls_committed"])

    df["on_ball_involvement_per90"] = _per90(
        df["total_passes"] + df["total_shots"] + df["dribbles_attempts"],
        minutes)
    df["defensive_duel_intensity_per90"] = _per90(
        defensive_sum + df["duels_total"], minutes)
    df["discipline_cards_weighted_per90"] = _per90(
        df["yellow_cards"] + 2 * df["red_cards"], minutes)
    df["non_penalty_goals_per90"] = _per90(np_goals, minutes)
    df["goals_assists_per90"] = _per90(df["assists"], minutes)  # assists ONLY
    df["shots_total_per90"] = _per90(df["total_shots"], minutes)
    df["shots_on_per90"] = _per90(df["shots_on_target"], minutes)
    df["passes_total_per90"] = _per90(df["total_passes"], minutes)
    df["passes_key_per90"] = _per90(df["key_passes"], minutes)
    df["dribbles_attempts_per90"] = _per90(df["dribbles_attempts"], minutes)
    df["dribbles_success_per90"] = _per90(df["dribbles_success"], minutes)
    df["tackles_total_per90"] = _per90(df["tackles"], minutes)
    df["tackles_interceptions_per90"] = _per90(df["interceptions"], minutes)
    df["tackles_blocks_per90"] = _per90(df["blocks"], minutes)
    df["duels_total_per90"] = _per90(df["duels_total"], minutes)
    df["duels_won_per90"] = _per90(df["duels_won"], minutes)
    df["fouls_drawn_per90"] = _per90(df["fouls_drawn"], minutes)
    df["fouls_committed_per90"] = _per90(df["fouls_committed"], minutes)
    df["penalty_scored_per90"] = _per90(df["penalty_goals"], minutes)
    df["cards_yellow_per90"] = _per90(df["yellow_cards"], minutes)

    # Team shares: denominator over ALL team players in the league-season
    # (goalkeepers and low-minute players included), before filtering.
    team = df.groupby(["league_key", "team_id"])
    team_goals = team["goals"].transform("sum")
    team_assists = team["assists"].transform("sum")
    team_shots = team["total_shots"].transform("sum")
    team_key = team["key_passes"].transform("sum")
    team_passes = team["total_passes"].transform("sum")
    df["team_goals_share_pct"] = _pct(df["goals"], team_goals)
    df["team_assists_share_pct"] = _pct(df["assists"], team_assists)
    df["team_shots_share_pct"] = _pct(df["total_shots"], team_shots)
    df["team_key_passes_share_pct"] = _pct(df["key_passes"], team_key)
    df["team_passes_share_pct"] = _pct(df["total_passes"], team_passes)
    df["team_goal_contributions_share_pct"] = _pct(
        df["goals"] + df["assists"], team_goals + team_assists)

    # Optional columns.
    dob = pd.to_datetime(df.get("date_of_birth"), errors="coerce")
    df["age_exact"] = (AGE_REFERENCE_DATE - dob).dt.days / 365.25
    df["games_minutes"] = minutes
    df["start_rate_pct"] = _pct(df["matches_started"], df["appearances"])
    df["minutes_per_appearance"] = minutes / df["appearances"].replace(
        0, np.nan)

    out = df[df["position_group"].isin(["DEF", "MID", "FWD"])
             & (df["minutes_played"] >= MIN_MINUTES)].copy()
    cols = ID_COLS + OPTIONAL_COLS + INPUT_COLS_41
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    return out[cols].sort_values(
        ["league_key", "team_name", "player_name"]).reset_index(drop=True)
