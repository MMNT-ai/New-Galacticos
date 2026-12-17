#!/usr/bin/env python3
"""API-Football player-season data collector + Advanced ML Tactical & Scouting Pipeline.

Upgrades over baseline:
1. Fixes passes_accuracy & captaincy loss during multi-club player-season aggregation.
2. Fixes penalty_conversion_pct calculation (API-Football v3 lacks penalty.total; uses scored + missed).
3. Adds Empirical Bayes / Shrinkage Per-90 features (_adj_per90) to prevent low-minute outliers from distorting ML models.
4. Adds Physical & Biometric indices (Exact Age, Prime Distance, Age Valuation Curve, Frame Archetype, Aerial/Physical Presence).
5. Adds Team Context & Carry metrics (Team Goal Share, Shot Share, Key Pass Share, Rating Above Team Average).
6. Adds Tempo-Invariant On-Ball Action Shares (Playmaking vs. Finishing ratio, Link-up Index, Progression proxy).
7. Computes Within-Position Z-Scores (_z_pos) and Percentiles (_pct_pos).
8. Computes 0-100 Affinity Scores across 12 Tactical Roles (e.g., Deep_Lying_Forward, Poacher_Finisher, Target_Man)
   and assigns primary/secondary playing styles for Weak Supervision & Clustering.
9. Supports optional Market Value CSV merging + built-in Cosine Similarity Player Recommender CLI.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

def load_env_api_keys(env_path: Path = Path(".env")) -> List[str]:
    """Load all API_FOOTBALL_KEY* values from .env if present."""
    keys: List[str] = []
    if env_path.exists():
        text = env_path.read_text(encoding="utf-8", errors="ignore")
        for _, val in re.findall(r"(API_FOOTBALL_KEY(?:_\d+)?)\s*=\s*['\"]?([^'\"\s#]+)['\"]?", text):
            if val and val not in keys:
                keys.append(val)
    env_val = os.getenv("API_FOOTBALL_KEY")
    if env_val and env_val not in keys:
        keys.insert(0, env_val)
    return keys


_DISCOVERED_KEYS = load_env_api_keys()
API_FOOTBALL_KEY = _DISCOVERED_KEYS[0] if _DISCOVERED_KEYS else ""
if API_FOOTBALL_KEY:
    os.environ.setdefault("API_FOOTBALL_KEY", API_FOOTBALL_KEY)

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://v3.football.api-sports.io"
ENDPOINT = "players"
DOCUMENTED_PAGE_SIZE = 20

COUNT_FIELDS = [
    "games_appearences",
    "games_lineups",
    "games_minutes",
    "substitutes_in",
    "substitutes_out",
    "substitutes_bench",
    "shots_total",
    "shots_on",
    "goals_total",
    "goals_assists",
    "goals_conceded",
    "goals_saves",
    "passes_total",
    "passes_key",
    "tackles_total",
    "tackles_blocks",
    "tackles_interceptions",
    "duels_total",
    "duels_won",
    "dribbles_attempts",
    "dribbles_success",
    "dribbles_past",
    "fouls_drawn",
    "fouls_committed",
    "cards_yellow",
    "cards_yellowred",
    "cards_red",
    "penalty_won",
    "penalty_commited",
    "penalty_scored",
    "penalty_missed",
    "penalty_saved",
]

PER90_FIELDS = [
    "goals_total",
    "goals_assists",
    "shots_total",
    "shots_on",
    "passes_total",
    "passes_key",
    "tackles_total",
    "tackles_blocks",
    "tackles_interceptions",
    "duels_total",
    "duels_won",
    "dribbles_attempts",
    "dribbles_success",
    "dribbles_past",
    "fouls_drawn",
    "fouls_committed",
    "cards_yellow",
    "cards_red",
    "goals_saves",
    "goals_conceded",
    "penalty_won",
    "penalty_commited",
    "penalty_scored",
    "penalty_missed",
]

PROFILE_FIELDS = [
    "player_id",
    "player_name",
    "player_firstname",
    "player_lastname",
    "player_age",
    "birth_date",
    "birth_place",
    "birth_country",
    "nationality",
    "height",
    "weight",
    "injured",
    "photo",
]

# Key features to standardize within position groups for ML & Role Scoring
POSITION_STANDARDIZED_FEATURES = [
    "non_penalty_goals_adj_per90",
    "goals_assists_adj_per90",
    "shots_total_adj_per90",
    "shots_on_adj_per90",
    "passes_total_adj_per90",
    "passes_key_adj_per90",
    "pass_accuracy_pct",
    "dribbles_attempts_adj_per90",
    "dribbles_success_adj_per90",
    "dribble_success_pct",
    "tackles_total_adj_per90",
    "tackles_interceptions_adj_per90",
    "tackles_blocks_adj_per90",
    "duels_total_adj_per90",
    "duels_won_adj_per90",
    "duel_win_pct",
    "fouls_drawn_adj_per90",
    "fouls_committed_adj_per90",
    "goals_saves_adj_per90",
    "goals_conceded_adj_per90",
    "goal_conversion_pct",
    "playmaking_to_shooting_ratio",
    "height_cm",
    "weight_kg",
    "bmi_proxy",
]


def get_nested(obj: Any, *keys: str, default: Any = None) -> Any:
    """Safely read a nested dict value."""
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current is None else current


def as_number(value: Any) -> float:
    """Convert numeric strings (including values like '7.2' or '75%') to float."""
    if value is None or value == "":
        return np.nan
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if text.endswith("%"):
        text = text[:-1].strip()
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else np.nan


def parse_height_cm(value: Any) -> float:
    """Parse common API values such as '188 cm' or '1.88 m' into centimetres."""
    if value is None:
        return np.nan
    text = str(value).strip().lower()
    number = as_number(text)
    if pd.isna(number):
        return np.nan
    if "m" in text and "cm" not in text and number < 3.0:
        return number * 100.0
    # Guard against implausible API noise
    if number < 140 or number > 225:
        return np.nan
    return number


def parse_weight_kg(value: Any) -> float:
    """Parse common API values such as '86 kg' into kilograms."""
    number = as_number(value)
    if pd.isna(number) or number < 45 or number > 130:
        return np.nan
    return number


def normalize_name(name: Any) -> str:
    """Normalize player/team names for cross-dataset fuzzy matching."""
    if pd.isna(name) or name is None:
        return ""
    text = str(name).lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def flatten_player_stat(
    player_obj: Dict[str, Any],
    stat: Dict[str, Any],
    league_fallback: int,
    season_fallback: int,
) -> Dict[str, Any]:
    """Flatten one player + one statistics block (usually one club)."""
    player = player_obj.get("player") or {}
    birth = player.get("birth") or {}
    team = stat.get("team") or {}
    league = stat.get("league") or {}

    row: Dict[str, Any] = {
        "player_id": player.get("id"),
        "player_name": player.get("name"),
        "player_firstname": player.get("firstname"),
        "player_lastname": player.get("lastname"),
        "player_age": player.get("age"),
        "birth_date": birth.get("date"),
        "birth_place": birth.get("place"),
        "birth_country": birth.get("country"),
        "nationality": player.get("nationality"),
        "height": player.get("height"),
        "weight": player.get("weight"),
        "injured": player.get("injured"),
        "photo": player.get("photo"),
        "team_id": team.get("id"),
        "team_name": team.get("name"),
        "team_logo": team.get("logo"),
        "league_id": league.get("id", league_fallback),
        "league_name": league.get("name"),
        "league_country": league.get("country"),
        "league_logo": league.get("logo"),
        "league_flag": league.get("flag"),
        "season": league.get("season", season_fallback),
    }

    nested_fields = {
        "games": ["appearences", "lineups", "minutes", "number", "position", "rating", "captain"],
        "substitutes": ["in", "out", "bench"],
        "shots": ["total", "on"],
        "goals": ["total", "conceded", "assists", "saves"],
        "passes": ["total", "key", "accuracy"],
        "tackles": ["total", "blocks", "interceptions"],
        "duels": ["total", "won"],
        "dribbles": ["attempts", "success", "past"],
        "fouls": ["drawn", "committed"],
        "cards": ["yellow", "yellowred", "red"],
        "penalty": ["won", "commited", "scored", "missed", "saved"],
    }

    for section, fields in nested_fields.items():
        source = stat.get(section) or {}
        for field in fields:
            row[f"{section}_{field}"] = source.get(field)

    return row


def extract_profiles(items: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per player ID, regardless of how many clubs appear in statistics."""
    rows: Dict[int, Dict[str, Any]] = {}
    for item in items:
        player = item.get("player") or {}
        pid = player.get("id")
        if pid is None:
            continue
        birth = player.get("birth") or {}
        rows[int(pid)] = {
            "player_id": pid,
            "player_name": player.get("name"),
            "player_firstname": player.get("firstname"),
            "player_lastname": player.get("lastname"),
            "player_age": player.get("age"),
            "birth_date": birth.get("date"),
            "birth_place": birth.get("place"),
            "birth_country": birth.get("country"),
            "nationality": player.get("nationality"),
            "height": player.get("height"),
            "weight": player.get("weight"),
            "injured": player.get("injured"),
            "photo": player.get("photo"),
        }
    return pd.DataFrame(list(rows.values()), columns=PROFILE_FIELDS)


def make_features(df: pd.DataFrame, min_minutes: float = 450.0) -> pd.DataFrame:
    """Engineer biometric, per-90, Bayesian-adjusted, efficiency, and tactical style features."""
    out = df.copy()

    numeric_candidates = set(
        COUNT_FIELDS
        + [
            "player_age",
            "games_number",
            "games_rating",
            "passes_accuracy",
            "league_id",
            "season",
            "team_id",
        ]
    )
    for col in numeric_candidates:
        if col in out.columns:
            out[col] = out[col].map(as_number)

    # 1. Biometric & Age Curve Features
    out["height_cm"] = out["height"].map(parse_height_cm) if "height" in out else np.nan
    out["weight_kg"] = out["weight"].map(parse_weight_kg) if "weight" in out else np.nan
    height_m = out["height_cm"] / 100.0
    out["bmi_proxy"] = np.where(
        (height_m > 0) & (out["weight_kg"] > 0),
        out["weight_kg"] / (height_m ** 2),
        np.nan,
    )

    # Exact age calculation relative to season start (Aug 15 of season year)
    if "birth_date" in out.columns and "season" in out.columns:
        bdate = pd.to_datetime(out["birth_date"], errors="coerce")
        ref_date = pd.to_datetime(out["season"].fillna(2026).astype(int).astype(str) + "-08-15", errors="coerce")
        exact_age = (ref_date - bdate).dt.days / 365.2425
        out["age_exact"] = exact_age.fillna(out.get("player_age", np.nan))
    else:
        out["age_exact"] = out.get("player_age", np.nan)

    # Distance from prime age (26.5) and Age Market Multiplier (peaks around 24-26)
    out["age_prime_delta"] = out["age_exact"] - 26.5
    out["age_market_multiplier"] = np.where(
        out["age_exact"].notna(),
        np.clip(1.35 - 0.035 * np.abs(out["age_exact"] - 24.5) ** 1.35, 0.25, 1.35),
        1.0,
    )
    out["career_stage"] = np.select(
        [
            out["age_exact"] < 21.0,
            (out["age_exact"] >= 21.0) & (out["age_exact"] < 24.0),
            (out["age_exact"] >= 24.0) & (out["age_exact"] <= 28.5),
            (out["age_exact"] > 28.5) & (out["age_exact"] <= 32.0),
            out["age_exact"] > 32.0,
        ],
        ["U21_Prospect", "Developing_21_23", "Peak_Prime_24_28", "Experienced_29_32", "Veteran_32_Plus"],
        default="Unknown",
    )

    # Physical Frame Archetype (useful for Target Man vs Agile Winger separation)
    out["physical_frame_type"] = np.select(
        [
            (out["height_cm"] >= 186) & (out["bmi_proxy"] >= 23.2),
            (out["height_cm"] >= 186) & (out["bmi_proxy"] < 23.2),
            (out["height_cm"] < 177) & (out["bmi_proxy"] < 23.5),
            (out["height_cm"] < 177) & (out["bmi_proxy"] >= 23.5),
        ],
        ["Tall_Power_Frame", "Tall_Lean_Frame", "Compact_Agile_Frame", "Compact_Stocky_Frame"],
        default="Standard_Athletic_Frame",
    )

    # 2. Playing Time & Sample Reliability Weights
    minutes = out.get("games_minutes", pd.Series(np.nan, index=out.index)).fillna(0.0)
    appearances = out.get("games_appearences", pd.Series(np.nan, index=out.index))
    out["nineties_played"] = np.where(minutes > 0, minutes / 90.0, 0.0)
    out["is_reliable_sample"] = minutes >= min_minutes
    # Empirical Bayes confidence weight: w = minutes / (minutes + min_minutes)
    out["sample_confidence_weight"] = minutes / (minutes + min_minutes)

    # 3. Position Grouping (Needed early for Position-Shrinkage)
    position_source = (
        "games_position"
        if "games_position" in out.columns
        else ("primary_position" if "primary_position" in out.columns else None)
    )
    if position_source is not None:
        pos = out[position_source].fillna("").astype(str).str.lower()
        out["position_group"] = np.select(
            [
                pos.str.contains("goalkeeper|keeper", regex=True),
                pos.str.contains("defender|defence|defense", regex=True),
                pos.str.contains("midfielder|midfield", regex=True),
                pos.str.contains("attacker|forward|striker", regex=True),
            ],
            ["GK", "DEF", "MID", "FWD"],
            default="UNKNOWN",
        )
    else:
        out["position_group"] = "UNKNOWN"

    # 4. Derived Counting Fields (Penalties, Non-Penalty Goals, Goal Contributions, Defensive Actions)
    if "penalty_scored" in out and "penalty_missed" in out:
        out["penalty_attempts"] = out[["penalty_scored", "penalty_missed"]].sum(axis=1, min_count=1)

    if "goals_total" in out and "penalty_scored" in out:
        pen_scored = out["penalty_scored"].fillna(0.0)
        out["non_penalty_goals"] = np.where(
            out["goals_total"].notna(),
            np.maximum(0.0, out["goals_total"] - pen_scored),
            np.nan,
        )

    if "goals_total" in out and "goals_assists" in out:
        out["goal_contributions"] = out[["goals_total", "goals_assists"]].sum(axis=1, min_count=1)

    if "non_penalty_goals" in out and "goals_assists" in out:
        out["non_penalty_goal_contributions"] = out[["non_penalty_goals", "goals_assists"]].sum(axis=1, min_count=1)

    defensive_cols = [c for c in ["tackles_total", "tackles_blocks", "tackles_interceptions"] if c in out]
    if defensive_cols:
        out["defensive_actions_total"] = out[defensive_cols].sum(axis=1, min_count=1)

    # 5. Raw Per-90s & Bayesian-Adjusted Per-90s (_adj_per90)
    extended_per90_fields = PER90_FIELDS + [
        "non_penalty_goals",
        "goal_contributions",
        "non_penalty_goal_contributions",
        "defensive_actions_total",
    ]
    for col in extended_per90_fields:
        if col in out.columns:
            raw_p90_col = f"{col}_per90"
            out[raw_p90_col] = np.where(minutes > 0, out[col] * 90.0 / minutes, np.nan)

            # Calculate position-group prior mean from reliable players (or all players with >90 mins as fallback)
            reliable_mask = minutes >= min_minutes
            if reliable_mask.sum() >= 10:
                pos_means = out.loc[reliable_mask].groupby("position_group")[raw_p90_col].transform("mean")
                prior_map = out.loc[reliable_mask].groupby("position_group")[raw_p90_col].mean().to_dict()
                global_prior = out.loc[reliable_mask, raw_p90_col].mean()
            else:
                prior_map = out.groupby("position_group")[raw_p90_col].mean().to_dict()
                global_prior = out[raw_p90_col].mean()

            prior_series = out["position_group"].map(prior_map).fillna(global_prior).fillna(0.0)
            w = out["sample_confidence_weight"]
            out[f"{col}_adj_per90"] = np.where(
                out[raw_p90_col].notna(),
                w * out[raw_p90_col] + (1.0 - w) * prior_series,
                np.nan,
            )

    # Defragment frame after bulk per-90 column creation
    out = out.copy()

    # 6. Efficiency & Conversion Ratios
    def ratio_pct(numerator: str, denominator: str, output: str) -> None:
        if numerator in out.columns and denominator in out.columns:
            den = out[denominator]
            out[output] = np.where(den > 0, out[numerator] / den * 100.0, np.nan)

    def ratio(numerator: str, denominator: str, output: str) -> None:
        if numerator in out.columns and denominator in out.columns:
            den = out[denominator]
            out[output] = np.where(den > 0, out[numerator] / den, np.nan)

    ratio_pct("shots_on", "shots_total", "shot_on_target_pct")
    ratio_pct("goals_total", "shots_total", "goal_conversion_pct")
    ratio_pct("non_penalty_goals", "shots_total", "non_penalty_conversion_pct")
    ratio("goals_total", "shots_on", "goals_per_shot_on_target")
    ratio_pct("duels_won", "duels_total", "duel_win_pct")
    ratio_pct("dribbles_success", "dribbles_attempts", "dribble_success_pct")
    ratio_pct("penalty_scored", "penalty_attempts", "penalty_conversion_pct")
    ratio_pct("games_lineups", "games_appearences", "start_rate_pct")
    ratio_pct("substitutes_in", "games_appearences", "sub_appearance_rate_pct")

    if "goals_saves" in out.columns and "goals_conceded" in out.columns:
        shots_faced_gk = out["goals_saves"].fillna(0) + out["goals_conceded"].fillna(0)
        out["gk_save_pct_proxy"] = np.where(
            shots_faced_gk > 0, out["goals_saves"] / shots_faced_gk * 100.0, np.nan
        )

    if "games_minutes" in out and "games_appearences" in out:
        out["minutes_per_appearance"] = np.where(appearances > 0, minutes / appearances, np.nan)

    if "passes_accuracy" in out:
        out["pass_accuracy_pct"] = out["passes_accuracy"].map(as_number)

    # 7. Tempo-Invariant On-Ball Action Shares & Style Indices (Crucial for Harry Kane vs Haaland)
    passes_tot = out.get("passes_total", pd.Series(0.0, index=out.index)).fillna(0.0)
    passes_key = out.get("passes_key", pd.Series(0.0, index=out.index)).fillna(0.0)
    shots_tot = out.get("shots_total", pd.Series(0.0, index=out.index)).fillna(0.0)
    drib_att = out.get("dribbles_attempts", pd.Series(0.0, index=out.index)).fillna(0.0)
    drib_suc = out.get("dribbles_success", pd.Series(0.0, index=out.index)).fillna(0.0)
    def_act = out.get("defensive_actions_total", pd.Series(0.0, index=out.index)).fillna(0.0)
    fouls_drw = out.get("fouls_drawn", pd.Series(0.0, index=out.index)).fillna(0.0)
    fouls_com = out.get("fouls_committed", pd.Series(0.0, index=out.index)).fillna(0.0)

    touch_proxy = passes_tot + shots_tot + drib_att + def_act + fouls_drw
    out["on_ball_involvement_proxy"] = np.where(touch_proxy > 0, touch_proxy, np.nan)
    out["on_ball_involvement_per90"] = np.where(minutes > 0, touch_proxy * 90.0 / minutes, np.nan)

    # Action distribution (sums to ~100% of player's on-ball decisions)
    out["passing_volume_share_pct"] = np.where(touch_proxy > 0, passes_tot / touch_proxy * 100.0, np.nan)
    out["shooting_volume_share_pct"] = np.where(touch_proxy > 0, shots_tot / touch_proxy * 100.0, np.nan)
    out["dribbling_volume_share_pct"] = np.where(touch_proxy > 0, drib_att / touch_proxy * 100.0, np.nan)
    out["defensive_volume_share_pct"] = np.where(touch_proxy > 0, def_act / touch_proxy * 100.0, np.nan)

    # Playmaking vs Finishing balance:
    # High (~0.35-0.60) for Deep-Lying Forwards (Harry Kane) & #10s; Low (<0.20) for pure Poachers (Haaland)
    attacking_decisions = shots_tot + passes_key
    out["playmaking_to_shooting_ratio"] = np.where(
        attacking_decisions > 0, passes_key / attacking_decisions, np.nan
    )
    out["key_pass_per_100_passes"] = np.where(passes_tot > 0, passes_key / passes_tot * 100.0, np.nan)
    out["ball_retention_under_pressure_proxy"] = np.where(
        (drib_att + fouls_drw) > 0,
        (drib_suc + fouls_drw) / (drib_att + fouls_drw) * 100.0,
        np.nan,
    )
    out["defensive_duel_intensity_per90"] = np.where(
        minutes > 0, (def_act + fouls_com) * 90.0 / minutes, np.nan
    )
    out["discipline_cards_weighted_per90"] = np.where(
        minutes > 0,
        (
            out.get("cards_yellow", 0).fillna(0)
            + 2.0 * out.get("cards_yellowred", 0).fillna(0)
            + 3.0 * out.get("cards_red", 0).fillna(0)
        )
        * 90.0
        / minutes,
        np.nan,
    )

    return out


def add_team_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate how much a player carries their team (Share of team goals, shots, key passes, rating delta)."""
    if df.empty or "league_id" not in df.columns or "season" not in df.columns:
        return df

    out = df.copy()
    team_col = "team_id" if "team_id" in out.columns else ("team_ids" if "team_ids" in out.columns else None)
    if team_col is None:
        return out

    group_keys = ["league_id", "season", team_col]
    grouped = out.groupby(group_keys, dropna=False)

    for stat_col, share_name in [
        ("goals_total", "team_goals_share_pct"),
        ("goals_assists", "team_assists_share_pct"),
        ("goal_contributions", "team_goal_contributions_share_pct"),
        ("shots_total", "team_shots_share_pct"),
        ("passes_key", "team_key_passes_share_pct"),
        ("passes_total", "team_passes_share_pct"),
        ("games_minutes", "team_minutes_share_pct"),
    ]:
        if stat_col in out.columns:
            team_sum = grouped[stat_col].transform("sum")
            out[share_name] = np.where(team_sum > 0, out[stat_col] / team_sum * 100.0, np.nan)

    # Rating relative to teammates (identifies standout talents in weaker/mid-table clubs)
    if "games_rating" in out.columns and "games_minutes" in out.columns:
        mins = out["games_minutes"].fillna(0.0)
        valid_rating = out["games_rating"].notna() & (mins > 0)
        out["_weighted_r"] = np.where(valid_rating, out["games_rating"] * mins, np.nan)
        out["_weighted_m"] = np.where(valid_rating, mins, np.nan)
        team_r_sum = out.groupby(group_keys, dropna=False)["_weighted_r"].transform("sum")
        team_m_sum = out.groupby(group_keys, dropna=False)["_weighted_m"].transform("sum")
        out["team_avg_rating"] = np.where(team_m_sum > 0, team_r_sum / team_m_sum, np.nan)
        out["rating_above_team_avg"] = out["games_rating"] - out["team_avg_rating"]
        out = out.drop(columns=["_weighted_r", "_weighted_m"])

    return out


def add_position_standardized_features(df: pd.DataFrame, min_minutes: float = 450.0) -> pd.DataFrame:
    """Compute within-position Z-scores (_z_pos) and 0-100 Percentiles (_pct_pos)."""
    if df.empty or "position_group" not in df.columns:
        return df

    out = df.copy()
    minutes = out.get("games_minutes", pd.Series(0.0, index=out.index)).fillna(0.0)
    reliable = minutes >= min_minutes

    for col in POSITION_STANDARDIZED_FEATURES:
        if col not in out.columns:
            continue
        z_col = f"{col}_z_pos"
        pct_col = f"{col}_pct_pos"
        out[z_col] = np.nan
        out[pct_col] = np.nan

        for pos_group, group_df in out.groupby("position_group", dropna=False):
            idx = group_df.index
            ref_series = group_df.loc[reliable.reindex(idx, fill_value=False), col].dropna()
            if len(ref_series) < 5:
                ref_series = group_df[col].dropna()
            if len(ref_series) < 2:
                continue

            mean_val = ref_series.mean()
            std_val = ref_series.std(ddof=0)
            if std_val > 1e-9:
                z_vals = np.clip((group_df[col] - mean_val) / std_val, -3.5, 3.5)
            else:
                z_vals = pd.Series(0.0, index=idx)

            out.loc[idx, z_col] = z_vals
            # Percentile rank (0 to 100) within position
            out.loc[idx, pct_col] = group_df[col].rank(pct=True, na_option="keep") * 100.0

    return out.copy()


def assign_tactical_archetypes(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 0-100 affinity scores for 12 tactical roles and classify each player's playing style.

    Example:
    - Harry Kane scores high on `role_deep_lying_forward_score` because he combines high FWD finishing
      percentiles with elite FWD passing/key-pass percentiles, high playmaking_to_shooting_ratio, and tall frame.
    - Erling Haaland scores highest on `role_poacher_finisher_score` (extreme shot volume + conversion, low pass share).
    """
    if df.empty:
        return df

    out = df.copy()

    def p(col: str, default: float = 50.0) -> pd.Series:
        pct_col = f"{col}_pct_pos"
        if pct_col in out.columns:
            return out[pct_col].fillna(default)
        return pd.Series(default, index=out.index)

    # --- FORWARD (FWD) ROLES ---
    # 1. Deep-Lying Forward / Complete Link-Up Striker (Harry Kane, Benzema, Firmino)
    out["role_deep_lying_forward_score"] = (
        0.25 * p("non_penalty_goals_adj_per90")
        + 0.25 * p("passes_key_adj_per90")
        + 0.20 * p("passes_total_adj_per90")
        + 0.15 * p("playmaking_to_shooting_ratio")
        + 0.10 * p("goals_assists_adj_per90")
        + 0.05 * p("height_cm")
    )

    # 2. Poacher / Box Finisher (Haaland, Vardy, Osimhen)
    out["role_poacher_finisher_score"] = (
        0.35 * p("non_penalty_goals_adj_per90")
        + 0.25 * p("shots_total_adj_per90")
        + 0.20 * p("goal_conversion_pct")
        + 0.15 * (100.0 - p("passes_total_adj_per90"))
        + 0.05 * (100.0 - p("playmaking_to_shooting_ratio"))
    )

    # 3. Target Man / Aerial Focal Point (Giroud, Weghorst, Calvert-Lewin)
    out["role_target_man_score"] = (
        0.30 * p("height_cm")
        + 0.20 * p("weight_kg")
        + 0.20 * p("duels_won_adj_per90")
        + 0.15 * p("duel_win_pct")
        + 0.15 * p("fouls_drawn_adj_per90")
    )

    # 4. Wide Forward / Inside Dribbler (Salah, Vinicius Jr, Saka)
    out["role_wide_forward_dribbler_score"] = (
        0.30 * p("dribbles_success_adj_per90")
        + 0.20 * p("dribbles_attempts_adj_per90")
        + 0.20 * p("passes_key_adj_per90")
        + 0.15 * p("non_penalty_goals_adj_per90")
        + 0.15 * p("fouls_drawn_adj_per90")
    )

    # --- MIDFIELDER (MID) ROLES ---
    # 5. Advanced Playmaker / #10 (De Bruyne, Odegaard, Bruno Fernandes)
    out["role_advanced_playmaker_score"] = (
        0.35 * p("passes_key_adj_per90")
        + 0.25 * p("goals_assists_adj_per90")
        + 0.15 * p("shots_total_adj_per90")
        + 0.15 * p("dribbles_success_adj_per90")
        + 0.10 * p("non_penalty_goals_adj_per90")
    )

    # 6. Deep-Lying Playmaker / Regista (Kroos, Rodri, Vitinha)
    out["role_deep_lying_playmaker_score"] = (
        0.40 * p("passes_total_adj_per90")
        + 0.30 * p("pass_accuracy_pct")
        + 0.15 * p("passes_key_adj_per90")
        + 0.15 * p("tackles_interceptions_adj_per90")
    )

    # 7. Box-to-Box Midfielder / Engine (Bellingham, Valverde, Barella)
    out["role_box_to_box_midfielder_score"] = (
        0.20 * p("passes_total_adj_per90")
        + 0.20 * p("dribbles_success_adj_per90")
        + 0.20 * p("tackles_total_adj_per90")
        + 0.20 * p("duels_won_adj_per90")
        + 0.20 * p("shots_total_adj_per90")
    )

    # 8. Ball-Winning Destroyer / #6 (Palhinha, Ugarte, Caicedo)
    out["role_ball_winning_destroyer_score"] = (
        0.35 * p("tackles_total_adj_per90")
        + 0.30 * p("tackles_interceptions_adj_per90")
        + 0.20 * p("duels_won_adj_per90")
        + 0.15 * p("duel_win_pct")
    )

    # --- DEFENDER (DEF) ROLES ---
    # 9. Ball-Playing Center Back (Van Dijk, Saliba, Ruben Dias)
    out["role_ball_playing_defender_score"] = (
        0.35 * p("passes_total_adj_per90")
        + 0.25 * p("pass_accuracy_pct")
        + 0.20 * p("duel_win_pct")
        + 0.20 * p("height_cm")
    )

    # 10. Attacking Fullback / Wingback (Alexander-Arnold, Hakimi, Grimaldo)
    out["role_attacking_fullback_score"] = (
        0.30 * p("passes_key_adj_per90")
        + 0.25 * p("dribbles_success_adj_per90")
        + 0.20 * p("goals_assists_adj_per90")
        + 0.15 * p("tackles_total_adj_per90")
        + 0.10 * (100.0 - p("height_cm"))
    )

    # 11. Stopper / No-Nonsense Defender (Tarkowski, Bremer)
    out["role_stopper_defender_score"] = (
        0.30 * p("tackles_blocks_adj_per90")
        + 0.25 * p("tackles_interceptions_adj_per90")
        + 0.25 * p("duels_won_adj_per90")
        + 0.20 * p("height_cm")
    )

    # --- GOALKEEPER (GK) ROLES ---
    # 12. Sweeper Keeper vs Shot Stopper
    out["role_sweeper_keeper_score"] = (
        0.45 * p("passes_total_adj_per90")
        + 0.35 * p("pass_accuracy_pct")
        + 0.20 * p("goals_saves_adj_per90")
    )
    out["role_shot_stopper_gk_score"] = (
        0.60 * p("goals_saves_adj_per90")
        + 0.40 * (100.0 - p("goals_conceded_adj_per90"))
    )

    # Map each position group to its valid candidate roles
    pos_role_map = {
        "FWD": [
            ("Deep_Lying_Forward", "role_deep_lying_forward_score"),
            ("Poacher_Finisher", "role_poacher_finisher_score"),
            ("Target_Man", "role_target_man_score"),
            ("Wide_Forward_Dribbler", "role_wide_forward_dribbler_score"),
        ],
        "MID": [
            ("Advanced_Playmaker_10", "role_advanced_playmaker_score"),
            ("Deep_Lying_Playmaker_Regista", "role_deep_lying_playmaker_score"),
            ("Box_To_Box_Midfielder", "role_box_to_box_midfielder_score"),
            ("Ball_Winning_Destroyer", "role_ball_winning_destroyer_score"),
        ],
        "DEF": [
            ("Ball_Playing_Defender", "role_ball_playing_defender_score"),
            ("Attacking_Fullback_Wingback", "role_attacking_fullback_score"),
            ("Stopper_Defender", "role_stopper_defender_score"),
        ],
        "GK": [
            ("Sweeper_Keeper", "role_sweeper_keeper_score"),
            ("Shot_Stopper_GK", "role_shot_stopper_gk_score"),
        ],
    }

    out["primary_tactical_role"] = "Unclassified"
    out["secondary_tactical_role"] = "None"
    out["primary_role_score"] = np.nan
    out["secondary_role_score"] = np.nan
    out["is_hybrid_tactical_profile"] = False

    for pos_group, role_list in pos_role_map.items():
        mask = out["position_group"] == pos_group
        if not mask.any():
            continue
        score_cols = [col for _, col in role_list]
        role_names = np.array([name for name, _ in role_list])
        scores_matrix = out.loc[mask, score_cols].to_numpy(dtype=float)

        # Sort roles descending per row
        order = np.argsort(-scores_matrix, axis=1)
        best_idx = order[:, 0]
        second_idx = order[:, 1] if len(role_list) > 1 else order[:, 0]

        best_scores = scores_matrix[np.arange(len(scores_matrix)), best_idx]
        second_scores = scores_matrix[np.arange(len(scores_matrix)), second_idx]

        out.loc[mask, "primary_tactical_role"] = role_names[best_idx]
        out.loc[mask, "secondary_tactical_role"] = role_names[second_idx]
        out.loc[mask, "primary_role_score"] = np.round(best_scores, 2)
        out.loc[mask, "secondary_role_score"] = np.round(second_scores, 2)
        out.loc[mask, "is_hybrid_tactical_profile"] = (best_scores - second_scores) <= 5.0

    # Overall Performance & Scouting Value Index (0-100 scale)
    rating_norm = np.clip((out.get("games_rating", pd.Series(6.5, index=out.index)).fillna(6.5) - 5.5) / 3.0 * 100.0, 0, 100)
    role_score = out["primary_role_score"].fillna(50.0)
    reliability = out.get("sample_confidence_weight", pd.Series(0.5, index=out.index)).fillna(0.5)
    age_mult = out.get("age_market_multiplier", pd.Series(1.0, index=out.index)).fillna(1.0)

    out["scouting_performance_index"] = np.round(
        (0.55 * role_score + 0.45 * rating_norm) * (0.4 + 0.6 * reliability), 2
    )
    out["estimated_scouting_value_index"] = np.round(out["scouting_performance_index"] * age_mult, 2)

    return out


def merge_external_market_values(df: pd.DataFrame, market_csv: Optional[Path]) -> pd.DataFrame:
    """Merge external market value / salary CSV (by player_id or normalized player_name + team_name)."""
    out = df.copy()
    if market_csv is None or not market_csv.exists():
        out["market_value_eur"] = np.nan
        out["value_for_money_score"] = np.nan
        return out

    ext = pd.read_csv(market_csv)
    if "market_value_eur" not in ext.columns:
        for alt in ["market_value", "value", "price", "transfer_value"]:
            if alt in ext.columns:
                ext = ext.rename(columns={alt: "market_value_eur"})
                break

    if "market_value_eur" not in ext.columns:
        logging.warning("External market CSV has no 'market_value_eur' or 'price' column. Skipping merge.")
        out["market_value_eur"] = np.nan
        out["value_for_money_score"] = np.nan
        return out

    ext["market_value_eur"] = ext["market_value_eur"].map(as_number)

    if "player_id" in ext.columns and "player_id" in out.columns:
        ext_dedup = ext[["player_id", "market_value_eur"]].dropna(subset=["player_id"]).drop_duplicates("player_id")
        out = out.merge(ext_dedup, on="player_id", how="left")
    elif "player_name" in ext.columns:
        ext["_norm_name"] = ext["player_name"].map(normalize_name)
        out["_norm_name"] = out["player_name"].map(normalize_name)
        ext_dedup = ext[["_norm_name", "market_value_eur"]].drop_duplicates("_norm_name")
        out = out.merge(ext_dedup, on="_norm_name", how="left").drop(columns=["_norm_name"])
    else:
        out["market_value_eur"] = np.nan

    # Value-for-money: Performance per log10(EUR price)
    valid_price = out["market_value_eur"] > 0
    out["value_for_money_score"] = np.where(
        valid_price,
        out["scouting_performance_index"] / np.log10(np.maximum(out["market_value_eur"], 10_000)),
        np.nan,
    )
    return out


def aggregate_to_player_season(team_df: pd.DataFrame, min_minutes: float = 450.0) -> pd.DataFrame:
    """Combine club rows into one player + league + season record without losing pass accuracy or captaincy."""
    if team_df.empty:
        return team_df.copy()

    keys = ["player_id", "league_id", "season"]
    work = team_df.copy()
    for key in keys:
        if key not in work.columns:
            raise ValueError(f"Required aggregation key missing: {key}")

    usable_counts = [c for c in COUNT_FIELDS if c in work.columns]
    for c in usable_counts:
        work[c] = work[c].map(as_number)

    grouped = work.groupby(keys, dropna=False, sort=False)
    agg = (
        grouped[usable_counts].sum(min_count=1).reset_index()
        if usable_counts
        else grouped.size().reset_index(name="_rows")
    )

    metadata = [
        "player_name",
        "player_firstname",
        "player_lastname",
        "player_age",
        "birth_date",
        "birth_place",
        "birth_country",
        "nationality",
        "height",
        "weight",
        "injured",
        "photo",
        "league_name",
        "league_country",
        "league_logo",
        "league_flag",
    ]
    metadata = [c for c in metadata if c in work.columns]
    if metadata:
        meta_df = grouped[metadata].first().reset_index()
        agg = agg.merge(meta_df, on=keys, how="left")

    def unique_join(series: pd.Series) -> str:
        vals = []
        for value in series.dropna().tolist():
            text = str(value).strip()
            if text and text not in vals:
                vals.append(text)
        return " | ".join(vals)

    multi_cols = [c for c in ["team_id", "team_name", "games_position"] if c in work.columns]
    if multi_cols:
        multi = grouped[multi_cols].agg(unique_join).reset_index()
        multi = multi.rename(
            columns={
                "team_id": "team_ids",
                "team_name": "teams_played",
                "games_position": "positions_observed",
            }
        )
        agg = agg.merge(multi, on=keys, how="left")

    if "team_id" in work.columns:
        team_counts = grouped["team_id"].nunique(dropna=True).reset_index(name="team_count")
        agg = agg.merge(team_counts, on=keys, how="left")

    # Retain captaincy status across clubs
    if "games_captain" in work.columns:
        cap = work.assign(_cap=work["games_captain"].fillna(False).astype(bool))
        cap_df = cap.groupby(keys, dropna=False)["_cap"].any().reset_index(name="games_captain")
        agg = agg.merge(cap_df, on=keys, how="left")

    # Minutes-weighted rating
    if "games_rating" in work.columns and "games_minutes" in work.columns:
        rating = work["games_rating"].map(as_number)
        mins = work["games_minutes"].map(as_number).fillna(0.0)
        weighted = work.assign(
            _rating_weighted=np.where(rating.notna(), rating * mins, np.nan),
            _rating_weight=np.where(rating.notna(), mins, np.nan),
        )
        r_sum = weighted.groupby(keys, dropna=False)["_rating_weighted"].sum(min_count=1).reset_index()
        w_sum = weighted.groupby(keys, dropna=False)["_rating_weight"].sum(min_count=1).reset_index()
        r_df = r_sum.merge(w_sum, on=keys, how="left")
        r_df["games_rating"] = np.where(
            r_df["_rating_weight"] > 0, r_df["_rating_weighted"] / r_df["_rating_weight"], np.nan
        )
        agg = agg.merge(r_df[keys + ["games_rating"]], on=keys, how="left")

    # Passes-weighted (fallback to minutes-weighted) pass accuracy so it isn't lost!
    if "passes_accuracy" in work.columns:
        acc = work["passes_accuracy"].map(as_number)
        p_weight = work.get("passes_total", pd.Series(np.nan, index=work.index)).map(as_number)
        m_weight = work.get("games_minutes", pd.Series(np.nan, index=work.index)).map(as_number)
        weight = p_weight.where(p_weight > 0, m_weight).fillna(1.0)
        w_acc = work.assign(
            _acc_weighted=np.where(acc.notna(), acc * weight, np.nan),
            _acc_weight=np.where(acc.notna(), weight, np.nan),
        )
        a_sum = w_acc.groupby(keys, dropna=False)["_acc_weighted"].sum(min_count=1).reset_index()
        aw_sum = w_acc.groupby(keys, dropna=False)["_acc_weight"].sum(min_count=1).reset_index()
        a_df = a_sum.merge(aw_sum, on=keys, how="left")
        a_df["passes_accuracy"] = np.where(
            a_df["_acc_weight"] > 0, a_df["_acc_weighted"] / a_df["_acc_weight"], np.nan
        )
        agg = agg.merge(a_df[keys + ["passes_accuracy"]], on=keys, how="left")

    # Primary position and primary team (by highest minutes played)
    if "games_minutes" in work.columns:
        ranked = work.copy()
        ranked["_mins_rank"] = ranked["games_minutes"].map(as_number).fillna(-1.0)
        ranked = ranked.sort_values("_mins_rank", ascending=False)
        keep_cols = [c for c in ["games_position", "team_id", "team_name"] if c in ranked.columns]
        if keep_cols:
            primary = ranked.drop_duplicates(keys)[keys + keep_cols].rename(
                columns={
                    "games_position": "primary_position",
                    "team_id": "primary_team_id",
                    "team_name": "primary_team_name",
                }
            )
            agg = agg.merge(primary, on=keys, how="left")

    agg = make_features(agg, min_minutes=min_minutes)
    agg = add_position_standardized_features(agg, min_minutes=min_minutes)
    agg = assign_tactical_archetypes(agg)
    return agg


def find_similar_players(
    df: pd.DataFrame,
    target_player_query: str,
    max_price: Optional[float] = None,
    max_age: Optional[float] = None,
    top_k: int = 10,
) -> pd.DataFrame:
    """Cosine-similarity scouting recommender using Position-Standardized Tactical & Physical Vectors."""
    if df.empty:
        return pd.DataFrame()

    query_norm = normalize_name(target_player_query)
    names_norm = df["player_name"].map(normalize_name)
    full_names_norm = (
        df.get("player_firstname", pd.Series("", index=df.index)).fillna("")
        + " "
        + df.get("player_lastname", pd.Series("", index=df.index)).fillna("")
    ).map(normalize_name)

    matches = df[names_norm.str.contains(query_norm, na=False) | full_names_norm.str.contains(query_norm, na=False)]
    if matches.empty:
        logging.error("No player matching '%s' found in the dataset.", target_player_query)
        return pd.DataFrame()

    # Pick the highest-minute match if multiple exist
    target_row = matches.sort_values("games_minutes", ascending=False).iloc[0]
    target_id = target_row["player_id"]
    target_pos = target_row["position_group"]

    # Feature vector: all within-position Z-scores + tactical role scores
    z_cols = [f"{c}_z_pos" for c in POSITION_STANDARDIZED_FEATURES if f"{c}_z_pos" in df.columns]
    role_cols = [c for c in df.columns if c.startswith("role_") and c.endswith("_score")]
    feature_cols = z_cols + role_cols
    if not feature_cols:
        return pd.DataFrame()

    # Restrict candidates to the same position group and reliable minutes
    candidates = df[(df["position_group"] == target_pos) & (df["player_id"] != target_id)].copy()
    if "is_reliable_sample" in candidates.columns and candidates["is_reliable_sample"].sum() >= top_k:
        candidates = candidates[candidates["is_reliable_sample"]].copy()

    if max_age is not None and "age_exact" in candidates.columns:
        candidates = candidates[candidates["age_exact"] <= max_age].copy()
    if max_price is not None and "market_value_eur" in candidates.columns:
        candidates = candidates[candidates["market_value_eur"].isna() | (candidates["market_value_eur"] <= max_price)].copy()

    if candidates.empty:
        return pd.DataFrame()

    # Standardize matrix and compute Cosine Similarity
    target_vec = target_row[feature_cols].fillna(0.0).to_numpy(dtype=float)
    cand_matrix = candidates[feature_cols].fillna(0.0).to_numpy(dtype=float)

    target_norm = np.linalg.norm(target_vec)
    cand_norms = np.linalg.norm(cand_matrix, axis=1)
    denom = np.where((target_norm > 0) & (cand_norms > 0), target_norm * cand_norms, 1.0)
    cosine_sim = np.dot(cand_matrix, target_vec) / denom

    candidates["similarity_pct"] = np.round(np.clip((cosine_sim + 1.0) / 2.0 * 100.0, 0.0, 100.0), 2)
    candidates["target_reference"] = f"{target_row['player_name']} ({target_row['primary_tactical_role']})"

    out_cols = [
        c
        for c in [
            "player_id",
            "player_name",
            "teams_played",
            "team_name",
            "age_exact",
            "height_cm",
            "position_group",
            "primary_tactical_role",
            "secondary_tactical_role",
            "similarity_pct",
            "scouting_performance_index",
            "estimated_scouting_value_index",
            "market_value_eur",
            "value_for_money_score",
            "games_minutes",
            "non_penalty_goals_per90",
            "passes_key_per90",
            "playmaking_to_shooting_ratio",
        ]
        if c in candidates.columns
    ]
    return candidates.sort_values("similarity_pct", ascending=False)[out_cols].head(top_k)


def response_error(payload: Dict[str, Any]) -> Optional[str]:
    errors = payload.get("errors")
    if errors in (None, {}, [], ""):
        return None
    return json.dumps(errors, ensure_ascii=False)


def validate_page(
    payload: Dict[str, Any], requested_page: int, expected_total_pages: Optional[int] = None
) -> Tuple[List[Dict[str, Any]], int]:
    if not isinstance(payload, dict):
        raise RuntimeError("API response is not a JSON object.")
    err = response_error(payload)
    if err:
        raise RuntimeError(f"API returned an error: {err}")

    paging = payload.get("paging") or {}
    current = paging.get("current")
    total = paging.get("total")
    if current is not None and int(current) != requested_page:
        raise RuntimeError(f"Pagination mismatch: requested page {requested_page}, API says current={current}.")
    if total is None:
        raise RuntimeError("API response has no paging.total; refusing to guess the last page.")
    total = int(total)
    if total < 1:
        raise RuntimeError(f"Unexpected paging.total={total} for a non-empty player query.")
    if expected_total_pages is not None and total != expected_total_pages:
        raise RuntimeError(
            f"paging.total changed while collecting pages ({expected_total_pages} -> {total}). "
            "Rerun with --refresh when the competition data is stable."
        )

    items = payload.get("response")
    if not isinstance(items, list):
        raise RuntimeError("API response field is not a list.")
    if len(items) > DOCUMENTED_PAGE_SIZE:
        raise RuntimeError(f"Page {requested_page} returned {len(items)} records; vendor docs say 20 per page.")
    return items, total


def get_remaining_requests(response: requests.Response) -> Optional[str]:
    for key in ("x-ratelimit-requests-remaining", "X-RateLimit-Requests-Remaining", "x-ratelimit-remaining"):
        value = response.headers.get(key)
        if value is not None:
            return str(value)
    return None


def build_resilient_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=2.0,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"Accept": "application/json", "User-Agent": "football-ml-scouting-pipeline/2.0"})
    return session


def fetch_page(
    session: requests.Session,
    api_key: str,
    params: Dict[str, Any],
    delay_seconds: float,
    is_first_request: bool,
) -> Tuple[Dict[str, Any], Optional[str]]:
    if not is_first_request and delay_seconds > 0:
        time.sleep(delay_seconds)

    url = f"{BASE_URL}/{ENDPOINT}"
    response = session.get(url, headers={"x-apisports-key": api_key}, params=params, timeout=(15, 60))

    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After")
        raise RuntimeError(
            f"API returned HTTP 429 (rate limit). Retry-After={retry_after or 'not supplied'}. "
            "Successful pages are cached; rerun later without --refresh to resume."
        )

    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("API response was not valid JSON.") from exc

    err = response_error(payload) if isinstance(payload, dict) else "Invalid JSON structure"
    if err:
        raise RuntimeError(f"API returned an application error: {err}.")

    return payload, get_remaining_requests(response)


def page_fingerprint(items: List[Dict[str, Any]]) -> str:
    ids = [get_nested(item, "player", "id") for item in items]
    canonical = json.dumps(ids, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_or_fetch_page(
    page: int,
    page_file: Path,
    session: requests.Session,
    api_key: str,
    league: int,
    season: int,
    delay_seconds: float,
    force_refresh: bool,
    is_first_api_request: bool,
) -> Tuple[Dict[str, Any], bool, Optional[str]]:
    if page_file.exists() and not force_refresh:
        with page_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        logging.info("Using cached page %s: %s", page, page_file)
        return payload, False, None

    params = {"league": league, "season": season, "page": page}
    payload, remaining = fetch_page(
        session=session,
        api_key=api_key,
        params=params,
        delay_seconds=delay_seconds,
        is_first_request=is_first_api_request,
    )
    page_file.parent.mkdir(parents=True, exist_ok=True)
    with page_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logging.info("Fetched page %s | requests remaining today: %s", page, remaining or "not reported")
    return payload, True, remaining


def collect_all_pages(
    league: int,
    season: int,
    api_key: str,
    output_dir: Path,
    delay_seconds: float,
    force_refresh: bool,
    max_pages: int = 0,
) -> List[Dict[str, Any]]:
    raw_dir = output_dir / "raw_pages"
    raw_dir.mkdir(parents=True, exist_ok=True)

    session = build_resilient_session()

    page1_file = raw_dir / "page_0001.json"
    page1, _, remaining = load_or_fetch_page(
        1, page1_file, session, api_key, league, season, delay_seconds, force_refresh, True
    )
    items1, total_pages = validate_page(page1, 1)
    pages: Dict[int, List[Dict[str, Any]]] = {1: items1}
    seen_player_ids: set[int] = set()
    seen_fingerprints: set[str] = set()

    def check_page(page_number: int, items: List[Dict[str, Any]]) -> None:
        ids: List[int] = []
        for item in items:
            pid = get_nested(item, "player", "id")
            if pid is None:
                raise RuntimeError(f"Page {page_number} contains a record without player.id.")
            ids.append(int(pid))
        if len(ids) != len(set(ids)):
            duplicates_inside = sorted({pid for pid in ids if ids.count(pid) > 1})
            raise RuntimeError(f"Page {page_number} repeats player IDs inside the same page: {duplicates_inside}.")
        overlap = seen_player_ids.intersection(ids)
        if overlap:
            raise RuntimeError(
                f"Pagination integrity failure: page {page_number} repeated player IDs "
                f"from earlier pages: {sorted(overlap)[:20]}."
            )
        fingerprint = page_fingerprint(items)
        if fingerprint in seen_fingerprints:
            raise RuntimeError(f"Pagination integrity failure: page {page_number} is identical to an earlier page.")
        seen_player_ids.update(ids)
        seen_fingerprints.add(fingerprint)

    check_page(1, items1)
    effective_total = min(total_pages, max_pages) if max_pages > 0 else total_pages
    logging.info("Page 1/%s: %s player records. (effective pages to fetch: %s)", total_pages, len(items1), effective_total)

    for page in range(2, effective_total + 1):
        page_file = raw_dir / f"page_{page:04d}.json"
        payload, _, remaining = load_or_fetch_page(
            page, page_file, session, api_key, league, season, delay_seconds, force_refresh, False
        )
        items, _ = validate_page(payload, page, expected_total_pages=total_pages)
        if not items:
            raise RuntimeError(f"Page {page}/{total_pages} is empty even though paging.total says it exists.")
        check_page(page, items)
        pages[page] = items
        logging.info(
            "Page %s/%s: %s NEW player records | cumulative unique players: %s | remaining: %s",
            page,
            total_pages,
            len(items),
            len(seen_player_ids),
            remaining or "not reported",
        )

    all_items: List[Dict[str, Any]] = []
    for page in range(1, effective_total + 1):
        all_items.extend(pages[page])

    manifest = {
        "endpoint": f"GET /{ENDPOINT}",
        "league": league,
        "season": season,
        "total_pages_available": total_pages,
        "pages_fetched": effective_total,
        "documented_page_size": DOCUMENTED_PAGE_SIZE,
        "player_records": len(all_items),
        "unique_player_ids": len(seen_player_ids),
        "pagination_validation": "passed: no player.id repeated across pages",
    }
    with (output_dir / "collection_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return all_items


def save_outputs(
    items: List[Dict[str, Any]],
    league: int,
    season: int,
    output_dir: Path,
    min_minutes: float = 450.0,
    market_csv: Optional[Path] = None,
) -> pd.DataFrame:
    profile_df = extract_profiles(items)

    stat_rows: List[Dict[str, Any]] = []
    for item in items:
        stats = item.get("statistics") or []
        if not isinstance(stats, list):
            continue
        for stat in stats:
            if isinstance(stat, dict):
                stat_rows.append(flatten_player_stat(item, stat, league, season))

    raw_df = pd.DataFrame(stat_rows)
    if raw_df.empty:
        logging.warning("No player statistics rows were returned.")
        raw_df.to_csv(output_dir / "players_team_season_raw.csv", index=False, encoding="utf-8-sig")
        profile_df.to_csv(output_dir / "players_profiles.csv", index=False, encoding="utf-8-sig")
        return pd.DataFrame()

    raw_df["league_id"] = raw_df["league_id"].fillna(league) if "league_id" in raw_df else league
    raw_df["season"] = raw_df["season"].fillna(season) if "season" in raw_df else season

    record_key = ["player_id", "team_id", "league_id", "season"]
    if all(c in raw_df.columns for c in record_key):
        duplicated = raw_df.duplicated(record_key, keep=False)
        if duplicated.any():
            sample = raw_df.loc[duplicated, record_key].head(10).to_dict("records")
            raise RuntimeError(f"Duplicate player-team-league-season blocks found: {sample}")

    # 1. Team-level features + Team Context Shares
    team_features = make_features(raw_df, min_minutes=min_minutes)
    team_features = add_team_context_features(team_features)
    team_features = add_position_standardized_features(team_features, min_minutes=min_minutes)
    team_features = assign_tactical_archetypes(team_features)

    # 2. Aggregated Player-Season features
    player_season_features = aggregate_to_player_season(raw_df, min_minutes=min_minutes)

    # Bring over weighted team context shares from team_features into player_season_features
    context_cols = [
        "team_goals_share_pct",
        "team_assists_share_pct",
        "team_goal_contributions_share_pct",
        "team_shots_share_pct",
        "team_key_passes_share_pct",
        "team_passes_share_pct",
        "rating_above_team_avg",
    ]
    existing_ctx = [c for c in context_cols if c in team_features.columns]
    if existing_ctx:
        ctx_grouped = (
            team_features.groupby(["player_id", "league_id", "season"], dropna=False)[existing_ctx]
            .mean()
            .reset_index()
        )
        player_season_features = player_season_features.merge(
            ctx_grouped, on=["player_id", "league_id", "season"], how="left"
        )

    # 3. Optional External Market Value Merge
    player_season_features = merge_external_market_values(player_season_features, market_csv)

    # Save all outputs
    profile_df.to_csv(output_dir / "players_profiles.csv", index=False, encoding="utf-8-sig")
    raw_df.to_csv(output_dir / "players_team_season_raw.csv", index=False, encoding="utf-8-sig")
    team_features.to_csv(output_dir / "players_team_season_features.csv", index=False, encoding="utf-8-sig")
    player_season_features.to_csv(output_dir / "players_season_features.csv", index=False, encoding="utf-8-sig")

    logging.info("Saved %s player profiles", len(profile_df))
    logging.info("Saved %s player-team-season rows", len(team_features))
    logging.info("Saved %s aggregated ML player-season rows", len(player_season_features))
    logging.info("Output folder: %s", output_dir.resolve())
    return player_season_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect API-Football player season pages, engineer tactical ML features, and run similarity scouting."
    )
    parser.add_argument("--league", type=int, default=39, help="API-Football league ID (default: 39 = Premier League)")
    parser.add_argument("--season", type=int, default=2026, help="Season starting year, e.g. 2026")
    parser.add_argument("--api-key", default=os.getenv("API_FOOTBALL_KEY"), help="API key or API_FOOTBALL_KEY env var")
    parser.add_argument("--delay", type=float, default=6.5, help="Seconds between API requests (default: 6.5)")
    parser.add_argument("--outdir", default="data/api_football", help="Base output directory")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached pages and re-download")
    parser.add_argument("--min-minutes", type=float, default=450.0, help="Minutes threshold for Bayesian shrinkage & reliable sample flag")
    parser.add_argument("--market-csv", type=Path, default=None, help="Optional CSV with player_id/player_name and market_value_eur")
    parser.add_argument("--find-similar", type=str, default=None, help="Player name to run tactical similarity scouting for (e.g., 'Harry Kane')")
    parser.add_argument("--max-price", type=float, default=None, help="Max market_value_eur filter for similarity recommendations")
    parser.add_argument("--max-age", type=float, default=None, help="Max age filter for similarity recommendations")
    parser.add_argument("--top-k", type=int, default=10, help="Number of similar players to return")
    parser.add_argument("--max-pages", type=int, default=3, help="Max pages to fetch (free plan limit is 3; set 0 for unlimited)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    output_dir = Path(args.outdir) / f"league_{args.league}_season_{args.season}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Allow offline re-engineering or similarity search if raw pages are already cached
    has_cache = (output_dir / "raw_pages" / "page_0001.json").exists()
    if not args.api_key and not has_cache:
        logging.error("Missing API key. Set it first: $env:API_FOOTBALL_KEY = \"YOUR_API_KEY\"")
        return 2

    try:
        items = collect_all_pages(
            league=args.league,
            season=args.season,
            api_key=args.api_key or "",
            output_dir=output_dir,
            delay_seconds=args.delay,
            force_refresh=args.refresh,
            max_pages=args.max_pages,
        )
        player_season_df = save_outputs(
            items=items,
            league=args.league,
            season=args.season,
            output_dir=output_dir,
            min_minutes=args.min_minutes,
            market_csv=args.market_csv,
        )

        if args.find_similar and not player_season_df.empty:
            recs = find_similar_players(
                df=player_season_df,
                target_player_query=args.find_similar,
                max_price=args.max_price,
                max_age=args.max_age,
                top_k=args.top_k,
            )
            if not recs.empty:
                recs_path = output_dir / f"scouting_similar_to_{normalize_name(args.find_similar).replace(' ', '_')}.csv"
                recs.to_csv(recs_path, index=False, encoding="utf-8-sig")
                logging.info("Top %s similar players to '%s':\n%s", len(recs), args.find_similar, recs.to_string(index=False))
                logging.info("Saved scouting report to: %s", recs_path)

    except Exception as exc:
        logging.exception("Pipeline stopped: %s", exc)
        return 1

    logging.info("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())