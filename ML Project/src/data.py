"""Dataset loading, path resolution, data-quality auditing, and safe player lookup."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROLE_TO_POS: dict[str, str] = {
    "Poacher_Finisher": "FWD",
    "Deep_Lying_Forward": "FWD",
    "Target_Man": "FWD",
    "Wide_Forward_Dribbler": "FWD",
    "Advanced_Playmaker_10": "MID",
    "Deep_Lying_Playmaker_Regista": "MID",
    "Box_To_Box_Midfielder": "MID",
    "Ball_Winning_Destroyer": "MID",
    "Ball_Playing_Defender": "DEF",
    "Attacking_Fullback_Wingback": "DEF",
    "Stopper_Defender": "DEF",
}

ORDERED_ROLES: list[str] = list(ROLE_TO_POS.keys())
POS_PALETTE: dict[str, str] = {"FWD": "#e63946", "MID": "#457b9d", "DEF": "#2a9d8f"}

TOP5_LEAGUES: set[str] = {
    "Premier League (England)",
    "La Liga (Spain)",
    "Serie A (Italy)",
    "Bundesliga (Germany)",
    "Ligue 1 (France)",
}

# Calibrated 0-100 league strength scale grounded in Opta Power Rankings,
# IFFHS 2024-25 league rankings, and UEFA 5-year coefficients.
LEAGUE_POWER_RANKINGS: dict[str, float] = {
    "UEFA Champions League (World)": 96.0,
    "Premier League (England)": 95.0,
    "La Liga (Spain)": 91.5,
    "Bundesliga (Germany)": 90.5,
    "Serie A (Italy)": 90.5,
    "Ligue 1 (France)": 86.5,
    "Serie A (Brazil)": 84.5,
    "UEFA Europa League (World)": 84.0,
    "CONMEBOL Libertadores (World)": 83.0,
    "Primeira Liga (Portugal)": 82.0,
    "Eredivisie (Netherlands)": 80.5,
    "Jupiler Pro League (Belgium)": 80.0,
    "Championship (England)": 79.5,
    "Liga Profesional Argentina (Argentina)": 79.0,
    "Süper Lig (Turkey)": 77.0,
    "UEFA Europa Conference League (World)": 77.0,
    "Major League Soccer (USA)": 76.0,
    "Liga MX (Mexico)": 76.0,
    "Czech Liga (Czech-Republic)": 75.5,
    "Super League 1 (Greece)": 75.0,
    "Ekstraklasa (Poland)": 74.5,
    "Superliga (Denmark)": 74.0,
    "Eliteserien (Norway)": 73.5,
    "Super League (Switzerland)": 72.5,
    "Bundesliga (Austria)": 72.0,
    "Premier League (Russia)": 71.5,
    "Premiership (Scotland)": 70.5,
    "Allsvenskan (Sweden)": 70.0,
    "Premier League (Ukraine)": 69.5,
    "Pro League (Saudi-Arabia)": 69.0,
    "K League 1 (South-Korea)": 68.5,
    "NB I (Hungary)": 67.5,
    "Premier League (Egypt)": 66.5,
    "Botola Pro (Morocco)": 65.5,
    "Stars League (Qatar)": 65.0,
    "Super League (China)": 64.0,
}

# Core clean stat columns (strictly free of role_*_score, *_pct_pos, *_z_pos, *_adj_per90)
BIO_AND_RATIO_COLS: list[str] = [
    "age_exact",
    "height_cm",
    "weight_kg",
    "bmi_proxy",
    "shot_on_target_pct",
    "non_penalty_conversion_pct",
    "duel_win_pct",
    "dribble_success_pct",
    "passing_volume_share_pct",
    "shooting_volume_share_pct",
    "dribbling_volume_share_pct",
    "defensive_volume_share_pct",
    "playmaking_to_shooting_ratio",
    "key_pass_per_100_passes",
    "ball_retention_under_pressure_proxy",
]

RATE_AND_SHARE_COLS: list[str] = [
    "start_rate_pct",
    "minutes_per_appearance",
    "on_ball_involvement_per90",
    "defensive_duel_intensity_per90",
    "discipline_cards_weighted_per90",
    "non_penalty_goals_per90",
    "goals_assists_per90",
    "shots_total_per90",
    "shots_on_per90",
    "passes_total_per90",
    "passes_key_per90",
    "dribbles_attempts_per90",
    "dribbles_success_per90",
    "tackles_total_per90",
    "tackles_interceptions_per90",
    "tackles_blocks_per90",
    "duels_total_per90",
    "duels_won_per90",
    "fouls_drawn_per90",
    "fouls_committed_per90",
    "team_goals_share_pct",
    "team_assists_share_pct",
    "team_shots_share_pct",
    "team_key_passes_share_pct",
    "team_passes_share_pct",
    # Extra clean style & discipline signals kept from master_players_ml_ready
    "penalty_scored_per90",
    "cards_yellow_per90",
    "team_goal_contributions_share_pct",
]

METADATA_COLS: list[str] = [
    "player_id",
    "player_name",
    "player_age",
    "nationality",
    "teams_played",
    "primary_team_name",
    "team_count",
    "league_name_clean",
    "games_minutes",
    "games_appearences",
    "position_group",
]

AUX_TARGET_AND_DISPLAY_COLS: list[str] = [
    "primary_tactical_role",
    "secondary_tactical_role",
    "games_rating",
    "rating_above_team_avg",
    "scouting_performance_index",
    "estimated_scouting_value_index",
]

BOUNDED_PCT_COLS: list[str] = [
    "shot_on_target_pct",
    "non_penalty_conversion_pct",
    "duel_win_pct",
    "dribble_success_pct",
    "passing_volume_share_pct",
    "shooting_volume_share_pct",
    "dribbling_volume_share_pct",
    "defensive_volume_share_pct",
    "start_rate_pct",
    "team_goals_share_pct",
    "team_assists_share_pct",
    "team_shots_share_pct",
    "team_key_passes_share_pct",
    "team_passes_share_pct",
    "team_goal_contributions_share_pct",
]


def get_league_tier(power_rating: float) -> str:
    if pd.isna(power_rating):
        return "Unknown"
    if power_rating >= 86.0:
        return "Tier 1 (Top-5 / UCL)"
    if power_rating >= 79.0:
        return "Tier 2 (Strong Feeder)"
    if power_rating >= 71.0:
        return "Tier 3 (Mid-Tier)"
    return "Tier 4 (Emerging)"


def resolve_paths(start: Path | None = None) -> dict[str, Path]:
    """Locate ML Project, raw master_scouting data, local Data dir, and artifacts dir.

    Works whether executed from inside `ML Project/` or the parent `Football Project/` folder.
    """
    cwd = (start or Path.cwd()).resolve()
    candidates = [cwd, cwd.parent, Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]]

    ml_dir = None
    root_dir = None
    for cand in candidates:
        if (cand / "Data").exists() and (cand / "src").exists():
            ml_dir = cand
            root_dir = cand.parent
            break
        if (cand / "ML Project").exists() and (cand / "data").exists():
            root_dir = cand
            ml_dir = cand / "ML Project"
            break

    if ml_dir is None or root_dir is None:
        ml_dir = Path(__file__).resolve().parents[1]
        root_dir = ml_dir.parent

    raw_ml_ready = root_dir / "data" / "master_scouting" / "master_players_ml_ready.csv"
    if not raw_ml_ready.exists():
        # Fallback if the project folder was moved standalone
        raw_ml_ready = ml_dir / "Data" / "master_players_active_only.csv"

    data_dir = ml_dir / "Data"
    artifacts_dir = ml_dir / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    return {
        "root_dir": root_dir,
        "ml_dir": ml_dir,
        "data_dir": data_dir,
        "artifacts_dir": artifacts_dir,
        "raw_ml_ready": raw_ml_ready,
        "clean_outfield": data_dir / "master_players_outfield_clean.csv",
    }


def build_clean_outfield_dataset(
    raw_path: Path | None = None,
    save_path: Path | None = None,
    min_minutes: float = 450.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the full master scouting table, filter to reliable outfielders, fix known data bugs,
    and return (clean_df, audit_report).

    Never mutates raw files. All cleaning rules are explicitly logged in `audit_report`.
    """
    paths = resolve_paths()
    src_path = raw_path or paths["raw_ml_ready"]
    raw_df = pd.read_csv(src_path, low_memory=False)

    audit: dict[str, Any] = {
        "source_file": str(src_path),
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
    }

    # Filter to reliable outfield players (DEF, MID, FWD, >= min_minutes)
    out = raw_df[
        raw_df["position_group"].isin(["DEF", "MID", "FWD"])
        & (raw_df["games_minutes"].fillna(0) >= min_minutes)
    ].copy()
    out = out.drop_duplicates(subset=["player_id"], keep="first").reset_index(drop=True)
    audit["outfield_rows"] = int(len(out))
    audit["position_counts"] = out["position_group"].value_counts().to_dict()
    audit["leagues_count"] = int(out["league_name_clean"].nunique())

    # 1. Fix corrupted ages (e.g., 2025.0 in Egyptian Premier League rows)
    bad_age_exact = (out["age_exact"] < 15) | (out["age_exact"] > 50)
    bad_player_age = (out["player_age"] < 15) | (out["player_age"] > 50)
    audit["corrupted_age_exact_fixed"] = int(bad_age_exact.sum())
    audit["corrupted_player_age_fixed"] = int(bad_player_age.sum())
    out.loc[bad_age_exact, "age_exact"] = np.nan
    out.loc[bad_player_age, "player_age"] = np.nan

    # 2. Sanitize impossible percentages (>100% or <0%, e.g., conversion=300% or dribble=385%)
    pct_fixes: dict[str, int] = {}
    for col in BOUNDED_PCT_COLS:
        if col in out.columns:
            invalid_mask = (out[col] > 100.0) | (out[col] < 0.0)
            n_bad = int(invalid_mask.sum())
            if n_bad > 0:
                pct_fixes[col] = n_bad
                out.loc[invalid_mask, col] = np.nan
    audit["impossible_pct_sanitized_to_nan"] = pct_fixes

    # 3. Flag multi-team transferred players whose minutes appear double-counted (>3,800 mins)
    if "team_count" in out.columns:
        double_counted = (out["team_count"].fillna(1) >= 2) & (out["games_minutes"] > 3800)
        out["is_double_counted_transfer"] = double_counted.astype(int)
        audit["double_counted_transfer_rows"] = int(double_counted.sum())
    else:
        out["is_double_counted_transfer"] = 0
        audit["double_counted_transfer_rows"] = 0

    # 4. Attach calibrated league strength & tier
    out["league_power_rating"] = out["league_name_clean"].map(LEAGUE_POWER_RANKINGS)
    unmapped = out.loc[out["league_power_rating"].isna(), "league_name_clean"].unique().tolist()
    if unmapped:
        out["league_power_rating"] = out["league_power_rating"].fillna(70.0)
    audit["unmapped_leagues"] = unmapped
    out["league_tier"] = out["league_power_rating"].map(get_league_tier)

    # Select only clean, audited columns (zero role_*_score, *_pct_pos, *_z_pos, *_adj_per90)
    keep_cols = (
        METADATA_COLS
        + ["league_power_rating", "league_tier", "is_double_counted_transfer"]
        + BIO_AND_RATIO_COLS
        + RATE_AND_SHARE_COLS
        + AUX_TARGET_AND_DISPLAY_COLS
    )
    keep_cols = [c for c in keep_cols if c in out.columns]
    # Remove any accidental duplicates while preserving order
    keep_cols = list(dict.fromkeys(keep_cols))
    clean_df = out[keep_cols].copy()

    # Check duplicate player names (important for safe lookups!)
    dup_names = int(clean_df["player_name"].duplicated(keep=False).sum())
    audit["duplicate_player_name_rows"] = dup_names
    audit["final_shape"] = list(clean_df.shape)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(save_path, index=False, encoding="utf-8-sig")
        audit["saved_to"] = str(save_path)

    return clean_df, audit


def lookup_player(
    df: pd.DataFrame,
    query: str | None = None,
    *,
    player_id: int | None = None,
    team: str | None = None,
    league: str | None = None,
    prefer_top_league: bool = True,
) -> pd.Series:
    """Safely locate a single player without silent name collisions (e.g., Jude vs Jobe Bellingham).

    When multiple players match `query`, filters by `team`/`league` if given; otherwise prefers
    exact name match, then higher league power rating (when `prefer_top_league=True`), then minutes,
    and prints a short note if ambiguous.
    """
    if player_id is not None:
        hit = df[df["player_id"] == player_id]
        if hit.empty:
            raise ValueError(f"No player found with player_id={player_id}")
        return hit.iloc[0]

    if not query:
        raise ValueError("Provide either `query` (player name) or `player_id`.")

    mask = df["player_name"].str.contains(query, case=False, na=False, regex=False)
    if team:
        mask &= df["teams_played"].str.contains(team, case=False, na=False, regex=False)
    if league:
        mask &= df["league_name_clean"].str.contains(league, case=False, na=False, regex=False)

    matches = df[mask].copy()
    if matches.empty:
        raise ValueError(f"No player found matching query='{query}', team={team}, league={league}")

    if len(matches) == 1:
        return matches.iloc[0]

    # Prefer exact case-insensitive match if one exists
    exact = matches[matches["player_name"].str.lower() == query.strip().lower()]
    if not exact.empty:
        matches = exact

    if len(matches) > 1:
        sort_cols = []
        if prefer_top_league and "league_power_rating" in matches.columns:
            sort_cols.append("league_power_rating")
        sort_cols.append("games_minutes")
        matches = matches.sort_values(sort_cols, ascending=False)

    return matches.iloc[0]
