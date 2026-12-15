#!/usr/bin/env python3
"""Consolidate all downloaded league files into a single Master Scouting Database.

Recomputes global cross-league percentiles, tactical role rankings, and exports
leaderboards for all 12 tactical archetypes and U23 prospects.
"""

from pathlib import Path
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

DATA_DIR = Path("data/api_football")
OUTPUT_DIR = Path("data/master_scouting")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LEAGUE_NAMES = {
    39: "Premier League (England)",
    40: "Championship (England)",
    140: "La Liga (Spain)",
    135: "Serie A (Italy)",
    78: "Bundesliga (Germany)",
    61: "Ligue 1 (France)",
    2: "UEFA Champions League",
    3: "UEFA Europa League",
    848: "UEFA Europa Conference League",
    13: "CONMEBOL Libertadores",
    94: "Primeira Liga (Portugal)",
    88: "Eredivisie (Netherlands)",
    203: "Super Lig (Turkey)",
    144: "Pro League (Belgium)",
    179: "Premiership (Scotland)",
    197: "Super League (Greece)",
    218: "Tippeligaen / Bundesliga (Austria-Norway)",
    113: "Allsvenskan (Sweden)",
    119: "Superligaen (Denmark)",
    106: "Ekstraklasa (Poland)",
    253: "Major League Soccer (USA)",
    71: "Serie A (Brazil)",
    128: "Primera Division (Argentina)",
    262: "Liga MX (Mexico)",
    233: "Egyptian Premier League (Egypt)",
    307: "Saudi Pro League (Saudi Arabia)",
    305: "Stars League (Qatar)",
    551: "Super Cup / UAE League",
    200: "Botola Pro (Morocco)",
    169: "Super League (China)",
    292: "K League 1 (South Korea)",
    333: "Premier League (Ukraine)",
    235: "Premier League (Russia)",
    103: "Eliteserien (Norway)",
    207: "Super League (Switzerland)",
    345: "Czech First League (Czechia)",
    271: "NB I (Hungary)",
}

print("=" * 70)
print("  BUILDING MASTER GLOBAL SCOUTING DATABASE")
print("=" * 70)

all_season_dfs = []
all_profile_dfs = []

for folder in sorted(DATA_DIR.glob("league_*_season_*")):
    season_file = folder / "players_season_features.csv"
    profile_file = folder / "players_profiles.csv"

    if season_file.exists() and season_file.stat().st_size > 10:
        df_season = pd.read_csv(season_file, low_memory=False)
        if not df_season.empty:
            all_season_dfs.append(df_season)
    if profile_file.exists() and profile_file.stat().st_size > 10:
        df_prof = pd.read_csv(profile_file, low_memory=False)
        if not df_prof.empty:
            all_profile_dfs.append(df_prof)

if not all_season_dfs:
    print("No data found!")
    raise SystemExit(1)

master_df = pd.concat(all_season_dfs, ignore_index=True)
profiles_df = pd.concat(all_profile_dfs, ignore_index=True).drop_duplicates(subset=["player_id"])

# Prefer dynamic API league_name + league_country when available, fallback to dictionary
api_label = (
    master_df.get("league_name", pd.Series("", index=master_df.index)).fillna("").astype(str).str.strip()
    + " ("
    + master_df.get("league_country", pd.Series("", index=master_df.index)).fillna("").astype(str).str.strip()
    + ")"
)
has_api_label = master_df.get("league_name", pd.Series(np.nan, index=master_df.index)).notna()
master_df["league_name_clean"] = np.where(
    has_api_label,
    api_label,
    master_df["league_id"].map(LEAGUE_NAMES).fillna("Unknown"),
)
master_df = master_df.copy()

# Deduplicate unique players by highest minutes played across competitions
master_df_dedup = (
    master_df.sort_values(["games_minutes", "games_appearences"], ascending=[False, False])
    .drop_duplicates(subset=["player_id"], keep="first")
    .copy()
)

print(f"Total raw player-season entries: {len(master_df):,}")
print(f"Total unique players:            {len(master_df_dedup):,}")
print(f"Total active players (>0 mins):  {int((master_df_dedup['games_minutes'].fillna(0) > 0).sum()):,}")
print(f"Total reliable (>450 mins):      {int((master_df_dedup['games_minutes'].fillna(0) >= 450).sum()):,}")
print(f"Total leagues covered:           {master_df['league_id'].nunique()}")

print("\nTop 10 Leagues by Player Count:")
league_counts = master_df.groupby(["league_id", "league_name_clean"]).size().sort_values(ascending=False).head(12)
for (lid, lname), cnt in league_counts.items():
    print(f"  • [{int(lid):3d}] {lname}: {cnt:,} players")

# Calculate Global Cross-League Percentiles for Key Metrics
key_metrics = [
    "goals_total_adj_per90",
    "non_penalty_goals_adj_per90",
    "goals_assists_adj_per90",
    "shots_total_adj_per90",
    "passes_key_adj_per90",
    "passes_total_adj_per90",
    "tackles_total_adj_per90",
    "tackles_interceptions_adj_per90",
    "duels_won_adj_per90",
    "dribbles_success_adj_per90",
    "scouting_performance_index",
    "estimated_scouting_value_index",
]

pct_cols = {}
for col in key_metrics:
    if col in master_df_dedup.columns:
        pct_cols[f"global_{col}_pct"] = master_df_dedup.groupby("position_group")[col].rank(pct=True) * 100.0
if pct_cols:
    master_df_dedup = pd.concat([master_df_dedup, pd.DataFrame(pct_cols, index=master_df_dedup.index)], axis=1)

def safe_to_csv(df: pd.DataFrame, target_path: Path) -> Path:
    """Write DataFrame to CSV, falling back to a _new file if the target is locked by another app."""
    try:
        df.to_csv(target_path, index=False, encoding="utf-8-sig")
        return target_path
    except PermissionError:
        fallback_path = target_path.with_name(f"{target_path.stem}_new{target_path.suffix}")
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(
            f"[WARNING] '{target_path.name}' is locked (probably open in Excel/viewer). "
            f"Saved updated file to '{fallback_path.name}' instead."
        )
        return fallback_path


# Export Master Datasets
safe_to_csv(master_df, OUTPUT_DIR / "master_players_season_all_records.csv")
safe_to_csv(master_df_dedup, OUTPUT_DIR / "master_players_season_unique.csv")
safe_to_csv(profiles_df, OUTPUT_DIR / "master_players_profiles.csv")

# Export Clean Active-Only & ML-Ready Datasets (no 0-minute players, no dead 100%-null/constant columns)
active_only_df = master_df_dedup[master_df_dedup["games_minutes"].fillna(0) > 0].copy()
safe_to_csv(active_only_df, OUTPUT_DIR / "master_players_active_only.csv")

DEAD_COLS = [
    "season", "injured", "games_captain",
    "dribbles_past", "dribbles_past_per90", "dribbles_past_adj_per90",
    "penalty_won", "penalty_won_per90", "penalty_won_adj_per90",
    "penalty_commited", "penalty_commited_per90", "penalty_commited_adj_per90",
    "market_value_eur", "value_for_money_score",
    "passes_accuracy", "pass_accuracy_pct", "pass_accuracy_pct_z_pos", "pass_accuracy_pct_pct_pos",
    "penalty_conversion_pct", "substitutes_out", "substitutes_bench", "cards_yellowred",
]
ml_ready_df = master_df_dedup[master_df_dedup["games_minutes"].fillna(0) >= 450].drop(
    columns=[c for c in DEAD_COLS if c in master_df_dedup.columns]
).copy()
safe_to_csv(ml_ready_df, OUTPUT_DIR / "master_players_ml_ready.csv")
print(f"Saved Active-Only (>0 mins):    {len(active_only_df):,} players -> master_players_active_only.csv")
print(f"Saved ML-Ready (>=450 mins):    {len(ml_ready_df):,} players ({ml_ready_df.shape[1]} clean cols) -> master_players_ml_ready.csv")

print(f"\nSaved Master Datasets to: {OUTPUT_DIR.resolve()}")

# --- GENERATE TACTICAL ROLE LEADERBOARDS (Reliable >= 900 mins for clean leaderboards) ---
roles = [
    ("Poacher_Finisher", "role_poacher_finisher_score", "FWD"),
    ("Deep_Lying_Forward", "role_deep_lying_forward_score", "FWD"),
    ("Wide_Forward_Dribbler", "role_wide_forward_dribbler_score", "FWD"),
    ("Target_Man", "role_target_man_score", "FWD"),
    ("Advanced_Playmaker_10", "role_advanced_playmaker_score", "MID"),
    ("Deep_Lying_Playmaker_Regista", "role_deep_lying_playmaker_score", "MID"),
    ("Box_To_Box_Midfielder", "role_box_to_box_midfielder_score", "MID"),
    ("Ball_Winning_Destroyer", "role_ball_winning_destroyer_score", "MID"),
    ("Ball_Playing_Defender", "role_ball_playing_defender_score", "DEF"),
    ("Attacking_Fullback_Wingback", "role_attacking_fullback_score", "DEF"),
    ("Stopper_Defender", "role_stopper_defender_score", "DEF"),
    ("Shot_Stopper_GK", "role_shot_stopper_gk_score", "GK"),
]

reliable_pool = master_df_dedup[master_df_dedup["games_minutes"].fillna(0) >= 900].copy()

print("\n" + "=" * 70)
print("  TOP TALENT BY TACTICAL ARCHETYPE (GLOBAL, >=900 MINS)")
print("=" * 70)

for role_name, score_col, pos_filter in roles:
    if score_col not in reliable_pool.columns:
        continue
    subset = reliable_pool[reliable_pool["position_group"] == pos_filter].copy()
    if subset.empty:
        continue
    top = subset.sort_values(score_col, ascending=False).head(5)
    print(f"\n>>> Top {role_name}:")
    for _, row in top.iterrows():
        team = row.get("teams_played", "") or ""
        age = int(row["player_age"]) if pd.notna(row.get("player_age")) else "?"
        print(
            f"  • {row['player_name']} ({age} y/o | {team} - {row['league_name_clean']}) "
            f"- Score: {row[score_col]:.1f} | Perf: {row.get('scouting_performance_index', 0):.1f}"
        )

# Top U21 Prospects (with >= 450 mins played!)
print("\n" + "=" * 70)
print("  TOP U21 PROSPECTS ACROSS ALL LEAGUES (>=450 MINS)")
print("=" * 70)
u21 = master_df_dedup[
    (master_df_dedup["player_age"] <= 21)
    & (master_df_dedup["player_age"] > 0)
    & (master_df_dedup["games_minutes"].fillna(0) >= 450)
].copy()
top_u21 = u21.sort_values("estimated_scouting_value_index", ascending=False).head(25)
for _, row in top_u21.head(15).iterrows():
    team = row.get("teams_played", "") or ""
    print(
        f"  ★ {row['player_name']} ({int(row['player_age'])} y/o | {row['position_group']} | {team} - {row.get('league_name_clean', '')}) "
        f"- Value Index: {row.get('estimated_scouting_value_index', 0):.1f} | Role: {row.get('primary_tactical_role', '')}"
    )

safe_to_csv(top_u21, OUTPUT_DIR / "top_u21_prospects.csv")
print("\nDone! Full Master Database ready for analysis.")
