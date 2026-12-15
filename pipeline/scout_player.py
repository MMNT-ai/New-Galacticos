#!/usr/bin/env python3
"""Player Scouting & Tactical Recommender CLI.

Allows searching for any player across all 34 leagues in the master dataset
and finding the top similar players using Cosine Similarity on tactical vectors.

Usage:
    python scout_player.py "Messi"
    python scout_player.py "Van Dijk" --top-k 5
    python scout_player.py "Lewandowski" --max-age 26
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

MASTER_FILE = Path("data/master_scouting/master_players_season_unique.csv")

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

def normalize_name(name) -> str:
    import re
    if pd.isna(name) or name is None:
        return ""
    text = str(name).lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)

def main():
    parser = argparse.ArgumentParser(description="Find tactically similar players across global leagues.")
    parser.add_argument("player", type=str, help="Target player name (e.g., 'Messi', 'Van Dijk')")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations to return")
    parser.add_argument("--max-age", type=float, default=None, help="Filter out players older than this age")
    parser.add_argument("--max-price", type=float, default=None, help="Max market value filter in EUR")
    args = parser.parse_args()

    if not MASTER_FILE.exists():
        print(f"Error: Master file not found at {MASTER_FILE}. Run build_unified_database.py first.")
        return

    df = pd.read_csv(MASTER_FILE)

    query_norm = normalize_name(args.player)
    names_norm = df["player_name"].map(normalize_name)
    first_last = (df.get("player_firstname", "").fillna("") + " " + df.get("player_lastname", "").fillna("")).map(normalize_name)

    matches = df[names_norm.str.contains(query_norm, na=False) | first_last.str.contains(query_norm, na=False)]
    if matches.empty:
        print(f"No player matching '{args.player}' found.")
        print("Available samples:")
        print(df[["player_name", "teams_played", "league_name_clean"]].dropna().head(10).to_string(index=False))
        return

    target = matches.sort_values("games_minutes", ascending=False).iloc[0]
    target_id = target["player_id"]
    target_pos = target["position_group"]

    print("=" * 80)
    print(f"  TARGET: {target['player_name']} | Age: {target.get('player_age', '?')} | Pos: {target_pos}")
    print(f"  Team: {target.get('teams_played', 'Unknown')} ({target.get('league_name_clean', 'Unknown')})")
    print(f"  Tactical Role: {target.get('primary_tactical_role', 'Unknown')} (Score: {target.get('primary_role_score', 0)})")
    print(f"  Performance Index: {target.get('scouting_performance_index', 0)} / 100")
    print("=" * 80)

    z_cols = [f"{c}_z_pos" for c in POSITION_STANDARDIZED_FEATURES if f"{c}_z_pos" in df.columns]
    role_cols = [c for c in df.columns if c.startswith("role_") and c.endswith("_score")]
    feature_cols = z_cols + role_cols

    candidates = df[(df["position_group"] == target_pos) & (df["player_id"] != target_id)].copy()
    if args.max_age is not None and "player_age" in candidates.columns:
        candidates = candidates[candidates["player_age"] <= args.max_age]

    if candidates.empty:
        print("No candidates match the specified filters.")
        return

    target_vec = target[feature_cols].fillna(0.0).to_numpy(dtype=float)
    cand_matrix = candidates[feature_cols].fillna(0.0).to_numpy(dtype=float)

    t_norm = np.linalg.norm(target_vec)
    c_norms = np.linalg.norm(cand_matrix, axis=1)
    denom = np.where((t_norm > 0) & (c_norms > 0), t_norm * c_norms, 1.0)
    cosine_sim = np.dot(cand_matrix, target_vec) / denom

    candidates["similarity_pct"] = np.round(np.clip((cosine_sim + 1.0) / 2.0 * 100.0, 0.0, 100.0), 1)

    display_cols = [
        "player_name",
        "player_age",
        "teams_played",
        "league_name_clean",
        "primary_tactical_role",
        "similarity_pct",
        "scouting_performance_index",
        "games_minutes",
    ]
    recs = candidates.sort_values("similarity_pct", ascending=False)[display_cols].head(args.top_k)

    print(f"\nTop {len(recs)} Most Tactically Similar Players:")
    print(recs.to_string(index=False))

if __name__ == "__main__":
    main()