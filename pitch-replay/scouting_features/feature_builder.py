"""Exact 41-column ML feature calculator and strict CSV/JSON exporter."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .contracts import (
    ML_INPUT_COLUMNS_41,
    PlayerFeatureVector,
    PlayerMetadataInput,
    RawMatchEvents,
)


def _safe_bounded_pct(numerator: float, denominator: float) -> float | None:
    """Compute bounded [0.0, 100.0] ratio percentage or None (`NaN`) when denominator == 0."""
    if denominator is None or denominator <= 0.0:
        return None
    val = (float(numerator) / float(denominator)) * 100.0
    if not math.isfinite(val):
        return None
    return round(min(100.0, max(0.0, val)), 4)


def _rate_per90(count: float, minutes_played: float) -> float:
    """Normalize raw event count to per-90 rate."""
    if minutes_played <= 0.0:
        raise ValueError("minutes_played must be strictly positive")
    val = float(count) * (90.0 / float(minutes_played))
    return round(max(0.0, val), 6)


def build_player_feature_vector(
    events: RawMatchEvents,
    metadata: PlayerMetadataInput,
) -> PlayerFeatureVector:
    """Compute and validate all 41 exact ML columns + physical telemetry."""
    mins = events.minutes_played
    np_goals = (
        events.non_penalty_goals
        if events.non_penalty_goals is not None
        else max(0, events.goals_total - events.penalty_scored)
    )

    bmi_proxy = round(metadata.weight_kg / ((metadata.height_cm / 100.0) ** 2), 4)

    defensive_sum = events.tackles_total + events.tackles_interceptions + events.tackles_blocks
    total_actions = (
        events.passes_total
        + events.shots_total
        + events.dribbles_attempts
        + defensive_sum
    )

    return PlayerFeatureVector(
        # Categorical / Biometrics (4)
        position_group=metadata.position_group,
        height_cm=float(metadata.height_cm),
        weight_kg=float(metadata.weight_kg),
        bmi_proxy=bmi_proxy,
        # Efficiency & Volume Share Ratios (11)
        shot_on_target_pct=_safe_bounded_pct(events.shots_on, events.shots_total),
        non_penalty_conversion_pct=_safe_bounded_pct(np_goals, events.shots_total),
        duel_win_pct=_safe_bounded_pct(events.duels_won, events.duels_total),
        dribble_success_pct=_safe_bounded_pct(events.dribbles_success, events.dribbles_attempts),
        passing_volume_share_pct=_safe_bounded_pct(events.passes_total, total_actions),
        shooting_volume_share_pct=_safe_bounded_pct(events.shots_total, total_actions),
        dribbling_volume_share_pct=_safe_bounded_pct(events.dribbles_attempts, total_actions),
        defensive_volume_share_pct=_safe_bounded_pct(defensive_sum, total_actions),
        playmaking_to_shooting_ratio=(
            round(events.passes_key / (events.shots_total + events.passes_key), 6)
            if (events.shots_total + events.passes_key) > 0
            else 0.0
        ),
        key_pass_per_100_passes=_safe_bounded_pct(events.passes_key, events.passes_total),
        ball_retention_under_pressure_proxy=_safe_bounded_pct(
            events.dribbles_success + events.fouls_drawn,
            events.dribbles_attempts + events.fouls_drawn + events.fouls_committed,
        ),
        # Per-90 Rates (20)
        on_ball_involvement_per90=_rate_per90(
            events.passes_total + events.shots_total + events.dribbles_attempts, mins
        ),
        defensive_duel_intensity_per90=_rate_per90(defensive_sum + events.duels_total, mins),
        discipline_cards_weighted_per90=_rate_per90(
            events.cards_yellow + 2.0 * events.cards_red, mins
        ),
        non_penalty_goals_per90=_rate_per90(np_goals, mins),
        goals_assists_per90=_rate_per90(events.goals_assists, mins),
        shots_total_per90=_rate_per90(events.shots_total, mins),
        shots_on_per90=_rate_per90(events.shots_on, mins),
        passes_total_per90=_rate_per90(events.passes_total, mins),
        passes_key_per90=_rate_per90(events.passes_key, mins),
        dribbles_attempts_per90=_rate_per90(events.dribbles_attempts, mins),
        dribbles_success_per90=_rate_per90(events.dribbles_success, mins),
        tackles_total_per90=_rate_per90(events.tackles_total, mins),
        tackles_interceptions_per90=_rate_per90(events.tackles_interceptions, mins),
        tackles_blocks_per90=_rate_per90(events.tackles_blocks, mins),
        duels_total_per90=_rate_per90(events.duels_total, mins),
        duels_won_per90=_rate_per90(events.duels_won, mins),
        fouls_drawn_per90=_rate_per90(events.fouls_drawn, mins),
        fouls_committed_per90=_rate_per90(events.fouls_committed, mins),
        penalty_scored_per90=_rate_per90(events.penalty_scored, mins),
        cards_yellow_per90=_rate_per90(events.cards_yellow, mins),
        # Team Share Percentages (6)
        team_goals_share_pct=_safe_bounded_pct(events.goals_total, events.team_goals),
        team_assists_share_pct=_safe_bounded_pct(events.goals_assists, events.team_assists),
        team_shots_share_pct=_safe_bounded_pct(events.shots_total, events.team_shots),
        team_key_passes_share_pct=_safe_bounded_pct(events.passes_key, events.team_key_passes),
        team_passes_share_pct=_safe_bounded_pct(events.passes_total, events.team_passes),
        team_goal_contributions_share_pct=_safe_bounded_pct(
            events.goals_total + events.goals_assists,
            events.team_goals + events.team_assists,
        ),
        # Metadata & Physical Telemetry
        age_exact=float(metadata.age_exact),
        games_minutes=round(float(mins), 4),
        league_power_rating=float(metadata.league_power_rating),
        top_speed_kmh=float(events.top_speed_kmh),
        distance_per90_km=float(events.distance_per90_km),
        sprint_count_per90=float(events.sprint_count_per90),
    )


def export_player_features(
    feature_vec: PlayerFeatureVector,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write `player_features.json` and 1-row `player_features.csv` (exact 41 columns)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "player_features.json"
    csv_path = out_path / "player_features.csv"

    payload = feature_vec.model_dump()
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    df_41 = feature_vec.to_ml_dataframe()
    assert list(df_41.columns) == list(ML_INPUT_COLUMNS_41)
    df_41.to_csv(csv_path, index=False)

    return json_path, csv_path
