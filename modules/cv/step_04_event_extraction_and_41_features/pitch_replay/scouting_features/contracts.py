"""Pydantic v2 contracts for tracking event extraction and the 41-column ML feature schema."""

from __future__ import annotations

import math
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PositionGroup = Literal["DEF", "MID", "FWD"]

# Canonical 41-column input order shared with Tactical Role, Style Matching, and U23 Breakout ML models
ML_INPUT_COLUMNS_41: tuple[str, ...] = (
    # Categorical / Biometrics (4)
    "position_group",
    "height_cm",
    "weight_kg",
    "bmi_proxy",
    # Efficiency & Volume Share Ratios (11)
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
    # Per-90 Rates (20)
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
    "penalty_scored_per90",
    "cards_yellow_per90",
    # Team Share Percentages (6)
    "team_goals_share_pct",
    "team_assists_share_pct",
    "team_shots_share_pct",
    "team_key_passes_share_pct",
    "team_passes_share_pct",
    "team_goal_contributions_share_pct",
)

BOUNDED_PCT_FIELDS: tuple[str, ...] = (
    "shot_on_target_pct",
    "non_penalty_conversion_pct",
    "duel_win_pct",
    "dribble_success_pct",
    "passing_volume_share_pct",
    "shooting_volume_share_pct",
    "dribbling_volume_share_pct",
    "defensive_volume_share_pct",
    "key_pass_per_100_passes",
    "ball_retention_under_pressure_proxy",
    "team_goals_share_pct",
    "team_assists_share_pct",
    "team_shots_share_pct",
    "team_key_passes_share_pct",
    "team_passes_share_pct",
    "team_goal_contributions_share_pct",
)


class PlayerMetadataInput(BaseModel):
    """Static player metadata supplied alongside tracking clip inference."""

    model_config = ConfigDict(extra="forbid")

    player_name: str = Field(default="Target Player", min_length=1)
    track_id: int = Field(..., ge=0)
    position_group: PositionGroup
    age_exact: float = Field(..., ge=14.0, le=50.0)
    height_cm: float = Field(..., gt=120.0, le=230.0)
    weight_kg: float = Field(..., gt=35.0, le=150.0)
    league_power_rating: float = Field(default=75.0, ge=0.0, le=100.0)


class BallProximityWindow(BaseModel):
    """Merged timestamp window where the target player is close to the ball."""

    model_config = ConfigDict(extra="forbid")

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    min_distance_m: float = Field(..., ge=0.0)
    trigger_frame: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _validate_span(self) -> "BallProximityWindow":
        if self.end_sec < self.start_sec:
            raise ValueError("end_sec must be >= start_sec")
        return self


class RawMatchEvents(BaseModel):
    """Raw event counts and physical tracking outputs for one player & team context."""

    model_config = ConfigDict(extra="ignore")

    minutes_played: float = Field(..., gt=0.0)

    # Individual on-ball & defensive counts
    passes_total: int = Field(default=0, ge=0)
    passes_key: int = Field(default=0, ge=0)
    shots_total: int = Field(default=0, ge=0)
    shots_on: int = Field(default=0, ge=0)
    goals_total: int = Field(default=0, ge=0)
    penalty_scored: int = Field(default=0, ge=0)
    non_penalty_goals: Optional[int] = Field(default=None, ge=0)
    goals_assists: int = Field(default=0, ge=0)
    dribbles_attempts: int = Field(default=0, ge=0)
    dribbles_success: int = Field(default=0, ge=0)
    tackles_total: int = Field(default=0, ge=0)
    tackles_interceptions: int = Field(default=0, ge=0)
    tackles_blocks: int = Field(default=0, ge=0)
    duels_total: int = Field(default=0, ge=0)
    duels_won: int = Field(default=0, ge=0)
    fouls_drawn: int = Field(default=0, ge=0)
    fouls_committed: int = Field(default=0, ge=0)
    cards_yellow: int = Field(default=0, ge=0)
    cards_red: int = Field(default=0, ge=0)

    # Team denominator totals
    team_goals: int = Field(default=0, ge=0)
    team_assists: int = Field(default=0, ge=0)
    team_shots: int = Field(default=0, ge=0)
    team_key_passes: int = Field(default=0, ge=0)
    team_passes: int = Field(default=0, ge=0)

    # Physical tracking metrics from pitch-replay
    top_speed_kmh: float = Field(default=0.0, ge=0.0, le=45.0)
    distance_per90_km: float = Field(default=0.0, ge=0.0, le=30.0)
    sprint_count_per90: float = Field(default=0.0, ge=0.0, le=200.0)

    @model_validator(mode="after")
    def _normalize_consistent_counts(self) -> "RawMatchEvents":
        if self.shots_on > self.shots_total:
            self.shots_on = self.shots_total
        if self.dribbles_success > self.dribbles_attempts:
            self.dribbles_success = self.dribbles_attempts
        if self.duels_won > self.duels_total:
            self.duels_won = self.duels_total
        if self.passes_key > self.passes_total:
            self.passes_key = self.passes_total
        if self.penalty_scored > self.goals_total:
            self.penalty_scored = self.goals_total
        if self.non_penalty_goals is None:
            self.non_penalty_goals = max(0, self.goals_total - self.penalty_scored)

        # Ensure team totals never fall below target player counts
        self.team_goals = max(self.team_goals, self.goals_total)
        self.team_assists = max(self.team_assists, self.goals_assists)
        self.team_shots = max(self.team_shots, self.shots_total)
        self.team_key_passes = max(self.team_key_passes, self.passes_key)
        self.team_passes = max(self.team_passes, self.passes_total)
        return self


class PlayerFeatureVector(BaseModel):
    """Strict validated 41-column ML input schema + scouting context & physical metrics."""

    model_config = ConfigDict(extra="forbid")

    # 4 Categorical / Biometrics
    position_group: PositionGroup
    height_cm: float = Field(..., gt=120.0, le=230.0)
    weight_kg: float = Field(..., gt=35.0, le=150.0)
    bmi_proxy: float = Field(..., gt=10.0, le=45.0)

    # 11 Efficiency & Volume Share Ratios (None -> NaN in CSV for MNAR zero-denominator)
    shot_on_target_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    non_penalty_conversion_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    duel_win_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    dribble_success_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    passing_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    shooting_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    dribbling_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    defensive_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    playmaking_to_shooting_ratio: float = Field(..., ge=0.0)
    key_pass_per_100_passes: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    ball_retention_under_pressure_proxy: Optional[float] = Field(default=None, ge=0.0, le=100.0)

    # 20 Per-90 Rates
    on_ball_involvement_per90: float = Field(..., ge=0.0)
    defensive_duel_intensity_per90: float = Field(..., ge=0.0)
    discipline_cards_weighted_per90: float = Field(..., ge=0.0)
    non_penalty_goals_per90: float = Field(..., ge=0.0)
    goals_assists_per90: float = Field(..., ge=0.0)
    shots_total_per90: float = Field(..., ge=0.0)
    shots_on_per90: float = Field(..., ge=0.0)
    passes_total_per90: float = Field(..., ge=0.0)
    passes_key_per90: float = Field(..., ge=0.0)
    dribbles_attempts_per90: float = Field(..., ge=0.0)
    dribbles_success_per90: float = Field(..., ge=0.0)
    tackles_total_per90: float = Field(..., ge=0.0)
    tackles_interceptions_per90: float = Field(..., ge=0.0)
    tackles_blocks_per90: float = Field(..., ge=0.0)
    duels_total_per90: float = Field(..., ge=0.0)
    duels_won_per90: float = Field(..., ge=0.0)
    fouls_drawn_per90: float = Field(..., ge=0.0)
    fouls_committed_per90: float = Field(..., ge=0.0)
    penalty_scored_per90: float = Field(..., ge=0.0)
    cards_yellow_per90: float = Field(..., ge=0.0)

    # 6 Team Share Percentages
    team_goals_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_assists_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_shots_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_key_passes_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_passes_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_goal_contributions_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)

    # Context & Physical Telemetry from pitch-replay
    age_exact: float = Field(..., ge=14.0, le=50.0)
    games_minutes: float = Field(..., gt=0.0)
    league_power_rating: float = Field(default=75.0, ge=0.0, le=100.0)
    top_speed_kmh: float = Field(default=0.0, ge=0.0, le=45.0)
    distance_per90_km: float = Field(default=0.0, ge=0.0, le=30.0)
    sprint_count_per90: float = Field(default=0.0, ge=0.0, le=200.0)

    @field_validator("*", mode="before")
    @classmethod
    def _reject_nonfinite_numbers(cls, val):
        if isinstance(val, float):
            if math.isinf(val):
                raise ValueError("Infinite float values are prohibited")
            if math.isnan(val):
                return None
        return val

    def to_ml_dict(self) -> dict[str, object]:
        """Return strictly the 41 exact ML input columns in canonical order."""
        data = self.model_dump()
        return {col: data[col] for col in ML_INPUT_COLUMNS_41}

    def to_ml_dataframe(self) -> pd.DataFrame:
        """Return a 1-row DataFrame with exact 41 columns (`NaN` for unset ratios)."""
        row = {
            col: (float("nan") if val is None else val)
            for col, val in self.to_ml_dict().items()
        }
        return pd.DataFrame([row], columns=list(ML_INPUT_COLUMNS_41))
