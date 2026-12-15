"""Frozen Pydantic v2 data contracts for Football Video-to-Scouting AI.

This module is the single source of truth connecting:
  - Partner B (CV + Gemini VLM + Streamlit): emits `events.json` (`VideoEventsPayload`)
    and `tracks_2d.parquet` (`Track2DRow` / `Tracks2DSummary`), consumes
    `ScoutingPredictionResult` and `PartnershipDecision`.
  - Partner A (Feature Bridge + ML Inference + Decision Engine): consumes
    `VideoEventsPayload` + `Tracks2DSummary`, computes `PlayerFeatureVector`
    (exact 40 base stats + optional usage cols expected by `ML Project/`), and
    produces `ScoutingPredictionResult` + `PartnershipDecision`.

Do NOT rename fields without bumping `SCHEMA_VERSION` and notifying both tracks.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


SCHEMA_VERSION = "1.0.0"

# Canonical StatsBomb-style pitch coordinate bounds mapped to standard metric pitch (meters)
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# Exact 40 statistical features shared across all 3 models in `ML Project/`:
#   - Tactical_Role_Classifier.ipynb (`BASE_STAT_COLS`)
#   - Playing_Style_Matching.ipynb (`STYLE_FEATURES`)
#   - U23_Breakout_Detector.ipynb (`PURE_IMPACT_STATS`)
STAT_FEATURES_40: tuple[str, ...] = (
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
    "penalty_scored_per90",
    "cards_yellow_per90",
    "team_goal_contributions_share_pct",
)

# Extra 2 usage columns used by the Full U23 Breakout Detector (`FULL_STATS` = 40 + 2)
USAGE_FEATURES_2: tuple[str, ...] = (
    "start_rate_pct",
    "minutes_per_appearance",
)


# ------------------------------------------------------------------------------
# Type Aliases & Enums
# ------------------------------------------------------------------------------
PositionGroup = Literal["DEF", "MID", "FWD"]
ClipMode = Literal["highlight_clip", "full_match", "half_match"]
EventType = Literal[
    "pass",
    "shot",
    "dribble",
    "tackle",
    "interception",
    "block",
    "duel",
    "foul_won",
    "foul_committed",
]
EventOutcome = Literal[
    "complete",
    "incomplete",
    "goal",
    "saved",
    "blocked",
    "off_target",
    "woodwork",
    "success",
    "fail",
    "won",
    "lost",
]
DuelType = Literal["ground", "aerial"]
CardType = Literal["none", "yellow", "second_yellow", "red"]
EntityType = Literal["target_player", "teammate", "opponent", "ball", "referee"]
PartnershipTier = Literal["Strong Fit", "Monitor", "Pass"]
ReliabilityTier = Literal["low_clip", "medium_match", "high_multi_match"]


# ------------------------------------------------------------------------------
# 1. Video -> VLM Events Contract (`events.json`)
# ------------------------------------------------------------------------------
class PitchPoint2D(BaseModel):
    """Normalized 2D pitch coordinates in meters (left-to-right attack direction)."""

    model_config = ConfigDict(extra="forbid")

    x_m: float = Field(..., ge=0.0, le=PITCH_LENGTH_M, description="Lengthwise position (0=own goal line, 105=opp goal line).")
    y_m: float = Field(..., ge=0.0, le=PITCH_WIDTH_M, description="Widthwise position (0=left touchline, 68=right touchline).")


class FootballEvent(BaseModel):
    """Single StatsBomb-aligned on-ball or defensive event detected from video clips."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., min_length=1, description="Unique ID within clip (e.g., 'evt_001').")
    timestamp_sec: float = Field(..., ge=0.0, description="Event timestamp in seconds from video start.")
    clip_start_sec: Optional[float] = Field(default=None, ge=0.0, description="Sub-clip window start timestamp.")
    clip_end_sec: Optional[float] = Field(default=None, ge=0.0, description="Sub-clip window end timestamp.")

    event_type: EventType
    outcome: EventOutcome
    confidence: float = Field(default=0.85, ge=0.0, le=1.0, description="VLM / detector event confidence.")

    # Optional spatial locations from 2D homography
    start_location: Optional[PitchPoint2D] = None
    end_location: Optional[PitchPoint2D] = None

    # Event-specific attributes aligned with `event_definitions.md`
    is_key_pass: bool = Field(default=False, description="True only if pass directly creates a teammate shot.")
    is_assist: bool = Field(default=False, description="True only if pass directly leads to a scored goal.")
    is_penalty: bool = Field(default=False, description="True if shot is a penalty kick.")
    is_set_piece: bool = Field(default=False, description="True for corner, free kick, or throw-in.")
    duel_type: Optional[DuelType] = Field(default=None, description="Required when event_type == 'duel'.")
    card: CardType = Field(default="none", description="Disciplinary card issued on foul_committed.")
    notes: Optional[str] = Field(default=None, max_length=300, description="Short VLM observation for audit.")

    @model_validator(mode="after")
    def validate_event_semantics(self) -> "FootballEvent":
        if self.clip_start_sec is not None and self.clip_end_sec is not None:
            if self.clip_end_sec < self.clip_start_sec:
                raise ValueError("clip_end_sec must be >= clip_start_sec.")

        if self.is_assist and not self.is_key_pass:
            # Every assist by StatsBomb definition is automatically a key pass
            self.is_key_pass = True

        if self.event_type == "pass" and self.outcome not in {"complete", "incomplete", "blocked"}:
            raise ValueError(f"Invalid outcome '{self.outcome}' for pass.")
        if self.event_type == "shot" and self.outcome not in {"goal", "saved", "blocked", "off_target", "woodwork"}:
            raise ValueError(f"Invalid outcome '{self.outcome}' for shot.")
        if self.event_type == "dribble" and self.outcome not in {"success", "fail"}:
            raise ValueError(f"Invalid outcome '{self.outcome}' for dribble.")
        if self.event_type in {"tackle", "duel"} and self.outcome not in {"won", "lost"}:
            raise ValueError(f"Invalid outcome '{self.outcome}' for {self.event_type}.")
        if self.event_type in {"interception", "block", "foul_won", "foul_committed"} and self.outcome not in {"success", "won", "complete"}:
            raise ValueError(f"Invalid outcome '{self.outcome}' for {self.event_type}.")
        if self.event_type == "duel" and self.duel_type is None:
            raise ValueError("duel_type ('ground' or 'aerial') is required when event_type == 'duel'.")

        return self


class ClipMetadata(BaseModel):
    """Metadata describing the video source and active observed time."""

    model_config = ConfigDict(extra="forbid")

    video_id: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    clip_mode: ClipMode = Field(default="highlight_clip")
    video_duration_sec: float = Field(..., gt=0.0)
    active_minutes: float = Field(..., gt=0.0, le=130.0, description="Effective active play minutes observed for per-90 normalization.")
    fps_sampled: float = Field(default=10.0, gt=0.0, le=120.0)
    vlm_model: str = Field(default="gemini-2.5-flash")


class PlayerBioInput(BaseModel):
    """Target player's known profile entered in UI / metadata header."""

    model_config = ConfigDict(extra="forbid")

    player_name: str = Field(..., min_length=1)
    target_track_id: Optional[int] = Field(default=None, ge=0, description="Selected ByteTrack ID from frame 1.")
    position_group: PositionGroup
    player_age: float = Field(..., ge=14.0, le=50.0)
    height_cm: Optional[float] = Field(default=None, ge=140.0, le=225.0)
    weight_kg: Optional[float] = Field(default=None, ge=45.0, le=130.0)
    team_name: str = Field(default="Unknown")
    league_name_clean: str = Field(default="Premier League (Egypt)")
    league_power_rating: Optional[float] = Field(default=None, ge=40.0, le=100.0)

    # Optional career/season usage context for Full U23 model (defaults handled cleanly if absent)
    start_rate_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    minutes_per_appearance: Optional[float] = Field(default=None, ge=1.0, le=125.0)


class TeamMatchTotals(BaseModel):
    """Optional team totals during the same observed period for team_*_share_pct.

    Leave None in short highlight-clip mode so `PositionGroupImputer` fills training medians
    instead of inflating single-clip team shares to 100%.
    """

    model_config = ConfigDict(extra="forbid")

    team_goals: Optional[int] = Field(default=None, ge=0)
    team_assists: Optional[int] = Field(default=None, ge=0)
    team_shots: Optional[int] = Field(default=None, ge=0)
    team_key_passes: Optional[int] = Field(default=None, ge=0)
    team_passes: Optional[int] = Field(default=None, ge=0)


class VideoEventsPayload(BaseModel):
    """Top-level contract for `events.json` produced by CV + VLM."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    clip: ClipMetadata
    player: PlayerBioInput
    team_totals: Optional[TeamMatchTotals] = None
    events: list[FootballEvent] = Field(default_factory=list)


# ------------------------------------------------------------------------------
# 2. CV 2D Tracking Contract (`tracks_2d.parquet` & clip summary)
# ------------------------------------------------------------------------------
class Track2DRow(BaseModel):
    """Single row schema for `tracks_2d.parquet` produced by YOLO + ByteTrack + Homography."""

    model_config = ConfigDict(extra="forbid")

    frame_idx: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0.0)
    track_id: int = Field(..., ge=0)
    entity_type: EntityType
    pitch_x_m: float = Field(..., ge=0.0, le=PITCH_LENGTH_M)
    pitch_y_m: float = Field(..., ge=0.0, le=PITCH_WIDTH_M)
    speed_mps: float = Field(default=0.0, ge=0.0, le=13.0, description="Instantaneous speed (max ~12 m/s = 43.2 km/h).")
    is_interpolated: bool = Field(default=False)


class Tracks2DSummary(BaseModel):
    """Aggregated physical & spatial KPIs derived from `tracks_2d.parquet` for target player."""

    model_config = ConfigDict(extra="forbid")

    active_minutes: float = Field(..., gt=0.0, le=130.0)
    total_distance_km: float = Field(..., ge=0.0, le=20.0)
    distance_per90_km: float = Field(..., ge=0.0, le=18.0)
    top_speed_kmh: float = Field(..., ge=0.0, le=42.0)
    avg_speed_kmh: float = Field(..., ge=0.0, le=25.0)
    high_intensity_sprints_per90: float = Field(default=0.0, ge=0.0, description="Runs > 21.0 km/h normalized per 90.")
    avg_pitch_x_m: float = Field(..., ge=0.0, le=PITCH_LENGTH_M)
    avg_pitch_y_m: float = Field(..., ge=0.0, le=PITCH_WIDTH_M)
    final_third_time_pct: float = Field(..., ge=0.0, le=100.0, description="Share of frames in attacking third (x >= 70m).")
    penalty_box_entries_per90: float = Field(default=0.0, ge=0.0)
    heatmap_points: list[PitchPoint2D] = Field(default_factory=list, description="Downsampled 2D positions for mplsoccer heatmap.")


# ------------------------------------------------------------------------------
# 3. Feature Bridge -> ML Models Contract (Exact 40 + 2 ML Schema)
# ------------------------------------------------------------------------------
class PlayerFeatureVector(BaseModel):
    """Exact sanitized input contract matching `ML Project` tabular models.

    All bounded percentages are enforced to [0, 100] and ratios to valid domains.
    Unobserved MNAR rates or undefined ratios may remain None so `PositionGroupImputer`
    handles them identically to training time.
    """

    model_config = ConfigDict(extra="forbid")

    player_name: str
    position_group: PositionGroup
    player_age: float = Field(..., ge=14.0, le=50.0)
    league_name_clean: str
    league_power_rating: float = Field(..., ge=40.0, le=100.0)
    active_minutes: float = Field(..., gt=0.0)
    reliability_tier: ReliabilityTier

    # --- 3 Biometric features ---
    height_cm: Optional[float] = Field(default=None, ge=140.0, le=225.0)
    weight_kg: Optional[float] = Field(default=None, ge=45.0, le=130.0)
    bmi_proxy: Optional[float] = Field(default=None, ge=14.0, le=40.0)

    # --- 11 Bounded percentage & ratio features ---
    shot_on_target_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    non_penalty_conversion_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    duel_win_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    dribble_success_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    passing_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    shooting_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    dribbling_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    defensive_volume_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    playmaking_to_shooting_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    key_pass_per_100_passes: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    ball_retention_under_pressure_proxy: Optional[float] = Field(default=None, ge=0.0, le=100.0)

    # --- 20 Per-90 rate features ---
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

    # --- 6 Team share percentages (optional in highlight clips) ---
    team_goals_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_assists_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_shots_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_key_passes_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_passes_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    team_goal_contributions_share_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)

    # --- Optional 2 Usage cols for Full U23 Breakout model ---
    start_rate_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    minutes_per_appearance: Optional[float] = Field(default=None, ge=1.0, le=125.0)

    def to_model_dict(self, include_usage: bool = False) -> dict[str, object]:
        """Export ordered dictionary ready for `pd.DataFrame([row])` in `ML Project` models."""
        cols = ["position_group", *STAT_FEATURES_40]
        if include_usage:
            cols.extend(USAGE_FEATURES_2)
        return {c: getattr(self, c) for c in cols}


# ------------------------------------------------------------------------------
# 4. ML Inference & Partnership Decision Outputs (`predict.py` & `decision_engine.py`)
# ------------------------------------------------------------------------------
class TacticalRolePrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pred_primary_role: str
    pred_primary_prob_pct: float = Field(..., ge=0.0, le=100.0)
    pred_secondary_role: str
    pred_secondary_prob_pct: float = Field(..., ge=0.0, le=100.0)
    pred_third_role: str
    pred_third_prob_pct: float = Field(..., ge=0.0, le=100.0)
    all_role_probabilities: dict[str, float]


class SimilarPlayerMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    player_id: int
    player_name: str
    player_age: float
    position_group: PositionGroup
    teams_played: str
    league_name_clean: str
    primary_tactical_role: str
    style_match_pct: float = Field(..., ge=0.0, le=100.0)
    games_rating: Optional[float] = None


class BreakoutResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    breakout_prob_pct: float = Field(..., ge=0.0, le=100.0)
    impact_sub_prob_pct: float = Field(..., ge=0.0, le=100.0)
    x_rating: float = Field(..., ge=4.0, le=10.0)
    power_adjusted_score: float = Field(..., ge=0.0, le=105.0)
    top_positive_drivers: list[str] = Field(default_factory=list)


class ScoutingPredictionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    player_name: str
    position_group: PositionGroup
    role_prediction: TacticalRolePrediction
    similar_players: list[SimilarPlayerMatch] = Field(..., min_length=1, max_length=10)
    breakout: BreakoutResult


class PartnershipDecision(BaseModel):
    """Final scouting verdict produced by `decision_engine.py` and rendered in Streamlit."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    player_name: str
    decision_score: float = Field(..., ge=0.0, le=100.0)
    recommendation: PartnershipTier
    sample_confidence_pct: float = Field(..., ge=0.0, le=100.0)
    tactical_fit_score: float = Field(..., ge=0.0, le=100.0)
    upside_age_score: float = Field(..., ge=0.0, le=100.0)
    physical_intensity_score: float = Field(..., ge=0.0, le=100.0)
    reasons_for: list[str] = Field(default_factory=list)
    risks_or_flags: list[str] = Field(default_factory=list)
