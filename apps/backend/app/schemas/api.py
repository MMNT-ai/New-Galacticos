"""Typed Pydantic v2 request & response contracts for New Galácticos Scouting API."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


PositionCSV = Literal["DF", "MF", "FW", "GK"]
PositionML = Literal["DEF", "MID", "FWD"]
ProvenanceStatus = Literal["observed", "derived", "unavailable_imputed"]
DataSourceKind = Literal["local_csv", "api_football", "gemini_web_lookup", "cv_video_extraction", "custom_input"]
DatasetPoolKind = Literal["api_football", "nextgen"]
AIProviderKind = Literal["gemini", "openai_compatible", "none"]
AnalystMode = Literal["blueprint", "twin", "bargain", "redflag"]


class ApiKeyUpdateRequest(BaseModel):
    gemini_api_key: Optional[str] = Field(default=None, max_length=256)


class ApiKeyStatusResponse(BaseModel):
    configured: bool
    masked_key: Optional[str] = None
    source: Literal["env", "ui_session", "none"]


class AiConfigUpdateRequest(BaseModel):
    provider: AIProviderKind = "gemini"
    api_key: Optional[str] = Field(default=None, max_length=320)
    base_url: Optional[str] = Field(default=None, max_length=240)
    model_name: Optional[str] = Field(default=None, max_length=120)
    verify: bool = True


class AiConfigStatusResponse(BaseModel):
    configured: bool
    provider: AIProviderKind
    masked_key: Optional[str] = None
    base_url: Optional[str] = None
    model_name: Optional[str] = None
    source: Literal["env", "ui_session", "none"]
    verified: Optional[bool] = None
    verify_message: Optional[str] = None
    available_models: list[str] = Field(default_factory=list)


class AiModelsListRequest(BaseModel):
    provider: Optional[AIProviderKind] = None
    api_key: Optional[str] = Field(default=None, max_length=320)
    base_url: Optional[str] = Field(default=None, max_length=240)


class AiModelsListResponse(BaseModel):
    provider: AIProviderKind
    models: list[str] = Field(default_factory=list)
    fetched_live: bool = False
    error: Optional[str] = None


HardwareProfileMode = Literal["auto", "low", "medium", "high"]
DetectorBackend = Literal["rfdetr", "yolo", "rfdetr_soccernet"]


class HardwareProfileUpdateRequest(BaseModel):
    profile_mode: Optional[HardwareProfileMode] = None
    detector_backend: Optional[DetectorBackend] = None


class HardwareProfileStatusResponse(BaseModel):
    profile_mode: HardwareProfileMode
    resolved_tier: Literal["low", "medium", "high"]
    detector_backend: DetectorBackend = "rfdetr"
    tier_reason: str
    hardware: dict[str, Any]
    cv_plan: dict[str, Any]


class VideoAbBenchmarkRequest(BaseModel):
    video_path: str = Field(..., min_length=1, max_length=600)
    n_samples: int = Field(default=10, ge=3, le=24)


class CustomPlayerEvaluateRequest(BaseModel):
    player_name: str = Field(..., min_length=1, max_length=120)
    position_group: PositionML
    age: float = Field(default=22.0, ge=14.0, le=45.0)
    team: Optional[str] = Field(default="Custom Club", max_length=120)
    league: Optional[str] = Field(default="Custom Input", max_length=120)
    height_cm: Optional[float] = Field(default=None, ge=140.0, le=225.0)
    weight_kg: Optional[float] = Field(default=None, ge=45.0, le=130.0)
    league_power_rating: float = Field(default=78.0, ge=40.0, le=100.0)
    minutes: Optional[int] = Field(default=900, ge=0, le=6000)
    market_value_eur: Optional[float] = Field(default=None, ge=0.0)
    stats: dict[str, Optional[float]] = Field(default_factory=dict)


class CustomCsvUploadResponse(BaseModel):
    total_rows: int
    evaluated_count: int
    skipped_count: int
    warnings: list[str] = Field(default_factory=list)
    reports: list[Any] = Field(default_factory=list)


class DatasetStats(BaseModel):
    total_rows: int
    unique_players: int
    league_count: int
    countries_count: int
    position_counts: dict[str, int]
    ml_gallery_players: int
    ml_gallery_leagues: int
    last_loaded_utc: str
    dataset_file: str


class FilterOptions(BaseModel):
    leagues: list[str]
    countries: list[str]
    positions: list[str]
    position_groups: list[str]
    tactical_roles: list[str] = Field(default_factory=list)


class PlayerSummary(BaseModel):
    player_id: int
    name: str
    age: Optional[int] = None
    team: str
    league: str
    country: Optional[str] = None
    league_power_rating: float
    position: str
    position_group: str
    ml_position_group: Optional[PositionML] = None
    ml_supported: bool
    photo_url: Optional[str] = None
    height_cm: Optional[float] = None
    foot: Optional[str] = None
    market_value_eur: Optional[float] = None
    minutes: Optional[int] = None
    appearances: Optional[int] = None
    rating: Optional[float] = None
    physical_score: Optional[float] = None
    goals_p90: Optional[float] = None
    assists_p90: Optional[float] = None
    xg_p90: Optional[float] = None
    shots_p90: Optional[float] = None
    passes_p90: Optional[float] = None
    chances_created_p90: Optional[float] = None
    tackles_p90: Optional[float] = None
    multi_club_entries: int = 1


class PlayerSearchResponse(BaseModel):
    query: str
    total: int
    page: int
    page_size: int
    items: list[PlayerSummary]


class FeatureFieldProvenance(BaseModel):
    name: str
    value: Optional[float | str] = None
    provenance: ProvenanceStatus
    note: str


class RoleProbabilityItem(BaseModel):
    role: str
    probability_pct: float
    position_group: str


class TacticalRoleOutput(BaseModel):
    primary_role: str
    primary_prob_pct: float
    secondary_role: str
    secondary_prob_pct: float
    third_role: str
    third_prob_pct: float
    position_group: PositionML
    role_probabilities: list[RoleProbabilityItem]
    secondary_role_probabilities: list[RoleProbabilityItem] = Field(default_factory=list)
    member_predictions: dict[str, str]
    interpretation: str


class StyleTwinItem(BaseModel):
    player_id: int
    player_name: str
    player_age: Optional[float] = None
    position_group: str
    teams_played: str
    league_name_clean: str
    country: Optional[str] = None
    primary_tactical_role: str
    cosine_similarity_score: float = Field(..., description="Hybrid metric-space cosine similarity scaled 0-100.")
    games_rating: Optional[float] = None
    minutes: Optional[int] = None
    goals_p90: Optional[float] = None
    assists_p90: Optional[float] = None
    market_value_eur: Optional[float] = None
    photo_url: Optional[str] = None
    dataset_source: Optional[Literal["api_football", "nextgen"]] = None
    style_phrases: list[str] = Field(default_factory=list)


class SimilarPlayersRequest(BaseModel):
    player_id: Optional[int] = None
    player_name: Optional[str] = Field(default=None, max_length=120)
    dataset: Literal["api_football", "nextgen", "all"] = "all"
    league: Optional[str] = Field(default=None, max_length=120)
    country: Optional[str] = Field(default=None, max_length=80)
    position_group: Optional[str] = Field(default=None, max_length=12)
    tactical_role: Optional[str] = Field(default=None, max_length=80)
    min_age: Optional[int] = Field(default=None, ge=14, le=50)
    max_age: Optional[int] = Field(default=None, ge=14, le=50)
    max_value_eur: Optional[float] = Field(default=None, ge=0)
    min_minutes: int = Field(default=0, ge=0, le=5000)
    min_rating: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    same_position_only: bool = True
    limit: int = Field(default=12, ge=1, le=50)


class SimilarPlayersResponse(BaseModel):
    reference_player: PlayerSummary
    reference_role: Optional[str] = None
    dataset_searched: str
    filters_applied: dict[str, Any] = Field(default_factory=dict)
    total_candidates_checked: int = 0
    items: list[StyleTwinItem] = Field(default_factory=list)


class ComparePlayersRequest(BaseModel):
    player_ids: list[int] = Field(..., min_length=2, max_length=4)


class ComparePlayerEntry(BaseModel):
    player: PlayerSummary
    primary_role: Optional[str] = None
    secondary_role: Optional[str] = None
    x_rating: Optional[float] = None
    breakout_prob_pct: Optional[float] = None
    decision_score: Optional[float] = None
    recommendation: Optional[str] = None
    stats: dict[str, Optional[float]] = Field(default_factory=dict)
    percentiles: dict[str, Optional[float]] = Field(default_factory=dict)
    value_verdict: Optional[str] = None


class ComparePlayersResponse(BaseModel):
    players: list[ComparePlayerEntry]
    metric_keys: list[dict[str, str]] = Field(default_factory=list)
    summary_notes: list[str] = Field(default_factory=list)


class AgentChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class AgentToolTrace(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str


class AgentChatRequest(BaseModel):
    messages: list[AgentChatMessage] = Field(..., min_length=1, max_length=30)
    lang: Literal["en", "ar"] = "en"
    active_player_id: Optional[int] = None
    active_dataset: DatasetPoolKind = "api_football"
    max_tool_rounds: int = Field(default=4, ge=1, le=6)


class AgentChatResponse(BaseModel):
    reply: str
    provider_used: str
    tools_called: list[AgentToolTrace] = Field(default_factory=list)
    recommended_players: list[PlayerSummary] = Field(default_factory=list)
    similar_results: list[StyleTwinItem] = Field(default_factory=list)
    comparison: Optional[ComparePlayersResponse] = None
    rag_sources: list[str] = Field(default_factory=list)
    suggested_followups: list[str] = Field(default_factory=list)


class StyleMatchingOutput(BaseModel):
    similarity_metric_definition: str
    tactical_twins: list[StyleTwinItem]
    cross_position_twins: list[StyleTwinItem]
    query_umap_xy: Optional[list[float]] = None


class BreakoutOutput(BaseModel):
    breakout_prob_pct: float
    power_adjusted_score: float
    x_rating: float
    usage_blind_prob_pct: float
    senior_q80_cutoff: float
    optimal_threshold_pct: float
    cohort_note: str
    top_drivers: list[str]


class DecisionOutput(BaseModel):
    decision_score: float
    recommendation: Literal["Strong Fit", "Monitor", "Pass"]
    sample_confidence_pct: float
    tactical_fit_score: float
    upside_score: float
    physical_telemetry_score: Optional[float] = None
    strengths: list[str]
    concerns: list[str]
    disclaimer: str


class AllModelsReport(BaseModel):
    tactical_role: TacticalRoleOutput
    style_matching: StyleMatchingOutput
    u23_breakout: BreakoutOutput
    decision: DecisionOutput


# ------------------------------------------------------------------
# Extended UI Features (Strengths, Weaknesses, Medians, Value, Risks)
# ------------------------------------------------------------------
class MetricStrengthItem(BaseModel):
    key: str
    label: str
    value: Optional[float] = None
    percentile: Optional[float] = None


class MedianRowItem(BaseModel):
    key: str
    label: str
    him: Optional[float] = None
    twin: Optional[float] = None
    median: Optional[float] = None
    him_pct: Optional[float] = None
    twin_pct: Optional[float] = None


class MarketValueModelOut(BaseModel):
    output_pct: Optional[float] = None
    value_pct: Optional[float] = None
    output_per_million: Optional[float] = None
    cheap_rank: Optional[int] = None
    verdict: Literal["Bargain", "Fair Value", "Premium", "Unavailable"]
    peers_count: int = 0


class RiskFlagItem(BaseModel):
    flag: str
    severity: Literal["high", "medium", "low"]
    value: str


class DevelopmentMoveOut(BaseModel):
    target_role: str
    fit_pct: float
    lacks: list[str]
    already_has: list[str]
    work_on_line: str


class RadarAxisItem(BaseModel):
    key: str
    label: str
    him: float
    twin: Optional[float] = None


class ScoutingExtras(BaseModel):
    style_phrases: list[str] = Field(default_factory=list)
    radar_axes: list[RadarAxisItem] = Field(default_factory=list)
    strengths: list[MetricStrengthItem] = Field(default_factory=list)
    weaknesses: list[MetricStrengthItem] = Field(default_factory=list)
    median_cohort_label: str = ""
    median_rows: list[MedianRowItem] = Field(default_factory=list)
    value_model: MarketValueModelOut
    risk_flags: list[RiskFlagItem] = Field(default_factory=list)
    development_move: Optional[DevelopmentMoveOut] = None


class SourceCitation(BaseModel):
    title: str
    url: str
    publisher: Optional[str] = None


class FullPlayerReport(BaseModel):
    report_id: str
    generated_at_utc: str
    data_source: DataSourceKind
    source_label: str
    source_citations: list[SourceCitation] = Field(default_factory=list)
    player: PlayerSummary
    ml_supported: bool
    ml_unsupported_reason: Optional[str] = None
    current_season_stats: dict[str, Any]
    cohort_percentiles: dict[str, Optional[float]] = Field(default_factory=dict)
    ml_feature_vector_41: dict[str, Optional[float | str]]
    feature_provenance: list[FeatureFieldProvenance]
    models: Optional[AllModelsReport] = None
    extras: Optional[ScoutingExtras] = None
    limitations: list[str] = Field(default_factory=list)


class BudgetXISlot(BaseModel):
    slot: str
    line_role: str
    player: PlayerSummary


class BudgetXIResponse(BaseModel):
    formation: str
    max_age: int
    budget_eur: float
    total_spent_eur: float
    remaining_eur: float
    avg_rating: float
    slots: list[BudgetXISlot]


class AnalystReportRequest(BaseModel):
    player_id: Optional[int] = None
    report_snapshot: Optional[FullPlayerReport] = None
    mode: AnalystMode = "blueprint"
    lang: Literal["en", "ar"] = "en"


class AnalystReportResponse(BaseModel):
    mode: AnalystMode
    lang: Literal["en", "ar"]
    provider_used: str
    text: str


class PlayerAskRequest(BaseModel):
    player_id: Optional[int] = None
    report_snapshot: Optional[FullPlayerReport] = None
    question: str = Field(..., min_length=1, max_length=500)
    lang: Literal["en", "ar"] = "en"


class PlayerAskResponse(BaseModel):
    provider_used: str
    answer: str


class GeminiLookupRequest(BaseModel):
    player_name: str = Field(..., min_length=2, max_length=120)
    club_hint: Optional[str] = Field(default=None, max_length=80)
    position_hint: Optional[PositionML] = None


class GeminiLookupResponse(BaseModel):
    status: Literal["found", "data_not_available", "not_configured", "error"]
    query: str
    message: str
    sources: list[SourceCitation] = Field(default_factory=list)
    report: Optional[FullPlayerReport] = None


class VideoAnalyzePathRequest(BaseModel):
    video_path: str = Field(..., min_length=3, max_length=500)
    player_name: str = Field(..., min_length=1, max_length=120)
    position_group: PositionML
    player_age: float = Field(..., ge=14.0, le=45.0)
    height_cm: float = Field(default=178.0, ge=140.0, le=225.0)
    weight_kg: float = Field(default=72.0, ge=45.0, le=130.0)
    league_power_rating: float = Field(default=75.0, ge=40.0, le=100.0)
    use_vlm: bool = False
    calibration_path: Optional[str] = None


class TrackSelectRequest(BaseModel):
    track_id: int = Field(..., ge=1)
    use_vlm: bool = False


class TrackCandidate(BaseModel):
    track_id: int
    role_hint: str
    team_colour_hex: Optional[str] = None
    frames_visible: int
    first_frame: int
    last_frame: int
    sample_bbox_xyxy: list[int]
    crop_image_url: Optional[str] = None


class VideoJobStatus(BaseModel):
    job_id: str
    status: Literal[
        "queued",
        "preparing_preview",
        "awaiting_track_selection",
        "running",
        "completed",
        "failed",
        "cancelled",
    ]
    current_stage: str
    stage_index: int
    total_stages: int
    progress_percent: Optional[float] = None
    message: str
    created_at_utc: str
    updated_at_utc: str
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    player_name: str
    position_group: PositionML
    video_filename: str
    duration_sec: Optional[float] = None
    fps: Optional[float] = None
    n_frames: Optional[int] = None
    calibrated: bool = False
    selected_track_id: Optional[int] = None
    preview_frames: list[str] = Field(default_factory=list)
    preview_video_url: Optional[str] = None
    track_candidates: list[TrackCandidate] = Field(default_factory=list)


class VideoEventEvidence(BaseModel):
    event_id: str
    event_type: str
    outcome: Optional[str] = None
    start_sec: float
    end_sec: float
    trigger_frame: Optional[int] = None
    min_distance_m: Optional[float] = None
    source: Literal["heuristic_calibrated", "heuristic_uncalibrated", "gemini_vlm", "vlm_enriched"]
    note: str
    clip_url: Optional[str] = None


class PhysicalTelemetrySummary(BaseModel):
    calibrated_pitch_metres: bool
    calibration_note: str
    observed_duration_sec: float
    active_minutes: float
    usable_frame_coverage_pct: float
    target_visibility_pct: Optional[float] = None
    calibration_valid_pct: Optional[float] = None
    top_speed_kmh: Optional[float] = None
    distance_km: Optional[float] = None
    distance_per90_km: Optional[float] = None
    sprint_count_per90: Optional[float] = None
    heatmap_points_m: list[list[float]] = Field(default_factory=list)


class OpenTrackingImportRequest(BaseModel):
    source: Literal["offline_demo", "metrica", "skillcorner"] = "offline_demo"
    match_id: int = Field(default=1, ge=0, le=99_999_999)
    start_s: float = Field(default=0.0, ge=0.0, le=7200.0)
    end_s: float = Field(default=12.0, ge=1.0, le=7200.0)
    player_name: str = Field(default="Open Tracking Midfielder", min_length=1, max_length=120)
    position_group: PositionML = "MID"
    player_age: float = Field(default=22.0, ge=14.0, le=45.0)
    height_cm: float = Field(default=180.0, ge=140.0, le=225.0)
    weight_kg: float = Field(default=74.0, ge=45.0, le=130.0)
    league_power_rating: float = Field(default=85.0, ge=40.0, le=100.0)
    target_track_id: Optional[int] = Field(default=None, ge=1)


class TacticalReplaySummary(BaseModel):
    tactical_2d_generated: bool = False
    side_by_side_generated: bool = False
    frames_rendered: int = 0
    home_space_control_pct: Optional[float] = None
    away_space_control_pct: Optional[float] = None
    home_defensive_line_m: Optional[float] = None
    away_defensive_line_m: Optional[float] = None
    home_shape_width_m: Optional[float] = None
    home_shape_length_m: Optional[float] = None
    home_hull_area_m2: Optional[float] = None
    away_shape_width_m: Optional[float] = None
    away_shape_length_m: Optional[float] = None
    away_hull_area_m2: Optional[float] = None
    pass_chains_count: int = 0
    longest_pass_chain: int = 0
    attack_map_generated: bool = False
    attack_map_url: Optional[str] = None
    pass_network_generated: bool = False
    pass_network_url: Optional[str] = None
    home_xt: Optional[float] = None
    away_xt: Optional[float] = None
    progressive_passes_total: int = 0
    progressive_carries_total: int = 0
    all_players_stats: list[dict[str, Any]] = Field(default_factory=list)
    pass_network_edges: list[dict[str, Any]] = Field(default_factory=list)
    pass_chains: list[dict[str, Any]] = Field(default_factory=list)
    layers_enabled: list[str] = Field(default_factory=list)


class VideoReportResponse(BaseModel):
    job: VideoJobStatus
    telemetry: PhysicalTelemetrySummary
    raw_event_counts: dict[str, Any]
    event_evidence: list[VideoEventEvidence]
    overlay_video_url: Optional[str] = None
    tactical_2d_video_url: Optional[str] = None
    side_by_side_video_url: Optional[str] = None
    tactical_summary: Optional[TacticalReplaySummary] = None
    scouting_report: FullPlayerReport
