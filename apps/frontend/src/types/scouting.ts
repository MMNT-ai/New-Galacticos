export type PositionML = "DEF" | "MID" | "FWD";
export type DataSourceKind = "local_csv" | "api_football" | "gemini_web_lookup" | "cv_video_extraction" | "custom_input";
export type DatasetPoolKind = "api_football" | "nextgen";
export type AIProviderKind = "gemini" | "openai_compatible" | "none";
export type AnalystMode = "blueprint" | "twin" | "bargain" | "redflag";

export interface AiConfigStatusResponse {
  configured: boolean;
  provider: AIProviderKind;
  masked_key: string | null;
  base_url: string | null;
  model_name: string | null;
  source: "env" | "ui_session" | "none";
  verified?: boolean | null;
  verify_message?: string | null;
  available_models?: string[];
}

export interface AiModelsListResponse {
  provider: AIProviderKind;
  models: string[];
  fetched_live: boolean;
  error: string | null;
}

export type HardwareProfileMode = "auto" | "low" | "medium" | "high";
export type DetectorBackend = "rfdetr" | "yolo" | "rfdetr_soccernet";

export interface HardwareProfileStatusResponse {
  profile_mode: HardwareProfileMode;
  resolved_tier: "low" | "medium" | "high";
  detector_backend: DetectorBackend;
  tier_reason: string;
  hardware: {
    gpu: {
      cuda_available: boolean;
      device_name: string | null;
      vram_total_gb: number;
      vram_free_gb: number;
      compute_capability: string | null;
      fp16_tensor_cores: boolean;
    };
    ram: {
      total_gb: number;
      available_gb: number;
    };
    cpu: {
      logical_cores: number;
    };
    ssd: {
      path: string;
      total_gb: number;
      free_gb: number;
    };
  };
  cv_plan: {
    resolution: number;
    batch_size: number;
    chunk_duration_sec: number;
    chunk_overlap_sec: number;
    target_fps_medium: number;
    target_fps_long: number;
    work_max_width: number;
    overlay_max_width: number;
    overlay_crf: number;
    cpu_threads: number;
    use_reid_bridge: boolean;
    estimated_vram_gb: number;
    estimated_ram_chunk_gb: number;
  };
}

export interface CustomPlayerEvaluateRequest {
  player_name: string;
  position_group: PositionML;
  age: number;
  team?: string;
  league?: string;
  height_cm?: number | null;
  weight_kg?: number | null;
  league_power_rating?: number;
  minutes?: number | null;
  market_value_eur?: number | null;
  stats: Record<string, number | null>;
}

export interface CustomCsvUploadResponse {
  total_rows: number;
  evaluated_count: number;
  skipped_count: number;
  warnings: string[];
  reports: FullPlayerReport[];
}

export interface DatasetStats {
  total_rows: number;
  unique_players: number;
  league_count: number;
  countries_count: number;
  position_counts: Record<string, number>;
  ml_gallery_players: number;
  ml_gallery_leagues: number;
  last_loaded_utc: string;
  dataset_file: string;
}

export interface HealthResponse {
  status: string;
  brand: string;
  ml_loaded: boolean;
  ml_error: string | null;
  dataset: DatasetStats;
  datasets?: {
    api_football: DatasetStats;
    nextgen: DatasetStats;
  };
  ai: AiConfigStatusResponse;
  gpu: {
    cuda_available: boolean;
    device_name: string | null;
    vram_gb: number | null;
  };
  ml_benchmarks: Record<string, Record<string, unknown>>;
}

export interface FilterOptions {
  leagues: string[];
  countries: string[];
  positions: string[];
  position_groups: string[];
  tactical_roles?: string[];
}

export interface PlayerSummary {
  player_id: number;
  name: string;
  age: number | null;
  team: string;
  league: string;
  country: string | null;
  league_power_rating: number;
  position: string;
  position_group: string;
  ml_position_group: PositionML | null;
  ml_supported: boolean;
  photo_url: string | null;
  height_cm: number | null;
  foot: string | null;
  market_value_eur: number | null;
  minutes: number | null;
  appearances: number | null;
  rating: number | null;
  physical_score: number | null;
  goals_p90: number | null;
  assists_p90: number | null;
  xg_p90: number | null;
  shots_p90: number | null;
  passes_p90: number | null;
  chances_created_p90: number | null;
  tackles_p90: number | null;
  multi_club_entries: number;
}

export interface PlayerSearchResponse {
  query: string;
  total: number;
  page: number;
  page_size: number;
  items: PlayerSummary[];
}

export interface FeatureFieldProvenance {
  name: string;
  value: number | string | null;
  provenance: "observed" | "derived" | "unavailable_imputed";
  note: string;
}

export interface RoleProbabilityItem {
  role: string;
  probability_pct: number;
  position_group: string;
}

export interface TacticalRoleOutput {
  primary_role: string;
  primary_prob_pct: number;
  secondary_role: string;
  secondary_prob_pct: number;
  third_role: string;
  third_prob_pct: number;
  position_group: PositionML;
  role_probabilities: RoleProbabilityItem[];
  secondary_role_probabilities: RoleProbabilityItem[];
  member_predictions: Record<string, string>;
  interpretation: string;
}

export interface StyleTwinItem {
  player_id: number;
  player_name: string;
  player_age: number | null;
  position_group: string;
  teams_played: string;
  league_name_clean: string;
  country?: string | null;
  primary_tactical_role: string;
  cosine_similarity_score: number;
  games_rating: number | null;
  minutes?: number | null;
  goals_p90?: number | null;
  assists_p90?: number | null;
  market_value_eur: number | null;
  photo_url: string | null;
  dataset_source?: "api_football" | "nextgen" | null;
  style_phrases: string[];
}

export interface SimilarPlayersResponse {
  reference_player: PlayerSummary;
  reference_role: string | null;
  dataset_searched: string;
  filters_applied: Record<string, unknown>;
  total_candidates_checked: number;
  items: StyleTwinItem[];
}

export interface ComparePlayerEntry {
  player: PlayerSummary;
  primary_role: string | null;
  secondary_role: string | null;
  x_rating: number | null;
  breakout_prob_pct: number | null;
  decision_score: number | null;
  recommendation: string | null;
  stats: Record<string, number | null>;
  percentiles: Record<string, number | null>;
  value_verdict: string | null;
}

export interface ComparePlayersResponse {
  players: ComparePlayerEntry[];
  metric_keys: { key: string; label: string }[];
  summary_notes: string[];
}

export interface AgentChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface AgentToolTrace {
  tool: string;
  arguments: Record<string, unknown>;
  summary: string;
}

export interface AgentChatResponse {
  reply: string;
  provider_used: string;
  tools_called: AgentToolTrace[];
  recommended_players: PlayerSummary[];
  similar_results: StyleTwinItem[];
  comparison: ComparePlayersResponse | null;
  rag_sources: string[];
  suggested_followups: string[];
}

export interface StyleMatchingOutput {
  similarity_metric_definition: string;
  tactical_twins: StyleTwinItem[];
  cross_position_twins: StyleTwinItem[];
  query_umap_xy: number[] | null;
}

export interface BreakoutOutput {
  breakout_prob_pct: number;
  power_adjusted_score: number;
  x_rating: number;
  usage_blind_prob_pct: number;
  senior_q80_cutoff: number;
  optimal_threshold_pct: number;
  cohort_note: string;
  top_drivers: string[];
}

export interface DecisionOutput {
  decision_score: number;
  recommendation: "Strong Fit" | "Monitor" | "Pass";
  sample_confidence_pct: number;
  tactical_fit_score: number;
  upside_score: number;
  physical_telemetry_score: number | null;
  strengths: string[];
  concerns: string[];
  disclaimer: string;
}

export interface AllModelsReport {
  tactical_role: TacticalRoleOutput;
  style_matching: StyleMatchingOutput;
  u23_breakout: BreakoutOutput;
  decision: DecisionOutput;
}

export interface MetricStrengthItem {
  key: string;
  label: string;
  value: number | null;
  percentile: number | null;
}

export interface MedianRowItem {
  key: string;
  label: string;
  him: number | null;
  twin: number | null;
  median: number | null;
  him_pct: number | null;
  twin_pct: number | null;
}

export interface MarketValueModelOut {
  output_pct: number | null;
  value_pct: number | null;
  output_per_million: number | null;
  cheap_rank: number | null;
  verdict: "Bargain" | "Fair Value" | "Premium" | "Unavailable";
  peers_count: number;
}

export interface RiskFlagItem {
  flag: string;
  severity: "high" | "medium" | "low";
  value: string;
}

export interface DevelopmentMoveOut {
  target_role: string;
  fit_pct: number;
  lacks: string[];
  already_has: string[];
  work_on_line: string;
}

export interface RadarAxisItem {
  key: string;
  label: string;
  him: number;
  twin: number | null;
}

export interface ScoutingExtras {
  style_phrases: string[];
  radar_axes: RadarAxisItem[];
  strengths: MetricStrengthItem[];
  weaknesses: MetricStrengthItem[];
  median_cohort_label: string;
  median_rows: MedianRowItem[];
  value_model: MarketValueModelOut;
  risk_flags: RiskFlagItem[];
  development_move: DevelopmentMoveOut | null;
}

export interface SourceCitation {
  title: string;
  url: string;
  publisher: string | null;
}

export interface FullPlayerReport {
  report_id: string;
  generated_at_utc: string;
  data_source: DataSourceKind;
  source_label: string;
  source_citations: SourceCitation[];
  player: PlayerSummary;
  ml_supported: boolean;
  ml_unsupported_reason: string | null;
  current_season_stats: Record<string, number | string | null>;
  cohort_percentiles: Record<string, number | null>;
  ml_feature_vector_41: Record<string, number | string | null>;
  feature_provenance: FeatureFieldProvenance[];
  models: AllModelsReport | null;
  extras: ScoutingExtras | null;
  limitations: string[];
}

export interface BudgetXISlot {
  slot: string;
  line_role: string;
  player: PlayerSummary;
}

export interface BudgetXIResponse {
  formation: string;
  max_age: number;
  budget_eur: number;
  total_spent_eur: number;
  remaining_eur: number;
  avg_rating: number;
  slots: BudgetXISlot[];
}

export interface GeminiLookupResponse {
  status: "found" | "data_not_available" | "not_configured" | "error";
  query: string;
  message: string;
  sources: SourceCitation[];
  report: FullPlayerReport | null;
}

export interface TrackCandidate {
  track_id: number;
  role_hint: string;
  team_colour_hex: string | null;
  frames_visible: number;
  first_frame: number;
  last_frame: number;
  sample_bbox_xyxy: number[];
  crop_image_url: string | null;
}

export interface VideoJobStatus {
  job_id: string;
  status: "queued" | "preparing_preview" | "awaiting_track_selection" | "running" | "completed" | "failed" | "cancelled";
  current_stage: string;
  stage_index: number;
  total_stages: number;
  progress_percent: number | null;
  message: string;
  created_at_utc: string;
  updated_at_utc: string;
  error_code: string | null;
  error_message: string | null;
  player_name: string;
  position_group: PositionML;
  video_filename: string;
  duration_sec: number | null;
  fps: number | null;
  n_frames: number | null;
  calibrated: boolean;
  selected_track_id: number | null;
  preview_frames: string[];
  preview_video_url: string | null;
  track_candidates: TrackCandidate[];
}

export interface VideoEventEvidence {
  event_id: string;
  event_type: string;
  outcome: string | null;
  start_sec: number;
  end_sec: number;
  trigger_frame: number | null;
  min_distance_m: number | null;
  source: "heuristic_calibrated" | "heuristic_uncalibrated" | "gemini_vlm";
  note: string;
  clip_url: string | null;
}

export interface PhysicalTelemetrySummary {
  calibrated_pitch_metres: boolean;
  calibration_note: string;
  observed_duration_sec: number;
  active_minutes: number;
  usable_frame_coverage_pct: number;
  target_visibility_pct?: number | null;
  calibration_valid_pct?: number | null;
  top_speed_kmh: number | null;
  distance_km: number | null;
  distance_per90_km: number | null;
  sprint_count_per90: number | null;
  heatmap_points_m: number[][];
}

export type OpenTrackingSource = "offline_demo" | "metrica" | "skillcorner";

export interface OpenTrackingImportRequest {
  source: OpenTrackingSource;
  match_id?: number;
  start_s?: number;
  end_s?: number;
  player_name?: string;
  position_group?: PositionML;
  player_age?: number;
  height_cm?: number;
  weight_kg?: number;
  league_power_rating?: number;
  target_track_id?: number | null;
}

export interface PassChainSegment {
  seq: number | null;
  type: "pass" | "carry" | "shot";
  frame_start: number;
  frame_end: number;
  from_tid: number;
  to_tid: number | null;
  from_xy_m: [number, number];
  to_xy_m: [number, number];
  length_m: number;
}

export interface PassChain {
  chain_id: number;
  team: "home" | "away" | string;
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  ended_by: "shot" | "turnover" | "end_of_clip" | string;
  passes_count: number;
  total_distance_m: number;
  progressive_distance_m: number;
  segments: PassChainSegment[];
}

export interface AllPlayerStat {
  track_id: number;
  jersey_number: number | null;
  team: "home" | "away" | string;
  role: "goalkeeper" | "outfield" | string;
  is_target: boolean;
  frames_observed: number;
  avg_x_m: number;
  avg_y_m: number;
  distance_m: number;
  top_speed_kmh: number;
  sprints: number;
  touches: number;
  passes_completed: number;
  passes_received: number;
  progressive_passes: number;
  carries: number;
  progressive_carries: number;
  shots: number;
  xt_pass: number;
  xt_carry: number;
  xt_generated: number;
}

export interface PassNetworkEdge {
  from_tid: number;
  to_tid: number;
  team: "home" | "away" | string;
  count: number;
  total_xt: number;
  progressive_count: number;
}

export interface TacticalReplaySummary {
  tactical_2d_generated: boolean;
  side_by_side_generated: boolean;
  frames_rendered: number;
  home_space_control_pct: number | null;
  away_space_control_pct: number | null;
  home_defensive_line_m: number | null;
  away_defensive_line_m: number | null;
  home_shape_width_m: number | null;
  home_shape_length_m: number | null;
  home_hull_area_m2: number | null;
  away_shape_width_m: number | null;
  away_shape_length_m: number | null;
  away_hull_area_m2: number | null;
  pass_chains_count?: number;
  longest_pass_chain?: number;
  attack_map_generated?: boolean;
  attack_map_url?: string | null;
  pass_network_generated?: boolean;
  pass_network_url?: string | null;
  home_xt?: number | null;
  away_xt?: number | null;
  progressive_passes_total?: number;
  progressive_carries_total?: number;
  all_players_stats?: AllPlayerStat[];
  pass_network_edges?: PassNetworkEdge[];
  pass_chains?: PassChain[];
  layers_enabled: string[];
}

export interface VideoReportResponse {
  job: VideoJobStatus;
  telemetry: PhysicalTelemetrySummary;
  raw_event_counts: Record<string, number>;
  event_evidence: VideoEventEvidence[];
  overlay_video_url: string | null;
  tactical_2d_video_url?: string | null;
  side_by_side_video_url?: string | null;
  tactical_summary?: TacticalReplaySummary | null;
  scouting_report: FullPlayerReport;
}

export interface VideoAbModelMetrics {
  detector: DetectorBackend;
  label: string;
  frames_tested: number;
  total_ms: number;
  avg_ms_per_frame: number;
  effective_fps: number;
  avg_players_per_frame: number;
  min_players: number;
  max_players: number;
  ball_frames_detected: number;
  ball_detection_rate_pct: number;
  avg_player_confidence: number;
  avg_ball_confidence: number | null;
}

export interface VideoAbSampleFrame {
  frame_index: number;
  timestamp_sec: number;
  rfdetr_image_url: string;
  yolo_image_url: string;
  rfdetr_players: number;
  yolo_players: number;
  rfdetr_ball: number;
  yolo_ball: number;
}

export interface VideoAbBenchmarkResponse {
  benchmark_id: string;
  video_filename: string;
  duration_sec: number;
  resolution: number;
  batch_size: number;
  rfdetr: VideoAbModelMetrics;
  yolo: VideoAbModelMetrics;
  mean_player_iou_agreement: number;
  winners: {
    speed: DetectorBackend;
    speed_multiplier: number;
    ball_detection: DetectorBackend | "tie";
    player_recall: DetectorBackend | "tie";
  };
  sample_frames: VideoAbSampleFrame[];
}

export interface SamplePreset {
  label: string;
  video_path: string;
  calibration_path: string | null;
  default_player_name: string;
  default_position_group: PositionML;
  default_age: number;
  default_height_cm: number;
  default_weight_kg: number;
  default_league_power_rating: number;
}
