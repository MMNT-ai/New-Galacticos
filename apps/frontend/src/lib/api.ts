import type {
  AgentChatMessage,
  AgentChatResponse,
  AiConfigStatusResponse,
  AiModelsListResponse,
  AnalystMode,
  BudgetXIResponse,
  ComparePlayersResponse,
  CustomCsvUploadResponse,
  CustomPlayerEvaluateRequest,
  DatasetPoolKind,
  DatasetStats,
  DetectorBackend,
  FilterOptions,
  FullPlayerReport,
  GeminiLookupResponse,
  HardwareProfileMode,
  HardwareProfileStatusResponse,
  HealthResponse,
  OpenTrackingImportRequest,
  PlayerSearchResponse,
  PositionML,
  SamplePreset,
  SimilarPlayersResponse,
  VideoAbBenchmarkResponse,
  VideoJobStatus,
  VideoReportResponse,
} from "@/types/scouting";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8010";

export function assetUrl(path: string | null | undefined): string | undefined {
  if (!path) return undefined;
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path}`;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || data.message || msg;
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/api/health");
}

export async function getDatasetStats(dataset: DatasetPoolKind = "api_football"): Promise<DatasetStats> {
  return apiFetch<DatasetStats>(`/api/dataset/stats?dataset=${dataset}`);
}

export async function getFilterOptions(dataset: DatasetPoolKind = "api_football"): Promise<FilterOptions> {
  return apiFetch<FilterOptions>(`/api/players/filters?dataset=${dataset}`);
}

export async function searchPlayers(
  params: {
    q?: string;
    dataset?: DatasetPoolKind;
    position_group?: string;
    league?: string;
    country?: string;
    tactical_role?: string;
    foot?: string;
    team?: string;
    min_minutes?: number;
    min_rating?: number;
    min_age?: number;
    max_age?: number;
    max_value_eur?: number;
    sort_by?: string;
    sort_dir?: string;
    page?: number;
    page_size?: number;
  },
  signal?: AbortSignal
): Promise<PlayerSearchResponse> {
  const sp = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") {
      sp.set(k, String(v));
    }
  });
  return apiFetch<PlayerSearchResponse>(`/api/players/search?${sp.toString()}`, { signal });
}

export async function findSimilarPlayers(
  body: {
    player_id?: number;
    player_name?: string;
    dataset?: "api_football" | "nextgen" | "all";
    league?: string;
    country?: string;
    position_group?: string;
    tactical_role?: string;
    min_age?: number;
    max_age?: number;
    max_value_eur?: number;
    min_minutes?: number;
    min_rating?: number;
    same_position_only?: boolean;
    limit?: number;
  },
  signal?: AbortSignal
): Promise<SimilarPlayersResponse> {
  return apiFetch<SimilarPlayersResponse>("/api/players/similar", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export async function comparePlayers(playerIds: number[]): Promise<ComparePlayersResponse> {
  return apiFetch<ComparePlayersResponse>("/api/players/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ player_ids: playerIds }),
  });
}

export async function sendAgentChat(
  body: {
    messages: AgentChatMessage[];
    lang: "en" | "ar";
    active_player_id?: number | null;
    active_dataset?: DatasetPoolKind;
    max_tool_rounds?: number;
  },
  signal?: AbortSignal
): Promise<AgentChatResponse> {
  return apiFetch<AgentChatResponse>("/api/agent/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export async function getPlayerReport(playerId: number | string): Promise<FullPlayerReport> {
  return apiFetch<FullPlayerReport>(`/api/players/${playerId}`);
}

export async function getBudgetXI(params: {
  formation: string;
  budget_eur: number;
  max_age: number;
}): Promise<BudgetXIResponse> {
  const sp = new URLSearchParams({
    formation: params.formation,
    budget_eur: String(params.budget_eur),
    max_age: String(params.max_age),
  });
  return apiFetch<BudgetXIResponse>(`/api/scout/budget-xi?${sp.toString()}`);
}

export async function getAnalystReport(body: {
  player_id?: number;
  report_snapshot?: FullPlayerReport;
  mode: AnalystMode;
  lang: "en" | "ar";
}): Promise<{ mode: AnalystMode; lang: string; provider_used: string; text: string }> {
  return apiFetch("/api/scout/analyst", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function askAboutPlayer(body: {
  player_id?: number;
  report_snapshot?: FullPlayerReport;
  question: string;
  lang: "en" | "ar";
}): Promise<{ provider_used: string; answer: string }> {
  return apiFetch("/api/scout/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function getAiConfig(): Promise<AiConfigStatusResponse> {
  return apiFetch<AiConfigStatusResponse>("/api/settings/ai-config");
}

export async function saveAiConfig(body: {
  provider: "gemini" | "openai_compatible" | "none";
  api_key: string | null;
  base_url?: string | null;
  model_name?: string | null;
  verify?: boolean;
}): Promise<AiConfigStatusResponse> {
  return apiFetch<AiConfigStatusResponse>("/api/settings/ai-config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function testAiConfig(): Promise<AiConfigStatusResponse> {
  return apiFetch<AiConfigStatusResponse>("/api/settings/ai-config/test", {
    method: "POST",
  });
}

export async function fetchLiveAiModels(body: {
  provider?: "gemini" | "openai_compatible" | "none";
  api_key?: string | null;
  base_url?: string | null;
}): Promise<AiModelsListResponse> {
  return apiFetch<AiModelsListResponse>("/api/settings/ai-config/models", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function getHardwareProfile(): Promise<HardwareProfileStatusResponse> {
  return apiFetch<HardwareProfileStatusResponse>("/api/settings/hardware");
}

export async function updateHardwareProfile(body: {
  profile_mode?: HardwareProfileMode;
  detector_backend?: DetectorBackend;
}): Promise<HardwareProfileStatusResponse> {
  return apiFetch<HardwareProfileStatusResponse>("/api/settings/hardware", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function runVideoAbBenchmarkPath(body: {
  video_path: string;
  n_samples?: number;
}): Promise<VideoAbBenchmarkResponse> {
  return apiFetch<VideoAbBenchmarkResponse>("/api/video/ab-benchmark", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function runVideoAbBenchmarkUpload(file: File, nSamples = 10): Promise<VideoAbBenchmarkResponse> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("n_samples", String(nSamples));
  return apiFetch<VideoAbBenchmarkResponse>("/api/video/ab-benchmark-upload", {
    method: "POST",
    body: fd,
  });
}

export async function evaluateCustomPlayer(body: CustomPlayerEvaluateRequest): Promise<FullPlayerReport> {
  return apiFetch<FullPlayerReport>("/api/custom/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function uploadCustomCsv(file: File): Promise<CustomCsvUploadResponse> {
  const fd = new FormData();
  fd.append("file", file);
  return apiFetch<CustomCsvUploadResponse>("/api/custom/upload-csv", {
    method: "POST",
    body: fd,
  });
}

export function customTemplateCsvUrl(): string {
  return `${API_BASE}/api/custom/template-csv`;
}

export async function lookupPlayerViaGemini(body: {
  player_name: string;
  club_hint?: string;
  position_hint?: PositionML;
}): Promise<GeminiLookupResponse> {
  return apiFetch<GeminiLookupResponse>("/api/lookup/gemini", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function getSampleVideoPresets(): Promise<{ presets: SamplePreset[] }> {
  return apiFetch<{ presets: SamplePreset[] }>("/api/video/sample-presets");
}

export async function startVideoPathAnalysis(body: {
  video_path: string;
  calibration_path?: string | null;
  player_name: string;
  position_group: PositionML;
  player_age: number;
  height_cm: number;
  weight_kg: number;
  league_power_rating: number;
  use_vlm: boolean;
}): Promise<VideoJobStatus> {
  return apiFetch<VideoJobStatus>("/api/video/analyze-path", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function startVideoUploadAnalysis(formData: FormData): Promise<VideoJobStatus> {
  return apiFetch<VideoJobStatus>("/api/video/analyze-upload", {
    method: "POST",
    body: formData,
  });
}

export async function listVideoJobs(): Promise<VideoJobStatus[]> {
  return apiFetch<VideoJobStatus[]>("/api/jobs");
}

export async function getVideoJob(jobId: string): Promise<VideoJobStatus> {
  return apiFetch<VideoJobStatus>(`/api/jobs/${jobId}`);
}

export async function selectTrackAndRun(
  jobId: string,
  body: { track_id: number; use_vlm: boolean }
): Promise<VideoJobStatus> {
  return apiFetch<VideoJobStatus>(`/api/jobs/${jobId}/select-track`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function cancelVideoJob(jobId: string): Promise<VideoJobStatus> {
  return apiFetch<VideoJobStatus>(`/api/jobs/${jobId}/cancel`, {
    method: "POST",
  });
}

export async function getVideoReport(jobId: string): Promise<VideoReportResponse> {
  return apiFetch<VideoReportResponse>(`/api/jobs/${jobId}/report`);
}

export async function importOpenTracking(body: OpenTrackingImportRequest): Promise<VideoJobStatus> {
  return apiFetch<VideoJobStatus>("/api/video/import-open-tracking", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
