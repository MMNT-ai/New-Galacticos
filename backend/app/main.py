"""FastAPI application for New Galácticos: Local CSV, 3 ML Models, Computer Vision, Cohort Extras & Pluggable AI API."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from .core.config import settings
from .schemas.api import (
    AgentChatRequest,
    AgentChatResponse,
    AiConfigStatusResponse,
    AiConfigUpdateRequest,
    AiModelsListRequest,
    AiModelsListResponse,
    AnalystReportRequest,
    AnalystReportResponse,
    ApiKeyStatusResponse,
    ApiKeyUpdateRequest,
    BudgetXIResponse,
    ComparePlayersRequest,
    ComparePlayersResponse,
    CustomCsvUploadResponse,
    CustomPlayerEvaluateRequest,
    DatasetPoolKind,
    DatasetStats,
    FilterOptions,
    FullPlayerReport,
    GeminiLookupRequest,
    GeminiLookupResponse,
    HardwareProfileStatusResponse,
    HardwareProfileUpdateRequest,
    PlayerAskRequest,
    PlayerAskResponse,
    PlayerSearchResponse,
    PositionML,
    SimilarPlayersRequest,
    SimilarPlayersResponse,
    TrackSelectRequest,
    VideoAbBenchmarkRequest,
    VideoAnalyzePathRequest,
    VideoJobStatus,
    VideoReportResponse,
)
from .services.ai_assistant import answer_player_question, generate_analyst_text
from .services.conversational_agent import build_player_comparison, run_scouting_agent_chat
from .services.csv_repository import PlayerCSVRepository
from .services.custom_eval import evaluate_custom_csv_bytes, evaluate_custom_player, generate_template_csv
from .services.cv_worker import VideoJobManager
from .services.gemini_lookup import lookup_player_via_gemini
from .services.hardware_profile import HardwareManager
from .services.ml_service import MLScoutingService
from .services.photo_index import PhotoIndex
from .services.scouting_extras import build_budget_xi, build_scouting_extras
from .services.scouting_rag import ScoutingRAGIndex

logger = logging.getLogger(__name__)


class AppState:
    repo: PlayerCSVRepository
    ml: MLScoutingService
    jobs: VideoJobManager
    photos: PhotoIndex
    hardware: HardwareManager
    rag: ScoutingRAGIndex


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_initialized()
    yield


app = FastAPI(
    title="New Galácticos — AI Football Scouting Platform",
    version="2.0.0",
    description="Unified FastAPI backend powered by our 3 ML/DL models, 17,730-row dataset, Pitch-Replay GPU CV, and pluggable AI API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_initialized() -> None:
    if not hasattr(state, "hardware"):
        state.hardware = HardwareManager(settings.jobs_dir)
    if not hasattr(state, "photos"):
        state.photos = PhotoIndex(settings.photos_dir)
    if not hasattr(state, "repo"):
        state.repo = PlayerCSVRepository(settings.nextgen_csv, photo_index=state.photos)
    if not hasattr(state, "ml"):
        state.ml = MLScoutingService(settings.ml_artifacts_dir)
        state.ml.try_load()
    if not hasattr(state, "jobs"):
        state.jobs = VideoJobManager(state.ml, settings.jobs_dir)
    if not hasattr(state, "rag"):
        state.rag = ScoutingRAGIndex(state.repo)


@app.get("/api/health")
def health_check() -> dict[str, object]:
    _ensure_initialized()
    gal_n, gal_leagues = state.ml.gallery_info()
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else None
    return {
        "status": "ok",
        "brand": "New Galácticos",
        "ml_loaded": state.ml.loaded,
        "ml_error": state.ml.load_error,
        "dataset": state.repo.stats(ml_gallery_players=gal_n, ml_gallery_leagues=gal_leagues, dataset="api_football").model_dump(),
        "datasets": {
            "api_football": state.repo.stats(ml_gallery_players=gal_n, ml_gallery_leagues=gal_leagues, dataset="api_football").model_dump(),
            "nextgen": state.repo.stats(ml_gallery_players=gal_n, ml_gallery_leagues=gal_leagues, dataset="nextgen").model_dump(),
        },
        "gemini": settings.masked_gemini_key(),
        "ai": settings.ai_status(),
        "gpu": {"cuda_available": cuda_ok, "device_name": gpu_name, "vram_gb": vram_gb},
        "ml_benchmarks": {
            "tactical_role_classifier": state.ml.role_meta.get("holdout_metrics", {}),
            "playing_style_matching": state.ml.style_meta.get("oos_benchmark", {}),
            "u23_breakout_detector": state.ml.u23_meta.get("u23_holdout_metrics", {}),
        },
    }


@app.get("/api/settings/api-key", response_model=ApiKeyStatusResponse)
def get_api_key_status() -> ApiKeyStatusResponse:
    return ApiKeyStatusResponse(**settings.masked_gemini_key())  # type: ignore[arg-type]


@app.put("/api/settings/api-key", response_model=ApiKeyStatusResponse)
def update_api_key(req: ApiKeyUpdateRequest) -> ApiKeyStatusResponse:
    settings.set_gemini_api_key(req.gemini_api_key)
    return ApiKeyStatusResponse(**settings.masked_gemini_key())  # type: ignore[arg-type]


@app.get("/api/settings/ai-config", response_model=AiConfigStatusResponse)
def get_ai_config() -> AiConfigStatusResponse:
    return AiConfigStatusResponse(**settings.ai_status())  # type: ignore[arg-type]


@app.put("/api/settings/ai-config", response_model=AiConfigStatusResponse)
def update_ai_config(req: AiConfigUpdateRequest) -> AiConfigStatusResponse:
    settings.set_ai_config(
        provider=req.provider,
        api_key=req.api_key,
        base_url=req.base_url,
        model_name=req.model_name,
    )
    if req.verify and req.provider != "none" and settings.get_ai_runtime().get("api_key"):
        settings.verify_ai_connection()
    return AiConfigStatusResponse(**settings.ai_status())  # type: ignore[arg-type]


@app.post("/api/settings/ai-config/test", response_model=AiConfigStatusResponse)
def test_ai_config() -> AiConfigStatusResponse:
    settings.verify_ai_connection()
    return AiConfigStatusResponse(**settings.ai_status())  # type: ignore[arg-type]


@app.post("/api/settings/ai-config/models", response_model=AiModelsListResponse)
def list_ai_models(req: AiModelsListRequest) -> AiModelsListResponse:
    res = settings.list_live_models(
        provider=req.provider,
        api_key=req.api_key,
        base_url=req.base_url,
    )
    return AiModelsListResponse(**res)  # type: ignore[arg-type]


@app.get("/api/settings/hardware", response_model=HardwareProfileStatusResponse)
def get_hardware_profile() -> HardwareProfileStatusResponse:
    _ensure_initialized()
    return HardwareProfileStatusResponse(**state.hardware.status())


@app.put("/api/settings/hardware", response_model=HardwareProfileStatusResponse)
def update_hardware_profile(req: HardwareProfileUpdateRequest) -> HardwareProfileStatusResponse:
    _ensure_initialized()
    from .services.cv_service import set_active_detector_backend, set_active_hardware_mode

    if req.profile_mode is not None:
        set_active_hardware_mode(req.profile_mode)
        state.hardware.set_mode(req.profile_mode)
    if req.detector_backend is not None:
        set_active_detector_backend(req.detector_backend)
        state.hardware.set_detector(req.detector_backend)
    return HardwareProfileStatusResponse(**state.hardware.status())


@app.post("/api/custom/evaluate", response_model=FullPlayerReport)
def custom_evaluate_player(req: CustomPlayerEvaluateRequest) -> FullPlayerReport:
    _ensure_initialized()
    return evaluate_custom_player(req, ml=state.ml, repo=state.repo, photos=state.photos)


@app.post("/api/custom/upload-csv", response_model=CustomCsvUploadResponse)
def custom_upload_csv(file: UploadFile = File(...)) -> CustomCsvUploadResponse:
    _ensure_initialized()
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
    try:
        raw = file.file.read(10 * 1024 * 1024 + 1)
        if len(raw) > 10 * 1024 * 1024:
            raise ValueError("CSV file exceeds 10 MB limit.")
        return evaluate_custom_csv_bytes(raw, ml=state.ml, repo=state.repo, photos=state.photos)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        file.file.close()


@app.get("/api/custom/template-csv")
def custom_template_csv() -> PlainTextResponse:
    return PlainTextResponse(
        content=generate_template_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="new_galacticos_template.csv"'},
    )


@app.get("/api/dataset/stats", response_model=DatasetStats)
def dataset_stats(dataset: DatasetPoolKind = Query(default="api_football")) -> DatasetStats:
    _ensure_initialized()
    gal_n, gal_leagues = state.ml.gallery_info()
    return state.repo.stats(ml_gallery_players=gal_n, ml_gallery_leagues=gal_leagues, dataset=dataset)


@app.get("/api/players/filters", response_model=FilterOptions)
def player_filters(dataset: DatasetPoolKind = Query(default="api_football")) -> FilterOptions:
    _ensure_initialized()
    return state.repo.filters(dataset=dataset)


@app.get("/api/players/search", response_model=PlayerSearchResponse)
def search_players(
    q: str = Query(default="", max_length=120),
    dataset: DatasetPoolKind = Query(default="api_football"),
    position_group: Optional[str] = Query(default=None),
    league: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    tactical_role: Optional[str] = Query(default=None),
    foot: Optional[str] = Query(default=None),
    team: Optional[str] = Query(default=None),
    min_minutes: int = Query(default=0, ge=0, le=5000),
    min_rating: Optional[float] = Query(default=None, ge=0.0, le=10.0),
    min_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_value_eur: Optional[float] = Query(default=None, ge=0),
    sort_by: str = Query(default="relevance"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
) -> PlayerSearchResponse:
    _ensure_initialized()
    return state.repo.search(
        q=q,
        dataset=dataset,
        position_group=position_group,
        league=league,
        country=country,
        tactical_role=tactical_role,
        foot=foot,
        team=team,
        min_minutes=min_minutes,
        min_rating=min_rating,
        min_age=min_age,
        max_age=max_age,
        max_value_eur=max_value_eur,
        sort_by=sort_by,
        sort_dir=sort_dir,
        page=page,
        page_size=page_size,
    )


def _run_similar_search(req: SimilarPlayersRequest) -> SimilarPlayersResponse:
    ref = state.repo.resolve_player(player_id=req.player_id, player_name=req.player_name, dataset="all")
    if ref is None:
        raise HTTPException(status_code=404, detail=f"Reference player '{req.player_name or req.player_id}' not found.")
    if not ref.ml_supported:
        raise HTTPException(status_code=400, detail=f"{ref.name} is a goalkeeper; Model 2 similarity supports outfield players (DEF/MID/FWD).")
    rep = _build_csv_report(ref.player_id)
    items, ref_role, checked = state.ml.find_similar_players(
        rep.ml_feature_vector_41,
        repo=state.repo,
        exclude_name=ref.name,
        exclude_player_id=ref.player_id,
        dataset=req.dataset,
        league=req.league,
        country=req.country,
        position_group=req.position_group,
        tactical_role=req.tactical_role,
        min_age=req.min_age,
        max_age=req.max_age,
        max_value_eur=req.max_value_eur,
        min_minutes=req.min_minutes,
        min_rating=req.min_rating,
        same_position_only=req.same_position_only,
        limit=req.limit,
    )
    filters_applied = {
        k: v
        for k, v in {
            "dataset": req.dataset,
            "league": req.league,
            "country": req.country,
            "position_group": req.position_group,
            "tactical_role": req.tactical_role,
            "min_age": req.min_age,
            "max_age": req.max_age,
            "max_value_eur": req.max_value_eur,
            "min_minutes": req.min_minutes or None,
            "min_rating": req.min_rating,
            "same_position_only": req.same_position_only,
        }.items()
        if v is not None
    }
    return SimilarPlayersResponse(
        reference_player=ref,
        reference_role=ref_role,
        dataset_searched=req.dataset,
        filters_applied=filters_applied,
        total_candidates_checked=checked,
        items=items,
    )


@app.post("/api/players/similar", response_model=SimilarPlayersResponse)
def find_similar_players_post(req: SimilarPlayersRequest) -> SimilarPlayersResponse:
    _ensure_initialized()
    return _run_similar_search(req)


@app.post("/api/players/compare", response_model=ComparePlayersResponse)
def compare_players_endpoint(req: ComparePlayersRequest) -> ComparePlayersResponse:
    _ensure_initialized()
    return build_player_comparison(req.player_ids, report_builder=_build_csv_report)


def _build_csv_report(player_id: int) -> FullPlayerReport:
    if player_id <= -10_000_000:
        cat_id = -player_id - 10_000_000
        cat_row = state.repo.get_catalog_row(cat_id)
        if cat_row is None:
            raise HTTPException(status_code=404, detail=f"API Football player {cat_id} not found.")
        summary, current_stats, percentiles, ml_row_41, usage_cols, prov = state.repo.catalog_row_to_report_data(cat_row)
        raw_cat_name = str(cat_row.get("player_name") or summary.name)
        models_out = state.ml.predict_all(
            ml_row_41,
            player_name=summary.name,
            age=float(summary.age or 24),
            league_power_rating=summary.league_power_rating,
            usage_cols=usage_cols,
            sample_minutes=float(summary.minutes or 0),
            is_video_sample=False,
            exclude_catalog_name=raw_cat_name,
        )
        extras = build_scouting_extras(
            summary=summary,
            row=None,
            current_stats=current_stats,
            pcts=percentiles,
            models=models_out,
            repo=state.repo,
            photos=state.photos,
        )
        return FullPlayerReport(
            report_id=f"rep_apifb_{cat_id}_{uuid.uuid4().hex[:6]}",
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            data_source="api_football",
            source_label="API Football Database (41/41 Full Features + Portraits)",
            player=summary,
            ml_supported=True,
            current_season_stats=current_stats,
            cohort_percentiles=percentiles,
            ml_feature_vector_41=ml_row_41,
            feature_provenance=prov,
            models=models_out,
            extras=extras,
            limitations=[
                "Loaded directly from the API Football 7,033-player training database (all 41 ML schema features & official portraits).",
                "Market value EUR is not included in the pure API Football stats feed (switch to NextGen 2025/26 for market valuation comparisons).",
            ],
        )

    row = state.repo.get_row(player_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Player ID {player_id} not found in current-season dataset.")

    summary = state.repo.get_summary(player_id)
    assert summary is not None
    ml_row_41, usage_cols, prov = state.repo.row_to_ml_inputs(row)
    percentiles = state.repo.cohort_percentiles(row)

    stat_cols = [
        "minutes", "appearances", "rating", "physical_score", "goals_p90", "assists_p90",
        "xg_p90", "xa_p90", "shots_p90", "shots_on_target_p90", "chances_created_p90",
        "big_chances_p90", "passes_p90", "long_balls_p90", "line_break_passes_p90",
        "dribbles_p90", "box_touches_p90", "tackles_p90", "interceptions_p90",
        "clearances_p90", "blocks_p90", "recoveries_p90", "def_actions_p90",
        "final_third_wins_p90", "fouls_p90", "aerials_won_p90", "duels_won_p90",
        "ground_duels_won_p90", "saves_p90", "save_pct", "conceded_p90", "clean_sheets",
    ]
    current_stats = {
        col: (None if row.get(col) is None or (isinstance(row.get(col), float) and row.get(col) != row.get(col)) else round(float(row[col]), 3))
        for col in stat_cols
        if col in row.index and not (row.get(col) is None or (isinstance(row.get(col), float) and row.get(col) != row.get(col)))
    }

    if not summary.ml_supported:
        extras = build_scouting_extras(
            summary=summary,
            row=row,
            current_stats=current_stats,
            pcts=percentiles,
            models=None,
            repo=state.repo,
            photos=state.photos,
        )
        return FullPlayerReport(
            report_id=f"rep_csv_{player_id}",
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            data_source="local_csv",
            source_label="Local Current-Season CSV (nextgen-players-all-4830cb4d.csv)",
            player=summary,
            ml_supported=False,
            ml_unsupported_reason="The 3 trained scouting ML models strictly cover outfield positions (DEF / MID / FWD). Goalkeeper (GK) profiles display verified current-season stats, percentiles, and market value audit without outfield ML inference.",
            current_season_stats=current_stats,
            cohort_percentiles=percentiles,
            ml_feature_vector_41=ml_row_41,
            feature_provenance=prov,
            models=None,
            extras=extras,
            limitations=["Goalkeeper (`GK`) records are outside the outfield ML training cohort."],
        )

    models_out = state.ml.predict_all(
        ml_row_41,
        player_name=summary.name,
        age=float(summary.age or 24),
        league_power_rating=summary.league_power_rating,
        usage_cols=usage_cols,
        sample_minutes=float(summary.minutes or 0),
        is_video_sample=False,
        exclude_catalog_name=summary.name,
    )
    extras = build_scouting_extras(
        summary=summary,
        row=row,
        current_stats=current_stats,
        pcts=percentiles,
        models=models_out,
        repo=state.repo,
        photos=state.photos,
    )

    return FullPlayerReport(
        report_id=f"rep_csv_{player_id}_{uuid.uuid4().hex[:6]}",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        data_source="local_csv",
        source_label="Local Current-Season CSV + Schema Adapter",
        player=summary,
        ml_supported=True,
        current_season_stats=current_stats,
        cohort_percentiles=percentiles,
        ml_feature_vector_41=ml_row_41,
        feature_provenance=prov,
        models=models_out,
        extras=extras,
        limitations=[
            "Current-season CSV metrics use an audited schema adapter into the 41-feature training contract; absent fields remain `unavailable_imputed` via PositionGroupImputer.",
            "Trained models evaluate against an outfield reference gallery of 7,033 players across 36 leagues.",
        ],
    )


@app.get("/api/players/{player_id}", response_model=FullPlayerReport)
def get_player_report(player_id: int) -> FullPlayerReport:
    _ensure_initialized()
    return _build_csv_report(player_id)


@app.get("/api/players/{player_id}/similar", response_model=SimilarPlayersResponse)
def find_similar_players_get(
    player_id: int,
    dataset: str = Query(default="all"),
    league: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    position_group: Optional[str] = Query(default=None),
    tactical_role: Optional[str] = Query(default=None),
    min_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_value_eur: Optional[float] = Query(default=None, ge=0),
    min_minutes: int = Query(default=0, ge=0, le=5000),
    min_rating: Optional[float] = Query(default=None, ge=0.0, le=10.0),
    same_position_only: bool = Query(default=True),
    limit: int = Query(default=12, ge=1, le=50),
) -> SimilarPlayersResponse:
    _ensure_initialized()
    ds = dataset if dataset in ("api_football", "nextgen", "all") else "all"
    req = SimilarPlayersRequest(
        player_id=player_id,
        dataset=ds,  # type: ignore[arg-type]
        league=league,
        country=country,
        position_group=position_group,
        tactical_role=tactical_role,
        min_age=min_age,
        max_age=max_age,
        max_value_eur=max_value_eur,
        min_minutes=min_minutes,
        min_rating=min_rating,
        same_position_only=same_position_only,
        limit=limit,
    )
    return _run_similar_search(req)


@app.post("/api/agent/chat", response_model=AgentChatResponse)
def agent_chat_endpoint(req: AgentChatRequest) -> AgentChatResponse:
    _ensure_initialized()
    return run_scouting_agent_chat(
        req.messages,
        lang=req.lang,
        active_player_id=req.active_player_id,
        active_dataset=req.active_dataset,
        max_tool_rounds=req.max_tool_rounds,
        repo=state.repo,
        ml=state.ml,
        photos=state.photos,
        rag=state.rag,
        report_builder=_build_csv_report,
    )


@app.get("/api/scout/budget-xi", response_model=BudgetXIResponse)
def get_budget_xi(
    formation: str = Query(default="4-3-3"),
    budget_eur: float = Query(default=50_000_000.0, ge=5_000_000.0, le=300_000_000.0),
    max_age: int = Query(default=25, ge=18, le=38),
    league: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
) -> BudgetXIResponse:
    _ensure_initialized()
    return build_budget_xi(
        state.repo,
        formation=formation,
        budget_eur=budget_eur,
        max_age=max_age,
        league=league,
        country=country,
    )


@app.post("/api/scout/analyst", response_model=AnalystReportResponse)
def scout_analyst_report(req: AnalystReportRequest) -> AnalystReportResponse:
    _ensure_initialized()
    report = req.report_snapshot
    if report is None:
        if req.player_id is None:
            raise HTTPException(status_code=400, detail="Provide either player_id or report_snapshot.")
        report = _build_csv_report(req.player_id)
    text, provider_used = generate_analyst_text(report, req.mode, req.lang)
    return AnalystReportResponse(mode=req.mode, lang=req.lang, provider_used=provider_used, text=text)


@app.post("/api/scout/ask", response_model=PlayerAskResponse)
def scout_ask_player(req: PlayerAskRequest) -> PlayerAskResponse:
    _ensure_initialized()
    report = req.report_snapshot
    if report is None:
        if req.player_id is None:
            raise HTTPException(status_code=400, detail="Provide either player_id or report_snapshot.")
        report = _build_csv_report(req.player_id)
    ans, provider_used = answer_player_question(report, req.question, req.lang)
    return PlayerAskResponse(provider_used=provider_used, answer=ans)


@app.post("/api/lookup/gemini", response_model=GeminiLookupResponse)
def gemini_web_lookup(req: GeminiLookupRequest) -> GeminiLookupResponse:
    from .services.custom_eval import _compute_custom_percentiles

    _ensure_initialized()
    res = lookup_player_via_gemini(req, state.ml, repo=state.repo)
    if res.report is not None:
        if not res.report.cohort_percentiles and res.report.player.ml_position_group:
            num_stats = {
                k: float(v)
                for k, v in (res.report.current_season_stats or {}).items()
                if isinstance(v, (int, float))
            }
            res.report.cohort_percentiles = _compute_custom_percentiles(
                state.repo,
                res.report.player.ml_position_group,
                num_stats,
            )
        if res.report.extras is None:
            res.report.extras = build_scouting_extras(
                summary=res.report.player,
                row=None,
                current_stats=res.report.current_season_stats,
                pcts=res.report.cohort_percentiles,
                models=res.report.models,
                repo=state.repo,
                photos=state.photos,
            )
    return res


@app.get("/api/video/sample-presets")
def video_sample_presets() -> dict[str, object]:
    from pathlib import Path

    presets = []
    candidate_dirs = [
        settings.root_dir / "data" / "sample_videos",
        settings.root_dir.parent / "data" / "sample_videos",
    ]

    def _find_sample(filename: str) -> Path | None:
        for base in candidate_dirs:
            p = base / filename
            if p.is_file():
                return p.resolve()
        return None

    v08 = _find_sample("08fd33_0.mp4")
    v_br1 = _find_sample("brazil_vs_france_part_01.mp4")
    c08 = settings.pitch_replay_dir / "build" / "cal_08fd33.json"
    if v08 is not None:
        presets.append({
            "label": "Bundesliga 30s Broadcast (08fd33_0.mp4 — Uncalibrated Long-Clip)",
            "video_path": str(v08),
            "calibration_path": None,
            "default_player_name": "Sample Bundesliga Midfielder",
            "default_position_group": "MID",
            "default_age": 22,
            "default_height_cm": 181,
            "default_weight_kg": 75,
            "default_league_power_rating": 90.5,
        })
        if c08.is_file():
            presets.append({
                "label": "Bundesliga Calibrated 8s 2D Pitch-Metre (08fd33_0.mp4)",
                "video_path": str(v08),
                "calibration_path": str(c08),
                "default_player_name": "Sample Bundesliga Midfielder (2D Metres)",
                "default_position_group": "MID",
                "default_age": 22,
                "default_height_cm": 181,
                "default_weight_kg": 75,
                "default_league_power_rating": 90.5,
            })
    if v_br1 is not None:
        presets.append({
            "label": "Brazil vs France Tactical Cam — Part 01 (5m Clip)",
            "video_path": str(v_br1),
            "calibration_path": None,
            "default_player_name": "Brazil / France Tactical Target",
            "default_position_group": "MID",
            "default_age": 22,
            "default_height_cm": 179,
            "default_weight_kg": 73,
            "default_league_power_rating": 95.0,
        })
    return {"presets": presets}


@app.post("/api/video/ab-benchmark")
def video_ab_benchmark_path(req: VideoAbBenchmarkRequest) -> dict[str, Any]:
    from pathlib import Path
    from .services import cv_service
    from .services.detector_ab import run_ab_detection_benchmark

    _ensure_initialized()
    vpath = Path(req.video_path).expanduser().resolve()
    plan = state.hardware.current_plan()
    try:
        return run_ab_detection_benchmark(
            video_path=vpath,
            jobs_dir=settings.jobs_dir,
            resolution=plan.resolution,
            batch_size=plan.batch_size,
            max_width=plan.work_max_width,
            n_samples=req.n_samples,
            gpu_lock=cv_service._GPU_LOCK,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"A/B Benchmark failed: {str(exc)[:260]}") from exc


@app.post("/api/video/ab-benchmark-upload")
def video_ab_benchmark_upload(
    file: UploadFile = File(...),
    n_samples: int = Form(10, ge=3, le=24),
) -> dict[str, Any]:
    import shutil
    from pathlib import Path
    from .services import cv_service
    from .services.detector_ab import run_ab_detection_benchmark

    _ensure_initialized()
    ext = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
    if ext not in cv_service.ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension '{ext}'.")
    tmp_dir = settings.jobs_dir / f"_abtmp_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_vid = tmp_dir / f"source{ext}"
    try:
        with tmp_vid.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        plan = state.hardware.current_plan()
        return run_ab_detection_benchmark(
            video_path=tmp_vid,
            jobs_dir=settings.jobs_dir,
            resolution=plan.resolution,
            batch_size=plan.batch_size,
            max_width=plan.work_max_width,
            n_samples=n_samples,
            gpu_lock=cv_service._GPU_LOCK,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"A/B Benchmark failed: {str(exc)[:260]}") from exc
    finally:
        file.file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/video/analyze-path", response_model=VideoJobStatus)
def analyze_local_video_path(req: VideoAnalyzePathRequest) -> VideoJobStatus:
    _ensure_initialized()
    try:
        return state.jobs.create_from_path(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/video/analyze-upload", response_model=VideoJobStatus)
def analyze_uploaded_video(
    file: UploadFile = File(...),
    player_name: str = Form(...),
    position_group: PositionML = Form(...),
    player_age: float = Form(..., ge=14.0, le=45.0),
    height_cm: float = Form(178.0, ge=140.0, le=225.0),
    weight_kg: float = Form(72.0, ge=45.0, le=130.0),
    league_power_rating: float = Form(75.0, ge=40.0, le=100.0),
    use_vlm: bool = Form(False),
) -> VideoJobStatus:
    _ensure_initialized()
    try:
        return state.jobs.create_from_upload(
            filename=file.filename or "upload.mp4",
            stream=file.file,
            player_name=player_name,
            position_group=position_group,
            player_age=player_age,
            height_cm=height_cm,
            weight_kg=weight_kg,
            league_power_rating=league_power_rating,
            use_vlm=use_vlm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        file.file.close()


@app.get("/api/jobs", response_model=list[VideoJobStatus])
def list_video_jobs() -> list[VideoJobStatus]:
    _ensure_initialized()
    return state.jobs.list_jobs()


@app.get("/api/jobs/{job_id}", response_model=VideoJobStatus)
def get_video_job(job_id: str) -> VideoJobStatus:
    _ensure_initialized()
    try:
        return state.jobs.get_status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/select-track", response_model=VideoJobStatus)
def select_target_track(job_id: str, req: TrackSelectRequest) -> VideoJobStatus:
    _ensure_initialized()
    try:
        return state.jobs.select_track_and_run(job_id, req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/report", response_model=VideoReportResponse)
def get_video_report(job_id: str) -> VideoReportResponse:
    _ensure_initialized()
    try:
        rep = state.jobs.get_report(job_id)
        if rep.scouting_report.extras is None:
            rep.scouting_report.extras = build_scouting_extras(
                summary=rep.scouting_report.player,
                row=None,
                current_stats=rep.scouting_report.current_season_stats,
                pcts=rep.scouting_report.cohort_percentiles,
                models=rep.scouting_report.models,
                repo=state.repo,
                photos=state.photos,
            )
        return rep
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/assets/{asset_name}")
def get_video_job_asset(job_id: str, asset_name: str) -> FileResponse:
    _ensure_initialized()
    try:
        asset_path = state.jobs.resolve_asset(job_id, asset_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    media_type = "video/mp4" if asset_path.suffix.lower() == ".mp4" else "image/jpeg"
    return FileResponse(path=asset_path, media_type=media_type, filename=asset_path.name)
