"""System health, AI provider configuration (LiteLLM), and hardware profile routes."""

from __future__ import annotations

import torch
from fastapi import APIRouter

from ..core.config import settings
from ..core.state import ensure_initialized, state
from ..schemas.api import (
    AiConfigStatusResponse,
    AiConfigUpdateRequest,
    AiModelsListRequest,
    AiModelsListResponse,
    ApiKeyStatusResponse,
    ApiKeyUpdateRequest,
    HardwareProfileStatusResponse,
    HardwareProfileUpdateRequest,
)

router = APIRouter(tags=["System & Configuration"])


@router.get("/api/health")
def health_check() -> dict[str, object]:
    ensure_initialized()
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


@router.get("/api/settings/api-key", response_model=ApiKeyStatusResponse)
def get_api_key_status() -> ApiKeyStatusResponse:
    return ApiKeyStatusResponse(**settings.masked_gemini_key())  # type: ignore[arg-type]


@router.put("/api/settings/api-key", response_model=ApiKeyStatusResponse)
def update_api_key(req: ApiKeyUpdateRequest) -> ApiKeyStatusResponse:
    settings.set_gemini_api_key(req.gemini_api_key)
    return ApiKeyStatusResponse(**settings.masked_gemini_key())  # type: ignore[arg-type]


@router.get("/api/settings/ai-config", response_model=AiConfigStatusResponse)
def get_ai_config() -> AiConfigStatusResponse:
    return AiConfigStatusResponse(**settings.ai_status())  # type: ignore[arg-type]


@router.put("/api/settings/ai-config", response_model=AiConfigStatusResponse)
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


@router.post("/api/settings/ai-config/test", response_model=AiConfigStatusResponse)
def test_ai_config() -> AiConfigStatusResponse:
    settings.verify_ai_connection()
    return AiConfigStatusResponse(**settings.ai_status())  # type: ignore[arg-type]


@router.post("/api/settings/ai-config/models", response_model=AiModelsListResponse)
def list_ai_models(req: AiModelsListRequest) -> AiModelsListResponse:
    res = settings.list_live_models(
        provider=req.provider,
        api_key=req.api_key,
        base_url=req.base_url,
    )
    return AiModelsListResponse(**res)  # type: ignore[arg-type]


@router.get("/api/settings/hardware", response_model=HardwareProfileStatusResponse)
def get_hardware_profile() -> HardwareProfileStatusResponse:
    ensure_initialized()
    return HardwareProfileStatusResponse(**state.hardware.status())


@router.put("/api/settings/hardware", response_model=HardwareProfileStatusResponse)
def update_hardware_profile(req: HardwareProfileUpdateRequest) -> HardwareProfileStatusResponse:
    ensure_initialized()
    from ..services.cv_service import set_active_detector_backend, set_active_hardware_mode

    if req.profile_mode is not None:
        set_active_hardware_mode(req.profile_mode)
        state.hardware.set_mode(req.profile_mode)
    if req.detector_backend is not None:
        set_active_detector_backend(req.detector_backend)
        state.hardware.set_detector(req.detector_backend)
    return HardwareProfileStatusResponse(**state.hardware.status())
