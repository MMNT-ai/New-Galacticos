"""Broadcast Computer Vision video analysis, YOLO vs RF-DETR A/B benchmark & async job routes."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..core.config import settings
from ..core.state import ensure_initialized, state
from ..schemas.api import (
    OpenTrackingImportRequest,
    PositionML,
    TrackSelectRequest,
    VideoAbBenchmarkRequest,
    VideoAnalyzePathRequest,
    VideoJobStatus,
    VideoReportResponse,
)
from ..services.scouting_extras import build_scouting_extras

router = APIRouter(tags=["Broadcast Computer Vision & Jobs"])


@router.get("/api/video/sample-presets")
def video_sample_presets() -> dict[str, object]:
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


@router.post("/api/video/ab-benchmark")
def video_ab_benchmark_path(req: VideoAbBenchmarkRequest) -> dict[str, Any]:
    from ..services import cv_service
    from ..services.detector_ab import run_ab_detection_benchmark

    ensure_initialized()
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


@router.post("/api/video/ab-benchmark-upload")
def video_ab_benchmark_upload(
    file: UploadFile = File(...),
    n_samples: int = Form(10, ge=3, le=24),
) -> dict[str, Any]:
    from ..services import cv_service
    from ..services.detector_ab import run_ab_detection_benchmark

    ensure_initialized()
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


@router.post("/api/video/import-open-tracking", response_model=VideoJobStatus)
def import_open_tracking_dataset(req: OpenTrackingImportRequest) -> VideoJobStatus:
    """Zero-GPU open tracking data import (Offline Tactical Demo · Metrica · SkillCorner)."""
    from ..services.cv_service import run_open_tracking_import_job

    ensure_initialized()
    if not state.ml.loaded:
        raise HTTPException(status_code=503, detail="ML scouting models are not loaded.")
    try:
        job_status, _ = run_open_tracking_import_job(
            source=req.source,
            match_id=req.match_id,
            start_s=req.start_s,
            end_s=req.end_s,
            player_name=req.player_name,
            position_group=req.position_group,
            player_age=req.player_age,
            height_cm=req.height_cm,
            weight_kg=req.weight_kg,
            league_power_rating=req.league_power_rating,
            target_track_id=req.target_track_id,
            jobs_dir=settings.jobs_dir,
            ml_service=state.ml,
        )
        with state.jobs._lock:
            state.jobs._status_cache[job_status.job_id] = job_status.model_copy(deep=True)
        return job_status
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Open tracking import failed: {str(exc)[:260]}") from exc


@router.post("/api/video/analyze-path", response_model=VideoJobStatus)
def analyze_local_video_path(req: VideoAnalyzePathRequest) -> VideoJobStatus:
    ensure_initialized()
    try:
        return state.jobs.create_from_path(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/video/analyze-upload", response_model=VideoJobStatus)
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
    ensure_initialized()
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


@router.get("/api/jobs", response_model=list[VideoJobStatus])
def list_video_jobs() -> list[VideoJobStatus]:
    ensure_initialized()
    return state.jobs.list_jobs()


@router.get("/api/jobs/{job_id}", response_model=VideoJobStatus)
def get_video_job(job_id: str) -> VideoJobStatus:
    ensure_initialized()
    try:
        return state.jobs.get_status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/jobs/{job_id}/select-track", response_model=VideoJobStatus)
def select_target_track(job_id: str, req: TrackSelectRequest) -> VideoJobStatus:
    ensure_initialized()
    try:
        return state.jobs.select_track_and_run(job_id, req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/jobs/{job_id}/cancel", response_model=VideoJobStatus)
def cancel_video_job(job_id: str) -> VideoJobStatus:
    ensure_initialized()
    try:
        return state.jobs.cancel_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/jobs/{job_id}/report", response_model=VideoReportResponse)
def get_video_report(job_id: str) -> VideoReportResponse:
    ensure_initialized()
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


@router.get("/api/jobs/{job_id}/assets/{asset_name}")
def get_video_job_asset(job_id: str, asset_name: str) -> FileResponse:
    ensure_initialized()
    try:
        asset_path = state.jobs.resolve_asset(job_id, asset_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    media_type = "video/mp4" if asset_path.suffix.lower() == ".mp4" else "image/jpeg"
    return FileResponse(path=asset_path, media_type=media_type, filename=asset_path.name)
