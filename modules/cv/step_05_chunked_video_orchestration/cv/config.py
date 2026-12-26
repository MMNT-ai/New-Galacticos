"""Shared CV constants, GPU serialization lock, hardware presets & dependency checks."""

from __future__ import annotations

import gc
import json
import logging
import math
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pandas as pd

from backend.app.core.config import settings
from backend.app.schemas.api import (
    FeatureFieldProvenance, FullPlayerReport, PhysicalTelemetrySummary, PlayerSummary,
    PositionML, TrackCandidate, VideoEventEvidence, VideoJobStatus, VideoReportResponse,
)
from modules.cv.services.detector_ab import DetectorKind, create_detector
from modules.cv.services.hardware_profile import CVExecutionPlan, HardwareManager, HardwareProfileMode
from backend.app.services.ml_service import MLScoutingService
from modules.cv.services.pitch_calib import AutoPitchCalibrator, compute_chunk_metric_kinematics
from modules.cv.services.reid import (
    SigLIPAnchorEmbedder, TargetAnchorGallery, _sample_torso_lab, _select_best_reid_candidate,
    _tracklet_summary, _zone_hsv_hist, estimate_pitch_cmc, extract_reid_descriptor,
    get_shared_siglip, merge_reid_ema, reid_similarity, seed_gallery_from_preview,
    stitch_and_verify_chunk_tracks, warp_bytetrack_state,
)

if str(settings.pitch_replay_dir / "src") not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir / "src"))
if str(settings.pitch_replay_dir) not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir))
if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))

from pitch_replay.extract.calibration import KeyframeFlowMapper, grass_mask, load_calibration  # noqa: E402
from pitch_replay.extract.detect import DET_COLUMNS, RFDetrDetector  # noqa: E402
from pitch_replay.extract.homography import project  # noqa: E402
from pitch_replay.extract.pipeline import ExtractConfig, run_extract  # noqa: E402
from pitch_replay.extract.shots import find_segments  # noqa: E402
from pitch_replay.extract.teams import assign_roles, track_colours  # noqa: E402
from pitch_replay.extract.track import track_people  # noqa: E402
from pitch_replay.extract.video import VideoReader  # noqa: E402
from pitch_replay.stats import attack_directions, possession, smoothed_speed, sprints, track_kinematics  # noqa: E402
from pitch_replay.tracking import Segment  # noqa: E402
from scouting_features.contracts import ML_INPUT_COLUMNS_41, BallProximityWindow, PlayerMetadataInput, RawMatchEvents  # noqa: E402
from scouting_features.feature_builder import build_player_feature_vector  # noqa: E402
from scouting_features.tracking_events import extract_events_from_clip  # noqa: E402
from scouting_features.vlm_enricher import enrich_events_with_vlm  # noqa: E402
from src.preprocessing import INPUT_COLS_41  # noqa: E402

try:
    import supervision as sv  # type: ignore[import-untyped]
    _CV_IMPORT_ERROR: Optional[str] = None
except ImportError as _exc:
    sv = None  # type: ignore[assignment]
    _CV_IMPORT_ERROR = str(_exc)

logger = logging.getLogger(__name__)

# Single-GPU serialization lock & adaptive Hardware Profile controller
_GPU_LOCK = threading.Lock()
_HW_MANAGER = HardwareManager(settings.jobs_dir)
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
CHUNK_DURATION_SEC = 30.0
LONG_VIDEO_THRESHOLD_SEC = 45.0


def set_active_hardware_mode(mode: HardwareProfileMode) -> None:
    _HW_MANAGER.set_mode(mode)


def set_active_detector_backend(detector: DetectorKind) -> None:
    _HW_MANAGER.set_detector(detector)


def get_active_detector_backend() -> DetectorKind:
    return _HW_MANAGER.get_detector()


def _get_cv_plan() -> CVExecutionPlan:
    return _HW_MANAGER.current_plan()


def _ensure_cv_available() -> None:
    if sv is None:
        raise RuntimeError(
            f"Video CV dependencies are not installed in this Python environment ({_CV_IMPORT_ERROR}). "
            "Install `requirements.txt` (supervision, rfdetr, torch) to run video analysis."
        )


def _optimal_vram_batch_size(default: int = 4) -> int:
    """Return active hardware-profile GPU batch size safely."""
    try:
        return _get_cv_plan().batch_size
    except Exception:
        return default


def _adaptive_cv_params(fps: float, duration_sec: float, plan: Optional[CVExecutionPlan] = None) -> tuple[int, float, int]:
    """Choose high-retention stride, effective FPS, and RF-DETR resolution using active hardware profile."""
    p = plan or _get_cv_plan()
    if duration_sec <= LONG_VIDEO_THRESHOLD_SEC:
        return 1, float(fps), p.resolution
    target_fps = p.target_fps_medium if duration_sec <= 600.0 else p.target_fps_long
    stride = max(1, int(round(fps / target_fps)))
    return stride, float(fps) / float(stride), p.resolution
