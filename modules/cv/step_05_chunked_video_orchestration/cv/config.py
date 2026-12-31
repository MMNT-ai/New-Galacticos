"""Shared CV constants, GPU serialization lock, hardware presets & dependency checks."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Optional

from backend.app.core.config import settings
from modules.cv.services.detector_ab import DetectorKind
from modules.cv.services.hardware_profile import CVExecutionPlan, HardwareManager, HardwareProfileMode

if str(settings.pitch_replay_dir / "src") not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir / "src"))
if str(settings.pitch_replay_dir) not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir))
if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))

from pitch_replay.extract.detect import DET_COLUMNS, RFDetrDetector  # noqa: E402

try:
    import supervision as sv  # type: ignore[import-untyped]
    _CV_IMPORT_ERROR: Optional[str] = None
except ImportError as _exc:
    sv = None  # type: ignore[assignment]
    _CV_IMPORT_ERROR = str(_exc)

logger = logging.getLogger(__name__)


class JobCancelledError(RuntimeError):
    """Raised cooperatively when a running CV job is cancelled via API."""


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
