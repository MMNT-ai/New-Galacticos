"""Modular Broadcast Computer Vision package."""

from .config import (
    ALLOWED_VIDEO_EXTS, CHUNK_DURATION_SEC, DET_COLUMNS, LONG_VIDEO_THRESHOLD_SEC, JobCancelledError, RFDetrDetector,
    _CV_IMPORT_ERROR, _GPU_LOCK, _HW_MANAGER, _adaptive_cv_params, _ensure_cv_available,
    _get_cv_plan, _optimal_vram_batch_size, get_active_detector_backend,
    set_active_detector_backend, set_active_hardware_mode, sv,
)
from .events import (
    _clean_chunk_ball_positions, _extract_uncalibrated_chunk_events, aggregate_chunk_events, extract_global_player_events,
)
from .open_tracking import run_open_tracking_import_job
from .pipeline import generate_preview_for_job, run_full_video_analysis
from .tactical_2d import render_tactical_replay
from .tracking import (
    _collect_track_reid_and_kinematics, _extract_reid_descriptor, _match_preview_track_id,
    _merge_reid_ema, _reacquire_target_track, _reid_similarity, _track_sampled_chunk,
)
from .video_io import (
    _FastH264Writer, _detect_sampled_wide_segments, _draw_track_overlay,
    _read_sampled_frames, _role_bgr, _transcode_h264, validate_video_file,
)

__all__ = ['ALLOWED_VIDEO_EXTS', 'CHUNK_DURATION_SEC', 'DET_COLUMNS', 'LONG_VIDEO_THRESHOLD_SEC', 'JobCancelledError', 'RFDetrDetector', '_CV_IMPORT_ERROR', '_FastH264Writer', '_GPU_LOCK', '_HW_MANAGER', '_adaptive_cv_params', '_clean_chunk_ball_positions', '_collect_track_reid_and_kinematics', '_detect_sampled_wide_segments', '_draw_track_overlay', '_ensure_cv_available', '_extract_reid_descriptor', '_extract_uncalibrated_chunk_events', '_get_cv_plan', '_match_preview_track_id', '_merge_reid_ema', '_optimal_vram_batch_size', '_read_sampled_frames', '_reacquire_target_track', '_reid_similarity', '_role_bgr', '_track_sampled_chunk', '_transcode_h264', 'aggregate_chunk_events', 'extract_global_player_events', 'generate_preview_for_job', 'get_active_detector_backend', 'render_tactical_replay', 'run_full_video_analysis', 'run_open_tracking_import_job', 'set_active_detector_backend', 'set_active_hardware_mode', 'sv', 'validate_video_file']
