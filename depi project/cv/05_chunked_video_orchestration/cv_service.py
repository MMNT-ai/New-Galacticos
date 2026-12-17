"""GPU-serialized Football CV service supporting calibrated and uncalibrated long videos."""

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

from ..core.config import settings
from ..schemas.api import (
    FeatureFieldProvenance,
    FullPlayerReport,
    PhysicalTelemetrySummary,
    PlayerSummary,
    PositionML,
    TrackCandidate,
    VideoEventEvidence,
    VideoJobStatus,
    VideoReportResponse,
)
from .detector_ab import DetectorKind, create_detector
from .hardware_profile import CVExecutionPlan, HardwareManager, HardwareProfileMode
from .ml_service import MLScoutingService
from .target_reid import (
    SigLIPAnchorEmbedder,
    TargetAnchorGallery,
    _sample_torso_lab,
    _select_best_reid_candidate,
    _tracklet_summary,
    _zone_hsv_hist,
    estimate_pitch_cmc,
    extract_reid_descriptor,
    get_shared_siglip,
    merge_reid_ema,
    reid_similarity,
    seed_gallery_from_preview,
    stitch_and_verify_chunk_tracks,
    warp_bytetrack_state,
)

if str(settings.pitch_replay_dir / "src") not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir / "src"))
if str(settings.pitch_replay_dir) not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir))
if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))

from .pitch_calib import AutoPitchCalibrator, compute_chunk_metric_kinematics

try:
    import supervision as sv  # type: ignore[import-untyped]
    _CV_IMPORT_ERROR: Optional[str] = None
except ImportError as _exc:
    sv = None  # type: ignore[assignment]
    _CV_IMPORT_ERROR = str(_exc)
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
from scouting_features.contracts import (  # noqa: E402
    ML_INPUT_COLUMNS_41,
    BallProximityWindow,
    PlayerMetadataInput,
    RawMatchEvents,
)
from scouting_features.feature_builder import build_player_feature_vector  # noqa: E402
from scouting_features.tracking_events import extract_events_from_clip  # noqa: E402
from scouting_features.vlm_enricher import enrich_events_with_vlm  # noqa: E402
from src.preprocessing import INPUT_COLS_41  # noqa: E402

logger = logging.getLogger(__name__)

# Single-GPU serialization lock & adaptive Hardware Profile controller
_GPU_LOCK = threading.Lock()
_HW_MANAGER = HardwareManager(settings.jobs_dir)
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
CHUNK_DURATION_SEC = 60.0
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


def _read_sampled_frames(
    video_path: Path,
    start_s: float,
    end_s: Optional[float],
    stride: int,
    max_width: Optional[int] = None,
) -> list[tuple[int, np.ndarray]]:
    """Decode only `idx % stride == 0` frames cleanly, optionally capping working width to save 55–85% RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unreadable video: {video_path}")
    frames_out: list[tuple[int, np.ndarray]] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        first = max(0, int(round(start_s * fps)))
        stop = min(total, int(round(end_s * fps))) if end_s is not None else total
        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for src_idx in range(first, stop):
            local_idx = src_idx - first
            if local_idx % stride == 0:
                ok, im = cap.read()
                if not ok:
                    break
                if max_width and im.shape[1] > max_width:
                    scale = max_width / float(im.shape[1])
                    nh = max(2, int(round(im.shape[0] * scale)))
                    nh = nh if nh % 2 == 0 else nh - 1
                    im = cv2.resize(im, (max_width, nh), interpolation=cv2.INTER_AREA)
                frames_out.append((local_idx, im))
            else:
                if not cap.grab():
                    break
    finally:
        cap.release()
    return frames_out


def _detect_sampled_wide_segments(sampled: list[tuple[int, np.ndarray]], eff_fps: float, min_grass: float = 0.25) -> tuple[list[Segment], list[tuple[int, np.ndarray]]]:
    """Single-pass histogram cut + wide-pitch filter over sampled frames."""
    if not sampled:
        return [], []
    cuts: list[int] = [0]
    grass_scores: list[float] = []
    prev_hist = None
    usable_frames: list[tuple[int, np.ndarray]] = []
    for k, (_, im) in enumerate(sampled):
        small = cv2.resize(im, (240, 135))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.GaussianBlur(cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256]), (3, 3), 0.9)
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        if prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.52:
            cuts.append(k)
        prev_hist = hist
        g_frac = float(np.mean(grass_mask(small) > 0))
        grass_scores.append(g_frac)
    cuts.append(len(sampled))

    segments: list[Segment] = []
    wide_idx_set: set[int] = set()
    for a, b in zip(cuts, cuts[1:]):
        if a >= b:
            continue
        seg_dur = (b - a) / max(0.5, eff_fps)
        is_wide = bool(np.median(grass_scores[a:b]) >= min_grass and seg_dur >= 0.8)
        f_start = sampled[a][0]
        f_end = sampled[b - 1][0]
        segments.append(Segment(f_start, f_end, is_wide))
        if is_wide:
            wide_idx_set.update(range(a, b))
    usable_frames = [sampled[k] for k in sorted(wide_idx_set)]
    return segments, usable_frames


def aggregate_chunk_events(chunks: list[RawMatchEvents]) -> RawMatchEvents:
    """Aggregate per-1-minute RawMatchEvents cleanly so downstream builder normalizes total counts per 90 mins."""
    if not chunks:
        raise ValueError("Cannot aggregate empty chunk event list.")
    total_mins = sum(float(c.minutes_played) for c in chunks)
    if total_mins <= 0.0:
        raise ValueError("Total active minutes across analyzed chunks must be > 0.")

    def _sum(attr: str) -> int:
        return sum(int(getattr(c, attr, 0) or 0) for c in chunks)

    # Weighted average for speed/sprint telemetry when calibrated
    top_spd = max((float(c.top_speed_kmh or 0.0) for c in chunks), default=0.0)
    dist_90 = sum(float(c.distance_per90_km or 0.0) * float(c.minutes_played) for c in chunks) / total_mins
    sprint_90 = sum(float(c.sprint_count_per90 or 0.0) * float(c.minutes_played) for c in chunks) / total_mins

    return RawMatchEvents(
        minutes_played=round(total_mins, 6),
        passes_total=_sum("passes_total"),
        passes_key=_sum("passes_key"),
        shots_total=_sum("shots_total"),
        shots_on=_sum("shots_on"),
        goals_total=_sum("goals_total"),
        penalty_scored=_sum("penalty_scored"),
        goals_assists=_sum("goals_assists"),
        dribbles_attempts=_sum("dribbles_attempts"),
        dribbles_success=_sum("dribbles_success"),
        tackles_total=_sum("tackles_total"),
        tackles_interceptions=_sum("tackles_interceptions"),
        tackles_blocks=_sum("tackles_blocks"),
        duels_total=_sum("duels_total"),
        duels_won=_sum("duels_won"),
        fouls_drawn=_sum("fouls_drawn"),
        fouls_committed=_sum("fouls_committed"),
        cards_yellow=_sum("cards_yellow"),
        cards_red=_sum("cards_red"),
        team_goals=_sum("team_goals"),
        team_assists=_sum("team_assists"),
        team_shots=_sum("team_shots"),
        team_key_passes=_sum("team_key_passes"),
        team_passes=_sum("team_passes"),
        top_speed_kmh=round(top_spd, 2),
        distance_per90_km=round(dist_90, 2),
        sprint_count_per90=round(sprint_90, 2),
    )


def validate_video_file(path: Path) -> tuple[float, int, int, int]:
    """Validate file signature (magic bytes) and OpenCV video decodability."""
    if not path.is_file():
        raise ValueError(f"Video file does not exist: {path.name}")
    if path.suffix.lower() not in ALLOWED_VIDEO_EXTS:
        raise ValueError(f"Unsupported video extension '{path.suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTS)}")
    size_bytes = path.stat().st_size
    if size_bytes < 1024:
        raise ValueError("Uploaded video file is too small or empty.")
    if size_bytes > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"Video exceeds limit of {settings.max_upload_mb} MB.")

    header = path.read_bytes()[:64]
    is_mp4_mov = b"ftyp" in header[:24]
    is_ebml = header.startswith(b"\x1a\x45\xdf\xa3")
    is_avi = header.startswith(b"RIFF") and b"AVI " in header[:16]
    if not (is_mp4_mov or is_ebml or is_avi):
        raise ValueError("File signature does not match a valid MP4/MOV/MKV/WebM/AVI video container.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Video container could not be decoded by OpenCV.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = cap.read()
    finally:
        cap.release()

    if not ok or fps <= 0 or n_frames <= 0 or width <= 0 or height <= 0:
        raise ValueError("Video stream contains no readable frames.")
    return fps, n_frames, width, height


def _transcode_h264(raw_mp4: Path, out_mp4: Path, crf: int = 28) -> Path:
    """Transcode OpenCV mp4v to browser-playable H.264 MP4 when ffmpeg is available."""
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-i", str(raw_mp4),
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
            raw_mp4.unlink(missing_ok=True)
            return out_mp4
    except Exception as exc:
        logger.debug("H.264 transcode skipped (%s)", exc)
    if raw_mp4 != out_mp4:
        raw_mp4.replace(out_mp4)
    return out_mp4


def _draw_track_overlay(
    frame: np.ndarray,
    boxes_df: pd.DataFrame,
    ball_df: pd.DataFrame,
    *,
    highlight_track_id: Optional[int] = None,
    colour_map: Optional[dict[int, tuple[int, int, int]]] = None,
    target_only: bool = False,
) -> np.ndarray:
    canvas = frame.copy()
    for row in boxes_df.itertuples(index=False):
        tid = int(row.track_id)
        is_target = highlight_track_id is not None and tid == highlight_track_id
        if target_only and not is_target:
            continue
        x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
        col = (16, 185, 129) if is_target else (colour_map.get(tid, (210, 220, 230)) if colour_map else (210, 220, 230))
        thick = 3 if is_target else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick)
        label = f"TARGET #{tid}" if is_target else f"#{tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 if is_target else 0.45, 2 if is_target else 1)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 8, ty + 2), col, -1)
        cv2.putText(canvas, label, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55 if is_target else 0.45, (15, 23, 42), 2 if is_target else 1, cv2.LINE_AA)

    for brow in ball_df.itertuples(index=False):
        cx, cy = int((brow.x1 + brow.x2) / 2), int((brow.y1 + brow.y2) / 2)
        cv2.circle(canvas, (cx, cy), 8, (0, 235, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 3, (0, 235, 255), -1)
    return canvas


def _role_bgr(role: str) -> tuple[int, int, int]:
    if role == "home":
        return (240, 175, 55)
    if role == "away":
        return (90, 125, 245)
    return (190, 200, 210)


def _extract_reid_descriptor(im: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Optional[dict[str, Any]]:
    """Delegate to target_reid 5-Zone Visual Appearance Descriptor."""
    return extract_reid_descriptor(im, x1, y1, x2, y2)


def _merge_reid_ema(old: Optional[dict[str, Any]], new: Optional[dict[str, Any]], alpha: float = 0.20) -> Optional[dict[str, Any]]:
    return merge_reid_ema(old, new, alpha=alpha)


def _reid_similarity(ref: dict[str, Any], cand: dict[str, Any]) -> float:
    return reid_similarity(ref, cand)


def _collect_track_reid_and_kinematics(
    tracks_chunk: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    tid: int,
    fps: float,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Build target Re-ID descriptor & boundary exit kinematics for chunk handoff."""
    sub = tracks_chunk[tracks_chunk.track_id == tid].sort_values("frame")
    desc, _, last_state = _tracklet_summary(sub, frame_img_map, frame_offset, embedder=None)
    return desc, last_state


def _reacquire_target_track(
    *,
    tracks_chunk: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    target_reid: Optional[dict[str, Any]],
    last_target_state: Optional[dict[str, Any]],
    fps: float,
    gallery: Optional[TargetAnchorGallery] = None,
    embedder: Optional[SigLIPAnchorEmbedder] = None,
) -> tuple[Optional[int], float, str]:
    """Re-acquire lost target player via CMC Spatial Bridge + 5-Zone Re-ID + SigLIP."""
    gal = gallery or TargetAnchorGallery(primary_desc=target_reid, ema_desc=target_reid, last_state=last_target_state)
    return _select_best_reid_candidate(
        candidates_df=tracks_chunk,
        frame_img_map=frame_img_map,
        frame_offset=frame_offset,
        gallery=gal,
        last_state=last_target_state,
        fps=fps,
        embedder=embedder,
    )


def _track_sampled_chunk(
    *,
    sampled_wide: list[tuple[int, np.ndarray]],
    segments: list[Segment],
    dets_local: pd.DataFrame,
    eff_fps: float,
    frame_offset: int,
    tracker_state: dict[str, Any],
    max_colour_samples: int = 10,
) -> tuple[pd.DataFrame, dict[int, list[np.ndarray]]]:
    """Run ByteTrack continuously across sampled frames & collect torso LAB colours in RAM."""
    if dets_local.empty or not segments:
        return pd.DataFrame(columns=DET_COLUMNS + ["track_id"]), {}

    people = dets_local[dets_local.cls != "ball"]
    groups = {int(f): g for f, g in people.groupby("frame")}
    empty = people.iloc[:0]
    classes = {"person": 0, "referee": 1, "goalkeeper": 2}
    frame_img_map = {f: im for f, im in sampled_wide}

    rows: list[tuple[Any, ...]] = []
    lab_samples: dict[int, list[np.ndarray]] = {}
    sample_counts: dict[int, int] = tracker_state.setdefault("sample_counts", {})

    def _new_tracker() -> sv.ByteTrack:
        return sv.ByteTrack(
            frame_rate=max(1, int(round(eff_fps))),
            track_activation_threshold=0.20,
            lost_track_buffer=max(12, int(round(eff_fps * 3.5))),
            minimum_matching_threshold=0.92,
        )

    for seg_i, segment in enumerate(segments):
        if not segment.usable:
            continue
        # Preserve continuous tracker across chunk boundary on segment 0 if previous chunk ended usable; reset on true cuts
        if tracker_state.get("tracker") is None or seg_i > 0 or not tracker_state.get("prev_chunk_usable", False):
            tracker_state["tracker"] = _new_tracker()
            tracker_state["identities"] = {}
            tracker_state["prev_cmc_im"] = None
            tracker_state["prev_cmc_boxes"] = None

        tracker: sv.ByteTrack = tracker_state["tracker"]
        identities: dict[int, int] = tracker_state["identities"]
        seg_frames = [f for f, _ in sampled_wide if segment.start_frame <= f <= segment.end_frame]
        for lf in seg_frames:
            group = groups.get(lf, empty)
            im_ref = frame_img_map.get(lf)
            if im_ref is not None and tracker_state.get("prev_cmc_im") is not None:
                M_cmc = estimate_pitch_cmc(
                    tracker_state.get("prev_cmc_im"),
                    im_ref,
                    tracker_state.get("prev_cmc_boxes"),
                )
                warp_bytetrack_state(tracker, M_cmc)
            xyxy_arr = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float).reshape(-1, 4)
            detected = sv.Detections(
                xyxy=xyxy_arr,
                confidence=group.confidence.to_numpy(dtype=float),
                class_id=group.cls.map(classes).to_numpy(dtype=int),
            )
            tracked = tracker.update_with_detections(detected)
            if im_ref is not None:
                tracker_state["prev_cmc_im"] = im_ref
                tracker_state["prev_cmc_boxes"] = xyxy_arr
            gf = frame_offset + lf
            for i in range(len(tracked)):
                old = int(tracked.tracker_id[i])
                if old not in identities:
                    identities[old] = tracker_state["next_id"]
                    tracker_state["next_id"] += 1
                tid = identities[old]
                x1, y1, x2, y2 = [float(v) for v in tracked.xyxy[i]]
                cls_name = ("person", "referee", "goalkeeper")[int(tracked.class_id[i])]
                rows.append((gf, x1, y1, x2, y2, float(tracked.confidence[i]), cls_name, tid))
                if im_ref is not None and cls_name != "referee" and sample_counts.get(tid, 0) < max_colour_samples:
                    if (gf // max(1, int(round(eff_fps * 0.5)))) != sample_counts.get(-tid, -1):
                        med_lab = _sample_torso_lab(im_ref, x1, y1, x2, y2)
                        if med_lab is not None:
                            lab_samples.setdefault(tid, []).append(med_lab)
                            sample_counts[tid] = sample_counts.get(tid, 0) + 1
                            sample_counts[-tid] = gf // max(1, int(round(eff_fps * 0.5)))

    tracker_state["prev_chunk_usable"] = bool(segments and segments[-1].usable)
    res = pd.DataFrame(rows, columns=DET_COLUMNS + ["track_id"])
    if not res.empty:
        res["track_id"] = res["track_id"].astype("int64")
    return res, lab_samples


def generate_preview_for_job(
    video_path: Path,
    job_dir: Path,
    job_id: str,
    progress_cb: Optional[Callable[[str, int, float | None, str], None]] = None,
) -> tuple[list[TrackCandidate], list[str], Optional[str], dict[str, Any]]:
    """Run fast GPU preview pass (first <= 6s) and return Track IDs + visual crops matching chunk tracking config."""
    _ensure_cv_available()
    fps, n_frames, width, height = validate_video_file(video_path)
    duration_sec = n_frames / fps
    preview_end_s = min(duration_sec, 6.0)
    plan = _get_cv_plan()
    try:
        cv2.setNumThreads(plan.cpu_threads)
    except Exception:
        pass
    stride, eff_fps, res = _adaptive_cv_params(fps, duration_sec, plan=plan)

    det_kind = get_active_detector_backend()
    if progress_cb:
        progress_cb(
            "preview_and_tracking",
            2,
            15.0,
            f"Scanning first {preview_end_s:.1f}s ({det_kind.upper()} · {plan.resolved_tier.upper()} · res={res}, batch={plan.batch_size})...",
        )

    sampled = _read_sampled_frames(video_path, 0.0, preview_end_s, stride, max_width=plan.work_max_width)
    segments, usable_frames = _detect_sampled_wide_segments(sampled, eff_fps)
    if not usable_frames:
        # Fallback if grass mask threshold skipped frames cleanly
        usable_frames = sampled
        segments = [Segment(sampled[0][0], sampled[-1][0], True)] if sampled else []

    with _GPU_LOCK:
        det = create_detector(det_kind, resolution=res, batch=plan.batch_size, rfdetr_cls=RFDetrDetector)
        try:
            dets = det.detect(usable_frames)
        finally:
            det.release()

    if progress_cb:
        progress_cb("preview_and_tracking", 2, 65.0, "Running ByteTrack & torso kit clustering on preview...")

    t_state: dict[str, Any] = {"next_id": 1}
    tracks, lab_samples = _track_sampled_chunk(
        sampled_wide=usable_frames,
        segments=segments,
        dets_local=dets,
        eff_fps=eff_fps,
        frame_offset=0,
        tracker_state=t_state,
    )

    dets.to_parquet(job_dir / "preview_dets.parquet", index=False)
    tracks.to_parquet(job_dir / "preview_tracks.parquet", index=False)

    # Save 3 annotated preview keyframes + track crops + short preview MP4 from in-memory sampled frames
    avail_frames = [f for f, _ in sampled]
    sample_frames = (
        {avail_frames[0], avail_frames[len(avail_frames) // 2], avail_frames[-1]}
        if avail_frames
        else set()
    )
    preview_frame_urls: list[str] = []

    raw_prev_mp4 = job_dir / "preview_raw.mp4"
    prev_mp4 = job_dir / "preview.mp4"
    scale_w = min(width, 960)
    scale_h = int(round(height * (scale_w / width)))
    scale_h = scale_h if scale_h % 2 == 0 else scale_h - 1
    out_fps = max(5.0, min(eff_fps, 25.0))
    writer = cv2.VideoWriter(str(raw_prev_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (scale_w, scale_h))

    ball_dets = dets[dets.cls == "ball"] if not dets.empty else dets
    tracks_by_f = {int(f): g for f, g in tracks.groupby("frame")} if not tracks.empty else {}
    balls_by_f = {int(f): g for f, g in ball_dets.groupby("frame")} if not ball_dets.empty else {}

    for f, frame in sampled:
        tgrp = tracks_by_f.get(f, tracks.iloc[0:0])
        bgrp = balls_by_f.get(f, ball_dets.iloc[0:0])
        vis = _draw_track_overlay(frame, tgrp, bgrp)
        resized = cv2.resize(vis, (scale_w, scale_h)) if (scale_w != width) else vis
        writer.write(resized)
        if f in sample_frames:
            fname = f"preview_f{f}.jpg"
            cv2.imwrite(str(job_dir / fname), resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
            preview_frame_urls.append(f"/api/jobs/{job_id}/assets/{fname}")
    writer.release()
    _transcode_h264(raw_prev_mp4, prev_mp4)

    # Build top visible TrackCandidates + portrait crops using in-memory sampled frames
    candidates: list[TrackCandidate] = []
    if not tracks.empty:
        summary_df = (
            tracks[tracks.cls != "referee"]
            .groupby("track_id")
            .agg(
                frames_visible=("frame", "count"),
                first_frame=("frame", "min"),
                last_frame=("frame", "max"),
                cls=("cls", "first"),
            )
            .sort_values("frames_visible", ascending=False)
        )
        min_vis = min(4, max(2, len(avail_frames) // 5))
        prominent = summary_df[summary_df["frames_visible"] >= min_vis].head(24)

        col_hex_map: dict[int, str] = {}
        for tid_i, s_list in lab_samples.items():
            if not s_list:
                continue
            med_lab = np.median(np.vstack(s_list), axis=0).astype(np.float32)
            rgb = cv2.cvtColor(np.array([[med_lab]], dtype=np.float32), cv2.COLOR_LAB2RGB)[0, 0]
            col_hex_map[int(tid_i)] = "#" + "".join(f"{int(np.clip(round(v * 255), 0, 255)):02X}" for v in rgb)

        frame_img_map = {f: im for f, im in sampled}
        # Cache needed clean preview frames so target anchor seeding skips opening VideoCapture a second time
        anchor_cache_dir = job_dir / "anchor_cache"
        anchor_cache_dir.mkdir(parents=True, exist_ok=True)
        anchor_frame_ids: set[int] = set()
        for tid in prominent.index:
            sub_p = tracks[tracks.track_id == int(tid)].sort_values("frame")
            if not sub_p.empty:
                step_p = max(1, len(sub_p) // 4)
                for fr in sub_p.iloc[::step_p].head(4)["frame"].tolist():
                    anchor_frame_ids.add(int(fr))
                anchor_frame_ids.add(int(sub_p.iloc[-1]["frame"]))
        for af in sorted(anchor_frame_ids):
            im_a = frame_img_map.get(af)
            if im_a is not None:
                cv2.imwrite(str(anchor_cache_dir / f"f_{af}.jpg"), im_a, [cv2.IMWRITE_JPEG_QUALITY, 92])

        crop_urls: dict[int, str] = {}
        for tid in prominent.index:
            tid_i = int(tid)
            sub = tracks[tracks.track_id == tid_i]
            mrow = sub.iloc[len(sub) // 2]
            im = frame_img_map.get(int(mrow.frame))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            pad = 8
            x1, y1 = max(0, int(mrow.x1) - pad), max(0, int(mrow.y1) - pad)
            x2, y2 = min(iw, int(mrow.x2) + pad), min(ih, int(mrow.y2) + pad)
            crop = im[y1:y2, x1:x2]
            if crop.size > 0:
                cname = f"track_{tid_i}.jpg"
                cv2.imwrite(str(job_dir / cname), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                crop_urls[tid_i] = f"/api/jobs/{job_id}/assets/{cname}"

        for tid, row in prominent.iterrows():
            tid_i = int(tid)
            mrow = tracks[tracks.track_id == tid_i].iloc[0]
            candidates.append(
                TrackCandidate(
                    track_id=tid_i,
                    role_hint=str(row["cls"]),
                    team_colour_hex=col_hex_map.get(tid_i),
                    frames_visible=int(row["frames_visible"]),
                    first_frame=int(row["first_frame"]),
                    last_frame=int(row["last_frame"]),
                    sample_bbox_xyxy=[
                        int(round(float(mrow.x1))),
                        int(round(float(mrow.y1))),
                        int(round(float(mrow.x2))),
                        int(round(float(mrow.y2))),
                    ],
                    crop_image_url=crop_urls.get(tid_i),
                )
            )

    gc.collect()
    meta = {"fps": fps, "n_frames": n_frames, "width": width, "height": height, "duration_sec": duration_sec}
    return candidates, preview_frame_urls, f"/api/jobs/{job_id}/assets/preview.mp4", meta


def _match_preview_track_id(
    preview_tracks: pd.DataFrame,
    chunk0_tracks: pd.DataFrame,
    selected_tid: int,
) -> int:
    """Resolve target track ID cleanly in Chunk 0 via IoU/center overlap against preview_tracks.parquet."""
    if selected_tid in set(chunk0_tracks.track_id.tolist()):
        return selected_tid
    p_sub = preview_tracks[preview_tracks.track_id == selected_tid]
    if p_sub.empty or chunk0_tracks.empty:
        return selected_tid
    p_by_f = {int(r.frame): r for r in p_sub.itertuples(index=False)}
    scores: dict[int, float] = {}
    for tid, grp in chunk0_tracks.groupby("track_id"):
        overlaps = []
        for r in grp.itertuples(index=False):
            pr = p_by_f.get(int(r.frame))
            if pr is None:
                continue
            ix1, iy1 = max(r.x1, pr.x1), max(r.y1, pr.y1)
            ix2, iy2 = min(r.x2, pr.x2), min(r.y2, pr.y2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            union = max(1e-5, (r.x2 - r.x1) * (r.y2 - r.y1) + (pr.x2 - pr.x1) * (pr.y2 - pr.y1) - inter)
            overlaps.append(inter / union)
        if overlaps:
            scores[int(tid)] = float(np.mean(overlaps))
    if scores:
        best_tid = max(scores.items(), key=lambda kv: kv[1])[0]
        if scores[best_tid] >= 0.25:
            return best_tid
    return selected_tid


def _clean_chunk_ball_positions(
    balls_df: pd.DataFrame,
    fps: float,
    eff_fps: float,
    med_h_px: float,
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
    """Select clean continuous ball path via static-spot rejection & DP/velocity gating."""
    if balls_df.empty:
        return {}, {}

    pts: list[tuple[int, float, float, float]] = []
    for r in balls_df.sort_values(["frame", "confidence"], ascending=[True, False]).itertuples(index=False):
        pts.append((int(r.frame), float((r.x1 + r.x2) * 0.5), float((r.y1 + r.y2) * 0.5), float(r.confidence)))

    arr = np.array(pts, dtype=np.float64)
    # Reject static false-positive marks (e.g. penalty spot / corner flag / crowd) stationary > 1.0s
    stationary = np.zeros(len(arr), dtype=bool)
    min_stat_cnt = max(4, int(round(0.7 * eff_fps)))
    for i, p in enumerate(arr):
        dt = np.abs(arr[:, 0] - p[0]) / max(1.0, fps)
        dpx = np.hypot(arr[:, 1] - p[1], arr[:, 2] - p[2])
        supp = arr[(dt <= 1.2) & (dpx <= max(5.0, 0.08 * med_h_px)), 0]
        if len(np.unique(supp)) >= min_stat_cnt and (np.ptp(supp) / max(1.0, fps)) >= 0.9:
            stationary[i] = True

    arr = arr[~stationary]
    if len(arr) == 0:
        return {}, {}

    # DP trajectory continuity per frame (prefer smooth plausible motion <= 14 * med_h_px/s)
    max_px_per_s = max(350.0, 14.0 * med_h_px)
    weight = arr[:, 3].copy()
    score = weight.copy()
    prev = np.full(len(arr), -1, dtype=int)
    for i in range(1, len(arr)):
        dt = (arr[i, 0] - arr[:i, 0]) / max(1.0, fps)
        dpx = np.hypot(arr[i, 1] - arr[:i, 1], arr[i, 2] - arr[:i, 2])
        valid = (dt > 0.0) & (dt <= 0.8) & (dpx <= max_px_per_s * dt)
        if valid.any():
            choices = np.flatnonzero(valid)
            totals = score[choices] + weight[i]
            best = int(np.argmax(totals))
            if totals[best] > score[i]:
                score[i] = totals[best]
                prev[i] = choices[best]

    # Pick highest-scoring chain & merge per frame cleanly
    chosen: dict[int, tuple[float, float]] = {}
    idx = int(np.argmax(score))
    while idx >= 0:
        f_i = int(arr[idx, 0])
        if f_i not in chosen:
            chosen[f_i] = (float(arr[idx, 1]), float(arr[idx, 2]))
        idx = int(prev[idx])

    # Keep single highest-confidence non-stationary fallback for disjoint segments > 0.8s away
    for row in arr:
        f_i = int(row[0])
        if f_i not in chosen:
            chosen[f_i] = (float(row[1]), float(row[2]))

    ball_px = dict(sorted(chosen.items()))
    ball_m: dict[int, tuple[float, float]] = {}
    if frame_homographies:
        for f_i, (bx, by) in ball_px.items():
            H = frame_homographies.get(f_i)
            if H is None:
                continue
            pm = project(H, np.array([[bx, by]], dtype=np.float64))[0]
            if np.isfinite(pm).all() and abs(pm[0]) <= 55.0 and abs(pm[1]) <= 36.5:
                ball_m[f_i] = (float(pm[0]), float(pm[1]))
    return ball_px, ball_m


class _FastH264Writer:
    """Single-pass direct FFmpeg H.264 stdin pipe writer with OpenCV mp4v fallback."""

    def __init__(self, out_mp4: Path, fallback_raw_mp4: Path, fps: float, width: int, height: int, crf: int = 28):
        self.out_mp4 = out_mp4
        self.fallback_raw_mp4 = fallback_raw_mp4
        self.direct_h264 = False
        self._proc: Any = None
        self._cv_writer: Any = None

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            try:
                cmd = [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf),
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out_mp4),
                ]
                self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.direct_h264 = True
            except Exception:
                self._proc = None
                self.direct_h264 = False

        if not self.direct_h264:
            self._cv_writer = cv2.VideoWriter(str(fallback_raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, frame: np.ndarray) -> None:
        if self.direct_h264 and self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(frame.tobytes())
                return
            except Exception:
                self.direct_h264 = False
        if self._cv_writer is not None:
            self._cv_writer.write(frame)

    def release(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=45)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _extract_uncalibrated_chunk_events(
    *,
    tracks_chunk: pd.DataFrame,
    dets_chunk: pd.DataFrame,
    lab_samples: dict[int, list[np.ndarray]],
    fps: float,
    eff_fps: float,
    chunk_start_s: float,
    chunk_duration_s: float,
    target_track_id: int,
    fallback_target_lab: Optional[np.ndarray] = None,
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
    pitch_df: Optional[pd.DataFrame] = None,
    kin_summary: Optional[dict[str, Any]] = None,
) -> tuple[Optional[RawMatchEvents], list[BallProximityWindow], int, Optional[np.ndarray], int]:
    """Compute scouting events for one chunk using calibrated pitch coordinates when available."""
    if tracks_chunk.empty:
        return None, [], target_track_id, fallback_target_lab, 0

    # Exclude goalkeepers & referees from 2-team outfield jersey KMeans so GK/ref kits never distort clusters
    cls_by_tid: dict[int, str] = {}
    if "cls" in tracks_chunk.columns:
        for tid_k, g_k in tracks_chunk.groupby("track_id"):
            cls_by_tid[int(tid_k)] = str(g_k["cls"].mode().iloc[0]) if not g_k.empty else "player"

    team_map: dict[int, str] = {}
    valid_labs: list[tuple[int, np.ndarray]] = [
        (tid, np.median(np.vstack(s), axis=0))
        for tid, s in lab_samples.items()
        if s
    ]
    outfield_labs = [
        (tid, vec)
        for tid, vec in valid_labs
        if cls_by_tid.get(tid, "player") not in ("goalkeeper", "referee")
    ]
    km_centers: Optional[np.ndarray] = None
    if len(outfield_labs) >= 6:
        from sklearn.cluster import KMeans

        X_lab = np.vstack([v for _, v in outfield_labs])
        km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X_lab)
        km_centers = km.cluster_centers_
        for (tid_v, _), lbl in zip(outfield_labs, km.labels_.tolist()):
            team_map[int(tid_v)] = "home" if lbl == 0 else "away"
        # Assign non-outfield tracks cleanly by nearest centroid only if needed
        for tid_v, vec in valid_labs:
            if int(tid_v) not in team_map:
                d0 = float(np.linalg.norm(vec - km_centers[0]))
                d1 = float(np.linalg.norm(vec - km_centers[1]))
                team_map[int(tid_v)] = "home" if d0 <= d1 else "away"

    eff_tid = target_track_id
    t_rows = tracks_chunk[tracks_chunk.track_id == eff_tid].sort_values("frame")

    # Lock target_team via nearest KMeans centroid to target's CIELAB signature (survives cross-chunk stitching!)
    target_lab = next((v for tid, v in valid_labs if tid == eff_tid), fallback_target_lab)
    if target_lab is not None and km_centers is not None:
        d0 = float(np.linalg.norm(target_lab - km_centers[0]))
        d1 = float(np.linalg.norm(target_lab - km_centers[1]))
        target_team = "home" if d0 <= d1 else "away"
        team_map[eff_tid] = target_team
    else:
        target_team = team_map.get(eff_tid, "home")
    if t_rows.empty:
        return None, [], eff_tid, target_lab, 0

    obs_cnt = len(t_rows)
    active_minutes = max(1e-3, float(obs_cnt) / max(0.5, eff_fps) / 60.0)

    med_h_px = float((tracks_chunk["y2"] - tracks_chunk["y1"]).median()) if not tracks_chunk.empty else 60.0
    prox_thresh_px = max(35.0, 2.3 * med_h_px)

    balls = dets_chunk[dets_chunk.cls == "ball"]
    ball_px, ball_m = _clean_chunk_ball_positions(balls, fps, eff_fps, med_h_px, frame_homographies=frame_homographies)

    pitch_by_f = {int(f): g for f, g in pitch_df.groupby("frame")} if (pitch_df is not None and not pitch_df.empty) else {}
    tracks_by_f = {int(f): g for f, g in tracks_chunk.groupby("frame")}
    raw_owners: list[tuple[int, int, str, float]] = []
    for f, (bx, by) in sorted(ball_px.items()):
        # Prefer calibrated ground-plane metre proximity (<= 2.5m) when frame has valid homography
        bm = ball_m.get(f)
        pgrp = pitch_by_f.get(f)
        if bm is not None and pgrp is not None and not pgrp.empty:
            px_m = pgrp["x"].to_numpy(dtype=float)
            py_m = pgrp["y"].to_numpy(dtype=float)
            dm = np.hypot(px_m - bm[0], py_m - bm[1])
            im_i = int(np.argmin(dm))
            if dm[im_i] <= 2.5:
                oid = int(pgrp["track_id"].iloc[im_i])
                raw_owners.append((f, oid, team_map.get(oid, "home"), float(dm[im_i])))
                continue

        grp = tracks_by_f.get(f)
        if grp is None or grp.empty:
            continue
        cx = ((grp["x1"] + grp["x2"]) / 2.0).to_numpy(dtype=float)
        cy = grp["y2"].to_numpy(dtype=float)
        d = np.hypot(cx - bx, cy - by)
        i_min = int(np.argmin(d))
        if d[i_min] <= prox_thresh_px:
            oid = int(grp["track_id"].iloc[i_min])
            raw_owners.append((f, oid, team_map.get(oid, "home"), float(d[i_min])))

    # Debounce 1-frame possession flickers (A -> B (1 frame) -> A within <= 0.35s)
    owners: list[tuple[int, int, str, float]] = list(raw_owners)
    for idx_o in range(1, len(owners) - 1):
        f_prev, id_prev, tm_prev, _ = owners[idx_o - 1]
        f_cur, id_cur, _, d_cur = owners[idx_o]
        f_nxt, id_nxt, _, _ = owners[idx_o + 1]
        if id_prev == id_nxt and id_cur != id_prev and ((f_nxt - f_prev) / max(1.0, fps)) <= 0.35:
            owners[idx_o] = (f_cur, id_prev, tm_prev, d_cur)

    passes_total = 0
    passes_key = 0
    team_passes = 0
    shots_total = 0
    shots_on = 0
    team_shots = 0
    dribbles_attempts = 0
    dribbles_success = 0
    tackles_total = 0
    interceptions = 0
    duels_total = 0
    duels_won = 0

    pass_frames: list[int] = []
    shot_frames: list[int] = []

    # Metric ball velocities when calibrated, else filtered pixel bursts
    sorted_ball_f = sorted(ball_px.keys())
    ball_speed_by_f: dict[int, float] = {}
    for k in range(1, len(sorted_ball_f)):
        f0, f1 = sorted_ball_f[k - 1], sorted_ball_f[k]
        dt = max(1e-3, (f1 - f0) / max(1.0, fps))
        if dt <= 0.55:
            dist = math.hypot(ball_px[f1][0] - ball_px[f0][0], ball_px[f1][1] - ball_px[f0][1])
            ball_speed_by_f[f0] = dist / dt

    # Metric calibrated shot detection (14+ m/s toward goal mouth in attacking half)
    calibrated_shot_done = False
    dirs: dict[str, int] = {}
    if len(ball_m) >= 5 and pitch_df is not None and not pitch_df.empty:
        # Infer attacking direction per team from mean team X (defending side -> opposite goal)
        team_mean_x: dict[str, list[float]] = {}
        for _, prow in pitch_df.iterrows():
            tm = team_map.get(int(prow.track_id), "home")
            team_mean_x.setdefault(tm, []).append(float(prow.x))
        for tm, xs in team_mean_x.items():
            dirs[tm] = 1 if float(np.mean(xs)) < 0.0 else -1

        owner_by_f = {f_o: (pid_o, tm_o) for f_o, pid_o, tm_o, _ in owners}
        bm_frames = sorted(ball_m.keys())
        last_shot_t = -999.0
        for idx_b in range(len(bm_frames) - 1):
            f0, f1 = bm_frames[idx_b], bm_frames[idx_b + 1]
            dt = (f1 - f0) / max(1.0, fps)
            if dt <= 0.0 or dt > 0.35:
                continue
            bx0, by0 = ball_m[f0]
            bx1, by1 = ball_m[f1]
            vx, vy = (bx1 - bx0) / dt, (by1 - by0) / dt
            spd_m = math.hypot(vx, vy)
            t_curr = f0 / max(1.0, fps)
            if spd_m < 14.0 or (t_curr - last_shot_t) < 2.0:
                continue
            # Recent ball carrier
            shooter_id, shooter_tm = None, None
            for back in range(0, max(2, int(round(fps * 0.25))) + 1):
                if (f0 - back) in owner_by_f:
                    shooter_id, shooter_tm = owner_by_f[f0 - back]
                    break
            if shooter_id is None or shooter_tm is None:
                continue
            sign = dirs.get(shooter_tm, 1 if vx >= 0 else -1)
            if sign * vx <= 2.5 or sign * bx0 < 12.0:
                continue
            t_goal = (sign * 52.5 - bx0) / vx
            if t_goal <= 0.0:
                continue
            y_goal = abs(by0 + vy * t_goal)
            if y_goal <= 11.5:
                if shooter_tm == target_team:
                    team_shots += 1
                if shooter_id == eff_tid:
                    shots_total += 1
                    if y_goal <= 3.66:
                        shots_on += 1
                    shot_frames.append(f0)
                last_shot_t = t_curr
        calibrated_shot_done = True

    pass_events: list[tuple[int, int, int]] = []  # (f_release, f_receive, receiver_id)
    for i in range(1, len(owners)):
        f0, pid0, tm0, _ = owners[i - 1]
        f1, pid1, tm1, _ = owners[i]
        if (f1 - f0) / max(1.0, fps) > 4.0:
            continue
        if pid0 != pid1:
            if tm0 == tm1:
                if tm0 == target_team:
                    team_passes += 1
                    if pid0 == eff_tid:
                        passes_total += 1
                        pass_frames.append(f0)
                        pass_events.append((f0, f1, pid1))
            else:
                if pid1 == eff_tid:
                    duels_total += 1
                    duels_won += 1
                    if (f1 - f0) / max(1.0, fps) <= 0.45:
                        tackles_total += 1
                    else:
                        interceptions += 1
                elif pid0 == eff_tid:
                    duels_total += 1

    # Detect dribbles (successful & failed vs actual OPPONENTS only) & uncalibrated-fallback shots
    target_runs: list[tuple[int, int]] = []
    run_start: Optional[int] = None
    last_f: Optional[int] = None
    for f, oid, _, _ in owners:
        if oid == eff_tid:
            if run_start is None:
                run_start = f
            last_f = f
        elif run_start is not None:
            if last_f is not None:
                target_runs.append((run_start, last_f))
            run_start = None
    if run_start is not None and last_f is not None:
        target_runs.append((run_start, last_f))

    last_fb_shot_t = -999.0
    for rs, re in target_runs:
        dur = (re - rs) / max(1.0, fps)
        r_start = t_rows[t_rows.frame == rs]
        r_end = t_rows[t_rows.frame == re]
        next_own = next(((f_n, pid_n, tm_n) for f_n, pid_n, tm_n, _ in owners if f_n > re), None)

        # Check calibrated metric dribble first, else pixel fallback — strictly vs OPPONENTS!
        dispossessed_by_opp = bool(
            next_own is not None
            and next_own[1] != eff_tid
            and next_own[2] != target_team
            and ((next_own[0] - re) / max(1.0, fps)) <= 0.45
        )
        pgrp_s = pitch_by_f.get(rs)
        pgrp_e = pitch_by_f.get(re)
        if pgrp_s is not None and pgrp_e is not None:
            ts_m = pgrp_s[pgrp_s.track_id == eff_tid]
            te_m = pgrp_e[pgrp_e.track_id == eff_tid]
            if not ts_m.empty and not te_m.empty and dur >= 0.45:
                disp_m = math.hypot(float(te_m.x.iloc[0] - ts_m.x.iloc[0]), float(te_m.y.iloc[0] - ts_m.y.iloc[0]))
                opp_m = pgrp_e[(pgrp_e.track_id != eff_tid) & (pgrp_e.track_id.map(lambda tid: team_map.get(int(tid), target_team) != target_team))]
                if not opp_m.empty:
                    min_opp_m = float(np.min(np.hypot(opp_m["x"].to_numpy(dtype=float) - float(te_m.x.iloc[0]), opp_m["y"].to_numpy(dtype=float) - float(te_m.y.iloc[0]))))
                    if min_opp_m <= 2.5 and disp_m >= 2.0:
                        dribbles_attempts += 1
                        if not dispossessed_by_opp:
                            dribbles_success += 1
                    elif dispossessed_by_opp and min_opp_m <= 2.5:
                        dribbles_attempts += 1
        elif not r_start.empty and not r_end.empty and dur >= 0.6:
            disp = math.hypot(
                float((r_end.x1.iloc[0] + r_end.x2.iloc[0] - r_start.x1.iloc[0] - r_start.x2.iloc[0]) / 2.0),
                float(r_end.y2.iloc[0] - r_start.y2.iloc[0]),
            )
            if disp >= 0.7 * med_h_px:
                grp_mid = tracks_by_f.get(re)
                if grp_mid is not None and len(grp_mid) >= 2:
                    opp = grp_mid[
                        (grp_mid.track_id != eff_tid)
                        & (grp_mid.track_id.map(lambda tid: team_map.get(int(tid), target_team) != target_team))
                    ]
                    if not opp.empty:
                        p_xy = (float((r_end.x1.iloc[0] + r_end.x2.iloc[0]) / 2.0), float(r_end.y2.iloc[0]))
                        ocx = ((opp["x1"] + opp["x2"]) / 2.0).to_numpy(dtype=float)
                        ocy = opp["y2"].to_numpy(dtype=float)
                        if float(np.min(np.hypot(ocx - p_xy[0], ocy - p_xy[1]))) <= prox_thresh_px * 1.15:
                            dribbles_attempts += 1
                            if not dispossessed_by_opp:
                                dribbles_success += 1
        # Uncalibrated fallback shot rule: require >= 7.5 * med_h_px/s, >= 3.0s cooldown, AND NOT immediately caught by teammate
        if not calibrated_shot_done:
            t_end = re / max(1.0, fps)
            if ball_speed_by_f.get(re, 0.0) >= 7.5 * med_h_px and (t_end - last_fb_shot_t) >= 3.0:
                is_teammate_pass = bool(
                    next_own is not None
                    and next_own[1] != eff_tid
                    and next_own[2] == target_team
                    and ((next_own[0] - re) / max(1.0, fps)) <= 1.8
                )
                if not is_teammate_pass:
                    shots_total += 1
                    team_shots += 1
                    shot_frames.append(re)
                    last_fb_shot_t = t_end

    # Key pass: completed pass followed by shot within 4s OR received inside opponent penalty box (calibrated)
    atk_sign = dirs.get(target_team, 1)
    for pf, rf, recv_id in pass_events:
        followed_by_shot = any(0.0 < ((sf - pf) / max(1.0, fps)) <= 4.0 for sf in shot_frames)
        in_opp_box = False
        if not followed_by_shot:
            pgrp_r = pitch_by_f.get(rf)
            if pgrp_r is not None:
                rm = pgrp_r[pgrp_r.track_id == recv_id]
                if not rm.empty:
                    rx, ry = float(rm.x.iloc[0]), float(rm.y.iloc[0])
                    if (atk_sign * rx) >= 36.0 and abs(ry) <= 20.16:
                        in_opp_box = True
        if followed_by_shot or in_opp_box:
            passes_key += 1

    # Ball proximity windows mapped cleanly to global video seconds (prefer calibrated metres!)
    near_list: list[tuple[int, float, float]] = []  # (frame, time_sec, dist_m)
    for r in t_rows.itertuples(index=False):
        fr = int(r.frame)
        bm = ball_m.get(fr)
        pgrp = pitch_by_f.get(fr)
        if bm is not None and pgrp is not None:
            tm_r = pgrp[pgrp.track_id == eff_tid]
            if not tm_r.empty:
                d_m = math.hypot(float(tm_r.x.iloc[0]) - bm[0], float(tm_r.y.iloc[0]) - bm[1])
                if d_m <= 3.5:
                    near_list.append((fr, float(fr / max(1.0, fps)), d_m))
                continue
        bxy = ball_px.get(fr)
        if bxy is None:
            continue
        px, py = float((r.x1 + r.x2) / 2.0), float(r.y2)
        d_px = math.hypot(px - bxy[0], py - bxy[1])
        if d_px <= prox_thresh_px * 1.4:
            near_list.append((fr, float(fr / max(1.0, fps)), d_px / max(med_h_px, 1.0) * 1.78))

    windows: list[BallProximityWindow] = []
    if near_list:
        st_f, st_t, min_d, trig_f = near_list[0][0], near_list[0][1], near_list[0][2], near_list[0][0]
        en_t = st_t
        for f, t, d in near_list[1:]:
            if (t - en_t) <= 1.2:
                en_t = t
                if d < min_d:
                    min_d = d
                    trig_f = f
            else:
                windows.append(BallProximityWindow(start_sec=round(max(chunk_start_s, st_t - 0.8), 2), end_sec=round(min(chunk_start_s + chunk_duration_s, en_t + 0.8), 2), min_distance_m=round(min_d, 2), trigger_frame=trig_f))
                st_f, st_t, en_t, min_d, trig_f = f, t, t, d, f
        windows.append(BallProximityWindow(start_sec=round(max(chunk_start_s, st_t - 0.8), 2), end_sec=round(min(chunk_start_s + chunk_duration_s, en_t + 0.8), 2), min_distance_m=round(min_d, 2), trigger_frame=trig_f))

    top_spd_kmh = round(min(43.2, float(kin_summary.get("top_speed_mps", 0.0)) * 3.6), 2) if kin_summary and kin_summary.get("valid_speed_samples", 0) >= 3 else 0.0
    dist90_km = round((float(kin_summary.get("distance_m", 0.0)) / 1000.0) * (90.0 / active_minutes), 2) if kin_summary and kin_summary.get("valid_speed_samples", 0) >= 3 else 0.0
    sprint90 = round(float(kin_summary.get("sprint_count", 0)) * (90.0 / active_minutes), 2) if kin_summary and kin_summary.get("valid_speed_samples", 0) >= 3 else 0.0

    chunk_raw = RawMatchEvents(
        minutes_played=round(active_minutes, 6),
        passes_total=passes_total,
        passes_key=passes_key,
        shots_total=shots_total,
        shots_on=shots_on,
        team_shots=max(team_shots, shots_total),
        team_passes=max(team_passes, passes_total),
        dribbles_attempts=dribbles_attempts,
        dribbles_success=dribbles_success,
        tackles_total=tackles_total,
        tackles_interceptions=interceptions,
        duels_total=duels_total,
        duels_won=duels_won,
        top_speed_kmh=top_spd_kmh,
        distance_per90_km=dist90_km,
        sprint_count_per90=sprint90,
    )
    return chunk_raw, windows, eff_tid, target_lab, obs_cnt


def run_full_video_analysis(
    *,
    video_path: Path,
    job_dir: Path,
    job_id: str,
    player_name: str,
    position_group: PositionML,
    player_age: float,
    height_cm: float,
    weight_kg: float,
    league_power_rating: float,
    target_track_id: int,
    use_vlm: bool,
    calibration_path: Optional[Path],
    ml_service: MLScoutingService,
    progress_cb: Optional[Callable[[str, int, float | None, str], None]] = None,
) -> VideoReportResponse:
    """Execute full GPU tracking, optional pitch mapping, event extraction, 41-col bridge, and 3 ML models."""
    fps, n_frames, width, height = validate_video_file(video_path)
    duration_sec = n_frames / fps

    # Auto-check matching calibration JSON ONLY if explicitly supplied (or matching clip build dir)
    use_calibrated = False
    cal_obj = None
    if calibration_path is not None and calibration_path.is_file():
        cal_obj = load_calibration(calibration_path)
        use_calibrated = True

    meta_in = PlayerMetadataInput(
        player_name=player_name,
        track_id=target_track_id,
        position_group=position_group,
        age_exact=player_age,
        height_cm=height_cm,
        weight_kg=weight_kg,
        league_power_rating=league_power_rating,
    )

    overlay_out = job_dir / "overlay.mp4"
    raw_overlay = job_dir / "overlay_raw.mp4"

    if use_calibrated and cal_obj is not None:
        # Calibrated Pitch-Metre Mode
        clip_dir = job_dir / "clip_out"
        if progress_cb:
            progress_cb("player_detection", 4, 25.0, "Running calibrated GPU RF-DETR detection + pitch homography...")

        with _GPU_LOCK:
            det = RFDetrDetector(size="nano", resolution=768, device="auto", batch=1)
            cfg = ExtractConfig(start_s=0.0, end_s=min(duration_sec, cal_obj.keyframes[-1].frame / fps + 3.0), device="auto", detector=det, mapper=KeyframeFlowMapper(cal_obj))
            clip = run_extract(video_path, clip_dir, cfg)
            det.release()

        if progress_cb:
            progress_cb("event_extraction", 9, 65.0, "Extracting metric kinematics, events, and 2D pitch coordinates...")

        heuristic_events, windows = extract_events_from_clip(clip, target_track_id)
        ai_rt = settings.get_ai_runtime()
        vlm_provider = str(ai_rt.get("provider") or "none")
        vlm_key = ai_rt.get("api_key") or settings.get_gemini_api_key()
        vlm_base = ai_rt.get("base_url")
        vlm_model = str(ai_rt.get("model") or settings.gemini_model_vlm)
        vlm_ready = bool(use_vlm and vlm_provider != "none" and (vlm_key or (vlm_base and "11434" in vlm_base)))
        raw_events = enrich_events_with_vlm(
            heuristic_events,
            windows,
            meta_in,
            video_path=video_path,
            use_vlm=vlm_ready,
            api_key=vlm_key,
            model_name=vlm_model,
            provider=("gemini" if vlm_provider == "none" else vlm_provider),
            base_url=vlm_base,
        )

        # Extract 2D heatmap points for target track (centered -> standard 0..105 x 0..68)
        t_df = clip.frames[(clip.frames.track_id == target_track_id) & (clip.frames.observed)]
        hm_step = max(1, len(t_df) // 180)
        hm_pts = [
            [round(float(r.x + clip.meta.pitch_length / 2.0), 2), round(float(r.y + clip.meta.pitch_width / 2.0), 2)]
            for r in t_df.iloc[::hm_step].itertuples(index=False)
        ]
        usable_cnt = sum(clip.usable(f) for f in range(clip.meta.n_frames))
        kin = track_kinematics(clip)
        t_kin = kin[kin.track_id == target_track_id]
        dist_m = float(t_kin["cum_distance_m"].max()) if not t_kin.empty else 0.0

        cal_cov = round((usable_cnt / max(1, clip.meta.n_frames)) * 100.0, 1)
        t_vis = round((len(t_df) / max(1, usable_cnt)) * 100.0, 1)
        telemetry = PhysicalTelemetrySummary(
            calibrated_pitch_metres=True,
            calibration_note=f"Calibrated planar homography ({usable_cnt}/{clip.meta.n_frames} frames mapped).",
            observed_duration_sec=round(raw_events.minutes_played * 60.0, 2),
            active_minutes=round(raw_events.minutes_played, 4),
            usable_frame_coverage_pct=cal_cov,
            target_visibility_pct=t_vis,
            calibration_valid_pct=cal_cov,
            top_speed_kmh=round(raw_events.top_speed_kmh, 2),
            distance_km=round(dist_m / 1000.0, 3),
            distance_per90_km=round(raw_events.distance_per90_km, 2),
            sprint_count_per90=round(raw_events.sprint_count_per90, 2),
            heatmap_points_m=hm_pts,
        )

        # Render annotated overlay from saved boxes.parquet
        boxes_df = pd.read_parquet(clip_dir / "boxes.parquet") if (clip_dir / "boxes.parquet").exists() else pd.DataFrame(columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
        scale_w = min(width, 1280)
        scale_h = int(round(height * (scale_w / width)))
        scale_h = scale_h if scale_h % 2 == 0 else scale_h - 1
        writer = cv2.VideoWriter(str(raw_overlay), cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 25.0), (scale_w, scale_h))
        b_groups = {int(f): g for f, g in boxes_df[boxes_df.track_id != 0].groupby("frame")} if not boxes_df.empty else {}
        ball_groups = {int(f): g for f, g in boxes_df[boxes_df.track_id == 0].groupby("frame")} if not boxes_df.empty else {}
        with VideoReader(video_path, 0.0, cfg.end_s) as reader:
            for f, im in reader:
                vis = _draw_track_overlay(
                    im,
                    b_groups.get(f, boxes_df.iloc[0:0]),
                    ball_groups.get(f, boxes_df.iloc[0:0]),
                    highlight_track_id=target_track_id,
                    target_only=True,
                )
                writer.write(cv2.resize(vis, (scale_w, scale_h)) if scale_w != width else vis)
        writer.release()
        _transcode_h264(raw_overlay, overlay_out)

        src_kind = "gemini_vlm" if (vlm_ready and windows) else "heuristic_calibrated"
        ev_list = [
            VideoEventEvidence(
                event_id=f"win_{idx+1:02d}",
                event_type="ball_proximity_interaction",
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                trigger_frame=w.trigger_frame,
                min_distance_m=w.min_distance_m,
                source=src_kind,  # type: ignore[arg-type]
                note=f"Track #{target_track_id} within {w.min_distance_m:.2f}m of ball ({w.start_sec:.1f}s–{w.end_sec:.1f}s).",
            )
            for idx, w in enumerate(windows[:12])
        ]
    else:
        # Uncalibrated Adaptive-Hardware Chunked Long-Video Mode + 3-Layer Target Re-ID Persistence
        plan = _get_cv_plan()
        try:
            cv2.setNumThreads(plan.cpu_threads)
        except Exception:
            pass
        chunk_sec = plan.chunk_duration_sec
        det_kind = get_active_detector_backend()
        stride, eff_fps, det_res = _adaptive_cv_params(fps, duration_sec, plan=plan)
        n_chunks = max(1, int(math.ceil(duration_sec / chunk_sec)))
        if progress_cb:
            progress_cb(
                "player_detection",
                4,
                18.0,
                f"Starting {det_kind.upper()} ({plan.resolved_tier.upper()}) analysis ({n_chunks} chunks @ {eff_fps:.1f} eff-fps, res={det_res}, batch={plan.batch_size})...",
            )

        work_w = min(width, plan.work_max_width)
        scale_w = min(work_w, plan.overlay_max_width)
        scale_h = int(round(height * (scale_w / width)))
        scale_h = scale_h if scale_h % 2 == 0 else scale_h - 1
        out_fps = max(5.0, min(eff_fps, 25.0))
        writer = _FastH264Writer(overlay_out, raw_overlay, out_fps, scale_w, scale_h, crf=plan.overlay_crf)

        preview_tracks_path = job_dir / "preview_tracks.parquet"
        preview_tracks_df = pd.read_parquet(preview_tracks_path) if preview_tracks_path.is_file() else pd.DataFrame()
        cached_anchor_frames: dict[int, np.ndarray] = {}
        anchor_cache_dir = job_dir / "anchor_cache"
        if anchor_cache_dir.is_dir():
            for fp in anchor_cache_dir.glob("f_*.jpg"):
                try:
                    fid = int(fp.stem.split("_", 1)[1])
                    im_c = cv2.imread(str(fp))
                    if im_c is not None:
                        cached_anchor_frames[fid] = im_c
                except Exception:
                    pass

        tracker_state: dict[str, Any] = {"next_id": 1}
        effective_tid = target_track_id
        fallback_lab: Optional[np.ndarray] = None
        siglip_embedder = get_shared_siglip(enabled=bool(plan.use_reid_bridge))
        pitch_calibrator = AutoPitchCalibrator(
            settings.jobs_dir.parent / "models" / "football-pitch-detection.pt",
            batch_size=max(4, plan.batch_size),
        )
        anchor_gallery = (
            seed_gallery_from_preview(
                video_path=video_path,
                preview_tracks=preview_tracks_df,
                selected_tid=target_track_id,
                fps=fps,
                work_max_width=plan.work_max_width,
                embedder=siglip_embedder,
                cached_frames=cached_anchor_frames or None,
            )
            if not preview_tracks_df.empty
            else TargetAnchorGallery()
        )
        chunk_events_list: list[RawMatchEvents] = []
        all_windows: list[BallProximityWindow] = []
        chunks_summary: list[dict[str, Any]] = []
        total_sampled_frames = 0
        total_usable_frames = 0
        total_cal_valid_frames = 0
        total_dist_m = 0.0
        max_speed_mps = 0.0
        total_sprints = 0
        total_speed_samples = 0
        all_heatmap_pts: list[list[float]] = []

        try:
            with _GPU_LOCK:
                det = create_detector(det_kind, resolution=det_res, batch=plan.batch_size, rfdetr_cls=RFDetrDetector)
                try:
                    for chunk_idx in range(n_chunks):
                        c_start = chunk_idx * chunk_sec
                        c_end = min(duration_sec, (chunk_idx + 1) * chunk_sec)
                        if (c_end - c_start) <= 0.15:
                            continue

                        start_pct = 18.0 + (60.0 * chunk_idx / max(1, n_chunks))
                        if progress_cb:
                            progress_cb(
                                "player_detection",
                                4,
                                round(start_pct, 1),
                                f"Chunk {chunk_idx + 1}/{n_chunks} ({c_start:.0f}s–{c_end:.0f}s): GPU detection, ByteTrack & 5s SigLIP Re-ID...",
                            )

                        sampled = _read_sampled_frames(video_path, c_start, c_end, stride, max_width=plan.work_max_width)
                        if not sampled:
                            continue
                        frame_offset = max(0, int(round(c_start * fps)))
                        total_sampled_frames += len(sampled)

                        segments, usable_frames = _detect_sampled_wide_segments(sampled, eff_fps)
                        if not usable_frames and chunk_idx == 0:
                            usable_frames = sampled
                            segments = [Segment(sampled[0][0], sampled[-1][0], True)]

                        if not usable_frames:
                            tracker_state["prev_chunk_usable"] = False
                            for _, im in sampled:
                                writer.write(cv2.resize(im, (scale_w, scale_h)) if im.shape[1] != scale_w else im)
                            chunks_summary.append({
                                "chunk_index": chunk_idx + 1,
                                "start_sec": round(c_start, 2),
                                "end_sec": round(c_end, 2),
                                "usable": False,
                                "active_minutes": 0.0,
                                "reacquired": False,
                                "events": None,
                            })
                            del sampled, usable_frames
                            gc.collect()
                            continue

                        total_usable_frames += len(usable_frames)
                        dets_local = det.detect(usable_frames)
                        tracks_chunk, lab_samples = _track_sampled_chunk(
                            sampled_wide=usable_frames,
                            segments=segments,
                            dets_local=dets_local,
                            eff_fps=eff_fps,
                            frame_offset=frame_offset,
                            tracker_state=tracker_state,
                        )

                        dets_global = dets_local.copy()
                        if not dets_global.empty:
                            dets_global["frame"] = dets_global["frame"] + frame_offset

                        if chunk_idx == 0 and not preview_tracks_df.empty and not tracks_chunk.empty:
                            matched_tid = _match_preview_track_id(preview_tracks_df, tracks_chunk, target_track_id)
                            if matched_tid != target_track_id and (tracks_chunk.track_id == target_track_id).sum() == 0:
                                tracks_chunk.loc[tracks_chunk["track_id"] == matched_tid, "track_id"] = target_track_id
                                if matched_tid in lab_samples and target_track_id not in lab_samples:
                                    lab_samples[target_track_id] = lab_samples.pop(matched_tid)
                                effective_tid = target_track_id
                            else:
                                effective_tid = matched_tid

                        # 3-Layer Target Persistence + 5-second SigLIP Audit + Intra-Chunk Track Stitching
                        frame_img_map = {lf: im for lf, im in usable_frames}
                        if plan.use_reid_bridge and not tracks_chunk.empty:
                            tracks_chunk, effective_tid, reid_diag = stitch_and_verify_chunk_tracks(
                                tracks_chunk=tracks_chunk,
                                frame_img_map=frame_img_map,
                                frame_offset=frame_offset,
                                target_tid=effective_tid,
                                gallery=anchor_gallery,
                                fps=fps,
                                eff_fps=eff_fps,
                                embedder=siglip_embedder,
                            )
                            reacquired = bool(reid_diag["reacquired"])
                            reid_method = str(reid_diag["reid_method"])
                            reid_conf = float(reid_diag["reid_confidence"])
                            if reacquired or reid_diag["siglip_switches_caught"] > 0:
                                logger.info(
                                    "Chunk %d/%d target lock (#%d): method=%s conf=%.3f stitches=%d siglip_checks=%d switches=%d",
                                    chunk_idx + 1,
                                    n_chunks,
                                    effective_tid,
                                    reid_method,
                                    reid_conf,
                                    reid_diag["intra_chunk_stitches"],
                                    reid_diag["siglip_checks"],
                                    reid_diag["siglip_switches_caught"],
                                )
                        else:
                            reacquired = False
                            reid_method = "bytetrack_continuous"
                            reid_conf = 1.0
                            reid_diag = {"siglip_checks": 0, "siglip_switches_caught": 0, "intra_chunk_stitches": 0, "siglip_status": "disabled"}

                        frame_homographies, cal_diag = pitch_calibrator.calibrate_chunk(
                            usable_frames=usable_frames,
                            segments=segments,
                            tracks_chunk=tracks_chunk,
                            eff_fps=eff_fps,
                            frame_offset=frame_offset,
                        )
                        kin_summary, pitch_df = compute_chunk_metric_kinematics(
                            frame_homographies=frame_homographies,
                            tracks_chunk=tracks_chunk,
                            target_tid=effective_tid,
                            fps=fps,
                            eff_fps=eff_fps,
                        )
                        total_cal_valid_frames += int(cal_diag["valid_frames"])
                        total_dist_m += float(kin_summary["distance_m"])
                        max_speed_mps = max(max_speed_mps, float(kin_summary["top_speed_mps"]))
                        total_sprints += int(kin_summary["sprint_count"])
                        total_speed_samples += int(kin_summary["valid_speed_samples"])
                        all_heatmap_pts.extend(kin_summary["heatmap_points_m"])

                        # Seed fallback_lab from anchor_gallery primary torso_lab so target_team stays 100% locked across chunks
                        anchor_lab_seed = (
                            anchor_gallery.primary_desc.get("torso_lab")
                            if (anchor_gallery is not None and anchor_gallery.primary_desc)
                            else None
                        )
                        eff_fallback_lab = fallback_lab if fallback_lab is not None else anchor_lab_seed
                        chunk_raw, chunk_windows, used_tid, chunk_lab, obs_cnt = _extract_uncalibrated_chunk_events(
                            tracks_chunk=tracks_chunk,
                            dets_chunk=dets_global,
                            lab_samples=lab_samples,
                            fps=fps,
                            eff_fps=eff_fps,
                            chunk_start_s=c_start,
                            chunk_duration_s=(c_end - c_start),
                            target_track_id=effective_tid,
                            fallback_target_lab=eff_fallback_lab,
                            frame_homographies=frame_homographies,
                            pitch_df=pitch_df,
                            kin_summary=kin_summary,
                        )
                        if chunk_lab is not None:
                            fallback_lab = chunk_lab

                        if chunk_raw is not None:
                            chunk_events_list.append(chunk_raw)
                            all_windows.extend(chunk_windows)
                            chunks_summary.append({
                                "chunk_index": chunk_idx + 1,
                                "start_sec": round(c_start, 2),
                                "end_sec": round(c_end, 2),
                                "usable": True,
                                "track_id_used": used_tid,
                                "observed_frames": obs_cnt,
                                "active_minutes": chunk_raw.minutes_played,
                                "reacquired": reacquired,
                                "reid_method": reid_method,
                                "reid_confidence": reid_conf,
                                "siglip_checks": reid_diag["siglip_checks"],
                                "siglip_switches_caught": reid_diag["siglip_switches_caught"],
                                "intra_chunk_stitches": reid_diag["intra_chunk_stitches"],
                                "siglip_status": reid_diag["siglip_status"],
                                "calibration_coverage_pct": cal_diag["coverage_pct"],
                                "calibration_loocv_m": cal_diag["median_loocv_m"],
                                "events": chunk_raw.model_dump(),
                            })
                        else:
                            chunks_summary.append({
                                "chunk_index": chunk_idx + 1,
                                "start_sec": round(c_start, 2),
                                "end_sec": round(c_end, 2),
                                "usable": True,
                                "track_id_used": used_tid,
                                "observed_frames": 0,
                                "active_minutes": 0.0,
                                "reacquired": False,
                                "reid_method": reid_method,
                                "reid_confidence": reid_conf,
                                "siglip_checks": reid_diag["siglip_checks"],
                                "siglip_switches_caught": reid_diag["siglip_switches_caught"],
                                "intra_chunk_stitches": reid_diag["intra_chunk_stitches"],
                                "siglip_status": reid_diag["siglip_status"],
                                "events": None,
                            })

                        ball_dets = dets_global[dets_global.cls == "ball"] if not dets_global.empty else dets_global
                        t_by_f = {int(f): g for f, g in tracks_chunk.groupby("frame")} if not tracks_chunk.empty else {}
                        b_by_f = {int(f): g for f, g in ball_dets.groupby("frame")} if not ball_dets.empty else {}
                        for lf, im in sampled:
                            gf = frame_offset + lf
                            vis = _draw_track_overlay(
                                im,
                                t_by_f.get(gf, tracks_chunk.iloc[0:0]),
                                b_by_f.get(gf, ball_dets.iloc[0:0]),
                                highlight_track_id=used_tid,
                                target_only=True,
                            )
                            writer.write(cv2.resize(vis, (scale_w, scale_h)) if vis.shape[1] != scale_w else vis)

                        done_pct = 18.0 + (60.0 * (chunk_idx + 1) / max(1, n_chunks))
                        if progress_cb:
                            progress_cb(
                                "multi_object_tracking",
                                6,
                                round(done_pct, 1),
                                f"Completed chunk {chunk_idx + 1}/{n_chunks} ({len(chunk_events_list)} active · {reid_method}).",
                            )

                        del sampled, usable_frames, frame_img_map, dets_local, dets_global, tracks_chunk, ball_dets, t_by_f, b_by_f
                        gc.collect()
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                finally:
                    det.release()
                    siglip_embedder.release()
                    pitch_calibrator.release()
        finally:
            writer.release()

        if not chunk_events_list:
            raise ValueError(f"Selected Track #{target_track_id} had zero visible observations across the video chunks.")

        if progress_cb:
            progress_cb("event_extraction", 9, 80.0, f"Aggregating {len(chunk_events_list)} chunks & finalizing overlay video...")

        raw_aggregated = aggregate_chunk_events(chunk_events_list)
        (job_dir / "chunks_summary.json").write_text(
            json.dumps(
                {
                    "chunk_duration_sec": plan.chunk_duration_sec,
                    "n_chunks_total": n_chunks,
                    "n_chunks_active": len(chunk_events_list),
                    "stride": stride,
                    "effective_fps": round(eff_fps, 2),
                    "detection_resolution": det_res,
                    "chunks": chunks_summary,
                    "aggregated_raw_events": raw_aggregated.model_dump(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        ai_rt = settings.get_ai_runtime()
        vlm_provider = str(ai_rt.get("provider") or "none")
        vlm_key = ai_rt.get("api_key") or settings.get_gemini_api_key()
        vlm_base = ai_rt.get("base_url")
        vlm_model = str(ai_rt.get("model") or settings.gemini_model_vlm)
        vlm_ready = bool(use_vlm and vlm_provider != "none" and (vlm_key or (vlm_base and "11434" in vlm_base)))
        vlm_overlay_src = overlay_out if (overlay_out.is_file() and overlay_out.stat().st_size > 1000) else raw_overlay
        raw_events = enrich_events_with_vlm(
            raw_aggregated,
            all_windows[:12],
            meta_in,
            video_path=video_path,
            use_vlm=vlm_ready,
            api_key=vlm_key,
            model_name=vlm_model,
            provider=("gemini" if vlm_provider == "none" else vlm_provider),
            base_url=vlm_base,
            overlay_video_path=vlm_overlay_src,
        )

        if not (writer.direct_h264 and overlay_out.is_file() and overlay_out.stat().st_size > 1000):
            _transcode_h264(raw_overlay, overlay_out, crf=plan.overlay_crf)

        cov_pct = round((total_usable_frames / max(1, total_sampled_frames)) * 100.0, 1)
        total_target_obs = sum(int(c.get("observed_frames", 0) or 0) for c in chunks_summary)
        target_vis_pct = round((total_target_obs / max(1, total_usable_frames)) * 100.0, 1)
        cal_valid_pct = round((total_cal_valid_frames / max(1, total_usable_frames)) * 100.0, 1)
        is_auto_calibrated = bool(cal_valid_pct >= 40.0 and total_speed_samples >= 10)
        if is_auto_calibrated:
            hm_step = max(1, len(all_heatmap_pts) // 180) if all_heatmap_pts else 1
            hm_out = all_heatmap_pts[::hm_step][:180]
            top_spd_out = round(min(43.2, max_speed_mps * 3.6), 2)
            dist_km_out = round(total_dist_m / 1000.0, 3)
            dist90_out = round((total_dist_m / 1000.0) * (90.0 / max(1e-3, raw_events.minutes_played)), 2)
            sprint90_out = round(float(total_sprints) * (90.0 / max(1e-3, raw_events.minutes_played)), 2)
            raw_events.top_speed_kmh = top_spd_out
            raw_events.distance_per90_km = dist90_out
            raw_events.sprint_count_per90 = sprint90_out
            cal_note = (
                f"Auto 32-keypoint homography + optical flow ({cal_valid_pct:.1f}% calibrated frames across {len(chunk_events_list)}/{n_chunks} chunks; "
                f"target visible {target_vis_pct:.1f}%)."
            )
        else:
            hm_out = []
            top_spd_out = None
            dist_km_out = None
            dist90_out = None
            sprint90_out = None
            raw_events.top_speed_kmh = 0.0
            raw_events.distance_per90_km = 0.0
            raw_events.sprint_count_per90 = 0.0
            cal_note = (
                f"Chunked broadcast tracking ({len(chunk_events_list)}/{n_chunks} active chunks, "
                f"{stride}x stride @ {eff_fps:.1f} eff-fps). Target visible {target_vis_pct:.1f}% of usable frames; "
                f"auto-calibration coverage {cal_valid_pct:.1f}% below gate — metric speed/distance omitted (`N/A`)."
            )
        telemetry = PhysicalTelemetrySummary(
            calibrated_pitch_metres=is_auto_calibrated,
            calibration_note=cal_note,
            observed_duration_sec=round(raw_events.minutes_played * 60.0, 2),
            active_minutes=round(raw_events.minutes_played, 4),
            usable_frame_coverage_pct=cov_pct,
            target_visibility_pct=target_vis_pct,
            calibration_valid_pct=cal_valid_pct,
            top_speed_kmh=top_spd_out,
            distance_km=dist_km_out,
            distance_per90_km=dist90_out,
            sprint_count_per90=sprint90_out,
            heatmap_points_m=hm_out,
        )

        src_kind = "gemini_vlm" if (vlm_ready and all_windows) else ("heuristic_calibrated" if is_auto_calibrated else "heuristic_uncalibrated")
        ev_list = [
            VideoEventEvidence(
                event_id=f"win_{idx+1:02d}",
                event_type="ball_proximity_interaction",
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                trigger_frame=w.trigger_frame,
                min_distance_m=w.min_distance_m,
                source=src_kind,  # type: ignore[arg-type]
                note=f"Track #{effective_tid} close to ball ({w.start_sec:.1f}s–{w.end_sec:.1f}s across chunked timeline).",
            )
            for idx, w in enumerate(all_windows[:12])
        ]

    # Feature Bridge -> Exact 41 Columns -> 3 ML Models
    if progress_cb:
        progress_cb("model_inference", 12, 92.0, "Running 41-feature bridge & all 3 scouting ML models...")

    feat_vec = build_player_feature_vector(raw_events, meta_in)
    ml_dict = feat_vec.to_ml_dict()
    prov = [
        FeatureFieldProvenance(
            name=col,
            value=ml_dict[col],
            provenance=("observed" if col in ("position_group", "height_cm", "weight_kg") else ("derived" if ml_dict[col] is not None else "unavailable_imputed")),
            note=("Metadata biometric" if col in ("position_group", "height_cm", "weight_kg") else ("Derived from CV/VLM clip observations" if ml_dict[col] is not None else "Zero denominator / unattempted action in clip; MNAR imputed by model")),
        )
        for col in INPUT_COLS_41
    ]

    cal_telemetry = (
        {
            "top_speed_kmh": raw_events.top_speed_kmh,
            "distance_per90_km": raw_events.distance_per90_km,
            "sprint_count_per90": raw_events.sprint_count_per90,
        }
        if telemetry.calibrated_pitch_metres
        else None
    )

    models_out = ml_service.predict_all(
        ml_dict,
        player_name=player_name,
        age=player_age,
        league_power_rating=league_power_rating,
        sample_minutes=raw_events.minutes_played,
        is_video_sample=True,
        calibrated_cv_telemetry=cal_telemetry,
        uncalibrated_video=not telemetry.calibrated_pitch_metres,
    )

    csv_pg = {"DEF": "DF", "MID": "MF", "FWD": "FW"}.get(position_group, "MF")
    summary = PlayerSummary(
        player_id=-abs(hash(job_id) % 1_000_000_000),
        name=player_name,
        age=int(round(player_age)),
        team="Uploaded Footage",
        league="Video Analysis Clip",
        league_power_rating=league_power_rating,
        position=position_group,
        position_group=csv_pg,
        ml_position_group=position_group,
        ml_supported=True,
        height_cm=height_cm,
        minutes=None,
        appearances=1,
        rating=models_out.u23_breakout.x_rating,
        goals_p90=round(float(ml_dict["non_penalty_goals_per90"] or 0.0), 2),
        shots_p90=round(float(ml_dict["shots_total_per90"] or 0.0), 2),
        passes_p90=round(float(ml_dict["passes_total_per90"] or 0.0), 1),
        chances_created_p90=round(float(ml_dict["passes_key_per90"] or 0.0), 2),
        tackles_p90=round(float(ml_dict["tackles_total_per90"] or 0.0), 2),
    )

    limitations = [
        f"Visual analysis of Target Track #{target_track_id} covers {raw_events.minutes_played:.2f} active minutes ({duration_sec:.1f}s video). Short clips amplify per-90 rates.",
        "Track IDs are temporary visual tracker labels, not biometric identity proof.",
    ]
    if not telemetry.calibrated_pitch_metres:
        limitations.append("Uncalibrated broadcast camera: physical speed (km/h), distance (km), and 2D pitch coordinates in metres are omitted (`N/A`).")

    report = FullPlayerReport(
        report_id=f"rep_cv_{job_id[:8]}",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        data_source="cv_video_extraction",
        source_label=("CV Tracking + Calibrated Pitch Mapping" if telemetry.calibrated_pitch_metres else "CV Broadcast Tracking (Uncalibrated)"),
        player=summary,
        ml_supported=True,
        current_season_stats={
            "active_minutes": round(raw_events.minutes_played, 3),
            "passes_total": raw_events.passes_total,
            "passes_key": raw_events.passes_key,
            "shots_total": raw_events.shots_total,
            "dribbles_attempts": raw_events.dribbles_attempts,
            "tackles_total": raw_events.tackles_total,
            "interceptions": raw_events.tackles_interceptions,
            "duels_total": raw_events.duels_total,
            "duels_won": raw_events.duels_won,
            "top_speed_kmh": telemetry.top_speed_kmh,
            "distance_per90_km": telemetry.distance_per90_km,
        },
        ml_feature_vector_41=ml_dict,
        feature_provenance=prov,
        models=models_out,
        limitations=limitations,
    )

    job_status = VideoJobStatus(
        job_id=job_id,
        status="completed",
        current_stage="completed",
        stage_index=14,
        total_stages=14,
        progress_percent=100.0,
        message="Video analysis, 41-feature bridge, and all 3 ML models completed.",
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        updated_at_utc=datetime.now(timezone.utc).isoformat(),
        player_name=player_name,
        position_group=position_group,
        video_filename=video_path.name,
        duration_sec=round(duration_sec, 2),
        fps=round(fps, 2),
        n_frames=n_frames,
        calibrated=telemetry.calibrated_pitch_metres,
        selected_track_id=target_track_id,
    )

    resp = VideoReportResponse(
        job=job_status,
        telemetry=telemetry,
        raw_event_counts=raw_events.model_dump(),
        event_evidence=ev_list,
        overlay_video_url=f"/api/jobs/{job_id}/assets/overlay.mp4" if overlay_out.exists() else None,
        scouting_report=report,
    )
    (job_dir / "report.json").write_text(resp.model_dump_json(indent=2), encoding="utf-8")
    gc.collect()
    return resp
