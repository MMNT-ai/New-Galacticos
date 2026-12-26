"""Video validation, sampled frame reading, H.264 transcoding & overlay rendering."""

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

from .config import ALLOWED_VIDEO_EXTS, _CV_IMPORT_ERROR, _get_cv_plan, sv

logger = logging.getLogger(__name__)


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


_NVENC_CHECKED: Optional[bool] = None


def _nvenc_available(ffmpeg_exe: Optional[str]) -> bool:
    """Return True once verified that CUDA + ffmpeg h264_nvenc are available on this host."""
    global _NVENC_CHECKED
    if _NVENC_CHECKED is not None:
        return _NVENC_CHECKED
    if not ffmpeg_exe:
        _NVENC_CHECKED = False
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            _NVENC_CHECKED = False
            return False
        probe = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        _NVENC_CHECKED = "h264_nvenc" in (probe.stdout or "")
    except Exception:
        _NVENC_CHECKED = False
    return bool(_NVENC_CHECKED)


def _transcode_h264(raw_mp4: Path, out_mp4: Path, crf: int = 22) -> Path:
    """Transcode OpenCV mp4v to browser-playable H.264 MP4 (NVENC GPU preferred, libx264 CPU fallback)."""
    try:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        codecs = (
            [
                ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"],
                ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)],
            ]
            if _nvenc_available(ffmpeg)
            else [["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]]
        )
        for vcodec_args in codecs:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(raw_mp4),
                "-an", *vcodec_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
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
    clean_ball_xy: Optional[tuple[float, float, str]] = None,
    use_clean_ball: bool = False,
    ball_trail: Optional[list[tuple[float, float]]] = None,
    owner_tid: Optional[int] = None,
    active_pass_arrow: Optional[tuple[tuple[float, float], tuple[float, float]]] = None,
) -> np.ndarray:
    canvas = frame.copy()
    for row in boxes_df.itertuples(index=False):
        tid = int(row.track_id)
        is_target = highlight_track_id is not None and tid == highlight_track_id
        is_owner = owner_tid is not None and tid == owner_tid
        if target_only and not is_target:
            # Draw sleek feet-ring only for non-target active ball owner (keeps broadcast clean!)
            if is_owner:
                x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
                cx_f, cy_f = (x1 + x2) // 2, y2
                rx = max(10, int((x2 - x1) * 0.55))
                ry = max(5, int(rx * 0.42))
                cv2.ellipse(canvas, (cx_f, cy_f), (rx, ry), 0, 0, 360, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, "OWN", (cx_f - 16, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
            continue
        x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
        col = (16, 185, 129) if is_target else (colour_map.get(tid, (210, 220, 230)) if colour_map else (210, 220, 230))
        thick = 3 if is_target else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick)
        if is_owner:
            cx_f, cy_f = (x1 + x2) // 2, y2
            rx = max(11, int((x2 - x1) * 0.58))
            ry = max(5, int(rx * 0.42))
            cv2.ellipse(canvas, (cx_f, cy_f), (rx, ry), 0, 0, 360, (255, 255, 255), 2, cv2.LINE_AA)
        label = (f"TARGET #{tid}" if is_target else f"#{tid}") + (" • OWN" if is_owner and is_target else (" OWN" if is_owner else ""))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 if is_target else 0.45, 2 if is_target else 1)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 8, ty + 2), col, -1)
        cv2.putText(canvas, label, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55 if is_target else 0.45, (15, 23, 42), 2 if is_target else 1, cv2.LINE_AA)

    # Optional crisp pass arrow connecting passer -> receiver at pass moment
    if active_pass_arrow is not None:
        p0, p1 = active_pass_arrow
        pt0 = (int(round(p0[0])), int(round(p0[1])))
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        d_pa = math.hypot(pt1[0] - pt0[0], pt1[1] - pt0[1])
        if d_pa >= 18.0:
            tip_f = min(0.28, 15.0 / d_pa)
            cv2.arrowedLine(canvas, pt0, pt1, (20, 24, 32), 5, cv2.LINE_AA, tipLength=tip_f)
            cv2.arrowedLine(canvas, pt0, pt1, (255, 255, 255), 2, cv2.LINE_AA, tipLength=tip_f)

    # Smooth red ribbon ball trail (like broadcast TV graphics)
    if ball_trail and len(ball_trail) >= 2:
        n_tr = len(ball_trail)
        for k in range(1, n_tr):
            a_t = k / float(n_tr)
            pa = (int(round(ball_trail[k - 1][0])), int(round(ball_trail[k - 1][1])))
            pb = (int(round(ball_trail[k][0])), int(round(ball_trail[k][1])))
            if (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 > 220 ** 2:
                continue
            col_tr = (int(25 * (1 - a_t)), int(45 * a_t), int(145 + 110 * a_t))
            cv2.line(canvas, pa, pb, col_tr, max(1, int(round(1.5 + 3.0 * a_t))), cv2.LINE_AA)

    if use_clean_ball or clean_ball_xy is not None:
        if clean_ball_xy is not None:
            cx, cy = int(round(clean_ball_xy[0])), int(round(clean_ball_xy[1]))
            b_state = clean_ball_xy[2]
            if b_state == "occluded_carrier":
                cv2.circle(canvas, (cx, cy), 12, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 8, (0, 175, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 3, (0, 195, 255), -1, cv2.LINE_AA)
            elif b_state == "interpolated":
                cv2.circle(canvas, (cx, cy), 11, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 7, (50, 75, 245), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx, cy), 12, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 8, (0, 235, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 4, (0, 255, 255), -1, cv2.LINE_AA)
    else:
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


class _FastH264Writer:
    """Single-pass direct FFmpeg H.264 stdin pipe writer (NVENC GPU preferred, libx264 + mp4v fallback)."""

    def __init__(self, out_mp4: Path, fallback_raw_mp4: Path, fps: float, width: int, height: int, crf: int = 22):
        self.out_mp4 = out_mp4
        self.fallback_raw_mp4 = fallback_raw_mp4
        self.direct_h264 = False
        self.encoder_used = "mp4v"
        self._proc: Any = None
        self._cv_writer: Any = None

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            use_nvenc = _nvenc_available(ffmpeg) and width >= 160 and height >= 160
            candidates = (
                [
                    ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]),
                    ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]),
                ]
                if use_nvenc
                else [("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)])]
            )
            for enc_name, enc_args in candidates:
                try:
                    cmd = [
                        ffmpeg, "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
                        *enc_args,
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(out_mp4),
                    ]
                    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self._proc = proc
                    self.direct_h264 = True
                    self.encoder_used = enc_name
                    break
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
