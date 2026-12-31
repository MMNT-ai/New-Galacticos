"""2-Stage Native 1:1 Resolution Dynamic-ROI + Tiled Football Ball Tracker.

Eliminates downsampling-induced ball loss on wide/tactical 1080p cameras by never
crushing full frames down to tiny low-res inputs:
  - Stage B (Locked Dynamic ROI): crops a single native 1:1 window (512x512,
    expanding to 768x768 on brief misses) around the constant-velocity Kalman
    prediction. Runs fast SoccerNet-v3D primary detector (`yolo-sn-ball-opt.pt`)
    first, escalating to the backup Roboflow ball model (`football-ball-detection.pt`)
    inside the same native crop only when primary misses, is low-confidence, or
    stays stationary for >= 12 frames.
  - Static-Lock Escape Heartbeat: uses fast 320x180 `cv2.phaseCorrelate` camera-pan
    compensation to detect dead-still phantom objects (goal stanchions, sideline
    mics, bottles) and periodically scans globally to escape to a moving 2-model
    consensus ball, temporarily banning the phantom coordinate in pan-tracked space.
  - Stage A (Global Native 1:1 Tiled Search): scans only the playable pitch mask
    (exact UEFA 52.5x34.2m homography polygon when calibrated, or automatic HSV
    sun+shadow green-turf convex hull otherwise) via overlapping native 672x512
    tiles with 2-model consensus / 2-frame motion hysteresis.

Outputs pure observed ball detections in `DET_COLUMNS` so downstream `events.py`
remains the single source of truth for global DP cleaning and <=0.50s interpolation.
"""

from __future__ import annotations

import gc
import logging
import math
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]

_ULTRALYTICS_USE_QUANTIZE: Optional[bool] = None


def _yolo_fp16_kwarg(use_half: bool) -> dict[str, Any]:
    """Return `quantize=16` on Ultralytics 8.4+ (avoids `half` deprecation spam) or `half=True` on older versions."""
    if not use_half:
        return {}
    global _ULTRALYTICS_USE_QUANTIZE
    if _ULTRALYTICS_USE_QUANTIZE is None:
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            _ULTRALYTICS_USE_QUANTIZE = "quantize" in DEFAULT_CFG_DICT and "half" not in DEFAULT_CFG_DICT
        except Exception:
            _ULTRALYTICS_USE_QUANTIZE = False
    return {"quantize": 16} if _ULTRALYTICS_USE_QUANTIZE else {"half": True}


def _is_goal_net_3d_zone(cx: float, cy: float, H: Optional[np.ndarray]) -> bool:
    """Return True if pixel `(cx, cy)` projects into the 3D goal-mouth/net zone (`|x_m|>=50.5m, |y_m|<=5.5m`)."""
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return False
    q = H @ np.array([cx, cy, 1.0], dtype=np.float64)
    if not np.isfinite(q).all() or abs(q[2]) <= 1e-8:
        return False
    xm, ym = float(q[0] / q[2]), float(q[1] / q[2])
    return abs(xm) >= 50.5 and abs(ym) <= 5.5


def build_pitch_mask(bgr: np.ndarray, *, top_air_pad: int = 45, bot_pad: int = 8) -> np.ndarray:
    """Automatic playable-pitch mask via HSV sunlit+shadow green grass segmentation and convex hull."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (24, 28, 25), (92, 255, 255))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(green, cv2.MORPH_CLOSE, k_close)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros((h, w), dtype=np.uint8)
    if not cnts:
        mask[int(h * 0.14) : int(h * 0.94), :] = 255
        return mask

    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    pts = [cnts[0]]
    for c in cnts[1:]:
        if cv2.contourArea(c) >= 0.04 * h * w:
            pts.append(c)
    hull = cv2.convexHull(np.vstack(pts))
    cv2.fillConvexPoly(mask, hull, 255)

    k_bot = cv2.getStructuringElement(cv2.MORPH_RECT, (5, max(3, bot_pad * 2 + 1)))
    mask_clean = cv2.erode(mask, k_bot)
    mask_up = np.zeros_like(mask_clean)
    if top_air_pad > 0 and top_air_pad < h:
        mask_up[:-top_air_pad, :] = mask_clean[top_air_pad:, :]
    mask_final = cv2.bitwise_or(mask_clean, mask_up)
    mask_final[: int(h * 0.05), :] = 0
    mask_final[int(h * 0.95) :, :] = 0
    return mask_final


def build_homography_pitch_mask(
    H: np.ndarray,
    width: int,
    height: int,
    *,
    half_length_m: float = 52.5,
    half_width_m: float = 34.2,
) -> Optional[np.ndarray]:
    """Project the strict UEFA playable pitch rectangle into image space using frame homography `H`.

    Accepts either `img -> pitch` (standard AutoPitchCalibrator convention) or `pitch -> img`.
    Excludes everything behind the goal lines (`|x| > 52.5m`, e.g. goal stanchions/spare balls)
    and outside the touchlines (`|y| > 34.2m`, e.g. technical-area mics/LED banners).
    """
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return None
    try:
        # Auto-detect direction: if H maps image center into pitch-meter bounds, invert to get pitch->img
        probe = H @ np.array([width * 0.5, height * 0.5, 1.0], dtype=np.float64)
        if abs(probe[2]) <= 1e-9:
            return None
        px, py = probe[0] / probe[2], probe[1] / probe[2]
        is_img_to_pitch = (abs(px) <= 85.0 and abs(py) <= 65.0)
        H_p2i = np.linalg.inv(H) if is_img_to_pitch else H
    except np.linalg.LinAlgError:
        return None

    border_m: list[list[float]] = []
    for x in np.linspace(-half_length_m, half_length_m, 25):
        border_m.append([float(x), -half_width_m])
    for y in np.linspace(-half_width_m, half_width_m, 15):
        border_m.append([half_length_m, float(y)])
    for x in np.linspace(half_length_m, -half_length_m, 25):
        border_m.append([float(x), half_width_m])
    for y in np.linspace(half_width_m, -half_width_m, 15):
        border_m.append([-half_length_m, float(y)])

    pts_m = np.array(border_m, dtype=np.float64)
    hom = np.hstack([pts_m, np.ones((len(pts_m), 1), dtype=np.float64)])
    proj = (H_p2i @ hom.T).T
    valid_z = proj[:, 2] > 1e-5
    if int(valid_z.sum()) < 8:
        return None
    proj = proj[valid_z]
    xy = proj[:, :2] / proj[:, 2:3]
    if not np.isfinite(xy).all():
        return None
    # Clamp far vertices cleanly so cv2.fillPoly never overflows int32
    xy[:, 0] = np.clip(xy[:, 0], -width * 2.0, width * 3.0)
    xy[:, 1] = np.clip(xy[:, 1], -height * 2.0, height * 3.0)
    poly = np.round(xy).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    # Require sane coverage (>8% of frame) so degenerate homographies fall back to HSV turf mask
    if float((mask > 0).mean()) < 0.08:
        return None
    return mask


def make_native_tiles(
    width: int,
    height: int,
    mask: np.ndarray,
    *,
    tile_w: int = 672,
    tile_h: int = 512,
    overlap: int = 64,
) -> list[tuple[int, int, int, int]]:
    """Build native 1:1 overlapping tiles covering only the active pitch mask bounding box."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        y_min, y_max = int(height * 0.12), int(height * 0.95)
    else:
        y_min = max(0, int(ys.min()) - 10)
        y_max = min(height, int(ys.max()) + 10)

    tw = min(width, max(64, int(tile_w)))
    th = min(height, max(64, int(tile_h)))
    ov = min(overlap, tw // 4, th // 4)

    if width <= tw:
        x_starts = [0]
    else:
        nx = max(2, math.ceil((width - ov) / max(1, tw - ov)))
        x_starts = [int(round(i * (width - tw) / max(1, nx - 1))) for i in range(nx)]

    span_y = y_max - y_min
    if span_y <= th:
        y_starts = [max(0, min(height - th, y_min))]
    else:
        ny = max(2, math.ceil((span_y - ov) / max(1, th - ov)))
        y_starts = [
            max(0, min(height - th, int(round(y_min + i * (span_y - th) / max(1, ny - 1)))))
            for i in range(ny)
        ]

    return [(x0, y0, min(width, x0 + tw), min(height, y0 + th)) for y0 in y_starts for x0 in x_starts]


def fuse_ball_candidates(
    c_prim: list[tuple[float, float, float, float]],
    c_bak: list[tuple[float, float, float, float]],
    *,
    agree_px: float = 22.0,
) -> list[tuple[float, float, float, float, int]]:
    """Fuse primary + backup detections into `(cx, cy, score, radius, n_agree)` sorted descending."""
    out: list[tuple[float, float, float, float, int]] = []
    used_b: set[int] = set()
    for px, py, pc, pr in c_prim:
        best_j = -1
        best_d = agree_px
        for j, (bx, by, bc, br) in enumerate(c_bak):
            if j in used_b:
                continue
            d = math.hypot(px - bx, py - by)
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_b.add(best_j)
            bx, by, bc, br = c_bak[best_j]
            w_sum = max(1e-6, pc + bc)
            out.append(((px * pc + bx * bc) / w_sum, (py * pc + by * bc) / w_sum, max(pc, bc) + 0.25, 0.5 * (pr + br), 2))
        else:
            out.append((px, py, pc, pr, 1))
    for j, (bx, by, bc, br) in enumerate(c_bak):
        if j not in used_b:
            out.append((bx, by, bc * 0.92, br, 1))
    out.sort(key=lambda z: z[2], reverse=True)
    return out


class ConstantVelocityKalman:
    """Lightweight 4-state `[x, y, vx, vy]` Kalman filter with mild drag for football ball motion."""

    def __init__(self, drag: float = 0.92):
        self.drag = float(drag)
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, self.drag, 0], [0, 0, 0, self.drag]],
            dtype=np.float32,
        )
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.diag([16.0, 16.0, 64.0, 64.0]).astype(np.float32)
        self.kf.measurementNoiseCov = np.diag([9.0, 9.0]).astype(np.float32)
        self.initialized = False

    def reset(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self.kf.statePost = np.array([[x], [y], [vx], [vy]], dtype=np.float32)
        self.kf.errorCovPost = np.diag([25.0, 25.0, 100.0, 100.0]).astype(np.float32)
        self.initialized = True

    def predict(self, dt_steps: float = 1.0) -> tuple[float, float, float, float]:
        dt = max(0.5, min(6.0, float(dt_steps)))
        drag_dt = self.drag ** dt
        self.kf.transitionMatrix = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, drag_dt, 0], [0, 0, 0, drag_dt]],
            dtype=np.float32,
        )
        p = self.kf.predict()
        return float(p[0, 0]), float(p[1, 0]), float(p[2, 0]), float(p[3, 0])

    def correct(self, x: float, y: float) -> tuple[float, float, float, float]:
        c = self.kf.correct(np.array([[x], [y]], dtype=np.float32))
        return float(c[0, 0]), float(c[1, 0]), float(c[2, 0]), float(c[3, 0])


def _extract_yolo_ball_candidates(
    model: Any,
    crops: list[np.ndarray],
    origins: list[tuple[int, int]],
    *,
    imgsz: int,
    conf_min: float,
    max_box_px: float,
    device: str,
    use_half: bool,
    pitch_mask: Optional[np.ndarray] = None,
    ball_class_id: Optional[int] = None,
) -> list[tuple[float, float, float, float]]:
    """Run YOLO at native 1:1 scale on crops -> merged `(cx, cy, conf, radius)` candidates."""
    if model is None or not crops:
        return []
    # Ultralytics requires imgsz to be a multiple of stride 32
    eff_imgsz = max(64, int(math.ceil(imgsz / 32.0) * 32))
    kwargs: dict[str, Any] = {
        "imgsz": eff_imgsz,
        "conf": conf_min,
        "iou": 0.5,
        "device": device,
        "verbose": False,
        **_yolo_fp16_kwarg(use_half),
    }
    if ball_class_id is not None:
        kwargs["classes"] = [ball_class_id]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preds = model.predict(crops, **kwargs)

    cands: list[tuple[float, float, float, float]] = []
    mh, mw = pitch_mask.shape[:2] if pitch_mask is not None else (0, 0)
    names = getattr(model, "names", None) or {}
    for (x0, y0), r in zip(origins, preds):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.detach().cpu().numpy()
        confs = r.boxes.conf.detach().cpu().numpy()
        clss = r.boxes.cls.detach().cpu().numpy()
        for b, c, cl in zip(xyxy, confs, clss):
            if isinstance(names, dict) and len(names) > 1:
                nm = str(names.get(int(cl), "ball")).lower()
                if "ball" not in nm:
                    continue
            bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
            if bw > max_box_px or bh > max_box_px or bw < 2.0 or bh < 2.0:
                continue
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            if aspect > 2.6:
                continue
            cx = x0 + 0.5 * float(b[0] + b[2])
            cy = y0 + 0.5 * float(b[1] + b[3])
            if pitch_mask is not None:
                ix = int(max(0, min(mw - 1, round(cx))))
                iy = int(max(0, min(mh - 1, round(cy))))
                if pitch_mask[iy, ix] == 0:
                    continue
            cands.append((cx, cy, float(c), max(3.5, 0.5 * max(bw, bh))))

    cands.sort(key=lambda z: z[2], reverse=True)
    merged: list[tuple[float, float, float, float]] = []
    for cand in cands:
        if all(math.hypot(cand[0] - m[0], cand[1] - m[1]) > 14.0 for m in merged):
            merged.append(cand)
    return merged


class NativeRoiBallTracker:
    """Production 2-stage Native 1:1 Dynamic-ROI + Tiled + Kalman football ball detector/tracker."""

    def __init__(
        self,
        *,
        primary_weights: Optional[Path] = None,
        backup_weights: Optional[Path] = None,
        device: str = "auto",
        roi_size: int = 512,
        roi_expanded_size: int = 768,
        primary_conf_fast: float = 0.25,
        primary_model: Any = None,
        backup_model: Any = None,
    ):
        self.primary_weights = Path(primary_weights) if primary_weights else None
        self.backup_weights = Path(backup_weights) if backup_weights else None
        self.device = device
        self.roi_size = max(256, int(roi_size))
        self.roi_expanded_size = max(self.roi_size, int(roi_expanded_size))
        self.primary_conf_fast = float(primary_conf_fast)

        self._prim_model: Any = primary_model
        self._bak_model: Any = backup_model
        self._prim_ball_cls: Optional[int] = None
        self._bak_ball_cls: Optional[int] = None
        self._resolved_device: str = "cpu"
        self._use_half: bool = False
        self._loaded: bool = bool(primary_model is not None or backup_model is not None)

        # Persistent cross-chunk state
        self._kf = ConstantVelocityKalman()
        self._state: str = "LOST"
        self._miss_streak: int = 0
        self._static_streak: int = 0
        self._pending: Optional[tuple[int, float, float, float]] = None
        self._last_good: Optional[tuple[int, float, float]] = None
        self._last_frame_idx: int = -999
        self._prev_gray_small: Optional[np.ndarray] = None
        self._cached_pitch_mask: Optional[np.ndarray] = None
        self._banned_spots: list[list[float]] = []
        self.last_stats: dict[str, int] = {}

    @property
    def is_available(self) -> bool:
        if self._prim_model is not None or self._bak_model is not None:
            return True
        p_ok = self.primary_weights is not None and self.primary_weights.is_file()
        b_ok = self.backup_weights is not None and self.backup_weights.is_file()
        return p_ok or b_ok

    @property
    def has_dual_models(self) -> bool:
        return self._prim_model is not None and self._bak_model is not None

    def reset_state(self) -> None:
        self._kf = ConstantVelocityKalman()
        self._state = "LOST"
        self._miss_streak = 0
        self._static_streak = 0
        self._pending = None
        self._last_good = None
        self._last_frame_idx = -999
        self._prev_gray_small = None
        self._cached_pitch_mask = None
        self._banned_spots = []

    @staticmethod
    def _find_ball_cls(model: Any) -> Optional[int]:
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            for k, v in names.items():
                if "ball" in str(v).lower():
                    return int(k)
            if len(names) == 1:
                return int(next(iter(names.keys())))
        return None

    def _load(self) -> None:
        if self._loaded:
            return
        from ultralytics import YOLO
        import torch

        if self.device == "auto":
            cuda_ok = torch.cuda.is_available()
            self._resolved_device = "0" if cuda_ok else "cpu"
            self._use_half = bool(cuda_ok)
        else:
            self._resolved_device = self.device
            self._use_half = "cuda" in self.device or self.device.isdigit()

        if self.primary_weights is not None and self.primary_weights.is_file():
            self._prim_model = YOLO(str(self.primary_weights))
            self._prim_ball_cls = self._find_ball_cls(self._prim_model)

        if self.backup_weights is not None and self.backup_weights.is_file():
            self._bak_model = YOLO(str(self.backup_weights))
            self._bak_ball_cls = self._find_ball_cls(self._bak_model)

        # Promote backup -> primary cleanly if only one specialist weight is present on disk
        if self._prim_model is None and self._bak_model is not None:
            self._prim_model = self._bak_model
            self._prim_ball_cls = self._bak_ball_cls
            self._bak_model = None
            self._bak_ball_cls = None

        self._loaded = True

    def _is_banned(self, x: float, y: float, w: int) -> bool:
        rad = (w / 1920.0) * 32.0
        return any(math.hypot(x - bx, y - by) <= rad for bx, by, _ in self._banned_spots)

    def _resolve_pitch_mask(
        self,
        im: np.ndarray,
        f_global: int,
        f_local: int,
        step_idx: int,
        frame_homographies: Optional[dict[int, np.ndarray]],
    ) -> np.ndarray:
        h, w = im.shape[:2]
        if frame_homographies:
            H = frame_homographies.get(f_global)
            if H is None:
                H = frame_homographies.get(f_local)
            if H is not None:
                hmask = build_homography_pitch_mask(H, w, h)
                if hmask is not None:
                    self._cached_pitch_mask = hmask
                    return hmask
        if self._cached_pitch_mask is None or self._cached_pitch_mask.shape[:2] != (h, w) or (step_idx % 25 == 0):
            self._cached_pitch_mask = build_pitch_mask(
                im,
                top_air_pad=int(round(h * 0.045)),
                bot_pad=max(4, int(round(h * 0.008))),
            )
        return self._cached_pitch_mask

    def detect(
        self,
        frames: Iterable[tuple[int, np.ndarray]],
        *,
        frame_homographies: Optional[dict[int, np.ndarray]] = None,
        frame_offset: int = 0,
    ) -> pd.DataFrame:
        """Run 2-stage native 1:1 ROI + tiled ball detection across ordered `(frame_idx, BGR_img)` frames."""
        frame_list = list(frames)
        if not frame_list:
            self.last_stats = {"total_frames": 0, "detected_frames": 0, "roi_fast": 0, "roi_dual": 0, "global_tiled": 0, "heartbeat_escapes": 0}
            return pd.DataFrame(columns=DET_COLUMNS)

        self._load()
        if self._prim_model is None:
            return pd.DataFrame(columns=DET_COLUMNS)

        rows: list[tuple[Any, ...]] = []
        n_roi_fast = n_roi_dual = n_global = n_heartbeat_escapes = n_detected = 0

        for step_idx, (f_local_raw, im) in enumerate(frame_list):
            f_local = int(f_local_raw)
            f_global = f_local + int(frame_offset)
            h, w = im.shape[:2]
            scale_w = w / 1920.0
            max_box_px = max(32.0, w * 0.032)
            roi_sz = min(self.roi_size, (min(w, h) // 32) * 32)
            roi_big = min(self.roi_expanded_size, (min(w, h) // 32) * 32)
            roi_sz = max(256, roi_sz)
            roi_big = max(roi_sz, roi_big)

            # Reset Kalman state cleanly on new clip, backwards jump, or wide sampling gap (>45 frames)
            if self._last_frame_idx != -999 and (f_global <= self._last_frame_idx or (f_global - self._last_frame_idx) > 45):
                self.reset_state()

            dt_steps = 1.0 if self._last_frame_idx == -999 else float(max(1, f_global - self._last_frame_idx))
            self._last_frame_idx = f_global

            # Fast global camera pan estimation (~0.5ms on 320x180)
            gray_sm = cv2.cvtColor(cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            dx_cam = dy_cam = 0.0
            if self._prev_gray_small is not None and dt_steps <= 4.0:
                try:
                    (sx_c, sy_c), resp = cv2.phaseCorrelate(np.float32(self._prev_gray_small), np.float32(gray_sm))
                    if resp > 0.12 and abs(sx_c) < 30.0 and abs(sy_c) < 18.0:
                        dx_cam = sx_c * (w / 320.0)
                        dy_cam = sy_c * (h / 180.0)
                except Exception:
                    pass
            self._prev_gray_small = gray_sm

            if self._banned_spots:
                self._banned_spots = [
                    [bx + dx_cam, by + dy_cam, ttl - dt_steps]
                    for bx, by, ttl in self._banned_spots
                    if ttl > dt_steps
                ]

            pitch_mask = self._resolve_pitch_mask(im, f_global, f_local, step_idx, frame_homographies)

            pred_x = pred_y = pred_vx = pred_vy = 0.0
            speed_px = 0.0
            if self._state in ("LOCKED", "COASTING") and self._kf.initialized:
                pred_x, pred_y, pred_vx, pred_vy = self._kf.predict(dt_steps=dt_steps)
                pred_x = max(0.0, min(w - 1.0, pred_x))
                pred_y = max(0.0, min(h - 1.0, pred_y))
                speed_px = math.hypot(pred_vx, pred_vy) * dt_steps

            chosen: Optional[tuple[float, float, float, float]] = None  # (cx, cy, conf, radius)
            escaped_this_frame = False

            # ---------------- STAGE B: NATIVE 1:1 DYNAMIC ROI ZOOM ----------------
            if self._state in ("LOCKED", "COASTING"):
                cur_sz = roi_sz if self._miss_streak <= 1 else roi_big
                half = cur_sz // 2
                x0 = int(max(0, min(w - cur_sz, round(pred_x) - half)))
                y0 = int(max(0, min(h - cur_sz, round(pred_y) - half)))
                crop = im[y0 : y0 + cur_sz, x0 : x0 + cur_sz]

                gate_px = scale_w * (62.0 * min(dt_steps, 3.0) + 1.45 * speed_px + 38.0 * self._miss_streak)

                c_prim = [
                    c
                    for c in _extract_yolo_ball_candidates(
                        self._prim_model,
                        [crop],
                        [(x0, y0)],
                        imgsz=cur_sz,
                        conf_min=0.12,
                        max_box_px=max_box_px,
                        device=self._resolved_device,
                        use_half=self._use_half,
                        pitch_mask=pitch_mask,
                        ball_class_id=self._prim_ball_cls,
                    )
                    if not self._is_banned(c[0], c[1], w)
                ]
                in_gate_p = [
                    (cx, cy, cf, r, math.hypot(cx - pred_x, cy - pred_y))
                    for (cx, cy, cf, r) in c_prim
                    if math.hypot(cx - pred_x, cy - pred_y) <= gate_px
                ]
                in_gate_p.sort(key=lambda z: (z[2] - 0.0025 * z[4]), reverse=True)

                if in_gate_p and in_gate_p[0][2] >= self.primary_conf_fast and (self._static_streak < 12 or not self.has_dual_models):
                    cx, cy, cf, rad, _ = in_gate_p[0]
                    chosen = (cx, cy, cf, rad)
                    n_roi_fast += 1
                elif self.has_dual_models:
                    c_bak = [
                        c
                        for c in _extract_yolo_ball_candidates(
                            self._bak_model,
                            [crop],
                            [(x0, y0)],
                            imgsz=cur_sz,
                            conf_min=0.18,
                            max_box_px=max_box_px,
                            device=self._resolved_device,
                            use_half=self._use_half,
                            pitch_mask=pitch_mask,
                            ball_class_id=self._bak_ball_cls,
                        )
                        if not self._is_banned(c[0], c[1], w)
                    ]
                    fused = fuse_ball_candidates(c_prim, c_bak, agree_px=22.0)
                    in_gate_f = [
                        (cx, cy, sc, rad, na, math.hypot(cx - pred_x, cy - pred_y))
                        for (cx, cy, sc, rad, na) in fused
                        if math.hypot(cx - pred_x, cy - pred_y) <= gate_px
                    ]
                    in_gate_f.sort(key=lambda z: (z[2] - 0.002 * z[5]), reverse=True)
                    n_roi_dual += 1
                    if in_gate_f and (in_gate_f[0][4] >= 2 or (self._static_streak < 12 and in_gate_f[0][2] >= 0.22)):
                        cx, cy, sc, rad, _, _ = in_gate_f[0]
                        chosen = (cx, cy, min(0.99, sc), rad)
                elif in_gate_p and in_gate_p[0][2] >= 0.20:
                    cx, cy, cf, rad, _ = in_gate_p[0]
                    chosen = (cx, cy, cf, rad)
                    n_roi_fast += 1

            # ---------------- STATIC-LOCK ESCAPE HEARTBEAT ----------------
            H_cur = None
            if frame_homographies:
                H_cur = frame_homographies.get(f_global)
                if H_cur is None:
                    H_cur = frame_homographies.get(f_local)
            in_goal_net_zone = bool(chosen is not None and _is_goal_net_3d_zone(chosen[0], chosen[1], H_cur))
            hb_start = 8 if in_goal_net_zone else 16
            hb_step = 8 if in_goal_net_zone else 12
            if chosen is not None and self._static_streak >= hb_start and ((self._static_streak - hb_start) % hb_step == 0):
                cur_tiles = make_native_tiles(w, h, pitch_mask)
                crops = [im[ty0:ty1, tx0:tx1] for (tx0, ty0, tx1, ty1) in cur_tiles]
                origins = [(tx0, ty0) for (tx0, ty0, _, _) in cur_tiles]
                c_p = [
                    c
                    for c in _extract_yolo_ball_candidates(
                        self._prim_model,
                        crops,
                        origins,
                        imgsz=672,
                        conf_min=0.20,
                        max_box_px=max_box_px,
                        device=self._resolved_device,
                        use_half=self._use_half,
                        pitch_mask=pitch_mask,
                        ball_class_id=self._prim_ball_cls,
                    )
                    if not self._is_banned(c[0], c[1], w)
                ]
                c_b = (
                    [
                        c
                        for c in _extract_yolo_ball_candidates(
                            self._bak_model,
                            crops,
                            origins,
                            imgsz=672,
                            conf_min=0.25,
                            max_box_px=max_box_px,
                            device=self._resolved_device,
                            use_half=self._use_half,
                            pitch_mask=pitch_mask,
                            ball_class_id=self._bak_ball_cls,
                        )
                        if not self._is_banned(c[0], c[1], w)
                    ]
                    if self.has_dual_models
                    else []
                )
                fused_hb = fuse_ball_candidates(c_p, c_b, agree_px=22.0) if self.has_dual_models else [(c[0], c[1], c[2], c[3], 2 if c[2] >= 0.55 else 1) for c in c_p]
                alt = [
                    c
                    for c in fused_hb
                    if math.hypot(c[0] - chosen[0], c[1] - chosen[1]) > scale_w * 140.0 and c[4] >= 2
                ]
                if alt:
                    self._banned_spots.append([chosen[0], chosen[1], 180.0])
                    ax, ay, asc, arad, _ = alt[0]
                    chosen = (ax, ay, min(0.99, asc), arad)
                    self._kf.reset(ax, ay, 0.0, 0.0)
                    self._static_streak = 0
                    n_heartbeat_escapes += 1
                    escaped_this_frame = True

            # ---------------- STAGE A: GLOBAL NATIVE 1:1 TILED SEARCH ----------------
            need_global = (chosen is None) and (self._state == "LOST" or self._miss_streak >= 2)
            if need_global:
                n_global += 1
                cur_tiles = make_native_tiles(w, h, pitch_mask)
                crops = [im[ty0:ty1, tx0:tx1] for (tx0, ty0, tx1, ty1) in cur_tiles]
                origins = [(tx0, ty0) for (tx0, ty0, _, _) in cur_tiles]
                c_prim = [
                    c
                    for c in _extract_yolo_ball_candidates(
                        self._prim_model,
                        crops,
                        origins,
                        imgsz=672,
                        conf_min=0.16,
                        max_box_px=max_box_px,
                        device=self._resolved_device,
                        use_half=self._use_half,
                        pitch_mask=pitch_mask,
                        ball_class_id=self._prim_ball_cls,
                    )
                    if not self._is_banned(c[0], c[1], w)
                ]
                c_bak = (
                    [
                        c
                        for c in _extract_yolo_ball_candidates(
                            self._bak_model,
                            crops,
                            origins,
                            imgsz=672,
                            conf_min=0.22,
                            max_box_px=max_box_px,
                            device=self._resolved_device,
                            use_half=self._use_half,
                            pitch_mask=pitch_mask,
                            ball_class_id=self._bak_ball_cls,
                        )
                        if not self._is_banned(c[0], c[1], w)
                    ]
                    if self.has_dual_models
                    else []
                )
                fused = (
                    fuse_ball_candidates(c_prim, c_bak, agree_px=22.0)
                    if self.has_dual_models
                    else [(c[0], c[1], c[2], c[3], 2 if c[2] >= 0.45 else 1) for c in c_prim]
                )

                best_g: Optional[tuple[float, float, float, float, float, int]] = None
                for cx, cy, sc, rad, na in fused:
                    dist_pen = 0.0
                    if self._last_good is not None and 0 < (f_global - self._last_good[0]) <= 38:
                        dt_g = max(1, f_global - self._last_good[0])
                        d_last = math.hypot(cx - self._last_good[1], cy - self._last_good[2])
                        max_reach = scale_w * (120.0 + 75.0 * dt_g)
                        if d_last > max_reach and na < 2:
                            continue
                        dist_pen = 0.0003 * d_last
                    rank_sc = sc + (0.35 if na >= 2 else 0.0) - dist_pen
                    if best_g is None or rank_sc > best_g[0]:
                        best_g = (rank_sc, cx, cy, min(0.99, sc), rad, na)

                if best_g is not None:
                    _, cx, cy, sc, rad, na = best_g
                    near_prev = (
                        self._last_good is not None
                        and 0 < (f_global - self._last_good[0]) <= 10
                        and math.hypot(cx - self._last_good[1], cy - self._last_good[2]) <= scale_w * 280.0
                    )
                    # Sparse single-frame benchmark (len == 1 or non-consecutive jumps): accept high-conf directly
                    is_sparse_probe = (len(frame_list) <= 12 and dt_steps > 10.0)
                    if na >= 2 or near_prev or (is_sparse_probe and sc >= 0.25):
                        chosen = (cx, cy, sc, rad)
                        self._pending = None
                    elif (
                        self._pending is not None
                        and 0 < (f_global - self._pending[0]) <= max(2, int(round(dt_steps * 2.0)))
                        and math.hypot(cx - self._pending[1], cy - self._pending[2]) <= scale_w * 140.0 * min(dt_steps, 3.0)
                    ):
                        chosen = (cx, cy, sc, rad)
                        self._pending = None
                    elif sc >= 0.40:
                        self._pending = (f_global, cx, cy, sc)

            # ---------------- UPDATE KALMAN & EMIT PURE OBSERVATION ----------------
            if chosen is not None:
                cx, cy, cf, rad = chosen
                if self._last_good is not None and 0 < (f_global - self._last_good[0]) <= max(2, int(round(dt_steps * 2.0))):
                    rel_move = math.hypot((cx - self._last_good[1]) - dx_cam, (cy - self._last_good[2]) - dy_cam)
                    if rel_move < scale_w * 4.0:
                        self._static_streak += 1
                    else:
                        self._static_streak = 0
                else:
                    self._static_streak = 0

                if escaped_this_frame:
                    pass  # Kalman already cleanly reset to escaped ball coordinates
                elif self._state == "LOST" or not self._kf.initialized or self._miss_streak >= 4:
                    vx0 = vy0 = 0.0
                    if self._last_good is not None and 1 <= (f_global - self._last_good[0]) <= 4:
                        dt_v = float(f_global - self._last_good[0])
                        vx0 = (cx - self._last_good[1]) / dt_v
                        vy0 = (cy - self._last_good[2]) / dt_v
                    self._kf.reset(cx, cy, vx0, vy0)
                else:
                    self._kf.correct(cx, cy)

                self._state = "LOCKED"
                self._miss_streak = 0
                self._last_good = (f_global, cx, cy)
                n_detected += 1
                rows.append((f_local, cx - rad, cy - rad, cx + rad, cy + rad, float(cf), "ball"))
            else:
                self._miss_streak += 1
                self._static_streak = 0
                if self._state in ("LOCKED", "COASTING") and self._miss_streak <= 5:
                    self._state = "COASTING"
                else:
                    self._state = "LOST"

        self.last_stats = {
            "total_frames": len(frame_list),
            "detected_frames": n_detected,
            "roi_fast": n_roi_fast,
            "roi_dual": n_roi_dual,
            "global_tiled": n_global,
            "heartbeat_escapes": n_heartbeat_escapes,
        }
        return pd.DataFrame(rows, columns=DET_COLUMNS)

    def release(self) -> None:
        self._prim_model = None
        self._bak_model = None
        self._loaded = False
        self.reset_state()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
