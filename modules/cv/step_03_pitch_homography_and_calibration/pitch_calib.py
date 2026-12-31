"""Automatic 32-keypoint broadcast pitch calibration and metric ground-plane kinematics."""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

from backend.app.core.config import settings
from modules.cv.services.native_ball_tracker import _yolo_fp16_kwarg

if str(settings.pitch_replay_dir / "src") not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir / "src"))

from pitch_replay.extract.auto_pitch import roboflow_pitch_coords_32
from pitch_replay.extract.homography import CalibrationError, fit_homography, project, visible_polygon
from pitch_replay.tracking import Segment

logger = logging.getLogger(__name__)

SPRINT_THRESHOLD_MPS = 7.0
MAX_PLAYER_SPEED_MPS = 10.5  # 37.8 km/h physiological football ceiling (eliminates 40+ km/h artifacts)


def _fast_pitch_homography_step(
    previous: np.ndarray,
    current: np.ndarray,
    boxes: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Fast 480px pitch-masked PyrLK + RANSAC homography step (~4-6x faster than 960px 800-pt flow)."""
    h, w = previous.shape[:2]
    scale = min(1.0, 480.0 / float(max(1, w)))
    a = cv2.resize(previous, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else previous
    b = cv2.resize(current, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA) if scale != 1.0 else current
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([25, 35, 25], dtype=np.uint8), np.array([95, 255, 255], dtype=np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    # Exclude top/bottom broadcast TV scorebug strips from optical-flow features when mid-pitch grass is ample
    mh = mask.shape[0]
    inner_grass = int(np.count_nonzero(mask[int(mh * 0.12) : int(mh * 0.84), :]))
    if inner_grass >= 800:
        mask[: int(mh * 0.10), :] = 0
        mask[int(mh * 0.84) :, :] = 0
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            x1, y1, x2, y2 = (np.asarray(box, dtype=np.float32) * scale).astype(int)
            cv2.rectangle(mask, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), 0, -1)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(ga, 240, 0.008, 8, mask=mask)
    if pts is None or len(pts) < 8:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts, None, winSize=(19, 19), maxLevel=2)
    if nxt is None:
        return None
    good = ok.ravel().astype(bool)
    if int(good.sum()) < 8:
        return None
    A, inliers = cv2.findHomography(pts[good] / scale, nxt[good] / scale, cv2.RANSAC, 3.0 / scale)
    if A is None or inliers is None or int(inliers.sum()) < 8 or not np.isfinite(A).all() or abs(np.linalg.det(A)) < 1e-9:
        return None
    return A / A[2, 2]


class AutoPitchCalibrator:
    """Automatic Roboflow 32-keypoint + Optical-Flow Homography calibration for broadcast chunks."""

    def __init__(
        self,
        weights_path: Path,
        *,
        anchor_interval_sec: float = 0.5,
        min_conf: float = 0.48,
        max_loocv_m: float = 2.8,
        batch_size: int = 8,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.anchor_interval_sec = anchor_interval_sec
        self.min_conf = min_conf
        self.max_loocv_m = max_loocv_m
        self.batch_size = max(1, int(batch_size))
        self._model: Any = None
        self._device: str = "cpu"
        self._use_half: bool = False
        self._unavailable: bool = not self.weights_path.is_file()

    @property
    def is_available(self) -> bool:
        return not self._unavailable

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        if self._unavailable:
            return None
        try:
            import torch
            from ultralytics import YOLO

            cuda_ok = bool(torch.cuda.is_available())
            self._device = "0" if cuda_ok else "cpu"
            self._use_half = cuda_ok
            self._model = YOLO(str(self.weights_path))
            return self._model
        except Exception as exc:
            logger.warning("AutoPitchCalibrator disabled (%s)", exc)
            self._unavailable = True
            return None

    def release(self) -> None:
        self._model = None
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def calibrate_chunk(
        self,
        *,
        usable_frames: list[tuple[int, np.ndarray]],
        segments: list[Segment],
        tracks_chunk: pd.DataFrame,
        eff_fps: float,
        frame_offset: int,
        pitch_length: float = 105.0,
        pitch_width: float = 68.0,
    ) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
        """Compute validated H_image_to_pitch per global frame in chunk without crossing cuts."""
        diag: dict[str, Any] = {
            "active": False,
            "valid_frames": 0,
            "total_usable_frames": len(usable_frames),
            "coverage_pct": 0.0,
            "median_loocv_m": None,
        }
        model = self._ensure_loaded()
        if model is None or not usable_frames or not segments:
            return {}, diag

        coords_32 = roboflow_pitch_coords_32(pitch_length, pitch_width)
        frame_img_map = {lf: im for lf, im in usable_frames}
        im_h, im_w = usable_frames[0][1].shape[:2]
        ransac_px = max(4.5, 10.0 * (float(im_w) / 1920.0))

        # Pick evenly spaced anchor frames (~2 Hz) within each usable segment
        step = max(1, int(round(eff_fps * self.anchor_interval_sec)))
        anchor_lfs: list[int] = []
        seg_frames_map: list[list[int]] = []
        for s in segments:
            if not s.usable:
                continue
            s_lfs = [lf for lf, _ in usable_frames if s.start_frame <= lf <= s.end_frame]
            if not s_lfs:
                continue
            seg_frames_map.append(s_lfs)
            picks = list(s_lfs[::step])
            if s_lfs[-1] not in picks:
                picks.append(s_lfs[-1])
            anchor_lfs.extend(picks)

        if not anchor_lfs:
            return {}, diag

        anchor_lfs = sorted(set(anchor_lfs))
        anchor_H: dict[int, np.ndarray] = {}
        loocv_errs: list[float] = []

        # Batched keypoint detection on GPU only for ~2 Hz anchor frames
        for i in range(0, len(anchor_lfs), self.batch_size):
            batch_lfs = anchor_lfs[i : i + self.batch_size]
            imgs = [frame_img_map[lf] for lf in batch_lfs]
            preds = model.predict(
                imgs,
                device=self._device,
                verbose=False,
                **_yolo_fp16_kwarg(self._use_half),
            )
            for lf, pred in zip(batch_lfs, preds):
                kp = getattr(pred, "keypoints", None)
                if kp is None or len(kp.xy) == 0:
                    continue
                xy = kp.xy[0].detach().cpu().numpy()
                cf = kp.conf[0].detach().cpu().numpy()
                if len(xy) != 32:
                    continue
                good = cf >= self.min_conf
                if int(good.sum()) < 4:
                    continue
                try:
                    # Roboflow 32-keypoint detections on broadcast TV (scorebugs/smoke/lens curve) routinely yield
                    # 6–10 crisp inliers out of 12–15 landmarks (45–67%). Use inlier-consensus RANSAC while keeping
                    # area + cross-anchor consistency guards strict.
                    auto_ransac_px = max(ransac_px, 14.0 * (float(im_w) / 1920.0))
                    fit = fit_homography(
                        xy[good],
                        coords_32[good],
                        ransac_px=auto_ransac_px,
                        min_inlier_fraction=0.45,
                        inlier_consensus=True,
                    )
                    if not np.isnan(fit.residual_m) and fit.residual_m > self.max_loocv_m:
                        continue
                    if fit.n_inliers < 5:
                        continue
                    poly = visible_polygon(fit.H, im_w, im_h, pitch_length, pitch_width)
                    if poly is None or len(poly) < 3:
                        continue
                    # Reject degenerate / ultra-compressed homographies (< 220 m^2 visible pitch area)
                    poly_arr = np.asarray(poly, dtype=np.float32)
                    if float(cv2.contourArea(poly_arr)) < 220.0:
                        continue
                    anchor_H[lf] = fit.H
                    if np.isfinite(fit.residual_m):
                        loocv_errs.append(float(fit.residual_m))
                except CalibrationError:
                    continue

        if not anchor_H:
            return {}, diag

        # Cross-anchor consistency guard: reject wild flipped/snapped anchor homographies whose
        # projected image-center jumps impossibly far (> 32 m/s) relative to median neighboring anchors!
        img_center = np.array([[im_w * 0.5, im_h * 0.5]], dtype=np.float64)
        anchor_centers: dict[int, np.ndarray] = {}
        for lf_a, Ha in anchor_H.items():
            try:
                pc = project(Ha, img_center)[0]
                if np.isfinite(pc).all() and abs(pc[0]) <= pitch_length * 0.65 and abs(pc[1]) <= pitch_width * 0.65:
                    anchor_centers[lf_a] = pc
            except Exception:
                continue
        if len(anchor_centers) >= 4:
            sorted_a = sorted(anchor_centers.keys())
            kept_H: dict[int, np.ndarray] = {}
            for idx_a, lf_a in enumerate(sorted_a):
                nbr_pts = []
                for j_a in range(max(0, idx_a - 2), min(len(sorted_a), idx_a + 3)):
                    if j_a == idx_a:
                        continue
                    lf_b = sorted_a[j_a]
                    dt_ab = abs(lf_b - lf_a) / max(1.0, eff_fps)
                    if dt_ab <= 2.5:
                        nbr_pts.append(anchor_centers[lf_b])
                if len(nbr_pts) >= 2:
                    med_xy = np.median(np.vstack(nbr_pts), axis=0)
                    jump_m = float(np.linalg.norm(anchor_centers[lf_a] - med_xy))
                    if jump_m > 18.0:
                        continue
                kept_H[lf_a] = anchor_H[lf_a]
            if kept_H:
                anchor_H = kept_H

        # Propagate H bidirectionally between adjacent valid anchors inside the SAME usable segment
        # to eliminate 0.5s anchor step-jump discontinuities in speed & distance.
        boxes_by_gf = (
            {int(gf): g[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32) for gf, g in tracks_chunk.groupby("frame")}
            if not tracks_chunk.empty
            else {}
        )
        global_H: dict[int, np.ndarray] = {}
        max_bridge_s = 5.5

        for s_lfs in seg_frames_map:
            seg_anchors = [lf for lf in s_lfs if lf in anchor_H]
            if not seg_anchors:
                continue

            # Forward propagation from each valid anchor
            fwd_H: dict[int, tuple[np.ndarray, int]] = {}
            H_curr: Optional[np.ndarray] = None
            prev_lf: Optional[int] = None
            last_anchor: Optional[int] = None
            for lf in s_lfs:
                if lf in anchor_H:
                    H_curr = anchor_H[lf]
                    prev_lf = lf
                    last_anchor = lf
                    fwd_H[lf] = (H_curr, lf)
                    continue
                if H_curr is not None and prev_lf is not None and last_anchor is not None:
                    if (lf - last_anchor) / max(1.0, eff_fps) > max_bridge_s:
                        H_curr = None
                        continue
                    M = _fast_pitch_homography_step(
                        frame_img_map[prev_lf],
                        frame_img_map[lf],
                        boxes_by_gf.get(frame_offset + prev_lf),
                    )
                    if M is not None:
                        try:
                            H_next = H_curr @ np.linalg.inv(M)
                            if abs(H_next[2, 2]) > 1e-8:
                                H_next /= H_next[2, 2]
                                poly = visible_polygon(H_next, im_w, im_h, pitch_length, pitch_width)
                                if poly is not None and len(poly) >= 3:
                                    H_curr = H_next
                                    prev_lf = lf
                                    fwd_H[lf] = (H_curr, last_anchor)
                                    continue
                        except np.linalg.LinAlgError:
                            pass
                    H_curr = None

            # Backward propagation from each valid anchor for smooth two-sided blending
            bwd_H: dict[int, tuple[np.ndarray, int]] = {}
            H_curr = None
            prev_lf = None
            next_anchor: Optional[int] = None
            for lf in reversed(s_lfs):
                if lf in anchor_H:
                    H_curr = anchor_H[lf]
                    prev_lf = lf
                    next_anchor = lf
                    bwd_H[lf] = (H_curr, lf)
                    continue
                if H_curr is not None and prev_lf is not None and next_anchor is not None:
                    if (next_anchor - lf) / max(1.0, eff_fps) > max_bridge_s:
                        H_curr = None
                        continue
                    M = _fast_pitch_homography_step(
                        frame_img_map[prev_lf],
                        frame_img_map[lf],
                        boxes_by_gf.get(frame_offset + prev_lf),
                    )
                    if M is not None:
                        try:
                            H_next = H_curr @ np.linalg.inv(M)
                            if abs(H_next[2, 2]) > 1e-8:
                                H_next /= H_next[2, 2]
                                poly = visible_polygon(H_next, im_w, im_h, pitch_length, pitch_width)
                                if poly is not None and len(poly) >= 3:
                                    H_curr = H_next
                                    prev_lf = lf
                                    bwd_H[lf] = (H_curr, next_anchor)
                                    continue
                        except np.linalg.LinAlgError:
                            pass
                    H_curr = None

            for lf in s_lfs:
                if lf in anchor_H:
                    global_H[frame_offset + lf] = anchor_H[lf]
                    continue
                f_entry = fwd_H.get(lf)
                b_entry = bwd_H.get(lf)
                if f_entry is not None and b_entry is not None:
                    Hf, lf_l = f_entry
                    Hb, lf_r = b_entry
                    span = max(1, lf_r - lf_l)
                    alpha = float(np.clip((lf - lf_l) / float(span), 0.0, 1.0))
                    # Align sign before blending projective matrices
                    if float(np.sum(Hf * Hb)) < 0.0:
                        Hb = -Hb
                    H_blend = (1.0 - alpha) * Hf + alpha * Hb
                    if abs(H_blend[2, 2]) > 1e-8:
                        H_blend /= H_blend[2, 2]
                        poly = visible_polygon(H_blend, im_w, im_h, pitch_length, pitch_width)
                        if poly is not None and len(poly) >= 3:
                            global_H[frame_offset + lf] = H_blend
                            continue
                    global_H[frame_offset + lf] = Hf if alpha <= 0.5 else Hb
                elif f_entry is not None:
                    global_H[frame_offset + lf] = f_entry[0]
                elif b_entry is not None:
                    global_H[frame_offset + lf] = b_entry[0]

        diag["active"] = True
        diag["valid_frames"] = len(global_H)
        diag["coverage_pct"] = round((len(global_H) / max(1, len(usable_frames))) * 100.0, 1)
        diag["median_loocv_m"] = round(float(np.median(loocv_errs)), 3) if loocv_errs else None
        return global_H, diag


def compute_chunk_metric_kinematics(
    *,
    frame_homographies: dict[int, np.ndarray],
    tracks_chunk: pd.DataFrame,
    target_tid: int,
    fps: float,
    eff_fps: float,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Project track footpoints to pitch metres & extract physical telemetry + full pitch coordinates."""
    empty_pitch = pd.DataFrame(columns=["frame", "track_id", "x", "y", "cls"])
    summary: dict[str, Any] = {
        "valid_speed_samples": 0,
        "distance_m": 0.0,
        "top_speed_mps": 0.0,
        "sprint_count": 0,
        "heatmap_points_m": [],
    }
    if not frame_homographies or tracks_chunk.empty:
        return summary, empty_pitch

    hl, hw = pitch_length / 2.0 + 1.0, pitch_width / 2.0 + 1.0
    p_rows: list[tuple[int, int, float, float, str]] = []
    for gf, g in tracks_chunk.groupby("frame"):
        H = frame_homographies.get(int(gf))
        if H is None:
            continue
        foot_xy = np.column_stack(((g["x1"] + g["x2"]) * 0.5, g["y2"])).astype(np.float64)
        proj = project(H, foot_xy)
        for r, (xm, ym) in zip(g.itertuples(index=False), proj):
            if np.isfinite([xm, ym]).all() and abs(xm) <= hl and abs(ym) <= hw:
                p_rows.append((int(gf), int(r.track_id), float(xm), float(ym), str(r.cls)))

    if not p_rows:
        return summary, empty_pitch

    pitch_df = pd.DataFrame(p_rows, columns=["frame", "track_id", "x", "y", "cls"])
    t_sub = pitch_df[pitch_df.track_id == target_tid].sort_values("frame").copy()
    if len(t_sub) < 3:
        return summary, pitch_df

    # Reject true outlier teleports (> 16.5 m/s) using immediate-neighbor verification (never drop real sprints with minor homography jitter!)
    teleport_mps = 16.5
    max_step_gap_f = max(2, int(round((fps / max(0.5, eff_fps)) * 2.5)))
    xy = t_sub[["x", "y"]].to_numpy(dtype=np.float64)
    frames = t_sub["frame"].to_numpy(dtype=np.int64)
    keep = np.ones(len(t_sub), dtype=bool)
    for i in range(len(t_sub)):
        nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(t_sub) and 0 < abs(frames[i] - frames[j]) <= max_step_gap_f]
        if nbrs and all((math.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1]) * fps / abs(frames[i] - frames[j])) > teleport_mps for j in nbrs):
            keep[i] = False

    t_sub = t_sub.loc[keep].reset_index(drop=True)
    if len(t_sub) < 3:
        return summary, pitch_df

    # Smooth continuous coordinate runs cleanly (break across time gaps AND true teleports > 16.5 m/s)
    win = max(3, int(round(0.48 * eff_fps)))
    if win % 2 == 0:
        win += 1
    df_step = t_sub["frame"].diff().fillna(0).to_numpy(dtype=np.float64)
    dx_step = t_sub["x"].diff().fillna(0).to_numpy(dtype=np.float64)
    dy_step = t_sub["y"].diff().fillna(0).to_numpy(dtype=np.float64)
    step_dt = np.maximum(1e-3, df_step / max(1.0, fps))
    step_spd = np.hypot(dx_step, dy_step) / step_dt
    break_mask = (df_step > max_step_gap_f) | ((df_step > 0) & (step_spd > teleport_mps))
    runs = pd.Series(break_mask, index=t_sub.index).cumsum()
    t_sub["x_s"] = t_sub.groupby(runs)["x"].transform(
        lambda s: s.rolling(3, center=True, min_periods=1).median().rolling(win, center=True, min_periods=1).mean()
    )
    t_sub["y_s"] = t_sub.groupby(runs)["y"].transform(
        lambda s: s.rolling(3, center=True, min_periods=1).median().rolling(win, center=True, min_periods=1).mean()
    )

    xs = t_sub["x_s"].to_numpy(dtype=np.float64)
    ys = t_sub["y_s"].to_numpy(dtype=np.float64)
    fs = t_sub["frame"].to_numpy(dtype=np.int64)
    run_ids = runs.to_numpy(dtype=np.int64)

    # Distance: integrate smoothed steps with FPS-invariant stationary-jitter deadband (0.35 m/s = 1.26 km/h)
    # Clamp slight homography-boosted sprint steps (10.5..16.5 m/s) to physiological ceiling instead of dropping them!
    total_dist = 0.0
    for i in range(1, len(t_sub)):
        if run_ids[i] != run_ids[i - 1]:
            continue
        df_i = int(fs[i] - fs[i - 1])
        if df_i <= 0 or df_i > max_step_gap_f:
            continue
        dt = float(df_i) / max(1.0, fps)
        d = math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
        spd_step = d / dt
        if 0.35 <= spd_step <= teleport_mps:
            total_dist += min(d, MAX_PLAYER_SPEED_MPS * dt)

    # Speed & sprints: compute over ~0.35s chord window + 0.50s rolling median so 0.25s scoreboard/edge
    # bbox-emergence artifacts never create fake 35 km/h sprints, while genuine >=0.6s sprints pass intact.
    chord = max(1, int(round(0.35 * eff_fps)))
    max_chord_sec = 0.75
    raw_speeds: list[tuple[float, float]] = []  # (time_sec, speed_mps)
    for i in range(chord, len(t_sub)):
        if run_ids[i] != run_ids[i - chord]:
            continue
        df_c = int(fs[i] - fs[i - chord])
        dt_c = float(df_c) / max(1.0, fps)
        if dt_c <= 0.08 or dt_c > max_chord_sec:
            continue
        d_c = math.hypot(xs[i] - xs[i - chord], ys[i] - ys[i - chord])
        spd_c = d_c / dt_c
        if spd_c <= teleport_mps:
            raw_speeds.append((float(fs[i]) / max(1.0, fps), min(MAX_PLAYER_SPEED_MPS, spd_c)))

    if len(raw_speeds) >= 5:
        med_w = max(3, int(round(0.50 * eff_fps)))
        if med_w % 2 == 0:
            med_w += 1
        s_vals = pd.Series([v for _, v in raw_speeds]).rolling(med_w, center=True, min_periods=1).median().to_numpy()
        speeds = [(t_s, float(v_m)) for (t_s, _), v_m in zip(raw_speeds, s_vals)]
    else:
        speeds = raw_speeds

    # Count distinct sprint episodes (>= 7.0 m/s sustained for >= 0.55s, 1.0s cooldown)
    sprint_cnt = 0
    sp_start: Optional[float] = None
    last_sp_end = -999.0
    for t_s, spd in speeds:
        if spd >= SPRINT_THRESHOLD_MPS:
            if sp_start is None:
                sp_start = t_s
        elif sp_start is not None:
            if (t_s - sp_start) >= 0.55 and (sp_start - last_sp_end) >= 1.0:
                sprint_cnt += 1
                last_sp_end = t_s
            sp_start = None
    if sp_start is not None and speeds and (speeds[-1][0] - sp_start) >= 0.55 and (sp_start - last_sp_end) >= 1.0:
        sprint_cnt += 1

    # Heatmap points shifted to standard [0..105] x [0..68] UI radar coordinates
    hm_step = max(1, len(t_sub) // 60)
    hm_pts = [
        [round(float(r.x_s + pitch_length / 2.0), 2), round(float(r.y_s + pitch_width / 2.0), 2)]
        for r in t_sub.iloc[::hm_step].itertuples(index=False)
    ]

    # Use 97.5th percentile on sustained-median speeds (when >= 15 samples) to reject residual edge spikes cleanly
    spd_vals = [s for _, s in speeds]
    top_spd_val = float(np.percentile(spd_vals, 97.5)) if len(spd_vals) >= 15 else max(spd_vals, default=0.0)

    summary = {
        "valid_speed_samples": len(speeds),
        "distance_m": round(total_dist, 3),
        "top_speed_mps": round(min(MAX_PLAYER_SPEED_MPS, top_spd_val), 3),
        "sprint_count": sprint_cnt,
        "heatmap_points_m": hm_pts,
    }
    return summary, pitch_df
