"""Lightweight appearance descriptors (HSV/LAB), EMA updates & camera-motion compensation (CMC)."""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _grass_mask(bgr: np.ndarray) -> np.ndarray:
    """Fast HSV pitch green mask (255=grass, 0=foreground/jersey/skin)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([30, 35, 30], dtype=np.uint8), np.array([92, 255, 255], dtype=np.uint8))


def _sample_torso_lab(im: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Optional[np.ndarray]:
    h, w = im.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx1, cx2 = max(0, int(x1 + 0.24 * bw)), min(w, int(np.ceil(x2 - 0.24 * bw)))
    cy1, cy2 = max(0, int(y1 + 0.20 * bh)), min(h, int(np.ceil(y1 + 0.52 * bh)))
    crop = im[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    keep = _grass_mask(crop) == 0
    # If >=35% of central torso is non-green, exclude grass fringe; otherwise the jersey itself is green/lime!
    if float(keep.mean()) >= 0.35 and int(keep.sum()) >= 4:
        return np.median(lab[keep], axis=0)
    # Central 60% of torso crop is pure jersey fabric (safe for green/neon-lime kits!)
    ch, cw = crop.shape[:2]
    inner = lab[max(0, ch // 5) : max(1, ch - ch // 5), max(0, cw // 5) : max(1, cw - cw // 5)]
    if inner.size == 0:
        inner = lab
    return np.median(inner.reshape(-1, 3), axis=0)


def _zone_hsv_hist(im: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[np.ndarray]:
    h, w = im.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c <= x1c or y2c <= y1c:
        return None
    crop = im[y1c:y2c, x1c:x2c]
    if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 3:
        return None
    mask = (_grass_mask(crop) == 0).astype(np.uint8) * 255
    if int(np.count_nonzero(mask)) < 4:
        mask = None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, [12, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return (hist / norm) if norm > 1e-6 else None


def extract_reid_descriptor(im: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Optional[dict[str, Any]]:
    """Extract 5-Zone Visual Appearance Descriptor (Head + Torso + Shorts + Boots + Geometry)."""
    h, w = im.shape[:2]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if bw < 6.0 or bh < 12.0:
        return None

    head_h = _zone_hsv_hist(im, int(x1 + 0.25 * bw), int(y1), int(x2 - 0.25 * bw), int(y1 + 0.20 * bh))
    torso_h = _zone_hsv_hist(im, int(x1 + 0.18 * bw), int(y1 + 0.18 * bh), int(x2 - 0.18 * bw), int(y1 + 0.54 * bh))
    shorts_h = _zone_hsv_hist(im, int(x1 + 0.16 * bw), int(y1 + 0.54 * bh), int(x2 - 0.16 * bw), int(y1 + 0.78 * bh))
    boots_h = _zone_hsv_hist(im, int(x1 + 0.12 * bw), int(y1 + 0.78 * bh), int(x2 - 0.12 * bw), int(y2))
    lower_h = _zone_hsv_hist(im, int(x1 + 0.15 * bw), int(y1 + 0.54 * bh), int(x2 - 0.15 * bw), int(y2))
    torso_lab = _sample_torso_lab(im, x1, y1, x2, y2)
    if torso_h is None and torso_lab is None:
        return None

    return {
        "head_hist": head_h,
        "torso_hist": torso_h,
        "shorts_hist": shorts_h,
        "boots_hist": boots_h,
        "lower_hist": lower_h,
        "torso_lab": torso_lab,
        "aspect": float(bw / bh),
        "rel_h": float(bh / max(1.0, float(h))),
        "norm_cx": float(((x1 + x2) * 0.5) / max(1.0, float(w))),
        "norm_cy": float(((y1 + y2) * 0.5) / max(1.0, float(h))),
    }


def merge_reid_ema(old: Optional[dict[str, Any]], new: Optional[dict[str, Any]], alpha: float = 0.20) -> Optional[dict[str, Any]]:
    if new is None:
        return old
    if old is None:
        return dict(new)
    out = dict(old)
    for k in ("head_hist", "torso_hist", "shorts_hist", "boots_hist", "lower_hist"):
        ov, nv = old.get(k), new.get(k)
        if ov is not None and nv is not None:
            blended = (1.0 - alpha) * ov + alpha * nv
            nrm = float(np.linalg.norm(blended))
            out[k] = (blended / nrm) if nrm > 1e-6 else blended
        elif nv is not None:
            out[k] = nv
    if old.get("torso_lab") is not None and new.get("torso_lab") is not None:
        out["torso_lab"] = (1.0 - alpha) * old["torso_lab"] + alpha * new["torso_lab"]
    elif new.get("torso_lab") is not None:
        out["torso_lab"] = new["torso_lab"]
    for sk in ("aspect", "rel_h", "norm_cx", "norm_cy"):
        out[sk] = (1.0 - alpha) * float(old.get(sk, new[sk])) + alpha * float(new[sk])
    return out


def reid_similarity(ref: dict[str, Any], cand: dict[str, Any]) -> float:
    """Compute weighted Multi-Zone Re-ID similarity in [0, 1] with strict same-kit LAB gate."""
    if ref.get("torso_lab") is not None and cand.get("torso_lab") is not None:
        lab_dist = float(np.linalg.norm(ref["torso_lab"] - cand["torso_lab"]))
        lab_sim = max(0.0, 1.0 - (lab_dist / 45.0))
        if lab_dist > 34.0:
            return 0.0
    else:
        lab_sim = 0.5

    def _cos(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
        if a is None or b is None:
            return None
        return float(np.clip(np.dot(a, b), 0.0, 1.0))

    s_torso = _cos(ref.get("torso_hist"), cand.get("torso_hist"))
    s_shorts = _cos(ref.get("shorts_hist"), cand.get("shorts_hist"))
    s_boots = _cos(ref.get("boots_hist"), cand.get("boots_hist"))
    s_lower = _cos(ref.get("lower_hist"), cand.get("lower_hist"))
    s_head = _cos(ref.get("head_hist"), cand.get("head_hist"))

    geom_diff = (
        abs(float(ref.get("aspect", 0.45)) - float(cand.get("aspect", 0.45))) * 1.4
        + abs(float(ref.get("rel_h", 0.12)) - float(cand.get("rel_h", 0.12))) * 2.5
    )
    s_geom = max(0.0, 1.0 - geom_diff)

    t_score = (0.55 * s_torso + 0.45 * lab_sim) if s_torso is not None else lab_sim
    sh_score = s_shorts if s_shorts is not None else (s_lower if s_lower is not None else t_score)
    bt_score = s_boots if s_boots is not None else (s_lower if s_lower is not None else t_score)
    h_score = s_head if s_head is not None else t_score

    return float(0.35 * t_score + 0.22 * sh_score + 0.15 * bt_score + 0.14 * h_score + 0.14 * s_geom)


def estimate_pitch_cmc(
    prev_im: Optional[np.ndarray],
    curr_im: Optional[np.ndarray],
    prev_boxes: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Fast pitch-masked sparse optical flow + RANSAC similarity transform (2x3) in ~3-4ms."""
    if prev_im is None or curr_im is None:
        return None
    try:
        h, w = curr_im.shape[:2]
        scale = min(1.0, 320.0 / float(max(1, w)))
        pw, ph = max(64, int(round(w * scale))), max(36, int(round(h * scale)))
        a = cv2.resize(prev_im, (pw, ph), interpolation=cv2.INTER_AREA) if scale != 1.0 else prev_im
        b = cv2.resize(curr_im, (pw, ph), interpolation=cv2.INTER_AREA) if scale != 1.0 else curr_im

        mask = cv2.dilate(_grass_mask(a), np.ones((7, 7), np.uint8))
        if prev_boxes is not None and len(prev_boxes) > 0:
            for box in prev_boxes:
                x1, y1, x2, y2 = (np.asarray(box, dtype=np.float32) * scale).astype(int)
                cv2.rectangle(mask, (max(0, x1 - 3), max(0, y1 - 3)), (x2 + 3, y2 + 3), 0, -1)

        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        pts = cv2.goodFeaturesToTrack(ga, 180, 0.01, 8, mask=mask)
        if pts is None or len(pts) < 8:
            return None
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts, None, winSize=(15, 15), maxLevel=2)
        if nxt is None:
            return None
        good = ok.ravel().astype(bool)
        if int(good.sum()) < 6:
            return None
        M, inl = cv2.estimateAffinePartial2D(
            pts[good] / scale,
            nxt[good] / scale,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0 / scale,
        )
        if M is None or inl is None or int(inl.sum()) < 6 or not np.isfinite(M).all():
            return None
        return M
    except Exception:
        return None


def warp_bytetrack_state(tracker: Any, M: Optional[np.ndarray]) -> None:
    """Shift ByteTrack Kalman track centers AND velocities by camera transform M (2x3) prior to IoU matching.

    Rejects outlier optical-flow matrices (excessive pan or zoom jump) and transforms the velocity
    components `mean[4:6]` using only the linear 2x2 submatrix so predicted boxes stay aligned with
    the camera pan (fixing YOLO target drops caused by warping position alone).
    """
    if M is None or tracker is None:
        return
    a00, a01, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    a10, a11, ty = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    scale = float(np.hypot(a00, a10))
    if not (0.90 <= scale <= 1.12) or float(np.hypot(tx, ty)) > 90.0:
        return
    for pool in (getattr(tracker, "tracked_tracks", ()), getattr(tracker, "lost_tracks", ())):
        for tr in pool:
            mean = getattr(tr, "mean", None)
            if mean is not None and len(mean) >= 4:
                cx, cy = float(mean[0]), float(mean[1])
                mean[0] = a00 * cx + a01 * cy + tx
                mean[1] = a10 * cx + a11 * cy + ty
                if len(mean) >= 6:
                    vx, vy = float(mean[4]), float(mean[5])
                    mean[4] = a00 * vx + a01 * vy
                    mean[5] = a10 * vx + a11 * vy
                mean[3] = float(mean[3]) * scale


def estimate_camera_shift_px(prev_im: Optional[np.ndarray], curr_im: Optional[np.ndarray]) -> tuple[float, float]:
    """Estimate fast global camera pan (dx, dy in source image px) in <0.5ms using 192x108 phase correlation."""
    if prev_im is None or curr_im is None:
        return 0.0, 0.0
    try:
        h, w = curr_im.shape[:2]
        pw, ph = 192, max(64, int(round(192 * h / max(1, w))))
        g1 = cv2.cvtColor(cv2.resize(prev_im, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(cv2.resize(curr_im, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        win = cv2.createHanningWindow((pw, ph), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(g1, g2, win)
        if resp < 0.16:
            return 0.0, 0.0
        # OpenCV phaseCorrelate shift of g2 relative to g1 -> feature movement in image coordinates is -sx, -sy
        dx = float(-sx * (w / float(pw)))
        dy = float(-sy * (h / float(ph)))
        if abs(dx) > w * 0.35 or abs(dy) > h * 0.35:
            return 0.0, 0.0
        return dx, dy
    except Exception:
        return 0.0, 0.0
