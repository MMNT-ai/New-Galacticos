"""Lightweight Target Player Re-ID, 5-Second SigLIP Verification & Intra-Chunk Tracklet Stitching."""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
DEFAULT_SIGLIP_AUDIT_INTERVAL_SEC = 5.0


def _grass_mask(bgr: np.ndarray) -> np.ndarray:
    """Fast HSV pitch green mask (255=grass, 0=foreground/jersey/skin)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([30, 35, 30], dtype=np.uint8), np.array([92, 255, 255], dtype=np.uint8))


def _sample_torso_lab(im: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Optional[np.ndarray]:
    h, w = im.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx1, cx2 = max(0, int(x1 + 0.2 * bw)), min(w, int(np.ceil(x2 - 0.2 * bw)))
    cy1, cy2 = max(0, int(y1 + 0.18 * bh)), min(h, int(np.ceil(y1 + 0.55 * bh)))
    crop = im[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    keep = _grass_mask(crop) == 0
    if int(keep.sum()) < 2:
        return None
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return np.median(lab[keep], axis=0)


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
    """Shift ByteTrack Kalman track centers by camera transform M (2x3) prior to IoU matching."""
    if M is None or tracker is None:
        return
    a00, a01, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    a10, a11, ty = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    scale = float(np.hypot(a00, a10))
    for pool in (getattr(tracker, "tracked_tracks", ()), getattr(tracker, "lost_tracks", ())):
        for tr in pool:
            mean = getattr(tr, "mean", None)
            if mean is not None and len(mean) >= 4:
                cx, cy = float(mean[0]), float(mean[1])
                mean[0] = a00 * cx + a01 * cy + tx
                mean[1] = a10 * cx + a11 * cy + ty
                if 0.75 <= scale <= 1.35:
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


def _letterbox_crop_rgb(im: np.ndarray, box: tuple[float, float, float, float], size: int = 224) -> Optional[np.ndarray]:
    """Extract aspect-ratio-preserving 224x224 RGB player crop padded on neutral gray."""
    h, w = im.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 6.0 or bh < 12.0:
        return None
    pad_x, pad_y = bw * 0.08, bh * 0.05
    ix1, iy1 = max(0, int(round(x1 - pad_x))), max(0, int(round(y1 - pad_y)))
    ix2, iy2 = min(w, int(round(x2 + pad_x))), min(h, int(round(y2 + pad_y)))
    crop = im[iy1:iy2, ix1:ix2]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    ch, cw = rgb.shape[:2]
    scale = min(size / float(cw), size / float(ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 128, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


class SigLIPAnchorEmbedder:
    """Vision-only FP16 SigLIP embedder for 5-second anchor audits and tracklet Re-ID."""

    def __init__(self, model_id: str = SIGLIP_MODEL_ID, enabled: bool = True) -> None:
        self.model_id = model_id
        self.enabled = enabled
        self._lock = threading.Lock()
        self._model: Any = None
        self._device: str = "cpu"
        self._use_fp16: bool = False
        self._unavailable_reason: Optional[str] = None

    @property
    def is_available(self) -> bool:
        if not self.enabled or self._unavailable_reason is not None:
            return False
        return self._ensure_loaded()

    @property
    def status_note(self) -> str:
        if not self.enabled:
            return "disabled_by_profile"
        if self._unavailable_reason:
            return f"fallback:{self._unavailable_reason}"
        return f"siglip_vision_fp16:{self._device}" if self._use_fp16 else f"siglip_vision:{self._device}"

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._unavailable_reason is not None or not self.enabled:
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                import os
                import torch
                from transformers import SiglipVisionModel

                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
                cuda_ok = bool(torch.cuda.is_available())
                self._device = "cuda:0" if cuda_ok else "cpu"
                self._use_fp16 = cuda_ok
                dtype = torch.float16 if cuda_ok else torch.float32

                local_dir = Path(__file__).resolve().parents[3] / "data" / "models" / "siglip_vision_fp16"
                if local_dir.is_dir() and (local_dir / "config.json").is_file():
                    model = SiglipVisionModel.from_pretrained(str(local_dir), torch_dtype=dtype, local_files_only=True)
                else:
                    try:
                        model = SiglipVisionModel.from_pretrained(self.model_id, torch_dtype=dtype, local_files_only=True)
                    except Exception:
                        model = SiglipVisionModel.from_pretrained(self.model_id, torch_dtype=dtype)
                model.eval()
                model.to(self._device)
                self._model = model
                logger.info("Loaded SigLIP vision Re-ID encoder (%s) on %s (fp16=%s)", self.model_id, self._device, self._use_fp16)
                return True
            except Exception as exc:
                self._unavailable_reason = f"{type(exc).__name__}: {str(exc)[:140]}"
                logger.warning("SigLIP vision encoder unavailable, using 5-zone LAB/HSV fallback (%s)", self._unavailable_reason)
                return False

    def embed_crops(self, crops_rgb: list[Optional[np.ndarray]], batch_size: int = 16) -> list[Optional[np.ndarray]]:
        """Embed a batch of 224x224 RGB player crops into L2-normalized vectors."""
        out: list[Optional[np.ndarray]] = [None] * len(crops_rgb)
        valid_idxs = [i for i, c in enumerate(crops_rgb) if c is not None]
        if not valid_idxs or not self._ensure_loaded():
            return out

        import torch

        try:
            with self._lock:
                for start in range(0, len(valid_idxs), batch_size):
                    chunk_idxs = valid_idxs[start : start + batch_size]
                    arr = np.stack([crops_rgb[i] for i in chunk_idxs], axis=0).astype(np.float32)  # type: ignore[arg-type]
                    # SigLIP standard normalization: (x / 255.0 - 0.5) / 0.5 == x / 127.5 - 1.0
                    arr = arr / 127.5 - 1.0
                    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
                    tensor = tensor.to(self._device, dtype=torch.float16 if self._use_fp16 else torch.float32)
                    with torch.inference_mode():
                        res = self._model(pixel_values=tensor)
                        feats = getattr(res, "pooler_output", None)
                        if feats is None:
                            feats = res.last_hidden_state.mean(dim=1)
                        feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
                        vecs = feats.detach().cpu().numpy().astype(np.float32)
                    for idx, vec in zip(chunk_idxs, vecs):
                        out[idx] = vec
        except Exception as exc:
            logger.warning("SigLIP batch embed failed (%s) — continuing cleanly without SigLIP vector", exc)
        return out

    def release(self) -> None:
        with self._lock:
            self._model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


_SHARED_SIGLIP: Optional[SigLIPAnchorEmbedder] = None
_SHARED_SIGLIP_LOCK = threading.Lock()


def get_shared_siglip(enabled: bool = True) -> SigLIPAnchorEmbedder:
    global _SHARED_SIGLIP
    with _SHARED_SIGLIP_LOCK:
        if _SHARED_SIGLIP is None:
            _SHARED_SIGLIP = SigLIPAnchorEmbedder(enabled=enabled)
        else:
            _SHARED_SIGLIP.enabled = enabled
        return _SHARED_SIGLIP


@dataclass
class TargetAnchorGallery:
    """Drift-proof reference appearance gallery anchored on the user's chosen preview crop."""

    primary_desc: Optional[dict[str, Any]] = None
    ema_desc: Optional[dict[str, Any]] = None
    primary_siglip: Optional[np.ndarray] = None
    verified_siglips: list[np.ndarray] = field(default_factory=list)
    last_state: Optional[dict[str, Any]] = None
    audit_interval_sec: float = DEFAULT_SIGLIP_AUDIT_INTERVAL_SEC

    def update_from_samples(
        self,
        descs: list[dict[str, Any]],
        siglips: list[Optional[np.ndarray]],
        *,
        is_primary_seed: bool = False,
        alpha: float = 0.20,
    ) -> None:
        for d in descs:
            if self.primary_desc is None or is_primary_seed:
                self.primary_desc = merge_reid_ema(self.primary_desc, d, alpha=0.45) if self.primary_desc else dict(d)
            self.ema_desc = merge_reid_ema(self.ema_desc, d, alpha=alpha)

        valid_sigs = [s for s in siglips if s is not None]
        if valid_sigs:
            if is_primary_seed or self.primary_siglip is None:
                mean_v = np.mean(np.stack(valid_sigs, axis=0), axis=0).astype(np.float32)
                nrm = float(np.linalg.norm(mean_v))
                if nrm > 1e-6:
                    self.primary_siglip = mean_v / nrm
            for sv in valid_sigs[:4]:
                if len(self.verified_siglips) < 6:
                    self.verified_siglips.append(sv)
                else:
                    self.verified_siglips.pop(0)
                    self.verified_siglips.append(sv)

    def siglip_similarity(self, cand_siglip: Optional[np.ndarray]) -> Optional[float]:
        """Return calibrated cosine similarity [0, 1] between candidate and anchor SigLIP vectors."""
        if cand_siglip is None or self.primary_siglip is None:
            return None
        s_prim = float(np.clip(np.dot(self.primary_siglip, cand_siglip), 0.0, 1.0))
        if self.verified_siglips:
            s_gal = max(float(np.clip(np.dot(g, cand_siglip), 0.0, 1.0)) for g in self.verified_siglips)
            raw = 0.55 * s_prim + 0.45 * s_gal
        else:
            raw = s_prim
        return raw

    def lab_distance(self, cand_desc: Optional[dict[str, Any]]) -> float:
        ref = self.primary_desc or self.ema_desc
        if ref is None or cand_desc is None:
            return 0.0
        if ref.get("torso_lab") is None or cand_desc.get("torso_lab") is None:
            return 0.0
        return float(np.linalg.norm(ref["torso_lab"] - cand_desc["torso_lab"]))

    def score_candidate(
        self,
        cand_desc: Optional[dict[str, Any]],
        cand_siglip: Optional[np.ndarray] = None,
    ) -> float:
        """Score candidate compatibility in [0, 1] enforcing jersey LAB gate + 5-zone + SigLIP."""
        if cand_desc is None:
            return 0.0
        ref_prim = self.primary_desc or self.ema_desc
        ref_ema = self.ema_desc or self.primary_desc
        if ref_prim is None:
            return 0.0

        # Hard kit-mismatch guard against the original locked anchor
        if ref_prim.get("torso_lab") is not None and cand_desc.get("torso_lab") is not None:
            if float(np.linalg.norm(ref_prim["torso_lab"] - cand_desc["torso_lab"])) > 34.0:
                return 0.0

        s_prim_zone = reid_similarity(ref_prim, cand_desc)
        # Hard contradiction guard: high EMA cannot override severe contradiction with fixed preview anchor
        if s_prim_zone < 0.34:
            return 0.0
        s_ema_zone = reid_similarity(ref_ema, cand_desc) if ref_ema is not None else s_prim_zone
        zone_sim = 0.65 * s_prim_zone + 0.35 * s_ema_zone

        sig_raw = self.siglip_similarity(cand_siglip)
        if sig_raw is not None:
            # 5-Zone LAB/HSV leads on same-kit teammates (+0.179 margin vs -0.015 SigLIP); SigLIP acts as coarse kit/semantic guard
            sig_scaled = float(np.clip((sig_raw - 0.45) / 0.49, 0.0, 1.0))
            return float(0.78 * zone_sim + 0.22 * sig_scaled)
        return float(zone_sim)


def seed_gallery_from_preview(
    *,
    video_path: Path,
    preview_tracks: pd.DataFrame,
    selected_tid: int,
    fps: float,
    work_max_width: int,
    embedder: Optional[SigLIPAnchorEmbedder],
    cached_frames: Optional[dict[int, np.ndarray]] = None,
) -> TargetAnchorGallery:
    """Seed the locked TargetAnchorGallery from the user's selected preview track (0-6s)."""
    gallery = TargetAnchorGallery()
    if preview_tracks.empty:
        return gallery

    sub = preview_tracks[preview_tracks.track_id == selected_tid].sort_values("frame")
    if sub.empty:
        return gallery

    step = max(1, len(sub) // 4)
    chosen = sub.iloc[::step].head(4)
    needed_frames = {int(r.frame): r for r in chosen.itertuples(index=False)}
    last_r = sub.iloc[-1]
    needed_frames.setdefault(int(last_r.frame), last_r)

    decoded: dict[int, np.ndarray] = {}
    if cached_frames:
        for f_idx in needed_frames:
            if f_idx in cached_frames:
                decoded[f_idx] = cached_frames[f_idx]

    missing_keys = [f_idx for f_idx in needed_frames if f_idx not in decoded]
    if missing_keys:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            try:
                max_f = max(missing_keys)
                for f_idx in range(0, max_f + 1):
                    if f_idx in needed_frames and f_idx not in decoded:
                        ok, im = cap.read()
                        if not ok:
                            break
                        if work_max_width and im.shape[1] > work_max_width:
                            sc = work_max_width / float(im.shape[1])
                            nh = max(2, int(round(im.shape[0] * sc)))
                            nh = nh if nh % 2 == 0 else nh - 1
                            im = cv2.resize(im, (work_max_width, nh), interpolation=cv2.INTER_AREA)
                        decoded[f_idx] = im
                    else:
                        if not cap.grab():
                            break
            finally:
                cap.release()

    descs: list[dict[str, Any]] = []
    crops: list[Optional[np.ndarray]] = []
    for f_idx, r in needed_frames.items():
        im = decoded.get(f_idx)
        if im is None:
            continue
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        d = extract_reid_descriptor(im, *box)
        if d is not None:
            descs.append(d)
            crops.append(_letterbox_crop_rgb(im, box))

    sig_vecs = embedder.embed_crops(crops) if (embedder is not None and crops) else [None] * len(crops)
    gallery.update_from_samples(descs, sig_vecs, is_primary_seed=True)

    # Record preview exit kinematics
    vx, vy = 0.0, 0.0
    if len(sub) >= 2:
        prev_r = sub.iloc[max(0, len(sub) - 4)]
        dt = max(1e-3, (float(last_r.frame) - float(prev_r.frame)) / max(1.0, fps))
        if dt <= 1.5:
            vx = (((float(last_r.x1) + float(last_r.x2)) - (float(prev_r.x1) + float(prev_r.x2))) * 0.5) / dt
            vy = (((float(last_r.y1) + float(last_r.y2)) - (float(prev_r.y1) + float(prev_r.y2))) * 0.5) / dt

    gallery.last_state = {
        "frame": int(last_r.frame),
        "box": (float(last_r.x1), float(last_r.y1), float(last_r.x2), float(last_r.y2)),
        "vx": vx,
        "vy": vy,
        "image": decoded.get(int(last_r.frame)),
    }
    return gallery


def _tracklet_summary(
    grp: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    embedder: Optional[SigLIPAnchorEmbedder],
) -> tuple[Optional[dict[str, Any]], Optional[np.ndarray], Optional[dict[str, Any]]]:
    """Compute representative 5-zone descriptor, optional SigLIP vector, and exit state for a tracklet."""
    sub = grp.sort_values("frame")
    if sub.empty:
        return None, None, None
    step = max(1, len(sub) // 4)
    sample_rows = list(sub.iloc[::step].head(4).itertuples(index=False))
    descs: list[dict[str, Any]] = []
    crops: list[Optional[np.ndarray]] = []
    for r in sample_rows:
        im = frame_img_map.get(int(r.frame) - frame_offset)
        if im is None:
            continue
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        d = extract_reid_descriptor(im, *box)
        if d is not None:
            descs.append(d)
            crops.append(_letterbox_crop_rgb(im, box))

    if not descs:
        return None, None, None
    merged_desc: Optional[dict[str, Any]] = None
    for d in descs:
        merged_desc = merge_reid_ema(merged_desc, d, alpha=0.35)

    sig_vec: Optional[np.ndarray] = None
    if embedder is not None and embedder.is_available and crops:
        vecs = [v for v in embedder.embed_crops(crops[:2]) if v is not None]
        if vecs:
            mv = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
            nrm = float(np.linalg.norm(mv))
            if nrm > 1e-6:
                sig_vec = mv / nrm

    last_r = sub.iloc[-1]
    vx, vy = 0.0, 0.0
    if len(sub) >= 2:
        prev_r = sub.iloc[max(0, len(sub) - 4)]
        dt = max(1e-3, (float(last_r.frame) - float(prev_r.frame)) / 25.0)
        if dt <= 1.5:
            vx = (((float(last_r.x1) + float(last_r.x2)) - (float(prev_r.x1) + float(prev_r.x2))) * 0.5) / dt
            vy = (((float(last_r.y1) + float(last_r.y2)) - (float(prev_r.y1) + float(prev_r.y2))) * 0.5) / dt

    last_state = {
        "frame": int(last_r.frame),
        "box": (float(last_r.x1), float(last_r.y1), float(last_r.x2), float(last_r.y2)),
        "vx": vx,
        "vy": vy,
        "image": frame_img_map.get(int(last_r.frame) - frame_offset),
    }
    return merged_desc, sig_vec, last_state


def _audit_target_every_5s(
    target_rows: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    fps: float,
    gallery: TargetAnchorGallery,
    embedder: Optional[SigLIPAnchorEmbedder],
) -> tuple[Optional[int], int]:
    """Run 5-second SigLIP + LAB anchor audits on active target track; return (hijack_split_frame, checks_run)."""
    if target_rows.empty or (gallery.primary_desc is None and gallery.primary_siglip is None):
        return None, 0

    interval_frames = max(1, int(round(gallery.audit_interval_sec * max(1.0, fps))))
    ordered = target_rows.sort_values("frame")
    audit_rows: list[Any] = []
    next_f = int(ordered.iloc[0].frame)
    for r in ordered.itertuples(index=False):
        if int(r.frame) >= next_f:
            audit_rows.append(r)
            next_f = int(r.frame) + interval_frames

    if not audit_rows:
        return None, 0

    descs: list[Optional[dict[str, Any]]] = []
    crops: list[Optional[np.ndarray]] = []
    valid_rows: list[Any] = []
    for r in audit_rows:
        im = frame_img_map.get(int(r.frame) - frame_offset)
        if im is None:
            continue
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        d = extract_reid_descriptor(im, *box)
        descs.append(d)
        crops.append(_letterbox_crop_rgb(im, box) if d is not None else None)
        valid_rows.append(r)

    if not valid_rows:
        return None, 0

    sig_vecs = (
        embedder.embed_crops(crops)
        if (embedder is not None and embedder.is_available and any(c is not None for c in crops))
        else [None] * len(crops)
    )

    def _is_row_mismatched(row_obj: Any, use_siglip: bool = True) -> tuple[bool, float, Optional[float], float, Optional[dict[str, Any]], Optional[np.ndarray]]:
        im = frame_img_map.get(int(row_obj.frame) - frame_offset)
        if im is None:
            return False, 0.0, None, 1.0, None, None
        box = (float(row_obj.x1), float(row_obj.y1), float(row_obj.x2), float(row_obj.y2))
        d = extract_reid_descriptor(im, *box)
        if d is None:
            return False, 0.0, None, 1.0, None, None
        sv = None
        if use_siglip and embedder is not None and embedder.is_available:
            c = _letterbox_crop_rgb(im, box)
            sv = embedder.embed_crops([c])[0] if c is not None else None
        lab_dist = gallery.lab_distance(d)
        sig_raw = gallery.siglip_similarity(sv)
        zone_s = reid_similarity(gallery.primary_desc, d) if gallery.primary_desc is not None else 0.7
        bad = (lab_dist > 33.0) or (sig_raw is not None and sig_raw < 0.54 and zone_s < 0.52)
        return bad, lab_dist, sig_raw, zone_s, d, sv

    ordered_list = list(ordered.itertuples(index=False))
    confirm_delta = max(2, int(round(fps * 0.35)))
    first_bad_frame: Optional[int] = None
    consecutive_bad = 0

    for r, d, sv in zip(valid_rows, descs, sig_vecs):
        if d is None:
            continue
        lab_dist = gallery.lab_distance(d)
        sig_raw = gallery.siglip_similarity(sv)
        zone_s = reid_similarity(gallery.primary_desc, d) if gallery.primary_desc is not None else 0.7

        hard_mismatch = lab_dist > 33.0
        sig_mismatch = (sig_raw is not None and sig_raw < 0.54 and zone_s < 0.52)
        if hard_mismatch or sig_mismatch:
            # Verify against a nearby confirmation frame (+0.35s) before ever treating a single frame as a hijack
            cur_f = int(r.frame)
            conf_row = next((cand_r for cand_r in ordered_list if int(cand_r.frame) >= cur_f + confirm_delta), None)
            if conf_row is None and len(ordered_list) >= 3:
                conf_row = ordered_list[-1] if int(ordered_list[-1].frame) != cur_f else None
            confirmed = False
            if conf_row is not None:
                c_bad, _, _, _, _, _ = _is_row_mismatched(conf_row, use_siglip=True)
                confirmed = c_bad
            if confirmed:
                return cur_f, len(valid_rows)
            consecutive_bad += 1
            if first_bad_frame is None:
                first_bad_frame = cur_f
            if consecutive_bad >= 2:
                return first_bad_frame, len(valid_rows)
        else:
            consecutive_bad = 0
            first_bad_frame = None
            if (sig_raw is None or sig_raw >= 0.76) and zone_s >= 0.68 and lab_dist <= 22.0:
                gallery.update_from_samples([d], [sv], is_primary_seed=False, alpha=0.14)

    return None, len(valid_rows)


def _select_best_reid_candidate(
    *,
    candidates_df: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    gallery: TargetAnchorGallery,
    last_state: Optional[dict[str, Any]],
    fps: float,
    embedder: Optional[SigLIPAnchorEmbedder],
) -> tuple[Optional[int], float, str]:
    """Rank non-referee tracklets via CMC-adjusted spatial bridge, 5-zone LAB gate, and batched SigLIP."""
    if candidates_df.empty:
        return None, 0.0, "none"

    non_ref = candidates_df[candidates_df.cls != "referee"]
    if non_ref.empty:
        return None, 0.0, "none"

    # Layer 1: Camera-Motion-Compensated Spatial + Velocity Bridge (handles occlusions & chunk cuts <= 3.5s)
    if last_state is not None:
        anchor_f = int(last_state["frame"])
        after_or_near = non_ref[non_ref["frame"] >= anchor_f - max(1, int(round(fps * 0.3)))]
        if not after_or_near.empty:
            first_f = int(after_or_near["frame"].min())
            dt = (first_f - anchor_f) / max(1.0, fps)
            if -0.4 <= dt <= 3.5:
                lx1, ly1, lx2, ly2 = last_state["box"]
                im_prev = last_state.get("image")
                im_curr = frame_img_map.get(first_f - frame_offset)
                dx, dy = estimate_camera_shift_px(im_prev, im_curr)
                pred_cx = (lx1 + lx2) * 0.5 + float(last_state.get("vx", 0.0)) * max(0.0, min(dt, 0.7)) + dx
                pred_cy = (ly1 + ly2) * 0.5 + float(last_state.get("vy", 0.0)) * max(0.0, min(dt, 0.7)) + dy
                box_h = max(20.0, ly2 - ly1)

                early = after_or_near[after_or_near["frame"] <= first_f + max(3, int(round(fps * 0.8)))]
                shortlisted: list[tuple[int, float, Optional[dict[str, Any]], Optional[np.ndarray]]] = []
                for tid, grp in early.groupby("track_id"):
                    r0 = grp.sort_values("frame").iloc[0]
                    cx = (float(r0.x1) + float(r0.x2)) * 0.5
                    cy = (float(r0.y1) + float(r0.y2)) * 0.5
                    dist = math.hypot(cx - pred_cx, cy - pred_cy)
                    if dist > box_h * 2.8:
                        continue
                    prox_s = max(0.0, 1.0 - dist / (box_h * 2.8))
                    im_r = frame_img_map.get(int(r0.frame) - frame_offset)
                    box = (float(r0.x1), float(r0.y1), float(r0.x2), float(r0.y2))
                    desc = extract_reid_descriptor(im_r, *box) if im_r is not None else None
                    if desc is not None and gallery.lab_distance(desc) > 34.0:
                        continue
                    crop = _letterbox_crop_rgb(im_r, box) if im_r is not None else None
                    shortlisted.append((int(tid), prox_s, desc, crop))

                if shortlisted:
                    sig_vecs = (
                        embedder.embed_crops([item[3] for item in shortlisted])
                        if (embedder is not None and embedder.is_available and gallery.primary_siglip is not None)
                        else [None] * len(shortlisted)
                    )
                    best_tid: Optional[int] = None
                    best_score = 0.0
                    for (tid, prox_s, desc, _), sv in zip(shortlisted, sig_vecs):
                        if gallery.primary_desc is not None and desc is not None:
                            app_s = gallery.score_candidate(desc, sv)
                            if app_s < 0.34:
                                continue
                        else:
                            app_s = 0.75
                        score = 0.50 * prox_s + 0.50 * app_s
                        if score > best_score:
                            best_score = score
                            best_tid = tid
                    if best_tid is not None and best_score >= 0.55:
                        meth = "cmc_siglip_bridge" if (embedder is not None and embedder.is_available and gallery.primary_siglip is not None) else "spatial_boundary_bridge"
                        return best_tid, round(best_score, 3), meth

    # Layer 2 + 3: Full Tracklet 5-Zone LAB Filter + Batched SigLIP Verification (handles camera cuts / long occlusions)
    if gallery.primary_desc is None and gallery.primary_siglip is None:
        return None, 0.0, "none"

    tracklet_candidates: list[tuple[int, Optional[dict[str, Any]], Optional[np.ndarray]]] = []
    for tid, grp in non_ref.groupby("track_id"):
        if len(grp) < 2:
            continue
        sub = grp.sort_values("frame")
        step = max(1, len(sub) // 3)
        descs: list[dict[str, Any]] = []
        first_crop: Optional[np.ndarray] = None
        for r in sub.iloc[::step].head(3).itertuples(index=False):
            im = frame_img_map.get(int(r.frame) - frame_offset)
            if im is None:
                continue
            box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
            d = extract_reid_descriptor(im, *box)
            if d is not None:
                descs.append(d)
                if first_crop is None:
                    first_crop = _letterbox_crop_rgb(im, box)
        if not descs:
            continue
        m_desc: Optional[dict[str, Any]] = None
        for d in descs:
            m_desc = merge_reid_ema(m_desc, d, alpha=0.35)
        if m_desc is None or gallery.lab_distance(m_desc) > 34.0:
            continue
        tracklet_candidates.append((int(tid), m_desc, first_crop))

    if not tracklet_candidates:
        return None, 0.0, "unmatched"

    sig_vecs = (
        embedder.embed_crops([c[2] for c in tracklet_candidates])
        if (embedder is not None and embedder.is_available and gallery.primary_siglip is not None)
        else [None] * len(tracklet_candidates)
    )

    best_tid = None
    best_sim = 0.0
    for (tid, m_desc, _), sv in zip(tracklet_candidates, sig_vecs):
        sim = gallery.score_candidate(m_desc, sv)
        if sim > best_sim:
            best_sim = sim
            best_tid = tid

    if best_tid is not None and best_sim >= 0.57:
        meth = "siglip_appearance_reid" if (embedder is not None and embedder.is_available and gallery.primary_siglip is not None) else "appearance_reid"
        return best_tid, round(best_sim, 3), meth
    return None, round(best_sim, 3), "unmatched"


def stitch_and_verify_chunk_tracks(
    *,
    tracks_chunk: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    target_tid: int,
    gallery: TargetAnchorGallery,
    fps: float,
    eff_fps: float,
    embedder: Optional[SigLIPAnchorEmbedder],
) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    """Verify active target every 5s with SigLIP AND stitch dropped/cut tracklets within the same chunk."""
    diag: dict[str, Any] = {
        "reacquired": False,
        "reid_method": "bytetrack_continuous",
        "reid_confidence": 1.0,
        "siglip_checks": 0,
        "siglip_switches_caught": 0,
        "intra_chunk_stitches": 0,
        "siglip_status": embedder.status_note if embedder is not None else "disabled",
    }
    if tracks_chunk.empty:
        return tracks_chunk, target_tid, diag

    df = tracks_chunk.copy()
    max_frame = int(df["frame"].max())
    min_frame = int(df["frame"].min())
    gap_thresh = max(6, int(round(eff_fps * 1.1)))
    next_hijack_id = max(90000, int(df["track_id"].max()) + 100)

    # 1) 5-second SigLIP audit on existing active tracklet; isolate any silent hijack after mismatch
    t_sub = df[df["track_id"] == target_tid].sort_values("frame")
    if not t_sub.empty and (gallery.primary_desc is not None or gallery.primary_siglip is not None):
        bad_frame, checks = _audit_target_every_5s(t_sub, frame_img_map, frame_offset, fps, gallery, embedder)
        diag["siglip_checks"] += checks
        if bad_frame is not None:
            hijack_mask = (df["track_id"] == target_tid) & (df["frame"] >= bad_frame)
            df.loc[hijack_mask, "track_id"] = next_hijack_id
            next_hijack_id += 1
            diag["siglip_switches_caught"] += 1
            diag["reid_method"] = "siglip_5s_correction"

    # Refresh gallery & cursor from valid pre-gap part of target_tid if present
    t_sub = df[df["track_id"] == target_tid].sort_values("frame")
    if not t_sub.empty:
        desc_c, sig_c, state_c = _tracklet_summary(t_sub, frame_img_map, frame_offset, embedder)
        if desc_c is not None:
            gallery.update_from_samples([desc_c], [sig_c], is_primary_seed=(gallery.primary_desc is None), alpha=0.18)
        if state_c is not None:
            gallery.last_state = state_c
        cursor_frame = int(t_sub["frame"].max()) + 1
    else:
        cursor_frame = min_frame

    # 2) Iteratively bridge gaps / camera cuts inside this chunk so target stays locked end-to-end
    max_iters = 6
    for _ in range(max_iters):
        if cursor_frame > max_frame:
            break
        remaining = df[(df["frame"] >= cursor_frame) & (df["track_id"] != target_tid) & (df["cls"] != "referee")]
        if remaining.empty:
            break
        rem_frames_with_players = remaining["frame"].nunique()
        if rem_frames_with_players < max(3, int(round(eff_fps * 0.6))):
            break

        # Also skip tiny <0.8s flickers if target_tid resumes cleanly right after
        future_self = df[(df["track_id"] == target_tid) & (df["frame"] >= cursor_frame)]
        if not future_self.empty:
            next_self_f = int(future_self["frame"].min())
            if (next_self_f - cursor_frame) < gap_thresh:
                cursor_frame = int(future_self[future_self["frame"] == next_self_f]["frame"].max()) + 1
                continue

        new_tid, r_conf, r_meth = _select_best_reid_candidate(
            candidates_df=remaining,
            frame_img_map=frame_img_map,
            frame_offset=frame_offset,
            gallery=gallery,
            last_state=gallery.last_state,
            fps=fps,
            embedder=embedder,
        )
        if new_tid is None:
            if t_sub.empty:
                diag["reid_method"] = r_meth
                diag["reid_confidence"] = r_conf
            break

        cand_mask = (df["track_id"] == new_tid) & (df["frame"] >= cursor_frame)
        cand_rows = df[cand_mask].sort_values("frame")
        if cand_rows.empty:
            break

        # 5s SigLIP audit on the newly stitched segment too so we don't carry over a subsequent switch
        bad_f2, checks2 = _audit_target_every_5s(cand_rows, frame_img_map, frame_offset, fps, gallery, embedder)
        diag["siglip_checks"] += checks2
        if bad_f2 is not None:
            cand_mask = cand_mask & (df["frame"] < bad_f2)
            cand_rows = df[cand_mask].sort_values("frame")
            if cand_rows.empty:
                cursor_frame = bad_f2 + 1
                continue
            diag["siglip_switches_caught"] += 1

        # Re-label candidate segment into canonical target_tid cleanly (avoids frame collisions)
        occupied_frames = set(df[df["track_id"] == target_tid]["frame"].astype(int).tolist())
        assign_mask = cand_mask & (~df["frame"].isin(occupied_frames))
        if int(assign_mask.sum()) == 0:
            break
        df.loc[assign_mask, "track_id"] = target_tid
        diag["reacquired"] = True
        diag["intra_chunk_stitches"] += 1
        diag["reid_method"] = r_meth
        diag["reid_confidence"] = r_conf

        stitched_sub = df[assign_mask].sort_values("frame")
        d_new, s_new, st_new = _tracklet_summary(stitched_sub, frame_img_map, frame_offset, embedder)
        if d_new is not None:
            gallery.update_from_samples([d_new], [s_new], is_primary_seed=False, alpha=0.16)
        if st_new is not None:
            gallery.last_state = st_new
        cursor_frame = int(stitched_sub["frame"].max()) + 1

    return df, target_tid, diag
