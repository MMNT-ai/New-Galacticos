"""SigLIP visual anchor embedder, EMA target gallery & preview seeder."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

from .descriptors import (
    _grass_mask, _sample_torso_lab, _zone_hsv_hist,
    extract_reid_descriptor, merge_reid_ema, reid_similarity,
)

logger = logging.getLogger(__name__)
SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
DEFAULT_SIGLIP_AUDIT_INTERVAL_SEC = 5.0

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

                local_dir = Path(__file__).resolve().parents[4] / "data" / "models" / "siglip_vision_fp16"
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
