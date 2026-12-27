"""WASB-SBDT (BMVC 2023) Soccer Temporal Ball Detector Wrapper.

Stacks 3 consecutive RGB frames (9 channels) into an HRNet backbone trained specifically on
soccer broadcast footage (`wasb_soccer_best.pth.tar`, ~6.1 MB) and extracts high-resolution
heatmap peaks as standard DET_COLUMNS ball detections.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]

# Official WASB-SBDT HRNet config (configs/model/wasb.yaml)
_WASB_HRNET_CFG: dict[str, Any] = {
    "frames_in": 3,
    "frames_out": 3,
    "inp_height": 288,
    "inp_width": 512,
    "out_height": 288,
    "out_width": 512,
    "rgb_diff": False,
    "out_scales": [0],
    "MODEL": {
        "EXTRA": {
            "FINAL_CONV_KERNEL": 1,
            "PRETRAINED_LAYERS": ["*"],
            "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
            "STAGE1": {"NUM_MODULES": 1, "NUM_BRANCHES": 1, "BLOCK": "BOTTLENECK", "NUM_BLOCKS": [1], "NUM_CHANNELS": [32], "FUSE_METHOD": "SUM"},
            "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2], "NUM_CHANNELS": [16, 32], "FUSE_METHOD": "SUM"},
            "STAGE3": {"NUM_MODULES": 1, "NUM_BRANCHES": 3, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2, 2], "NUM_CHANNELS": [16, 32, 64], "FUSE_METHOD": "SUM"},
            "STAGE4": {"NUM_MODULES": 1, "NUM_BRANCHES": 4, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2, 2, 2], "NUM_CHANNELS": [16, 32, 64, 128], "FUSE_METHOD": "SUM"},
            "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
        },
        "INIT_WEIGHTS": False,
    },
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class _AttrDict(dict):
    """Tiny recursive attribute-access dict matching upstream WASB HRNet config expectation."""

    def __getattr__(self, key: str) -> Any:
        val = self[key]
        if isinstance(val, dict) and not isinstance(val, _AttrDict):
            val = _AttrDict(val)
            self[key] = val
        return val


def _extract_heatmap_peaks(
    hm: np.ndarray,
    *,
    orig_w: int,
    orig_h: int,
    score_thresh: float = 0.50,
    box_half_px: float = 8.0,
    letterbox_meta: Optional[tuple[float, float, float]] = None,
) -> list[tuple[float, float, float, float, float]]:
    """Convert a (H_out, W_out) probability heatmap into (x1, y1, x2, y2, conf) ball candidates.

    When `letterbox_meta=(scale, pad_x, pad_y)` is supplied, unpads the aspect-ratio-preserving
    letterbox cleanly back to original image pixels so round balls are never distorted.
    """
    max_v = float(hm.max())
    if max_v <= score_thresh:
        return []
    hm_h, hm_w = hm.shape
    sx = float(orig_w) / float(hm_w)
    sy = float(orig_h) / float(hm_h)

    _, mask = cv2.threshold(hm, score_thresh, 1.0, cv2.THRESH_BINARY)
    n_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
    cands: list[tuple[float, float, float, float, float]] = []
    for m in range(1, n_labels):
        ys, xs = np.where(labels == m)
        if len(xs) == 0:
            continue
        ws = hm[ys, xs]
        w_sum = float(ws.sum())
        if w_sum <= 1e-6:
            continue
        hx = float((xs * ws).sum() / w_sum)
        hy = float((ys * ws).sum() / w_sum)
        if letterbox_meta is not None:
            lb_scale, pad_x, pad_y = letterbox_meta
            cx = (hx - pad_x) / max(1e-6, lb_scale)
            cy = (hy - pad_y) / max(1e-6, lb_scale)
            if cx < -4.0 or cy < -4.0 or cx > orig_w + 4.0 or cy > orig_h + 4.0:
                continue
        else:
            cx = hx * sx
            cy = hy * sy
        peak_conf = float(ws.max())
        cands.append((cx - box_half_px, cy - box_half_px, cx + box_half_px, cy + box_half_px, peak_conf))
    cands.sort(key=lambda c: c[4], reverse=True)
    return cands[:4]


class WasbBallDetector:
    """Lightweight GPU wrapper around official WASB-SBDT HRNet soccer weights."""

    def __init__(
        self,
        weights_path: Path,
        *,
        device: str = "auto",
        score_thresh: float = 0.50,
        batch_clips: int = 4,
    ):
        self.weights_path = Path(weights_path)
        self.device = device
        self.score_thresh = float(score_thresh)
        self.batch_clips = max(1, int(batch_clips))
        self.inp_w = int(_WASB_HRNET_CFG["inp_width"])
        self.inp_h = int(_WASB_HRNET_CFG["inp_height"])
        self._model: Any = None
        self._torch_device: Any = None

    @property
    def is_available(self) -> bool:
        return self.weights_path.is_file()

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from .wasb_hrnet import HRNet

        if self.device == "auto":
            self._torch_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self._torch_device = torch.device(self.device)

        if not self.weights_path.is_file():
            raise FileNotFoundError(f"WASB soccer weights not found: {self.weights_path}")

        model = HRNet(_AttrDict(_WASB_HRNET_CFG))
        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        # Strip optional DataParallel 'module.' prefix cleanly
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        model.load_state_dict(cleaned, strict=True)
        model.to(self._torch_device)
        model.eval()
        self._model = model
        return model

    def _prep_frame_letterbox(self, bgr: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Resize with aspect-ratio-preserving letterbox padding (matching upstream WASB affine scaling)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        scale = min(float(self.inp_w) / max(1, iw), float(self.inp_h) / max(1, ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = rgb if (nw == iw and nh == ih) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.inp_h, self.inp_w, 3), dtype=np.uint8)
        pad_x = (self.inp_w - nw) // 2
        pad_y = (self.inp_h - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        arr = canvas.astype(np.float32).transpose(2, 0, 1) / 255.0
        return (arr - _IMAGENET_MEAN) / _IMAGENET_STD, (scale, float(pad_x), float(pad_y))

    def detect(self, frames: list[tuple[int, np.ndarray]]) -> pd.DataFrame:
        """Run 3-frame temporal HRNet inference across ordered (frame_idx, BGR_img) frames."""
        if not frames:
            return pd.DataFrame(columns=DET_COLUMNS)
        import torch

        model = self._load()
        n = len(frames)
        orig_h, orig_w = frames[0][1].shape[:2]
        prepped_pairs = [self._prep_frame_letterbox(im) for _, im in frames]
        prepped = [p[0] for p in prepped_pairs]
        lb_meta = prepped_pairs[0][1]

        # Build non-overlapping 3-frame clips covering every frame (pad tail with last frame if n % 3 != 0)
        clips: list[tuple[list[int], np.ndarray]] = []
        for i in range(0, n, 3):
            idxs = [min(n - 1, i + k) for k in range(3)]
            fids = [int(frames[j][0]) for j in idxs]
            stacked = np.concatenate([prepped[j] for j in idxs], axis=0)  # (9, H, W)
            clips.append((fids, stacked))

        rows: list[tuple[Any, ...]] = []
        seen_frames: set[int] = set()
        with torch.no_grad():
            for b_start in range(0, len(clips), self.batch_clips):
                batch = clips[b_start : b_start + self.batch_clips]
                x = torch.from_numpy(np.stack([c[1] for c in batch], axis=0)).to(self._torch_device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(self._torch_device.type == "cuda")):
                    out = model(x)
                # Official WASB HRNet returns dict {0: logits_tensor (B, 3, H, W)}
                logits = out[0] if isinstance(out, dict) else out
                probs = torch.sigmoid(logits.float()).cpu().numpy()

                for (fids, _), clip_hm in zip(batch, probs):
                    for k, fid in enumerate(fids):
                        if fid in seen_frames:
                            continue
                        seen_frames.add(fid)
                        peaks = _extract_heatmap_peaks(
                            clip_hm[k],
                            orig_w=orig_w,
                            orig_h=orig_h,
                            score_thresh=self.score_thresh,
                            letterbox_meta=lb_meta,
                        )
                        for x1, y1, x2, y2, cf in peaks:
                            rows.append((fid, float(x1), float(y1), float(x2), float(y2), float(cf), "ball"))

        return pd.DataFrame(rows, columns=DET_COLUMNS)

    def release(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
