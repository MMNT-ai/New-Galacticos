"""Unified RF-DETR vs YOLO11 detector factory and live GPU A/B detection benchmark service."""

from __future__ import annotations

import gc
import logging
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np
import pandas as pd

from backend.app.core.config import settings

logger = logging.getLogger(__name__)

DetectorKind = Literal["rfdetr", "yolo", "rfdetr_soccernet"]
DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]


def _models_cache_dir() -> Path:
    d = settings.jobs_dir.parent / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


class YoloDetector:
    """Batched FP16 Roboflow Football YOLO (players/GK/ref) + 2-Stage Native 1:1 ROI Ball Tracker."""

    def __init__(
        self,
        model_name: str = "football-player-detection.pt",
        ball_model_name: Optional[str] = "football-ball-detection.pt",
        primary_ball_model_name: Optional[str] = "yolo-sn-ball-opt.pt",
        resolution: int = 640,
        device: str = "auto",
        person_conf: float = 0.12,
        ball_conf: float = 0.15,
        batch: int = 8,
        ball_backend: Literal["native_roi", "yolo", "wasb", "hybrid"] = "native_roi",
    ):
        self.model_name = model_name
        self.ball_model_name = ball_model_name
        self.primary_ball_model_name = primary_ball_model_name
        self.resolution = max(320, int(resolution))
        self.device = device
        self.person_conf = person_conf
        self.ball_conf = ball_conf
        self.batch = max(1, int(batch))
        if ball_backend in ("wasb", "hybrid"):
            logger.warning("ball_backend='%s' is archived; upgrading automatically to 'native_roi'.", ball_backend)
            ball_backend = "native_roi"
        self.ball_backend = ball_backend
        self.class_map: dict[int, str] = {}
        self.is_football_trained: bool = False
        self.has_ball_specialist: bool = False
        self._model: Any = None
        self._ball_tracker: Any = None
        self._resolved_device: str = "cpu"
        self._use_half: bool = False
        self.last_ball_stats: dict[str, int] = {}

    @staticmethod
    def _build_class_map(names_obj: Any) -> dict[int, str]:
        if isinstance(names_obj, dict):
            items = names_obj.items()
        elif isinstance(names_obj, (list, tuple)):
            items = enumerate(names_obj)
        else:
            return {0: "person", 32: "ball"}
        out: dict[int, str] = {}
        for idx, raw_name in items:
            low = str(raw_name).strip().lower()
            if low in ("player", "person"):
                out[int(idx)] = "person"
            elif low == "goalkeeper":
                out[int(idx)] = "goalkeeper"
            elif low == "referee":
                out[int(idx)] = "referee"
            elif "ball" in low:
                out[int(idx)] = "ball"
        return out or {0: "person", 32: "ball"}

    def _resolve_ball_weight_paths(self, cache_dir: Path) -> tuple[Optional[Path], Optional[Path]]:
        prim_path: Optional[Path] = None
        if self.primary_ball_model_name:
            p1 = cache_dir / self.primary_ball_model_name
            p2 = Path(__file__).resolve().parents[1] / "soccernet_v3d_ball" / "weights" / self.primary_ball_model_name
            if p1.is_file():
                prim_path = p1
            elif p2.is_file():
                prim_path = p2
        bak_path: Optional[Path] = None
        if self.ball_model_name:
            b1 = cache_dir / self.ball_model_name
            if b1.is_file():
                bak_path = b1
        return prim_path, bak_path

    def _load(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    f"ultralytics package is not installed ({exc}). Run: pip install ultralytics"
                ) from exc
            import torch

            if self.device == "auto":
                cuda_ok = torch.cuda.is_available()
                self._resolved_device = "0" if cuda_ok else "cpu"
                self._use_half = bool(cuda_ok)
            else:
                self._resolved_device = self.device
                self._use_half = "cuda" in self.device or self.device.isdigit()

            cache_dir = _models_cache_dir()
            weights_path = cache_dir / self.model_name
            if not weights_path.is_file():
                # Fallback cleanly if Roboflow weights are absent on a fresh machine
                weights_path = cache_dir / "yolo11n.pt"
                self.is_football_trained = False
            else:
                self.is_football_trained = "football" in self.model_name.lower()

            self._model = YOLO(str(weights_path))
            self.class_map = self._build_class_map(getattr(self._model, "names", None))

            prim_w, bak_w = self._resolve_ball_weight_paths(cache_dir)
            if prim_w is not None or bak_w is not None:
                from .native_ball_tracker import NativeRoiBallTracker

                self._ball_tracker = NativeRoiBallTracker(
                    primary_weights=prim_w,
                    backup_weights=bak_w,
                    device=self.device,
                )
                self.has_ball_specialist = True
        return self._model

    @property
    def display_label(self) -> str:
        if self.is_football_trained and self.has_ball_specialist:
            return f"Roboflow Football YOLO + Native 1:1 ROI Ball ({self.resolution}px)"
        if self.is_football_trained:
            return f"Roboflow Football YOLO ({self.resolution}px)"
        return f"YOLO11n FP16 ({self.resolution}px)"

    def detect_players(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame:
        """Run batched FP16 player/goalkeeper/referee detection (falls back to YOLO ball only if specialist absent)."""
        frame_list = list(frames)
        if not frame_list:
            return pd.DataFrame(columns=DET_COLUMNS)
        model = self._load()
        rows: list[tuple[Any, ...]] = []
        pending: list[tuple[int, np.ndarray]] = []
        min_conf = self.person_conf if self.has_ball_specialist else min(self.person_conf, self.ball_conf)
        target_classes = sorted(
            cid for cid, role in self.class_map.items() if (role != "ball" or not self.has_ball_specialist)
        )
        if not target_classes:
            target_classes = sorted(self.class_map.keys())

        def flush() -> None:
            from .native_ball_tracker import _yolo_fp16_kwarg

            imgs = [im for _, im in pending]
            preds = model.predict(
                imgs,
                imgsz=self.resolution,
                conf=min_conf,
                classes=target_classes,
                device=self._resolved_device,
                verbose=False,
                **_yolo_fp16_kwarg(self._use_half),
            )
            for (f, _), pred in zip(pending, preds):
                f_i = int(f)
                boxes = pred.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                clss = boxes.cls.detach().cpu().numpy()
                for box, conf, cid in zip(xyxy, confs, clss):
                    role = self.class_map.get(int(cid))
                    if role == "ball" and self.has_ball_specialist:
                        continue
                    thresh = self.ball_conf if role == "ball" else self.person_conf
                    if role in ("person", "ball", "referee", "goalkeeper") and float(conf) >= thresh:
                        rows.append((f_i, float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(conf), role))
            pending.clear()

        for item in frame_list:
            pending.append(item)
            if len(pending) >= self.batch:
                flush()
        if pending:
            flush()
        return pd.DataFrame(rows, columns=DET_COLUMNS)

    def detect_ball(
        self,
        frames: Iterable[tuple[int, np.ndarray]],
        *,
        frame_homographies: Optional[dict[int, np.ndarray]] = None,
        frame_offset: int = 0,
    ) -> pd.DataFrame:
        """Run 2-Stage Native 1:1 Dynamic ROI + Tiled ball detection with optional UEFA homography pitch masks."""
        frame_list = list(frames)
        if not frame_list:
            self.last_ball_stats = {}
            return pd.DataFrame(columns=DET_COLUMNS)
        self._load()
        if self._ball_tracker is None:
            self.last_ball_stats = {}
            return pd.DataFrame(columns=DET_COLUMNS)
        bdf = self._ball_tracker.detect(
            frame_list,
            frame_homographies=frame_homographies,
            frame_offset=frame_offset,
        )
        self.last_ball_stats = dict(getattr(self._ball_tracker, "last_stats", {}))
        return bdf

    def detect(
        self,
        frames: Iterable[tuple[int, np.ndarray]],
        *,
        frame_homographies: Optional[dict[int, np.ndarray]] = None,
        frame_offset: int = 0,
    ) -> pd.DataFrame:
        frame_list = list(frames)
        if not frame_list:
            return pd.DataFrame(columns=DET_COLUMNS)
        p_df = self.detect_players(frame_list)
        if not self.has_ball_specialist:
            return p_df
        b_df = self.detect_ball(
            frame_list,
            frame_homographies=frame_homographies,
            frame_offset=frame_offset,
        )
        if b_df.empty:
            return p_df
        if p_df.empty:
            return b_df
        return pd.concat([p_df, b_df], ignore_index=True)

    def release(self) -> None:
        self._model = None
        if self._ball_tracker is not None:
            self._ball_tracker.release()
            self._ball_tracker = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class RFDetrSoccernetDetector:
    """RFDETR-Soccernet-Large (DINOv2, 42.7k SoccerNet frames) for players/GK/ref + Native 1:1 ROI Ball."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        primary_ball_model_name: Optional[str] = "yolo-sn-ball-opt.pt",
        ball_model_name: Optional[str] = "football-ball-detection.pt",
        resolution: int = 896,
        device: str = "auto",
        person_conf: float = 0.25,
    ):
        root_mod = Path(__file__).resolve().parents[1]
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else (root_mod / "rfdetr_soccernet" / "weights" / "checkpoint_best_regular.pth")
        )
        self.primary_ball_model_name = primary_ball_model_name
        self.ball_model_name = ball_model_name
        # DINOv2 patch_size=14, window_block=4 -> clean multiples of 56 (e.g. 560, 672, 784, 896, 1008)
        snapped = int(round(min(1008, max(560, int(resolution))) / 56.0) * 56)
        self.resolution = max(560, min(1008, snapped))
        self.device = device
        self.person_conf = float(person_conf)
        self._model: Any = None
        self._post: Any = None
        self._resolved_device: str = "cpu"
        self._ball_tracker: Any = None
        self._class_map: dict[int, str] = {0: "ball", 1: "goalkeeper", 2: "person", 3: "referee"}
        self._class_probed: bool = False
        self.has_ball_specialist: bool = False
        self.last_ball_stats: dict[str, int] = {}

    @property
    def display_label(self) -> str:
        return f"RFDETR-Soccernet ({self.resolution}px) + Native 1:1 ROI Ball"

    def _resolve_ball_weight_paths(self, cache_dir: Path) -> tuple[Optional[Path], Optional[Path]]:
        prim_path: Optional[Path] = None
        if self.primary_ball_model_name:
            p1 = cache_dir / self.primary_ball_model_name
            p2 = Path(__file__).resolve().parents[1] / "soccernet_v3d_ball" / "weights" / self.primary_ball_model_name
            if p1.is_file():
                prim_path = p1
            elif p2.is_file():
                prim_path = p2
        bak_path: Optional[Path] = None
        if self.ball_model_name:
            b1 = cache_dir / self.ball_model_name
            if b1.is_file():
                bak_path = b1
        return prim_path, bak_path

    def _load(self) -> None:
        if self._model is not None:
            return
        import copy
        import torch
        from rfdetr.models.lwdetr import build_model
        from rfdetr.models.postprocess import PostProcess

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"RFDETR-Soccernet checkpoint not found: {self.checkpoint_path}")

        ckpt = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model") or ckpt.get("model_state_dict") or ckpt
        n_head_rows = int(state["class_embed.weight"].shape[0]) if "class_embed.weight" in state else 4

        args = copy.deepcopy(ckpt["args"])
        args.force_no_pretrain = True
        args.pretrain_weights = "local_ckpt"  # ZERO extra downloads
        args.pretrained_encoder = None
        args.pretrained_distiller = None
        if self.device == "auto":
            self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._resolved_device = self.device
        args.device = self._resolved_device
        args.resolution = self.resolution
        args.shape = (self.resolution, self.resolution)
        args.num_classes = n_head_rows - 1
        args.distributed = False
        args.gradient_checkpointing = False
        for attr, val in (
            ("sync_bn", False),
            ("dual_projector", False),
            ("segmentation_head", False),
            ("mask_downsample_ratio", 4),
            ("use_grouppose_keypoints", False),
            ("num_keypoints_per_class", []),
            ("grouppose_keypoint_dim_downscale", 1),
            ("dropout", 0.0),
            ("decoder_sa_type", "ca"),
        ):
            if not hasattr(args, attr):
                setattr(args, attr, val)

        model = build_model(args)
        if isinstance(model, tuple):
            model = model[0]
        res = model.load_state_dict(state, strict=False)
        logger.info(
            "Loaded RFDETR-Soccernet @ res=%d (device=%s, missing=%d, unexpected=%d)",
            self.resolution,
            self._resolved_device,
            len(res.missing_keys),
            len(res.unexpected_keys),
        )
        model.to(self._resolved_device)
        model.eval()
        self._model = model
        self._post = PostProcess(num_select=int(getattr(args, "num_select", 300)))

        prim_w, bak_w = self._resolve_ball_weight_paths(_models_cache_dir())
        if prim_w is not None or bak_w is not None:
            from .native_ball_tracker import NativeRoiBallTracker

            self._ball_tracker = NativeRoiBallTracker(
                primary_weights=prim_w,
                backup_weights=bak_w,
                device=self.device,
            )
            self.has_ball_specialist = True

    def _infer_one(self, im_bgr: np.ndarray, thresh: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch
        from torchvision.transforms import functional as TF

        oh, ow = im_bgr.shape[:2]
        rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(resized).permute(2, 0, 1).float().div(255.0)
        x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0).to(self._resolved_device)
        sizes = torch.tensor([[oh, ow]], device=self._resolved_device, dtype=torch.int64)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self._resolved_device.startswith("cuda"))):
            outputs = self._model(x)
        outputs_f32 = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in outputs.items()}
        out = self._post(outputs_f32, sizes)[0]
        scores = out["scores"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy()
        boxes = out["boxes"].detach().cpu().numpy()
        keep = scores >= thresh
        return labels[keep], boxes[keep], scores[keep]

    def _maybe_probe_classes(self, frame_list: list[tuple[int, np.ndarray]]) -> None:
        if self._class_probed or not frame_list:
            return
        areas_by_c: dict[int, list[float]] = {}
        for _, im in frame_list[:3]:
            lbs, bxs, _ = self._infer_one(im, thresh=0.25)
            for cid, xy in zip(lbs, bxs):
                area = max(0.0, float(xy[2] - xy[0]) * float(xy[3] - xy[1]))
                areas_by_c.setdefault(int(cid), []).append(area)
        if areas_by_c:
            med_areas = {k: float(np.median(v)) for k, v in areas_by_c.items()}
            counts = {k: len(v) for k, v in areas_by_c.items()}
            smallest = min(med_areas.items(), key=lambda kv: kv[1])[0]
            if med_areas[smallest] < 1600.0:
                ball_cid = smallest
                self._class_map[ball_cid] = "ball"
            else:
                ball_cid = 0
            # Map remaining classes cleanly by population count (most frequent -> outfield player)
            others = sorted([k for k in areas_by_c.keys() if k != ball_cid], key=lambda k: counts.get(k, 0), reverse=True)
            if others:
                self._class_map[others[0]] = "person"
                for idx_o, oc in enumerate(others[1:]):
                    self._class_map[oc] = "referee" if idx_o == 0 else "goalkeeper"
        self._class_probed = True

    def detect_players(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame:
        frame_list = list(frames)
        if not frame_list:
            return pd.DataFrame(columns=DET_COLUMNS)
        self._load()
        self._maybe_probe_classes(frame_list)
        rows: list[tuple[Any, ...]] = []
        for f, im in frame_list:
            lbs, bxs, scs = self._infer_one(im, thresh=self.person_conf)
            f_i = int(f)
            for cid, xy, cf in zip(lbs, bxs, scs):
                role = self._class_map.get(int(cid), "person")
                if role == "ball":
                    continue
                bw, bh = float(xy[2] - xy[0]), float(xy[3] - xy[1])
                if bw < 6.0 or bh < 14.0:
                    continue
                rows.append((f_i, float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]), float(cf), role))
        return pd.DataFrame(rows, columns=DET_COLUMNS)

    def detect_ball(
        self,
        frames: Iterable[tuple[int, np.ndarray]],
        *,
        frame_homographies: Optional[dict[int, np.ndarray]] = None,
        frame_offset: int = 0,
    ) -> pd.DataFrame:
        frame_list = list(frames)
        if not frame_list:
            self.last_ball_stats = {}
            return pd.DataFrame(columns=DET_COLUMNS)
        self._load()
        if self._ball_tracker is None:
            self.last_ball_stats = {}
            return pd.DataFrame(columns=DET_COLUMNS)
        bdf = self._ball_tracker.detect(
            frame_list,
            frame_homographies=frame_homographies,
            frame_offset=frame_offset,
        )
        self.last_ball_stats = dict(getattr(self._ball_tracker, "last_stats", {}))
        return bdf

    def detect(
        self,
        frames: Iterable[tuple[int, np.ndarray]],
        *,
        frame_homographies: Optional[dict[int, np.ndarray]] = None,
        frame_offset: int = 0,
    ) -> pd.DataFrame:
        frame_list = list(frames)
        if not frame_list:
            return pd.DataFrame(columns=DET_COLUMNS)
        p_df = self.detect_players(frame_list)
        if not self.has_ball_specialist:
            return p_df
        b_df = self.detect_ball(
            frame_list,
            frame_homographies=frame_homographies,
            frame_offset=frame_offset,
        )
        if b_df.empty:
            return p_df
        if p_df.empty:
            return b_df
        return pd.concat([p_df, b_df], ignore_index=True)

    def release(self) -> None:
        self._model = None
        self._post = None
        if self._ball_tracker is not None:
            self._ball_tracker.release()
            self._ball_tracker = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def create_detector(
    kind: DetectorKind,
    *,
    resolution: int = 640,
    batch: int = 4,
    rfdetr_cls: Any = None,
) -> Any:
    """Create RF-DETR Nano, Roboflow Football YOLO, or RFDETR-Soccernet detector with matching interface."""
    if kind == "rfdetr_soccernet":
        ckpt = Path(__file__).resolve().parents[1] / "rfdetr_soccernet" / "weights" / "checkpoint_best_regular.pth"
        if ckpt.is_file():
            # Cap safely at 896px on 6GB consumer GPUs (fits ~2.2GB VRAM cleanly)
            return RFDetrSoccernetDetector(checkpoint_path=ckpt, resolution=min(int(resolution), 896), device="auto")
        logger.warning("RFDETR-Soccernet checkpoint missing (%s); falling back to Football YOLO.", ckpt)
        kind = "yolo"
    if kind == "yolo":
        return YoloDetector(
            model_name="football-player-detection.pt",
            ball_model_name="football-ball-detection.pt",
            resolution=resolution,
            device="auto",
            batch=batch,
        )
    if rfdetr_cls is None:
        from pitch_replay.extract.detect import RFDetrDetector

        rfdetr_cls = RFDetrDetector
    # RF-DETR ViT attention scales quadratically; safely cap at 768px / batch<=4 on consumer GPUs
    rf_res = min(int(resolution), 768)
    rf_batch = min(int(batch), 4) if rf_res >= 768 else int(batch)
    return rfdetr_cls(size="nano", resolution=rf_res, device="auto", batch=rf_batch)


def _box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    return inter / np.maximum(1.0, area_a[:, None] + area_b[None, :] - inter)


def _draw_ab_frame(
    im: np.ndarray,
    dets: pd.DataFrame,
    *,
    label: str,
    accent_bgr: tuple[int, int, int],
    fps_val: float,
) -> np.ndarray:
    vis = im.copy()
    players = dets[dets.cls != "ball"] if not dets.empty else dets
    balls = dets[dets.cls == "ball"] if not dets.empty else dets

    for r in players.itertuples(index=False):
        x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
        cls_s = str(getattr(r, "cls", "person"))
        box_col = (255, 190, 90) if cls_s == "goalkeeper" else ((180, 140, 255) if cls_s == "referee" else accent_bgr)
        tag = f"GK {float(r.confidence):.2f}" if cls_s == "goalkeeper" else (f"REF {float(r.confidence):.2f}" if cls_s == "referee" else f"{float(r.confidence):.2f}")
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)
        cv2.putText(
            vis,
            tag,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            box_col,
            1,
            cv2.LINE_AA,
        )

    for r in balls.itertuples(index=False):
        cx, cy = int((r.x1 + r.x2) * 0.5), int((r.y1 + r.y2) * 0.5)
        cv2.circle(vis, (cx, cy), 8, (0, 230, 255), 2)
        cv2.circle(vis, (cx, cy), 3, (0, 230, 255), -1)

    # Top banner
    h, w = vis.shape[:2]
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 34), (10, 14, 24), -1)
    vis = cv2.addWeighted(overlay, 0.72, vis, 0.28, 0)
    ball_tag = f"Ball: {len(balls)}" if len(balls) > 0 else "Ball: 0"
    banner = f"{label}  |  Players: {len(players)}  |  {ball_tag}  |  {fps_val:.1f} FPS"
    cv2.putText(vis, banner, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, accent_bgr, 2, cv2.LINE_AA)
    return vis


def _summarize_model_dets(
    dets: pd.DataFrame,
    frame_ids: list[int],
    elapsed_sec: float,
    model_label: str,
    detector_id: DetectorKind,
) -> dict[str, Any]:
    n_f = max(1, len(frame_ids))
    p_counts: list[int] = []
    b_hits = 0
    p_confs: list[float] = []
    b_confs: list[float] = []

    by_f = {int(f): g for f, g in dets.groupby("frame")} if not dets.empty else {}
    for fid in frame_ids:
        grp = by_f.get(fid)
        if grp is None or grp.empty:
            p_counts.append(0)
            continue
        p = grp[grp.cls != "ball"]
        b = grp[grp.cls == "ball"]
        p_counts.append(len(p))
        if not p.empty:
            p_confs.extend(p["confidence"].astype(float).tolist())
        if not b.empty:
            b_hits += 1
            b_confs.extend(b["confidence"].astype(float).tolist())

    total_ms = round(elapsed_sec * 1000.0, 1)
    ms_per_f = round(total_ms / n_f, 2)
    eff_fps = round(n_f / max(1e-4, elapsed_sec), 1)
    return {
        "detector": detector_id,
        "label": model_label,
        "frames_tested": n_f,
        "total_ms": total_ms,
        "avg_ms_per_frame": ms_per_f,
        "effective_fps": eff_fps,
        "avg_players_per_frame": round(float(np.mean(p_counts)), 2),
        "min_players": int(np.min(p_counts)),
        "max_players": int(np.max(p_counts)),
        "ball_frames_detected": b_hits,
        "ball_detection_rate_pct": round((b_hits / n_f) * 100.0, 1),
        "avg_player_confidence": round(float(np.mean(p_confs)), 3) if p_confs else 0.0,
        "avg_ball_confidence": round(float(np.mean(b_confs)), 3) if b_confs else None,
    }


def run_ab_detection_benchmark(
    *,
    video_path: Path,
    jobs_dir: Path,
    resolution: int = 1280,
    batch_size: int = 4,
    max_width: int = 1920,
    n_samples: int = 10,
    gpu_lock: Any = None,
) -> dict[str, Any]:
    """Run apples-to-apples GPU A/B detection benchmark: RF-DETR Nano vs YOLO11n on identical frames."""
    from backend.app.services.cv_service import validate_video_file

    fps, n_frames, width, height = validate_video_file(video_path)
    duration_sec = n_frames / fps

    # Sample evenly spaced frames across the clip (skip first/last 5% to avoid intros/fades)
    start_f = int(n_frames * 0.05) if n_frames > 40 else 0
    end_f = max(start_f + 1, int(n_frames * 0.95))
    sample_indices = sorted(set(int(x) for x in np.linspace(start_f, end_f - 1, num=min(n_samples, max(1, end_f - start_f)))))

    cap = cv2.VideoCapture(str(video_path))
    sampled: list[tuple[int, np.ndarray]] = []
    try:
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, im = cap.read()
            if not ok or im is None:
                continue
            if max_width and im.shape[1] > max_width:
                sc = max_width / float(im.shape[1])
                nh = max(2, int(round(im.shape[0] * sc)))
                nh = nh if nh % 2 == 0 else nh - 1
                im = cv2.resize(im, (max_width, nh), interpolation=cv2.INTER_AREA)
            sampled.append((idx, im))
    finally:
        cap.release()

    if not sampled:
        raise ValueError("Could not decode sample frames from video for A/B benchmark.")

    frame_ids = [f for f, _ in sampled]

    def _run_both() -> tuple[pd.DataFrame, float, pd.DataFrame, float, str]:
        # Model A: RF-DETR Nano
        det_rf = create_detector("rfdetr", resolution=resolution, batch=batch_size)
        try:
            _ = det_rf.detect(sampled[: max(1, batch_size)])  # GPU warmup with real batch shape
            t0 = time.perf_counter()
            dets_rf = det_rf.detect(sampled)
            t_rf = time.perf_counter() - t0
        finally:
            det_rf.release()

        # Model B: Roboflow Sports Football YOLO (player+GK+ref + specialist ball model)
        det_yo = create_detector("yolo", resolution=resolution, batch=batch_size)
        try:
            _ = det_yo.detect(sampled[: max(1, batch_size)])  # GPU warmup with real batch shape
            yo_label = getattr(det_yo, "display_label", f"Football YOLO ({resolution}px)")
            t1 = time.perf_counter()
            dets_yo = det_yo.detect(sampled)
            t_yo = time.perf_counter() - t1
        finally:
            det_yo.release()

        return dets_rf, t_rf, dets_yo, t_yo, yo_label

    if gpu_lock is not None:
        with gpu_lock:
            dets_rf, t_rf, dets_yo, t_yo, yo_label = _run_both()
    else:
        dets_rf, t_rf, dets_yo, t_yo, yo_label = _run_both()

    rf_res = min(int(resolution), 768)
    rf_metrics = _summarize_model_dets(dets_rf, frame_ids, t_rf, f"RF-DETR Nano ({rf_res}px)", "rfdetr")
    yo_metrics = _summarize_model_dets(dets_yo, frame_ids, t_yo, yo_label, "yolo")

    # Compute mean player IoU agreement between RF-DETR and YOLO across all frames
    ious: list[float] = []
    rf_by_f = {int(f): g for f, g in dets_rf.groupby("frame")} if not dets_rf.empty else {}
    yo_by_f = {int(f): g for f, g in dets_yo.groupby("frame")} if not dets_yo.empty else {}
    for fid in frame_ids:
        a = rf_by_f.get(fid)
        b = yo_by_f.get(fid)
        if a is None or b is None:
            continue
        ap = a[a.cls != "ball"][["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32)
        bp = b[b.cls != "ball"][["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32)
        if len(ap) > 0 and len(bp) > 0:
            mat = _box_iou_matrix(ap, bp)
            best = mat.max(axis=1)
            matched = best[best >= 0.35]
            if len(matched) > 0:
                ious.extend(matched.tolist())
    mean_iou = round(float(np.mean(ious)), 3) if ious else 0.0

    # Save visual side-by-side comparison JPEGs (up to 6 frames)
    bench_id = f"ab_{uuid.uuid4().hex[:10]}"
    bench_dir = jobs_dir / bench_id
    bench_dir.mkdir(parents=True, exist_ok=True)
    vis_pick = sampled[:: max(1, len(sampled) // 6)][:6]
    sample_pairs: list[dict[str, Any]] = []

    for i, (fid, im) in enumerate(vis_pick):
        rf_g = rf_by_f.get(fid, dets_rf.iloc[0:0])
        yo_g = yo_by_f.get(fid, dets_yo.iloc[0:0])
        rf_vis = _draw_ab_frame(im, rf_g, label="RF-DETR Nano", accent_bgr=(77, 255, 200), fps_val=rf_metrics["effective_fps"])
        yo_vis = _draw_ab_frame(im, yo_g, label="Football YOLO", accent_bgr=(255, 216, 63), fps_val=yo_metrics["effective_fps"])
        rf_name = f"rfdetr_{i}.jpg"
        yo_name = f"yolo_{i}.jpg"
        cv2.imwrite(str(bench_dir / rf_name), rf_vis, [cv2.IMWRITE_JPEG_QUALITY, 86])
        cv2.imwrite(str(bench_dir / yo_name), yo_vis, [cv2.IMWRITE_JPEG_QUALITY, 86])
        sample_pairs.append({
            "frame_index": int(fid),
            "timestamp_sec": round(fid / max(1.0, fps), 2),
            "rfdetr_image_url": f"/api/jobs/{bench_id}/assets/{rf_name}",
            "yolo_image_url": f"/api/jobs/{bench_id}/assets/{yo_name}",
            "rfdetr_players": int((rf_g.cls != "ball").sum()) if not rf_g.empty else 0,
            "yolo_players": int((yo_g.cls != "ball").sum()) if not yo_g.empty else 0,
            "rfdetr_ball": int((rf_g.cls == "ball").sum()) if not rf_g.empty else 0,
            "yolo_ball": int((yo_g.cls == "ball").sum()) if not yo_g.empty else 0,
        })

    # Scientific verdict summary
    speed_winner = "yolo" if yo_metrics["effective_fps"] >= rf_metrics["effective_fps"] else "rfdetr"
    speed_ratio = round(
        max(yo_metrics["effective_fps"], rf_metrics["effective_fps"])
        / max(0.1, min(yo_metrics["effective_fps"], rf_metrics["effective_fps"])),
        2,
    )
    ball_winner = (
        "rfdetr"
        if rf_metrics["ball_detection_rate_pct"] > yo_metrics["ball_detection_rate_pct"]
        else ("yolo" if yo_metrics["ball_detection_rate_pct"] > rf_metrics["ball_detection_rate_pct"] else "tie")
    )
    player_winner = (
        "rfdetr"
        if rf_metrics["avg_players_per_frame"] > yo_metrics["avg_players_per_frame"]
        else ("yolo" if yo_metrics["avg_players_per_frame"] > rf_metrics["avg_players_per_frame"] else "tie")
    )

    return {
        "benchmark_id": bench_id,
        "video_filename": video_path.name,
        "duration_sec": round(duration_sec, 2),
        "resolution": resolution,
        "batch_size": batch_size,
        "rfdetr": rf_metrics,
        "yolo": yo_metrics,
        "mean_player_iou_agreement": mean_iou,
        "winners": {
            "speed": speed_winner,
            "speed_multiplier": speed_ratio,
            "ball_detection": ball_winner,
            "player_recall": player_winner,
        },
        "sample_frames": sample_pairs,
    }
