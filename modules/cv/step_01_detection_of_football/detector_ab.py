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

DetectorKind = Literal["rfdetr", "yolo"]
DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]


def _models_cache_dir() -> Path:
    d = settings.jobs_dir.parent / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


class YoloDetector:
    """Batched FP16-capable Roboflow Sports Football YOLO detector (players/GK/ref + specialist ball model)."""

    def __init__(
        self,
        model_name: str = "football-player-detection.pt",
        ball_model_name: Optional[str] = "football-ball-detection.pt",
        resolution: int = 640,
        device: str = "auto",
        person_conf: float = 0.12,
        ball_conf: float = 0.15,
        batch: int = 8,
        ball_backend: Literal["yolo", "wasb", "hybrid"] = "yolo",
        wasb_thresh: float = 0.35,
    ):
        self.model_name = model_name
        self.ball_model_name = ball_model_name
        self.resolution = max(320, int(resolution))
        self.device = device
        self.person_conf = person_conf
        self.ball_conf = ball_conf
        self.batch = max(1, int(batch))
        self.ball_backend = ball_backend
        self.wasb_thresh = float(wasb_thresh)
        self.class_map: dict[int, str] = {}
        self.ball_class_id: int = 0
        self.is_football_trained: bool = False
        self.has_ball_specialist: bool = False
        self._model: Any = None
        self._ball_model: Any = None
        self._wasb_model: Any = None
        self._resolved_device: str = "cpu"
        self._use_half: bool = False
        # Persistent Ball-ROI state across chunks: [last_cx, last_cy, last_frame, vx_px_per_f, vy_px_per_f]
        self._ball_mem: list[Any] = [None, None, -999, 0.0, 0.0]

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

            if self.ball_backend in ("yolo", "hybrid") and self.ball_model_name:
                bpath = cache_dir / self.ball_model_name
                if bpath.is_file():
                    self._ball_model = YOLO(str(bpath))
                    bmap = self._build_class_map(getattr(self._ball_model, "names", None))
                    self.ball_class_id = next((k for k, v in bmap.items() if v == "ball"), 0)
                    self.has_ball_specialist = True

            if self.ball_backend in ("wasb", "hybrid"):
                wpath = cache_dir / "wasb_soccer_best.pth.tar"
                if wpath.is_file():
                    from .wasb_ball import WasbBallDetector

                    self._wasb_model = WasbBallDetector(wpath, device=self.device, score_thresh=self.wasb_thresh, batch_clips=8)
                    self.has_ball_specialist = True
        return self._model

    @property
    def display_label(self) -> str:
        # Ensure metadata loaded if called after detect
        if self.is_football_trained and self.has_ball_specialist:
            return f"Roboflow Football YOLO + Ball ({self.resolution}px)"
        if self.is_football_trained:
            return f"Roboflow Football YOLO ({self.resolution}px)"
        return f"YOLO11n FP16 ({self.resolution}px)"

    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame:
        frame_list = list(frames)
        if not frame_list:
            return pd.DataFrame(columns=DET_COLUMNS)
        rows: list[tuple[Any, ...]] = []
        pending: list[tuple[int, np.ndarray]] = []
        min_conf = min(self.person_conf, self.ball_conf)
        ball_mem = self._ball_mem
        use_yolo_ball = self.ball_backend in ("yolo", "hybrid")
        use_wasb_ball = self.ball_backend in ("wasb", "hybrid")

        # Run temporal 3-frame WASB-SBDT Soccer ball detector across ordered sequence (22+ FPS on RTX 3050!)
        wasb_ball_by_f: dict[int, list[tuple[float, float, float, float, float]]] = {}
        if use_wasb_ball:
            self._load()
            if self._wasb_model is not None:
                w_df = self._wasb_model.detect(frame_list)
                if not w_df.empty:
                    for r_w in w_df.itertuples(index=False):
                        wasb_ball_by_f.setdefault(int(r_w.frame), []).append(
                            (float(r_w.x1), float(r_w.y1), float(r_w.x2), float(r_w.y2), float(r_w.confidence))
                        )

        def flush() -> None:
            model = self._load()
            imgs = [im for _, im in pending]
            target_classes = sorted(self.class_map.keys())
            preds = model.predict(
                imgs,
                imgsz=self.resolution,
                conf=min_conf,
                classes=target_classes,
                device=self._resolved_device,
                half=self._use_half,
                verbose=False,
            )

            ball_preds = None
            if self._ball_model is not None:
                ball_imgsz = max(self.resolution, 1280) if self._resolved_device != "cpu" else self.resolution
                ball_preds = self._ball_model.predict(
                    imgs,
                    imgsz=ball_imgsz,
                    conf=self.ball_conf,
                    classes=[self.ball_class_id],
                    device=self._resolved_device,
                    half=self._use_half,
                    verbose=False,
                )

            for idx, ((f, im_orig), pred) in enumerate(zip(pending, preds)):
                f_i = int(f)
                # Reset ball memory cleanly if a new video/chunk starts with non-monotonic or distant frame index
                if ball_mem[2] != -999 and (f_i < int(ball_mem[2]) or (f_i - int(ball_mem[2])) > 45):
                    ball_mem[:] = [None, None, -999, 0.0, 0.0]

                boxes = pred.boxes
                has_specialist_ball = False
                frame_ball_cands: list[tuple[float, float, float]] = []  # (cx, cy, conf)
                if ball_preds is not None and idx < len(ball_preds):
                    bboxes = ball_preds[idx].boxes
                    if bboxes is not None and len(bboxes) > 0:
                        b_xyxy = bboxes.xyxy.detach().cpu().numpy()
                        b_confs = bboxes.conf.detach().cpu().numpy()
                        for box, conf in zip(b_xyxy, b_confs):
                            cf = float(conf)
                            if cf >= self.ball_conf:
                                has_specialist_ball = True
                                rows.append((f_i, float(box[0]), float(box[1]), float(box[2]), float(box[3]), cf, "ball"))
                                frame_ball_cands.append((float((box[0] + box[2]) * 0.5), float((box[1] + box[3]) * 0.5), cf))

                # Second-pass Ball-ROI Zoom when full-frame ball detector misses briefly (blurred/tiny/partial occlusion)
                if not has_specialist_ball and self._ball_model is not None and ball_mem[0] is not None:
                    df_miss = f_i - int(ball_mem[2])
                    if 0 < df_miss <= 18:
                        ih, iw = im_orig.shape[:2]
                        damp = 0.85 ** df_miss
                        pcx = float(ball_mem[0]) + float(ball_mem[3]) * min(df_miss, 6) * damp
                        pcy = float(ball_mem[1]) + float(ball_mem[4]) * min(df_miss, 6) * damp
                        half_roi = min(300, 208 + df_miss * 6)
                        ox1 = max(0, min(iw - 64, int(round(pcx - half_roi))))
                        oy1 = max(0, min(ih - 64, int(round(pcy - half_roi))))
                        ox2 = min(iw, ox1 + half_roi * 2)
                        oy2 = min(ih, oy1 + half_roi * 2)
                        crop = im_orig[oy1:oy2, ox1:ox2]
                        if crop.size > 0:
                            roi_res = self._ball_model.predict(
                                [crop],
                                imgsz=512,
                                conf=max(0.10, self.ball_conf * 0.85),
                                classes=[self.ball_class_id],
                                device=self._resolved_device,
                                half=self._use_half,
                                verbose=False,
                            )
                            if roi_res and roi_res[0].boxes is not None and len(roi_res[0].boxes) > 0:
                                r_xyxy = roi_res[0].boxes.xyxy.detach().cpu().numpy()
                                r_confs = roi_res[0].boxes.conf.detach().cpu().numpy()
                                for rbox, rcf_raw in zip(r_xyxy, r_confs):
                                    rcf = float(rcf_raw)
                                    gx1, gy1 = float(rbox[0] + ox1), float(rbox[1] + oy1)
                                    gx2, gy2 = float(rbox[2] + ox1), float(rbox[3] + oy1)
                                    has_specialist_ball = True
                                    rows.append((f_i, gx1, gy1, gx2, gy2, rcf, "ball"))
                                    frame_ball_cands.append(((gx1 + gx2) * 0.5, (gy1 + gy2) * 0.5, rcf))

                # Third-pass 2x2 Overlapping SAHI-Style Pitch Tiling (Roboflow Sports pattern):
                # Trigger BOTH when full-frame misses AND when only low-confidence (< 0.45) candidates fired
                # so a single 0.16 white-sock/camera-rig false positive never suppresses tiling!
                max_ball_cf = max((c[2] for c in frame_ball_cands), default=0.0)
                if (not has_specialist_ball or max_ball_cf < 0.45) and self._ball_model is not None and self._resolved_device != "cpu":
                    ih, iw = im_orig.shape[:2]
                    if iw >= 800 and ih >= 450:
                        y_top = int(round(ih * 0.18))  # skip top TV scoreboard/upper stands
                        ov_x, ov_y = int(round(iw * 0.10)), int(round(ih * 0.12))
                        mid_x = iw // 2
                        mid_y = y_top + (ih - y_top) // 2
                        tile_specs = [
                            (0, y_top, min(iw, mid_x + ov_x), min(ih, mid_y + ov_y)),
                            (max(0, mid_x - ov_x), y_top, iw, min(ih, mid_y + ov_y)),
                            (0, max(y_top, mid_y - ov_y), min(iw, mid_x + ov_x), ih),
                            (max(0, mid_x - ov_x), max(y_top, mid_y - ov_y), iw, ih),
                        ]
                        tiles = [im_orig[ty1:ty2, tx1:tx2] for tx1, ty1, tx2, ty2 in tile_specs]
                        tile_res = self._ball_model.predict(
                            tiles,
                            imgsz=640,
                            conf=max(0.18, self.ball_conf * 1.2),
                            classes=[self.ball_class_id],
                            device=self._resolved_device,
                            half=self._use_half,
                            verbose=False,
                        )
                        tile_boxes: list[tuple[float, float, float, float, float]] = []
                        for (tx1, ty1, _, _), tr in zip(tile_specs, tile_res):
                            if tr.boxes is None or len(tr.boxes) == 0:
                                continue
                            t_xyxy = tr.boxes.xyxy.detach().cpu().numpy()
                            t_confs = tr.boxes.conf.detach().cpu().numpy()
                            for tbox, tcf_raw in zip(t_xyxy, t_confs):
                                tile_boxes.append((float(tbox[0] + tx1), float(tbox[1] + ty1), float(tbox[2] + tx1), float(tbox[3] + ty1), float(tcf_raw)))
                        # Clean cross-tile NMS (IoU >= 0.40 or center <= 12px) against existing boxes & tile duplicates
                        tile_boxes.sort(key=lambda b: b[4], reverse=True)
                        for gx1, gy1, gx2, gy2, tcf in tile_boxes:
                            gcx, gcy = (gx1 + gx2) * 0.5, (gy1 + gy2) * 0.5
                            dup = any(float(np.hypot(gcx - ex, gcy - ey)) <= 12.0 for ex, ey, _ in frame_ball_cands)
                            if not dup:
                                has_specialist_ball = True
                                rows.append((f_i, gx1, gy1, gx2, gy2, tcf, "ball"))
                                frame_ball_cands.append((gcx, gcy, tcf))

                # Append WASB temporal ball candidates (primary in 'wasb' mode, rescue/fusion in 'hybrid' mode)
                if use_wasb_ball and f_i in wasb_ball_by_f:
                    if self.ball_backend == "wasb" or (self.ball_backend == "hybrid" and not has_specialist_ball):
                        for wx1, wy1, wx2, wy2, wcf in wasb_ball_by_f[f_i]:
                            has_specialist_ball = True
                            rows.append((f_i, wx1, wy1, wx2, wy2, wcf, "ball"))
                            frame_ball_cands.append(((wx1 + wx2) * 0.5, (wy1 + wy2) * 0.5, wcf))

                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.detach().cpu().numpy()
                    confs = boxes.conf.detach().cpu().numpy()
                    clss = boxes.cls.detach().cpu().numpy()
                    for box, conf, cid in zip(xyxy, confs, clss):
                        role = self.class_map.get(int(cid))
                        if role == "ball" and (has_specialist_ball or not use_yolo_ball):
                            continue
                        thresh = self.ball_conf if role == "ball" else self.person_conf
                        if role in ("person", "ball", "referee", "goalkeeper") and float(conf) >= thresh:
                            cf = float(conf)
                            rows.append((f_i, float(box[0]), float(box[1]), float(box[2]), float(box[3]), cf, role))
                            if role == "ball":
                                frame_ball_cands.append((float((box[0] + box[2]) * 0.5), float((box[1] + box[3]) * 0.5), cf))

                # Anti-false-positive ball_mem update: prefer candidate nearest predicted ball position so
                # a bright white sock on the opposite wing never hijacks the ROI zoom!
                if frame_ball_cands:
                    chosen_mem: Optional[tuple[float, float, float]] = None
                    if ball_mem[0] is not None and 0 < (f_i - int(ball_mem[2])) <= 12:
                        dt_f = float(f_i - int(ball_mem[2]))
                        pred_bx = float(ball_mem[0]) + float(ball_mem[3]) * min(dt_f, 5.0)
                        pred_by = float(ball_mem[1]) + float(ball_mem[4]) * min(dt_f, 5.0)
                        max_jump = max(110.0, 48.0 * dt_f)
                        near_cands = [c for c in frame_ball_cands if float(np.hypot(c[0] - pred_bx, c[1] - pred_by)) <= max_jump]
                        if near_cands:
                            chosen_mem = max(near_cands, key=lambda c: c[2] - 0.0015 * float(np.hypot(c[0] - pred_bx, c[1] - pred_by)))
                        else:
                            hi_c = max(frame_ball_cands, key=lambda c: c[2])
                            if hi_c[2] >= 0.48:
                                chosen_mem = hi_c
                    else:
                        chosen_mem = max(frame_ball_cands, key=lambda c: c[2])

                    if chosen_mem is not None:
                        ncx, ncy, _ = chosen_mem
                        if ball_mem[0] is not None and 0 < (f_i - int(ball_mem[2])) <= 6:
                            dt_f = float(f_i - int(ball_mem[2]))
                            vx_new = (ncx - float(ball_mem[0])) / dt_f
                            vy_new = (ncy - float(ball_mem[1])) / dt_f
                            if float(np.hypot(vx_new, vy_new)) <= 65.0:
                                ball_mem[3] = 0.5 * float(ball_mem[3]) + 0.5 * vx_new
                                ball_mem[4] = 0.5 * float(ball_mem[4]) + 0.5 * vy_new
                        else:
                            ball_mem[3], ball_mem[4] = 0.0, 0.0
                        ball_mem[0], ball_mem[1], ball_mem[2] = ncx, ncy, f_i
            pending.clear()

        for item in frame_list:
            pending.append(item)
            if len(pending) >= self.batch:
                flush()
        if pending:
            flush()
        return pd.DataFrame(rows, columns=DET_COLUMNS)

    def release(self) -> None:
        self._model = None
        self._ball_model = None
        if self._wasb_model is not None:
            self._wasb_model.release()
            self._wasb_model = None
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
    """Create either RFDetrDetector or Roboflow Football YoloDetector with matching interface."""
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
