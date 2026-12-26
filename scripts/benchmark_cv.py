"""Reproducible Football CV benchmark protocol runner on frozen local clips.

Measures detection, pitch calibration error vs manual ground truth (`cal_08fd33.json`),
intra-chunk tracking retention & 5s audit stability, event sanity, and runtime/VRAM.
Does NOT alter production state.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "apps"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(ROOT / "modules" / "cv" / "step_04_event_extraction_and_41_features" / "pitch_replay" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "modules" / "cv" / "step_04_event_extraction_and_41_features" / "pitch_replay" / "src"))
if str(ROOT / "modules" / "cv" / "step_04_event_extraction_and_41_features" / "pitch_replay") not in sys.path:
    sys.path.insert(0, str(ROOT / "modules" / "cv" / "step_04_event_extraction_and_41_features" / "pitch_replay"))

from backend.app.services import cv_service  # noqa: E402
from backend.app.services.ml_service import MLScoutingService  # noqa: E402
from backend.app.services.target_reid import (  # noqa: E402
    TargetAnchorGallery,
    extract_reid_descriptor,
    stitch_and_verify_chunk_tracks,
)
from pitch_replay.extract.auto_pitch import roboflow_pitch_coords_32  # noqa: E402
from pitch_replay.extract.calibration import load_calibration, validate_calibration  # noqa: E402
from pitch_replay.extract.homography import project  # noqa: E402


def bench_pitch_calibration(clip: Path, cal_path: Path, pitch_weights: Path) -> dict:
    from ultralytics import YOLO

    cal = load_calibration(cal_path)
    fits = validate_calibration(cal)
    coords_32 = roboflow_pitch_coords_32(cal.pitch_length, cal.pitch_width)
    ym = YOLO(str(pitch_weights))
    cap = cv2.VideoCapture(str(clip))
    errs = []
    latencies = []
    inlier_counts = []
    try:
        for kf in cal.keyframes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, kf.frame)
            ok, im = cap.read()
            if not ok or im is None:
                continue
            t0 = time.perf_counter()
            pred = ym.predict(im, verbose=False, device="0" if torch.cuda.is_available() else "cpu")[0]
            latencies.append((time.perf_counter() - t0) * 1000.0)
            kp = pred.keypoints
            if kp is None or len(kp.xy) == 0:
                continue
            xy = kp.xy[0].cpu().numpy()
            conf = kp.conf[0].cpu().numpy()
            good = conf >= 0.5
            inlier_counts.append(int(good.sum()))
            gt_H = fits[kf.frame].H
            for idx in np.flatnonzero(good):
                if idx < len(coords_32):
                    canon_pt = coords_32[idx]
                    pred_pitch = project(gt_H, xy[idx : idx + 1])[0]
                    errs.append(float(np.linalg.norm(pred_pitch - canon_pt)))
    finally:
        cap.release()
    return {
        "keyframes_evaluated": len(latencies),
        "avg_detected_kpts": round(float(np.mean(inlier_counts)), 2) if inlier_counts else 0.0,
        "median_pitch_error_m": round(float(np.median(errs)), 3) if errs else None,
        "mean_ms_per_keyframe": round(float(np.mean(latencies)), 2) if latencies else None,
    }


def bench_frame0_blur_regression() -> dict:
    """Reproduce aca7d9080ac0 bug: single-frame shadow/occlusion at frame 0 of a chunk."""
    im_clean = np.zeros((240, 320, 3), dtype=np.uint8)
    im_clean[:, :] = (34, 139, 34)
    im_clean[60:95, 70:94] = (20, 20, 230)
    im_clean[95:120, 70:94] = (240, 240, 240)

    # Frame 0 occluded/shadowed momentarily (darkened / mismatched jersey), frames 1..149 clean
    im_occ = np.zeros((240, 320, 3), dtype=np.uint8)
    im_occ[:, :] = (34, 139, 34)
    im_occ[60:120, 70:94] = (25, 25, 25)

    anchor_desc = extract_reid_descriptor(im_clean, 70, 52, 94, 122)
    gal = TargetAnchorGallery(primary_desc=anchor_desc, ema_desc=anchor_desc, audit_interval_sec=5.0)
    rows = [(f, 70.0, 52.0, 94.0, 122.0, 0.9, "person", 13) for f in range(150)]
    df = pd.DataFrame(rows, columns=cv_service.DET_COLUMNS + ["track_id"])
    fmap = {f: (im_occ if f == 0 else im_clean) for f in range(150)}

    stitched, used_tid, diag = stitch_and_verify_chunk_tracks(
        tracks_chunk=df,
        frame_img_map=fmap,
        frame_offset=0,
        target_tid=13,
        gallery=gal,
        fps=15.0,
        eff_fps=15.0,
        embedder=None,
    )
    retained = int((stitched["track_id"] == used_tid).sum())
    return {
        "input_frames": 150,
        "retained_frames": retained,
        "retention_pct": round((retained / 150.0) * 100.0, 1),
        "switches_caught": diag["siglip_switches_caught"],
    }


def bench_end_to_end_30s(clip: Path) -> dict:
    ml = MLScoutingService()
    ml.try_load()
    with tempfile.TemporaryDirectory() as tmp:
        jdir = Path(tmp) / "job"
        jdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        cands, _, _, _ = cv_service.generate_preview_for_job(clip, jdir, "bench_30s")
        t_prev = time.perf_counter() - t0
        assert cands, "No preview candidates found"
        target_tid = cands[0].track_id

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        rep = cv_service.run_full_video_analysis(
            video_path=clip,
            job_dir=jdir,
            job_id="bench_30s",
            player_name="Benchmark Player",
            position_group="MID",
            player_age=22.0,
            height_cm=178.0,
            weight_kg=73.0,
            league_power_rating=80.0,
            target_track_id=target_tid,
            use_vlm=False,
            calibration_path=None,
            ml_service=ml,
        )
        t_full = time.perf_counter() - t1
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0

    return {
        "preview_sec": round(t_prev, 2),
        "full_30s_sec": round(t_full, 2),
        "peak_vram_gb": peak_vram_gb,
        "selected_track_id": target_tid,
        "active_minutes": rep.telemetry.active_minutes,
        "calibrated": rep.telemetry.calibrated_pitch_metres,
        "top_speed_kmh": rep.telemetry.top_speed_kmh,
        "distance_per90_km": rep.telemetry.distance_per90_km,
        "coverage_pct": rep.telemetry.usable_frame_coverage_pct,
        "shots_total": rep.raw_event_counts.get("shots_total", 0),
        "passes_total": rep.raw_event_counts.get("passes_total", 0),
        "passes_key": rep.raw_event_counts.get("passes_key", 0),
        "target_visibility_pct": getattr(rep.telemetry, "target_visibility_pct", None),
        "calibration_valid_pct": getattr(rep.telemetry, "calibration_valid_pct", None),
        "heatmap_points": len(rep.telemetry.heatmap_points_m or []),
    }


def main() -> None:
    clip = ROOT / "data" / "sample_videos" / "08fd33_0.mp4"
    cal_path = ROOT / "modules" / "cv" / "step_04_event_extraction_and_41_features" / "pitch_replay" / "build" / "cal_08fd33.json"
    pitch_weights = ROOT / "backend" / "data" / "models" / "football-pitch-detection.pt"

    out = {
        "frame0_occlusion_regression": bench_frame0_blur_regression(),
        "pitch_calibration_vs_gt": bench_pitch_calibration(clip, cal_path, pitch_weights),
        "end_to_end_30s_uncalibrated": bench_end_to_end_30s(clip),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
