"""Reusable multi-clip CV benchmark harness for New Galacticos.

Measures objective detection, ball-tracking, player-count, calibration, and speed metrics
across a manifest of local broadcast clips (night/day/wide/close/long) so every future
model change (e.g. TrackNet, fine-tuned YOLO, ByteTrack tuning) is compared by numbers.

Usage:
  # Run on a manifest JSON (copy scripts/cv_benchmark_clips.example.json to *.local.json):
  python scripts/cv_benchmark.py --manifest scripts/cv_benchmark_clips.local.json --with-calib

  # Run directly on explicit local video paths:
  python scripts/cv_benchmark.py --clip "path/to/clip1.mp4" --clip "path/to/clip2.mkv" --max-sec 12 --stride 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "apps") not in sys.path:
    sys.path.insert(0, str(ROOT / "apps"))

from modules.cv.step_01_detection_of_football.detector_ab import YoloDetector  # noqa: E402
from modules.cv.step_05_chunked_video_orchestration.cv.events import _track_and_bridge_ball_chunk  # noqa: E402
from modules.cv.step_05_chunked_video_orchestration.cv.video_io import _read_sampled_frames, validate_video_file  # noqa: E402


def _longest_gap_sec(present_frames: set[int], all_frames: list[int], fps: float) -> float:
    best = 0
    cur = 0
    for f in all_frames:
        if f in present_frames:
            cur = 0
        else:
            cur += 1
            if cur > best:
                best = cur
    return round(best / max(1.0, fps), 2)


def benchmark_clip(
    clip_path: Path,
    *,
    label: str,
    tag: str = "broadcast",
    max_sec: float = 12.0,
    stride: int = 2,
    max_width: int = 1280,
    ball_conf: float = 0.15,
    person_conf: float = 0.12,
    ball_backend: str = "yolo",
    wasb_thresh: float = 0.35,
    batch: int = 8,
    with_calib: bool = False,
) -> dict[str, Any]:
    fps, n_frames_total, width, height = validate_video_file(clip_path)
    full_dur = n_frames_total / max(1.0, fps)
    end_s = min(full_dur, max_sec) if max_sec > 0 else full_dur
    eff_fps = fps / max(1, stride)

    frames = _read_sampled_frames(clip_path, 0.0, end_s, stride=stride, max_width=max_width)
    if not frames:
        raise RuntimeError(f"No frames read from {clip_path}")
    all_f = [int(fi) for fi, _ in frames]
    n_sampled = len(frames)

    t0 = time.time()
    det = YoloDetector(
        resolution=max_width,
        person_conf=person_conf,
        ball_conf=ball_conf,
        batch=batch,
        ball_backend=ball_backend,  # type: ignore[arg-type]
        wasb_thresh=wasb_thresh,
    )
    try:
        dets = det.detect(frames)
    finally:
        det.release()
    det_sec = time.time() - t0

    players = dets[dets.cls != "ball"] if not dets.empty else dets
    balls = dets[dets.cls == "ball"] if not dets.empty else dets

    # Raw ball stats
    ball_hit_frames = set(int(f) for f in balls["frame"].unique().tolist()) if not balls.empty else set()
    raw_ball_hit_pct = round(100.0 * len(ball_hit_frames) / max(1, n_sampled), 1)
    avg_ball_boxes = round(len(balls) / float(max(1, n_sampled)), 2) if not balls.empty else 0.0
    ball_med_conf = round(float(balls.groupby("frame")["confidence"].max().median()), 3) if not balls.empty else 0.0
    raw_max_gap_s = _longest_gap_sec(ball_hit_frames, all_f, fps)

    # Optional auto 32-keypoint calibration coverage
    cal_cov_pct: float | None = None
    cal_loocv_m: float | None = None
    frame_h: dict[int, np.ndarray] | None = None
    if with_calib:
        try:
            from backend.app.core.config import settings
            from modules.cv.services.pitch_calib import AutoPitchCalibrator
            from pitch_replay.tracking import Segment

            weights = settings.jobs_dir.parent / "models" / "football-pitch-detection.pt"
            if weights.is_file():
                cal = AutoPitchCalibrator(weights, batch_size=max(4, batch))
                try:
                    seg = [Segment(all_f[0], all_f[-1], True)]
                    t_cal = players.copy()
                    if not t_cal.empty:
                        t_cal["track_id"] = np.arange(len(t_cal), dtype=np.int64)
                    frame_h, cal_diag = cal.calibrate_chunk(
                        usable_frames=frames,
                        segments=seg,
                        tracks_chunk=t_cal,
                        eff_fps=eff_fps,
                        frame_offset=0,
                    )
                    cal_cov_pct = float(cal_diag.get("coverage_pct", 0.0))
                    cal_loocv_m = cal_diag.get("median_loocv_m")
                finally:
                    cal.release()
        except Exception as exc:
            print(f"[warn] calibration skipped for {label}: {exc}", file=sys.stderr)

    # Clean honest ball tracker stats
    med_h_px = float((players["y2"] - players["y1"]).median()) if not players.empty else 55.0
    tracks_stub = players.iloc[0:0].copy()
    tracks_stub["track_id"] = pd.Series(dtype="int64")
    clean_px, _, clean_state = _track_and_bridge_ball_chunk(
        balls,
        tracks_stub,
        fps=fps,
        eff_fps=eff_fps,
        med_h_px=med_h_px,
        frame_homographies=frame_h,
        all_frames=all_f,
    )
    state_counts = {"observed": 0, "occluded_carrier": 0, "interpolated": 0}
    for s in clean_state.values():
        state_counts[s] = state_counts.get(s, 0) + 1
    tracked_cov_pct = round(100.0 * len(clean_px) / max(1, n_sampled), 1)
    tracked_max_gap_s = _longest_gap_sec(set(clean_px.keys()), all_f, fps)

    return {
        "label": label,
        "tag": tag,
        "source_resolution": f"{width}x{height}",
        "source_fps": round(fps, 2),
        "bench_sec": round(end_s, 1),
        "frames_sampled": n_sampled,
        "eff_fps_sampled": round(eff_fps, 1),
        "players_avg_per_frame": round(len(players) / float(max(1, n_sampled)), 2),
        "raw_ball_hit_pct": raw_ball_hit_pct,
        "raw_ball_med_conf": ball_med_conf,
        "raw_ball_boxes_per_frame": avg_ball_boxes,
        "raw_ball_max_gap_s": raw_max_gap_s,
        "tracked_ball_cov_pct": tracked_cov_pct,
        "tracked_ball_max_gap_s": tracked_max_gap_s,
        "ball_states": state_counts,
        "calib_cov_pct": cal_cov_pct,
        "calib_loocv_m": cal_loocv_m,
        "detect_elapsed_s": round(det_sec, 1),
        "detect_throughput_fps": round(n_sampled / max(1e-3, det_sec), 2),
    }


def _format_markdown(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# CV Benchmark Baseline Report",
        "",
        f"- **Generated:** `{meta['generated_at']}`",
        f"- **Config:** `max_sec={meta['max_sec']}`, `stride={meta['stride']}`, `max_width={meta['max_width']}`, `ball_conf={meta['ball_conf']}`, `person_conf={meta['person_conf']}`, `with_calib={meta['with_calib']}`",
        "",
        "| Clip | Scenario | Res | Frames | Players/f | Raw Ball % | Med Conf | Boxes/f | Max Raw Gap | Tracked Ball % | Max Track Gap | Calib % | LOOCV (m) | Speed (fps) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        cal_s = f"{r['calib_cov_pct']:.1f}%" if r["calib_cov_pct"] is not None else "n/a"
        loocv_s = f"{r['calib_loocv_m']:.2f}" if r["calib_loocv_m"] is not None else "n/a"
        lines.append(
            f"| `{r['label']}` | {r['tag']} | {r['source_resolution']} | {r['frames_sampled']} "
            f"| {r['players_avg_per_frame']:.1f} | **{r['raw_ball_hit_pct']:.1f}%** | {r['raw_ball_med_conf']:.2f} "
            f"| {r['raw_ball_boxes_per_frame']:.2f} | {r['raw_ball_max_gap_s']:.2f}s | **{r['tracked_ball_cov_pct']:.1f}%** "
            f"| {r['tracked_ball_max_gap_s']:.2f}s | {cal_s} | {loocv_s} | {r['detect_throughput_fps']:.2f} |"
        )
    if rows:
        avg_raw = float(np.mean([r["raw_ball_hit_pct"] for r in rows]))
        avg_trk = float(np.mean([r["tracked_ball_cov_pct"] for r in rows]))
        avg_pl = float(np.mean([r["players_avg_per_frame"] for r in rows]))
        lines.extend([
            "",
            f"**Averages across {len(rows)} clip(s):** Players/frame = `{avg_pl:.1f}` · Raw Ball Hit = `{avg_raw:.1f}%` · Tracked Ball Coverage = `{avg_trk:.1f}%`",
        ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-clip CV benchmark harness for New Galacticos.")
    parser.add_argument("--manifest", type=Path, help="JSON list of {label, tag, path} clip entries.")
    parser.add_argument("--clip", action="append", default=[], help="Direct path to a local video clip (repeatable).")
    parser.add_argument("--max-sec", type=float, default=12.0, help="Seconds per clip to sample (0 = full clip).")
    parser.add_argument("--stride", type=int, default=2, help="Frame sampling stride (2 ~ 15fps on 30fps video).")
    parser.add_argument("--max-width", type=int, default=1280, help="Inference width.")
    parser.add_argument("--ball-conf", type=float, default=0.15, help="Ball confidence threshold.")
    parser.add_argument("--person-conf", type=float, default=0.12, help="Player confidence threshold (ByteTrack Stage-2).")
    parser.add_argument("--ball-backend", choices=["yolo", "wasb", "hybrid"], default="yolo", help="Ball detector backend.")
    parser.add_argument("--wasb-thresh", type=float, default=0.35, help="WASB-SBDT heatmap peak threshold.")
    parser.add_argument("--batch", type=int, default=8, help="GPU batch size.")
    parser.add_argument("--with-calib", action="store_true", help="Also run Auto 32-keypoint calibration.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown summary output path.")
    args = parser.parse_args()

    entries: list[dict[str, str]] = []
    if args.manifest and args.manifest.is_file():
        entries.extend(json.loads(args.manifest.read_text(encoding="utf-8")))
    for p_str in args.clip:
        p = Path(p_str)
        entries.append({"label": p.name, "tag": "cli", "path": str(p)})
    if not entries:
        raise SystemExit("Provide --manifest <file.json> or at least one --clip <video>.")

    results: list[dict[str, Any]] = []
    for e in entries:
        p = Path(e["path"])
        if not p.is_file():
            print(f"[skip] missing clip: {p}", file=sys.stderr)
            continue
        print(f"Benchmarking {e['label']} ({e.get('tag', 'clip')}) ...", flush=True)
        res = benchmark_clip(
            p,
            label=e["label"],
            tag=e.get("tag", "broadcast"),
            max_sec=args.max_sec,
            stride=args.stride,
            max_width=args.max_width,
            ball_conf=args.ball_conf,
            person_conf=args.person_conf,
            ball_backend=args.ball_backend,
            wasb_thresh=args.wasb_thresh,
            batch=args.batch,
            with_calib=args.with_calib,
        )
        results.append(res)
        print(
            f"  -> players/f={res['players_avg_per_frame']:.1f} raw_ball={res['raw_ball_hit_pct']:.1f}% "
            f"tracked_ball={res['tracked_ball_cov_pct']:.1f}% calib={res['calib_cov_pct']} fps={res['detect_throughput_fps']:.2f}",
            flush=True,
        )

    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_sec": args.max_sec,
        "stride": args.stride,
        "max_width": args.max_width,
        "ball_conf": args.ball_conf,
        "person_conf": args.person_conf,
        "ball_backend": args.ball_backend,
        "wasb_thresh": args.wasb_thresh,
        "with_calib": args.with_calib,
    }
    md = _format_markdown(results, meta)
    print("\n" + md)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"meta": meta, "clips": results}, indent=2), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
