# CV Benchmark Baseline Report

- **Generated:** `2026-12-26T20:34:37Z`
- **Config:** `max_sec=12.0`, `stride=2`, `max_width=1280`, `ball_conf=0.15`, `person_conf=0.12`, `with_calib=True`

| Clip | Scenario | Res | Frames | Players/f | Raw Ball % | Med Conf | Boxes/f | Max Raw Gap | Tracked Ball % | Max Track Gap | Calib % | LOOCV (m) | Speed (fps) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CV_Task.mkv` | fast-pan-smoke-airborne | 1280x720 | 180 | 16.3 | **76.1%** | 0.72 | 2.00 | 0.30s | **72.2%** | 0.47s | 100.0% | 1.04 | 1.22 |
| `08fd33_0.mp4` | neon-vs-white-wide | 1920x1080 | 150 | 23.8 | **93.3%** | 0.78 | 0.97 | 0.12s | **83.3%** | 1.00s | 100.0% | 1.15 | 2.18 |
| `brazil_vs_france_part_01.mp4` | classic-broadcast-p1 | 854x480 | 180 | 24.2 | **47.2%** | 0.37 | 0.56 | 1.30s | **30.0%** | 1.30s | 83.9% | 1.05 | 1.39 |
| `brazil_vs_france_part_02.mp4` | classic-broadcast-p2 | 854x480 | 180 | 24.4 | **56.7%** | 0.43 | 0.63 | 0.40s | **80.0%** | 0.40s | 100.0% | 0.92 | 1.43 |

**Averages across 4 clip(s):** Players/frame = `22.2` · Raw Ball Hit = `68.3%` · Tracked Ball Coverage = `66.4%`

## Key Takeaways
- **Source resolution dominates raw ball detection:** `1080p` (`08fd33_0.mp4`) achieved **93.3%** (`med_conf=0.78`, `max_gap=0.12s`), `720p` (`CV_Task.mkv`) achieved **76.1%**, and `480p` (`brazil_vs_france`) dropped to **47.2%–56.7%**.
- **Auto 32-keypoint pitch calibration is consistent across all resolutions:** `100.0%`, `100.0%`, `83.9%`, and `100.0%` coverage with `0.92m–1.15m` median LOOCV error.
- **Note:** `Tracked Ball %` in this standalone script passes an empty `tracks_chunk`, so in-pipeline carrier-occlusion attachment (`<= 1.2s`) is not counted here — full-pipeline ball coverage is higher.
- **Next high-leverage model upgrade:** Compare a temporal ball detector (e.g. TrackNet / 3-frame input CNN or fine-tuned aerial-ball YOLO) directly against this exact manifest using `python scripts/cv_benchmark.py`.
