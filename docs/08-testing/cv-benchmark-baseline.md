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

## Head-to-Head Experiment: `YOLO` vs `WASB-SBDT (Soccer)` vs `Hybrid`
Tested official BMVC 2023 `nttcom/WASB-SBDT` (`wasb_soccer_best.pth.tar`, 6.1 MB, 3-frame temporal HRNet @ `512x288`, `strict=True`) on the exact same 4 clips (`max_sec=12`, `stride=2`):

| Clip | Res | `YOLO` Raw / Tracked | `WASB` Raw / Tracked | `Hybrid` Raw / Tracked | `YOLO` fps | `WASB` fps | `Hybrid` fps |
|---|---|---:|---:|---:|---:|---:|---:|
| `CV_Task.mkv` (smoke + white LED) | `1280x720` | `76.1% / 72.2%` | `78.3% / 73.3%` | **`93.9% / 86.1%`** | `1.22` | `4.20` | `1.41` |
| `08fd33_0.mp4` | `1920x1080` | `93.3% / 83.3%` | `89.3% / 80.7%` | **`96.0% / 100.0%`** | `2.18` | `2.98` | `3.88` |
| `brazil_vs_france_part_01.mp4` | `854x480` | `47.2% / 30.0%` | `74.4% / 76.1%` | **`81.1% / 76.1%`** | `1.39` | `2.91` | `3.76` |
| `brazil_vs_france_part_02.mp4` | `854x480` | `56.7% / 80.0%` | `80.6% / 45.6%` | **`85.0% / 85.0%`** | `1.43` | `3.25` | `3.93` |
| **Average (4 clips)** | — | `68.3% / 66.4%` | `80.7% / 68.9%` | **`89.0% / 86.8%`** | `1.56` | `3.34` | `3.25` |

### Critical Visual Audit Finding (Why Raw Hit % Alone Can Mislead!)
Side-by-side visual inspection of `CV_Task.mkv` (`05s–15.5s` @ 30fps: `YOLO 64.1%` in `173.9s` vs `WASB 73.3%` in `7.2s = 44 FPS`) showed:
- **On `CV_Task.mkv` (loud white Arabic LED banners + smoke):** Raw `WASB` fired **2–4 green false-positive dots/frame on the white LED banner/crowd text** (e.g. `05.47s`, `07.47s`, `08.47s`, `12.47s–15.47s`), whereas `YOLO` stayed far cleaner on the pitch grass!
- **Takeaway & Default Policy:** Keep **`ball_backend="yolo"`** as the safe default.

---

## Track 1 — Pitch-Masked Verification (`CV_Task.mkv`, `05s–15.5s` @ 30fps, 315 frames)
Applied Auto 32-keypoint Homography pitch-bounds masking (`|x| <= 53.3m`, `|y| <= 34.3m`; calibration `100.0%`, `LOOCV = 1.13m`) to strip all off-pitch LED banners and crowd text before scoring:

| Model | Raw Boxes (Hit %) | **Pitch-Masked Boxes (Hit %)** | Off-Pitch LED/Crowd Dropped | Speed |
|---|---:|---:|---:|---:|
| **`YOLO` (1-frame)** | `294` (`64.1%`) | **`279` (`60.6%`)** | **`15` (`5.1%`)** | `3.4 FPS` |
| `WASB` (3-frame) | `691` (`73.3%`) | `37` (`10.2%`) | **`654` (`94.6%`)** | `52.5 FPS` |
| `Hybrid (Y+W)` | `476` (`84.1%`) | `288` (`63.2%`) | `188` (`39.5%`) | `3.2 FPS` |

**Honest visual finding (`masked_3way_05s_15s.mp4`):**
- Pitch masking **completely eliminated** `WASB`'s white LED/crowd dots on the banner.
- However, once stripped of banner hallucinations, out-of-the-box `WASB` dropped from `73.3%` down to **`10.2%`** on `CV_Task.mkv` (only `2/11` sampled seconds showed a dot on the pitch). `YOLO` remained the clear winner (**`60.6%`** inside the pitch).

---

## Track 3 — Official Soccer Model Zoo Pitch-Masked Shootout (`nttcom/WASB-SBDT`, `strict=True`)
All 4 pretrained checkpoints loaded cleanly with `strict=True` and were benchmarked **with Homography pitch-bounds masking** against `YOLO`:

### `CV_Task.mkv` (`05s–15.5s`, 315 frames, `1280×720`, smoke + white Arabic LED banners)
| Model | Size | Architecture | Raw % -> **Masked %** | Off-Pitch Dropped | Masked Boxes/f | Med Conf | Speed |
|---|---:|---|---:|---:|---:|---:|---:|
| **`YOLO` (baseline)** | — | 1-frame YOLO | `64.1%` -> **`60.6%`** | **`5.1%`** | `0.89` | `0.37` | `4.6 FPS` |
| `ResTrackNetV2` | `4.85 MB` | 3-frame `512×288` (sigmoid) | `51.7%` -> `15.6%` | `82.9%` | `0.22` | `0.53` | **`87.7 FPS`** |
| `WASB (HRNet)` | `5.82 MB` | 3-frame `512×288` (sigmoid) | `73.3%` -> `10.2%` | `94.6%` | `0.12` | `0.53` | `69.3 FPS` |
| `TrackNetV2` | `43.31 MB` | 3-frame `512×288` (sigmoid) | `81.0%` -> `4.1%` | `98.3%` | `0.04` | `0.50` | `60.3 FPS` |
| `DeepBall-L` | `3.94 MB` | 1-frame `1280×720` (softmax) | `2.2%` -> `1.3%` | `42.9%` | `0.01` | `0.49` | `11.7 FPS` |

### `brazil_vs_france_part_01.mp4` (`0s–12s`, `stride=2`, 180 frames, `854×480`, low-res broadcast)
Calibration: `96.1%` coverage, `LOOCV = 0.913m`.

| Model | Raw % -> **Masked %** | Off-Pitch Dropped | Masked Boxes/f | Med Conf | Speed |
|---|---:|---:|---:|---:|---:|
| **`YOLO` (baseline)** | `47.2%` -> **`40.6%`** | **`24.8%`** | `0.42` | `0.36` | `3.8 FPS` |
| `DeepBall-L` | `76.1%` -> **`35.0%`** | `52.2%` | `0.66` | `0.71` | `26.7 FPS` |
| `ResTrackNetV2` | `90.0%` -> `32.2%` | `72.6%` | `0.72` | `0.68` | **`96.1 FPS`** |
| `TrackNetV2` | `81.7%` -> `29.4%` | `74.6%` | `0.67` | `0.69` | `64.5 FPS` |
| `WASB (HRNet)` | `68.3%` -> `26.1%` | `81.5%` | `0.34` | `0.68` | `73.0 FPS` |

**Decision:** Keep `modules/cv/` lean with **`ball_backend="yolo"` as the default**. None of the 4 pretrained off-the-shelf zoo checkpoints beat `YOLO` once pitch-masked (all shed `72%–98%` of detections as off-pitch hallucinations on broadcast LED/crowd textures). The domain gap is clear: winning requires **domain fine-tuning with hard negatives** (Track 2).

---

## Track 2 — Fine-Tuning & Hard-Negative Labeling Suite (`RTX 3050 6GB`)
Both scripts are verified (`py_compile` clean + GPU smoke-tests passed):
- `WASB` GPU smoke test: **`loss=0.01538`, `step_time=5.22s`, `peak_vram=1050 MB` (`cuda:0`)**.
- `YOLO` GPU smoke test: loaded `football-ball-detection.pt` (`classes={0: 'ball'}`).

### Workflow (Strict Clip-Level `Train != Val` Split)
```powershell
# 1. Label real frames + Hard Negatives (Space/N = no ball: LED banners, smoke, white socks)
.\.venv\Scripts\python.exe scripts\label_ball_frames.py `
  --train-clip "apps\backend\data\jobs\b3a112f5619f\source.mkv" `
  --train-clip "apps\backend\data\jobs\88efcbcb25b8\source.mp4" `
  --val-clip   "apps\backend\data\jobs\f9e3a1ee7dde\source.mp4" `
  --out-dir data\ball_finetune_dataset --step 6 --max-per-clip 80

# 2. Fine-tune WASB (3-frame HRNet, weighted BCE, AMP fp16, ~1 GB VRAM)
.\.venv\Scripts\python.exe scripts\finetune_ball_models.py --target wasb --dataset data\ball_finetune_dataset --epochs 12 --batch 4

# 3. Fine-tune YOLO (freeze=10 backbone, AMP fp16)
.\.venv\Scripts\python.exe scripts\finetune_ball_models.py --target yolo --dataset data\ball_finetune_dataset --epochs 25 --imgsz 960 --batch 4
```

### Optional Open Public Soccer-Ball Datasets / Checkpoints for Bootstrapping
- `Adit-jain/Soccana_player_ball_detection_v1` (Hugging Face — 25K YOLO soccer dataset)
- `kmouts/SoccerNet_v3_H250` (GitHub/Zenodo — SoccerNet v3 long-shot YOLO subset)
- `acatorcini/yolov9-soccer-ball` & `martinjolif/yolo-football-ball-detection` (Hugging Face — tiny-ball YOLO checkpoints)

---

## Postmortem & Root-Cause Fixes (`2026-12-27`)
See [cv-postmortem-and-fixes.md](cv-postmortem-and-fixes.md) for the full forensic audit comparing our code against upstream `pitch_replay`, `Roboflow Sports`, and `nttcom/WASB-SBDT`, including the `warp_bytetrack_state` velocity fix (`YOLO CZ #5`: `18.4% → 99.9%`), `2×2` tiling fix, `WASB` letterbox fix, strict `ball_px` + stationary + spot guards, `build_csv_report` `404` fix, Nemotron `enable_thinking=False` (`7.8×–17.7×` speedup), `32/32` passing tests, and 8 golden rules.
