# New Galácticos — CV, Ball Tracking, ML & AI Postmortem + Engineering Fixes

- **Date:** `2026-12-27`
- **Primary Test Match:** `Croatia 1-1 Czechia (EURO 2020 VIP Tactical Camera)` — `25:00–25:30` (`30.0s`, `750` frames @ `25fps`, `1080p AV1`, `LOOCV = 0.80–0.83m`, `100.0%` calibration)
- **Additional Benchmark Clips:** `CV_Task.mkv` (`720p`, smoke + Arabic LED banners), `08fd33_0.mp4` (`1080p`), `brazil_vs_france_part_01/02.mp4` (`480p`)
- **Verification Status:** **`32/32` backend pytest tests PASSED** (`6` new regression tests in `apps/backend/tests/test_cv_postmortem_fixes.py`), **`py_compile` clean**, and **live 30s end-to-end visual verification passed** (`apps/backend/data/jobs/croatia_cz_tactical_fixed/side_by_side.mp4`).

---

## 1. Root-Cause Inventory: What We Broke vs Upstream Repos

### Disaster #1 — `YOLO` Player Tracking Collapsed on `CZ #5` (`750/750 → 138/750`)
- **Upstream (`pitch_replay/src/pitch_replay/extract/track.py`):**
  `sv.ByteTrack(frame_rate=fps, track_activation_threshold=0.25, lost_track_buffer=fps, minimum_matching_threshold=0.80)` with **no** manual mutation of Kalman state.
- **What broke it:** `warp_bytetrack_state()` in `modules/cv/step_02_tracking_and_reid/reid/descriptors.py` mutated `tr.mean[0:2]` (box center) and `tr.mean[3]` (height) directly inside `supervision 0.30.9` **without** rotating/scaling velocity `tr.mean[4:6]` and **without** rejecting outlier optical-flow matrices. Combined with stricter thresholds `(0.32, 112, 0.90)`, `YOLO` lost `CZ #5` at `5.5s` (`18.4%` visibility).
- **Ablation Proof (same `yolo_dets.parquet` & `rfdetr_dets.parquet`, no SigLIP):**

| Detector & Tracker Config | IDs | `>=700f` Tracks | **`CZ #5` Visibility** |
|---|---:|---:|---:|
| `YOLO` + `pitch_replay` orig `(0.25, 25, 0.80)` NO-CMC | `105` | `12` | **`750/750 (100.0%)`** |
| `YOLO` + `(0.32, 112, 0.90)` **OLD-CMC** *(bug!)* | `86` | `13` | **`138/750 (18.4%)` ❌** |
| **`YOLO` + `(0.32, 112, 0.90)` + FIXED-CMC** *(velocity + outlier guard)* | **`86`** | **`14`** | **`749/750 (99.9%)` ✅** |
| `RF-DETR` + orig `(0.25, 50, 0.80)` NO-CMC | `90` | `10` | **`30/750 (4.0%)` ❌** |
| **`RF-DETR` + `(0.32, 112, 0.90)` + FIXED-CMC** | **`50`** | **`15`** | **`742/750 (98.9%)` ✅** |

- **Fix Applied (`descriptors.py`):** Reject outlier transforms (`scale ∉ [0.90, 1.12]` or `hypot(tx, ty) > 90px`) and rotate/scale `mean[4:6]` using only the linear 2×2 submatrix `M[:, :2]`.
- **Bonus Insight:** `RF-DETR-Nano` ran at **`14.80 FPS` (`3.3×` faster than YOLO's `4.46 FPS`)**, **`338 MB` VRAM (`3.9×` lighter than YOLO's `1,320 MB`)**, and cut fragmentation from **`86 → 50` IDs** — ideal future player backbone once paired with 3-class kit K-means (Home/Away/Ref-GK).

---

### Disaster #2 — Technical-Area Camera/Mic Rig Tracked as the Ball (`00:15` Fake `26.9m` Pass)
- **What broke it:**
  1. `events.py` used loose bounds **`55.0 × 36.5m`** (and `53.6 × 35.0m` inside `_clean_chunk_ball_positions` / `_track_and_bridge_ball_chunk`), admitting objects ~1–2.5m outside the UEFA touchline (`y = ±34.0m`).
  2. `events.py` filtered **`ball_m`** outside bounds at the end of `_track_and_bridge_ball_chunk`, **but kept the same out-of-bounds pixels inside `ball_px`**, causing fake yellow dots and red trails on `overlay.mp4`.
  3. The upstream **`pitch_replay.extract.ball.select_ball()`** penalty/center-spot guard (`[-41.5, 0]`, `[0, 0]`, `[+41.5, 0]` requiring moving temporal support) had been dropped, and the stationary-object filter was duplicated inconsistently.
- **Fix Applied (`events.py`):**
  - Centralized single DRY helper `_filter_valid_ball_points()` with strict bounds **`52.8 × 34.2m`**, stationary-object suppression, and upstream `pitch_replay` **spot guard**.
  - Explicitly **pruned out-of-bounds pixels from `ball_px` and `ball_state`**, keeping `ball_px` and `ball_m` strictly consistent.
- **Live Verification (`croatia_cz_tactical_fixed/side_by_side.mp4`):**
  - Frame `00:15` (`00:16.2s`): **camera/mic rig dot and fake `26.9m` pass are 100% gone!**
  - Frame `00:25` (`00:26.2s`): clean **`1 pass in a row | 18.0 m`** pass straight from `TARGET #3` (`CZ #5`) matching `attack_map.png`.

---

### Disaster #3 — `Roboflow Sports` Ball Tiling Suppressed by Single False Positive
- **Upstream (`roboflow/sports`):** Runs `sv.InferenceSlicer(640×640)` + NMS on every frame because the ball is tiny (**median `7.2 × 7.0 px`** at `1280×720` in tactical cam!).
- **What broke it:** `detector_ab.py` only triggered `2×2` tiling when full-frame `football-ball-detection.pt` returned **zero** boxes. A single `0.16` white-sock or mic-rig box set `has_specialist_ball=True` and **completely disabled tiling**!
- **Fix Applied (`detector_ab.py`):** Trigger `2×2` overlapping pitch-band tiling (`y_top = 18%`, `640px`) whenever full-frame **either misses OR only emits `< 0.45` confidence**, plus deduplicating cross-tile boxes within `12px` (clean NMS).

---

### Disaster #4 — `WASB-SBDT` Aspect-Ratio Squash & Domain/Scale Gap
- **Upstream (`nttcom/WASB-SBDT`):** Preserves aspect ratio via `affine_transform`; evaluated on broadcast clips where the ball is larger.
- **What broke it:**
  1. Our `wasb_ball.py` stretched/squashed non-16:9 crops (`1280×432`, `2.96:1`) directly to `512×288` (`1.77:1`), turning a round `7×7px` ball into a distorted oval smear.
  2. In full-frame `1280×720` → `512×288`, a `7×7px` ball shrinks to `2.8×2.8px` (far-side `1.6px`), causing **`84%–98%` of raw detections** to hit bright LED banners/crowd text instead of the pitch.
- **Fix Applied (`wasb_ball.py`):** Implemented exact **aspect-ratio-preserving letterbox resize + pad (`_prep_frame_letterbox`)** and matching heatmap coordinate unpadding inside `_extract_heatmap_peaks`.
- **Empirical Truth (across 3 video domains):**
  - Out-of-the-box pretrained `WASB`/`ResTrackNetV2`/`TrackNetV2`/`DeepBall-L` heatmaps achieve **`88.0%–95.2%` agreement with `YOLO`** on the **near side** (`20–30s`), proving the architectures work — their low overall recall (`5.3%–15.2%` masked) is a **domain + far-side scale gap** that requires domain fine-tuning (`scripts/label_ball_frames.py` + `scripts/finetune_ball_models.py`).
  - **Smart Fusion (`ENS: WEIGHTED ALL 6`)** combining `YOLO + RF-DETR + WASB + ResTrackNetV2 + TrackNetV2 + DeepBall-L` beat every single model:
    - Raw/Masked pitch hit: **`78.8%`** (vs `YOLO` `64.1%`, **`+14.7%`**!)
    - With real `events.py` tracker: **`84.5%` (`gap=1.00s`)** vs `YOLO` **`77.1%` (`gap=1.04s`)** vs `pitch_replay` DP **`71.5%` (`gap=1.52s`)**!
    - Naive `UNION` hurt accuracy (`2.34 bx/f`, `agrY=55.5%`).
  - **Keep `ball_backend="yolo"` as safe default** until fine-tuned temporal weights beat it across all clips.

---

### Disaster #5 — Inverted Pass-Chain Frames & Wide Crosses Labeled as Shots
- **What broke it:**
  - `events.py` line `1279` allowed `f0 >= f_end - 2`, producing `"frame_start": 159, "frame_end": 158`.
  - Goal corridor `abs(yg) <= 10.5m` labeled wide wing crosses as `"shot"`.
  - `tactical_2d.py` ranked any 0-pass `"shot"` ahead of real passing chains inside `attack_map.png`.
- **Fix Applied (`events.py`, `tactical_2d.py`):** Enforced `f0 >= f_end` & `f1 > f_end`, tightened goal-mouth check (`sign * xy_end[0] >= 18.0`, `abs(yg) <= 6.2`), and ranked chains with `passes_count >= 1` first for `attack_map.png`.
- **Verified:** `inverted_frames = []` across all chains; `attack_map.png` shows **`HOME | 1 PASSES (18.0 m) | Progressive: +17.2 m`**.

---

### Disaster #6 — Misleading Provenance, Prior-Shrunk Strengths & Absurd `/90` Telemetry
- **Bugs caught & fixed:**
  1. **`pipeline.py`:** Blindly stamped `source="gemini_vlm"` even when VLM skipped/failed or used NVIDIA NIM. → Added `"vlm_enriched"` in `api.py` and stamped VLM source **only** when VLM actually returned a refined object. (`croatia_cz_tactical_fixed` correctly stamped `heuristic_calibrated`.)
  2. **`decision.py`:** Praised Empirical-Bayes shrunk priors (`"Strong physical duel output (4.46 duels won / 90)"`) even when the player recorded `0` duels in 30s. → Suppressed shrunk rate claims when `is_video_sample and mins < 3.0`.
  3. **`pipeline.py`:** Displayed raw short-clip extrapolations (`16.91 km/90`, `180.0 sprints/90`) in `telemetry`. → Set `distance_per90_km = None` and `sprint_count_per90 = None` when `minutes_played < 3.0` with an explicit note.

---

### Disaster #7 — `404` on Historical Style Twins, Slow Nemotron Reasoning & Hidden `available_models`
- **Bugs caught & fixed:**
  1. **`state.py` (`build_csv_report`):** Positive API Football IDs returned by CV `style_matching.tactical_twins` (e.g., `J. Nielsen id=396186`) returned **`404`**. → Added clean fallback to `state.repo.get_catalog_row(player_id)`.
  2. **`config.py` (`get_ai_runtime`):** Omitted `"available_models"`, blinding `orchestrator.py`'s failover filter. → Included `list(self._available_models)`.
  3. **`llm_router.py` & `vlm_enricher.py`:** NVIDIA NIM Nemotron models burned entire `max_tokens` budgets on `reasoning_content` (`EMPTY` content on `lightning-30b`, `10.14s` on `super-vl-120b`). → Added `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`:
     - `nemotron-3.5-super-vl-120b-a12b`: **`10.14s → 1.30s` (`7.8×` faster!)**
     - `nemotron-3.5-lightning-30b-a3b`: **`EMPTY (15.44s) → 0.87s` (`17.7×` faster!)**

---

### Disaster #8 — Lesson from Our Read-Only Lab Script
During the separate-model video render, a simplified velocity-gated function (`ball_to_single_track` without re-lock or DP) underreported `YOLO` (`33.5%` vs actual **`77.1%`** in `events.py`) and `WEIGHTED ALL 6` (`43.7%` vs actual **`84.5%`** in `events.py`). **Rule:** Never evaluate detectors with a throwaway tracker — always evaluate through the real `events.py` / `select_ball()` pipeline!

---

## 2. Live End-to-End Verification (`croatia_cz_tactical_fixed`)

| Metric | Before (`v1`/`v2` or Lab) | **After (Fixed)** |
|---|---:|---:|
| `YOLO` `CZ #5` visibility (no SigLIP ablation) | `138/750 (18.4%)` | **`749/750 (99.9%)`** |
| `RF-DETR` `CZ #5` visibility (CMC ablation) | `30/750 (4.0%)` (no CMC) | **`742/750 (98.9%)`** |
| Full pipeline `TARGET #3 (CZ #5)` visibility | — | **`750/750 (100.0%)`** |
| Calibration coverage / `LOOCV` | `100.0%` | **`100.0%` (`~0.80m`)** |
| Technical-area mic-rig dot (`00:15`) | Present + fake `26.9m` pass | **Eliminated ✅** |
| `telemetry.distance_per90_km` / `sprint_count_per90` (30s) | `16.91` / `180.0` | **`null` / `null` (honest!)** |
| `EV_SOURCES` when VLM skipped | Misleading `gemini_vlm` | **`heuristic_calibrated` ✅** |
| `decision.strengths` on 0-duel 30s clip | Fake `4.46 duels won / 90` | **Removed ✅** |
| `build_csv_report(396186)` historical twin | `404 NotFound` | **`200 OK` (`api_football`) ✅** |
| `inverted_frames` in pass chains | `[(159, 158)]` | **`[]` ✅** |
| `attack_map.png` | `0 PASSES (SHOT)` | **`HOME | 1 PASSES (18.0 m)` ✅** |
| Backend `pytest` suite | — | **`32/32 PASSED` (`6` new!)** |

---

## 3. Completed Follow-Up Hardening & Remaining External Items
### Completed
1. **3-Class CIELAB Team/Referee/GK Separation (`events.py`):** Rescues dark-kit outfielders mistakenly labeled `referee` by `YOLO` back into their matching team cluster, and separates color-outlier referees/GKs in class-agnostic `RF-DETR` runs into `"other"` (verified live: `RF-DETR` `home=20, away=27, other/ref=3`, `CZ #5 = 98.9%`; `YOLO` `CZ #5 = 99.9%`).
2. **VLM Fast-Fail & Non-NVIDIA Fallback (`vlm_enricher.py`):** Timeout lowered `75s → 35s`, instant break on NVIDIA NIM `503 content safety screening` outage, and optional `GEMINI_API_KEY` env fallback when primary provider fails.
3. **Labeler Filename Collision Fix (`label_ball_frames.py` + `.gitignore`):** Clips named `source.mp4` / `source.mkv` now use `<job_id>_source` so `train` and `val` frames never overwrite each other; `data/ball_finetune_dataset/` added to `.gitignore`.
4. **Stale `404` NIM Model IDs Pruned (`ai_config.local.json`):** Removed `google/gemma-3-12b-it`, `google/gemma-3-4b-it`, `nvidia/cosmos-reason2-8b`, and `nvidia/nemotron-3-ultra-550b-a55b` (`31 → 27` active models; no keys modified or printed).
5. **UI & Attack Map Polish (`tactical_2d.py`, `NewGalacticosReport.tsx`):** Fixed `"1 PASSES" → "1 PASS"` and added a clear note that the Secondary Adaptability Head is independent (does not sum with Primary Role). **`npx tsc --noEmit` → `0` errors.**

### Remaining External / User-Action Items
1. **Re-label `data/ball_finetune_dataset/` with real positive ball clicks:** Current folder contains `80` `val` frames all tagged `visibility=0` (caused by the old `source` filename collision). Re-run `scripts/label_ball_frames.py` to click positive ball frames across `train` & `val`, then run `scripts/finetune_ball_models.py` on `RTX 3050 6GB`.
2. **NVIDIA NIM image-safety `503` (3rd party):** Add a Gemini / OpenRouter / Groq Vision key in the UI (or `GEMINI_API_KEY` in `.env`) to use VLM while NVIDIA's image safety sidecar is down.
3. **`sklearn` version drift warning (`1.9.0 → 1.9.1`):** Non-blocking warning (`33/33` tests pass); pin `scikit-learn==1.9.0` or re-export artifacts from the original training split when ready.

---

## 4. Eight Golden Engineering Rules (Never Break These Again)
1. **Always inspect actual pixels (`side_by_side.mp4`, `attack_map.png`), never trust `Raw Hit %` alone.**
2. **Every spatial filter applied to `ball_m` must also prune `ball_px` (single source of truth).**
3. **Never mutate a third-party tracker's internal Kalman `mean` without transforming velocity (`mean[4:6]`) and guarding against outliers.**
4. **Always run a single-variable ablation against upstream repo defaults before locking tracker/detector hyperparameters.**
5. **Preserve aspect ratio (letterbox) on small-object detectors (`7×7px` balls turn to noise when squashed).**
6. **Never let a low-confidence full-frame hit skip high-resolution tiling (`InferenceSlicer` / `2×2 SAHI`).**
7. **Never stamp a model source (`gemini_vlm`) or report a prior-shrunk/extrapolated stat as directly observed.**
8. **Never benchmark detectors through a throwaway tracking helper — always run the real pipeline tracker and save regression tests for every bug found.**
