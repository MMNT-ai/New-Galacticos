# New Galácticos — CV, Ball Tracking, ML & AI Postmortem + Engineering Fixes

- **Date:** `2026-12-27`
- **Primary Test Match:** `Croatia 1-1 Czechia (EURO 2020 VIP Tactical Camera)` — `25:00–25:30` (`30.0s`, `750` frames @ `25fps`, `1080p AV1`, `LOOCV = 0.80–0.83m`, `100.0%` calibration)
- **Additional Benchmark Clips:** `CV_Task.mkv` (`720p`, smoke + Arabic LED banners), `08fd33_0.mp4` (`1080p`), `brazil_vs_france_part_01/02.mp4` (`480p`)
- **Verification Status:** **`37/37` backend pytest tests PASSED** (`11` regression tests in `apps/backend/tests/test_cv_postmortem_fixes.py`), **`py_compile` clean**, and **live 30s end-to-end visual verification passed** (`apps/backend/data/jobs/croatia_cz_tactical_cleanball/side_by_side.mp4`).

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

---

## 5. Radical Ball-Stack Cleanup — Single Source of Truth (`-82` Lines)

A follow-up forensic audit across every ball stage on the exact same `750` frames (`yolo_dets.parquet` + `homographies.npz`) exposed **7 overlapping ball layers** causing silent drops, alternating-frame ping-pong, and `239 m/s` teleports:
1. `_filter_valid_ball_points` missed camera-locked foreground static dots (e.g. `px≈(805–824, 674–693)` drifting `>=2m` in projected `ym` while pinned on screen during camera pan).
2. `_clean_chunk_ball_positions` dumped up to `5` disjoint DP chains into one flat dict, causing **`1350–1576 m/s` frame-to-frame ping-pong** (`109` suspicious jumps, up to `840px / 63m` in 1 frame).
3. Redundant forward greedy Kalman inside `_track_and_bridge_ball_chunk` **dropped `114` real Stage-1 frames (`454 → 340`)**, including `7/12` frames (`f=47..53`, `conf=0.85–0.86`) of the textbook lofted switch (`1.72–2.20s`), because projecting aerial balls (`z > 0`) onto `z=0` stretched metric speed to `~53 m/s` while pixel motion remained a smooth `15–21 px/frame`.
4. `occluded_carrier` attached using `46.75px` with no incoming slow-speed or metric check, causing a **`4.60s → 4.64s = 9.6m (239.0 m/s)` teleport**.
5. Hidden `0.85s` linear bridge at the end of `_track_and_bridge_ball_chunk` modified only `ball_m` (desyncing `ball_px` `577` vs `ball_m` `578`).
6. `interpolate_global_ball_spline` used `0.75s` and looser bounds **`±54.0 × ±35.5m`**.
7. `tactical_2d.py` added a hidden extra **`1.25s` `bridged_ball`** loop visible only on 2D.

### Architectural Replacement (`events.py`, `pipeline.py`, `tactical_2d.py`)
- **Stage 1 (`_filter_valid_ball_points`):** Kept `52.8 × 34.2m`, stationary rejection, and `pitch_replay` spot guard, **plus** camera-locked pixel artifact detection (`<=5px` for `>=0.9s` while projected pitch coordinate shifts `>=1.8m`).
- **Stage 2 (`_clean_chunk_ball_positions`):** Single-chain **dual pixel + metric DP** (`ok_ground | ok_aerial` keeping smooth `15–21 px/frame` aerial kicks up to `62 m/s` homography-stretched); secondary segments blocked within `±0.40s` of accepted frames so disjoint tracks can **never** interleave.
- **Stage 3 (`_track_and_bridge_ball_chunk`):** Removed redundant forward Kalman and hidden `0.85s` `ball_m` loop. `occluded_carrier` restricted strictly to **slow/ground balls (`<=9.0 m/s`)**, `<=0.85s`, `<=1.8m` attach, `>=70%` carrier visibility, and `<=2.5m` exit. Short-gap linear interpolation capped honestly at **`<=0.50s`**, with longer gaps left empty. Exact `ball_px == ball_m == ball_state` parity.
- **Stage 4 (`interpolate_global_ball_spline`):** Default `max_gap_s=0.50`, velocity ceiling `34.0 * dt + 1.5`, clamped strictly to **`±52.8 × ±34.2m`**.
- **Stage 5 (`tactical_2d.py`):** Removed the hidden `1.25s` `bridged_ball` loop; renders `dict(ball_pitch)` directly.

### Before vs After (Same `750` Cached Frames + Live `croatia_cz_tactical_cleanball`)

| Metric | Before (`croatia_cz_tactical_fixed`) | **After (`croatia_cz_tactical_cleanball`)** |
|---|---:|---:|
| Ball layers in pipeline | `7` overlapping layers | **`1` single source of truth (`-82` lines)** |
| Aerial kick `f=43..55` (`conf=0.85`) kept | `5/12` (dropped 7!) | **`12/12` (100% kept!)** |
| Stage 2 DP teleports | `109` (up to `840px / 1576 m/s`) | **`1` (`66px` in `0.08s`)** |
| Stage 3 `observed` frames | `340` (`45.3%`) | **`350` (`46.7%`, zero ping-pong)** |
| Stage 3 fast `occluded_carrier` (`>=18 m/s`) | `239.0 m/s` (`95` carrier frames) | **`0` (`15` slow-ball frames only)** |
| `05–10s` / `10–15s` guessed `carrier` | `26` / `28` | **`1` / `0`** |
| `bpx == bm` exact parity | `577 != 578` | **`545 == 545` (`True`)** |
| Spline extra frames / bounds | `+20` (`±54.0 × ±35.5m`) | **`+0` (`52.44 × 34.09m <= 52.8 × 34.2m`)** |
| Live Pass Chain #1 (`away`) | `5.68–7.24s`, `0 pass`, fake `shot` | **`0.08–6.28s`, `1 pass`, `57.5m` (`+44.9m`), `turnover`** |
| Live Pass Chain #2 (`home`) | `13.08–14.52s`, `0 pass`, fake `shot` | **`13.12–15.12s`, `1 pass`, `35.3m` (`+19.9m`), `turnover`** |
| Live Pass Chain #3 (`home`) | `24.12–26.72s`, `1 pass`, `18.0m` | **`24.08–26.68s`, `1 pass`, `18.7m` (`+17.7m`), `turnover`** |
| `team_passes` / `team_shots` | `1` / `0` (chains falsely said `shot`) | **`2` / `0` (all 3 honestly `turnover`)** |
| Backend `pytest` suite | `32/32` | **`37/37` PASSED (`+5` ball tests)** |

*Known honest limitation:* On `00:03.5s` when the `7px` ball crosses directly over the bright red/white far-side `JUST EAT` LED board, `YOLO` misses it for `~0.52s–0.76s`; the pipeline leaves that gap honestly empty instead of inventing fake dots. Improving far-side recall requires fine-tuned temporal weights (`scripts/label_ball_frames.py` + `scripts/finetune_ball_models.py`).

---

## 6. Production Upgrade: 2-Stage Native 1:1 Dynamic-ROI + Tiled Ball Tracker (`NativeRoiBallTracker`)

Full multi-frame temporal benchmarks (`WASB-HRNet`, `TrackNetV3/V4/V5`, Stage-1 + Stage-2 OHEM + all 15 `2^4-1` combinations) proved why low-resolution `512×288 @ 5fps` models still left 6-second blackouts on wide tactical cameras: downscaling `1920×1080 → 512×288` shrinks a `6–8px` far-side football to `~1.5px` (`14×` fewer pixels), and `5fps` turns passes into `70–100px` teleports.

### Production Implementation
- **New Module:** `modules/cv/step_01_detection_of_football/native_ball_tracker.py` (aliased at `modules/cv/services/native_ball_tracker.py`):
  - **Stage B (Locked Dynamic Native 1:1 ROI):** Crops a single `512×512` (expanding to `768×768` on miss) native `1:1` window (`scale=1.0`, zero downsampling) around a 4-state `ConstantVelocityKalman` prediction. Runs fast `yolo-sn-ball-opt.pt` (`SoccerNet-v3D`, hardlinked into `apps/backend/data/models/yolo-sn-ball-opt.pt`) first, escalating to `football-ball-detection.pt` inside the same crop only when primary misses, is low-confidence (`<0.25`), or stays stationary for `>=12` frames.
  - **Static-Lock Escape Heartbeat:** Uses fast `320×180` `cv2.phaseCorrelate` camera-pan compensation to track pitch-relative `static_streak`, running a global check at `16, 28, 40...` stationary frames to escape to any moving 2-model consensus ball and temporarily ban stuck phantom dots (`banned_spots`) without corrupting Kalman `statePre`.
  - **Stage A (Global Native 1:1 Tiled Search):** Scans only the active playable pitch mask via overlapping `672×512` native tiles with 2-model consensus / 2-frame motion hysteresis.
- **Detector & Pipeline Wiring (`detector_ab.py`, `pipeline.py`):**
  - Replaced legacy 3-pass full-frame+ROI+2×2 ball detection and removed dead archived `wasb_ball` imports (`-107` net lines in `detector_ab.py`).
  - Split `YoloDetector` into `detect_players()` + `detect_ball(..., frame_homographies=...)` (with backward-compatible `detect()`). `pipeline.py` now runs `AutoPitchCalibrator` **before** `detect_ball()`, feeding exact UEFA `52.5×34.2m` homography pitch masks directly into `NativeRoiBallTracker` on every chunk while preserving `events.py` as the single source of truth for global DP cleaning and `<=0.50s` spline interpolation.

### Verified Results
- **Standalone 25/30fps Native PoC (`apps/backend/data/jobs/native_roi_25fps_poc/`):**
  - Unseen Bundesliga `08fd33_0.mp4` (`1080p @ 25fps`, `750f`): **`100.0%` F1 (`137/137`)**, `0.59px` native error, `96.8%` tracked (`94.3%` raw), `0.52s` max gap (down from `6s+`), `16.0 FPS`.
  - Unseen AFC UAE vs Qatar `b3a112` (`720p @ 30fps`, `743f`, smoke + zoom): **`90.8%` F1** (`P=94.5%`, `R=87.3%`, `0.42px` error — up from `20.5%` single / `50.0%` best of 15 `512×288` temporal combos).
- **Live End-to-End Production Verification (`apps/backend/data/jobs/prod_e2e_native_roi_08fd33/`):**
  - Full `generate_preview_for_job` + `run_full_video_analysis` (`2 chunks @ 25.0 eff-fps`, `HIGH`, `750f`): **`100.0%` target visibility**, **`100.0%` homography calibration** (`LOOCV 0.77–1.20m`), continuous `overlay.mp4` + `tactical_2d.mp4` + `side_by_side.mp4` + `attack_map.png` capturing the full **5-pass `113.4m` (`+25.1m` progressive) sequence** right along the far LED touchline plus the subsequent **2-pass `50.4m` counter-attack**.
- **Backend Test Suite:** **`38/38` PASSED** (including 2 new deterministic unit tests covering HSV + UEFA homography masks, native 1:1 tiles, 2-model fusion, `ROI_FAST`/`ROI_DUAL` escalation, and static-lock heartbeat escape).
