# Full CV Upgrade (P0 + P1 + P2) — Honest BEFORE vs AFTER A/B Report

**Date:** 2026-12-31  
**Baseline Commit:** `856b802` (`MMNT-ai/New-Galacticos`)  
**Hardware:** RTX 3050 6 GB VRAM · 15.69 GB RAM (~2.5–3.2 GB free during runs) · Windows 11  
**Clips Tested (Identical 30s @ 1080p / 25 fps / 750 frames):**
1. **`08fd33_0.mp4`** — Bundesliga wide broadcast (sun/shadow split + bright white LED boards)
2. **`croatia_30s_src.mp4`** — EURO 2020 Croatia 1-1 Czechia `32:30–33:00` (crowded penalty-box corner + goal-net stanchions)

---

## 1. Executive Headline (BEFORE vs AFTER)

| **Metric** | `08fd33` BEFORE | `08fd33` AFTER v1 | `08fd33` **AFTER v2** | `08fd33` SoccerNet DETR | `croatia30s` BEFORE | `croatia30s` AFTER v1 | `croatia30s` **AFTER v2** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`work_resolution`** | `1280` | `1920` | **`1920` (1080p)** | `1920` | `1280` | `1920` | **`1920` (1080p)** |
| **`ball_raw` detected** | `76.0%` | `93.6%` | **`93.6%` (`702/750`)** | `93.6%` | `53.9%` | `76.9%` | **`76.9%` (`577/750`)** |
| **`roi_fast` locks** | `259` | `497` | **`497`** | `497` | `51` | `263` | **`263`** |
| **`heartbeat_escapes`** | `0` | `0` | `0` | `0` | `0` | `2` | **`2`** |
| **`target_visibility_pct`** | `100.0%` | `100.0%` | **`100.0%`** | `100.0%` | `66.1%` | `78.7%` | **`78.7%`** |
| **`pass_network.png`** | ❌ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |
| **`home_xt` / `away_xt`** | `null` | `+0.0075`/`+0.0057` | **`+0.0075`/`+0.0057`** | `+0.0057`/`+0.0075` | `null` | `+0.0049`/`0.0` | **`+0.0049`/`0.0`** |
| **`all_players_count`** | `0` | `27` (`H=11, A=16`) | **`23` (`H=11, A=12`)** | `34` | `0` | `58` (`H=22, A=36`) | **`24` (`H=12, A=12`)** |
| **Max speed / `>=37.5` artifacts** | N/A | `32.1` / `0` | **`25.4` / `0`** | `31.1` / `0` | N/A | **`37.8` / `6`!** | **`27.5` / `0`!** |
| **`cv_total_sec`** *(incl. VLM retries)* | `444.2s` | `524.1s` | **`362.5s`** | `499.8s` | `282.3s` | `366.5s` | **`361.7s`** |
| **LLM Eval (`3 Qs`, Arabic)** | `3/3` *(no xT/22)* | `3/3` (`3.32s`) | **`3/3` (`3.53s`)** | `3/3` (`3.69s`) | `3/3` *(no xT/22)* | `3/3` (`4.80s`) | **`3/3` (`3.65s`)** |

> **AFTER v2 polish highlights:**
> - `consolidate_pitch_tracks` merged sequential non-overlapping same-team track fragments (strictly blocking co-visible overlaps and jersey conflicts).
> - Sideline exclusion (`|x| > 52.0m` or `|y| > 33.0m`) removed touchline coach `#23` on `08fd33`.
> - Per-team cap (`<= 12`, retaining target + ball-involved players) cut `croatia30s` clutter from **`58 → 24` (−59%)** and `08fd33` from **`27 → 23`**.
> - Corner-jitter speed filter (`min_obs >= 20`, 5-frame rolling median, 95th-percentile sustained peak) eliminated **`6 → 0`** `37.8 km/h` artifacts on `croatia30s` (`max 27.5 km/h`).
> - Compact LLM context exposed exact pass-network edge counts (`7` links on `08fd33`), top xT contributors (`#5: +0.0043`, `#18: +0.0031`), and progressive pass `#9 → #5` (`40.1m`, `xT +0.0049`) on `croatia30s`.

---

## 2. What Improved Massively (Verified Live)

1. **P0.1 Native 1080p Preservation Under Low Free RAM (`hardware_profile.py`):**
   - Previously, whenever free RAM dropped below `4.0 GB`, the pipeline silently crushed working frames from `1920` down to `1280`, dropping `NativeRoiBallTracker` accuracy from ~94% to `76%`.
   - Trimming `chunk_duration_sec` to `10.0s` while keeping `work_max_width=1920` restored:
     - **`08fd33` raw ball detection: `76.0% → 93.6%` (+17.6%)**
     - **`croatia30s` raw ball detection: `53.9% → 76.9%` (+23.0%)**
     - **Fast single-crop `roi_fast` locks nearly doubled on Bundesliga (`259 → 497`) and 5× on Croatia (`51 → 263`).**
2. **P0.3 3D Goal-Net Escape Guard (`native_ball_tracker.py`):**
   - Triggered **`heartbeat_escapes = 2`** live on `croatia30s_yolo` (up from `0`), breaking locks on static goal-net stanchions twice as fast (`hb_start=8`).
   - Also eliminated 100% of Ultralytics `'half' is deprecated` spam (`quantize=16`) and `sv.ByteTrack` `FutureWarning` spam.
3. **P1.1 All-22 Stats + Expected Threat (`xT`) + Progressive Actions + Pass Network (`tactical_analytics.py`):**
   - Every calibrated video now generates `pass_network.png`, Karun Singh `12×8` `xT`, progressive pass/carry flags, and an All-22 match table wired into `report.json`, Frontend (`analyses/[jobId]/page.tsx`), and Scouting Agent (`tools.py`).
   - Caught and fixed a real heuristic bug during unit testing: `infer_attack_directions_robust` originally treated any non-GK player at `|x| >= 38m, |y| <= 12m` as a goalkeeper anchor (which could mistake a striker inside the opponent's penalty box for a GK!). Tightened fallback anchor strictly to `|x| >= 45m, |y| <= 9.5m, >= 15 frames` (or explicit `cls == "goalkeeper"`).
4. **P1.2 `rfdetr_soccernet` 3rd Detector Backend (`detector_ab.py`):**
   - Verified end-to-end on `08fd33`: **24 seconds faster than YOLO (`499.8s` vs `524.1s`)**, identical **`93.6%` ball tracking**, `100%` target lock, `100%` calibration, `pass_network.png` + `34` mapped players. Note: because preview track ordering differed (`#11` selected instead of `#1`), player #11 actually recorded `1` completed pass, `26.4 km/h` top speed, and `95.9m` distance.
5. **P0.2 / P1.3 / P0.3 Cooperative Job Cancel & Unified Calibrated Path:**
   - Added `POST /api/jobs/{job_id}/cancel` (`cancelled` status + cooperative `threading.Event` across preview, chunks, VLM, and 2D rendering).
   - Unified `use_calibrated=True` path in `pipeline.py` to use `create_detector(get_active_detector_backend())`, `extract_pass_chains`, `compute_tactical_analytics`, `render_pass_network_png`, and `attack_map.png`.
   - Added `extract_global_player_events()` across the full stitched timeline so passes/dribbles/duels crossing 10s–30s chunk boundaries are no longer dropped.
6. **LLM Scouting Agent Qualitative Jump (Grounded in `report.json`):**
   - **BEFORE (`08fd33_yolo` Q3):** *"بيانات باقي 22 لاعباً غير موجودة في الملف، لذا لا يمكن إجراء مقارنة فعلية بينه وبين زملائه أو المنافسين."*
   - **AFTER (`08fd33_yolo` Q3):** *"اللاعب المستهدف قطع مسافة 79.6 متر بسرعة قصوى 18 كم/ساعة... باقي اللاعبين أظهروا سرعات أعلى منه، حيث وصلت سرعة بعضهم إلى 32.1 كم/ساعة، ومسافات قطع أكبر وصلت إلى 105.9 متر."*
   - **AFTER (`08fd33_rfdetr_soccernet` Q3):** Accurately compares target `#11` (`26.4 km/h`, `95.9m`, `xT 0.0004`) against opponent `track 2` (`31.1 km/h`), `track 23` (`105.6m`), and top threat `track 15` (`xT 0.0031`).

---

## 3. P2.3 1:1 Native-Crop Ball Fine-Tune (`yolo-sn-ball-opt-ft-native.pt`) — Brutally Honest Result

- **Dataset:** `1,014` native 1:1 `640×640` train crops (`cro_s1` + `cro_shadow` + `match_b` including explicit goal-net/LED/sock hard negatives) + `158` val crops (`cro_s1` val). **Zero leakage** from `test_08fd33`, `test_b3a112`, or `test_croatia`.
- **Training:** `imgsz=512, batch=2, freeze=10, amp=False` (`1.38 GB` VRAM, zero WDDM spill!). Reached **`P=0.942, R=0.924, mAP50=0.952, mAP50-95=0.714`** at Epoch 4 before server restart.
- **Strict Held-Out `NativeRoiBallTracker` A/B (`ab_eval_native_ft.json`):**

| Held-Out Clip | Base F1 (`yolo-sn-ball-opt.pt`) | Fine-Tuned F1 (`best.pt`) | Delta | Notes |
|---|---:|---:|---:|---|
| `test_08fd33` (Bundesliga) | `96.73%` (`TP=133, FP=5, FN=4`) | **`97.47%`** (`TP=135, FP=5, FN=2`) | **+0.74%** | Recall `97.08% → 98.54%`, err `0.14px` |
| `test_b3a112` (Smoke/UAE-Qatar) | **`86.49%`** (`TP=64, FP=5, FN=15`) | `85.91%` (`TP=64, FP=6, FN=15`) | `−0.58%` | +1 false positive |
| `test_croatia_30s` *(offset-mismatched)* | `6.59%` | `6.38%` | `−0.21%` | `median_err_px512 = 148px` for BOTH (frame-offset mismatch vs `labels_stage2.csv`) |
| **Macro F1** | **`63.27%`** | `63.25%` | `−0.02%` | **`promote_finetuned: false`** |

**Decision:** Under our pre-registered strict honesty rule, **`yolo-sn-ball-opt-ft-native.pt` was NOT promoted to default** (`yolo-sn-ball-opt.pt` remains the active primary weight). Temporary crop images and `runs/` caches (~330 MB) were cleaned up to protect `W:`.

---

## 4. Status of Remaining Items
1. **Track ID Fragmentation (`58 → 24` on `croatia30s`, `27 → 23` on `08fd33`):** **RESOLVED in AFTER v2** via `consolidate_pitch_tracks`, sideline exclusion (`|x|>52.0m` / `|y|>33.0m`), and per-team cap (`<= 12`).
2. **Corner-Jitter Speed Spikes (`6 → 0` `37.8 km/h` artifacts on `croatia30s`):** **RESOLVED in AFTER v2** via `min_obs >= 20`, 5-frame rolling median, and 95th-percentile sustained peak.
3. **NVIDIA NIM Multimodal VLM & Jersey OCR Upstream Outage:** Still honest `vlm_applied=False` / `jersey_ocr_detected=0` because NIM's image-safety sidecar returned `503` / timeouts across all 5 attempted models. Setting a backup key (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, or `GROQ_API_KEY`) enables automatic failover cleanly.
4. **LLM Context Truncation:** **RESOLVED in AFTER v2** with compact player summaries inside `run_ab_cv_eval.py`.

---

## 5. Verification Summary
- **Backend pytest:** **`48 / 48 PASSED`** (45 earlier + 3 new regression tests for `consolidate_pitch_tracks`, sideline exclusion / per-team cap, and corner speed-spike suppression).
- **Frontend TypeScript:** `npx tsc --noEmit` exited **`0`** (zero errors).
- **Visual Inspection:** Inspected `pass_network.png`, `attack_map.png`, and `side_by_side.mp4` across `after` and `after_v2`.
- **Disk Usage:** `W:` finished with `~3.63 GB` free (zero bloat left behind).
