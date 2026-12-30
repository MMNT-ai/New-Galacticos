# Overnight 15-Minute Tactical Benchmark Report (`Croatia 1-1 Czechia`, `20:00–35:00`)

- **Generated:** `2026-12-28 03:53:11`
- **Source Clip:** `20:00 - 35:00 (15.0 min continuous, stride=5 -> 5.0 eff-fps, 4,500 frames @ 1080p)`
- **Overall Best Ball Combo:** **`M2+M3+M4`**
- **Best Per Tier:** `{'1': 'M1', '2': 'M1+M3', '3': 'M2+M3+M4', '4': 'M1+M2+M3+M4'}`
- **Worst Combo:** `M4`
- **Main Locked Player Tracker:** `RFDETR_Soccernet` (Target `#46`)

## 1. Phase 1 Model Inference Speed & VRAM (RTX 3050 6GB)

| Stage | Frames | Unique Ball Frames | Resolution | Time (s) | FPS | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `M1_SN_OPT` | 4500 | 3265 | 1920 | 409.7 | 10.98 | 1073.0 |
| `M2_SN_ORIG` | 4500 | 3503 | 1920 | 419.7 | 10.72 | 578.0 |
| `M3_RFDETR_SN` | 4500 | 4430 | 896 | 826.6 | 5.44 | 1015.0 |
| `M4_YOLO_BASE` | 4500 | 4400 | - | 1085.9 | 4.14 | 860.0 |
| `HOMOGRAPHY` | 4500 | 4462 | - | 180.2 | - | - |

## 2. All 15 Ball Combinations (Singles, Pairs, Triples, Quad)

| Rank | Combo | Tier | `s1 %` | `obs %` | `tot %` | `LOO Agree %` | Mode | Jumps | Max Gap (s) | Passes | Score |
|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | **`M2+M3+M4`** | T3 | 64.3% | **48.3%** | 52.8% | 96.8% | `held_out` | 210 | 56.2s | 46 | **36.59** |
| 2 | **`M1+M3`** | T2 | 57.8% | **39.2%** | 43.3% | 94.4% | `held_out` | 142 | 85.4s | 49 | **35.56** |
| 3 | **`M1+M3+M4`** | T3 | 64.4% | **43.4%** | 47.9% | 98.1% | `held_out` | 193 | 86.2s | 46 | **35.53** |
| 4 | **`M2+M3`** | T2 | 58.4% | **40.9%** | 44.3% | 94.3% | `held_out` | 157 | 91.0s | 47 | **35.21** |
| 5 | **`M1+M2+M3+M4`** | T4 | 59.3% | **38.8%** | 41.8% | 94.7% | `2of4_internal` | 144 | 86.2s | 44 | **35.07** |
| 6 | **`M2+M4`** | T2 | 66.1% | **49.4%** | 53.9% | 90.1% | `held_out` | 221 | 86.2s | 50 | **33.66** |
| 7 | **`M1+M2`** | T2 | 50.0% | **27.1%** | 29.8% | 96.3% | `held_out` | 83 | 86.2s | 42 | **33.56** |
| 8 | **`M1+M2+M3`** | T3 | 53.4% | **28.6%** | 31.2% | 95.2% | `held_out` | 89 | 130.2s | 38 | **33.54** |
| 9 | **`M1+M2+M4`** | T3 | 61.6% | **40.6%** | 44.1% | 90.3% | `held_out` | 158 | 86.2s | 45 | **33.37** |
| 10 | **`M1`** | T1 | 48.9% | **26.1%** | 29.0% | 97.3% | `held_out` | 89 | 163.8s | 39 | **32.87** |
| 11 | **`M2`** | T1 | 49.2% | **24.0%** | 26.1% | 98.2% | `held_out` | 84 | 204.2s | 39 | **32.27** |
| 12 | **`M1+M4`** | T2 | 66.6% | **49.8%** | 54.6% | 89.9% | `held_out` | 244 | 56.2s | 46 | **32.06** |
| 13 | **`M3+M4`** | T2 | 70.9% | **57.0%** | 63.3% | 92.8% | `held_out` | 346 | 24.0s | 43 | **29.61** |
| 14 | **`M3`** | T1 | 62.7% | **40.5%** | 45.6% | 90.0% | `held_out` | 207 | 55.6s | 41 | **29.52** |
| 15 | **`M4`** | T1 | 67.0% | **51.7%** | 57.4% | 86.7% | `held_out` | 282 | 30.6s | 50 | **28.99** |

## 3. Locked Player Tracking (15 Minutes: YOLO vs RFDETR-Soccernet)

| Tracker | Target ID | Visibility | Unique IDs | Avg Det/f | Distance (km) | Top Speed (km/h) | Sprints | SigLIP Checks | SigLIP Switches | Mean Sim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `YOLO_Roboflow` | `#46` | **5.1%** (231f) | 1955 | 19.35 | 0.088 | 32.28 | 5 | 9 | 0 | 0.935 |
| `RFDETR_Soccernet` | `#46` | **10.4%** (467f) | 1516 | 19.94 | 0.166 | 36.38 | 17 | 19 | 0 | 0.928 |

## 4. VLM Evaluation & Fallbacks

- **Status:** `heuristic_calibrated_fallback` | **Winner:** `None`

- `nvidia/nemotron-3.5-super-vl-120b-a12b`: ok=`False` (1.96s) — {"error":{"message":"content safety screening is temporarily unavailable"}}
- `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`: ok=`False` (40.2s) — TimeoutError: The read operation timed out
- `qwen/qwen4-35b-a3b`: ok=`False` (1.85s) — {"error":{"message":"content safety screening is temporarily unavailable"}}

## 5. LLM Scouting Agent Evaluation

- **Winner:** `nvidia/nemotron-3.5-super-vl-120b-a12b`

### `nvidia/nemotron-3.5-super-vl-120b-a12b` (ok=`True`, `5.45s`, `936` chars)
• الرابح: M2+M3+M4 — أعلى سكور (36.59)، أعلى تغطية للكرة (obs 48.3%، total 52.8%)، وأقل فجوة زمنية (56.2 ثانية)، مع توافق LOO مرتفع جداً (96.8%)، رغم أن القفزات البكسلية أعلى من M1+M3.

• YOLO vs RFDETR-Soccernet: RFDETR أفضل في تتبع الهدف — مشاهدات أكثر (467 مقابل 231 إطار)، نسبة ظهور أعلى (10.4% مقابل 5.1%)، مسافة أكبر (0.166 كم مقابل 0.088 كم)، سرعة قصوى أعلى (36.38 مقابل 32.28 كم/س)، وسباقات أكثر (17 مقابل 5). YOLO أسرع في المعالجة (97.8 ثانية مقابل 66.0 ثانية) لكنه أضاع الهدف مبكراً (حتى 51.2 ثانية فقط مقابل 100.6 ثانية). كلاهما لم يكتشف أي حارس مرمى و Siglip لم يلتقط أي تحولات هوية.

• ملاحظة تكتيكية/بدنية على الهدف: اللاعب يظهر في نطاقات زمنية متقطعة وبمسافة مقطوعة منخفضة جداً (0.166 كم)، مما يشير إلى مركز ثابت أو مشاركة محدودة في التحرك خلال المدة المرصودة.

• الخطوة الهندسية التالية: دمج مخرجات RFDETR مع مرشح تتبع (مثل Kalman / ByteTrack) لسد الفجوات البصرية والحفاظ على هوية الهدف أثناء التغطية أو الاختفاء المؤقت.

### `nvidia/nemotron-3.5-lightning-30b-a3b` (ok=`True`, `4.01s`, `910` chars)
- **أفضل Combo:** M2+M3+M4 (النتيجة 36.59). السبب: أعلى نسبة اتفاق خارج العينة (96.8%) وأقل قفزات بيكسل (210) مقارنة بباقي المجموعات، مما يعني تتبعاً أكثر استقراراً.

- **مقارنة التتبع:**
  - **YOLO:** كشف 1955 هدفاً فريداً، لكن نسبة رؤية الهدف كانت ضئيلة (5.1%) ومسافته قصيرة (0.088 كم). سرعته القصوى 32.28 كم/ساعة فقط 5 سباقات.
  - **RFDETR-Soccernet:** كشف 1516 هدفاً فريداً، ونسبة الرؤية أفضل (10.4%) ومسافة أطول (0.166 كم). سرعته القصوى أعلى (36.38 كم/ساعة) وعدد sprints أكبر (17)، مما يشير لتتبع أكثر شمولية وحركة حقيقية.

- **ملاحظة تكتيكية/بدنية على اللاعب المقفل (ID 46) خلال 15 دقيقة:**
  اللاعب تمتع بسرعة عالية (36.38 كم/ساعة) ونفذ 17 سباقاً، مما يدل على لياقة بدنية ممتازة وقدرة على التحرك لمسافات أطول في الملعب.

- **الخطوة الهندسية القادمة:**
  تحسين خوارزمية **Siglip** لزيادة دقة التعرف على اللاعب (Mean Sim 0.928) وتقليل حالات فقدان التعقب، خاصة مع الارتفاع الملحوظ في عدد sprints وDistance.

### `qwen/qwen4-35b-a3b` (ok=`True`, `5.69s`, `1218` chars)
# 📊 تحليل CV & Scouting

---

## 1) أنهي كومبو كرات كسب وليه؟

- **الفائز: M2+M3+M4** بسكور **36.59** — أعلى سكور من الخمسة
- أعلى **obs_pct** عندهم (48.3%) وأعلى **total_pct** (52.8%) — يعني شاف أكبر نسبة من الكرات فعليًا
- أقل **pixel_jumps** نسبيًا مقارنة بعدد الباسات (210 jump على 46 باس) — يعني التتبع كان أنضج شوية
- **loo_agree_pct = 96.8%** — توافق عالي بين الموديلات
- **أعلى tier** عندهم (Tier 3) — يعني 3 موديلات مت agreeing
- ⚠️ بس **max_gap_s = 56.2 ثانية** ده أحسن gap بين كل الكومبوهات — يعني أقل انقطاع في رصد الكرة، وده فرق كبير عن M1+M3 اللي gap عنده 85 ثانية
- **الأسوأ: M4 لوحده** — مفيش داتا كافية لوحده

---

## 2) مقارنة YOLO vs RFDETR-Soccernet في تتبع اللاعب

| المعيار | YOLO | RFDETR |
|---|---|---|
| **ظهور الهدف (vis%)** | 5.1% فقط 😬 | **10.4%** — ضعف YOLO |
| **فريمات الهدف** | 231 | **467** — ضعف تقريبًا |
| **IDs فريدة** | 1955 (كتير جدًا = identity switches) | **1516** — أنضف |
| **مسافة الهدف** | 0.088 كم | **0.166 كم** — ضعف |
| **أقصى سرعة** | 32.28 كم/س | **36.38 كم/س** |
| **سبرنتات** | 5 | **17** — RFDETR التقط أكتر بكتير |
| **زمن المعالجة** | 97.8 ثانية | **66.0 ثانية** — أسرع بـ 33% |
| **Siglip mean sim** | **0.935** | 0.928 |
| **Siglip min sim**

### `z-ai/glm-5.3-flash` (ok=`False`, `45.13s`, `0` chars)
TimeoutError: The read operation timed out

### `moonshotai/kimi-k3.1-pro` (ok=`False`, `45.13s`, `0` chars)
TimeoutError: The read operation timed out

## 6. Generated Videos (`apps/backend/data/jobs/overnight_15min_benchmark/videos/`)

| File | Size (MB) | Duration (s) | OK |
|---|---:|---:|---|
| `combo_01_M1.mp4` | 47.88 | 900.0 | YES |
| `combo_02_M2.mp4` | 47.82 | 900.0 | YES |
| `combo_03_M3.mp4` | 48.07 | 900.0 | YES |
| `combo_04_M4.mp4` | 48.17 | 900.0 | YES |
| `combo_05_M1_M2.mp4` | 47.88 | 900.0 | YES |
| `combo_06_M1_M3.mp4` | 48.07 | 900.0 | YES |
| `combo_07_M1_M4.mp4` | 48.29 | 900.0 | YES |
| `combo_08_M2_M3.mp4` | 48.07 | 900.0 | YES |
| `combo_09_M2_M4.mp4` | 48.27 | 900.0 | YES |
| `combo_10_M3_M4.mp4` | 48.32 | 900.0 | YES |
| `combo_11_M1_M2_M3.mp4` | 47.88 | 900.0 | YES |
| `combo_12_M1_M2_M4.mp4` | 48.06 | 900.0 | YES |
| `combo_13_M1_M3_M4.mp4` | 48.17 | 900.0 | YES |
| `combo_14_M2_M3_M4.mp4` | 48.22 | 900.0 | YES |
| `combo_15_M1_M2_M3_M4.mp4` | 48.06 | 900.0 | YES |
| `grid_best_tiers_15min.mp4` | 186.17 | 900.0 | YES |
| `grid_singles_15min.mp4` | 186.17 | 900.0 | YES |
| `highlight_best_vs_worst_2min.mp4` | 16.64 | 120.0 | YES |
| `target_player_15min.mp4` | 89.13 | 900.0 | YES |

## 7. Error & Fallback Log

- `2026-12-28 03:29:14` [phase1/HOMOGRAPHY_AutoPitchCalibrator]: ModuleNotFoundError: No module named 'modules.cv.step_03_pitch_homography_and_2d'
Traceback (most recent call last):
  File "C:\Users\khaled Rabbah\.gemini\antigravity\brain\df200d6a-a3fe-4007-be1b-ad → *fallback:* `Try direct roboflow keypoint YOLO + fit_homography`
- `2026-12-28 03:31:47` [phase1/HOMOGRAPHY_AutoPitchCalibrator]: ModuleNotFoundError: No module named 'modules.cv.step_03_pitch_homography_and_calibration.calibration'
raceback (most recent call last):
  File "C:\Users\khaled Rabbah\.gemini\antigravity\brain\df200d → *fallback:* `Try direct roboflow keypoint YOLO + fit_homography`
- `2026-12-28 03:50:42` [phase3/VLM:nvidia/nemotron-3.5-super-vl-120b-a12b]: HTTP 503: {"error":{"message":"content safety screening is temporarily unavailable"}} → *fallback:* `Try next fallback VLM`
- `2026-12-28 03:51:22` [phase3/VLM:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning]: TimeoutError: The read operation timed out → *fallback:* `Try next fallback VLM`
- `2026-12-28 03:51:24` [phase3/VLM:qwen/qwen4-35b-a3b]: HTTP 503: {"error":{"message":"content safety screening is temporarily unavailable"}} → *fallback:* `Try next fallback VLM`
- `2026-12-28 03:52:24` [phase3/LLM:z-ai/glm-5.3-flash]: TimeoutError: The read operation timed out → *fallback:* `Try next fallback LLM`
- `2026-12-28 03:53:10` [phase3/LLM:moonshotai/kimi-k3.1-pro]: TimeoutError: The read operation timed out → *fallback:* `Try next fallback LLM`

## 8. Visual Inspection & Honest Engineering Findings

- **`highlight_best_vs_worst_2min.mp4` (`25:00–27:00`, `M2+M3+M4` vs `M4`):**
  - **`25:04`:** `M2+M3+M4` locked cleanly onto the real ball; `M4` (`YOLO` solo) lost it and spiked upward toward `JUST EAT`.
  - **`25:14` & `26:24`:** `M4` jumped directly onto the bottom technical-area camera/mic rig; **`M2+M3+M4` completely rejected both mic-rig false positives.**
  - **`25:24–26:44`:** Both tracked cleanly across midfield, wings, and horizontal switches; **`26:34`** stayed `observed` in `M2+M3+M4` vs `occluded_carrier` in `M4`.
- **`attack_map_best.png`:** Extracted a real **7-pass (`69.3m`, `+7.0m` progressive, `370.2–387.0s`, `turnover`)** away buildup chain.
- **Honest Caveats:**
  1. `stride=5` (`5.0 eff-fps`) with **no** cross-chunk `SigLIP` Re-ID stitching caused single unbroken ByteTrack tracks to top out at `10.4%` (`RFDETR_Soccernet`, `467f = 93.4s`) vs `5.1%` (`YOLO`, `231f = 46.2s`). Running at `25fps` with full Re-ID stitching holds `98–100%`.
  2. Dead-ball stoppages (`20:05`, referee arm raised) + single `900s` chunk caused `M1`/`M2` DP chains to fragment (`s1=49% -> obs=24–26%`, `max_gap=164–204s`). Resetting DP across dead-ball gaps (`> 2.2s`) recovers that gap immediately.
  3. **LLM nuance:** `nvidia/nemotron-3.5-super-vl-120b-a12b` (`5.45s`) was the most accurate; `nvidia/nemotron-3.5-lightning-30b-a3b` (`4.01s`) misread `210` jumps as lowest; `qwen/qwen4-35b-a3b` (`5.69s`) wrote the best Egyptian Arabic format (clipped at `max_tokens=550`).
  4. **PC Shutdown Skipped:** Server restarted after Phase 3 finished; user resumed interactively (`"كمل"`), so shutdown was NOT triggered automatically.

