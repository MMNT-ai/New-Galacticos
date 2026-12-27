# التقرير الشامل — اختبار حقيقي لمنظومة New Galácticos على مباراة كرواتيا 1-1 التشيك (EURO 2020 VIP Tactical Camera)

- **التاريخ:** `2026-12-27`
- **المصدر:** `C:\Users\khaled Rabbah\Videos\Football Matches Tactical Cam\01 - FULL MATCH ｜ Croatia 1-1 Czechia ｜ VIP Tactical Camera ｜ EURO 2020 ｜.webm`
- **المواصفات:** `1.2 GB` · `AV1` · `1920×1080` · `25 FPS` · `99 دقيقة و27 ثانية` (`OpenCV` يقرأ `AV1` مباشرة ✅)
- **المقطع المختبر:** `25:00` – `25:30` (`30.0s` · `750` فريم @ `25fps` · `H.264 1080p` · `20.02 MB` — لعب حي متواصل بدون أي قطع)
- **اللاعب المختار:** **`Track #11` — Czechia Midfielder #11 (قميص أبيض · `MID` · عمر 26)**
- **المساحة المتاحة على الأقراص:** `C: 5.1 GB` · `W: 9.0 GB` (تم الحفاظ على حجم المخرجات خفيفاً)

---

## 1. مقارنة منفصلة لجميع موديلات كشف الكرة (5 موديلات + Hybrid + تجربة Crop)

### أ) على `Croatia vs Czechia` (`0s–15s` · `375` فريم @ `25fps` · `1280×720` · `LOOCV = 0.822m` · تغطية `100.0%`)

| الموديل | الحجم | النوع | Raw % (صندوق) | **Masked % (جوه الملعب)** | نسبة الوهم خارج الملعب | أقصى فجوة | ثقة متوسطة | التطابق مع YOLO | السرعة |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`YOLO` (الأساسي)** | — | 1-frame | `54.1%` (`271`) | **`49.3%`** (`210`, `0.56/f`) | **`22.5%`** | `0.64s` | `0.43` | `100.0%` | `4.6 FPS` |
| `WASB (HRNet)` | `5.82 MB` | 3-frame `512×288` | `43.7%` (`308`) | `1.3%` (`5`, `0.01/f`) | `98.4%` | `9.12s` | `0.64` | `0.0%` | `66.4 FPS` |
| `ResTrackNetV2` | `4.85 MB` | 3-frame `512×288` | `19.2%` (`111`) | `4.0%` (`17`, `0.05/f`) | `84.7%` | `6.08s` | `0.52` | `66.7%` | **`86.7 FPS`** |
| `TrackNetV2` | `43.31 MB` | 3-frame `512×288` | `1.1%` (`5`) | `0.0%` (`0`) | `100.0%` | `15.00s` | `0.00` | `0.0%` | `64.6 FPS` |
| `DeepBall-L` | `3.94 MB` | 1-frame `1280×720` | `3.7%` (`17`) | `0.0%` (`0`) | `100.0%` | `15.00s` | `0.00` | `0.0%` | `14.4 FPS` |
| `HYBRID + ResTrackNetV2` | — | Y + ResT | `50.9%` (`217`) | **`50.9%`** (`217`, `0.58/f`) | — | `0.64s` | `0.44` | `100.0%` | `4.4 FPS` |

> **التحقق من التطبيع (Normalization Audit):** تم مراجعة `wasb_repo/src/dataloaders/__init__.py` والتأكد أن المعالجة (`RGB`, `[0,1]`, `mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`) مطابقة 100% للمصدر الرسمي — إذاً الانهيار حقيقي بسبب **فجوة الدومين والحجم (Domain & Scale Gap)** وليس Bug في الكود.

### ب) فرضية قص المدرجات (`Pitch-Band Crop: y=[216..648]` · `0s–6s` · `150` فريم @ `25fps` · مرجع `YOLO MASKED = 70.0%`)

| الموديل (`threshold=0.25`) | Raw % | **Masked % (جوه الملعب)** | التطابق مع `YOLO` | الاستنتاج |
|---|---:|---:|---:|---|
| `WASB (HRNet)` | `49.3%` | `5.3%` (`8/150`) | **`83.3%` (`5/6`)** | دقة حقيقية عالية عند الإطلاق لكن تغطية ضعيفة بدون fine-tuning |
| `ResTrackNetV2` | `41.3%` | **`9.3%`** (`14/150`) | **`85.7%` (`12/14`)** | أفضل موديل زمني واعد للـ fine-tuning (`86.7 FPS`) |
| `DeepBall-L` | `2.7%` | `0.7%` (`1/150`) | `0.0%` | القمم السابقة (`max=0.996` عند `y=0.28..0.92`) كانت على شريط إعلان `JUST EAT` البرتقالي |

**القرار الهندسي النهائي لموديلات الكرة:** إبقاء **`ball_backend="yolo"`** هو الافتراضي الوحيد الموثوق حالياً عبر **3 دومينات مختلفة** (`CV_Task` 720p عربي بدخان `60.6%`، `brazil_vs_france` 480p `40.6%`، `Croatia vs Czechia` 1080p Tactical Cam `49.3%–70.0%`). ولتحقيق قفزة حقيقية نحتاج **Fine-tuning مع Hard Negatives** (إعلانات LED + كاميرا الميكروفون + الشرابات البيضاء) باستخدام `scripts/label_ball_frames.py` و`scripts/finetune_ball_models.py`.

---

## 2. نتائج البايبلاين الكامل (`CV + ReID + Calibration + Tactical 2D + 41 Features + 3 ML Models`)

- **المدة الزمنية الإجمالية:** `235.4s` (`v1`) / `236.4s` (`v2`) — تقريباً `4 دقائق` لكل `30 ثانية` (`1080p @ 25fps`, `batch=4`, `HIGH`).
- **التتبع والهوية (`ByteTrack + SigLIP FP16 cuda:0`):**
  - رؤية اللاعب المستهدف **`Track #11`**: **`100.0%`** (`750/750` فريم متواصل `bytetrack_continuous`).
  - فحوصات **`SigLIP`**: `6/6` فحص ناجح، **`0`** تبديل هوية (`ID switches`).
- **معايرة الملعب (`Auto 32-Keypoint Homography + Optical Flow`):**
  - التغطية: **`100.0%`** · خطأ `LOOCV`: **`0.803m`** (أفضل معايرة حتى الآن!).
- **البيانات البدنية (Calibrated Telemetry):**
  - السرعة القصوى: **`24.39 km/h`** (منطقية جداً ✅)
  - المسافة المقطوعة في 30 ثانية: **`0.094 km` (`94m`)** (منطقية جداً ✅)
  - ⚠️ التمديد على 90 دقيقة (مشكلة معروضة أدناه): `16.91 km/90` · **`180.0 sprints/90`**!
- **السيطرة التكتيكية (`Voronoi Space Control & Team Shape`):**
  - السيطرة على المساحة: Home **`36.6%`** / Away **`63.4%`**
  - خط الدفاع: Home **`19.5m`** / Away **`47.7m`**
  - شكل الفريق: Home `44.4×31.8m` (`844.4 m²`) / Away `38.1×39.7m` (`1017.5 m²`)
- **سلاسل التمريرات (`Pass Chains` — بعد الإصلاح `v2`):**
  - عدد السلاسل: **`2`** · أطول سلسلة: **`2` تمريرات** · `team_passes = 3` · **`team_shots = 0`** (حُذفت التسديدة الوهمية!)
  - `Chain #1 (home, 9.96s–18.44s)`: `2 passes`, `39.2m`, progressive `+21.4m`, `inverted_frames = []`
  - `Chain #2 (home, 24.12s–26.72s)`: `1 pass`, `18.0m`, progressive `+17.2m`, `ended_by = turnover`, `inverted_frames = []`
  - **`attack_map.png` (بعد الإصلاح `v2`):** يعرض فعلاً **`HOME | 2 PASSES (39.2 m) | Progressive: +21.4 m`** ✅
- **نماذج الـ ML/DL الثلاثة (`41-Feature Bridge`):**
  - **الدور التكتيكي الأساسي:** **`Deep_Lying_Playmaker_Regista` (`74.1%`)** — إجماع 4/4 (`PLRMultiTaskRoleNet`, `CatBoost`, `LightGBM`, `XGBoost`).
  - **رأس التكيّف الثانوي (Secondary Head):** `Ball_Winning_Destroyer` (`71.4%`). *(ملحوظة UX: رأسان منفصلان لذا مجموعهما ليس 100% — يجب توضيح ذلك في الواجهة)*.
  - **`xRating`:** **`6.69`** (مقابل حد النخبة `MID q80 = 7.11`) · `breakout_prob = 0.5%` (عمر 26 > 23).
  - **محرك القرار (`Decision Engine`):** **`47.3 / 100` (`Pass`)** · `sample_confidence = 15.0%` (`0.50 min`) · `tactical_fit = 63.7` · `upside = 10.8` · `physical = 89.3`.
  - **أقرب 5 توائم أسلوب (`Style Twins`):** `J. Nielsen` (`97.0%`, Silkeborg)، `M. Kranevitter` (`96.9%`)، `Waleed Bakshwn` (`96.7%`)، `D. McCarty` (`96.5%`)، `Naif Hazazi` (`96.5%`).

---

## 3. مقارنة منفصلة لموديلات الـ `LLM` والـ `VLM` على `NVIDIA NIM`

### أ) موديلات الـ `LLM` النصية (8 موديلات من `ai_config.local.json`)

| الموديل | بدون تعديل (`thinking ON`) | **بعد `enable_thinking=False`** | الحالة |
|---|---:|---:|---|
| **`nvidia/nemotron-3.5-super-vl-120b-a12b`** | `10.14s` (`rc=2285`) | **`1.30s` (`rc=0`, أسرع `7.8×`!)** | ✅ شغّال وممتاز |
| **`nvidia/nemotron-3.5-lightning-30b-a3b`** | `15.44s` (`EMPTY` — استنزف 1200 tok!) | **`0.87s` (`rc=0`, أسرع `17.7×`!)** | ✅ أُنقذ بالكامل! |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `2.71s` (`OK`, `rc=670`) | — | ✅ شغّال وسريع |
| `qwen/qwen4-35b-a3b`, `z-ai/glm-5.3-flash`, `minimaxai/minimax-m3.1-flash`, `nemotron-3.5-bolt-e4b`, `step-5-preview`, `kimi-k3.1-pro` | `22s–120s` Timeout | — | ❌ طابور/انقطاع |
| `google/gemma-3-12b-it`, `google/gemma-3-4b-it`, `nvidia/cosmos-reason2-8b`, `nemotron-3-ultra-550b-a55b` | `0.18s–0.32s` **`404`** | — | ❌ أسماء قديمة في `ai_config.local.json` |

### ب) موديلات الـ `VLM` البصرية (على فريمات `overlay.mp4` الحقيقية)

| الموديل | اختبار 6 فريمات | اختبار فريم واحد (`640×360`) | السبب الحقيقي |
|---|---|---|---|
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | ❌ `503` (`0.78s–1.72s`) | ❌ `503` (`2.38s`) | **`content safety screening is temporarily unavailable`** (عطل سيرفر لدى NVIDIA NIM لفلتر الصور، بينما النص شغّال `1.30s`!) |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | ❌ `Timeout 120.35s` | ❌ `Timeout 120.46s` | تعليق سيرفر الصور على NVIDIA |

> **ملحوظة عن `Track #11` والـ VLM جوه البايبلاين:** لم يُسجّل `Track #11` أي نافذة قرب كافية من الكرة (`0` ball-proximity windows) خلال الـ 30 ثانية، لذلك تخطّى البايبلاين استدعاء VLM بنظافة (وهذا منطقي، وموثّق في اللوج: `No ball-proximity windows detected; skipping VLM enrichment`).

### ج) اختبار الـ `Scouting Agent` الكامل (`LLM + RAG + Tools + ML + CSV`)
1. **استدعاء `find_similar_players` (`J. Nielsen` تحت 23 سنة) — `25.16s` ✅:**
   - نجح ورجّع **`João Neves`** (`PSG`, عمر `22`, تشابه `97.8%`, تقييم `7.18`, `722` دقيقة, `€140M`, `Ligue 1`) مع تحليل عربي احترافي!
2. **استدعاء الأداة الجديدة `get_video_attack_chains` على `croatia_cz_tactical_test` — `14.62s` ✅:**
   - قرأ بيانات الفيديو الحقيقية بالكامل (`30s`, `24.39 km/h`, `36.6%/63.4%`, خط دفاع `19.5m/47.7m`, أطول هجمة `9.96s–18.44s`, `2` تمريرات, `39.2m`) وشرحها بالعربي بدقة!

---

## 4. المشاكل الـ 6 التي تم إصلاحها والتحقق منها فعلياً (`py_compile` + `v2` Re-run ✅)

1. **`events.py` (تضييق حدود الملعب):** تم تغيير `55.0×36.5m` → `53.3×34.6m` لتقليص التقاط الأجسام خارج خط التماس.
2. **`events.py` (`_detect_shot_after`):** تم إصلاح `frame_start: 159 > frame_end: 158` وحصر المرمى عند `|y| <= 6.2m` و `sign * x >= 18.0m` → اختفت التسديدة الوهمية (`team_shots: 1 → 0`, `inverted_frames = []`).
3. **`tactical_2d.py` (`attack_map.png`):** تم تعديل اختيار أفضل سلسلة ليُفضّل الهجمات ذات التمريرات الحقيقية (`passes_count >= 1`) → تم التأكد بصرياً أن الخريطة تعرض **`2 PASSES (39.2 m)`**.
4. **`decision.py` (صدق نقاط القوة):** منع مدح `duels_won_per90` / `passes_key_per90` / `non_penalty_goals_per90` الناتجة عن **انكماش Empirical Bayes** في الكليبات القصيرة (`<3 min`) → اختفت جملة `Strong physical duel output (4.46 duels won / 90)` الخاطئة رغم وجود `0` duels مرصودة!
5. **`api.py` + `pipeline.py` (صدق مصدر الحدث):** إضافة `"vlm_enriched"` وعدم كتابة `"gemini_vlm"` إلا إذا نجح الـ VLM فعلاً وغيّر الحدث (بدلاً من الكذب عند الفشل أو عند استخدام NVIDIA NIM).
6. **`llm_router.py` + `vlm_enricher.py` (`enable_thinking=False` لـ Nemotron):** حقّق تسريع **`7.8×`** لـ `super-vl-120b` (`10.14s → 1.30s`) وأنقذ `lightning-30b` من الفشل الكامل (`EMPTY → 0.87s`).

---

## 5. المشاكل المتبقية (خطة العمل الصريحة للمرحلة القادمة)

| الأولوية | المشكلة الحقيقية المرصودة | السبب الدقيق | الحل المقترح |
|---|---|---|---|
| **P0** | كاميرا الميكروفون الزرقاء أسفل خط التماس (`00:15` في `side_by_side.mp4`) ما زالت تُرسم كنقطة كورة وتسبب تمريرة وهمية `26.9m` | `events.py` فلتر `ball_m` فقط خارج `34.6m` ولم يحذف نفس الفريم من **`ball_px`** (المستخدم في الرسم والـ interpolation!) | حذف أي فريم من `ball_px` يقع خارج حدود الملعب عند توفر Homography |
| **P0** | **انقطاع VLM في NVIDIA NIM** (`503 content safety screening unavailable` + `120s timeout` على `nano-omni`) | عطل طرف ثالث على سيرفر صور NVIDIA | إضافة **احتياطي VLM متعدد المزودين** (مثلاً Gemini Free أو OpenRouter أو Groq Vision) في `ai_config` |
| **P1** | `telemetry` يعرض `16.91 km/90` و **`180.0 sprints/90`** في كليب 30 ثانية | التقييد (`short_caps`) طُبّق على مدخلات الـ ML فقط ولم يُطبّق على كائن `telemetry` المعروض | عدم حساب `/90` للـ `telemetry` إذا كانت المدة `< 3 min` أو إظهار تحذير `raw_extrapolated` وسقف واقعي |
| **P1** | **`build_csv_report(396186)` يرجع `404`** رغم أن `style_matching.tactical_twins` أرجع `J. Nielsen (id=396186)` | `build_csv_report` يبحث في `nextgen_csv` فقط دون Fallback إلى `master_outfield_csv` (`API Football`) | إضافة fallback لقراءة تقارير لاعبي `master_outfield_csv` التاريخيين |
| **P1** | تصنيف لاعبين من كرواتيا (`#22` و `#26`) كـ `referee` + تبدّل ID الحكم (`#18 → #25`) | خطأ كلاس من `YOLO` في اللقطات البعيدة/الأطراف | دمج `cls` مع **تصنيف ألوان التيشيرت (K-Means / Lab cluster)** لتصحيح الحكم مقابل الفريقين |
| **P2** | `4` أسماء موديلات معطّلة (`404`) داخل `ai_config.local.json` + `get_ai_runtime()` لا يُرجع `available_models` | قائمة قديمة من NVIDIA + حقل ناقص في `config.py` | تنظيف القائمة وتمرير `available_models` من `get_ai_runtime()` |
| **P2** | تحذيرات `sklearn InconsistentVersionWarning (1.9.0 → 1.9.1)` عند كل تشغيل ML | اختلاف نسخة `scikit-learn` بين التدريب والتشغيل | تثبيت `scikit-learn==1.9.0` أو إعادة حفظ الـ pipelines على `1.9.1` |
| **P2** | دقة الكرة على البث الحقيقي ما زالت `49.3%–70.0%` مع `YOLO` (وموديلات `WASB-SBDT` `0%–9.3%`) | فجوة الدومين + إعلانات LED | إكمال التعليم عبر `scripts/label_ball_frames.py` (موجود مجلد `data/ball_finetune_dataset/`!) وتدريب `YOLO` و`ResTrackNetV2` / `WASB` |

---

## 6. الملفات والمخرجات المحفوظة على القرص
- فيديو المقارنة الكامل (`v2` بعد الإصلاح): `apps/backend/data/jobs/croatia_cz_tactical_v2/side_by_side.mp4`
- خريطة الهجمة (`v2` بعد الإصلاح): `apps/backend/data/jobs/croatia_cz_tactical_v2/attack_map.png`
- تقرير JSON الكامل (`v2`): `apps/backend/data/jobs/croatia_cz_tactical_v2/report.json`
- مقارنة 6 لوحات لموديلات الكرة (15 ثانية): `scratch/croatia_czechia/ball_shootout/croatia_ball_6way_masked.mp4`
- نتائج اختبارات الموديلات JSON: `scratch/croatia_czechia/ball_shootout/shootout_results.json`, `scratch/croatia_czechia/llm_models_shootout.json`, `scratch/croatia_czechia/llm_models_shootout_v2.json`
