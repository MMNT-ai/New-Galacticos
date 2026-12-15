# مقارنة تفصيلية: النسخة القديمة (`legacy_notebooks`) vs النسخة المطوّرة (`ML Project`)

يوضح هذا المستند الفروقات الجوهرية بين النوتبوكس الأصلية الموجودة في المجلد الاحتياطي `ML Project/legacy_notebooks/` والنسخة المطوّرة الجاهزة للإنتاج (Production-grade) الموجودة مباشرة في `ML Project/`.

---

## 1. الفروقات العامة والمعمارية (Project-Wide Changes)

| الجانب | النسخة القديمة (`legacy_notebooks`) | النسخة المطوّرة (`ML Project`) |
|---|---|---|
| **هيكلة الكود** | كود مباشر ومكرر داخل كل نوتبوك بدون موديولات مشتركة أو اختبارات. | كود منظم في موديولات تحت `src/` (`data.py`, `preprocessing.py`, `dl_models.py`, `evaluation.py`, `inference.py`) مع اختبارات في `tests/test_pipeline.py`. |
| **حفظ وإعادة تشغيل الموديلات** | لا يوجد تصدير منظم للـ artifacts أو اختبار إعادة تحميل. | حفظ كامل للموديلات والـ preprocessors والـ embeddings والـ metadata في `artifacts/` مع Reload Smoke Test. |
| **حجم وتغطية الداتا** | **7,033 لاعب** (8 دوريات كانت ناقصة وبها 29–37 لاعب فقط مثل بولندا وروسيا والنرويج والسويد والتشيك واليونان وكوريا والصين). | **8,697 لاعب** (تغطية كاملة لـ 36 دوري عالمي في `Data/master_players_outfield_clean.csv`). |
| **تنظيف الشذوذ (Data Hygiene)** | تنظيف جزئي لـ `age_exact = 2025` فقط مع بقاء نسب مستحيلة وقيم مكررة. | تنظيف `age_exact` و `player_age`، وتصحيح النسب المستحيلة `> 100%` (مثل `dribble_success_pct = 385.7%` و `non_penalty_conversion_pct = 300%`)، وتعليم **104 لاعب** منتقَل تم احتساب دقائقهم مرتين. |
| **معالجة القيم المفقودة (Imputation)** | ملء كل الـ `NaN` بـ median المركز (`PositionGroupImputer`)، ما شوه إحصائيات الأحداث التي غيابها يعني `0`. | معالجة MNAR ذكية: إحصائيات الأحداث تُملأ بـ `0.0` + إضافة missingness flags، بينما البيانات البيومترية فقط تأخذ median المركز. |
| **البحث عن اللاعبين** | البحث بالاسم كان يرتب بالدقائق فقط، ما سبب تضارب أسماء (مثلاً `"J. Bellingham"` كان يرجّع *Jobe* بدل *Jude*). | نظام بحث مميّز (`disambiguated lookup`) يمنع تضارب الأسماء. |
| **أنواع الموديلات** | ML تقليدي فقط (`LogisticRegression`, `RandomForest`, `XGBoost`, `CatBoost`, `PCA`, `KMeans`). | Hybrid ML + Deep Learning على GPU: إضافة **`TabICLv2`** (Pretrained Tabular Transformer)، وشبكات **PyTorch CUDA** مخصصة، و **`LightGBM`**، مع Stacking و Calibration. |
| **التقييم والتفسير** | CV فقط أو In-sample في بعض النوتبوكس بدون فترات ثقة أو تفسير. | Holdout Test Sets حقيقية، `GroupKFold` على مستوى الدوريات، **Bootstrap 95% CIs**، **SHAP Interpretability**، وتحليل أخطاء حسب الشرائح (Slices). |

---

## 2. المقارنة التفصيلية لكل Notebook

### أولاً: `Tactical_Role_Classifier.ipynb`
* **حجم النوتبوك:** من 23 خلية (498 سطر كود) ← 22 خلية (681 سطر كود) مع استدعاء موديولات `src/`.
* **أهم التطويرات:**
  1. **Within-Position Quantiles بدون تسريب:** إضافة `WithinPositionQuantileTransformer` يتم عمل `fit` له داخل كل fold تدريبي فقط لقياس ترتيب اللاعب داخل خطه (`DEF` / `MID` / `FWD`).
  2. **إضافة Deep Learning و Foundation Model:**
     * **`TabICLv2`** (Pretrained Tabular Transformer على GPU، وحصل على وزن `73.9%` في الـ ensemble).
     * **`PLRMultiTaskRoleNet`** (شبكة PyTorch Residual بـ Periodic Numerical Embeddings و position-masked softmax و **Head مخصص للدور الثانوي `Secondary Role`** بدل اعتباره مجرد ناتج جانبي).
  3. **إضافة `LightGBM` و Stacking Ensemble.**
  4. **تقييم أكثر صرامة:** حجز **15% Stratified Holdout Test Set** غير ملموسة، وإضافة اختبار **Group-by-League** للتأكد من التعميم على دوريات لم يرها الموديل، مع **SHAP** و **Bootstrap 95% CIs**.

---

### ثانياً: `Playing_Style_Matching.ipynb`
* **حجم النوتبوك:** من 12 خلية (262 سطر كود) ← 16 خلية (434 سطر كود).
* **أهم المشاكل التي تم إصلاحها:**
  1. **حل مشكلة الـ Collinearity الشديدة:** كان هناك 8 أزواج فيتشرز بينهم ارتباط `|r| > 0.85` (مثل `on_ball_involvement_per90` مع `passes_total_per90` بـ `r = 0.989`)؛ ما جعل Cosine Similarity يكرر وزن إحصائيات الحجم ويطمس الفروق التكتيكية.
  2. **إزالة القيم الشاذة المؤثرة على `StandardScaler`:** مثل `dribble_success_pct = 385.7%` التي كانت تشد المتوسط والانحراف المعياري.
  3. **إلغاء التقييم الـ In-sample:** استبداله ببروتوكول **80% Gallery vs 20% Unseen Query Players**.
* **التمثيلات الجديدة (6 تمثيلات مقارنة):**
  * Whitened / Orthogonalized PCA.
  * Pure Unsupervised Deep Autoencoder (PyTorch GPU: Denoising + Barlow-Twins Covariance Decorrelation).
  * **`TacticalMetricAutoencoder`** (Denoising + Decorrelation + Supervised Contrastive Loss على الـ Gallery فقط).
  * **Hybrid Pretrained-Distilled Tactical Space** (دمج 32-D Deep Metric مع احتمالات الأدوار الخارجة من النوتبوك الأولى).
* **مقاييس وتصوير أفضل:** تتبّع **Statistical Fidelity (`Stat MAE`)** بجانب التماسك التكتيكي (`Top-5 Same-Role`, `Role-Overlap`, `Silhouette`)، مع استبدال 2D PCA بخريطة **UMAP** و `GaussianMixture`.

---

### ثالثاً: `U23_Breakout_Detector.ipynb`
* **حجم النوتبوك:** من 13 خلية (359 سطر كود) ← 16 خلية (656 سطر كود).
* **أهم 5 عيوب تم إصلاحها:**
  1. **إزالة Target-Cutoff Leakage:** سابقاً كانت عتبة النخبة `pos_q80` تُحسب على الداتا كلها (الكبار + الـ U23). الآن تُحسب على الكبار (`Age > 23`) فقط وتُجمّد قبل لمس بيانات الـ U23.
  2. **إزالة حساب قوة الدوري مرتين:** سابقاً كانت `league_power_rating` تدخل كـ feature داخل `X` وتُضرب مرة أخرى في `power_adjusted_score`. الآن الموديل يعتمد على إحصائيات الملعب فقط، وتدخل قوة الدوري مرة واحدة كمعامل بيئة كشفية.
  3. **معالجة تحيز الأساسيين (Starter Bias):** إضافة تجربة **Usage-Blind (Per-90 Impact Only)** لاكتشاف البدلاء الصغار ذوي التأثير العالي (18–20 سنة) الذين يظلمهم تقييم المباريات الرسمي.
  4. **التوسع لـ Classification + Regression (`xRating`) + Calibration:**
     * إضافة توقع التقييم المتوقع المستمر **`xRating`** باستخدام `TabICLv2 Regressor` و `PLRBreakoutMultiTaskNet` (Multi-task: `P(elite)` + `xRating`) مع GBDTs.
     * استبدال العتبة العشوائية `0.50` بـ **Smooth Platt (Sigmoid) Calibration + OOF-tuned threshold (`0.425`)** مع `ECE = 0.0117` لمنع تساوي أفضل المواهب عند `100.0%`.
  5. **SHAP Explainability & Slice Analysis:** تحليل الأداء حسب المركز، مستوى الدوري، والفئة العمرية، مع تفسير SHAP لكل لاعب موهوب.

---

## 3. ملخص مقارنة النتائج (Before vs After)

| المشروع | المقياس (Metric) | النسخة القديمة (`legacy_notebooks`) | النسخة المطوّرة (`ML Project`) | أبرز أسباب التحسن |
|---|---|---:|---:|---|
| **Tactical Role Classifier** | Top-1 Accuracy | `0.8568` (CV فقط) | **`0.8636`** (`0.8674` CV) | داتا 8,697 كاملة + `TabICLv2` + Within-Pos Quantiles |
| | Secondary Role Match | `0.6833` (CV فقط) | **`0.7257`** (`+4.24%`) | Head مخصص للدور الثانوي في `PLRMultiTaskRoleNet` |
| | Multi-Class Log-Loss | `0.3578` (CV فقط) | **`0.3254`** (`0.3168` CV) | `TabICLv2` بوزن `73.9%` في الـ Ensemble |
| **Playing-Style Matching** | Top-5 Same-Role | `0.6957` (in-sample) | **`0.8215`** (`+13.9%` out-of-sample) | PyTorch SupCon+DAE Deep Metric + NB1 Role Posteriors |
| | Top-5 Role-Overlap | غير مقاس | **`0.9723`** (unseen queries) | فضاء 43-D نظيف ومزال الارتباط (Decorrelated) |
| | Cosine Silhouette (`k=11`) | `0.0949` (in-sample) | **`0.6687`** (unseen queries) | Deep Metric Geometry + UMAP |
| **U23 Breakout Detector** | Unseen U23 ROC-AUC | `0.9361` (مع leakage) | **`0.9509`** (`0.9515` TabICLv2) | `TabICLv2` بوزن `88.1%` بدون تسريب بيانات |
| | Unseen U23 PR-AUC | `0.7550` (مع leakage) | **`0.7773`** (`0.7784` TabICLv2) | عتبة كبار فقط (Senior-only cutoff) + Platt Calibration |
| | Unseen U23 F1 | `0.6316` (`@0.50`) | **`0.6782`** (`0.6832` TabICLv2) | OOF threshold (`0.425`) + Platt Calibration (`ECE=0.0117`) |
| | Expected Rating (`xRating`) | غير موجود | **`0.1080` RMSE / `0.0785` MAE** | `TabICLv2 Regressor` + GBDT blend ($R^2 = 0.738$) |
