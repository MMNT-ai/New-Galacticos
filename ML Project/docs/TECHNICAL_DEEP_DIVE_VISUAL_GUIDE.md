# الدليل التقني العميق والمصوّر لجميع الموديلات والهندسة البرمجية
## (Complete Visual Technical Deep Dive — From Basics to Deep Learning & Transformers)

هذا المرجع يشرح **بالتفصيل الممل ومن الصفر** كيف يعمل كل كود، وكل دالة، وكل نموذج ذكاء اصطناعي (ML & Deep Learning) في المجلد المطوّر `ML Project/`، مع مقارنة كل جزء بالنسخة القديمة (`legacy_notebooks`)، وتوضيح **لماذا تم اختيار كل خوارزمية وهندسة معمارية دون غيرها** مدعوماً بالمخططات والمعادلات والأرقام الفعلية.

---

## القسم الأول: الأساس المشترك — لماذا احتجنا موديولات `src/` قبل أي موديل؟

في المشاريع البسيطة، يكتب المطور كل شيء داخل خلايا النوتبوك مباشرة. لكن عند التطوير لمرحلة **الإنتاج (Production-grade)** ظهرت 4 مشاكل خطيرة في الداتا والبايبلاين القديم، وتم حلها في `ML Project/src/`:

```mermaid
flowchart LR
    RAW["master_players_ml_ready.csv<br/>بيانات خام (بها شواذ وتسريب)"] --> D["src/data.py<br/>تنظيف وتوثيق الشواذ<br/>+ البحث الآمن"]
    D --> P["src/preprocessing.py<br/>تعويض MNAR الذكي<br/>+ هندسة الميزات<br/>+ Quantiles داخل المركز"]
    P --> M["src/dl_models.py & GBDTs<br/>PyTorch CUDA + TabICLv2<br/>+ CatBoost/XGB/LGBM"]
    M --> E["src/evaluation.py<br/>Bootstrap 95% CI + ECE<br/>+ Calibration + Artifacts"]
    E --> I["src/inference.py<br/>إعادة تحميل وتشغيل آمن"]
```

### 1. أخطاء البيانات الخفية التي اكتشفها `src/data.py` (`build_clean_outfield_dataset`)
1. **أعمار مستحيلة (`age_exact = 2025.0`):** بسبب غياب سنة الميلاد في 3 لاعبين؛ تم تحويل أي عمر خارج `[15, 50]` إلى `NaN`.
2. **نسب مئوية مستحيلة تتجاوز 100% (`BOUNDED_PCT_COLS`):** تم رصد **26 قيمة خاطئة** (`24` في `non_penalty_conversion_pct` وصلت لـ `300%`، و `2` في `dribble_success_pct` وصلت لـ `385.7%`). وجود قيمة `385%` يدمر المتوسط والانحراف المعياري في `StandardScaler`! تم تحويلها إلى `NaN`.
3. **الانتقالات المضاعفة (`is_double_counted_transfer`):** وسم **104 لاعب** لعبوا لأكثر من نادٍ في نفس الموسم (`team_count >= 2` و `games_minutes > 3800`) لأن API-Football يجمع الدقائق أحياناً بشكل مكرر.
4. **تضارب الأسماء (`lookup_player`):** في قاعدة البيانات **436 صفاً** بأسماء متكررة (مثلاً `"J. Bellingham"` تنطبق على *جود بيلينجهام* في ريال مدريد و*جوب بيلينجهام* في سندرلاند). الترتيب القديم بالدقائق فقط كان يعيد جوب بدلاً من جود! دالة `lookup_player` تحل التضارب عبر التطابق التام ثم تصنيف قوة الدوري (`league_power_rating`) ثم الدقائق أو تحديد النادي مباشرة.

### 2. سر معالجة القيم المفقودة الذكية في `src/preprocessing.py` (`PositionGroupImputer`)
في الإحصاء يوجد نوعان من القيم المفقودة (`NaN`):
* **MCAR / MAR (غير مسجّل فعلياً):** مثل `height_cm` أو `weight_kg`؛ هنا `NaN` يعني أن القياس لم يُكتب في المصدر، وبالتالي أنسب تعويض له هو **وسيط نفس المركز** (`median` of `DEF` / `MID` / `FWD`).
* **MNAR (Missing Not At Random — مفقود لأن الحدث = صفر):** في فحص النوتبوك الأولى:
  * `tackles_blocks_per90`: **1,592** قيمة `NaN` مقابل **10** أصفار حرفية فقط!
  * `shots_on_per90`: **986** `NaN` مقابل **5** أصفار فقط!
  * `dribbles_success_per90`: **547** `NaN` مقابل **3** أصفار فقط!
  * هذا يثبت أن API-Football يترك الخانة `null` عندما يكون اللاعب لم يقم بأي بلوك أو تسديدة. لو ملأناها بـ median المركز (كما في النسخة القديمة)، سنعطي مهاجماً لم يقم بأي بلوك رقم بلوكات وهمياً، أو مدافعاً لم يسدد رقم أهداف وهمياً!
  * **الحل (`semantic=True`):**
    1. أعمدة المعدلات والمساهمات (`RATE_ZERO_FILL_COLS`) تُملأ بـ **`0.0`**.
    2. أعمدة القياسات البيومترية والنسب المئوية غير المعرّفة (`0/0`) تُملأ بـ **وسيط نفس المركز** المحسوب من **بيانات التدريب فقط**.
    3. إضافة أعمدة ثنائية (`*_is_missing` = `0` أو `1`) لتعرف الشبكة العصبية والأشجار هل الصفر/الوسيط كان أصلاً مفقوداً أم حقيقياً.

### 3. هندسة الميزات الكروية (`ScoutingFeatureEngineer`) — 10 ميزات جديدة بلا أي Leakage
تُحسب على كل صف بمفرده (Row-wise)، أي لا تقرأ بيانات لاعبين آخرين ولا يمكن أن تسرّب بيانات الاختبار:

| الميزة المهندسة | المعادلة التقنية | الفائدة الكروية |
|---|---|---|
| `fe_defensive_actions_per90` | `tackles_total + interceptions + blocks` | قياس الحجم الدفاعي الإجمالي لكل 90 دقيقة |
| `fe_np_goal_contrib_per90` | `non_penalty_goals + goals_assists` | الإنتاج الهجومي الصافي من اللعب المفتوح |
| `fe_attack_vs_defense_logratio` | $\log(1 + \text{Shots}+\text{KeyPass}+\text{Drib}) - \log(1 + \text{Def})$ | مقياس متوازن (بلا انفجار عند القسمة على صفر) يحدد هجومية أم دفاعية اللاعب |
| `fe_shot_accuracy_smooth` | $\frac{\text{shots\_on}}{\text{shots\_total} + 0.25}$ | دقة التسديد مُنعّمة (Laplace smoothing) لمن سدد كرة أو اثنتين فقط |
| `fe_carry_threat_per90` | `dribbles_success + fouls_drawn` | خطورة حمل الكرة وكسر الخطوط وكسب الأخطاء |
| `fe_creativity_per_touch` | $\frac{\text{passes\_key}}{\text{on\_ball\_involvement} + 1.0}$ | نسبة الخطورة والتمريرات المفتاحية من مجمل لمسات اللاعب |
| `fe_pass_to_defense_ratio` | $\log(1 + \text{passes\_total}) - \log(1 + \text{Def})$ | يفصل بوضوح بين الموزّع/المدافع الباني للعب وبين القاطع الصريح |
| `fe_physical_duel_index` | $(\text{height\_cm} - 165) \times \frac{\text{duel\_win\_pct}}{100}$ | تفاعل الطول مع نسبة الفوز بالالتحامات (يميز الـ Target Man والـ Stopper) |
| `fe_interception_share` | $\frac{\text{interceptions}}{\text{Def} + 0.25}$ | قارئ اللعب وخطوط التمرير مقابل التدخل البدني |
| `fe_block_share` | $\frac{\text{blocks}}{\text{Def} + 0.25}$ | مدافع التغطية والارتقاء داخل الصندوق |

### 4. تحويل المئينات داخل المركز بدون تسريب (`WithinPositionQuantileTransformer`)
* **لماذا نحتاجه؟** مقارنة `passes_total_per90 = 55` تختلف تماماً في سياق المدافع عن لاعب الوسط عن المهاجم.
* **كيف يمنع التسريب؟** أثناء `fit(X_train)` يقوم بتدريب `QuantileTransformer(n_quantiles=400, output_distribution='uniform')` **منفصل لكل مركز (`DEF`, `MID`, `FWD`) على صفوف التدريب فقط**. ثم في `transform(X_val/test)` يحول أرقام اللاعب لترتيبه النسبي `[0, 1]` داخل مركزه.

---

## القسم الثاني: لماذا أدخلنا التعلم العميق (`PLR` و `TabICLv2`) على البيانات الجدولية؟

تاريخياً، كانت خوارزميات الأشجار (`XGBoost`, `CatBoost`, `LightGBM`) تتفوق على الشبكات العصبية العادية (MLPs) في الجداول لأن الشبكات العادية تعاني من **التحيز الطيفي (Spectral Bias)** — أي تميل لرسم حدود ناعمة جداً وتفشل في التقاط العتبات الحادة (مثلاً الفرق المفاجئ بين `0.1` و `0.4` هدف/90).

تم كسر هذا الحاجز في `src/dl_models.py` بآليتين حديثتين:

### أ) التضمين الدوري للأرقام (`PeriodicEmbeddings / PLR` — Gorishniy et al., NeurIPS 2022)
بدلاً من إدخال الرقم $x_j$ مباشرة للطبقة الخطية، يتم تحويل كل متغير عددي إلى موجات جيبية بترددات متعلَّمة:

$$\phi_j(x_j) = \text{SiLU}\Big( W_j \cdot \big[\sin(2\pi c_j x_j),\; \cos(2\pi c_j x_j)\big] + b_j \Big)$$

```mermaid
flowchart LR
    X["Scalar Feature x_j"] --> FREQ["Multiply by 2*pi*c_j<br/>(Learnable Frequencies)"]
    FREQ --> TRIG["Concatenate sin(...) & cos(...)<br/>(Fourier Features)"]
    TRIG --> LIN["Per-Feature Linear + SiLU"]
    LIN --> OUT["Rich High-Frequency Embedding<br/>+ Raw Skip Connection"]
```
* **الميزة:** تجعل الشبكة العصبية تلتقط الحدود الدقيقة في الأرقام الجدولية بنفس كفاءة الأشجار، مع ميزة إضافية وهي **إمكانية التدريب متعدد المهام (Multi-Task Learning)** وتعلم تمثيلات متصلة (`Embeddings`).

### ب) نموذج الأساس الجدولي المسبق التدريب (`TabICLv2` — Tabular In-Context Learning Transformer)
* **ما هو؟** نموذج Transformer عميق مُدرّب مسبقاً (Pretrained Foundation Model) على ملايين الجداول الاصطناعية والواقعية، يعمل على كرت الشاشة (GPU/CUDA).
* **كيف يعمل (In-Context Learning)؟** بدلاً من بدء التعلم من الصفر على 7,000 صف فقط (حيث قد تعاني الشبكات الكبيرة)، يأخذ `TabICLv2` أمثلة التدريب كـ **Context** عبر آلية **Self-Attention** بين الصفوف والأعمدة ليتنبأ بالصف الجديد باحتمالات معايرة بدقة استثنائية.

---

## القسم الثالث: الموديل الأول — `Tactical_Role_Classifier.ipynb` (التصنيف التكتيكي ثنائي المهام)

### 1. المعمارية الكاملة للنظام
الهدف هنا ليس مجرد تخمين الدور الأساسي، بل توقع **الدور الأساسي (`Primary`)** + **الدور الثانوي (`Secondary`)** عبر 11 دوراً مع ضمان عدم خروج أي توقع عن مركز اللاعب (`Position-Masked Softmax`).

```mermaid
flowchart TB
    IN["Input Features (41 Cols -> 109 Cols after V3)<br/>Semantic MNAR + 10 Domain FE + Within-Pos Quantiles"] --> SPLIT{"Pipeline Routing"}
    SPLIT -- "Unscaled" --> GBDT["LightGBM / XGBoost / CatBoost"]
    SPLIT -- "Scaled (StandardScaler)" --> TRANS["TabICLv2 Transformer (CUDA)<br/>& LogisticRegression (L2)"]
    SPLIT -- "Scaled Numeric + Pos ID" --> PLR["PLRMultiTaskRoleNet (PyTorch CUDA)"]

    subgraph PLR_ARCH["داخل شبكة PLRMultiTaskRoleNet"]
        P1["PeriodicEmbeddings (12 freqs, dim=6)<br/>+ Raw Skip + Pos Embedding (16D)"] --> P2["Linear(256) + LayerNorm + SiLU"]
        P2 --> P3["3x ResidualBlocks (dim=256, Dropout=0.22)"]
        P3 --> P4["Bottleneck Representation (64-D)"]
        P4 --> H1["Head 1: Primary Role<br/>(Position-Masked Softmax + Label Smoothing)"]
        P4 --> H2["Head 2: Secondary Role<br/>(Masks Position AND True Primary Role!)"]
    end

    GBDT & TRANS & H1 --> SLSQP["SLSQP Nested CV Stacking<br/>(0.739 TabICLv2 + 0.133 PLR + 0.119 XGB + 0.009 LGB)"]
    SLSQP & H2 --> FINAL["Final Predictions:<br/>Top-1 Primary + Top-2 Secondary (0.65 H2 + 0.35 P1)<br/>+ Exports oof_role_probabilities.csv to NB2"]
```

### 2. لماذا تم تصميم `PLRMultiTaskRoleNet` بهذا الشكل تحديداً؟
1. **لماذا `Head 2` منفصل للـ Secondary Role؟** في النسخة القديمة كنا نأخذ ثاني أعلى احتمال من موديل الـ Primary. المشكلة أن اللاعب المتخصص (مثل هالاند `99.9%` Poacher) يترك `0.1%` فقط مقسومة عشوائياً بين الأدوار المتبقية! هنا، `secondary_head` يتم تدريبه مباشرة على `y_secondary` مع **حجب الدور الأساسي الحقيقي (`sec_mask[by1] = False`)**، فيركز 100% من سعته على تعلم *"إذا لم يلعب دوره الأساسي، فما أنسب دور بديل له؟"* — ما رفع **Secondary Match** من **`68.33%`** إلى **`72.57%`**.
2. **لماذا أوزان فئات مخففة (`counts ** -0.35`)؟** لأن `Box_To_Box_Midfielder` نادر مقارنة بـ `Attacking_Fullback_Wingback`. الأس `-0.35` يعطي دفعة معتدلة للأقليات بدون تدمير معايرة الاحتمالات (`Log-Loss`) مثل أوزان `balanced` القاسية.

### 3. مقارنة النماذج على الـ 15% Holdout Test Set (1,305 لاعب غير ملموسين)

| النموذج | Top-1 Acc | Top-2 Acc | Secondary Match | Macro-F1 | Log-Loss | الملاحظة التقنية |
|---|---:|---:|---:|---:|---:|---|
| **Hybrid Ensemble (Final)** | **`0.8636`** | **`0.9862`** | **`0.7257`** | **`0.8437`** | **`0.3254`** | الأفضل في كل المقاييس مجتمعة |
| `CatBoost` | `0.8598` | `0.9785` | `0.7126` | `0.8395` | `0.3334` | بطيء جداً في CV (`470s`) وحصل على وزن `0.000` لأن `TabICLv2` غطاه |
| `TabICLv2 (CUDA)` | `0.8598` | `0.9831` | `0.7042` | `0.8399` | `0.3346` | أعلى وزن في المزيج (`73.9%`) وبسرعة `74.7s` فقط (6× أسرع من CatBoost) |
| `XGBoost` | `0.8567` | `0.9816` | `0.6881` | `0.8397` | `0.3744` | وزن `11.9%` للتنوع البنيوي |
| `PLRMultiTaskRoleNet` | `0.8475` | `0.9762` | `0.7111` | `0.8257` | `0.3941` | عموده الفقري (`65%` من `p2`) قاد قفزة الدور الثانوي |
| `LightGBM` | `0.8536` | `0.9816` | `0.6889` | `0.8360` | `0.4329` | وزن `0.9%` |

* **ميزة إضافية حاسمة:** اختبار `GroupKFold` على الدوريات أثبت تعميم الموديل على **دوريات لم يرها الموديل نهائياً** بدقة **`84.93%`** (`Macro-F1 = 0.8228`).

---

## القسم الرابع: الموديل الثاني — `Playing_Style_Matching.ipynb` (التعلم المتري العميق)

### 1. المشكلة الرياضية التي كانت تدمّر Cosine Similarity التقليدي
في النسخة القديمة (`StandardScaler + Cosine`) كانت هناك **8 أزواج ميزات متداخلة خطياً (`|r| > 0.85`)**:
* `on_ball_involvement_per90` ↔ `passes_total_per90` (**`r = 0.989`**)
* `dribbles_attempts_per90` ↔ `dribbles_success_per90` (**`r = 0.940`**)
* `shots_total_per90` ↔ `shots_on_per90` (**`r = 0.926`**)

رياضياً، إذا وضعت عمودين متطابقين تقريباً داخل متجه Cosine، فأنت **تضاعف وزن هذه المهارة مرتين** على حساب المهارات الأخرى (Collinearity Double-Counting)!

### 2. معمارية `TacticalMetricAutoencoder` + الدمج الهجين (`43-D Hybrid Space`)

```mermaid
flowchart TB
    RAW_S["40 Clean Style Stats + 10 Domain FE (50 Cols)"] --> QT["QuantileTransformer (Normal, clipped [-3.5, 3.5])<br/>يحمي من التوزيعات الملتوية والقيم المتطرفة"]
    QT --> NOISE["Random Feature Masking (15%)<br/>(Denoising Autoencoder)"]
    NOISE --> ENC["Encoder: Linear(192/224) -> LayerNorm -> SiLU<br/>-> Linear(96/112) -> L2-Normalized z (32-D)"]
    
    ENC --> DEC["Decoder (32 -> 96/112 -> 192/224 -> in_dim)<br/>Loss 1: MSE Reconstruction (يحافظ على أرقام اللعب)"]
    ENC --> COV["Off-Diagonal Covariance Matrix<br/>Loss 2: Barlow-Twins Decorrelation (1.5x)<br/>(يقضي على تكرار الـ r=0.989!)"]
    ENC --> SUP["Gallery Tactical Role Labels<br/>Loss 3: SupCon Loss (0.22x, temp=0.15)<br/>(يقرّب أصحاب نفس الأسلوب التكتيكي)"]
    
    NB1["NB1 Out-of-Sample Role Posteriors (11-D)<br/>Hellinger Map: sqrt(p) -> L2 Normalize"] --> FUSE
    ENC -- "0.80 * Z_metric (32-D)" --> FUSE["L2-Normalized 43-D Hybrid Space<br/>Cosine Similarity + UMAP + K-Means"]
```

### 3. شرح المعادلات الثلاث التي تحكم الشبكة:
1. **Denoising MSE Loss:** إخفاء عشوائي لـ 15% من أرقام اللاعب وإجبار الشبكة على استرجاعها يمنع الحفظ الأعمى ويجعل التوأم مطابقاً في الأرقام الفعلية (`Stat MAE` منخفض).
2. **Covariance Decorrelation Loss (مستوحاة من Barlow Twins):**
   $$\mathcal{L}_{\text{decorr}} = \text{mean}\Big((C - \text{diag}(C))^2\Big), \quad C = \frac{1}{B-1}\tilde{Z}^T \tilde{Z}$$
   تجبر أبعاد الـ 32-D embedding أن تكون **متعامدة وغير مترابطة**، فتحل مشكلة الـ Collinearity جذرياً.
3. **Supervised Contrastive Loss (`SupCon`, $\tau = 0.15$):** تُطبق حصرياً على الـ 80% Gallery لتجذب كل لاعبي نفس الدور التكتيكي في اتجاهات متقاربة على سطح كرة الوحدة (Unit Hypersphere) وتبعد الأدوار المتضادة.

### 4. لماذا تتفوق النسخة المطورة بالأرقام على `1,321` لاعب اختبار غير مرئيين؟

| التمثيل (Representation) | الأبعاد | تطابق المركز (Top-5) | تطابق الدور (Top-5) | Role Overlap | Stat MAE (أقل=أدق) | Silhouette |
|---|---:|---:|---:|---:|---:|---:|
| `StandardScaler` (القديم الصافي) | 40 | `0.6937` | `0.4896` | `0.6453` | `0.4530` | `0.0901` |
| `Position-Weighted StdScaler` (القديم) | 43 | `0.9712` | `0.6830` | `0.8952` | **`0.4472`** | `0.1396` |
| `Whitened PCA (90% Var)` | 14 | `0.6339` | `0.4058` | `0.5531` | `0.5218` | `0.2005` |
| `Deep Unsupervised Autoencoder` | 32 | `0.6621` | `0.4422` | `0.5959` | `0.4511` | `0.2032` |
| `Deep Metric Net (SupCon+DAE)` | 32 | **`1.0000`** | `0.8123` | `0.9684` | `0.4763` | `0.5733` |
| **`Hybrid Deep Metric + NB1 Posteriors`** | **43** | **`1.0000`** | **`0.8215`** | **`0.9723`** | `0.4887` | **`0.6687`** |

* **لماذا نحتفظ بمحركين (`tactical_deep` و `pure_stats_deep`)؟**
  * `tactical_deep` (43D) هو الأفضل للتوظيف داخل نفس المركز (`82.2%` تطابق دور و `97.2%` Role-Overlap).
  * `pure_stats_deep` (32D غير خاضع للإشراف) يكتشف التشابه **عبر المراكز** (مثلاً إيجاد لاعبي وسط بنفس بصمة *ترينت ألكسندر أرنولد*).
* **لماذا `UMAP` بدل 2D `PCA`؟** لأن `PCA` خطية ولم تحفظ سوى `38.6%` من التباين فظهرت سحابة متداخلة، بينما `UMAP(n_neighbors=25, min_dist=0.18, metric="cosine")` تحفظ الجيرة المحلية والعالمية وتفصل التجمعات بوضوح.

---

## القسم الخامس: الموديل الثالث — `U23_Breakout_Detector.ipynb` (متعدد المهام + المعايرة)

### 1. الخلل المنهجي الذي تم إصلاحه
1. **إزالة Target-Cutoff Leakage:** حساب `pos_q80` على الكبار (`Age > 23`, `n=6,808`: `DEF >= 7.050`, `FWD >= 7.096`, `MID >= 7.112`) فقط وتجميده قبل لمس الـ 1,815 لاعب U23.
2. **منع احتساب قوة الدوري مرتين:** لم تعد `league_power_rating` تدخل في `X` أثناء التدريب وتُضرب مرة أخرى في النهاية؛ تدخل **مرة واحدة** في `power_adjusted_score`.
3. **إصلاح تحيز الأساسيين (Starter Bias):** تقييم المباراة (`games_rating`) يعاقب البدلاء الصغار. لذا أضيف موديل فرعي **`Usage-Blind`** (بدون `start_rate_pct` و `minutes_per_appearance`) لاكتشاف الـ Super-Subs أمثال *أرال شيمشير* و*ويلفريد جنونتو* و*نيك فولتماده*.

### 2. معمارية `PLRBreakoutMultiTaskNet` + `TabICLv2` + المعايرة الملساء

```mermaid
flowchart LR
    X_IN["Age-Blind On-Pitch Stats + Position<br/>(NO age, NO rating, NO league power in X)"] --> MODELS
    
    subgraph MODELS["5-Fold CV on Senior Players (Age > 23, n=6,808)"]
        TICL["TabICLv2 Classifier & Regressor (CUDA)<br/>(88.1% Cls Weight | 88.0% xRating Weight)"]
        CAT["CatBoost Cls & Reg (8.1% Cls | 9.6% Reg)"]
        PLR_B["PLRBreakoutMultiTaskNet (3.7% Cls)<br/>PeriodicEmbeddings -> 3x ResBlocks(192)<br/>Head 1: BCEWithLogits (Elite)<br/>Head 2: 1.2 * SmoothL1 (xRating)"]
        LGB_B["LightGBM & XGBoost"]
    end

    MODELS --> PLATT["Platt (Sigmoid) Calibration on Log-Odds<br/>ECE drops to 0.0117 without flat 100% ties!"]
    PLATT --> THRESH["OOF Threshold Tuning (0.425)<br/>Maximizes Senior F1 cleanly"]
    THRESH --> U23["Unseen U23 Evaluation (n=1,815)<br/>ROC-AUC=0.9509 | PR-AUC=0.7773 | xRating MAE=0.0785"]
    U23 --> SCORE["power_adjusted_score = P(elite) * (LeaguePower / 95.0) * 100"]
```

### 3. لماذا اخترنا **Platt (Sigmoid) Calibration** بدلاً من Isotonic Regression؟
* **Isotonic Regression** تبني دالة سُلّمية (Step Function)، ما يؤدي لوقوع عشرات النجوم عند قيمة مسطحة واحدة هي **`100.0%`** وتضيع الفروق الدقيقة في الترتيب!
* **Platt Calibration:** يُدرّب انحداراً لوجستياً على الـ Log-Odds: $\log\left(\frac{p}{1-p}\right)$؛ وبما أنها دالة متزايدة تماماً (**Strictly Monotonic**)، فهي تحافظ على **100% من ترتيب `ROC-AUC` و `PR-AUC`**، وفي نفس الوقت تمنع تشبّع الـ `100.0%` وتخفض خطأ المعايرة (`ECE`) إلى **`0.0117`**.

### 4. لماذا `PLRBreakoutMultiTaskNet` يتعلم `xRating` مع التصنيف؟
* بدلاً من إجبار الشبكة على حد حاد ثنائي (`0` تحت `q80` و `1` فوقه، حتى لو الفارق `0.001` في التقييم!)، إضافة `reg_head` يتنبأ بالتقييم المستمر `games_rating` عبر **`Smooth L1 Loss`** تعمل كـ Regularizer معرفي يحفظ الترتيب المستمر للاعبين، ويوفر للكشاف مقياس **`rating_surplus = xRating - games_rating`** (اكتشاف اللاعبين الذين يستحقون تقييماً أعلى مما حصلوا عليه!).

### 5. ملخص أداء الموديل الثالث على فئة U23 غير المرئية (`n = 1,815`)

| النموذج / الشريحة | ROC-AUC | PR-AUC | F1 (@0.425) | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| **`TabICLv2 (CUDA)`** | **`0.9515`** | **`0.7784`** | `0.6832` | `0.0513` | `0.0176` |
| **`Hybrid Ensemble (Calibrated)`** | **`0.9509`** | **`0.7773`** | **`0.6782`** | **`0.0512`** | **`0.0117`** |
| `LightGBM` | `0.9375` | `0.7353` | `0.6294` | `0.0583` | `0.0307` |
| `XGBoost` | `0.9369` | `0.7329` | `0.6343` | `0.0573` | `0.0202` |
| `CatBoost` | `0.9355` | `0.7316` | `0.6178` | `0.0571` | `0.0211` |
| `PLRBreakoutMultiTaskNet (PyTorch)` | `0.9396` | `0.7248` | `0.5984` | `0.0581` | `0.0191` |
| `Usage-Blind Per-90 Only (Ablation)` | `0.9170` | `0.6906` | `0.6065` | `0.0618` | `0.0124` |

* **تحليل الشرائح (Slices):** يتألق الموديل بشدة في خط الوسط (`ROC = 0.9737`, `PR = 0.8652`) والهجوم (`ROC = 0.9729`, `PR = 0.8386`) وفئة تحت 19 سنة (`ROC = 0.9986`, `PR = 0.9911`)، بينما الدفاع أضعف نسبياً (`ROC = 0.8947`, `PR = 0.6312`) لأن API-Football لا يوفر بيانات التمركز الدفاعي والضغط.

---

## القسم السادس: ملخص القرارات — لماذا اخترنا هذه النماذج على حساب البدائل؟

| السؤال المتوقع في العرض | الإجابة التقنية الدقيقة |
|---|---|
| **لماذا لم تكتفوا بـ `XGBoost` / `CatBoost` فقط؟** | الأشجار تفصل كل متغير عمودياً (Axis-aligned splits)، وعندما أضفنا `WithinPositionQuantiles` والبيانات المعقدة، تفوّق **`TabICLv2` (Pretrained Transformer)** عليها في الـ **Log-Loss** و **PR-AUC** و **xRating RMSE**، كما أعطتنا شبكة **`PLRMultiTaskRoleNet`** تفوقاً واضحاً في **الدور الثانوي (`+4.24%`)** والتمثيلات المتصلة. |
| **لماذا دمجتم Ensemble بدل أخذ `TabICLv2` وحده؟** | دمج نماذج من عائلات مختلفة (Transformer + Residual PLR + GBDTs) عبر `SLSQP` يقلل الـ Variance، ويحسن معايرة الاحتمالات (`ECE` هبط من `0.0176` إلى **`0.0117`**)، ويوفر أوزاناً متوازنة على الشرائح غير المألوفة. |
| **لماذا `TacticalMetricAutoencoder` بدل `PCA` في تشابه الأسلوب؟** | `PCA` خطية فتفقد `10%` من المعلومات الدقيقة عند ضغط 50 ميزة إلى 14 بُعداً (`Stat MAE = 0.5218`, `Same-Role = 0.4058`). الـ Autoencoder مع **Decorrelation + SupCon** يحل التداخل الخطي وفي نفس الوقت يرفع `Same-Role` إلى **`0.8215`** و `Silhouette` إلى **`0.6687`**. |
| **لماذا فصلتم `xRating` + `Platt Calibration` في U23؟** | لأن `xRating` يعطي تقييماً مستمراً يكشف اللاعبين المظلومين تقييمياً (`rating_surplus`)، و `Platt` يحول الاحتمالات لقيم صادقة قابلة للترتيب بدون تكدس عشرات المواهب عند `100.0%`. |
