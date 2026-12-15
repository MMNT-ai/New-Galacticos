# هيكلة المشروع الكاملة وخريطة الملفات (Project Architecture & File Catalog)

يقدّم هذا الدليل الخريطة المعمارية الكاملة لمشروع **Football Scouting & Analytics Suite** بعد تنظيمه إلى مجلدات معيارية نظيفة تفصل بين **جمع البيانات (ETL Pipeline)**، و**البيانات الخام والمعالجة (Data)**، و**حزمة الذكاء الاصطناعي والتعلم العميق (`ML Project/`)**، و**التوثيق (Docs)**.

---

## 1. المخطط البصري لتدفق البيانات والنظام (End-to-End Architecture)

```mermaid
flowchart TB
    subgraph SRC_API["1. Data Ingestion (pipeline/)"]
        ENV[".env (API-Football Keys)"]
        MKC["multi_key_collector.py<br/>(Multi-Key Round-Robin + Club Deep Scraper)"]
        RAL["run_all_leagues.py<br/>(Batch League Runner)"]
        PIPE["api_football_player_pipeline.py<br/>(Raw JSON -> Per-League Feature Engineering)"]
        BUILD["build_unified_database.py<br/>(Global Deduplication + Master CSVs)"]
        CLI["scout_player.py<br/>(CLI Tactical Similarity Tool)"]
        ENV --> MKC --> PIPE
        RAL --> PIPE
        PIPE --> BUILD
    end

    subgraph DATA_LAYER["2. Data Storage (data/ & ML Project/Data/)"]
        RAW_JSON["data/api_football/league_*_season_*/<br/>Raw Team Pages & League CSVs"]
        MASTER["data/master_scouting/master_players_ml_ready.csv<br/>(Full Master Table)"]
        CLEAN["ML Project/Data/master_players_outfield_clean.csv<br/>(8,697 / Audited Outfielders)"]
        PIPE --> RAW_JSON
        BUILD --> MASTER
    end

    subgraph CORE_PKG["3. Modular ML/DL Package (ML Project/src/)"]
        SDATA["data.py<br/>(Clean Audit, League Power Rankings, Disambiguated Lookup)"]
        SPREP["preprocessing.py<br/>(MNAR PositionGroupImputer, Domain FE, WithinPositionQuantileTransformer)"]
        SDL["dl_models.py<br/>(PeriodicEmbeddings, PLRMultiTaskRoleNet, TacticalMetricAutoencoder, PLRBreakoutMultiTaskNet, TabICLv2)"]
        SEVAL["evaluation.py<br/>(Bootstrap 95% CIs, ECE, Threshold Tuning, Slice Reports, Artifact Saving)"]
        SINF["inference.py<br/>(Schema Validation, Bundle Reload, Prediction Formatting)"]
    end

    subgraph NOTEBOOKS["4. Modeling Notebooks & Artifacts (ML Project/)"]
        NB1["Tactical_Role_Classifier.ipynb<br/>(11 Primary + Secondary Roles | Hybrid Ensemble)"]
        NB2["Playing_Style_Matching.ipynb<br/>(32D/43D Deep Metric Embeddings + UMAP)"]
        NB3["U23_Breakout_Detector.ipynb<br/>(U23 Elite Prob + xRating + Platt Calibration)"]
        ART["ML Project/artifacts/<br/>(Saved joblib + PyTorch state_dicts + metadata.json)"]
    end

    MASTER --> SDATA
    SDATA --> CLEAN
    SDATA --> NB1 & NB2 & NB3
    SPREP --> NB1 & NB2 & NB3
    SDL --> NB1 & NB2 & NB3
    SEVAL --> NB1 & NB2 & NB3
    SINF --> NB1
    NB1 -- "oof_role_probabilities.csv" --> NB2
    NB1 & NB2 & NB3 --> ART
```

---

## 2. شجرة المجلدات المنظمة (Directory Tree)

```text
Football Project/
├── .env                                   # مفاتيح API-Football السرية
├── README.md                              # الصفحة الرئيسية للمشروع وروابط التشغيل السريع
│
├── data/                                  # البيانات الخام والماستر المجمّعة
│   ├── api_football/                      # 38 مجلد دوري وموسم (JSON + مخرجات كل دوري)
│   └── master_scouting/                   # قواعد البيانات الموحدة النهائية (CSV)
│
├── pipeline/                              # سكريبتات سحب البيانات وبناء قاعدة البيانات
│   ├── api_football_player_pipeline.py    # محرك السحب وهندسة الميزات لكل دوري
│   ├── multi_key_collector.py             # جامع البيانات العميق متعدد المفاتيح (club-by-club)
│   ├── run_all_leagues.py                 # تشغيل مجمّع لـ 30+ دوري
│   ├── build_unified_database.py          # توحيد الدوريات وبناء ملفات master_scouting/
│   └── scout_player.py                    # أداة CLI سريعة للبحث عن لاعبين متشابهين
│
├── ML Project/                            # بيئة النمذجة الإنتاجية (ML + Deep Learning)
│   ├── src/                               # حزمة بايثون مشتركة وقابلة لإعادة الاستخدام والاختبار
│   │   ├── __init__.py                    # واجهة تصدير الحزمة
│   │   ├── data.py                        # تحميل وتنظيف البيانات وتصنيف قوة الدوريات والبحث الآمن
│   │   ├── preprocessing.py               # تعويض MNAR + ميزات المجال + Quantiles داخل المركز
│   │   ├── dl_models.py                   # شبكات PyTorch المخصصة + TabICLv2 Transformer
│   │   ├── evaluation.py                  # Bootstrap CIs + ECE + Threshold + حفظ Artifacts
│   │   └── inference.py                   # تحميل الحزم المحفوظة والتحقق من السكيما
│   ├── Data/                              # مجلد الداتا المحلية النظيفة للنوتبوكس
│   │   └── master_players_outfield_clean.csv
│   ├── artifacts/                         # مجلد حفظ الموديلات والـ Embeddings الجاهزة للإنتاج
│   ├── legacy_notebooks/                  # أرشيف النوتبوك القديمة للمرجعية
│   │   └── ML.ipynb
│   ├── Tactical_Role_Classifier.ipynb     # الموديل 1: تصنيف الدور الأساسي والثانوي
│   ├── Playing_Style_Matching.ipynb       # الموديل 2: مطابقة أسلوب اللعب والتوائم التكتيكية
│   └── U23_Breakout_Detector.ipynb        # الموديل 3: كشف المواهب تحت 23 سنة + xRating
│
└── docs/                                  # التقارير والأدلة التقنية والبصرية
    ├── PROJECT_ARCHITECTURE_AND_FILES.md  # (هذا الملف) خريطة المجلدات وشرح كل ملف
    ├── TECHNICAL_DEEP_DIVE_VISUAL_GUIDE.md # الشرح التقني العميق والمفصل لكل موديل وكود بالرسومات
    ├── LEGACY_VS_UPGRADED_DIFF.md         # مقارنة شاملة بين النسخة القديمة والنسخة المطوّرة
    ├── DATASET_DICTIONARY_AND_ML_GUIDE.md # قاموس أعمدة الداتا الأصلية
    └── COLUMNS_AUDIT_REPORT.md            # التقرير الجنائي لفحص 249 عموداً
```

---

## 3. شرح وظيفة كل ملف بالتفصيل (File-by-File Breakdown)

### أ) مجلد `pipeline/` — سحب وبناء البيانات

| الملف | الوظيفة الأساسية | كيف يعمل من الداخل؟ |
|---|---|---|
| `api_football_player_pipeline.py` | محرك استخراج البيانات وهندسة الميزات لدوري واحد | يسحب استجابات API-Football، يدمج صفوف اللاعب لو انتقل بين ناديين في نفس الموسم (`aggregate_to_player_season`)، يحسب معدلات 90 دقيقة (`_per90`) والبايزية (`_adj_per90`)، ونسب اتخاذ القرار، وأدوار الـ 12 Archetype. |
| `multi_key_collector.py` | جامع بيانات عميق متعدد المفاتيح | يقرأ مفاتيح `API_FOOTBALL_KEY_*` من `.env`، يدور بينها بحد زمني آمن (`6.8s` لكل مفتاح)، ويسحب القوائم نادياً بنادٍ (`team_deep`) لتجاوز سقف الـ 3 صفحات للدوري مع Caching للـ JSON. |
| `run_all_leagues.py` | مشغّل جماعي (Batch Runner) | يمر على قائمة الدوريات المحددة ويشغّل `api_football_player_pipeline.py` بالتسلسل مع تتبع الرصيد والأخطاء. |
| `build_unified_database.py` | موحّد قاعدة البيانات العالمية | يجمع ملفات `players_season_features.csv` من كل مجلدات `data/api_football/`، يزيل تكرار اللاعب عبر البطولات بأعلى دقائق لعب، يحسب مئينات عالمية، ويصدر `master_players_ml_ready.csv` و `master_players_active_only.csv`. |
| `scout_player.py` | أداة سطر أوامر (CLI) سريعة | يقرأ `master_players_season_unique.csv` ويبحث بالـ Cosine Similarity المبدئية عن لاعبين مشابهين مع فلاتر `--top-k` و `--max-age`. |

---

### ب) مجلد `ML Project/src/` — المحرك الهندسي المشترك

| الملف | المكونات الرئيسية داخله | لماذا تم فصله كموديول؟ |
|---|---|---|
| `__init__.py` | يعيد تصدير الثوابت والكلاسات الأساسية | يتيح استدعاءً نظيفاً من أي مكان تحت اسم الحزمة `src`. |
| `data.py` | `ROLE_TO_POS`, `LEAGUE_POWER_RANKINGS`, `resolve_paths()`, `build_clean_outfield_dataset()`, `lookup_player()` | يوحّد تنظيف البيانات (إصلاح الأعمار الشاذة `2025`، تصحيح النسب `>100%`، وسم الـ 104 انتقال مكرر) ويمنع خلط الأسماء المتشابهة مثل *Jude* و *Jobe Bellingham*. |
| `preprocessing.py` | `PositionGroupImputer`, `ScoutingFeatureEngineer`, `WithinPositionQuantileTransformer`, `FrameEncoder` | يضمن أن كل تعويض قيم مفقودة، وهندسة ميزات، وتحويل quantiles يتم **حصرياً داخل كل Fold تدريبي** بدون أي تسريب (Data Leakage) من بيانات الاختبار. |
| `dl_models.py` | `PeriodicEmbeddings`, `ResidualBlock`, `PLRMultiTaskRoleNet`, `TacticalMetricAutoencoder`, `PLRBreakoutMultiTaskNet`, `build_pretrained_tabular_classifier/regressor` | يجمع كل شبكات **PyTorch CUDA** المخصصة وواجهات نموذج الأساس الجدولي **`TabICLv2`** في كود نظيف قابل لإعادة التدريب والاستدعاء. |
| `evaluation.py` | `bootstrap_metric_ci()`, `expected_calibration_error()`, `find_optimal_threshold()`, `binary_slice_report()`, `save_artifact_bundle()` | يوفر مقاييس احترافية: فترات ثقة 95% بـ Bootstrap، قياس معايرة الاحتمالات (`ECE`)، اختيار عتبة F1 على OOF، تقارير الشرائح، وحفظ الحزم. |
| `inference.py` | `load_artifact_bundle()`, `validate_input_schema()`, `format_tactical_role_predictions()` | يتيح إعادة تحميل الموديلات المحفوظة في الإنتاج والتحقق من وجود كل الأعمدة المطلوبة وتنسيق المخرجات. |

---

### ج) مجلد `ML Project/` — النوت بوكس والمخرجات

| الملف / المجلد | دوره في المنظومة |
|---|---|
| `Tactical_Role_Classifier.ipynb` | تصنيف الدور التكتيكي الأساسي والثانوي (11 فئة) باستخدام **Hybrid Ensemble** (`TabICLv2` + `PLRMultiTaskRoleNet` + `XGBoost` + `LightGBM`) مع تصدير `oof_role_probabilities.csv` للموديل الثاني. |
| `Playing_Style_Matching.ipynb` | محرك مطابقة أسلوب اللعب بالـ **Deep Metric Learning** (`TacticalMetricAutoencoder` = Denoising + Barlow-Twins Decorrelation + SupCon) مدمجاً مع مخرجات النوت بوك الأول و `UMAP`. |
| `U23_Breakout_Detector.ipynb` | اكتشاف مواهب تحت 23 سنة بتدريب **Age-Blind** على الكبار (`Age > 23`) + توقع التقييم المستمر **`xRating`** + معايرة **Platt/Sigmoid** + رادار البدلاء السوبر (`Usage-Blind`). |
| `Data/` و `artifacts/` | تخزين النسخة النظيفة للبيانات وحزم الموديلات والـ Embeddings المحفوظة لاختبار إعادة التحميل والتشغيل الفوري. |
| `legacy_notebooks/ML.ipynb` | نسخة محفوظة من النوت بوك الأولي القديم للمقارنة التاريخية فقط. |
