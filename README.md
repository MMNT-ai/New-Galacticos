# Football Scouting & Tactical Analytics Suite

منظومة متكاملة لتحليل واستكشاف لاعبي كرة القدم عبر **36+ دوري عالمي** باستخدام **Machine Learning + Deep Learning (PyTorch CUDA + TabICLv2 Transformer)**، منظمة في مجلدات معيارية جاهزة للتشغيل والعرض.

---

## Folder Structure

```text
Football Project/
├── .env                                   # API-Football credentials
├── README.md                              # Master project index
├── data/                                  # Raw league JSONs & master_scouting CSVs
├── pipeline/                              # ETL & Data Collection scripts
│   ├── api_football_player_pipeline.py
│   ├── multi_key_collector.py
│   ├── run_all_leagues.py
│   ├── build_unified_database.py
│   └── scout_player.py
├── ML Project/                            # Production ML + Deep Learning Suite
│   ├── src/                               # Shared Python package (dl_models, evaluation, inference)
│   ├── Data/                              # Local clean CSV store
│   ├── artifacts/                         # Persisted model bundles & embeddings
│   ├── legacy_notebooks/                  # Archived initial draft (ML.ipynb)
│   ├── Data_Preprocessing.ipynb           # Step 0: Data Hygiene, MNAR Imputation, FE & Quantiles
│   ├── Tactical_Role_Classifier.ipynb     # Model 1: Primary & Secondary Role Profiling
│   ├── Playing_Style_Matching.ipynb       # Model 2: Deep Metric Style Similarity & UMAP
│   └── U23_Breakout_Detector.ipynb        # Model 3: Age-Blind U23 Breakout + xRating
├── shared/                                # Frozen Pydantic v2 Video-to-Scouting contracts
│   ├── contracts.py                       # Events, 2D tracks, 40-stat vector & decision outputs
│   └── events_mock.json                   # Mock 14-event clip fixture
└── docs/                                  # Visual architecture, scripts & technical documentation
    ├── COMPLETE_TECHNICAL_GUIDE_EN.md     # Full English technical guide with Mermaid visuals
    ├── PRESENTATION_SCRIPT_EG_AR.md       # Spoken Egyptian Arabic + English tech script
    ├── PROJECT_ARCHITECTURE_AND_FILES.md  # Folder map & file-by-file breakdown
    ├── TECHNICAL_DEEP_DIVE_VISUAL_GUIDE.md # Arabic/English visual deep dive
    ├── LEGACY_VS_UPGRADED_DIFF.md         # Legacy vs Upgraded changelog & results
    ├── event_definitions.md               # StatsBomb-aligned VLM annotation rules
    ├── DATASET_DICTIONARY_AND_ML_GUIDE.md # Full column dictionary
    └── COLUMNS_AUDIT_REPORT.md            # Forensic audit of all 249 raw columns
```

---

## Quick Start

- **Complete English Technical Visual Guide:** [COMPLETE_TECHNICAL_GUIDE_EN.md](docs/COMPLETE_TECHNICAL_GUIDE_EN.md)
- **Presentation Script (Egyptian Arabic + Tech Terms):** [PRESENTATION_SCRIPT_EG_AR.md](docs/PRESENTATION_SCRIPT_EG_AR.md)
- **Architecture & File Guide:** [PROJECT_ARCHITECTURE_AND_FILES.md](docs/PROJECT_ARCHITECTURE_AND_FILES.md)
- **Visual Technical Deep Dive (Arabic + Mermaid Diagrams):** [TECHNICAL_DEEP_DIVE_VISUAL_GUIDE.md](docs/TECHNICAL_DEEP_DIVE_VISUAL_GUIDE.md)
- **Legacy vs Upgraded Comparison:** [LEGACY_VS_UPGRADED_DIFF.md](docs/LEGACY_VS_UPGRADED_DIFF.md)
- **Video Event Rules & Contract:** [event_definitions.md](docs/event_definitions.md) | [contracts.py](shared/contracts.py)
- **Notebooks (Open inside `ML Project/`):**
  - [Data_Preprocessing.ipynb](ML%20Project/Data_Preprocessing.ipynb)
  - [Tactical_Role_Classifier.ipynb](ML%20Project/Tactical_Role_Classifier.ipynb)
  - [Playing_Style_Matching.ipynb](ML%20Project/Playing_Style_Matching.ipynb)
  - [U23_Breakout_Detector.ipynb](ML%20Project/U23_Breakout_Detector.ipynb)

### CLI Quick Commands (run from `Football Project/`)
```powershell
python pipeline/scout_player.py "Mohamed Salah" --top-k 5 --max-age 24
python pipeline/build_unified_database.py
```
