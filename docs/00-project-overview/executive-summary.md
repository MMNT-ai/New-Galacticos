# Executive Summary

**Evidence Status:** `Verified` against live repository files, persisted model metadata, and executed tests (`2026-12-17`).

## 1. System Purpose and Problem Statement

Football recruitment departments and sports analytics teams routinely face three disconnected bottlenecks:

1. **Fragmented statistical coverage.** Detailed per-90 micro-event datasets (tackles, pressures, shot quality, team volume shares) rarely include current-season transfer market valuations, whereas market-focused catalogs omit the granular ratios needed for tactical role classification.
2. **Age-biased youth evaluation.** Rating-based filters penalize under-23 players in lower-visibility leagues or overfit to club prestige when player age is supplied directly as a model input.
3. **Unstructured broadcast match video.** Extracting player-level physical and tactical metrics from single-camera television footage requires separating camera motion from player motion, maintaining target identity across occlusions and broadcast cuts, and normalizing sparse clip counts without hallucinating missing statistics.

**New Galacticos** addresses these problems in a single local-first platform that integrates dual-pool tabular scouting (`24,757` outfield and squad records across two curated CSV stores), three persisted ML/DL inference bundles executed on CPU, an asynchronous GPU computer vision pipeline (`pitch-replay/` and `backend/app/services/cv_service.py`), and a tool-augmented bilingual scouting agent backed by a local TF-IDF retrieval index.

---

## 2. Core Functional Capabilities

- **Dual-Pool Player Catalog and Filtered Similarity (`csv_repository.py`, `ml_service.py`):** Supports switching between the API-Football reference pool (`7,033` outfield players, 36 leagues, 41/41 observed ML features) and the NextGen 2025/26 catalog (`17,730` rows / `17,724` unique players across 54 competitions, including market values in EUR). Users can query Model 2 cosine similarity filtered by league, country, age bounds, maximum transfer value, and tactical role.
- **Three Persisted ML/DL Models and Decision Engine (`ML Project/`):**
  - *Model 1 (`tactical_role_classifier`):* 11-class outfield tactical role classifier combining a PyTorch PLR multi-task network with CatBoost, XGBoost, and LightGBM.
  - *Model 2 (`playing_style_matching`):* 32-D denoising metric autoencoder fused with an 11-D Hellinger role posterior map to form a 43-D hybrid tactical embedding.
  - *Model 3 (`u23_breakout_detector`):* Age-blind zero-shot ensemble trained on senior players (`Age > 23`) and evaluated on unseen U23 prospects, with a separate Usage-Blind path for video clips.
- **Chunked Broadcast Computer Vision Studio (`cv_service.py`, `pitch_calib.py`, `target_reid.py`):** Processes match clips sequentially in 60-second chunks under a serialized GPU lock, supporting A/B selection between football-trained YOLOv8 and RF-DETR Nano, 32-keypoint automatic pitch homography with bidirectional anchor blending, ByteTrack tracking, 5-second SigLIP visual ReID auditing, and direct FFmpeg H.264 overlay rendering.
- **Conversational AI Scouting Agency and Local RAG (`conversational_agent.py`, `scouting_rag.py`):** Exposes seven statically allowlisted server-side tools through LiteLLM (supporting Gemini, Groq, NVIDIA NIM, OpenRouter, Cerebras, Mistral, SambaNova, HuggingFace, Ollama, and OpenAI) with a deterministic offline fallback that executes the same local tools when no API key is configured.
- **Custom Data Evaluation and Tactical Utilities (`custom_eval.py`, `scouting_extras.py`):** Allows manual feature entry, batch CSV evaluation (up to 10 MB), live ESPN/Wikipedia lookup, formation-based Budget XI construction, shortlist management, PNG share cards, and bilingual `EN / AR` (`LTR / RTL`) rendering with 180-day first-party preference cookies.

---

## 3. Verified Technology Inventory

| Layer | Technology / Package | Verified Version / Constraint | Primary Evidence Source |
|---|---|---|---|
| Frontend Framework | Next.js (App Router) + React + TypeScript | `next ^15.3.0`, `react ^19.1.0`, `typescript ^5.8.3` | `frontend/package.json` |
| Styling & Icons | Tailwind CSS + Lucide React | `@tailwindcss/postcss ^4.1.0`, `lucide-react ^0.511.0` | `frontend/package.json` |
| Backend Runtime | Python + FastAPI + Uvicorn + Pydantic | Python `3.12.10` (active venv), `fastapi >=0.115.0`, `pydantic >=2.9.0` | `pytest` output, `requirements.txt` |
| Tabular ML / DL | PyTorch, CatBoost, LightGBM, XGBoost, scikit-learn | `catboost >=1.2.7`, `lightgbm >=4.5.0`, `xgboost >=2.1.0`, `scikit-learn 1.9.1` | `requirements.txt`, `pytest` log |
| Computer Vision | OpenCV, Supervision, Ultralytics YOLO, RF-DETR, Transformers (SigLIP), FFmpeg | `opencv-python >=4.10`, `supervision >=0.19,<0.31`, `ultralytics >=8.3`, `rfdetr >=1.4,<2.0` | `requirements.txt` |
| LLM Integration | LiteLLM + Google GenAI SDK | `litellm >=1.60.0`, `google-genai >=1.0.0` | `requirements.txt`, `llm_router.py` |
| Local Verification Hardware | NVIDIA GeForce RTX 3050 6 GB Laptop GPU, 16 GB RAM, 16 CPU threads | Verified live via `/api/settings/hardware` | `05_cv_video_studio.png` |

---

## 4. Claim-to-Evidence Ledger

All metrics below represent locally measured repository artifacts. Upstream paper metrics are never conflated with local measurements.

| Claim / Metric | Verified Value | Status | Source File / Verification Command |
|---|---|---|---|
| API-Football clean outfield dataset size | `7,033` players, `36` leagues, `41/41` observed ML features | `Verified` | `ML Project/Data/master_players_outfield_clean.csv` |
| NextGen current-season catalog size | `17,730` rows / `17,724` unique players, `54` competitions | `Verified` | `data/nextgen-players-all-4830cb4d.csv` |
| Live REST API surface | `31` endpoints, `61` OpenAPI schemas | `Verified` | `http://127.0.0.1:8010/openapi.json` (`docs/04-api/openapi.yaml`) |
| Model 1 holdout performance (`n=1,055`) | Top-1 `85.12%`, Top-2 `98.58%`, Macro-F1 `0.8274`, Log-Loss `0.3474` | `Verified` | `ML Project/artifacts/tactical_role_classifier/metadata.json` |
| Model 2 OOS retrieval quality | Same-Pos@5 `100.0%`, Role Overlap@5 `97.25%`, Same-Role@5 `81.95%`, Silhouette `0.5154` | `Verified` | `ML Project/artifacts/playing_style_matching/metadata.json` |
| Model 3 zero-shot U23 evaluation (`n=1,457`) | ROC-AUC `0.9434`, Usage-Blind AUC `0.9208`, PR-AUC `0.7622`, Brier `0.0526`, ECE `0.014`, xRating RMSE `0.1081`, $R^2=0.7316$ | `Verified` | `ML Project/artifacts/u23_breakout_detector/metadata.json` |
| Automated test suite execution | `25 passed, 17 warnings in 102.60s` | `Verified` | `pytest backend/tests/test_new_galacticos_api.py pitch-replay/tests/...` |
| Multi-minute CV endurance (reference run) | `303.64s` clip (`brazil_vs_france_part_01.mp4`) completed in `466.55s` (`overlay.mp4` 84.29 MB) on Quadro T2000 4 GB | `Verified` | Previous handoff benchmark log (`backend/data/jobs/`) |
| Production cloud SLA / multi-tenant auth | Not implemented (single-host local workstation deployment) | `Not applicable` | `backend/app/main.py` (no user auth middleware) |
