<div align="center">

# ⚽ New Galácticos
### AI Football Scouting, Multi-Model ML/DL, Broadcast Sports CV & Conversational Agency

*From Scouting by Chance to Scouting with Clarity — DEPI Graduation Engineering Project (MCIT)*

[![DEPI Graduation Project](https://img.shields.io/badge/DEPI_MCIT-Graduation_Project-5F9C00?style=for-the-badge)](depi%20project/README.md)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-31_Endpoints-009688?style=for-the-badge&logo=fastapi&logoColor=white)](backend/app/main.py)
[![Next.js 15](https://img.shields.io/badge/Next.js-15_App_Router-10172A?style=for-the-badge&logo=next.js&logoColor=white)](frontend/package.json)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA_12.6-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](ML%20Project/src/dl_models.py)
[![Tests](https://img.shields.io/badge/Tests-23%2F23_Passing-5F9C00?style=for-the-badge)](backend/tests/test_new_galacticos_api.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-6B5CE0?style=for-the-badge)](LICENSE)

[**Live Platform Gallery**](#-live-platform-showcase) · [**ML / DL Benchmarks**](#-ml--dl-models-verified-holdout-benchmarks) · [**Broadcast CV Studio**](#-broadcast-computer-vision-studio) · [**AI Agent & RAG**](#-conversational-ai-scouting-agent--local-rag) · [**DEPI Defense Pack**](#-depi-defense-package--documentation) · [**Quick Start**](#-quick-start)

</div>

---

## Executive Overview

Traditional football scouting still leaves talent discovery to geography, repetition, and luck — while raw match video takes hours of manual review. **New Galácticos** closes the complete end-to-end scouting loop inside one unified, local-first web workstation (`FastAPI :8010` + `Next.js 15 :3010`):

- **Dual-Pool Player Corpus (`24,757` records):** Switch live between **API FB (41/41)** (`7,033` clean outfield players across 36 leagues with full 41 observed features, intentionally grounded on 2024 historical seasons to prove real-world breakout predictions) and **NextGen (17.7k)** (`17,724` unique current-season players with Market Value `€M`, including Egyptian Premier League coverage).
- **3 Persisted Production ML / DL Ensembles:** **11-Role Tactical Role Classifier** (`85.1%` Top-1 / `98.6%` Top-2), **43-D Hybrid Playing Style Matching** (`97.3%` Role Overlap@5), and **Zero-Shot U23 Breakout Detector & xRating** (`0.9434` ROC-AUC trained strictly on Seniors `Age > 23` with zero age leakage).
- **Broadcast GPU Computer Vision Pipeline:** Switchable **Roboflow Football YOLOv8 vs. RF-DETR Nano** A/B detector, **32-Keypoint Pitch Homography** (`105m × 68m`), continuous `ByteTrack` + **5-second SigLIP Visual ReID**, and **1-minute chunked GPU orchestration** engineered for 4 GB VRAM laptops (`RTX 3050` / `Quadro T2000`) outputting the exact **41-column ML feature vector**.
- **Conversational AI Scouting Agent + Local Sublinear TF-IDF RAG:** ChatGPT-grade bilingual (`EN / AR`) scouting assistant with **8 allowlisted tools**, live zero-CAPTCHA **ESPN Soccer + Transfermarkt Market Value + Wikipedia** web scouting with on-the-fly 3-model ML inference, **Coach Squad-Fit evaluation**, and unified **LiteLLM** routing (NVIDIA NIM with auto-failover, Groq, OpenRouter, Gemini, OpenAI, Ollama).

---

## Live Platform Showcase

| Scouting Dashboard & Dual-Pool Explorer | Full 3-Model Player Report & 6-Axis Dual Radar |
| :---: | :---: |
| ![Home Dashboard](docs/assets/screenshots/01_home_dashboard.png) | ![Player Report](docs/assets/screenshots/03_player_report_messi.png) |
| **Conversational AI Scouting Agent (Live Web + RAG)** | **Broadcast CV Video Studio (YOLO vs RF-DETR A/B)** |
| ![AI Scouting Agent](docs/assets/screenshots/04_ai_scouting_agent.png) | ![CV Video Studio](docs/assets/screenshots/05_cv_video_studio.png) |

---

## ML & DL Models (Verified Holdout Benchmarks)

All three models share a strict **41-feature MNAR-aware preprocessing pipeline** (`ML Project/src/preprocessing.py`): unattempted ratios remain `NaN` and are handled via `PositionGroupImputer` (within-position medians — never fabricated zeros), paired with within-position quantile ranks (`*_pos_q`) and Gaussianized neural inputs clipped to `[-3.5, 3.5]`.

| Model | Architecture | Training / Holdout Split | Verified Out-of-Sample Metrics |
| :--- | :--- | :--- | :--- |
| **Model 1 — Tactical Role Classifier** (`11` Outfield Roles) | Soft-Voting Ensemble: `PLRMultiTaskRoleNet` (`23.8%`) + `CatBoost` (`42.3%`) + `XGBoost` (`33.1%`) + `LightGBM` (`0.8%`) under position masking | `7,033` clean outfield players · Holdout `n = 1,055` | **Top-1 Acc:** `85.12%` · **Top-2 Acc:** `98.58%` · **Macro-F1:** `0.8274` · **Log-Loss:** `0.3474` |
| **Model 2 — Playing Style Matching** (`43-D` Hybrid Space) | `32-D` Denoising Metric Autoencoder (SupCon + decorrelation) + `11-D` Hellinger Role Posteriors + UMAP projection | `7,033` players across 36 domestic leagues (filterable by league, country, age, budget) | **Role Overlap@5:** `97.25%` · **Same-Role@5:** `81.95%` · **Cosine Silhouette:** `0.5154` |
| **Model 3 — Zero-Shot U23 Breakout & xRating** | Multi-task `PLRBreakoutMultiTaskNet` + GBDTs + Platt calibration vs. Senior 80th cutoffs (`DEF 7.038 · FWD 7.097 · MID 7.107`) + Usage-Blind video path | Trained strictly on **Seniors (`Age > 23`, `n = 5,510`)** · Tested zero-shot on **unseen U23 (`n = 1,457`)** | **ROC-AUC:** `0.9434` (`0.9208` Usage-Blind) · **PR-AUC:** `0.7622` · **xRating RMSE:** `0.1081` (`R² = 0.7316`) · **ECE:** `0.014` |

| Verified Model Benchmarks & Confidence Saturation | Real 2-D UMAP Space of 7,033 Players (43-D Hybrid) |
| :---: | :---: |
| ![ML Benchmarks](docs/assets/diagrams-rendered/fig02_ml_benchmarks_and_confidence.png) | ![Model 2 UMAP](docs/assets/diagrams-rendered/fig03_model2_umap_space.png) |

---

## Broadcast Computer Vision Studio

Who has 41 clean stats ready for an unknown prospect? Our CV studio (`pitch-replay/` & `backend/app/services/cv_service.py`) converts raw match footage directly into calibrated telemetry and the exact **41-column ML contract (`INPUT_COLS_41`)**:

- **Detector A/B Engine (`detector_ab.py`):** Compare **Roboflow Football YOLOv8** (domain-trained on players, goalkeepers, referees & ball) against **RF-DETR Nano** (`resolution = 640`).
- **Identity-Aware Tracking (`target_reid.py` + `ByteTrack`):** Continuous `supervision.ByteTrack` paired with **5-second SigLIP appearance lock** and **cross-chunk jersey LAB team locking** so target IDs survive crowded crossings and multi-minute chunk splits.
- **Metric Pitch Homography (`pitch_calib.py`):** 32-keypoint DLT/RANSAC homography projecting pixels onto a `105m × 68m` pitch for true metric speed (`km/h`), sprint distance, passes, and opponent-only dribbles.
- **4 GB VRAM-Safe Chunked Processing (`hardware_profile.py`):** Auto-splits videos `> 45s` into sequential 60-second chunks, clears RAM/VRAM (`gc.collect() + torch.cuda.empty_cache()`) per chunk, pipes clean target+ball H.264 `overlay.mp4`, and adapts cleanly across `Auto / High / Medium / Low` hardware profiles.

<div align="center">
  <img src="docs/assets/diagrams-rendered/fig08_reid_bytetrack_siglip_flow.png" alt="CV Tracking, ByteTrack & SigLIP ReID Flow" width="90%" />
</div>

---

## Conversational AI Scouting Agent & Local RAG

Powered by a unified **LiteLLM Router** (`llm_router.py`) supporting **NVIDIA NIM** (with automatic same-key failover on `503/429` queue congestion), **Groq**, **OpenRouter**, **Google Gemini**, **OpenAI**, **Cerebras**, **Mistral**, **SambaNova**, **HuggingFace**, and **Ollama Local** — with zero-downtime deterministic offline fallback and zero hallucination.

| # | Allowlisted Agent Tool | What It Executes Live |
| :-: | :--- | :--- |
| `01` | `search_players` | Merged API FB + NextGen search ranked by exact name relevance with league, age, position & budget filters |
| `02` | `get_player_profile` | Full 3-model ML report (`Tactical Role`, `Style Twins`, `xRating`, `U23 Breakout`, `Decision Score`, Per-90 stats) |
| `03` | `find_similar_players` | Model 2 filtered style-twin discovery (e.g., *"Messi twins in Egypt under 25"*) |
| `04` | `compare_players` | Side-by-side 2–4 player head-to-head comparison across roles, xRating, market value & per-90 outputs |
| `05` | `build_budget_xi` | Data-driven `4-3-3` / `4-2-3-1` / `3-4-3` Starting XI builder under any transfer budget & age cap |
| `06` | `rag_scouting_search` | Zero-cost, sub-50ms local **Sublinear TF-IDF Hybrid RAG** over project docs & player profiles |
| `07` | `web_scout_player` | Live zero-CAPTCHA **ESPN Soccer stats** + **Transfermarkt Market Value (€)** + **Wikipedia Bio** + **2024 API FB vs Now progression** + live **41-feature 3-model ML inference** |
| `08` | `evaluate_squad_fit` | Coach & Sporting Director tactical fit verdict for any formation (`4-3-3`, `4-2-3-1`, `3-5-2`, `3-4-3`, `4-4-2`), ideal slot, budget check, risks & style-twin alternatives |

<div align="center">
  <img src="docs/assets/diagrams-rendered/fig10_scouting_agent_fti_rag.png" alt="Conversational Scouting Agent & Local RAG Architecture" width="90%" />
</div>

---

## DEPI Defense Package & Documentation

Everything an examiner, researcher, or engineer needs to inspect the codebase, mathematics, and storytelling defense is organized cleanly inside the repository:

| Deliverable | Direct Link | Highlights |
| :--- | :--- | :--- |
| **DEPI Concept-Organized Codebase** | [`depi project/README.md`](depi%20project/README.md) | Clean concept-by-concept defense map: `ml and dl/` (`deep/` + `ml/` + 4 notebooks), `cv/` (5 concepts + Walkthrough Notebook), `agent/` (4 concepts + Walkthrough Notebook), and `presentation/` |
| **Interactive 14-Slide Storytelling Deck** | [`presentation/final/New_Galacticos_DEPI_Story.pptx`](presentation/final/New_Galacticos_DEPI_Story.pptx) | Editorial Light Mode widescreen PPTX with native `PushLeft` / `FadeSmoothly` transitions (`14/14` verified), `84` interactive chapter/notebook jump links & 1-click stealth live website launch |
| **Defense Script (Egyptian Arabic)** | [`presentation/PRESENTATION_DEFENSE_SCRIPT_EG_AR.md`](presentation/PRESENTATION_DEFENSE_SCRIPT_EG_AR.md) | Complete word-for-word presenter script (`Slides 01–14`), 4-minute Live Website Demo choreography, and Committee Q&A map |
| **83-Page Technical Monograph (PDF)** | [`docs/New_Galacticos_Complete_Technical_Reference.pdf`](docs/New_Galacticos_Complete_Technical_Reference.pdf) | O'Reilly-style engineering reference with custom cover art, 220-DPI figures, live UI screenshots, KaTeX math & complete system deep dive |
| **12-Section Engineering Docs & OpenAPI 3.1** | [`docs/index.md`](docs/index.md) · [`openapi.yaml`](docs/04-api/openapi.yaml) | Tailored arc42 architecture, STRIDE threat model, 41-feature MNAR contract, 31 REST endpoints & student labs |

<div align="center">
  <img src="presentation/renders/contact_sheet_final.png" alt="14-Slide DEPI Storytelling Presentation Contact Sheet" width="92%" />
  <br />
  <sub><em>Visual QA Contact Sheet of all 14 editable Light Mode slides in <code>presentation/final/New_Galacticos_DEPI_Story.pptx</code></em></sub>
</div>

---

## Repository Architecture

```text
New Galacticos/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python syntax, README link audit, Next.js TypeScript check)
├── .env.example                    # Secret-safe environment template (LiteLLM / NVIDIA NIM + ports 8010/3010)
├── LICENSE                         # MIT License
├── requirements.txt                # Unified Python dependencies (ML, DL, CV, LiteLLM, FastAPI)
├── depi project/                   # Concept-organized DEPI Defense Package (ML/DL, CV, Agent, Presentation)
│   ├── 01_data_collection_and_preprocessing/
│   ├── ml and dl/                  # 4 production notebooks + deep/ (PyTorch) + ml/ (GBDT + Decision Engine)
│   ├── cv/                         # 5 CV concept folders + CV_Pipeline_Complete_Walkthrough.ipynb
│   ├── agent/                      # 4 Agent/RAG concept folders + Agent_and_RAG_Complete_Walkthrough.ipynb
│   └── presentation/               # Final PPTX, 83-page Technical Reference PDF & EG-AR Defense Script
├── presentation/                   # Portable Python PPTX builder, COM motion script, previews & Visual QA docs
├── docs/                           # 83-page PDF monograph, 12 engineering sections, screenshots & 220-DPI figures
├── backend/                        # FastAPI app (31 endpoints), ML/CV/Agent/RAG services & 18 API tests
├── frontend/                       # Next.js 15 App Router UI (/, /players, /agent, /studio, /analyze)
├── ML Project/                     # 4 training notebooks, src/ (preprocessing, dl_models, inference) & artifacts/
├── pitch-replay/                   # Tracking, 32-KP homography, 41-col feature builder & 5 unit tests
├── pipeline/                       # Multi-key API-Football data collector across 36 domestic leagues
├── data/                           # Dual scouting datasets & calibrated sample match clip
└── launcher/                       # 1-Click desktop launcher + stealth zero-CMD presentation launcher
```

---

## Quick Start

### Option A — 1-Click Launchers (Windows)
```powershell
# Interactive desktop launcher:
python launcher/launch_app.py

# Stealth zero-CMD presentation launcher (auto-opens browser on http://localhost:3010):
wscript launcher\launch_live_demo.vbs

# Cleanly stop both servers:
python launcher/stop_app.py
```

### Option B — Manual Local Setup
```powershell
# 1. Install PyTorch with CUDA 12.6 (for GPU CV), then Python dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. Start FastAPI Backend (http://127.0.0.1:8010)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010

# 3. Start Next.js 15 Frontend (http://localhost:3010) in a second terminal
Set-Location frontend
npm ci
npm run build
npx next start -p 3010
```

### Run Verification Test Suites (`23 / 23` Passing)
```powershell
# Backend API, ML, CV & Agent integration tests (18 tests)
pytest backend/tests/test_new_galacticos_api.py -v

# Pitch-Replay 41-feature & tracking-event unit tests (5 tests)
pytest pitch-replay/tests/test_scouting_features.py -v

# Frontend strict TypeScript check
Set-Location frontend ; npx tsc --noEmit
```

---

## Authors & Credits

| Engineer | Core Ownership |
| :--- | :--- |
| **Khaled Rabbah** | Full-Stack Architecture (`FastAPI` + `Next.js 15`), Broadcast Computer Vision Pipeline (`YOLO/RF-DETR A/B`, `ByteTrack`, `SigLIP ReID`, `Homography`, Chunked GPU Orchestration), Conversational AI Agent + Local TF-IDF RAG + LiteLLM Hub, Technical Monograph & DEPI Presentation |
| **Mohamed Mostafa** | Football Domain Strategy & Tactical Taxonomy (`11` Outfield Roles), Multi-League Data Engineering (`36` Leagues, Semantic MNAR `PositionGroupImputer`), Core ML/DL Ensembles (`Models 1–3`, `PLRMultiTaskRoleNet`, `DenoisingMetricAutoencoder`, Zero-Shot U23 Breakout & Decision Engine) |

<div align="center">
  <sub>Built with precision for the <strong>Digital Egypt Pioneers Initiative (DEPI)</strong> — Ministry of Communications and Information Technology (MCIT), Egypt.</sub>
</div>
