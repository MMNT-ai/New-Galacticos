<div align="center">

# ⚽ New Galácticos
### End-to-End Football Intelligence, Tactical ML/DL, Broadcast Computer Vision & AI Scouting Agency

*Replacing manual scouting guesswork with calibrated player evaluation, video-to-stats telemetry, and conversational squad intelligence.*

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_%C2%B7_31_Endpoints-009688?style=for-the-badge&logo=fastapi&logoColor=white)](apps/backend/app/main.py)
[![Next.js 15](https://img.shields.io/badge/Frontend-Next.js_15_App_Router-10172A?style=for-the-badge&logo=next.js&logoColor=white)](apps/frontend/package.json)
[![PyTorch CUDA](https://img.shields.io/badge/ML%2FDL_%26_CV-PyTorch_CUDA_12.6-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](modules/ml_dl/src/dl_models.py)
[![LiteLLM](https://img.shields.io/badge/AI_Agency-LiteLLM_%2B_Local_RAG-6B5CE0?style=for-the-badge)](modules/agent_rag/README.md)
[![Tests](https://img.shields.io/badge/Tests-23%2F23_Passing-5F9C00?style=for-the-badge)](apps/backend/tests/test_new_galacticos_api.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-3776AB?style=for-the-badge)](LICENSE)

[**The Problem & Solution**](#-the-problem--our-solution) · [**Live Platform**](#-live-platform-showcase) · [**ML / DL Engine**](#-ml--dl-scouting-engine-verified-benchmarks) · [**Broadcast CV Studio**](#-broadcast-computer-vision-studio) · [**AI Scouting Agency**](#-conversational-ai-scouting-agency--local-rag) · [**Quick Start**](#-quick-start)

</div>

---

## The Problem & Our Solution

Modern football recruitment suffers from three structural bottlenecks:
1. **Fragmented Coverage & Geography:** Human scouts can only attend a tiny fraction of matches and academies, leaving high-upside talent across emerging leagues unseen.
2. **Noisy, Position-Blind Metrics:** Generic labels (`Midfielder`, `Forward`) and raw goal counts hide how a player actually operates inside a coach's tactical system.
3. **The Missing-Data Wall:** Unknown prospects rarely have 41 clean season statistics available — forcing clubs to either skip them or spend hours manually tagging match footage.

**New Galácticos** solves all three inside one local-first, full-stack football intelligence platform (`FastAPI :8010` + `Next.js 15 :3010`):

| Capability | How New Galácticos Solves It |
| :--- | :--- |
| **Global + Regional Recruitment Pools** | Dual live catalog (`24,757` player records): **API FB (41/41)** (`7,033` clean outfield players across 36 leagues with complete observed features, backtested on 2024 seasons to prove real-world breakout prediction) + **NextGen (17.7k)** (`17,724` unique current-season players with Market Value `€M`, including emerging & Egyptian leagues). |
| **Tactical Role, Style Twins & U23 Upside** | Three production ML/DL ensembles sharing an exact **41-feature MNAR contract**: 11-role classification (`85.1%` Top-1 / `98.6%` Top-2), 43-D hybrid style matching (`97.3%` Role Overlap@5) with league/age/budget filters, and zero-shot senior-trained U23 breakout forecasting (`0.9434` ROC-AUC). |
| **Raw Match Video → Full Scouting Card** | Broadcast GPU Computer Vision studio switching between **Roboflow Football YOLOv8** and **RF-DETR Nano**, **32-Keypoint Pitch Homography** (`105m × 68m`), continuous `ByteTrack` + **5-second SigLIP ReID**, and 60s chunked processing engineered to run smoothly even on 4 GB VRAM laptops (`RTX 3050` / `Quadro T2000`). |
| **Coach-Ready Conversational AI Agency** | Bilingual (`EN / AR`) scouting assistant with **8 allowlisted tools**, zero-CAPTCHA live web verification (**ESPN Soccer + Transfermarkt Market Value + Wikipedia**) feeding directly into live 3-model inference, formation-aware **Squad-Fit verdicts**, local Sublinear TF-IDF RAG, and multi-provider **LiteLLM** routing with automatic failover. |

---

## Live Platform Showcase

| Scouting Dashboard & Dual-Pool Explorer | Full 3-Model Player Report & 6-Axis Dual Radar |
| :---: | :---: |
| ![Home Dashboard](docs/assets/screenshots/01_home_dashboard.png) | ![Player Report](docs/assets/screenshots/03_player_report_messi.png) |
| **Conversational AI Scouting Agent (Live Web + RAG)** | **Broadcast CV Video Studio (YOLO vs RF-DETR A/B)** |
| ![AI Scouting Agent](docs/assets/screenshots/04_ai_scouting_agent.png) | ![CV Video Studio](docs/assets/screenshots/05_cv_video_studio.png) |

---

## ML & DL Scouting Engine (Verified Benchmarks)

All three models share a deterministic **41-feature MNAR-aware preprocessing pipeline** (`ML Project/src/preprocessing.py`): unattempted ratios remain `NaN` and are imputed via `PositionGroupImputer` (within-position medians — never fabricated zeros), paired with within-position quantile ranks (`*_pos_q`) and Gaussianized neural inputs clipped to `[-3.5, 3.5]`.

| Model | Architecture | Evaluation Split | Verified Out-of-Sample Results |
| :--- | :--- | :--- | :--- |
| **Model 1 — Tactical Role Classifier** (`11` Outfield Roles) | Soft-Voting Ensemble: `PLRMultiTaskRoleNet` (`23.8%`) + `CatBoost` (`42.3%`) + `XGBoost` (`33.1%`) + `LightGBM` (`0.8%`) under legal position masking | `7,033` clean outfield players · Unseen Holdout `n = 1,055` | **Top-1 Acc:** `85.12%` · **Top-2 Acc:** `98.58%` · **Macro-F1:** `0.8274` · **Log-Loss:** `0.3474` |
| **Model 2 — Playing Style Matching** (`43-D` Hybrid Space) | `32-D` Denoising Metric Autoencoder (SupCon + decorrelation) + `11-D` Hellinger Role Posteriors + UMAP projection | `7,033` players across 36 domestic leagues (filterable by league, country, age & budget) | **Role Overlap@5:** `97.25%` · **Same-Role@5:** `81.95%` · **Cosine Silhouette:** `0.5154` |
| **Model 3 — Zero-Shot U23 Breakout & xRating** | Multi-task `PLRBreakoutMultiTaskNet` + GBDTs + Platt calibration vs. Senior 80th cutoffs (`DEF 7.038 · FWD 7.097 · MID 7.107`) + Usage-Blind video path | Trained strictly on **Seniors (`Age > 23`, `n = 5,510`)** · Tested zero-shot on **unseen U23 (`n = 1,457`)** | **ROC-AUC:** `0.9434` (`0.9208` Usage-Blind) · **PR-AUC:** `0.7622` · **xRating RMSE:** `0.1081` (`R² = 0.7316`) · **ECE:** `0.014` |

| Verified Model Benchmarks & Confidence Saturation | Real 2-D UMAP Space of 7,033 Players (43-D Hybrid) |
| :---: | :---: |
| ![ML Benchmarks](docs/assets/diagrams-rendered/fig02_ml_benchmarks_and_confidence.png) | ![Model 2 UMAP](docs/assets/diagrams-rendered/fig03_model2_umap_space.png) |

---

## Broadcast Computer Vision Studio

Built to evaluate players with zero public event data (`pitch-replay/` & `backend/app/services/cv_service.py`), translating raw broadcast video directly into the exact **41-column ML schema (`INPUT_COLS_41`)**:

- **Switchable Detector A/B Engine (`detector_ab.py`):** Toggle between **Roboflow Football YOLOv8** (specialized for players, goalkeepers, referees, and small fast-moving balls) and **RF-DETR Nano** (`resolution = 640`).
- **Identity-Aware Tracking (`target_reid.py` + `ByteTrack`):** Continuous `supervision.ByteTrack` reinforced with a **5-second SigLIP appearance lock** and **cross-chunk jersey LAB team locking** to retain target identities across occlusions and chunk boundaries.
- **Metric Pitch Homography (`pitch_calib.py`):** 32-keypoint DLT/RANSAC calibration projecting image coordinates onto a `105m × 68m` pitch for real metric speed (`km/h`), distance covered, passes, and opponent-only dribbles.
- **Production GPU Memory Engineering (`hardware_profile.py`):** Auto-chunks clips `> 45s` into 60-second segments with per-chunk `gc.collect() + torch.cuda.empty_cache()`, pipes clean target+ball H.264 `overlay.mp4`, and adapts across `Auto / High / Medium / Low` workstation presets.

<div align="center">
  <img src="docs/assets/diagrams-rendered/fig08_reid_bytetrack_siglip_flow.png" alt="CV Tracking, ByteTrack & SigLIP ReID Flow" width="90%" />
</div>

---

## Conversational AI Scouting Agency & Local RAG

Engineered for sporting directors and coaches who want grounded, instant answers in natural **English or Arabic** — powered by a unified **LiteLLM Router** (`llm_router.py`) supporting **NVIDIA NIM** (with automatic same-key failover on `503/429` queue spikes), **Groq**, **OpenRouter**, **Google Gemini**, **OpenAI**, **Cerebras**, **Mistral**, **SambaNova**, **HuggingFace**, and **Ollama Local**, backed by zero-downtime deterministic offline fallback.

| # | Allowlisted Tool | Real-World Scouting Capability |
| :-: | :--- | :--- |
| `01` | `search_players` | Unified API FB + NextGen lookup ranked by exact name relevance with league, age, position & market-value filters |
| `02` | `get_player_profile` | Complete 3-model ML report (`Tactical Role`, `Style Twins`, `xRating`, `U23 Breakout`, `Decision Score`, Per-90 stats) |
| `03` | `find_similar_players` | Model 2 cross-league replacement discovery (e.g., *"affordable Messi style twins in Egypt under 25"*) |
| `04` | `compare_players` | Structured 2–4 player head-to-head comparison across roles, xRating, transfer value & per-90 outputs |
| `05` | `build_budget_xi` | Automated `4-3-3` / `4-2-3-1` / `3-4-3` Starting XI optimization under any transfer budget & age cap |
| `06` | `rag_scouting_search` | Zero-cost, sub-50ms local **Sublinear TF-IDF Hybrid RAG** over platform documentation & player profiles |
| `07` | `web_scout_player` | Live zero-CAPTCHA **ESPN Soccer stats** + **Transfermarkt Market Value (€)** + **Wikipedia Bio** + **2024→Now progression** + live **41-feature 3-model ML inference** |
| `08` | `evaluate_squad_fit` | Formation-specific (`4-3-3`, `4-2-3-1`, `3-5-2`, `3-4-3`, `4-4-2`) tactical fit verdict, ideal slot, budget check, risks & style-twin alternatives |

<div align="center">
  <img src="docs/assets/diagrams-rendered/fig10_scouting_agent_fti_rag.png" alt="Conversational Scouting Agent & Local RAG Architecture" width="90%" />
</div>

---

## Technical Reference, Architecture & Product Deck

| Resource | Link | Description |
| :--- | :--- | :--- |
| **Architecture & Debug Guide** | [`ARCHITECTURE_AND_DEBUG_GUIDE.md`](ARCHITECTURE_AND_DEBUG_GUIDE.md) | System map, fault-localization playbook ("where to look when it breaks"), verified bug/debt register & `python scripts/project_doctor.py` |
| **83-Page Engineering Monograph (PDF)** | [`docs/New_Galacticos_Complete_Technical_Reference.pdf`](docs/New_Galacticos_Complete_Technical_Reference.pdf) | Complete O'Reilly-style technical book covering ML/DL math, CV geometry, Agent/RAG architecture, live screenshots & engineering postmortems |
| **Full Engineering Docs & OpenAPI 3.1** | [`docs/index.md`](docs/index.md) · [`openapi.yaml`](docs/04-api/openapi.yaml) | 12 structured arc42/engineering sections, STRIDE threat model, 41-feature MNAR specification & 31 REST API schemas |
| **ML / DL Training Notebooks** | [`modules/ml_dl/notebooks/`](modules/ml_dl/notebooks/) | Ordered `01_Data_Preprocessing` → `04_U23_Breakout_Detector` notebooks + PyTorch `src/dl_models.py` & `src/preprocessing.py` ([Module Guide](modules/ml_dl/README.md)) |
| **Product Storytelling Pitch Deck** | [`presentation/New_Galacticos_DEPI_Story.pptx`](presentation/New_Galacticos_DEPI_Story.pptx) | 14-slide editable Light Mode product deck with native transitions, 84 interactive chapter links & 1-click stealth platform launcher ([Presenter Script](presentation/PRESENTATION_DEFENSE_SCRIPT_EG_AR.md)) |

<div align="center">
  <img src="presentation/renders/contact_sheet_final.png" alt="Product Pitch Deck Overview" width="92%" />
  <br />
  <sub><em>14-slide Product Pitch & Architecture Deck — <code>presentation/New_Galacticos_DEPI_Story.pptx</code></em></sub>
</div>

---

## Repository Structure

```text
Football Project/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python syntax, README link audit, Next.js TypeScript check)
├── pyproject.toml                  # Root pytest discovery (pythonpath = [".", "apps"])
├── .env.example                    # Secret-safe environment template (LiteLLM / NVIDIA NIM + ports 8010/3010)
├── LICENSE                         # MIT License
├── requirements.txt                # Unified Python dependencies (ML, DL, CV, LiteLLM, FastAPI)
├── apps/
│   ├── backend/                    # Modular FastAPI API: core/, 5 routers/, schemas/, repository/ & 18 tests
│   └── frontend/                   # Next.js 15 App Router UI (/, /players, /agent, /studio, /analyze)
├── modules/
│   ├── ml_dl/                      # notebooks/ (01..04), src/ (pickled contract), artifacts/, Data/ & services/ml/
│   ├── cv/                         # step_01_detection .. step_05_chunked_orchestration + walkthrough notebook
│   └── agent_rag/                  # step_01_llm_routing .. step_04_live_web_scouting + walkthrough notebook
├── pipeline/                       # Multi-key API-Football data collector across 36 domestic leagues
├── data/                           # Dual scouting datasets & calibrated sample match clip
├── docs/                           # 83-page Technical Monograph PDF, 12 engineering sections, screenshots & figures
├── presentation/                   # Single canonical PPTX deck, reproducible builders, contact sheet & QA docs
├── scripts/                        # project_doctor.py & benchmark_cv.py
└── launcher/                       # 1-Click desktop launcher + stealth zero-CMD demo launcher
```

---

## Quick Start

### Option A — 1-Click Launchers (Windows)
```powershell
# Desktop splash launcher:
python launcher/launch_app.py

# Stealth zero-CMD launcher (auto-opens http://localhost:3010):
wscript launcher\launch_live_demo.vbs

# Stop both servers cleanly:
python launcher/stop_app.py
```

### Option B — Manual Local Setup
```powershell
# 1. Install PyTorch with CUDA 12.6 (for GPU CV), then Python dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. Start FastAPI Backend (http://127.0.0.1:8010)
$env:PYTHONPATH = ".;apps"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010

# 3. Start Next.js 15 Frontend (http://localhost:3010) in a second terminal
Set-Location apps/frontend
npm ci
npm run build
npx next start -p 3010
```

### Verification Suites (`23 / 23` Passing)
```powershell
# Full project doctor audit
& ".venv\Scripts\python.exe" scripts/project_doctor.py

# Backend API, ML, CV & Agent integration suite (18 tests)
& ".venv\Scripts\python.exe" -m pytest apps/backend/tests/test_new_galacticos_api.py -v

# Pitch-Replay 41-feature & tracking-event unit suite (5 tests)
& ".venv\Scripts\python.exe" -m pytest modules/cv/step_04_event_extraction_and_41_features/pitch_replay/tests/test_scouting_features.py -v

# Frontend strict TypeScript check
Set-Location apps/frontend ; npx tsc --noEmit
```

---

## Engineering Team

| Engineer | Core Ownership |
| :--- | :--- |
| **Khaled Rabbah** | Full-Stack Architecture (`FastAPI` + `Next.js 15`), Broadcast Computer Vision Pipeline (`YOLO/RF-DETR A/B`, `ByteTrack`, `SigLIP ReID`, `Homography`, Chunked GPU Orchestration), Conversational AI Agency + Local TF-IDF RAG + LiteLLM Hub, Technical Monograph & Product Pitch Deck |
| **Mohamed Mostafa** | Football Domain Strategy & Tactical Taxonomy (`11` Outfield Roles), Multi-League Data Engineering (`36` Leagues, Semantic MNAR `PositionGroupImputer`), Core ML/DL Ensembles (`Models 1–3`, `PLRMultiTaskRoleNet`, `DenoisingMetricAutoencoder`, Zero-Shot U23 Breakout & Decision Engine) |

<div align="center">
  <sub>Engineered by Khaled Rabbah & Mohamed Mostafa — originally developed under the Digital Egypt Pioneers Initiative (DEPI — MCIT).</sub>
</div>
---
## Mohamed Mostafa Nasr
Electronics & Communications Engineering student working across Analog IC Design, Verilog/RTL, DSP, Embedded/IoT, and AI.
- GitHub: [github.com/MMNT-ai](https://github.com/MMNT-ai)
- LinkedIn: [linkedin.com/in/mohamed-mostafa-0b732234a](https://www.linkedin.com/in/mohamed-mostafa-0b732234a)
