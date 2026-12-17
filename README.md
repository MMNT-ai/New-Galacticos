# New Galácticos — AI Football Scouting, Sports CV & Conversational Agency

> **Engineered by:** **Khaled Rabbah** & **Mohamed Mostafa**  
> **Initiative:** Digital Egypt Pioneers Initiative (DEPI) — MCIT  
> **Deliverables Ready for Defense & Engineering Review:**
> - **DEPI Concept-Organized Code & Notebooks Package:** [`depi project/README.md`](depi%20project/README.md)
> - **Interactive Storytelling Presentation (14 Slides + Live Demo):** [`presentation/final/New_Galacticos_DEPI_Story.pptx`](presentation/final/New_Galacticos_DEPI_Story.pptx) · [Defense Script (EG-AR)](presentation/PRESENTATION_DEFENSE_SCRIPT_EG_AR.md)
> - **83-Page O'Reilly-Style Technical Monograph (PDF):** [`docs/New_Galacticos_Complete_Technical_Reference.pdf`](docs/New_Galacticos_Complete_Technical_Reference.pdf)
> - **Structured Documentation Index (12 Engineering Sections + OpenAPI 3.1):** [`docs/index.md`](docs/index.md)

Runs independently on **Frontend `http://localhost:3010`** and **Backend `http://127.0.0.1:8010`** (with a zero-terminal 1-click desktop/presentation launcher).

---

## Core Capabilities

**New Galácticos** unifies a dual-dataset scouting database (`24,757` player rows), **3 persisted ML/DL ensembles**, a broadcast **GPU Computer Vision pipeline**, and a bilingual **Conversational AI Scouting Agent + Local Hybrid RAG**:

1. **Dual-Pool Scouting Catalog + Filtered Similarity (`csv_repository.py`)**
   - **API FB (41/41, 2024 Historical Corpus):** `7,033` clean outfield players across 36 leagues with all 41 observed features + `media.api-sports.io` portraits.
   - **NextGen (17.7k Current Season):** `17,724` unique players (`17,730` rows) with Market Value (`€M`) & fuzzy bilingual search across global & Egyptian leagues.
   - **Filtered Model 2 Style Twins (`/api/players/similar`):** Find tactical style twins (e.g., *"players like Messi in the Egyptian Premier League under 25"*) with League, Country, Position, Age, and Market Value filters.
   - **Custom Studio (`/studio`):** Ask an LLM to scout any player worldwide or upload your own CSV / manual stats and run all 3 ML models live.

2. **All 3 Persisted ML / DL Models (`ML Project/`)**
   - **Model 1 — Tactical Role Classifier:** 4-model soft-voting ensemble (`PLRMultiTaskRoleNet` + `CatBoost` + `XGBoost` + `LightGBM`) predicting 11 outfield tactical roles (**85.12% Top-1 / 98.58% Top-2 / 0.827 Macro-F1** on `n=1,055` unseen holdout).
   - **Model 2 — Playing Style Matching:** 32-D Denoising Metric Autoencoder + 11-D Hellinger Role Posteriors = 43-D Hybrid Tactical Space (**97.3% Role Overlap@5 · 82.0% Same-Role@5 · 0.515 Cosine Silhouette** across `7,033` players), 6-axis **Dual Radar**, and `Player · Twin · Position Median` table.
   - **Model 3 — Zero-Shot U23 Breakout Detector + xRating + Decision Engine:** Trained strictly on seniors (`Age > 23`, `n=5,510`), tested zero-shot on unseen U23 (`n=1,457`) (**0.9434 ROC-AUC**, **0.9208 Usage-Blind** for short video clips, **0.1081 xRating RMSE**, **0.014 ECE**).

3. **Broadcast Computer Vision Studio (`pitch-replay/` & `/analyze`)**
   - **Detector A/B Switch:** Switch live between **Roboflow Football YOLOv8** (players, goalkeepers, referees, ball) and **RF-DETR Nano**.
   - **32-Keypoint Pitch Homography + Bidirectional Blending:** Automatic broadcast field calibration (`105m × 68m`) with DLT/RANSAC and LOOCV gating for metric speed (`km/h`) and distance.
   - **Tracking, 5-Second SigLIP ReID & 1-Minute Chunked GPU Processing:** Continuous `ByteTrack` + **5-second SigLIP appearance lock** + **cross-chunk team lock** with automatic RAM/VRAM cleanup (`gc.collect + torch.cuda.empty_cache`), target+ball H.264 overlay, and adaptive hardware tiers (`Auto / High / Medium / Low`).

4. **Conversational AI Scouting Agency & Local Hybrid RAG (`/agent`)**
   - **ChatGPT-Style UI (`AgentMarkdown.tsx`):** Clean markdown tables, collapsible tool-call pills, clickable player cards, and 180-day site cookies (`cookies.ts`) remembering theme, language (`EN / AR`), dataset, and filters.
   - **8 Allowlisted Tools (`conversational_agent.py`) + Local Sublinear TF-IDF RAG (`scouting_rag.py`):**
     - `search_players` (merged API FB + NextGen ranked by exact name relevance)
     - `get_player_profile` · `find_similar_players` · `compare_players` · `build_budget_xi` · `rag_scouting_search`
     - **`web_scout_player`**: Live zero-CAPTCHA **ESPN Soccer API** stats + live **Transfermarkt/Web Market Value (€)** + **Wikipedia bio** + **2024 API FB vs Now progression** + live **41-feature ML vector & 3-model inference**
     - **`evaluate_squad_fit`**: Coach & Sporting Director tactical fit verdict (`4-3-3`, `4-2-3-1`, `3-5-2`, `3-4-3`, `4-4-2`), ideal formation slot, budget check, risks, and Model 2 style-twin alternatives
   - **Unified LiteLLM Provider Hub:** Connects to **NVIDIA NIM** (with automatic same-key failover when a model hits 503/429 queue overload), **Groq**, **OpenRouter**, **Google Gemini**, **OpenAI**, **Cerebras**, **Mistral**, **SambaNova**, **HuggingFace**, or **Ollama Local** — with zero-downtime grounded offline fallback.

5. **Deep Tactical Extras**
   - **Budget XI Builder (`4-3-3`, `4-2-3-1`, `3-5-2`)**, persistent Shortlist + CSV export, Share Card PNG, and Print Sheet.

---

## DEPI Defense & Documentation Suite

| Deliverable | Link | Contents |
|---|---|---|
| **DEPI Concept Codebase (`depi project/`)** | [`depi project/README.md`](depi%20project/README.md) | Clean concept-organized copy of `ml and dl/` (`deep/` + `ml/` + 4 notebooks), `cv/` (5 concepts + Walkthrough Notebook), `agent/` (4 concepts + Walkthrough Notebook), and `presentation/` |
| **Interactive DEPI Presentation** | [`presentation/final/New_Galacticos_DEPI_Story.pptx`](presentation/final/New_Galacticos_DEPI_Story.pptx) | 14-slide Light Mode storytelling deck with native `PushLeft`/`FadeSmoothly` transitions, 84 interactive slide-jump links, and 1-click silent website launch |
| **Defense Script (Egyptian Arabic)** | [`presentation/PRESENTATION_DEFENSE_SCRIPT_EG_AR.md`](presentation/PRESENTATION_DEFENSE_SCRIPT_EG_AR.md) | Full slide-by-slide speaker script (`Slides 01–14`), 4-minute Live Demo choreography, and Committee Q&A map |
| **Full Technical Monograph (PDF)** | [`docs/New_Galacticos_Complete_Technical_Reference.pdf`](docs/New_Galacticos_Complete_Technical_Reference.pdf) | Complete 83-page O'Reilly-style engineering reference with cover art, 220-DPI figures, live screenshots, architecture diagrams & math |
| **Engineering Docs Index (`docs/`)** | [`docs/index.md`](docs/index.md) | Master map across 12 structured engineering sections (`00-project-overview` .. `11-governance`) + OpenAPI 3.1 (`docs/04-api/openapi.yaml`) |

---

## Directory Structure

```text
New Galacticos/
├── .env.example                    # Safe environment template (ports 8010/3010 & LiteLLM config)
├── requirements.txt                # Unified Python dependencies (ML, DL, CV, LiteLLM, FastAPI)
├── README.md
├── depi project/                   # Concept-organized DEPI defense package (ML/DL, CV, Agent, Presentation)
│   ├── 01_data_collection_and_preprocessing/
│   ├── ml and dl/                  # 4 production notebooks + deep/ + ml/
│   ├── cv/                         # 5 concept folders + CV_Pipeline_Complete_Walkthrough.ipynb
│   ├── agent/                      # 4 concept folders + Agent_and_RAG_Complete_Walkthrough.ipynb
│   └── presentation/               # Final PPTX, 83-page Technical PDF & EG-AR Defense Script
├── presentation/                   # Reproducible PPTX builder, motion scripts, previews & QA docs
├── docs/                           # 83-page Technical Reference PDF + 12 arc42/engineering doc folders
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entrypoint (31 REST endpoints)
│   │   ├── core/config.py          # BOM-safe .env loader & LiteLLM runtime config
│   │   ├── schemas/api.py          # Pydantic v2 contracts
│   │   └── services/
│   │       ├── csv_repository.py       # Dual-pool (API FB + NextGen) search, filters & 41-col adapter
│   │       ├── ml_service.py           # Loads & runs all 3 ML/DL models + Decision Engine
│   │       ├── scouting_rag.py         # Bilingual Sublinear TF-IDF Local RAG engine
│   │       ├── conversational_agent.py # Multi-turn Scouting Agency (8 tools + NVIDIA failover + memory)
│   │       ├── espn_soccer.py          # Zero-CAPTCHA ESPN live stats + Transfermarkt/Wiki value & bio
│   │       ├── llm_router.py           # Unified LiteLLM router across free & pro providers
│   │       ├── cv_service.py           # 60s Chunked CV runner, YOLO/RF-DETR A/B, 5s SigLIP ReID
│   │       ├── cv_worker.py            # Lock-free Windows background job manager
│   │       ├── hardware_profile.py     # GPU/CPU/RAM telemetry & Auto/High/Med/Low presets
│   │       ├── scouting_extras.py      # Dual radar, medians, Budget XI, valuation & dev move
│   │       └── photo_index.py          # Indexed lookup across backend/data/photos/*.json
│   └── tests/                      # 18/18 passing unit & integration tests
├── frontend/                       # Next.js 15 App Router (/, /players, /agent, /studio, /analyze)
├── ML Project/                     # 4 notebooks, src/ (preprocessing, dl_models, inference) & artifacts/
├── pitch-replay/                   # Tracking, 32-KP Homography, SigLIP ReID & 41-col feature builder
├── pipeline/                       # Multi-key API-Football collector across 36 leagues
├── data/                           # Dual datasets & calibrated sample clip
└── launcher/                       # 1-Click desktop launcher + stealth zero-CMD presentation launcher
```

---

## Quick Start

### Option A — 1-Click Launcher (Recommended on Windows)
```powershell
# Interactive splash launcher:
python launcher/launch_app.py

# Or 100% silent zero-CMD presentation launcher (auto-opens browser):
wscript launcher\launch_live_demo.vbs

# Stop both servers cleanly:
python launcher/stop_app.py
```

### Option B — Manual Local Startup
```powershell
# 1. Install PyTorch CUDA first (for GPU CV), then Python dependencies:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. Start FastAPI Backend (:8010)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010

# 3. Start Next.js Frontend (:3010) in a second terminal
Set-Location frontend
npm install
npm run build
npx next start -p 3010
```

### Verification Test Suite (`18/18` Passing)
```powershell
pytest backend/tests/test_new_galacticos_api.py -v
```
