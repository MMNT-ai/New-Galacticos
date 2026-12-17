# New Galácticos — AI Football Scouting, Sports CV & Conversational Agency (v2.0)

> **Authors:** Khaled Rabbah & Mohamed Mostafa  
> **Complete Technical Monograph & Printable PDF Edition (Volume I):**
> - **Download Printable PDF Book (Cover · Preface · 11 Parts · Live Screenshots · Colophon):** [`docs/New_Galacticos_Complete_Technical_Reference.pdf`](docs/New_Galacticos_Complete_Technical_Reference.pdf)
> - **Structured Documentation Index (12 Engineering Sections + OpenAPI 3.1):** [`docs/index.md`](docs/index.md)

Runs independently on **Frontend `http://localhost:3010`** and **Backend `http://127.0.0.1:8010`**.

---

## What Is Included (v2.0)

**New Galácticos** combines a dual-dataset scouting database, 3 persisted ML/DL ensembles, a production broadcast Computer Vision pipeline, and a bilingual RAG + multi-tool Conversational Scouting Agent:

1. **Dual-Pool Scouting Catalog + Filtered Similarity (`csv_repository.py`)**
   - **API FB (41/41):** `7,033` clean outfield players across 36 leagues with all 41 observed features + `media.api-sports.io` portraits.
   - **NextGen (17.7k):** `17,724` unique current-season players (`17,730` rows) with Market Value (`€M`) & fuzzy bilingual search.
   - **Filtered Model 2 Style Twins (`/api/players/similar`):** Find tactical style twins (e.g., *"players like Messi in the Egyptian Premier League under 25"*) with League, Country, Position, Age, and Market Value filters.
   - **Custom Studio (`/studio`):** Ask an LLM to look up any player worldwide or upload your own CSV / manual stats and run all 3 ML models live.

2. **All 3 Persisted ML / DL Models (`ML Project/`)**
   - **Model 1 — Tactical Role Classifier:** 4-model soft-voting ensemble (`PLRMultiTaskRoleNet`, `CatBoost`, `LightGBM`, `XGBoost`) predicting 11 outfield roles (**85.12% Top-1 / 98.58% Top-2** holdout accuracy).
   - **Model 2 — Playing Style Matching:** 32-D Denoising Metric Autoencoder + 43-D Hybrid Tactical Embedding (**100% Same-Pos@5**, **81.95% Same-Role@5**), 6-axis **Dual Radar**, and `Player · Twin · Position Median` table.
   - **Model 3 — Zero-Shot U23 Breakout Detector + xRating + Decision Engine:** Trained strictly on seniors (`Age > 23`), evaluated unseen on U23 (**0.9434 ROC-AUC**, **0.9208 Usage-Blind** for video clips, **0.1081 xRating RMSE**).

3. **Broadcast Computer Vision Studio (`pitch-replay/` & `/analyze`)**
   - **Detector A/B Switch:** Choose between **Roboflow Football YOLOv8** (ball + player + goalkeeper + referee) and **RF-DETR Nano**.
   - **32-Keypoint Pitch Homography + Bidirectional Blending:** Automatic broadcast field calibration with DLT/RANSAC, LOOCV gating, and dual-scale blending for smooth 2D pitch coordinates.
   - **Tracking, SigLIP ReID & Kinematics:** Continuous `ByteTrack` + **5-second SigLIP appearance lock** + **cross-chunk team lock** for multi-minute 60s chunked videos, 0.28s chord speed smoothing, direct FFmpeg H.264 overlay pipe, and hardware presets (`Auto / High / Medium / Low`).

4. **Conversational AI Scouting Agency & Local Hybrid RAG (`/agent`)**
   - **ChatGPT-style UI (`AgentMarkdown.tsx`):** Clean markdown tables, collapsible tool-call pills, clickable player cards, and 180-day site cookies (`cookies.ts`) remembering theme, language (`EN / AR`), dataset, and filters.
   - **Local Bilingual TF-IDF RAG (`scouting_rag.py`) + 7 Allowlisted Tools (`conversational_agent.py`):** Works offline with grounded data or connects to **LiteLLM** (Gemini, NVIDIA NIM, Groq, OpenRouter, OpenAI, Cerebras, SambaNova, HuggingFace) via the **AI API Hub** with live `/models` search.

5. **Deep Tactical Extras**
   - **Budget XI Builder (`4-3-3`, `4-2-3-1`, `3-5-2`)**, persistent Shortlist + CSV export, Share Card PNG, and Print Sheet.

---

## Documentation Suite (`docs/`)

| Section | Link | Contents |
|---|---|---|
| **Full Printable Monograph (PDF)** | [`docs/New_Galacticos_Complete_Technical_Reference.pdf`](docs/New_Galacticos_Complete_Technical_Reference.pdf) | Complete 39-page editorial engineering reference with live UI screenshots, 220-DPI figures, Mermaid diagrams & KaTeX math |
| **Documentation Index** | [`docs/index.md`](docs/index.md) | Master map and role-based reading paths across all 12 documentation directories |
| **00. Project Overview** | [`docs/00-project-overview/executive-summary.md`](docs/00-project-overview/executive-summary.md) | Executive summary, verified stack inventory, scope, glossary, and evidence ledger |
| **01. Requirements** | [`docs/01-requirements/requirements-specification.md`](docs/01-requirements/requirements-specification.md) | Functional (`FR-*`), non-functional (`NFR-*`) specs, use cases, and traceability matrix |
| **02. Architecture** | [`docs/02-architecture/arc42.md`](docs/02-architecture/arc42.md) | Tailored arc42 description, C4/runtime/deployment views, and ADRs (`ADR-001..006`) |
| **03. Design & Math** | [`docs/03-design/ml-and-cv-mathematics.md`](docs/03-design/ml-and-cv-mathematics.md) | Complete module inventory and Models 1–3, CV geometry, kinematics, and RAG math |
| **04. API Contracts** | [`docs/04-api/openapi.yaml`](docs/04-api/openapi.yaml) · [`api-guide.md`](docs/04-api/api-guide.md) | Exported OpenAPI 3.1 specification (31 endpoints, 61 schemas) and integration guide |
| **05. Data Architecture** | [`docs/05-data/feature-contract-and-mnar.md`](docs/05-data/feature-contract-and-mnar.md) | Dual-pool dataset cards, entity-flow diagram, and exact 41-feature MNAR contract |
| **06. UI / UX** | [`docs/06-ui-ux/screen-catalogue.md`](docs/06-ui-ux/screen-catalogue.md) | User journeys, first-party cookie model, and 7 live captured application screenshots |
| **07. Security & Risk** | [`docs/07-security/security-and-threat-model.md`](docs/07-security/security-and-threat-model.md) | Trust boundaries, STRIDE threat analysis, secret isolation, and risk register |
| **08. Testing & Quality** | [`docs/08-testing/test-strategy-and-evidence.md`](docs/08-testing/test-strategy-and-evidence.md) | Verification strategy, executed `pytest` results (25/25 passing), and observed warnings |
| **09. Operations** | [`docs/09-operations/local-development-and-config.md`](docs/09-operations/local-development-and-config.md) | Setup, verified `.env.example` variable reference, hardware profiles, and runbooks |
| **10. Guides & Labs** | [`docs/10-guides/tutorials-and-labs.md`](docs/10-guides/tutorials-and-labs.md) | 4 reproducible student labs, diagnostics, and frequently asked questions |
| **11. Governance** | [`docs/11-governance/quality-audit-and-coverage.md`](docs/11-governance/quality-audit-and-coverage.md) | Engineering postmortems (`CASE-001..006`), roadmap/debt, 10-dimension quality audit, bibliography |

---

## Directory Structure

```text
New Galacticos/
├── .env.example                    # Environment template (ports 8010/3010 & optional AI keys)
├── README.md
├── docs/                           # 8 textbook chapters, 10 high-DPI figures & compiled PDF
│   ├── New_Galacticos_Complete_Technical_Reference.pdf
│   ├── figures/                    # 01_system_architecture.png .. 10_dual_dataset_distribution.png
│   └── 01..07-*.md
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entrypoint (/api/players, /api/agent, /api/scout, /api/jobs)
│   │   ├── core/config.py          # BOM-safe .env loader & LiteLLM runtime config
│   │   ├── schemas/api.py          # Pydantic v2 contracts
│   │   └── services/
│   │       ├── csv_repository.py   # Dual-pool (API FB + NextGen) search, filters & 41-col adapter
│   │       ├── ml_service.py       # Loads & runs all 3 ML/DL models + Decision Engine
│   │       ├── scouting_rag.py     # Bilingual TF-IDF + exact-match Local RAG engine
│   │       ├── conversational_agent.py # Multi-turn tool-calling Scouting Agency (7 tools)
│   │       ├── scouting_extras.py  # Dual radar, medians, Budget XI, valuation & dev move
│   │       ├── ai_assistant.py     # Analyst modes & grounded Q&A (Offline / LiteLLM)
│   │       ├── cv_service.py       # 60s Chunked CV runner, YOLO/RF-DETR A/B, 5s SigLIP ReID
│   │       ├── cv_worker.py        # Lock-free Windows background job manager
│   │       ├── hardware_profile.py # GPU/CPU/RAM telemetry & Auto/High/Med/Low presets
│   │       ├── gemini_lookup.py    # Web stats lookup when player is missing from CSV
│   │       └── photo_index.py      # Indexed lookup across backend/data/photos/*.json
│   └── tests/                      # 25/25 passing unit & integration tests
├── frontend/                       # Next.js 15 App Router (/, /players, /agent, /studio, /analyze)
├── data/                           # Dual datasets & curated scouting tables
├── ML Project/                     # Persisted .joblib / PyTorch artifacts & clean gallery CSV
├── pitch-replay/                   # Tracking, 32-KP Homography, SigLIP ReID & 41-col builder
├── shared/                         # Shared event schemas & mock fixture
└── launcher/                       # Windowless 1-click desktop launcher
```

---

## Quick Start

**1. Start FastAPI Backend (`:8010`)**
```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010
```

**2. Start Next.js Frontend (`:3010`)**
```powershell
Set-Location frontend
npm run build
npx next start -p 3010
```

**3. Run Verification Test Suite (25 tests)**
```powershell
pytest backend/tests/ -v
```
