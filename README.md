# New Galácticos — AI Football Scouting & Video Analytics Platform

> **Standalone Project Workspace:** `F:\New Galacticos\`  
> Runs completely independently on **Frontend `http://127.0.0.1:3010`** and **Backend `http://127.0.0.1:8010`**, keeping your legacy project (`d:\studies\ML\Projects\Football Project`) untouched.

---

## What Is Included

**New Galácticos** pairs a modern obsidian-dark / light-toggle UI with our verified football data, ML/DL models, and GPU Computer Vision pipeline:

1. **Current-Season Scouting Dataset (`data/nextgen-players-all-4830cb4d.csv`)**
   - 17,730 player records across global leagues with fuzzy search, **Age (`U23` / `U21` / `≤26` / `Any`)** and **Market Value (`≤€5M` / `≤€15M` / `≤€30M` / `Any`)** filter pills, club crests/badges & player headshot lookup (`backend/data/photos/*.json`).
   - Audited schema adapter mapping current-season stats into the **41-feature training schema**, keeping unavailable columns explicitly null/imputed without fabricating stats.

2. **All 3 Persisted ML / DL Models (`ML Project/`)**
   - **Model 1 — Tactical Role Classifier:** 4-model ensemble (`PLRMultiTaskRoleNet`, `CatBoost`, `LightGBM`, `XGBoost`) predicting primary role, secondary role suitability, and third role fit.
   - **Model 2 — Playing Style Matching:** Cosine/weighted similarity across the **7,033-player** outfield gallery (36 leagues), with 5 closest twins, interactive twin swap selector, 6-axis **Lime vs. Violet Dual Radar**, `Him · Twin · Position Median` table, and per-twin similarity breakdown.
   - **Model 3 — U23 Breakout Detector + xRating + Decision Engine:** `U23 Breakout Probability`, expected peak rating (`xRating`), market valuation & **Value Deal / Bargain** badge, scouting **Risk Flags**, training **Development Move**, and final recommendation (`Strong Fit` / `Monitor` / `Pass`).

3. **Deep Profile Extras & Tactical Tools**
   - **Budget XI Builder:** Auto-builds the optimal starting XI across formations (`4-3-3`, `4-2-3-1`, `3-5-2`) within a custom `€M` budget and max age cap.
   - **Shortlist Drawer & CSV Export:** Persistent star shortlist (`localStorage`) with instant CSV export.
   - **Bilingual `EN / AR` Support (`dir="ltr"` / `dir="rtl"`):** Switch languages and Dark/Light themes from the top bar.
   - **Grounded Analyst Tabs & Ask Chat:** 4-mode written scouting brief (*Blueprint / Twin / Bargain / Red Flag*) plus grounded *Ask About Player* Q&A that refuses to guess missing stats.
   - **Share Card PNG & Print Sheet (`PDF`):** Exportable player summary card and print-ready report view.

4. **Computer Vision Video Studio (`pitch-replay/` & `/analyze`)**
   - Upload match `.mp4` clips or point to a local file path, run **RF-DETR Nano + ByteTrack** tracking on GPU/CPU, visually pick the target Track ID on annotated video frames, compute 2D Pitch Homography heatmaps & physical metrics (`top_speed_kmh`, `distance_per90_km`, `sprint_count_per90`), and push extracted stats directly into all **3 ML models**.

5. **Pluggable AI API Hub (`/api/settings/ai-config` + UI Modal)**
   - Works out-of-the-box offline with deterministic grounded analytics.
   - Plug in your own API key directly from the top-bar **AI API Hub** button (or `.env`):
     - **Google Gemini** (`GEMINI_API_KEY` / `AI_API_KEY`) — enables AI analyst narrative, grounded web lookup via Google Search, and optional VLM event refinement.
     - **OpenAI-Compatible API** (`AI_PROVIDER=openai_compatible`, `AI_BASE_URL`, `AI_MODEL`, `AI_API_KEY` for OpenRouter / Groq / OpenAI) — powers AI analyst reports and grounded player Q&A.

---

## Directory Structure

```text
F:\New Galacticos\
├── .env.example                    # Environment template (ports 8010/3010 & optional AI keys)
├── README.md
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entrypoint (/api/players, /api/scout, /api/settings, /api/jobs)
│   │   ├── core/config.py          # BOM-safe .env loader & runtime AI provider config
│   │   ├── schemas/api.py          # Pydantic v2 request/response contracts
│   │   └── services/
│   │       ├── csv_repository.py   # 17,730-row search, filters, percentiles & 41-feature adapter
│   │       ├── ml_service.py       # Loads & runs all 3 ML/DL models cleanly
│   │       ├── scouting_extras.py  # Dual radar, medians, Budget XI, valuation & dev move
│   │       ├── ai_assistant.py     # Analyst modes & grounded Q&A (Offline / Gemini / OpenAI-Compat)
│   │       ├── cv_service.py       # Pitch-Replay CV runner & 41-col bridge
│   │       ├── cv_worker.py        # Background job manager & clip upload/path handling
│   │       ├── gemini_lookup.py    # Web stats lookup when player is missing from CSV
│   │       └── photo_index.py      # Indexed lookup across backend/data/photos/*.json
│   ├── data/
│   │   ├── jobs/                   # Video analysis outputs per job ID
│   │   └── photos/                 # Sharded a..z player photo lookup tables
│   └── tests/
│       └── test_new_galacticos_api.py
├── frontend/
│   ├── package.json                # Next.js 15 App Router (bound to port 3010)
│   └── src/
│       ├── app/                    # /, /players, /players/[playerId], /analyze, /analyses/[jobId]
│       ├── components/             # TopShell, Modals, DualRadarChart, PitchHeatmap, Report
│       ├── lib/                    # api.ts client & EN/AR i18n dictionary
│       └── types/scouting.ts       # Strict TypeScript interfaces matching backend schemas
├── data/
│   └── nextgen-players-all-4830cb4d.csv
├── ML Project/                     # Persisted .joblib / PyTorch artifacts & clean gallery CSV
├── pitch-replay/                   # Tracking + 2D pitch homography + scouting_features package
├── shared/                         # Shared event schemas & mock fixture
└── launcher/                       # Windowless 1-click desktop launcher & icon generator
```

---

## Quick Start

### Option 1 — 1-Click Desktop Shortcuts (Recommended)
Double-click **`New Galácticos`** on your Desktop (`C:\Users\DELL\OneDrive\Desktop\New Galácticos.lnk`) or inside `F:\New Galacticos\` (`New Galácticos.lnk`):
- Launches the FastAPI backend cleanly on `127.0.0.1:8010` and the Next.js production server on `127.0.0.1:3010` without console windows.
- Automatically opens **`http://localhost:3010`** once both services respond.
- Double-click **`Stop New Galácticos`** whenever you want to cleanly shut down both ports.

### Option 2 — Terminal Commands (Manual)

**1. Start FastAPI Backend (`:8010`)**
```powershell
Set-Location "F:\New Galacticos"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010
```

**2. Start Next.js Frontend (`:3010`)**
```powershell
if (Test-Path "C:\Program Files\nodejs\node.exe") { $env:Path = "C:\Program Files\nodejs;" + $env:Path }
Set-Location "F:\New Galacticos\frontend"
npm run start
```

**3. Run Backend Tests**
```powershell
Set-Location "F:\New Galacticos"
pytest backend/tests/test_new_galacticos_api.py -v
```
