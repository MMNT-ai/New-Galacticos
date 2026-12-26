# New Galácticos — Architecture, Fault-Localization & Software Engineering Blueprint

> **Purpose:** One single source of truth so you can understand **how the entire system fits together**, **where every responsibility lives**, **where real bugs & technical debt are right now**, and **how to diagnose any failure in under 60 seconds**.
>
> **Run the live diagnostic anytime:**
> ```powershell
> & "W:\Football Project\.venv\Scripts\python.exe" scripts/project_doctor.py
> ```

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph UI["Frontend — Next.js 15 (:3010)"]
        P1["/ (Dashboard)"]
        P2["/players (Explorer + Filters)"]
        P3["/players/[id] (3-Model Report)"]
        P4["/agent (AI Scouting Chat)"]
        P5["/studio (Live Web + Custom CSV)"]
        P6["/analyze & /analyses/[jobId] (CV)"]
    end

    subgraph API["FastAPI Backend (:8010) — apps/backend/app/"]
        MAIN["main.py (App Factory)"]
        STATE["core/state.py (AppState Singletons)"]
        CFG["core/config.py (.env + LiteLLM Hub)"]
        R1["routers/system.py"]
        R2["routers/players.py"]
        R3["routers/studio.py"]
        R4["routers/agent.py"]
        R5["routers/video.py"]
    end

    subgraph CORE["Domain Modules — modules/ + apps/backend/app/services/"]
        REPO["apps/backend/app/services/repository/<br/>Dual-Pool Adapter (API FB + NextGen)"]
        ML["modules/ml_dl/services/ml/<br/>Models 1–3 + Decision Engine"]
        EXTRA["apps/backend/app/services/scouting_extras.py<br/>Radar, Medians, Budget XI"]
        AG["modules/agent_rag/services/agent/<br/>prompts · nlp · tools · offline · orchestrator"]
        RAG["modules/agent_rag/services/scouting_rag.py<br/>Local Sublinear TF-IDF RAG"]
        WEB["modules/agent_rag/services/{espn_soccer,lookup/}<br/>Live Web Stats & Market Value"]
        CV["modules/cv/services/{cv/,cv_worker.py}<br/>Chunked GPU Pipeline & Job Store"]
        REID["modules/cv/services/{detector_ab,reid/,pitch_calib}"]
    end

    subgraph DATA["Data & Persisted Artifacts"]
        D1["data/nextgen-players-all-4830cb4d.csv<br/>(17,730 rows · €M Value)"]
        D2["modules/ml_dl/Data/master_players_outfield_clean.csv<br/>(7,033 rows · 41/41 Features)"]
        ART["modules/ml_dl/artifacts/<br/>tactical_role · style_matching · u23_breakout"]
        PR["modules/cv/pitch_replay/scouting_features/<br/>contracts.py (INPUT_COLS_41)"]
    end

    UI -->|REST JSON / HTTP| MAIN
    MAIN --> R1 & R2 & R3 & R4 & R5
    R1 & R2 & R3 & R4 & R5 --> STATE
    STATE --> REPO & ML & AG & RAG & CV
    R1 --> CFG
    REPO --> D1 & D2
    ML --> ART
    ML --> PR
    AG --> RAG & WEB & REPO & ML
    CV --> REID & PR & ML
```

---

## 2. Module Ownership Map (Where Everything Lives)

| Layer | Path | Single Responsibility | Current Size Health |
| :--- | :--- | :--- | :--- |
| **App Entry & State** | `apps/backend/app/main.py` | Slim FastAPI factory + CORS + router mounting | Healthy (`~52` lines) |
| **Singletons & Builders** | `apps/backend/app/core/state.py` | Lazy init of `repo`, `ml`, `jobs`, `photos`, `hardware`, `rag` | Healthy |
| **Config & AI Keys** | `apps/backend/app/core/config.py` | `.env` loading, LiteLLM provider config & key verification | Watch (`553` lines) |
| **API Routes** | `apps/backend/app/routers/{system,players,studio,agent,video}.py` | Request/response routing only (no business math) | Healthy |
| **Schemas / Contracts** | `apps/backend/app/schemas/api.py` | Strict Pydantic v2 contracts | Watch (`564` lines) |
| **Data Repository** | `apps/backend/app/services/repository/{constants,adapters,search,repository}.py` | Dual-pool loading, search, filtering & 41-col adapter | Modular (`BUG-001` in `search.py`) |
| **ML Inference & Engine** | `modules/ml_dl/` (`notebooks/`, `src/`, `artifacts/`, `services/ml/`) | Models 1–3 training, artifacts, inference & Decision Score | Modular (`BUG-002` in `decision.py`) |
| **AI Agent Package** | `modules/agent_rag/services/agent/{prompts,nlp_utils,tools,offline_engine,orchestrator}.py` | Multi-turn LLM loop, 8 allowlisted tools, failover & offline fallback | Modular (`tools.py` `748` lines) |
| **Local RAG & Web Lookup** | `modules/agent_rag/services/{scouting_rag,espn_soccer,ai_assistant,llm_router}.py` + `lookup/` | TF-IDF RAG, ESPN public API (`30/41` features), LiteLLM routing | Modular |
| **CV Orchestration** | `modules/cv/services/cv/{config,video_io,tracking,events,pipeline}.py` + `cv_worker.py` | 60s chunking, ByteTrack, H.264 pipe, lock-free job store | Modular |
| **CV Vision & 41-Col Contract** | `modules/cv/services/{reid/,detector_ab,pitch_calib,hardware_profile}` + `modules/cv/pitch_replay/` | YOLO/RF-DETR A/B, SigLIP/HSV ReID, 32-KP Homography, `INPUT_COLS_41` | Modular |
| **Data Collector** | `pipeline/{multi_key_collector,api_football_player_pipeline,...}.py` | API-Football 36-league collection & DB building | `api_football_player_pipeline.py` (`1,471` lines) |
| **Frontend UI** | `apps/frontend/src/app/` + `apps/frontend/src/components/` | Next.js 15 App Router UI (`EN/AR`, Light/Dark) | `NewGalacticosReport.tsx` (`1,112` lines) |

---

## 3. Fault-Localization Playbook ("Where Do I Look When It Breaks?")

| Symptom / Problem | Check This File & Function FIRST | Likely Root Cause |
| :--- | :--- | :--- |
| **`Failed to fetch` in browser** | Port check on `:8010` & `:3010` (`launcher/logs/backend.log`) | Backend process died or wasn't started (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8010`). |
| **Wrong player price / photo / foot on API FB player** | `backend/app/services/repository/search.py` → `find_best_by_name()` | Exact-name match ignores `team_hint`, `age`, and `position_group` (`BUG-001` below!). |
| **Short video gets `Strong Fit` or high confidence** | `backend/app/services/ml/decision.py` → `_compute_decision()` | Video confidence divisor is `/ 12.0` vs season `/ 900.0` (`BUG-002` below!). |
| **Agent always answers from Local RAG / offline mode** | `backend/app/services/agent/orchestrator.py` + `/api/settings/ai-config` | Provider returned `503`/`429` queue timeout (check backend stdout) or key isn't saved in active session. |
| **Agent leaks `<\|message_model\|>` or wrong players on name search** | `backend/app/services/agent/nlp_utils.py` → `_strip_think_tags()` & `tools.py` → `search_players` | Open model emitted raw tool tokens or name relevance ranking bypassed. |
| **Live web scout missing `dribbles` or `rating`** | `backend/app/services/espn_soccer.py` (`L229–265`) | Expected ESPN limit (`30/41` cols; no `dribbles`, no `team_*_share`, no `rating`, no Egypt/Morocco/Qatar). |
| **CV video job stalls, OOMs, or drops target ID** | `backend/app/services/cv/pipeline.py` + `reid/{siglip,stitcher}.py` + `hardware_profile.py` | Switch hardware preset to `Medium`/`Low`, check chunk size (`60s`), inspect `backend/data/jobs/<job_id>/`. |
| **`WinError 5` Access Denied polling CV status** | `backend/app/services/cv_worker.py` → `_atomic_json_write()` | Windows file contention (in-memory `_status_cache` handles polling; check retry logs). |
| **ML models fail to load (`ml_loaded: false`)** | `backend/app/services/ml/service.py` → `try_load()` + `ML Project/artifacts/*/metadata.json` | Missing `.joblib` file or `scikit-learn` version drift (currently pickled on `1.9.0`, running `1.9.1`). |
| **Frontend shows blank/stale state after filter change** | `frontend/src/lib/cookies.ts` + `frontend/src/components/AppContext.tsx` | Clear site cookies/localStorage and check `NEXT_PUBLIC_API_BASE_URL` in `.env`. |

---

## 4. Verified Bugs & Technical Debt Register (Live Audit — Dec 2026)

> Every item below was **verified directly against live code and data** (or cited directly from the independent reviewer feedback PDF).

### P0 — Fix First (Real Correctness Bugs)

| ID | Severity | Location | Verified Problem | Concrete Fix |
| :--- | :---: | :--- | :--- | :--- |
| **`BUG-001`** | **P0** | `backend/app/services/repository/search.py` (`find_best_by_name`) | **Cross-dataset name collisions corrupt market values.** Live scan found **83 suspicious matches** across `api_df` including: **Rodri (24y, Al-Arabi SC, Qatar) → Rodri (30y, Barcelona, €60M)**, **Pier Barrios (34y, Godoy Cruz) → Pablo Barrios (23y, Atlético Madrid, €70M)**, **Gabriel (32y, Atletico Paranaense) → Gabriel (28y, Arsenal, €75M)**, **Andre Gray (33y, Plymouth) → Archie Gray (20y, Spurs, €35M)**, **José Gomes (28y) → João Gomes (25y, €40M)**, **Raphael Veiga (29y) → Renato Veiga (23y, €30M)**. | Require **multi-signal verification** before attaching NextGen `market_value_eur`: check `(team match OR transfer-plausible age diff <= 2)` **AND** compatible `position_group` **AND** reject single-token exact names without team match; return `None` when ambiguous instead of wrong value. Add regression tests for Rodri Al-Arabi, Pier Barrios, and Andre Gray. |
| **`BUG-002`** | **P0** | `backend/app/services/ml/decision.py` (`_compute_decision`) | **Confidence curve inversion for short videos.** At `mins = 20`: `is_video_sample=True` yields **`71.2%`** confidence (`12 + 73*(1-e^(-20/12))`), while `is_video_sample=False` yields **`23.6%`** (`22 + 74*(1-e^(-20/900))`). | Unify or explicitly separate **event-tracking reliability** from **statistical sample-size confidence**. Never allow 20 min of footage to exceed full-season statistical confidence; cap short clips conservatively (e.g., `<= 35%` for 20 min, requiring multi-match minutes for `Strong Fit`). |

### P1 — High-Impact Engineering & Credibility Debt

| ID | Severity | Location | Verified Problem | Concrete Fix |
| :--- | :---: | :--- | :--- | :--- |
| **`DEBT-001`** | **P1** | `backend/app/` (`16` places) | **Silent `except: pass` blocks swallow real failures** (top offenders: `cv/pipeline.py` 4x, `hardware_profile.py` 3x, `cv_worker.py` 2x, `ml/helpers.py` 2x, `config.py`, `cv/video_io.py`, `detector_ab.py`, `pitch_calib.py`, `reid/siglip.py`). | Replace silent `pass` with `logger.debug(..., exc_info=True)` or structured error codes returned in job diagnostics. |
| **`DEBT-002`** | **P1** | `pipeline/api_football_player_pipeline.py` (`1,471` lines), `NewGalacticosReport.tsx` (`1,112` lines), `cv/pipeline.py` (`938` lines), `players/page.tsx` (`872` lines), `studio/page.tsx` (`787` lines), `Modals.tsx` (`752` lines), `agent/tools.py` (`748` lines), `analyze/page.tsx` (`747` lines), `dl_models.py` (`708` lines) | **Remaining monolith files (`9`, down from `13`)** make debugging and onboarding harder than necessary. The 5 legacy backend monoliths (`cv_service`, `target_reid`, `ml_service`, `csv_repository`, `gemini_lookup`) are already split into modular packages with backward-compatible facades. | Split `cv/pipeline.py`, `api_football_player_pipeline.py`, and `NewGalacticosReport.tsx` next if desired. |
| **`DEBT-003`** | **P1** | `ML Project/notebooks/04_U23_Breakout_Detector.ipynb` | **Model 3 is cross-sectional, not longitudinal yet.** It detects U23 players performing like elite seniors *today*, without yet proving `season t → season t+1` growth. | Pull a second full season (`2025/26` via API-Football Pro or open dataset) and measure real Precision@K / AUC on **actual next-season rating/transfer jumps**. |
| **`DEBT-004`** | **P1** | `pitch-replay/scouting_features/tracking_events.py` | **CV event accuracy is unmeasured vs ground truth.** | Hand-annotate 3–5 short broadcast clips (or benchmark against **StatsBomb Open Data**) and publish real pass/tackle/speed Precision, Recall, and MAE. |

### P2 — Documentation, Governance & Positioning Debt

| ID | Severity | Location | Verified Problem | Concrete Fix |
| :--- | :---: | :--- | :--- | :--- |
| **`DEBT-005`** | **P2** | `ML Project/` & `docs/` | **Role ground-truth provenance unclear** (how the 11 role labels were defined before scoring 85.1%). | Document exact clustering/rule taxonomy & sensitivity analysis (and clarify human vs algorithmic labels). |
| **`DEBT-006`** | **P2** | `docs/` (83-page PDF) | **Doc drift & over-claiming:** hardware tables on p.43 vs p.70 disagree; overuse of `"verified"` and `5/5` self-ratings; commercial data-licensing status not documented before monetization. | Create a crisp **10-page Executive Summary PDF**, reconcile hardware specs against `hardware_profile.py`, replace self-scores with objective evidence badges, and add a clear **Data Licensing Notice** (distinguishing research/demo vs commercial SaaS feeds). |
| **`DEBT-007`** | **P2** | `ML Project/artifacts/` | **`scikit-learn` pickle version mismatch** (`1.9.0` saved vs `1.9.1` runtime warnings on every startup). | Re-save/verify bundles with pinned `scikit-learn` version in `requirements.txt`. |

---

## 5. Recommended Safe Fix Order

1. **Step 1 — Run `scripts/project_doctor.py`** to capture the baseline report (83 collisions, 71.2% vs 23.6% inversion, 16 silent `except: pass`, monolith list).
2. **Step 2 — Fix `BUG-001` (`services/repository/search.py`)** + add unit tests for Rodri / Barrios / Gray → re-run `project_doctor.py` until suspicious collisions drop to near 0.
3. **Step 3 — Fix `BUG-002` (`services/ml/decision.py`)** → align video & season confidence semantics and update tests.
4. **Step 4 — Eliminate silent `except: pass` (`DEBT-001`)** with proper `logger.debug` across `backend/app/services/`.
5. **Step 5 — Split remaining monoliths** (`pipeline/api_football_player_pipeline.py`, `cv/pipeline.py`, `NewGalacticosReport.tsx`) using the same package pattern already applied to `agent/`, `cv/`, `reid/`, `lookup/`, `ml/`, and `repository/`.
6. **Step 6 — Add real validation proofs** (StatsBomb/manual CV clip ground-truth + longitudinal `2024 → 2025/26` breakout backtest).
7. **Step 7 — Refresh docs & add a 10-page Executive Summary** (reconciling hardware specs + SkillCorner positioning: low-cost, local privacy, Arabic-first).

---

## 6. Verification Commands Cheat Sheet

```powershell
# Full project health & bug detector (1 command)
& "W:\Football Project\.venv\Scripts\python.exe" scripts/project_doctor.py

# Backend API, ML, CV & Agent tests (18 tests)
& "W:\Football Project\.venv\Scripts\python.exe" -m pytest apps/backend/tests/test_new_galacticos_api.py -v

# Pitch-Replay 41-col contract & event tests (5 tests)
& "W:\Football Project\.venv\Scripts\python.exe" -m pytest modules/cv/step_04_event_extraction_and_41_features/pitch_replay/tests/test_scouting_features.py -v

# Frontend strict TypeScript check
Set-Location apps/frontend ; npx tsc --noEmit
```
