# Architecture Description (Tailored arc42)

**Standard Reference:** Tailored from the arc42 template and ISO/IEC/IEEE 42010:2022 viewpoint structure. Sections without evidence in this repository (such as multi-region cloud infrastructure) are explicitly marked `Not applicable`.

---

## 1. Introduction and Quality Goals

New Galacticos is a local-first football analytics workstation combining interactive tabular scouting, persisted ML/DL inference, broadcast video computer vision, and tool-augmented conversational retrieval. The five primary architectural quality goals, ordered by priority, are:

| Priority | Quality Goal | Concrete Architectural Realization |
|---|---|---|
| 1 | **Statistical Grounding & Reproducibility** | Canonical 41-feature schema (`ML_INPUT_COLUMNS_41`), strict MNAR null preservation, static allowlisted agent tools, offline deterministic execution path. |
| 2 | **GPU / CPU Compute Isolation** | All tabular ML/DL models execute on CPU (`ml_service.py`); GPU video jobs execute sequentially in a background worker thread guarded by `_GPU_LOCK` with per-chunk cache clearing. |
| 3 | **Windows Host Stability** | Lock-free in-memory `RLock` status cache (`cv_worker.py`) decouples UI polling from NTFS disk writes; direct FFmpeg stdin piping avoids intermediate raw video dumps. |
| 4 | **Low-VRAM Portability** | `hardware_profile.py` probes live CUDA VRAM, RAM, CPU threads, and disk space to adapt resolution, batch size, effective FPS, and SigLIP ReID cadence (`low`, `medium`, `high`). |
| 5 | **Maintainable Local Extensibility** | Pluggable LLM routing via LiteLLM (`llm_router.py`), A/B video detector abstraction (`detector_ab.py`), and typed Pydantic v2 / TypeScript REST contracts. |

---

## 2. Architecture Constraints

- **Operating Environment:** Verified on Windows 11 with Python 3.12.10 (active virtual environment) / 3.13.5, Node.js, and NVIDIA CUDA GPUs (4 GB Quadro T2000 and 6 GB RTX 3050).
- **Port Isolation:** Backend binds strictly to `127.0.0.1:8010` and frontend to `localhost:3010` (`CORS_ORIGINS=http://localhost:3010,http://127.0.0.1:3010`) so the platform does not collide with legacy ports `:8000` / `:3000`.
- **Artifact Immutability:** Persisted model bundles under `ML Project/artifacts/` are treated as read-only runtime assets; feature adapters must conform to training-time column definitions (`ML_INPUT_COLUMNS_41`).

---

## 3. System Scope and Context

### Business Context
End users (scouts, video analysts, students, and researchers) interact through a browser client to query player catalogs, run filtered style matching, evaluate custom data, inspect AI agent reports, or process recorded broadcast clips. External network calls to LLM providers (via LiteLLM) and public sports endpoints (ESPN Soccer, Wikipedia) are strictly opt-in; all local catalog, ML, RAG, and CV workflows operate with zero outbound network dependency once model weights are cached locally.

### Technical Context
- **Inbound Interface:** HTTP/JSON REST API and `multipart/form-data` file uploads over localhost (`:3010` to `:8010`).
- **Local Storage:** Static CSV catalogs (`data/`, `ML Project/Data/`), serialized model bundles (`ML Project/artifacts/`), sharded portrait indices (`backend/data/photos/a..z.json`), and per-job CV artifact directories (`backend/data/jobs/<job_id>/`).
- **Outbound Optional Interfaces:** HTTPS JSON APIs for configured LiteLLM providers and read-only HTTP GET requests to ESPN Soccer / Wikipedia.

See [c4-and-runtime-views.md](c4-and-runtime-views.md) for the C4 Context and Container diagrams.

---

## 4. Solution Strategy

1. **Decouple presentation from compute:** Next.js 15 handles UI state, bilingual rendering (`EN/AR`), charts, and cookie persistence; FastAPI owns all data loading, validation, ML inference, RAG indexing, and background job orchestration.
2. **Enforce a single tabular interchange schema:** Every heterogeneous source (API-Football CSV, NextGen CSV, user CSV, web lookup, CV video tracking) transforms into the exact 41-column dictionary defined in `pitch-replay/scouting_features/contracts.py` before entering `MLScoutingService`.
3. **Chunk long match video into bounded memory windows:** Multi-minute clips are partitioned into 60-second segments (`CHUNK_DURATION_SEC = 60.0`), retaining target identity via continuous ByteTrack state, 5-second SigLIP visual appearance auditing, and CIELAB jersey team locking while freeing frame memory between chunks.
4. **Constrain conversational AI to deterministic tools:** Rather than asking an LLM to recite statistics from parametric memory, the agent invokes seven validated Python tools backed by local CSVs, Model 1-3 ensembles, and a local sparse TF-IDF index.

---

## 5. Building Block View

| Subsystem | Location | Responsibility |
|---|---|---|
| Presentation Tier | `frontend/src/` | 7 App Router routes, reusable scouting visualizations (`DualRadarChart`, `PitchHeatmap`, `HeadToHeadCompare`, `AgentMarkdown`), cookie/state context (`AppContext`, `cookies.ts`), typed fetch client (`api.ts`). |
| API & Orchestration | `backend/app/main.py`, `schemas/api.py`, `core/config.py` | 31 REST endpoints, Pydantic v2 request/response validation, BOM-safe `.env` loading, runtime key masking, CORS middleware. |
| Data & Similarity Layer | `backend/app/services/csv_repository.py`, `photo_index.py`, `scouting_extras.py` | Dual-pool CSV loading, accent-insensitive & Arabic/English geo-alias filtering, portrait lookup, radar percentiles, Budget XI solver. |
| Tabular ML Inference | `backend/app/services/ml_service.py`, `custom_eval.py`, `ML Project/src/` | Loads Models 1-3 onto CPU, runs `PositionGroupImputer` and `DomainFeatureEngineer`, computes filtered 43-D/32-D cosine similarity and Decision Engine verdicts. |
| Conversational Agency & RAG | `backend/app/services/conversational_agent.py`, `scouting_rag.py`, `llm_router.py`, `ai_assistant.py`, `espn_soccer.py`, `gemini_lookup.py` | Local bilingual TF-IDF retrieval over docs + players, multi-turn LiteLLM tool loop (7 tools), offline deterministic parser, ESPN/Wikipedia verification. |
| Computer Vision Subsystem | `backend/app/services/cv_worker.py`, `cv_service.py`, `pitch_calib.py`, `target_reid.py`, `detector_ab.py`, `hardware_profile.py`, `pitch-replay/` | Async job queue, NTFS-safe status cache, YOLO/RF-DETR A/B detection, 32-keypoint homography + bidirectional blending, ByteTrack + 5s SigLIP ReID, kinematics filter, event-to-41-column bridge, H.264 overlay pipe. |

---

## 6. Cross-Cutting Concepts

- **Error Handling:** FastAPI endpoints return structured HTTP `400`/`404`/`422`/`500` JSON payloads; LLM and web lookup adapters catch upstream timeouts and HTTP `429` quota errors and degrade cleanly to deterministic local responses.
- **Internationalization (`EN / AR`):** `frontend/src/lib/i18n.ts` and `AppContext.tsx` switch document direction (`ltr`/`rtl`) dynamically; backend search and RAG services normalize accents and expand bilingual football terms.
- **State Persistence:** Non-sensitive client preferences persist in 180-day `SameSite=Lax` first-party cookies mirrored to `localStorage`; server-side job state persists under `backend/data/jobs/<job_id>/status.json` alongside an in-memory cache.
- **Telemetry & Logging:** Standard Python logging and per-job JSON stage logs (`status.json`, `chunks_summary.json`). Distributed tracing and centralized log aggregation are `Not applicable` in local workstation mode.

---

## 7. Architectural Decisions, Risks, and Technical Debt

- Key decisions are recorded as formal ADRs in [decisions/architecture-decision-records.md](decisions/architecture-decision-records.md).
- Security risks and model/dependency debt are tracked in [../07-security/risk-register.md](../07-security/risk-register.md) and [../11-governance/roadmap-and-debt.md](../11-governance/roadmap-and-debt.md).
