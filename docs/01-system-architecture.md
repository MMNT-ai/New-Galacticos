# Chapter 1 — System Architecture (C4 & arc42)

> **Status:** `Implemented` · Verified against commit `b63b4ae`  
> **Primary Source Files:** [`backend/app/main.py`](../backend/app/main.py), [`backend/app/core/config.py`](../backend/app/core/config.py), [`backend/app/services/hardware_profile.py`](../backend/app/services/hardware_profile.py), [`backend/app/services/cv_worker.py`](../backend/app/services/cv_worker.py), [`frontend/src/components/AppContext.tsx`](../frontend/src/components/AppContext.tsx)

---

## 1.1 Intuition First: Why a 3-Tier Decoupled Architecture?

Imagine a football scout uploads a 5-minute broadcast match video while another analyst asks the AI Agent to find *"players similar to Lionel Messi in the Egyptian Premier League under age 25."*

If both workloads ran synchronously inside the same thread or competed for the same 4–6 GB GPU:
- The video job would freeze the entire web interface for 5–8 minutes.
- PyTorch tabular inference (Models 1–3) would suffer CUDA Out-of-Memory (`OOM`) crashes when YOLO/RF-DETR + SigLIP occupy VRAM.
- Polling the video job's progress every 2 seconds on Windows would trigger `WinError 5 (Access Denied)` file-lock collisions.

**New Galácticos** solves all three problems through strict **compute isolation**:
1. **CPU Tabular ML Engine (`ml_service.py`):** All 3 ML/DL scouting models run strictly on CPU in `< 25 ms` per player (`0 MB` VRAM contention).
2. **GPU-Serialized Background CV Worker (`cv_worker.py` + `cv_service.py`):** Heavy video jobs run asynchronously inside a dedicated background worker thread serialized by `_GPU_LOCK`, streaming status updates through a lock-free in-memory `RLock` cache.
3. **Decoupled Next.js 15 Presentation Layer (`:3010`) ↔ FastAPI Layer (`:8010`):** Clean typed Pydantic v2 / TypeScript REST contracts keep frontend UX snappy at 60 FPS regardless of backend GPU load.

![New Galácticos Full-Stack System Architecture](figures/01_system_architecture.png)

---

## 1.2 C4 Container & Runtime Dataflow (Mermaid)

```mermaid
flowchart LR
    U["Scout / Student / Analyst"] --> FE["Next.js 15 App Router (:3010)\nCookies · Dark/Light · EN/AR"]
    FE -->|"REST JSON / Multipart"| API["FastAPI Backend (:8010)\nPydantic v2 Validation"]

    API --> REPO["PlayerCSVRepository\nAPI FB (7,033) + NextGen (17,724)"]
    API --> ML["MLScoutingService (CPU)\nModels 1, 2, 3 + Decision Engine"]
    API --> AGENT["Conversational Agent + Local RAG\n7 Allowlisted Tools + LiteLLM"]
    API --> WORKER["VideoJobManager (Async Thread)\nIn-Memory RLock Cache"]

    WORKER -->|"CUDA (_GPU_LOCK)"| CV["CV Pipeline\nYOLO/RF-DETR + ByteTrack\nSigLIP ReID + 32-KP Homography"]
    CV -->|"Exact 41-Col Vector"| ML
    AGENT --> REPO
    AGENT --> ML
    AGENT -->|"Optional External API"| LLM["Gemini / Groq / NVIDIA NIM\nOpenRouter / Ollama"]
```

---

## 1.3 Asynchronous Video Analysis Lifecycle

Every video analysis job passes through a **two-phase human-in-the-loop state machine** so the system never tracks the wrong player by mistake:

```mermaid
stateDiagram-v2
    [*] --> queued : POST /api/video/analyze-upload or analyze-path
    queued --> preparing_preview : Worker claims job
    preparing_preview --> awaiting_track_selection : First 6s scanned -> Track IDs & Crops ready
    awaiting_track_selection --> running : POST /api/jobs/{id}/select-track
    running --> completed : All 60s chunks stitched, 41-col ML & H.264 overlay ready
    running --> failed : Corrupt video / zero target observations
    preparing_preview --> failed : Invalid codec / container
    awaiting_track_selection --> cancelled : User cancels job
```

### Runtime Sequence During Multi-Chunk Video Processing

```mermaid
sequenceDiagram
    participant UI as Next.js UI (:3010)
    participant API as FastAPI (:8010)
    participant W as VideoJobManager
    participant GPU as CV Service (CUDA)
    participant ML as MLScoutingService (CPU)

    UI->>API: Upload MP4 + Player Metadata
    API->>W: Enqueue job_id
    W->>GPU: Scan first 6s (generate_preview_for_job)
    GPU-->>W: Preview MP4 + Track Candidate Crops
    UI->>API: Poll GET /api/jobs/{id} (served from RLock RAM cache)
    UI->>API: POST /api/jobs/{id}/select-track (track_id=13)
    W->>GPU: Process 60s chunks sequentially + 5s SigLIP ReID + 32-KP Homography
    GPU->>GPU: Direct FFmpeg H.264 stdin pipe -> overlay.mp4
    GPU->>ML: Aggregate chunks -> build_player_feature_vector() (41 cols)
    ML-->>W: Models 1–3 + Decision Score (Usage-Blind Breakout)
    W-->>UI: VideoReportResponse (Overlay + Telemetry + Full Scouting Report)
```

---

## 1.4 Hardware-Aware Execution Profiles (`hardware_profile.py`)

Different machines have vastly different GPUs (e.g., an **NVIDIA Quadro T2000 4 GB** laptop vs an **NVIDIA RTX 3050 6 GB** or desktop **RTX 4070 12 GB**). Hardcoding high batch sizes crashes 4 GB GPUs with `CUDA out of memory`, while hardcoding tiny resolutions wastes faster GPUs.

`HardwareManager` probes live `torch.cuda`, system RAM, CPU cores, and disk space (`psutil` / `shutil`) and resolves one of three deterministic execution tiers (`auto`, `low`, `medium`, `high`):

| Profile Tier | Target GPU VRAM | Detection Resolution | Batch Size | Effective FPS (Long Clips) | Chunk Length | SigLIP ReID Bridge | Overlay Width / CRF |
|---|---|---|---|---|---|---|---|
| **`low`** | CPU or ≤ 4.5 GB (e.g., Quadro T2000 4 GB) | `640 px` | `2–4` | `8–10 fps` | `45–60 s` | Light / Adaptive | `720 px` / CRF 30 |
| **`medium`** | 5–8 GB (e.g., RTX 3050 6 GB) | `640–768 px` | `4–8` | `12–15 fps` | `60 s` | Enabled (5s audit) | `960 px` / CRF 28 |
| **`high`** | ≥ 10 GB (e.g., RTX 3080/4070+) | `960–1280 px` | `8–16` | `15–25 fps` | `60 s` | Full FP16 SigLIP | `1280 px` / CRF 24 |

> **Key Memory-Safety Rule:** After every 60-second chunk finishes, `cv_service.py` explicitly deletes chunk frame buffers and executes `gc.collect()` + `torch.cuda.empty_cache()`, keeping peak VRAM flat regardless of whether a match clip is 1 minute or 30 minutes long.

---

## 1.5 Persistent User Preferences & Security Boundaries

### First-Party Site Cookies (`frontend/src/lib/cookies.ts`)
To prevent users from re-entering filters and scouting settings on every visit, the frontend stores non-sensitive UI preferences in first-party browser cookies (`SameSite=Lax; path=/; max-age=15552000` — 180 days) synchronized with `localStorage`:
- Global state: `ng_theme`, `ng_lang`, `ng_dataset_pool`, `ng_analyst_mode`, `ng_max_age`, `ng_max_budget_m`, `ng_apply_bar_filters`.
- Structured form persistence: Explorer filters (`ng_explorer_filters`), Video Analyze metadata (`ng_video_analyze_form`), Custom Studio form (`ng_studio_form`), Shortlist (`ng_shortlist`), and AI Agent thread history (`ng_agent_chat_history`).

### Security & Secret Isolation (`backend/app/core/config.py`)
1. **Zero Secrets in Git or Cookies:** External LLM API keys (`AIza...`, `gsk_...`, `nvapi-...`, `sk-or-...`) are **never** written to cookies, `localStorage`, or tracked repo files. They live strictly in server process memory (`_runtime_ai_key`) or local untracked `.env` files, and API responses always mask them (`••••••••yaD8`).
2. **Strict File Upload Hygiene:** Uploaded videos are validated via container/codec checks (`validate_video_file`) before GPU execution; spoofed text files disguised as `.mp4` are rejected with HTTP `400`. Custom CSV uploads are capped at 10 MB.
3. **Allowlisted Agent Tools:** The Conversational AI Agent can only invoke 7 statically declared Pydantic-validated Python functions — zero arbitrary code execution, zero raw SQL, zero shell access.

---

**Next Chapter →** [Chapter 2 — Dual Datasets & Exact 41-Feature Contract](02-data-and-41-feature-contract.md)
