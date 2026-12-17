# C4 Views, Runtime Workflows, and Deployment Topology

All diagrams below maintain editable Mermaid source files under `docs/assets/diagrams-src/`.

---

## 1. C4 Level 1: System Context

Source file: [../assets/diagrams-src/c4-context.mmd](../assets/diagrams-src/c4-context.mmd)

```mermaid
flowchart LR
    Scout["Scout / Analyst / Student"]
    Platform["New Galacticos Platform\n(Next.js 15 + FastAPI + CPU ML + GPU CV)"]
    Datasets[("Local Curated Datasets\nAPI FB 7,033 + NextGen 17,724")]
    Videos[("Match Broadcast Clips\nMP4 / H.264")]
    LLM["External LLM Providers (Optional)\nGemini / Groq / NVIDIA NIM / OpenRouter / Ollama"]
    Web["Public Sports Endpoints (Optional)\nESPN Soccer API / Wikipedia"]

    Scout -->|"Web UI (HTTP :3010)"| Platform
    Platform -->|"Read CSV & Job Artifacts"| Datasets
    Platform -->|"Ingest Video & Render H.264"| Videos
    Platform -.->|"LiteLLM Tool Calls (HTTPS)"| LLM
    Platform -.->|"Live Stat Verification (HTTPS)"| Web
```

---

## 2. C4 Level 2: Container Architecture

Source file: [../assets/diagrams-src/c4-container.mmd](../assets/diagrams-src/c4-container.mmd)

```mermaid
flowchart TB
    User["Browser Client (EN/AR, Dark/Light, First-Party Cookies)"]
    WebApp["Next.js 15 App Router (:3010)\nExplorer, Report, Agent, CV Studio, Custom Studio"]
    API["FastAPI Application Server (:8010)\nPydantic v2 Contracts & 31 REST Endpoints"]
    Repo["PlayerCSVRepository\nDual-Pool Index & 41-Col Schema Adapter"]
    MLEngine["MLScoutingService (CPU)\nModels 1, 2, 3 & Decision Engine"]
    Agent["Conversational Agency & Local RAG\nTF-IDF Index + 7 Allowlisted Tools"]
    Worker["VideoJobManager (Async Thread)\nRLock Status Cache + _GPU_LOCK"]
    CV["GPU Video CV Pipeline (CUDA)\nYOLO / RF-DETR, ByteTrack, SigLIP, 32-KP Homography"]

    User -->|"HTTP/JSON"| WebApp
    WebApp -->|"REST API & Multipart Upload"| API
    API --> Repo
    API --> MLEngine
    API --> Agent
    API --> Worker
    Agent --> Repo
    Agent --> MLEngine
    Worker --> CV
    CV -->|"Exact 41-Col Vector"| MLEngine
```

---

## 3. Runtime View: Asynchronous Video CV State Machine

Every video job executes in two explicit phases so a human analyst confirms the target player's `track_id` before committing GPU time to full-length match inference.

Source file: [../assets/diagrams-src/cv-job-state-machine.mmd](../assets/diagrams-src/cv-job-state-machine.mmd)

```mermaid
stateDiagram-v2
    [*] --> queued: POST /api/video/analyze-upload or analyze-path
    queued --> preparing_preview: Worker thread acquires job
    preparing_preview --> awaiting_track_selection: First 6s preview & track crops saved
    preparing_preview --> failed: Invalid container / unreadable video
    awaiting_track_selection --> running: POST /api/jobs/{id}/select-track
    awaiting_track_selection --> cancelled: User cancellation
    running --> completed: All chunks stitched, 41-col ML & overlay written
    running --> failed: Zero target observations or runtime error
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

---

## 4. Runtime View: Multi-Chunk Video Processing Sequence

Source file: [../assets/diagrams-src/cv-chunked-sequence.mmd](../assets/diagrams-src/cv-chunked-sequence.mmd)

```mermaid
sequenceDiagram
    autonumber
    participant UI as Next.js Client (:3010)
    participant API as FastAPI (:8010)
    participant Job as VideoJobManager
    participant CV as GPU CV Pipeline
    participant ML as MLScoutingService (CPU)

    UI->>API: Upload MP4 + player metadata
    API->>Job: Enqueue job_id (status=queued)
    Job->>CV: Scan initial 6s preview
    CV-->>Job: Preview MP4 + candidate track crops
    loop Status Polling (2s interval)
        UI->>API: GET /api/jobs/{id}
        API-->>UI: Status snapshot from in-memory RLock cache
    end
    UI->>API: POST /api/jobs/{id}/select-track (track_id)
    Job->>CV: Process 60s chunks sequentially under _GPU_LOCK
    Note over CV: Detector + ByteTrack + 5s SigLIP ReID + 32-KP Homography
    CV->>CV: Pipe annotated frames to FFmpeg H.264 stdin
    CV-->>Job: Aggregated raw counts + calibrated kinematics
    Job->>ML: build_player_feature_vector() -> Models 1-3
    ML-->>Job: FullPlayerReport + Usage-Blind Breakout
    Job-->>UI: status=completed + overlay.mp4 + report JSON
```

---

## 5. Deployment View (Local Workstation Topology)

New Galacticos currently deploys as two co-located local processes on a single Windows workstation (no Docker Compose or Kubernetes manifests exist in the repository; cloud deployment is `Not applicable` in v2.0).

| Process | Executable / Command | Binding | Compute Device | Persistent Disk Paths |
|---|---|---|---|---|
| Backend API & Worker | `uvicorn backend.app.main:app --host 127.0.0.1 --port 8010` | `127.0.0.1:8010` | CPU (Tabular ML + RAG) + CUDA GPU (`_GPU_LOCK` CV Worker) | `data/`, `ML Project/artifacts/`, `backend/data/jobs/`, `backend/data/photos/` |
| Frontend Web Server | `npx next start -p 3010` (built via `npm run build`) | `localhost:3010` | CPU (Node.js SSR / static assets) | `frontend/.next/` |
| Desktop Orchestrator (Optional) | `launcher/launch_app.py` / `launcher/stop_app.py` | Launches both processes windowless | Host OS | None |
