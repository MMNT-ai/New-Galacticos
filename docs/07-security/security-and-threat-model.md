# Security Overview and Threat Model

**Scope Notice:** This security analysis documents the actual trust boundaries, implemented safeguards, and known limitations of the local workstation architecture. It is **not** a compliance certification or formal third-party penetration test.

---

## 1. Trust Boundaries and Data Flows

Source file: [../assets/diagrams-src/threat-trust-boundaries.mmd](../assets/diagrams-src/threat-trust-boundaries.mmd)

```mermaid
flowchart LR
    subgraph B1["Untrusted Client Boundary (Browser)"]
        Input["Search Queries, CSV Uploads (<10 MB), MP4 Uploads (<500 MB)"]
        Cookies["First-Party UI Cookies (Non-Sensitive Only)"]
    end
    subgraph B2["Local Application Boundary (127.0.0.1:8010)"]
        Val["Pydantic v2 + validate_video_file() Codec Check"]
        Tools["7 Allowlisted Agent Tools (No Raw SQL / No Shell)"]
        Mem["Process-Memory Secret Store (_runtime_ai_key)"]
    end
    subgraph B3["External Network Boundary (Opt-In TLS)"]
        ExtLLM["LiteLLM Provider Endpoints"]
        ExtWeb["ESPN Soccer & Wikipedia APIs"]
    end

    Input -->|"HTTP/CORS (:3010 only)"| Val
    Cookies -.->|"Never holds API keys"| Val
    Val --> Tools
    Mem -->|"Authorization Header (Masked in API responses)"| ExtLLM
    Tools -.->|"Read-Only HTTP GET"| ExtWeb
```

---

## 2. Implemented Security Controls (`Verified`)

1. **Secret Isolation (`backend/app/core/config.py`, `.gitignore`):** External LLM API keys (`AIza...`, `gsk_...`, `nvapi-...`, `sk-or-...`) reside strictly in server process memory (`_runtime_ai_key`) or local untracked `.env` files. They are never written to browser cookies, `localStorage`, or Git-tracked files. `GET /api/settings/ai-config` always returns a masked preview (`••••••••yaD8`).
2. **Upload Hygiene (`backend/app/services/cv_worker.py`, `custom_eval.py`):** Uploaded video files pass container/codec probing (`validate_video_file()`) before enqueuing GPU jobs; spoofed text files renamed to `.mp4` fail with HTTP `400`. Video uploads are capped at `MAX_UPLOAD_MB=500`; custom CSV uploads are capped at `10 MB`.
3. **Static Agent Tool Allowlist (`backend/app/services/conversational_agent.py`):** LLM tool execution is restricted to seven statically registered Pydantic-validated Python functions (`find_similar_players`, `search_players`, `get_player_profile`, `compare_players`, `build_budget_xi`, `rag_scouting_search`, `web_scout_player`). No dynamic `eval`, shell invocation, arbitrary file read, or raw SQL execution is exposed to the model.
4. **XSS-Safe Agent Rendering (`frontend/src/components/AgentMarkdown.tsx`):** Assistant responses render via structured React JSX nodes rather than `dangerouslySetInnerHTML`.
5. **Localhost Binding & CORS (`backend/app/main.py`):** Default configuration binds the backend to `127.0.0.1:8010` and restricts CORS origins to `http://localhost:3010,http://127.0.0.1:3010`.

---

## 3. STRIDE Threat Analysis

| Category | Threat Scenario | Existing Mitigation | Residual Gap / Action |
|---|---|---|---|
| **Spoofing** | Unauthorized local process submits requests to `:8010` or changes `/api/settings/ai-config`. | Loopback binding (`127.0.0.1`) limits exposure to the local host. | No user authentication or API token middleware. Must add auth before any LAN/internet deployment. |
| **Tampering** | Maliciously crafted `.mp4` or `.csv` uploaded to exploit parser or exhaust disk space. | `validate_video_file()` OpenCV/codec probe; upload size caps (`500 MB` video, `10 MB` CSV). | `/api/video/analyze-path` accepts arbitrary local filesystem paths (appropriate for single-user workstation; must be disabled in multi-user server deployments). |
| **Repudiation** | Unclear attribution of LLM queries or job deletions. | Per-job `status.json` timestamps on disk. | No structured audit trail or user identity logging (`Not applicable` for single local operator). |
| **Information Disclosure** | Leakage of external LLM API keys via browser storage, logs, or Git commits. | Keys excluded from cookies/`localStorage`/Git; masked in `GET /api/settings/ai-config`. | Verify `.env` remains untracked before every `git push`. |
| **Denial of Service** | Simultaneous multi-minute video uploads exhaust GPU VRAM or block API event loop. | `_GPU_LOCK` serializes GPU jobs asynchronously; per-chunk `gc.collect()` + `torch.cuda.empty_cache()`. | Unbounded disk retention in `backend/data/jobs/` if old jobs are never pruned manually. |
| **Elevation of Privilege** | Prompt injection in `/agent` attempts to invoke unauthorized code or exfiltrate local files. | Only 7 read-only analytical tools exist; no shell/filesystem-write tools are registered. | External LLM providers receive user prompts and retrieved player snippets when Live LLM mode is active; users should not paste confidential club scouting memos when using public free-tier endpoints. |
