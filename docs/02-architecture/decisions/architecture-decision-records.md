# Architecture Decision Records (ADRs)

Significant engineering decisions recorded in standard ADR format (`Context`, `Decision`, `Consequences`, `Evidence`).

---

## ADR-001: CPU-Only Tabular ML Inference with Serialized GPU Video Worker

- **Status:** Accepted (`Verified`)
- **Context:** The platform serves interactive tabular ML predictions (Models 1-3, including PyTorch PLR networks and a 32-D metric autoencoder) concurrently with heavy multi-minute CUDA video jobs on 4-6 GB laptop GPUs. Placing tabular PyTorch tensors on CUDA alongside YOLO/RF-DETR and SigLIP caused VRAM fragmentation and CUDA out-of-memory failures.
- **Decision:** Force all tabular ML bundles in `backend/app/services/ml_service.py` onto CPU (`torch.device("cpu")`) and isolate GPU video inference inside a background worker thread serialized by `_GPU_LOCK` in `cv_worker.py` / `cv_service.py`, flushing `gc.collect()` and `torch.cuda.empty_cache()` after every 60-second chunk.
- **Consequences:** Single-player tabular ML latency remains `< 25 ms` with zero GPU contention even during active 5-minute video analyses. Video jobs execute strictly one at a time (queuing concurrent uploads), which is an acceptable trade-off for single-workstation GPUs.
- **Evidence:** `backend/app/services/ml_service.py`, `backend/app/services/cv_worker.py`, `backend/app/services/cv_service.py`.

---

## ADR-002: Dual-Pool Dataset Architecture over Single Merged CSV

- **Status:** Accepted (`Verified`)
- **Context:** `master_players_outfield_clean.csv` (`7,033` players) contains all 41 observed training features across 36 leagues but lacks live transfer market valuations (`market_value_eur`). Conversely, `nextgen-players-all-4830cb4d.csv` (`17,724` unique players across 54 competitions) provides market values and current-season squads but omits several granular micro-stats. Merging both into one flat table would either discard 10,000+ players or contaminate the reference training distribution with imputed columns.
- **Decision:** Retain both pools as first-class selectable datasets in `PlayerCSVRepository` (`api_football` and `nextgen`), enrich matched API-Football records with NextGen market value metadata without altering observed statistical provenance, and expose cross-pool similarity (`dataset="all"`) via `ml_service.py::find_similar_players`.
- **Consequences:** Analysts can switch transparently between full 41/41 statistical precision and broad 17.7k market coverage while preserving exact training-serving feature provenance (`observed` vs `unavailable_imputed`).
- **Evidence:** `backend/app/services/csv_repository.py`, `backend/app/services/ml_service.py`.

---

## ADR-003: Bidirectional Anchor Homography Blending over Forward-Only Optical Flow

- **Status:** Accepted (`Verified`)
- **Context:** Running the 32-keypoint pitch detector on every frame of a long clip is computationally prohibitive on 4-6 GB GPUs, so keypoints are detected on ~2 Hz anchor frames bridged by masked optical flow. Forward-only propagation accumulated 0.3-0.5 m of drift between anchors, producing instantaneous step jumps at every anchor reset that inflated projected speed to `35.49 km/h` on test footage (`CASE-002`).
- **Decision:** Segment continuous camera shots and propagate homographies both forward from the left anchor ($H_{\text{fwd}}$) and backward from the right anchor ($H_{\text{bwd}}$), align projective signs ($\langle H_{\text{fwd}}, H_{\text{bwd}} \rangle \ge 0$), and linearly blend $H_{\text{blend}}(t) = (1-\alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)$ normalized by its $(3,3)$ entry.
- **Consequences:** Guarantees $C^0$ trajectory continuity across all anchor boundaries and reduces spurious peak speed error while preserving ~85% GPU compute savings compared to per-frame keypoint inference.
- **Evidence:** `backend/app/services/pitch_calib.py`, `docs/11-governance/engineering-case-studies.md` (`CASE-002`).

---

## ADR-004: In-Memory RLock Status Cache for Windows NTFS Job Polling

- **Status:** Accepted (`Verified`)
- **Context:** Frontend polling (`GET /api/jobs/{job_id}` every 2 seconds) conflicted with atomic file replacement (`os.replace()`) of `status.json` by the background worker on Windows NTFS, causing `PermissionError: [WinError 5] Access is denied` and aborting multi-minute video runs (`CASE-004`).
- **Decision:** Maintain an in-memory `self._status_cache` protected by `threading.RLock` inside `VideoJobManager`, serve all `get_status()` polling reads from RAM, wrap disk flushes in a 15-attempt retry backoff with direct-write fallback, and treat transient non-terminal write locks as non-fatal.
- **Consequences:** Eliminates `WinError 5` crashes during long video runs on Windows while still persisting terminal job state cleanly to `backend/data/jobs/<job_id>/status.json`.
- **Evidence:** `backend/app/services/cv_worker.py`, `test_windows_atomic_write_and_concurrent_job_polling`.

---

## ADR-005: Local Sublinear TF-IDF RAG + 7 Allowlisted Tools via LiteLLM

- **Status:** Accepted (`Verified`)
- **Context:** Connecting an external vector database (such as Qdrant or Pinecone) or running a dense embedding model on GPU would increase deployment complexity and compete for GPU VRAM. Meanwhile, unconstrained LLM queries hallucinated player statistics and broke across heterogeneous provider SDKs (Gemini, OpenRouter, Groq, NVIDIA NIM).
- **Decision:** Build an in-process bilingual sublinear TF-IDF sparse index (`ScoutingRAGIndex`, startup `< 0.6 s`) over docs and player profiles, unify external providers behind LiteLLM (`llm_router.py`), restrict the conversational agent to seven statically typed Python tools (`conversational_agent.py`), and implement a deterministic offline parser that calls the same seven tools when no API key is present or an upstream call fails.
- **Consequences:** Zero external database infrastructure, zero GPU memory usage, predictable grounded tool outputs, and graceful offline operation. Trade-off: lexical TF-IDF retrieval relies on explicit bilingual alias expansion (`_expand_query_bilingual`) rather than dense multilingual neural embeddings.
- **Evidence:** `backend/app/services/scouting_rag.py`, `backend/app/services/conversational_agent.py`, `backend/app/services/llm_router.py`.

---

## ADR-006: First-Party Browser Cookies Strictly for Non-Sensitive UI Preferences

- **Status:** Accepted (`Verified`)
- **Context:** Users repeatedly re-entered Explorer filters, dataset selection, language (`EN/AR`), theme, and video form defaults across browser sessions, while security rules prohibit persisting API secrets in browser storage.
- **Decision:** Store only non-sensitive UI preferences and form states in 180-day `SameSite=Lax` first-party cookies (`frontend/src/lib/cookies.ts`) synchronized with `localStorage`. Keep external LLM API keys exclusively in server process memory (`_runtime_ai_key`) or untracked `.env` files, returning masked previews only.
- **Consequences:** Seamless cross-reload ergonomics without exposing credentials to browser storage or cross-site requests.
- **Evidence:** `frontend/src/lib/cookies.ts`, `frontend/src/components/AppContext.tsx`, `backend/app/core/config.py`.
