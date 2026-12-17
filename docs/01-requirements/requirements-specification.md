# Requirements Specification

All requirements below carry stable identifiers (`FR-*` for functional requirements, `NFR-*` for non-functional requirements) traced directly to verified implementation modules and automated tests in [traceability-matrix.md](traceability-matrix.md).

---

## 1. Functional Requirements

### 1.1 Dual-Pool Scouting and Similarity
- **`FR-01` Dual-Pool Catalog Search:** The system shall allow users to search and filter players across both `api_football` (`7,033` outfield players) and `nextgen` (`17,724` unique players) by accent-insensitive name/club query, competition, country (including Arabic/English aliases), position group, tactical role, minimum/maximum age, maximum transfer value, minimum minutes, and minimum rating.
- **`FR-02` Unknown Valuation Exclusion:** When a maximum transfer value filter (`max_value_eur`) is active, the system shall exclude records with missing (`NaN`) or non-positive market valuations rather than coercing them to zero.
- **`FR-03` Filtered Style-Twin Retrieval:** The system shall compute Model 2 cosine similarity against either `api_football` (43-D hybrid vector), `nextgen` (32-D metric/pure autoencoder vector), or `all` pools while enforcing caller-specified filters (league, country, age range, value cap, tactical role, and `same_position_only` toggle).
- **`FR-04` Multi-Player Comparison and Budget XI:** The system shall compare 2 to 4 players side-by-side across ML roles, expected ratings, market values, and per-90 rates, and construct formation-constrained starting XIs (`4-3-3`, `4-2-3-1`, `3-4-3`) under configurable budget and age caps.

### 1.2 ML Inference and Custom Evaluation
- **`FR-05` Deterministic 41-Feature Inference:** The system shall evaluate any valid outfield player record conforming to `ML_INPUT_COLUMNS_41` through Models 1, 2, and 3 and the Partnership Decision Engine, returning primary/secondary tactical roles, style twins, U23 breakout probability, `xRating`, sample confidence, and feature provenance (`observed` vs `unavailable_imputed`).
- **`FR-06` Custom Manual and Batch CSV Evaluation:** The system shall accept manual player stat submissions and batch CSV uploads (`<= 10 MB`), adapt them into the exact 41-feature contract using unified formulas (`goals_assists_per90` as pure assists, `playmaking_to_shooting_ratio = pk / (st + pk)`), and return ML predictions benchmarked against the local pools.
- **`FR-07` Live External Web Verification:** When a player is absent from local CSVs or explicitly queried in AI Scout mode, the system shall query public ESPN Soccer / Wikipedia sources and verify extracted statistics without fabricating missing match metrics.

### 1.3 Broadcast Computer Vision Pipeline
- **`FR-08` Two-Phase Human-in-the-Loop Track Selection:** Every uploaded or local-path match video shall first run a 6-second preview pass producing annotated track candidate portraits; full GPU tracking shall begin only after the user confirms a target `track_id`.
- **`FR-09` Multi-Chunk Tracking, ReID, and Calibration:** Videos longer than 45 seconds shall split into 60-second chunks processed sequentially under a serialized GPU lock with selectable detector backends (`yolo` vs `rfdetr`), 32-keypoint homography with bidirectional anchor blending, 5-second SigLIP visual ReID auditing, cross-chunk jersey team locking, and opponent-only dribble detection.
- **`FR-10` Video-to-ML Bridge and H.264 Overlay:** Aggregated raw event counts and active minutes across all chunks shall normalize into `ML_INPUT_COLUMNS_41`, execute Model 3 via the Usage-Blind path (`is_video_sample=True`), and stream a browser-playable H.264 `overlay.mp4` highlighting the target player and ball.

### 1.4 Conversational AI Agency and UX Persistence
- **`FR-11` Grounded Tool-Calling Agency and Local RAG:** The `/api/agent/chat` endpoint shall retrieve relevant methodology chunks and player records from a local bilingual TF-IDF index and orchestrate up to 4 rounds of allowlisted tool execution via LiteLLM, falling back deterministically to the same local tools if no external API key is configured or an upstream provider fails.
- **`FR-12` Pluggable Provider Configuration and Live Model Discovery:** Users shall configure and live-verify external LLM providers (Gemini, Groq, NVIDIA NIM, OpenRouter, Cerebras, Mistral, SambaNova, HuggingFace, Ollama, OpenAI) via `/api/settings/ai-config` and discover live model IDs via `/api/settings/ai-config/models`.
- **`FR-13` Persistent Client Preferences and Bilingual UI:** Non-sensitive UI state (theme, `EN / AR` language, dataset pool, Explorer/Studio/Video filters, shortlist, and agent history) shall persist in 180-day first-party browser cookies synchronized with `localStorage`.

---

## 2. Non-Functional Requirements

| ID | Category | Target Specification | Verification Status |
|---|---|---|---|
| `NFR-01` | Performance (Tabular ML) | Single-player Models 1-3 inference completes on CPU in `< 50 ms` without allocating GPU VRAM. | `Verified` (CPU execution enforced in `ml_service.py`) |
| `NFR-02` | Resource Isolation | Heavy GPU video jobs execute asynchronously under `_GPU_LOCK` with per-chunk `gc.collect()` and `torch.cuda.empty_cache()`, preventing OOM on 4-6 GB GPUs. | `Verified` (Quadro T2000 4 GB & RTX 3050 6 GB) |
| `NFR-03` | Concurrency (Windows) | Concurrent `GET /api/jobs/{id}` polling during active disk writes must not raise `WinError 5` (`PermissionError`). | `Verified` (`test_windows_atomic_write_and_concurrent_job_polling`) |
| `NFR-04` | Data Hygiene | All `*_pct` columns remain strictly within `[0.0, 100.0]`; zero-denominator ratios stay `None` / `NaN`. | `Verified` (`test_zero_denominator_and_bounded_pct_hygiene`) |
| `NFR-05` | Secret Protection | API keys never appear in unmasked API responses, browser cookies, `localStorage`, or Git-tracked files. | `Verified` (`test_ai_config_masking_autodetect_and_spoofed_upload`) |
| `NFR-06` | Upload Safety | Spoofed non-video files uploaded with `.mp4` extensions must be rejected with HTTP `400` before GPU execution. | `Verified` (`validate_video_file` + pytest) |

---

## 3. Primary Use Cases

### UC-01: Filtered Recruitment Discovery (Explorer or Agent)
- **Actor:** Football scout or recruitment analyst.
- **Precondition:** FastAPI (`:8010`) and Next.js (`:3010`) servers are running.
- **Main Flow:** The user opens `/players` (or `/agent`), selects the target reference player (for example, Lionel Messi), applies cohort filters (`country=Egypt`, `max_age=25`), and submits. The backend resolves the reference player's embedding, filters the candidate pool via geo-alias expansion, computes vectorized cosine similarity, and returns ranked style twins with rating, per-90 output, and clickable report links.
- **Alternate Flow:** If the query is entered in Arabic (`"لاعب مشابه لميسي في الدوري المصري تحت 25"`), `scouting_rag.py` and `conversational_agent.py` expand bilingual aliases before calling `find_similar_players`.

### UC-02: Broadcast Video Scouting Analysis
- **Actor:** Video analyst or student researcher.
- **Precondition:** Valid `.mp4` broadcast clip accessible by upload or local path; CUDA GPU recommended (CPU fallback supported).
- **Main Flow:** The user navigates to `/analyze`, selects hardware profile (`auto` / `low` / `medium` / `high`) and detector (`yolo` or `rfdetr`), supplies player metadata, and starts Stage 1. After reviewing 6-second preview crops, the user clicks the target player's `track_id` to launch Stage 2. Upon completion, the UI renders `overlay.mp4`, calibrated 2D pitch movement heatmap, physical speed/distance telemetry, event counts, and the full 3-model ML report.
- **Exception Flow:** If an uploaded file fails codec verification, `/api/video/analyze-upload` immediately returns HTTP `400`.
