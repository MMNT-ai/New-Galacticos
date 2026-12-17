# Module Design and Codebase Inventory

All file paths and line counts below were measured directly from the repository on `2026-12-17`.

---

## 1. Backend Modules (`backend/app/`)

Total measured backend application code: **12,731 lines** across 25 Python files.

| Module Path | Lines | Primary Responsibility & Key Symbols |
|---|---:|---|
| `backend/app/main.py` | 854 | FastAPI application factory, CORS setup, lifespan startup (loading datasets, ML bundles, RAG index), and all 31 REST route handlers. |
| `backend/app/schemas/api.py` | 564 | Strict Pydantic v2 contracts (`PlayerSearchResponse`, `FullPlayerReport`, `SimilarPlayersRequest`, `AgentChatRequest/Response`, `VideoJobStatus`, `HardwareProfileResponse`). |
| `backend/app/core/config.py` | 553 | BOM-safe `.env` loader (`Settings`), runtime AI provider/key state (`_runtime_ai_key`), key-prefix provider auto-detection, and masked config serialization. |
| `backend/app/services/cv_service.py` | 1,897 | Core chunked GPU CV orchestrator (`CHUNK_DURATION_SEC=60.0`), 6s preview generator, YOLO/RF-DETR inference loop, ByteTrack + 5s SigLIP audit, cross-chunk team lock, event detection, direct FFmpeg H.264 pipe, and 41-col ML bridge. |
| `backend/app/services/conversational_agent.py` | 1,259 | Multi-turn scouting agency (`run_scouting_agent_chat`), 7 allowlisted tool schemas and dispatchers, LiteLLM tool loop (up to 4 rounds), tool-less retry fallback, and deterministic offline intent engine. |
| `backend/app/services/target_reid.py` | 972 | 3-layer target identity persistence: torso HSV+CIELAB descriptor extraction, local FP16 SigLIP vision embeddings, EMA gallery updates, and intra/cross-chunk tracklet stitching. |
| `backend/app/services/ml_service.py` | 938 | CPU loader and inference service (`MLScoutingService`) for Models 1-3, filtered cross-pool Model 2 retrieval (`find_similar_players`), Usage-Blind video path, and Partnership Decision Engine (`_compute_decision`). |
| `backend/app/services/csv_repository.py` | 934 | Dual-pool CSV repository (`PlayerCSVRepository`), accent-insensitive search, bilingual geo-alias expansion (`expand_geo_aliases`), unknown-price exclusion guard, and 41-col adapters. |
| `backend/app/services/gemini_lookup.py` | 932 | Live external player lookup combining public ESPN Soccer / Wikipedia feeds with optional LLM schema extraction and strict anti-hallucination verification. |
| `backend/app/services/scouting_agent.py` | 540 | Structured scouting workflow helpers and tool-binding utilities supporting single-player and comparative analysis. |
| `backend/app/services/detector_ab.py` | 493 | Detector abstraction supporting Roboflow football-trained YOLOv8 (`yolo`) and RF-DETR Nano (`rfdetr`), plus side-by-side A/B benchmark runner (`run_detector_ab_benchmark`). |
| `backend/app/services/custom_eval.py` | 484 | Manual player form and batch CSV upload (`<= 10 MB`) adapter computing unified 41-feature vectors and running Models 1-3 live. |
| `backend/app/services/pitch_calib.py` | 467 | 32-keypoint homography fitting (`fit_homography`), RANSAC + LOOCV gate (`<= 2.8 m`), masked optical flow propagation, bidirectional anchor blending, and 4-stage kinematics filter (`compute_chunk_metric_kinematics`). |
| `backend/app/services/scouting_extras.py` | 424 | 6-axis positional percentile radar, cohort medians, Market Value verdict (`Bargain` / `Fair Value` / `Premium`), development move generator, and formation Budget XI builder. |
| `backend/app/services/cv_worker.py` | 413 | Asynchronous background thread pool (`VideoJobManager`), Windows NTFS-safe `_atomic_json_write`, `RLock` status cache, and `validate_video_file` upload guard. |
| `backend/app/services/llm_router.py` | 362 | Unified LiteLLM router supporting 10 provider presets, live `/models` discovery, reasoning-model timeout scaling (`kimi`, `deepseek-r1`, `qwen3`, `o1`/`o3`), and clean error normalization. |
| `backend/app/services/scouting_rag.py` | 294 | In-process bilingual sublinear TF-IDF retrieval engine (`ScoutingRAGIndex`) indexing `docs/` chunks and dual-pool player profiles. |
| `backend/app/services/espn_soccer.py` | 292 | Read-only client querying public ESPN Soccer search and statistics endpoints. |
| `backend/app/services/hardware_profile.py` | 291 | Live CUDA/RAM/CPU/disk prober (`HardwareManager`) resolving deterministic `low`, `medium`, and `high` CV execution profiles. |
| `backend/app/services/ai_assistant.py` | 236 | Four-mode single-player analyst brief generator (`blueprint`, `twin`, `bargain`, `redflag`) and grounded Q&A handler. |
| `backend/app/services/photo_index.py` | 48 | Sharded `a..z.json` player headshot and club crest lookup index. |

---

## 2. Frontend Modules (`frontend/src/`)

Total measured frontend TypeScript/TSX code: **8,592 lines** across 22 files.

| Module Path | Lines | Responsibility |
|---|---:|---|
| `frontend/src/components/NewGalacticosReport.tsx` | 1,112 | Complete player scouting report view (Models 1-3, Dual Radar, Head-to-Head twin swap, cohort median table, market verdict, analyst tabs, export PNG/JSON/PDF). |
| `frontend/src/app/players/page.tsx` | 872 | Player Explorer supporting Browse & Filter mode, Filtered "Similar To Player" mode, quick preset pills, and cookie-backed filter persistence. |
| `frontend/src/app/studio/page.tsx` | 787 | Custom & AI Scouting Studio: live AI web lookup tab + manual stat entry & CSV batch upload tab with head-to-head benchmarking. |
| `frontend/src/components/Modals.tsx` | 752 | AI API Hub modal (10 providers, live model search combobox, verification status), Budget XI modal, Shortlist drawer, and Share Card preview. |
| `frontend/src/app/analyze/page.tsx` | 747 | GPU Computer Vision Studio: live Hardware Profile monitor, YOLO/RF-DETR switch, Low/Med/High tier buttons, video upload/path form, and recent job queue. |
| `frontend/src/app/agent/page.tsx` | 673 | Conversational AI Scouting Agency chat workspace with collapsible tool traces, ranked similarity cards, comparison tables, follow-up chips, and thread history. |
| `frontend/src/types/scouting.ts` | 541 | TypeScript interfaces mirroring backend Pydantic v2 response contracts. |
| `frontend/src/components/TopShell.tsx` | 480 | Persistent navigation bar, global accent-insensitive search, dataset switcher (`API FB`, `NextGen`, `AI Scout`, `Your Data`), optional search cap toggle, theme, and `EN/AR` switch. |
| `frontend/src/components/HeadToHeadCompare.tsx` | 383 | Multi-player side-by-side statistical comparison component. |
| `frontend/src/lib/api.ts` | 349 | Typed REST fetch client targeting `NEXT_PUBLIC_API_BASE_URL` (`http://127.0.0.1:8010`). |
| `frontend/src/app/analyses/[jobId]/page.tsx` | 347 | Video CV job progress tracker, interactive Track ID selector, H.264 overlay player, 2D pitch heatmap, event evidence breakdown, and embedded ML report. |
| `frontend/src/components/AgentMarkdown.tsx` | 273 | XSS-safe Markdown renderer (headings, bold, inline pills, lists, tables, code blocks) preventing raw Markdown display in `/agent`. |
| `frontend/src/components/AppContext.tsx` | 216 | Global React context synchronizing theme, language (`dir`), dataset pool, shortlist, and filter defaults with first-party cookies. |
| `frontend/src/components/MissingPlayerFallback.tsx` | 211 | Fallback UI for querying players absent from static local CSVs. |
| `frontend/src/app/page.tsx` | 187 | Landing dashboard summarizing dual-pool metrics, four analyst modes, and GPU status. |
| `frontend/src/lib/i18n.ts` | 154 | Bilingual English/Arabic UI string dictionary. |
| `frontend/src/lib/cookies.ts` | 138 | 180-day `SameSite=Lax` cookie read/write helpers synced with `localStorage`. |
| `frontend/src/components/DualRadarChart.tsx` | 122 | SVG 6-axis dual-player positional percentile radar chart. |
| `frontend/src/app/players/[playerId]/page.tsx` | 103 | Dynamic player report route wrapper. |
| `frontend/src/components/PitchHeatmap.tsx` | 70 | SVG 105 m x 68 m pitch trajectory and movement heatmap component. |
| `frontend/src/components/AvatarTile.tsx` | 56 | Player portrait loader with initials fallback. |
| `frontend/src/app/layout.tsx` | 49 | Root Next.js App Router layout and font configuration. |

---

## 3. Shared ML and Pitch-Replay Packages

- **`ML Project/src/` (1,278 lines):** `preprocessing.py` (356 lines, `PositionGroupImputer`, `DomainFeatureEngineer`, quantile Gaussianizer), `dl_models.py` (708 lines, `PLRMultiTaskRoleNet`, `DenoisingMetricAutoencoder`, `PLRBreakoutMultiTaskNet`), `evaluation.py` (123 lines), `inference.py` (74 lines).
- **`pitch-replay/scouting_features/` (1,413 lines):** `contracts.py` (260 lines, `ML_INPUT_COLUMNS_41`), `feature_builder.py` (145 lines), `tracking_events.py` (413 lines), `vlm_enricher.py` (438 lines), `cli.py` (115 lines).
- **`pitch-replay/src/pitch_replay/extract/` (2,774 lines):** `pipeline.py` (598 lines), `calibrate_ui.py` (580 lines), `calibration.py` (326 lines), `homography.py` (190 lines), `teams.py` (164 lines), `detect.py` (163 lines), `auto_pitch.py` (151 lines, `roboflow_pitch_coords_32`), `annotate.py` (132 lines), `ball.py` (119 lines), `cleanup.py` (117 lines), `video.py` (69 lines), `shots.py` (65 lines), `pitch_model.py` (54 lines), `track.py` (53 lines), `device.py` (13 lines).
