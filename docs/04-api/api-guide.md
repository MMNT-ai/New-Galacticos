# API Contract Guide

**Machine-Readable Specification:** [openapi.yaml](openapi.yaml) (exported directly from live `http://127.0.0.1:8010/openapi.json` on `2026-12-17`: **31 paths**, **61 schemas**).  
**Base URL (Default):** `http://127.0.0.1:8010`  
**Authentication:** None (localhost-only single-workstation binding; CORS restricted to `http://localhost:3010` and `http://127.0.0.1:3010`).

---

## 1. Complete Verified Endpoint Reference

### System Health & Dataset Metadata
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Returns ML model readiness, dual-pool player counts, CUDA GPU availability, and verified holdout benchmarks. |
| `GET` | `/api/dataset/stats` | Returns player, competition, and country counts for `dataset=api_football` or `dataset=nextgen`. |
| `GET` | `/api/players/filters` | Returns dynamic dropdown options (`leagues`, `countries`, `positions`, `tactical_roles`) for the selected dataset. |

### Player Catalog, Reports, Similarity & Comparison
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/players/search` | Accent-insensitive search and structured filtering (`q`, `dataset`, `league`, `country`, `position_group`, `tactical_role`, `min_age`, `max_age`, `max_value_eur`, `min_minutes`, `min_rating`, `sort_by`, `limit`, `offset`). |
| `GET` | `/api/players/{player_id}` | Runs Models 1-3 + Decision Engine + 6-axis radar + cohort medians + market value verdict for one player. |
| `POST` | `/api/players/similar` | Filtered Model 2 cosine similarity across `api_football`, `nextgen`, or `all` pools (`player_name`/`player_id`, `league`, `country`, `min_age`, `max_age`, `max_value_m`, `tactical_role`, `same_position_only`). |
| `GET` | `/api/players/{player_id}/similar` | GET shorthand for filtered Model 2 similarity anchored on `player_id`. |
| `POST` | `/api/players/compare` | Structured 2-to-4 player head-to-head comparison across tactical roles, `xRating`, transfer valuation, and per-90 rates. |

### Conversational Scouting Agency, Analyst & Custom Data
| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/agent/chat` | Multi-turn bilingual scouting agency orchestrating local TF-IDF RAG + 7 allowlisted tools via LiteLLM with deterministic offline fallback. |
| `GET` | `/api/scout/budget-xi` | Builds an optimal starting XI for a formation (`4-3-3`, `4-2-3-1`, `3-4-3`) under budget (`budget_eur`), `max_age`, and optional geography filters. |
| `POST` | `/api/scout/analyst` | Generates a 4-mode grounded scouting brief (`blueprint`, `twin`, `bargain`, `redflag`). |
| `POST` | `/api/scout/ask` | Grounded single-player Q&A that declines to fabricate absent metrics. |
| `POST` | `/api/custom/evaluate` | Evaluates manually entered player metrics through Models 1-3 and returns nearest style twins. |
| `POST` | `/api/custom/upload-csv` | Batch-evaluates an uploaded CSV file (`<= 10 MB`) through Models 1-3. |
| `GET` | `/api/custom/template-csv` | Downloads a canonical CSV template matching the expected custom evaluation columns. |
| `POST` | `/api/lookup/gemini` | Live web player lookup via public ESPN Soccer / Wikipedia + optional LLM structured verification. |

### Computer Vision Video Jobs & Detector A/B Benchmarking
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/video/sample-presets` | Lists verified local match clips available under `data/sample_videos/`. |
| `POST` | `/api/video/analyze-upload` | Validates uploaded `.mp4` (`validate_video_file`, `<= 500 MB`) and enqueues Stage 1 preview extraction. |
| `POST` | `/api/video/analyze-path` | Enqueues Stage 1 preview extraction from a local server file path. |
| `GET` | `/api/jobs` | Lists persisted and active video CV jobs. |
| `GET` | `/api/jobs/{job_id}` | Returns live job status (`queued`, `preparing_preview`, `awaiting_track_selection`, `running`, `completed`, `failed`) served from in-memory `RLock` cache. |
| `POST` | `/api/jobs/{job_id}/select-track` | Confirms target `track_id` after Stage 1 preview to launch Stage 2 full GPU tracking and ML inference. |
| `GET` | `/api/jobs/{job_id}/report` | Returns completed CV telemetry, pitch trajectory points, event evidence, and full 3-model ML report. |
| `GET` | `/api/jobs/{job_id}/assets/{asset_name}` | Serves job artifacts (`overlay.mp4`, `preview.mp4`, track candidate portrait crops). |
| `POST` | `/api/video/ab-benchmark` | Runs side-by-side Roboflow YOLO vs RF-DETR Nano speed/recall benchmark on a local clip path. |
| `POST` | `/api/video/ab-benchmark-upload` | Runs side-by-side YOLO vs RF-DETR benchmark on an uploaded clip. |

### Runtime Settings (AI Providers & Hardware Profiles)
| Method | Path | Purpose |
|---|---|---|
| `GET`, `PUT` | `/api/settings/ai-config` | Reads masked active LLM configuration or updates provider, base URL, model ID, and in-memory API key with live verification. |
| `POST` | `/api/settings/ai-config/test` | Tests active or submitted LLM credentials without persisting changes. |
| `POST` | `/api/settings/ai-config/models` | Queries the configured provider's live `/models` endpoint for searchable combobox selection. |
| `GET`, `PUT` | `/api/settings/api-key` | Legacy compatibility endpoint for masked API key management. |
| `GET`, `PUT` | `/api/settings/hardware` | Probes live CUDA VRAM/RAM/CPU/disk telemetry and updates CV hardware tier (`auto`/`low`/`medium`/`high`) and detector (`yolo`/`rfdetr`). |

---

## 2. Error Handling Conventions

- `400 Bad Request`: Invalid upload container/codec (spoofed `.mp4`), invalid track selection state, or empty custom CSV.
- `404 Not Found`: Unknown `player_id`, `job_id`, or job asset filename.
- `422 Unprocessable Entity`: Pydantic v2 schema validation failure (type mismatch, out-of-range numeric parameters).
- `500 Internal Server Error`: Unexpected backend exception; upstream LLM timeouts and HTTP `429` quota errors are caught gracefully and reported inside structured JSON responses rather than crashing the server.

---

## 3. Verified Request / Response Examples

### Filtered Model 2 Similarity (`POST /api/players/similar`)
```bash
curl -X POST http://127.0.0.1:8010/api/players/similar \
  -H "Content-Type: application/json" \
  -d '{"player_name":"Lionel Messi","dataset":"all","country":"Egypt","max_age":25,"limit":3}'
```

### Conversational Scouting Agency (`POST /api/agent/chat`)
```bash
curl -X POST http://127.0.0.1:8010/api/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Compare Lamine Yamal vs Bukayo Saka","history":[]}'
```
