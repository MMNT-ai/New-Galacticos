# Backend — Modular FastAPI Architecture

Domain-driven FastAPI service (`http://127.0.0.1:8010`) serving ML inference, dual-pool player search, broadcast GPU Computer Vision jobs, and the multi-tool Conversational Scouting Agency.

## Package Architecture

```text
backend/
├── app/
│   ├── main.py                  # Slim FastAPI application factory (lifespan, CORS & router mounting)
│   ├── core/
│   │   ├── config.py            # BOM-safe .env settings & LiteLLM runtime manager
│   │   └── state.py             # AppState singleton container, CSV report & similarity builders
│   ├── routers/                 # Bounded API route modules (31 REST endpoints)
│   │   ├── system.py            # /api/health, /api/settings/ai-config, /api/settings/hardware
│   │   ├── players.py           # /api/players/*, /api/dataset/stats, /api/scout/budget-xi
│   │   ├── studio.py            # /api/custom/evaluate, /api/custom/upload-csv, /template-csv
│   │   ├── agent.py             # /api/agent/chat, /api/scout/analyst, /api/scout/ask, /lookup/gemini
│   │   └── video.py             # /api/video/* (A/B benchmark, analyze) & /api/jobs/* (polling, assets)
│   ├── schemas/
│   │   └── api.py               # Strict Pydantic v2 request/response contracts
│   └── services/
│       ├── agent/               # Modular Conversational Scouting Agency package
│       │   ├── prompts.py       # System prompt, 8 allowlisted tool schemas & compare metrics
│       │   ├── nlp_utils.py     # Bilingual Arabic/English aliases, filters & raw-token sanitizer
│       │   ├── tools.py         # 8 tool handlers (search, profile, twins, compare, XI, RAG, web, fit)
│       │   ├── offline_engine.py# Deterministic zero-hallucination fallback with chat memory
│       │   └── orchestrator.py  # Multi-round LiteLLM loop + NVIDIA NIM same-key auto-failover
│       ├── conversational_agent.py # Backward-compatible public facade over services/agent/
│       ├── csv_repository.py    # Dual-pool (API FB 7,033 + NextGen 17,724) query & 41-col adapter
│       ├── ml_service.py        # Loads & executes Models 1–3 + Partnership Decision Engine
│       ├── scouting_rag.py      # Sublinear TF-IDF Hybrid Local RAG index
│       ├── llm_router.py        # Unified LiteLLM client for free & pro LLM providers
│       ├── espn_soccer.py       # Live zero-CAPTCHA ESPN stats + Transfermarkt/Wiki value & bio
│       ├── cv_service.py        # 60s chunked GPU CV pipeline, ByteTrack, 5s SigLIP & H.264 pipe
│       ├── cv_worker.py         # Lock-free async job manager with atomic Windows JSON writes
│       ├── detector_ab.py       # Switchable Roboflow Football YOLOv8 vs RF-DETR Nano engine
│       ├── pitch_calib.py       # 32-keypoint DLT/RANSAC pitch homography calibration
│       ├── target_reid.py       # SigLIP + HSV/LAB jersey target re-identification
│       └── hardware_profile.py  # GPU/RAM/CPU telemetry & Auto/High/Medium/Low presets
└── tests/
    └── test_new_galacticos_api.py # 18 automated unit & integration tests
```

## Run Tests
```powershell
pytest backend/tests/test_new_galacticos_api.py -v
```
