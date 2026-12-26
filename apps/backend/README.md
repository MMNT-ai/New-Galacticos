# Backend — Modular FastAPI Architecture

Domain-driven FastAPI service (`http://127.0.0.1:8010`) organized into clean, single-responsibility packages with thin backward-compatible facades at every legacy service import path.

## Package Architecture

```text
backend/
├── app/
│   ├── main.py                  # Slim FastAPI application factory (~52 lines)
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
│       ├── agent/               # Modular Conversational Scouting Agency
│       │   ├── prompts.py       # System prompt, 8 allowlisted tool schemas & compare metrics
│       │   ├── nlp_utils.py     # Bilingual Arabic/English aliases, filters & raw-token sanitizer
│       │   ├── tools.py         # 8 tool handlers (search, profile, twins, compare, XI, RAG, web, fit)
│       │   ├── offline_engine.py# Deterministic fallback with multi-turn chat memory
│       │   └── orchestrator.py  # Multi-round LiteLLM loop + NVIDIA NIM same-key auto-failover
│       ├── cv/                  # Modular Broadcast Computer Vision Pipeline
│       │   ├── config.py        # Shared constants, GPU lock, hardware presets & dependency checks
│       │   ├── video_io.py      # Validation, sampled frame reading, H.264 pipe & overlay drawing
│       │   ├── tracking.py      # ByteTrack chunk tracking, ReID bridge & preview track matching
│       │   ├── events.py        # Ball cleaning, uncalibrated chunk events & multi-chunk aggregation
│       │   └── pipeline.py      # Preview generation & 60s chunked full video analysis
│       ├── reid/                # Modular Target Player Re-Identification
│       │   ├── descriptors.py   # HSV/LAB torso descriptors, EMA & camera-motion compensation (CMC)
│       │   ├── siglip.py        # SigLIP anchor embedder, EMA target gallery & preview seeder
│       │   └── stitcher.py      # 5s SigLIP auditing, candidate scoring & intra-chunk stitching
│       ├── ml/                  # Modular ML/DL Inference & Decision Engine
│       │   ├── helpers.py       # Logit & CPU-safe GBDT single-row predictors
│       │   ├── decision.py      # Partnership Decision Engine (Tactical Fit + Upside + Confidence)
│       │   ├── similarity.py    # Model 2 style encoding, NextGen index & filtered similarity search
│       │   └── service.py       # MLScoutingService bundle loader & Models 1–3 orchestration
│       ├── repository/          # Modular Dual-Pool Data Repository
│       │   ├── constants.py     # League power rankings, position map & numeric cleaners
│       │   ├── adapters.py      # API FB & NextGen -> 41-feature ML contract schema adapters
│       │   ├── search.py        # Name matching, geo-aliases, player resolution & multi-filter search
│       │   └── repository.py    # PlayerCSVRepository dual-pool loader & summary builders
│       ├── lookup/              # Modular Grounded Web Player Lookup
│       │   ├── schema.py        # GroundedPlayerStats Pydantic contract & citation helpers
│       │   ├── feature_mapper.py# Grounded stats -> 41-col ML vector & FullPlayerReport
│       │   └── web_lookup.py    # Public web snippets, Gemini/OpenAI-compatible lookup & errors
│       ├── cv_worker.py         # Lock-free async job manager with atomic Windows JSON writes
│       ├── detector_ab.py       # Switchable Roboflow Football YOLOv8 vs RF-DETR Nano engine
│       ├── pitch_calib.py       # 32-keypoint DLT/RANSAC pitch homography calibration
│       ├── hardware_profile.py  # GPU/RAM/CPU telemetry & Auto/High/Medium/Low presets
│       ├── llm_router.py        # Unified LiteLLM client for free & pro LLM providers
│       ├── scouting_rag.py      # Sublinear TF-IDF Hybrid Local RAG index
│       ├── espn_soccer.py       # Live zero-CAPTCHA ESPN stats + Transfermarkt/Wiki value & bio
│       └── *.py facades         # Thin backward-compatible facades (cv_service, ml_service, etc.)
└── tests/
    └── test_new_galacticos_api.py # 18 automated unit & integration tests
```

## Run Tests
```powershell
pytest backend/tests/test_new_galacticos_api.py -v
```
