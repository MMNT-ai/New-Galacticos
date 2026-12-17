# Local Development Setup and Configuration Reference

## 1. Prerequisites (`Verified`)

- **OS:** Windows 10/11 (PowerShell 5.1 or PowerShell 7+). Linux/macOS execution is `Inferred` from standard Python/Node dependencies but not locally verified.
- **Python:** Python `3.12` (verified on `3.12.10` and `3.13.5`) with PyTorch + CUDA 12.6 for GPU video analysis.
- **Node.js:** Node.js `>= 20` with `npm`.
- **GPU (Optional for tabular ML, recommended for video CV):** NVIDIA CUDA GPU with `>= 4 GB` VRAM (verified on Quadro T2000 4 GB and RTX 3050 6 GB).

---

## 2. First-Time Installation and Startup

### Step 1: Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Step 2: Environment File
Copy `.env.example` to `.env` in the repository root. Never commit `.env` containing real API keys.

### Step 3: Start FastAPI Backend (`127.0.0.1:8010`)
```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010
```

Verify health:
```powershell
Invoke-RestMethod http://127.0.0.1:8010/api/health
```

### Step 4: Build and Start Next.js 15 Frontend (`localhost:3010`)
```powershell
Set-Location frontend
npm install
npm run build
npx next start -p 3010
```

Open `http://localhost:3010` in a browser. Alternatively, on Windows workstations, run `python launcher/launch_app.py` (or the desktop shortcut `New Galacticos.lnk`) to launch both servers windowless and `launcher/stop_app.py` to terminate them cleanly.

---

## 3. Environment Configuration Reference (Verified from `.env.example`)

| Variable Name | Default in `.env.example` | Required | Description |
|---|---|---|---|
| `AI_PROVIDER` | `gemini` | No | Default LiteLLM provider preset (`gemini`, `groq`, `nvidia`, `openrouter`, `cerebras`, `mistral`, `sambanova`, `huggingface`, `ollama`, `openai`). |
| `AI_API_KEY` | *(empty)* | No | Optional external LLM API key. Omit to run 100% locally offline. |
| `AI_BASE_URL` | *(empty)* | No | Optional custom OpenAI-compatible base URL override. |
| `AI_MODEL` | `gemini-2.5-flash` | No | Active model identifier for Live LLM completions. |
| `GEMINI_API_KEY` | *(empty)* | No | Optional dedicated Gemini key override for search grounding / VLM enrichment. |
| `SCOUTING_NEXTGEN_CSV` | `data/nextgen-players-all-4830cb4d.csv` | Yes | Relative path to the NextGen 2025/26 player catalog. |
| `SCOUTING_MASTER_OUTFIELD_CSV` | `ML Project/Data/master_players_outfield_clean.csv` | Yes | Relative path to the 7,033-player API-Football training/reference CSV. |
| `SCOUTING_MASTER_PROFILES_CSV` | `ML Project/Data/master_players_profiles.csv` | Yes | Relative path to API-Football portrait URLs and metadata. |
| `ML_ARTIFACTS_DIR` | `ML Project/artifacts` | Yes | Directory containing persisted Models 1-3 bundles and metadata JSON files. |
| `JOBS_STORAGE_DIR` | `backend/data/jobs` | Yes | Local directory storing per-job CV previews, overlays, and JSON reports. |
| `PHOTOS_INDEX_DIR` | `backend/data/photos` | Yes | Directory containing sharded `a..z.json` portrait indices. |
| `BACKEND_HOST` | `127.0.0.1` | Yes | Uvicorn bind interface (keep loopback-only unless auth is added). |
| `BACKEND_PORT` | `8010` | Yes | Backend HTTP port (isolated from legacy `:8000`). |
| `CORS_ORIGINS` | `http://localhost:3010,http://127.0.0.1:3010` | Yes | Comma-separated browser origins permitted by FastAPI CORS middleware. |
| `MAX_UPLOAD_MB` | `500` | No | Maximum accepted match video upload size in megabytes. |
| `NEXT_PUBLIC_API_BASE_URL` | `http://127.0.0.1:8010` | Yes | Backend API base URL compiled into the Next.js frontend client. |

---

## 4. Hardware Execution Profiles (`backend/app/services/hardware_profile.py`)

`HardwareManager` inspects CUDA VRAM, system RAM, CPU thread count, and free disk space to resolve CV execution parameters automatically (`auto`) or via manual override (`PUT /api/settings/hardware`):

| Tier | Target Hardware | Detection Resolution | Batch Size | Effective FPS (Long Clips) | Chunk Length | SigLIP ReID Bridge | Overlay Output |
|---|---|---|---|---|---|---|---|
| `low` | CPU or `<= 4.5 GB` VRAM (e.g., Quadro T2000 4 GB) | `640 px` | `2-4` | `8-10 fps` | `45-60 s` | Light / Adaptive | `720 px`, CRF 30 |
| `medium` | `5-8 GB` VRAM (e.g., RTX 3050 6 GB) | `640-768 px` | `4-8` | `12-15 fps` | `60 s` | Enabled (`5 s` audit) | `960 px`, CRF 28 |
| `high` | `>= 10 GB` VRAM (or user override) | `960-1280 px` | `8-16` | `15-25 fps` | `60 s` | Full FP16 SigLIP | `1280 px`, CRF 24 |
