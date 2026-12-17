# Operational Runbooks

These procedures apply to local Windows workstation operation (verified on Windows 11).

---

## Runbook 1: Clean Service Restart After Code or Model Updates

1. Stop any running processes on ports `8010` and `3010`:

```powershell
Get-NetTCPConnection -LocalPort 8010,3010 -ErrorAction SilentlyContinue |
  Select-Object -ExpandProperty OwningProcess -Unique |
  ForEach-Object { Stop-Process -Id $_ -Force }
```

2. If frontend `.ts`/`.tsx` files changed, rebuild Next.js:

```powershell
Set-Location frontend; npm run build; Set-Location ..
```

3. Start FastAPI backend (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8010`) and Next.js (`npx next start -p 3010`).
4. Confirm both endpoints return HTTP `200` (`GET http://127.0.0.1:8010/api/health` and `GET http://localhost:3010/`).

---

## Runbook 2: Recovering from CUDA Out-of-Memory (OOM) During Video CV

**Symptom:** A video job transitions to `failed` with `CUDA out of memory` in `status.json`.

1. Inspect live GPU memory pressure via `nvidia-smi` or `GET /api/settings/hardware`.
2. Switch hardware tier to `low` (`PUT /api/settings/hardware` with `{"profile":"low"}`) to lower detection resolution to `640 px`, reduce batch size to `2-4`, and reduce overlay encoding width.
3. Close competing browser tabs or background GPU processes holding VRAM.
4. Re-submit the clip. Each 60-second chunk automatically releases frame buffers via `gc.collect()` and `torch.cuda.empty_cache()`.

---

## Runbook 3: Pruning Historical CV Job Storage (`backend/data/jobs/`)

Because each completed 5-minute clip generates ~80-100 MB of H.264 overlay and preview assets, inspect disk consumption periodically:

```powershell
Get-ChildItem "backend\data\jobs" -Directory |
  Sort-Object LastWriteTime -Descending |
  Select-Object Name, LastWriteTime
```

Remove stale job directories older than the desired retention window while no job is actively running (`GET /api/jobs` shows no `running` or `preparing_preview` status).

---

## Runbook 4: Diagnosing External LLM Connectivity Issues

1. Query `GET /api/settings/ai-config` to verify active `provider`, `model`, `base_url`, and masked `api_key_preview`.
2. Run `POST /api/settings/ai-config/test` to inspect the exact normalized LiteLLM error (`401` invalid key, `429` quota exceeded, or timeout).
3. For slow reasoning models (`kimi`, `deepseek-r1`, `qwen3`), confirm the model ID appears in `POST /api/settings/ai-config/models` and allow extended timeout scaling handled by `llm_router.py`.
4. To operate without external quota dependencies, click **Clear** in the AI API Hub modal; `/agent`, `/players`, `/analyze`, and Models 1-3 continue functioning deterministically offline.
