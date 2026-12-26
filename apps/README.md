# `apps/` — Deployable Applications

| App | Stack | Port | Description |
| :--- | :--- | :---: | :--- |
| **`apps/frontend/`** | Next.js 15 (App Router, TypeScript, Tailwind) | `:3010` | Web UI (`/`, `/players`, `/agent`, `/studio`, `/analyze`). |
| **`apps/backend/`** | FastAPI + Pydantic v2 | `:8010` | Modular API server (`core/`, `routers/`, `schemas/`, `services/repository/` + thin compatibility facades to `modules/*`). |
