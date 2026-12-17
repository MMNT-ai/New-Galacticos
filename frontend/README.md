# Frontend — Next.js 15 Scouting Workstation UI

Responsive bilingual (`EN / AR` LTR/RTL) Light & Dark Mode interface (`http://localhost:3010`) communicating with the FastAPI backend (`http://127.0.0.1:8010`).

## Structure

- `src/app/` — App Router pages:
  - `/` — Executive Scouting Dashboard & KPIs
  - `/players` — Dual-Pool Explorer (`API FB 41/41` vs `NextGen 17.7k`) with advanced filters & Budget XI
  - `/players/[playerId]` — Full 3-Model Report, 6-Axis Dual Radar, Head-to-Head Compare & Clickable Style Twins
  - `/agent` — ChatGPT-style Conversational AI Scouting Agency with live tool traces & player cards
  - `/studio` — Live Web Scout (`AI Scout`) & Custom CSV / Manual Data Benchmarking (`Your Data`)
  - `/analyze` & `/analyses/[jobId]` — Broadcast CV Video Studio (YOLO vs RF-DETR A/B, track selection & overlay report)
- `src/components/` — Reusable UI components (`TopShell`, `NewGalacticosReport`, `AgentMarkdown`, `DualRadarChart`, `HeadToHeadCompare`, `Modals`, `AppContext`)
- `src/lib/` — Typed API client (`api.ts`), 180-day persistence cookies (`cookies.ts`), and `EN/AR` translations (`i18n.ts`)

## Typecheck & Build
```powershell
npx tsc --noEmit
npm run build
npx next start -p 3010
```
