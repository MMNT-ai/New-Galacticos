# User Journeys, State Persistence, and Accessibility

## 1. Core User Journeys

### Journey 1: Catalog Exploration and Filtered Style Matching
1. The user lands on `/` (`Home Dashboard`) and selects either the `API FB` (`7,033`, 41/41 features) or `NextGen` (`17,724`, EUR market valuations) dataset from the top shell.
2. In `/players`, the user toggles between **Browse & Filter** (combining competition, country, position, tactical role, age, value, minutes, and rating filters) and **Similar To Player** (Model 2 cosine similarity scoped to a target market such as Egypt under age 25).
3. Clicking any player card opens `/players/[playerId]`, displaying the 6-axis positional percentile radar, head-to-head bars against the top style twin, clickable twin swap cards, cohort median comparison, market value verdict, and 4-mode analyst narrative.

### Journey 2: Conversational Scouting via Local RAG and Tools
1. The user navigates to `/agent` and enters an English or Arabic scouting request (for example, comparing two players, requesting a €40M U23 4-3-3 XI, or asking for filtered style twins).
2. The backend executes allowlisted tools and streams back formatted prose (`AgentMarkdown.tsx`), a collapsible tool-execution trace pill, interactive player cards with similarity bars, structured comparison tables, and clickable follow-up suggestions.
3. If an external API key is configured in the AI API Hub modal, LiteLLM synthesizes natural prose around the verified tool outputs; otherwise, the local offline engine returns grounded results from the exact same tools.

### Journey 3: Two-Phase Broadcast Video Analysis
1. In `/analyze`, the user reviews live GPU/RAM/CPU telemetry, chooses the detector (`RF-DETR` or `YOLO (Football)`) and hardware profile (`AUTO`, `LOW`, `MEDIUM`, `HIGH`), selects a sample clip or uploads an `.mp4`, and enters player metadata.
2. Stage 1 scans the opening 6 seconds and presents annotated track candidate portraits on `/analyses/[jobId]`.
3. Once the user confirms the target `track_id`, Stage 2 executes chunked GPU tracking, 32-keypoint homography, 5-second SigLIP ReID, and 41-feature ML inference, rendering the playable H.264 overlay, 2D pitch trajectory radar, event counts, and full scouting report.

### Journey 4: Custom Player & Web AI Benchmarking
1. In `/studio`, the user switches between **AI Scout** (live web lookup via ESPN Soccer + Wikipedia) and **Your Data** (manual stat entry or batch CSV upload up to 10 MB).
2. Submitted records execute through Models 1-3 and benchmark directly against both local pools.

---

## 2. Client State Persistence (`frontend/src/lib/cookies.ts`)

Non-sensitive preferences persist across browser reloads using 180-day `SameSite=Lax` first-party cookies mirrored to `localStorage`:

| Cookie Key | Stored State |
|---|---|
| `ng_theme`, `ng_lang` | Dark/Light mode and English/Arabic (`dir="ltr"` / `dir="rtl"`) setting |
| `ng_dataset_pool`, `ng_analyst_mode` | Active catalog pool (`api_football` / `nextgen`) and analyst brief tab |
| `ng_max_age`, `ng_max_budget_m`, `ng_apply_bar_filters` | Global top-bar age/budget cap values and explicit opt-in toggle (`Cap OFF` by default) |
| `ng_explorer_filters`, `ng_video_analyze_form`, `ng_studio_form` | Structured JSON form defaults across Explorer, Video Studio, and Custom Studio |
| `ng_shortlist`, `ng_agent_chat_history` | Starred player shortlist and recent conversational agent thread |

---

## 3. Responsive Design, RTL, and Accessibility Notes

- **Bilingual Directionality (`Verified`):** Toggling `EN / AR` in `TopShell.tsx` switches document `dir` between `ltr` and `rtl` and maps navigation labels via `frontend/src/lib/i18n.ts`.
- **Keyboard and Visual Contrast (`Partial`):** Primary inputs use standard HTML `<input>`, `<select>`, and `<button>` semantics; `/agent` supports `Enter` to send and `Shift+Enter` for multiline input. Formal WCAG 2.1 AA screen-reader and automated Lighthouse accessibility audits have not been executed (`Unknown`).
