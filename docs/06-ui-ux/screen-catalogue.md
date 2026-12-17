# Live Application Screen Catalogue

All seven screenshots below were captured directly from the running Next.js 15 frontend (`http://localhost:3010`) backed by the live FastAPI server (`http://127.0.0.1:8010`) on `2026-12-17`. No API keys or private credentials appear in any screenshot.

---

## Screen 1: Home Dashboard (`/`)

Entry overview showing the persistent navigation shell (`API FB`, `NextGen`, `AI Scout`, `Your Data`, `AI Agent`, `Explorer`, `CV Video`), active dataset summary (`7,033 Players`, `36 Competitions`, `41/41 Full ML Schema`), four analyst modes, and live CUDA hardware detection (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`).

![Home Dashboard](../assets/screenshots/01_home_dashboard.png)

*Figure 6.1: Live landing dashboard (`/`) showing dual-pool selection and active local GPU status.*

---

## Screen 2: Player Database Explorer (`/players`)

Multi-facet search and filter workspace supporting Browse & Filter mode and Filtered "Similar To Player" mode across 36 API-Football leagues or 54 NextGen competitions, quick preset filters (`Messi Twin · Egypt <=25`, `Egypt League U23`, `U21 Bargains <=€15M`), and automatic cookie persistence.

![Player Database Explorer](../assets/screenshots/02_player_explorer.png)

*Figure 6.2: Player Database Explorer (`/players`) displaying verified API-Football portraits, tactical roles, ratings, and enriched EUR valuations.*

---

## Screen 3: Full Player Scouting Report (`/players/-10000154`)

Complete scouting dossier for Lionel Messi Cuccittini (`player_id = -10000154`) showing Model 1 role classification (`Wide Forward Dribbler`), headline per-90 metrics, the 6-axis positional percentile radar comparing the target against the #1 style twin (`Paul Rodriguez Bravo`, `99.3%`), head-to-head comparison bars, filterable Model 2 style twins sidebar, and cohort median strip (`1,878 active FW players`).

![Player Scouting Report](../assets/screenshots/03_player_report_messi.png)

*Figure 6.3: Live player report (`/players/-10000154`) combining Models 1-3, dual radar visualization, and filterable style twins.*

---

## Screen 4: Conversational AI Scouting Agency (`/agent`)

Dedicated multi-turn chat interface displaying the active model badge (`nvidia/nemotron-3.5-super-vl-120b-a12b · Live LLM` or local offline engine), starter scouting prompts, and multiline composer grounded in the 24,757-player datasets and Models 1-3.

![Conversational AI Scouting Agency](../assets/screenshots/04_ai_scouting_agent.png)

*Figure 6.4: Conversational AI Scouting Agency (`/agent`) powered by Local Bilingual TF-IDF RAG and 7 allowlisted server-side tools.*

---

## Screen 5: Computer Vision Video Studio (`/analyze`)

Video ingestion workspace featuring the real-time **Hardware Performance Profile** monitor (`NVIDIA GeForce RTX 3050 6GB`, `RAM`, `CPU`, `SSD` free space), live detector toggle (`RF-DETR` vs `YOLO (Football)`), tier selector (`AUTO`, `LOW`, `MEDIUM`, `HIGH`), detected sample clips, local-path/upload tabs, and recent completed CV job history.

![Computer Vision Video Studio](../assets/screenshots/05_cv_video_studio.png)

*Figure 6.5: CV Video Studio (`/analyze`) showing live hardware telemetry, detector A/B toggle, and job queue.*

---

## Screen 6: Completed Video CV Analysis Report (`/analyses/88efcbcb25b8`)

Completed 30-second Bundesliga broadcast analysis (`job_id = 88efcbcb25b8`, 750 frames, Stage 14/14) showing the H.264 tracked video container (`Target + Ball Only · 5s SigLIP Re-ID`), calibrated physical telemetry (`Active Mins 0.49m`, `Target Locked 97.9%`, `Pitch Calib 100.0%`, `Top Speed 27.9 km/h`, `Dist/90 14.7 km`), the 105 m x 68 m 2D pitch movement radar (`Track #13`), and structured event evidence breakdown.

![Completed Video CV Analysis Report](../assets/screenshots/06_cv_analysis_report.png)

*Figure 6.6: Completed CV analysis view (`/analyses/88efcbcb25b8`) with calibrated 2D pitch trajectory and physical telemetry.*

---

## Screen 7: Custom & AI Scouting Studio (`/studio`)

Dual-mode custom evaluation studio enabling **AI Scout** live worldwide player lookup (with optional club hint and position override) alongside **Your Data** manual stat evaluation and batch CSV upload.

![Custom and AI Scouting Studio](../assets/screenshots/07_custom_studio.png)

*Figure 6.7: Custom Scouting Studio (`/studio`) for external web player lookup and custom CSV/manual ML evaluation.*
