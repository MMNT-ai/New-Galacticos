# Figure and Visual Asset Register

All visual assets referenced across the documentation are catalogued below with their editable sources, generation provenance, and verification date (`2026-12-17`).

---

## 1. Editable Architecture & Flow Diagram Sources (`assets/diagrams-src/`)

| ID | File Path | Diagram Type | Referenced In |
|---|---|---|---|
| `DIAG-01` | [diagrams-src/c4-context.mmd](diagrams-src/c4-context.mmd) | C4 Level 1 System Context (Mermaid) | `02-architecture/c4-and-runtime-views.md` |
| `DIAG-02` | [diagrams-src/c4-container.mmd](diagrams-src/c4-container.mmd) | C4 Level 2 Container Diagram (Mermaid) | `02-architecture/c4-and-runtime-views.md` |
| `DIAG-03` | [diagrams-src/cv-job-state-machine.mmd](diagrams-src/cv-job-state-machine.mmd) | Asynchronous Video CV State Machine (Mermaid) | `02-architecture/c4-and-runtime-views.md` |
| `DIAG-04` | [diagrams-src/cv-chunked-sequence.mmd](diagrams-src/cv-chunked-sequence.mmd) | Multi-Chunk Video Sequence Diagram (Mermaid) | `02-architecture/c4-and-runtime-views.md` |
| `DIAG-05` | [diagrams-src/data-erd-and-pipeline.mmd](diagrams-src/data-erd-and-pipeline.mmd) | Entity-Flow & 41-Col Contract Diagram (Mermaid) | `05-data/data-model-and-datasets.md` |
| `DIAG-06` | [diagrams-src/threat-trust-boundaries.mmd](diagrams-src/threat-trust-boundaries.mmd) | Security Trust Boundaries & Data Flows (Mermaid) | `07-security/security-and-threat-model.md` |

---

## 2. Quantitative Rendered Figures (`assets/diagrams-rendered/`, 220 DPI)

| ID | File Path | Title & Provenance | Referenced In |
|---|---|---|---|
| `FIG-01` | [diagrams-rendered/fig01_dataset_distributions.png](diagrams-rendered/fig01_dataset_distributions.png) | Measured age, position, and log10 EUR market-value distributions from both repository CSVs | `05-data/data-model-and-datasets.md` |
| `FIG-02` | [diagrams-rendered/fig02_ml_benchmarks_and_confidence.png](diagrams-rendered/fig02_ml_benchmarks_and_confidence.png) | Model 1 OOF weights, verified Models 1 & 3 holdout benchmarks, and Decision Engine confidence curves | `03-design/ml-and-cv-mathematics.md` |
| `FIG-03` | [diagrams-rendered/fig03_model2_umap_space.png](diagrams-rendered/fig03_model2_umap_space.png) | Real 2D UMAP projection of 7,033 players (`playing_style_matching/model.joblib`) + OOS retrieval metrics | `03-design/ml-and-cv-mathematics.md` |
| `FIG-04` | [diagrams-rendered/fig04_pitch_homography_blending.png](diagrams-rendered/fig04_pitch_homography_blending.png) | Official 32 Roboflow pitch coordinates (`roboflow_pitch_coords_32`) + bidirectional anchor blending curve | `03-design/ml-and-cv-mathematics.md` |
| `FIG-05` | [diagrams-rendered/fig05_kinematics_filtering.png](diagrams-rendered/fig05_kinematics_filtering.png) | Raw 1-frame differentiation noise vs 4-stage filtered `0.28 s` chord speed and deadband distance integration | `03-design/ml-and-cv-mathematics.md` |
| `FIG-06` | [diagrams-rendered/fig06_plr_multitask_architecture.png](diagrams-rendered/fig06_plr_multitask_architecture.png) | Model 1 dataflow: MNAR preprocessing to PLR Fourier net + GBDT soft-voting ensemble (`7,033` players) | `03-design/ml-and-cv-mathematics.md` |
| `FIG-07` | [diagrams-rendered/fig07_hellinger_hypersphere_metric.png](diagrams-rendered/fig07_hellinger_hypersphere_metric.png) | Model 2 orthogonal subspace fusion on `S^42` (`32-D` AE + `11-D` Hellinger simplex) | `03-design/ml-and-cv-mathematics.md` |
| `FIG-08` | [diagrams-rendered/fig08_reid_bytetrack_siglip_flow.png](diagrams-rendered/fig08_reid_bytetrack_siglip_flow.png) | CV identity continuity: pitch-masked CMC + ByteTrack + 5-zone LAB/HSV gate + `5.0 s` SigLIP audit | `03-design/ml-and-cv-mathematics.md` |
| `FIG-09` | [diagrams-rendered/fig09_pixel_to_pitch_coordinate_conventions.png](diagrams-rendered/fig09_pixel_to_pitch_coordinate_conventions.png) | Image `(u, v)` to metric pitch `(X, Y)` projective conventions + two-sided optical flow blending | `03-design/ml-and-cv-mathematics.md` |
| `FIG-10` | [diagrams-rendered/fig10_scouting_agent_fti_rag.png](diagrams-rendered/fig10_scouting_agent_fti_rag.png) | Modern AI layer: LiteLLM router + 7 allowlisted tools + sublinear TF-IDF RAG + ESPN grounding gate | `03-design/agent-and-modern-ai-stack.md` |

---

## 3. Live Captured Application Screenshots (`assets/screenshots/`)

Captured from the live Next.js 15 frontend (`http://localhost:3010`) and FastAPI backend (`http://127.0.0.1:8010`) on `2026-12-17` with zero exposed API secrets.

| ID | File Path | Route Captured | Viewport |
|---|---|---|---|
| `SCR-01` | [screenshots/01_home_dashboard.png](screenshots/01_home_dashboard.png) | `/` | `1440 x 920` |
| `SCR-02` | [screenshots/02_player_explorer.png](screenshots/02_player_explorer.png) | `/players` | `1440 x 920` |
| `SCR-03` | [screenshots/03_player_report_messi.png](screenshots/03_player_report_messi.png) | `/players/-10000154` | `1440 x 1080` |
| `SCR-04` | [screenshots/04_ai_scouting_agent.png](screenshots/04_ai_scouting_agent.png) | `/agent` | `1440 x 920` |
| `SCR-05` | [screenshots/05_cv_video_studio.png](screenshots/05_cv_video_studio.png) | `/analyze` | `1440 x 960` |
| `SCR-06` | [screenshots/06_cv_analysis_report.png](screenshots/06_cv_analysis_report.png) | `/analyses/88efcbcb25b8` | `1440 x 1040` |
| `SCR-07` | [screenshots/07_custom_studio.png](screenshots/07_custom_studio.png) | `/studio` | `1440 x 920` |
