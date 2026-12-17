# New Galácticos — Complete Technical Textbook & Engineering Reference

> **Status:** Verified against commit `b63b4ae`  
> **Last Verified:** 2026-12-17  
> **Audience:** University Students · ML/DL Engineers · Sports Computer Vision Engineers · Academic Reviewers & Professors  
> **Documentation Methodology:** Structured using [Diátaxis](https://diataxis.fr/) (Tutorials, How-To, Reference, Explanation), [arc42 / C4](https://c4model.com/), [Model Cards](https://research.google/pubs/model-cards-for-model-reporting/), and [Datasheets for Datasets](https://www.microsoft.com/en-us/research/publication/datasheets-for-datasets/).

![New Galácticos End-to-End Platform Architecture](figures/01_system_architecture.png)

---

## Welcome — How to Use This Reference

**New Galácticos** is a unified **AI Football Scouting, Multi-Model Tabular ML/DL, Conversational RAG Agency, and GPU Video Computer Vision** platform. This documentation is designed so **two audiences** get maximum value from the exact same verified codebase:

1. **For Students Learning AI, ML & Computer Vision:** Every chapter begins with plain-language intuition, visual diagrams, *"Why does this break in real football?"* callouts, and **worked step-by-step numerical examples** with real units.
2. **For Professors, Reviewers & Production Engineers:** Every concept includes exact mathematical formulations (with symbol dimensions, coordinate frames, and degenerate cases), **Model Cards & Dataset Cards**, links to exact source files, **blameless engineering postmortems**, and reproducible test commands.

---

## Choose Your Learning Path

| Reader Profile | Recommended Reading Order | Estimated Study Time |
|---|---|---|
| **Student / Beginner in AI & Sports Analytics** | [Ch. 1 Architecture](01-system-architecture.md) → [Ch. 2 Data & 41 Features](02-data-and-41-feature-contract.md) → [Ch. 3 ML Models](03-ml-models-mathematics-and-cards.md) → [Ch. 7 Labs & Glossary](07-tutorials-api-reference-and-research.md) | 2–3 hours |
| **Computer Vision Student / Engineer** | [Ch. 4 Sports CV Textbook & Math](04-computer-vision-textbook-and-math.md) → [Ch. 6 Case Studies (CASE-002/003/004)](06-engineering-case-studies-and-postmortems.md) → [Ch. 7 Labs](07-tutorials-api-reference-and-research.md) | 2 hours |
| **ML / Data Science Engineer** | [Ch. 2 Exact 41-Feature Contract](02-data-and-41-feature-contract.md) → [Ch. 3 Models 1–3 & Math](03-ml-models-mathematics-and-cards.md) → [Ch. 5 RAG & AI Agent](05-ai-scouting-agent-and-rag.md) | 2 hours |
| **Professor / Academic Reviewer** | Evidence Ledger below → [Ch. 3 Model Cards](03-ml-models-mathematics-and-cards.md) → [Ch. 4 CV Math](04-computer-vision-textbook-and-math.md) → [Ch. 6 Postmortems](06-engineering-case-studies-and-postmortems.md) → [Ch. 7 Bibliography](07-tutorials-api-reference-and-research.md) | 1.5 hours |

---

## Complete Book Table of Contents

| Chapter | Title | Visual Figures & Core Topics | Status |
|---|---|---|---|
| **Chapter 1** | [System Architecture (C4 & arc42)](01-system-architecture.md) | Fig 1 · Full-stack topology, Next.js 15, FastAPI, GPU worker isolation, hardware profiles, site cookies, security | `Implemented` |
| **Chapter 2** | [Dual Datasets & Exact 41-Feature Contract](02-data-and-41-feature-contract.md) | Figs 2, 10 · Dataset Cards (7,033 API FB + 17,724 NextGen), exact 41-col table, MNAR math, zero-denominator rules | `Implemented` |
| **Chapter 3** | [The 3 Production ML/DL Models & Decision Engine](03-ml-models-mathematics-and-cards.md) | Figs 3, 4, 5 · PLR Neural Nets, GBDT Soft Voting, 43-D Hybrid Cosine Similarity, Zero-Shot U23 Breakout, Model Cards | `Implemented` |
| **Chapter 4** | [Sports Computer Vision Textbook & Mathematics](04-computer-vision-textbook-and-math.md) | Figs 6, 7, 8 · Homography, 32-KP Pitch, Bidirectional Blending, YOLO vs RF-DETR, ByteTrack, Kalman, SigLIP ReID, Kinematics | `Implemented` |
| **Chapter 5** | [Conversational AI Scouting Agency & Local RAG](05-ai-scouting-agent-and-rag.md) | Fig 9 · Bilingual TF-IDF RAG math, LiteLLM multi-provider tool calling (7 tools), ChatGPT-style UI, offline fallback | `Implemented` |
| **Chapter 6** | [Real Engineering Case Studies & Postmortems](06-engineering-case-studies-and-postmortems.md) | 6 real production bugs: `goals_assists_per90`, homography jitter, stitched team flip, WinError 5, Arabic search, formula drift | `Implemented` |
| **Chapter 7** | [Hands-On Labs, API Reference, Licenses & Research](07-tutorials-api-reference-and-research.md) | Reproducible student labs, complete FastAPI endpoints, CV/ML/Football glossary, license matrix, academic bibliography | `Implemented` |

---

## Verified System Evidence Ledger (Commit `b63b4ae`)

Every quantitative metric in this documentation separates **locally verified repository measurements** from **upstream paper-reported numbers**:

| Component | Verified Metric / Fact | Source / Command | Status |
|---|---|---|---|
| **API Football Pool** | **7,033** clean outfield players across **36** leagues (41/41 observed ML features) | `ML Project/Data/master_players_outfield_clean.csv` | `Implemented` |
| **NextGen 2025/26 Pool** | **17,730** rows / **17,724** unique players across **54** competitions (incl. 321 Egyptian Premier League players & Market Value €M) | `data/nextgen-players-all-4830cb4d.csv` | `Implemented` |
| **Model 1 (`tactical_role_classifier`)** | Holdout (`n=1,055`): **Top-1 85.12%**, **Top-2 98.58%**, **Macro-F1 0.8274**, **Log-Loss 0.3474** | `ML Project/artifacts/tactical_role_classifier/metadata.json` | `Implemented` |
| **Model 2 (`playing_style_matching`)** | OOS Benchmark: **Same-Pos@5 100.0%**, **Same-Role@5 81.95%**, **Role Overlap@5 97.25%**, **Silhouette 0.5154** | `ML Project/artifacts/playing_style_matching/metadata.json` | `Implemented` |
| **Model 3 (`u23_breakout_detector`)** | Zero-Shot U23 (`n=1,457`, trained on Age > 23 `n=5,510`): **ROC-AUC 0.9434**, **Usage-Blind AUC 0.9208**, **xRating RMSE 0.1081**, **R² 0.7316** | `ML Project/artifacts/u23_breakout_detector/metadata.json` | `Implemented` |
| **Automated Test Suite** | **25/25 passing** (17 backend API/ML/Agent/CV tests + 8 `pitch-replay` tests) | `pytest backend/tests/test_new_galacticos_api.py pitch-replay/tests/test_scouting_features.py pitch-replay/tests/extract/test_auto_pitch.py` | `Implemented` |
| **Frontend Production Build** | Next.js 15.5 (`next build`): **0 TypeScript / Lint errors**, 8 routes including `/agent` | `cd frontend && npm run build` | `Implemented` |

---

## Legacy & Supplemental Engineering Documents

Earlier audit documents remain preserved in `docs/` for historical traceability:
- [COLUMNS_AUDIT_REPORT.md](COLUMNS_AUDIT_REPORT.md) — Raw column-by-column audit of source datasets.
- [DATASET_DICTIONARY_AND_ML_GUIDE.md](DATASET_DICTIONARY_AND_ML_GUIDE.md) — Historical feature dictionary.
- [event_definitions.md](event_definitions.md) — Tracking event specifications.
- [PRESENTATION_SCRIPT_EG_AR.md](PRESENTATION_SCRIPT_EG_AR.md) — Egyptian Arabic presentation walkthrough.
