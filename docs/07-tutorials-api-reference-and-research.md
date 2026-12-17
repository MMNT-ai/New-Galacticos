# Chapter 7 — Hands-On Student Labs, API Reference, Glossary, Licenses & Research Library

> **Status:** `Implemented` · Verified against commit `b63b4ae`  
> **Purpose:** Actionable hands-on labs for students, concise API reference for engineers, governance/license matrix, and primary academic bibliography for professors.

---

## 7.1 Hands-On Student Labs (Reproducible Step-by-Step)

### Lab 1 — Boot the Full Platform Locally (5 Minutes)
```powershell
# 1. Start FastAPI Backend on Port :8010
cd "W:\Football Project\New Galacticos"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8010

# 2. In a second terminal, build & start Next.js 15 Frontend on Port :3010
cd "W:\Football Project\New Galacticos\frontend"
npm install
npm run build
npx next start -p 3010
```
Open **http://localhost:3010** (Explorer), **http://localhost:3010/agent** (AI Scouting Agent), and **http://localhost:3010/analyze** (GPU Video CV Studio).

### Lab 2 — Query Model 2 Filtered Similarity Programmatically
Find players stylistically similar to **Lionel Messi** in the **Egyptian Premier League** under **age 25**:
```powershell
curl -X POST http://127.0.0.1:8010/api/players/similar `
  -H "Content-Type: application/json" `
  -d '{"player_name":"Lionel Messi","dataset":"all","country":"Egypt","max_age":25,"limit":5}'
```
**Learning Exercise:** Change `"same_position_only": false` and observe how Model 2 switches from 43-D `Z_tactical_full` to 32-D position-stripped `Z_pure_deep`, surfacing midfielders and attacking fullbacks with Messi's creative passing ratio!

### Lab 3 — Verify Zero-Hallucination 41-Column CV Feature Contract on Synthetic Data
```powershell
cd "W:\Football Project\New Galacticos"
pytest pitch-replay/tests/test_scouting_features.py -v
```
**Learning Exercise:** Open [`pitch-replay/tests/test_scouting_features.py`](../pitch-replay/tests/test_scouting_features.py) and inspect `test_zero_denominator_and_bounded_pct_hygiene`: confirm that passing `shots_total=0` produces `shot_on_target_pct = None` (`NaN`) rather than `0.0%` or `inf`.

### Lab 4 — Run the Full 25-Test Regression Suite
```powershell
cd "W:\Football Project\New Galacticos"
pytest backend/tests/test_new_galacticos_api.py pitch-replay/tests/test_scouting_features.py pitch-replay/tests/extract/test_auto_pitch.py -v
```

---

## 7.2 Complete FastAPI Endpoint Reference (`:8010`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | System health, ML load state, dual-pool counts, CUDA GPU info, verified ML benchmarks |
| `GET` | `/api/dataset/stats?dataset=...` | Player/league/country counts for `api_football` or `nextgen` |
| `GET` | `/api/players/filters?dataset=...` | Dynamic dropdown options (`leagues`, `countries`, `positions`, `tactical_roles`) |
| `GET` | `/api/players/search` | Full filtered search (`q`, `dataset`, `league`, `country`, `position_group`, `tactical_role`, `min_age`, `max_age`, `max_value_eur`, `min_minutes`, `min_rating`, `sort_by`) |
| `GET` | `/api/players/{player_id}` | Full `FullPlayerReport` (Models 1–3 + 41-feature provenance + Radar + Market Value Verdict) |
| `POST` / `GET` | `/api/players/similar` · `/api/players/{id}/similar` | Server-side filtered **Model 2** cosine similarity across `api_football`, `nextgen`, or `all` |
| `POST` | `/api/players/compare` | Structured 2–4 player head-to-head comparison across ML roles, xRating, value & stats |
| `POST` | `/api/agent/chat` | Multi-turn **AI Scouting Agency** (Local RAG + 7 allowlisted tools + LiteLLM / Offline fallback) |
| `GET` | `/api/scout/budget-xi` | Formation-based Budget XI builder (`formation`, `budget_eur`, `max_age`, `league`, `country`) |
| `POST` | `/api/scout/analyst` · `/api/scout/ask` | 4-mode written scouting reports (`blueprint`, `twin`, `bargain`, `redflag`) & single-player Q&A |
| `POST` | `/api/custom/evaluate` · `/api/custom/upload-csv` | Evaluate custom player inputs or batch CSV rows through Models 1–3 |
| `POST` | `/api/lookup/gemini` | Live web AI Scout (ESPN Soccer API + Wikipedia + LLM verification) |
| `GET` / `PUT` | `/api/settings/ai-config` | Configure & live-verify LiteLLM provider/model (`gemini`, `groq`, `nvidia`, `openrouter`, `ollama`, etc.) |
| `GET` / `PUT` | `/api/settings/hardware` | Switch CV hardware profile (`auto`/`low`/`medium`/`high`) & detector (`yolo`/`rfdetr`) |
| `POST` | `/api/video/analyze-upload` · `/analyze-path` | Start async CV video job (Phase 1: 6s preview + track candidates) |
| `POST` | `/api/jobs/{job_id}/select-track` | Confirm target `track_id` to launch full chunked GPU tracking + 41-col ML report |
| `POST` | `/api/video/ab-benchmark` | Side-by-side YOLO vs RF-DETR speed & recall benchmark on any clip |

---

## 7.3 Essential Football, ML & CV Glossary

- **41-Feature Contract (`ML_INPUT_COLUMNS_41`):** Canonical ordered tuple of 41 columns uniting tabular CSVs, custom uploads, web lookups, and video tracking into one reproducible ML schema.
- **ByteTrack:** Two-stage MOT association algorithm matching high-score detections first, then recovering occluded tracks with low-score detections.
- **CIELAB ($\mathbf{L}^* \mathbf{a}^* \mathbf{b}^*$):** Perceptually uniform color space where Euclidean distance $\Delta E$ correlates with human perceived jersey color difference (superior to RGB under stadium shadows).
- **Hellinger Feature Map ($\sqrt{p}$):** Maps discrete probability vectors onto the unit hypersphere so cosine similarity measures Bhattacharyya distribution overlap.
- **Homography ($H \in \mathbb{R}^{3\times 3}$):** Projective transformation mapping 2D camera image coordinates $(u, v)$ onto the flat 2D pitch plane $(X, Y)$ in metres (valid only for $Z = 0$ ground points).
- **LOOCV Residual:** Leave-One-Out Cross-Validation reprojection error in metres used to reject corrupted RANSAC homography fits.
- **MNAR (Missing Not at Random):** Missingness caused by the underlying event itself (e.g., `0` shots yields `0/0 = NaN` conversion %, never `0.0%`).
- **PLR Embeddings:** Periodic Linear-ReLU sinusoidal numerical encodings enabling deep neural networks to match or complement gradient-boosted trees on tabular data.
- **RAG (Retrieval-Augmented Generation):** Grounding LLM outputs by retrieving verified facts from local datasets and documentation before generation.
- **xRating & Senior q80:** Model 3's age-blind expected match rating benchmarked against the top-20% Senior threshold per position (`DEF 7.038`, `FWD 7.097`, `MID 7.107`).

---

## 7.4 Licensing, Privacy & Governance Matrix

Code, pretrained weights, tabular datasets, and match video clips carry **independent legal licenses** — never assume one license covers all four:

| Asset Category | Examples in New Galácticos | License / Governance Requirement |
|---|---|---|
| **Application Code** | `backend/`, `frontend/`, `ML Project/src/` | Project repository license; zero bundled secrets |
| **Upstream CV Libraries** | `pitch-replay`, `supervision`, `ultralytics`, `rfdetr` | Check upstream MIT / AGPL-3.0 / Apache-2.0 obligations (note Ultralytics AGPL-3.0 vs commercial licensing for closed SaaS deployment!) |
| **Pretrained Weights** | Roboflow Football YOLO `.pt`, SigLIP FP16 (`google/siglip-*`) | Excluded from Git (>100 MB); follow Roboflow / Apache-2.0 weight terms |
| **Tabular Datasets** | API-Football derived stats, NextGen CSV | Verify commercial redistribution terms with upstream data providers before commercial resale |
| **Broadcast Match Video** | User-uploaded `.mp4` clips | User retains broadcast rights; never commit private/copyrighted match footage to public repos |

---

## 7.5 Primary Academic & Engineering Bibliography

1. **Gorishniy, Y., Rubachev, I., & Babenko, A. (2022).** *On Embeddings for Numerical Features in Tabular Deep Learning.* NeurIPS 2022. (Foundation for `PLRMultiTaskRoleNet` and `PLRBreakoutMultiTaskNet`).
2. **Prokhorenkova, L., et al. (2018).** *CatBoost: Unbiased Boosting with Categorical Features.* NeurIPS 2018.
3. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* KDD 2016.
4. **Ke, G., et al. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
5. **Zhang, Y., et al. (2022).** *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022. https://arxiv.org/abs/2110.06864
6. **Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022).** *BoT-SORT: Robust Associations Multi-Pedestrian Tracking.* https://arxiv.org/abs/2206.14651
7. **Zhai, X., et al. (2023).** *Sigmoid Loss for Language Image Pre-Training (SigLIP).* ICCV 2023. (Used for 5-second visual ReID embeddings).
8. **Zhou, K., et al. (2019).** *Omni-Scale Feature Learning for Person Re-Identification (OSNet).* ICCV 2019. https://arxiv.org/abs/1905.00953
9. **Hartley, R., & Zisserman, A. (2004).** *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press. (DLT, RANSAC, and planar homography).
10. **Deliege, A., et al. / Giancola, S., et al. (2018–2024).** *SoccerNet: Action Spotting, Camera Calibration, Tracking & Game-State Reconstruction.* https://www.soccer-net.org/tasks
11. **Roboflow Sports.** Open-source sports detection & 32-keypoint pitch models. https://github.com/roboflow/sports
12. **Mitchell, M., et al. (2019).** *Model Cards for Model Reporting.* ACM FAT* 2019.
13. **Gebru, T., et al. (2021).** *Datasheets for Datasets.* Communications of the ACM.
14. **Rubin, D. B. (1976).** *Inference and Missing Data.* Biometrika, 63(3), 581–592. (Statistical foundation for MNAR imputation).

---

**Return to Portal →** [Documentation Home (`docs/README.md`)](README.md)
