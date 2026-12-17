# Scope, Constraints, and Glossary

## 1. System Scope

### In Scope (`Verified`)
- Interactive browsing, filtering, comparison, and tactical report generation across the local API-Football (`7,033`) and NextGen (`17,724`) player datasets.
- Outfield ML inference (`DEF`, `MID`, `FWD`) using persisted bundles in `ML Project/artifacts/` without requiring online retraining.
- User-supplied tabular player evaluation via manual form entry or CSV upload (`<= 10 MB`).
- Single-target broadcast video ingestion (`<= 500 MB` default upload cap), two-phase track selection, GPU tracking/ReID, 2D pitch calibration, physical kinematics computation, and 41-feature normalization.
- Local hybrid TF-IDF retrieval and multi-turn conversational scouting via allowlisted backend tools, operating either offline or with a user-supplied LLM API key.
- Local single-workstation execution on isolated ports (`127.0.0.1:8010` backend, `localhost:3010` frontend).

### Explicit Exclusions (`Verified` / `Not applicable`)
- **Goalkeeper ML inference:** Models 1, 2, and 3 were trained strictly on outfield players (`DEF`, `MID`, `FWD`). Goalkeeper records (`GK`) appear in NextGen search results but are explicitly routed around outfield ML predictions with a UI disclaimer.
- **Multi-tenant authentication and RBAC:** The platform has no user account database, login system, JWT middleware, or multi-tenant isolation. It is designed for local analyst workstations and academic environments.
- **Live broadcast RTSP/RTMP streaming:** Video CV operates strictly on recorded file uploads or local `.mp4` paths, not real-time sub-second television streams.
- **Automated live API-Football ingestion at request time:** Historical collection scripts reside under `pipeline/`, while runtime queries read static local CSV files to avoid rate limits and ensure reproducible experiments.

---

## 2. Operating Constraints and Assumptions

| Category | Statement | Classification |
|---|---|---|
| **GPU VRAM Envelope** | The CV pipeline must run without CUDA out-of-memory failures on consumer laptop GPUs with 4 GB to 6 GB VRAM (verified on Quadro T2000 4 GB and RTX 3050 6 GB). | `Verified` |
| **Zero-Hallucination Contract** | Missing metrics and zero-denominator ratios must be preserved as `None` / `NaN` (never substituted with `0.0%` or fabricated numbers). | `Verified` |
| **Windows Filesystem Locking** | Concurrent job status polling and JSON writes on Windows NTFS require an in-memory `RLock` cache and retry logic around `os.replace()` to avoid `WinError 5`. | `Verified` |
| **Pretrained Weight Licensing** | Upstream model weights (Ultralytics YOLO AGPL-3.0, Roboflow models, SigLIP Apache-2.0) are excluded from Git (>100 MB) and carry independent license obligations. | `Verified` |
| **Single-Camera Planar Assumption** | 2D pitch homography assumes detected player footpoints lie on the ground plane ($Z = 0$); airborne ball trajectories introduce projection error until the ball returns to ground level. | `Assumption` |
| **Commercial Data Redistribution** | Bundled CSV datasets are used for research and local prototyping; commercial redistribution requires verifying upstream provider terms. | `Unknown` |

---

## 3. Technical Glossary

- **41-Feature Contract (`ML_INPUT_COLUMNS_41`):** Canonical ordered tuple of 41 columns defined in `pitch-replay/scouting_features/contracts.py` uniting tabular CSVs, custom uploads, web lookups, and video CV outputs into one deterministic ML input schema.
- **Bidirectional Anchor Homography Blending:** Linear interpolation between forward optical-flow homography propagation from a left keypoint anchor and backward propagation from a right keypoint anchor inside each continuous camera shot to eliminate step discontinuities.
- **ByteTrack:** Two-stage multi-object tracking association algorithm that matches high-confidence detections first via IoU cost and recovers partially occluded tracks using low-confidence detections in a second Hungarian assignment pass.
- **CIELAB ($L^*a^*b^*$):** Perceptually uniform color space in which Euclidean distance $\Delta E$ approximates perceived color difference more reliably than RGB under uneven stadium lighting.
- **Hellinger Feature Map:** Elementwise square-root embedding $\sqrt{p}$ mapping discrete probability vectors onto the unit hypersphere so Euclidean inner products correspond to Bhattacharyya overlap.
- **LOOCV Residual:** Leave-One-Out Cross-Validation reprojection error in metres computed by withholding each pitch keypoint in turn, fitting a homography on the remaining keypoints, and measuring projected Euclidean distance.
- **MNAR (Missing Not at Random):** Statistical missingness mechanism where an absent value is caused by the underlying domain event (for example, a center back taking zero shots produces `0/0 = NaN` conversion rate rather than `0.0%`).
- **PLR Embeddings:** Periodic Linear-ReLU literature family (`Gorishniy et al., NeurIPS 2022`), implemented with `SiLU` activation (`dl_models.py#L59`) in `PLRMultiTaskRoleNet` and `PLRBreakoutMultiTaskNet`.
- **Senior q80 Cutoff:** Position-specific 80th-percentile match rating threshold computed over senior players (`Age > 23`: `DEF = 7.038`, `FWD = 7.097`, `MID = 7.107`) used to define the binary elite target for Model 3.
- **Usage-Blind Breakout Path:** Secondary Model 3 inference ensemble (`cat_impact` + `lgb_impact`) that excludes full-season usage columns (`start_rate_pct`, `minutes_per_appearance`) when evaluating short match video clips.
