# Model & Data Provenance — New Galácticos CV & ML Stack

Last Audited: 2026-12-16

> [!IMPORTANT]
> Commercial deployment requires separating permissive **Apache-2.0 / MIT / CC-BY-4.0** components from **AGPL-3.0** components. Do not ship a closed-source paid SaaS running AGPL-3.0 weights/packages without either purchasing the vendor Enterprise license or replacing AGPL components with the Apache-2.0 equivalents documented below.

---

## 1. Active Computer Vision Models & Checkpoints

| Component | Artifact / Model ID | Source Repository / Origin | License | Commercial SaaS Status | Notes |
|---|---|---|---|---|---|
| **Default Player / Ball Detector** | `RFDETRNano` (`rf-detr-nano.pth`) | `https://github.com/roboflow/rf-detr` | **Apache-2.0** (Nano, Small, Medium, Large) | **Permissive (Safe)** | Currently COCO pretrained; fine-tune on CC-BY-4.0 football boxes to remove crowd false positives (`25.4 -> 22.0`). |
| **A/B Football Player Detector** | `backend/data/models/football-player-detection.pt` | `https://github.com/roboflow/sports` (`ultralytics`) | **AGPL-3.0** / Ultralytics Enterprise | **Requires Ultralytics Enterprise License** if closed-source SaaS | 4 classes: `ball`, `goalkeeper`, `player`, `referee`. |
| **A/B Specialist Ball Detector** | `backend/data/models/football-ball-detection.pt` | `https://github.com/roboflow/sports` (`ultralytics`) | **AGPL-3.0** / Ultralytics Enterprise | **Requires Enterprise License** if closed-source SaaS | 1 class: `ball` (960px inference). |
| **Auto Pitch 32-Keypoint Detector** | `backend/data/models/football-pitch-detection.pt` | `https://github.com/roboflow/sports` (`ultralytics` pose `[32, 3]`) | **AGPL-3.0** / Ultralytics Enterprise | **Requires Enterprise License** if closed-source SaaS | Aligned with `ROBOFLOW_PITCH_KEYPOINTS_32` (`1.278m` median error on `08fd33_0.mp4`). Underlying `football-field-detection` dataset is **CC BY 4.0** — can retrain Apache-2.0 keypoint model cleanly. |
| **MOT Tracker** | `supervision.ByteTrack` + Pitch-Masked Flow CMC | `https://github.com/roboflow/supervision` | **MIT** | **Permissive (Safe)** | `ByteTrack` deprecated in `supervision>=0.28`, pinned `<0.31.0`. |
| **Visual ReID & 5s Guard** | `google/siglip-base-patch16-224` (vision-only FP16 at `data/models/siglip_vision_fp16/model.safetensors`, `177.2 MB`) | HuggingFace `google/siglip-base-patch16-224` via `transformers` | **Apache-2.0** | **Permissive (Safe)** | Paired with 5-Zone LAB/HSV descriptor (`+0.179` same-kit teammate margin vs `-0.015` SigLIP alone). |
| **Video / Audio Transcode** | `imageio-ffmpeg` (`ffmpeg`) | LGPL/GPL build dependent | Verify static binary flags | Standard offline CLI tool | H.264 `libx264` uses GPL unless switched to NVENC/OpenH264 for commercial distribution. |

---

## 2. Candidate Training Datasets (Licensing Check)

| Dataset | Task | License / Access | Permitted Commercial Use |
|---|---|---|---|
| **Roboflow Universe `football-players-detection` / `football-ball-detection` / `football-field-detection`** | Player/GK/Ref/Ball boxes + 32 pitch keypoints | **CC BY 4.0** | **YES** (with attribution; ideal for fine-tuning Apache-2.0 `RF-DETR`). |
| **SoccerNet `sn-tracking` / `sn-reid` / `sn-calibration`** | Benchmarks & evaluation | **Research / Mixed (check per edition)** | Do not redistribute footage or deploy commercially without verifying individual match/dataset grants. |
| **SoccerNet 2026 Player-Centric BAS / `FOOTPASS`** | Event + actor spotting (`TAAD`) | **NDA-Gated** | **NO** commercial use without explicit separate license. |

---

## 3. Downstream 41-Column ML Artifacts (Preserved Unchanged)

- Models 1–3 (`tactical_role_classifier`, `playing_style_matching`, `u23_breakout_detector`) in `ML Project/artifacts/` and `INPUT_COLS_41` / `ML_INPUT_COLUMNS_41` schema in `pitch-replay/scouting_features/contracts.py` remain strictly untouched.
