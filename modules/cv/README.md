# `modules/cv/` — Broadcast Computer Vision Pipeline

Organized step-by-step in pipeline order (single source of truth; `services/` contains only thin compatibility aliases):

| Stage | Folder / File | What It Does |
| :--- | :--- | :--- |
| **01** | `step_01_detection_of_football/` | `detector_ab.py` (YOLOv8 Football vs RF-DETR Nano A/B factory) & `hardware_profile.py` (adaptive GPU presets). |
| **02** | `step_02_tracking_and_reid/` | `reid/` (`descriptors`, `siglip` 5s anchor embedder, `stitcher` intra-chunk target persistence). |
| **03** | `step_03_pitch_homography_and_calibration/` | `pitch_calib.py` (32-keypoint DLT/RANSAC homography onto `105m × 68m` pitch). |
| **04** | `step_04_event_extraction_and_41_features/` | `pitch_replay/` (tracking engine, `scouting_features/` `INPUT_COLS_41` contract, and 5 unit tests). |
| **05** | `step_05_chunked_video_orchestration/` | `cv/` (`config`, `video_io`, `tracking`, `events`, `pipeline`, `tactical_2d` 5-layer 2D pitch + side-by-side renderer, `open_tracking` Zero-GPU Metrica/SkillCorner/offline demo importer) & `cv_worker.py` (background job queue). |
| **Guide** | `CV_Pipeline_Complete_Walkthrough.ipynb` | End-to-end interactive walkthrough notebook covering all 5 stages. |
