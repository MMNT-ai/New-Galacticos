# Temporal Ball Models Transfer Learning Report (2026-12-28)

Summary of the 4-model transfer-learning comparison run inside `apps/backend/data/jobs/temporal_finetune_lab/` (RTX 3050 6GB, FP16 AMP, 8 epochs each, `Croatia 1-1 Czechia` `512x288 @ 5fps` with strict 10s-buffered temporal splits and SoftTeacher ignore-mask loss).

| Model | Size | Seq | BEFORE `F1@10px` | AFTER `F1@10px` | Gain | `F1@6px` | `all_F1` | `P` / `R` | `mean_err` | `dead_fp` | `FPS` |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`WASB_HRNet`** | `5.8 MB` | 3f | `3.0%` | **`62.7%`** | **`+59.7`** | **`62.7%`** | `40.3%` | `55.9%` / **`71.4%`** | **`0.83px`** | `35.1%` | **`69.5`** |
| **`TrackNetV4`** | `43.3 MB` | 3f | `20.3%` | **`60.7%`** | `+40.4` | `49.4%` | **`45.3%`** | **`60.4%`** / `60.9%` | `3.16px` | **`20.3%`** | `46.0` |
| **`TrackNetV3`**\* | `43.3 MB` | 8f+bg | `16.2%` | `56.8%` | `+40.6` | `56.1%` | `39.5%` | `55.8%` / `57.9%` | `1.03px` | `24.8%` | `60.0` |
| **`TrackNetV5`** | `43.7 MB` | 3f | **`27.9%`** | `55.4%` | `+27.5` | `51.2%` | `35.9%` | `51.3%` / `60.2%` | `2.29px` | `29.7%` | `45.8` |

*\*`TrackNetV3` evaluated `744/750` held-out test frames (`93 x 8`).*

Key conclusions:
- Fine-tuning on tactical-cam soccer frames with an ignore mask for ambiguous single-detector frames drove massive gains across every temporal architecture (`+27.5` to `+59.7` F1 pts).
- `WASB_HRNet` won on accuracy (`0.83px`), recall (`71.4%`), `@6px F1` (`62.7%`), speed (`69.5 FPS`), and size (`5.8 MB`), while `TrackNetV4` won on dead-ball/injury-stoppage rejection (`20.3% dead_fp`, `13/13` sampled stoppage frames clean).
- Visual audit confirmed real balls were present on several frames labeled `AMB`/`DEAD` (`32:31`, `33:07`, `33:11`, `33:23`).
- Caveat: trained on one match at `5 fps` with pseudo-labels; multi-match `25 fps` data (`SoccerTrack-v2`, `Soccana_player_ball_detection_v1`, `SoccerNet-v3D`/`ISSIA-3D`, `sn-tracking`, Roboflow Universe sets) plus cross-match testing are required before promoting to production `modules/cv/`.

Full details, visual breakdown, dataset links, and artifact paths: `apps/backend/data/jobs/temporal_finetune_lab/REPORT.md`.
