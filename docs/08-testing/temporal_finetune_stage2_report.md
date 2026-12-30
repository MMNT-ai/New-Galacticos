# Temporal Ball Models — Stage-2 Multi-Match + OHEM + Fusion Report (2026-12-29)

Stage-2 fine-tuned the top 3 Stage-1 temporal checkpoints (`WASB_HRNet`, `TrackNetV4` with `sigma=2.0`, `TrackNetV3` 8f+bg) on `3,172` multi-match consensus POS frames (`Croatia normal` + `Croatia 60:00–65:00 half-shadow` + `Match B f9e3a1`) with `512` OHEM hard negatives (`w=0.85`), then evaluated single vs heatmap-fused models (`Fused_3way = 0.34*WASB_s2 + 0.33*V4_s2 + 0.33*V3_s2`, `th=0.35` tuned on `val`) on 3 held-out test sets:

| Model | `test_croatia` (`F1@10` / `@6` / `err` / `dead_fp`) | UNSEEN `test_08fd33` Bundesliga (`F1@10` / `P` / `R` / `err`) | UNSEEN `test_b3a112` AFC Smoke (`F1@10` / `P` / `R`) |
|---|---|---|---|
| `WASB_s1` | `62.7%` / `62.7%` / `0.83px` / `35.1%` | `61.5%` / `65.0%` / `58.4%` / `0.89px` | `16.0%` / `21.3%` / `12.8%` |
| `V4_s1` | `60.7%` / `49.4%` / `3.16px` / `20.3%` | `60.3%` / `70.6%` / `52.6%` / `2.23px` | `3.9%` / `8.3%` / `2.6%` |
| **`WASB_s2`** (`5.8 MB`) | **`66.9%`** / **`66.9%`** / **`0.69px`** / `23.0%` | **`76.7%`** / `89.3%` / `67.2%` / `0.89px` | `24.0%` / `31.9%` / `19.2%` |
| **`V4_s2`** (`sigma=2.0`) | `66.2%` / `65.4%` / `0.88px` / **`19.6%`** | `68.1%` / `84.8%` / `56.9%` / `0.77px` | `20.2%` / `47.6%` / `12.8%` |
| `V3_s2` (`8f+bg`) | `58.2%` / `57.5%` / `1.01px` / `30.3%` | `71.8%` / `76.1%` / `67.9%` / `0.74px` | `26.9%` / `26.6%` / `27.3%` |
| **`Fused_3way`** 🏆 | **`68.5%`** / **`68.5%`** / `0.83px` / `26.2%` | **`83.9%`** / **`94.3%`** / **`75.6%`** / **`0.73px`** | **`40.3%`** / **`50.0%`** / **`33.8%`** |

Key takeaways:
- **Massive cross-match tactical-cam generalization:** On 100% unseen Bundesliga 1080p (`test_08fd33`), `WASB_s2` jumped `+15.2` F1 pts (`61.5% → 76.7%`) and **`Fused_3way` reached `83.9%` F1 (`94.3%` Precision, `0.73px` error, `0.0%` dead-ball FP)**.
- **OHEM & `sigma=2.0` both delivered:** `WASB_s2` dropped Croatia `dead_fp` from `35.1% → 23.0%`; `V4_s2` cut localization error `3.6×` (`3.16px → 0.88px`) and jumped `+16.0` pts on `F1@6px` (`49.4% → 65.4%`).
- **Honest domain boundary:** Broadcast-zoom smoky footage (`test_b3a112`) jumped `+24.3` pts (`16.0% → 40.3%` under `Fused_3way`), showing broadcast-zoom training data (`SoccerNet-Tracking`) is needed if close broadcast clips are a primary target.

Full report & video links: `apps/backend/data/jobs/temporal_finetune_lab/REPORT_STAGE2.md`.
