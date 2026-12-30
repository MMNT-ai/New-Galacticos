# Temporal Ball Models — All 15 Combinations (T1→T4) Report (2026-12-30)

Full `2^4 - 1 = 15` combinations of our 4 fine-tuned multi-frame models (`M1=WASB_s2`, `M2=V4_s2`, `M3=V3_s2`, `M4=V5_s1`) with 100% frame coverage and val-only threshold tuning across 3 held-out test sets (`test_croatia`, UNSEEN `test_08fd33` Bundesliga, UNSEEN `test_b3a112` AFC smoke/zoom):

| Best Tier | Combo | Models | `Macro F1` (3-test) | `Tactical F1` (`Cro+08fd`) | `Cro` | `08fd33` | `b3a112` | Est. GPU FPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Best T1** | `M1` | `WASB_s2` (`5.8 MB`) | `55.37%` | `72.80%` | `68.9%` (`18.2%` dead) | `76.7%` | `20.5%` | `~69 FPS` |
| **Best T2** 🎯 | **`M1+M3`** | `WASB_s2 + V3_s2` | `63.37%` | **`75.75%`** (#1 Tac!) | `67.4%` | **`84.1%`** (`95.4%` P!) | `38.6%` | `~32 FPS` |
| **Best T3** 🏆 | **`M1+M3+M4`** | `WASB_s2 + V3_s2 + V5_s1` | **`65.43%`** (#1 All!) | `75.20%` | `66.7%` | `83.7%` (`94.5%` P) | `45.9%` | `~19 FPS` |
| **T4 Quad** | `M1+M2+M3+M4` | All 4 | `63.93%` (#4) | `72.60%` | `64.7%` (`31.1%` dead) | `80.5%` | `46.6%` | `~13 FPS` |

Notable specialist winners:
- **Best on `test_croatia`:** `M1+M2+M4` (`70.8%` F1, `18.9% dead_fp`).
- **Best on smoky zoom `test_b3a112`:** `M3+M4` (`50.0%` F1).
- **Sharpest 3-way Tactical (`0.72px`):** `M1+M2+M3` (`64.47%` Macro, `75.65%` Tac, `68.5%` Cro, `82.8%` 08fd33).

Full 15-row table, visual observations, and video paths: `apps/backend/data/jobs/temporal_finetune_lab/combos_15_temporal/REPORT_COMBOS15.md`.
