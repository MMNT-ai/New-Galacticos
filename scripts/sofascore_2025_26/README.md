# Sofascore 2025/26 — 41-feature dataset

Same 36 training leagues, full 2025/26 season (split leagues `25/26`,
calendar leagues `2025`, Liga MX = Apertura 2025 + Clausura 2026 summed),
DEF/MID/FWD only, >=450 minutes, exact `INPUT_COLS_41` order/formulas.

## Run (PowerShell)
```powershell
cd "W:\Football Project\scripts\sofascore_2025_26"
pip install playwright pandas
playwright install chromium
python .\collect_sofascore.py --leagues epl   # smoke test first
python .\collect_sofascore.py                 # all 36 leagues
```
A Chromium window opens on sofascore.com and stays open while collecting.
Everything is cached in `cache\`; if it stops (403/429, network), rerun the
same command and it resumes. Do not delete `cache\` between runs.

## Outputs (`output\`)
- `sofascore_features_2025_26.csv` — IDs + optional cols + the 41 columns
- `sofascore_raw_2025_26.csv` — raw counts, all positions/minutes (audit)
- `coverage_report.md` — per-league rows, height/weight/DOB coverage, failures

## Known limits
- Sofascore detailed league tables are Pro-locked in the UI; this collector
  reads the site's own JSON data route from the browser. If Sofascore
  refuses a field/league it stops that league and reports it in the
  coverage report instead of inventing numbers.
- Weight is rarely on Sofascore profiles, so `weight_kg`/`bmi_proxy` may be
  mostly NaN (imputer handles it; coverage % is in the report).
- `age_exact` is exact age on 2026-01-01; `date_of_birth` is included so it
  can be recomputed for any reference date.
- Team-share denominators include goalkeepers and <450-minute players.
- Percentages with a zero denominator are NaN (except
  `playmaking_to_shooting_ratio` = 0.0), matching the training schema.
