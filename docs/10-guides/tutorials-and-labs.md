# Engineering Tutorials and Student Labs

These four reproducible exercises allow university students and onboarding engineers to inspect every major subsystem of New Galacticos hands-on.

---

## Lab 1: Boot the Stack and Verify Health Telemetry

1. Launch the backend and frontend following [../09-operations/local-development-and-config.md](../09-operations/local-development-and-config.md).
2. Query the health endpoint:

```powershell
Invoke-RestMethod http://127.0.0.1:8010/api/health | ConvertTo-Json -Depth 4
```

3. Confirm `models_loaded: true`, `api_football_count: 7033`, `nextgen_count: 17724`, and inspect the reported CUDA device string.

---

## Lab 2: Position-Aware vs Cross-Position Model 2 Similarity

Query players stylistically similar to Lionel Messi in the Egyptian Premier League under age 25:

```powershell
$body = @{
  player_name = "Lionel Messi"
  dataset = "all"
  country = "Egypt"
  max_age = 25
  same_position_only = $true
  limit = 5
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8010/api/players/similar `
  -ContentType "application/json" -Body $body
```

**Observation Exercise:** Change `same_position_only` to `$false` and re-run. Compare the returned positions and similarity scores. In `backend/app/services/ml_service.py`, trace how `same_position_only=True` queries the 43-D hybrid vector $\mathbf{z}_{\text{tac}}$ whereas `False` switches to the 32-D position-stripped $\mathbf{z}_{\text{pure}}$ embedding.

---

## Lab 3: Verifying Zero-Hallucination MNAR Feature Contracts

Run the scouting features contract test suite:

```powershell
& "W:\Football Project\ML Project\.venv\Scripts\python.exe" -m pytest `
  pitch-replay/tests/test_scouting_features.py -v
```

Open `pitch-replay/tests/test_scouting_features.py` and inspect `test_zero_denominator_and_bounded_pct_hygiene`. Verify why passing `shots_total=0` produces `shot_on_target_pct = None` instead of `0.0` or `inf`, and trace how `PositionGroupImputer` in `ML Project/src/preprocessing.py` imputes that value using the player's position-group training median.

---

## Lab 4: Inspecting Homography Blending and Regression Tests

Run the pitch calibration tests and full 25-test regression suite:

```powershell
& "W:\Football Project\ML Project\.venv\Scripts\python.exe" -m pytest `
  backend/tests/test_new_galacticos_api.py `
  pitch-replay/tests/test_scouting_features.py `
  pitch-replay/tests/extract/test_auto_pitch.py -v
```

Inspect `backend/app/services/pitch_calib.py` and compare `fit_homography()` (LOOCV `<= 2.8 m` gate) with `compute_chunk_metric_kinematics()` (3-point median, centered rolling mean, `0.04 m` stationary deadband, and `0.28 s` chord speed). Review `CASE-002` in [../11-governance/engineering-case-studies.md](../11-governance/engineering-case-studies.md) to see the measured impact on the 30-second Bundesliga clip `08fd33_0.mp4`.
