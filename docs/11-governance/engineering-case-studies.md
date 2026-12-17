# Engineering Case Studies and Production Postmortems

Six verified production defects discovered and resolved during development of New Galacticos v2.0 are documented below as engineering case studies, each linked to its regression test.

---

## CASE-001: Semantic Misinterpretation of `goals_assists_per90`

- **Severity:** High (affected 2,804+ player records)
- **Files:** `backend/app/services/csv_repository.py`, `backend/app/services/gemini_lookup.py`
- **Symptom:** Several playmakers in the API-Football pool displayed `assists_p90 = 0.0` despite high key passes, while NextGen records passed into Models 1-3 carried inflated `goals_assists_per90` values.
- **Root Cause:** Because the column name contained both `goals` and `assists`, two adapter paths assumed it represented `goals + assists` and subtracted `non_penalty_goals_per90` when reading API-Football (and summed goals + assists when adapting NextGen). Direct inspection of `master_players_outfield_clean.csv` showed `2,804 / 7,033` rows satisfied `goals_assists_per90 < non_penalty_goals_per90` (for example, Agustin Cardozo: `non_penalty_goals_per90 = 0.053`, `goals_assists_per90 = 0.026`). API-Football nests assists under `goals.assists`, which flattened to `goals_assists_per90`.
- **Resolution:** Unified all adapters (`_build_api_football_pool`, `catalog_row_to_report_data`, `row_to_ml_inputs`, `gemini_lookup.py`) to map `goals_assists_per90` strictly to pure assists per 90.
- **Regression Test:** `test_goals_assists_and_playmaking_ratio_logic_fixes` (`backend/tests/test_new_galacticos_api.py`).

---

## CASE-002: Homography Anchor Step-Jumps and Speed Inflation

- **Severity:** High (implausible physical telemetry: `35.49 km/h` and `15.41 km/90`)
- **Files:** `backend/app/services/pitch_calib.py`
- **Symptom:** On the 30-second Bundesliga broadcast clip (`08fd33_0.mp4`), calibrated physical telemetry reported an exaggerated peak sprint speed of `35.49 km/h` and projected `15.41 km/90`.
- **Root Cause:** Forward-only optical-flow homography propagation drifted `0.3-0.5 m` between 0.5-second keypoint anchors, creating an instantaneous step jump at every anchor reset. Differentiating projected position across a single frame ($\Delta t = 1/15\text{ s}$) amplified both the step jump and $\pm 0.16\text{ m}$ keypoint jitter by $15\times$.
- **Resolution:** Implemented bidirectional anchor homography blending ($H_{\text{blend}}(t) = (1-\alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)$ normalized by its $(3,3)$ entry), 3-point median + `0.48 s` rolling mean filtering inside continuous visible runs, a `0.04 m` stationary distance deadband, and `0.28 s` finite-chord velocity with 98.5th-percentile peak speed. Verified output on the same clip stabilized at `27.9 km/h` (see Figure 6.6).

---

## CASE-003: Cross-Chunk Target Team Flip and Teammate-Counted Dribbles

- **Severity:** High (inverted pass/turnover attribution and inflated dribble counts)
- **Files:** `backend/app/services/cv_service.py`
- **Symptom:** After cross-chunk ReID stitched a re-acquired player ID in Chunk 2 (`#142 -> #13`), completed passes to teammates occasionally logged as opponent turnovers, and carrying the ball past a teammate registered as a dribble.
- **Root Cause:** (1) `lab_samples` remained indexed under pre-stitch ID `#142`, causing `team_map.get(13, "home")` to fall back blindly to `"home"`. (2) Goalkeepers and referees were included inside 2-team KMeans jersey clustering, skewing cluster centroids. (3) Dribble detection checked `track_id != eff_tid` without requiring `team_map[tid] != target_team`.
- **Resolution:** Excluded `goalkeeper` and `referee` detections from 2-team KMeans, locked `target_team` directly against `anchor_gallery.primary_desc["torso_lab"]` across chunks, restricted dribble checks strictly to opposing players, and added failed-dribble attribution upon immediate dispossession (`<= 0.45 s`).
- **Regression Test:** `test_cv_team_lock_and_opponent_only_dribble`.

---

## CASE-004: Windows NTFS `WinError 5` File-Lock Contention

- **Severity:** Critical (aborted multi-minute GPU video jobs mid-run on Windows 11)
- **Files:** `backend/app/services/cv_worker.py`
- **Symptom:** While the GPU worker updated `status.json` during a 5-minute video run, concurrent `GET /api/jobs/{job_id}` polling raised `PermissionError: [WinError 5] Access is denied` inside `os.replace()`.
- **Root Cause:** On Windows NTFS, atomic file replacement fails when another thread simultaneously holds a read handle on the destination file.
- **Resolution:** Added an in-memory `self._status_cache` guarded by `threading.RLock` serving polling requests from RAM, backed by a 15-attempt backoff + direct-write fallback in `_atomic_json_write()`.
- **Regression Test:** `test_windows_atomic_write_and_concurrent_job_polling`.

---

## CASE-005: Empty Arabic Normalization Matching Row #0 and Runtime Model Key Mismatch

- **Severity:** High (AI Agent ignored active Live LLM and returned Agustin Cardozo for `"اهلا"`)
- **Files:** `backend/app/services/csv_repository.py`, `backend/app/services/conversational_agent.py`
- **Symptom:** Sending an Arabic greeting (`"اهلا"`) while an NVIDIA NIM model was configured fell back to the offline engine and returned Agustin Cardozo's full scouting profile.
- **Root Cause:** Two concurrent defects: (1) `conversational_agent.py` read `rt.get("model_name")` whereas `settings.get_ai_runtime()` returned `"model"`, leaving `model_id` empty and skipping Live LLM execution; (2) `normalize_text("اهلا")` stripped non-ASCII characters to `""`, causing `"" in cand` to match row `#0` (`Agustin Cardozo`).
- **Resolution:** Read `rt.get("model") or rt.get("model_name")`, return zero matches when `q_clean` normalizes to `""`, and added an explicit EN/AR greeting handler plus tool-less live chat retry.

---

## CASE-006: `playmaking_to_shooting_ratio` Formula Drift and Unknown-Valuation Leak

- **Severity:** Medium (training-serving skew and false EUR 0 bargains)
- **Files:** `backend/app/services/custom_eval.py`, `pitch-replay/scouting_features/feature_builder.py`, `backend/app/services/csv_repository.py`
- **Root Cause:** `master_players_outfield_clean.csv` defined `playmaking_to_shooting_ratio = passes_key / (shots_total + passes_key)`, whereas `custom_eval.py` computed `pk / st` and `feature_builder.py` computed `pk / (st + 1)`. Separately, `csv_repository.py::search()` applied `market_value_eur.fillna(0) <= max_value_eur`, exposing unvalued (`NaN`) players as EUR 0 bargains.
- **Resolution:** Unified all feature builders to exact `pk / (st + pk)` (`0.0` when both are zero) and enforced `market_value_eur.notna() & (market_value_eur > 0) & (market_value_eur <= max_value_eur)`.
- **Regression Tests:** `test_goals_assists_and_playmaking_ratio_logic_fixes`, `test_filtered_similarity_messi_in_egypt_and_explorer_filters`.
