# Engineering Case Studies and Production Postmortems

Six verified production failures encountered while building New Galacticos are recorded below. Rather than summarizing fixes in hindsight, each postmortem begins where our assumptions broke, documents hypotheses we tested and discarded, and leaves an explicit residual limit and automated regression test.

---

## CASE-001: Semantic Misinterpretation of `goals_assists_per90`

During end-to-end validation against European league leaders, several elite creators displayed `assists_p90 = 0.0` in the explorer while their NextGen twin lookups returned inflated playmaking scores (`2,804+` rows affected across `csv_repository.py` and `gemini_lookup.py`).

Our initial suspicion was a stale NextGen column rename or an accidental `.fillna(0.0)` transform in React. Both turned out false. Inspecting raw rows in `ML Project/Data/master_players_outfield_clean.csv` revealed that `2,804 / 7,033` rows satisfied `goals_assists_per90 < non_penalty_goals_per90`—for example, Agustin Cardozo held `non_penalty_goals_per90 = 0.053` alongside `goals_assists_per90 = 0.026`. That mathematical impossibility (`goals + assists < non_penalty_goals`) proved that API-Football's nested `goals.assists` key flattened into the misleading string `goals_assists_per90`, which actually stores **pure assists per 90**. Two downstream adapters had trusted the column name blindly, subtracting `non_penalty_goals_per90` when reading API-Football and adding `goals + assists` when adapting NextGen.

Unified all ingestion adapters (`_build_api_football_pool`, `catalog_row_to_report_data`, `row_to_ml_inputs`, `gemini_lookup.py`) to map `goals_assists_per90` strictly to pure assists per 90. **Transferable Lesson:** Whenever upstream JSON flattens nested keys into ambiguous column names, assert sign and subset invariants (`assists <= goal_contributions`) automatically instead of trusting column names. Verified by `test_goals_assists_and_playmaking_ratio_logic_fixes` (`backend/tests/test_new_galacticos_api.py`).

---

## CASE-002: Homography Anchor Step-Jumps and Speed Inflation

On the calibrated 30-second Bundesliga broadcast clip (`08fd33_0.mp4`), physical telemetry reported an improbable peak sprint of `35.49 km/h` and extrapolated `15.41 km/90` for a central midfielder. At first glance we suspected a miscalibrated homography file (`build/cal_08fd33.json`), yet manual inspection of pitch lines showed keypoint reprojections matching within tens of centimetres.

Plot inspection (`fig04_pitch_homography_blending.png`) isolated the real trigger: forward-only optical-flow homography propagation drifted `0.3–0.5 m` between `0.5 s` YOLO keypoint anchors, creating a discontinuous instantaneous jump every time a fresh anchor corrected the matrix. Differentiating across a single `1/15 s` frame amplified that boundary reset plus `+/-0.16 m` keypoint noise by `15x` (`~35 km/h`).

Replacing one-way propagation with bidirectional anchor blending ($H_{\text{blend}}(t) = (1-\alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)$ inside `backend/app/services/pitch_calib.py`, strictly bounded by `max_loocv_m = 2.8 m`), followed by a 3-point median filter, `0.48 s` rolling smoothing, `0.04 m` stationary deadband, and `0.28 s` finite-chord velocity (98.5th percentile) brought peak speed on the same clip down to `27.9 km/h`. **Residual Limit:** Rapid broadcast whip-pans lacking 4 visible keypoints for `> 1.25 s` drop out of continuous speed tracking rather than guessing extrapolated motion.

---

## CASE-003: Cross-Chunk Target Team Flip and Teammate-Counted Dribbles

When stitching a target track across `60 s` chunks in `backend/app/services/cv_service.py` (say `#142 -> #13` after occlusion), completed passes to teammates sporadically logged as turnovers and running past a teammate registered as a completed dribble.

We traced the defect to three coupled assumptions: (1) `lab_samples` remained keyed under pre-stitch ID `#142`, forcing `team_map.get(13, "home")` to fall back blindly; (2) `goalkeeper` and `referee` crops sat inside 2-team CIELAB KMeans clustering, skewing jersey centroids toward referee black or neon keeper kits; and (3) dribble logic checked `track_id != eff_tid` without confirming opposing team membership. Excluding non-outfield classes from KMeans, locking `target_team` directly from `anchor_gallery.primary_desc["torso_lab"]`, and restricting dribble checks to opponent IDs resolved both inversion modes. Verified by `test_cv_team_lock_and_opponent_only_dribble`.

---

## CASE-004: Windows NTFS `WinError 5` File-Lock Contention

Long 5-minute GPU analysis jobs repeatedly crashed mid-run on Windows 11 inside `backend/app/services/cv_worker.py` with `PermissionError: [WinError 5] Access is denied` during `os.replace()`. Concurrent `GET /api/jobs/{job_id}` polling from Next.js opened `status.json` for reading on Windows NTFS at the exact millisecond the GPU worker attempted an atomic rename over it. Rather than throttling UI responsiveness, we introduced an in-memory `self._status_cache` protected by `threading.RLock` so polling serves from RAM while `_atomic_json_write()` retries with backoff and direct-write fallback. Verified by `test_windows_atomic_write_and_concurrent_job_polling`.

---

## CASE-005: Empty Arabic Normalization Matching Row `#0` and Key Mismatch

Sending the simple greeting `"اهلا"` in `/agent` while an NVIDIA NIM reasoning key was active bypassed the LLM entirely and answered with Agustin Cardozo's full Argentinian league scouting report.

Two independent defects collided at runtime: `conversational_agent.py` looked up `rt.get("model_name")` whereas `config.py::get_ai_runtime()` exposed `"model"`, causing the router to conclude no model was configured; fallback search then passed `"اهلا"` into `normalize_text()`, which stripped non-ASCII characters down to `""`, making `"" in cand` evaluate `True` on row `#0` (`Agustin Cardozo`). Reading `rt.get("model") or rt.get("model_name")`, guarding empty normalized strings, and adding an explicit EN/AR conversational greeting path eliminated the phantom profile response.

---

## CASE-006: Ratio Formula Drift and Unknown-Valuation Bargain Leaks

Inspection of `backend/app/services/custom_eval.py` and `pitch-replay/scouting_features/feature_builder.py` caught inconsistent `playmaking_to_shooting_ratio` formulas (`pk / st` and `pk / (st + 1)`) versus `master_players_outfield_clean.csv`'s true `pk / (st + pk)` definition, alongside a `csv_repository.py` budget filter (`market_value_eur.fillna(0) <= max_value_eur`) that presented unvalued `NaN` superstars as `EUR 0` bargains. Both adapters were unified to exact `pk / (st + pk)` (`0.0` when zero) and strict `market_value_eur.notna() & (market_value_eur > 0)` filtering, enforced by `test_goals_assists_and_playmaking_ratio_logic_fixes` and `test_filtered_similarity_messi_in_egypt_and_explorer_filters`.
