# Chapter 6 — Real Engineering Case Studies & Blameless Postmortems

> **Status:** `Implemented & Regression-Tested` · Verified against commit `b63b4ae`  
> **Philosophy:** Following Google SRE blameless postmortem culture, every real bug encountered during development of New Galácticos is documented here as a permanent educational case study for students and engineers — showing **Symptom → Forensic Root Cause → Mathematical/Code Fix → Regression Test**.

---

## CASE-001: The `goals_assists_per90` Schema Misinterpretation

- **Severity:** High (Silent Statistical Corruption across 2,804+ Players)
- **Affected Files:** `backend/app/services/csv_repository.py`, `backend/app/services/gemini_lookup.py`
- **Symptom:** Numerous playmakers in the API Football pool showed `assists_p90 = 0.0` despite high key passes, while NextGen players fed into Models 1–3 had inflated `goals_assists_per90` values.
- **Forensic Root Cause:** Because the column was named `goals_assists_per90`, two adapter functions assumed it meant `goals + assists` and computed `assists = max(0, goals_assists_per90 - non_penalty_goals_per90)` when reading API FB, and `goals + assists` when adapting NextGen! Direct forensic inspection of `master_players_outfield_clean.csv` proved that **`2,804 / 7,033` rows had `goals_assists_per90 < non_penalty_goals_per90`** (e.g., Agustín Cardozo: `non_penalty_goals_per90 = 0.053`, `goals_assists_per90 = 0.026`). Why? Because API-Football's JSON schema nests assists under **`goals.assists`**, which flattens to `goals_assists`!
- **Fix:** Mapped `goals_assists_per90` directly to **pure assists per 90** across `_build_api_football_pool`, `catalog_row_to_report_data`, `row_to_ml_inputs`, and `gemini_lookup.py`.
- **Regression Test:** `test_goals_assists_and_playmaking_ratio_logic_fixes` in [`backend/tests/test_new_galacticos_api.py`](../backend/tests/test_new_galacticos_api.py).
- **Lesson for Students:** *Never infer a feature's mathematical meaning solely from its column name — always verify invariants (`a >= b`?) directly against the training CSV!*

---

## CASE-002: Homography Step-Jump Speed & Distance Inflation

- **Severity:** High (Unrealistic Physical Telemetry: `35.49 km/h` and `15.41 km/90`)
- **Affected Files:** `backend/app/services/pitch_calib.py`
- **Symptom:** On a 30-second Bundesliga broadcast clip (`08fd33_0.mp4`), a midfielder's calibrated telemetry reported an implausible `35.49 km/h` peak speed and `15.41 km/90` projected distance.
- **Forensic Root Cause:** Two compounding numerical errors:
  1. Forward-only optical-flow propagation drifted `0.3–0.5 m` between 0.5-second keypoint anchors, causing a sharp **step discontinuity** every time the next anchor reset $H$.
  2. Differentiating position across a single frame ($\Delta t = 1/15\text{ s}$) amplified both that step jump and `±0.16 m` keypoint noise by $15\times$!
- **Fix:**
  1. Implemented **Bidirectional Anchor Homography Blending** ($H_{\text{blend}}(t) = (1-\alpha)H_{\text{fwd}}(t) + \alpha H_{\text{bwd}}(t)$) inside every usable camera segment.
  2. Added 3-point centered median + `0.48 s` rolling mean smoothing, `0.04 m` stationary deadband on distance integration, and **0.28-second finite-chord velocity** with `98.5th` percentile peak speed.
- **Visual Proof:** See [Figure 6](figures/06_cv_homography_and_pitch_32kp.png) and [Figure 8](figures/08_kinematics_smoothing_and_events.png).

---

## CASE-003: Cross-Chunk Target Team Flip & Teammate-Counted Dribbles

- **Severity:** High (Inverted Pass/Turnover Attribution & Inflated Dribbles)
- **Affected Files:** `backend/app/services/cv_service.py`
- **Symptom:** After cross-chunk ReID stitching merged a re-acquired player in Chunk 2 (`#142 → #13`), completed passes to teammates were occasionally logged as opponent turnovers, and running near a teammate counted as a successful dribble!
- **Forensic Root Cause:**
  1. `lab_samples` still stored torso colors under raw pre-stitch ID `#142`, so `team_map.get(13, "home")` fell back blindly to `"home"` (wrong 50% of the time!).
  2. Goalkeepers and referees were included inside 2-team KMeans clustering, distorting the two outfield kit centroids.
  3. The dribble detector checked `grp_mid[grp_mid.track_id != eff_tid]` without filtering by `team_map[tid] != target_team`!
- **Fix:** Excluded `goalkeeper`/`referee` from 2-team KMeans; locked `target_team` by computing nearest KMeans centroid to `anchor_gallery.primary_desc["torso_lab"]` (surviving every stitch!); required actual **opponents** for dribble attempts and added failed-dribble detection on immediate opponent dispossession.
- **Regression Test:** `test_cv_team_lock_and_opponent_only_dribble` in [`backend/tests/test_new_galacticos_api.py`](../backend/tests/test_new_galacticos_api.py).

---

## CASE-004: Windows `WinError 5` File-Lock Contention During Live Polling

- **Severity:** Critical (Crashed Multi-Minute GPU Video Jobs Mid-Run on Windows 11)
- **Affected Files:** `backend/app/services/cv_worker.py`
- **Symptom:** While the GPU worker updated `status.json` every few seconds on a 5-minute match clip, concurrent `GET /api/jobs/{job_id}` polling from the frontend triggered `PermissionError: [WinError 5] Access is denied` during `os.replace()` on Windows NTFS.
- **Root Cause:** On Windows, atomic rename (`os.replace`) fails if another thread simultaneously holds a read handle on the destination file.
- **Fix:** Introduced a lock-free in-memory `self._status_cache` guarded by `threading.RLock` so UI polling reads directly from RAM with **zero disk contention**, backed by `_atomic_json_write()` with a 15-attempt backoff + direct-write fallback and graceful handling of transient `PermissionError` on non-terminal ticks.
- **Regression Test:** `test_windows_atomic_write_and_concurrent_job_polling` in [`backend/tests/test_new_galacticos_api.py`](../backend/tests/test_new_galacticos_api.py).

---

## CASE-005: Empty Arabic Normalization Returning Row #0 + Live LLM Key Mismatch

- **Severity:** High (AI Agent Replied With `Agustín Cardozo` to `"اهلا"` and Ignored Configured Live LLM)
- **Affected Files:** `backend/app/services/csv_repository.py`, `backend/app/services/conversational_agent.py`
- **Symptom:** Even with `nvidia/nemotron-3.5-super-vl-120b-a12b` configured as `Live LLM`, sending `"اهلا"` ("Hello") fell back to the Offline Engine and returned Agustín Cardozo's full scouting profile!
- **Forensic Root Cause (Two Bugs Simultaneously):**
  1. `conversational_agent.py` looked up `rt.get("model_name")`, whereas `settings.get_ai_runtime()` returns the key **`"model"`** — so `model_id` was always `""`, bypassing the live LLM!
  2. In `csv_repository.py::search()`, `normalize_text("اهلا")` stripped non-ASCII Arabic letters to `""`. Then `"" in cand` evaluated to **`True`** on every row, returning Row #0 (`Agustín Cardozo`)!
- **Fix:** Read `rt.get("model") or rt.get("model_name")`, return 0 rows when `q_clean` normalizes to `""`, and added a natural EN/AR greeting handler + tool-less live chat retry.

---

## CASE-006: `playmaking_to_shooting_ratio` Drift & `max_value_eur` Unknown-Price Leak

- **Severity:** Medium (Training-Serving Skew & False €0 Bargains)
- **Affected Files:** `backend/app/services/custom_eval.py`, `pitch-replay/scouting_features/feature_builder.py`, `backend/app/services/csv_repository.py`
- **Root Cause:**
  1. `master_players_outfield_clean.csv` defined `playmaking_to_shooting_ratio = passes_key / (shots_total + passes_key)` (`0.000000` median error), while `custom_eval.py` computed unbounded `pk / st` and `feature_builder.py` computed `pk / (st + 1)`.
  2. `csv_repository.py::search()` filtered `market_value_eur.fillna(0) <= max_value_eur`, treating players with unknown (`NaN`) valuations as `€0` bargains!
- **Fix:** Unified all adapters to exact `pk / (st + pk)` (returning `0.0` when both are `0`), and enforced `market_value_eur.notna() & (market_value_eur > 0) & (market_value_eur <= max_value_eur)`.
- **Regression Test:** `test_goals_assists_and_playmaking_ratio_logic_fixes` & `test_filtered_similarity_messi_in_egypt_and_explorer_filters`.

---

**Next Chapter →** [Chapter 7 — Hands-On Student Labs, API Reference, Licenses & Research Library](07-tutorials-api-reference-and-research.md)
