# Testing Strategy and Verified Execution Evidence

## 1. Verification Strategy

Quality assurance spans four layers:

1. **Backend API, Data Hygiene, ML, Agent, and CV Unit/Integration Suite (`backend/tests/test_new_galacticos_api.py`):** 17 tests using FastAPI `TestClient` verifying health/counts, dual-pool filtering, unknown-price exclusion, `goals_assists_per90` and `playmaking_to_shooting_ratio` regression invariants, filtered Model 2 similarity, local RAG + multi-player comparison, API key masking, spoofed `.mp4` rejection, Windows concurrent NTFS status polling, hardware profiles, 5-second SigLIP ReID stitching, cross-chunk team locking, opponent-only dribbles, and end-to-end chunked CV normalization.
2. **41-Feature Contract and Tracking Event Tests (`pitch-replay/tests/test_scouting_features.py`):** 5 tests validating zero-denominator MNAR preservation, strict `[0, 100]` percentage bounds, heuristic pass/shot/tackle extraction, VLM graceful fallback, and CLI execution.
3. **Automatic Pitch Calibration Tests (`pitch-replay/tests/extract/test_auto_pitch.py`):** 3 tests verifying synthetic 32-keypoint homography fitting, symmetric coordinate smoothing, and missing-dependency error handling.
4. **Frontend Type Checking and Production Build (`cd frontend && npm run build`):** Verifies TypeScript 5.8 strict types and Next.js 15 App Router static/dynamic route compilation across all pages.

### Known Testing Gaps (`Unknown` / `Not executed`)
- Automated browser end-to-end UI tests (Playwright/Cypress) and React component unit tests (Jest/Vitest) are not yet present in `frontend/`.
- Code coverage percentage (`pytest-cov`) was not measured in this run (`Unknown`; not fabricated).
- Live third-party LLM provider calls and live ESPN Soccer HTTP endpoints are excluded from deterministic CI runs to avoid external network flakiness and quota charges.

---

## 2. Verified Test Execution Record (`2026-12-17`)

### Command Executed
```powershell
& "W:\Football Project\ML Project\.venv\Scripts\python.exe" -m pytest `
  backend/tests/test_new_galacticos_api.py `
  pitch-replay/tests/test_scouting_features.py `
  pitch-replay/tests/extract/test_auto_pitch.py -v --tb=short
```

### Runtime Environment
- **OS / Python:** `win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0`
- **Result Summary:** **`25 passed, 17 warnings in 102.60s (0:01:42)`**

### Complete Passed Test Inventory (25/25)

| # | Suite | Test Function | Outcome |
|---:|---|---|---|
| 1 | `backend/tests/test_new_galacticos_api.py` | `test_health_and_counts` | `PASSED` |
| 2 | `backend/tests/test_new_galacticos_api.py` | `test_search_age_value_filters_and_report_extras` | `PASSED` |
| 3 | `backend/tests/test_new_galacticos_api.py` | `test_budget_xi_analyst_and_ask_guard` | `PASSED` |
| 4 | `backend/tests/test_new_galacticos_api.py` | `test_twins_clickable_and_stats_resolved` | `PASSED` |
| 5 | `backend/tests/test_new_galacticos_api.py` | `test_ai_config_masking_autodetect_and_spoofed_upload` | `PASSED` |
| 6 | `backend/tests/test_new_galacticos_api.py` | `test_chunk_event_aggregation_and_41_feature_normalization` | `PASSED` |
| 7 | `backend/tests/test_new_galacticos_api.py` | `test_chunked_video_pipeline_end_to_end` | `PASSED` |
| 8 | `backend/tests/test_new_galacticos_api.py` | `test_windows_atomic_write_and_concurrent_job_polling` | `PASSED` |
| 9 | `backend/tests/test_new_galacticos_api.py` | `test_live_ai_models_discovery_endpoint` | `PASSED` |
| 10 | `backend/tests/test_new_galacticos_api.py` | `test_custom_player_manual_and_csv_evaluation` | `PASSED` |
| 11 | `backend/tests/test_new_galacticos_api.py` | `test_hardware_profile_api_and_reid_reacquisition` | `PASSED` |
| 12 | `backend/tests/test_new_galacticos_api.py` | `test_intra_chunk_stitching_5s_siglip_and_target_only_overlay` | `PASSED` |
| 13 | `backend/tests/test_new_galacticos_api.py` | `test_frame0_occlusion_clean_ball_and_roboflow32` | `PASSED` |
| 14 | `backend/tests/test_new_galacticos_api.py` | `test_goals_assists_and_playmaking_ratio_logic_fixes` | `PASSED` |
| 15 | `backend/tests/test_new_galacticos_api.py` | `test_filtered_similarity_messi_in_egypt_and_explorer_filters` | `PASSED` |
| 16 | `backend/tests/test_new_galacticos_api.py` | `test_conversational_agent_rag_and_compare` | `PASSED` |
| 17 | `backend/tests/test_new_galacticos_api.py` | `test_cv_team_lock_and_opponent_only_dribble` | `PASSED` |
| 18 | `pitch-replay/tests/test_scouting_features.py` | `test_offline_synthetic_demo_end_to_end` | `PASSED` |
| 19 | `pitch-replay/tests/test_scouting_features.py` | `test_zero_denominator_and_bounded_pct_hygiene` | `PASSED` |
| 20 | `pitch-replay/tests/test_scouting_features.py` | `test_heuristic_tracking_events_on_action_sequences` | `PASSED` |
| 21 | `pitch-replay/tests/test_scouting_features.py` | `test_vlm_enricher_graceful_fallback` | `PASSED` |
| 22 | `pitch-replay/tests/test_scouting_features.py` | `test_cli_with_csv_clip_and_synthetic` | `PASSED` |
| 23 | `pitch-replay/tests/extract/test_auto_pitch.py` | `test_auto_pitch_missing_ultralytics_message` | `PASSED` |
| 24 | `pitch-replay/tests/extract/test_auto_pitch.py` | `test_auto_pitch_fit_from_fake_keypoints` | `PASSED` |
| 25 | `pitch-replay/tests/extract/test_auto_pitch.py` | `test_auto_pitch_smoothing_uses_original_symmetric_samples` | `PASSED` |

### Observed Warnings (Reported Honestly)
1. **16 `InconsistentVersionWarning` entries (`scikit-learn`):** Serialized preprocessing estimators in `ML Project/artifacts/` were pickled with `scikit-learn 1.9.0` and loaded in `1.9.1`. All numerical assertions passed; tracked under `RSK-02`.
2. **1 `FutureWarning` (`supervision`):** `cv_service.py:438` invokes `sv.ByteTrack`, deprecated since `supervision 0.28.0` and scheduled for removal in `0.31.0`; tracked under `RSK-03`.
