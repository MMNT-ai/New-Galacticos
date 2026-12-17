# Requirements Traceability Matrix

Every requirement in [requirements-specification.md](requirements-specification.md) maps to concrete source modules, API endpoints, and verified automated test functions executed on `2026-12-17`.

| Req ID | Implementing Module(s) | API Route / UI Route | Verified Test Case(s) | Status |
|---|---|---|---|---|
| `FR-01` | `backend/app/services/csv_repository.py`, `frontend/src/app/players/page.tsx` | `GET /api/players/search`, `GET /api/players/filters`, `/players` | `test_search_age_value_filters_and_report_extras`, `test_filtered_similarity_messi_in_egypt_and_explorer_filters` | `Verified` |
| `FR-02` | `backend/app/services/csv_repository.py` | `GET /api/players/search` | `test_filtered_similarity_messi_in_egypt_and_explorer_filters` | `Verified` |
| `FR-03` | `backend/app/services/ml_service.py`, `backend/app/services/csv_repository.py` | `POST /api/players/similar`, `GET /api/players/{id}/similar` | `test_filtered_similarity_messi_in_egypt_and_explorer_filters`, `test_twins_clickable_and_stats_resolved` | `Verified` |
| `FR-04` | `backend/app/services/scouting_extras.py`, `frontend/src/components/HeadToHeadCompare.tsx` | `POST /api/players/compare`, `GET /api/scout/budget-xi` | `test_budget_xi_analyst_and_ask_guard`, `test_conversational_agent_rag_and_compare` | `Verified` |
| `FR-05` | `backend/app/services/ml_service.py`, `ML Project/src/inference.py` | `GET /api/players/{player_id}`, `/players/[playerId]` | `test_health_and_counts`, `test_goals_assists_and_playmaking_ratio_logic_fixes` | `Verified` |
| `FR-06` | `backend/app/services/custom_eval.py`, `frontend/src/app/studio/page.tsx` | `POST /api/custom/evaluate`, `POST /api/custom/upload-csv`, `/studio` | `test_custom_player_manual_and_csv_evaluation` | `Verified` |
| `FR-07` | `backend/app/services/espn_soccer.py`, `backend/app/services/gemini_lookup.py` | `POST /api/lookup/gemini` | `test_ai_config_masking_autodetect_and_spoofed_upload` (partial; live ESPN HTTP not mocked in CI) | `Partial` |
| `FR-08` | `backend/app/services/cv_worker.py`, `frontend/src/app/analyze/page.tsx` | `POST /api/video/analyze-upload`, `POST /api/jobs/{id}/select-track` | `test_chunked_video_pipeline_end_to_end` | `Verified` |
| `FR-09` | `backend/app/services/cv_service.py`, `pitch_calib.py`, `target_reid.py`, `detector_ab.py` | `PUT /api/settings/hardware`, `POST /api/video/ab-benchmark` | `test_hardware_profile_api_and_reid_reacquisition`, `test_intra_chunk_stitching_5s_siglip_and_target_only_overlay`, `test_frame0_occlusion_clean_ball_and_roboflow32`, `test_cv_team_lock_and_opponent_only_dribble`, `test_auto_pitch_fit_from_fake_keypoints` | `Verified` |
| `FR-10` | `pitch-replay/scouting_features/feature_builder.py`, `backend/app/services/cv_service.py` | `GET /api/jobs/{id}/report`, `GET /api/jobs/{id}/assets/{name}` | `test_chunk_event_aggregation_and_41_feature_normalization`, `test_offline_synthetic_demo_end_to_end` | `Verified` |
| `FR-11` | `backend/app/services/conversational_agent.py`, `scouting_rag.py`, `frontend/src/app/agent/page.tsx` | `POST /api/agent/chat`, `/agent` | `test_conversational_agent_rag_and_compare` | `Verified` |
| `FR-12` | `backend/app/core/config.py`, `backend/app/services/llm_router.py`, `frontend/src/components/Modals.tsx` | `GET/PUT /api/settings/ai-config`, `POST /api/settings/ai-config/models` | `test_ai_config_masking_autodetect_and_spoofed_upload`, `test_live_ai_models_discovery_endpoint` | `Verified` |
| `FR-13` | `frontend/src/lib/cookies.ts`, `frontend/src/components/AppContext.tsx` | Browser cookies (`ng_*`) across all routes | Verified via `next build` (0 TS errors) and live UI inspection; no Jest/Playwright browser unit test yet | `Partial` |
| `NFR-01` | `backend/app/services/ml_service.py` | All tabular ML endpoints | `test_health_and_counts` | `Verified` |
| `NFR-02` | `backend/app/services/hardware_profile.py`, `backend/app/services/cv_service.py` | `GET/PUT /api/settings/hardware` | `test_hardware_profile_api_and_reid_reacquisition` | `Verified` |
| `NFR-03` | `backend/app/services/cv_worker.py` | `GET /api/jobs/{id}` | `test_windows_atomic_write_and_concurrent_job_polling` | `Verified` |
| `NFR-04` | `pitch-replay/scouting_features/feature_builder.py`, `contracts.py` | Video & CSV feature adapters | `test_zero_denominator_and_bounded_pct_hygiene` | `Verified` |
| `NFR-05` | `backend/app/core/config.py`, `.gitignore` | `GET /api/settings/ai-config` | `test_ai_config_masking_autodetect_and_spoofed_upload` | `Verified` |
| `NFR-06` | `backend/app/services/cv_worker.py` (`validate_video_file`) | `POST /api/video/analyze-upload` | `test_ai_config_masking_autodetect_and_spoofed_upload` | `Verified` |
