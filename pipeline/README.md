# Pipeline — Multi-League Football Data Collection

Automated API-Football data collection and database unification scripts across 36 domestic leagues (`7,033` clean outfield reference players).

- `multi_key_collector.py` — Multi-key rate-limit-aware collector with checkpoint resume
- `api_football_player_pipeline.py` — Raw JSON normalization and per-90 / team-share feature aggregation
- `run_all_leagues.py` — Batch orchestrator across all 36 target leagues
- `build_unified_database.py` — Builds curated outfield CSV tables consumed by `ML Project/` and `backend/`
- `scout_player.py` — CLI utility for quick single-player extraction
