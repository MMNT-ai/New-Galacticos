"""Shared application state container and canonical report/similarity builders."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import HTTPException

from .config import settings
from ..schemas.api import FullPlayerReport, SimilarPlayersRequest, SimilarPlayersResponse
from ..services.csv_repository import PlayerCSVRepository
from ..services.cv_worker import VideoJobManager
from ..services.hardware_profile import HardwareManager
from ..services.ml_service import MLScoutingService
from ..services.photo_index import PhotoIndex
from ..services.scouting_extras import build_scouting_extras
from ..services.scouting_rag import ScoutingRAGIndex


class AppState:
    repo: PlayerCSVRepository
    ml: MLScoutingService
    jobs: VideoJobManager
    photos: PhotoIndex
    hardware: HardwareManager
    rag: ScoutingRAGIndex


state = AppState()


def ensure_initialized() -> None:
    """Lazily initialize singleton services once per process."""
    if not hasattr(state, "hardware"):
        state.hardware = HardwareManager(settings.jobs_dir)
    if not hasattr(state, "photos"):
        state.photos = PhotoIndex(settings.photos_dir)
    if not hasattr(state, "repo"):
        state.repo = PlayerCSVRepository(settings.nextgen_csv, photo_index=state.photos)
    if not hasattr(state, "ml"):
        state.ml = MLScoutingService(settings.ml_artifacts_dir)
        state.ml.try_load()
    if not hasattr(state, "jobs"):
        state.jobs = VideoJobManager(state.ml, settings.jobs_dir)
    if not hasattr(state, "rag"):
        state.rag = ScoutingRAGIndex(state.repo)


def build_csv_report(player_id: int) -> FullPlayerReport:
    """Build a complete 3-model ML scouting report for either an API FB or NextGen player."""
    ensure_initialized()
    if player_id <= -10_000_000:
        cat_id = -player_id - 10_000_000
        cat_row = state.repo.get_catalog_row(cat_id)
        if cat_row is None:
            raise HTTPException(status_code=404, detail=f"API Football player {cat_id} not found.")
        summary, current_stats, percentiles, ml_row_41, usage_cols, prov = state.repo.catalog_row_to_report_data(cat_row)
        raw_cat_name = str(cat_row.get("player_name") or summary.name)
        models_out = state.ml.predict_all(
            ml_row_41,
            player_name=summary.name,
            age=float(summary.age or 24),
            league_power_rating=summary.league_power_rating,
            usage_cols=usage_cols,
            sample_minutes=float(summary.minutes or 0),
            is_video_sample=False,
            exclude_catalog_name=raw_cat_name,
        )
        extras = build_scouting_extras(
            summary=summary,
            row=None,
            current_stats=current_stats,
            pcts=percentiles,
            models=models_out,
            repo=state.repo,
            photos=state.photos,
        )
        return FullPlayerReport(
            report_id=f"rep_apifb_{cat_id}_{uuid.uuid4().hex[:6]}",
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            data_source="api_football",
            source_label="API Football Database (41/41 Full Features + Portraits)",
            player=summary,
            ml_supported=True,
            current_season_stats=current_stats,
            cohort_percentiles=percentiles,
            ml_feature_vector_41=ml_row_41,
            feature_provenance=prov,
            models=models_out,
            extras=extras,
            limitations=[
                "Loaded directly from the API Football 7,033-player training database (all 41 ML schema features & official portraits).",
                "Market value EUR is not included in the pure API Football stats feed (switch to NextGen 2025/26 for market valuation comparisons).",
            ],
        )

    row = state.repo.get_row(player_id)
    if row is None:
        # Also resolve positive API Football historical IDs returned inside CV `style_matching.tactical_twins`
        if player_id > 0 and state.repo.get_catalog_row(player_id) is not None:
            return build_csv_report(-(player_id + 10_000_000))
        raise HTTPException(status_code=404, detail=f"Player ID {player_id} not found in current-season dataset.")

    summary = state.repo.get_summary(player_id)
    assert summary is not None
    ml_row_41, usage_cols, prov = state.repo.row_to_ml_inputs(row)
    percentiles = state.repo.cohort_percentiles(row)

    stat_cols = [
        "minutes", "appearances", "rating", "physical_score", "goals_p90", "assists_p90",
        "xg_p90", "xa_p90", "shots_p90", "shots_on_target_p90", "chances_created_p90",
        "big_chances_p90", "passes_p90", "long_balls_p90", "line_break_passes_p90",
        "dribbles_p90", "box_touches_p90", "tackles_p90", "interceptions_p90",
        "clearances_p90", "blocks_p90", "recoveries_p90", "def_actions_p90",
        "final_third_wins_p90", "fouls_p90", "aerials_won_p90", "duels_won_p90",
        "ground_duels_won_p90", "saves_p90", "save_pct", "conceded_p90", "clean_sheets",
    ]
    current_stats = {
        col: (
            None
            if row.get(col) is None or (isinstance(row.get(col), float) and row.get(col) != row.get(col))
            else round(float(row[col]), 3)
        )
        for col in stat_cols
        if col in row.index and not (row.get(col) is None or (isinstance(row.get(col), float) and row.get(col) != row.get(col)))
    }

    if not summary.ml_supported:
        extras = build_scouting_extras(
            summary=summary,
            row=row,
            current_stats=current_stats,
            pcts=percentiles,
            models=None,
            repo=state.repo,
            photos=state.photos,
        )
        return FullPlayerReport(
            report_id=f"rep_csv_{player_id}",
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            data_source="local_csv",
            source_label="Local Current-Season CSV (nextgen-players-all-4830cb4d.csv)",
            player=summary,
            ml_supported=False,
            ml_unsupported_reason=(
                "The 3 trained scouting ML models strictly cover outfield positions (DEF / MID / FWD). "
                "Goalkeeper (GK) profiles display verified current-season stats, percentiles, and market value audit without outfield ML inference."
            ),
            current_season_stats=current_stats,
            cohort_percentiles=percentiles,
            ml_feature_vector_41=ml_row_41,
            feature_provenance=prov,
            models=None,
            extras=extras,
            limitations=["Goalkeeper (`GK`) records are outside the outfield ML training cohort."],
        )

    models_out = state.ml.predict_all(
        ml_row_41,
        player_name=summary.name,
        age=float(summary.age or 24),
        league_power_rating=summary.league_power_rating,
        usage_cols=usage_cols,
        sample_minutes=float(summary.minutes or 0),
        is_video_sample=False,
        exclude_catalog_name=summary.name,
    )
    extras = build_scouting_extras(
        summary=summary,
        row=row,
        current_stats=current_stats,
        pcts=percentiles,
        models=models_out,
        repo=state.repo,
        photos=state.photos,
    )

    return FullPlayerReport(
        report_id=f"rep_csv_{player_id}_{uuid.uuid4().hex[:6]}",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        data_source="local_csv",
        source_label="Local Current-Season CSV + Schema Adapter",
        player=summary,
        ml_supported=True,
        current_season_stats=current_stats,
        cohort_percentiles=percentiles,
        ml_feature_vector_41=ml_row_41,
        feature_provenance=prov,
        models=models_out,
        extras=extras,
        limitations=[
            "Current-season CSV metrics use an audited schema adapter into the 41-feature training contract; absent fields remain `unavailable_imputed` via PositionGroupImputer.",
            "Trained models evaluate against an outfield reference gallery of 7,033 players across 36 leagues.",
        ],
    )


def run_similar_search(req: SimilarPlayersRequest) -> SimilarPlayersResponse:
    """Execute Model 2 filtered playing-style similarity search."""
    ensure_initialized()
    ref = state.repo.resolve_player(player_id=req.player_id, player_name=req.player_name, dataset="all")
    if ref is None:
        raise HTTPException(status_code=404, detail=f"Reference player '{req.player_name or req.player_id}' not found.")
    if not ref.ml_supported:
        raise HTTPException(status_code=400, detail=f"{ref.name} is a goalkeeper; Model 2 similarity supports outfield players (DEF/MID/FWD).")
    rep = build_csv_report(ref.player_id)
    items, ref_role, checked = state.ml.find_similar_players(
        rep.ml_feature_vector_41,
        repo=state.repo,
        exclude_name=ref.name,
        exclude_player_id=ref.player_id,
        dataset=req.dataset,
        league=req.league,
        country=req.country,
        position_group=req.position_group,
        tactical_role=req.tactical_role,
        min_age=req.min_age,
        max_age=req.max_age,
        max_value_eur=req.max_value_eur,
        min_minutes=req.min_minutes,
        min_rating=req.min_rating,
        same_position_only=req.same_position_only,
        limit=req.limit,
    )
    filters_applied = {
        k: v
        for k, v in {
            "dataset": req.dataset,
            "league": req.league,
            "country": req.country,
            "position_group": req.position_group,
            "tactical_role": req.tactical_role,
            "min_age": req.min_age,
            "max_age": req.max_age,
            "max_value_eur": req.max_value_eur,
            "min_minutes": req.min_minutes or None,
            "min_rating": req.min_rating,
            "same_position_only": req.same_position_only,
        }.items()
        if v is not None
    }
    return SimilarPlayersResponse(
        reference_player=ref,
        reference_role=ref_role,
        dataset_searched=req.dataset,
        filters_applied=filters_applied,
        total_candidates_checked=checked,
        items=items,
    )
