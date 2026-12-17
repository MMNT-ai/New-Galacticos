"""Player catalog search, 3-model ML reports, filtered style similarity, comparison & Budget XI routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query

from ..core.state import build_csv_report, ensure_initialized, run_similar_search, state
from ..schemas.api import (
    BudgetXIResponse,
    ComparePlayersRequest,
    ComparePlayersResponse,
    DatasetPoolKind,
    DatasetStats,
    FilterOptions,
    FullPlayerReport,
    PlayerSearchResponse,
    SimilarPlayersRequest,
    SimilarPlayersResponse,
)
from ..services.conversational_agent import build_player_comparison
from ..services.scouting_extras import build_budget_xi

router = APIRouter(tags=["Players & ML Scouting"])


@router.get("/api/dataset/stats", response_model=DatasetStats)
def dataset_stats(dataset: DatasetPoolKind = Query(default="api_football")) -> DatasetStats:
    ensure_initialized()
    gal_n, gal_leagues = state.ml.gallery_info()
    return state.repo.stats(ml_gallery_players=gal_n, ml_gallery_leagues=gal_leagues, dataset=dataset)


@router.get("/api/players/filters", response_model=FilterOptions)
def player_filters(dataset: DatasetPoolKind = Query(default="api_football")) -> FilterOptions:
    ensure_initialized()
    return state.repo.filters(dataset=dataset)


@router.get("/api/players/search", response_model=PlayerSearchResponse)
def search_players(
    q: str = Query(default="", max_length=120),
    dataset: DatasetPoolKind = Query(default="api_football"),
    position_group: Optional[str] = Query(default=None),
    league: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    tactical_role: Optional[str] = Query(default=None),
    foot: Optional[str] = Query(default=None),
    team: Optional[str] = Query(default=None),
    min_minutes: int = Query(default=0, ge=0, le=5000),
    min_rating: Optional[float] = Query(default=None, ge=0.0, le=10.0),
    min_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_value_eur: Optional[float] = Query(default=None, ge=0),
    sort_by: str = Query(default="relevance"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
) -> PlayerSearchResponse:
    ensure_initialized()
    return state.repo.search(
        q=q,
        dataset=dataset,
        position_group=position_group,
        league=league,
        country=country,
        tactical_role=tactical_role,
        foot=foot,
        team=team,
        min_minutes=min_minutes,
        min_rating=min_rating,
        min_age=min_age,
        max_age=max_age,
        max_value_eur=max_value_eur,
        sort_by=sort_by,
        sort_dir=sort_dir,
        page=page,
        page_size=page_size,
    )


@router.post("/api/players/similar", response_model=SimilarPlayersResponse)
def find_similar_players_post(req: SimilarPlayersRequest) -> SimilarPlayersResponse:
    ensure_initialized()
    return run_similar_search(req)


@router.post("/api/players/compare", response_model=ComparePlayersResponse)
def compare_players_endpoint(req: ComparePlayersRequest) -> ComparePlayersResponse:
    ensure_initialized()
    return build_player_comparison(req.player_ids, report_builder=build_csv_report)


@router.get("/api/players/{player_id}", response_model=FullPlayerReport)
def get_player_report(player_id: int) -> FullPlayerReport:
    ensure_initialized()
    return build_csv_report(player_id)


@router.get("/api/players/{player_id}/similar", response_model=SimilarPlayersResponse)
def find_similar_players_get(
    player_id: int,
    dataset: str = Query(default="all"),
    league: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    position_group: Optional[str] = Query(default=None),
    tactical_role: Optional[str] = Query(default=None),
    min_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_age: Optional[int] = Query(default=None, ge=14, le=50),
    max_value_eur: Optional[float] = Query(default=None, ge=0),
    min_minutes: int = Query(default=0, ge=0, le=5000),
    min_rating: Optional[float] = Query(default=None, ge=0.0, le=10.0),
    same_position_only: bool = Query(default=True),
    limit: int = Query(default=12, ge=1, le=50),
) -> SimilarPlayersResponse:
    ensure_initialized()
    ds = dataset if dataset in ("api_football", "nextgen", "all") else "all"
    req = SimilarPlayersRequest(
        player_id=player_id,
        dataset=ds,  # type: ignore[arg-type]
        league=league,
        country=country,
        position_group=position_group,
        tactical_role=tactical_role,
        min_age=min_age,
        max_age=max_age,
        max_value_eur=max_value_eur,
        min_minutes=min_minutes,
        min_rating=min_rating,
        same_position_only=same_position_only,
        limit=limit,
    )
    return run_similar_search(req)


@router.get("/api/scout/budget-xi", response_model=BudgetXIResponse)
def get_budget_xi(
    formation: str = Query(default="4-3-3"),
    budget_eur: float = Query(default=50_000_000.0, ge=5_000_000.0, le=300_000_000.0),
    max_age: int = Query(default=25, ge=18, le=38),
    league: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
) -> BudgetXIResponse:
    ensure_initialized()
    return build_budget_xi(
        state.repo,
        formation=formation,
        budget_eur=budget_eur,
        max_age=max_age,
        league=league,
        country=country,
    )
