"""Conversational AI Scouting Agency, analyst narratives, player Q&A, and live web lookup routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..core.state import build_csv_report, ensure_initialized, state
from ..schemas.api import (
    AgentChatRequest,
    AgentChatResponse,
    AnalystReportRequest,
    AnalystReportResponse,
    GeminiLookupRequest,
    GeminiLookupResponse,
    PlayerAskRequest,
    PlayerAskResponse,
)
from ..services.ai_assistant import answer_player_question, generate_analyst_text
from ..services.conversational_agent import run_scouting_agent_chat
from ..services.gemini_lookup import lookup_player_via_gemini
from ..services.scouting_extras import build_scouting_extras

router = APIRouter(tags=["AI Scouting Agency & RAG"])


@router.post("/api/agent/chat", response_model=AgentChatResponse)
def agent_chat_endpoint(req: AgentChatRequest) -> AgentChatResponse:
    ensure_initialized()
    return run_scouting_agent_chat(
        req.messages,
        lang=req.lang,
        active_player_id=req.active_player_id,
        active_dataset=req.active_dataset,
        max_tool_rounds=req.max_tool_rounds,
        repo=state.repo,
        ml=state.ml,
        photos=state.photos,
        rag=state.rag,
        report_builder=build_csv_report,
    )


@router.post("/api/scout/analyst", response_model=AnalystReportResponse)
def scout_analyst_report(req: AnalystReportRequest) -> AnalystReportResponse:
    ensure_initialized()
    report = req.report_snapshot
    if report is None:
        if req.player_id is None:
            raise HTTPException(status_code=400, detail="Provide either player_id or report_snapshot.")
        report = build_csv_report(req.player_id)
    text, provider_used = generate_analyst_text(report, req.mode, req.lang)
    return AnalystReportResponse(mode=req.mode, lang=req.lang, provider_used=provider_used, text=text)


@router.post("/api/scout/ask", response_model=PlayerAskResponse)
def scout_ask_player(req: PlayerAskRequest) -> PlayerAskResponse:
    ensure_initialized()
    report = req.report_snapshot
    if report is None:
        if req.player_id is None:
            raise HTTPException(status_code=400, detail="Provide either player_id or report_snapshot.")
        report = build_csv_report(req.player_id)
    ans, provider_used = answer_player_question(report, req.question, req.lang)
    return PlayerAskResponse(provider_used=provider_used, answer=ans)


@router.post("/api/lookup/gemini", response_model=GeminiLookupResponse)
def gemini_web_lookup(req: GeminiLookupRequest) -> GeminiLookupResponse:
    from ..services.custom_eval import _compute_custom_percentiles

    ensure_initialized()
    res = lookup_player_via_gemini(req, state.ml, repo=state.repo)
    if res.report is not None:
        if not res.report.cohort_percentiles and res.report.player.ml_position_group:
            num_stats = {
                k: float(v)
                for k, v in (res.report.current_season_stats or {}).items()
                if isinstance(v, (int, float))
            }
            res.report.cohort_percentiles = _compute_custom_percentiles(
                state.repo,
                res.report.player.ml_position_group,
                num_stats,
            )
        if res.report.extras is None:
            res.report.extras = build_scouting_extras(
                summary=res.report.player,
                row=None,
                current_stats=res.report.current_season_stats,
                pcts=res.report.cohort_percentiles,
                models=res.report.models,
                repo=state.repo,
                photos=state.photos,
            )
    return res
