"""FastAPI application factory for New Galácticos (clean domain-router architecture)."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .core.config import settings
from .core.state import (
    AppState,
    build_csv_report as _build_csv_report,
    ensure_initialized as _ensure_initialized,
    run_similar_search as _run_similar_search,
    state,
)
from .routers import agent, players, studio, system, video


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_initialized()
    yield


app = FastAPI(
    title="New Galácticos — AI Football Intelligence Platform",
    version="2.0.0",
    description=(
        "Modular FastAPI backend powering 3 ML/DL scouting models, dual-pool player datasets, "
        "broadcast GPU Computer Vision, and a multi-tool Conversational Scouting Agency."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount bounded domain routers
app.include_router(system.router)
app.include_router(players.router)
app.include_router(studio.router)
app.include_router(agent.router)
app.include_router(video.router)

__all__ = ["AppState", "app", "state", "_build_csv_report", "_ensure_initialized", "_run_similar_search"]
