"""Pydantic schema and basic normalization/citation helpers for grounded web player lookups."""

from __future__ import annotations

import logging
import math
import sys
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from backend.app.core.config import settings
from backend.app.schemas.api import PositionML, SourceCitation
from backend.app.services.csv_repository import LEAGUE_COUNTRY_POWER

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import LEAGUE_POWER_RANKINGS  # noqa: E402

logger = logging.getLogger(__name__)


class GroundedPlayerStats(BaseModel):
    """Structured extraction strictly from grounded web search evidence."""

    data_found: bool = Field(..., description="True ONLY if real verified season match stats were found in the grounded text.")
    unavailable_reason: Optional[str] = None
    canonical_name: Optional[str] = None
    season: Optional[str] = None
    team: Optional[str] = None
    league: Optional[str] = None
    country_code: Optional[str] = None
    age: Optional[int] = Field(default=None, ge=14, le=48)
    position: Optional[str] = None
    position_group: Optional[PositionML] = None
    height_cm: Optional[float] = Field(default=None, ge=140.0, le=225.0)
    weight_kg: Optional[float] = Field(default=None, ge=45.0, le=130.0)
    appearances: Optional[int] = Field(default=None, ge=0)
    minutes: Optional[float] = Field(default=None, ge=0.0)
    rating: Optional[float] = Field(default=None, ge=4.0, le=10.0)
    # Totals OR per-90 rates (whichever is explicitly reported)
    goals_total: Optional[float] = Field(default=None, ge=0.0)
    assists_total: Optional[float] = Field(default=None, ge=0.0)
    penalty_goals_total: Optional[float] = Field(default=None, ge=0.0)
    shots_total: Optional[float] = Field(default=None, ge=0.0)
    shots_on_target_total: Optional[float] = Field(default=None, ge=0.0)
    key_passes_total: Optional[float] = Field(default=None, ge=0.0)
    passes_total: Optional[float] = Field(default=None, ge=0.0)
    dribbles_attempts_total: Optional[float] = Field(default=None, ge=0.0)
    dribbles_success_total: Optional[float] = Field(default=None, ge=0.0)
    tackles_total: Optional[float] = Field(default=None, ge=0.0)
    interceptions_total: Optional[float] = Field(default=None, ge=0.0)
    blocks_total: Optional[float] = Field(default=None, ge=0.0)
    duels_total: Optional[float] = Field(default=None, ge=0.0)
    duels_won_total: Optional[float] = Field(default=None, ge=0.0)
    fouls_drawn_total: Optional[float] = Field(default=None, ge=0.0)
    fouls_committed_total: Optional[float] = Field(default=None, ge=0.0)
    yellow_cards_total: Optional[float] = Field(default=None, ge=0.0)
    red_cards_total: Optional[float] = Field(default=None, ge=0.0)
    is_per90_already: bool = Field(
        default=False,
        description="Set True ONLY if numeric stat fields above were scraped as per-90 rates instead of season totals.",
    )
    source_urls: list[str] = Field(
        default_factory=list,
        description="Exact source URLs (e.g. FBref, Sofascore, Transfermarkt, FotMob) from which the stats were extracted.",
    )

    @field_validator("position_group", mode="before")
    @classmethod
    def _coerce_position_group(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().upper()
        if s in ("DEF", "MID", "FWD"):
            return s
        if any(k in s for k in ("FWD", "FW", "ATT", "FORW", "WING", "STRIK", "RW", "LW", "ST", "CF", "SS")):
            return "FWD"
        if any(k in s for k in ("MID", "MF", "CM", "CAM", "CDM", "DM", "AM", "LM", "RM", "PLAYMAK")):
            return "MID"
        if any(k in s for k in ("DEF", "DF", "BACK", "CB", "LB", "RB", "WB", "SWEEP")):
            return "DEF"
        return None

    @field_validator("is_per90_already", mode="before")
    @classmethod
    def _coerce_bool(cls, v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return False

    @field_validator("age", mode="before")
    @classmethod
    def _coerce_age(cls, v: Any) -> Optional[int]:
        if v is None or v == "":
            return None
        try:
            n = int(round(float(v)))
            return n if 14 <= n <= 48 else None
        except (TypeError, ValueError):
            return None

    @field_validator("rating", mode="before")
    @classmethod
    def _coerce_rating(cls, v: Any) -> Optional[float]:
        if v is None or v == "":
            return None
        try:
            f = float(v)
            return f if 4.0 <= f <= 10.0 else None
        except (TypeError, ValueError):
            return None

    @field_validator("height_cm", mode="before")
    @classmethod
    def _coerce_height(cls, v: Any) -> Optional[float]:
        if v is None or v == "":
            return None
        try:
            f = float(v)
            return f if 140.0 <= f <= 225.0 else None
        except (TypeError, ValueError):
            return None

    @field_validator("weight_kg", mode="before")
    @classmethod
    def _coerce_weight(cls, v: Any) -> Optional[float]:
        if v is None or v == "":
            return None
        try:
            f = float(v)
            return f if 45.0 <= f <= 130.0 else None
        except (TypeError, ValueError):
            return None

    @field_validator("source_urls", mode="before")
    @classmethod
    def _coerce_source_urls(cls, v: Any) -> list[str]:
        if not v:
            return []
        if isinstance(v, str):
            return [v.strip()] if v.strip().startswith("http") else []
        if isinstance(v, list):
            return [str(x).strip() for x in v if isinstance(x, str) and x.strip().startswith("http")]
        return []


def _infer_league_power(league: Optional[str], country: Optional[str]) -> float:
    lg = (league or "").strip()
    ct = (country or "").strip().upper()
    if (lg, ct) in LEAGUE_COUNTRY_POWER:
        return LEAGUE_COUNTRY_POWER[(lg, ct)]
    for k, score in LEAGUE_POWER_RANKINGS.items():
        if lg and lg.lower() in k.lower():
            return score
    for (k_lg, _), score in LEAGUE_COUNTRY_POWER.items():
        if lg and k_lg.lower() == lg.lower():
            return score
    return 72.0


def _extract_citations(response: Any) -> list[SourceCitation]:
    citations: list[SourceCitation] = []
    seen_urls: set[str] = set()
    try:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return citations
        gmeta = getattr(candidates[0], "grounding_metadata", None)
        chunks = getattr(gmeta, "grounding_chunks", None) or []
        for ch in chunks:
            web = getattr(ch, "web", None)
            if not web:
                continue
            uri = str(getattr(web, "uri", "") or "").strip()
            title = str(getattr(web, "title", "") or getattr(web, "domain", "") or "Web Source").strip()
            domain = str(getattr(web, "domain", "") or "").strip() or None
            if uri and uri not in seen_urls:
                seen_urls.add(uri)
                citations.append(SourceCitation(title=title, url=uri, publisher=domain))
    except Exception as exc:
        logger.debug("Unable to parse grounding_metadata: %s", exc)
    return citations[:10]


def _safe_pct(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den <= 0.0:
        return None
    val = (num / den) * 100.0
    if not math.isfinite(val):
        return None
    return round(min(100.0, max(0.0, val)), 4)
