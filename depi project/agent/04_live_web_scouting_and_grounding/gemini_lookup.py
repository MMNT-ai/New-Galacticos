"""Gemini API web search grounding client for verified current-season player stats (no hallucination)."""

from __future__ import annotations

import html
import json
import logging
import math
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from ..core.config import settings
from ..schemas.api import (
    FeatureFieldProvenance,
    GeminiLookupRequest,
    GeminiLookupResponse,
    PlayerSummary,
    PositionML,
    SourceCitation,
    FullPlayerReport,
)
from .csv_repository import LEAGUE_COUNTRY_POWER
from .ml_service import MLScoutingService

import sys
if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import BASE_STAT_COLS_40, INPUT_COLS_41, LEAGUE_POWER_RANKINGS  # noqa: E402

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


def _grounded_to_ml_vector(
    parsed: GroundedPlayerStats,
    position_override: Optional[PositionML] = None,
) -> tuple[dict[str, Optional[float | str]], dict[str, Optional[float]], list[FeatureFieldProvenance], dict[str, Any]]:
    pos: PositionML = position_override or parsed.position_group or "MID"
    mins = float(parsed.minutes or 0.0)
    scale = 1.0 if parsed.is_per90_already else (90.0 / mins)

    def p90(val: Optional[float]) -> Optional[float]:
        if val is None or not math.isfinite(val):
            return None
        return round(max(0.0, float(val) * scale), 4)

    goals = p90(parsed.goals_total)
    pen_goals = p90(parsed.penalty_goals_total)
    np_goals = max(0.0, round((goals or 0.0) - (pen_goals or 0.0), 4)) if goals is not None else None
    assists = p90(parsed.assists_total)
    # In the 41-col training schema, `goals_assists_per90` is pure assists per 90 (API-Football `goals.assists`).
    ga = assists
    shots = p90(parsed.shots_total)
    shots_on = p90(parsed.shots_on_target_total)
    passes = p90(parsed.passes_total)
    key_passes = p90(parsed.key_passes_total)
    drib_att = p90(parsed.dribbles_attempts_total)
    drib_suc = p90(parsed.dribbles_success_total)
    tackles = p90(parsed.tackles_total)
    interceptions = p90(parsed.interceptions_total)
    blocks = p90(parsed.blocks_total)
    duels_tot = p90(parsed.duels_total)
    duels_won = p90(parsed.duels_won_total)
    fouls_drawn = p90(parsed.fouls_drawn_total)
    fouls_comm = p90(parsed.fouls_committed_total)
    yellow = p90(parsed.yellow_cards_total)
    red = p90(parsed.red_cards_total)

    bmi = None
    if parsed.height_cm and parsed.weight_kg:
        bmi = round(parsed.weight_kg / ((parsed.height_cm / 100.0) ** 2), 2)

    on_ball = round((passes or 0.0) + (shots or 0.0) + (drib_att if drib_att is not None else (drib_suc or 0.0)), 4) if any(v is not None for v in (passes, shots, drib_att, drib_suc)) else None
    def_sum = (tackles or 0.0) + (interceptions or 0.0) + (blocks or 0.0)
    def_intensity = round(def_sum + (duels_tot if duels_tot is not None else (duels_won or 0.0)), 4) if any(v is not None for v in (tackles, interceptions, blocks, duels_tot, duels_won)) else None
    cards_w = round((yellow or 0.0) + 2.0 * (red or 0.0), 4) if (yellow is not None or red is not None) else None

    tot_act = None
    drib_for_vol = drib_att if drib_att is not None else drib_suc
    if any(v is not None for v in (passes, shots, drib_for_vol, tackles, interceptions, blocks)):
        tot = (passes or 0.0) + (shots or 0.0) + (drib_for_vol or 0.0) + def_sum
        tot_act = tot if tot > 0 else None

    play_to_shot = round(key_passes / (shots + key_passes), 4) if (key_passes is not None and shots is not None and (shots + key_passes) > 0) else None
    ret_proxy = None
    if drib_suc is not None and (drib_att is not None or fouls_drawn is not None):
        den = (drib_att or drib_suc or 0.0) + (fouls_drawn or 0.0) + (fouls_comm or 0.0)
        if den > 0:
            ret_proxy = round(min(100.0, ((drib_suc + (fouls_drawn or 0.0)) / den) * 100.0), 2)

    features: dict[str, Optional[float | str]] = {
        "position_group": pos,
        "height_cm": parsed.height_cm,
        "weight_kg": parsed.weight_kg,
        "bmi_proxy": bmi,
        "shot_on_target_pct": _safe_pct(shots_on, shots),
        "non_penalty_conversion_pct": _safe_pct(np_goals, shots),
        "duel_win_pct": _safe_pct(duels_won, duels_tot),
        "dribble_success_pct": _safe_pct(drib_suc, drib_att),
        "passing_volume_share_pct": _safe_pct(passes, tot_act) if passes is not None else None,
        "shooting_volume_share_pct": _safe_pct(shots, tot_act) if shots is not None else None,
        "dribbling_volume_share_pct": _safe_pct(drib_for_vol, tot_act) if drib_for_vol is not None else None,
        "defensive_volume_share_pct": _safe_pct(def_sum, tot_act) if tot_act is not None else None,
        "playmaking_to_shooting_ratio": play_to_shot,
        "key_pass_per_100_passes": _safe_pct(key_passes, passes),
        "ball_retention_under_pressure_proxy": ret_proxy,
        "on_ball_involvement_per90": on_ball,
        "defensive_duel_intensity_per90": def_intensity,
        "discipline_cards_weighted_per90": cards_w,
        "non_penalty_goals_per90": np_goals,
        "goals_assists_per90": ga,
        "shots_total_per90": shots,
        "shots_on_per90": shots_on,
        "passes_total_per90": passes,
        "passes_key_per90": key_passes,
        "dribbles_attempts_per90": drib_att,
        "dribbles_success_per90": drib_suc,
        "tackles_total_per90": tackles,
        "tackles_interceptions_per90": interceptions,
        "tackles_blocks_per90": blocks,
        "duels_total_per90": duels_tot,
        "duels_won_per90": duels_won,
        "fouls_drawn_per90": fouls_drawn,
        "fouls_committed_per90": fouls_comm,
        "team_goals_share_pct": None,
        "team_assists_share_pct": None,
        "team_shots_share_pct": None,
        "team_key_passes_share_pct": None,
        "team_passes_share_pct": None,
        "penalty_scored_per90": pen_goals,
        "cards_yellow_per90": yellow,
        "team_goal_contributions_share_pct": None,
    }

    apps = parsed.appearances
    usage = {
        "start_rate_pct": None,
        "minutes_per_appearance": round(min(120.0, mins / apps), 2) if (apps and apps > 0 and mins > 0) else None,
    }
    prov = [
        FeatureFieldProvenance(
            name=col,
            value=features[col],
            provenance=("observed" if features[col] is not None else "unavailable_imputed"),
            note=("Grounded web search statistic" if features[col] is not None else "Not reported in grounded web sources; imputed via training pipeline"),
        )
        for col in INPUT_COLS_41
    ]
    raw_display = {
        "season": parsed.season,
        "minutes": mins,
        "appearances": apps,
        "rating": parsed.rating,
        "goals_p90": goals,
        "assists_p90": assists,
        "shots_p90": shots,
        "shots_on_target_p90": shots_on,
        "chances_created_p90": key_passes,
        "passes_p90": passes,
        "dribbles_p90": drib_suc,
        "tackles_p90": tackles,
        "interceptions_p90": interceptions,
        "blocks_p90": blocks,
        "duels_won_p90": duels_won,
        "fouls_p90": fouls_comm,
    }
    ordered = {c: features[c] for c in INPUT_COLS_41}
    assert len(ordered) == 41 and len(BASE_STAT_COLS_40) == 40
    return ordered, usage, prov, raw_display


def _finalize_grounded_report(
    parsed: GroundedPlayerStats,
    citations: list[SourceCitation],
    source_label: str,
    req: GeminiLookupRequest,
    ml_service: MLScoutingService,
    photo_url: Optional[str] = None,
    market_value_eur: Optional[float] = None,
    foot: Optional[str] = None,
) -> GeminiLookupResponse:
    """Validate GroundedPlayerStats strictly and convert into a FullPlayerReport without hallucination."""
    if not parsed.data_found or parsed.minutes is None or parsed.minutes <= 0:
        return GeminiLookupResponse(
            status="data_not_available",
            query=req.player_name,
            message=parsed.unavailable_reason
            or "Data Not Available: Retrieved online snippets lacked verified current-season minutes and match stats. Upload a match video for CV scouting.",
            sources=citations,
        )

    populated_stats = sum(
        v is not None
        for v in (
            parsed.goals_total,
            parsed.assists_total,
            parsed.shots_total,
            parsed.passes_total,
            parsed.key_passes_total,
            parsed.tackles_total,
            parsed.dribbles_success_total,
            parsed.duels_won_total,
        )
    )
    if populated_stats < 2:
        return GeminiLookupResponse(
            status="data_not_available",
            query=req.player_name,
            message="Data Not Available: Found player biography online but insufficient verified match statistics (<2 performance metrics) to run ML scouting safely.",
            sources=citations,
        )

    ml_row_41, usage, prov, raw_display = _grounded_to_ml_vector(parsed, position_override=req.position_hint)
    pos_ml = str(ml_row_41["position_group"])
    age_val = float(parsed.age or 23)
    league_power = _infer_league_power(parsed.league, parsed.country_code)

    models_out = ml_service.predict_all(
        ml_row_41,
        player_name=parsed.canonical_name or req.player_name,
        age=age_val,
        league_power_rating=league_power,
        usage_cols=usage,
        sample_minutes=float(parsed.minutes),
        is_video_sample=False,
        exclude_catalog_name=parsed.canonical_name or req.player_name,
    )

    csv_pos_rev = {"DEF": "DF", "MID": "MF", "FWD": "FW"}.get(pos_ml, "MF")
    summary = PlayerSummary(
        player_id=-int(uuid.uuid4().int % 1_000_000_000),
        name=parsed.canonical_name or req.player_name,
        age=parsed.age,
        team=parsed.team or "Unknown Club",
        league=f"{parsed.league or 'Online Source'}" + (f" ({parsed.country_code})" if parsed.country_code else ""),
        country=parsed.country_code,
        league_power_rating=league_power,
        position=parsed.position or pos_ml,
        position_group=csv_pos_rev,
        ml_position_group=pos_ml,  # type: ignore[arg-type]
        ml_supported=True,
        photo_url=photo_url,
        height_cm=parsed.height_cm,
        foot=foot,
        market_value_eur=market_value_eur,
        minutes=int(round(parsed.minutes)),
        appearances=parsed.appearances,
        rating=parsed.rating,
        goals_p90=raw_display.get("goals_p90"),
        assists_p90=raw_display.get("assists_p90"),
        shots_p90=raw_display.get("shots_p90"),
        passes_p90=raw_display.get("passes_p90"),
        chances_created_p90=raw_display.get("chances_created_p90"),
        tackles_p90=raw_display.get("tackles_p90"),
    )

    report = FullPlayerReport(
        report_id=f"rep_web_{uuid.uuid4().hex[:10]}",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        data_source="gemini_web_lookup",
        source_label=source_label,
        source_citations=citations,
        player=summary,
        ml_supported=True,
        current_season_stats=raw_display,
        ml_feature_vector_41=ml_row_41,
        feature_provenance=prov,
        models=models_out,
        limitations=[
            "Statistics retrieved live via grounded web sources; figures depend on source coverage and reporting season.",
            "Unreported sub-metrics remain null (`unavailable_imputed`) and are handled via trained PositionGroupImputer.",
        ],
    )

    return GeminiLookupResponse(
        status="found",
        query=req.player_name,
        message=f"Retrieved verified online statistics for {summary.name} across {len(citations)} grounded source(s).",
        sources=citations,
        report=report,
    )


def _search_public_web_snippets(query: str) -> tuple[str, list[SourceCitation]]:
    """Fast public web snippet lookup (Wikipedia API + DuckDuckGo fallback) for non-OpenRouter providers."""
    snippets: list[str] = []
    citations: list[SourceCitation] = []

    # 1. Fast, reliable Wikipedia OpenSearch + extract (zero-CAPTCHA, ~0.3s)
    try:
        clean_q = re.sub(r"\b(football|stats|minutes|goals|assists|shots|fbref|sofascore|transfermarkt)\b", "", query, flags=re.I).strip()
        if clean_q:
            wp_params = urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": f"{clean_q} footballer",
                "srlimit": 3,
                "format": "json",
            })
            wp_req = urllib.request.Request(
                f"https://en.wikipedia.org/w/api.php?{wp_params}",
                headers={"User-Agent": "NewGalacticos/2.0 (Football Scouting Platform)"},
            )
            with urllib.request.urlopen(wp_req, timeout=6) as resp:
                wdata = json.loads(resp.read().decode("utf-8"))
            for item in (wdata.get("query", {}).get("search") or [])[:3]:
                title = str(item.get("title") or "")
                snip = html.unescape(re.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))).strip()
                if title:
                    wurl = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                    citations.append(SourceCitation(title=f"{title} — Wikipedia", url=wurl, publisher="en.wikipedia.org"))
                    snippets.append(f"[W] {title} ({wurl})\nSnippet: {snip}")
    except Exception as exc:
        logger.debug("Wikipedia snippet lookup failed: %s", exc)

    # 2. DuckDuckGo HTML fallback (short 6s timeout so blocked IPs never stall for 20s)
    encoded = urllib.parse.urlencode({"q": query})
    req = urllib.request.Request(
        f"https://html.duckduckgo.com/html/?{encoded}",
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            page = resp.read().decode("utf-8", errors="replace")
        links = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, flags=re.S | re.I)
        bodies = re.findall(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>', page, flags=re.S | re.I)
        for idx, (href, raw_title) in enumerate(links[:5]):
            clean_href = html.unescape(href)
            if "uddg=" in clean_href:
                parsed_q = urllib.parse.parse_qs(urllib.parse.urlparse(clean_href).query)
                if parsed_q.get("uddg"):
                    clean_href = urllib.parse.unquote(parsed_q["uddg"][0])
            title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
            snip_raw = (bodies[idx][0] or bodies[idx][1] or "") if idx < len(bodies) else ""
            snip = html.unescape(re.sub(r"<[^>]+>", "", snip_raw)).strip()
            domain = urllib.parse.urlparse(clean_href).netloc or None
            if clean_href.startswith("http") and all(c.url != clean_href for c in citations):
                citations.append(SourceCitation(title=title or domain or "Web Result", url=clean_href, publisher=domain))
                snippets.append(f"[{idx + 1}] {title} ({clean_href})\nSnippet: {snip}")
    except Exception as exc:
        logger.debug("DuckDuckGo HTML search failed: %s", exc)

    return "\n\n".join(snippets), citations


def _classify_gemini_error(msg: str) -> str:
    up = msg.upper()
    if "FREE TIER" in up or "BILLING" in up or "PROJECT-UNAVAILABLE" in up:
        return (
            "Google AI Studio blocked this key (`403 PERMISSION_DENIED: The Gemini API free tier is not available for this project`). "
            "Fix: open AI API in the top bar and switch to a free Groq key (console.groq.com) or OpenRouter Free key, or enable billing on that Google project."
        )
    if "429" in msg or "RESOURCE_EXHAUSTED" in up:
        return (
            "Gemini API quota/rate limit reached (HTTP 429). Retry shortly, switch to Groq/OpenRouter in AI API Settings, or analyze match video locally."
        )
    if "API_KEY_INVALID" in up or "API KEY NOT VALID" in up or "401" in msg:
        return "API key was rejected (`API_KEY_INVALID`). Verify your key in the top-bar AI API modal."
    if "403" in msg:
        return f"Gemini API permission error (403): {msg[:240]}"
    return f"Online lookup failed cleanly: {msg[:240]}"


def _merge_verified_tool_fields(parsed: GroundedPlayerStats, bundle: Any) -> GroundedPlayerStats:
    """Safely fill ONLY missing (None) fields from verified ESPN / Local DB tool outputs (zero fabrication)."""
    data = parsed.model_dump()
    espn = getattr(bundle, "espn_structured", None) or {}
    loc = getattr(bundle, "local_data", None) or {}
    ng = loc.get("nextgen_match") if isinstance(loc, dict) else None
    af = loc.get("api_football_match") if isinstance(loc, dict) else None

    # 1. Fill any missing ESPN verified fields (totals)
    if espn and not data.get("is_per90_already"):
        for k, v in espn.items():
            if k in data and data[k] is None and v is not None:
                data[k] = v

    # 2. Fill missing rating / height / dribbles / duels from verified local match (NextGen or API FB)
    mins = float(data.get("minutes") or 0.0)
    for src in (ng, af):
        if not isinstance(src, dict):
            continue
        if data.get("rating") is None and src.get("rating") is not None:
            data["rating"] = src["rating"]
        if data.get("height_cm") is None and src.get("height_cm") is not None:
            data["height_cm"] = src["height_cm"]
        if data.get("age") is None and src.get("age") is not None:
            data["age"] = src["age"]
        if data.get("position_group") is None and src.get("position_group") is not None:
            data["position_group"] = src["position_group"]
        p90 = src.get("per90_stats") or {}
        if mins > 0 and not data.get("is_per90_already"):
            mult = mins / 90.0
            bridge_map = {
                "dribbles_success_total": ("dribbles_success_per90", "dribbles_p90"),
                "dribbles_attempts_total": ("dribbles_attempts_per90",),
                "duels_won_total": ("duels_won_per90",),
                "duels_total": ("duels_total_per90",),
                "interceptions_total": ("tackles_interceptions_per90", "interceptions_p90"),
                "blocks_total": ("tackles_blocks_per90", "blocks_p90"),
                "tackles_total": ("tackles_total_per90", "tackles_p90"),
                "key_passes_total": ("passes_key_per90", "chances_created_p90"),
                "passes_total": ("passes_total_per90", "passes_p90"),
                "shots_on_target_total": ("shots_on_per90", "shots_on_target_p90"),
                "shots_total": ("shots_total_per90", "shots_p90"),
                "goals_total": ("non_penalty_goals_per90", "goals_p90"),
                "assists_total": ("goals_assists_per90", "assists_p90"),
                "fouls_drawn_total": ("fouls_drawn_per90",),
                "fouls_committed_total": ("fouls_committed_per90", "fouls_p90"),
            }
            for target_k, src_keys in bridge_map.items():
                if data.get(target_k) is None:
                    for sk in src_keys:
                        val = p90.get(sk)
                        if val is not None:
                            data[target_k] = round(float(val) * mult, 3)
                            break

    return GroundedPlayerStats.model_validate(data)


def _build_from_agent_bundle(
    req: GeminiLookupRequest,
    ml_service: MLScoutingService,
    bundle: Any,
    model_id: str,
) -> Optional[GeminiLookupResponse]:
    """Convert an AgentScoutBundle into a finalized FullPlayerReport with strict validation."""
    citations = list(bundle.citations)
    tools_str = ", ".join(bundle.tools_called) if bundle.tools_called else "direct"
    mode_tag = "Tool-Calling Agent" if bundle.used_native_tool_calling else "Parallel Tool Agent"

    parsed: Optional[GroundedPlayerStats] = None
    if bundle.ok and bundle.json_text:
        try:
            parsed = GroundedPlayerStats.model_validate_json(bundle.json_text)
        except Exception as exc:
            logger.warning("Agent JSON validation failed (%s); checking verified tool fallback.", exc)

    # If LLM failed or marked data_found=false even though ESPN or Local DB returned real stats, use verified tool payload
    if (parsed is None or not parsed.data_found or not parsed.minutes) and bundle.espn_structured:
        parsed = GroundedPlayerStats.model_validate(bundle.espn_structured)
    elif (parsed is None or not parsed.data_found or not parsed.minutes) and bundle.local_data and bundle.local_data.get("found"):
        loc_m = bundle.local_data.get("nextgen_match") or bundle.local_data.get("api_football_match")
        if isinstance(loc_m, dict) and (loc_m.get("minutes") or 0) > 0:
            p90 = loc_m.get("per90_stats") or {}
            parsed = GroundedPlayerStats.model_validate({
                "data_found": True,
                "canonical_name": loc_m.get("name"),
                "season": "2025-26",
                "team": loc_m.get("team"),
                "league": loc_m.get("league"),
                "country_code": loc_m.get("country"),
                "age": loc_m.get("age"),
                "position": loc_m.get("position"),
                "position_group": loc_m.get("position_group"),
                "height_cm": loc_m.get("height_cm"),
                "appearances": loc_m.get("appearances"),
                "minutes": loc_m.get("minutes"),
                "rating": loc_m.get("rating"),
                "goals_total": p90.get("goals_p90"),
                "assists_total": p90.get("assists_p90"),
                "shots_total": p90.get("shots_p90"),
                "shots_on_target_total": p90.get("shots_on_target_p90"),
                "key_passes_total": p90.get("chances_created_p90"),
                "passes_total": p90.get("passes_p90"),
                "dribbles_success_total": p90.get("dribbles_p90"),
                "tackles_total": p90.get("tackles_p90"),
                "interceptions_total": p90.get("interceptions_p90"),
                "blocks_total": p90.get("blocks_p90"),
                "duels_won_total": p90.get("duels_won_p90"),
                "fouls_committed_total": p90.get("fouls_p90"),
                "is_per90_already": True,
            })

    if parsed is None:
        return None

    parsed = _merge_verified_tool_fields(parsed, bundle)
    for raw_u in parsed.source_urls:
        if all(c.url != raw_u for c in citations):
            citations.append(SourceCitation(title=raw_u, url=raw_u, publisher=urllib.parse.urlparse(raw_u).netloc or None))
    if not citations and bundle.local_data and bundle.local_data.get("found"):
        citations.append(SourceCitation(title="New Galácticos Local Scouting DB (NextGen / API FB)", url="http://localhost:3010/players", publisher="local_db"))

    return _finalize_grounded_report(
        parsed,
        citations[:10],
        f"LiteLLM {mode_tag} ({model_id}) · Tools: {tools_str}",
        req,
        ml_service,
        photo_url=bundle.photo_url,
        market_value_eur=bundle.market_value_eur,
        foot=bundle.foot,
    )


def _lookup_via_openai_compatible(
    req: GeminiLookupRequest,
    ml_service: MLScoutingService,
    rt: dict[str, str | None],
    repo: Any = None,
) -> GeminiLookupResponse:
    """Unified LiteLLM Tool-Calling Scouting Agent across ALL free & cloud providers."""
    from .scouting_agent import run_tool_calling_scout

    base = (rt.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    api_key = rt.get("api_key") or ""
    model_id = rt.get("model") or "llama-3.3-70b-versatile"
    schema_keys = ", ".join(GroundedPlayerStats.model_fields.keys())

    bundle = run_tool_calling_scout(
        player_name=req.player_name,
        club_hint=req.club_hint,
        position_hint=req.position_hint,
        schema_keys=schema_keys,
        provider="openai_compatible",
        api_key=api_key,
        base_url=base,
        model_id=model_id,
        repo=repo,
    )
    built = _build_from_agent_bundle(req, ml_service, bundle, model_id)
    if built is not None:
        return built
    if bundle.error:
        return GeminiLookupResponse(
            status="error",
            query=req.player_name,
            message=f"LiteLLM Agent ({model_id}) error: {bundle.error[:240]}",
            sources=bundle.citations[:10],
        )
    return GeminiLookupResponse(
        status="data_not_available",
        query=req.player_name,
        message="Data Not Available: Neither ESPN Live Soccer API, Local Scouting Databases, nor Wikipedia returned verified season match stats for this player. Try adding a club hint or uploading match video.",
        sources=bundle.citations[:10],
    )


def lookup_player_via_gemini(
    req: GeminiLookupRequest,
    ml_service: MLScoutingService,
    repo: Any = None,
) -> GeminiLookupResponse:
    """Query configured AI Provider via LiteLLM Tool-Calling Agent (with Gemini Search Grounding fallback)."""
    rt = settings.get_ai_runtime()
    provider = rt.get("provider") or "none"
    api_key = settings.get_gemini_api_key() if provider in ("gemini", "none") else rt.get("api_key")

    if provider == "openai_compatible" and rt.get("api_key"):
        return _lookup_via_openai_compatible(req, ml_service, rt, repo=repo)

    if not api_key:
        return GeminiLookupResponse(
            status="not_configured",
            query=req.player_name,
            message="No AI API key configured yet. Click `AI API` in the top bar to add Gemini, Groq Free, NVIDIA NIM, OpenRouter, or Ollama Local.",
        )

    # First try unified LiteLLM Tool-Calling Agent for Gemini too (ESPN + Local DBs + Wikipedia)
    from .scouting_agent import run_tool_calling_scout

    gem_model = rt.get("model") or settings.gemini_model_lookup
    schema_keys = ", ".join(GroundedPlayerStats.model_fields.keys())
    gem_bundle = run_tool_calling_scout(
        player_name=req.player_name,
        club_hint=req.club_hint,
        position_hint=req.position_hint,
        schema_keys=schema_keys,
        provider="gemini",
        api_key=api_key,
        base_url=None,
        model_id=gem_model,
        repo=repo,
    )
    gem_built = _build_from_agent_bundle(req, ml_service, gem_bundle, gem_model)
    if gem_built is not None and gem_built.status == "found":
        return gem_built

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        return GeminiLookupResponse(
            status="error",
            query=req.player_name,
            message=f"google-genai SDK is unavailable: {exc}",
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=2),
        ),
    )
    club_ctx = f" (club hint: {req.club_hint})" if req.club_hint else ""
    pos_ctx = f" (position hint: {req.position_hint})" if req.position_hint else ""

    search_prompt = f"""Find verified CURRENT-SEASON club match statistics for football player: {req.player_name}{club_ctx}{pos_ctx}.
Prioritize reputable football data sources such as FBref, Sofascore, WhoScored, Opta Analyst, FotMob, or Transfermarkt.

STRICT NO-HALLUCINATION RULES:
1. Report ONLY verified statistics explicitly shown in search results for the current/most recent completed league season.
2. NEVER invent, guess, or estimate numbers. If the player cannot be found or verified current-season stats (minutes + match statistics) are unavailable online, reply with: DATA_NOT_AVAILABLE and explain briefly.
3. Explicitly list: Full Name, Season, Current Club, League, Country, Age, Position (`DEF`, `MID`, or `FWD`), Height (cm), Appearances, Minutes Played, Match Rating (if available), Goals, Assists, Shots, Shots on Target, Key Passes/Chances Created, Passes, Dribbles Attempted & Completed, Tackles, Interceptions, Blocks, Duels Total & Won, Fouls Drawn & Committed, Yellow/Red Cards, and whether values are season totals or per-90 rates."""

    candidate_models = list(
        dict.fromkeys(
            [
                rt.get("model") or settings.gemini_model_lookup,
                settings.gemini_model_lookup,
                "gemini-2.5-flash-lite",
                "gemini-2.0-flash",
            ]
        )
    )

    try:
        search_resp = None
        active_model = candidate_models[0]
        last_exc: Exception | None = None
        for model_id in candidate_models:
            try:
                search_resp = client.models.generate_content(
                    model=model_id,
                    contents=search_prompt,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.0,
                    ),
                )
                active_model = model_id
                break
            except Exception as exc:
                last_exc = exc
                err_txt = str(exc).upper()
                if any(tok in err_txt for tok in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "403", "PERMISSION_DENIED")):
                    logger.warning("Gemini model %s unavailable (%s); trying next candidate.", model_id, str(exc)[:140])
                    continue
                raise

        if search_resp is None:
            assert last_exc is not None
            raise last_exc

        raw_text = (search_resp.text or "").strip()
        citations = _extract_citations(search_resp)

        if not raw_text or "DATA_NOT_AVAILABLE" in raw_text.upper() or not citations:
            return GeminiLookupResponse(
                status="data_not_available",
                query=req.player_name,
                message="Data Not Available: Reliable current-season statistics with verifiable online source attribution could not be confirmed for this player. Try uploading a match video instead.",
                sources=citations,
            )

        parse_prompt = f"""Extract structured JSON matching GroundedPlayerStats strictly from the grounded research report below.
If minutes played are missing or <= 0, or if the report says statistics are unavailable/unverified, set data_found=false.
NEVER invent or extrapolate any number not explicitly written in the text. Set missing stats to null.

Grounded Research Text:
{raw_text}"""

        def _extract_response_text(resp: Any) -> str:
            txt = (getattr(resp, "text", None) or "").strip()
            if txt:
                return txt
            parts_out: list[str] = []
            for cand in getattr(resp, "candidates", None) or []:
                content = getattr(cand, "content", None)
                for part in getattr(content, "parts", None) or []:
                    if getattr(part, "thought", False):
                        continue
                    pt = getattr(part, "text", None)
                    if pt:
                        parts_out.append(str(pt))
            return "\n".join(parts_out).strip()

        def _parse_json_obj(raw_json_str: str) -> GroundedPlayerStats:
            cleaned = raw_json_str.strip()
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
            cleaned = re.sub(r"\s*```$", "", cleaned)
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
            return GroundedPlayerStats.model_validate_json(cleaned)

        parse_resp = client.models.generate_content(
            model=active_model,
            contents=parse_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GroundedPlayerStats,
                temperature=0.0,
            ),
        )

        parsed_obj = getattr(parse_resp, "parsed", None)
        if isinstance(parsed_obj, GroundedPlayerStats):
            parsed = parsed_obj
        elif isinstance(parsed_obj, dict):
            parsed = GroundedPlayerStats.model_validate(parsed_obj)
        else:
            raw_json = _extract_response_text(parse_resp)
            if not raw_json:
                # Fallback for preview/thinking models that return empty text under strict response_schema
                schema_fields = ", ".join(GroundedPlayerStats.model_fields.keys())
                fallback_resp = client.models.generate_content(
                    model=active_model,
                    contents=(
                        f"{parse_prompt}\n\n"
                        f"Return ONLY a single valid JSON object (no markdown, no explanation) with keys: {schema_fields}."
                    ),
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                raw_json = _extract_response_text(fallback_resp)
            if not raw_json:
                return GeminiLookupResponse(
                    status="data_not_available",
                    query=req.player_name,
                    message=(
                        f"Model `{active_model}` returned an empty structured JSON response for {req.player_name}. "
                        "Try switching to `gemini-2.5-flash` in AI API Hub or retrying."
                    ),
                    sources=citations,
                )
            parsed = _parse_json_obj(raw_json)

        return _finalize_grounded_report(
            parsed,
            citations,
            f"Gemini Web Search Grounding ({active_model})",
            req,
            ml_service,
        )
    except Exception as exc:
        msg = str(exc)
        logger.warning("Gemini web lookup failed: %s", msg)
        return GeminiLookupResponse(
            status="error",
            query=req.player_name,
            message=_classify_gemini_error(msg),
        )
