"""Public web snippet search, Gemini/OpenAI-compatible lookup orchestration & error classification."""

from __future__ import annotations

import html
import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from backend.app.core.config import settings
from backend.app.schemas.api import GeminiLookupRequest, GeminiLookupResponse, SourceCitation
from backend.app.services.ml_service import MLScoutingService
from .feature_mapper import _finalize_grounded_report, _merge_verified_tool_fields
from .schema import GroundedPlayerStats, _extract_citations

logger = logging.getLogger(__name__)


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
