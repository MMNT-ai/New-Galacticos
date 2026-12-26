"""LiteLLM Tool-Calling Scouting Agent: orchestrates ESPN Live Stats, Local DBs & Wikipedia tools."""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.app.schemas.api import SourceCitation
from backend.app.services.csv_repository import PlayerCSVRepository
from modules.agent_rag.services.espn_soccer import fetch_espn_player_stats
from modules.agent_rag.services.llm_router import _build_litellm_kwargs, _extract_citations_from_response

logger = logging.getLogger(__name__)


# OpenAI / LiteLLM function-calling tool definitions
SCOUTING_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fetch_espn_live_stats",
            "description": (
                "Fetch live official season match statistics from ESPN Soccer API (appearances, minutes, starts, goals, assists, "
                "shots, shots on target, key passes/shot assists, total passes, tackles, interceptions, blocks, duels, duels won, "
                "fouls drawn/committed, cards, height, weight, age, club, league, official URL). Always call this for live stats."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "player_name": {"type": "string", "description": "Full or common name of the football player."},
                    "club_hint": {"type": "string", "description": "Optional current club name to disambiguate."},
                },
                "required": ["player_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_local_databases",
            "description": (
                "Search the local NextGen (17,724 players, 2025/26 season) and API Football (7,033 players, 41/41 full features) "
                "scouting databases for verified rating, market value (EUR), preferred foot, dribbles, xG, xA, photo URL, and full per-90 stats."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "player_name": {"type": "string", "description": "Player name to search in local databases."},
                    "club_hint": {"type": "string", "description": "Optional club filter/hint."},
                },
                "required": ["player_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_wikipedia_profile",
            "description": (
                "Fetch verified biography, nationality, preferred foot, height, portrait image, and career overview from Wikipedia REST API."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "player_name": {"type": "string", "description": "Player name to search on Wikipedia."},
                    "club_hint": {"type": "string", "description": "Optional club name for disambiguation."},
                },
                "required": ["player_name"],
            },
        },
    },
]


def _tool_fetch_wikipedia_profile(player_name: str, club_hint: Optional[str] = None) -> dict[str, Any]:
    """Fetch verified Wikipedia bio summary & thumbnail image cleanly (zero CAPTCHA)."""
    q = f"{player_name} {club_hint or ''} footballer".strip()
    try:
        params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": q,
            "srlimit": 3,
            "format": "json",
        })
        req = urllib.request.Request(
            f"https://en.wikipedia.org/w/api.php?{params}",
            headers={"User-Agent": "NewGalacticos/2.0 (Football Scouting)"},
        )
        with urllib.request.urlopen(req, timeout=7) as r:
            sr = json.loads(r.read().decode("utf-8", errors="replace"))
        hits = sr.get("query", {}).get("search") or []
        if not hits:
            return {"found": False, "note": "No Wikipedia article matched."}

        title = str(hits[0].get("title") or "")
        if not title:
            return {"found": False}

        sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
        req2 = urllib.request.Request(sum_url, headers={"User-Agent": "NewGalacticos/2.0 (Football Scouting)"})
        with urllib.request.urlopen(req2, timeout=7) as r2:
            sdata = json.loads(r2.read().decode("utf-8", errors="replace"))

        page_url = (sdata.get("content_urls", {}).get("desktop", {}).get("page")) or (
            f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        )
        thumb = (sdata.get("thumbnail") or {}).get("source")
        extract = str(sdata.get("extract") or "").strip()[:900]
        return {
            "found": True,
            "title": title,
            "url": page_url,
            "description": sdata.get("description"),
            "extract": extract,
            "photo_url": thumb,
        }
    except Exception as exc:
        logger.debug("Wikipedia profile tool failed: %s", exc)
        return {"found": False, "error": str(exc)[:140]}


def _tool_search_local_databases(
    player_name: str,
    club_hint: Optional[str],
    repo: Optional[PlayerCSVRepository],
) -> dict[str, Any]:
    """Search NextGen (17.7k) and API FB (41/41) local datasets for verified stats, market value, foot & photo."""
    if repo is None:
        return {"found": False, "note": "Local repository not attached."}

    out: dict[str, Any] = {"found": False, "nextgen_match": None, "api_football_match": None}
    club_low = (club_hint or "").strip().lower()

    for pool_name, out_key in (("nextgen", "nextgen_match"), ("api_football", "api_football_match")):
        try:
            res = repo.search(q=player_name, dataset=pool_name, sort_by="relevance", page=1, page_size=5)  # type: ignore[arg-type]
            if not res.items:
                continue
            pick = res.items[0]
            if club_low:
                for cand in res.items:
                    if club_low in (cand.team or "").lower():
                        pick = cand
                        break
            # Verify reasonable name overlap (avoid returning unrelated partial matches)
            q_toks = {t for t in re.findall(r"[a-z0-9]+", player_name.lower()) if len(t) >= 3}
            p_low = (pick.name or "").lower()
            if q_toks and not any(t in p_low for t in q_toks) and len(player_name.strip()) >= 4:
                # Also try accent-stripped match
                import unicodedata
                pn = "".join(c for c in unicodedata.normalize("NFKD", p_low) if not unicodedata.combining(c))
                qn = "".join(c for c in unicodedata.normalize("NFKD", player_name.lower()) if not unicodedata.combining(c))
                if not any(t in pn for t in re.findall(r"[a-z0-9]+", qn) if len(t) >= 3):
                    continue

            record: dict[str, Any] = {
                "player_id": pick.player_id,
                "name": pick.name,
                "age": pick.age,
                "team": pick.team,
                "league": pick.league,
                "country": pick.country,
                "position": pick.position,
                "position_group": pick.ml_position_group,
                "height_cm": pick.height_cm,
                "foot": pick.foot,
                "market_value_eur": pick.market_value_eur,
                "minutes": pick.minutes,
                "appearances": pick.appearances,
                "rating": pick.rating,
                "photo_url": pick.photo_url,
                "per90_stats": {
                    "goals_p90": pick.goals_p90,
                    "assists_p90": pick.assists_p90,
                    "xg_p90": pick.xg_p90,
                    "shots_p90": pick.shots_p90,
                    "passes_p90": pick.passes_p90,
                    "chances_created_p90": pick.chances_created_p90,
                    "tackles_p90": pick.tackles_p90,
                },
            }
            # Enrich with extra NextGen row stats (dribbles, duels, interceptions, blocks, fouls) if available
            if pool_name == "nextgen":
                row = repo.get_row(pick.player_id)
                if row is not None:
                    for col in (
                        "shots_on_target_p90",
                        "dribbles_p90",
                        "interceptions_p90",
                        "blocks_p90",
                        "duels_won_p90",
                        "fouls_p90",
                        "xa_p90",
                        "box_touches_p90",
                        "recoveries_p90",
                        "physical_score",
                    ):
                        v = row.get(col)
                        if v is not None and v == v:
                            try:
                                record["per90_stats"][col] = round(float(v), 3)
                            except (TypeError, ValueError):
                                pass
            elif pool_name == "api_football" and pick.player_id <= -10_000_000:
                cat_id = -pick.player_id - 10_000_000
                cat_row = repo.get_catalog_row(cat_id)
                if cat_row is not None:
                    for col in (
                        "dribbles_attempts_per90",
                        "dribbles_success_per90",
                        "tackles_interceptions_per90",
                        "tackles_blocks_per90",
                        "duels_total_per90",
                        "duels_won_per90",
                        "fouls_drawn_per90",
                        "fouls_committed_per90",
                        "shots_on_per90",
                        "cards_yellow_per90",
                    ):
                        v = cat_row.get(col)
                        if v is not None and v == v:
                            try:
                                record["per90_stats"][col] = round(float(v), 3)
                            except (TypeError, ValueError):
                                pass
            out[out_key] = record
            out["found"] = True
        except Exception as exc:
            logger.debug("Local DB tool search (%s) failed: %s", pool_name, exc)

    return out


@dataclass
class AgentScoutBundle:
    ok: bool
    json_text: str = ""
    tools_called: list[str] = field(default_factory=list)
    used_native_tool_calling: bool = False
    citations: list[SourceCitation] = field(default_factory=list)
    photo_url: Optional[str] = None
    market_value_eur: Optional[float] = None
    foot: Optional[str] = None
    espn_structured: Optional[dict[str, Any]] = None
    local_data: Optional[dict[str, Any]] = None
    error: str = ""


def _extract_json_block(text: str, reasoning: str = "") -> str:
    txt = (text or "").strip()
    if not txt and "{" in (reasoning or "") and "}" in (reasoning or ""):
        txt = reasoning.strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
    txt = re.sub(r"\s*```$", "", txt)
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        return txt[start : end + 1]
    return ""


def run_tool_calling_scout(
    *,
    player_name: str,
    club_hint: Optional[str],
    position_hint: Optional[str],
    schema_keys: str,
    provider: str,
    api_key: Optional[str],
    base_url: Optional[str],
    model_id: str,
    repo: Optional[PlayerCSVRepository] = None,
    max_rounds: int = 4,
) -> AgentScoutBundle:
    """Run an autonomous LiteLLM tool-calling scouting agent with seamless parallel fallback."""
    bundle = AgentScoutBundle(ok=False)
    seen_urls: set[str] = set()

    def _add_citation(title: str, url: str, publisher: Optional[str] = None) -> None:
        u = (url or "").strip()
        if u.startswith("http") and u not in seen_urls:
            seen_urls.add(u)
            pub = publisher or urllib.parse.urlparse(u).netloc or None
            bundle.citations.append(SourceCitation(title=(title or u).strip(), url=u, publisher=pub))

    def _exec_tool(name: str, args: dict[str, Any]) -> str:
        p_name = str(args.get("player_name") or player_name).strip()
        c_hint = args.get("club_hint") or club_hint
        if name not in bundle.tools_called:
            bundle.tools_called.append(name)

        if name == "fetch_espn_live_stats":
            pack = fetch_espn_player_stats(p_name, club_hint=c_hint)
            if not pack:
                return json.dumps({"found": False, "note": f"No ESPN Soccer stats found for '{p_name}'."})
            bundle.espn_structured = pack["structured"]
            cit = pack["citation"]
            _add_citation(cit["title"], cit["url"], cit["publisher"])
            if pack.get("photo_url") and not bundle.photo_url:
                bundle.photo_url = pack["photo_url"]
            return json.dumps({"found": True, "summary": pack["grounded_text"], "structured": pack["structured"]}, ensure_ascii=False)

        if name == "search_local_databases":
            loc = _tool_search_local_databases(p_name, c_hint, repo)
            bundle.local_data = loc
            for k in ("nextgen_match", "api_football_match"):
                m = loc.get(k)
                if isinstance(m, dict):
                    if m.get("photo_url") and not bundle.photo_url:
                        bundle.photo_url = str(m["photo_url"])
                    if m.get("market_value_eur") is not None and bundle.market_value_eur is None:
                        bundle.market_value_eur = float(m["market_value_eur"])
                    if m.get("foot") and not bundle.foot:
                        bundle.foot = str(m["foot"])
            return json.dumps(loc, ensure_ascii=False)

        if name == "fetch_wikipedia_profile":
            wp = _tool_fetch_wikipedia_profile(p_name, c_hint)
            if wp.get("found") and wp.get("url"):
                _add_citation(f"{wp.get('title')} — Wikipedia", wp["url"], "en.wikipedia.org")
                if wp.get("photo_url") and not bundle.photo_url:
                    bundle.photo_url = str(wp["photo_url"])
            return json.dumps(wp, ensure_ascii=False)

        return json.dumps({"error": f"Unknown tool '{name}'"})

    system_prompt = (
        "You are the New Galácticos Autonomous AI Football Scout. "
        "Your job is to gather COMPLETE, VERIFIED season statistics for the requested football player by calling your tools BEFORE answering.\n"
        "WORKFLOW:\n"
        "1. Call `fetch_espn_live_stats`, `search_local_databases`, and `fetch_wikipedia_profile` to collect live season stats, rating, dribbles, market value, height, weight, and biography.\n"
        "2. Merge ONLY verified numbers returned by the tools — NEVER invent, guess, or estimate missing numbers.\n"
        "3. Prefer full season totals from ESPN (`is_per90_already: false`) when minutes > 0, and enrich missing metrics (e.g. rating, dribbles, height) from `search_local_databases` (converting per-90 rates cleanly by multiplying by `minutes / 90` ONLY if merging into totals, OR keeping exact per-90 if `is_per90_already: true`).\n"
        "4. `position_group` MUST be strictly `'DEF'`, `'MID'`, or `'FWD'`.\n"
        f"5. Once you have the tool outputs, reply with ONLY a single raw JSON object (no markdown fences, no extra prose) containing these exact keys: {schema_keys}."
    )
    user_prompt = (
        f"Scout player: '{player_name}'"
        f"{f' | Club hint: {club_hint}' if club_hint else ''}"
        f"{f' | Position hint: {position_hint}' if position_hint else ''}.\n"
        "Call your scouting tools first to gather all real live stats & profile data, then output the complete verified JSON."
    )

    try:
        import litellm

        litellm.drop_params = True
        litellm.suppress_debug_info = True
    except ImportError as exc:
        bundle.error = f"litellm not installed: {exc}"
        return bundle

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    native_failed = False

    # Phase 1: Native LiteLLM Tool-Calling Agent Loop
    for round_idx in range(max_rounds):
        is_last = round_idx == max_rounds - 1
        kw = _build_litellm_kwargs(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
            messages=messages,
            temperature=0.0,
            max_tokens=3200,
            timeout=35,
            json_mode=False,
            web_search=False,
        )
        if not is_last:
            kw["tools"] = SCOUTING_TOOLS
            kw["tool_choice"] = "auto"

        try:
            resp = litellm.completion(**kw)
        except Exception as exc:
            err_s = str(exc)
            logger.info("Native tool calling unavailable/failed on %s (%s); switching to parallel tool pre-fetch.", model_id, err_s[:160])
            native_failed = True
            bundle.error = err_s[:280]
            break

        for c in _extract_citations_from_response(resp):
            _add_citation(c.get("title") or c["url"], c["url"])

        choice = resp.choices[0]
        msg = choice.message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if tool_calls:
            bundle.used_native_tool_calling = True
            # Append assistant message with tool_calls cleanly
            tc_serialized = []
            parsed_calls: list[tuple[str, str, dict[str, Any]]] = []
            for tc in tool_calls:
                tc_id = str(getattr(tc, "id", None) or f"call_{len(tc_serialized)}")
                fn = getattr(tc, "function", None)
                fn_name = str(getattr(fn, "name", "") or "")
                raw_args = getattr(fn, "arguments", "{}") or "{}"
                try:
                    args_dict = json.loads(raw_args) if isinstance(raw_args, str) else (dict(raw_args) if isinstance(raw_args, dict) else {})
                except Exception:
                    args_dict = {}
                tc_serialized.append({
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args_dict)},
                })
                parsed_calls.append((tc_id, fn_name, args_dict))

            messages.append({
                "role": "assistant",
                "content": getattr(msg, "content", None) or "",
                "tool_calls": tc_serialized,
            })

            # Execute all tool calls requested by the LLM in parallel
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [(tc_id, fn_name, pool.submit(_exec_tool, fn_name, args_d)) for tc_id, fn_name, args_d in parsed_calls]
                for tc_id, fn_name, fut in futs:
                    try:
                        tool_out = fut.result(timeout=15)
                    except Exception as exc:
                        tool_out = json.dumps({"error": str(exc)[:140]})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": tool_out,
                    })
            continue

        # No tool calls: check if model answered prematurely without calling any tools at all
        raw_content = getattr(msg, "content", None)
        content_str = (
            "\n".join(str(p.get("text") or "") for p in raw_content if isinstance(p, dict)).strip()
            if isinstance(raw_content, list)
            else str(raw_content or "").strip()
        )
        reasoning_str = str(getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "").strip()

        if not bundle.tools_called:
            # Model skipped tools completely — trigger parallel tool gathering so answer is 100% grounded!
            native_failed = True
            break

        jblk = _extract_json_block(content_str, reasoning_str)
        if jblk:
            bundle.ok = True
            bundle.json_text = jblk
            return bundle
        # Empty content after tool calls -> break to grounded fallback synthesis
        native_failed = True
        break

    # Phase 2: Parallel Tool Execution + Single Grounded LiteLLM Synthesis (guarantees completeness on ALL models!)
    if native_failed or not bundle.ok:
        missing_tools = [
            t for t in ("fetch_espn_live_stats", "search_local_databases", "fetch_wikipedia_profile")
            if t not in bundle.tools_called
        ]
        tool_results: dict[str, str] = {}
        if missing_tools:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = {t: pool.submit(_exec_tool, t, {"player_name": player_name, "club_hint": club_hint}) for t in missing_tools}
                for t, fut in futs.items():
                    try:
                        tool_results[t] = fut.result(timeout=15)
                    except Exception as exc:
                        tool_results[t] = json.dumps({"error": str(exc)[:140]})

        # Build complete grounded synthesis prompt from all gathered tools
        dossier_parts: list[str] = []
        if bundle.espn_structured:
            dossier_parts.append("ESPN_LIVE_STATS:\n" + json.dumps(bundle.espn_structured, ensure_ascii=False))
        if bundle.local_data and bundle.local_data.get("found"):
            dossier_parts.append("LOCAL_DATABASES:\n" + json.dumps(bundle.local_data, ensure_ascii=False))
        for t, v in tool_results.items():
            if t == "fetch_wikipedia_profile" and '"found": true' in v.lower():
                dossier_parts.append("WIKIPEDIA_PROFILE:\n" + v)

        if dossier_parts:
            synth_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a strict sports data synthesizer. Merge ONLY verified facts from the provided tool outputs into a single valid JSON object. "
                        "NEVER fabricate missing metrics. position_group must be strictly 'DEF', 'MID', or 'FWD'. Output ONLY raw JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Player: '{player_name}'{f' ({club_hint})' if club_hint else ''}\n"
                        f"Return ONLY raw JSON with keys: {schema_keys}\n\n"
                        + "\n\n".join(dossier_parts)
                    ),
                },
            ]
            kw2 = _build_litellm_kwargs(
                provider=provider,
                api_key=api_key,
                base_url=base_url,
                model_id=model_id,
                messages=synth_messages,
                temperature=0.0,
                max_tokens=3600,
                timeout=35,
                json_mode=False,
                web_search=("openrouter.ai" in (base_url or "").lower() and not bundle.espn_structured),
            )
            try:
                resp2 = litellm.completion(**kw2)
                for c in _extract_citations_from_response(resp2):
                    _add_citation(c.get("title") or c["url"], c["url"])
                msg2 = resp2.choices[0].message
                c2 = str(getattr(msg2, "content", None) or "").strip()
                r2 = str(getattr(msg2, "reasoning_content", None) or getattr(msg2, "reasoning", None) or "").strip()
                jblk2 = _extract_json_block(c2, r2)
                if jblk2:
                    bundle.ok = True
                    bundle.json_text = jblk2
                    bundle.error = ""
                    return bundle
            except Exception as exc:
                bundle.error = str(exc)[:280]

    return bundle
