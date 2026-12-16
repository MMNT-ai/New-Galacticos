"""Full Multi-Turn Conversational Football Scouting AI Agent with Local RAG & Tool Calling.

Works in two modes seamlessly:
1. Live LLM Agency via LiteLLM (Gemini / Groq / OpenRouter / NVIDIA NIM / OpenAI / Cerebras / etc.)
   with native multi-round function calling over strictly allowlisted local database, ML, RAG & web tools.
2. Deterministic Offline Grounded Agency fallback (zero API key required, or when an external provider times out/429s)
   that parses Arabic & English scouting intents and runs the exact same verified backend tools.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Optional

from ..core.config import settings
from ..schemas.api import (
    AgentChatMessage,
    AgentChatResponse,
    AgentToolTrace,
    ComparePlayerEntry,
    ComparePlayersResponse,
    DatasetPoolKind,
    PlayerSummary,
    StyleTwinItem,
)
from .csv_repository import PlayerCSVRepository, normalize_text
from .espn_soccer import fetch_espn_player_stats
from .llm_router import _build_litellm_kwargs, is_local_ollama_url
from .ml_service import MLScoutingService
from .photo_index import PhotoIndex
from .scouting_extras import build_budget_xi
from .scouting_rag import ScoutingRAGIndex

logger = logging.getLogger(__name__)


AGENT_SYSTEM_PROMPT = """You are the Chief AI Football Scouting Agent for **New Galácticos** — a professional football analytics platform powered by:
- Dual datasets: **API Football** (7,033 outfield players across 36 leagues, 41/41 observed ML features) and **NextGen 2025/26** (17,724 unique players with Transfermarkt-style Market Value EUR, including 321 Egyptian Premier League players).
- **3 Trained ML/DL Models**:
  - Model 1: 11-Role Tactical Role Classifier (85.1% Top-1, 98.6% Top-2).
  - Model 2: Playing Style Matching (43-D Hybrid Tactical & 32-D Metric Autoencoder cosine similarity, filterable by league, country, age, market value, position, and role!).
  - Model 3: Age-Blind Zero-Shot U23 Breakout Detector & xRating (ROC-AUC 0.9434).

STRICT GROUNDING & CONVERSATION RULES:
1. Be natural, warm, and conversational like ChatGPT. If the user simply greets you or chats casually (e.g. "اهلا", "ازيك", "hi", "ما تكلمني"), reply naturally in their language WITHOUT calling any database tools!
2. Whenever the user asks about players, statistics, scouting, comparisons, style twins, or squad building, ALWAYS call the provided tools first. NEVER invent or hallucinate player stats, ratings, or market values from memory!
3. When the user asks for players similar to a reference player with filters (e.g., "similar to Messi in the Egyptian Premier League under 24"), ALWAYS call `find_similar_players` with `player_name`, `league`/`country`, `max_age`, `max_value_eur`, and `dataset="all"`.
4. When comparing 2 to 4 players, ALWAYS call `compare_players` so the user gets exact side-by-side numbers.
5. When a metric is missing/None, explicitly say "not recorded in this dataset" instead of guessing.
6. Reply in the same language & dialect as the user (natural Egyptian Arabic if they write in Egyptian Arabic, concise football-director English if they write in English).
7. Format responses cleanly with Markdown headings, bold names, bullet points, and short analytical insights."""


AGENT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "find_similar_players",
            "description": (
                "Run Model 2 Playing Style Matching to find players stylistically similar to a reference player "
                "(e.g. Lionel Messi, Mohamed Salah) filtered by league, country, age range, max market value EUR, "
                "position group, tactical role, or dataset pool (api_football, nextgen, or all)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "player_id": {"type": "integer", "description": "Optional exact player_id of the reference player."},
                    "player_name": {"type": "string", "description": "Name of the reference player, e.g. 'Lionel Messi' or 'Mohamed Salah'."},
                    "dataset": {"type": "string", "enum": ["all", "api_football", "nextgen"], "default": "all"},
                    "league": {"type": "string", "description": "League filter, e.g. 'Premier League (Egypt)', 'Premier League (EGY)', 'Egypt', 'Saudi Pro League', 'La Liga'."},
                    "country": {"type": "string", "description": "Country filter, e.g. 'Egypt', 'EGY', 'Brazil', 'Spain'."},
                    "position_group": {"type": "string", "enum": ["FW", "MF", "DF", "FWD", "MID", "DEF"]},
                    "tactical_role": {"type": "string", "description": "Optional role filter e.g. 'Playmaker', 'Goal_Threat_Winger'."},
                    "min_age": {"type": "integer"},
                    "max_age": {"type": "integer"},
                    "max_value_m": {"type": "number", "description": "Maximum market value in EUR millions, e.g. 5 for €5M."},
                    "min_minutes": {"type": "integer", "default": 180},
                    "same_position_only": {"type": "boolean", "default": True},
                    "limit": {"type": "integer", "default": 8},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_players",
            "description": "Search and filter players in API Football or NextGen datasets by name, league, country, position, tactical role, age, budget, or rating.",
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {"type": "string", "default": ""},
                    "dataset": {"type": "string", "enum": ["api_football", "nextgen"], "default": "nextgen"},
                    "league": {"type": "string"},
                    "country": {"type": "string"},
                    "position_group": {"type": "string", "enum": ["FW", "MF", "DF", "GK", "FWD", "MID", "DEF"]},
                    "tactical_role": {"type": "string"},
                    "min_age": {"type": "integer"},
                    "max_age": {"type": "integer"},
                    "max_value_m": {"type": "number", "description": "Max market value in EUR millions."},
                    "min_minutes": {"type": "integer", "default": 200},
                    "min_rating": {"type": "number"},
                    "sort_by": {"type": "string", "enum": ["relevance", "rating", "goals_p90", "assists_p90", "market_value_eur", "age", "minutes"], "default": "rating"},
                    "limit": {"type": "integer", "default": 8},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_player_profile",
            "description": "Load a player's full ML scouting report (Model 1 Tactical Role, Model 2 Top Style Twins, Model 3 xRating & U23 Breakout, Decision Score, and exact per-90 stats).",
            "parameters": {
                "type": "object",
                "properties": {
                    "player_id": {"type": "integer"},
                    "player_name": {"type": "string"},
                    "dataset": {"type": "string", "enum": ["all", "api_football", "nextgen"], "default": "all"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_players",
            "description": "Run a structured head-to-head comparison between 2 to 4 players across ML tactical roles, xRating, breakout probability, market value, and per-90 stats.",
            "parameters": {
                "type": "object",
                "properties": {
                    "player_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 2 to 4 player names to compare, e.g. ['Lamine Yamal', 'Bukayo Saka'].",
                    },
                    "player_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional list of exact player IDs to compare.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_budget_xi",
            "description": "Construct a data-driven Budget Starting XI under a transfer budget and max age, optionally restricted to a league or country.",
            "parameters": {
                "type": "object",
                "properties": {
                    "formation": {"type": "string", "enum": ["4-3-3", "4-2-3-1", "3-4-3"], "default": "4-3-3"},
                    "budget_m": {"type": "number", "default": 50.0, "description": "Total squad budget in EUR millions."},
                    "max_age": {"type": "integer", "default": 25},
                    "league": {"type": "string"},
                    "country": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_scouting_search",
            "description": "Retrieve grounded facts from New Galácticos local documentation (ML models, 11 roles, 41 features, CV pipeline) and semantic player profiles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_scout_player",
            "description": "Fetch live current-season statistics from ESPN Soccer API when a player is missing or outdated in local CSV datasets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "player_name": {"type": "string"},
                    "club_hint": {"type": "string"},
                },
                "required": ["player_name"],
            },
        },
    },
]


COMPARE_METRICS = [
    {"key": "rating", "label": "Rating"},
    {"key": "goals_p90", "label": "Goals / 90"},
    {"key": "assists_p90", "label": "Assists / 90"},
    {"key": "chances_created_p90", "label": "Key Passes / 90"},
    {"key": "shots_p90", "label": "Shots / 90"},
    {"key": "passes_p90", "label": "Passes / 90"},
    {"key": "dribbles_p90", "label": "Dribbles / 90"},
    {"key": "tackles_p90", "label": "Tackles / 90"},
    {"key": "interceptions_p90", "label": "Interceptions / 90"},
    {"key": "duels_won_p90", "label": "Duels Won / 90"},
]


def build_player_comparison(
    player_ids: list[int],
    *,
    report_builder: Callable[[int], Any],
) -> ComparePlayersResponse:
    entries: list[ComparePlayerEntry] = []
    for pid in player_ids[:4]:
        rep = report_builder(int(pid))
        p = rep.player
        m = rep.models
        ex = rep.extras
        stats_clean: dict[str, Optional[float]] = {}
        for mk in COMPARE_METRICS:
            k = mk["key"]
            v = p.rating if k == "rating" else rep.current_season_stats.get(k)
            stats_clean[k] = round(float(v), 2) if isinstance(v, (int, float)) else None
        entries.append(
            ComparePlayerEntry(
                player=p,
                primary_role=(m.tactical_role.primary_role if m else p.position),
                secondary_role=(m.tactical_role.secondary_role if m else None),
                x_rating=(m.u23_breakout.x_rating if m else None),
                breakout_prob_pct=(m.u23_breakout.breakout_prob_pct if m else None),
                decision_score=(m.decision.decision_score if m else None),
                recommendation=(m.decision.recommendation if m else None),
                stats=stats_clean,
                percentiles=rep.cohort_percentiles,
                value_verdict=(ex.value_model.verdict if ex else None),
            )
        )

    notes: list[str] = []
    if len(entries) >= 2:
        by_dec = [e for e in entries if e.decision_score is not None]
        if by_dec:
            best = max(by_dec, key=lambda x: x.decision_score or 0.0)
            notes.append(f"Highest Decision Score: {best.player.name} ({best.decision_score:.1f}/100, {best.recommendation}).")
        by_xr = [e for e in entries if e.x_rating is not None]
        if by_xr:
            best_xr = max(by_xr, key=lambda x: x.x_rating or 0.0)
            notes.append(f"Highest Model 3 xRating: {best_xr.player.name} ({best_xr.x_rating:.2f}).")
        by_mv = [e for e in entries if e.player.market_value_eur and e.player.market_value_eur > 0]
        if len(by_mv) >= 2:
            cheapest = min(by_mv, key=lambda x: x.player.market_value_eur or 1e12)
            notes.append(
                f"Lowest Market Valuation: {cheapest.player.name} (€{cheapest.player.market_value_eur/1e6:.2f}M)."  # type: ignore[operator]
            )
    return ComparePlayersResponse(players=entries, metric_keys=COMPARE_METRICS, summary_notes=notes)


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    return cleaned or text.strip()


def _normalize_arabic_player_alias(raw: str) -> str:
    """Translate common Arabic player names into Latin spelling for repository lookup."""
    mapping = {
        "ميسي": "Messi",
        "ليونيل ميسي": "Lionel Messi",
        "محمد صلاح": "Mohamed Salah",
        "صلاح": "Mohamed Salah",
        "مبابي": "Kylian Mbappe",
        "كيليان مبابي": "Kylian Mbappe",
        "هالاند": "Erling Haaland",
        "يامال": "Lamine Yamal",
        "لامين يامال": "Lamine Yamal",
        "بيلينجهام": "Jude Bellingham",
        "فينيسيوس": "Vinicius",
        "فيني": "Vinicius",
        "ساكا": "Bukayo Saka",
        "مودريتش": "Modric",
        "كروس": "Kroos",
        "دي بروين": "De Bruyne",
        "رودري": "Rodri",
        "بيدري": "Pedri",
        "جافي": "Gavi",
        "فودين": "Phil Foden",
        "بالمر": "Cole Palmer",
        "مرموش": "Omar Marmoush",
        "عمر مرموش": "Omar Marmoush",
        "زيزو": "Zizo",
        "امام عاشور": "Emam Ashour",
        "إمام عاشور": "Emam Ashour",
        "وسام ابو علي": "Wessam Abou Ali",
        "مصطفى محمد": "Mostafa Mohamed",
        "حكيمي": "Hakimi",
        "رونالدو": "Cristiano Ronaldo",
        "نيمار": "Neymar",
        "هاري كين": "Harry Kane",
        "كين": "Harry Kane",
        "ليفاندوفسكي": "Lewandowski",
        "رافينيا": "Raphinha",
        "برونو": "Bruno Fernandes",
        "فيرتز": "Florian Wirtz",
        "موسيالا": "Jamal Musiala",
    }
    s = raw.strip()
    for ar, en in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        if ar in s:
            return en
    return s


def _execute_tool(
    name: str,
    args: dict[str, Any],
    *,
    repo: PlayerCSVRepository,
    ml: MLScoutingService,
    rag: ScoutingRAGIndex,
    report_builder: Callable[[int], Any],
    collected_players: list[PlayerSummary],
    collected_similar: list[StyleTwinItem],
    collected_comparison: list[ComparePlayersResponse],
    collected_rag: list[str],
    active_player_id: Optional[int],
) -> tuple[str, dict[str, Any]]:
    """Run an allowlisted agent tool safely and return (human_summary, json_payload)."""
    if name == "find_similar_players":
        pid = args.get("player_id")
        pname = args.get("player_name")
        if not pid and not pname and active_player_id:
            pid = active_player_id
        if pname:
            pname = _normalize_arabic_player_alias(str(pname))
        ref = repo.resolve_player(player_id=pid, player_name=pname, dataset="all")
        if ref is None:
            return f"Player not found: {pname or pid}", {"error": f"Reference player '{pname or pid}' not found in API Football or NextGen datasets."}
        if not ref.ml_supported:
            return f"{ref.name} is a goalkeeper (outside outfield ML models).", {"error": f"{ref.name} is a GK; outfield Model 2 covers DEF/MID/FWD."}

        rep = report_builder(ref.player_id)
        max_val_eur = float(args["max_value_m"]) * 1_000_000.0 if args.get("max_value_m") is not None else None
        dataset = str(args.get("dataset") or "all")
        if dataset not in ("all", "api_football", "nextgen"):
            dataset = "all"

        items, ref_role, checked = ml.find_similar_players(
            rep.ml_feature_vector_41,
            repo=repo,
            exclude_name=ref.name,
            exclude_player_id=ref.player_id,
            dataset=dataset,
            league=args.get("league"),
            country=args.get("country"),
            position_group=args.get("position_group"),
            tactical_role=args.get("tactical_role"),
            min_age=args.get("min_age"),
            max_age=args.get("max_age"),
            max_value_eur=max_val_eur,
            min_minutes=int(args.get("min_minutes") or 0),
            same_position_only=bool(args.get("same_position_only", True)),
            limit=min(15, max(1, int(args.get("limit") or 8))),
        )
        # If strict same_position + min_minutes returned 0, relax min_minutes once automatically
        if not items and int(args.get("min_minutes") or 0) > 0:
            items, ref_role, checked = ml.find_similar_players(
                rep.ml_feature_vector_41,
                repo=repo,
                exclude_name=ref.name,
                exclude_player_id=ref.player_id,
                dataset=dataset,
                league=args.get("league"),
                country=args.get("country"),
                position_group=args.get("position_group"),
                tactical_role=args.get("tactical_role"),
                min_age=args.get("min_age"),
                max_age=args.get("max_age"),
                max_value_eur=max_val_eur,
                min_minutes=0,
                same_position_only=bool(args.get("same_position_only", True)),
                limit=min(15, max(1, int(args.get("limit") or 8))),
            )
        collected_similar.extend(items[:8])
        for it in items[:6]:
            s = repo.get_summary(it.player_id)
            if s is not None:
                collected_players.append(s)
        summary = f"Found {len(items)} style twins for {ref.name} ({ref_role}) across {checked:,} candidates."
        return summary, {
            "reference_player": {
                "player_id": ref.player_id,
                "name": ref.name,
                "team": ref.team,
                "league": ref.league,
                "position_group": ref.ml_position_group,
                "primary_role": ref_role,
                "age": ref.age,
                "rating": ref.rating,
            },
            "candidates_checked": checked,
            "matches": [
                {
                    "player_id": it.player_id,
                    "name": it.player_name,
                    "age": it.player_age,
                    "team": it.teams_played,
                    "league": it.league_name_clean,
                    "country": it.country,
                    "role": it.primary_tactical_role,
                    "similarity_pct": it.cosine_similarity_score,
                    "rating": it.games_rating,
                    "minutes": it.minutes,
                    "goals_p90": it.goals_p90,
                    "assists_p90": it.assists_p90,
                    "market_value_m": round(it.market_value_eur / 1e6, 2) if it.market_value_eur else None,
                    "dataset": it.dataset_source,
                }
                for it in items
            ],
        }

    if name == "search_players":
        ds: DatasetPoolKind = "api_football" if args.get("dataset") == "api_football" else "nextgen"
        max_val_eur = float(args["max_value_m"]) * 1_000_000.0 if args.get("max_value_m") is not None else None
        q_str = _normalize_arabic_player_alias(str(args.get("q") or ""))
        res = repo.search(
            q=q_str,
            dataset=ds,
            league=args.get("league"),
            country=args.get("country"),
            position_group=args.get("position_group"),
            tactical_role=args.get("tactical_role"),
            min_age=args.get("min_age"),
            max_age=args.get("max_age"),
            max_value_eur=max_val_eur,
            min_minutes=int(args.get("min_minutes") or 0),
            min_rating=args.get("min_rating"),
            sort_by=str(args.get("sort_by") or "rating"),
            page=1,
            page_size=min(15, max(1, int(args.get("limit") or 8))),
        )
        # Auto-fallback to the other dataset if 0 matches
        if res.total == 0:
            alt_ds: DatasetPoolKind = "nextgen" if ds == "api_football" else "api_football"
            alt = repo.search(
                q=q_str,
                dataset=alt_ds,
                league=args.get("league"),
                country=args.get("country"),
                position_group=args.get("position_group"),
                tactical_role=args.get("tactical_role"),
                min_age=args.get("min_age"),
                max_age=args.get("max_age"),
                max_value_eur=max_val_eur,
                min_minutes=int(args.get("min_minutes") or 0),
                min_rating=args.get("min_rating"),
                sort_by=str(args.get("sort_by") or "rating"),
                page=1,
                page_size=min(15, max(1, int(args.get("limit") or 8))),
            )
            if alt.total > 0:
                res = alt
                ds = alt_ds
        collected_players.extend(res.items[:6])
        summary = f"Searched {ds}: {res.total:,} matches (showing top {len(res.items)})."
        return summary, {
            "dataset": ds,
            "total": res.total,
            "players": [
                {
                    "player_id": p.player_id,
                    "name": p.name,
                    "age": p.age,
                    "team": p.team,
                    "league": p.league,
                    "country": p.country,
                    "position": p.position,
                    "rating": p.rating,
                    "minutes": p.minutes,
                    "goals_p90": p.goals_p90,
                    "assists_p90": p.assists_p90,
                    "chances_created_p90": p.chances_created_p90,
                    "tackles_p90": p.tackles_p90,
                    "market_value_m": round(p.market_value_eur / 1e6, 2) if p.market_value_eur else None,
                }
                for p in res.items
            ],
        }

    if name == "get_player_profile":
        pid = args.get("player_id")
        pname = _normalize_arabic_player_alias(str(args.get("player_name") or "")) if args.get("player_name") else None
        if not pid and not pname and active_player_id:
            pid = active_player_id
        p = repo.resolve_player(player_id=pid, player_name=pname, dataset=str(args.get("dataset") or "all"))
        if p is None:
            return f"Player not found: {pname or pid}", {"error": f"Player '{pname or pid}' not found in local datasets."}
        rep = report_builder(p.player_id)
        collected_players.append(rep.player)
        m = rep.models
        ex = rep.extras
        summary = f"Loaded full ML scouting report for {rep.player.name} ({rep.player.team})."
        return summary, {
            "player_id": rep.player.player_id,
            "name": rep.player.name,
            "age": rep.player.age,
            "team": rep.player.team,
            "league": rep.player.league,
            "country": rep.player.country,
            "position": rep.player.position,
            "market_value_m": round(rep.player.market_value_eur / 1e6, 2) if rep.player.market_value_eur else None,
            "rating": rep.player.rating,
            "minutes": rep.player.minutes,
            "stats": rep.current_season_stats,
            "tactical_role": m.tactical_role.model_dump() if m else None,
            "u23_breakout": m.u23_breakout.model_dump() if m else None,
            "decision": m.decision.model_dump() if m else None,
            "top_twins": [
                {"name": t.player_name, "team": t.teams_played, "league": t.league_name_clean, "similarity_pct": t.cosine_similarity_score}
                for t in (m.style_matching.tactical_twins[:5] if m else [])
            ],
            "value_verdict": ex.value_model.model_dump() if ex else None,
            "strengths": [s.model_dump() for s in (ex.strengths[:4] if ex else [])],
            "weaknesses": [w.model_dump() for w in (ex.weaknesses[:3] if ex else [])],
        }

    if name == "compare_players":
        ids: list[int] = [int(i) for i in (args.get("player_ids") or [])]
        for nm in (args.get("player_names") or []):
            p = repo.resolve_player(player_name=_normalize_arabic_player_alias(str(nm)), dataset="all")
            if p is not None and p.player_id not in ids:
                ids.append(p.player_id)
        if len(ids) < 2 and active_player_id and active_player_id not in ids:
            ids.insert(0, active_player_id)
        if len(ids) < 2:
            return "Need at least 2 valid players to compare.", {"error": "Could not resolve at least 2 players to compare."}
        comp = build_player_comparison(ids[:4], report_builder=report_builder)
        collected_comparison.append(comp)
        for e in comp.players:
            collected_players.append(e.player)
        names_str = " vs ".join(e.player.name for e in comp.players)
        return f"Compared {names_str}.", comp.model_dump()

    if name == "build_budget_xi":
        formation = str(args.get("formation") or "4-3-3")
        budget_m = float(args.get("budget_m") or 50.0)
        max_age = int(args.get("max_age") or 25)
        xi = build_budget_xi(
            repo,
            formation=formation,
            budget_eur=budget_m * 1_000_000.0,
            max_age=max_age,
            league=args.get("league"),
            country=args.get("country"),
        )
        for s in xi.slots[:6]:
            collected_players.append(s.player)
        summary = f"Built {xi.formation} Budget XI (€{xi.total_spent_eur/1e6:.1f}M / €{budget_m:.0f}M, avg rating {xi.avg_rating:.2f})."
        return summary, {
            "formation": xi.formation,
            "max_age": xi.max_age,
            "budget_m": round(xi.budget_eur / 1e6, 2),
            "spent_m": round(xi.total_spent_eur / 1e6, 2),
            "avg_rating": xi.avg_rating,
            "slots": [
                {
                    "slot": s.slot,
                    "player_id": s.player.player_id,
                    "name": s.player.name,
                    "age": s.player.age,
                    "team": s.player.team,
                    "league": s.player.league,
                    "rating": s.player.rating,
                    "market_value_m": round((s.player.market_value_eur or 0) / 1e6, 2),
                }
                for s in xi.slots
            ],
        }

    if name == "rag_scouting_search":
        q = str(args.get("query") or "")
        top_k = min(8, max(2, int(args.get("top_k") or 5)))
        docs = rag.search_knowledge(q, top_k=min(4, top_k))
        players = rag.search_players_semantic(q, top_k=top_k)
        for d in docs:
            if d["source"] not in collected_rag:
                collected_rag.append(d["source"])
        summary = f"Retrieved {len(docs)} knowledge chunks and {len(players)} player profiles from local RAG."
        return summary, {"knowledge": docs, "players": players}

    if name == "web_scout_player":
        pname = _normalize_arabic_player_alias(str(args.get("player_name") or ""))
        club = args.get("club_hint")
        try:
            espn = fetch_espn_player_stats(pname, club_hint=club)
            if espn and espn.found:
                summary = f"Fetched live ESPN stats for {espn.name} ({espn.club or 'Unknown'})."
                return summary, {
                    "found": True,
                    "name": espn.name,
                    "club": espn.club,
                    "league": espn.league,
                    "age": espn.age,
                    "appearances": espn.appearances,
                    "minutes": espn.minutes,
                    "goals": espn.goals,
                    "assists": espn.assists,
                    "shots": espn.shots,
                    "shots_on_target": espn.shots_on_target,
                    "url": espn.url,
                }
        except Exception as exc:
            logger.debug("web_scout_player ESPN error: %s", exc)
        return f"No live ESPN stats found for {pname}.", {"found": False, "note": f"Could not verify live ESPN stats for {pname}."}

    return f"Unknown tool: {name}", {"error": f"Tool '{name}' is not allowlisted."}


def _extract_geo_from_text(text: str) -> tuple[Optional[str], Optional[str]]:
    """Detect league or country filter from Arabic/English user prompt."""
    t = text.lower()
    geo_map = [
        (["الدوري المصري", "المصري", "مصر", "egypt", "egyptian", "egy"], "Egypt", "Egypt"),
        (["الدوري السعودي", "السعودي", "السعودية", "روشن", "saudi", "ksa"], "Saudi", "Saudi"),
        (["الدوري المغربي", "المغربي", "المغرب", "البطولة", "morocco", "botola"], "Morocco", "Morocco"),
        (["الدوري القطري", "القطري", "قطر", "qatar"], "Qatar", "Qatar"),
        (["الدوري الانجليزي", "الانجليزي", "البريميرليج", "premier league eng", "england"], "Premier League", "England"),
        (["الدوري الاسباني", "الاسباني", "لاليغا", "la liga", "spain"], "La Liga", "Spain"),
        (["الدوري الايطالي", "الايطالي", "سيري", "serie a", "italy"], "Serie A", "Italy"),
        (["الدوري الالماني", "الالماني", "بوندسليجا", "bundesliga", "germany"], "Bundesliga", "Germany"),
        (["الدوري الفرنسي", "الفرنسي", "ligue 1", "france"], "Ligue 1", "France"),
        (["البرازيل", "البرازيلي", "brazil"], "Brazil", "Brazil"),
        (["الارجنتين", "argentina"], "Argentina", "Argentina"),
        (["البرتغال", "البرتغالي", "portugal"], "Portugal", "Portugal"),
        (["هولندا", "الهولندي", "eredivisie", "netherlands", "dutch"], "Eredivisie", "Netherlands"),
        (["تركيا", "التركي", "turkey"], "Turkey", "Turkey"),
        (["بلجيكا", "belgium"], "Belgium", "Belgium"),
        (["امريكا", "mls", "usa"], "MLS", "USA"),
    ]
    for keywords, lg, ct in geo_map:
        if any(k in t or k in text for k in keywords):
            return lg, ct
    return None, None


def _extract_age_budget_pos(text: str) -> tuple[Optional[int], Optional[float], Optional[str]]:
    max_age: Optional[int] = None
    max_val_m: Optional[float] = None
    pos: Optional[str] = None

    m_age = re.search(r"(?:تحت|أقل من|اقل من|under|below|u-?|<=?)\s*(\d{2})\b", text, re.IGNORECASE)
    if m_age:
        v = int(m_age.group(1))
        if 16 <= v <= 38:
            max_age = v
    elif any(k in text.lower() for k in ("u23", "تحت 23", "شاب", "ناشئ", "شباب")):
        max_age = 23
    elif "u21" in text.lower():
        max_age = 21

    m_val = re.search(r"(?:€|بـ?|تحت|under|budget|ميزانية|اقل من|أقل من)\s*(\d+(?:\.\d+)?)\s*(?:m|مليون|million)", text, re.IGNORECASE)
    if m_val:
        max_val_m = float(m_val.group(1))

    t_low = text.lower()
    if any(k in t_low or k in text for k in ("مهاجم", "جناح", "striker", "winger", "forward", "fwd", "fw")):
        pos = "FW"
    elif any(k in t_low or k in text for k in ("وسط", "صانع العاب", "صانع ألعاب", "midfielder", "playmaker", "mid", "mf", "cdm", "cam")):
        pos = "MF"
    elif any(k in t_low or k in text for k in ("مدافع", "ظهير", "defender", "fullback", "center back", "cb", "def", "df")):
        pos = "DF"
    return max_age, max_val_m, pos


def _run_offline_deterministic_agent(
    user_text: str,
    *,
    lang: str,
    active_player_id: Optional[int],
    active_dataset: DatasetPoolKind,
    repo: PlayerCSVRepository,
    ml: MLScoutingService,
    rag: ScoutingRAGIndex,
    report_builder: Callable[[int], Any],
) -> AgentChatResponse:
    """Deterministic zero-hallucination Scouting Agent when no external LLM key is active or LLM fails."""
    is_ar = lang == "ar" or bool(re.search(r"[\u0600-\u06FF]", user_text))
    traces: list[AgentToolTrace] = []
    rec_players: list[PlayerSummary] = []
    sim_items: list[StyleTwinItem] = []
    comp_list: list[ComparePlayersResponse] = []
    rag_sources: list[str] = []

    lg_filter, ct_filter = _extract_geo_from_text(user_text)
    max_age, max_val_m, pos_filter = _extract_age_budget_pos(user_text)
    t_low = user_text.lower().strip()

    # 0. Casual greeting / small-talk guard (never run player search on "اهلا" or "hi")
    greeting_hits = (
        "اهلا", "أهلا", "اهلين", "السلام", "ازيك", "إزيك", "عامل ايه", "صباح", "مساء",
        "مرحبا", "هاي", "هلو", "ما تكلمني", "اتكلم", "تكلمني", "مين انت", "انت مين",
        "hi", "hello", "hey", "how are you", "who are you",
    )
    if len(t_low) <= 45 and any(g in t_low or g in user_text for g in greeting_hits) and not (lg_filter or ct_filter or max_age or max_val_m or pos_filter):
        greet_reply = (
            "أهلاً بيك يا باشا! 👋 أنا وكيل الكشافة الذكي الخاص بـ **New Galácticos**.\n\n"
            "قولي بتدور على إيه النهاردة وأنا أساعدك فوراً من الداتا الحقيقية (24,757 لاعب + 3 نماذج ML):\n"
            "- **شبيه أي نجم بفلتر دوري وسن:** مثلاً *\"هات لاعب مشابه لميسي في الدوري المصري تحت 24\"*\n"
            "- **مقارنة مباشرة بين لاعبين:** مثلاً *\"قارن بين محمد صلاح ولامين يامال\"*\n"
            "- **كشافة مفلترة:** مثلاً *\"أفضل جناح تحت 23 سنة في الدوري المصري\"*\n"
            "- **بناء تشكيلة بميزانية:** مثلاً *\"اعمل تشكيلة 4-3-3 بـ 40 مليون\"*"
            if is_ar
            else "Hey! 👋 I'm the **New Galácticos** Chief AI Scouting Agent.\n\n"
            "Tell me what you're looking for — I'm connected directly to **API FB (7,033)**, **NextGen (17,724)**, and all 3 ML models:\n"
            "- **Filtered Style Twins:** *\"Find players similar to Messi in Egypt under 24\"*\n"
            "- **Head-to-Head Compare:** *\"Compare Lamine Yamal vs Bukayo Saka\"*\n"
            "- **Budget XI Builder:** *\"Build a €40M U23 4-3-3 XI\"*"
        )
        return AgentChatResponse(
            reply=greet_reply,
            provider_used="grounded_offline_agent",
            suggested_followups=[
                "هات لاعب مشابه لميسي في الدوري المصري تحت 25 سنة" if is_ar else "Find players similar to Messi in Egypt under 25",
                "قارن بين Lamine Yamal و Bukayo Saka" if is_ar else "Compare Lamine Yamal vs Bukayo Saka",
            ],
        )

    # 1. Comparison Intent
    is_compare = any(k in t_low or k in user_text for k in ("compare", " vs ", "versus", "قارن", "مقارنة", "مقارنه", "ولا ", "أفضل من", "افضل من"))
    if is_compare:
        # Try splitting around vs / و / مع / and / ,
        cleaned = re.sub(r"(?:قارن\s*(?:بين|لي)?|مقارنة\s*(?:بين)?|compare\s*(?:between)?)", "", user_text, flags=re.IGNORECASE).strip()
        parts = [p.strip(" ؟?!.,") for p in re.split(r"\s+(?:vs\.?|versus|and|و|مع|ولا)\s+|,", cleaned, flags=re.IGNORECASE) if len(p.strip()) >= 2]
        resolved_names: list[str] = []
        for pt in parts[:4]:
            en_pt = _normalize_arabic_player_alias(pt)
            p_hit = repo.resolve_player(player_name=en_pt, dataset="all")
            if p_hit is not None and p_hit.name not in resolved_names:
                resolved_names.append(p_hit.name)
        if len(resolved_names) >= 2 or (len(resolved_names) == 1 and active_player_id):
            args = {"player_names": resolved_names}
            summary, payload = _execute_tool(
                "compare_players", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                collected_players=rec_players, collected_similar=sim_items,
                collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
            )
            traces.append(AgentToolTrace(tool="compare_players", arguments=args, summary=summary))
            if comp_list:
                comp = comp_list[0]
                lines = [
                    f"**{'مقارنة مباشرة (ML + Stats)' if is_ar else 'Head-to-Head Scouting Comparison'}**",
                    "",
                ]
                for e in comp.players:
                    mv_s = f"€{e.player.market_value_eur/1e6:.1f}M" if e.player.market_value_eur else "N/A"
                    lines.append(
                        f"- **{e.player.name}** ({e.player.team} · {e.player.league}, Age {e.player.age or '—'}, {mv_s}): "
                        f"Role `{(e.primary_role or '').replace('_', ' ')}` · Rating **{e.player.rating or '—'}** · "
                        f"xRating **{e.x_rating or '—'}** · Decision **{e.decision_score or '—'}/100** · "
                        f"G/90 `{e.stats.get('goals_p90')}` · A/90 `{e.stats.get('assists_p90')}` · KP/90 `{e.stats.get('chances_created_p90')}`"
                    )
                if comp.summary_notes:
                    lines.append("")
                    lines.extend(f"• {n}" for n in comp.summary_notes)
                return AgentChatResponse(
                    reply="\n".join(lines),
                    provider_used="grounded_offline_agent",
                    tools_called=traces,
                    recommended_players=rec_players[:6],
                    comparison=comp,
                    rag_sources=rag_sources,
                    suggested_followups=[
                        f"Find players similar to {comp.players[0].player.name} under €15M" if not is_ar else f"هات لاعيبة شبه {comp.players[0].player.name} في الدوري المصري",
                        "Build a €40M U23 4-3-3 XI" if not is_ar else "اعمل تشكيلة 4-3-3 تحت 23 سنة بميزانية 40 مليون",
                    ],
                )

    # 2. Similarity Intent ("مشابه لـ ميسي في الدوري المصري تحت 24" / "similar to Messi in Egypt")
    is_similar = any(k in t_low or k in user_text for k in ("similar", "like ", "twin", "replacement", "شبيه", "مشابه", "شبه", "زي ", "مثل ", "بديل"))
    if is_similar:
        # Extract reference player name cleanly
        ref_candidate: Optional[str] = None
        m_sim = re.search(
            r"(?:similar\s+to|like|replacement\s+for|twin\s+of|مشابه\s*(?:لـ|ل|لي)?|شبيه\s*(?:لـ|ل|لي)?|شبه|زي|مثل|بديل)\s+([^\d,،]+?)(?:\s+(?:في|in|from|تحت|under|اقل|أقل|بـ|with|age|من|بميزانية)|$)",
            user_text,
            flags=re.IGNORECASE,
        )
        if m_sim:
            ref_candidate = _normalize_arabic_player_alias(m_sim.group(1).strip())
        if not ref_candidate:
            ref_candidate = _normalize_arabic_player_alias(user_text)
        # Verify reference player exists or fallback to active_player_id
        ref_p = repo.resolve_player(player_name=ref_candidate, dataset="all") if ref_candidate else None
        if ref_p is None and active_player_id:
            ref_p = repo.resolve_player(player_id=active_player_id, dataset="all")
        if ref_p is not None:
            args = {
                "player_id": ref_p.player_id,
                "player_name": ref_p.name,
                "dataset": "all",
                "league": lg_filter,
                "country": ct_filter,
                "position_group": pos_filter,
                "max_age": max_age,
                "max_value_m": max_val_m,
                "min_minutes": 180,
                "limit": 8,
            }
            summary, payload = _execute_tool(
                "find_similar_players", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                collected_players=rec_players, collected_similar=sim_items,
                collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
            )
            traces.append(AgentToolTrace(tool="find_similar_players", arguments={k: v for k, v in args.items() if v is not None}, summary=summary))
            matches = payload.get("matches") or []
            filt_desc = ", ".join(
                x for x in [
                    f"League/Country: {lg_filter or ct_filter}" if (lg_filter or ct_filter) else "",
                    f"Age ≤ {max_age}" if max_age else "",
                    f"Value ≤ €{max_val_m}M" if max_val_m else "",
                ] if x
            ) or ("All Leagues" if not is_ar else "كل الدوريات")
            if matches:
                top1 = matches[0]
                top_val_str = f"€{top1['market_value_m']}M" if top1.get("market_value_m") else ("قيمة غير مسجلة" if is_ar else "unlisted value")
                header = (
                    f"### أقرب اللاعبين ستايل لـ {ref_p.name}\n\n"
                    f"تم تحليل **{payload.get('candidates_checked', 0):,}** مرشح عبر **Model 2** وفق الفلاتر ({filt_desc}). "
                    f"يتصدر القائمة **{top1['name']}** ({top1['team']}) بنسبة تطابق **{top1['similarity_pct']}%** "
                    f"(تقييم `{top1.get('rating') or '—'}` · {top_val_str})."
                    if is_ar
                    else f"### Closest Style Twins to {ref_p.name}\n\n"
                    f"Scanned **{payload.get('candidates_checked', 0):,}** candidates via **Model 2** ({filt_desc}). "
                    f"**{top1['name']}** ({top1['team']}) leads with **{top1['similarity_pct']}%** tactical similarity "
                    f"(Rating `{top1.get('rating') or '—'}` · {top_val_str})."
                )
                lines = [header, ""]
                for idx, it in enumerate(matches[:5], 1):
                    age_s = f"{int(round(it['age']))}y" if it.get("age") is not None else "—"
                    mv_s = f"€{it['market_value_m']}M" if it.get("market_value_m") else "—"
                    parts_m = [f"**{it['similarity_pct']}% match**"]
                    if it.get("rating") is not None:
                        parts_m.append(f"Rating `{it['rating']}`")
                    if it.get("goals_p90") is not None:
                        parts_m.append(f"G/90 `{it['goals_p90']}`")
                    if it.get("assists_p90") is not None:
                        parts_m.append(f"A/90 `{it['assists_p90']}`")
                    lines.append(
                        f"{idx}. **{it['name']}** ({it['team']} · {it['league']}, {age_s}, {mv_s}) — " + " · ".join(parts_m)
                    )
                if len(matches) > 5:
                    lines.append("")
                    lines.append(
                        f"> تم عرض أفضل 5 ملخصات بالأعلى مع البطاقات التفاعلية الكاملة بالأسفل — اضغط على أي لاعب لفتح التقرير الكامل أو المقارنة."
                        if is_ar
                        else f"> Showing top 5 highlights above with full interactive scouting cards below — click any player to open their full ML report."
                    )
                return AgentChatResponse(
                    reply="\n".join(lines),
                    provider_used="grounded_offline_agent",
                    tools_called=traces,
                    recommended_players=rec_players[:6],
                    similar_results=sim_items[:8],
                    rag_sources=rag_sources,
                    suggested_followups=[
                        f"قارن بين {matches[0]['name']} و {matches[1]['name']}" if (is_ar and len(matches) >= 2) else (f"Compare {matches[0]['name']} vs {matches[1]['name']}" if len(matches) >= 2 else f"Tell me more about {matches[0]['name']}"),
                        f"هات تقرير {matches[0]['name']} الكامل" if is_ar else f"Show full scouting report for {matches[0]['name']}",
                    ],
                )
            else:
                msg = (
                    f"ملقيناش لاعبين مطابقين لكل الفلاتر ({filt_desc}) لشبيه **{ref_p.name}**. جرب توسيع السن أو اختيار كل الدوريات."
                    if is_ar
                    else f"No players matched all filters ({filt_desc}) for **{ref_p.name}**. Try relaxing the age or league filter."
                )
                return AgentChatResponse(
                    reply=msg,
                    provider_used="grounded_offline_agent",
                    tools_called=traces,
                    suggested_followups=[f"Similar to {ref_p.name} in all leagues" if not is_ar else f"لاعب مشابه لـ {ref_p.name} في كل الدوريات"],
                )

    # 3. Budget XI Intent
    if any(k in t_low or k in user_text for k in ("budget xi", "starting xi", "تشكيلة", "تشكيله", "4-3-3", "4-2-3-1", "3-4-3", "squad")):
        form_m = re.search(r"(4-3-3|4-2-3-1|3-4-3)", user_text)
        args = {
            "formation": form_m.group(1) if form_m else "4-3-3",
            "budget_m": max_val_m or 50.0,
            "max_age": max_age or 25,
            "league": lg_filter,
            "country": ct_filter,
        }
        summary, payload = _execute_tool(
            "build_budget_xi", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="build_budget_xi", arguments={k: v for k, v in args.items() if v is not None}, summary=summary))
        lines = [
            f"**{payload['formation']} Budget XI** (€{payload['spent_m']}M / €{payload['budget_m']}M · Avg Rating **{payload['avg_rating']}**):",
            "",
        ]
        for s in payload.get("slots", []):
            lines.append(f"- `{s['slot']}` **{s['name']}** ({s['team']}, Age {s['age']}, €{s['market_value_m']}M, Rating {s['rating']})")
        return AgentChatResponse(
            reply="\n".join(lines),
            provider_used="grounded_offline_agent",
            tools_called=traces,
            recommended_players=rec_players[:6],
            suggested_followups=["Compare top two forwards in this XI", "Build a €25M U21 4-2-3-1 XI"],
        )

    # 4. RAG / Methodology / Platform Knowledge Questions
    if any(k in t_low or k in user_text for k in ("model ", "موديل", "xgboost", "catboost", "homography", "yolo", "rf-detr", "rfdetr", "41 feature", "mnar", "xrating", "how does", "ازاي", "شرح", "taxonomy", "roles")):
        args = {"query": user_text, "top_k": 4}
        summary, payload = _execute_tool(
            "rag_scouting_search", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="rag_scouting_search", arguments=args, summary=summary))
        docs = payload.get("knowledge") or []
        if docs:
            lines = [f"**{'إجابة موثّقة من قاعدة المعرفة (Local RAG)' if is_ar else 'Grounded Answer from Local RAG Knowledge Base'}**", ""]
            for d in docs[:3]:
                lines.append(f"### {d['title']}\n{d['text']}\n*(Source: `{d['source']}`)*\n")
            return AgentChatResponse(
                reply="\n".join(lines),
                provider_used="grounded_offline_agent",
                tools_called=traces,
                rag_sources=rag_sources,
                suggested_followups=["Find players similar to Messi in Egypt", "Compare Lamine Yamal vs Bukayo Saka"],
            )

    # 5. Filtered Player Search OR Single Player Profile
    if lg_filter or ct_filter or max_age or max_val_m or pos_filter:
        args = {
            "dataset": "nextgen" if (max_val_m or lg_filter == "Egypt") else active_dataset,
            "league": lg_filter,
            "country": ct_filter,
            "position_group": pos_filter,
            "max_age": max_age,
            "max_value_m": max_val_m,
            "min_minutes": 200,
            "sort_by": "rating",
            "limit": 8,
        }
        summary, payload = _execute_tool(
            "search_players", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="search_players", arguments={k: v for k, v in args.items() if v is not None}, summary=summary))
        players = payload.get("players") or []
        if players:
            lines = [f"**{'نتائج البحث المفلترة' if is_ar else 'Filtered Scouting Results'}** ({payload['total']:,} total):", ""]
            for i, p in enumerate(players, 1):
                mv_s = f"€{p['market_value_m']}M" if p.get("market_value_m") else "—"
                lines.append(
                    f"{i}. **{p['name']}** ({p['team']} · {p['league']}, Age {p.get('age') or '—'}, {mv_s}) — "
                    f"Rating **{p.get('rating') or '—'}** · G/90 `{p.get('goals_p90')}` · A/90 `{p.get('assists_p90')}`"
                )
            return AgentChatResponse(
                reply="\n".join(lines),
                provider_used="grounded_offline_agent",
                tools_called=traces,
                recommended_players=rec_players[:6],
                suggested_followups=[
                    f"Compare {players[0]['name']} vs {players[1]['name']}" if len(players) >= 2 else f"Profile of {players[0]['name']}",
                    f"Find players similar to {players[0]['name']}" if not is_ar else f"هات لاعيبة شبيهة لـ {players[0]['name']}",
                ],
            )

    # 6. Active Player or Named Player Profile Fallback + RAG
    en_alias = _normalize_arabic_player_alias(user_text)
    p_hit = repo.resolve_player(player_id=active_player_id, player_name=(en_alias if not active_player_id else None), dataset="all")
    if p_hit is None:
        rag_p = rag.search_players_semantic(user_text, top_k=3)
        if rag_p:
            p_hit = repo.resolve_player(player_id=rag_p[0]["player_id"])

    if p_hit is not None:
        args = {"player_id": p_hit.player_id}
        summary, payload = _execute_tool(
            "get_player_profile", args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
            collected_players=rec_players, collected_similar=sim_items,
            collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
        )
        traces.append(AgentToolTrace(tool="get_player_profile", arguments=args, summary=summary))
        role = (payload.get("tactical_role") or {}).get("primary_role", p_hit.position).replace("_", " ")
        dec = payload.get("decision") or {}
        u23 = payload.get("u23_breakout") or {}
        twins = payload.get("top_twins") or []
        twin_str = ", ".join(f"{t['name']} ({t['similarity_pct']}%)" for t in twins[:3]) or "—"
        reply = (
            f"**{p_hit.name}** ({p_hit.team} · {p_hit.league}, Age {p_hit.age or '—'})\n\n"
            f"- **Tactical Role:** {role}\n"
            f"- **Rating / xRating:** {p_hit.rating or '—'} / {u23.get('x_rating', '—')}\n"
            f"- **Decision Score:** {dec.get('decision_score', '—')}/100 ({dec.get('recommendation', '—')})\n"
            f"- **Output / 90:** Goals `{p_hit.goals_p90}` · Assists `{p_hit.assists_p90}` · Key Passes `{p_hit.chances_created_p90}`\n"
            f"- **Top Style Twins:** {twin_str}"
        )
        return AgentChatResponse(
            reply=reply,
            provider_used="grounded_offline_agent",
            tools_called=traces,
            recommended_players=rec_players[:6],
            suggested_followups=[
                f"Find players similar to {p_hit.name} in Egypt under 24" if not is_ar else f"هات لاعب مشابه لـ {p_hit.name} في الدوري المصري تحت 24",
                f"Compare {p_hit.name} with Mohamed Salah" if not is_ar else f"قارن بين {p_hit.name} و محمد صلاح",
            ],
        )

    # Final fallback: helpful onboarding prompt
    help_msg = (
        "أهلاً بك في **New Galácticos AI Scouting Agency**! تقدر تسألني مباشرة عن:\n"
        "- **شبيه أي لاعب بفلتر دوري وسن:** مثلاً `هات لاعب مشابه لميسي في الدوري المصري تحت 24 سنة`\n"
        "- **مقارنة بين لاعبين:** مثلاً `قارن بين Lamine Yamal و Bukayo Saka`\n"
        "- **بحث مفلتر:** مثلاً `أفضل جناح تحت 23 سنة في الدوري المصري`\n"
        "- **بناء تشكيلة بميزانية:** مثلاً `اعمل تشكيلة 4-3-3 تحت 25 سنة بميزانية 40 مليون`"
        if is_ar
        else "Welcome to **New Galácticos AI Scouting Agency**! Try asking:\n"
        "- **Filtered Style Twins:** `Find players similar to Messi in the Egyptian Premier League under 24`\n"
        "- **Head-to-Head Comparison:** `Compare Lamine Yamal vs Bukayo Saka`\n"
        "- **Filtered Scouting Search:** `Best U23 winger in Saudi Pro League under €15M`\n"
        "- **Budget XI:** `Build a €40M U23 4-3-3 XI`"
    )
    return AgentChatResponse(
        reply=help_msg,
        provider_used="grounded_offline_agent",
        suggested_followups=[
            "لاعب مشابه لميسي في الدوري المصري تحت 24" if is_ar else "Players similar to Messi in Egyptian Premier League under 24",
            "قارن بين Lamine Yamal و Bukayo Saka" if is_ar else "Compare Lamine Yamal vs Bukayo Saka",
        ],
    )


def run_scouting_agent_chat(
    messages: list[AgentChatMessage],
    *,
    lang: str,
    active_player_id: Optional[int],
    active_dataset: DatasetPoolKind,
    max_tool_rounds: int,
    repo: PlayerCSVRepository,
    ml: MLScoutingService,
    photos: PhotoIndex,
    rag: ScoutingRAGIndex,
    report_builder: Callable[[int], Any],
) -> AgentChatResponse:
    """Execute a full multi-turn conversational Scouting Agent turn (LiteLLM + RAG + Tools -> Offline fallback)."""
    latest_user = ""
    for m in reversed(messages):
        if m.role == "user":
            latest_user = m.content.strip()
            break

    rt = settings.get_ai_runtime()
    api_key = str(rt.get("api_key") or "").strip()
    provider = str(rt.get("provider") or "none")
    base_url = rt.get("base_url")
    model_id = str(rt.get("model") or rt.get("model_name") or "").strip()
    can_call_llm = (provider != "none") and (bool(api_key) or is_local_ollama_url(base_url))

    if not can_call_llm or not model_id:
        return _run_offline_deterministic_agent(
            latest_user,
            lang=lang,
            active_player_id=active_player_id,
            active_dataset=active_dataset,
            repo=repo,
            ml=ml,
            rag=rag,
            report_builder=report_builder,
        )

    # Pre-fetch lightweight local RAG context to ground the LLM immediately
    rag_docs = rag.search_knowledge(latest_user, top_k=2)
    rag_sources = [d["source"] for d in rag_docs]
    rag_context_str = "\n".join(f"- [{d['source']}]: {d['text']}" for d in rag_docs) if rag_docs else "None"

    active_ctx = ""
    if active_player_id is not None:
        ap = repo.resolve_player(player_id=active_player_id, dataset="all")
        if ap is not None:
            active_ctx = f"\nActive player currently open on screen: {ap.name} (player_id={ap.player_id}, {ap.team}, {ap.league})."

    sys_msg = (
        f"{AGENT_SYSTEM_PROMPT}\n"
        f"Preferred UI language: {'Arabic' if lang == 'ar' else 'English'}. Active dataset pill: {active_dataset}.{active_ctx}\n\n"
        f"Relevant Local RAG Knowledge:\n{rag_context_str}"
    )

    llm_messages: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    for msg in messages[-14:]:
        llm_messages.append({"role": msg.role, "content": msg.content})

    traces: list[AgentToolTrace] = []
    rec_players: list[PlayerSummary] = []
    sim_items: list[StyleTwinItem] = []
    comp_list: list[ComparePlayersResponse] = []

    try:
        import litellm

        litellm.suppress_debug_info = True
        model_label = f"litellm:{model_id or provider}"
        final_reply = ""
        for _round in range(max_tool_rounds):
            kw = _build_litellm_kwargs(
                provider=provider,
                api_key=api_key or None,
                base_url=base_url,
                model_id=model_id,
                messages=llm_messages,
                temperature=0.3,
                max_tokens=1600,
                timeout=60,
            )
            kw["tools"] = AGENT_TOOLS_SCHEMA
            kw["tool_choice"] = "auto"
            try:
                resp = litellm.completion(**kw)
            except Exception as tool_exc:
                # Some endpoints/models reject function-calling `tools` param -> retry once as direct chat
                if _round == 0:
                    logger.info("Tool-calling call failed (%s); retrying plain chat completion on %s.", tool_exc, model_id)
                    kw.pop("tools", None)
                    kw.pop("tool_choice", None)
                    resp = litellm.completion(**kw)
                else:
                    raise
            choice = resp.choices[0]
            msg_obj = choice.message
            tool_calls = getattr(msg_obj, "tool_calls", None) or []
            content_text = str(getattr(msg_obj, "content", "") or "")

            if not tool_calls:
                final_reply = _strip_think_tags(content_text)
                break

            # Append assistant message with tool_calls
            llm_messages.append(
                {
                    "role": "assistant",
                    "content": content_text,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls[:4]:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                except Exception:
                    fn_args = {}
                summary, payload = _execute_tool(
                    fn_name,
                    fn_args,
                    repo=repo,
                    ml=ml,
                    rag=rag,
                    report_builder=report_builder,
                    collected_players=rec_players,
                    collected_similar=sim_items,
                    collected_comparison=comp_list,
                    collected_rag=rag_sources,
                    active_player_id=active_player_id,
                )
                traces.append(AgentToolTrace(tool=fn_name, arguments=fn_args, summary=summary))
                llm_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": json.dumps(payload, ensure_ascii=False)[:10000],
                    }
                )

        if not final_reply:
            # Final synthesis turn without tools
            kw2 = _build_litellm_kwargs(
                provider=provider,
                api_key=api_key or None,
                base_url=base_url,
                model_id=model_id,
                messages=llm_messages,
                temperature=0.25,
                max_tokens=1600,
                timeout=60,
            )
            resp2 = litellm.completion(**kw2)
            final_reply = _strip_think_tags(str(getattr(resp2.choices[0].message, "content", "") or ""))

        if not final_reply:
            raise RuntimeError("Empty reply from LLM")

        # Deduplicate recommended players
        uniq_players: list[PlayerSummary] = []
        seen_ids: set[int] = set()
        for p in rec_players:
            if p.player_id not in seen_ids:
                seen_ids.add(p.player_id)
                uniq_players.append(p)

        is_ar = lang == "ar" or bool(re.search(r"[\u0600-\u06FF]", latest_user))
        followups: list[str] = []
        if len(uniq_players) >= 2:
            followups.append(
                f"قارن بين {uniq_players[0].name} و {uniq_players[1].name}"
                if is_ar
                else f"Compare {uniq_players[0].name} vs {uniq_players[1].name}"
            )
        if uniq_players:
            followups.append(
                f"هات تقرير {uniq_players[0].name} الكامل"
                if is_ar
                else f"Give me the full tactical breakdown of {uniq_players[0].name}"
            )

        return AgentChatResponse(
            reply=final_reply,
            provider_used=model_label,
            tools_called=traces,
            recommended_players=uniq_players[:6],
            similar_results=sim_items[:8],
            comparison=(comp_list[-1] if comp_list else None),
            rag_sources=rag_sources,
            suggested_followups=followups[:3],
        )
    except Exception as exc:
        logger.warning("Live LLM Agent failed (%s); falling back to grounded offline agent.", exc)
        fallback = _run_offline_deterministic_agent(
            latest_user,
            lang=lang,
            active_player_id=active_player_id,
            active_dataset=active_dataset,
            repo=repo,
            ml=ml,
            rag=rag,
            report_builder=report_builder,
        )
        fallback.provider_used = f"grounded_offline_fallback ({type(exc).__name__})"
        return fallback
