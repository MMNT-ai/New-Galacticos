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
from .espn_soccer import fetch_espn_player_stats, fetch_live_market_value_and_bio
from .gemini_lookup import GroundedPlayerStats, _grounded_to_ml_vector, _infer_league_power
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
2. Whenever the user asks about players, statistics, scouting, comparisons, style twins, squad fit, or live internet status, ALWAYS call the provided tools first. NEVER invent or hallucinate player stats, ratings, clubs, or market values from memory!
3. Whenever the user asks to search online / on the internet ("دور عليه على النت", "search online", "web"), OR asks where a player plays NOW ("بقى فين دلوقتي", "راح فين", "current club"), OR asks for their current transfer price/market value ("سعره كام دلوقتي", "قيمته السوقية"), OR asks for live current stats + the 41 ML features for an API Football player missing from NextGen — ALWAYS call `web_scout_player`! It fetches live ESPN stats, live Transfermarkt/web Market Value, Wikipedia bio, compares 2024 API FB vs Now, computes the 41 ML features, and runs all 3 ML/DL models live!
4. Whenever the coach/user asks whether a player fits their squad/formation/tactics ("هل اللاعب ده ينفعنا في التشكيلة ولا لا", "does he fit 4-3-3", "should we sign him"), ALWAYS call `evaluate_squad_fit` (with `use_live_web=True` if they also want live/current stats or if the player is only in 2024 API FB).
5. When the user asks for players similar to a reference player with filters (e.g., "similar to Messi in the Egyptian Premier League under 24"), ALWAYS call `find_similar_players` with `player_name`, `league`/`country`, `max_age`, `max_value_m`, and `dataset="all"`.
6. When comparing 2 to 4 players, ALWAYS call `compare_players` so the user gets exact side-by-side numbers.
7. When a metric is missing/None, explicitly say "not recorded in this source" instead of guessing, and include clickable Markdown links to the returned web citations when using `web_scout_player`.
8. When the user types just a player name (e.g. "Samu", "Marmoush", "Salah"), call `search_players(q="<name>", dataset="all")` ONCE — it searches BOTH API FB and NextGen sorted by exact name match! Show the exact match first plus other matching players cleanly, and NEVER call `search_players` repeatedly in a loop.
9. Reply in the same language & dialect as the user (natural Egyptian Arabic if they write in Egyptian Arabic, concise football-director English if they write in English).
10. Format responses cleanly with Markdown headings, bold names, bullet points, compact stat tables when helpful, and clear coach-ready recommendations. NEVER output raw tool-call JSON or special tags like `<|message_model|>`."""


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
                    "dataset": {"type": "string", "enum": ["all", "api_football", "nextgen"], "default": "all"},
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
            "description": (
                "Search the LIVE internet (ESPN Official Soccer API + Transfermarkt/DuckDuckGo Market Value + Wikipedia Bio) "
                "for ANY player to get their CURRENT club, league, live season stats, current market value EUR, "
                "all 41 ML features (INPUT_COLS_41), and live predictions from all 3 ML/DL models (Tactical Role, Style Twins, "
                "U23 Breakout & xRating, Decision Score) plus 2024 API FB vs Now comparison when available. "
                "ALWAYS call this when the user asks to search online ('دور عليه على النت'), check where a player plays now ('بقى فين'), "
                "check current price ('سعره كام'), or refresh an API Football 2024 player with live data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "player_name": {"type": "string", "description": "Full or common player name, e.g. 'Estêvão', 'Omar Marmoush', 'Lamine Yamal'."},
                    "club_hint": {"type": "string", "description": "Optional current or former club hint to disambiguate."},
                    "position_override": {"type": "string", "enum": ["DEF", "MID", "FWD"], "description": "Optional ML position group override."},
                    "include_all_41_features": {"type": "boolean", "default": True, "description": "Include the full 41-feature ML vector summary."},
                },
                "required": ["player_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_squad_fit",
            "description": (
                "Evaluate like a Sporting Director & Head Coach whether a specific player fits a team's squad, formation "
                "(e.g. 4-3-3, 4-2-3-1, 3-5-2), tactical style (pressing, possession, counter-attack), and budget. "
                "Can run on local DB OR live web data (`use_live_web=True`), returning a clear YES/CONDITIONAL/NO verdict, "
                "exact formation slot, strengths, risks, budget fit, and alternative style twins."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "player_name": {"type": "string", "description": "Player name to evaluate (defaults to active player on screen if omitted)."},
                    "player_id": {"type": "integer", "description": "Optional exact local player_id."},
                    "formation": {"type": "string", "enum": ["4-3-3", "4-2-3-1", "3-5-2", "3-4-3", "4-4-2"], "default": "4-3-3"},
                    "team_style": {"type": "string", "description": "Coach's tactical style or club context, e.g. 'high-press possession', 'counter-attack', 'Al Ahly', 'balanced'."},
                    "budget_m": {"type": "number", "description": "Optional max transfer budget in EUR millions."},
                    "use_live_web": {"type": "boolean", "default": False, "description": "Set True to fetch live internet stats & market value first before evaluating squad fit."},
                },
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
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE)
    # Strip leaked raw tool-call control tokens emitted by some open models (e.g., Inkling / Qwen / DeepSeek)
    cleaned = re.sub(r"<\|message_model\|>[\s\S]*?(?:<\|end_message\|>|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\|content_invoke_tool_json\|>[\s\S]*?(?:<\|end_message\|>|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<tool_call>[\s\S]*?(?:</tool_call>|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\|[a-z0-9_]+\|>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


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
        raw_ds = str(args.get("dataset") or "all")
        max_val_eur = float(args["max_value_m"]) * 1_000_000.0 if args.get("max_value_m") is not None else None
        q_str = _normalize_arabic_player_alias(str(args.get("q") or "")).strip()
        limit_n = min(15, max(1, int(args.get("limit") or 8)))
        # When searching by player name, ALWAYS prioritize exact name relevance and include 0-min players across BOTH pools!
        effective_sort = "relevance" if q_str else str(args.get("sort_by") or "rating")
        effective_min_mins = 0 if q_str else int(args.get("min_minutes") or 0)

        def _run_pool(pool: DatasetPoolKind):
            return repo.search(
                q=q_str,
                dataset=pool,
                league=args.get("league"),
                country=args.get("country"),
                position_group=args.get("position_group"),
                tactical_role=args.get("tactical_role"),
                min_age=args.get("min_age"),
                max_age=args.get("max_age"),
                max_value_eur=max_val_eur,
                min_minutes=effective_min_mins,
                min_rating=args.get("min_rating"),
                sort_by=effective_sort,
                page=1,
                page_size=limit_n,
            )

        merged_items: list[PlayerSummary] = []
        total_matches = 0
        ds_label = raw_ds

        if raw_ds == "all" or q_str:
            r_ng = _run_pool("nextgen")
            r_af = _run_pool("api_football")
            total_matches = r_ng.total + r_af.total
            ds_label = "all (API FB + NextGen)"
            q_norm = normalize_text(q_str) if q_str else ""

            def _name_rank(p: PlayerSummary) -> tuple[int, float]:
                pn = normalize_text(p.name)
                if q_norm:
                    if pn == q_norm:
                        tier = 0
                    elif pn.startswith(q_norm + " ") or pn.startswith(q_norm):
                        tier = 1
                    elif q_norm in pn.split():
                        tier = 2
                    else:
                        tier = 3
                else:
                    tier = 2
                return (tier, -(p.rating or 0.0))

            seen_keys: set[tuple[str, str]] = set()
            combined = list(r_af.items) + list(r_ng.items)
            combined.sort(key=_name_rank)
            for p in combined:
                k = (normalize_text(p.name), normalize_text(p.team))
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                merged_items.append(p)
                if len(merged_items) >= limit_n:
                    break
        else:
            ds_one: DatasetPoolKind = "api_football" if raw_ds == "api_football" else "nextgen"
            res = _run_pool(ds_one)
            if res.total == 0:
                alt_ds: DatasetPoolKind = "nextgen" if ds_one == "api_football" else "api_football"
                alt = _run_pool(alt_ds)
                if alt.total > 0:
                    res = alt
                    ds_one = alt_ds
            merged_items = list(res.items[:limit_n])
            total_matches = res.total
            ds_label = ds_one

        # Only push cards into collected_players if q_str matched or explicit filters were given
        if merged_items and (q_str or args.get("league") or args.get("country") or args.get("position_group") or args.get("max_age") or max_val_eur):
            if q_str:
                collected_players[:] = merged_items[:6] + [x for x in collected_players if x.player_id not in {m.player_id for m in merged_items[:6]}]
            else:
                collected_players.extend(merged_items[:6])

        summary = f"Searched {ds_label} for '{q_str or '*'}': {total_matches:,} matches (showing top {len(merged_items)})."
        return summary, {
            "dataset": ds_label,
            "query": q_str,
            "total": total_matches,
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
                for p in merged_items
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
        pname = _normalize_arabic_player_alias(str(args.get("player_name") or "")).strip()
        if not pname and active_player_id is not None:
            ap = repo.resolve_player(player_id=active_player_id, dataset="all")
            if ap is not None:
                pname = ap.name
        if not pname:
            return "Please specify a player name to scout online.", {"found": False, "error": "player_name is required"}

        club_hint = args.get("club_hint")
        pos_override = args.get("position_override")

        # 1. Cross-check local API Football (2024 baseline) & NextGen (2025/26 market value)
        local_af = repo.resolve_player(player_name=pname, dataset="api_football")
        local_ng = repo.resolve_player(player_name=pname, dataset="nextgen")

        # 2. Fetch live ESPN Soccer stats + live Market Value (Transfermarkt/DDG) & Wikipedia Bio in parallel
        from concurrent.futures import ThreadPoolExecutor

        espn_raw: Optional[dict[str, Any]] = None
        web_extras: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_espn = ex.submit(fetch_espn_player_stats, pname, club_hint)
            f_web = ex.submit(fetch_live_market_value_and_bio, pname, club_hint)
            try:
                espn_raw = f_espn.result(timeout=14)
            except Exception as exc:
                logger.debug("web_scout_player ESPN error: %s", exc)
            try:
                web_extras = f_web.result(timeout=14) or {}
            except Exception as exc:
                logger.debug("web_scout_player web extras error: %s", exc)

        sources: list[dict[str, str]] = []
        if espn_raw and isinstance(espn_raw.get("citation"), dict):
            sources.append(espn_raw["citation"])
        for src in web_extras.get("sources") or []:
            if isinstance(src, dict) and src.get("url") and all(s.get("url") != src["url"] for s in sources):
                sources.append(src)

        structured = (espn_raw or {}).get("structured") if isinstance(espn_raw, dict) else None
        mv_eur = web_extras.get("market_value_eur")
        mv_source = "live_web_transfermarkt" if mv_eur else None
        if mv_eur is None and local_ng is not None and local_ng.market_value_eur:
            mv_eur = float(local_ng.market_value_eur)
            mv_source = "nextgen_2025_26"
        mv_display = (
            f"€{mv_eur / 1_000_000.0:.2f}M"
            if (mv_eur and mv_eur >= 1_000_000)
            else (f"€{mv_eur / 1_000.0:.0f}K" if mv_eur else None)
        )

        # Track 2024 API Football historical baseline vs Live Now!
        historical_2024: Optional[dict[str, Any]] = None
        if local_af is not None:
            historical_2024 = {
                "player_id": local_af.player_id,
                "name": local_af.name,
                "club_2024": local_af.team,
                "league_2024": local_af.league,
                "age_2024": local_af.age,
                "rating_2024": local_af.rating,
                "goals_p90_2024": local_af.goals_p90,
                "assists_p90_2024": local_af.assists_p90,
            }
            collected_players.append(local_af)
        elif local_ng is not None:
            collected_players.append(local_ng)

        if structured and structured.get("minutes") and float(structured["minutes"]) > 0:
            # Build exact 41-column ML vector & run all 3 production ML/DL models LIVE!
            parsed = GroundedPlayerStats.model_validate(structured)
            pos_final = pos_override or parsed.position_group or (local_af.ml_position_group if local_af else None) or (local_ng.ml_position_group if local_ng else None) or "MID"
            ml_row_41, raw_display, prov, usage_cols = _grounded_to_ml_vector(parsed, position_override=pos_final)  # type: ignore[arg-type]
            observed_41 = {k: v for k, v in ml_row_41.items() if v is not None}
            observed_count = len(observed_41)
            lp = _infer_league_power(parsed.league, parsed.country_code)

            models_summary: dict[str, Any] = {}
            try:
                m_out = ml.predict_all(
                    ml_row_41,
                    player_name=parsed.canonical_name or pname,
                    age=float(parsed.age or (local_ng.age if local_ng and local_ng.age else 22.0)),
                    league_power_rating=lp,
                    usage_cols=usage_cols,
                    sample_minutes=float(parsed.minutes or 0.0),
                    is_video_sample=False,
                )
                models_summary = {
                    "tactical_role": {
                        "primary_role": m_out.tactical_role.primary_role,
                        "secondary_role": m_out.tactical_role.secondary_role,
                        "confidence_pct": round(float(m_out.tactical_role.primary_prob_pct), 1),
                    },
                    "style_twins": [
                        {
                            "name": tw.player_name,
                            "team": tw.teams_played,
                            "league": tw.league_name_clean,
                            "similarity_pct": round(float(tw.cosine_similarity_score), 1),
                            "role": tw.primary_tactical_role,
                        }
                        for tw in (m_out.style_matching.tactical_twins or [])[:5]
                    ],
                    "u23_breakout": {
                        "x_rating": round(float(m_out.u23_breakout.x_rating), 2),
                        "breakout_prob_pct": round(float(m_out.u23_breakout.breakout_prob_pct), 1),
                        "elite_cutoff": round(float(m_out.u23_breakout.senior_q80_cutoff), 3),
                        "cohort_note": m_out.u23_breakout.cohort_note,
                    },
                    "decision": {
                        "decision_score": round(float(m_out.decision.decision_score), 1),
                        "recommendation": m_out.decision.recommendation,
                        "sample_confidence_pct": round(float(m_out.decision.sample_confidence_pct), 1),
                    },
                }
            except Exception as ml_exc:
                logger.warning("Live web ML inference failed for %s: %s", pname, ml_exc)

            canonical = parsed.canonical_name or pname
            club_now = parsed.team or "Unknown"
            league_now = parsed.league or "Unknown"
            summary = (
                f"Live web scout for {canonical}: {club_now} ({league_now}, {parsed.season}), "
                f"Market Value {mv_display or 'unlisted'}, {observed_count}/41 ML features observed, 3 ML models executed."
            )
            return summary, {
                "found": True,
                "canonical_name": canonical,
                "current_club": club_now,
                "current_league": league_now,
                "season": parsed.season,
                "age": parsed.age,
                "position": parsed.position,
                "position_group": pos_final,
                "height_cm": parsed.height_cm,
                "weight_kg": parsed.weight_kg,
                "market_value_eur": mv_eur,
                "market_value_display": mv_display,
                "market_value_source": mv_source,
                "wiki_summary": web_extras.get("wiki_summary"),
                "live_season_totals": {
                    "appearances": parsed.appearances,
                    "minutes": parsed.minutes,
                    "goals": parsed.goals_total,
                    "assists": parsed.assists_total,
                    "shots": parsed.shots_total,
                    "shots_on_target": parsed.shots_on_target_total,
                    "key_passes": parsed.key_passes_total,
                    "passes": parsed.passes_total,
                    "tackles": parsed.tackles_total,
                    "interceptions": parsed.interceptions_total,
                    "duels_total": parsed.duels_total,
                    "duels_won": parsed.duels_won_total,
                    "yellow_cards": parsed.yellow_cards_total,
                },
                "live_per90": raw_display,
                "observed_features_count": observed_count,
                "total_ml_features": 41,
                "ml_features_41": ml_row_41 if args.get("include_all_41_features", True) else observed_41,
                "ml_models": models_summary,
                "historical_api_fb_2024": historical_2024,
                "sources": sources,
            }

        # Fallback: Wikipedia/Transfermarkt bio & value found even if ESPN lacked season match totals
        if web_extras.get("wiki_summary") or mv_eur:
            summary = f"Found live web bio & market value ({mv_display or 'unlisted'}) for {pname}, though live ESPN match totals were unavailable."
            return summary, {
                "found": True,
                "partial_bio_only": True,
                "canonical_name": web_extras.get("wiki_title") or pname,
                "market_value_eur": mv_eur,
                "market_value_display": mv_display,
                "market_value_source": mv_source,
                "wiki_summary": web_extras.get("wiki_summary"),
                "historical_api_fb_2024": historical_2024,
                "sources": sources,
                "note": "Current-season granular match totals were not indexed on ESPN; showing verified live bio, market value, and 2024 baseline if available.",
            }

        return f"No live web stats found for {pname}.", {"found": False, "note": f"Could not verify live online data for {pname}.", "historical_api_fb_2024": historical_2024}

    if name == "evaluate_squad_fit":
        pname = _normalize_arabic_player_alias(str(args.get("player_name") or "")).strip()
        pid = args.get("player_id")
        formation = str(args.get("formation") or "4-3-3")
        team_style = str(args.get("team_style") or "balanced").strip()
        budget_m = float(args["budget_m"]) if args.get("budget_m") is not None else None
        use_live_web = bool(args.get("use_live_web", False))

        # Resolve local player if present
        p_local = repo.resolve_player(player_id=pid, player_name=pname or None, dataset="all")
        if p_local is None and not pname and active_player_id is not None:
            p_local = repo.resolve_player(player_id=active_player_id, dataset="all")
            if p_local is not None:
                pname = p_local.name

        web_payload: Optional[dict[str, Any]] = args.get("_precomputed_web") if isinstance(args.get("_precomputed_web"), dict) else None
        if web_payload is None and (use_live_web or p_local is None):
            _, web_payload = _execute_tool(
                "web_scout_player",
                {"player_name": pname or (p_local.name if p_local else ""), "include_all_41_features": False},
                repo=repo,
                ml=ml,
                rag=rag,
                report_builder=report_builder,
                collected_players=collected_players,
                collected_similar=collected_similar,
                collected_comparison=collected_comparison,
                collected_rag=collected_rag,
                active_player_id=active_player_id,
            )

        # Pull metrics either from live web ML inference or local full report
        role_name = "Unknown"
        sec_role = None
        x_rating: Optional[float] = None
        breakout_pct: Optional[float] = None
        decision_score: Optional[float] = None
        recommendation = "Monitor"
        mv_eur: Optional[float] = None
        age_val: Optional[float] = None
        club_val = "Unknown"
        league_val = "Unknown"
        twins_alt: list[dict[str, Any]] = []
        sources_fit: list[dict[str, str]] = []
        display_name = pname

        if web_payload and web_payload.get("found") and web_payload.get("ml_models"):
            m = web_payload["ml_models"]
            display_name = web_payload.get("canonical_name") or pname
            club_val = web_payload.get("current_club") or "Unknown"
            league_val = web_payload.get("current_league") or "Unknown"
            age_val = web_payload.get("age")
            mv_eur = web_payload.get("market_value_eur")
            role_name = (m.get("tactical_role") or {}).get("primary_role", "Unknown")
            sec_role = (m.get("tactical_role") or {}).get("secondary_role")
            x_rating = (m.get("u23_breakout") or {}).get("x_rating")
            breakout_pct = (m.get("u23_breakout") or {}).get("breakout_prob_pct")
            decision_score = (m.get("decision") or {}).get("decision_score")
            recommendation = (m.get("decision") or {}).get("recommendation") or "Monitor"
            twins_alt = m.get("style_twins") or []
            sources_fit = web_payload.get("sources") or []
        elif p_local is not None:
            rep = report_builder(p_local.player_id)
            collected_players.append(rep.player)
            display_name = rep.player.name
            club_val = rep.player.team
            league_val = rep.player.league
            age_val = rep.player.age
            mv_eur = rep.player.market_value_eur
            if web_payload and web_payload.get("market_value_eur"):
                mv_eur = web_payload["market_value_eur"]
                sources_fit = web_payload.get("sources") or []
            if rep.models:
                role_name = rep.models.tactical_role.primary_role
                sec_role = rep.models.tactical_role.secondary_role
                x_rating = rep.models.u23_breakout.x_rating
                breakout_pct = rep.models.u23_breakout.breakout_prob_pct
                decision_score = rep.models.decision.decision_score
                recommendation = rep.models.decision.recommendation
                twins_alt = [
                    {
                        "name": t.player_name,
                        "team": t.teams_played,
                        "league": t.league_name_clean,
                        "similarity_pct": round(float(t.cosine_similarity_score), 1),
                    }
                    for t in (rep.models.style_matching.tactical_twins or [])[:4]
                ]
        else:
            return f"Could not evaluate squad fit for '{pname}' — not found locally or online.", {"found": False}

        # Map exact 11-role taxonomy -> ideal slot inside formation
        role_slot_map = {
            "Poacher_Finisher": {"4-3-3": "ST (Central Striker)", "4-2-3-1": "ST (Lone #9)", "3-5-2": "ST (Strike Pair)", "3-4-3": "ST", "4-4-2": "ST"},
            "Target_Man": {"4-3-3": "ST (Focal #9)", "4-2-3-1": "ST (Hold-Up #9)", "3-5-2": "ST (Target #9)", "3-4-3": "ST", "4-4-2": "ST"},
            "Deep_Lying_Forward": {"4-3-3": "False 9 / ST", "4-2-3-1": "ST / #10 Link", "3-5-2": "Second Striker", "3-4-3": "False 9", "4-4-2": "Second Striker"},
            "Wide_Forward_Dribbler": {"4-3-3": "RW / LW (Inverted Winger)", "4-2-3-1": "RAM / LAM (Wide Forward)", "3-5-2": "Needs Wing-Back conversion (Caution)", "3-4-3": "RW / LW (Inside Forward)", "4-4-2": "RM / LM"},
            "Advanced_Playmaker_10": {"4-3-3": "Attacking #8 / Half-Space RCM", "4-2-3-1": "CAM (#10 — Ideal Fit!)", "3-5-2": "CAM / #10 behind 2 STs", "3-4-3": "Inside 10 / Inverted Winger", "4-4-2": "Needs #10 pocket (Caution)"},
            "Box_to_Box": {"4-3-3": "RCM / LCM (#8 — Ideal Fit!)", "4-2-3-1": "Double Pivot #8", "3-5-2": "RCM / LCM (#8 — Ideal Fit!)", "3-4-3": "CM Pivot", "4-4-2": "CM"},
            "Deep_Lying_Regista": {"4-3-3": "CDM (#6 Regista — Ideal Fit!)", "4-2-3-1": "Deep Pivot #6", "3-5-2": "CDM (#6 — Ideal Fit!)", "3-4-3": "CM Pivot", "4-4-2": "Deep CM"},
            "Ball_Winning_Destroyer": {"4-3-3": "CDM (#6 Anchor — Ideal Fit!)", "4-2-3-1": "Destroyer Pivot #6", "3-5-2": "CDM (#6)", "3-4-3": "Holding CM", "4-4-2": "Defensive CM"},
            "Attacking_Fullback_Wingback": {"4-3-3": "RB / LB (Overlapping Fullback)", "4-2-3-1": "RB / LB", "3-5-2": "RWB / LWB (Ideal Fit!)", "3-4-3": "RWB / LWB (Ideal Fit!)", "4-4-2": "RB / LB"},
            "Ball_Playing_Defender": {"4-3-3": "LCB / RCB (Build-up CB)", "4-2-3-1": "LCB / RCB", "3-5-2": "Central / Wide CB (Ideal Fit!)", "3-4-3": "Wide CB", "4-4-2": "CB"},
            "Stopper_Defender": {"4-3-3": "RCB / LCB (Duel Stopper)", "4-2-3-1": "CB", "3-5-2": "Central CB", "3-4-3": "Central CB", "4-4-2": "CB"},
        }
        ideal_slot = (role_slot_map.get(role_name) or {}).get(formation, role_name.replace("_", " "))

        strengths: list[str] = []
        risks: list[str] = []
        if decision_score is not None and decision_score >= 68:
            strengths.append(f"High Partnership Decision Score ({decision_score:.1f}/100 — {recommendation}).")
        elif decision_score is not None and decision_score < 50:
            risks.append(f"Modest Decision Score ({decision_score:.1f}/100) — needs deeper video/match verification.")
        if x_rating is not None and x_rating >= 7.05:
            strengths.append(f"Elite Model 3 xRating ({x_rating:.2f}), beating Senior 80th-percentile quality threshold.")
        elif x_rating is not None and x_rating < 6.75:
            risks.append(f"Below-elite Model 3 xRating ({x_rating:.2f}) — better suited as depth/rotation than instant starter.")
        if breakout_pct is not None and breakout_pct >= 60:
            strengths.append(f"Strong U23 Breakout Probability ({breakout_pct:.1f}%) — high resale & ceiling upside.")
        if "Caution" in ideal_slot:
            risks.append(f"Natural role ({role_name.replace('_', ' ')}) is not a native fit for {formation} without tactical adjustment.")
        else:
            strengths.append(f"Natural tactical fit at {ideal_slot} inside a {formation} setup.")

        budget_ok: Optional[bool] = None
        if budget_m is not None and mv_eur is not None:
            mv_m = mv_eur / 1_000_000.0
            budget_ok = mv_m <= budget_m
            if budget_ok:
                strengths.append(f"Fits budget cleanly (€{mv_m:.2f}M ≤ €{budget_m:.1f}M).")
            else:
                risks.append(f"Exceeds budget (€{mv_m:.2f}M > €{budget_m:.1f}M) — consider cheaper Model 2 Style Twins.")

        # Final Coach Verdict
        if budget_ok is False:
            verdict = "TOO EXPENSIVE — Sign a Model 2 Style Twin Instead"
        elif (decision_score or 0) >= 65 and "Caution" not in ideal_slot:
            verdict = "YES — Strong Tactical & Squad Fit"
        elif (decision_score or 0) >= 52:
            verdict = "CONDITIONAL — Good Rotation / System-Dependent Fit"
        else:
            verdict = "PASS / MONITOR — Needs Further Verification"

        summary = f"Squad fit verdict for {display_name} in {formation}: {verdict} (Slot: {ideal_slot})."
        return summary, {
            "found": True,
            "player": display_name,
            "current_club": club_val,
            "current_league": league_val,
            "age": age_val,
            "market_value_m": round(mv_eur / 1_000_000.0, 2) if mv_eur else None,
            "formation": formation,
            "team_style": team_style,
            "verdict": verdict,
            "recommended_slot": ideal_slot,
            "primary_role": role_name.replace("_", " "),
            "secondary_role": sec_role.replace("_", " ") if sec_role else None,
            "x_rating": x_rating,
            "breakout_prob_pct": breakout_pct,
            "decision_score": decision_score,
            "budget_ok": budget_ok,
            "strengths": strengths,
            "risks": risks,
            "alternative_twins": twins_alt,
            "sources": sources_fit,
        }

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
    history: Optional[list[AgentChatMessage]] = None,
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

    # 0.5 Live Internet Scouting & Coach Squad-Fit Intent
    # Triggers when the user asks to search online ("دور عليه على النت"), check current club/value/stats ("بقى فين / سعره كام / أرقامه دلوقتي"),
    # inspect the 41 ML features live, or check if a player fits the squad ("هل ينفعنا في التشكيلة ولا لا").
    web_triggers = (
        "على النت", "النت", "انترنت", "إنترنت", "اونلاين", "أونلاين", "بقى فين", "راح فين",
        "بيلعب فين", "سعره", "قيمته", "ارقامه دلوقتي", "أرقامه دلوقتي", "حالي", "حاليا", "حالياً",
        "41 معلومة", "41 عمود", "41 feature", "transfermarkt", "espn",
        "online", "internet", "web", "live stats", "current club", "market value", "where is", "playing now",
    )
    fit_triggers = (
        "ينفعنا", "ينفعني", "ينفع", "في التشكيلة", "في التشكيله", "مناسب لينا", "مناسب للفريق",
        "نشتريه", "نتعاقد", "fit our", "squad fit", "fit the", "should we sign", "worth signing",
    )
    wants_web = any(k in t_low or k in user_text for k in web_triggers)
    wants_fit = any(k in t_low or k in user_text for k in fit_triggers)

    if wants_web or wants_fit:
        # Resolve target player: (1) explicit Latin or Arabic alias inside prompt, (2) active player on screen
        target_name = ""
        # Check known Arabic aliases first
        alias_hit = _normalize_arabic_player_alias(user_text)
        if alias_hit != user_text.strip():
            target_name = alias_hit
        else:
            # Extract Latin name tokens (ignoring technical/trigger English words)
            stop_en = {
                "online", "internet", "web", "live", "stats", "current", "club", "market", "value",
                "where", "is", "he", "now", "playing", "search", "find", "scout", "check", "for",
                "about", "player", "transfermarkt", "espn", "api", "football", "nextgen", "fit",
                "our", "squad", "team", "formation", "should", "we", "sign", "him", "worth", "does",
                "the", "in", "on", "of", "and", "or", "with", "under", "budget", "features", "ml",
                "model", "models", "price", "cost", "worth", "tell", "me", "please", "look", "up",
            }
            latin_tokens = [
                tok for tok in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,}", user_text)
                if tok.lower() not in stop_en
            ]
            if latin_tokens:
                target_name = " ".join(latin_tokens[:4])
            elif active_player_id is not None:
                ap = repo.resolve_player(player_id=active_player_id, dataset="all")
                if ap is not None:
                    target_name = ap.name
            else:
                # Try Arabic pattern: "دور على <الاسم> على النت" / "اللاعب <الاسم>"
                m_ar = re.search(
                    r"(?:دور\s+على|ابحث\s+عن|اللاعب|تقرير|سعر|ارقام|أرقام)\s+([^\d,،؟?]+?)(?:\s+(?:على|في|بقى|راح|سعره|قيمته|دلوقتي|هل|ينفع|وهل|$))",
                    user_text,
                )
                if m_ar:
                    cand = m_ar.group(1).strip()
                    if cand not in ("عليه", "عنه", "اللاعب", "ده", "هذا"):
                        target_name = _normalize_arabic_player_alias(cand)

        if not target_name and active_player_id is not None:
            ap = repo.resolve_player(player_id=active_player_id, dataset="all")
            if ap is not None:
                target_name = ap.name

        # Conversation memory fallback: extract the last player (and club hint!) discussed in previous chat turns
        target_club_hint: Optional[str] = None
        if not target_name and history:
            for prev_msg in reversed(history[:-1][-6:]):
                txt = prev_msg.content or ""
                # Match bold player heading from prior assistant reply: "**Player Name** (Club · League"
                m_prev = re.search(r"\*\*([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'\.\-\s]{1,40}?)\*\*\s*\(([^·,\)]+)", txt)
                if m_prev:
                    cand_prev = m_prev.group(1).strip()
                    if cand_prev.lower() not in ("new galácticos", "new galacticos", "model 1", "model 2", "model 3"):
                        target_name = cand_prev
                        target_club_hint = m_prev.group(2).strip() or None
                        break
                # Or match an Arabic alias or Latin player name in a prior user turn
                if prev_msg.role == "user":
                    al_prev = _normalize_arabic_player_alias(txt)
                    if al_prev != txt.strip():
                        target_name = al_prev
                        break
                    p_prev = repo.resolve_player(player_name=txt.strip(), dataset="all")
                    if p_prev is not None:
                        target_name = p_prev.name
                        target_club_hint = p_prev.team
                        break

        if target_name:
            form_m = re.search(r"(4-3-3|4-2-3-1|3-5-2|3-4-3|4-4-2)", user_text)
            formation_req = form_m.group(1) if form_m else "4-3-3"

            web_payload: Optional[dict[str, Any]] = None
            if wants_web:
                w_args: dict[str, Any] = {"player_name": target_name, "include_all_41_features": True}
                if target_club_hint:
                    w_args["club_hint"] = target_club_hint
                w_sum, web_payload = _execute_tool(
                    "web_scout_player", w_args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                    collected_players=rec_players, collected_similar=sim_items,
                    collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
                )
                traces.append(AgentToolTrace(tool="web_scout_player", arguments=w_args, summary=w_sum))

            fit_payload: Optional[dict[str, Any]] = None
            if wants_fit:
                f_args: dict[str, Any] = {
                    "player_name": target_name,
                    "formation": formation_req,
                    "use_live_web": wants_web,
                }
                if web_payload and web_payload.get("found"):
                    f_args["_precomputed_web"] = web_payload
                if max_val_m is not None:
                    f_args["budget_m"] = max_val_m
                f_sum, fit_payload = _execute_tool(
                    "evaluate_squad_fit", f_args, repo=repo, ml=ml, rag=rag, report_builder=report_builder,
                    collected_players=rec_players, collected_similar=sim_items,
                    collected_comparison=comp_list, collected_rag=rag_sources, active_player_id=active_player_id,
                )
                traces.append(AgentToolTrace(tool="evaluate_squad_fit", arguments={k: v for k, v in f_args.items() if not k.startswith("_")}, summary=f_sum))

            lines: list[str] = []
            if web_payload and web_payload.get("found"):
                cname = web_payload.get("canonical_name") or target_name
                cclub = web_payload.get("current_club") or ("غير محدد" if is_ar else "Unlisted")
                clg = web_payload.get("current_league") or ""
                cseason = web_payload.get("season") or ""
                cage = web_payload.get("age")
                cmv = web_payload.get("market_value_display") or ("غير مسجلة أونلاين" if is_ar else "Not listed online")
                lines.append(f"### 🌐 {'كشافة حية من الإنترنت — ' if is_ar else 'Live Internet Scouting — '}{cname}")
                lines.append("")
                lines.append(
                    f"- **{'النادي الحالي والدوري' if is_ar else 'Current Club & League'}:** **{cclub}**"
                    + (f" · {clg}" if clg else "")
                    + (f" ({cseason})" if cseason else "")
                )
                lines.append(f"- **{'القيمة السوقية الحالية (السعر)' if is_ar else 'Live Market Value'}:** **{cmv}**" + (f" · {'السن' if is_ar else 'Age'}: `{cage}`" if cage else ""))

                hist = web_payload.get("historical_api_fb_2024")
                if hist:
                    lines.append(
                        f"- **{'مقارنة مع داتا API Football (2024)' if is_ar else '2024 API Football Progression'}:** "
                        f"{hist['club_2024']} ({hist['league_2024']}, Rating `{hist.get('rating_2024') or '—'}`) → **{cclub}**"
                    )

                if web_payload.get("wiki_summary"):
                    lines.append(f"- **{'ملخص حديث' if is_ar else 'Current Bio'}:** {web_payload['wiki_summary'][:260]}...")

                tots = web_payload.get("live_season_totals") or {}
                if tots.get("minutes"):
                    lines.append("")
                    lines.append(f"#### 📊 {'أرقامه الحية في الموسم الحالي' if is_ar else 'Live Current-Season Stats'}")
                    lines.append(
                        f"- **{'المشاركات والدقائق' if is_ar else 'Apps / Minutes'}:** `{tots.get('appearances') or '—'}` apps · `{tots.get('minutes')}` mins\n"
                        f"- **{'الأهداف والتمريرات الحاسمة' if is_ar else 'Goals / Assists'}:** `{tots.get('goals') or 0}` G · `{tots.get('assists') or 0}` A · "
                        f"Shots `{tots.get('shots') or '—'}` (On Target `{tots.get('shots_on_target') or '—'}`)\n"
                        f"- **{'التمرير والدفاع' if is_ar else 'Passing & Defending'}:** Passes `{tots.get('passes') or '—'}` · Key Passes `{tots.get('key_passes') or '—'}` · "
                        f"Tackles `{tots.get('tackles') or '—'}` · Interceptions `{tots.get('interceptions') or '—'}`"
                    )

                m_live = web_payload.get("ml_models") or {}
                obs_n = web_payload.get("observed_features_count")
                if m_live:
                    tr = m_live.get("tactical_role") or {}
                    u23 = m_live.get("u23_breakout") or {}
                    dec = m_live.get("decision") or {}
                    tws = m_live.get("style_twins") or []
                    tw_txt = ", ".join(f"**{t['name']}** ({t['similarity_pct']}%)" for t in tws[:4]) or "—"
                    lines.append("")
                    lines.append(f"#### 🤖 {'تحليل الـ 3 موديلات على الـ 41 ميزة' if is_ar else 'Live 3-Model ML Inference (41-Feature Vector)'} (`{obs_n}/41` {'مرصود حي والباقي عبر PositionGroupImputer' if is_ar else 'observed live'})")
                    lines.append(f"- **Model 1 ({'الدور التكتيكي' if is_ar else 'Tactical Role'}):** `{str(tr.get('primary_role', '—')).replace('_', ' ')}` ({tr.get('confidence_pct', '—')}%) · Secondary: `{str(tr.get('secondary_role', '—')).replace('_', ' ')}`")
                    lines.append(f"- **Model 2 ({'أقرب الأشباه' if is_ar else 'Top Style Twins'}):** {tw_txt}")
                    lines.append(f"- **Model 3 (xRating & U23 Breakout):** xRating **{u23.get('x_rating', '—')}** (Elite Cutoff `{u23.get('elite_cutoff', '—')}`) · Breakout **{u23.get('breakout_prob_pct', '—')}%**")
                    lines.append(f"- **Decision Engine:** **{dec.get('decision_score', '—')}/100** ({dec.get('recommendation', '—')})")

                f41 = web_payload.get("ml_features_41") or {}
                if f41:
                    obs_pairs = [f"`{k}`: **{v}**" for k, v in f41.items() if v is not None][:14]
                    if obs_pairs:
                        lines.append("")
                        lines.append(f"#### 🧩 {'عينة من الـ 41 ميزة المستخرجة (Per-90 & Ratios)' if is_ar else 'Extracted 41-Feature ML Vector Highlights'}")
                        lines.append(" · ".join(obs_pairs))

            if fit_payload and fit_payload.get("found"):
                lines.append("")
                lines.append(f"#### 🏟️ {'قرار المدرب: هل ينفعنا في التشكيلة؟' if is_ar else 'Coach Squad-Fit Verdict'} (`{fit_payload['formation']}`)")
                lines.append(f"- **{'القرار النهائي' if is_ar else 'Verdict'}:** **{fit_payload['verdict']}**")
                lines.append(f"- **{'أفضل مركز له في التشكيلة' if is_ar else 'Best Slot in Formation'}:** `{fit_payload['recommended_slot']}` (Role: `{fit_payload['primary_role']}`)")
                for s_item in fit_payload.get("strengths") or []:
                    lines.append(f"  - ✅ {s_item}")
                for r_item in fit_payload.get("risks") or []:
                    lines.append(f"  - ⚠️ {r_item}")
                alts = fit_payload.get("alternative_twins") or []
                if alts:
                    alt_str = ", ".join(f"**{a['name']}** ({a['team']}, {a['similarity_pct']}%)" for a in alts[:3])
                    lines.append(f"- **{'بدائل شبيهة (Model 2)' if is_ar else 'Style-Twin Alternatives'}:** {alt_str}")

            all_sources = (web_payload.get("sources") if web_payload else []) or (fit_payload.get("sources") if fit_payload else []) or []
            if all_sources:
                lines.append("")
                lines.append(f"**{'المصادر الموثقة الحية' if is_ar else 'Verified Live Sources'}:** " + " · ".join(f"[{s.get('publisher') or s.get('title')}]({s['url']})" for s in all_sources[:4] if s.get("url")))

            if lines:
                return AgentChatResponse(
                    reply="\n".join(lines),
                    provider_used="grounded_live_web_agent",
                    tools_called=traces,
                    recommended_players=rec_players[:6],
                    rag_sources=[s["url"] for s in all_sources if s.get("url")],
                    suggested_followups=[
                        f"قارن بين {target_name} و Mohamed Salah" if is_ar else f"Compare {target_name} vs Mohamed Salah",
                        f"هل {target_name} ينفعنا في تشكيلة 4-2-3-1؟" if is_ar else f"Does {target_name} fit a 4-2-3-1 formation?",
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
            history=messages,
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

    # Build smart same-provider failover chain when primary model hits 503/429 queue overload (e.g. NVIDIA NIM kimi queue)
    candidate_models: list[str] = [model_id]
    b_low = str(base_url or "").lower()
    if "nvidia.com" in b_low:
        avail = set(rt.get("available_models") or [])
        nim_fast_fallbacks = [
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "qwen/qwen4-35b-a3b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "z-ai/glm-5.3-flash",
            "minimaxai/minimax-m3.1-flash",
            "nvidia/nemotron-3.5-bolt-e4b",
        ]
        for fb in nim_fast_fallbacks:
            if fb != model_id and (not avail or fb in avail):
                candidate_models.append(fb)
        candidate_models = candidate_models[:3]

    def _call_with_failover(
        msgs: list[dict[str, Any]],
        *,
        with_tools: bool,
        active_model: str,
        temp: float = 0.3,
    ) -> tuple[Any, str]:
        import litellm

        ordered = [active_model] + [m for m in candidate_models if m != active_model]
        last_err: Optional[Exception] = None
        for idx_m, cand_m in enumerate(ordered):
            kw = _build_litellm_kwargs(
                provider=provider,
                api_key=api_key or None,
                base_url=base_url,
                model_id=cand_m,
                messages=msgs,
                temperature=temp,
                max_tokens=1600,
                timeout=35 if idx_m == 0 and len(ordered) > 1 else 60,
            )
            kw["num_retries"] = 0
            if with_tools:
                kw["tools"] = AGENT_TOOLS_SCHEMA
                kw["tool_choice"] = "auto"
            try:
                return litellm.completion(**kw), cand_m
            except Exception as exc:
                last_err = exc
                err_s = str(exc).lower()
                is_queue_or_rate = any(
                    k in err_s
                    for k in ("503", "429", "serviceunavailable", "ratelimit", "queue", "max_wait_ms", "timeout", "overloaded")
                )
                if is_queue_or_rate and idx_m + 1 < len(ordered):
                    logger.warning(
                        "LLM model `%s` busy/unavailable (%s); auto-failing over to `%s`.",
                        cand_m,
                        type(exc).__name__,
                        ordered[idx_m + 1],
                    )
                    continue
                if with_tools and not is_queue_or_rate:
                    # Endpoint may reject `tools` parameter -> retry once as plain chat on same model
                    logger.info("Tool-calling call rejected on `%s` (%s); retrying plain chat.", cand_m, type(exc).__name__)
                    kw.pop("tools", None)
                    kw.pop("tool_choice", None)
                    try:
                        return litellm.completion(**kw), cand_m
                    except Exception as exc2:
                        last_err = exc2
                        if idx_m + 1 < len(ordered):
                            continue
                raise
        raise last_err or RuntimeError("All candidate LLM models failed.")

    try:
        import litellm

        litellm.suppress_debug_info = True
        active_model_used = model_id
        final_reply = ""
        seen_tool_sigs: set[str] = set()
        for _round in range(max_tool_rounds):
            resp, active_model_used = _call_with_failover(
                llm_messages,
                with_tools=True,
                active_model=active_model_used,
                temp=0.3,
            )
            choice = resp.choices[0]
            msg_obj = choice.message
            tool_calls = getattr(msg_obj, "tool_calls", None) or []
            content_text = str(getattr(msg_obj, "content", "") or "")

            if not tool_calls:
                final_reply = _strip_think_tags(content_text)
                break

            # Guard against models looping the exact same tool call repeatedly (e.g. inkling-2-mini)
            fresh_calls = []
            for tc in tool_calls[:4]:
                sig = f"{tc.function.name}:{tc.function.arguments or '{}'}"
                if sig not in seen_tool_sigs:
                    seen_tool_sigs.add(sig)
                    fresh_calls.append(tc)
            if not fresh_calls:
                logger.info("Model `%s` repeated identical tool calls; breaking to final synthesis.", active_model_used)
                break

            # Append assistant message with tool_calls
            llm_messages.append(
                {
                    "role": "assistant",
                    "content": _strip_think_tags(content_text),
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in fresh_calls
                    ],
                }
            )

            for tc in fresh_calls:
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
            resp2, active_model_used = _call_with_failover(
                llm_messages,
                with_tools=False,
                active_model=active_model_used,
                temp=0.25,
            )
            final_reply = _strip_think_tags(str(getattr(resp2.choices[0].message, "content", "") or ""))

        # If model emitted ONLY leaked tool-call tags (so cleaned final_reply is empty), synthesize cleanly from verified results!
        if not final_reply:
            is_ar_fb = lang == "ar" or bool(re.search(r"[\u0600-\u06FF]", latest_user))
            if rec_players:
                uniq_fb: list[PlayerSummary] = []
                seen_fb: set[int] = set()
                for p in rec_players:
                    if p.player_id not in seen_fb:
                        seen_fb.add(p.player_id)
                        uniq_fb.append(p)
                hdr = f"### {'اللاعبين المطابقين لـ' if is_ar_fb else 'Matching Players for'} `{latest_user}`"
                fb_lines = [hdr, ""]
                for i, p in enumerate(uniq_fb[:6], 1):
                    mv_s = f"€{p.market_value_eur/1e6:.1f}M" if p.market_value_eur else "—"
                    fb_lines.append(
                        f"{i}. **{p.name}** ({p.team} · {p.league}, Age {p.age or '—'}, {mv_s}) — "
                        f"Rating **{p.rating or '—'}** · G/90 `{p.goals_p90}` · A/90 `{p.assists_p90}`"
                    )
                final_reply = "\n".join(fb_lines)
            else:
                raise RuntimeError("Empty or raw-tag-only reply from LLM")

        model_label = (
            f"litellm:{active_model_used} (auto-failover from {model_id})"
            if active_model_used != model_id
            else f"litellm:{active_model_used or provider}"
        )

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
            history=messages,
        )
        fallback.provider_used = f"grounded_offline_fallback ({type(exc).__name__})"
        return fallback
