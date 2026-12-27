"""System prompt, 8 allowlisted tool schemas, and comparison metric definitions."""

from __future__ import annotations

from typing import Any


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
4b. Whenever the user asks about analyzed video attack buildups, pass chains, longest attack, progressive passes, or how a team reached the opponent's half in a clip ("أطول هجمة في الكليب", "كام تمريرة", "إزاي بنوا الهجمة", "attack map", "pass chains"), ALWAYS call `get_video_attack_chains`!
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
    {
        "type": "function",
        "function": {
            "name": "get_video_attack_chains",
            "description": (
                "Inspect attack buildup / pass-chain sequences from a completed CV video analysis job "
                "(defaults to the latest completed job if job_id is omitted). Returns total chains, "
                "longest pass sequence, distances in metres, progressive yards, space control %, "
                "defensive line heights, and step-by-step pass/carry/shot breakdown."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "Optional specific video analysis job ID."},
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
