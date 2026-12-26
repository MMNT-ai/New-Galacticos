"""Public facade for the modular Conversational Scouting Agent (`backend/app/services/agent/`)."""

from modules.agent_rag.services.agent import (
    AGENT_SYSTEM_PROMPT,
    AGENT_TOOLS_SCHEMA,
    COMPARE_METRICS,
    _execute_tool,
    _extract_age_budget_pos,
    _extract_geo_from_text,
    _normalize_arabic_player_alias,
    _run_offline_deterministic_agent,
    _strip_think_tags,
    build_player_comparison,
    run_scouting_agent_chat,
)

__all__ = [
    "AGENT_SYSTEM_PROMPT",
    "AGENT_TOOLS_SCHEMA",
    "COMPARE_METRICS",
    "build_player_comparison",
    "run_scouting_agent_chat",
    "_execute_tool",
    "_strip_think_tags",
    "_normalize_arabic_player_alias",
    "_extract_geo_from_text",
    "_extract_age_budget_pos",
    "_run_offline_deterministic_agent",
]
