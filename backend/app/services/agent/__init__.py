"""Modular Conversational Scouting Agent package."""

from .nlp_utils import (
    _extract_age_budget_pos,
    _extract_geo_from_text,
    _normalize_arabic_player_alias,
    _strip_think_tags,
)
from .offline_engine import _run_offline_deterministic_agent
from .orchestrator import run_scouting_agent_chat
from .prompts import AGENT_SYSTEM_PROMPT, AGENT_TOOLS_SCHEMA, COMPARE_METRICS
from .tools import _execute_tool, build_player_comparison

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
