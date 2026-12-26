"""Thin compatibility alias forwarding to `modules.agent_rag.step_02_tool_calling_and_agent_loop.scouting_agent` (zero duplication)."""

import sys as _sys
from modules.agent_rag.step_02_tool_calling_and_agent_loop.scouting_agent import *  # noqa: F401,F403
import modules.agent_rag.step_02_tool_calling_and_agent_loop.scouting_agent as _impl

_sys.modules[__name__] = _impl
