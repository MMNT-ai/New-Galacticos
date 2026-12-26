"""Backward-compatible alias forwarding to `modules.agent_rag.services.scouting_agent`."""

import sys as _sys
from modules.agent_rag.services.scouting_agent import *  # noqa: F401,F403
import modules.agent_rag.services.scouting_agent as _impl

_sys.modules[__name__] = _impl
