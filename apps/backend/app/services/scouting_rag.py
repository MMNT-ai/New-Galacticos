"""Backward-compatible alias forwarding to `modules.agent_rag.services.scouting_rag`."""

import sys as _sys
from modules.agent_rag.services.scouting_rag import *  # noqa: F401,F403
import modules.agent_rag.services.scouting_rag as _impl

_sys.modules[__name__] = _impl
