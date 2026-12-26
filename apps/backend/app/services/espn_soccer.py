"""Backward-compatible alias forwarding to `modules.agent_rag.services.espn_soccer`."""

import sys as _sys
from modules.agent_rag.services.espn_soccer import *  # noqa: F401,F403
import modules.agent_rag.services.espn_soccer as _impl

_sys.modules[__name__] = _impl
