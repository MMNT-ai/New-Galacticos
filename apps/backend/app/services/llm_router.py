"""Backward-compatible alias forwarding to `modules.agent_rag.services.llm_router`."""

import sys as _sys
from modules.agent_rag.services.llm_router import *  # noqa: F401,F403
import modules.agent_rag.services.llm_router as _impl

_sys.modules[__name__] = _impl
