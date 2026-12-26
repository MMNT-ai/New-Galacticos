"""Thin compatibility alias forwarding to `modules.agent_rag.step_01_llm_provider_routing.llm_router` (zero duplication)."""

import sys as _sys
from modules.agent_rag.step_01_llm_provider_routing.llm_router import *  # noqa: F401,F403
import modules.agent_rag.step_01_llm_provider_routing.llm_router as _impl

_sys.modules[__name__] = _impl
