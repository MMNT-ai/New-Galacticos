"""Backward-compatible alias forwarding to `modules.agent_rag.services.ai_assistant`."""

import sys as _sys
from modules.agent_rag.services.ai_assistant import *  # noqa: F401,F403
import modules.agent_rag.services.ai_assistant as _impl

_sys.modules[__name__] = _impl
