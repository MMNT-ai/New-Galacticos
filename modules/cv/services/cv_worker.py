"""Thin compatibility alias forwarding to `modules.cv.step_05_chunked_video_orchestration.cv_worker` (zero duplication)."""

import sys as _sys
from modules.cv.step_05_chunked_video_orchestration.cv_worker import *  # noqa: F401,F403
import modules.cv.step_05_chunked_video_orchestration.cv_worker as _impl

_sys.modules[__name__] = _impl
