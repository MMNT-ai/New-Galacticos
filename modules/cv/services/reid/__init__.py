"""Thin compatibility alias forwarding to `modules.cv.step_02_tracking_and_reid.reid` (zero duplication)."""

import sys as _sys
from modules.cv.step_02_tracking_and_reid.reid import *  # noqa: F401,F403
import modules.cv.step_02_tracking_and_reid.reid as _impl

_sys.modules[__name__] = _impl
