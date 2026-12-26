"""Backward-compatible alias forwarding to `modules.cv.services.detector_ab`."""

import sys as _sys
from modules.cv.services.detector_ab import *  # noqa: F401,F403
import modules.cv.services.detector_ab as _impl

_sys.modules[__name__] = _impl
