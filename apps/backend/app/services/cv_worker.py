"""Backward-compatible alias forwarding to `modules.cv.services.cv_worker`."""

import sys as _sys
from modules.cv.services.cv_worker import *  # noqa: F401,F403
import modules.cv.services.cv_worker as _impl

_sys.modules[__name__] = _impl
