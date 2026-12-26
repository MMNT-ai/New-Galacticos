"""Backward-compatible alias forwarding to `modules.cv.services.hardware_profile`."""

import sys as _sys
from modules.cv.services.hardware_profile import *  # noqa: F401,F403
import modules.cv.services.hardware_profile as _impl

_sys.modules[__name__] = _impl
