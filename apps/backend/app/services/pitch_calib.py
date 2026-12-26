"""Backward-compatible alias forwarding to `modules.cv.services.pitch_calib`."""

import sys as _sys
from modules.cv.services.pitch_calib import *  # noqa: F401,F403
import modules.cv.services.pitch_calib as _impl

_sys.modules[__name__] = _impl
