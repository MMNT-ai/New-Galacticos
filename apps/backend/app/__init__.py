"""Application subpackage for API routes, services, and worker orchestration."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_APPS = _ROOT / "apps"
for _p in (str(_APPS), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
