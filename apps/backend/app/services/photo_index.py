"""Local indexed player photo URL resolver loaded from sharded alphabetical JSON maps."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from ..core.config import settings

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))

from src.preprocessing import normalize_text  # noqa: E402


class PhotoIndex:
    """Fast in-memory player portrait lookup built from `photos/<a..z>.json`."""

    def __init__(self, photos_dir: Path | None = None):
        self.photos_dir = photos_dir or settings.photos_dir
        self._map: dict[str, str] = {}
        self.load()

    def load(self) -> None:
        self._map.clear()
        if not self.photos_dir.is_dir():
            return
        for jf in self.photos_dir.glob("*.json"):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            for raw_name, url in data.items():
                if not isinstance(url, str) or not url.startswith("http"):
                    continue
                norm = normalize_text(str(raw_name))
                if norm and norm not in self._map:
                    self._map[norm] = url

    def lookup(self, name: str) -> Optional[str]:
        norm = normalize_text(name)
        if not norm:
            return None
        return self._map.get(norm)
