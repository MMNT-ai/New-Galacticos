"""Scouting feature extraction extension for `pitch-replay`.

Bridges `pitch-replay` tracking and possession statistics into the exact 41-column
feature vector required by our downstream Football Scouting ML Suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from the `pitch-replay/` root without editable install
try:
    import pitch_replay  # noqa: F401
except ImportError:
    _src_dir = Path(__file__).resolve().parents[1] / "src"
    if _src_dir.is_dir() and str(_src_dir) not in sys.path:
        sys.path.insert(0, str(_src_dir))

from .contracts import (
    ML_INPUT_COLUMNS_41,
    BallProximityWindow,
    PlayerFeatureVector,
    PlayerMetadataInput,
    RawMatchEvents,
)
from .feature_builder import build_player_feature_vector, export_player_features
from .tracking_events import extract_events_from_clip, load_tracking_clip
from .vlm_enricher import enrich_events_with_vlm

__all__ = [
    "BallProximityWindow",
    "ML_INPUT_COLUMNS_41",
    "PlayerFeatureVector",
    "PlayerMetadataInput",
    "RawMatchEvents",
    "build_player_feature_vector",
    "enrich_events_with_vlm",
    "export_player_features",
    "extract_events_from_clip",
    "load_tracking_clip",
]
