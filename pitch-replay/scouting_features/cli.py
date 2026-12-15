"""Command-line interface for extracting 41-column scouting features from pitch-replay tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contracts import PlayerMetadataInput
from .feature_builder import build_player_feature_vector, export_player_features
from .tracking_events import extract_events_from_clip, load_tracking_clip
from .vlm_enricher import enrich_events_with_vlm


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scouting_features.cli",
        description="Extract 41-column Football Scouting ML features from pitch-replay tracking output.",
    )
    parser.add_argument(
        "--tracking",
        required=True,
        help="Path to pitch-replay clip folder/CSV, or 'synthetic' for built-in offline demo.",
    )
    parser.add_argument("--track-id", type=int, required=True, help="Target player's track_id.")
    parser.add_argument("--position", required=True, choices=["DEF", "MID", "FWD"], help="Target position_group.")
    parser.add_argument("--age", type=float, required=True, help="Exact player age (years).")
    parser.add_argument("--height", type=float, required=True, help="Player height (cm).")
    parser.add_argument("--weight", type=float, required=True, help="Player weight (kg).")
    parser.add_argument("--player-name", default="Target Player", help="Display player name.")
    parser.add_argument("--league-power", type=float, default=75.0, help="League power rating (0-100).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output artifacts.")
    parser.add_argument("--video", type=Path, default=None, help="Optional source match MP4 path for VLM enrichment.")
    parser.add_argument("--use-vlm", action="store_true", help="Enable optional Gemini 2.5 Flash clip refinement.")
    return parser


def run_pipeline(
    *,
    tracking: str | Path,
    track_id: int,
    position: str,
    age: float,
    height: float,
    weight: float,
    output_dir: Path,
    player_name: str = "Target Player",
    league_power: float = 75.0,
    video: Path | None = None,
    use_vlm: bool = False,
) -> dict[str, Path]:
    """Run end-to-end feature extraction pipeline and write all JSON/CSV outputs."""
    metadata = PlayerMetadataInput(
        player_name=player_name,
        track_id=track_id,
        position_group=position,  # type: ignore[arg-type]
        age_exact=age,
        height_cm=height,
        weight_kg=weight,
        league_power_rating=league_power,
    )
    clip = load_tracking_clip(tracking)
    heuristic_events, windows = extract_events_from_clip(clip, track_id=track_id)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    windows_path = output_dir / "ball_proximity_windows.json"
    windows_path.write_text(
        json.dumps([w.model_dump() for w in windows], indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    final_events = enrich_events_with_vlm(
        heuristic_events,
        windows,
        metadata,
        video_path=video,
        use_vlm=use_vlm,
    )
    raw_events_path = output_dir / "raw_events.json"
    raw_events_path.write_text(final_events.model_dump_json(indent=2) + "\n", encoding="utf-8")

    feature_vec = build_player_feature_vector(final_events, metadata)
    json_path, csv_path = export_player_features(feature_vec, output_dir)

    return {
        "player_features_json": json_path,
        "player_features_csv": csv_path,
        "ball_proximity_windows_json": windows_path,
        "raw_events_json": raw_events_path,
    }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    outputs = run_pipeline(
        tracking=args.tracking,
        track_id=args.track_id,
        position=args.position,
        age=args.age,
        height=args.height,
        weight=args.weight,
        output_dir=args.output_dir,
        player_name=args.player_name,
        league_power=args.league_power,
        video=args.video,
        use_vlm=args.use_vlm,
    )
    payload = json.loads(outputs["player_features_json"].read_text(encoding="utf-8"))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
