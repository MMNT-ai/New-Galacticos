"""Optional Gemini 2.5 Flash video-clip enricher for fine-grained scouting events."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import warnings
from pathlib import Path

from .contracts import BallProximityWindow, PlayerMetadataInput, RawMatchEvents

logger = logging.getLogger(__name__)

_STATS_PROMPT_TEMPLATE = """You are an expert StatsBomb-calibrated football video analyst.
Review the trimmed player-proximity clips for target player `{player_name}` (track_id={track_id}, position={position_group})
and refine the heuristic tracking event counts below.

Tracking baseline (duration={minutes_played:.2f} min):
{baseline_json}

Definitions:
- `passes_key`: completed pass directly leading to a shot attempt or dangerous penalty-box chance creation.
- `dribbles_success` / `dribbles_attempts`: intentional 1v1 take-on beat vs defender / total attempts.
- `shots_on` / `shots_total`: goal-bound shots saved or scored (not woodwork/blocked/off-target).
- `tackles_blocks`: intentional defensive shot or cross blocks by target player.
- `fouls_drawn` / `fouls_committed`: referee-awarded fouls won vs committed.
- `goals_total`, `goals_assists`, `penalty_scored`, `cards_yellow`, `cards_red`: match outcomes involving target player.

Return strictly valid JSON conforming to the RawMatchEvents schema. Keep `minutes_played`, `top_speed_kmh`,
`distance_per90_km`, and `sprint_count_per90` unchanged from tracking unless obviously invalid."""


def _clip_span_4_to_6s(window: BallProximityWindow, max_duration_s: float | None = None) -> tuple[float, float]:
    """Normalize any proximity window into a focused 4-6s video clip span."""
    mid = 0.5 * (window.start_sec + window.end_sec)
    span = window.end_sec - window.start_sec
    target_span = min(6.0, max(4.0, span))
    half = 0.5 * target_span
    start = max(0.0, mid - half)
    end = start + target_span
    if max_duration_s is not None and end > max_duration_s:
        end = max_duration_s
        start = max(0.0, end - target_span)
    return round(start, 3), round(end, 3)


def _extract_subclips_ffmpeg(
    video_path: Path,
    windows: list[BallProximityWindow],
    out_dir: Path,
    max_clips: int = 8,
) -> list[Path]:
    """Cut 4-6s MP4 subclips via imageio-ffmpeg (if available)."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return []

    clips: list[Path] = []
    for idx, win in enumerate(windows[:max_clips]):
        start_s, end_s = _clip_span_4_to_6s(win)
        if end_s <= start_s:
            continue
        out_file = out_dir / f"window_{idx:02d}_{start_s:.1f}_{end_s:.1f}.mp4"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            str(start_s),
            "-to",
            str(end_s),
            "-i",
            str(video_path),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(out_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and out_file.exists() and out_file.stat().st_size > 0:
            clips.append(out_file)
    return clips


def enrich_events_with_vlm(
    heuristic_events: RawMatchEvents,
    windows: list[BallProximityWindow],
    metadata: PlayerMetadataInput,
    video_path: str | Path | None = None,
    *,
    use_vlm: bool = False,
    api_key: str | None = None,
    model_name: str = "gemini-2.5-flash",
) -> RawMatchEvents:
    """Optionally refine tracking heuristics using Gemini 2.5 Flash structured output.

    Falls back gracefully to `heuristic_events` whenever `--use-vlm` is False,
    the video path is missing/unreadable, `GEMINI_API_KEY` is unset, or API calls fail.
    """
    if not use_vlm:
        return heuristic_events

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not resolved_key:
        warnings.warn(
            "GEMINI_API_KEY is not set; falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return heuristic_events

    if video_path is None or not Path(video_path).is_file():
        warnings.warn(
            f"Source video not found ({video_path}); falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return heuristic_events

    if not windows:
        logger.info("No ball-proximity windows detected; skipping VLM enrichment.")
        return heuristic_events

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        warnings.warn(
            f"google-genai package unavailable ({exc}); falling back to heuristic events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return heuristic_events

    try:
        with tempfile.TemporaryDirectory(prefix="scouting_vlm_") as tmp_dir:
            subclips = _extract_subclips_ffmpeg(Path(video_path), windows, Path(tmp_dir))
            if not subclips:
                warnings.warn(
                    "Unable to extract 4-6s video clips (ffmpeg unavailable); returning heuristics.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return heuristic_events

            client = genai.Client(api_key=resolved_key)
            contents: list[object] = []
            for clip_file in subclips:
                contents.append(types.Part.from_bytes(data=clip_file.read_bytes(), mime_type="video/mp4"))

            prompt = _STATS_PROMPT_TEMPLATE.format(
                player_name=metadata.player_name,
                track_id=metadata.track_id,
                position_group=metadata.position_group,
                minutes_played=heuristic_events.minutes_played,
                baseline_json=heuristic_events.model_dump_json(indent=2),
            )
            contents.append(prompt)

            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RawMatchEvents,
                    temperature=0.1,
                ),
            )
            refined = RawMatchEvents.model_validate_json(resp.text)
            # Lock continuous kinematics strictly to measured tracking outputs
            return refined.model_copy(
                update={
                    "minutes_played": heuristic_events.minutes_played,
                    "top_speed_kmh": heuristic_events.top_speed_kmh,
                    "distance_per90_km": heuristic_events.distance_per90_km,
                    "sprint_count_per90": heuristic_events.sprint_count_per90,
                }
            )
    except Exception as exc:
        warnings.warn(
            f"Gemini VLM enrichment failed ({exc}); falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return heuristic_events
