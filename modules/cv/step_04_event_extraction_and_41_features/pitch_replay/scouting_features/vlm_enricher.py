"""Multi-provider VLM video/keyframe enricher (Gemini + NVIDIA NIM / OpenRouter / Groq / Ollama via LiteLLM)."""

from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Optional

from .contracts import BallProximityWindow, PlayerMetadataInput, RawMatchEvents

logger = logging.getLogger(__name__)

_STATS_PROMPT_TEMPLATE = """You are an expert StatsBomb-calibrated football video analyst.
Review the trimmed player-proximity {media_kind} for target player `{player_name}` (track_id={track_id}, position={position_group}).
If a green box labeled `TARGET #{track_id}` is drawn on the frames, track ONLY that highlighted player; cyan circles mark the ball.
Refine the heuristic tracking event counts below ONLY where visual evidence clearly supports an update (never invent impossible totals).

Tracking baseline (duration={minutes_played:.2f} min):
{baseline_json}

Definitions:
- `passes_key`: completed pass directly leading to a shot attempt or dangerous penalty-box chance creation.
- `dribbles_success` / `dribbles_attempts`: intentional 1v1 take-on beat vs defender / total attempts.
- `shots_on` / `shots_total`: goal-bound shots saved or scored (not woodwork/blocked/off-target).
- `tackles_blocks`: intentional defensive shot or cross blocks by target player.
- `fouls_drawn` / `fouls_committed`: referee-awarded fouls won vs committed.
- `goals_total`, `goals_assists`, `penalty_scored`, `cards_yellow`, `cards_red`: match outcomes involving target player.

Return ONLY a single strictly valid JSON object conforming to the RawMatchEvents schema (no markdown fences, no commentary).
Keep `minutes_played`, `top_speed_kmh`, `distance_per90_km`, and `sprint_count_per90` unchanged from tracking."""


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

    ranked = sorted(windows, key=lambda w: (w.min_distance_m, w.start_sec))[:max_clips]
    selected = sorted(ranked, key=lambda w: w.start_sec)
    clips: list[Path] = []
    for idx, win in enumerate(selected):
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


def _extract_window_keyframes_b64(
    video_path: Path,
    windows: list[BallProximityWindow],
    *,
    max_windows: int = 4,
    frames_per_window: int = 4,
    max_width: int = 768,
) -> list[tuple[float, str]]:
    """Extract annotated JPEG keyframes across top ball-proximity windows for OpenAI-compatible VLMs."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    results: list[tuple[float, str]] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur_s = total_frames / max(1.0, fps) if total_frames > 0 else None

        ranked = sorted(windows, key=lambda w: (w.min_distance_m, w.start_sec))[:max_windows]
        selected = sorted(ranked, key=lambda w: w.start_sec)
        for win in selected:
            start_s, end_s = _clip_span_4_to_6s(win, max_duration_s=dur_s)
            if end_s <= start_s:
                continue
            times = np.linspace(start_s, end_s, num=frames_per_window)
            for ts in times:
                f_idx = max(0, min(total_frames - 1, int(round(float(ts) * fps)))) if total_frames > 0 else int(round(float(ts) * fps))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, im = cap.read()
                if not ok or im is None:
                    continue
                h, w = im.shape[:2]
                if w > max_width:
                    nh = max(2, int(round(h * (max_width / float(w)))))
                    im = cv2.resize(im, (max_width, nh), interpolation=cv2.INTER_AREA)
                # Stamp timestamp cleanly in corner so temporal order is unambiguous to VLM
                cv2.putText(
                    im,
                    f"t={float(ts):.1f}s",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (77, 255, 200),
                    2,
                    cv2.LINE_AA,
                )
                ok_enc, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok_enc:
                    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    results.append((round(float(ts), 2), f"data:image/jpeg;base64,{b64}"))
    finally:
        cap.release()
    return results


def _parse_raw_events_json(raw_text: str) -> RawMatchEvents:
    txt = (raw_text or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
    txt = re.sub(r"\s*```$", "", txt)
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        txt = txt[start : end + 1]
    return RawMatchEvents.model_validate_json(txt)


def _clamp_refined_events(refined: RawMatchEvents, baseline: RawMatchEvents) -> RawMatchEvents:
    """Lock measured kinematics and enforce physical consistency bounds on refined event counts."""
    passes_tot = max(0, int(refined.passes_total))
    passes_key = min(passes_tot, max(0, int(refined.passes_key)))
    shots_tot = max(0, int(refined.shots_total))
    shots_on = min(shots_tot, max(0, int(refined.shots_on)))
    goals_tot = min(max(shots_on, shots_tot), max(0, int(refined.goals_total)))
    drib_att = max(0, int(refined.dribbles_attempts))
    drib_suc = min(drib_att, max(0, int(refined.dribbles_success)))
    duels_tot = max(0, int(refined.duels_total))
    duels_won = min(duels_tot, max(0, int(refined.duels_won)))
    return refined.model_copy(
        update={
            "minutes_played": baseline.minutes_played,
            "top_speed_kmh": baseline.top_speed_kmh,
            "distance_per90_km": baseline.distance_per90_km,
            "sprint_count_per90": baseline.sprint_count_per90,
            "passes_total": passes_tot,
            "passes_key": passes_key,
            "shots_total": shots_tot,
            "shots_on": shots_on,
            "goals_total": goals_tot,
            "dribbles_attempts": drib_att,
            "dribbles_success": drib_suc,
            "duels_total": duels_tot,
            "duels_won": duels_won,
        }
    )


def _is_multimodal_nim_model(model_id: str) -> bool:
    low = (model_id or "").lower()
    return any(
        tok in low
        for tok in (
            "super-vl",
            "nano-omni",
            "step-5",
            "glm-5",
            "minimax-m3",
            "inkling",
            "-vl",
            "vision",
            "omni",
            "paligemma",
        )
    )


def _enrich_via_litellm_keyframes(
    *,
    heuristic_events: RawMatchEvents,
    windows: list[BallProximityWindow],
    metadata: PlayerMetadataInput,
    source_video: Path,
    provider: str,
    api_key: str,
    base_url: Optional[str],
    model_name: str,
) -> Optional[RawMatchEvents]:
    """Run multimodal keyframe refinement via LiteLLM (NVIDIA NIM, OpenRouter, Groq Vision, Ollama, OpenAI)."""
    try:
        import litellm

        litellm.drop_params = True
        litellm.suppress_debug_info = True
    except ImportError:
        return None

    keyframes = _extract_window_keyframes_b64(source_video, windows, max_windows=4, frames_per_window=4)
    if not keyframes:
        return None

    prompt = _STATS_PROMPT_TEMPLATE.format(
        media_kind="sequential keyframes",
        player_name=metadata.player_name,
        track_id=metadata.track_id,
        position_group=metadata.position_group,
        minutes_played=heuristic_events.minutes_played,
        baseline_json=heuristic_events.model_dump_json(indent=2),
    )

    content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for _, data_uri in keyframes:
        content_parts.append({"type": "image_url", "image_url": {"url": data_uri}})

    base = (base_url or "").strip().rstrip("/")
    is_nvidia = "nvidia.com" in base.lower()
    is_openrouter = "openrouter.ai" in base.lower()

    candidate_models = [model_name]
    if is_nvidia and not _is_multimodal_nim_model(model_name):
        candidate_models = [
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            model_name,
        ]

    for cand_model in candidate_models:
        if provider == "gemini":
            lm_model = cand_model if cand_model.startswith("gemini/") else f"gemini/{cand_model}"
        elif is_openrouter:
            lm_model = cand_model if cand_model.startswith("openrouter/") else f"openrouter/{cand_model}"
        else:
            lm_model = cand_model if cand_model.startswith("openai/") else f"openai/{cand_model}"

        kwargs: dict[str, Any] = {
            "model": lm_model,
            "api_key": api_key,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0.1,
            "max_tokens": 1800,
            "timeout": 35,
            "num_retries": 0,
            "drop_params": True,
        }
        if provider != "gemini" and not is_openrouter:
            kwargs["api_base"] = base or "https://api.openai.com/v1"
        if is_openrouter or is_nvidia:
            kwargs["extra_headers"] = {
                "HTTP-Referer": "http://localhost:3010",
                "X-Title": "New Galacticos",
            }
        if is_nvidia and "nemotron" in cand_model.lower():
            # Disable chain-of-thought on Nemotron NIM VLMs so JSON stays fast and never empties content.
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        try:
            resp = litellm.completion(**kwargs)
            msg = resp.choices[0].message
            raw_c = getattr(msg, "content", None)
            if isinstance(raw_c, list):
                txt = "\n".join(str(p.get("text") or "") for p in raw_c if isinstance(p, dict)).strip()
            else:
                txt = str(raw_c or "").strip()
            if not txt:
                txt = str(getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "").strip()
            if not txt:
                continue
            refined = _parse_raw_events_json(txt)
            return _clamp_refined_events(refined, heuristic_events)
        except Exception as exc:
            err_s = str(exc)
            if "content safety screening" in err_s.lower():
                logger.warning("NVIDIA NIM image safety sidecar is temporarily unavailable (503); skipping remaining NIM VLM retries (%s).", cand_model)
                break
            logger.warning("LiteLLM VLM keyframe call failed (%s): %s", cand_model, err_s[:180])
            continue
    return None


def enrich_events_with_vlm(
    heuristic_events: RawMatchEvents,
    windows: list[BallProximityWindow],
    metadata: PlayerMetadataInput,
    video_path: str | Path | None = None,
    *,
    use_vlm: bool = False,
    api_key: str | None = None,
    model_name: str = "gemini-3.5-flash",
    provider: str = "gemini",
    base_url: str | None = None,
    overlay_video_path: str | Path | None = None,
) -> RawMatchEvents:
    """Refine tracking heuristics via configured VLM (Gemini Video OR NVIDIA NIM / OpenRouter / Groq / Ollama Keyframes).

    Falls back gracefully to `heuristic_events` whenever `use_vlm` is False,
    the video path is missing/unreadable, no AI key is available, or VLM calls fail.
    """
    if not use_vlm:
        return heuristic_events

    is_ollama = bool(base_url and ("11434" in base_url or "ollama" in base_url.lower()))
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ("ollama" if is_ollama else None)
    if not resolved_key:
        warnings.warn(
            "No AI API key configured for VLM enrichment; falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return heuristic_events

    # Prefer annotated overlay video (contains green TARGET #ID box & cyan ball) if readable
    chosen_video: Optional[Path] = None
    if overlay_video_path is not None and Path(overlay_video_path).is_file():
        chosen_video = Path(overlay_video_path)
    elif video_path is not None and Path(video_path).is_file():
        chosen_video = Path(video_path)

    if chosen_video is None:
        warnings.warn(
            f"Source video not found ({video_path}); falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return heuristic_events

    if not windows:
        logger.info("No ball-proximity windows detected; skipping VLM enrichment.")
        return heuristic_events

    # Path A: Native MP4 Subclip VLM for Google Gemini (skip raw MP4 for Gemma open models, which take keyframes!)
    is_gemma_model = "gemma-" in (model_name or "").lower()
    if provider == "gemini" and not is_gemma_model:
        try:
            from google import genai
            from google.genai import types

            with tempfile.TemporaryDirectory(prefix="scouting_vlm_") as tmp_dir:
                subclips = _extract_subclips_ffmpeg(chosen_video, windows, Path(tmp_dir))
                if subclips:
                    client = genai.Client(
                        api_key=resolved_key,
                        http_options=types.HttpOptions(timeout=45_000, retry_options=types.HttpRetryOptions(attempts=1)),
                    )
                    contents: list[object] = [
                        types.Part.from_bytes(data=clip_file.read_bytes(), mime_type="video/mp4")
                        for clip_file in subclips
                    ]
                    prompt = _STATS_PROMPT_TEMPLATE.format(
                        media_kind="video clips",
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
                    parsed_obj = getattr(resp, "parsed", None)
                    if isinstance(parsed_obj, RawMatchEvents):
                        refined = parsed_obj
                    elif isinstance(parsed_obj, dict):
                        refined = RawMatchEvents.model_validate(parsed_obj)
                    else:
                        refined = _parse_raw_events_json(getattr(resp, "text", None) or "")
                    return _clamp_refined_events(refined, heuristic_events)
        except Exception as exc:
            logger.warning("Gemini native video VLM failed (%s); trying LiteLLM keyframe VLM.", str(exc)[:180])

    # Path B: Unified LiteLLM Keyframe Multimodal VLM (NVIDIA NIM, OpenRouter, Groq, Ollama, OpenAI, or Gemini fallback)
    try:
        refined_lm = _enrich_via_litellm_keyframes(
            heuristic_events=heuristic_events,
            windows=windows,
            metadata=metadata,
            source_video=chosen_video,
            provider=provider,
            api_key=resolved_key,
            base_url=base_url,
            model_name=model_name,
        )
        if refined_lm is not None:
            return refined_lm
        # Optional non-NVIDIA fallback when e.g. NVIDIA image-safety returns 503 and a Gemini key exists in env
        env_gem = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if provider != "gemini" and env_gem:
            refined_fb = _enrich_via_litellm_keyframes(
                heuristic_events=heuristic_events,
                windows=windows,
                metadata=metadata,
                source_video=chosen_video,
                provider="gemini",
                api_key=env_gem,
                base_url=None,
                model_name="gemini-2.5-flash",
            )
            if refined_fb is not None:
                return refined_fb
    except Exception as exc:
        warnings.warn(
            f"VLM enrichment failed ({exc}); falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return heuristic_events

    warnings.warn(
        "VLM enrichment returned no usable structured response; falling back to heuristic tracking events.",
        RuntimeWarning,
        stacklevel=2,
    )
    return heuristic_events
