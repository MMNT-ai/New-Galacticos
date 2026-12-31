"""Multi-provider VLM video/keyframe enricher (Gemini + NVIDIA NIM / OpenRouter / Groq / Ollama via LiteLLM)."""

from __future__ import annotations

import base64
import logging
import os
import re
import socket
import subprocess
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Optional

from .contracts import BallProximityWindow, PlayerMetadataInput, RawMatchEvents

logger = logging.getLogger(__name__)

LAST_VLM_DIAGNOSTICS: dict[str, Any] = {}


def _probe_local_ollama(timeout_s: float = 0.8) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=timeout_s):
            return True
    except OSError:
        return False


def _diff_changed_fields(before: RawMatchEvents, after: RawMatchEvents) -> list[str]:
    changed: list[str] = []
    b_d = before.model_dump()
    a_d = after.model_dump()
    for k, bv in b_d.items():
        if a_d.get(k) != bv:
            changed.append(k)
    return changed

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
    diagnostics: Optional[dict[str, Any]] = None,
) -> Optional[RawMatchEvents]:
    """Run multimodal keyframe refinement via LiteLLM with multi-model resilience (no blind break on first 503)."""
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

    candidate_models: list[str] = [model_name]
    if is_nvidia:
        # Resilient multi-family NIM VLM chain: if Nemotron's image-safety sidecar returns 503,
        # continue cleanly to non-Nemotron multimodal models hosted on the same NIM endpoint!
        nim_pool = [
            "qwen/qwen4-35b-a3b",
            "minimaxai/minimax-m3.1-flash",
            "stepfun-ai/step-5-preview",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        ]
        if not _is_multimodal_nim_model(model_name):
            candidate_models = []
        for m_alt in nim_pool:
            if m_alt not in candidate_models:
                candidate_models.append(m_alt)
        candidate_models = candidate_models[:5]

    if diagnostics is not None:
        diagnostics.setdefault("attempted_models", [])
        diagnostics.setdefault("errors", [])

    for cand_model in candidate_models:
        if diagnostics is not None:
            diagnostics["attempted_models"].append(f"{provider}:{cand_model}")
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
            "timeout": 25,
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
                if diagnostics is not None:
                    diagnostics["errors"].append(f"{cand_model}: empty response")
                continue
            refined = _parse_raw_events_json(txt)
            clamped = _clamp_refined_events(refined, heuristic_events)
            if diagnostics is not None:
                diagnostics["succeeded_model"] = cand_model
                diagnostics["provider_used"] = provider
                diagnostics["changed_fields"] = _diff_changed_fields(heuristic_events, clamped)
            return clamped
        except Exception as exc:
            err_s = str(exc)
            if diagnostics is not None:
                diagnostics["errors"].append(f"{cand_model}: {err_s[:140]}")
            logger.warning("LiteLLM VLM keyframe call failed (%s): %s — trying next model.", cand_model, err_s[:160])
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
    diagnostics_out: Optional[dict[str, Any]] = None,
) -> RawMatchEvents:
    """Refine tracking heuristics via configured VLM with resilient multi-model & multi-provider fallback.

    Falls back gracefully to `heuristic_events` whenever `use_vlm` is False,
    the video path is missing/unreadable, no AI key is available, or VLM calls fail.
    """
    global LAST_VLM_DIAGNOSTICS
    t_start = time.perf_counter()
    diag: dict[str, Any] = {
        "enabled": bool(use_vlm),
        "attempted_models": [],
        "succeeded_model": None,
        "provider_used": None,
        "errors": [],
        "changed_fields": [],
        "latency_ms": 0.0,
    }

    def _finalize(res: RawMatchEvents) -> RawMatchEvents:
        diag["latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        LAST_VLM_DIAGNOSTICS = dict(diag)
        if diagnostics_out is not None:
            diagnostics_out.clear()
            diagnostics_out.update(diag)
        return res

    if not use_vlm:
        return _finalize(heuristic_events)

    is_ollama = bool(base_url and ("11434" in base_url or "ollama" in base_url.lower()))
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ("ollama" if is_ollama else None)
    if not resolved_key:
        diag["errors"].append("no_api_key")
        warnings.warn(
            "No AI API key configured for VLM enrichment; falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _finalize(heuristic_events)

    # Prefer annotated overlay video (contains green TARGET #ID box & cyan ball) if readable
    chosen_video: Optional[Path] = None
    if overlay_video_path is not None and Path(overlay_video_path).is_file():
        chosen_video = Path(overlay_video_path)
    elif video_path is not None and Path(video_path).is_file():
        chosen_video = Path(video_path)

    if chosen_video is None:
        diag["errors"].append("video_not_found")
        warnings.warn(
            f"Source video not found ({video_path}); falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _finalize(heuristic_events)

    if not windows:
        diag["errors"].append("no_windows")
        logger.info("No ball-proximity windows detected; skipping VLM enrichment.")
        return _finalize(heuristic_events)

    # Path A: Native MP4 Subclip VLM for Google Gemini (skip raw MP4 for Gemma open models, which take keyframes!)
    is_gemma_model = "gemma-" in (model_name or "").lower()
    if provider == "gemini" and not is_gemma_model:
        try:
            from google import genai
            from google.genai import types

            with tempfile.TemporaryDirectory(prefix="scouting_vlm_") as tmp_dir:
                subclips = _extract_subclips_ffmpeg(chosen_video, windows, Path(tmp_dir))
                if subclips:
                    diag["attempted_models"].append(f"gemini_video:{model_name}")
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
                    clamped = _clamp_refined_events(refined, heuristic_events)
                    diag["succeeded_model"] = model_name
                    diag["provider_used"] = "gemini_video"
                    diag["changed_fields"] = _diff_changed_fields(heuristic_events, clamped)
                    return _finalize(clamped)
        except Exception as exc:
            diag["errors"].append(f"gemini_video:{model_name}: {str(exc)[:140]}")
            logger.warning("Gemini native video VLM failed (%s); trying LiteLLM keyframe VLM.", str(exc)[:180])

    # Path B: Unified LiteLLM Keyframe Multimodal VLM (primary provider -> secondary env providers)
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
            diagnostics=diag,
        )
        if refined_lm is not None:
            return _finalize(refined_lm)

        # Build ordered secondary providers ONLY when keys/services actually exist
        fallback_providers: list[tuple[str, str, Optional[str], str]] = []
        env_gem = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if provider != "gemini" and env_gem:
            fallback_providers.append(("gemini", env_gem, None, "gemini-2.5-flash"))
        env_or = os.environ.get("OPENROUTER_API_KEY")
        if env_or and "openrouter.ai" not in (base_url or "").lower():
            fallback_providers.append(("openai_compatible", env_or, "https://openrouter.ai/api/v1", "google/gemini-2.0-flash-exp:free"))
            fallback_providers.append(("openai_compatible", env_or, "https://openrouter.ai/api/v1", "qwen/qwen2.5-vl-72b-instruct:free"))
        env_groq = os.environ.get("GROQ_API_KEY")
        if env_groq and "groq.com" not in (base_url or "").lower():
            fallback_providers.append(("openai_compatible", env_groq, "https://api.groq.com/openai/v1", "meta-llama/llama-4-scout-17b-16e-instruct"))
        if not is_ollama and _probe_local_ollama():
            fallback_providers.append(("openai_compatible", "ollama", "http://127.0.0.1:11434/v1", "llava:latest"))

        for fb_prov, fb_key, fb_base, fb_model in fallback_providers:
            refined_fb = _enrich_via_litellm_keyframes(
                heuristic_events=heuristic_events,
                windows=windows,
                metadata=metadata,
                source_video=chosen_video,
                provider=fb_prov,
                api_key=fb_key,
                base_url=fb_base,
                model_name=fb_model,
                diagnostics=diag,
            )
            if refined_fb is not None:
                return _finalize(refined_fb)
    except Exception as exc:
        diag["errors"].append(str(exc)[:140])
        warnings.warn(
            f"VLM enrichment failed ({exc}); falling back to heuristic tracking events.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _finalize(heuristic_events)

    warnings.warn(
        "VLM enrichment returned no usable structured response; falling back to heuristic tracking events.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _finalize(heuristic_events)
