"""End-to-end CV preview generation & 1-minute chunked full video analysis pipeline."""

from __future__ import annotations

import gc
import json
import logging
import math
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pandas as pd

from backend.app.core.config import settings
from backend.app.schemas.api import (
    FeatureFieldProvenance, FullPlayerReport, PhysicalTelemetrySummary, PlayerSummary,
    PositionML, TacticalReplaySummary, TrackCandidate, VideoEventEvidence, VideoJobStatus, VideoReportResponse,
)
from modules.cv.services.detector_ab import DetectorKind, create_detector
from modules.cv.services.hardware_profile import CVExecutionPlan, HardwareManager, HardwareProfileMode
from backend.app.services.ml_service import MLScoutingService
from modules.cv.services.pitch_calib import AutoPitchCalibrator, compute_chunk_metric_kinematics
from modules.cv.services.reid import (
    JerseyNumberReader, SigLIPAnchorEmbedder, TargetAnchorGallery, _sample_torso_lab, _select_best_reid_candidate,
    _tracklet_summary, _zone_hsv_hist, estimate_pitch_cmc, extract_reid_descriptor,
    get_shared_siglip, merge_reid_ema, reid_similarity, seed_gallery_from_preview,
    stitch_and_verify_chunk_tracks, warp_bytetrack_state,
)
from modules.cv.services.tactical_analytics import (
    compute_tactical_analytics, render_pass_network_png,
)

if str(settings.pitch_replay_dir / "src") not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir / "src"))
if str(settings.pitch_replay_dir) not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir))
if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))

from pitch_replay.extract.calibration import KeyframeFlowMapper, grass_mask, load_calibration  # noqa: E402
from pitch_replay.extract.detect import DET_COLUMNS, RFDetrDetector  # noqa: E402
from pitch_replay.extract.homography import project  # noqa: E402
from pitch_replay.extract.pipeline import ExtractConfig, run_extract  # noqa: E402
from pitch_replay.extract.shots import find_segments  # noqa: E402
from pitch_replay.extract.teams import assign_roles, track_colours  # noqa: E402
from pitch_replay.extract.track import track_people  # noqa: E402
from pitch_replay.extract.video import VideoReader  # noqa: E402
from pitch_replay.stats import attack_directions, possession, smoothed_speed, sprints, track_kinematics  # noqa: E402
from pitch_replay.tracking import Segment  # noqa: E402
from scouting_features.contracts import ML_INPUT_COLUMNS_41, BallProximityWindow, PlayerMetadataInput, RawMatchEvents  # noqa: E402
from scouting_features.feature_builder import build_player_feature_vector  # noqa: E402
from scouting_features.tracking_events import extract_events_from_clip  # noqa: E402
from scouting_features.vlm_enricher import enrich_events_with_vlm  # noqa: E402
from src.preprocessing import INPUT_COLS_41  # noqa: E402

from .config import (
    ALLOWED_VIDEO_EXTS, CHUNK_DURATION_SEC, LONG_VIDEO_THRESHOLD_SEC, JobCancelledError,
    _CV_IMPORT_ERROR, _GPU_LOCK, _HW_MANAGER, _adaptive_cv_params,
    _ensure_cv_available, _get_cv_plan, _optimal_vram_batch_size,
    get_active_detector_backend, sv,
)
from .events import (
    _assign_chunk_teams_from_lab,
    _clean_chunk_ball_positions,
    _extract_uncalibrated_chunk_events,
    _track_and_bridge_ball_chunk,
    aggregate_chunk_events,
    extract_global_player_events,
    extract_pass_chains,
    interpolate_global_ball_spline,
)
from .tactical_2d import render_tactical_replay
from .tracking import (
    _bridge_short_track_occlusions, _collect_track_reid_and_kinematics, _extract_reid_descriptor,
    _match_preview_track_id, _merge_reid_ema, _reacquire_target_track, _reid_similarity, _track_sampled_chunk,
)
from .video_io import (
    _FastH264Writer, _detect_sampled_wide_segments, _draw_track_overlay,
    _read_sampled_frames, _role_bgr, _transcode_h264, validate_video_file,
)

logger = logging.getLogger(__name__)


def _resolve_rfdetr_cls():
    """Preserve backward compatibility when callers patch `cv_service.RFDetrDetector`."""
    facade = sys.modules.get("backend.app.services.cv_service")
    return getattr(facade, "RFDetrDetector", RFDetrDetector) if facade is not None else RFDetrDetector


def generate_preview_for_job(
    video_path: Path,
    job_dir: Path,
    job_id: str,
    progress_cb: Optional[Callable[[str, int, float | None, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[TrackCandidate], list[str], Optional[str], dict[str, Any]]:
    """Run fast GPU preview pass (first <= 6s) and return Track IDs + visual crops matching chunk tracking config."""
    _ensure_cv_available()
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before preview started.")
    fps, n_frames, width, height = validate_video_file(video_path)
    duration_sec = n_frames / fps
    preview_end_s = min(duration_sec, 6.0)
    plan = _get_cv_plan()
    try:
        cv2.setNumThreads(plan.cpu_threads)
    except Exception:
        pass
    stride, eff_fps, res = _adaptive_cv_params(fps, duration_sec, plan=plan)

    det_kind = get_active_detector_backend()
    if progress_cb:
        progress_cb(
            "preview_and_tracking",
            2,
            15.0,
            f"Scanning first {preview_end_s:.1f}s ({det_kind.upper()} · {plan.resolved_tier.upper()} · res={res}, batch={plan.batch_size})...",
        )

    sampled = _read_sampled_frames(video_path, 0.0, preview_end_s, stride, max_width=plan.work_max_width)
    segments, usable_frames = _detect_sampled_wide_segments(sampled, eff_fps)
    if not usable_frames:
        # Fallback if grass mask threshold skipped frames cleanly
        usable_frames = sampled
        segments = [Segment(sampled[0][0], sampled[-1][0], True)] if sampled else []

    with _GPU_LOCK:
        det = create_detector(det_kind, resolution=res, batch=plan.batch_size, rfdetr_cls=_resolve_rfdetr_cls())
        try:
            dets = det.detect(usable_frames)
        finally:
            det.release()

    if progress_cb:
        progress_cb("preview_and_tracking", 2, 65.0, "Running ByteTrack & torso kit clustering on preview...")

    t_state: dict[str, Any] = {"next_id": 1}
    tracks, lab_samples = _track_sampled_chunk(
        sampled_wide=usable_frames,
        segments=segments,
        dets_local=dets,
        eff_fps=eff_fps,
        frame_offset=0,
        tracker_state=t_state,
    )

    dets.to_parquet(job_dir / "preview_dets.parquet", index=False)
    tracks.to_parquet(job_dir / "preview_tracks.parquet", index=False)

    # Save 3 annotated preview keyframes + track crops + short preview MP4 from in-memory sampled frames
    avail_frames = [f for f, _ in sampled]
    sample_frames = (
        {avail_frames[0], avail_frames[len(avail_frames) // 2], avail_frames[-1]}
        if avail_frames
        else set()
    )
    preview_frame_urls: list[str] = []

    raw_prev_mp4 = job_dir / "preview_raw.mp4"
    prev_mp4 = job_dir / "preview.mp4"
    work_w = min(width, plan.work_max_width)
    scale_w = min(work_w, plan.overlay_max_width)
    scale_h = int(round(height * (scale_w / width)))
    scale_h = scale_h if scale_h % 2 == 0 else scale_h - 1
    out_fps = max(5.0, min(eff_fps, 25.0))
    writer = _FastH264Writer(prev_mp4, raw_prev_mp4, out_fps, scale_w, scale_h, crf=plan.overlay_crf)

    ball_dets = dets[dets.cls == "ball"] if not dets.empty else dets
    tracks_by_f = {int(f): g for f, g in tracks.groupby("frame")} if not tracks.empty else {}
    balls_by_f = {int(f): g for f, g in ball_dets.groupby("frame")} if not ball_dets.empty else {}

    for f, frame in sampled:
        tgrp = tracks_by_f.get(f, tracks.iloc[0:0])
        bgrp = balls_by_f.get(f, ball_dets.iloc[0:0])
        vis = _draw_track_overlay(frame, tgrp, bgrp)
        resized = cv2.resize(vis, (scale_w, scale_h)) if (vis.shape[1] != scale_w or vis.shape[0] != scale_h) else vis
        writer.write(resized)
        if f in sample_frames:
            fname = f"preview_f{f}.jpg"
            cv2.imwrite(str(job_dir / fname), resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
            preview_frame_urls.append(f"/api/jobs/{job_id}/assets/{fname}")
    writer.release()
    if not writer.direct_h264:
        _transcode_h264(raw_prev_mp4, prev_mp4, crf=plan.overlay_crf)

    # Build top visible TrackCandidates + portrait crops using in-memory sampled frames
    candidates: list[TrackCandidate] = []
    if not tracks.empty:
        summary_df = (
            tracks[tracks.cls != "referee"]
            .groupby("track_id")
            .agg(
                frames_visible=("frame", "count"),
                first_frame=("frame", "min"),
                last_frame=("frame", "max"),
                cls=("cls", "first"),
            )
            .sort_values("frames_visible", ascending=False)
        )
        min_vis = min(4, max(2, len(avail_frames) // 5))
        prominent = summary_df[summary_df["frames_visible"] >= min_vis].head(24)

        col_hex_map: dict[int, str] = {}
        for tid_i, s_list in lab_samples.items():
            if not s_list:
                continue
            med_lab = np.median(np.vstack(s_list), axis=0).astype(np.float32)
            rgb = cv2.cvtColor(np.array([[med_lab]], dtype=np.float32), cv2.COLOR_LAB2RGB)[0, 0]
            col_hex_map[int(tid_i)] = "#" + "".join(f"{int(np.clip(round(v * 255), 0, 255)):02X}" for v in rgb)

        frame_img_map = {f: im for f, im in sampled}
        # Cache needed clean preview frames so target anchor seeding skips opening VideoCapture a second time
        anchor_cache_dir = job_dir / "anchor_cache"
        anchor_cache_dir.mkdir(parents=True, exist_ok=True)
        anchor_frame_ids: set[int] = set()
        for tid in prominent.index:
            sub_p = tracks[tracks.track_id == int(tid)].sort_values("frame")
            if not sub_p.empty:
                step_p = max(1, len(sub_p) // 4)
                for fr in sub_p.iloc[::step_p].head(4)["frame"].tolist():
                    anchor_frame_ids.add(int(fr))
                anchor_frame_ids.add(int(sub_p.iloc[-1]["frame"]))
        for af in sorted(anchor_frame_ids):
            im_a = frame_img_map.get(af)
            if im_a is not None:
                cv2.imwrite(str(anchor_cache_dir / f"f_{af}.jpg"), im_a, [cv2.IMWRITE_JPEG_QUALITY, 92])

        crop_urls: dict[int, str] = {}
        for tid in prominent.index:
            tid_i = int(tid)
            sub = tracks[tracks.track_id == tid_i]
            mrow = sub.iloc[len(sub) // 2]
            im = frame_img_map.get(int(mrow.frame))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            pad = 8
            x1, y1 = max(0, int(mrow.x1) - pad), max(0, int(mrow.y1) - pad)
            x2, y2 = min(iw, int(mrow.x2) + pad), min(ih, int(mrow.y2) + pad)
            crop = im[y1:y2, x1:x2]
            if crop.size > 0:
                cname = f"track_{tid_i}.jpg"
                cv2.imwrite(str(job_dir / cname), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                crop_urls[tid_i] = f"/api/jobs/{job_id}/assets/{cname}"

        for tid, row in prominent.iterrows():
            tid_i = int(tid)
            mrow = tracks[tracks.track_id == tid_i].iloc[0]
            candidates.append(
                TrackCandidate(
                    track_id=tid_i,
                    role_hint=str(row["cls"]),
                    team_colour_hex=col_hex_map.get(tid_i),
                    frames_visible=int(row["frames_visible"]),
                    first_frame=int(row["first_frame"]),
                    last_frame=int(row["last_frame"]),
                    sample_bbox_xyxy=[
                        int(round(float(mrow.x1))),
                        int(round(float(mrow.y1))),
                        int(round(float(mrow.x2))),
                        int(round(float(mrow.y2))),
                    ],
                    crop_image_url=crop_urls.get(tid_i),
                )
            )

    gc.collect()
    meta = {"fps": fps, "n_frames": n_frames, "width": width, "height": height, "duration_sec": duration_sec}
    return candidates, preview_frame_urls, f"/api/jobs/{job_id}/assets/preview.mp4", meta


def run_full_video_analysis(
    *,
    video_path: Path,
    job_dir: Path,
    job_id: str,
    player_name: str,
    position_group: PositionML,
    player_age: float,
    height_cm: float,
    weight_kg: float,
    league_power_rating: float,
    target_track_id: int,
    use_vlm: bool,
    calibration_path: Optional[Path],
    ml_service: MLScoutingService,
    progress_cb: Optional[Callable[[str, int, float | None, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> VideoReportResponse:
    """Execute full GPU tracking, optional pitch mapping, event extraction, 41-col bridge, and 3 ML models."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before full analysis started.")
    fps, n_frames, width, height = validate_video_file(video_path)
    duration_sec = n_frames / fps

    # Auto-check matching calibration JSON ONLY if explicitly supplied (or matching clip build dir)
    use_calibrated = False
    cal_obj = None
    if calibration_path is not None and calibration_path.is_file():
        cal_obj = load_calibration(calibration_path)
        use_calibrated = True

    meta_in = PlayerMetadataInput(
        player_name=player_name,
        track_id=target_track_id,
        position_group=position_group,
        age_exact=player_age,
        height_cm=height_cm,
        weight_kg=weight_kg,
        league_power_rating=league_power_rating,
    )

    overlay_out = job_dir / "overlay.mp4"
    raw_overlay = job_dir / "overlay_raw.mp4"
    tactical_2d_out = job_dir / "tactical_2d.mp4"
    raw_tactical_2d = job_dir / "tactical_2d_raw.mp4"
    side_by_side_out = job_dir / "side_by_side.mp4"
    raw_side_by_side = job_dir / "side_by_side_raw.mp4"
    tactical_summary_obj: Optional[TacticalReplaySummary] = None

    if use_calibrated and cal_obj is not None:
        # Calibrated Pitch-Metre Mode
        clip_dir = job_dir / "clip_out"
        if progress_cb:
            progress_cb("player_detection", 4, 25.0, "Running calibrated GPU RF-DETR detection + pitch homography...")

        with _GPU_LOCK:
            plan_cal = _get_cv_plan()
            det_kind_cal = get_active_detector_backend()
            det = create_detector(
                det_kind_cal,
                resolution=plan_cal.resolution,
                batch=plan_cal.batch_size,
                rfdetr_cls=_resolve_rfdetr_cls(),
            )
            cfg = ExtractConfig(start_s=0.0, end_s=min(duration_sec, cal_obj.keyframes[-1].frame / fps + 3.0), device="auto", detector=det, mapper=KeyframeFlowMapper(cal_obj))
            clip = run_extract(video_path, clip_dir, cfg)
            det.release()

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Cancelled during calibrated analysis.")

        if progress_cb:
            progress_cb("event_extraction", 9, 65.0, "Extracting metric kinematics, events, and 2D pitch coordinates...")

        heuristic_events, windows = extract_events_from_clip(clip, target_track_id)
        ai_rt = settings.get_ai_runtime()
        vlm_provider = str(ai_rt.get("provider") or "none")
        vlm_key = ai_rt.get("api_key") or settings.get_gemini_api_key()
        vlm_base = ai_rt.get("base_url")
        vlm_model = str(ai_rt.get("model") or settings.gemini_model_vlm)
        vlm_ready = bool(use_vlm and vlm_provider != "none" and (vlm_key or (vlm_base and "11434" in vlm_base)))
        vlm_diag_cal: dict[str, Any] = {}
        raw_events = enrich_events_with_vlm(
            heuristic_events,
            windows,
            meta_in,
            video_path=video_path,
            use_vlm=vlm_ready,
            api_key=vlm_key,
            model_name=vlm_model,
            provider=("gemini" if vlm_provider == "none" else vlm_provider),
            base_url=vlm_base,
            diagnostics_out=vlm_diag_cal,
        )

        # Extract 2D heatmap points for target track (centered -> standard 0..105 x 0..68)
        t_df = clip.frames[(clip.frames.track_id == target_track_id) & (clip.frames.observed)]
        hm_step = max(1, len(t_df) // 180)
        hm_pts = [
            [round(float(r.x + clip.meta.pitch_length / 2.0), 2), round(float(r.y + clip.meta.pitch_width / 2.0), 2)]
            for r in t_df.iloc[::hm_step].itertuples(index=False)
        ]
        usable_cnt = sum(clip.usable(f) for f in range(clip.meta.n_frames))
        kin = track_kinematics(clip)
        t_kin = kin[kin.track_id == target_track_id]
        dist_m = float(t_kin["cum_distance_m"].max()) if not t_kin.empty else 0.0

        cal_cov = round((usable_cnt / max(1, clip.meta.n_frames)) * 100.0, 1)
        t_vis = round((len(t_df) / max(1, usable_cnt)) * 100.0, 1)
        telemetry = PhysicalTelemetrySummary(
            calibrated_pitch_metres=True,
            calibration_note=f"Calibrated planar homography ({usable_cnt}/{clip.meta.n_frames} frames mapped).",
            observed_duration_sec=round(raw_events.minutes_played * 60.0, 2),
            active_minutes=round(raw_events.minutes_played, 4),
            usable_frame_coverage_pct=cal_cov,
            target_visibility_pct=t_vis,
            calibration_valid_pct=cal_cov,
            top_speed_kmh=round(raw_events.top_speed_kmh, 2),
            distance_km=round(dist_m / 1000.0, 3),
            distance_per90_km=round(raw_events.distance_per90_km, 2),
            sprint_count_per90=round(raw_events.sprint_count_per90, 2),
            heatmap_points_m=hm_pts,
        )

        # Render annotated overlay from saved boxes.parquet
        boxes_df = pd.read_parquet(clip_dir / "boxes.parquet") if (clip_dir / "boxes.parquet").exists() else pd.DataFrame(columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
        scale_w = min(width, 1280)
        scale_h = int(round(height * (scale_w / width)))
        scale_h = scale_h if scale_h % 2 == 0 else scale_h - 1
        writer = cv2.VideoWriter(str(raw_overlay), cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 25.0), (scale_w, scale_h))
        b_groups = {int(f): g for f, g in boxes_df[boxes_df.track_id != 0].groupby("frame")} if not boxes_df.empty else {}
        ball_groups = {int(f): g for f, g in boxes_df[boxes_df.track_id == 0].groupby("frame")} if not boxes_df.empty else {}
        with VideoReader(video_path, 0.0, cfg.end_s) as reader:
            for f, im in reader:
                vis = _draw_track_overlay(
                    im,
                    b_groups.get(f, boxes_df.iloc[0:0]),
                    ball_groups.get(f, boxes_df.iloc[0:0]),
                    highlight_track_id=target_track_id,
                    target_only=True,
                )
                writer.write(cv2.resize(vis, (scale_w, scale_h)) if scale_w != width else vis)
        writer.release()
        _transcode_h264(raw_overlay, overlay_out)

        # Render 2D Tactical Pitch Replay + Side-by-Side (Space Control, Def Lines, Shape, Trails, Sprints)
        obs_ppl = clip.frames[(clip.frames.role != "ball") & (clip.frames.observed)].copy()
        if not obs_ppl.empty:
            p_df_cal = obs_ppl[["frame", "track_id", "x", "y"]].copy()
            p_df_cal["team"] = obs_ppl["role"].astype(str)
            p_df_cal["cls"] = obs_ppl["role"].map(lambda r: "referee" if r == "referee" else "person")
            t_map_cal = {int(tid): str(r) for tid, r in obs_ppl.groupby("track_id")["role"].first().items()}
            b_cal_rows = clip.frames[(clip.frames.role == "ball") & (clip.frames.observed)]
            b_pitch_cal = {
                int(r.frame): (float(r.x), float(r.y))
                for r in b_cal_rows.itertuples(index=False)
                if np.isfinite(float(r.x)) and np.isfinite(float(r.y))
            }
            cal_fps = min(fps, 25.0)
            cal_chains, cal_owner_by_f = extract_pass_chains(
                p_df_cal,
                b_pitch_cal,
                t_map_cal,
                fps=cal_fps,
                eff_fps=cal_fps,
            )
            cal_analytics = compute_tactical_analytics(
                pitch_df=p_df_cal,
                pass_chains=cal_chains,
                owner_by_f=cal_owner_by_f,
                team_map=t_map_cal,
                target_tid=target_track_id,
                fps=cal_fps,
                eff_fps=cal_fps,
                pitch_length=float(clip.meta.pitch_length),
                pitch_width=float(clip.meta.pitch_width),
            )
            attack_map_cal = job_dir / "attack_map.png"
            pass_net_cal = job_dir / "pass_network.png"
            pass_net_cal_ok = render_pass_network_png(
                analytics=cal_analytics,
                out_png=pass_net_cal,
                player_name=player_name,
                pitch_length=float(clip.meta.pitch_length),
                pitch_width=float(clip.meta.pitch_width),
            )
            tact_dict = render_tactical_replay(
                pitch_df=p_df_cal,
                ball_pitch=b_pitch_cal,
                team_map=t_map_cal,
                target_tid=target_track_id,
                fps=cal_fps,
                out_2d_mp4=tactical_2d_out,
                fallback_raw_2d=raw_tactical_2d,
                broadcast_mp4=overlay_out if overlay_out.is_file() else None,
                out_sbs_mp4=side_by_side_out,
                fallback_raw_sbs=raw_side_by_side,
                player_name=player_name,
                crf=20,
                pitch_length=float(clip.meta.pitch_length),
                pitch_width=float(clip.meta.pitch_width),
                pass_chains=cal_chains,
                owner_by_f=cal_owner_by_f,
                out_attack_map_png=attack_map_cal,
            )
            if tact_dict.get("attack_map_generated") and attack_map_cal.is_file():
                tact_dict["attack_map_url"] = f"/api/jobs/{job_id}/assets/attack_map.png"
            tact_dict["pass_network_generated"] = bool(pass_net_cal_ok)
            if pass_net_cal_ok and pass_net_cal.is_file():
                tact_dict["pass_network_url"] = f"/api/jobs/{job_id}/assets/pass_network.png"
            tact_dict["home_xt"] = cal_analytics["home_xt"]
            tact_dict["away_xt"] = cal_analytics["away_xt"]
            tact_dict["progressive_passes_total"] = cal_analytics["progressive_passes_total"]
            tact_dict["progressive_carries_total"] = cal_analytics["progressive_carries_total"]
            tact_dict["all_players_stats"] = cal_analytics["all_players_stats"]
            tact_dict["pass_network_edges"] = cal_analytics["pass_network_edges"]
            tact_dict["pass_chains"] = cal_chains[:10]
            tactical_summary_obj = TacticalReplaySummary(**tact_dict)

        vlm_applied = bool(vlm_ready and windows and (raw_events is not heuristic_events))
        vlm_src_label = "gemini_vlm" if vlm_provider == "gemini" else "vlm_enriched"
        src_kind = vlm_src_label if vlm_applied else "heuristic_calibrated"
        ev_list = [
            VideoEventEvidence(
                event_id=f"win_{idx+1:02d}",
                event_type="ball_proximity_interaction",
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                trigger_frame=w.trigger_frame,
                min_distance_m=w.min_distance_m,
                source=src_kind,  # type: ignore[arg-type]
                note=f"Track #{target_track_id} within {w.min_distance_m:.2f}m of ball ({w.start_sec:.1f}s–{w.end_sec:.1f}s).",
            )
            for idx, w in enumerate(windows[:12])
        ]
    else:
        # Uncalibrated Adaptive-Hardware Chunked Long-Video Mode + 3-Layer Target Re-ID Persistence
        plan = _get_cv_plan()
        try:
            cv2.setNumThreads(plan.cpu_threads)
        except Exception:
            pass
        chunk_sec = plan.chunk_duration_sec
        det_kind = get_active_detector_backend()
        stride, eff_fps, det_res = _adaptive_cv_params(fps, duration_sec, plan=plan)
        n_chunks = max(1, int(math.ceil(duration_sec / chunk_sec)))
        if progress_cb:
            progress_cb(
                "player_detection",
                4,
                18.0,
                f"Starting {det_kind.upper()} ({plan.resolved_tier.upper()}) analysis ({n_chunks} chunks @ {eff_fps:.1f} eff-fps, res={det_res}, batch={plan.batch_size})...",
            )

        work_w = min(width, plan.work_max_width)
        scale_w = min(work_w, plan.overlay_max_width)
        scale_h = int(round(height * (scale_w / width)))
        scale_h = scale_h if scale_h % 2 == 0 else scale_h - 1
        out_fps = max(5.0, min(eff_fps, 60.0))
        writer = _FastH264Writer(overlay_out, raw_overlay, out_fps, scale_w, scale_h, crf=plan.overlay_crf)

        preview_tracks_path = job_dir / "preview_tracks.parquet"
        preview_tracks_df = pd.read_parquet(preview_tracks_path) if preview_tracks_path.is_file() else pd.DataFrame()
        cached_anchor_frames: dict[int, np.ndarray] = {}
        anchor_cache_dir = job_dir / "anchor_cache"
        if anchor_cache_dir.is_dir():
            for fp in anchor_cache_dir.glob("f_*.jpg"):
                try:
                    fid = int(fp.stem.split("_", 1)[1])
                    im_c = cv2.imread(str(fp))
                    if im_c is not None:
                        cached_anchor_frames[fid] = im_c
                except Exception:
                    pass

        tracker_state: dict[str, Any] = {"next_id": 1}
        effective_tid = target_track_id
        fallback_lab: Optional[np.ndarray] = None
        siglip_embedder = get_shared_siglip(enabled=bool(plan.use_reid_bridge))
        pitch_calibrator = AutoPitchCalibrator(
            settings.jobs_dir.parent / "models" / "football-pitch-detection.pt",
            batch_size=max(4, plan.batch_size),
        )
        anchor_gallery = (
            seed_gallery_from_preview(
                video_path=video_path,
                preview_tracks=preview_tracks_df,
                selected_tid=target_track_id,
                fps=fps,
                work_max_width=plan.work_max_width,
                embedder=siglip_embedder,
                cached_frames=cached_anchor_frames or None,
            )
            if not preview_tracks_df.empty
            else TargetAnchorGallery()
        )
        chunk_events_list: list[RawMatchEvents] = []
        all_windows: list[BallProximityWindow] = []
        chunks_summary: list[dict[str, Any]] = []
        total_sampled_frames = 0
        total_usable_frames = 0
        total_cal_valid_frames = 0
        total_dist_m = 0.0
        max_speed_mps = 0.0
        total_sprints = 0
        total_speed_samples = 0
        all_heatmap_pts: list[list[float]] = []
        all_pitch_dfs: list[pd.DataFrame] = []
        all_tracks_dfs: list[pd.DataFrame] = []
        jersey_reader = JerseyNumberReader(max_tracks=20, tile_size=96)
        all_ball_pitch: dict[int, tuple[float, float]] = {}
        all_ball_px_global: dict[int, tuple[float, float]] = {}
        all_ball_state_global: dict[int, str] = {}
        all_track_boxes_slim: dict[int, dict[int, tuple[float, float, float, float]]] = {}
        work_frame_wh: list[int] = [scale_w, scale_h]
        all_team_map: dict[int, str] = {}
        all_broadcast_frames: list[int] = []
        all_frame_homographies: dict[int, np.ndarray] = {}

        try:
            with _GPU_LOCK:
                det = create_detector(det_kind, resolution=det_res, batch=plan.batch_size, rfdetr_cls=_resolve_rfdetr_cls())
                try:
                    for chunk_idx in range(n_chunks):
                        if cancel_event is not None and cancel_event.is_set():
                            raise JobCancelledError(f"Cancelled before chunk {chunk_idx + 1}/{n_chunks}.")
                        c_start = chunk_idx * chunk_sec
                        c_end = min(duration_sec, (chunk_idx + 1) * chunk_sec)
                        if (c_end - c_start) <= 0.15:
                            continue

                        start_pct = 18.0 + (60.0 * chunk_idx / max(1, n_chunks))
                        if progress_cb:
                            progress_cb(
                                "player_detection",
                                4,
                                round(start_pct, 1),
                                f"Chunk {chunk_idx + 1}/{n_chunks} ({c_start:.0f}s–{c_end:.0f}s): GPU detection, ByteTrack & 5s SigLIP Re-ID...",
                            )

                        sampled = _read_sampled_frames(video_path, c_start, c_end, stride, max_width=plan.work_max_width)
                        if not sampled:
                            continue
                        frame_offset = max(0, int(round(c_start * fps)))
                        total_sampled_frames += len(sampled)

                        segments, usable_frames = _detect_sampled_wide_segments(sampled, eff_fps)
                        if not usable_frames and chunk_idx == 0:
                            usable_frames = sampled
                            segments = [Segment(sampled[0][0], sampled[-1][0], True)]

                        if not usable_frames:
                            tracker_state["prev_chunk_usable"] = False
                            for lf_u, im in sampled:
                                all_broadcast_frames.append(frame_offset + lf_u)
                                writer.write(cv2.resize(im, (scale_w, scale_h)) if im.shape[1] != scale_w else im)
                            chunks_summary.append({
                                "chunk_index": chunk_idx + 1,
                                "start_sec": round(c_start, 2),
                                "end_sec": round(c_end, 2),
                                "usable": False,
                                "active_minutes": 0.0,
                                "reacquired": False,
                                "events": None,
                            })
                            del sampled, usable_frames
                            gc.collect()
                            continue

                        total_usable_frames += len(usable_frames)
                        use_split_ball = hasattr(det, "detect_players") and hasattr(det, "detect_ball")
                        dets_local = det.detect_players(usable_frames) if use_split_ball else det.detect(usable_frames)
                        tracks_chunk, lab_samples = _track_sampled_chunk(
                            sampled_wide=usable_frames,
                            segments=segments,
                            dets_local=dets_local,
                            eff_fps=eff_fps,
                            frame_offset=frame_offset,
                            tracker_state=tracker_state,
                        )

                        if chunk_idx == 0 and not preview_tracks_df.empty and not tracks_chunk.empty:
                            matched_tid = _match_preview_track_id(preview_tracks_df, tracks_chunk, target_track_id)
                            if matched_tid != target_track_id and (tracks_chunk.track_id == target_track_id).sum() == 0:
                                tracks_chunk.loc[tracks_chunk["track_id"] == matched_tid, "track_id"] = target_track_id
                                if matched_tid in lab_samples and target_track_id not in lab_samples:
                                    lab_samples[target_track_id] = lab_samples.pop(matched_tid)
                                effective_tid = target_track_id
                            else:
                                effective_tid = matched_tid

                        # Calibrate chunk homographies BEFORE ReID stitching AND Native 1:1 ROI ball tracking so
                        # BOTH metric ReID gating and the ball tracker receive exact UEFA 52.5x34.2m pitch boundaries!
                        frame_homographies, cal_diag = pitch_calibrator.calibrate_chunk(
                            usable_frames=usable_frames,
                            segments=segments,
                            tracks_chunk=tracks_chunk,
                            eff_fps=eff_fps,
                            frame_offset=frame_offset,
                        )
                        all_frame_homographies.update(frame_homographies)

                        if use_split_ball:
                            ball_local = det.detect_ball(
                                usable_frames,
                                frame_homographies=frame_homographies,
                                frame_offset=frame_offset,
                            )
                            if not ball_local.empty:
                                dets_local = pd.concat([dets_local, ball_local], ignore_index=True)

                        dets_global = dets_local.copy()
                        if not dets_global.empty:
                            dets_global["frame"] = dets_global["frame"] + frame_offset

                        # 3-Layer Target Persistence + 5-second SigLIP Audit + Metric-Gated Intra-Chunk Stitching
                        frame_img_map = {lf: im for lf, im in usable_frames}
                        if plan.use_reid_bridge and not tracks_chunk.empty:
                            tracks_chunk, effective_tid, reid_diag = stitch_and_verify_chunk_tracks(
                                tracks_chunk=tracks_chunk,
                                frame_img_map=frame_img_map,
                                frame_offset=frame_offset,
                                target_tid=effective_tid,
                                gallery=anchor_gallery,
                                fps=fps,
                                eff_fps=eff_fps,
                                embedder=siglip_embedder,
                                frame_homographies=all_frame_homographies,
                            )
                            reacquired = bool(reid_diag["reacquired"])
                            reid_method = str(reid_diag["reid_method"])
                            reid_conf = float(reid_diag["reid_confidence"])
                            if reacquired or reid_diag["siglip_switches_caught"] > 0:
                                logger.info(
                                    "Chunk %d/%d target lock (#%d): method=%s conf=%.3f stitches=%d siglip_checks=%d switches=%d",
                                    chunk_idx + 1,
                                    n_chunks,
                                    effective_tid,
                                    reid_method,
                                    reid_conf,
                                    reid_diag["intra_chunk_stitches"],
                                    reid_diag["siglip_checks"],
                                    reid_diag["siglip_switches_caught"],
                                )
                        else:
                            reacquired = False
                            reid_method = "bytetrack_continuous"
                            reid_conf = 1.0
                            reid_diag = {"siglip_checks": 0, "siglip_switches_caught": 0, "intra_chunk_stitches": 0, "siglip_status": "disabled"}

                        # Bridge brief player occlusion/blur drops (<= 0.65s) when ByteTrack retains the same track_id
                        if not tracks_chunk.empty:
                            tracks_chunk = _bridge_short_track_occlusions(
                                tracks_chunk,
                                fps=fps,
                                eff_fps=eff_fps,
                                frame_homographies=frame_homographies,
                                max_gap_s=0.65,
                            )
                            jersey_reader.update_from_chunk(tracks_chunk, frame_img_map, frame_offset)
                            all_tracks_dfs.append(
                                tracks_chunk[["frame", "x1", "y1", "x2", "y2", "confidence", "cls", "track_id"]].copy()
                            )

                        kin_summary, pitch_df = compute_chunk_metric_kinematics(
                            frame_homographies=frame_homographies,
                            tracks_chunk=tracks_chunk,
                            target_tid=effective_tid,
                            fps=fps,
                            eff_fps=eff_fps,
                        )
                        total_cal_valid_frames += int(cal_diag["valid_frames"])
                        total_dist_m += float(kin_summary["distance_m"])
                        max_speed_mps = max(max_speed_mps, float(kin_summary["top_speed_mps"]))
                        total_sprints += int(kin_summary["sprint_count"])
                        total_speed_samples += int(kin_summary["valid_speed_samples"])
                        all_heatmap_pts.extend(kin_summary["heatmap_points_m"])
                        # Seed fallback_lab from anchor_gallery primary torso_lab so target_team stays 100% locked across chunks
                        anchor_lab_seed = (
                            anchor_gallery.primary_desc.get("torso_lab")
                            if (anchor_gallery is not None and anchor_gallery.primary_desc)
                            else None
                        )
                        eff_fallback_lab = fallback_lab if fallback_lab is not None else anchor_lab_seed

                        # Assign consistent Home/Away team colours from outfield torso CIELAB KMeans
                        chunk_roles, _, _ = _assign_chunk_teams_from_lab(
                            lab_samples,
                            tracks_chunk,
                            target_track_id=effective_tid,
                            fallback_target_lab=eff_fallback_lab,
                        )
                        all_team_map.update(chunk_roles)

                        # Run occlusion-aware Kalman ball tracker once for BOTH Broadcast overlay & 2D Pitch!
                        b_df_c = dets_global[dets_global.cls == "ball"] if not dets_global.empty else dets_global
                        med_h_c = float((tracks_chunk["y2"] - tracks_chunk["y1"]).median()) if not tracks_chunk.empty else 60.0
                        chunk_global_timeline = [frame_offset + lf for lf, _ in sampled]
                        clean_ball_px_c, clean_ball_m_c, clean_ball_state_c = _track_and_bridge_ball_chunk(
                            b_df_c,
                            tracks_chunk,
                            fps=fps,
                            eff_fps=eff_fps,
                            med_h_px=med_h_c,
                            frame_homographies=frame_homographies,
                            all_frames=chunk_global_timeline,
                        )
                        all_ball_pitch.update(clean_ball_m_c)
                        all_ball_px_global.update(clean_ball_px_c)
                        all_ball_state_global.update(clean_ball_state_c)
                        if not tracks_chunk.empty:
                            for gf_k, grp_k in tracks_chunk.groupby("frame"):
                                all_track_boxes_slim[int(gf_k)] = {
                                    int(r.track_id): (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
                                    for r in grp_k.itertuples(index=False)
                                }

                        if not pitch_df.empty:
                            p_copy = pitch_df.copy()
                            p_copy["team"] = p_copy["track_id"].map(lambda t: all_team_map.get(int(t), "other"))
                            all_pitch_dfs.append(p_copy)

                        chunk_raw, chunk_windows, used_tid, chunk_lab, obs_cnt = _extract_uncalibrated_chunk_events(
                            tracks_chunk=tracks_chunk,
                            dets_chunk=dets_global,
                            lab_samples=lab_samples,
                            fps=fps,
                            eff_fps=eff_fps,
                            chunk_start_s=c_start,
                            chunk_duration_s=(c_end - c_start),
                            target_track_id=effective_tid,
                            fallback_target_lab=eff_fallback_lab,
                            frame_homographies=frame_homographies,
                            pitch_df=pitch_df,
                            kin_summary=kin_summary,
                        )
                        if chunk_lab is not None:
                            fallback_lab = chunk_lab

                        if chunk_raw is not None:
                            chunk_events_list.append(chunk_raw)
                            all_windows.extend(chunk_windows)
                            chunks_summary.append({
                                "chunk_index": chunk_idx + 1,
                                "start_sec": round(c_start, 2),
                                "end_sec": round(c_end, 2),
                                "usable": True,
                                "track_id_used": used_tid,
                                "observed_frames": obs_cnt,
                                "active_minutes": chunk_raw.minutes_played,
                                "reacquired": reacquired,
                                "reid_method": reid_method,
                                "reid_confidence": reid_conf,
                                "siglip_checks": reid_diag["siglip_checks"],
                                "siglip_switches_caught": reid_diag["siglip_switches_caught"],
                                "intra_chunk_stitches": reid_diag["intra_chunk_stitches"],
                                "siglip_status": reid_diag["siglip_status"],
                                "calibration_coverage_pct": cal_diag["coverage_pct"],
                                "calibration_loocv_m": cal_diag["median_loocv_m"],
                                "ball_tracker_stats": dict(getattr(det, "last_ball_stats", {}) or {}),
                                "events": chunk_raw.model_dump(),
                            })
                        else:
                            chunks_summary.append({
                                "chunk_index": chunk_idx + 1,
                                "start_sec": round(c_start, 2),
                                "end_sec": round(c_end, 2),
                                "usable": True,
                                "track_id_used": used_tid,
                                "observed_frames": 0,
                                "active_minutes": 0.0,
                                "reacquired": False,
                                "reid_method": reid_method,
                                "reid_confidence": reid_conf,
                                "siglip_checks": reid_diag["siglip_checks"],
                                "siglip_switches_caught": reid_diag["siglip_switches_caught"],
                                "intra_chunk_stitches": reid_diag["intra_chunk_stitches"],
                                "siglip_status": reid_diag["siglip_status"],
                                "events": None,
                            })

                        ball_dets = dets_global[dets_global.cls == "ball"] if not dets_global.empty else dets_global
                        t_by_f = {int(f): g for f, g in tracks_chunk.groupby("frame")} if not tracks_chunk.empty else {}
                        b_by_f = {int(f): g for f, g in ball_dets.groupby("frame")} if not ball_dets.empty else {}
                        if sampled:
                            work_frame_wh[0], work_frame_wh[1] = int(sampled[0][1].shape[1]), int(sampled[0][1].shape[0])
                        for lf, im in sampled:
                            gf = frame_offset + lf
                            all_broadcast_frames.append(gf)
                            # Draw player box during chunk pass; global spline ball trail + OWN ring + pass arrows
                            # are applied in a fast unified post-pass across chunk boundaries!
                            vis = _draw_track_overlay(
                                im,
                                t_by_f.get(gf, tracks_chunk.iloc[0:0]),
                                b_by_f.get(gf, ball_dets.iloc[0:0]),
                                highlight_track_id=used_tid,
                                target_only=True,
                                clean_ball_xy=None,
                                use_clean_ball=True,
                            )
                            writer.write(cv2.resize(vis, (scale_w, scale_h)) if vis.shape[1] != scale_w else vis)

                        done_pct = 18.0 + (60.0 * (chunk_idx + 1) / max(1, n_chunks))
                        if progress_cb:
                            progress_cb(
                                "multi_object_tracking",
                                6,
                                round(done_pct, 1),
                                f"Completed chunk {chunk_idx + 1}/{n_chunks} ({len(chunk_events_list)} active · {reid_method}).",
                            )

                        del sampled, usable_frames, frame_img_map, dets_local, dets_global, tracks_chunk, ball_dets, t_by_f, b_by_f
                        gc.collect()
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                finally:
                    det.release()
                    siglip_embedder.release()
                    pitch_calibrator.release()
        finally:
            writer.release()

        if not chunk_events_list:
            raise ValueError(f"Selected Track #{target_track_id} had zero visible observations across the video chunks.")

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Cancelled before global event aggregation.")

        if progress_cb:
            progress_cb("event_extraction", 9, 80.0, f"Aggregating {len(chunk_events_list)} chunks & extracting global events...")

        raw_aggregated = aggregate_chunk_events(chunk_events_list)
        combined_pitch = pd.concat(all_pitch_dfs, ignore_index=True) if all_pitch_dfs else pd.DataFrame()
        combined_tracks = pd.concat(all_tracks_dfs, ignore_index=True) if all_tracks_dfs else pd.DataFrame()
        # Single-source-of-truth post-chunk spline (<= 0.50s, strict 52.8x34.2m bounds) + Pass-Chain Extraction
        global_ball_m = interpolate_global_ball_spline(all_ball_pitch, all_broadcast_frames, fps=out_fps, max_gap_s=0.50)

        # Global event extraction across stitched timeline (eliminates chunk-boundary event drops!)
        if not combined_tracks.empty:
            try:
                glob_raw, glob_windows = extract_global_player_events(
                    combined_tracks=combined_tracks,
                    combined_pitch=combined_pitch,
                    ball_px=all_ball_px_global,
                    ball_m=global_ball_m,
                    ball_state=all_ball_state_global,
                    team_map=all_team_map,
                    target_track_id=effective_tid,
                    fps=out_fps,
                    eff_fps=eff_fps,
                    duration_sec=duration_sec,
                )
                if glob_raw is not None:
                    raw_aggregated = raw_aggregated.model_copy(
                        update={
                            "passes_total": max(raw_aggregated.passes_total, glob_raw.passes_total),
                            "passes_key": max(raw_aggregated.passes_key, glob_raw.passes_key),
                            "shots_total": max(raw_aggregated.shots_total, glob_raw.shots_total),
                            "shots_on": max(raw_aggregated.shots_on, glob_raw.shots_on),
                            "team_shots": max(raw_aggregated.team_shots, glob_raw.team_shots),
                            "team_passes": max(raw_aggregated.team_passes, glob_raw.team_passes),
                            "dribbles_attempts": max(raw_aggregated.dribbles_attempts, glob_raw.dribbles_attempts),
                            "dribbles_success": max(raw_aggregated.dribbles_success, glob_raw.dribbles_success),
                            "tackles_total": max(raw_aggregated.tackles_total, glob_raw.tackles_total),
                            "tackles_interceptions": max(raw_aggregated.tackles_interceptions, glob_raw.tackles_interceptions),
                            "duels_total": max(raw_aggregated.duels_total, glob_raw.duels_total),
                            "duels_won": max(raw_aggregated.duels_won, glob_raw.duels_won),
                        }
                    )
                    if glob_windows:
                        all_windows = glob_windows
            except Exception as exc:
                logger.warning("Global event extraction skipped (%s); using chunk aggregate.", exc)

        ai_rt = settings.get_ai_runtime()
        vlm_provider = str(ai_rt.get("provider") or "none")
        vlm_key = ai_rt.get("api_key") or settings.get_gemini_api_key()
        vlm_base = ai_rt.get("base_url")
        vlm_model = str(ai_rt.get("model") or settings.gemini_model_vlm)
        vlm_ready = bool(use_vlm and vlm_provider != "none" and (vlm_key or (vlm_base and "11434" in vlm_base)))
        vlm_overlay_src = overlay_out if (overlay_out.is_file() and overlay_out.stat().st_size > 1000) else raw_overlay
        vlm_diag: dict[str, Any] = {}
        raw_events = enrich_events_with_vlm(
            raw_aggregated,
            all_windows[:12],
            meta_in,
            video_path=video_path,
            use_vlm=vlm_ready,
            api_key=vlm_key,
            model_name=vlm_model,
            provider=("gemini" if vlm_provider == "none" else vlm_provider),
            base_url=vlm_base,
            overlay_video_path=vlm_overlay_src,
            diagnostics_out=vlm_diag,
        )

        # Single batched Jersey Number OCR contact-sheet pass (safe no-op if VLM unavailable)
        jersey_res_numbers: dict[int, int] = {}
        jersey_ocr_diag: dict[str, Any] = {"status": "skipped"}
        try:
            j_res = jersey_reader.read_numbers(
                target_tid=effective_tid,
                team_map=all_team_map,
                out_sheet_path=job_dir / "jersey_sheet.jpg",
                use_vlm=vlm_ready,
                provider=("gemini" if vlm_provider == "none" else vlm_provider),
                api_key=vlm_key,
                base_url=vlm_base,
                model_name=vlm_model,
            )
            jersey_res_numbers = j_res.numbers
            jersey_ocr_diag = j_res.diagnostics
        except Exception as exc:
            jersey_ocr_diag = {"status": "error", "error": str(exc)[:140]}

        (job_dir / "chunks_summary.json").write_text(
            json.dumps(
                {
                    "chunk_duration_sec": plan.chunk_duration_sec,
                    "n_chunks_total": n_chunks,
                    "n_chunks_active": len(chunk_events_list),
                    "stride": stride,
                    "effective_fps": round(eff_fps, 2),
                    "detection_resolution": det_res,
                    "work_resolution": work_w,
                    "chunks": chunks_summary,
                    "aggregated_raw_events": raw_aggregated.model_dump(),
                    "vlm_diagnostics": vlm_diag,
                    "jersey_ocr_diagnostics": jersey_ocr_diag,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        if not (writer.direct_h264 and overlay_out.is_file() and overlay_out.stat().st_size > 1000):
            _transcode_h264(raw_overlay, overlay_out, crf=plan.overlay_crf)

        # Back-project any spline-filled global pitch positions into broadcast pixel coords
        for gf_i, (xm_b, ym_b) in global_ball_m.items():
            if gf_i in all_ball_px_global:
                continue
            Hg = all_frame_homographies.get(gf_i)
            if Hg is None:
                continue
            try:
                q_px = np.linalg.inv(Hg) @ np.array([xm_b, ym_b, 1.0], dtype=np.float64)
                if np.isfinite(q_px).all() and abs(q_px[2]) > 1e-8:
                    bx_p, by_p = float(q_px[0] / q_px[2]), float(q_px[1] / q_px[2])
                    if -20.0 <= bx_p <= work_frame_wh[0] + 20.0 and -20.0 <= by_p <= work_frame_wh[1] + 20.0:
                        all_ball_px_global[gf_i] = (bx_p, by_p)
                        all_ball_state_global[gf_i] = "interpolated"
            except np.linalg.LinAlgError:
                pass

        pass_chains: list[dict[str, Any]] = []
        owner_by_f: dict[int, tuple[int, str]] = {}
        if not combined_pitch.empty and global_ball_m:
            pass_chains, owner_by_f = extract_pass_chains(
                combined_pitch,
                global_ball_m,
                all_team_map,
                fps=out_fps,
                eff_fps=eff_fps,
            )
            # Single Source of Truth: align raw_events.team_passes with global pass chains so reports never contradict!
            target_team_global = all_team_map.get(effective_tid, "home")
            if pass_chains:
                global_team_passes = sum(int(c.get("passes_count", 0)) for c in pass_chains if c.get("team") == target_team_global)
                if global_team_passes > 0:
                    raw_events.team_passes = max(raw_events.passes_total, global_team_passes)

        # Fast global broadcast polish pass: smooth red ball ribbon trail + white/gold ring + OWN ring + pass arrows + live sequence badge
        if overlay_out.is_file() and (all_ball_px_global or owner_by_f):
            tmp_polished = job_dir / "overlay_polished.mp4"
            tmp_raw_pol = job_dir / "overlay_polished_raw.mp4"
            cap_ov = cv2.VideoCapture(str(overlay_out))
            if cap_ov.isOpened():
                ov_w = int(cap_ov.get(cv2.CAP_PROP_FRAME_WIDTH) or scale_w)
                ov_h = int(cap_ov.get(cv2.CAP_PROP_FRAME_HEIGHT) or scale_h)
                sx = ov_w / float(max(1, work_frame_wh[0]))
                sy = ov_h / float(max(1, work_frame_wh[1]))
                w_pol = _FastH264Writer(tmp_polished, tmp_raw_pol, out_fps, ov_w, ov_h, crf=plan.overlay_crf)
                trail_hist: list[tuple[int, float, float]] = []
                max_tr_f = max(10, int(round(out_fps * 0.70)))
                gap_tr_f = max(4, int(round(out_fps * 0.55)))
                try:
                    for idx_ov, gf_ov in enumerate(all_broadcast_frames):
                        ok_ov, im_ov = cap_ov.read()
                        if not ok_ov or im_ov is None:
                            break
                        # Active ball owner ring on broadcast frame
                        own_entry = owner_by_f.get(gf_ov)
                        if own_entry is not None:
                            own_tid_ov = own_entry[0]
                            obox = all_track_boxes_slim.get(gf_ov, {}).get(own_tid_ov)
                            if obox is not None:
                                ox1, oy1, ox2, oy2 = obox[0] * sx, obox[1] * sy, obox[2] * sx, obox[3] * sy
                                cx_f, cy_f = int(round((ox1 + ox2) * 0.5)), int(round(oy2))
                                rx = max(10, int(round((ox2 - ox1) * 0.55)))
                                ry = max(5, int(round(rx * 0.42)))
                                cv2.ellipse(im_ov, (cx_f, cy_f), (rx, ry), 0, 0, 360, (255, 255, 255), 2, cv2.LINE_AA)
                                if own_tid_ov != effective_tid:
                                    cv2.putText(im_ov, "OWN", (cx_f - 16, max(16, int(round(oy1)) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)

                        # Active pass arrow & live pass sequence counter on broadcast frame
                        seq_bc = 0
                        active_ch_bc = next(
                            (ch for ch in pass_chains if int(ch["start_frame"]) <= gf_ov <= int(ch["end_frame"]) + max(6, int(round(out_fps * 0.6)))),
                            None,
                        )
                        if active_ch_bc is not None:
                            for seg_bc in active_ch_bc.get("segments", []):
                                if seg_bc["type"] == "pass" and int(seg_bc["frame_start"]) <= gf_ov:
                                    seq_bc += 1
                                if seg_bc["type"] == "pass" and int(seg_bc["frame_start"]) <= gf_ov <= int(seg_bc["frame_end"]) + 3:
                                    Hg_ov = all_frame_homographies.get(gf_ov)
                                    if Hg_ov is not None:
                                        try:
                                            Hi = np.linalg.inv(Hg_ov)
                                            pa_h = Hi @ np.array([seg_bc["from_xy_m"][0], seg_bc["from_xy_m"][1], 1.0], dtype=np.float64)
                                            pb_h = Hi @ np.array([seg_bc["to_xy_m"][0], seg_bc["to_xy_m"][1], 1.0], dtype=np.float64)
                                            if abs(pa_h[2]) > 1e-8 and abs(pb_h[2]) > 1e-8:
                                                pt0 = (int(round((pa_h[0] / pa_h[2]) * sx)), int(round((pa_h[1] / pa_h[2]) * sy)))
                                                pt1 = (int(round((pb_h[0] / pb_h[2]) * sx)), int(round((pb_h[1] / pb_h[2]) * sy)))
                                                ok_clip, c0, c1 = cv2.clipLine((0, 0, ov_w, ov_h), pt0, pt1)
                                                if ok_clip:
                                                    d_c = max(1.0, math.hypot(c1[0] - c0[0], c1[1] - c0[1]))
                                                    if d_c >= 18.0:
                                                        tip_f = min(0.28, 15.0 / d_c)
                                                        cv2.arrowedLine(im_ov, c0, c1, (20, 24, 32), 5, cv2.LINE_AA, tipLength=tip_f)
                                                        cv2.arrowedLine(im_ov, c0, c1, (255, 255, 255), 2, cv2.LINE_AA, tipLength=tip_f)
                                        except np.linalg.LinAlgError:
                                            pass

                        # Smooth red ball ribbon trail + high-contrast white/cyan ball marker
                        bxy_g = all_ball_px_global.get(gf_ov)
                        if bxy_g is not None:
                            bx_s, by_s = bxy_g[0] * sx, bxy_g[1] * sy
                            if trail_hist and ((gf_ov - trail_hist[-1][0]) > gap_tr_f or math.hypot(bx_s - trail_hist[-1][1], by_s - trail_hist[-1][2]) > 130.0):
                                trail_hist.clear()
                            trail_hist.append((gf_ov, bx_s, by_s))
                            if len(trail_hist) > max_tr_f:
                                trail_hist = trail_hist[-max_tr_f:]
                        elif trail_hist and (gf_ov - trail_hist[-1][0]) > gap_tr_f:
                            trail_hist.clear()

                        if len(trail_hist) >= 2:
                            for kt in range(1, len(trail_hist)):
                                at = kt / float(len(trail_hist))
                                pa_t = (int(round(trail_hist[kt - 1][1])), int(round(trail_hist[kt - 1][2])))
                                pb_t = (int(round(trail_hist[kt][1])), int(round(trail_hist[kt][2])))
                                col_t = (int(25 * (1 - at)), int(45 * at), int(145 + 110 * at))
                                cv2.line(im_ov, pa_t, pb_t, col_t, max(1, int(round(1.5 + 3.0 * at))), cv2.LINE_AA)
                        if bxy_g is not None:
                            bx_i, by_i = int(round(bxy_g[0] * sx)), int(round(bxy_g[1] * sy))
                            bst = all_ball_state_global.get(gf_ov, "observed")
                            cv2.circle(im_ov, (bx_i, by_i), 11, (255, 255, 255), 2, cv2.LINE_AA)
                            if bst == "occluded_carrier":
                                cv2.circle(im_ov, (bx_i, by_i), 7, (0, 175, 255), 2, cv2.LINE_AA)
                            elif bst == "interpolated":
                                cv2.circle(im_ov, (bx_i, by_i), 7, (50, 75, 245), 2, cv2.LINE_AA)
                            else:
                                cv2.circle(im_ov, (bx_i, by_i), 7, (0, 235, 255), 2, cv2.LINE_AA)
                            cv2.circle(im_ov, (bx_i, by_i), 3, (255, 255, 255), -1, cv2.LINE_AA)

                        if seq_bc >= 1:
                            b_lbl = f"{seq_bc} {'pass' if seq_bc == 1 else 'passes'} in a row"
                            (blw, blh), _ = cv2.getTextSize(b_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
                            cv2.rectangle(im_ov, (14, ov_h - blh - 26), (14 + blw + 20, ov_h - 10), (16, 22, 30), -1)
                            cv2.rectangle(im_ov, (14, ov_h - blh - 26), (14 + blw + 20, ov_h - 10), (255, 255, 255), 1)
                            cv2.putText(im_ov, b_lbl, (24, ov_h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

                        w_pol.write(im_ov)
                finally:
                    cap_ov.release()
                    w_pol.release()
                if not (w_pol.direct_h264 and tmp_polished.is_file() and tmp_polished.stat().st_size > 1000):
                    if tmp_raw_pol.is_file():
                        _transcode_h264(tmp_raw_pol, tmp_polished, crf=plan.overlay_crf)
                if tmp_polished.is_file() and tmp_polished.stat().st_size > 1000:
                    tmp_polished.replace(overlay_out)

        cov_pct = round((total_usable_frames / max(1, total_sampled_frames)) * 100.0, 1)
        total_target_obs = sum(int(c.get("observed_frames", 0) or 0) for c in chunks_summary)
        target_vis_pct = round((total_target_obs / max(1, total_usable_frames)) * 100.0, 1)
        cal_valid_pct = round((total_cal_valid_frames / max(1, total_usable_frames)) * 100.0, 1)
        is_auto_calibrated = bool(cal_valid_pct >= 40.0 and total_speed_samples >= 10)
        if is_auto_calibrated:
            hm_step = max(1, len(all_heatmap_pts) // 180) if all_heatmap_pts else 1
            hm_out = all_heatmap_pts[::hm_step][:180]
            top_spd_out = round(min(37.8, max_speed_mps * 3.6), 2)
            dist_km_out = round(total_dist_m / 1000.0, 3)
            raw_d90 = (total_dist_m / 1000.0) * (90.0 / max(1e-3, raw_events.minutes_played))
            raw_s90 = float(total_sprints) * (90.0 / max(1e-3, raw_events.minutes_played))
            # Avoid presenting noisy 30s-burst extrapolations (e.g. 180 sprints/90, 17 km/90) as reliable telemetry.
            is_short_extrap = raw_events.minutes_played < 3.0
            dist90_out = None if is_short_extrap else round(min(15.0, raw_d90), 2)
            sprint90_out = None if is_short_extrap else round(min(60.0, raw_s90), 2)
            raw_events.top_speed_kmh = top_spd_out
            raw_events.distance_per90_km = round(min(14.5, raw_d90), 2)
            raw_events.sprint_count_per90 = round(min(45.0, raw_s90), 2)
            cal_note = (
                f"Auto 32-keypoint homography + optical flow ({cal_valid_pct:.1f}% calibrated frames across {len(chunk_events_list)}/{n_chunks} chunks; "
                f"target visible {target_vis_pct:.1f}%)."
                + (" Short clip (<3 min): per-90 distance/sprint telemetry omitted to avoid extrapolation distortion." if is_short_extrap else "")
            )
        else:
            hm_out = []
            top_spd_out = None
            dist_km_out = None
            dist90_out = None
            sprint90_out = None
            raw_events.top_speed_kmh = 0.0
            raw_events.distance_per90_km = 0.0
            raw_events.sprint_count_per90 = 0.0
            cal_note = (
                f"Chunked broadcast tracking ({len(chunk_events_list)}/{n_chunks} active chunks, "
                f"{stride}x stride @ {eff_fps:.1f} eff-fps). Target visible {target_vis_pct:.1f}% of usable frames; "
                f"auto-calibration coverage {cal_valid_pct:.1f}% below gate — metric speed/distance omitted (`N/A`)."
            )
        attack_map_out = job_dir / "attack_map.png"
        pass_network_out = job_dir / "pass_network.png"
        if is_auto_calibrated and not combined_pitch.empty:
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("Cancelled before 2D tactical replay rendering.")
                if progress_cb:
                    progress_cb("tactical_2d_replay", 11, 88.0, "Rendering 2D Tactical Pitch Replay, Attack Map, Pass Network & xT...")
                tact_analytics = compute_tactical_analytics(
                    pitch_df=combined_pitch,
                    pass_chains=pass_chains,
                    owner_by_f=owner_by_f,
                    team_map=all_team_map,
                    target_tid=effective_tid,
                    fps=out_fps,
                    eff_fps=eff_fps,
                    jersey_map=jersey_res_numbers,
                )
                pass_net_ok = render_pass_network_png(
                    analytics=tact_analytics,
                    out_png=pass_network_out,
                    player_name=player_name,
                )
                tact_dict = render_tactical_replay(
                    pitch_df=combined_pitch,
                    ball_pitch=global_ball_m,
                    team_map=all_team_map,
                    target_tid=effective_tid,
                    fps=out_fps,
                    out_2d_mp4=tactical_2d_out,
                    fallback_raw_2d=raw_tactical_2d,
                    broadcast_mp4=overlay_out if overlay_out.is_file() else None,
                    out_sbs_mp4=side_by_side_out,
                    fallback_raw_sbs=raw_side_by_side,
                    player_name=player_name,
                    crf=plan.overlay_crf,
                    broadcast_frame_ids=all_broadcast_frames,
                    max_speed_cap_kmh=top_spd_out,
                    pass_chains=pass_chains,
                    owner_by_f=owner_by_f,
                    out_attack_map_png=attack_map_out,
                )
                if tact_dict.get("attack_map_generated") and attack_map_out.is_file():
                    tact_dict["attack_map_url"] = f"/api/jobs/{job_id}/assets/attack_map.png"
                tact_dict["pass_network_generated"] = bool(pass_net_ok)
                if pass_net_ok and pass_network_out.is_file():
                    tact_dict["pass_network_url"] = f"/api/jobs/{job_id}/assets/pass_network.png"
                tact_dict["home_xt"] = tact_analytics["home_xt"]
                tact_dict["away_xt"] = tact_analytics["away_xt"]
                tact_dict["progressive_passes_total"] = tact_analytics["progressive_passes_total"]
                tact_dict["progressive_carries_total"] = tact_analytics["progressive_carries_total"]
                tact_dict["all_players_stats"] = tact_analytics["all_players_stats"]
                tact_dict["pass_network_edges"] = tact_analytics["pass_network_edges"]
                tact_dict["pass_chains"] = pass_chains[:10]
                tactical_summary_obj = TacticalReplaySummary(**tact_dict)
            except JobCancelledError:
                raise
            except Exception as exc:
                logger.warning("2D tactical replay rendering skipped (%s)", exc)
        telemetry = PhysicalTelemetrySummary(
            calibrated_pitch_metres=is_auto_calibrated,
            calibration_note=cal_note,
            observed_duration_sec=round(raw_events.minutes_played * 60.0, 2),
            active_minutes=round(raw_events.minutes_played, 4),
            usable_frame_coverage_pct=cov_pct,
            target_visibility_pct=target_vis_pct,
            calibration_valid_pct=cal_valid_pct,
            top_speed_kmh=top_spd_out,
            distance_km=dist_km_out,
            distance_per90_km=dist90_out,
            sprint_count_per90=sprint90_out,
            heatmap_points_m=hm_out,
        )

        vlm_applied = bool(vlm_ready and all_windows and (raw_events is not raw_aggregated))
        vlm_src_label = "gemini_vlm" if vlm_provider == "gemini" else "vlm_enriched"
        src_kind = vlm_src_label if vlm_applied else ("heuristic_calibrated" if is_auto_calibrated else "heuristic_uncalibrated")
        ev_list = [
            VideoEventEvidence(
                event_id=f"win_{idx+1:02d}",
                event_type="ball_proximity_interaction",
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                trigger_frame=w.trigger_frame,
                min_distance_m=w.min_distance_m,
                source=src_kind,  # type: ignore[arg-type]
                note=f"Track #{effective_tid} close to ball ({w.start_sec:.1f}s–{w.end_sec:.1f}s across chunked timeline).",
            )
            for idx, w in enumerate(all_windows[:12])
        ]

    # Feature Bridge -> Exact 41 Columns -> 3 ML Models
    if progress_cb:
        progress_cb("model_inference", 12, 92.0, "Running 41-feature bridge & all 3 scouting ML models...")

    feat_vec = build_player_feature_vector(raw_events, meta_in)
    ml_dict = feat_vec.to_ml_dict()

    # Short-clip realism guard:
    # 1. Physiologically cap extreme per-90 rates when minutes < 10.
    # 2. Apply gentle Empirical-Bayes shrinkage toward a neutral positional prior when minutes < 3.0
    #    so a single tackle/pass in 20s cannot produce 100% single-stat share & 99.5% role overconfidence.
    short_clip_capped = False
    if raw_events.minutes_played < 10.0:
        if raw_events.shots_total == 0 and raw_events.passes_key == 0:
            ml_dict["playmaking_to_shooting_ratio"] = None
        short_caps: dict[str, float] = {
            "passes_total_per90": 115.0,
            "passes_key_per90": 8.0,
            "shots_total_per90": 10.0,
            "shots_on_per90": 6.0,
            "non_penalty_goals_per90": 3.0,
            "goals_assists_per90": 3.0,
            "dribbles_attempts_per90": 14.0,
            "dribbles_success_per90": 10.0,
            "tackles_total_per90": 12.0,
            "tackles_interceptions_per90": 10.0,
            "tackles_blocks_per90": 6.0,
            "duels_total_per90": 28.0,
            "duels_won_per90": 20.0,
            "on_ball_involvement_per90": 130.0,
            "defensive_duel_intensity_per90": 38.0,
        }
        for col_c, cap_v in short_caps.items():
            cur_v = ml_dict.get(col_c)
            if isinstance(cur_v, (int, float)) and cur_v > cap_v:
                ml_dict[col_c] = cap_v
                short_clip_capped = True

        if raw_events.minutes_played < 3.0:
            # Blend weight w grows smoothly with observed minutes (0.36m -> w=0.11, 1.5m -> w=0.33, 3.0m -> off)
            w_obs = float(raw_events.minutes_played) / (float(raw_events.minutes_played) + 3.0)
            priors_by_pos: dict[str, dict[str, float]] = {
                "DEF": {"passes_total_per90": 48.0, "tackles_total_per90": 2.1, "tackles_interceptions_per90": 1.4, "duels_total_per90": 9.5, "duels_won_per90": 5.4, "defensive_volume_share_pct": 14.0, "passing_volume_share_pct": 78.0, "defensive_duel_intensity_per90": 14.0, "on_ball_involvement_per90": 50.0, "duel_win_pct": 56.0},
                "MID": {"passes_total_per90": 46.0, "tackles_total_per90": 1.9, "tackles_interceptions_per90": 1.1, "duels_total_per90": 10.0, "duels_won_per90": 5.2, "defensive_volume_share_pct": 10.0, "passing_volume_share_pct": 78.0, "defensive_duel_intensity_per90": 13.5, "on_ball_involvement_per90": 52.0, "duel_win_pct": 52.0},
                "FWD": {"passes_total_per90": 26.0, "tackles_total_per90": 0.9, "tackles_interceptions_per90": 0.4, "duels_total_per90": 10.5, "duels_won_per90": 4.8, "defensive_volume_share_pct": 6.0, "passing_volume_share_pct": 62.0, "defensive_duel_intensity_per90": 12.0, "on_ball_involvement_per90": 34.0, "duel_win_pct": 46.0},
            }
            pos_priors = priors_by_pos.get(position_group, priors_by_pos["MID"])
            for col_p, prior_v in pos_priors.items():
                cur_v = ml_dict.get(col_p)
                if isinstance(cur_v, (int, float)):
                    ml_dict[col_p] = round(w_obs * float(cur_v) + (1.0 - w_obs) * prior_v, 4)
            short_clip_capped = True

    prov = [
        FeatureFieldProvenance(
            name=col,
            value=ml_dict[col],
            provenance=("observed" if col in ("position_group", "height_cm", "weight_kg") else ("derived" if ml_dict[col] is not None else "unavailable_imputed")),
            note=("Metadata biometric" if col in ("position_group", "height_cm", "weight_kg") else ("Derived from CV/VLM clip observations" if ml_dict[col] is not None else "Zero denominator / unattempted action in clip; MNAR imputed by model")),
        )
        for col in INPUT_COLS_41
    ]

    cal_telemetry = (
        {
            "top_speed_kmh": raw_events.top_speed_kmh,
            "distance_per90_km": raw_events.distance_per90_km,
            "sprint_count_per90": raw_events.sprint_count_per90,
        }
        if telemetry.calibrated_pitch_metres
        else None
    )

    models_out = ml_service.predict_all(
        ml_dict,
        player_name=player_name,
        age=player_age,
        league_power_rating=league_power_rating,
        sample_minutes=raw_events.minutes_played,
        is_video_sample=True,
        calibrated_cv_telemetry=cal_telemetry,
        uncalibrated_video=not telemetry.calibrated_pitch_metres,
    )

    csv_pg = {"DEF": "DF", "MID": "MF", "FWD": "FW"}.get(position_group, "MF")
    summary = PlayerSummary(
        player_id=-abs(hash(job_id) % 1_000_000_000),
        name=player_name,
        age=int(round(player_age)),
        team="Uploaded Footage",
        league="Video Analysis Clip",
        league_power_rating=league_power_rating,
        position=position_group,
        position_group=csv_pg,
        ml_position_group=position_group,
        ml_supported=True,
        height_cm=height_cm,
        minutes=None,
        appearances=1,
        rating=models_out.u23_breakout.x_rating,
        goals_p90=round(float(ml_dict["non_penalty_goals_per90"] or 0.0), 2),
        assists_p90=round(float(ml_dict["goals_assists_per90"] or 0.0), 2),
        shots_p90=round(float(ml_dict["shots_total_per90"] or 0.0), 2),
        passes_p90=round(float(ml_dict["passes_total_per90"] or 0.0), 1),
        chances_created_p90=round(float(ml_dict["passes_key_per90"] or 0.0), 2),
        tackles_p90=round(float(ml_dict["tackles_total_per90"] or 0.0), 2),
    )

    limitations = [
        f"Visual analysis of Target Track #{target_track_id} covers {raw_events.minutes_played:.2f} active minutes ({duration_sec:.1f}s video). Short clips amplify per-90 rates.",
        "Track IDs are temporary visual tracker labels, not biometric identity proof.",
    ]
    if short_clip_capped:
        limitations.append("Short-clip (<10 min) per-90 rates were physiologically capped before ML inference to prevent extreme extrapolation distortion.")
    if not telemetry.calibrated_pitch_metres:
        limitations.append("Uncalibrated broadcast camera: physical speed (km/h), distance (km), and 2D pitch coordinates in metres are omitted (`N/A`).")

    report = FullPlayerReport(
        report_id=f"rep_cv_{job_id[:8]}",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        data_source="cv_video_extraction",
        source_label=("CV Tracking + Calibrated Pitch Mapping" if telemetry.calibrated_pitch_metres else "CV Broadcast Tracking (Uncalibrated)"),
        player=summary,
        ml_supported=True,
        current_season_stats={
            "active_minutes": round(raw_events.minutes_played, 3),
            "passes_total": raw_events.passes_total,
            "passes_key": raw_events.passes_key,
            "shots_total": raw_events.shots_total,
            "dribbles_attempts": raw_events.dribbles_attempts,
            "tackles_total": raw_events.tackles_total,
            "interceptions": raw_events.tackles_interceptions,
            "duels_total": raw_events.duels_total,
            "duels_won": raw_events.duels_won,
            "top_speed_kmh": telemetry.top_speed_kmh,
            "distance_per90_km": telemetry.distance_per90_km,
            "goals_p90": round(float(ml_dict["non_penalty_goals_per90"] or 0.0), 2),
            "assists_p90": round(float(ml_dict["goals_assists_per90"] or 0.0), 2),
            "shots_p90": round(float(ml_dict["shots_total_per90"] or 0.0), 2),
            "chances_created_p90": round(float(ml_dict["passes_key_per90"] or 0.0), 2),
            "passes_p90": round(float(ml_dict["passes_total_per90"] or 0.0), 1),
            "dribbles_p90": round(float(ml_dict["dribbles_success_per90"] or 0.0), 2),
            "tackles_p90": round(float(ml_dict["tackles_total_per90"] or 0.0), 2),
            "interceptions_p90": round(float(ml_dict["tackles_interceptions_per90"] or 0.0), 2),
            "duels_won_p90": round(float(ml_dict["duels_won_per90"] or 0.0), 2),
        },
        ml_feature_vector_41=ml_dict,
        feature_provenance=prov,
        models=models_out,
        limitations=limitations,
    )

    job_status = VideoJobStatus(
        job_id=job_id,
        status="completed",
        current_stage="completed",
        stage_index=14,
        total_stages=14,
        progress_percent=100.0,
        message="Video analysis, 41-feature bridge, and all 3 ML models completed.",
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        updated_at_utc=datetime.now(timezone.utc).isoformat(),
        player_name=player_name,
        position_group=position_group,
        video_filename=video_path.name,
        duration_sec=round(duration_sec, 2),
        fps=round(fps, 2),
        n_frames=n_frames,
        calibrated=telemetry.calibrated_pitch_metres,
        selected_track_id=target_track_id,
    )

    resp = VideoReportResponse(
        job=job_status,
        telemetry=telemetry,
        raw_event_counts=raw_events.model_dump(),
        event_evidence=ev_list,
        overlay_video_url=f"/api/jobs/{job_id}/assets/overlay.mp4" if overlay_out.exists() else None,
        tactical_2d_video_url=f"/api/jobs/{job_id}/assets/tactical_2d.mp4" if tactical_2d_out.exists() else None,
        side_by_side_video_url=f"/api/jobs/{job_id}/assets/side_by_side.mp4" if side_by_side_out.exists() else None,
        tactical_summary=tactical_summary_obj,
        scouting_report=report,
    )
    (job_dir / "report.json").write_text(resp.model_dump_json(indent=2), encoding="utf-8")
    gc.collect()
    return resp
