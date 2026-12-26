"""ByteTrack chunk tracking, ReID descriptor bridging & preview track matching."""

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
    PositionML, TrackCandidate, VideoEventEvidence, VideoJobStatus, VideoReportResponse,
)
from modules.cv.services.detector_ab import DetectorKind, create_detector
from modules.cv.services.hardware_profile import CVExecutionPlan, HardwareManager, HardwareProfileMode
from backend.app.services.ml_service import MLScoutingService
from modules.cv.services.pitch_calib import AutoPitchCalibrator, compute_chunk_metric_kinematics
from modules.cv.services.reid import (
    SigLIPAnchorEmbedder, TargetAnchorGallery, _sample_torso_lab, _select_best_reid_candidate,
    _tracklet_summary, _zone_hsv_hist, estimate_pitch_cmc, extract_reid_descriptor,
    get_shared_siglip, merge_reid_ema, reid_similarity, seed_gallery_from_preview,
    stitch_and_verify_chunk_tracks, warp_bytetrack_state,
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

from .config import _CV_IMPORT_ERROR, sv

logger = logging.getLogger(__name__)


def _extract_reid_descriptor(im: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Optional[dict[str, Any]]:
    """Delegate to target_reid 5-Zone Visual Appearance Descriptor."""
    return extract_reid_descriptor(im, x1, y1, x2, y2)


def _merge_reid_ema(old: Optional[dict[str, Any]], new: Optional[dict[str, Any]], alpha: float = 0.20) -> Optional[dict[str, Any]]:
    return merge_reid_ema(old, new, alpha=alpha)


def _reid_similarity(ref: dict[str, Any], cand: dict[str, Any]) -> float:
    return reid_similarity(ref, cand)


def _collect_track_reid_and_kinematics(
    tracks_chunk: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    tid: int,
    fps: float,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Build target Re-ID descriptor & boundary exit kinematics for chunk handoff."""
    sub = tracks_chunk[tracks_chunk.track_id == tid].sort_values("frame")
    desc, _, last_state = _tracklet_summary(sub, frame_img_map, frame_offset, embedder=None)
    return desc, last_state


def _reacquire_target_track(
    *,
    tracks_chunk: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    target_reid: Optional[dict[str, Any]],
    last_target_state: Optional[dict[str, Any]],
    fps: float,
    gallery: Optional[TargetAnchorGallery] = None,
    embedder: Optional[SigLIPAnchorEmbedder] = None,
) -> tuple[Optional[int], float, str]:
    """Re-acquire lost target player via CMC Spatial Bridge + 5-Zone Re-ID + SigLIP."""
    gal = gallery or TargetAnchorGallery(primary_desc=target_reid, ema_desc=target_reid, last_state=last_target_state)
    return _select_best_reid_candidate(
        candidates_df=tracks_chunk,
        frame_img_map=frame_img_map,
        frame_offset=frame_offset,
        gallery=gal,
        last_state=last_target_state,
        fps=fps,
        embedder=embedder,
    )


def _track_sampled_chunk(
    *,
    sampled_wide: list[tuple[int, np.ndarray]],
    segments: list[Segment],
    dets_local: pd.DataFrame,
    eff_fps: float,
    frame_offset: int,
    tracker_state: dict[str, Any],
    max_colour_samples: int = 10,
) -> tuple[pd.DataFrame, dict[int, list[np.ndarray]]]:
    """Run ByteTrack continuously across sampled frames & collect torso LAB colours in RAM."""
    if dets_local.empty or not segments:
        return pd.DataFrame(columns=DET_COLUMNS + ["track_id"]), {}

    people = dets_local[dets_local.cls != "ball"]
    groups = {int(f): g for f, g in people.groupby("frame")}
    empty = people.iloc[:0]
    classes = {"person": 0, "referee": 1, "goalkeeper": 2}
    frame_img_map = {f: im for f, im in sampled_wide}

    rows: list[tuple[Any, ...]] = []
    lab_samples: dict[int, list[np.ndarray]] = {}
    sample_counts: dict[int, int] = tracker_state.setdefault("sample_counts", {})

    def _new_tracker() -> sv.ByteTrack:
        # True Two-Stage ByteTrack:
        #   - High-conf threshold (0.32) prevents noisy false-positive tracks from spawning
        #   - Low-conf detections (down to 0.12 from YoloDetector) are matched in Stage-2 to keep
        #     active players locked through partial occlusions, crowd overlap & motion blur!
        return sv.ByteTrack(
            frame_rate=max(1, int(round(eff_fps))),
            track_activation_threshold=0.32,
            lost_track_buffer=max(15, int(round(eff_fps * 4.5))),
            minimum_matching_threshold=0.90,
        )

    for seg_i, segment in enumerate(segments):
        if not segment.usable:
            continue
        # Preserve continuous tracker across chunk boundary on segment 0 if previous chunk ended usable; reset on true cuts
        if tracker_state.get("tracker") is None or seg_i > 0 or not tracker_state.get("prev_chunk_usable", False):
            tracker_state["tracker"] = _new_tracker()
            tracker_state["identities"] = {}
            tracker_state["prev_cmc_im"] = None
            tracker_state["prev_cmc_boxes"] = None

        tracker: sv.ByteTrack = tracker_state["tracker"]
        identities: dict[int, int] = tracker_state["identities"]
        seg_frames = [f for f, _ in sampled_wide if segment.start_frame <= f <= segment.end_frame]
        for lf in seg_frames:
            group = groups.get(lf, empty)
            im_ref = frame_img_map.get(lf)
            if im_ref is not None and tracker_state.get("prev_cmc_im") is not None:
                M_cmc = estimate_pitch_cmc(
                    tracker_state.get("prev_cmc_im"),
                    im_ref,
                    tracker_state.get("prev_cmc_boxes"),
                )
                warp_bytetrack_state(tracker, M_cmc)
            xyxy_arr = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float).reshape(-1, 4)
            detected = sv.Detections(
                xyxy=xyxy_arr,
                confidence=group.confidence.to_numpy(dtype=float),
                class_id=group.cls.map(classes).to_numpy(dtype=int),
            )
            tracked = tracker.update_with_detections(detected)
            if im_ref is not None:
                tracker_state["prev_cmc_im"] = im_ref
                tracker_state["prev_cmc_boxes"] = xyxy_arr
            gf = frame_offset + lf
            for i in range(len(tracked)):
                old = int(tracked.tracker_id[i])
                if old not in identities:
                    identities[old] = tracker_state["next_id"]
                    tracker_state["next_id"] += 1
                tid = identities[old]
                x1, y1, x2, y2 = [float(v) for v in tracked.xyxy[i]]
                cls_name = ("person", "referee", "goalkeeper")[int(tracked.class_id[i])]
                rows.append((gf, x1, y1, x2, y2, float(tracked.confidence[i]), cls_name, tid))
                if im_ref is not None and cls_name != "referee" and sample_counts.get(tid, 0) < max_colour_samples:
                    if (gf // max(1, int(round(eff_fps * 0.5)))) != sample_counts.get(-tid, -1):
                        med_lab = _sample_torso_lab(im_ref, x1, y1, x2, y2)
                        if med_lab is not None:
                            lab_samples.setdefault(tid, []).append(med_lab)
                            sample_counts[tid] = sample_counts.get(tid, 0) + 1
                            sample_counts[-tid] = gf // max(1, int(round(eff_fps * 0.5)))

    tracker_state["prev_chunk_usable"] = bool(segments and segments[-1].usable)
    res = pd.DataFrame(rows, columns=DET_COLUMNS + ["track_id"])
    if not res.empty:
        res["track_id"] = res["track_id"].astype("int64")
    return res, lab_samples


def _bridge_short_track_occlusions(
    tracks_chunk: pd.DataFrame,
    *,
    fps: float,
    eff_fps: float,
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
    max_gap_s: float = 0.65,
) -> pd.DataFrame:
    """Linearly bridge brief occlusion/blur drops (<= 0.65s) when the SAME track_id resumes plausibly."""
    if tracks_chunk.empty:
        return tracks_chunk
    step_f = max(1, int(round(fps / max(1.0, eff_fps))))
    max_gap_f = max(step_f + 1, int(round(max_gap_s * fps)))
    extra_rows: list[tuple[Any, ...]] = []

    for tid, grp in tracks_chunk.groupby("track_id"):
        if len(grp) < 2:
            continue
        sub = grp.sort_values("frame").drop_duplicates("frame")
        fs = sub["frame"].to_numpy(dtype=np.int64)
        boxes = sub[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        cls_s = str(sub["cls"].mode().iloc[0]) if not sub["cls"].empty else "person"
        for i in range(len(fs) - 1):
            fa, fb = int(fs[i]), int(fs[i + 1])
            df_gap = fb - fa
            if df_gap <= step_f or df_gap > max_gap_f:
                continue
            dt_g = float(df_gap) / max(1.0, fps)
            ba, bb = boxes[i], boxes[i + 1]
            # Kinematic sanity gate (metric pitch space when calibrated, pixel space otherwise)
            plausible = True
            if frame_homographies:
                Ha = frame_homographies.get(fa)
                Hb = frame_homographies.get(fb)
                if Ha is not None and Hb is not None:
                    pa = project(Ha, np.array([[(ba[0] + ba[2]) * 0.5, ba[3]]], dtype=np.float64))[0]
                    pb = project(Hb, np.array([[(bb[0] + bb[2]) * 0.5, bb[3]]], dtype=np.float64))[0]
                    if np.isfinite(pa).all() and np.isfinite(pb).all():
                        if float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) > (11.5 * dt_g + 2.2):
                            plausible = False
            if plausible:
                h_ref = max(20.0, float(ba[3] - ba[1]))
                px_jump = float(np.hypot(((bb[0] + bb[2]) - (ba[0] + ba[2])) * 0.5, ((bb[1] + bb[3]) - (ba[1] + ba[3])) * 0.5))
                if not frame_homographies and px_jump > max(h_ref * 2.5, h_ref * 4.5 * dt_g):
                    plausible = False
            if not plausible:
                continue
            span = float(df_gap)
            for gf in range(fa + step_f, fb, step_f):
                a = float(gf - fa) / span
                ix1 = ba[0] + (bb[0] - ba[0]) * a
                iy1 = ba[1] + (bb[1] - ba[1]) * a
                ix2 = ba[2] + (bb[2] - ba[2]) * a
                iy2 = ba[3] + (bb[3] - ba[3]) * a
                extra_rows.append((int(gf), float(ix1), float(iy1), float(ix2), float(iy2), 0.25, cls_s, int(tid)))

    if not extra_rows:
        return tracks_chunk
    add_df = pd.DataFrame(extra_rows, columns=DET_COLUMNS + ["track_id"])
    add_df["track_id"] = add_df["track_id"].astype("int64")
    return pd.concat([tracks_chunk, add_df], ignore_index=True).sort_values(["frame", "track_id"]).reset_index(drop=True)


def _match_preview_track_id(
    preview_tracks: pd.DataFrame,
    chunk0_tracks: pd.DataFrame,
    selected_tid: int,
) -> int:
    """Resolve target track ID cleanly in Chunk 0 via IoU/center overlap against preview_tracks.parquet."""
    if selected_tid in set(chunk0_tracks.track_id.tolist()):
        return selected_tid
    p_sub = preview_tracks[preview_tracks.track_id == selected_tid]
    if p_sub.empty or chunk0_tracks.empty:
        return selected_tid
    p_by_f = {int(r.frame): r for r in p_sub.itertuples(index=False)}
    scores: dict[int, float] = {}
    for tid, grp in chunk0_tracks.groupby("track_id"):
        overlaps = []
        for r in grp.itertuples(index=False):
            pr = p_by_f.get(int(r.frame))
            if pr is None:
                continue
            ix1, iy1 = max(r.x1, pr.x1), max(r.y1, pr.y1)
            ix2, iy2 = min(r.x2, pr.x2), min(r.y2, pr.y2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            union = max(1e-5, (r.x2 - r.x1) * (r.y2 - r.y1) + (pr.x2 - pr.x1) * (pr.y2 - pr.y1) - inter)
            overlaps.append(inter / union)
        if overlaps:
            scores[int(tid)] = float(np.mean(overlaps))
    if scores:
        best_tid = max(scores.items(), key=lambda kv: kv[1])[0]
        if scores[best_tid] >= 0.25:
            return best_tid
    return selected_tid
