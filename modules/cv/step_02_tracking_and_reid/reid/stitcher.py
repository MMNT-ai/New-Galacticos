"""5-second SigLIP target auditing, ReID candidate scoring & intra-chunk tracklet stitching."""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from .descriptors import (
    _sample_torso_lab, _zone_hsv_hist, estimate_camera_shift_px,
    extract_reid_descriptor, merge_reid_ema, reid_similarity,
)
from .siglip import DEFAULT_SIGLIP_AUDIT_INTERVAL_SEC, SigLIPAnchorEmbedder, TargetAnchorGallery, _letterbox_crop_rgb

logger = logging.getLogger(__name__)


def _tracklet_summary(
    grp: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    embedder: Optional[SigLIPAnchorEmbedder],
) -> tuple[Optional[dict[str, Any]], Optional[np.ndarray], Optional[dict[str, Any]]]:
    """Compute representative 5-zone descriptor, optional SigLIP vector, and exit state for a tracklet."""
    sub = grp.sort_values("frame")
    if sub.empty:
        return None, None, None
    step = max(1, len(sub) // 4)
    sample_rows = list(sub.iloc[::step].head(4).itertuples(index=False))
    descs: list[dict[str, Any]] = []
    crops: list[Optional[np.ndarray]] = []
    for r in sample_rows:
        im = frame_img_map.get(int(r.frame) - frame_offset)
        if im is None:
            continue
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        d = extract_reid_descriptor(im, *box)
        if d is not None:
            descs.append(d)
            crops.append(_letterbox_crop_rgb(im, box))

    if not descs:
        return None, None, None
    merged_desc: Optional[dict[str, Any]] = None
    for d in descs:
        merged_desc = merge_reid_ema(merged_desc, d, alpha=0.35)

    sig_vec: Optional[np.ndarray] = None
    if embedder is not None and embedder.is_available and crops:
        vecs = [v for v in embedder.embed_crops(crops[:2]) if v is not None]
        if vecs:
            mv = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
            nrm = float(np.linalg.norm(mv))
            if nrm > 1e-6:
                sig_vec = mv / nrm

    last_r = sub.iloc[-1]
    vx, vy = 0.0, 0.0
    if len(sub) >= 2:
        prev_r = sub.iloc[max(0, len(sub) - 4)]
        dt = max(1e-3, (float(last_r.frame) - float(prev_r.frame)) / 25.0)
        if dt <= 1.5:
            vx = (((float(last_r.x1) + float(last_r.x2)) - (float(prev_r.x1) + float(prev_r.x2))) * 0.5) / dt
            vy = (((float(last_r.y1) + float(last_r.y2)) - (float(prev_r.y1) + float(prev_r.y2))) * 0.5) / dt

    last_state = {
        "frame": int(last_r.frame),
        "box": (float(last_r.x1), float(last_r.y1), float(last_r.x2), float(last_r.y2)),
        "vx": vx,
        "vy": vy,
        "image": frame_img_map.get(int(last_r.frame) - frame_offset),
    }
    return merged_desc, sig_vec, last_state


def _audit_target_every_5s(
    target_rows: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    fps: float,
    gallery: TargetAnchorGallery,
    embedder: Optional[SigLIPAnchorEmbedder],
) -> tuple[Optional[int], int]:
    """Run 5-second SigLIP + LAB anchor audits on active target track; return (hijack_split_frame, checks_run)."""
    if target_rows.empty or (gallery.primary_desc is None and gallery.primary_siglip is None):
        return None, 0

    interval_frames = max(1, int(round(gallery.audit_interval_sec * max(1.0, fps))))
    ordered = target_rows.sort_values("frame")
    audit_rows: list[Any] = []
    next_f = int(ordered.iloc[0].frame)
    for r in ordered.itertuples(index=False):
        if int(r.frame) >= next_f:
            audit_rows.append(r)
            next_f = int(r.frame) + interval_frames

    if not audit_rows:
        return None, 0

    descs: list[Optional[dict[str, Any]]] = []
    crops: list[Optional[np.ndarray]] = []
    valid_rows: list[Any] = []
    for r in audit_rows:
        im = frame_img_map.get(int(r.frame) - frame_offset)
        if im is None:
            continue
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        d = extract_reid_descriptor(im, *box)
        descs.append(d)
        crops.append(_letterbox_crop_rgb(im, box) if d is not None else None)
        valid_rows.append(r)

    if not valid_rows:
        return None, 0

    sig_vecs = (
        embedder.embed_crops(crops)
        if (embedder is not None and embedder.is_available and any(c is not None for c in crops))
        else [None] * len(crops)
    )

    def _is_row_mismatched(row_obj: Any, use_siglip: bool = True) -> tuple[bool, float, Optional[float], float, Optional[dict[str, Any]], Optional[np.ndarray]]:
        im = frame_img_map.get(int(row_obj.frame) - frame_offset)
        if im is None:
            return False, 0.0, None, 1.0, None, None
        box = (float(row_obj.x1), float(row_obj.y1), float(row_obj.x2), float(row_obj.y2))
        d = extract_reid_descriptor(im, *box)
        if d is None:
            return False, 0.0, None, 1.0, None, None
        sv = None
        if use_siglip and embedder is not None and embedder.is_available:
            c = _letterbox_crop_rgb(im, box)
            sv = embedder.embed_crops([c])[0] if c is not None else None
        lab_dist = gallery.lab_distance(d)
        sig_raw = gallery.siglip_similarity(sv)
        zone_s = reid_similarity(gallery.primary_desc, d) if gallery.primary_desc is not None else 0.7
        bad = (lab_dist > 33.0) or (sig_raw is not None and sig_raw < 0.54 and zone_s < 0.52)
        return bad, lab_dist, sig_raw, zone_s, d, sv

    ordered_list = list(ordered.itertuples(index=False))
    confirm_delta = max(2, int(round(fps * 0.35)))
    first_bad_frame: Optional[int] = None
    consecutive_bad = 0

    for r, d, sv in zip(valid_rows, descs, sig_vecs):
        if d is None:
            continue
        lab_dist = gallery.lab_distance(d)
        sig_raw = gallery.siglip_similarity(sv)
        zone_s = reid_similarity(gallery.primary_desc, d) if gallery.primary_desc is not None else 0.7

        hard_mismatch = lab_dist > 33.0
        sig_mismatch = (sig_raw is not None and sig_raw < 0.54 and zone_s < 0.52)
        if hard_mismatch or sig_mismatch:
            # Verify against a nearby confirmation frame (+0.35s) before ever treating a single frame as a hijack
            cur_f = int(r.frame)
            conf_row = next((cand_r for cand_r in ordered_list if int(cand_r.frame) >= cur_f + confirm_delta), None)
            if conf_row is None and len(ordered_list) >= 3:
                conf_row = ordered_list[-1] if int(ordered_list[-1].frame) != cur_f else None
            confirmed = False
            if conf_row is not None:
                c_bad, _, _, _, _, _ = _is_row_mismatched(conf_row, use_siglip=True)
                confirmed = c_bad
            if confirmed:
                return cur_f, len(valid_rows)
            consecutive_bad += 1
            if first_bad_frame is None:
                first_bad_frame = cur_f
            if consecutive_bad >= 2:
                return first_bad_frame, len(valid_rows)
        else:
            consecutive_bad = 0
            first_bad_frame = None
            if (sig_raw is None or sig_raw >= 0.76) and zone_s >= 0.68 and lab_dist <= 22.0:
                gallery.update_from_samples([d], [sv], is_primary_seed=False, alpha=0.14)

    return None, len(valid_rows)


def _project_foot_m(H: Optional[np.ndarray], box: tuple[float, float, float, float]) -> Optional[tuple[float, float]]:
    """Project bbox footpoint (cx, y2) through image-to-pitch homography H into metres."""
    if H is None:
        return None
    cx = (box[0] + box[2]) * 0.5
    cy = box[3]
    q = H @ np.array([cx, cy, 1.0], dtype=np.float64)
    if not np.isfinite(q).all() or abs(q[2]) < 1e-9:
        return None
    xm, ym = float(q[0] / q[2]), float(q[1] / q[2])
    if abs(xm) <= 58.0 and abs(ym) <= 38.0:
        return xm, ym
    return None


def _select_best_reid_candidate(
    *,
    candidates_df: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    gallery: TargetAnchorGallery,
    last_state: Optional[dict[str, Any]],
    fps: float,
    embedder: Optional[SigLIPAnchorEmbedder],
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
    jersey_map: Optional[dict[int, int]] = None,
    target_jersey: Optional[int] = None,
) -> tuple[Optional[int], float, str]:
    """Rank non-referee tracklets via CMC-adjusted spatial bridge, 5-zone LAB gate, and batched SigLIP."""
    if candidates_df.empty:
        return None, 0.0, "none"

    non_ref = candidates_df[candidates_df.cls != "referee"]
    if non_ref.empty:
        return None, 0.0, "none"

    # Layer 1: Camera-Motion-Compensated + Metric Pitch-Space Spatial Bridge (handles occlusions & chunk cuts <= 3.5s)
    if last_state is not None:
        anchor_f = int(last_state["frame"])
        lx1, ly1, lx2, ly2 = last_state["box"]
        a_m_l1 = _project_foot_m(frame_homographies.get(anchor_f) if frame_homographies else None, (lx1, ly1, lx2, ly2))
        after_or_near = non_ref[non_ref["frame"] >= anchor_f - max(1, int(round(fps * 0.3)))]
        if not after_or_near.empty:
            first_f = int(after_or_near["frame"].min())
            dt = (first_f - anchor_f) / max(1.0, fps)
            if -0.4 <= dt <= 3.5:
                im_prev = last_state.get("image")
                im_curr = frame_img_map.get(first_f - frame_offset)
                dx, dy = estimate_camera_shift_px(im_prev, im_curr)
                pred_cx = (lx1 + lx2) * 0.5 + float(last_state.get("vx", 0.0)) * max(0.0, min(dt, 0.7)) + dx
                pred_cy = (ly1 + ly2) * 0.5 + float(last_state.get("vy", 0.0)) * max(0.0, min(dt, 0.7)) + dy
                box_h = max(20.0, ly2 - ly1)

                early = after_or_near[after_or_near["frame"] <= first_f + max(3, int(round(fps * 0.8)))]
                shortlisted: list[tuple[int, float, Optional[dict[str, Any]], Optional[np.ndarray]]] = []
                for tid, grp in early.groupby("track_id"):
                    r0 = grp.sort_values("frame").iloc[0]
                    r0_f = int(r0.frame)
                    box = (float(r0.x1), float(r0.y1), float(r0.x2), float(r0.y2))
                    dt_r0 = max(0.0, (r0_f - anchor_f) / max(1.0, fps))
                    c_m_l1 = _project_foot_m(frame_homographies.get(r0_f) if frame_homographies else None, box)
                    if a_m_l1 is not None and c_m_l1 is not None:
                        # Camera-pan-invariant stadium metric gate: blocks 20-30m jumps to wrong teammates!
                        dist_m = math.hypot(c_m_l1[0] - a_m_l1[0], c_m_l1[1] - a_m_l1[1])
                        max_m = max(5.5, 8.2 * max(0.2, dt_r0) + 2.5)
                        if dist_m > max_m:
                            continue
                        prox_s = max(0.0, 1.0 - dist_m / max_m)
                    else:
                        cx = (box[0] + box[2]) * 0.5
                        cy = (box[1] + box[3]) * 0.5
                        dist = math.hypot(cx - pred_cx, cy - pred_cy)
                        if dist > box_h * 2.8:
                            continue
                        prox_s = max(0.0, 1.0 - dist / (box_h * 2.8))
                    im_r = frame_img_map.get(r0_f - frame_offset)
                    desc = extract_reid_descriptor(im_r, *box) if im_r is not None else None
                    crop = _letterbox_crop_rgb(im_r, box) if im_r is not None else None
                    # If first frame r0 is briefly occluded by a crossing opponent at a chunk cut, probe up to 2 later frames!
                    if desc is not None and gallery.lab_distance(desc) > 34.0:
                        full_grp = non_ref[non_ref["track_id"] == tid].sort_values("frame")
                        best_d, best_crop, best_ld = desc, crop, gallery.lab_distance(desc)
                        if len(full_grp) >= 3:
                            for idx_probe in (min(len(full_grp) - 1, len(full_grp) // 3), min(len(full_grp) - 1, (2 * len(full_grp)) // 3)):
                                rp = full_grp.iloc[idx_probe]
                                im_p = frame_img_map.get(int(rp.frame) - frame_offset)
                                if im_p is None:
                                    continue
                                bp = (float(rp.x1), float(rp.y1), float(rp.x2), float(rp.y2))
                                dp = extract_reid_descriptor(im_p, *bp)
                                if dp is not None:
                                    ldp = gallery.lab_distance(dp)
                                    if ldp < best_ld:
                                        best_ld, best_d, best_crop = ldp, dp, _letterbox_crop_rgb(im_p, bp)
                        if best_ld > 34.0:
                            continue
                        desc, crop = best_d, best_crop
                    shortlisted.append((int(tid), prox_s, desc, crop))

                if shortlisted:
                    sig_vecs = (
                        embedder.embed_crops([item[3] for item in shortlisted])
                        if (embedder is not None and embedder.is_available and gallery.primary_siglip is not None)
                        else [None] * len(shortlisted)
                    )
                    best_tid: Optional[int] = None
                    best_score = 0.0
                    for (tid, prox_s, desc, _), sv in zip(shortlisted, sig_vecs):
                        if gallery.primary_desc is not None and desc is not None:
                            app_s = gallery.score_candidate(desc, sv)
                            if app_s < 0.34:
                                continue
                        else:
                            app_s = 0.75
                        score = 0.50 * prox_s + 0.50 * app_s
                        if target_jersey is not None and jersey_map and tid in jersey_map:
                            score += 0.18 if int(jersey_map[tid]) == int(target_jersey) else -0.22
                        if score > best_score:
                            best_score = score
                            best_tid = tid
                    if best_tid is not None and best_score >= 0.55:
                        meth = "cmc_siglip_bridge" if (embedder is not None and embedder.is_available and gallery.primary_siglip is not None) else "spatial_boundary_bridge"
                        return best_tid, round(best_score, 3), meth

    # Layer 2 + 3: Full Tracklet 5-Zone LAB Filter + Batched SigLIP Verification (handles camera cuts / long occlusions)
    if gallery.primary_desc is None and gallery.primary_siglip is None:
        return None, 0.0, "none"

    # Spatial plausibility gate:
    # 1. When calibrated homographies exist for both anchor & candidate start frame, enforce exact
    #    stadium-fixed METRIC speed plausibility (<= 8.0 m/s * dt + 3.0m, up to 15s gap — camera-pan invariant!).
    # 2. Otherwise fall back to CMC-adjusted pixel gate during short continuous gaps (<= 4.0s).
    spatial_anchor: Optional[tuple[int, float, float, float, Any, Optional[tuple[float, float]]]] = None
    if last_state is not None:
        lx1, ly1, lx2, ly2 = last_state["box"]
        a_f_init = int(last_state["frame"])
        a_m = _project_foot_m(frame_homographies.get(a_f_init) if frame_homographies else None, (lx1, ly1, lx2, ly2))
        spatial_anchor = (
            a_f_init,
            (lx1 + lx2) * 0.5,
            (ly1 + ly2) * 0.5,
            max(20.0, ly2 - ly1),
            last_state.get("image"),
            a_m,
        )

    tracklet_candidates: list[tuple[int, Optional[dict[str, Any]], Optional[np.ndarray], float, Optional[float]]] = []
    for tid, grp in non_ref.groupby("track_id"):
        if len(grp) < 2:
            continue
        sub = grp.sort_values("frame")
        dt_cand = 0.0
        metric_prox: Optional[float] = None
        if spatial_anchor is not None:
            a_f, a_cx, a_cy, a_h, a_im, a_m = spatial_anchor
            r0 = sub.iloc[0]
            r0_f = int(r0.frame)
            dt_sp = (r0_f - a_f) / max(1.0, fps)
            dt_cand = max(0.0, dt_sp)
            # After a long off-screen gap (> 3.5s), reject tiny edge flickers (< 0.7s) to prevent spurious false matches
            if dt_sp > 3.5 and len(sub) < max(6, int(round(fps * 0.7))):
                continue
            r0_box = (float(r0.x1), float(r0.y1), float(r0.x2), float(r0.y2))
            c_m = _project_foot_m(frame_homographies.get(r0_f) if frame_homographies else None, r0_box)
            if a_m is not None and c_m is not None and 0.0 <= dt_sp <= 15.0:
                dist_m = math.hypot(c_m[0] - a_m[0], c_m[1] - a_m[1])
                max_plausible_m = max(6.0, 8.0 * max(0.2, dt_sp) + 3.0)
                if dist_m > max_plausible_m:
                    continue
                metric_prox = max(0.0, 1.0 - dist_m / max_plausible_m)
            elif 0.0 <= dt_sp <= 4.0:
                im_r0 = frame_img_map.get(r0_f - frame_offset)
                dx_sp, dy_sp = estimate_camera_shift_px(a_im, im_r0)
                r0_cx = (r0_box[0] + r0_box[2]) * 0.5
                r0_cy = (r0_box[1] + r0_box[3]) * 0.5
                max_plausible_px = max(a_h * 3.8, a_h * (2.2 + 2.0 * max(0.5, dt_sp)))
                if math.hypot(r0_cx - (a_cx + dx_sp), r0_cy - (a_cy + dy_sp)) > max_plausible_px:
                    continue
        step = max(1, len(sub) // 3)
        descs: list[dict[str, Any]] = []
        first_crop: Optional[np.ndarray] = None
        for r in sub.iloc[::step].head(3).itertuples(index=False):
            im = frame_img_map.get(int(r.frame) - frame_offset)
            if im is None:
                continue
            box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
            d = extract_reid_descriptor(im, *box)
            if d is not None:
                descs.append(d)
                if first_crop is None:
                    first_crop = _letterbox_crop_rgb(im, box)
        if not descs:
            continue
        m_desc: Optional[dict[str, Any]] = None
        for d in descs:
            m_desc = merge_reid_ema(m_desc, d, alpha=0.35)
        if m_desc is None or gallery.lab_distance(m_desc) > 34.0:
            continue
        tracklet_candidates.append((int(tid), m_desc, first_crop, dt_cand, metric_prox))

    if not tracklet_candidates:
        return None, 0.0, "unmatched"

    sig_vecs = (
        embedder.embed_crops([c[2] for c in tracklet_candidates])
        if (embedder is not None and embedder.is_available and gallery.primary_siglip is not None)
        else [None] * len(tracklet_candidates)
    )

    has_siglip = bool(embedder is not None and embedder.is_available and gallery.primary_siglip is not None)
    best_tid = None
    best_sim = 0.0
    best_rank = -1.0
    for (tid, m_desc, _, dt_c, m_prox), sv in zip(tracklet_candidates, sig_vecs):
        sim = gallery.score_candidate(m_desc, sv)
        long_gap_strict = bool((spatial_anchor is not None and spatial_anchor[5] is None and dt_c > 4.0) or dt_c > 5.0)
        min_gate_c = (0.74 if long_gap_strict else 0.66) if has_siglip else 0.62
        if sim < min_gate_c:
            continue
        rank = (0.65 * sim + 0.35 * m_prox) if m_prox is not None else sim
        if target_jersey is not None and jersey_map and tid in jersey_map:
            rank += 0.18 if int(jersey_map[tid]) == int(target_jersey) else -0.22
        if rank > best_rank:
            best_rank = rank
            best_sim = sim
            best_tid = tid

    if best_tid is not None:
        meth = "siglip_appearance_reid" if has_siglip else "appearance_reid"
        return best_tid, round(best_sim, 3), meth
    return None, round(best_sim, 3), "unmatched"


def stitch_and_verify_chunk_tracks(
    *,
    tracks_chunk: pd.DataFrame,
    frame_img_map: dict[int, np.ndarray],
    frame_offset: int,
    target_tid: int,
    gallery: TargetAnchorGallery,
    fps: float,
    eff_fps: float,
    embedder: Optional[SigLIPAnchorEmbedder],
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
    jersey_map: Optional[dict[int, int]] = None,
) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    """Verify active target every 5s with SigLIP AND stitch dropped/cut tracklets within the same chunk."""
    diag: dict[str, Any] = {
        "reacquired": False,
        "reid_method": "bytetrack_continuous",
        "reid_confidence": 1.0,
        "siglip_checks": 0,
        "siglip_switches_caught": 0,
        "intra_chunk_stitches": 0,
        "siglip_status": embedder.status_note if embedder is not None else "disabled",
    }
    if tracks_chunk.empty:
        return tracks_chunk, target_tid, diag

    df = tracks_chunk.copy()
    max_frame = int(df["frame"].max())
    min_frame = int(df["frame"].min())
    gap_thresh = max(6, int(round(eff_fps * 1.1)))
    next_hijack_id = max(90000, int(df["track_id"].max()) + 100)

    # 1) 5-second SigLIP audit on existing active tracklet; isolate any silent hijack after mismatch
    t_sub = df[df["track_id"] == target_tid].sort_values("frame")
    if not t_sub.empty and (gallery.primary_desc is not None or gallery.primary_siglip is not None):
        bad_frame, checks = _audit_target_every_5s(t_sub, frame_img_map, frame_offset, fps, gallery, embedder)
        diag["siglip_checks"] += checks
        if bad_frame is not None:
            hijack_mask = (df["track_id"] == target_tid) & (df["frame"] >= bad_frame)
            df.loc[hijack_mask, "track_id"] = next_hijack_id
            next_hijack_id += 1
            diag["siglip_switches_caught"] += 1
            diag["reid_method"] = "siglip_5s_correction"

    # Refresh gallery & cursor from valid pre-gap part of target_tid if present
    t_sub = df[df["track_id"] == target_tid].sort_values("frame")
    if not t_sub.empty:
        desc_c, sig_c, state_c = _tracklet_summary(t_sub, frame_img_map, frame_offset, embedder)
        if desc_c is not None:
            gallery.update_from_samples([desc_c], [sig_c], is_primary_seed=(gallery.primary_desc is None), alpha=0.18)
        if state_c is not None:
            gallery.last_state = state_c
        cursor_frame = int(t_sub["frame"].max()) + 1
    else:
        cursor_frame = min_frame

    # 2) Iteratively bridge gaps / camera cuts inside this chunk so target stays locked end-to-end
    max_iters = 6
    for _ in range(max_iters):
        if cursor_frame > max_frame:
            break
        # Co-visibility exclusion: any track_id that overlapped >= 3 frames with target_tid is
        # physically another person on the pitch and must never steal target_tid!
        target_frames_now = set(df[df["track_id"] == target_tid]["frame"].astype(int).tolist())
        co_visible_tids: set[int] = set()
        if target_frames_now:
            ov_counts = df[(df["track_id"] != target_tid) & (df["frame"].isin(target_frames_now))].groupby("track_id").size()
            co_visible_tids = {int(tid_ov) for tid_ov, cnt in ov_counts.items() if int(cnt) >= 3}

        remaining = df[
            (df["frame"] >= cursor_frame)
            & (df["track_id"] != target_tid)
            & (~df["track_id"].isin(co_visible_tids))
            & (df["cls"] != "referee")
        ]
        if remaining.empty:
            break
        rem_frames_with_players = remaining["frame"].nunique()
        if rem_frames_with_players < max(3, int(round(eff_fps * 0.6))):
            break

        # Also skip tiny <0.8s flickers if target_tid resumes cleanly right after
        future_self = df[(df["track_id"] == target_tid) & (df["frame"] >= cursor_frame)]
        if not future_self.empty:
            next_self_f = int(future_self["frame"].min())
            if (next_self_f - cursor_frame) < gap_thresh:
                cursor_frame = int(future_self[future_self["frame"] == next_self_f]["frame"].max()) + 1
                continue

        new_tid, r_conf, r_meth = _select_best_reid_candidate(
            candidates_df=remaining,
            frame_img_map=frame_img_map,
            frame_offset=frame_offset,
            gallery=gallery,
            last_state=gallery.last_state,
            fps=fps,
            embedder=embedder,
            frame_homographies=frame_homographies,
            jersey_map=jersey_map,
            target_jersey=(jersey_map.get(target_tid) if jersey_map else None),
        )
        if new_tid is None:
            if t_sub.empty:
                diag["reid_method"] = r_meth
                diag["reid_confidence"] = r_conf
            break

        cand_mask = (df["track_id"] == new_tid) & (df["frame"] >= cursor_frame)
        cand_rows = df[cand_mask].sort_values("frame")
        if cand_rows.empty:
            break

        # 5s SigLIP audit on the newly stitched segment too so we don't carry over a subsequent switch
        bad_f2, checks2 = _audit_target_every_5s(cand_rows, frame_img_map, frame_offset, fps, gallery, embedder)
        diag["siglip_checks"] += checks2
        if bad_f2 is not None:
            cand_mask = cand_mask & (df["frame"] < bad_f2)
            cand_rows = df[cand_mask].sort_values("frame")
            if cand_rows.empty:
                cursor_frame = bad_f2 + 1
                continue
            diag["siglip_switches_caught"] += 1

        # Re-label candidate segment into canonical target_tid cleanly (avoids frame collisions)
        occupied_frames = set(df[df["track_id"] == target_tid]["frame"].astype(int).tolist())
        assign_mask = cand_mask & (~df["frame"].isin(occupied_frames))
        if int(assign_mask.sum()) == 0:
            break
        df.loc[assign_mask, "track_id"] = target_tid
        diag["reacquired"] = True
        diag["intra_chunk_stitches"] += 1
        diag["reid_method"] = r_meth
        diag["reid_confidence"] = r_conf

        stitched_sub = df[assign_mask].sort_values("frame")
        d_new, s_new, st_new = _tracklet_summary(stitched_sub, frame_img_map, frame_offset, embedder)
        if d_new is not None:
            gallery.update_from_samples([d_new], [s_new], is_primary_seed=False, alpha=0.16)
        if st_new is not None:
            gallery.last_state = st_new
        cursor_frame = int(stitched_sub["frame"].max()) + 1

    return df, target_tid, diag
