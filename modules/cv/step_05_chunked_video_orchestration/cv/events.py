"""Ball trajectory cleaning, uncalibrated/global event extraction & multi-chunk aggregation."""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from modules.cv.services.tactical_analytics import infer_attack_directions_robust
from pitch_replay.extract.homography import project
from scouting_features.contracts import BallProximityWindow, RawMatchEvents

logger = logging.getLogger(__name__)


def aggregate_chunk_events(chunks: list[RawMatchEvents]) -> RawMatchEvents:
    """Aggregate per-1-minute RawMatchEvents cleanly so downstream builder normalizes total counts per 90 mins."""
    if not chunks:
        raise ValueError("Cannot aggregate empty chunk event list.")
    total_mins = sum(float(c.minutes_played) for c in chunks)
    if total_mins <= 0.0:
        raise ValueError("Total active minutes across analyzed chunks must be > 0.")

    def _sum(attr: str) -> int:
        return sum(int(getattr(c, attr, 0) or 0) for c in chunks)

    # Weighted average for speed/sprint telemetry when calibrated
    top_spd = max((float(c.top_speed_kmh or 0.0) for c in chunks), default=0.0)
    dist_90 = sum(float(c.distance_per90_km or 0.0) * float(c.minutes_played) for c in chunks) / total_mins
    sprint_90 = sum(float(c.sprint_count_per90 or 0.0) * float(c.minutes_played) for c in chunks) / total_mins

    return RawMatchEvents(
        minutes_played=round(total_mins, 6),
        passes_total=_sum("passes_total"),
        passes_key=_sum("passes_key"),
        shots_total=_sum("shots_total"),
        shots_on=_sum("shots_on"),
        goals_total=_sum("goals_total"),
        penalty_scored=_sum("penalty_scored"),
        goals_assists=_sum("goals_assists"),
        dribbles_attempts=_sum("dribbles_attempts"),
        dribbles_success=_sum("dribbles_success"),
        tackles_total=_sum("tackles_total"),
        tackles_interceptions=_sum("tackles_interceptions"),
        tackles_blocks=_sum("tackles_blocks"),
        duels_total=_sum("duels_total"),
        duels_won=_sum("duels_won"),
        fouls_drawn=_sum("fouls_drawn"),
        fouls_committed=_sum("fouls_committed"),
        cards_yellow=_sum("cards_yellow"),
        cards_red=_sum("cards_red"),
        team_goals=_sum("team_goals"),
        team_assists=_sum("team_assists"),
        team_shots=_sum("team_shots"),
        team_key_passes=_sum("team_key_passes"),
        team_passes=_sum("team_passes"),
        top_speed_kmh=round(top_spd, 2),
        distance_per90_km=round(dist_90, 2),
        sprint_count_per90=round(sprint_90, 2),
    )


STRICT_BALL_HALF_LENGTH_M = 52.8  # 105m/2 + 0.3m line tolerance
STRICT_BALL_HALF_WIDTH_M = 34.2   # 68m/2 + 0.2m line tolerance (blocks technical-area mic rigs & LED banners)
_PITCH_SPOTS_M = np.array([[-41.5, 0.0], [0.0, 0.0], [41.5, 0.0]], dtype=np.float64)


def _filter_valid_ball_points(
    balls_df: pd.DataFrame,
    fps: float,
    eff_fps: float,
    med_h_px: float,
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
) -> np.ndarray:
    """Filter raw ball detections by strict pitch bounds, stationary-object rejection & pitch-spot guard.

    Returns an (N, 7) array of (frame, cx, cy, conf, xm, ym, has_m) matching upstream
    `pitch_replay.extract.ball.select_ball()` anti-ghost discipline.
    """
    if balls_df is None or balls_df.empty:
        return np.empty((0, 7), dtype=np.float64)
    pts: list[tuple[int, float, float, float, float, float, int]] = []
    for r in balls_df.sort_values(["frame", "confidence"], ascending=[True, False]).itertuples(index=False):
        f_i = int(r.frame)
        bx, by, cf = float((r.x1 + r.x2) * 0.5), float((r.y1 + r.y2) * 0.5), float(r.confidence)
        xm, ym, has_m = 0.0, 0.0, 0
        if frame_homographies:
            H = frame_homographies.get(f_i)
            if H is not None:
                pm = project(H, np.array([[bx, by]], dtype=np.float64))[0]
                if (not np.isfinite(pm).all()) or abs(pm[0]) > STRICT_BALL_HALF_LENGTH_M or abs(pm[1]) > STRICT_BALL_HALF_WIDTH_M:
                    continue
                xm, ym, has_m = float(pm[0]), float(pm[1]), 1
        pts.append((f_i, bx, by, cf, xm, ym, has_m))

    if not pts:
        return np.empty((0, 7), dtype=np.float64)

    arr = np.array(pts, dtype=np.float64)
    # 1) Reject static false-positive objects (camera/mic rig, white paint, corner flag, socks of standing keeper)
    #    PLUS camera-locked artifacts (screen-stuck lens spot / foreground mic staying within <=5px while camera pans >=1.8m)
    stationary = np.zeros(len(arr), dtype=bool)
    min_stat_cnt = max(4, int(round(0.7 * eff_fps)))
    px_stat_tol = max(5.0, 0.08 * med_h_px)
    for i, p in enumerate(arr):
        dt = np.abs(arr[:, 0] - p[0]) / max(1.0, fps)
        if p[6] > 0.5:
            same_m = (arr[:, 6] > 0.5) & (np.hypot(arr[:, 4] - p[4], arr[:, 5] - p[5]) <= 1.2)
            supp = arr[(dt <= 1.5) & same_m, 0]
            if len(np.unique(supp)) >= min_stat_cnt and (np.ptp(supp) / max(1.0, fps)) >= 0.9:
                stationary[i] = True
                continue
            # Camera-locked pixel check across a wider window (e.g. foreground static object during slow pan/zoom)
            dpx_all = np.hypot(arr[:, 1] - p[1], arr[:, 2] - p[2])
            same_px = (arr[:, 6] > 0.5) & (dpx_all <= px_stat_tol) & (dt <= 4.0)
            px_supp_rows = arr[same_px]
            if len(np.unique(px_supp_rows[:, 0])) >= min_stat_cnt and (np.ptp(px_supp_rows[:, 0]) / max(1.0, fps)) >= 0.9:
                m_span = max(float(np.ptp(px_supp_rows[:, 4])), float(np.ptp(px_supp_rows[:, 5])))
                if m_span >= 1.8:
                    stationary[i] = True
        else:
            dpx = np.hypot(arr[:, 1] - p[1], arr[:, 2] - p[2])
            supp = arr[(dt <= 1.2) & (dpx <= px_stat_tol), 0]
            if len(np.unique(supp)) >= min_stat_cnt and (np.ptp(supp) / max(1.0, fps)) >= 0.9:
                stationary[i] = True

    arr = arr[~stationary]
    if len(arr) == 0:
        return arr

    # 2) Upstream pitch_replay penalty/center spot guard: paint spots require moving temporal support!
    keep = np.ones(len(arr), dtype=bool)
    for i, p in enumerate(arr):
        if p[6] <= 0.5:
            continue
        if float(np.linalg.norm(_PITCH_SPOTS_M - p[4:6], axis=1).min()) > 1.0:
            continue
        dt = np.abs(arr[:, 0] - p[0]) / max(1.0, fps)
        dist = np.hypot(arr[:, 4] - p[4], arr[:, 5] - p[5])
        moving = (arr[:, 6] > 0.5) & (dt > 0.0) & (dt <= 0.45) & (dist > 0.35) & (dist <= 38.0 * dt)
        keep[i] = bool(moving.any())
    return arr[keep]


def _clean_chunk_ball_positions(
    balls_df: pd.DataFrame,
    fps: float,
    eff_fps: float,
    med_h_px: float,
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
    """Select ONE physically consistent ball trajectory via dual pixel+metric Global DP.

    Aerial balls projected onto z=0 stretch metric speed (e.g. ~52 m/s on a normal 21 px/frame kick),
    while false white-sock swaps jump 90-800 px in a single frame. Requiring BOTH sane image-space
    velocity and bounded metric velocity preserves real lofted passes while blocking teleports.
    Secondary disjoint segments are accepted ONLY when strictly non-interleaved (>= 0.40s away).
    """
    arr = _filter_valid_ball_points(balls_df, fps, eff_fps, med_h_px, frame_homographies=frame_homographies)
    if len(arr) == 0:
        return {}, {}

    max_px_per_s = max(380.0, 13.5 * med_h_px)
    max_ground_m_per_s = 34.0
    max_aerial_m_per_s = 62.0  # allows z>0 homography stretch when pixel motion stays smooth
    min_sep_frames = max(1, int(round(0.40 * fps)))

    chosen: dict[int, tuple[float, float]] = {}
    chosen_frames_arr: list[int] = []
    remaining_mask = np.ones(len(arr), dtype=bool)

    for _chain_iter in range(6):
        idxs = np.flatnonzero(remaining_mask)
        if len(idxs) == 0:
            break
        sub = arr[idxs]
        weight = sub[:, 3].copy()
        score = weight.copy()
        prev = np.full(len(sub), -1, dtype=int)
        for i in range(1, len(sub)):
            dt = (sub[i, 0] - sub[:i, 0]) / max(1.0, fps)
            in_win = (dt > 0.0) & (dt <= 2.2)
            if not in_win.any():
                continue
            cand_i = np.flatnonzero(in_win)
            dt_c = dt[cand_i]
            dpx_all = np.hypot(sub[i, 1] - sub[cand_i, 1], sub[i, 2] - sub[cand_i, 2])
            both_m = (sub[i, 6] > 0.5) & (sub[cand_i, 6] > 0.5)
            valid = np.zeros(len(cand_i), dtype=bool)
            smooth_bonus = np.zeros(len(cand_i), dtype=np.float64)
            if both_m.any():
                dt_m = dt_c[both_m]
                dpx_m = dpx_all[both_m]
                dm = np.hypot(sub[i, 4] - sub[cand_i[both_m], 4], sub[i, 5] - sub[cand_i[both_m], 5])
                max_dp_ground = np.maximum(52.0, max_px_per_s * 1.3 * dt_m + 22.0)
                max_dp_aerial = np.maximum(46.0, max_px_per_s * dt_m + 18.0)
                max_dm_ground = max_ground_m_per_s * dt_m + 1.2
                max_dm_aerial = max_aerial_m_per_s * dt_m + 2.5
                ok_ground = (dm <= max_dm_ground) & (dpx_m <= max_dp_ground)
                ok_aerial = (dpx_m <= max_dp_aerial) & (dm <= max_dm_aerial)
                valid[both_m] = ok_ground | ok_aerial
                smooth_bonus[both_m] = (
                    0.40 * np.maximum(0.0, 1.0 - dpx_m / max_dp_ground)
                    + 0.25 * np.maximum(0.0, 1.0 - dm / max_dm_aerial)
                    - 0.14 * np.minimum(dt_m, 2.0)
                )
            not_m = ~both_m
            if not_m.any():
                dt_p = dt_c[not_m]
                dpx_p = dpx_all[not_m]
                max_dp = np.maximum(46.0, max_px_per_s * dt_p + 20.0)
                valid[not_m] = dpx_p <= max_dp
                smooth_bonus[not_m] = 0.45 * np.maximum(0.0, 1.0 - dpx_p / max_dp) - 0.14 * np.minimum(dt_p, 2.0)
            if valid.any():
                ok_idx = np.flatnonzero(valid)
                choices = cand_i[ok_idx]
                totals = score[choices] + weight[i] + smooth_bonus[ok_idx]
                best = int(np.argmax(totals))
                if totals[best] > score[i]:
                    score[i] = totals[best]
                    prev[i] = int(choices[best])

        best_end = int(np.argmax(score))
        chain_local: list[int] = []
        cur = best_end
        while cur >= 0:
            chain_local.append(cur)
            cur = int(prev[cur])
        if _chain_iter > 0:
            med_cf = float(np.median(sub[chain_local, 3]))
            if len(chain_local) < 5 or (med_cf < 0.40 and len(chain_local) < 8):
                break
        for loc_i in chain_local:
            f_i = int(sub[loc_i, 0])
            if f_i not in chosen:
                chosen[f_i] = (float(sub[loc_i, 1]), float(sub[loc_i, 2]))
                chosen_frames_arr.append(f_i)
        if not chosen_frames_arr:
            break
        # Block all detections within +/-0.40s of EVERY accepted frame so secondary chains NEVER interleave!
        for gi in idxs:
            gf_i = int(arr[gi, 0])
            if any(abs(gf_i - cf_i) < min_sep_frames for cf_i in chosen_frames_arr):
                remaining_mask[gi] = False

    ball_px = dict(sorted(chosen.items()))
    ball_m: dict[int, tuple[float, float]] = {}
    if frame_homographies:
        for f_i, (bx, by) in ball_px.items():
            H = frame_homographies.get(f_i)
            if H is None:
                continue
            pm = project(H, np.array([[bx, by]], dtype=np.float64))[0]
            if np.isfinite(pm).all() and abs(pm[0]) <= STRICT_BALL_HALF_LENGTH_M and abs(pm[1]) <= STRICT_BALL_HALF_WIDTH_M:
                ball_m[f_i] = (float(pm[0]), float(pm[1]))
    return ball_px, ball_m


def _track_and_bridge_ball_chunk(
    balls_df: pd.DataFrame,
    tracks_chunk: pd.DataFrame,
    *,
    fps: float,
    eff_fps: float,
    med_h_px: float,
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
    all_frames: Optional[list[int]] = None,
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, str]]:
    """Single-source-of-truth ball tracker: Global DP -> slow ground carrier -> <=0.50s linear gap.

    No redundant forward Kalman (which dropped smooth aerial kicks), no high-speed carrier teleports,
    no hidden extra interpolation loops. Longer gaps stay honestly EMPTY.
    """
    filtered_obs, _ = _clean_chunk_ball_positions(balls_df, fps, eff_fps, med_h_px, frame_homographies=frame_homographies)
    if not filtered_obs:
        return {}, {}, {}

    tracks_by_f: dict[int, list[tuple[int, float, float]]] = {}
    if tracks_chunk is not None and not tracks_chunk.empty:
        for f_k, grp in tracks_chunk.groupby("frame"):
            tracks_by_f[int(f_k)] = [
                (int(r.track_id), float((r.x1 + r.x2) * 0.5), float(r.y2))
                for r in grp.itertuples(index=False)
            ]

    clean_frames = sorted(filtered_obs.keys())
    if all_frames:
        timeline = sorted(set(int(f) for f in all_frames))
    else:
        step_f = max(1, int(round(fps / max(1.0, eff_fps))))
        timeline = list(range(clean_frames[0], clean_frames[-1] + 1, step_f))

    max_px_per_s = max(380.0, 13.5 * med_h_px)

    def _to_pitch_m(fi: int, bx: float, by: float) -> Optional[tuple[float, float]]:
        if not frame_homographies:
            return None
        H = frame_homographies.get(fi)
        if H is None:
            return None
        pm = project(H, np.array([[bx, by]], dtype=np.float64))[0]
        if np.isfinite(pm).all() and abs(pm[0]) <= STRICT_BALL_HALF_LENGTH_M and abs(pm[1]) <= STRICT_BALL_HALF_WIDTH_M:
            return float(pm[0]), float(pm[1])
        return None

    def _incoming_is_slow(idx_a: int) -> bool:
        """True only when ball speed right before disappearance is slow/ground (<= 9 m/s)."""
        fa = clean_frames[idx_a]
        if idx_a == 0:
            return True
        fp = clean_frames[idx_a - 1]
        dt_p = (fa - fp) / max(1.0, fps)
        if dt_p <= 0.0 or dt_p > 0.40:
            return False  # unknown speed before loss -> don't guess carrier attachment
        xa, ya = filtered_obs[fa]
        xp, yp = filtered_obs[fp]
        ma = _to_pitch_m(fa, xa, ya)
        mp = _to_pitch_m(fp, xp, yp)
        if ma is not None and mp is not None:
            return (math.hypot(ma[0] - mp[0], ma[1] - mp[1]) / dt_p) <= 9.0
        return (math.hypot(xa - xp, ya - yp) / dt_p) <= max(160.0, 3.2 * med_h_px)

    def _nearest_player(frame_i: int, bx: float, by: float) -> Optional[tuple[int, float, float, float]]:
        plist = tracks_by_f.get(frame_i)
        if not plist:
            return None
        best_p: Optional[tuple[int, float, float, float]] = None
        for tid_p, px_p, py_p in plist:
            d_p = math.hypot(px_p - bx, py_p - by)
            if best_p is None or d_p < best_p[3]:
                best_p = (tid_p, px_p, py_p, d_p)
        return best_p

    ball_px: dict[int, tuple[float, float]] = {f: (round(v[0], 2), round(v[1], 2)) for f, v in filtered_obs.items()}
    ball_state: dict[int, str] = {f: "observed" for f in filtered_obs}

    attach_px_max = max(24.0, 0.85 * med_h_px) if frame_homographies else max(20.0, 0.55 * med_h_px)
    exit_px_max = max(55.0, 1.8 * med_h_px) if frame_homographies else max(45.0, 1.2 * med_h_px)

    # Stage 2: Slow ground-ball carrier shielding (<= 0.85s) & honest short-gap interpolation (<= 0.50s)
    for idx_g in range(len(clean_frames) - 1):
        fa, fb = clean_frames[idx_g], clean_frames[idx_g + 1]
        if fb - fa <= 1:
            continue
        gap_s = (fb - fa) / max(1.0, fps)
        xa, ya = filtered_obs[fa]
        xb, yb = filtered_obs[fb]
        gap_frames = [f for f in timeline if fa < f < fb]
        if not gap_frames:
            continue

        # Carrier shielding ONLY for slow/ground ball tucked at a player's feet (<= 1.8m attach, <= 2.5m exit)
        near_a = _nearest_player(fa, xa, ya)
        if gap_s <= 0.85 and near_a is not None and near_a[3] <= attach_px_max and _incoming_is_slow(idx_g):
            carrier_tid = near_a[0]
            ma = _to_pitch_m(fa, xa, ya)
            pa_m = _to_pitch_m(fa, near_a[1], near_a[2])
            attach_m_ok = (ma is None or pa_m is None) or (math.hypot(ma[0] - pa_m[0], ma[1] - pa_m[1]) <= 1.8)
            if attach_m_ok:
                off_x = max(-18.0, min(18.0, xa - near_a[1]))
                off_y = max(-12.0, min(8.0, ya - near_a[2]))
                carrier_pts: list[tuple[int, float, float]] = []
                for gf in gap_frames:
                    plist = tracks_by_f.get(gf, [])
                    match = next(((px_p, py_p) for tid_p, px_p, py_p in plist if tid_p == carrier_tid), None)
                    if match is not None:
                        carrier_pts.append((gf, match[0] + off_x, match[1] + off_y))
                if len(carrier_pts) >= max(1, int(math.ceil(0.70 * len(gap_frames)))):
                    last_gf, last_cx, last_cy = carrier_pts[-1]
                    exit_px_ok = math.hypot(xb - last_cx, yb - last_cy) <= exit_px_max
                    mb = _to_pitch_m(fb, xb, yb)
                    lc_m = _to_pitch_m(last_gf, last_cx, last_cy)
                    exit_m_ok = (mb is None or lc_m is None) or (math.hypot(mb[0] - lc_m[0], mb[1] - lc_m[1]) <= 2.5)
                    if exit_px_ok and exit_m_ok:
                        n_c = len(carrier_pts)
                        blend_k = min(3, n_c)
                        for i_c, (gf, cx_c, cy_c) in enumerate(carrier_pts):
                            if i_c >= n_c - blend_k and blend_k > 0:
                                w_b = float(i_c - (n_c - blend_k) + 1) / float(blend_k + 1)
                                bx_i = (1.0 - w_b) * cx_c + w_b * xb
                                by_i = (1.0 - w_b) * cy_c + w_b * yb
                            else:
                                bx_i, by_i = cx_c, cy_c
                            ball_px[gf] = (round(bx_i, 2), round(by_i, 2))
                            ball_state[gf] = "occluded_carrier"
                        continue

        # Single honest short-gap linear interpolation (<= 0.50s). Longer gaps stay EMPTY!
        if gap_s <= 0.50:
            ma = _to_pitch_m(fa, xa, ya)
            mb = _to_pitch_m(fb, xb, yb)
            dpx_g = math.hypot(xb - xa, yb - ya)
            if ma is not None and mb is not None:
                dm_g = math.hypot(mb[0] - ma[0], mb[1] - ma[1])
                ok_g = (dm_g <= 34.0 * gap_s + 1.5 and dpx_g <= max(52.0, max_px_per_s * 1.3 * gap_s + 22.0)) or (
                    dpx_g <= max(46.0, max_px_per_s * gap_s + 18.0) and dm_g <= 62.0 * gap_s + 2.5
                )
            else:
                ok_g = dpx_g <= max(46.0, max_px_per_s * gap_s + 18.0)
            if ok_g:
                span = float(fb - fa)
                for gf in gap_frames:
                    alpha = float(gf - fa) / span
                    px_interp: Optional[tuple[float, float]] = None
                    if ma is not None and mb is not None and frame_homographies:
                        Hg = frame_homographies.get(gf)
                        if Hg is not None:
                            try:
                                H_inv = np.linalg.inv(Hg)
                                xm_i = ma[0] + (mb[0] - ma[0]) * alpha
                                ym_i = ma[1] + (mb[1] - ma[1]) * alpha
                                q_px = H_inv @ np.array([xm_i, ym_i, 1.0], dtype=np.float64)
                                if np.isfinite(q_px).all() and abs(q_px[2]) > 1e-8:
                                    px_interp = (float(q_px[0] / q_px[2]), float(q_px[1] / q_px[2]))
                            except np.linalg.LinAlgError:
                                px_interp = None
                    if px_interp is None:
                        px_interp = (xa + (xb - xa) * alpha, ya + (yb - ya) * alpha)
                    ball_px[gf] = (round(px_interp[0], 2), round(px_interp[1], 2))
                    ball_state[gf] = "interpolated"

    # Tail occlusion carrier attachment (slow ground ball only, <= 0.85s)
    last_idx = len(clean_frames) - 1
    last_cf = clean_frames[last_idx]
    lx, ly = filtered_obs[last_cf]
    near_end = _nearest_player(last_cf, lx, ly)
    if near_end is not None and near_end[3] <= attach_px_max and _incoming_is_slow(last_idx):
        lm = _to_pitch_m(last_cf, lx, ly)
        pe_m = _to_pitch_m(last_cf, near_end[1], near_end[2])
        if (lm is None or pe_m is None) or (math.hypot(lm[0] - pe_m[0], lm[1] - pe_m[1]) <= 1.8):
            carrier_tid = near_end[0]
            off_x = max(-18.0, min(18.0, lx - near_end[1]))
            off_y = max(-12.0, min(8.0, ly - near_end[2]))
            for gf in timeline:
                if gf <= last_cf:
                    continue
                if (gf - last_cf) / max(1.0, fps) > 0.85:
                    break
                plist = tracks_by_f.get(gf, [])
                match = next(((px_p, py_p) for tid_p, px_p, py_p in plist if tid_p == carrier_tid), None)
                if match is None:
                    break
                ball_px[gf] = (round(match[0] + off_x, 2), round(match[1] + off_y, 2))
                ball_state[gf] = "occluded_carrier"

    ball_px = dict(sorted(ball_px.items()))

    # Project single source of truth to pitch metres & prune out-of-bounds frames identically (zero hidden extra bridge!)
    ball_m: dict[int, tuple[float, float]] = {}
    if frame_homographies:
        drop_f: list[int] = []
        for f_i, (bx, by) in ball_px.items():
            H = frame_homographies.get(f_i)
            if H is None:
                continue
            pm = project(H, np.array([[bx, by]], dtype=np.float64))[0]
            if np.isfinite(pm).all() and abs(pm[0]) <= STRICT_BALL_HALF_LENGTH_M and abs(pm[1]) <= STRICT_BALL_HALF_WIDTH_M:
                ball_m[f_i] = (float(pm[0]), float(pm[1]))
            else:
                drop_f.append(f_i)
        for f_drop in drop_f:
            ball_px.pop(f_drop, None)
            ball_state.pop(f_drop, None)
        ball_m = dict(sorted(ball_m.items()))

    return ball_px, ball_m, ball_state


def _assign_chunk_teams_from_lab(
    lab_samples: dict[int, list[np.ndarray]],
    tracks_chunk: pd.DataFrame,
    *,
    target_track_id: int,
    fallback_target_lab: Optional[np.ndarray] = None,
) -> tuple[dict[int, str], str, Optional[np.ndarray]]:
    """Assign consistent home/away roles using 2-cluster outfield CIELAB KMeans (target team locked as 'home')."""
    cls_by_tid: dict[int, str] = {}
    if tracks_chunk is not None and not tracks_chunk.empty and "cls" in tracks_chunk.columns:
        for tid_k, g_k in tracks_chunk.groupby("track_id"):
            cls_by_tid[int(tid_k)] = str(g_k["cls"].mode().iloc[0]) if not g_k.empty else "player"

    team_map: dict[int, str] = {}
    valid_labs: list[tuple[int, np.ndarray]] = [
        (int(tid), np.median(np.vstack(s), axis=0))
        for tid, s in lab_samples.items()
        if s
    ]
    outfield_labs = [
        (tid, vec)
        for tid, vec in valid_labs
        if cls_by_tid.get(tid, "player") not in ("goalkeeper", "referee")
    ]
    target_lab = next((v for tid, v in valid_labs if tid == int(target_track_id)), fallback_target_lab)

    if len(outfield_labs) >= 4:
        from sklearn.cluster import KMeans

        raw_X = np.vstack([v for _, v in outfield_labs]).astype(np.float64)
        # Adaptive luminance weight:
        # - Colorful / neon kits (high chroma spread): weight L low (0.25) to defeat stadium sunlight/shadow bands.
        # - Light vs dark kits (white vs maroon/black, lower chroma spread): weight L higher (0.72) for crisp split.
        chroma_spread = float(np.std(raw_X[:, 1]) + np.std(raw_X[:, 2]))
        w_l = 0.25 if chroma_spread >= 14.0 else 0.72
        lab_weights = np.array([w_l, 1.0, 1.0], dtype=np.float64)
        X_lab = raw_X * lab_weights

        if len(np.unique(np.round(X_lab, 2), axis=0)) >= 2:
            km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X_lab)
            labels = km.labels_.tolist()
            centers = km.cluster_centers_
            c0_cnt = sum(1 for lb in labels if lb == 0)
            c1_cnt = len(labels) - c0_cnt
            min_team_sz = max(3, int(round(0.22 * len(outfield_labs))))

            # Outlier Guard: if a photographer/coach/GK hijacked Cluster 2 (e.g., 19 vs 1), re-run k=3
            # and pick the 2 largest clusters as the real Home & Away teams!
            valid_clusters = (0, 1)
            if min(c0_cnt, c1_cnt) < min_team_sz and len(outfield_labs) >= 7 and len(np.unique(np.round(X_lab, 2), axis=0)) >= 3:
                km3 = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_lab)
                lbl3 = km3.labels_.tolist()
                cnts3 = sorted([(sum(1 for lb in lbl3 if lb == cid), cid) for cid in range(3)], reverse=True)
                if cnts3[1][0] >= max(2, min_team_sz - 1):
                    labels = lbl3
                    centers = km3.cluster_centers_
                    valid_clusters = (cnts3[0][1], cnts3[1][1])

            ca, cb = valid_clusters
            # Anchor target's jersey cluster to 'home' so home/away NEVER flips between chunks!
            home_cluster = ca
            away_cluster = cb
            if target_lab is not None:
                tw = target_lab.astype(np.float64) * lab_weights
                da = float(np.linalg.norm(tw - centers[ca]))
                db = float(np.linalg.norm(tw - centers[cb]))
                if db < da:
                    home_cluster, away_cluster = cb, ca

            home_ctr = centers[home_cluster]
            away_ctr = centers[away_cluster]
            home_dists = [float(np.linalg.norm(v - home_ctr)) for v, lb in zip(X_lab, labels) if int(lb) == home_cluster]
            away_dists = [float(np.linalg.norm(v - away_ctr)) for v, lb in zip(X_lab, labels) if int(lb) == away_cluster]
            spread_ref = float(np.median(home_dists + away_dists)) if (home_dists or away_dists) else 12.0
            # Strict outlier threshold separates referees/bright GKs when using class-agnostic detectors (e.g. RF-DETR)
            outlier_thr = max(26.0, 2.35 * max(6.0, spread_ref))
            # Tight in-team threshold rescues dark-kit outfielders mistakenly labeled 'referee' by YOLO
            rescue_thr = max(14.0, 1.35 * max(6.0, spread_ref))

            for (tid_v, vec), lbl in zip(outfield_labs, labels):
                vw = vec.astype(np.float64) * lab_weights
                dh = float(np.linalg.norm(vw - home_ctr))
                da_v = float(np.linalg.norm(vw - away_ctr))
                if int(tid_v) != int(target_track_id) and min(dh, da_v) > outlier_thr:
                    team_map[int(tid_v)] = "other"
                elif int(lbl) == home_cluster:
                    team_map[int(tid_v)] = "home"
                elif int(lbl) == away_cluster:
                    team_map[int(tid_v)] = "away"
                else:
                    team_map[int(tid_v)] = "other"

            for tid_v, vec in valid_labs:
                if int(tid_v) not in team_map:
                    vw = vec.astype(np.float64) * lab_weights
                    dh = float(np.linalg.norm(vw - home_ctr))
                    da_v = float(np.linalg.norm(vw - away_ctr))
                    if cls_by_tid.get(int(tid_v)) == "referee":
                        # Keep genuine referee unless torso color unambiguously matches a team cluster
                        if min(dh, da_v) <= rescue_thr and abs(dh - da_v) >= 6.0:
                            team_map[int(tid_v)] = "home" if dh < da_v else "away"
                        else:
                            team_map[int(tid_v)] = "referee"
                    else:
                        team_map[int(tid_v)] = "home" if dh <= da_v else "away"

    for tid_k, c_k in cls_by_tid.items():
        if c_k == "referee" and int(tid_k) not in team_map:
            team_map[int(tid_k)] = "referee"

    team_map[int(target_track_id)] = "home"
    return team_map, "home", target_lab


def _extract_uncalibrated_chunk_events(
    *,
    tracks_chunk: pd.DataFrame,
    dets_chunk: pd.DataFrame,
    lab_samples: dict[int, list[np.ndarray]],
    fps: float,
    eff_fps: float,
    chunk_start_s: float,
    chunk_duration_s: float,
    target_track_id: int,
    fallback_target_lab: Optional[np.ndarray] = None,
    frame_homographies: Optional[dict[int, np.ndarray]] = None,
    pitch_df: Optional[pd.DataFrame] = None,
    kin_summary: Optional[dict[str, Any]] = None,
) -> tuple[Optional[RawMatchEvents], list[BallProximityWindow], int, Optional[np.ndarray], int]:
    """Compute scouting events for one chunk using calibrated pitch coordinates when available."""
    if tracks_chunk.empty:
        return None, [], target_track_id, fallback_target_lab, 0

    team_map, target_team, target_lab = _assign_chunk_teams_from_lab(
        lab_samples,
        tracks_chunk,
        target_track_id=target_track_id,
        fallback_target_lab=fallback_target_lab,
    )
    eff_tid = target_track_id
    t_rows = tracks_chunk[tracks_chunk.track_id == eff_tid].sort_values("frame")
    if t_rows.empty:
        return None, [], eff_tid, target_lab, 0

    obs_cnt = len(t_rows)
    active_minutes = max(1e-3, float(obs_cnt) / max(0.5, eff_fps) / 60.0)

    med_h_px = float((tracks_chunk["y2"] - tracks_chunk["y1"]).median()) if not tracks_chunk.empty else 60.0
    prox_thresh_px = max(35.0, 2.0 * med_h_px)

    balls = dets_chunk[dets_chunk.cls == "ball"]
    chunk_timeline = sorted(int(f) for f in tracks_chunk["frame"].unique())
    ball_px, ball_m, ball_state = _track_and_bridge_ball_chunk(
        balls,
        tracks_chunk,
        fps=fps,
        eff_fps=eff_fps,
        med_h_px=med_h_px,
        frame_homographies=frame_homographies,
        all_frames=chunk_timeline,
    )

    pitch_by_f = {int(f): g for f, g in pitch_df.groupby("frame")} if (pitch_df is not None and not pitch_df.empty) else {}
    tracks_by_f = {int(f): g for f, g in tracks_chunk.groupby("frame")}
    raw_owners: list[tuple[int, int, str, float, bool]] = []  # (frame, pid, team, dist, is_metric)
    for f, (bx, by) in sorted(ball_px.items()):
        # Prefer calibrated ground-plane metre proximity (<= 2.2m) when frame has valid homography
        bm = ball_m.get(f)
        pgrp = pitch_by_f.get(f)
        if bm is not None and pgrp is not None and not pgrp.empty:
            px_m = pgrp["x"].to_numpy(dtype=float)
            py_m = pgrp["y"].to_numpy(dtype=float)
            dm = np.hypot(px_m - bm[0], py_m - bm[1])
            im_i = int(np.argmin(dm))
            if dm[im_i] <= 2.2:
                oid = int(pgrp["track_id"].iloc[im_i])
                if team_map.get(oid) != "referee":
                    raw_owners.append((f, oid, team_map.get(oid, "home"), float(dm[im_i]), True))
            continue

        grp = tracks_by_f.get(f)
        if grp is None or grp.empty:
            continue
        cx = ((grp["x1"] + grp["x2"]) / 2.0).to_numpy(dtype=float)
        cy = grp["y2"].to_numpy(dtype=float)
        d = np.hypot(cx - bx, cy - by)
        i_min = int(np.argmin(d))
        if d[i_min] <= prox_thresh_px:
            oid = int(grp["track_id"].iloc[i_min])
            if team_map.get(oid) != "referee":
                raw_owners.append((f, oid, team_map.get(oid, "home"), float(d[i_min]), False))

    # Group consecutive proximity frames into candidate runs and reject Fly-by / Pass-by crossings!
    # A run is confirmed as REAL possession/touch only if:
    #   (a) Sustained control dwell >= 0.24s (min 4 frames at 15fps / 6 frames at 25fps), OR
    #   (b) Occlusion carrier (ball shielded at this player's feet), OR
    #   (c) Genuine touch/deflection (min_dist <= 1.35m or <= 1.15*med_h_px AND ball vector turns >= 25° or speed shifts >= 3.0 m/s / 40%).
    def _ball_vel_vector(f_ref: int, direction: int, use_metric: bool) -> Optional[tuple[float, float]]:
        src = ball_m if (use_metric and len(ball_m) >= 4) else ball_px
        step_min = max(1, int(round(fps * 0.06)))
        step_max = max(3, int(round(fps * 0.28)))
        p0 = src.get(f_ref)
        if p0 is None:
            # Find nearest frame within 2 frames
            near_f = min(src.keys(), key=lambda k: abs(k - f_ref), default=None)
            if near_f is None or abs(near_f - f_ref) > 3:
                return None
            f_ref = near_f
            p0 = src[near_f]
        cands = [
            k for k in src.keys()
            if (step_min <= (k - f_ref) * direction <= step_max)
        ]
        if not cands:
            return None
        f_other = min(cands, key=lambda k: abs(abs(k - f_ref) - max(2, int(round(fps * 0.14)))))
        p1 = src[f_other]
        dt_v = abs(f_other - f_ref) / max(1.0, fps)
        if dt_v <= 1e-3:
            return None
        if direction > 0:
            return ((p1[0] - p0[0]) / dt_v, (p1[1] - p0[1]) / dt_v)
        return ((p0[0] - p1[0]) / dt_v, (p0[1] - p1[1]) / dt_v)

    cand_runs: list[list[tuple[int, int, str, float, bool]]] = []
    for item in raw_owners:
        if not cand_runs:
            cand_runs.append([item])
            continue
        prev_item = cand_runs[-1][-1]
        if item[1] == prev_item[1] and ((item[0] - prev_item[0]) / max(1.0, fps)) <= 0.35:
            cand_runs[-1].append(item)
        else:
            cand_runs.append([item])

    owners: list[tuple[int, int, str, float]] = []
    min_dwell_s = 0.24
    min_dwell_frames = max(3, int(round(min_dwell_s * eff_fps)))
    for run in cand_runs:
        f_s, f_e = run[0][0], run[-1][0]
        dur_s = (f_e - f_s) / max(1.0, fps)
        min_d = min(r[3] for r in run)
        use_m = any(r[4] for r in run)
        has_occ = any(ball_state.get(r[0]) == "occluded_carrier" for r in run)

        confirmed = False
        if has_occ:
            confirmed = True
        elif len(run) >= min_dwell_frames and dur_s >= min_dwell_s:
            # Verify ball is actually moving WITH the player (not a 6+ m/s ground pass rolling past a standing player)
            if use_m and f_s in ball_m and f_e in ball_m and f_s in pitch_by_f and f_e in pitch_by_f:
                ps_g = pitch_by_f[f_s]
                pe_g = pitch_by_f[f_e]
                ps_p = ps_g[ps_g.track_id == run[0][1]]
                pe_p = pe_g[pe_g.track_id == run[0][1]]
                if not ps_p.empty and not pe_p.empty:
                    bvx = (ball_m[f_e][0] - ball_m[f_s][0]) / max(1e-3, dur_s)
                    bvy = (ball_m[f_e][1] - ball_m[f_s][1]) / max(1e-3, dur_s)
                    pvx = (float(pe_p.x.iloc[0]) - float(ps_p.x.iloc[0])) / max(1e-3, dur_s)
                    pvy = (float(pe_p.y.iloc[0]) - float(ps_p.y.iloc[0])) / max(1e-3, dur_s)
                    rel_spd = math.hypot(bvx - pvx, bvy - pvy)
                    if rel_spd <= 4.5 or min_d <= 1.2:
                        confirmed = True
                else:
                    confirmed = True
            else:
                confirmed = True
        if not confirmed:
            # Check for genuine one-touch pass / deflection / tackle impulse
            touch_gate = 1.35 if use_m else max(22.0, 1.15 * med_h_px)
            if min_d <= touch_gate:
                v_in = _ball_vel_vector(f_s, -1, use_m)
                v_out = _ball_vel_vector(f_e, +1, use_m)
                if v_in is not None and v_out is not None:
                    s_in = math.hypot(v_in[0], v_in[1])
                    s_out = math.hypot(v_out[0], v_out[1])
                    min_moving = 1.5 if use_m else 0.9 * med_h_px
                    spd_jump_thresh = 3.0 if use_m else 2.2 * med_h_px
                    if max(s_in, s_out) >= min_moving:
                        cos_a = (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / max(1e-6, s_in * s_out)
                        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
                        spd_diff = abs(s_out - s_in)
                        rel_diff = spd_diff / max(1e-3, max(s_in, s_out))
                        if ang_deg >= 25.0 or (spd_diff >= spd_jump_thresh and rel_diff >= 0.40):
                            confirmed = True
        if confirmed:
            for r in run:
                owners.append((r[0], r[1], r[2], r[3]))

    # Debounce brief 1-frame possession flickers
    for idx_o in range(1, len(owners) - 1):
        f_prev, id_prev, tm_prev, _ = owners[idx_o - 1]
        f_cur, id_cur, _, d_cur = owners[idx_o]
        f_nxt, id_nxt, _, _ = owners[idx_o + 1]
        if id_prev == id_nxt and id_cur != id_prev and ((f_nxt - f_prev) / max(1.0, fps)) <= 0.35:
            owners[idx_o] = (f_cur, id_prev, tm_prev, d_cur)

    passes_total = 0
    passes_key = 0
    team_passes = 0
    shots_total = 0
    shots_on = 0
    team_shots = 0
    dribbles_attempts = 0
    dribbles_success = 0
    tackles_total = 0
    interceptions = 0
    duels_total = 0
    duels_won = 0

    pass_frames: list[int] = []
    shot_frames: list[int] = []

    # Metric ball velocities when calibrated, else filtered pixel bursts
    sorted_ball_f = sorted(ball_px.keys())
    ball_speed_by_f: dict[int, float] = {}
    for k in range(1, len(sorted_ball_f)):
        f0, f1 = sorted_ball_f[k - 1], sorted_ball_f[k]
        dt = max(1e-3, (f1 - f0) / max(1.0, fps))
        if dt <= 0.55:
            dist = math.hypot(ball_px[f1][0] - ball_px[f0][0], ball_px[f1][1] - ball_px[f0][1])
            ball_speed_by_f[f0] = dist / dt

    # Metric calibrated shot detection (14+ m/s toward goal mouth in attacking half)
    calibrated_shot_done = False
    dirs: dict[str, int] = {}
    if len(ball_m) >= 5 and pitch_df is not None and not pitch_df.empty:
        # Infer attacking direction per team prioritizing Goalkeeper anchors (resists high-press inversions)
        dirs = infer_attack_directions_robust(pitch_df, team_map)

        owner_by_f = {f_o: (pid_o, tm_o) for f_o, pid_o, tm_o, _ in owners}
        bm_frames = sorted(ball_m.keys())
        last_shot_t = -999.0
        for idx_b in range(len(bm_frames) - 1):
            f0, f1 = bm_frames[idx_b], bm_frames[idx_b + 1]
            dt = (f1 - f0) / max(1.0, fps)
            if dt <= 0.0 or dt > 0.35:
                continue
            bx0, by0 = ball_m[f0]
            bx1, by1 = ball_m[f1]
            vx, vy = (bx1 - bx0) / dt, (by1 - by0) / dt
            spd_m = math.hypot(vx, vy)
            t_curr = f0 / max(1.0, fps)
            if spd_m < 14.0 or (t_curr - last_shot_t) < 2.0:
                continue
            # Recent ball carrier
            shooter_id, shooter_tm = None, None
            for back in range(0, max(2, int(round(fps * 0.25))) + 1):
                if (f0 - back) in owner_by_f:
                    shooter_id, shooter_tm = owner_by_f[f0 - back]
                    break
            if shooter_id is None or shooter_tm is None:
                continue
            sign = dirs.get(shooter_tm, 1 if vx >= 0 else -1)
            if sign * vx <= 2.5 or sign * bx0 < 12.0:
                continue
            t_goal = (sign * 52.5 - bx0) / vx
            if t_goal <= 0.0:
                continue
            y_goal = abs(by0 + vy * t_goal)
            if y_goal <= 11.5:
                if shooter_tm == target_team:
                    team_shots += 1
                if shooter_id == eff_tid:
                    shots_total += 1
                    if y_goal <= 3.66:
                        shots_on += 1
                    shot_frames.append(f0)
                last_shot_t = t_curr
        calibrated_shot_done = True

    pass_events: list[tuple[int, int, int]] = []  # (f_release, f_receive, receiver_id)
    for i in range(1, len(owners)):
        f0, pid0, tm0, _ = owners[i - 1]
        f1, pid1, tm1, _ = owners[i]
        if (f1 - f0) / max(1.0, fps) > 4.0:
            continue
        if pid0 != pid1:
            if tm0 == tm1:
                if tm0 == target_team:
                    team_passes += 1
                    if pid0 == eff_tid:
                        passes_total += 1
                        pass_frames.append(f0)
                        pass_events.append((f0, f1, pid1))
            else:
                if pid1 == eff_tid:
                    duels_total += 1
                    duels_won += 1
                    if (f1 - f0) / max(1.0, fps) <= 0.45:
                        tackles_total += 1
                    else:
                        interceptions += 1
                elif pid0 == eff_tid:
                    duels_total += 1

    # Detect dribbles (successful & failed vs actual OPPONENTS only) & uncalibrated-fallback shots
    target_runs: list[tuple[int, int]] = []
    run_start: Optional[int] = None
    last_f: Optional[int] = None
    for f, oid, _, _ in owners:
        if oid == eff_tid:
            if run_start is None:
                run_start = f
            last_f = f
        elif run_start is not None:
            if last_f is not None:
                target_runs.append((run_start, last_f))
            run_start = None
    if run_start is not None and last_f is not None:
        target_runs.append((run_start, last_f))

    last_fb_shot_t = -999.0
    for rs, re in target_runs:
        dur = (re - rs) / max(1.0, fps)
        r_start = t_rows[t_rows.frame == rs]
        r_end = t_rows[t_rows.frame == re]
        next_own = next(((f_n, pid_n, tm_n) for f_n, pid_n, tm_n, _ in owners if f_n > re), None)

        # Check calibrated metric dribble first, else pixel fallback — strictly vs OPPONENTS!
        dispossessed_by_opp = bool(
            next_own is not None
            and next_own[1] != eff_tid
            and next_own[2] != target_team
            and ((next_own[0] - re) / max(1.0, fps)) <= 0.45
        )
        pgrp_s = pitch_by_f.get(rs)
        pgrp_e = pitch_by_f.get(re)
        if pgrp_s is not None and pgrp_e is not None:
            ts_m = pgrp_s[pgrp_s.track_id == eff_tid]
            te_m = pgrp_e[pgrp_e.track_id == eff_tid]
            if not ts_m.empty and not te_m.empty and dur >= 0.45:
                disp_m = math.hypot(float(te_m.x.iloc[0] - ts_m.x.iloc[0]), float(te_m.y.iloc[0] - ts_m.y.iloc[0]))
                opp_m = pgrp_e[(pgrp_e.track_id != eff_tid) & (pgrp_e.track_id.map(lambda tid: team_map.get(int(tid), target_team) != target_team))]
                if not opp_m.empty:
                    min_opp_m = float(np.min(np.hypot(opp_m["x"].to_numpy(dtype=float) - float(te_m.x.iloc[0]), opp_m["y"].to_numpy(dtype=float) - float(te_m.y.iloc[0]))))
                    if min_opp_m <= 2.5 and disp_m >= 2.0:
                        dribbles_attempts += 1
                        if not dispossessed_by_opp:
                            dribbles_success += 1
                    elif dispossessed_by_opp and min_opp_m <= 2.5:
                        dribbles_attempts += 1
        elif not r_start.empty and not r_end.empty and dur >= 0.6:
            disp = math.hypot(
                float((r_end.x1.iloc[0] + r_end.x2.iloc[0] - r_start.x1.iloc[0] - r_start.x2.iloc[0]) / 2.0),
                float(r_end.y2.iloc[0] - r_start.y2.iloc[0]),
            )
            if disp >= 0.7 * med_h_px:
                grp_mid = tracks_by_f.get(re)
                if grp_mid is not None and len(grp_mid) >= 2:
                    opp = grp_mid[
                        (grp_mid.track_id != eff_tid)
                        & (grp_mid.track_id.map(lambda tid: team_map.get(int(tid), target_team) != target_team))
                    ]
                    if not opp.empty:
                        p_xy = (float((r_end.x1.iloc[0] + r_end.x2.iloc[0]) / 2.0), float(r_end.y2.iloc[0]))
                        ocx = ((opp["x1"] + opp["x2"]) / 2.0).to_numpy(dtype=float)
                        ocy = opp["y2"].to_numpy(dtype=float)
                        if float(np.min(np.hypot(ocx - p_xy[0], ocy - p_xy[1]))) <= prox_thresh_px * 1.15:
                            dribbles_attempts += 1
                            if not dispossessed_by_opp:
                                dribbles_success += 1
        # Uncalibrated fallback shot rule: require >= 7.5 * med_h_px/s, >= 3.0s cooldown, AND NOT immediately caught by teammate
        if not calibrated_shot_done:
            t_end = re / max(1.0, fps)
            if ball_speed_by_f.get(re, 0.0) >= 7.5 * med_h_px and (t_end - last_fb_shot_t) >= 3.0:
                is_teammate_pass = bool(
                    next_own is not None
                    and next_own[1] != eff_tid
                    and next_own[2] == target_team
                    and ((next_own[0] - re) / max(1.0, fps)) <= 1.8
                )
                if not is_teammate_pass:
                    shots_total += 1
                    team_shots += 1
                    shot_frames.append(re)
                    last_fb_shot_t = t_end

    # Key pass: completed pass followed by shot within 4s OR received inside opponent penalty box (calibrated)
    atk_sign = dirs.get(target_team, 1)
    for pf, rf, recv_id in pass_events:
        followed_by_shot = any(0.0 < ((sf - pf) / max(1.0, fps)) <= 4.0 for sf in shot_frames)
        in_opp_box = False
        if not followed_by_shot:
            pgrp_r = pitch_by_f.get(rf)
            if pgrp_r is not None:
                rm = pgrp_r[pgrp_r.track_id == recv_id]
                if not rm.empty:
                    rx, ry = float(rm.x.iloc[0]), float(rm.y.iloc[0])
                    if (atk_sign * rx) >= 36.0 and abs(ry) <= 20.16:
                        in_opp_box = True
        if followed_by_shot or in_opp_box:
            passes_key += 1

    # Ball proximity windows mapped cleanly to global video seconds (prefer calibrated metres!)
    near_list: list[tuple[int, float, float]] = []  # (frame, time_sec, dist_m)
    for r in t_rows.itertuples(index=False):
        fr = int(r.frame)
        bm = ball_m.get(fr)
        pgrp = pitch_by_f.get(fr)
        if bm is not None and pgrp is not None:
            tm_r = pgrp[pgrp.track_id == eff_tid]
            if not tm_r.empty:
                d_m = math.hypot(float(tm_r.x.iloc[0]) - bm[0], float(tm_r.y.iloc[0]) - bm[1])
                if d_m <= 3.5:
                    near_list.append((fr, float(fr / max(1.0, fps)), d_m))
                continue
        bxy = ball_px.get(fr)
        if bxy is None:
            continue
        px, py = float((r.x1 + r.x2) / 2.0), float(r.y2)
        d_px = math.hypot(px - bxy[0], py - bxy[1])
        if d_px <= prox_thresh_px * 1.4:
            near_list.append((fr, float(fr / max(1.0, fps)), d_px / max(med_h_px, 1.0) * 1.78))

    windows: list[BallProximityWindow] = []
    if near_list:
        st_f, st_t, min_d, trig_f = near_list[0][0], near_list[0][1], near_list[0][2], near_list[0][0]
        en_t = st_t
        for f, t, d in near_list[1:]:
            if (t - en_t) <= 1.2:
                en_t = t
                if d < min_d:
                    min_d = d
                    trig_f = f
            else:
                windows.append(BallProximityWindow(start_sec=round(max(chunk_start_s, st_t - 0.8), 2), end_sec=round(min(chunk_start_s + chunk_duration_s, en_t + 0.8), 2), min_distance_m=round(min_d, 2), trigger_frame=trig_f))
                st_f, st_t, en_t, min_d, trig_f = f, t, t, d, f
        windows.append(BallProximityWindow(start_sec=round(max(chunk_start_s, st_t - 0.8), 2), end_sec=round(min(chunk_start_s + chunk_duration_s, en_t + 0.8), 2), min_distance_m=round(min_d, 2), trigger_frame=trig_f))

    top_spd_kmh = round(min(43.2, float(kin_summary.get("top_speed_mps", 0.0)) * 3.6), 2) if kin_summary and kin_summary.get("valid_speed_samples", 0) >= 3 else 0.0
    dist90_km = round(min(25.0, (float(kin_summary.get("distance_m", 0.0)) / 1000.0) * (90.0 / active_minutes)), 2) if kin_summary and kin_summary.get("valid_speed_samples", 0) >= 3 else 0.0
    sprint90 = round(min(180.0, float(kin_summary.get("sprint_count", 0)) * (90.0 / active_minutes)), 2) if kin_summary and kin_summary.get("valid_speed_samples", 0) >= 3 else 0.0

    chunk_raw = RawMatchEvents(
        minutes_played=round(active_minutes, 6),
        passes_total=passes_total,
        passes_key=passes_key,
        shots_total=shots_total,
        shots_on=shots_on,
        team_shots=max(team_shots, shots_total),
        team_passes=max(team_passes, passes_total),
        dribbles_attempts=dribbles_attempts,
        dribbles_success=dribbles_success,
        tackles_total=tackles_total,
        tackles_interceptions=interceptions,
        duels_total=duels_total,
        duels_won=duels_won,
        top_speed_kmh=top_spd_kmh,
        distance_per90_km=dist90_km,
        sprint_count_per90=sprint90,
    )
    return chunk_raw, windows, eff_tid, target_lab, obs_cnt


def _catmull_rom(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    """Evaluates a clamped Catmull-Rom spline segment between p1 and p2 at t in [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    val = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    # Clamp strictly within slightly padded endpoints to prevent curve overshoot
    lo, hi = min(p1, p2), max(p1, p2)
    pad = max(0.35, 0.18 * (hi - lo))
    return float(max(lo - pad, min(hi + pad, val)))


def interpolate_global_ball_spline(
    ball_m: dict[int, tuple[float, float]],
    timeline: list[int],
    *,
    fps: float,
    max_gap_s: float = 0.50,
) -> dict[int, tuple[float, float]]:
    """Global post-chunk Catmull-Rom spline bridge strictly clamped to pitch bounds (<= 0.50s default)."""
    if not ball_m:
        return {}
    out: dict[int, tuple[float, float]] = dict(ball_m)
    keys = sorted(out.keys())
    tl = sorted(set(int(f) for f in timeline))
    if len(keys) < 2 or not tl:
        return out

    for i in range(len(keys) - 1):
        fa, fb = keys[i], keys[i + 1]
        if fb - fa <= 1:
            continue
        gap_s = (fb - fa) / max(1.0, fps)
        if gap_s > max_gap_s:
            continue
        xa, ya = out[fa]
        xb, yb = out[fb]
        if math.hypot(xb - xa, yb - ya) > (34.0 * gap_s + 1.5):
            continue
        # Neighbor control points (use endpoint reflection when near boundary or large neighbor gap)
        if i > 0 and (fa - keys[i - 1]) / max(1.0, fps) <= 1.2:
            x0, y0 = out[keys[i - 1]]
        else:
            x0, y0 = xa, ya
        if i + 2 < len(keys) and (keys[i + 2] - fb) / max(1.0, fps) <= 1.2:
            x3, y3 = out[keys[i + 2]]
        else:
            x3, y3 = xb, yb

        span = float(fb - fa)
        for gf in tl:
            if fa < gf < fb and gf not in out:
                t = float(gf - fa) / span
                xm = max(-STRICT_BALL_HALF_LENGTH_M, min(STRICT_BALL_HALF_LENGTH_M, _catmull_rom(x0, xa, xb, x3, t)))
                ym = max(-STRICT_BALL_HALF_WIDTH_M, min(STRICT_BALL_HALF_WIDTH_M, _catmull_rom(y0, ya, yb, y3, t)))
                out[gf] = (xm, ym)
    return dict(sorted(out.items()))


def extract_pass_chains(
    pitch_df: pd.DataFrame,
    ball_m: dict[int, tuple[float, float]],
    team_map: dict[int, str],
    *,
    fps: float,
    eff_fps: float,
    min_dwell_s: float = 0.24,
) -> tuple[list[dict[str, Any]], dict[int, tuple[int, str]]]:
    """Build global possession ownership & numbered attack buildup chains (pass / carry / shot).

    Returns:
      - pass_chains: list of serialized chain dicts ready for 2D overlay, static attack map & JSON report
      - owner_by_f: dict[frame] -> (track_id, team) for confirmed ownership frames
    """
    if pitch_df is None or pitch_df.empty or not ball_m:
        return [], {}

    p_by_f: dict[int, pd.DataFrame] = {int(f): g for f, g in pitch_df.groupby("frame")}
    own_frames = sorted(set(p_by_f.keys()) & set(ball_m.keys()))
    if not own_frames:
        return [], {}

    # 1. Raw closest outfield player within 2.3m (exclude referees)
    raw_owners: list[tuple[int, int, str, float, float, float]] = []  # (f, tid, team, xm, ym, dist_m)
    for f in own_frames:
        grp = p_by_f[f]
        cand = grp[grp["track_id"].map(lambda t: team_map.get(int(t), "other") in ("home", "away"))]
        if cand.empty:
            continue
        bx, by = ball_m[f]
        xs = cand["x"].to_numpy(dtype=np.float64)
        ys = cand["y"].to_numpy(dtype=np.float64)
        dm = np.hypot(xs - bx, ys - by)
        i_min = int(np.argmin(dm))
        if float(dm[i_min]) <= 2.35:
            tid = int(cand["track_id"].iloc[i_min])
            tm = team_map.get(tid, "home")
            raw_owners.append((f, tid, tm, float(xs[i_min]), float(ys[i_min]), float(dm[i_min])))

    if not raw_owners:
        return [], {}

    # 2. Confirm ownership only when held >= min_dwell_s (0.24s) OR sharp one-touch pass deflection
    min_dwell_f = max(3, int(round(min_dwell_s * max(1.0, eff_fps))))
    max_run_gap_f = max(3, int(round(0.35 * max(1.0, fps))))
    runs: list[list[tuple[int, int, str, float, float, float]]] = []
    cur_run: list[tuple[int, int, str, float, float, float]] = [raw_owners[0]]
    for item in raw_owners[1:]:
        if item[1] == cur_run[-1][1] and (item[0] - cur_run[-1][0]) <= max_run_gap_f:
            cur_run.append(item)
        else:
            runs.append(cur_run)
            cur_run = [item]
    runs.append(cur_run)

    confirmed_runs: list[dict[str, Any]] = []
    owner_by_f: dict[int, tuple[int, str]] = {}
    for run in runs:
        dur_s = (run[-1][0] - run[0][0]) / max(1.0, fps)
        if len(run) >= min_dwell_f and dur_s >= (min_dwell_s * 0.85):
            for r in run:
                owner_by_f[r[0]] = (r[1], r[2])
            confirmed_runs.append({
                "tid": run[0][1],
                "team": run[0][2],
                "f_start": run[0][0],
                "f_end": run[-1][0],
                "xy_start": (run[0][3], run[0][4]),
                "xy_end": (run[-1][3], run[-1][4]),
            })

    if not confirmed_runs:
        return [], owner_by_f

    # 3. Merge consecutive runs by the exact same player (brief blip <= 0.9s)
    merged: list[dict[str, Any]] = [confirmed_runs[0]]
    for cr in confirmed_runs[1:]:
        prev = merged[-1]
        if cr["tid"] == prev["tid"] and ((cr["f_start"] - prev["f_end"]) / max(1.0, fps)) <= 0.9:
            prev["f_end"] = cr["f_end"]
            prev["xy_end"] = cr["xy_end"]
        else:
            merged.append(cr)

    # Infer attacking direction per team prioritizing Goalkeeper anchors (+1 -> +X, -1 -> -X)
    atk_dir: dict[str, int] = infer_attack_directions_robust(pitch_df, team_map)

    # Helper: detect fast ball strike toward goal after a run ends (shot segment)
    bm_sorted = sorted(ball_m.keys())

    def _detect_shot_after(f_end: int, team: str, xy_end: tuple[float, float]) -> Optional[tuple[int, tuple[float, float], float]]:
        sign = atk_dir.get(team, 1)
        if sign * xy_end[0] < 18.0:
            return None
        for idx_b in range(len(bm_sorted) - 1):
            f0, f1 = bm_sorted[idx_b], bm_sorted[idx_b + 1]
            if f0 < f_end or f1 <= f_end or (f0 - f_end) / max(1.0, fps) > 0.7:
                continue
            dt = (f1 - f0) / max(1.0, fps)
            if dt <= 0.0 or dt > 0.45:
                continue
            bx0, by0 = ball_m[f0]
            bx1, by1 = ball_m[f1]
            vx, vy = (bx1 - bx0) / dt, (by1 - by0) / dt
            if math.hypot(vx, vy) >= 14.0 and sign * vx > 3.0:
                t_g = (sign * 52.5 - bx0) / vx
                if t_g > 0.0:
                    yg = by0 + vy * t_g
                    if abs(yg) <= 6.2:
                        end_pt = (float(sign * 52.5), float(max(-5.5, min(5.5, yg))))
                        return f1, end_pt, math.hypot(end_pt[0] - xy_end[0], end_pt[1] - xy_end[1])
        return None

    # 4. Build Attack Buildup Chains (pass -> solid, carry >= 2.8m -> dotted, shot -> dashed)
    chains: list[dict[str, Any]] = []
    cur_chain: Optional[dict[str, Any]] = None

    def _flush_chain(ended_by: str, f_end_c: int) -> None:
        nonlocal cur_chain
        if cur_chain is None:
            return
        passes_n = sum(1 for s in cur_chain["segments"] if s["type"] == "pass")
        has_shot = any(s["type"] == "shot" for s in cur_chain["segments"])
        if passes_n >= 1 or has_shot:
            cur_chain["ended_by"] = ended_by
            cur_chain["end_frame"] = int(f_end_c)
            cur_chain["end_sec"] = round(f_end_c / max(1.0, fps), 2)
            cur_chain["passes_count"] = passes_n
            cur_chain["total_distance_m"] = round(sum(float(s["length_m"]) for s in cur_chain["segments"]), 1)
            sign_c = atk_dir.get(cur_chain["team"], 1)
            sx0 = cur_chain["segments"][0]["from_xy_m"][0]
            ex0 = cur_chain["segments"][-1]["to_xy_m"][0]
            cur_chain["progressive_distance_m"] = round(float(sign_c * (ex0 - sx0)), 1)
            chains.append(cur_chain)
        cur_chain = None

    for idx_r, r in enumerate(merged):
        if cur_chain is None:
            cur_chain = {
                "chain_id": len(chains) + 1,
                "team": r["team"],
                "start_frame": int(r["f_start"]),
                "end_frame": int(r["f_end"]),
                "start_sec": round(r["f_start"] / max(1.0, fps), 2),
                "end_sec": round(r["f_end"] / max(1.0, fps), 2),
                "ended_by": "end_of_clip",
                "passes_count": 0,
                "total_distance_m": 0.0,
                "progressive_distance_m": 0.0,
                "segments": [],
            }
        # Carry / run with the ball (>= 2.8m)
        carry_len = math.hypot(r["xy_end"][0] - r["xy_start"][0], r["xy_end"][1] - r["xy_start"][1])
        if carry_len >= 2.8:
            cur_chain["segments"].append({
                "seq": None,
                "type": "carry",
                "frame_start": int(r["f_start"]),
                "frame_end": int(r["f_end"]),
                "from_tid": int(r["tid"]),
                "to_tid": int(r["tid"]),
                "from_xy_m": [round(r["xy_start"][0], 2), round(r["xy_start"][1], 2)],
                "to_xy_m": [round(r["xy_end"][0], 2), round(r["xy_end"][1], 2)],
                "length_m": round(carry_len, 1),
            })

        # Check transition to next confirmed run
        nxt = merged[idx_r + 1] if (idx_r + 1) < len(merged) else None
        shot_hit = _detect_shot_after(r["f_end"], r["team"], r["xy_end"])
        if shot_hit is not None and (nxt is None or nxt["f_start"] >= shot_hit[0] - 2):
            cur_chain["segments"].append({
                "seq": None,
                "type": "shot",
                "frame_start": int(r["f_end"]),
                "frame_end": int(shot_hit[0]),
                "from_tid": int(r["tid"]),
                "to_tid": None,
                "from_xy_m": [round(r["xy_end"][0], 2), round(r["xy_end"][1], 2)],
                "to_xy_m": [round(shot_hit[1][0], 2), round(shot_hit[1][1], 2)],
                "length_m": round(shot_hit[2], 1),
            })
            _flush_chain("shot", shot_hit[0])
            continue

        if nxt is None:
            _flush_chain("end_of_clip", r["f_end"])
            break

        gap_s = (nxt["f_start"] - r["f_end"]) / max(1.0, fps)
        if gap_s > 4.2:
            _flush_chain("end_of_clip", r["f_end"])
            continue

        if nxt["team"] == r["team"]:
            p_len = math.hypot(nxt["xy_start"][0] - r["xy_end"][0], nxt["xy_start"][1] - r["xy_end"][1])
            if p_len >= 1.5:
                seq_num = sum(1 for s in cur_chain["segments"] if s["type"] == "pass") + 1
                cur_chain["segments"].append({
                    "seq": seq_num,
                    "type": "pass",
                    "frame_start": int(r["f_end"]),
                    "frame_end": int(nxt["f_start"]),
                    "from_tid": int(r["tid"]),
                    "to_tid": int(nxt["tid"]),
                    "from_xy_m": [round(r["xy_end"][0], 2), round(r["xy_end"][1], 2)],
                    "to_xy_m": [round(nxt["xy_start"][0], 2), round(nxt["xy_start"][1], 2)],
                    "length_m": round(p_len, 1),
                })
        else:
            _flush_chain("turnover", r["f_end"])

    # Re-index chain_ids cleanly
    for idx_c, ch in enumerate(chains):
        ch["chain_id"] = idx_c + 1

    return chains, owner_by_f


def extract_global_player_events(
    *,
    combined_tracks: pd.DataFrame,
    combined_pitch: Optional[pd.DataFrame],
    ball_px: dict[int, tuple[float, float]],
    ball_m: dict[int, tuple[float, float]],
    ball_state: dict[int, str],
    team_map: dict[int, str],
    target_track_id: int,
    fps: float,
    eff_fps: float,
    duration_sec: float,
) -> tuple[Optional[RawMatchEvents], list[BallProximityWindow]]:
    """Extract target player events across the ENTIRE stitched timeline (zero chunk-boundary drops)."""
    if combined_tracks is None or combined_tracks.empty:
        return None, []
    t_rows = combined_tracks[combined_tracks["track_id"] == int(target_track_id)].sort_values("frame")
    if t_rows.empty:
        return None, []

    eff_tid = int(target_track_id)
    target_team = team_map.get(eff_tid, "home")
    obs_cnt = len(t_rows)
    active_minutes = max(1e-3, float(obs_cnt) / max(0.5, eff_fps) / 60.0)
    med_h_px = float((combined_tracks["y2"] - combined_tracks["y1"]).median()) if not combined_tracks.empty else 60.0
    prox_thresh_px = max(35.0, 2.0 * med_h_px)

    pitch_df = combined_pitch if (combined_pitch is not None and not combined_pitch.empty) else None
    pitch_by_f = {int(f): g for f, g in pitch_df.groupby("frame")} if pitch_df is not None else {}
    tracks_by_f = {int(f): g for f, g in combined_tracks.groupby("frame")}

    # 1. Raw closest outfield player per frame (prefer calibrated pitch metres)
    raw_owners: list[tuple[int, int, str, float, bool]] = []
    for f, (bx, by) in sorted(ball_px.items()):
        bm = ball_m.get(f)
        pgrp = pitch_by_f.get(f)
        if bm is not None and pgrp is not None and not pgrp.empty:
            dm = np.hypot(pgrp["x"].to_numpy(dtype=float) - bm[0], pgrp["y"].to_numpy(dtype=float) - bm[1])
            im_i = int(np.argmin(dm))
            if dm[im_i] <= 2.2:
                oid = int(pgrp["track_id"].iloc[im_i])
                if team_map.get(oid) != "referee":
                    raw_owners.append((f, oid, team_map.get(oid, "home"), float(dm[im_i]), True))
            continue
        grp = tracks_by_f.get(f)
        if grp is None or grp.empty:
            continue
        cx = ((grp["x1"] + grp["x2"]) * 0.5).to_numpy(dtype=float)
        cy = grp["y2"].to_numpy(dtype=float)
        d = np.hypot(cx - bx, cy - by)
        i_min = int(np.argmin(d))
        if d[i_min] <= prox_thresh_px:
            oid = int(grp["track_id"].iloc[i_min])
            if team_map.get(oid) != "referee":
                raw_owners.append((f, oid, team_map.get(oid, "home"), float(d[i_min]), False))

    def _ball_vel_vector(f_ref: int, direction: int, use_metric: bool) -> Optional[tuple[float, float]]:
        src = ball_m if (use_metric and len(ball_m) >= 4) else ball_px
        step_min = max(1, int(round(fps * 0.06)))
        step_max = max(3, int(round(fps * 0.28)))
        p0 = src.get(f_ref)
        if p0 is None:
            near_f = min(src.keys(), key=lambda k: abs(k - f_ref), default=None)
            if near_f is None or abs(near_f - f_ref) > 3:
                return None
            f_ref = near_f
            p0 = src[near_f]
        cands = [k for k in src.keys() if (step_min <= (k - f_ref) * direction <= step_max)]
        if not cands:
            return None
        f_other = min(cands, key=lambda k: abs(abs(k - f_ref) - max(2, int(round(fps * 0.14)))))
        p1 = src[f_other]
        dt_v = abs(f_other - f_ref) / max(1.0, fps)
        if dt_v <= 1e-3:
            return None
        return ((p1[0] - p0[0]) / dt_v, (p1[1] - p0[1]) / dt_v) if direction > 0 else ((p0[0] - p1[0]) / dt_v, (p0[1] - p1[1]) / dt_v)

    cand_runs: list[list[tuple[int, int, str, float, bool]]] = []
    for item in raw_owners:
        if cand_runs and item[1] == cand_runs[-1][-1][1] and ((item[0] - cand_runs[-1][-1][0]) / max(1.0, fps)) <= 0.35:
            cand_runs[-1].append(item)
        else:
            cand_runs.append([item])

    owners: list[tuple[int, int, str, float]] = []
    min_dwell_s = 0.24
    min_dwell_frames = max(3, int(round(min_dwell_s * eff_fps)))
    for run in cand_runs:
        f_s, f_e = run[0][0], run[-1][0]
        dur_s = (f_e - f_s) / max(1.0, fps)
        min_d = min(r[3] for r in run)
        use_m = any(r[4] for r in run)
        has_occ = any(ball_state.get(r[0]) == "occluded_carrier" for r in run)
        confirmed = False
        if has_occ:
            confirmed = True
        elif len(run) >= min_dwell_frames and dur_s >= min_dwell_s:
            if use_m and f_s in ball_m and f_e in ball_m and f_s in pitch_by_f and f_e in pitch_by_f:
                ps_p = pitch_by_f[f_s][pitch_by_f[f_s].track_id == run[0][1]]
                pe_p = pitch_by_f[f_e][pitch_by_f[f_e].track_id == run[0][1]]
                if not ps_p.empty and not pe_p.empty:
                    rel_spd = math.hypot(
                        (ball_m[f_e][0] - ball_m[f_s][0] - (float(pe_p.x.iloc[0]) - float(ps_p.x.iloc[0]))) / max(1e-3, dur_s),
                        (ball_m[f_e][1] - ball_m[f_s][1] - (float(pe_p.y.iloc[0]) - float(ps_p.y.iloc[0]))) / max(1e-3, dur_s),
                    )
                    if rel_spd <= 4.5 or min_d <= 1.2:
                        confirmed = True
                else:
                    confirmed = True
            else:
                confirmed = True
        if not confirmed and min_d <= (1.35 if use_m else max(22.0, 1.15 * med_h_px)):
            v_in = _ball_vel_vector(f_s, -1, use_m)
            v_out = _ball_vel_vector(f_e, +1, use_m)
            if v_in is not None and v_out is not None:
                s_in, s_out = math.hypot(*v_in), math.hypot(*v_out)
                if max(s_in, s_out) >= (1.5 if use_m else 0.9 * med_h_px):
                    cos_a = (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / max(1e-6, s_in * s_out)
                    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
                    spd_diff = abs(s_out - s_in)
                    if ang_deg >= 25.0 or (spd_diff >= (3.0 if use_m else 2.2 * med_h_px) and (spd_diff / max(1e-3, max(s_in, s_out))) >= 0.40):
                        confirmed = True
        if confirmed:
            for r in run:
                owners.append((r[0], r[1], r[2], r[3]))

    for idx_o in range(1, len(owners) - 1):
        if owners[idx_o - 1][1] == owners[idx_o + 1][1] and owners[idx_o][1] != owners[idx_o - 1][1]:
            if ((owners[idx_o + 1][0] - owners[idx_o - 1][0]) / max(1.0, fps)) <= 0.35:
                owners[idx_o] = (owners[idx_o][0], owners[idx_o - 1][1], owners[idx_o - 1][2], owners[idx_o][3])

    passes_total = passes_key = team_passes = shots_total = shots_on = team_shots = 0
    dribbles_attempts = dribbles_success = tackles_total = interceptions = duels_total = duels_won = 0
    pass_events: list[tuple[int, int, int]] = []
    shot_frames: list[int] = []

    dirs = infer_attack_directions_robust(pitch_df, team_map) if pitch_df is not None else {"home": 1, "away": -1}
    if len(ball_m) >= 5 and pitch_df is not None:
        owner_by_f = {f_o: (pid_o, tm_o) for f_o, pid_o, tm_o, _ in owners}
        bm_frames = sorted(ball_m.keys())
        last_shot_t = -999.0
        for idx_b in range(len(bm_frames) - 1):
            f0, f1 = bm_frames[idx_b], bm_frames[idx_b + 1]
            dt = (f1 - f0) / max(1.0, fps)
            if dt <= 0.0 or dt > 0.35:
                continue
            bx0, by0 = ball_m[f0]
            bx1, by1 = ball_m[f1]
            vx, vy = (bx1 - bx0) / dt, (by1 - by0) / dt
            if math.hypot(vx, vy) < 14.0 or (f0 / max(1.0, fps) - last_shot_t) < 2.0:
                continue
            shooter_id, shooter_tm = None, None
            for back in range(0, max(2, int(round(fps * 0.25))) + 1):
                if (f0 - back) in owner_by_f:
                    shooter_id, shooter_tm = owner_by_f[f0 - back]
                    break
            if shooter_id is None or shooter_tm is None:
                continue
            sign = dirs.get(shooter_tm, 1 if vx >= 0 else -1)
            if sign * vx <= 2.5 or sign * bx0 < 12.0:
                continue
            t_goal = (sign * 52.5 - bx0) / vx
            if t_goal <= 0.0:
                continue
            y_goal = abs(by0 + vy * t_goal)
            if y_goal <= 11.5:
                if shooter_tm == target_team:
                    team_shots += 1
                if shooter_id == eff_tid:
                    shots_total += 1
                    if y_goal <= 3.66:
                        shots_on += 1
                    shot_frames.append(f0)
                last_shot_t = f0 / max(1.0, fps)

    for i in range(1, len(owners)):
        f0, pid0, tm0, _ = owners[i - 1]
        f1, pid1, tm1, _ = owners[i]
        if (f1 - f0) / max(1.0, fps) > 4.0 or pid0 == pid1:
            continue
        if tm0 == tm1:
            if tm0 == target_team:
                team_passes += 1
                if pid0 == eff_tid:
                    passes_total += 1
                    pass_events.append((f0, f1, pid1))
        else:
            if pid1 == eff_tid:
                duels_total += 1
                duels_won += 1
                if (f1 - f0) / max(1.0, fps) <= 0.45:
                    tackles_total += 1
                else:
                    interceptions += 1
            elif pid0 == eff_tid:
                duels_total += 1

    # Dribbles vs actual opponents on global timeline
    target_runs: list[tuple[int, int]] = []
    rs_cur: Optional[int] = None
    last_f: Optional[int] = None
    for f, oid, _, _ in owners:
        if oid == eff_tid:
            if rs_cur is None:
                rs_cur = f
            last_f = f
        elif rs_cur is not None and last_f is not None:
            target_runs.append((rs_cur, last_f))
            rs_cur = None
    if rs_cur is not None and last_f is not None:
        target_runs.append((rs_cur, last_f))

    for rs, re in target_runs:
        dur = (re - rs) / max(1.0, fps)
        next_own = next(((fn, pidn, tmn) for fn, pidn, tmn, _ in owners if fn > re), None)
        dispossessed = bool(next_own is not None and next_own[1] != eff_tid and next_own[2] != target_team and ((next_own[0] - re) / max(1.0, fps)) <= 0.45)
        pgrp_s = pitch_by_f.get(rs)
        pgrp_e = pitch_by_f.get(re)
        if pgrp_s is not None and pgrp_e is not None and dur >= 0.45:
            ts_m = pgrp_s[pgrp_s.track_id == eff_tid]
            te_m = pgrp_e[pgrp_e.track_id == eff_tid]
            if not ts_m.empty and not te_m.empty:
                disp_m = math.hypot(float(te_m.x.iloc[0] - ts_m.x.iloc[0]), float(te_m.y.iloc[0] - ts_m.y.iloc[0]))
                opp_m = pgrp_e[(pgrp_e.track_id != eff_tid) & (pgrp_e.track_id.map(lambda tid: team_map.get(int(tid), target_team) != target_team))]
                if not opp_m.empty:
                    min_opp = float(np.min(np.hypot(opp_m["x"].to_numpy(dtype=float) - float(te_m.x.iloc[0]), opp_m["y"].to_numpy(dtype=float) - float(te_m.y.iloc[0]))))
                    if min_opp <= 2.5 and disp_m >= 2.0:
                        dribbles_attempts += 1
                        if not dispossessed:
                            dribbles_success += 1
                    elif dispossessed and min_opp <= 2.5:
                        dribbles_attempts += 1

    atk_sign = dirs.get(target_team, 1)
    for pf, rf, recv_id in pass_events:
        followed_by_shot = any(0.0 < ((sf - pf) / max(1.0, fps)) <= 4.0 for sf in shot_frames)
        in_opp_box = False
        if not followed_by_shot and rf in pitch_by_f:
            rm = pitch_by_f[rf][pitch_by_f[rf].track_id == recv_id]
            if not rm.empty and (atk_sign * float(rm.x.iloc[0])) >= 36.0 and abs(float(rm.y.iloc[0])) <= 20.16:
                in_opp_box = True
        if followed_by_shot or in_opp_box:
            passes_key += 1

    near_list: list[tuple[int, float, float]] = []
    for r in t_rows.itertuples(index=False):
        fr = int(r.frame)
        bm = ball_m.get(fr)
        pgrp = pitch_by_f.get(fr)
        if bm is not None and pgrp is not None:
            tm_r = pgrp[pgrp.track_id == eff_tid]
            if not tm_r.empty:
                d_m = math.hypot(float(tm_r.x.iloc[0]) - bm[0], float(tm_r.y.iloc[0]) - bm[1])
                if d_m <= 3.5:
                    near_list.append((fr, float(fr / max(1.0, fps)), d_m))
                continue
        bxy = ball_px.get(fr)
        if bxy is not None:
            d_px = math.hypot(float((r.x1 + r.x2) * 0.5) - bxy[0], float(r.y2) - bxy[1])
            if d_px <= prox_thresh_px * 1.4:
                near_list.append((fr, float(fr / max(1.0, fps)), d_px / max(med_h_px, 1.0) * 1.78))

    windows: list[BallProximityWindow] = []
    if near_list:
        st_f, st_t, min_d, trig_f = near_list[0][0], near_list[0][1], near_list[0][2], near_list[0][0]
        en_t = st_t
        for f, t, d in near_list[1:]:
            if (t - en_t) <= 1.2:
                en_t = t
                if d < min_d:
                    min_d, trig_f = d, f
            else:
                windows.append(BallProximityWindow(start_sec=round(max(0.0, st_t - 0.8), 2), end_sec=round(min(duration_sec, en_t + 0.8), 2), min_distance_m=round(min_d, 2), trigger_frame=trig_f))
                st_f, st_t, en_t, min_d, trig_f = f, t, t, d, f
        windows.append(BallProximityWindow(start_sec=round(max(0.0, st_t - 0.8), 2), end_sec=round(min(duration_sec, en_t + 0.8), 2), min_distance_m=round(min_d, 2), trigger_frame=trig_f))

    return (
        RawMatchEvents(
            minutes_played=round(active_minutes, 6),
            passes_total=passes_total,
            passes_key=passes_key,
            shots_total=shots_total,
            shots_on=shots_on,
            team_shots=max(team_shots, shots_total),
            team_passes=max(team_passes, passes_total),
            dribbles_attempts=dribbles_attempts,
            dribbles_success=dribbles_success,
            tackles_total=tackles_total,
            tackles_interceptions=interceptions,
            duels_total=duels_total,
            duels_won=duels_won,
        ),
        windows,
    )
