"""2D Tactical Pitch Replay & Side-by-Side Broadcast Composer (OpenCV + NumPy + NVENC H.264).

Renders anti-aliased 105m x 68m tactical replays with:
  1. Voronoi Space Control (nearest-player territory & live Home/Away %)
  2. Defensive Lines (back-line height from each team's own goal line in metres)
  3. Team Shape & Convex Hull (width x length and hull area in m^2)
  4. Target Player Trails, Speed Labels (km/h) & Sprint Highlights (>= 25.2 km/h amber)
  5. Optional synchronized Side-by-Side Broadcast + 2D Tactical H.264 MP4 export
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

from .video_io import _FastH264Writer, _transcode_h264

logger = logging.getLogger(__name__)

SPRINT_SPEED_KMH = 25.2  # 7.0 m/s
MAX_VALID_SPEED_MPS = 10.5  # 37.8 km/h physiological ceiling

# BGR colour palette (matches New Galacticos tactical dark theme)
BG_OUTER_BGR = (24, 19, 13)
HUD_BG_BGR = (34, 26, 17)
PITCH_DARK_BGR = (38, 62, 22)
PITCH_LIGHT_BGR = (44, 71, 26)
LINE_WHITE_BGR = (210, 225, 215)
HOME_BGR = (248, 189, 56)     # Cyan-blue (#38BDF8)
AWAY_BGR = (94, 63, 244)      # Coral-red (#F43F5E)
REF_BGR = (80, 215, 245)      # Warm yellow
TARGET_BGR = (77, 255, 200)   # Signature Lime (#C8FF4D)
SPRINT_BGR = (11, 158, 245)   # Amber (#F59E0B)
BALL_BGR = (245, 248, 252)


class _PitchCanvasGeom:
    """Coordinate mapper between centre-origin pitch metres ([-L/2, L/2] x [-W/2, W/2]) and pixels."""

    def __init__(self, width: int = 1200, height: int = 800, hud_h: int = 64, pad: int = 44, pitch_l: float = 105.0, pitch_w: float = 68.0):
        self.width = width if width % 2 == 0 else width + 1
        self.height = height if height % 2 == 0 else height + 1
        self.hud_h = hud_h
        self.pad = pad
        self.pitch_l = pitch_l
        self.pitch_w = pitch_w

        avail_w = self.width - 2 * pad
        avail_h = self.height - hud_h - 2 * pad
        self.scale = min(avail_w / pitch_l, avail_h / pitch_w)
        self.pw_px = int(round(pitch_l * self.scale))
        self.ph_px = int(round(pitch_w * self.scale))
        self.x0 = (self.width - self.pw_px) // 2
        self.y0 = hud_h + (self.height - hud_h - self.ph_px) // 2

    def m2px(self, x_m: float, y_m: float) -> tuple[int, int]:
        # Standard pitch_replay & Roboflow 32-keypoint convention:
        #   x = -L/2 (left) .. +L/2 (right)
        #   y = -W/2 (far touchline = TOP of broadcast) .. +W/2 (near touchline = BOTTOM of broadcast)
        px = int(round(self.x0 + (x_m + self.pitch_l * 0.5) * self.scale))
        py = int(round(self.y0 + (y_m + self.pitch_w * 0.5) * self.scale))
        return px, py


def _build_base_pitch(g: _PitchCanvasGeom) -> np.ndarray:
    """Pre-render crisp striped 105m x 68m UEFA pitch template once."""
    canvas = np.full((g.height, g.width, 3), BG_OUTER_BGR, dtype=np.uint8)
    # Top HUD bar background
    cv2.rectangle(canvas, (0, 0), (g.width, g.hud_h), HUD_BG_BGR, -1)
    cv2.line(canvas, (0, g.hud_h), (g.width, g.hud_h), (65, 55, 45), 1)

    # Alternating grass stripes (10 stripes across 105m)
    n_stripes = 10
    stripe_w = g.pitch_l / n_stripes
    for i in range(n_stripes):
        xa = -g.pitch_l * 0.5 + i * stripe_w
        xb = xa + stripe_w
        p1 = g.m2px(xa, -g.pitch_w * 0.5)
        p2 = g.m2px(xb, g.pitch_w * 0.5)
        col = PITCH_LIGHT_BGR if i % 2 == 0 else PITCH_DARK_BGR
        cv2.rectangle(canvas, p1, p2, col, -1)

    hl, hw = g.pitch_l * 0.5, g.pitch_w * 0.5
    lw = 2
    # Outer touchlines & halfway line
    cv2.rectangle(canvas, g.m2px(-hl, -hw), g.m2px(hl, hw), LINE_WHITE_BGR, lw, cv2.LINE_AA)
    cv2.line(canvas, g.m2px(0.0, -hw), g.m2px(0.0, hw), LINE_WHITE_BGR, lw, cv2.LINE_AA)
    # Center circle & spot
    c_pt = g.m2px(0.0, 0.0)
    cv2.circle(canvas, c_pt, int(round(9.15 * g.scale)), LINE_WHITE_BGR, lw, cv2.LINE_AA)
    cv2.circle(canvas, c_pt, 4, LINE_WHITE_BGR, -1, cv2.LINE_AA)

    # Penalty areas (16.5m x 40.32m), 6-yard boxes (5.5m x 18.32m), penalty spots (11m) & goals
    for side in (-1.0, 1.0):
        gx = side * hl
        pa_x = side * (hl - 16.5)
        six_x = side * (hl - 5.5)
        cv2.rectangle(canvas, g.m2px(min(gx, pa_x), -20.16), g.m2px(max(gx, pa_x), 20.16), LINE_WHITE_BGR, lw, cv2.LINE_AA)
        cv2.rectangle(canvas, g.m2px(min(gx, six_x), -9.16), g.m2px(max(gx, six_x), 9.16), LINE_WHITE_BGR, lw, cv2.LINE_AA)
        pen_pt = g.m2px(side * (hl - 11.0), 0.0)
        cv2.circle(canvas, pen_pt, 3, LINE_WHITE_BGR, -1, cv2.LINE_AA)
        # Goal net rectangle outside goal line
        net_x = side * (hl + 2.2)
        cv2.rectangle(canvas, g.m2px(min(gx, net_x), -3.66), g.m2px(max(gx, net_x), 3.66), (170, 185, 175), 1, cv2.LINE_AA)
        # Penalty arc
        rad = int(round(9.15 * g.scale))
        if side < 0:
            cv2.ellipse(canvas, pen_pt, (rad, rad), 0, -53, 53, LINE_WHITE_BGR, lw, cv2.LINE_AA)
        else:
            cv2.ellipse(canvas, pen_pt, (rad, rad), 0, 127, 233, LINE_WHITE_BGR, lw, cv2.LINE_AA)

    return canvas


def _infer_attack_dirs(pitch_df: pd.DataFrame, team_map: dict[int, str]) -> tuple[float, float]:
    """Return (home_attack_dir, away_attack_dir) where +1 attacks +X (right) and -1 attacks -X (left)."""
    if pitch_df.empty:
        return 1.0, -1.0
    home_xs, away_xs = [], []
    for r in pitch_df.itertuples(index=False):
        tm = getattr(r, "team", None) or team_map.get(int(r.track_id), "other")
        if tm == "home":
            home_xs.append(float(r.x))
        elif tm == "away":
            away_xs.append(float(r.x))
    if home_xs and away_xs:
        h_mean, a_mean = float(np.mean(home_xs)), float(np.mean(away_xs))
        return (1.0, -1.0) if h_mean <= a_mean else (-1.0, 1.0)
    return 1.0, -1.0


def _compute_target_speeds(
    pitch_df: pd.DataFrame,
    target_tid: int,
    fps: float,
    max_cap_kmh: Optional[float] = None,
) -> dict[int, float]:
    """Compute smoothed km/h speed per frame matching pitch_calib.py chord physics (no 1-frame spikes)."""
    out: dict[int, float] = {}
    if pitch_df.empty:
        return out
    sub = pitch_df[pitch_df["track_id"] == target_tid].sort_values("frame").drop_duplicates("frame").copy()
    if len(sub) < 2:
        return out

    frames = sub["frame"].to_numpy(dtype=np.int64)
    xs_raw = sub["x"].to_numpy(dtype=np.float64)
    ys_raw = sub["y"].to_numpy(dtype=np.float64)
    all_orig_frames = frames.copy()
    max_gap_f = max(3, int(round(fps * 0.65)))
    teleport_mps = 16.5

    # Only reject true single-frame homography teleports (> 16.5 m/s), never drop real sprints!
    keep = np.ones(len(sub), dtype=bool)
    for i in range(len(sub)):
        nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(sub) and 0 < abs(frames[i] - frames[j]) <= max_gap_f]
        if nbrs and all((math.hypot(xs_raw[i] - xs_raw[j], ys_raw[i] - ys_raw[j]) * fps / abs(frames[i] - frames[j])) > teleport_mps for j in nbrs):
            keep[i] = False
    sub = sub.loc[keep].reset_index(drop=True)
    if len(sub) < 2:
        return out

    win = max(3, int(round(0.48 * fps)))
    if win % 2 == 0:
        win += 1
    runs = sub["frame"].diff().gt(max_gap_f).cumsum()
    sub["xs"] = sub.groupby(runs)["x"].transform(
        lambda s: s.rolling(3, center=True, min_periods=1).median().rolling(win, center=True, min_periods=1).mean()
    )
    sub["ys"] = sub.groupby(runs)["y"].transform(
        lambda s: s.rolling(3, center=True, min_periods=1).median().rolling(win, center=True, min_periods=1).mean()
    )

    fs = sub["frame"].to_numpy(dtype=np.int64)
    xs = sub["xs"].to_numpy(dtype=np.float64)
    ys = sub["ys"].to_numpy(dtype=np.float64)
    r_ids = runs.to_numpy(dtype=np.int64)

    chord = max(1, int(round(0.32 * fps)))
    raw_mps = np.zeros(len(sub), dtype=np.float64)
    # Precompute start/end bounds of every continuous run so short runs never fall through to 0.0 km/h
    run_bounds: dict[int, tuple[int, int]] = {}
    for idx_r, rid in enumerate(r_ids):
        ri = int(rid)
        if ri not in run_bounds:
            run_bounds[ri] = (idx_r, idx_r)
        else:
            run_bounds[ri] = (run_bounds[ri][0], idx_r)

    for i in range(len(sub)):
        r_lo, r_hi = run_bounds[int(r_ids[i])]
        j = max(r_lo, i - chord)
        jf = min(r_hi, i + chord)
        if j < i:
            dt = (fs[i] - fs[j]) / max(1.0, fps)
            if 0.03 <= dt <= 0.75:
                spd = math.hypot(xs[i] - xs[j], ys[i] - ys[j]) / dt
                raw_mps[i] = min(MAX_VALID_SPEED_MPS, spd) if spd <= teleport_mps else (raw_mps[i - 1] if i > r_lo else 0.0)
            elif i > r_lo:
                raw_mps[i] = raw_mps[i - 1]
        elif jf > i:
            dt = (fs[jf] - fs[i]) / max(1.0, fps)
            if 0.03 <= dt <= 0.75:
                spd = math.hypot(xs[jf] - xs[i], ys[jf] - ys[i]) / dt
                raw_mps[i] = min(MAX_VALID_SPEED_MPS, spd) if spd <= teleport_mps else 0.0

    spd_win = max(3, int(round(0.45 * fps)))
    s_mps = pd.Series(raw_mps).rolling(spd_win, center=True, min_periods=1).median().rolling(max(3, spd_win // 2), center=True, min_periods=1).mean().to_numpy()
    cap_kmh = float(max_cap_kmh) if (max_cap_kmh is not None and max_cap_kmh > 0.0) else (MAX_VALID_SPEED_MPS * 3.6)
    for f, v in zip(fs, s_mps):
        out[int(f)] = round(min(cap_kmh, float(v * 3.6)), 1)

    # Fill any isolated dropped outlier frame from nearest valid speed within 0.5s so HUD never flashes 0.0 km/h mid-run
    fill_tol = max(2, int(round(fps * 0.5)))
    valid_fs = sorted(out.keys())
    if valid_fs:
        import bisect
        for f_orig in all_orig_frames:
            fi = int(f_orig)
            if fi in out:
                continue
            pos = bisect.bisect_left(valid_fs, fi)
            cand = []
            if pos > 0 and abs(fi - valid_fs[pos - 1]) <= fill_tol:
                cand.append((abs(fi - valid_fs[pos - 1]), out[valid_fs[pos - 1]]))
            if pos < len(valid_fs) and abs(valid_fs[pos] - fi) <= fill_tol:
                cand.append((abs(valid_fs[pos] - fi), out[valid_fs[pos]]))
            if cand:
                cand.sort(key=lambda x: x[0])
                out[fi] = cand[0][1]
    return out


def _smooth_and_bridge_pitch_df(
    pitch_df: pd.DataFrame,
    timeline: list[int],
    fps: float,
    pitch_length: float,
    pitch_width: float,
) -> pd.DataFrame:
    """Lightly smooth per-track (x, y) runs & linearly bridge short homography gaps (<= 1.25s)."""
    if pitch_df.empty:
        return pitch_df
    hl, hw = pitch_length * 0.5 + 0.5, pitch_width * 0.5 + 0.5
    max_gap_f = max(3, int(round(fps * 1.25)))
    sm_win = max(3, int(round(fps * 0.24)))
    if sm_win % 2 == 0:
        sm_win += 1
    tl_set = sorted(set(timeline))
    out_rows: list[tuple[int, int, float, float, str, str]] = []

    for tid, grp in pitch_df.groupby("track_id"):
        g_s = grp.sort_values("frame").drop_duplicates("frame").copy()
        tm = str(g_s["team"].mode().iloc[0]) if ("team" in g_s.columns and not g_s["team"].empty) else "other"
        cls_s = str(g_s["cls"].mode().iloc[0]) if ("cls" in g_s.columns and not g_s["cls"].empty) else "person"
        # Drop true out-of-pitch points BEFORE smoothing so sideline coaches aren't clipped onto the touchline
        g_s = g_s[(g_s["x"].abs() <= hl) & (g_s["y"].abs() <= hw)].copy()
        if g_s.empty:
            continue

        runs = g_s["frame"].diff().gt(max(3, int(round(fps * 0.5)))).cumsum()
        g_s["x"] = g_s.groupby(runs)["x"].transform(
            lambda s: s.rolling(3, center=True, min_periods=1).median().rolling(sm_win, center=True, min_periods=1).mean()
        ).clip(-hl, hl)
        g_s["y"] = g_s.groupby(runs)["y"].transform(
            lambda s: s.rolling(3, center=True, min_periods=1).median().rolling(sm_win, center=True, min_periods=1).mean()
        ).clip(-hw, hw)

        obs_f = g_s["frame"].to_numpy(dtype=np.int64)
        obs_x = g_s["x"].to_numpy(dtype=np.float64)
        obs_y = g_s["y"].to_numpy(dtype=np.float64)
        for i in range(len(obs_f)):
            out_rows.append((int(obs_f[i]), int(tid), float(obs_x[i]), float(obs_y[i]), tm, cls_s))
            if i + 1 < len(obs_f):
                fa, fb = int(obs_f[i]), int(obs_f[i + 1])
                if 1 < (fb - fa) <= max_gap_f:
                    dt_g = (fb - fa) / max(1.0, fps)
                    if math.hypot(obs_x[i + 1] - obs_x[i], obs_y[i + 1] - obs_y[i]) <= MAX_VALID_SPEED_MPS * dt_g + 2.0:
                        span = float(fb - fa)
                        for gf in tl_set:
                            if fa < gf < fb:
                                a = float(gf - fa) / span
                                out_rows.append((
                                    gf,
                                    int(tid),
                                    float(obs_x[i] + (obs_x[i + 1] - obs_x[i]) * a),
                                    float(obs_y[i] + (obs_y[i + 1] - obs_y[i]) * a),
                                    tm,
                                    cls_s,
                                ))
    if not out_rows:
        return pitch_df
    return pd.DataFrame(out_rows, columns=["frame", "track_id", "x", "y", "team", "cls"])


def _draw_dashed_vline(img: np.ndarray, x: int, y1: int, y2: int, color: tuple[int, int, int], dash: int = 10, gap: int = 7, thickness: int = 2) -> None:
    y = min(y1, y2)
    y_end = max(y1, y2)
    while y < y_end:
        cv2.line(img, (x, y), (x, min(y + dash, y_end)), color, thickness, cv2.LINE_AA)
        y += dash + gap


def _convex_hull_metrics(pts_m: list[tuple[float, float]]) -> tuple[Optional[float], Optional[float], Optional[float], Optional[np.ndarray]]:
    """Return (width_y_m, length_x_m, area_m2, hull_pts_m) for a team's visible outfielders."""
    if len(pts_m) < 3:
        return None, None, None, None
    arr = np.array(pts_m, dtype=np.float32)
    length_x = float(arr[:, 0].max() - arr[:, 0].min())
    width_y = float(arr[:, 1].max() - arr[:, 1].min())
    hull = cv2.convexHull(arr)
    area = float(cv2.contourArea(hull))
    return round(width_y, 1), round(length_x, 1), round(area, 1), hull.reshape(-1, 2)


def _defensive_line_height(pts_m: list[tuple[float, float]], attack_dir: float, pitch_l: float = 105.0) -> tuple[Optional[float], Optional[float]]:
    """Compute back-line X coordinate and height in metres from the team's own goal line."""
    if len(pts_m) < 3:
        return None, None
    xs = sorted(p[0] for p in pts_m)
    # If attacking +X, own goal line is at -L/2; back line is deepest outfielder (2nd deepest if >= 5 to skip GK)
    if attack_dir > 0:
        line_x = xs[1] if len(xs) >= 5 else xs[0]
        height_m = line_x - (-pitch_l * 0.5)
    else:
        line_x = xs[-2] if len(xs) >= 5 else xs[-1]
        height_m = (pitch_l * 0.5) - line_x
    return float(line_x), round(float(np.clip(height_m, 0.0, pitch_l)), 1)


def _draw_voronoi_space_control(
    frame: np.ndarray,
    g: _PitchCanvasGeom,
    home_pts: list[tuple[float, float]],
    away_pts: list[tuple[float, float]],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> tuple[Optional[float], Optional[float]]:
    """Render vectorized nearest-player Voronoi space control overlay and return (home_pct, away_pct)."""
    if not home_pts or not away_pts:
        return None, None
    all_pts = np.array(home_pts + away_pts, dtype=np.float32)  # (N, 2)
    is_home = np.array([True] * len(home_pts) + [False] * len(away_pts), dtype=bool)

    # (H_g, W_g, 1) - (1, 1, N) -> squared distance to every player on a 1m grid (68 x 105 = 7,140 cells -> <0.3ms!)
    dx = grid_x[:, :, None] - all_pts[None, None, :, 0]
    dy = grid_y[:, :, None] - all_pts[None, None, :, 1]
    nearest_idx = np.argmin(dx * dx + dy * dy, axis=2)
    home_mask = is_home[nearest_idx]

    home_pct = round(float(home_mask.mean() * 100.0), 1)
    away_pct = round(100.0 - home_pct, 1)

    # Build low-res colour map and smoothly upsample into the pitch ROI
    terr = np.zeros((grid_x.shape[0], grid_x.shape[1], 3), dtype=np.uint8)
    terr[home_mask] = HOME_BGR
    terr[~home_mask] = AWAY_BGR
    terr_px = cv2.resize(terr, (g.pw_px, g.ph_px), interpolation=cv2.INTER_NEAREST)

    roi = frame[g.y0 : g.y0 + g.ph_px, g.x0 : g.x0 + g.pw_px]
    cv2.addWeighted(terr_px, 0.20, roi, 0.80, 0.0, dst=roi)
    return home_pct, away_pct


def _draw_dotted_line(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], step: int = 8, radius: int = 2) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 2:
        return
    n = max(1, int(dist // step))
    for i in range(n + 1):
        a = i / float(n)
        cv2.circle(img, (int(round(p1[0] + dx * a)), int(round(p1[1] + dy * a))), radius, color, -1, cv2.LINE_AA)


def _draw_dashed_arrow(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], dash: int = 10, gap: int = 6, thickness: int = 2) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 4:
        return
    ux, uy = dx / dist, dy / dist
    cur = 0.0
    while cur < dist - 8.0:
        seg_end = min(cur + dash, dist - 8.0)
        a = (int(round(p1[0] + ux * cur)), int(round(p1[1] + uy * cur)))
        b = (int(round(p1[0] + ux * seg_end)), int(round(p1[1] + uy * seg_end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        cur += dash + gap
    tail = (int(round(p2[0] - ux * min(16.0, dist * 0.4))), int(round(p2[1] - uy * min(16.0, dist * 0.4))))
    cv2.arrowedLine(img, tail, p2, color, thickness, cv2.LINE_AA, tipLength=0.65)


def _draw_chain_overlay_2d(
    canvas: np.ndarray,
    g: _PitchCanvasGeom,
    chain: dict[str, Any],
    up_to_frame: Optional[int] = None,
) -> tuple[int, float]:
    """Render pass-chain segments (solid pass arrow + number, dotted carry, dashed shot) on 2D canvas."""
    passes_shown = 0
    dist_shown = 0.0
    segs = chain.get("segments", [])
    for seg in segs:
        if up_to_frame is not None and int(seg["frame_start"]) > up_to_frame:
            continue
        p1 = g.m2px(float(seg["from_xy_m"][0]), float(seg["from_xy_m"][1]))
        p2 = g.m2px(float(seg["to_xy_m"][0]), float(seg["to_xy_m"][1]))
        stype = seg["type"]
        if stype == "carry":
            _draw_dotted_line(canvas, p1, p2, (220, 232, 244), step=8, radius=2)
            dist_shown += float(seg["length_m"])
        elif stype == "shot":
            _draw_dashed_arrow(canvas, p1, p2, (95, 130, 255), dash=10, gap=6, thickness=3)
            dist_shown += float(seg["length_m"])
        else:
            # Completed pass: solid white arrow (fixed 14px head!) + dark halo + numbered circle badge
            d_px = max(1.0, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            tip_f = min(0.32, 14.0 / d_px)
            cv2.arrowedLine(canvas, p1, p2, (16, 22, 30), 5, cv2.LINE_AA, tipLength=tip_f)
            cv2.arrowedLine(canvas, p1, p2, (255, 255, 255), 2, cv2.LINE_AA, tipLength=tip_f)
            seq = seg.get("seq")
            if seq is not None:
                cv2.circle(canvas, p1, 11, (16, 22, 30), -1, cv2.LINE_AA)
                cv2.circle(canvas, p1, 10, (255, 255, 255), 2, cv2.LINE_AA)
                lbl = str(seq)
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.putText(canvas, lbl, (p1[0] - tw // 2, p1[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            passes_shown += 1
            dist_shown += float(seg["length_m"])
    return passes_shown, round(dist_shown, 1)


def render_static_attack_map(
    *,
    chain: dict[str, Any],
    out_png: Path,
    player_name: str = "Target",
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> bool:
    """Export a high-res static Attack Buildup summary card (pitch arrows + pass distance bar chart)."""
    try:
        W, H = 1200, 960
        chart_h = 200
        g = _PitchCanvasGeom(width=W, height=H - chart_h, hud_h=68, pad=40, pitch_l=pitch_length, pitch_w=pitch_width)
        pitch_img = _build_base_pitch(g)

        team_s = str(chain.get("team", "home")).upper()
        passes_n = int(chain.get("passes_count", 0))
        total_m = float(chain.get("total_distance_m", 0.0))
        prog_m = float(chain.get("progressive_distance_m", 0.0))
        ended = str(chain.get("ended_by", "end_of_clip")).replace("_", " ").upper()
        pass_lbl = "PASS" if passes_n == 1 else "PASSES"
        cv2.putText(pitch_img, f"NEW GALACTICOS ATTACK MAP  |  {team_s}  |  {passes_n} {pass_lbl}  ({total_m:.1f} m)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TARGET_BGR, 2, cv2.LINE_AA)
        cv2.putText(pitch_img, f"{chain.get('start_sec', 0):.1f}s - {chain.get('end_sec', 0):.1f}s  |  Progressive: {prog_m:+.1f} m  |  Ended: {ended}  |  {player_name[:22]}", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (215, 226, 238), 1, cv2.LINE_AA)

        # Draw chain segments
        _draw_chain_overlay_2d(pitch_img, g, chain, up_to_frame=None)
        segs = chain.get("segments", [])
        if segs:
            end_xy = segs[-1]["to_xy_m"]
            ep = g.m2px(float(end_xy[0]), float(end_xy[1]))
            cv2.circle(pitch_img, ep, 9, (12, 16, 22), 2, cv2.LINE_AA)
            cv2.circle(pitch_img, ep, 7, (60, 90, 255) if chain.get("ended_by") == "shot" else TARGET_BGR, -1, cv2.LINE_AA)

        # Legend row inside bottom edge of pitch canvas
        ly = g.height - 16
        cv2.line(pitch_img, (44, ly), (84, ly), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(pitch_img, "pass", (92, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)
        _draw_dotted_line(pitch_img, (158, ly), (198, ly), (220, 232, 244), step=8, radius=2)
        cv2.putText(pitch_img, "run with ball", (206, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)
        _draw_dashed_arrow(pitch_img, (326, ly), (368, ly), (95, 130, 255), dash=7, gap=5, thickness=2)
        cv2.putText(pitch_img, "shot", (376, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

        # Bottom pass-length bar chart panel
        chart = np.full((chart_h, W, 3), (20, 16, 12), dtype=np.uint8)
        cv2.line(chart, (0, 0), (W, 0), (65, 55, 45), 1)
        pass_segs = [s for s in segs if s["type"] in ("pass", "shot")]
        pass_sum = sum(float(s["length_m"]) for s in pass_segs)
        carry_sum = sum(float(s["length_m"]) for s in segs if s["type"] == "carry")
        cv2.putText(chart, "PASS DISTANCE BREAKDOWN (METRES)", (28, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 204, 220), 1, cv2.LINE_AA)
        tot_lbl = f"TOTAL: {total_m:.1f} m"
        (tw, _), _ = cv2.getTextSize(tot_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        cv2.putText(chart, tot_lbl, (W - tw - 32, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, SPRINT_BGR, 2, cv2.LINE_AA)
        sub_tot = f"{pass_sum:.1f}m pass/shot + {carry_sum:.1f}m carry"
        (stw, _), _ = cv2.getTextSize(sub_tot, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(chart, sub_tot, (W - stw - 32, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 185, 200), 1, cv2.LINE_AA)

        if pass_segs:
            max_len = max(5.0, max(float(s["length_m"]) for s in pass_segs))
            area_w = W - 120
            slot_w = min(130, area_w // max(1, len(pass_segs)))
            bar_w = max(24, int(slot_w * 0.60))
            base_y = chart_h - 36
            max_bar_h = chart_h - 92
            for idx_b, s in enumerate(pass_segs):
                bx = 60 + idx_b * slot_w + (slot_w - bar_w) // 2
                bh = max(6, int(round((float(s["length_m"]) / max_len) * max_bar_h)))
                bcol = (95, 130, 255) if s["type"] == "shot" else HOME_BGR
                cv2.rectangle(chart, (bx, base_y - bh), (bx + bar_w, base_y), bcol, -1)
                val_s = f"{float(s['length_m']):.0f}m"
                cv2.putText(chart, val_s, (bx + 2, base_y - bh - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
                tag_s = "SHOT" if s["type"] == "shot" else str(s.get("seq", idx_b + 1))
                cv2.putText(chart, tag_s, (bx + max(2, bar_w // 2 - 8), base_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 204, 220), 1, cv2.LINE_AA)

        full_card = np.vstack([pitch_img, chart])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(out_png), full_card))
    except Exception as exc:
        logger.warning("Failed to render attack map PNG (%s)", exc)
        return False


def render_tactical_replay(
    *,
    pitch_df: pd.DataFrame,
    ball_pitch: dict[int, tuple[float, float]],
    team_map: dict[int, str],
    target_tid: int,
    fps: float,
    out_2d_mp4: Path,
    fallback_raw_2d: Path,
    broadcast_mp4: Optional[Path] = None,
    out_sbs_mp4: Optional[Path] = None,
    fallback_raw_sbs: Optional[Path] = None,
    player_name: str = "Target",
    crf: int = 20,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    broadcast_frame_ids: Optional[list[int]] = None,
    max_speed_cap_kmh: Optional[float] = None,
    pass_chains: Optional[list[dict[str, Any]]] = None,
    owner_by_f: Optional[dict[int, tuple[int, str]]] = None,
    out_attack_map_png: Optional[Path] = None,
) -> dict[str, Any]:
    """Render 2D Tactical Pitch Replay MP4 + optional 1:1 synchronized Side-by-Side MP4 + attack map PNG."""
    summary: dict[str, Any] = {
        "tactical_2d_generated": False,
        "side_by_side_generated": False,
        "frames_rendered": 0,
        "home_space_control_pct": None,
        "away_space_control_pct": None,
        "home_defensive_line_m": None,
        "away_defensive_line_m": None,
        "home_shape_width_m": None,
        "home_shape_length_m": None,
        "home_hull_area_m2": None,
        "away_shape_width_m": None,
        "away_shape_length_m": None,
        "away_hull_area_m2": None,
        "pass_chains_count": len(pass_chains or []),
        "longest_pass_chain": max((int(c.get("passes_count", 0)) for c in (pass_chains or [])), default=0),
        "attack_map_generated": False,
        "layers_enabled": ["space_control", "defensive_lines", "team_shape", "trails", "speed_sprints", "pass_chains"],
    }
    if pitch_df is None or pitch_df.empty:
        return summary

    cal_frames = sorted(int(f) for f in pitch_df["frame"].unique())
    if len(cal_frames) < 3:
        return summary

    # Use exact broadcast frame timeline when supplied so Side-by-Side has 1:1 zero-drift sync
    if broadcast_frame_ids and len(broadcast_frame_ids) >= len(cal_frames):
        render_frames = [int(f) for f in broadcast_frame_ids]
    else:
        render_frames = cal_frames

    g = _PitchCanvasGeom(width=1200, height=800, hud_h=64, pad=44, pitch_l=pitch_length, pitch_w=pitch_width)
    base_pitch = _build_base_pitch(g)

    # Pre-compute 1-metre grid for fast Voronoi Space Control (row 0 = top/far y=-W/2, last row = bottom/near y=+W/2)
    gx_1d = np.linspace(-pitch_length * 0.5 + 0.5, pitch_length * 0.5 - 0.5, int(round(pitch_length)), dtype=np.float32)
    gy_1d = np.linspace(-pitch_width * 0.5 + 0.5, pitch_width * 0.5 - 0.5, int(round(pitch_width)), dtype=np.float32)
    grid_x, grid_y = np.meshgrid(gx_1d, gy_1d)

    # Smooth & bridge brief homography gaps in both players and ball
    smooth_pitch = _smooth_and_bridge_pitch_df(pitch_df, render_frames, fps=fps, pitch_length=pitch_length, pitch_width=pitch_width)
    bridged_ball: dict[int, tuple[float, float]] = dict(ball_pitch)
    b_keys = sorted(bridged_ball.keys())
    for idx_b in range(len(b_keys) - 1):
        fa, fb = b_keys[idx_b], b_keys[idx_b + 1]
        gap_s = (fb - fa) / max(1.0, fps)
        if 1 < (fb - fa) and gap_s <= 1.25:
            xa, ya = bridged_ball[fa]
            xb, yb = bridged_ball[fb]
            if math.hypot(xb - xa, yb - ya) <= 32.0 * gap_s + 2.5:
                span = float(fb - fa)
                for gf in render_frames:
                    if fa < gf < fb and gf not in bridged_ball:
                        a = float(gf - fa) / span
                        bridged_ball[gf] = (xa + (xb - xa) * a, ya + (yb - ya) * a)

    home_dir, away_dir = _infer_attack_dirs(smooth_pitch, team_map)
    target_speeds = _compute_target_speeds(smooth_pitch, target_tid, fps=fps, max_cap_kmh=max_speed_cap_kmh)

    # Identify persistent sideline coaches / 4th officials / linesmen (tracks that spend their entire
    # lifetime pinned on/outside the touchline or goal line) so they never pollute 2D dots or convex hulls.
    sideline_staff_tids: set[int] = set()
    for tid_k, g_k in smooth_pitch.groupby("track_id"):
        tid_i = int(tid_k)
        if tid_i == target_tid:
            continue
        ay = g_k["y"].abs()
        ax = g_k["x"].abs()
        if (float(ay.min()) >= pitch_width * 0.5 - 3.5 and float(ay.median()) >= pitch_width * 0.5 - 2.2) or (
            float(ax.min()) >= pitch_length * 0.5 - 2.0 and float(ax.median()) >= pitch_length * 0.5 - 1.2
        ):
            sideline_staff_tids.add(tid_i)

    grouped = {int(f): grp for f, grp in smooth_pitch.groupby("frame")}

    out_fps = max(5.0, min(float(fps), 60.0))
    writer_2d = _FastH264Writer(out_2d_mp4, fallback_raw_2d, out_fps, g.width, g.height, crf=crf)

    # Optional Side-by-Side composer (left: broadcast overlay, right: 2D tactical pitch at 720p height)
    cap_bc: Any = None
    writer_sbs: Any = None
    sbs_h = 720
    sbs_left_w = 1280
    sbs_right_w = int(round(g.width * (sbs_h / float(g.height))))
    sbs_right_w = sbs_right_w if sbs_right_w % 2 == 0 else sbs_right_w + 1
    if broadcast_mp4 is not None and broadcast_mp4.is_file() and out_sbs_mp4 is not None and fallback_raw_sbs is not None:
        cap_try = cv2.VideoCapture(str(broadcast_mp4))
        if cap_try.isOpened():
            bw = int(cap_try.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            bh = int(cap_try.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            sbs_left_w = int(round(bw * (sbs_h / float(max(1, bh)))))
            sbs_left_w = sbs_left_w if sbs_left_w % 2 == 0 else sbs_left_w + 1
            cap_bc = cap_try
            writer_sbs = _FastH264Writer(out_sbs_mp4, fallback_raw_sbs, out_fps, sbs_left_w + sbs_right_w, sbs_h, crf=crf)
        else:
            cap_try.release()

    # Running trail history (breaks on tracking gaps > 0.65s) & aggregate metrics
    trail_pts: list[tuple[int, float, float]] = []
    ball_trail_pts: list[tuple[int, float, float]] = []
    max_trail_len = max(12, int(round(out_fps * 2.5)))
    max_ball_trail_len = max(6, int(round(out_fps * 0.65)))
    gap_frames = max(3, int(round(fps * 0.65)))
    last_bc_frame: Optional[np.ndarray] = None
    last_valid_grp: Optional[pd.DataFrame] = None
    last_valid_ball: Optional[tuple[float, float]] = None
    last_valid_ball_f: int = -999

    home_ctrl_vals: list[float] = []
    h_line_vals: list[float] = []
    a_line_vals: list[float] = []
    h_w_vals, h_l_vals, h_a_vals = [], [], []
    a_w_vals, a_l_vals, a_a_vals = [], [], []

    first_frame = render_frames[0]
    try:
        for idx_f, gf in enumerate(render_frames):
            canvas = base_pitch.copy()
            grp = grouped.get(gf)
            is_held_snapshot = False
            if grp is not None and not grp.empty:
                last_valid_grp = grp
            elif last_valid_grp is not None:
                # Hold last calibrated player snapshot cleanly on brief uncalibrated edges so 2D never blinks blank
                grp = last_valid_grp
                is_held_snapshot = True

            home_pts: list[tuple[float, float]] = []
            away_pts: list[tuple[float, float]] = []
            draw_players: list[tuple[int, float, float, str, str]] = []
            hl_in, hw_in = pitch_length * 0.5 + 0.2, pitch_width * 0.5 - 0.1

            if grp is not None and not grp.empty:
                for r in grp.itertuples(index=False):
                    tid = int(r.track_id)
                    if tid in sideline_staff_tids:
                        continue
                    xm, ym = float(r.x), float(r.y)
                    # Strictly drop off-pitch staff, coaches, and photographers outside true touchlines
                    if tid != target_tid and (abs(xm) > hl_in or abs(ym) > hw_in):
                        continue
                    cls_s = str(getattr(r, "cls", "person"))
                    tm = str(getattr(r, "team", "") or team_map.get(tid, "other"))
                    if cls_s == "referee" or tm == "referee" or tm == "other":
                        # Exclude touchline coaches/4th officials/linesmen hovering along perimeter lines
                        if tid != target_tid and (abs(xm) > pitch_length * 0.5 - 1.5 or abs(ym) > pitch_width * 0.5 - 2.5):
                            continue
                        tm = "referee" if (cls_s == "referee" or tm == "referee") else "other"
                    elif tm == "home":
                        if cls_s != "goalkeeper" and abs(xm) <= hl_in and abs(ym) <= hw_in - 0.5:
                            home_pts.append((xm, ym))
                    elif tm == "away":
                        if cls_s != "goalkeeper" and abs(xm) <= hl_in and abs(ym) <= hw_in - 0.5:
                            away_pts.append((xm, ym))
                    draw_players.append((tid, xm, ym, tm, cls_s))

            # 1. Voronoi Space Control
            h_ctrl, a_ctrl = _draw_voronoi_space_control(canvas, g, home_pts, away_pts, grid_x, grid_y)
            if h_ctrl is not None:
                home_ctrl_vals.append(h_ctrl)

            # 2. Team Shape & Convex Hull
            hw_m, hl_m, ha_m2, h_hull = _convex_hull_metrics(home_pts)
            aw_m, al_m, aa_m2, a_hull = _convex_hull_metrics(away_pts)
            overlay_shapes = canvas.copy()
            if h_hull is not None:
                h_w_vals.append(hw_m); h_l_vals.append(hl_m); h_a_vals.append(ha_m2)  # type: ignore[arg-type]
                pts_px = np.array([g.m2px(float(px), float(py)) for px, py in h_hull], dtype=np.int32)
                cv2.fillPoly(overlay_shapes, [pts_px], HOME_BGR)
                cv2.polylines(canvas, [pts_px], True, HOME_BGR, 1, cv2.LINE_AA)
            if a_hull is not None:
                a_w_vals.append(aw_m); a_l_vals.append(al_m); a_a_vals.append(aa_m2)  # type: ignore[arg-type]
                pts_px = np.array([g.m2px(float(px), float(py)) for px, py in a_hull], dtype=np.int32)
                cv2.fillPoly(overlay_shapes, [pts_px], AWAY_BGR)
                cv2.polylines(canvas, [pts_px], True, AWAY_BGR, 1, cv2.LINE_AA)
            cv2.addWeighted(overlay_shapes, 0.14, canvas, 0.86, 0.0, dst=canvas)

            # 3. Defensive Lines
            h_lx, h_lh = _defensive_line_height(home_pts, home_dir, pitch_length)
            a_lx, a_lh = _defensive_line_height(away_pts, away_dir, pitch_length)
            if h_lx is not None and h_lh is not None:
                h_line_vals.append(h_lh)
                px_line, _ = g.m2px(h_lx, 0.0)
                _draw_dashed_vline(canvas, px_line, g.y0, g.y0 + g.ph_px, HOME_BGR, dash=10, gap=7, thickness=2)
                cv2.putText(canvas, f"H DEF {h_lh:.1f}m", (max(g.x0 + 4, px_line - 38), g.y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, HOME_BGR, 1, cv2.LINE_AA)
            if a_lx is not None and a_lh is not None:
                a_line_vals.append(a_lh)
                px_line, _ = g.m2px(a_lx, 0.0)
                _draw_dashed_vline(canvas, px_line, g.y0, g.y0 + g.ph_px, AWAY_BGR, dash=10, gap=7, thickness=2)
                cv2.putText(canvas, f"A DEF {a_lh:.1f}m", (min(g.x0 + g.pw_px - 95, max(g.x0 + 4, px_line - 38)), g.y0 + g.ph_px - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, AWAY_BGR, 1, cv2.LINE_AA)

            # 4. Target Trail (breaks cleanly at tracking gaps AND teleport jumps > 10.5 m/s; clears stale trail when off-screen)
            target_now = next(((xm, ym) for tid, xm, ym, _, _ in draw_players if tid == target_tid), None)
            if target_now is not None:
                if trail_pts:
                    df_tr = gf - trail_pts[-1][0]
                    jump_m = math.hypot(target_now[0] - trail_pts[-1][1], target_now[1] - trail_pts[-1][2])
                    if df_tr > gap_frames or jump_m > (MAX_VALID_SPEED_MPS * max(0.1, df_tr / max(1.0, fps)) + 2.5):
                        trail_pts.clear()
                trail_pts.append((gf, target_now[0], target_now[1]))
                if len(trail_pts) > max_trail_len:
                    trail_pts = trail_pts[-max_trail_len:]
            elif trail_pts and (gf - trail_pts[-1][0]) > gap_frames:
                trail_pts.clear()
            if len(trail_pts) >= 2:
                for k in range(1, len(trail_pts)):
                    alpha = k / float(len(trail_pts))
                    p_a = g.m2px(trail_pts[k - 1][1], trail_pts[k - 1][2])
                    p_b = g.m2px(trail_pts[k][1], trail_pts[k][2])
                    t_col = (
                        int(TARGET_BGR[0] * alpha + 30 * (1 - alpha)),
                        int(TARGET_BGR[1] * alpha + 60 * (1 - alpha)),
                        int(TARGET_BGR[2] * alpha + 30 * (1 - alpha)),
                    )
                    cv2.line(canvas, p_a, p_b, t_col, max(2, int(round(1 + 3 * alpha))), cv2.LINE_AA)

            # 4b. Active Pass-Chain Arrows (solid numbered pass, dotted carry, dashed shot; resets on turnover!)
            active_chain = None
            if pass_chains:
                for ch in pass_chains:
                    if int(ch["start_frame"]) <= gf <= int(ch["end_frame"]) + max(6, int(round(fps * 0.6))):
                        active_chain = ch
                        break
            seq_passes_now, seq_dist_now = (0, 0.0)
            if active_chain is not None:
                seq_passes_now, seq_dist_now = _draw_chain_overlay_2d(canvas, g, active_chain, up_to_frame=gf)

            # 5. Players & Target Speed/Sprint Highlight + Active Owner Halo
            t_spd = target_speeds.get(gf, 0.0)
            is_sprint = t_spd >= SPRINT_SPEED_KMH
            cur_own_tid = owner_by_f.get(gf, (None, None))[0] if owner_by_f else None
            for tid, xm, ym, tm, cls_s in draw_players:
                px, py = g.m2px(xm, ym)
                if cur_own_tid is not None and tid == cur_own_tid:
                    cv2.circle(canvas, (px, py), 14 if tid != target_tid else 19, (255, 255, 255), 2, cv2.LINE_AA)
                if tid == target_tid:
                    ring_col = SPRINT_BGR if is_sprint else TARGET_BGR
                    cv2.circle(canvas, (px, py), 15, ring_col, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 10, ring_col, -1, cv2.LINE_AA)
                    cv2.putText(canvas, str(tid), (px - 6, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 20, 28), 2, cv2.LINE_AA)
                    lbl = f"#{tid} {t_spd:.1f} km/h" + (" SPRINT" if is_sprint else "")
                    cv2.putText(canvas, lbl, (px + 17, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ring_col, 2, cv2.LINE_AA)
                else:
                    col = HOME_BGR if tm == "home" else (AWAY_BGR if tm == "away" else REF_BGR)
                    rad = 8 if tm != "referee" else 6
                    cv2.circle(canvas, (px, py), rad, col, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), rad, (20, 26, 34), 1, cv2.LINE_AA)

            # 6. High-visibility Ball marker + short comet trail (with brief hold <= 0.5s on uncalibrated edges)
            bpos = bridged_ball.get(gf)
            if bpos is not None:
                last_valid_ball = bpos
                last_valid_ball_f = gf
            elif last_valid_ball is not None and (gf - last_valid_ball_f) <= max(3, int(round(fps * 0.5))):
                bpos = last_valid_ball
            if bpos is not None:
                if ball_trail_pts:
                    df_bt = gf - ball_trail_pts[-1][0]
                    jump_b = math.hypot(bpos[0] - ball_trail_pts[-1][1], bpos[1] - ball_trail_pts[-1][2])
                    if df_bt > max(3, int(round(fps * 0.5))) or jump_b > 22.0:
                        ball_trail_pts.clear()
                ball_trail_pts.append((gf, bpos[0], bpos[1]))
                if len(ball_trail_pts) > max_ball_trail_len:
                    ball_trail_pts = ball_trail_pts[-max_ball_trail_len:]
                if len(ball_trail_pts) >= 2:
                    for k in range(1, len(ball_trail_pts)):
                        a_bt = k / float(len(ball_trail_pts))
                        pa_b = g.m2px(ball_trail_pts[k - 1][1], ball_trail_pts[k - 1][2])
                        pb_b = g.m2px(ball_trail_pts[k][1], ball_trail_pts[k][2])
                        col_bt = (
                            int(190 * a_bt + 40 * (1 - a_bt)),
                            int(240 * a_bt + 60 * (1 - a_bt)),
                            int(255 * a_bt + 60 * (1 - a_bt)),
                        )
                        cv2.line(canvas, pa_b, pb_b, col_bt, max(1, int(round(1 + 2.5 * a_bt))), cv2.LINE_AA)
                bx, by = g.m2px(bpos[0], bpos[1])
                cv2.circle(canvas, (bx, by), 9, (12, 16, 22), 2, cv2.LINE_AA)
                cv2.circle(canvas, (bx, by), 7, (0, 225, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (bx, by), 5, (255, 255, 255), -1, cv2.LINE_AA)

            # 7. Top Tactical HUD Bar (pure ASCII for cv2.putText + dynamic right alignment)
            sec_now = (gf - first_frame) / max(1.0, fps)
            clock_str = f"{int(sec_now // 60):02d}:{sec_now % 60:04.1f}"
            cv2.putText(canvas, f"NEW GALACTICOS 2D TACTICAL  |  {clock_str}", (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TARGET_BGR, 2, cv2.LINE_AA)
            ctrl_txt = f"Space Control: HOME {h_ctrl:.0f}% / AWAY {a_ctrl:.0f}%" if (h_ctrl is not None and a_ctrl is not None) else "Space Control: --"
            def_txt = f"Def Line: H {h_lh:.1f}m / A {a_lh:.1f}m" if (h_lh is not None and a_lh is not None) else "Def Line: --"
            shp_txt = f"Shape: {hl_m:.0f}x{hw_m:.0f}m ({ha_m2:.0f}m2)" if (hl_m is not None and hw_m is not None and ha_m2 is not None) else ""
            sub_hud = f"{ctrl_txt}   |   {def_txt}" + (f"   |   {shp_txt}" if shp_txt else "")
            cv2.putText(canvas, sub_hud, (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (215, 226, 238), 1, cv2.LINE_AA)

            spd_col = SPRINT_BGR if is_sprint else TARGET_BGR
            right_lbl = f"{player_name[:22]}: {t_spd:.1f} km/h"
            (rw, _), _ = cv2.getTextSize(right_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            cv2.putText(canvas, right_lbl, (max(520, g.width - rw - 18), 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, spd_col, 2, cv2.LINE_AA)
            if is_held_snapshot:
                cv2.putText(canvas, "SYNC HOLD", (g.width - 102, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (148, 163, 184), 1, cv2.LINE_AA)

            # Live Attack Sequence Counter badge (bottom-left below pitch line)
            if seq_passes_now >= 1:
                badge_txt = f"{seq_passes_now} {'pass' if seq_passes_now == 1 else 'passes'} in a row  |  {seq_dist_now:.1f} m"
                (bw_t, bh_t), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                bx0, by0 = g.x0 + 8, g.y0 + g.ph_px + 8
                cv2.rectangle(canvas, (bx0, by0), (bx0 + bw_t + 18, by0 + bh_t + 14), (20, 28, 38), -1)
                cv2.rectangle(canvas, (bx0, by0), (bx0 + bw_t + 18, by0 + bh_t + 14), (255, 255, 255), 1)
                cv2.putText(canvas, badge_txt, (bx0 + 9, by0 + bh_t + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

            writer_2d.write(canvas)

            # Side-by-side frame composition
            if cap_bc is not None and writer_sbs is not None:
                ok_bc, bc_im = cap_bc.read()
                if ok_bc and bc_im is not None:
                    last_bc_frame = cv2.resize(bc_im, (sbs_left_w, sbs_h), interpolation=cv2.INTER_AREA)
                if last_bc_frame is not None:
                    right_im = cv2.resize(canvas, (sbs_right_w, sbs_h), interpolation=cv2.INTER_AREA)
                    writer_sbs.write(np.hstack([last_bc_frame, right_im]))

            summary["frames_rendered"] = idx_f + 1
    finally:
        writer_2d.release()
        if cap_bc is not None:
            cap_bc.release()
        if writer_sbs is not None:
            writer_sbs.release()

    if not (writer_2d.direct_h264 and out_2d_mp4.is_file() and out_2d_mp4.stat().st_size > 1000):
        _transcode_h264(fallback_raw_2d, out_2d_mp4, crf=crf)
    summary["tactical_2d_generated"] = bool(out_2d_mp4.is_file() and out_2d_mp4.stat().st_size > 1000)

    if out_sbs_mp4 is not None and fallback_raw_sbs is not None:
        if writer_sbs is not None and not (writer_sbs.direct_h264 and out_sbs_mp4.is_file() and out_sbs_mp4.stat().st_size > 1000):
            if fallback_raw_sbs.is_file():
                _transcode_h264(fallback_raw_sbs, out_sbs_mp4, crf=crf)
        summary["side_by_side_generated"] = bool(out_sbs_mp4.is_file() and out_sbs_mp4.stat().st_size > 1000)

    if home_ctrl_vals:
        hc = round(float(np.mean(home_ctrl_vals)), 1)
        summary["home_space_control_pct"] = hc
        summary["away_space_control_pct"] = round(100.0 - hc, 1)
    if h_line_vals:
        summary["home_defensive_line_m"] = round(float(np.mean(h_line_vals)), 1)
    if a_line_vals:
        summary["away_defensive_line_m"] = round(float(np.mean(a_line_vals)), 1)
    if h_w_vals:
        summary["home_shape_width_m"] = round(float(np.mean(h_w_vals)), 1)
        summary["home_shape_length_m"] = round(float(np.mean(h_l_vals)), 1)
        summary["home_hull_area_m2"] = round(float(np.mean(h_a_vals)), 1)
    if a_w_vals:
        summary["away_shape_width_m"] = round(float(np.mean(a_w_vals)), 1)
        summary["away_shape_length_m"] = round(float(np.mean(a_l_vals)), 1)
        summary["away_hull_area_m2"] = round(float(np.mean(a_a_vals)), 1)

    # Export static high-res attack map PNG of the best/longest pass chain
    if out_attack_map_png is not None and pass_chains:
        best_chain = max(
            pass_chains,
            key=lambda c: (
                1 if int(c.get("passes_count", 0)) >= 1 else 0,
                int(c.get("passes_count", 0)),
                1 if c.get("ended_by") == "shot" else 0,
                float(c.get("total_distance_m", 0.0)),
            ),
        )
        if render_static_attack_map(chain=best_chain, out_png=out_attack_map_png, player_name=player_name, pitch_length=pitch_length, pitch_width=pitch_width):
            summary["attack_map_generated"] = True

    return summary
