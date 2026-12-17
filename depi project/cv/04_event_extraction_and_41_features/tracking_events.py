"""Heuristic event & kinematics extractor built on top of `pitch-replay` tracking data."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from pitch_replay.stats import (
    _pass_events,
    attack_directions,
    possession,
    smoothed_speed,
    sprints,
    track_kinematics,
)
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import (
    DEFAULT_TEAM_COLOURS,
    FORMAT_VERSION,
    Clip,
    MatchMeta,
    Segment,
    TeamMeta,
    load_clip,
)

from .contracts import BallProximityWindow, RawMatchEvents

SPRINT_25_KMH_MPS = 25.0 / 3.6
DUEL_PROXIMITY_M = 2.0
DRIBBLE_DEFENDER_M = 2.5
SHOT_BALL_SPEED_MPS = 14.0
SHOT_GOAL_Y_TOLERANCE_M = 12.0
GOAL_POST_HALF_WIDTH_M = 3.66
PENALTY_BOX_DEPTH_M = 16.5
PENALTY_BOX_HALF_WIDTH_M = 20.16
KEY_PASS_LOOKAHEAD_S = 4.0
BALL_WINDOW_RADIUS_M = 4.0


def load_tracking_clip(tracking_path: str | Path) -> Clip:
    """Load a `pitch-replay` Clip from a folder, synthetic keyword, or CSV fallback."""
    target = str(tracking_path).strip()
    if target == "synthetic" or target.startswith("synthetic:"):
        seconds = float(target.split(":", 1)[1]) if ":" in target else 10.0
        return synthetic_clip(seconds=seconds)

    path = Path(tracking_path)
    if path.is_dir():
        if (path / "frames.parquet").exists():
            try:
                return load_clip(path)
            except ImportError:
                pass
        if (path / "frames.csv").exists() and (path / "match.json").exists():
            return _load_clip_from_csv(path / "frames.csv", path / "match.json")
        raise FileNotFoundError(
            f"Clip directory {path} must contain match.json + frames.parquet (or frames.csv)"
        )

    if path.is_file() and path.suffix.lower() == ".csv":
        meta_path = path.with_name("match.json")
        return _load_clip_from_csv(path, meta_path if meta_path.exists() else None)

    raise FileNotFoundError(f"Unsupported tracking path: {tracking_path}")


def _load_clip_from_csv(csv_path: Path, meta_path: Path | None = None) -> Clip:
    frames = pd.read_csv(csv_path)
    if meta_path is not None and meta_path.exists():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = MatchMeta(
            fps=float(data["fps"]),
            home=TeamMeta(**data["home"]),
            away=TeamMeta(**data["away"]),
            source=data.get("source", str(csv_path)),
            n_frames=int(data["n_frames"]),
            segments=[Segment(**s) for s in data.get("segments", [])],
            pitch_length=float(data.get("pitch_length", 105.0)),
            pitch_width=float(data.get("pitch_width", 68.0)),
            format_version=int(data.get("format_version", FORMAT_VERSION)),
            source_video=data.get("source_video"),
            video_start_s=float(data.get("video_start_s", 0.0)),
            home_attacks=data.get("home_attacks"),
        )
        return Clip(meta, frames)

    n_frames = int(frames["frame"].max()) + 1 if len(frames) else 0
    dt = np.diff(np.sort(frames["t"].unique()))
    fps = float(round(1.0 / np.median(dt))) if len(dt) and np.median(dt) > 0 else 25.0
    meta = MatchMeta(
        fps=fps,
        home=TeamMeta("Home", DEFAULT_TEAM_COLOURS["home"]),
        away=TeamMeta("Away", DEFAULT_TEAM_COLOURS["away"]),
        source=str(csv_path),
        n_frames=n_frames,
        segments=[],
        home_attacks="right",
    )
    return Clip(meta, frames)


def _nearest_distance_by_frame(
    frames_df: pd.DataFrame,
    ref_xy: dict[int, tuple[float, float]],
) -> dict[int, tuple[int, float]]:
    """Return {frame: (nearest_track_id, distance_m)} for rows in `frames_df`."""
    out: dict[int, tuple[int, float]] = {}
    for frame, grp in frames_df.groupby("frame", sort=False):
        bxy = ref_xy.get(int(frame))
        if bxy is None:
            continue
        coords = grp[["x", "y"]].to_numpy(dtype=float)
        dists = np.hypot(coords[:, 0] - bxy[0], coords[:, 1] - bxy[1])
        best_i = int(np.argmin(dists))
        out[int(frame)] = (int(grp["track_id"].iloc[best_i]), float(dists[best_i]))
    return out


def _detect_shots(
    clip: Clip,
    usable_df: pd.DataFrame,
    owners: pd.DataFrame,
    directions: dict[str, int] | None,
) -> list[dict[str, object]]:
    """Detect shots from ball speed spikes directed toward the opponent goal mouth."""
    balls = (
        usable_df.loc[usable_df.role == "ball", ["frame", "t", "x", "y"]]
        .drop_duplicates("frame")
        .sort_values("frame")
        .reset_index(drop=True)
    )
    if len(balls) < 3:
        return []

    owner_map = owners.set_index("frame")[["owner_track_id", "owner_role"]].to_dict("index")
    half_len = clip.meta.pitch_length / 2.0
    shots: list[dict[str, object]] = []
    last_shot_t = -999.0

    frames = balls["frame"].to_numpy(dtype=int)
    times = balls["t"].to_numpy(dtype=float)
    xs = balls["x"].to_numpy(dtype=float)
    ys = balls["y"].to_numpy(dtype=float)

    for i in range(1, len(balls) - 1):
        dt = times[i + 1] - times[i]
        if dt <= 0.0 or dt > 0.25 or frames[i + 1] - frames[i] > 3:
            continue
        vx = (xs[i + 1] - xs[i]) / dt
        vy = (ys[i + 1] - ys[i]) / dt
        speed = math.hypot(vx, vy)
        if speed < SHOT_BALL_SPEED_MPS or (times[i] - last_shot_t) < 1.5:
            continue

        # Attribute launch to nearest recent owner
        shooter_id, shooter_role = None, None
        for back in range(0, min(6, int(frames[i]) + 1)):
            info = owner_map.get(int(frames[i]) - back)
            if info is not None and pd.notna(info["owner_track_id"]):
                shooter_id = int(info["owner_track_id"])
                shooter_role = str(info["owner_role"])
                break
        if shooter_role not in ("home", "away") or shooter_id is None:
            continue

        sign = directions[shooter_role] if directions and shooter_role in directions else (1 if vx >= 0 else -1)
        if sign * vx <= 2.0:
            continue
        if sign * xs[i] < 0.15 * clip.meta.pitch_length:
            continue

        goal_x = sign * half_len
        t_to_goal = (goal_x - xs[i]) / vx
        if t_to_goal <= 0.0:
            continue
        y_at_goal = abs(ys[i] + vy * t_to_goal)
        if y_at_goal <= SHOT_GOAL_Y_TOLERANCE_M:
            shots.append(
                {
                    "frame": int(frames[i]),
                    "t": float(times[i]),
                    "shooter_id": shooter_id,
                    "role": shooter_role,
                    "on_target": bool(y_at_goal <= GOAL_POST_HALF_WIDTH_M),
                }
            )
            last_shot_t = float(times[i])

    return shots


def _extract_proximity_windows(
    clip: Clip,
    target_rows: pd.DataFrame,
    ball_xy: dict[int, tuple[float, float]],
    radius_m: float = BALL_WINDOW_RADIUS_M,
) -> list[BallProximityWindow]:
    """Build merged (start_sec, end_sec) clip windows wherever track is < radius_m of ball."""
    near_frames: list[tuple[int, float, float]] = []
    for row in target_rows.itertuples(index=False):
        bxy = ball_xy.get(int(row.frame))
        if bxy is None:
            continue
        dist = math.hypot(float(row.x) - bxy[0], float(row.y) - bxy[1])
        if dist < radius_m:
            near_frames.append((int(row.frame), float(row.t), dist))

    if not near_frames:
        return []

    duration = clip.duration
    windows: list[BallProximityWindow] = []
    start_f, start_t, min_d, trig_f = near_frames[0][0], near_frames[0][1], near_frames[0][2], near_frames[0][0]
    end_t = start_t

    for f, t, d in near_frames[1:]:
        if (t - end_t) <= 1.0:
            end_t = t
            if d < min_d:
                min_d = d
                trig_f = f
        else:
            windows.append(
                BallProximityWindow(
                    start_sec=round(max(0.0, start_t - 0.5), 3),
                    end_sec=round(min(duration, end_t + 0.5), 3),
                    min_distance_m=round(min_d, 3),
                    trigger_frame=trig_f,
                )
            )
            start_f, start_t, end_t, min_d, trig_f = f, t, t, d, f

    windows.append(
        BallProximityWindow(
            start_sec=round(max(0.0, start_t - 0.5), 3),
            end_sec=round(min(duration, end_t + 0.5), 3),
            min_distance_m=round(min_d, 3),
            trigger_frame=trig_f,
        )
    )
    return windows


def extract_events_from_clip(
    clip: Clip,
    track_id: int,
) -> tuple[RawMatchEvents, list[BallProximityWindow]]:
    """Extract heuristic events, physical stats, and ball-proximity windows for `track_id`."""
    track_rows = clip.frames.loc[clip.frames.track_id == track_id]
    if track_rows.empty:
        raise ValueError(f"track_id={track_id} not found in clip")

    target_role = str(track_rows["role"].iloc[0])
    if target_role not in ("home", "away"):
        raise ValueError(f"track_id={track_id} has role='{target_role}'; expected 'home' or 'away'")

    opp_role = "away" if target_role == "home" else "home"
    usable_mask = np.fromiter((clip.usable(f) for f in range(clip.meta.n_frames)), bool)
    usable_df = clip.frames.loc[clip.frames.observed & usable_mask[clip.frames.frame.to_numpy()]]
    target_usable = usable_df.loc[usable_df.track_id == track_id].sort_values("frame")

    obs_frames = max(1, len(target_usable))
    minutes_played = float(obs_frames / clip.meta.fps / 60.0)

    # Physical telemetry via pitch-replay stats primitives
    kin = track_kinematics(clip)
    t_kin = kin.loc[kin.track_id == track_id]
    total_dist_m = float(t_kin["cum_distance_m"].max()) if not t_kin.empty else 0.0
    distance_per90_km = (total_dist_m / 1000.0) * (90.0 / minutes_played)

    smooth = smoothed_speed(clip)
    t_smooth = smooth.loc[smooth.track_id == track_id, "speed_mps"].dropna()
    if not t_smooth.empty:
        top_speed_mps = float(t_smooth.max())
    else:
        raw_speeds = t_kin["speed_mps"].dropna()
        top_speed_mps = float(raw_speeds.max()) if not raw_speeds.empty else 0.0
    top_speed_kmh = min(45.0, top_speed_mps * 3.6)

    sp_df = sprints(clip, threshold_mps=SPRINT_25_KMH_MPS)
    t_sprints = int((sp_df["track_id"] == track_id).sum()) if not sp_df.empty else 0
    sprint_count_per90 = float(t_sprints) * (90.0 / minutes_played)

    # Possession & pass transfers
    owners = possession(clip, radius_m=2.5)
    pass_matrix = _pass_events(owners)
    col_idx = 0 if target_role == "home" else 1
    team_passes = int(pass_matrix[:, col_idx].sum())

    known_owners = owners.dropna().copy()
    known_owners["t"] = known_owners["frame"] / clip.meta.fps
    balls = usable_df.loc[usable_df.role == "ball", ["frame", "x", "y"]].drop_duplicates("frame")
    ball_xy = {int(r.frame): (float(r.x), float(r.y)) for r in balls.itertuples(index=False)}
    player_xy = {
        (int(r.frame), int(r.track_id)): (float(r.x), float(r.y))
        for r in usable_df.loc[usable_df.role.isin(["home", "away"])].itertuples(index=False)
    }

    opp_nearest = _nearest_distance_by_frame(usable_df.loc[usable_df.role == opp_role], ball_xy)
    directions = attack_directions(clip)
    shots = _detect_shots(clip, usable_df, owners, directions)
    shots_total = sum(1 for s in shots if s["shooter_id"] == track_id)
    shots_on = sum(1 for s in shots if s["shooter_id"] == track_id and s["on_target"])
    team_shots = sum(1 for s in shots if s["role"] == target_role)
    team_shot_times = [float(s["t"]) for s in shots if s["role"] == target_role]

    half_len = clip.meta.pitch_length / 2.0
    sign = directions[target_role] if directions and target_role in directions else 1

    passes_total = 0
    passes_key = 0
    team_key_passes = 0
    tackles_total = 0
    tackles_interceptions = 0
    duels_total = 0
    duels_won = 0

    known_rows = list(known_owners.itertuples(index=False))
    for i in range(1, len(known_rows)):
        prev_r, curr_r = known_rows[i - 1], known_rows[i]
        prev_id, prev_team = int(prev_r.owner_track_id), str(prev_r.owner_role)
        curr_id, curr_team = int(curr_r.owner_track_id), str(curr_r.owner_role)
        f_curr, t_curr = int(curr_r.frame), float(curr_r.t)

        # Completed same-team pass
        if prev_team == curr_team and prev_id != curr_id:
            if prev_team == target_role:
                recv_xy = player_xy.get((f_curr, curr_id))
                in_box = bool(
                    recv_xy is not None
                    and sign * recv_xy[0] >= (half_len - PENALTY_BOX_DEPTH_M)
                    and abs(recv_xy[1]) <= PENALTY_BOX_HALF_WIDTH_M
                )
                shot_soon = any(0.0 < (st - t_curr) <= KEY_PASS_LOOKAHEAD_S for st in team_shot_times)
                is_key = in_box or shot_soon
                if is_key:
                    team_key_passes += 1
                if prev_id == track_id:
                    passes_total += 1
                    if is_key:
                        passes_key += 1

        # Turnover / Tackle / Interception / Duel when possession switches teams
        elif prev_team != curr_team:
            opp_hit = opp_nearest.get(f_curr)
            near_opp = opp_hit is not None and opp_hit[1] < DUEL_PROXIMITY_M
            if curr_id == track_id:
                duels_total += 1
                duels_won += 1
                if near_opp:
                    tackles_total += 1
                else:
                    tackles_interceptions += 1
            elif prev_id == track_id and near_opp:
                duels_total += 1

    # Dribble episodes: target carrier progresses with opponent < 2.5m
    dribbles_attempts = 0
    dribbles_success = 0
    cooldown_t = -999.0
    target_pos_frames = known_owners.loc[known_owners.owner_track_id == track_id]
    t_owner_rows = list(target_pos_frames.itertuples(index=False))
    for r in t_owner_rows:
        f_r, t_r = int(r.frame), float(r.t)
        if (t_r - cooldown_t) < 1.5:
            continue
        p_xy = player_xy.get((f_r, track_id))
        opp_hit = opp_nearest.get(f_r)
        if p_xy is None or opp_hit is None or opp_hit[1] >= DRIBBLE_DEFENDER_M:
            continue

        # Look ahead 1.0s to check progression & retention
        future = known_owners.loc[(known_owners.t > t_r) & (known_owners.t <= t_r + 1.0)]
        if future.empty:
            continue
        end_f = int(future["frame"].iloc[-1])
        end_id = int(future["owner_track_id"].iloc[-1])
        end_team = str(future["owner_role"].iloc[-1])
        p_end_xy = player_xy.get((end_f, track_id))
        disp = math.hypot(p_end_xy[0] - p_xy[0], p_end_xy[1] - p_xy[1]) if p_end_xy else 0.0
        if disp >= 1.2 or end_team == opp_role:
            dribbles_attempts += 1
            if end_id == track_id or end_team == target_role:
                dribbles_success += 1
            cooldown_t = t_r

    windows = _extract_proximity_windows(clip, target_usable, ball_xy)
    events = RawMatchEvents(
        minutes_played=minutes_played,
        passes_total=passes_total,
        passes_key=passes_key,
        shots_total=shots_total,
        shots_on=shots_on,
        dribbles_attempts=dribbles_attempts,
        dribbles_success=dribbles_success,
        tackles_total=tackles_total,
        tackles_interceptions=tackles_interceptions,
        duels_total=duels_total,
        duels_won=duels_won,
        team_shots=team_shots,
        team_key_passes=team_key_passes,
        team_passes=team_passes,
        top_speed_kmh=round(top_speed_kmh, 3),
        distance_per90_km=round(distance_per90_km, 3),
        sprint_count_per90=round(sprint_count_per90, 3),
    )
    return events, windows
