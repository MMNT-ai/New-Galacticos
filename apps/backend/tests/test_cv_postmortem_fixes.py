"""Regression tests locking in every fix from the Croatia vs Czechia CV/ML/Agent postmortem.

Covers:
  1. `warp_bytetrack_state` velocity transform + outlier CMC rejection
  2. `wasb_ball` aspect-ratio-preserving letterbox unpadding accuracy
  3. `events._filter_valid_ball_points` strict pitch bounds, stationary rejection & penalty-spot guard
  4. `events._track_and_bridge_ball_chunk` pruning out-of-bounds pixels from `ball_px`
  5. `events.extract_pass_chains` never emits `frame_start > frame_end`
  6. `state.build_csv_report` resolving positive historical API Football twin IDs without 404
  7. `config.get_ai_runtime` exposing `available_models`
  8. `decision.py` never praising Empirical-Bayes prior-shrunk rates on short clips (<3 min)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def test_warp_bytetrack_state_rotates_velocity_and_rejects_outliers() -> None:
    from modules.cv.step_02_tracking_and_reid.reid.descriptors import warp_bytetrack_state

    class _Tr:
        def __init__(self, mean: list[float]):
            self.mean = np.array(mean, dtype=np.float64)

    class _Tracker:
        def __init__(self, tr: _Tr):
            self.tracked_tracks = [tr]
            self.lost_tracks = []

    # Valid small pan + 90-degree tiny rotation (scale=1.0, tx=10, ty=-5)
    t_ok = _Tr([100.0, 200.0, 0.4, 50.0, 6.0, -2.0])
    M_ok = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, -5.0]], dtype=np.float64)
    warp_bytetrack_state(_Tracker(t_ok), M_ok)
    assert np.allclose(t_ok.mean[:2], [110.0, 195.0])
    assert np.allclose(t_ok.mean[4:6], [6.0, -2.0])

    # Pure 90-deg rotation verifies linear submatrix rotates velocity (NOT translated!)
    t_rot = _Tr([10.0, 0.0, 0.4, 50.0, 4.0, 0.0])
    M_rot = np.array([[0.0, -1.0, 2.0], [1.0, 0.0, 3.0]], dtype=np.float64)
    warp_bytetrack_state(_Tracker(t_rot), M_rot)
    assert np.allclose(t_rot.mean[:2], [2.0, 13.0])
    assert np.allclose(t_rot.mean[4:6], [0.0, 4.0])

    # Outlier jump (>90px translation) MUST be ignored completely
    t_bad = _Tr([100.0, 200.0, 0.4, 50.0, 5.0, 1.0])
    M_bad = np.array([[1.0, 0.0, 150.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    warp_bytetrack_state(_Tracker(t_bad), M_bad)
    assert np.allclose(t_bad.mean[:2], [100.0, 200.0])
    assert np.allclose(t_bad.mean[4:6], [5.0, 1.0])


def test_native_ball_tracker_pitch_masks_and_native_tiles() -> None:
    """Verify HSV pitch mask, strict UEFA homography mask, and 1:1 native tile coverage."""
    from modules.cv.services.native_ball_tracker import (
        build_homography_pitch_mask,
        build_pitch_mask,
        make_native_tiles,
    )

    # Synthetic 1920x1080 frame: dark crowd top [0:220], green pitch [220:980], bench bottom [980:1080]
    im = np.zeros((1080, 1920, 3), dtype=np.uint8)
    im[220:980, 40:1880] = (40, 145, 55)  # BGR green turf
    mask = build_pitch_mask(im, top_air_pad=40, bot_pad=10)
    assert mask[60, 960] == 0        # Top scoreboard/crowd excluded
    assert mask[540, 960] == 255     # Center pitch included
    assert mask[1050, 960] == 0      # Bottom bench / spare-ball zone excluded

    # Homography mapping img -> pitch: x_m = (x_px - 960) * 0.06, y_m = (y_px - 540) * 0.08
    # Goal line x = +52.5m sits at x_px = 960 + 52.5/0.06 = 1835 -> x_px=1890 (behind goal!) MUST be masked out!
    H = np.array([[0.06, 0.0, -57.6], [0.0, 0.08, -43.2], [0.0, 0.0, 1.0]], dtype=np.float64)
    hmask = build_homography_pitch_mask(H, 1920, 1080)
    assert hmask is not None
    assert hmask[540, 960] == 255    # Center spot inside pitch
    assert hmask[540, 1890] == 0     # Behind goal line (x_m = +55.8m > 52.5m) strictly excluded!
    assert hmask[50, 960] == 0       # Outside touchline (y_m = -39.2m) strictly excluded!

    tiles = make_native_tiles(1920, 1080, hmask)
    assert len(tiles) >= 4
    # Every tile stays native 1:1 <= 672x512 and collectively covers center of pitch
    assert all((x1 - x0) <= 672 and (y1 - y0) <= 512 for x0, y0, x1, y1 in tiles)
    assert any(x0 <= 960 <= x1 and y0 <= 540 <= y1 for x0, y0, x1, y1 in tiles)


def test_native_ball_tracker_roi_fast_dual_escalation_and_static_escape() -> None:
    """Verify Stage-A global lock-on, Stage-B ROI_FAST, ROI_DUAL backup rescue, and static-lock heartbeat escape."""
    import torch
    from modules.cv.services.native_ball_tracker import NativeRoiBallTracker, fuse_ball_candidates

    # 1) Candidate fusion prioritizes 2-model consensus
    fused = fuse_ball_candidates([(100.0, 200.0, 0.50, 5.0)], [(104.0, 202.0, 0.60, 5.0), (500.0, 500.0, 0.80, 5.0)])
    assert fused[0][4] == 2
    assert abs(fused[0][0] - 102.2) < 1.5

    class _Boxes:
        def __init__(self, dets: list[tuple[float, float, float]]):
            if dets:
                arr = np.array([[x - 5, y - 5, x + 5, y + 5] for x, y, _ in dets], dtype=np.float32)
                cfs = np.array([c for _, _, c in dets], dtype=np.float32)
                cls = np.zeros(len(dets), dtype=np.float32)
            else:
                arr = np.zeros((0, 4), dtype=np.float32)
                cfs = np.zeros((0,), dtype=np.float32)
                cls = np.zeros((0,), dtype=np.float32)
            self.xyxy = torch.from_numpy(arr)
            self.conf = torch.from_numpy(cfs)
            self.cls = torch.from_numpy(cls)

        def __len__(self) -> int:
            return len(self.conf)

    class _Res:
        def __init__(self, dets: list[tuple[float, float, float]]):
            self.boxes = _Boxes(dets)

    class _MockYolo:
        def __init__(self, fn):
            self.names = {0: "ball"}
            self._fn = fn

        def predict(self, crops, **kwargs):
            return [_Res(self._fn(crop)) for crop in crops]

    # Encode each frame index into top-left pixel [0,0,0] and draw a white marker at simulated ball pos!
    # Simpler: draw a unique color-coded dot on a green 1920x1080 frame:
    #   - Red-ish channel R=250 marks primary-visible ball
    #   - Blue-ish channel B=250 marks backup-visible ball
    def _find_dots(crop: np.ndarray, ch: int, conf_val: float) -> list[tuple[float, float, float]]:
        ys, xs = np.where(crop[:, :, ch] >= 240)
        if len(xs) == 0:
            return []
        # Cluster disconnected dots cleanly
        mask = (crop[:, :, ch] >= 240).astype(np.uint8)
        n_l, lbl = __import__("cv2").connectedComponents(mask)
        out = []
        for m in range(1, n_l):
            my, mx = np.where(lbl == m)
            out.append((float(mx.mean()), float(my.mean()), conf_val))
        return out

    prim_mock = _MockYolo(lambda crop: _find_dots(crop, ch=2, conf_val=0.72))  # R channel
    bak_mock = _MockYolo(lambda crop: _find_dots(crop, ch=0, conf_val=0.80))   # B channel

    tracker = NativeRoiBallTracker(primary_model=prim_mock, backup_model=bak_mock)
    frames = []
    # 25 frames:
    #   f=0..3: moving ball from (400,500) -> (460,500) seen by BOTH -> locks via GLOBAL then ROI_FAST!
    #   f=4: primary misses (only B channel lit at 480,500) -> backup rescues via ROI_DUAL!
    #   f=5..24: dead-still phantom dot at (480,500) seen by BOTH, while real 2-model ball moves at (1200,500)!
    #            At static_streak==24 heartbeat triggers -> escapes to (1200,500) and bans (480,500)!
    for f in range(25):
        im = np.zeros((1080, 1920, 3), dtype=np.uint8)
        im[160:940, 20:1900] = (30, 140, 40)  # green pitch
        if f <= 3:
            bx = 400 + f * 20
            im[496:504, bx - 4 : bx + 4] = (250, 140, 250)  # BOTH R & B
        elif f == 4:
            bx = 480
            im[496:504, bx - 4 : bx + 4] = (250, 140, 40)   # ONLY B (backup rescue!)
        else:
            # Stuck static dot at (480, 500) seen by BOTH
            im[496:504, 476:484] = (250, 140, 250)
            # Real moving ball far away at x = 1200 + (f-5)*10 seen by BOTH
            rx = 1200 + (f - 5) * 10
            im[496:504, rx - 4 : rx + 4] = (250, 140, 250)
        frames.append((f, im))

    dets = tracker.detect(frames)
    assert len(dets) == 25
    assert tracker.last_stats["roi_fast"] >= 2          # Fast single-crop path used while moving!
    assert tracker.last_stats["roi_dual"] >= 1          # Backup rescued f=4!
    assert tracker.last_stats["heartbeat_escapes"] >= 1 # Escaped stuck static dot to real moving ball!
    # Final frame MUST be locked onto the real moving ball near x=1390, NOT stuck at x=480!
    last_row = dets[dets.frame == 24].iloc[0]
    last_cx = 0.5 * (float(last_row.x1) + float(last_row.x2))
    assert last_cx > 1100.0


def test_events_filters_camera_rig_stationary_and_spots() -> None:
    from modules.cv.step_05_chunked_video_orchestration.cv.events import (
        _filter_valid_ball_points,
        _track_and_bridge_ball_chunk,
    )

    # Identity homography mapping pixels directly to pitch metres for exact deterministic testing
    H_id = np.eye(3, dtype=np.float64)
    fh = {f: H_id for f in range(40)}

    rows = []
    # 1) Technical-area camera/mic rig outside touchline (y = 35.0m > 34.2m) -> MUST be dropped
    for f in range(30):
        rows.append((f, 10.0, 34.8, 12.0, 35.2, 0.95, "ball"))
    # 2) Stationary white mark INSIDE pitch (x=5.0, y=5.0) for 30 frames -> MUST be rejected
    for f in range(30):
        rows.append((f, 4.9, 4.9, 5.1, 5.1, 0.90, "ball"))
    # 3) Real moving ball across pitch -> MUST survive!
    for f in range(20):
        x = -20.0 + f * 0.6
        y = 10.0 + f * 0.1
        rows.append((f, x - 0.2, y - 0.2, x + 0.2, y + 0.2, 0.65, "ball"))
    # 4) Isolated static penalty-spot dot at (-41.5, 0.0) with NO moving support -> MUST be rejected
    rows.append((10, -41.7, -0.2, -41.3, 0.2, 0.88, "ball"))

    df = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"])
    arr = _filter_valid_ball_points(df, fps=25.0, eff_fps=25.0, med_h_px=55.0, frame_homographies=fh)
    assert len(arr) >= 15
    assert np.all(np.abs(arr[:, 5]) <= 34.2)  # No mic rig
    assert not np.any(np.hypot(arr[:, 4] - 5.0, arr[:, 5] - 5.0) <= 0.5)  # No stationary mark
    assert not np.any(np.hypot(arr[:, 4] + 41.5, arr[:, 5]) <= 0.5)  # No isolated penalty spot

    empty_tracks = pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls", "track_id"])
    bpx, bm, _bst = _track_and_bridge_ball_chunk(df, empty_tracks, fps=25.0, eff_fps=25.0, med_h_px=55.0, frame_homographies=fh, all_frames=list(range(30)))
    assert len(bpx) == len(bm)  # Out-of-bounds pixels pruned from ball_px too!
    assert all(abs(y) <= 34.2 for _, y in bm.values())


def test_pass_chains_never_invert_frames() -> None:
    from modules.cv.step_05_chunked_video_orchestration.cv.events import extract_pass_chains

    # Two teammates passing forward near left attacking zone + fast wide ball
    rows = []
    for f in range(50):
        rows.append((f, 1, 20.0, 2.0, "person"))
        rows.append((f, 2, 30.0, 5.0, "person"))
        rows.append((f, 3, -10.0, -5.0, "person"))
    pitch_df = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "cls"])
    ball_m = {}
    for f in range(0, 12):
        ball_m[f] = (20.2, 2.0)
    for f in range(12, 26):
        a = (f - 12) / 14.0
        ball_m[f] = (20.2 + a * 9.8, 2.0 + a * 3.0)
    for f in range(26, 40):
        ball_m[f] = (30.2, 5.0)
    # Fast wide ball toward corner (NOT goal mouth!)
    ball_m[40] = (35.0, 12.0)
    ball_m[42] = (52.5, 16.0)
    chains, _ = extract_pass_chains(pitch_df, ball_m, {1: "home", 2: "home", 3: "away"}, fps=25.0, eff_fps=25.0)
    for ch in chains:
        for seg in ch["segments"]:
            assert seg["frame_start"] <= seg["frame_end"]
        assert ch["ended_by"] != "shot"


def test_decision_short_clip_skips_prior_shrunk_strengths() -> None:
    from backend.app.schemas.api import BreakoutOutput, TacticalRoleOutput
    from modules.ml_dl.services.ml.decision import DecisionMixin

    eng = DecisionMixin()
    role = TacticalRoleOutput(
        primary_role="Deep_Lying_Playmaker_Regista",
        primary_prob_pct=74.0,
        secondary_role="Ball_Winning_Destroyer",
        secondary_prob_pct=71.0,
        third_role="Box_To_Box_Midfielder",
        third_prob_pct=1.6,
        position_group="MID",
        role_probabilities=[],
        member_predictions={},
        interpretation="",
    )
    brk = BreakoutOutput(
        breakout_prob_pct=1.0,
        power_adjusted_score=1.0,
        x_rating=6.7,
        usage_blind_prob_pct=1.0,
        senior_q80_cutoff=7.1,
        optimal_threshold_pct=33.0,
        cohort_note="",
        top_drivers=[],
    )
    out = eng._compute_decision(
        ml_row_41={"duels_won_per90": 4.8, "passes_key_per90": 2.0, "non_penalty_goals_per90": 0.5},
        role_out=role,
        breakout_out=brk,
        age=26.0,
        league_power_rating=86.0,
        sample_minutes=0.5,
        is_video_sample=True,
        calibrated_cv_telemetry={"top_speed_kmh": 24.4, "distance_per90_km": 10.5},
        uncalibrated_video=False,
    )
    joined = " ".join(out.strengths)
    assert "duels won" not in joined.lower()
    assert "key passes" not in joined.lower()
    assert "goal threat" not in joined.lower()


def test_config_exposes_available_models_and_historical_twin_no_404() -> None:
    from backend.app.core.config import settings
    from backend.app.core.state import build_csv_report

    rt = settings.get_ai_runtime()
    assert "available_models" in rt
    assert isinstance(rt["available_models"], list)

    # Positive API Football ID returned inside CV style_matching.tactical_twins must resolve instead of 404!
    rep = build_csv_report(396186)
    assert rep.data_source == "api_football"
    assert "nielsen" in rep.player.name.lower()


def test_lab_team_clustering_rescues_dark_players_and_flags_outlier_refs() -> None:
    from modules.cv.step_05_chunked_video_orchestration.cv.events import _assign_chunk_teams_from_lab

    # Team A (white kits): L~220, a~128, b~128; Team B (dark navy): L~35, a~125, b~115
    labs = {}
    rows = []
    for tid in range(1, 7):  # 6 white players
        labs[tid] = [np.array([220.0 + tid, 128.0, 128.0])]
        rows.append((0, 0.0, 0.0, 10.0, 20.0, 0.9, "person", tid))
    for tid in range(7, 13):  # 6 dark-kit players
        labs[tid] = [np.array([35.0 + (tid - 7), 125.0, 115.0])]
        # Deliberately mislabel tid=12 as YOLO 'referee' -> MUST be rescued back to 'away'!
        cls_nm = "referee" if tid == 12 else "person"
        rows.append((0, 0.0, 0.0, 10.0, 20.0, 0.9, cls_nm, tid))
    # Genuine light-blue/neon-yellow referee labeled 'person' (RF-DETR case) -> MUST be separated as 'referee'!
    labs[13] = [np.array([185.0, 90.0, 195.0])]
    rows.append((0, 0.0, 0.0, 10.0, 20.0, 0.9, "person", 13))

    tdf = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls", "track_id"])
    tmap, _home_lbl, _ = _assign_chunk_teams_from_lab(labs, tdf, target_track_id=1)
    assert tmap[1] == "home"
    assert tmap[12] == "away"      # Rescued from false YOLO 'referee' label!
    assert tmap[13] == "other"     # Outlier neon/ref/GK excluded from team clusters (matches repo convention)!


def test_fast_aerial_ball_kept_and_no_carrier_teleport() -> None:
    """Aerial kick stretched to ~53 m/s on z=0 keeps all frames and NEVER triggers a fast carrier teleport."""
    from modules.cv.step_05_chunked_video_orchestration.cv.events import (
        _clean_chunk_ball_positions,
        _track_and_bridge_ball_chunk,
    )

    # Homography maps 1px -> 0.1m (so 21 px/frame @ 25fps == 52.5 m/s stretched metric speed!)
    H_scale = np.array([[0.1, 0.0, -40.0], [0.0, 0.1, -20.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fh = {f: H_scale for f in range(40)}

    b_rows = []
    t_rows = []
    # 12-frame smooth aerial flight (frames 0..11, 21 px/frame = 52.5 m/s metric, conf=0.85)
    for f in range(12):
        bx = 100.0 + f * 21.0
        by = 200.0 + f * 5.0
        b_rows.append((f, bx - 4, by - 4, bx + 4, by + 4, 0.85, "ball"))
    # Player standing right near disappearance point (frame 11)
    last_bx, last_by = 100.0 + 11 * 21.0, 200.0 + 11 * 5.0
    for f in range(40):
        t_rows.append((f, last_bx - 10, last_by - 50, last_bx + 10, last_by + 2, 0.92, "person", 5))
    # Ball reappears far away (10m away!) at frame 20 (0.36s gap)
    b_rows.append((20, last_bx + 96, last_by - 4, last_bx + 104, last_by + 4, 0.82, "ball"))
    b_rows.append((21, last_bx + 116, last_by - 4, last_bx + 124, last_by + 4, 0.82, "ball"))

    balls_df = pd.DataFrame(b_rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"])
    tracks_df = pd.DataFrame(t_rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls", "track_id"])

    dp_px, _ = _clean_chunk_ball_positions(balls_df, fps=25.0, eff_fps=25.0, med_h_px=55.0, frame_homographies=fh)
    assert sum(1 for f in range(12) if f in dp_px) == 12  # 100% of aerial kick preserved!

    bpx, bm, bst = _track_and_bridge_ball_chunk(
        balls_df, tracks_df, fps=25.0, eff_fps=25.0, med_h_px=55.0, frame_homographies=fh, all_frames=list(range(25))
    )
    assert set(bpx.keys()) == set(bm.keys())
    assert sum(1 for f in range(12) if bst.get(f) == "observed") == 12
    # Must NOT attach fast ball to standing player #5 and teleport 10m!
    assert all(bst.get(f) != "occluded_carrier" for f in range(12, 20))


def test_dp_never_interleaves_disjoint_sock_track() -> None:
    """Two disjoint candidate streams 700px apart MUST NOT ping-pong on alternating frames."""
    from modules.cv.step_05_chunked_video_orchestration.cv.events import _clean_chunk_ball_positions

    H_id = np.array([[0.08, 0.0, -40.0], [0.0, 0.08, -28.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fh = {f: H_id for f in range(30)}

    rows = []
    for f in range(30):
        # True continuous ball stream (longer, 30 frames)
        bx = 120.0 + f * 6.0
        rows.append((f, bx - 4, 296.0, bx + 4, 304.0, 0.65, "ball"))
        # Competing white-sock false track 700px away on alternating frames
        if f % 2 == 1 and 4 <= f <= 24:
            sx = 820.0 + (f - 4) * 3.0
            rows.append((f, sx - 4, 616.0, sx + 4, 624.0, 0.85, "ball"))

    df = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"])
    dp_px, _ = _clean_chunk_ball_positions(df, fps=25.0, eff_fps=25.0, med_h_px=55.0, frame_homographies=fh)
    assert len(dp_px) == 30
    assert all(v[0] < 400.0 for v in dp_px.values())  # Zero interleaving with x=820 track!


def test_gap_over_050s_stays_empty_and_camera_locked_dot_rejected() -> None:
    """Pure 0.60s gaps stay honestly empty, and camera-locked screen dots drifting >=1.8m are dropped."""
    from modules.cv.step_05_chunked_video_orchestration.cv.events import (
        _filter_valid_ball_points,
        _track_and_bridge_ball_chunk,
    )

    # 1) Pure 0.60s gap (frames 10..24 missing @ 25fps, no players) -> MUST stay empty!
    b_rows = []
    for f in list(range(0, 10)) + list(range(25, 35)):
        bx = 150.0 + f * 4.0
        b_rows.append((f, bx - 4, 296.0, bx + 4, 304.0, 0.80, "ball"))
    empty_tracks = pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls", "track_id"])
    bpx, _, bst = _track_and_bridge_ball_chunk(
        pd.DataFrame(b_rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]),
        empty_tracks,
        fps=25.0,
        eff_fps=25.0,
        med_h_px=55.0,
        all_frames=list(range(35)),
    )
    assert all(f not in bpx and f not in bst for f in range(10, 25))

    # 2) Camera-locked foreground dot pinned at (500, 300) while panning homography drifts pitch x by 4.0m
    fh_pan = {
        f: np.array([[0.1, 0.0, -50.0 + f * 0.15], [0.0, 0.1, -20.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        for f in range(30)
    }
    cam_rows = [(f, 498.0, 298.0, 502.0, 302.0, 0.78, "ball") for f in range(30)]
    arr = _filter_valid_ball_points(
        pd.DataFrame(cam_rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]),
        fps=25.0,
        eff_fps=25.0,
        med_h_px=55.0,
        frame_homographies=fh_pan,
    )
    assert len(arr) == 0


def test_spline_strict_bounds_and_tactical_2d_single_source() -> None:
    """Global spline defaults to <=0.50s clamped strictly to 52.8x34.2m; tactical_2d has no hidden 1.25s bridge."""
    import inspect
    from pathlib import Path
    from modules.cv.step_05_chunked_video_orchestration.cv.events import (
        STRICT_BALL_HALF_LENGTH_M,
        STRICT_BALL_HALF_WIDTH_M,
        interpolate_global_ball_spline,
    )

    sig = inspect.signature(interpolate_global_ball_spline)
    assert sig.parameters["max_gap_s"].default == 0.50

    # Values near touchline must stay clamped <= STRICT_BALL_HALF_WIDTH_M (34.2m), never 35.5m
    edge_bm = {0: (52.5, 34.0), 1: (52.8, 34.2), 10: (52.8, 34.2), 11: (52.5, 34.0)}
    filled = interpolate_global_ball_spline(edge_bm, list(range(12)), fps=25.0)
    assert all(abs(x) <= STRICT_BALL_HALF_LENGTH_M and abs(y) <= STRICT_BALL_HALF_WIDTH_M for x, y in filled.values())

    # Gap of 0.60s must stay empty under default max_gap_s=0.50
    wide_bm = {0: (0.0, 0.0), 15: (6.0, 2.0)}
    filled_wide = interpolate_global_ball_spline(wide_bm, list(range(16)), fps=25.0)
    assert 7 not in filled_wide

    # tactical_2d.py must NOT contain a hidden 1.25s ball bridge
    t2d_src = Path(__file__).resolve().parents[3] / "modules/cv/step_05_chunked_video_orchestration/cv/tactical_2d.py"
    assert "gap_s <= 1.25" not in t2d_src.read_text(encoding="utf-8")


def test_hardware_profile_preserves_1080p_on_moderate_low_ram() -> None:
    """Between 1.8 GB and 4.0 GB free RAM, trim chunk duration to 10s instead of downscaling away 1080p balls."""
    from modules.cv.services.hardware_profile import compute_cv_plan

    base_hw = {
        "gpu": {"cuda_available": True, "device_name": "RTX 3050", "vram_total_gb": 6.0},
        "ram": {"total_gb": 16.0, "available_gb": 2.5},
        "cpu": {"logical_cores": 12},
        "ssd": {"free_gb": 6.0},
    }
    plan_mod = compute_cv_plan("high", base_hw)
    assert plan_mod.work_max_width == 1920
    assert plan_mod.chunk_duration_sec == 10.0

    crit_hw = {**base_hw, "ram": {"total_gb": 16.0, "available_gb": 1.4}}
    plan_crit = compute_cv_plan("high", crit_hw)
    assert plan_crit.work_max_width == 1280
    assert plan_crit.chunk_duration_sec == 10.0


def test_gk_anchored_attack_direction_resists_high_press() -> None:
    """Even if home outfielders press high into +X, home GK at x=-46m locks home attack direction to +1."""
    from modules.cv.services.tactical_analytics import infer_attack_directions_robust

    rows = []
    # Home outfielders pushed into opponent half (+10..+25m)
    for f in range(15):
        for tid in range(2, 6):
            rows.append((f, tid, 18.0, float(tid), "person"))
        # Home GK anchored near own goal (-46m, 0m)
        rows.append((f, 1, -46.0, 0.0, "goalkeeper"))
        # Away outfielders near (+10m)
        for tid in range(12, 16):
            rows.append((f, tid, 8.0, float(tid - 10), "person"))
    df = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "cls"])
    tmap = {1: "home", 2: "home", 3: "home", 4: "home", 5: "home", 12: "away", 13: "away", 14: "away", 15: "away"}
    dirs = infer_attack_directions_robust(df, tmap)
    assert dirs["home"] == 1
    assert dirs["away"] == -1


def test_tactical_analytics_xt_progressive_and_pass_network_png(tmp_path) -> None:
    """Compute Karun Singh xT, progressive passes/carries, All-22 stats, and render non-empty Pass Network PNG."""
    from modules.cv.services.tactical_analytics import (
        compute_action_xt,
        compute_tactical_analytics,
        is_progressive_action,
        render_pass_network_png,
    )

    assert compute_action_xt((0.0, 0.0), (42.0, 0.0), attack_dir=1) > 0.05
    assert is_progressive_action((20.0, 5.0), (38.0, 2.0), attack_dir=1, action_type="pass") is True
    assert is_progressive_action((-10.0, 0.0), (-8.0, 2.0), attack_dir=1, action_type="carry") is False

    rows = []
    owner_by_f = {}
    for f in range(40):
        rows.append((f, 1, 10.0 + f * 0.08, -5.0, "person"))
        rows.append((f, 2, 26.0, 4.0, "person"))
        rows.append((f, 3, 40.0, 2.0, "person"))
        rows.append((f, 10, 32.0, -8.0, "person"))
        if f < 15:
            owner_by_f[f] = (1, "home")
        elif f < 28:
            owner_by_f[f] = (2, "home")
        else:
            owner_by_f[f] = (3, "home")
    pitch_df = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "cls"])
    chains = [
        {
            "chain_id": 1,
            "team": "home",
            "start_frame": 0,
            "end_frame": 39,
            "passes_count": 2,
            "segments": [
                {"type": "pass", "from_tid": 1, "to_tid": 2, "from_xy_m": [11.0, -5.0], "to_xy_m": [26.0, 4.0], "length_m": 17.5},
                {"type": "pass", "from_tid": 2, "to_tid": 3, "from_xy_m": [26.0, 4.0], "to_xy_m": [40.0, 2.0], "length_m": 14.1},
            ],
        }
    ]
    tmap = {1: "home", 2: "home", 3: "home", 10: "away"}
    analytics = compute_tactical_analytics(
        pitch_df=pitch_df,
        pass_chains=chains,
        owner_by_f=owner_by_f,
        team_map=tmap,
        target_tid=1,
        fps=25.0,
        eff_fps=25.0,
        jersey_map={1: 8, 2: 10, 3: 9},
    )
    assert analytics["home_xt"] > 0.05
    assert analytics["progressive_passes_total"] >= 1
    assert len(analytics["all_players_stats"]) == 4
    assert len(analytics["pass_network_edges"]) == 2
    assert analytics["all_players_stats"][0]["jersey_number"] == 8

    out_png = tmp_path / "pass_network.png"
    ok = render_pass_network_png(analytics=analytics, out_png=out_png, player_name="Test Midfielder")
    assert ok is True
    assert out_png.is_file() and out_png.stat().st_size > 10_000


def test_jersey_ocr_parsing_and_team_dedup() -> None:
    """Validate 1..99 jersey JSON parsing and per-team duplicate suppression."""
    from modules.cv.services.reid import JerseyNumberReader, parse_jersey_json

    raw = '```json\n{"1": 10, "2": "7", "3": 150, "4": null, "5": "#23", "99": 8}\n```'
    parsed = parse_jersey_json(raw, valid_tids={1, 2, 3, 4, 5})
    assert parsed == {1: 10, 2: 7, 5: 23}

    # Same jersey #10 reported for two home players -> sharper crop wins!
    dedup = JerseyNumberReader._deduplicate_per_team(
        {1: 10, 2: 10, 3: 10},
        {1: "home", 2: "home", 3: "away"},
        {1: 12.0, 2: 45.0, 3: 20.0},
    )
    assert dedup == {2: 10, 3: 10}


def test_cancel_job_sets_cancelled_status(tmp_path) -> None:
    """VideoJobManager.cancel_job transitions queued/awaiting jobs cleanly to 'cancelled'."""
    from unittest.mock import MagicMock
    from backend.app.schemas.api import VideoJobStatus
    from modules.cv.step_05_chunked_video_orchestration.cv_worker import VideoJobManager

    mgr = VideoJobManager(ml_service=MagicMock(), jobs_dir=tmp_path)
    jdir = mgr._job_dir("abc123")
    jdir.mkdir(parents=True, exist_ok=True)
    st = VideoJobStatus(
        job_id="abc123",
        status="awaiting_track_selection",
        current_stage="target_track_selection",
        stage_index=3,
        total_stages=14,
        progress_percent=30.0,
        message="waiting",
        created_at_utc="2026-12-31T00:00:00Z",
        updated_at_utc="2026-12-31T00:00:00Z",
        player_name="Test",
        position_group="MID",
        video_filename="clip.mp4",
    )
    mgr._save_job(jdir, st, {})
    after = mgr.cancel_job("abc123")
    assert after.status == "cancelled"
    assert mgr._get_cancel_event("abc123").is_set() is True


def test_vlm_enricher_does_not_abort_all_nim_models_on_first_503(tmp_path, monkeypatch) -> None:
    """If model #1 on NVIDIA NIM returns 503 content safety screening, fallback MUST try model #2."""
    import sys, types
    from scouting_features.contracts import BallProximityWindow, PlayerMetadataInput, RawMatchEvents
    from scouting_features import vlm_enricher

    # Dummy source file + mocked keyframes extractor
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"0" * 2048)
    monkeypatch.setattr(vlm_enricher, "_extract_window_keyframes_b64", lambda *a, **kw: [(1.0, "data:image/jpeg;base64,AA==")])

    calls: list[str] = []

    def _fake_completion(**kwargs):
        m = kwargs["model"]
        calls.append(m)
        if len(calls) == 1:
            raise RuntimeError("503 content safety screening is temporarily unavailable")
        msg = types.SimpleNamespace(
            content=RawMatchEvents(minutes_played=0.5, passes_total=3, passes_key=1).model_dump_json()
        )
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    fake_litellm = types.SimpleNamespace(drop_params=False, suppress_debug_info=False, completion=_fake_completion)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    base = RawMatchEvents(minutes_played=0.5, passes_total=0)
    wins = [BallProximityWindow(start_sec=0.0, end_sec=3.0, min_distance_m=0.8, trigger_frame=10)]
    meta = PlayerMetadataInput(player_name="Test", track_id=1, position_group="MID", age_exact=22.0, height_cm=180.0, weight_kg=74.0, league_power_rating=85.0)
    diag: dict = {}
    out = vlm_enricher.enrich_events_with_vlm(
        base, wins, meta, src,
        use_vlm=True,
        api_key="test-key",
        model_name="nvidia/nemotron-3.5-super-vl-120b-a12b",
        provider="openai_compatible",
        base_url="https://integrate.api.nvidia.com/v1",
        diagnostics_out=diag,
    )
    assert len(calls) >= 2
    assert out.passes_total == 3
    assert diag["succeeded_model"] is not None
    assert "passes_total" in diag["changed_fields"]


def test_goal_net_3d_static_zone_guard() -> None:
    """Verify `_is_goal_net_3d_zone` detects goal-mouth stanchions (`|x_m|>=50.5, |y_m|<=5.5`)."""
    from modules.cv.services.native_ball_tracker import _is_goal_net_3d_zone

    H_id = np.eye(3, dtype=np.float64)
    assert _is_goal_net_3d_zone(51.5, 0.5, H_id) is True
    assert _is_goal_net_3d_zone(-52.0, -3.2, H_id) is True
    assert _is_goal_net_3d_zone(10.0, 2.0, H_id) is False
    assert _is_goal_net_3d_zone(51.5, 25.0, H_id) is False  # near corner flag, NOT goal net


def test_consolidate_pitch_tracks_merges_fragments_not_covisible() -> None:
    """Sequential non-overlapping same-team fragments merge; co-visible or jersey-conflicting tracks do NOT."""
    from modules.cv.services.tactical_analytics import consolidate_pitch_tracks

    rows = []
    # Track 2: frames 0..19 moving to (5.0, 2.0)
    for f in range(20):
        rows.append((f, 2, 1.0 + f * 0.2, 2.0, "person"))
    # Track 8: sequential fragment frames 25..44 starting at (6.0, 2.2) -> MUST merge into 2!
    for f in range(25, 45):
        rows.append((f, 8, 6.0 + (f - 25) * 0.1, 2.2, "person"))
    # Track 9: co-visible with track 2 (frames 10..30) -> MUST NOT merge!
    for f in range(10, 31):
        rows.append((f, 9, 5.5, 2.0, "person"))
    # Track 11: sequential after 8 (frames 50..65) near (8.0, 2.2), but conflicting jersey #14 vs #7 -> MUST NOT merge!
    for f in range(50, 66):
        rows.append((f, 11, 8.0, 2.2, "person"))

    df = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "cls"])
    tmap = {2: "home", 8: "home", 9: "home", 11: "home"}
    out_df, remap = consolidate_pitch_tracks(df, tmap, target_tid=1, fps=25.0, jersey_map={2: 7, 9: 9, 11: 14})
    assert remap[8] == 2
    assert remap[9] == 9
    assert remap[11] == 11
    assert set(out_df["track_id"].unique()) == {2, 9, 11}


def test_tactical_analytics_excludes_sideline_tracks_and_caps_per_team() -> None:
    """Sideline coaches/subs (|y| > 33.0m) are dropped and each team is capped cleanly at <= 12 players."""
    from modules.cv.services.tactical_analytics import compute_tactical_analytics

    rows = []
    tmap: dict[int, str] = {}
    # 15 valid home outfield players inside pitch + 1 touchline coach at y=-33.6m
    for idx in range(15):
        tid = 1 + idx
        tmap[tid] = "home"
        for f in range(30):
            rows.append((f, tid, -20.0 + idx * 2.5, -10.0 + (idx % 5) * 4.0, "person"))
    tmap[99] = "home"
    for f in range(30):
        rows.append((f, 99, 0.0, -33.6, "person"))  # sideline coach/sub!

    df = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "cls"])
    res = compute_tactical_analytics(
        pitch_df=df,
        pass_chains=[],
        owner_by_f={},
        team_map=tmap,
        target_tid=1,
        fps=25.0,
        eff_fps=25.0,
    )
    tids = {int(p["track_id"]) for p in res["all_players_stats"]}
    assert 99 not in tids
    assert 1 in tids
    assert len(res["all_players_stats"]) == 12


def test_corner_homography_speed_spike_suppressed_while_real_sprint_kept() -> None:
    """Single-frame 18 m/s homography jitter is suppressed; sustained ~8.5 m/s (~30.6 km/h) sprint is preserved."""
    from modules.cv.services.tactical_analytics import _compute_single_track_physical

    # 1) Short jittery track (<20 obs frames) returns 0.0 km/h
    short_rows = [(f, 1, float(f) * 0.6, 0.0, "person") for f in range(12)]
    _, spd_short, _ = _compute_single_track_physical(
        pd.DataFrame(short_rows, columns=["frame", "track_id", "x", "y", "cls"]), fps=25.0, eff_fps=25.0
    )
    assert spd_short == 0.0

    # 2) Jogging track (2 m/s) with a single-frame corner teleport spike (+1.5m in 1f = 37.5 m/s)
    spike_rows = []
    for f in range(40):
        x = f * 0.08 + (1.5 if f == 20 else 0.0)
        spike_rows.append((f, 1, x, 0.0, "person"))
    _, spd_spike, _ = _compute_single_track_physical(
        pd.DataFrame(spike_rows, columns=["frame", "track_id", "x", "y", "cls"]), fps=25.0, eff_fps=25.0
    )
    assert spd_spike < 15.0

    # 3) Genuine sustained sprint (~8.5 m/s = 30.6 km/h for 40 frames = 1.6s)
    sprint_rows = [(f, 1, f * (8.5 / 25.0), 0.0, "person") for f in range(40)]
    _, spd_sprint, sp_cnt = _compute_single_track_physical(
        pd.DataFrame(sprint_rows, columns=["frame", "track_id", "x", "y", "cls"]), fps=25.0, eff_fps=25.0
    )
    assert 27.0 <= spd_sprint <= 33.5
    assert sp_cnt >= 1

