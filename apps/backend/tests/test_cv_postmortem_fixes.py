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


def test_wasb_letterbox_unpads_round_ball_accurately() -> None:
    from modules.cv.step_01_detection_of_football.wasb_ball import WasbBallDetector, _extract_heatmap_peaks

    det = WasbBallDetector.__new__(WasbBallDetector)
    det.inp_w, det.inp_h = 512, 288

    # Ultra-wide pitch-band crop (1280x432) -> scale = 512/1280 = 0.4, pad_y = (288 - 173)//2 = 57
    dummy = np.zeros((432, 1280, 3), dtype=np.uint8)
    _arr, (scale, pad_x, pad_y) = det._prep_frame_letterbox(dummy)
    assert abs(scale - 0.4) < 1e-6
    assert pad_x == 0.0
    assert 56.0 <= pad_y <= 58.0

    # Place heatmap peak at center of original (640, 216) -> heatmap pixel (256, 143)
    hm = np.zeros((288, 512), dtype=np.float32)
    hx = int(round(640.0 * scale + pad_x))
    hy = int(round(216.0 * scale + pad_y))
    hm[hy, hx] = 0.92
    peaks = _extract_heatmap_peaks(hm, orig_w=1280, orig_h=432, score_thresh=0.5, letterbox_meta=(scale, pad_x, pad_y))
    assert len(peaks) == 1
    cx = (peaks[0][0] + peaks[0][2]) * 0.5
    cy = (peaks[0][1] + peaks[0][3]) * 0.5
    assert abs(cx - 640.0) <= 2.5
    assert abs(cy - 216.0) <= 2.5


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
