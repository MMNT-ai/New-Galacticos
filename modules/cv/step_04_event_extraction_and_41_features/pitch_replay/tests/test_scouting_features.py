"""End-to-end verification tests for `scouting_features` on `pitch-replay`."""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import DEFAULT_TEAM_COLOURS, Clip, FRAME_COLUMNS, MatchMeta, TeamMeta

from scouting_features.cli import main as cli_main
from scouting_features.contracts import (
    BOUNDED_PCT_FIELDS,
    ML_INPUT_COLUMNS_41,
    PlayerFeatureVector,
    PlayerMetadataInput,
    RawMatchEvents,
)
from scouting_features.feature_builder import build_player_feature_vector, export_player_features
from scouting_features.tracking_events import extract_events_from_clip, load_tracking_clip
from scouting_features.vlm_enricher import enrich_events_with_vlm


def _build_action_clip() -> Clip:
    """Create a deterministic tracking clip exercising passes, tackles, interceptions, dribbles, and shots."""
    fps = 25.0
    n_frames = 250  # 10 seconds
    rows: list[tuple] = []

    for f in range(n_frames):
        t = f / fps
        # Default anchor positions: target player 7 (home) + teammate 10 (home) + opponents 17, 18 (away)
        h7_x, h7_y = 0.0, 0.0
        h10_x, h10_y = 40.0, 5.0  # teammate inside opponent penalty box (x >= 36.0, |y| <= 20.16)
        a17_x, a17_y = 12.0, 12.0
        a18_x, a18_y = -20.0, 10.0

        # Sequence 1 (0-2.0s): away 18 holds ball, then home 7 tackles within < 2.0m
        if f < 25:
            bx, by = a18_x + 0.5, a18_y
            h7_x, h7_y = a18_x + 1.4, a18_y
        elif f < 50:
            # Home 7 steals near opponent (< 2.0m) -> tackle + duel won
            h7_x, h7_y = a18_x + 0.3, a18_y
            bx, by = h7_x + 0.4, h7_y

        # Sequence 2 (2.0-4.0s): home 7 dribbles past opponent 17 (< 2.5m) while progressing >= 2m
        elif f < 100:
            prog = (f - 50) * 0.12  # moves 6m across midfield
            h7_x, h7_y = 5.0 + prog, 0.0
            a17_x, a17_y = 8.0, 1.5  # defender approaches < 2.5m mid-dribble
            bx, by = h7_x + 0.4, h7_y

        # Sequence 3 (4.0-5.6s): home 7 passes into penalty box to teammate 10 -> key pass + pass
        elif f < 140:
            h7_x, h7_y = 15.0, 0.0
            bx, by = h10_x - 0.5, h10_y

        # Sequence 4 (5.6-7.0s): teammate 10 shoots with velocity spike > 14 m/s toward goal (+52.5, 0)
        elif f < 175:
            dt_shot = (f - 140) / fps
            h7_x, h7_y = 20.0, 2.0
            # Fast shot on target toward (52.5, 1.0)
            bx = h10_x + min(12.0, dt_shot * 20.0)
            by = h10_y - min(4.0, dt_shot * 6.5)

        # Sequence 5 (7.0-10.0s): away 17 holds ball unchallenged then home 7 intercepts across field (> 2.0m)
        elif f < 205:
            a17_x, a17_y = -10.0, -8.0
            bx, by = a17_x + 0.5, a17_y
            h7_x, h7_y = 2.0, -8.0
        else:
            # Home 7 intercepts cleanly with opponent a17 > 2.0m away
            a17_x, a17_y = -10.0, -8.0
            h7_x, h7_y = 0.0, -8.0
            bx, by = h7_x + 0.4, h7_y

        rows.extend([
            (f, t, 7, "home", float(h7_x), float(h7_y), True, 1.0),
            (f, t, 10, "home", float(h10_x), float(h10_y), True, 1.0),
            (f, t, 17, "away", float(a17_x), float(a17_y), True, 1.0),
            (f, t, 18, "away", float(a18_x), float(a18_y), True, 1.0),
            (f, t, 24, "ball", float(bx), float(by), True, 1.0),
        ])

    meta = MatchMeta(
        fps=fps,
        home=TeamMeta("Home FC", DEFAULT_TEAM_COLOURS["home"]),
        away=TeamMeta("Away FC", DEFAULT_TEAM_COLOURS["away"]),
        source="Synthetic action sequence",
        n_frames=n_frames,
        segments=[],
        home_attacks="right",
    )
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))


def test_offline_synthetic_demo_end_to_end(tmp_path: Path):
    """Run full pipeline on pitch-replay's built-in synthetic_clip() and print generated vector."""
    clip = synthetic_clip()
    events, windows = extract_events_from_clip(clip, track_id=6)
    assert events.minutes_played > 0.0
    assert events.passes_total >= 1
    assert events.team_passes >= events.passes_total
    assert len(windows) >= 1

    meta = PlayerMetadataInput(
        player_name="Synthetic Midfielder #6",
        track_id=6,
        position_group="MID",
        age_exact=21.5,
        height_cm=178.0,
        weight_kg=72.0,
    )
    fv = build_player_feature_vector(events, meta)
    json_path, csv_path = export_player_features(fv, tmp_path)

    df = pd.read_csv(csv_path)
    assert list(df.columns) == list(ML_INPUT_COLUMNS_41)
    assert len(df.columns) == 41
    assert df.shape == (1, 41)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for col in ML_INPUT_COLUMNS_41:
        assert col in payload
        v = payload[col]
        if isinstance(v, float):
            assert math.isfinite(v), f"Non-finite value for {col}: {v}"
            if col in BOUNDED_PCT_FIELDS:
                assert 0.0 <= v <= 100.0, f"Out-of-bounds pct {col}: {v}"

    # Zero-denominator ratios (e.g., 0 shots in 10s synthetic demo) must be None / NaN (never inf or 0.0%)
    assert payload["shot_on_target_pct"] is None
    assert payload["non_penalty_conversion_pct"] is None
    assert pd.isna(df.loc[0, "shot_on_target_pct"])
    assert pd.isna(df.loc[0, "non_penalty_conversion_pct"])

    print("\n=== Synthetic Demo 41-Column Feature Output ===")
    print(json.dumps(fv.to_ml_dict(), indent=2))


def test_zero_denominator_and_bounded_pct_hygiene():
    """Ensure zero-denominator MNAR behavior returns None/NaN and zero inf values."""
    meta = PlayerMetadataInput(
        player_name="Zero Denom Check",
        track_id=9,
        position_group="FWD",
        age_exact=20.0,
        height_cm=182.0,
        weight_kg=76.0,
    )
    raw = RawMatchEvents(
        minutes_played=45.0,
        passes_total=0,
        passes_key=0,
        shots_total=0,
        shots_on=0,
        dribbles_attempts=0,
        dribbles_success=0,
        duels_total=0,
        duels_won=0,
        fouls_drawn=0,
        fouls_committed=0,
        team_goals=0,
        team_assists=0,
        team_shots=0,
        team_key_passes=0,
        team_passes=0,
    )
    fv = build_player_feature_vector(raw, meta)
    ml_df = fv.to_ml_dataframe()

    assert list(ml_df.columns) == list(ML_INPUT_COLUMNS_41)
    assert len(ml_df.columns) == 41
    for col in BOUNDED_PCT_FIELDS:
        assert pd.isna(ml_df.loc[0, col]), f"Expected NaN when denominator=0 for {col}"

    numeric_vals = ml_df.drop(columns=["position_group"]).to_numpy(dtype=float)
    assert not np.isinf(numeric_vals).any()
    assert fv.playmaking_to_shooting_ratio == 0.0


def test_heuristic_tracking_events_on_action_sequences():
    """Verify heuristic extractor detects pass, key pass, dribble, tackle, interception, and shot."""
    clip = _build_action_clip()
    events, windows = extract_events_from_clip(clip, track_id=7)

    assert events.passes_total >= 1
    assert events.passes_key >= 1
    assert events.dribbles_attempts >= 1
    assert events.dribbles_success >= 1
    assert events.tackles_total >= 1
    assert events.tackles_interceptions >= 1
    assert events.duels_won >= 2
    assert events.team_shots >= 1
    assert len(windows) >= 1


def test_vlm_enricher_graceful_fallback(monkeypatch):
    """Ensure VLM enricher safely returns heuristics without GEMINI_API_KEY or when disabled."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    clip = synthetic_clip()
    events, windows = extract_events_from_clip(clip, track_id=6)
    meta = PlayerMetadataInput(
        player_name="Fallback Player",
        track_id=6,
        position_group="MID",
        age_exact=22.0,
        height_cm=180.0,
        weight_kg=74.0,
    )

    assert enrich_events_with_vlm(events, windows, meta, use_vlm=False) == events
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = enrich_events_with_vlm(events, windows, meta, use_vlm=True)
    assert res == events
    assert len(caught) >= 1


def test_cli_with_csv_clip_and_synthetic(tmp_path: Path):
    """Test CLI invocation both on synthetic demo and on CSV tracking input."""
    out_syn = tmp_path / "out_syn"
    rc = cli_main([
        "--tracking", "synthetic",
        "--track-id", "6",
        "--position", "MID",
        "--age", "21.5",
        "--height", "178",
        "--weight", "72",
        "--output-dir", str(out_syn),
    ])
    assert rc == 0
    assert (out_syn / "player_features.json").exists()
    assert (out_syn / "player_features.csv").exists()
    assert (out_syn / "ball_proximity_windows.json").exists()
    assert (out_syn / "raw_events.json").exists()

    df_syn = pd.read_csv(out_syn / "player_features.csv")
    assert list(df_syn.columns) == list(ML_INPUT_COLUMNS_41)

    # Also test loading tracking from folder containing match.json + frames.csv
    csv_folder = tmp_path / "csv_clip"
    csv_folder.mkdir()
    clip = _build_action_clip()
    (csv_folder / "match.json").write_text(
        json.dumps({
            "format_version": clip.meta.format_version,
            "fps": clip.meta.fps,
            "n_frames": clip.meta.n_frames,
            "source": clip.meta.source,
            "home": {"name": clip.meta.home.name, "colour": clip.meta.home.colour},
            "away": {"name": clip.meta.away.name, "colour": clip.meta.away.colour},
            "pitch_length": clip.meta.pitch_length,
            "pitch_width": clip.meta.pitch_width,
            "segments": [],
            "home_attacks": clip.meta.home_attacks,
        }),
        encoding="utf-8",
    )
    clip.frames.to_csv(csv_folder / "frames.csv", index=False)
    loaded = load_tracking_clip(csv_folder)
    assert loaded.meta.n_frames == clip.meta.n_frames

    out_csv = tmp_path / "out_csv"
    rc2 = cli_main([
        "--tracking", str(csv_folder),
        "--track-id", "7",
        "--position", "MID",
        "--age", "21.5",
        "--height", "178",
        "--weight", "72",
        "--output-dir", str(out_csv),
    ])
    assert rc2 == 0
    df_csv = pd.read_csv(out_csv / "player_features.csv")
    assert list(df_csv.columns) == list(ML_INPUT_COLUMNS_41)
