"""Zero-GPU Open Tracking Data Importer (Offline Tactical Demo · Metrica · SkillCorner).

Converts open tracking clips into calibrated 2D Pitch Replays (`tactical_2d.mp4` with Voronoi
Space Control, Defensive Lines, Team Shape & Trails), extracts 41 scouting features, runs all
3 production ML scouting models, and persists a complete job in the standard job store.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from backend.app.core.config import settings
from backend.app.schemas.api import (
    FeatureFieldProvenance,
    FullPlayerReport,
    PhysicalTelemetrySummary,
    PlayerSummary,
    PositionML,
    TacticalReplaySummary,
    VideoEventEvidence,
    VideoJobStatus,
    VideoReportResponse,
)
from backend.app.services.ml_service import MLScoutingService

if str(settings.pitch_replay_dir / "src") not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir / "src"))
if str(settings.pitch_replay_dir) not in sys.path:
    sys.path.insert(0, str(settings.pitch_replay_dir))
if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))

from pitch_replay.stats import track_kinematics  # noqa: E402
from pitch_replay.synthetic import synthetic_clip  # noqa: E402
from pitch_replay.tracking import DEFAULT_TEAM_COLOURS, FRAME_COLUMNS, Clip, MatchMeta, TeamMeta  # noqa: E402
from scouting_features.contracts import PlayerMetadataInput  # noqa: E402
from scouting_features.feature_builder import build_player_feature_vector  # noqa: E402
from scouting_features.tracking_events import extract_events_from_clip  # noqa: E402
from src.preprocessing import INPUT_COLS_41  # noqa: E402

from .tactical_2d import render_tactical_replay

OpenTrackingSource = Literal["offline_demo", "metrica", "skillcorner"]

METRICA_BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"


def _load_metrica_direct_csv(match_id: int, start_s: float, end_s: float) -> Clip:
    """Zero-dependency direct importer for Metrica Sports public GitHub Sample Game 1 or 2."""
    if match_id not in (1, 2):
        raise ValueError("Direct Metrica importer supports open sample match_id 1 or 2 (install `kloppy` for other IDs).")
    game_dir = f"Sample_Game_{match_id}"
    url_home = f"{METRICA_BASE}/{game_dir}/{game_dir}_RawTrackingData_Home_Team.csv"
    url_away = f"{METRICA_BASE}/{game_dir}/{game_dir}_RawTrackingData_Away_Team.csv"

    def _fetch_csv(url: str) -> list[list[str]]:
        req = urllib.request.Request(url, headers={"User-Agent": "NewGalacticos-OpenTracking/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            text = resp.read().decode("utf-8-sig", errors="replace")
        return list(csv.reader(io.StringIO(text)))

    h_rows = _fetch_csv(url_home)
    a_rows = _fetch_csv(url_away)
    if len(h_rows) < 5 or len(a_rows) < 5:
        raise ValueError("Metrica open tracking CSV returned insufficient rows.")

    fps = 25.0
    pitch_l, pitch_w = 105.0, 68.0
    start_f = max(1, int(round(start_s * fps)))
    end_f = max(start_f + 25, int(round(end_s * fps)))

    def _parse_side(rows: list[list[str]], role_key: str, id_offset: int, include_ball: bool) -> list[tuple]:
        header_jerseys = rows[1]
        col_headers = rows[2]
        player_cols: list[tuple[int, int]] = []
        ball_col: Optional[int] = None
        for idx in range(3, len(col_headers) - 1, 2):
            lbl = (col_headers[idx] or "").strip().lower()
            if "ball" in lbl:
                ball_col = idx
                break
            j_str = (header_jerseys[idx] if idx < len(header_jerseys) else "").strip()
            j_num = int(j_str) if j_str.isdigit() else (idx // 2)
            player_cols.append((id_offset + j_num, idx))

        out: list[tuple] = []
        for row in rows[3:]:
            if len(row) < 5:
                continue
            try:
                f = int(float(row[1]))
            except ValueError:
                continue
            if f < start_f or f > end_f:
                continue
            rel_f = f - start_f
            t_s = rel_f / fps
            for tid, cx in player_cols:
                if cx + 1 < len(row) and row[cx] and row[cx + 1]:
                    try:
                        nx, ny = float(row[cx]), float(row[cx + 1])
                        if math.isfinite(nx) and math.isfinite(ny):
                            out.append((rel_f, t_s, tid, role_key, (nx - 0.5) * pitch_l, (ny - 0.5) * pitch_w, True, 1.0))
                    except ValueError:
                        pass
            if include_ball and ball_col is not None and ball_col + 1 < len(row) and row[ball_col] and row[ball_col + 1]:
                try:
                    bx, by = float(row[ball_col]), float(row[ball_col + 1])
                    if math.isfinite(bx) and math.isfinite(by):
                        out.append((rel_f, t_s, 999, "ball", (bx - 0.5) * pitch_l, (by - 0.5) * pitch_w, True, 1.0))
                except ValueError:
                    pass
        return out

    rows_all = _parse_side(h_rows, "home", 0, include_ball=True) + _parse_side(a_rows, "away", 100, include_ball=False)
    if not rows_all:
        raise ValueError(f"No Metrica frames found between {start_s}s and {end_s}s.")

    df = pd.DataFrame(rows_all, columns=FRAME_COLUMNS)
    n_f = int(df["frame"].max()) + 1
    meta = MatchMeta(
        fps=fps,
        home=TeamMeta("Metrica Home", DEFAULT_TEAM_COLOURS["home"]),
        away=TeamMeta("Metrica Away", DEFAULT_TEAM_COLOURS["away"]),
        source=f"Metrica Open Data — Game {match_id} ({start_s:.0f}s–{end_s:.0f}s)",
        n_frames=n_f,
        segments=[],
        pitch_length=pitch_l,
        pitch_width=pitch_w,
        home_attacks="right",
    )
    return Clip(meta=meta, frames=df)


def _load_open_clip(source: OpenTrackingSource, match_id: int, start_s: float, end_s: float) -> Clip:
    if source == "offline_demo":
        dur = max(4.0, min(30.0, float(end_s - start_s) if end_s > start_s else 12.0))
        return synthetic_clip(seconds=dur, fps=25.0, seed=max(0, int(match_id)))

    if source == "metrica":
        try:
            from pitch_replay.importers import import_open_data

            return import_open_data("metrica", match_id=match_id, start_s=start_s, end_s=end_s)
        except Exception:
            return _load_metrica_direct_csv(match_id=match_id, start_s=start_s, end_s=end_s)

    if source == "skillcorner":
        try:
            from pitch_replay.importers import import_open_data

            return import_open_data("skillcorner", match_id=match_id, start_s=start_s, end_s=end_s)
        except ImportError as exc:
            raise ValueError(
                "SkillCorner importer requires the optional `kloppy` package (`pip install kloppy`). "
                "Use `offline_demo` or `metrica` (Sample Game 1/2) right away with zero extra dependencies."
            ) from exc
    raise ValueError(f"Unsupported open tracking source: {source}")


def run_open_tracking_import_job(
    *,
    source: OpenTrackingSource,
    match_id: int,
    start_s: float,
    end_s: float,
    player_name: str,
    position_group: PositionML,
    player_age: float,
    height_cm: float,
    weight_kg: float,
    league_power_rating: float,
    target_track_id: Optional[int],
    jobs_dir: Path,
    ml_service: MLScoutingService,
) -> tuple[VideoJobStatus, VideoReportResponse]:
    """Import an open tracking clip (zero GPU), render 2D tactical replay, and produce full 3-model report."""
    clip = _load_open_clip(source=source, match_id=match_id, start_s=start_s, end_s=end_s)
    df = clip.frames
    if df.empty:
        raise ValueError("Imported tracking clip contains zero rows.")

    players_only = df[(df["role"].isin(["home", "away"])) & (df["observed"])].copy()
    if players_only.empty:
        raise ValueError("Imported tracking clip has no observed players.")

    avail_tids = [int(t) for t in players_only["track_id"].unique()]
    if target_track_id is not None and int(target_track_id) in avail_tids:
        chosen_tid = int(target_track_id)
    elif source == "offline_demo" and 6 in avail_tids:
        # Track #6 is an active midfield ball-holder in synthetic_clip
        chosen_tid = 6
    else:
        home_sub = players_only[players_only["role"] == "home"]
        counts = (home_sub if not home_sub.empty else players_only).groupby("track_id").size().sort_values(ascending=False)
        chosen_tid = int(counts.index[0])

    job_id = f"open_{uuid.uuid4().hex[:8]}"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract events + kinematics using pitch_replay engine
    raw_events, windows = extract_events_from_clip(clip, chosen_tid)
    fps = float(clip.meta.fps or 25.0)
    n_frames = int(clip.meta.n_frames or (int(df["frame"].max()) + 1))
    duration_sec = round(n_frames / max(1.0, fps), 2)

    t_df = df[(df["track_id"] == chosen_tid) & (df["observed"])].sort_values("frame")
    hm_step = max(1, len(t_df) // 180) if len(t_df) > 0 else 1
    hm_pts = [
        [round(float(r.x + clip.meta.pitch_length / 2.0), 2), round(float(r.y + clip.meta.pitch_width / 2.0), 2)]
        for r in t_df.iloc[::hm_step].itertuples(index=False)
    ]

    kin = track_kinematics(clip)
    t_kin = kin[kin["track_id"] == chosen_tid]
    dist_m = float(t_kin["cum_distance_m"].max()) if not t_kin.empty else 0.0
    dist_km = round(dist_m / 1000.0, 3)

    # 2. Render 2D Tactical Pitch Replay MP4 (Voronoi Space Control · Def Lines · Shape · Trails · Sprints)
    obs_people = df[(df["role"] != "ball") & (df["observed"])].copy()
    pitch_df = obs_people[["frame", "track_id", "x", "y"]].copy()
    pitch_df["team"] = obs_people["role"].astype(str)
    pitch_df["cls"] = obs_people["role"].map(lambda r: "referee" if r == "referee" else "person")
    team_map = {int(tid): str(r) for tid, r in obs_people.groupby("track_id")["role"].first().items()}

    ball_rows = df[(df["role"] == "ball") & (df["observed"])]
    ball_pitch = {
        int(r.frame): (float(r.x), float(r.y))
        for r in ball_rows.itertuples(index=False)
        if np.isfinite(float(r.x)) and np.isfinite(float(r.y))
    }

    tact_mp4 = job_dir / "tactical_2d.mp4"
    tact_raw = job_dir / "tactical_2d_raw.mp4"
    tact_dict = render_tactical_replay(
        pitch_df=pitch_df,
        ball_pitch=ball_pitch,
        team_map=team_map,
        target_tid=chosen_tid,
        fps=fps,
        out_2d_mp4=tact_mp4,
        fallback_raw_2d=tact_raw,
        player_name=player_name,
        crf=20,
        pitch_length=float(clip.meta.pitch_length),
        pitch_width=float(clip.meta.pitch_width),
    )
    tact_summary = TacticalReplaySummary(**tact_dict)

    # 3. Build 41-feature vector & run all 3 production ML models
    meta_in = PlayerMetadataInput(
        player_name=player_name,
        track_id=chosen_tid,
        position_group=position_group,
        age_exact=player_age,
        height_cm=height_cm,
        weight_kg=weight_kg,
        league_power_rating=league_power_rating,
    )
    feat_vec = build_player_feature_vector(raw_events, meta_in)
    ml_dict = feat_vec.to_ml_dict()
    prov = [
        FeatureFieldProvenance(
            name=col,
            value=ml_dict[col],
            provenance=("observed" if col in ("position_group", "height_cm", "weight_kg") else ("derived" if ml_dict[col] is not None else "unavailable_imputed")),
            note=("Metadata biometric" if col in ("position_group", "height_cm", "weight_kg") else ("Derived from calibrated open tracking data" if ml_dict[col] is not None else "Unattempted action in window; MNAR imputed")),
        )
        for col in INPUT_COLS_41
    ]

    models_out = ml_service.predict_all(
        ml_dict,
        player_name=player_name,
        age=player_age,
        league_power_rating=league_power_rating,
        sample_minutes=raw_events.minutes_played,
        is_video_sample=True,
        calibrated_cv_telemetry={
            "top_speed_kmh": round(raw_events.top_speed_kmh, 2),
            "distance_per90_km": round(raw_events.distance_per90_km, 2),
            "sprint_count_per90": round(raw_events.sprint_count_per90, 2),
        },
        uncalibrated_video=False,
    )

    csv_pg = {"DEF": "DF", "MID": "MF", "FWD": "FW"}.get(position_group, "MF")
    src_title = clip.meta.source or f"Open Tracking ({source})"
    summary = PlayerSummary(
        player_id=-abs(hash(job_id) % 1_000_000_000),
        name=player_name,
        age=int(round(player_age)),
        team=f"Open Tracking ({source.replace('_', ' ').title()})",
        league=src_title,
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
        shots_p90=round(float(ml_dict["shots_total_per90"] or 0.0), 2),
        passes_p90=round(float(ml_dict["passes_total_per90"] or 0.0), 1),
        chances_created_p90=round(float(ml_dict["passes_key_per90"] or 0.0), 2),
        tackles_p90=round(float(ml_dict["tackles_total_per90"] or 0.0), 2),
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    telemetry = PhysicalTelemetrySummary(
        calibrated_pitch_metres=True,
        calibration_note=f"Exact calibrated open tracking data ({src_title}; 100% 2D pitch coordinates in metres).",
        observed_duration_sec=round(raw_events.minutes_played * 60.0, 2),
        active_minutes=round(raw_events.minutes_played, 4),
        usable_frame_coverage_pct=100.0,
        target_visibility_pct=round((len(t_df) / max(1, n_frames)) * 100.0, 1),
        calibration_valid_pct=100.0,
        top_speed_kmh=round(raw_events.top_speed_kmh, 2),
        distance_km=dist_km,
        distance_per90_km=round(raw_events.distance_per90_km, 2),
        sprint_count_per90=round(raw_events.sprint_count_per90, 2),
        heatmap_points_m=hm_pts,
    )

    ev_list = [
        VideoEventEvidence(
            event_id=f"win_{idx+1:02d}",
            event_type="ball_proximity_interaction",
            start_sec=w.start_sec,
            end_sec=w.end_sec,
            trigger_frame=w.trigger_frame,
            min_distance_m=w.min_distance_m,
            source="heuristic_calibrated",
            note=f"Track #{chosen_tid} within {w.min_distance_m:.2f}m of ball ({w.start_sec:.1f}s–{w.end_sec:.1f}s).",
        )
        for idx, w in enumerate(windows[:12])
    ]

    full_report = FullPlayerReport(
        report_id=f"rep_open_{job_id[-8:]}",
        generated_at_utc=now_iso,
        data_source="cv_video_extraction",
        source_label=f"Open Tracking Data ({source.replace('_', ' ').title()})",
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
            "top_speed_kmh": round(raw_events.top_speed_kmh, 2),
            "distance_per90_km": round(raw_events.distance_per90_km, 2),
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
        limitations=[
            f"Imported {duration_sec:.1f}s calibrated tracking window from `{source}` (Track #{chosen_tid}). Short clips amplify per-90 rates.",
        ],
    )

    job_status = VideoJobStatus(
        job_id=job_id,
        status="completed",
        current_stage="completed",
        stage_index=14,
        total_stages=14,
        progress_percent=100.0,
        message=f"Open tracking import ({source}) + 2D tactical replay + 3 ML models completed.",
        created_at_utc=now_iso,
        updated_at_utc=now_iso,
        player_name=player_name,
        position_group=position_group,
        video_filename=f"{source}_match{match_id}.tracking",
        duration_sec=duration_sec,
        fps=round(fps, 2),
        n_frames=n_frames,
        calibrated=True,
        selected_track_id=chosen_tid,
    )

    tact_url = f"/api/jobs/{job_id}/assets/tactical_2d.mp4" if tact_summary.tactical_2d_generated else None
    resp = VideoReportResponse(
        job=job_status,
        telemetry=telemetry,
        raw_event_counts=raw_events.model_dump(),
        event_evidence=ev_list,
        overlay_video_url=tact_url,
        tactical_2d_video_url=tact_url,
        side_by_side_video_url=None,
        tactical_summary=tact_summary,
        scouting_report=full_report,
    )

    (job_dir / "report.json").write_text(resp.model_dump_json(indent=2), encoding="utf-8")
    (job_dir / "job.json").write_text(
        json.dumps({"status_model": job_status.model_dump(), "internal": {"source": source, "match_id": match_id}}, indent=2),
        encoding="utf-8",
    )
    return job_status, resp
