"""End-to-end backend tests for New Galácticos (exact ML/CSV/CV reuse + new UI features)."""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT / "apps"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services import cv_service
from backend.app.services.gemini_lookup import _classify_gemini_error
from backend.app.services.ml_service import MLScoutingService
from pitch_replay.extract.detect import DET_COLUMNS
from scouting_features.contracts import ML_INPUT_COLUMNS_41, PlayerMetadataInput, RawMatchEvents
from scouting_features.feature_builder import build_player_feature_vector


def test_health_and_counts():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        b = r.json()
        assert b["status"] == "ok"
        assert b["brand"] == "New Galácticos"
        assert b["ml_loaded"] is True
        assert b["datasets"]["api_football"]["unique_players"] == 7033
        assert b["datasets"]["nextgen"]["total_rows"] == 17730
        assert b["datasets"]["nextgen"]["unique_players"] == 17724


def test_search_age_value_filters_and_report_extras():
    with TestClient(app) as client:
        # 1. Verify API Football pool (41/41 features + 100% photos + full name alias lookup)
        r_api = client.get("/api/players/search", params={"q": "Florian Wirtz", "dataset": "api_football"})
        assert r_api.status_code == 200
        api_items = r_api.json()["items"]
        assert len(api_items) >= 1
        wirtz = api_items[0]
        assert "Wirtz" in wirtz["name"]
        assert wirtz["photo_url"] and wirtz["photo_url"].startswith("https://")
        rep_api = client.get(f"/api/players/{wirtz['player_id']}").json()
        assert rep_api["data_source"] == "api_football"
        obs_cnt = sum(1 for fp in rep_api["feature_provenance"] if fp["provenance"] == "observed")
        assert obs_cnt >= 39, f"Expected full API Football observed features, got {obs_cnt}/41"
        assert rep_api["models"]["tactical_role"]["primary_role"] == "Advanced_Playmaker_10"

        # 2. Verify NextGen 2025/26 pool (17.7k + Market Value €M filter)
        r = client.get("/api/players/search", params={"q": "Alvaro Montoro", "dataset": "nextgen", "max_age": 25, "max_value_eur": 30_000_000})
        assert r.status_code == 200
        items = r.json()["items"]
        assert len(items) >= 1
        assert items[0]["name"] == "Álvaro Montoro"

        rep = client.get(f"/api/players/{items[0]['player_id']}").json()
        assert rep["data_source"] == "local_csv"
        assert rep["ml_supported"] is True
        assert rep["models"]["tactical_role"]["primary_role"]
        assert len(rep["models"]["tactical_role"]["secondary_role_probabilities"]) >= 1
        assert len(rep["models"]["style_matching"]["tactical_twins"]) == 5
        assert len(rep["extras"]["radar_axes"]) == 6
        assert len(rep["extras"]["median_rows"]) >= 4
        assert rep["extras"]["value_model"]["verdict"] in ("Bargain", "Fair Value", "Premium", "Unavailable")


def test_budget_xi_analyst_and_ask_guard():
    with TestClient(app) as client:
        xi = client.get("/api/scout/budget-xi", params={"formation": "4-3-3", "budget_eur": 50_000_000, "max_age": 25})
        assert xi.status_code == 200
        assert len(xi.json()["slots"]) == 11

        an = client.post("/api/scout/analyst", json={"player_id": 1607035, "mode": "bargain", "lang": "ar"})
        assert an.status_code == 200
        assert an.json()["text"]

        ask = client.post("/api/scout/ask", json={"player_id": 1607035, "question": "What is his salary and second nationality?", "lang": "en"})
        assert ask.status_code == 200
        assert "not" in ask.json()["answer"].lower()


def test_twins_clickable_and_stats_resolved():
    with TestClient(app) as client:
        rep = client.get("/api/players/1114554").json()
        assert rep["player"]["name"] == "Yusuf Demir"
        twins = rep["models"]["style_matching"]["tactical_twins"]
        assert len(twins) == 5

        # #1 twin (J. Ferreira) must populate Violet radar & Head-to-Head instead of N/A
        assert any(ax["twin"] is not None for ax in rep["extras"]["radar_axes"])
        assert any(row["twin"] is not None for row in rep["extras"]["median_rows"])

        # Every twin player card ID must open cleanly via GET /api/players/{id} (including abbreviated I. Perišić -> 163670 and catalog twins)
        perisic = next(t for t in twins if "Peri" in t["player_name"])
        assert perisic["player_id"] == 163670
        for tw in twins[:3]:
            r_tw = client.get(f"/api/players/{tw['player_id']}")
            assert r_tw.status_code == 200, f"Twin {tw['player_name']} ({tw['player_id']}) failed: {r_tw.text}"
            assert r_tw.json()["ml_supported"] is True


def test_ai_config_masking_autodetect_and_spoofed_upload():
    old_rt = settings.get_ai_runtime()
    try:
        with TestClient(app) as client:
            # Verify auto-detection when Groq key is pasted even under Gemini tab
            u_groq = client.put("/api/settings/ai-config", json={
                "provider": "gemini",
                "api_key": "gsk_testgroqkey1234",
                "verify": False,
            })
            assert u_groq.status_code == 200
            assert u_groq.json()["provider"] == "openai_compatible"
            assert "groq.com" in (u_groq.json()["base_url"] or "")
            assert u_groq.json()["masked_key"] == "••••••••1234"
            assert "gsk_testgroqkey" not in u_groq.text

            # Verify sk-proj- OpenAI key overrides accidental Groq preset URL & model
            u_oai = client.put("/api/settings/ai-config", json={
                "provider": "openai_compatible",
                "api_key": "sk-proj-testoai5678",
                "base_url": "https://api.groq.com/openai/v1",
                "model_name": "llama-3.3-70b-versatile",
                "verify": False,
            })
            assert u_oai.status_code == 200
            assert "openai.com" in (u_oai.json()["base_url"] or "")
            assert u_oai.json()["model_name"] == "gpt-4o-mini"

            # Verify omitting api_key preserves active key when switching model
            u_keep = client.put("/api/settings/ai-config", json={
                "provider": "openai_compatible",
                "api_key": None,
                "base_url": "https://api.openai.com/v1",
                "model_name": "gpt-4.1-mini",
                "verify": False,
            })
            assert u_keep.status_code == 200
            assert u_keep.json()["configured"] is True
            assert u_keep.json()["masked_key"] == "••••••••5678"
            assert u_keep.json()["model_name"] == "gpt-4.1-mini"

            u = client.put("/api/settings/ai-config", json={
                "provider": "openai_compatible",
                "api_key": "sk-or-testkey9876",
                "base_url": "https://openrouter.ai/api/v1",
                "model_name": "deepseek/deepseek-chat",
                "verify": False,
            })
            assert u.status_code == 200
            assert u.json()["configured"] is True
            assert u.json()["masked_key"] == "••••••••9876"
            assert "sk-or-testkey" not in u.text

            err_msg = _classify_gemini_error(
                "403 PERMISSION_DENIED. {'error': {'code': 403, 'message': 'The Gemini API free tier is not available for this project.'}}"
            )
            assert "free tier" in err_msg.lower()
            assert "groq" in err_msg.lower()

            fake = io.BytesIO(b"plain text disguised as video " * 40)
            up = client.post(
                "/api/video/analyze-upload",
                data={"player_name": "Test", "position_group": "MID", "player_age": "21"},
                files={"file": ("fake.mp4", fake, "video/mp4")},
            )
            assert up.status_code == 400
    finally:
        settings.set_ai_config(
            provider=old_rt["provider"] or "none",  # type: ignore[arg-type]
            api_key=old_rt["api_key"],
            base_url=old_rt["base_url"],
            model_name=old_rt["model"],
        )


def test_chunk_event_aggregation_and_41_feature_normalization():
    c1 = RawMatchEvents(
        minutes_played=0.75,
        passes_total=4,
        passes_key=1,
        shots_total=1,
        dribbles_attempts=1,
        dribbles_success=1,
        tackles_total=1,
        duels_total=2,
        duels_won=1,
        team_passes=8,
    )
    c2 = RawMatchEvents(
        minutes_played=0.75,
        passes_total=5,
        passes_key=1,
        shots_total=0,
        dribbles_attempts=1,
        dribbles_success=0,
        tackles_interceptions=1,
        duels_total=1,
        duels_won=1,
        team_passes=10,
    )
    agg = cv_service.aggregate_chunk_events([c1, c2])
    assert agg.minutes_played == pytest.approx(1.5, rel=1e-5)
    assert agg.passes_total == 9
    assert agg.passes_key == 2
    assert agg.shots_total == 1
    assert agg.dribbles_attempts == 2
    assert agg.dribbles_success == 1
    assert agg.tackles_total == 1
    assert agg.tackles_interceptions == 1
    assert agg.duels_total == 3
    assert agg.duels_won == 2
    assert agg.team_passes == 18

    meta = PlayerMetadataInput(
        player_name="Chunk Test Player",
        track_id=1,
        position_group="MID",
        age_exact=21.0,
        height_cm=178.0,
        weight_kg=72.0,
        league_power_rating=78.0,
    )
    ml = build_player_feature_vector(agg, meta).to_ml_dict()
    assert tuple(ml.keys()) == tuple(ML_INPUT_COLUMNS_41)
    assert ml["passes_total_per90"] == pytest.approx(9.0 * (90.0 / 1.5), rel=1e-4)
    assert ml["duel_win_pct"] == pytest.approx((2.0 / 3.0) * 100.0, rel=1e-4)
    assert ml["dribble_success_pct"] == pytest.approx(50.0, rel=1e-4)
    assert ml["team_passes_share_pct"] == pytest.approx(50.0, rel=1e-4)
    assert ml["team_goals_share_pct"] is None


def test_chunked_video_pipeline_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video_path = tmp_path / "synthetic_68s_match.mp4"
    w, h, fps, n_frames = 320, 180, 15.0, 1020  # 68.0s -> 2 chunks (0-60s, 60-68s)
    vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    base_frame = np.full((h, w, 3), (42, 130, 46), dtype=np.uint8)  # vibrant BGR grass
    # Paint static player shirt patches for torso LAB sampling
    cv2.rectangle(base_frame, (72, 60), (92, 112), (240, 240, 240), -1)  # target teammate white kit
    cv2.rectangle(base_frame, (152, 60), (172, 112), (240, 240, 240), -1)  # teammate white kit
    cv2.rectangle(base_frame, (232, 60), (252, 112), (35, 35, 220), -1)  # opponent red kit
    try:
        for _ in range(n_frames):
            vw.write(base_frame)
    finally:
        vw.release()

    class _FakeDetector:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, frames):
            rows = []
            for f, _im in frames:
                phase = (int(f) // 6) % 3
                bx = [82.0, 162.0, 242.0][phase]
                rows.append((int(f), 70.0, 58.0, 94.0, 114.0, 0.92, "person"))
                rows.append((int(f), 150.0, 58.0, 174.0, 114.0, 0.90, "person"))
                rows.append((int(f), 230.0, 58.0, 254.0, 114.0, 0.89, "person"))
                rows.append((int(f), bx - 4.0, 108.0, bx + 4.0, 116.0, 0.85, "ball"))
            return pd.DataFrame(rows, columns=DET_COLUMNS)

        def release(self):
            pass

    prev_det = cv_service.get_active_detector_backend()
    cv_service.set_active_detector_backend("rfdetr")
    monkeypatch.setattr(cv_service, "RFDetrDetector", _FakeDetector)

    try:
        job_dir = tmp_path / "job_2chunk"
        job_dir.mkdir(parents=True, exist_ok=True)
        cands, prev_imgs, prev_url, meta = cv_service.generate_preview_for_job(video_path, job_dir, "job_2chunk")
        assert meta["duration_sec"] == pytest.approx(68.0, abs=0.2)
        assert len(cands) >= 1
        assert prev_url == "/api/jobs/job_2chunk/assets/preview.mp4"
        assert (job_dir / "preview.mp4").exists()

        ml_svc = MLScoutingService()
        assert ml_svc.try_load() is True

        progress_msgs: list[str] = []
        resp = cv_service.run_full_video_analysis(
            video_path=video_path,
            job_dir=job_dir,
            job_id="job_2chunk",
            player_name="Chunk Test Midfielder",
            position_group="MID",
            player_age=21.5,
            height_cm=178.0,
            weight_kg=72.0,
            league_power_rating=76.0,
            target_track_id=cands[0].track_id,
            use_vlm=False,
            calibration_path=None,
            ml_service=ml_svc,
            progress_cb=lambda st, idx, pct, msg: progress_msgs.append(msg),
        )
    finally:
        cv_service.set_active_detector_backend(prev_det)

    chunks_file = job_dir / "chunks_summary.json"
    assert chunks_file.is_file()
    cs = json.loads(chunks_file.read_text(encoding="utf-8"))
    expected_chunks = int(math.ceil(68.0 / cv_service._get_cv_plan().chunk_duration_sec))
    assert cs["n_chunks_total"] == expected_chunks
    assert cs["n_chunks_active"] == expected_chunks
    assert len(cs["chunks"]) == expected_chunks
    assert any(f"Chunk 1/{expected_chunks}" in m for m in progress_msgs)
    assert any(f"Chunk {expected_chunks}/{expected_chunks}" in m for m in progress_msgs)
    assert (job_dir / "overlay.mp4").is_file()
    assert (job_dir / "overlay.mp4").stat().st_size > 1000
    assert resp.telemetry.active_minutes > 0.0
    assert len(resp.scouting_report.ml_feature_vector_41) == 41
    assert resp.scouting_report.models is not None
    assert resp.scouting_report.models.tactical_role.primary_role
    assert len(resp.scouting_report.models.style_matching.tactical_twins) == 5
    assert resp.scouting_report.models.u23_breakout.x_rating is not None


def test_windows_atomic_write_and_concurrent_job_polling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from concurrent.futures import ThreadPoolExecutor
    from backend.app.schemas.api import VideoJobStatus
    from backend.app.services import cv_worker

    # 1. Transient WinError 5 on Path.replace must retry and succeed without leaking tmp files
    target = tmp_path / "job.json"
    orig_replace = Path.replace
    attempts = {"n": 0}

    def flaky_replace(self_path: Path, dst: Path):
        if self_path.parent == tmp_path and attempts["n"] < 3:
            attempts["n"] += 1
            raise PermissionError(13, "Access is denied")
        return orig_replace(self_path, dst)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    cv_worker._atomic_json_write(target, '{"ok": true}')
    assert attempts["n"] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert list(tmp_path.glob("tmp*.json")) == []
    monkeypatch.undo()

    # 2. Concurrent polling of get_status / list_jobs while saving must stay lock-free of WinError 5
    ml_svc = MLScoutingService()
    mgr = cv_worker.VideoJobManager(ml_svc, jobs_dir=tmp_path / "jobs")
    jdir = mgr._job_dir("race_test_01")
    jdir.mkdir(parents=True, exist_ok=True)
    status = VideoJobStatus(
        job_id="race_test_01",
        status="running",
        current_stage="player_detection",
        stage_index=4,
        total_stages=14,
        progress_percent=18.0,
        message="init",
        created_at_utc="2026-12-16T00:00:00+00:00",
        updated_at_utc="2026-12-16T00:00:00+00:00",
        player_name="Test",
        position_group="MID",
        video_filename="match.mp4",
    )
    internal = {"player_name": "Test"}
    mgr._save_job(jdir, status, internal)

    errors: list[Exception] = []

    def writer():
        try:
            cb = mgr._make_progress_cb(jdir, status, internal)
            for i in range(40):
                cb("chunked", 5, float(i), f"chunk {i}")
        except Exception as exc:
            errors.append(exc)

    def reader():
        try:
            for _ in range(80):
                s = mgr.get_status("race_test_01")
                assert s.job_id == "race_test_01"
                mgr.list_jobs()
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(writer), pool.submit(reader), pool.submit(reader)]
        for f in futs:
            f.result()

    assert errors == []
    assert mgr.get_status("race_test_01").progress_percent == 39.0


def test_live_ai_models_discovery_endpoint():
    with TestClient(app) as client:
        # Clear key -> returns fetched_live=False cleanly without 500
        client.put("/api/settings/ai-config", json={"provider": "none", "api_key": None, "verify": False})
        r = client.post("/api/settings/ai-config/models", json={"provider": "gemini", "api_key": None})
        assert r.status_code == 200
        body = r.json()
        assert body["fetched_live"] is False
        assert body["models"] == []


def test_custom_player_manual_and_csv_evaluation():
    with TestClient(app) as client:
        # 1. Template CSV download
        tpl = client.get("/api/custom/template-csv")
        assert tpl.status_code == 200
        assert "player_name" in tpl.text and "goals_per90" in tpl.text

        # 2. Manual evaluation with MNAR omissions and >100% clamp check
        r = client.post(
            "/api/custom/evaluate",
            json={
                "player_name": "Omar Test Playmaker",
                "position_group": "MID",
                "age": 20,
                "team": "Cairo FC",
                "league": "Egyptian Premier League",
                "minutes": 1400,
                "league_power_rating": 78.0,
                "stats": {
                    "goals_per90": 0.31,
                    "assists_per90": 0.38,
                    "passes_per90": 58.2,
                    "key_passes_per90": 2.6,
                    "duel_win_pct": 145.0,  # should clamp strictly to 100.0
                },
            },
        )
        assert r.status_code == 200
        rep = r.json()
        assert rep["data_source"] == "custom_input"
        assert rep["ml_supported"] is True
        assert rep["ml_feature_vector_41"]["duel_win_pct"] == 100.0
        assert rep["ml_feature_vector_41"]["non_penalty_goals_per90"] == 0.31
        # Unsupplied stat must remain None (MNAR hygiene, zero fabrication)
        assert rep["ml_feature_vector_41"]["tackles_total_per90"] is None
        assert rep["models"]["tactical_role"]["primary_role"]
        assert len(rep["models"]["style_matching"]["tactical_twins"]) >= 3

        # 3. Batch CSV upload using the generated template
        up = client.post(
            "/api/custom/upload-csv",
            files={"file": ("my_players.csv", tpl.text.encode("utf-8"), "text/csv")},
        )
        assert up.status_code == 200
        ub = up.json()
        assert ub["total_rows"] == 2
        assert ub["evaluated_count"] == 2
        assert ub["skipped_count"] == 0
        assert len(ub["reports"]) == 2


def test_hardware_profile_api_and_reid_reacquisition():
    import numpy as np
    import pandas as pd
    from backend.app.services import cv_service

    with TestClient(app) as client:
        r0 = client.get("/api/settings/hardware")
        assert r0.status_code == 200
        body = r0.json()
        assert body["profile_mode"] == "auto"
        assert body["resolved_tier"] in ("low", "medium", "high")
        assert body["hardware"]["ram"]["total_gb"] > 0
        assert body["hardware"]["cpu"]["logical_cores"] >= 1
        assert body["hardware"]["ssd"]["free_gb"] >= 0

        for m in ("low", "medium", "high", "auto"):
            ru = client.put("/api/settings/hardware", json={"profile_mode": m})
            assert ru.status_code == 200
            ub = ru.json()
            assert ub["profile_mode"] == m
            assert ub["cv_plan"]["resolution"] % 32 == 0
            assert ub["cv_plan"]["batch_size"] >= 1

    # Verify 3-Layer Target Re-ID re-acquires the exact player when ByteTrack resets IDs across a chunk cut
    im = np.zeros((240, 320, 3), dtype=np.uint8)
    im[:, :] = (34, 139, 34)  # pitch green
    # Player A (target: bright red jersey + white shorts) at x=70..94
    im[60:95, 70:94] = (20, 20, 230)
    im[95:118, 70:94] = (240, 240, 240)
    # Player B (opponent: bright blue jersey + black shorts) at x=210..234
    im[60:95, 210:234] = (230, 40, 20)
    im[95:118, 210:234] = (25, 25, 25)

    ref_desc = cv_service._extract_reid_descriptor(im, 70, 52, 94, 120)
    assert ref_desc is not None

    # Simulated Chunk 2 after camera cut: old Track #1 vanished, new IDs #42 (blue) and #43 (red target moved right)
    im2 = np.zeros((240, 320, 3), dtype=np.uint8)
    im2[:, :] = (34, 139, 34)
    im2[62:97, 130:154] = (20, 20, 230)   # Player A moved across pitch after camera cut
    im2[97:120, 130:154] = (240, 240, 240)
    im2[60:95, 210:234] = (230, 40, 20)   # Player B
    im2[95:118, 210:234] = (25, 25, 25)

    rows = []
    for lf in range(6):
        gf = 1500 + lf
        rows.append((gf, 210.0, 52.0, 234.0, 120.0, 0.92, "person", 42))
        rows.append((gf, 130.0, 54.0, 154.0, 122.0, 0.91, "person", 43))
    tracks_c2 = pd.DataFrame(rows, columns=cv_service.DET_COLUMNS + ["track_id"])
    fmap = {lf: im2 for lf in range(6)}

    new_tid, conf, meth = cv_service._reacquire_target_track(
        tracks_chunk=tracks_c2,
        frame_img_map=fmap,
        frame_offset=1500,
        target_reid=ref_desc,
        last_target_state=None,
        fps=25.0,
    )
    assert new_tid == 43
    assert conf >= 0.70
    assert meth == "appearance_reid"


def test_intra_chunk_stitching_5s_siglip_and_target_only_overlay():
    import numpy as np
    import pandas as pd
    from backend.app.services import cv_service
    from backend.app.services.target_reid import (
        TargetAnchorGallery,
        extract_reid_descriptor,
        stitch_and_verify_chunk_tracks,
    )

    class _FakeSigLIP:
        enabled = True
        is_available = True
        status_note = "mock_siglip_fp16"

        def embed_crops(self, crops_rgb, batch_size=16):
            # Red-dominant crop -> [1, 0, 0]; Blue-dominant crop -> [0, 1, 0]
            out = []
            for c in crops_rgb:
                if c is None:
                    out.append(None)
                    continue
                mr, mb = float(c[:, :, 0].mean()), float(c[:, :, 2].mean())
                v = np.array([1.0, 0.0, 0.0], dtype=np.float32) if mr > mb else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                out.append(v)
            return out

    # Base pitch frame with Target Player (red kit, left) and Opponent (blue kit, right)
    im_a = np.zeros((240, 320, 3), dtype=np.uint8)
    im_a[:, :] = (34, 139, 34)
    im_a[60:95, 70:94] = (20, 20, 230)
    im_a[95:120, 70:94] = (240, 240, 240)
    im_a[60:95, 220:244] = (230, 40, 20)
    im_a[95:120, 220:244] = (25, 25, 25)

    # Frame after occlusion/cut: target reappears moved right with new ByteTrack ID #18
    im_b = np.zeros((240, 320, 3), dtype=np.uint8)
    im_b[:, :] = (34, 139, 34)
    im_b[60:95, 118:142] = (20, 20, 230)
    im_b[95:120, 118:142] = (240, 240, 240)
    im_b[60:95, 220:244] = (230, 40, 20)
    im_b[95:120, 220:244] = (25, 25, 25)

    anchor_desc = extract_reid_descriptor(im_a, 70, 52, 94, 122)
    assert anchor_desc is not None
    gal = TargetAnchorGallery(
        primary_desc=anchor_desc,
        ema_desc=anchor_desc,
        primary_siglip=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        audit_interval_sec=5.0,
    )

    rows = []
    fmap = {}
    # 0..39: Track #7 is true red player; at frame 50..69 Track #7 was silently hijacked onto blue player!
    # Meanwhile frames 75..119: true red player got new ID #18 after occlusion
    for lf in range(40):
        rows.append((lf, 70.0, 52.0, 94.0, 122.0, 0.92, "person", 7))
        rows.append((lf, 220.0, 52.0, 244.0, 122.0, 0.92, "person", 9))
        fmap[lf] = im_a
    for lf in range(50, 70):
        # Hijacked #7 now sits on blue player (220..244)
        rows.append((lf, 220.0, 52.0, 244.0, 122.0, 0.92, "person", 7))
        fmap[lf] = im_a
    for lf in range(75, 120):
        rows.append((lf, 118.0, 52.0, 142.0, 122.0, 0.91, "person", 18))
        rows.append((lf, 220.0, 52.0, 244.0, 122.0, 0.91, "person", 9))
        fmap[lf] = im_b

    df_in = pd.DataFrame(rows, columns=cv_service.DET_COLUMNS + ["track_id"])
    stitched, used_tid, diag = stitch_and_verify_chunk_tracks(
        tracks_chunk=df_in,
        frame_img_map=fmap,
        frame_offset=0,
        target_tid=7,
        gallery=gal,
        fps=10.0,
        eff_fps=10.0,
        embedder=_FakeSigLIP(),  # type: ignore[arg-type]
    )
    assert used_tid == 7
    assert diag["siglip_switches_caught"] >= 1
    assert diag["intra_chunk_stitches"] >= 1
    assert diag["siglip_checks"] >= 1
    # Verify frames 75..119 of true player (#18) were unified onto Track #7, and hijacked 50..69 removed from #7
    t7_frames = set(stitched[stitched["track_id"] == 7]["frame"].tolist())
    assert 10 in t7_frames
    assert 100 in t7_frames
    assert 55 not in t7_frames

    # Verify target_only=True draws ONLY target player + ball (leaves other players untouched)
    boxes_vis = pd.DataFrame(
        [
            (0, 70.0, 52.0, 94.0, 122.0, 0.92, "person", 7),
            (0, 220.0, 52.0, 244.0, 122.0, 0.92, "person", 9),
        ],
        columns=cv_service.DET_COLUMNS + ["track_id"],
    )
    balls_vis = pd.DataFrame([(0, 150.0, 180.0, 160.0, 190.0, 0.85, "ball")], columns=cv_service.DET_COLUMNS)

    vis_all = cv_service._draw_track_overlay(im_a, boxes_vis, balls_vis, highlight_track_id=7, target_only=False)
    vis_target_only = cv_service._draw_track_overlay(im_a, boxes_vis, balls_vis, highlight_track_id=7, target_only=True)
    # Pixel border of #9 (x=220, y=52) must be drawn in preview (target_only=False) and UNTOUCHED in target_only=True
    assert not np.array_equal(vis_all[52, 225], im_a[52, 225])
    assert np.array_equal(vis_target_only[52, 225], im_a[52, 225])
    # Pixel border of TARGET #7 (x=70, y=52) AND yellow ball circle must both be drawn in target_only=True
    assert not np.array_equal(vis_target_only[52, 75], im_a[52, 75])
    assert not np.array_equal(vis_target_only[185, 163], im_a[185, 163])


def test_frame0_occlusion_clean_ball_and_roboflow32():
    import numpy as np
    import pandas as pd
    from backend.app.services import cv_service
    from backend.app.services.target_reid import (
        TargetAnchorGallery,
        extract_reid_descriptor,
        stitch_and_verify_chunk_tracks,
    )
    from pitch_replay.extract.auto_pitch import roboflow_pitch_coords_32
    from pitch_replay.extract.homography import fit_homography, project

    # 1. Single-frame occlusion at frame 0 must NOT wipe out frames 1..149
    im_clean = np.zeros((240, 320, 3), dtype=np.uint8)
    im_clean[:, :] = (34, 139, 34)
    im_clean[60:95, 70:94] = (20, 20, 230)
    im_clean[95:120, 70:94] = (240, 240, 240)
    im_occ = np.zeros((240, 320, 3), dtype=np.uint8)
    im_occ[:, :] = (34, 139, 34)
    im_occ[60:120, 70:94] = (25, 25, 25)

    anchor_desc = extract_reid_descriptor(im_clean, 70, 52, 94, 122)
    assert anchor_desc is not None
    gal = TargetAnchorGallery(primary_desc=anchor_desc, ema_desc=anchor_desc, audit_interval_sec=5.0)
    df_track = pd.DataFrame([(f, 70.0, 52.0, 94.0, 122.0, 0.9, "person", 13) for f in range(150)], columns=cv_service.DET_COLUMNS + ["track_id"])
    fmap = {f: (im_occ if f == 0 else im_clean) for f in range(150)}
    stitched, used_tid, diag = stitch_and_verify_chunk_tracks(
        tracks_chunk=df_track,
        frame_img_map=fmap,
        frame_offset=0,
        target_tid=13,
        gallery=gal,
        fps=15.0,
        eff_fps=15.0,
        embedder=None,
    )
    assert used_tid == 13
    assert int((stitched["track_id"] == 13).sum()) == 150
    assert diag["siglip_switches_caught"] == 0

    # 2. Ball trajectory filter rejects static penalty-spot false positives while preserving moving ball
    b_rows = []
    for f in range(25):
        # Static phantom ball at (300, 300) for all 25 frames (>1s)
        b_rows.append((f, 296.0, 296.0, 304.0, 304.0, 0.85, "ball"))
        # Moving real ball across frames 0..24
        bx = 100.0 + f * 8.0
        b_rows.append((f, bx - 4.0, 150.0, bx + 4.0, 158.0, 0.72, "ball"))
    ball_px, _ = cv_service._clean_chunk_ball_positions(pd.DataFrame(b_rows, columns=cv_service.DET_COLUMNS), fps=15.0, eff_fps=15.0, med_h_px=60.0)
    assert len(ball_px) == 25
    assert abs(ball_px[12][0] - (100.0 + 12 * 8.0)) < 1.0

    # 3. Verify Roboflow 32-keypoint coordinate table exact geometry
    coords = roboflow_pitch_coords_32(105.0, 68.0)
    assert coords.shape == (32, 2)
    assert tuple(coords[13]) == (0.0, -34.0)  # halfway_far
    assert tuple(coords[16]) == (0.0, 34.0)   # halfway_near
    assert tuple(coords[8]) == (-52.5 + 11.0, 0.0)  # left_penalty_spot
    # Simple perspective fit parity check
    idxs = [0, 5, 13, 16, 24, 29]
    img_pts = np.array([[100, 100], [50, 700], [640, 100], [640, 700], [1180, 100], [1230, 700]], dtype=np.float64)
    fit = fit_homography(img_pts, coords[idxs])
    reproj = project(fit.H, img_pts)
    assert np.max(np.linalg.norm(reproj - coords[idxs], axis=1)) < 1e-6


def test_goals_assists_and_playmaking_ratio_logic_fixes():
    """Verify goals_assists_per90 maps pure assists and playmaking_to_shooting_ratio matches training schema."""
    with TestClient(app) as client:
        # 1. API FB assists_p90 must equal raw goals_assists_per90 (pure assists, NOT ga - goals)
        search_m = client.get("/api/players/search", params={"q": "Messi", "dataset": "api_football", "page_size": 3})
        assert search_m.status_code == 200
        messi_items = search_m.json()["items"]
        assert len(messi_items) >= 1
        messi_id = messi_items[0]["player_id"]
        rep = client.get(f"/api/players/{messi_id}").json()
        raw_ga = rep["ml_feature_vector_41"]["goals_assists_per90"]
        assert rep["player"]["assists_p90"] == pytest.approx(raw_ga, abs=1e-2)

        # 2. NextGen row_to_ml_inputs maps assists_p90 directly into goals_assists_per90
        ng = client.get("/api/players/search", params={"q": "Salah", "dataset": "nextgen", "page_size": 3}).json()["items"]
        assert len(ng) >= 1
        rep_ng = client.get(f"/api/players/{ng[0]['player_id']}").json()
        if rep_ng["player"]["assists_p90"] is not None:
            assert rep_ng["ml_feature_vector_41"]["goals_assists_per90"] == pytest.approx(rep_ng["player"]["assists_p90"], abs=1e-2)

        # 3. Custom player evaluation uses exact passes_key / (shots + passes_key) formula
        custom = client.post(
            "/api/custom/evaluate",
            json={
                "player_name": "Formula Parity Midfielder",
                "position_group": "MID",
                "age": 21,
                "stats": {"shots_per90": 2.0, "key_passes_per90": 2.0, "goals_per90": 0.4, "assists_per90": 0.3},
            },
        )
        assert custom.status_code == 200
        fv = custom.json()["ml_feature_vector_41"]
        assert fv["playmaking_to_shooting_ratio"] == pytest.approx(0.5, abs=1e-4)
        assert fv["goals_assists_per90"] == pytest.approx(0.3, abs=1e-4)


def test_filtered_similarity_messi_in_egypt_and_explorer_filters():
    """Verify Model 2 filtered similarity (e.g. Messi -> Egypt under 25) and strict max_value_eur filtering."""
    with TestClient(app) as client:
        # 1. Messi style twins in Egypt under age 25 across both API FB + NextGen
        sim = client.post(
            "/api/players/similar",
            json={
                "player_name": "Lionel Messi",
                "dataset": "all",
                "country": "Egypt",
                "max_age": 25,
                "limit": 8,
            },
        )
        assert sim.status_code == 200
        body = sim.json()
        assert "messi" in body["reference_player"]["name"].lower()
        assert len(body["items"]) >= 3
        for item in body["items"]:
            assert item["player_age"] is not None and item["player_age"] <= 25
            assert 0.0 <= item["cosine_similarity_score"] <= 100.0
            assert "egy" in (item["league_name_clean"] + " " + (item.get("country") or "")).lower()

        # 2. Explorer max_value_eur filter must exclude unknown-price (None) players
        sr = client.get(
            "/api/players/search",
            params={"dataset": "nextgen", "country": "Egypt", "max_value_eur": 3_000_000, "max_age": 24, "page_size": 12},
        )
        assert sr.status_code == 200
        items = sr.json()["items"]
        assert len(items) >= 1
        for p in items:
            assert p["market_value_eur"] is not None and 0 < p["market_value_eur"] <= 3_000_000
            assert p["age"] is not None and p["age"] <= 24


def test_conversational_agent_rag_and_compare():
    """Verify multi-turn Scouting Agent (offline grounded fallback + Local RAG + compare endpoint)."""
    old_rt = settings.get_ai_runtime()
    try:
        settings.set_ai_config(provider="none", api_key=None, base_url=None, model_name=None)
        with TestClient(app) as client:
            # 1. Arabic similarity query: Messi in Egyptian Premier League under 25
            r1 = client.post(
                "/api/agent/chat",
                json={
                    "messages": [{"role": "user", "content": "هات لاعب مشابه لميسي في الدوري المصري تحت 25 سنة"}],
                    "lang": "ar",
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert any(t["tool"] == "find_similar_players" for t in d1["tools_called"])
            assert len(d1["similar_results"]) >= 3

            # 2. Head-to-head comparison via Agent
            r2 = client.post(
                "/api/agent/chat",
                json={
                    "messages": [{"role": "user", "content": "Compare Mohamed Salah vs Lionel Messi"}],
                    "lang": "en",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["comparison"] is not None
            assert len(d2["comparison"]["players"]) == 2

            # 3. Local RAG knowledge retrieval
            r3 = client.post(
                "/api/agent/chat",
                json={
                    "messages": [{"role": "user", "content": "How does Model 3 U23 breakout xRating work?"}],
                    "lang": "en",
                },
            )
            assert r3.status_code == 200
            d3 = r3.json()
            assert len(d3["rag_sources"]) >= 1
            assert "xrating" in d3["reply"].lower() or "breakout" in d3["reply"].lower()
    finally:
        settings.set_ai_config(
            provider=old_rt["provider"] or "none",  # type: ignore[arg-type]
            api_key=old_rt["api_key"],
            base_url=old_rt["base_url"],
            model_name=old_rt["model"],
        )


def test_cv_team_lock_and_opponent_only_dribble():
    """Verify stitched target locks to true jersey cluster via fallback_target_lab and ignores teammates in dribbles."""
    # Build 6 outfield LAB samples (3 white-kit home around [220, 128, 128], 3 red-kit away around [110, 185, 165])
    # Target #13 is red-kit (away) and was stitched in Chunk 2, so #13 is missing from lab_samples!
    lab_samples = {
        1: [np.array([220.0, 128.0, 128.0])],
        2: [np.array([218.0, 129.0, 127.0])],
        3: [np.array([222.0, 127.0, 129.0])],
        4: [np.array([110.0, 185.0, 165.0])],
        5: [np.array([112.0, 184.0, 163.0])],
        6: [np.array([108.0, 186.0, 166.0])],
    }
    target_lab = np.array([111.0, 185.0, 164.0])  # matches red-kit cluster (#4, #5, #6)

    # Target #13 carries ball near TEAMMATE #4 (same red-kit cluster) and passes to #4
    t_rows = []
    d_rows = []
    for f in range(30):
        px = 100.0 + f * 3.0
        # Target #13
        t_rows.append((f, px - 10, 60.0, px + 10, 120.0, 0.9, "player", 13))
        # Teammate #4 running right beside #13
        t_rows.append((f, px + 15, 60.0, px + 35, 120.0, 0.9, "player", 4))
        # Opponent #1 far away
        t_rows.append((f, 450.0, 60.0, 470.0, 120.0, 0.9, "player", 1))
        # Ball near #13 for frames 0..19, then near teammate #4 for frames 20..29
        bx = px if f < 20 else px + 25.0
        d_rows.append((f, bx - 4, 114.0, bx + 4, 122.0, 0.85, "ball"))

    tracks_df = pd.DataFrame(t_rows, columns=cv_service.DET_COLUMNS + ["track_id"])
    dets_df = pd.DataFrame(d_rows, columns=cv_service.DET_COLUMNS)
    raw, windows, used_tid, out_lab, obs = cv_service._extract_uncalibrated_chunk_events(
        tracks_chunk=tracks_df,
        dets_chunk=dets_df,
        lab_samples=lab_samples,
        fps=15.0,
        eff_fps=15.0,
        chunk_start_s=0.0,
        chunk_duration_s=2.0,
        target_track_id=13,
        fallback_target_lab=target_lab,
    )
    assert raw is not None
    assert used_tid == 13
    # Pass to teammate #4 must count as a PASS (not a turnover!) and teammate #4 must NOT count as a dribbled opponent!
    assert raw.passes_total >= 1
    assert raw.dribbles_attempts == 0
    assert raw.dribbles_success == 0


def test_agent_name_search_token_strip_and_squad_fit():
    """Verify leaked tool-tag stripping, merged exact-name search ranking, and evaluate_squad_fit tool."""
    from backend.app.services.conversational_agent import _strip_think_tags, _execute_tool

    # 1. Raw control tokens from open models (e.g. inkling-2-mini) must be stripped completely
    raw_leaked = '<|message_model|>search_players<|content_invoke_tool_json|>{"name":"search_players","args":{"q":"Samu"}}<|end_message|>'
    assert _strip_think_tags(raw_leaked) == ""
    assert _strip_think_tags("<think>internal</think>Clean scouting reply.") == "Clean scouting reply."

    # 2. Merged exact-name search ('Samu') must rank exact match first across both datasets (never Akram Afif / Messi)
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        from backend.app.main import state, _build_csv_report

        rec: list = []
        summary, payload = _execute_tool(
            "search_players",
            {"q": "Samu", "dataset": "all", "limit": 6},
            repo=state.repo,
            ml=state.ml,
            rag=state.rag,
            report_builder=_build_csv_report,
            collected_players=rec,
            collected_similar=[],
            collected_comparison=[],
            collected_rag=[],
            active_player_id=None,
        )
        players = payload.get("players") or []
        assert len(players) >= 1
        assert players[0]["name"].lower().startswith("samu")
        assert all("samu" in p["name"].lower() for p in players)

        # 3. Coach squad-fit tool must return a structured verdict, slot, strengths, and alternatives
        fit_sum, fit_payload = _execute_tool(
            "evaluate_squad_fit",
            {"player_name": "Lionel Messi", "formation": "4-3-3", "budget_m": 20.0, "use_live_web": False},
            repo=state.repo,
            ml=state.ml,
            rag=state.rag,
            report_builder=_build_csv_report,
            collected_players=[],
            collected_similar=[],
            collected_comparison=[],
            collected_rag=[],
            active_player_id=None,
        )
        assert fit_payload.get("found") is True
        assert fit_payload.get("verdict")
        assert fit_payload.get("recommended_slot")
        assert isinstance(fit_payload.get("strengths"), list)
        assert len(fit_payload.get("alternative_twins") or []) >= 1


def test_open_tracking_import_and_2d_tactical_replay(tmp_path):
    """Verify Zero-GPU Open Tracking import (offline_demo), 2D Tactical Pitch Replay (5 layers), and Side-by-Side MP4."""
    import shutil
    import cv2
    from backend.app.core.config import settings
    from modules.cv.step_05_chunked_video_orchestration.cv.tactical_2d import render_tactical_replay
    from pitch_replay.synthetic import synthetic_clip

    created_job_id = None
    try:
        with TestClient(app) as client:
            r = client.post(
                "/api/video/import-open-tracking",
                json={
                    "source": "offline_demo",
                    "start_s": 0.0,
                    "end_s": 4.0,
                    "player_name": "Tactical Test Midfielder",
                    "position_group": "MID",
                    "player_age": 21,
                },
            )
            assert r.status_code == 200, r.text
            job = r.json()
            created_job_id = job["job_id"]
            assert job["status"] == "completed"
            assert job["calibrated"] is True
            assert job["selected_track_id"] is not None

            rep_r = client.get(f"/api/jobs/{created_job_id}/report")
            assert rep_r.status_code == 200, rep_r.text
            rep = rep_r.json()
            assert rep["job"]["calibrated"] is True
            assert rep["telemetry"]["calibrated_pitch_metres"] is True
            assert rep["tactical_2d_video_url"]
            assert rep["tactical_summary"] is not None
            ts = rep["tactical_summary"]
            assert ts["tactical_2d_generated"] is True
            assert ts["frames_rendered"] > 0
            assert ts["home_space_control_pct"] is not None and ts["away_space_control_pct"] is not None
            assert ts["home_space_control_pct"] + ts["away_space_control_pct"] == pytest.approx(100.0, abs=0.2)
            assert ts["home_defensive_line_m"] is not None and ts["away_defensive_line_m"] is not None
            assert ts["home_hull_area_m2"] is not None and ts["home_hull_area_m2"] > 0
            assert ts["away_hull_area_m2"] is not None and ts["away_hull_area_m2"] > 0
            assert rep["scouting_report"]["models"]["tactical_role"]["primary_role"]

            # Verify the served 2D Tactical MP4 asset is downloadable and non-empty
            vid_r = client.get(rep["tactical_2d_video_url"])
            assert vid_r.status_code == 200
            assert len(vid_r.content) > 1000

        # Also verify Side-by-Side (Broadcast + 2D Pitch) composition directly
        clip = synthetic_clip(seconds=2.0, fps=10.0, seed=42)
        bcast_path = tmp_path / "broadcast_dummy.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(bcast_path), fourcc, 10.0, (320, 180))
        for i in range(20):
            frm = np.full((180, 320, 3), (35, 110, 45), dtype=np.uint8)
            cv2.circle(frm, (40 + i * 10, 90), 8, (0, 255, 255), -1)
            vw.write(frm)
        vw.release()

        cdf = clip.frames
        obs_p = cdf[(cdf["role"] != "ball") & (cdf["observed"])].copy()
        pitch_df = obs_p[["frame", "track_id", "x", "y"]].copy()
        pitch_df["team"] = obs_p["role"].astype(str)
        pitch_df["cls"] = obs_p["role"].map(lambda r: "referee" if r == "referee" else "person")
        team_map = {int(tid): str(r) for tid, r in obs_p.groupby("track_id")["role"].first().items()}
        b_rows = cdf[(cdf["role"] == "ball") & (cdf["observed"])]
        ball_pitch = {int(r.frame): (float(r.x), float(r.y)) for r in b_rows.itertuples(index=False)}

        out_2d = tmp_path / "tactical_2d.mp4"
        raw_2d = tmp_path / "tactical_2d_raw.mp4"
        out_sbs = tmp_path / "side_by_side.mp4"
        raw_sbs = tmp_path / "side_by_side_raw.mp4"
        summary = render_tactical_replay(
            pitch_df=pitch_df,
            ball_pitch=ball_pitch,
            team_map=team_map,
            target_tid=10,
            fps=10.0,
            out_2d_mp4=out_2d,
            fallback_raw_2d=raw_2d,
            broadcast_mp4=bcast_path,
            out_sbs_mp4=out_sbs,
            fallback_raw_sbs=raw_sbs,
            player_name="Unit Test Side-by-Side",
            crf=22,
        )
        assert summary["tactical_2d_generated"] is True
        assert summary["side_by_side_generated"] is True
        assert out_2d.exists() and out_2d.stat().st_size > 1000
        assert out_sbs.exists() and out_sbs.stat().st_size > 1000

        # Verify Y-axis matches broadcast camera (y=-34m far touchline = TOP, y=+34m near touchline = BOTTOM)
        from modules.cv.step_05_chunked_video_orchestration.cv.tactical_2d import _PitchCanvasGeom

        geom = _PitchCanvasGeom()
        _, py_far = geom.m2px(0.0, -34.0)
        _, py_near = geom.m2px(0.0, 34.0)
        assert py_far < py_near
    finally:
        if created_job_id:
            jdir = settings.jobs_dir / created_job_id
            if jdir.exists():
                shutil.rmtree(jdir, ignore_errors=True)
            from backend.app.main import state
            state.jobs._status_cache.pop(created_job_id, None)


def test_ai_config_persists_across_restarts(tmp_path):
    """Verify UI-entered AI API key + provider + model persist to disk and auto-restore on backend restart."""
    from backend.app.core.config import AppSettings

    cfg_file = tmp_path / "ai_config.local.json"
    s1 = AppSettings(ai_config_file=cfg_file)
    s1.set_ai_config(
        provider="openai_compatible",
        api_key="nvapi-persisttest1234",
        base_url="https://integrate.api.nvidia.com/v1",
        model_name="meta/llama-3.3-70b-instruct",
    )
    assert cfg_file.is_file()

    # Simulate fresh server boot loading from the same local config file
    s2 = AppSettings(ai_config_file=cfg_file)
    rt = s2.get_ai_runtime()
    assert rt["provider"] == "openai_compatible"
    assert rt["api_key"] == "nvapi-persisttest1234"
    assert rt["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert rt["model"] == "meta/llama-3.3-70b-instruct"
    assert s2.ai_status()["configured"] is True
    assert s2.ai_status()["masked_key"] == "••••••••1234"

    # Clearing to "none" deletes the persisted file so a subsequent boot starts unconfigured (if no .env key)
    s2.set_ai_config(provider="none", api_key=None)
    assert not cfg_file.exists()


def test_ball_occlusion_carrier_tracking_and_flyby_rejection():
    """Verify occlusion-aware Kalman ball tracker (carrier shielding + gap bridging) and straight fly-by rejection."""
    from modules.cv.step_05_chunked_video_orchestration.cv.events import (
        _extract_uncalibrated_chunk_events,
        _track_and_bridge_ball_chunk,
    )

    # 1. Occlusion carrier attachment + short-gap interpolation + wild false-positive rejection
    t_rows = []
    b_rows = []
    for f in range(45):
        # Carrier #7 dribbles smoothly right from x=120 to x=252
        cx = 120.0 + f * 3.0
        t_rows.append((f, cx - 10, 80.0, cx + 10, 140.0, 0.92, "person", 7))
        # Frames 0..10: ball observed at #7's feet
        # Frames 11..25: ball OCCLUDED behind #7 (0 detections for 15 frames = 0.6s!)
        # Frames 26..32: ball observed moving ahead of #7
        # Frame 28: also inject a wild false-positive ball jump at (950, 50) that must be rejected
        # Frames 33..37: brief 5-frame mid-air drop (must be interpolated!)
        # Frames 38..44: ball observed again
        if f <= 10:
            bx, by = cx + 4.0, 138.0
            b_rows.append((f, bx - 4, by - 4, bx + 4, by + 4, 0.85, "ball"))
        elif 26 <= f <= 32:
            bx, by = cx + 18.0 + (f - 26) * 8.0, 138.0
            b_rows.append((f, bx - 4, by - 4, bx + 4, by + 4, 0.85, "ball"))
            if f == 28:
                b_rows.append((f, 946.0, 46.0, 954.0, 54.0, 0.90, "ball"))
        elif 38 <= f <= 44:
            bx, by = (120.0 + 32 * 3.0) + 18.0 + (f - 26) * 8.0, 138.0
            b_rows.append((f, bx - 4, by - 4, bx + 4, by + 4, 0.85, "ball"))

    tracks_df = pd.DataFrame(t_rows, columns=cv_service.DET_COLUMNS + ["track_id"])
    balls_df = pd.DataFrame(b_rows, columns=cv_service.DET_COLUMNS)
    ball_px, _, ball_state = _track_and_bridge_ball_chunk(
        balls_df, tracks_df, fps=25.0, eff_fps=25.0, med_h_px=60.0, all_frames=list(range(45))
    )
    # Every occluded frame (11..25) must remain attached to carrier #7's feet (zero drop, zero drift!)
    for f in range(11, 26):
        assert f in ball_px, f"Missing occluded frame {f}"
        assert ball_state[f] == "occluded_carrier"
        expected_x = 120.0 + f * 3.0 + 4.0
        assert abs(ball_px[f][0] - expected_x) < 30.0
    # Every brief mid-air drop (33..37) must be smoothly interpolated
    for f in range(33, 38):
        assert f in ball_px and ball_state[f] == "interpolated"
    # Wild false-positive jump at frame 28 must NOT hijack the ball
    assert ball_px[28][0] < 350.0

    # 2. Straight Fly-by / Pass-by Rejection: opponent plays long pass flying straight past Target #2 (0.6m away for 2 frames)
    # Target #2 does NOT touch or redirect it -> MUST yield 0 passes, 0 tackles, 0 duels!
    lab_samples = {
        1: [np.array([220.0, 128.0, 128.0])],
        2: [np.array([110.0, 185.0, 165.0])],
        3: [np.array([218.0, 129.0, 127.0])],
        4: [np.array([222.0, 127.0, 129.0])],
        5: [np.array([112.0, 184.0, 163.0])],
        6: [np.array([108.0, 186.0, 166.0])],
    }
    fb_tracks, fb_dets, fb_pitch = [], [], []
    for f in range(50):
        # White passer #1 at x=-15m, Target green #2 standing at x=0m, y=0.6m, White receiver #3 at x=+15m
        fb_tracks.append((f, 90.0, 80.0, 110.0, 140.0, 0.9, "person", 1))
        fb_tracks.append((f, 290.0, 80.0, 310.0, 140.0, 0.9, "person", 2))
        fb_tracks.append((f, 490.0, 80.0, 510.0, 140.0, 0.9, "person", 3))
        fb_pitch.append((f, 1, -15.0, 0.0, "person"))
        fb_pitch.append((f, 2, 0.0, 0.6, "person"))
        fb_pitch.append((f, 3, 15.0, 0.0, "person"))
        # Ball held by #1 (0..10), then travels straight at constant 15 m/s (11..35), then held by #3 (36..49)
        if f <= 10:
            xm = -15.0
        elif f <= 35:
            xm = -15.0 + (f - 10) * (30.0 / 25.0)
        else:
            xm = 15.0
        bx_px = 100.0 + (xm + 15.0) * (400.0 / 30.0)
        fb_dets.append((f, bx_px - 4, 134.0, bx_px + 4, 142.0, 0.9, "ball"))

    # Use exact identity-like pitch projection via homography matching px <-> m
    H_map = {f: np.array([[30.0 / 400.0, 0.0, -22.5], [0.0, 1.0 / 100.0, -1.38], [0.0, 0.0, 1.0]], dtype=np.float64) for f in range(50)}
    raw_fb, _, _, _, _ = _extract_uncalibrated_chunk_events(
        tracks_chunk=pd.DataFrame(fb_tracks, columns=cv_service.DET_COLUMNS + ["track_id"]),
        dets_chunk=pd.DataFrame(fb_dets, columns=cv_service.DET_COLUMNS),
        lab_samples=lab_samples,
        fps=25.0,
        eff_fps=25.0,
        chunk_start_s=0.0,
        chunk_duration_s=2.0,
        target_track_id=2,
        frame_homographies=H_map,
        pitch_df=pd.DataFrame(fb_pitch, columns=["frame", "track_id", "x", "y", "cls"]),
    )
    assert raw_fb is not None
    assert raw_fb.passes_total == 0
    assert raw_fb.tackles_total == 0
    assert raw_fb.duels_total == 0
    assert raw_fb.duels_won == 0


def test_balanced_team_clustering_outlier_guard_and_clean_ball_overlay():
    """Verify k=3 outlier guard splits White vs Maroon despite a black cameraman outlier, and use_clean_ball suppresses raw FP."""
    from modules.cv.step_05_chunked_video_orchestration.cv.events import _assign_chunk_teams_from_lab
    from modules.cv.step_05_chunked_video_orchestration.cv.video_io import _draw_track_overlay

    # 6 White UAE players (L~88, a~0, b~0), 6 Maroon Qatar players (L~32, a~+18, b~+5), + 1 bright cyan outlier (L~75, a~-45, b~-35)
    labs = {}
    t_rows = []
    for i in range(1, 7):
        labs[i] = [np.array([88.0 + (i % 2), 0.5, -1.0])]
        t_rows.append((0, 10.0, 10.0, 30.0, 70.0, 0.9, "person", i))
    for i in range(7, 13):
        labs[i] = [np.array([32.0 + (i % 2), 18.0, 5.0])]
        t_rows.append((0, 50.0, 10.0, 70.0, 70.0, 0.9, "person", i))
    labs[99] = [np.array([75.0, -45.0, -35.0])]  # bright cyan goalkeeper/outlier
    t_rows.append((0, 90.0, 10.0, 110.0, 70.0, 0.9, "person", 99))

    tdf = pd.DataFrame(t_rows, columns=cv_service.DET_COLUMNS + ["track_id"])
    tmap, _, _ = _assign_chunk_teams_from_lab(labs, tdf, target_track_id=1)
    assert all(tmap[i] == "home" for i in range(1, 7))
    assert all(tmap[i] == "away" for i in range(7, 13))
    assert tmap[99] == "other"

    # Verify use_clean_ball=True with clean_ball_xy=None draws ZERO false-positive raw balls
    im = np.zeros((100, 100, 3), dtype=np.uint8)
    raw_balls = pd.DataFrame([(0, 45.0, 45.0, 55.0, 55.0, 0.8, "ball")], columns=cv_service.DET_COLUMNS)
    empty_boxes = pd.DataFrame(columns=cv_service.DET_COLUMNS + ["track_id"])
    vis = _draw_track_overlay(im, empty_boxes, raw_balls, clean_ball_xy=None, use_clean_ball=True)
    assert np.array_equal(vis, im)


def test_gemma_vlm_routes_to_keyframes_and_default_gemini_model():
    """Verify Google AI Studio defaults use modern gemini-3.5-flash and Gemma models bypass raw MP4 path."""
    from backend.app.core.config import AppSettings
    from pathlib import Path

    s = AppSettings(ai_config_file=Path("nonexistent_test_ai_cfg.local.json"))
    assert "gemini-2.5" not in s.gemini_model_lookup
    assert s.gemini_model_lookup.startswith("gemini-3")

    vlm_src = Path("modules/cv/step_04_event_extraction_and_41_features/pitch_replay/scouting_features/vlm_enricher.py").read_text(encoding="utf-8")
    assert 'is_gemma_model = "gemma-"' in vlm_src
    assert "if provider == \"gemini\" and not is_gemma_model:" in vlm_src


def test_metric_pitch_reid_gate_rejects_distant_same_kit_teammate():
    """Verify stadium-fixed metric ReID gate rejects an identical-kit teammate 35m away after a 2s gap."""
    from modules.cv.step_02_tracking_and_reid.reid import (
        TargetAnchorGallery,
        extract_reid_descriptor,
        stitch_and_verify_chunk_tracks,
    )

    im = np.zeros((240, 640, 3), dtype=np.uint8)
    im[:, :] = (34, 139, 34)
    # Two identical maroon-kit teammates: #8 at x=60 (pitch x=-30m) and #19 at x=460 (pitch x=+10m, 40m away!)
    im[60:95, 50:74] = (30, 20, 140)
    im[95:120, 50:74] = (240, 240, 240)
    im[60:95, 450:474] = (30, 20, 140)
    im[95:120, 450:474] = (240, 240, 240)

    anchor_desc = extract_reid_descriptor(im, 50, 52, 74, 122)
    assert anchor_desc is not None
    gal = TargetAnchorGallery(primary_desc=anchor_desc, ema_desc=anchor_desc, audit_interval_sec=5.0)

    # 10 px = 1 metre: x_m = x_px / 10.0 - 36.0
    H_id = np.array([[0.1, 0.0, -36.0], [0.0, 0.1, -12.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_map = {f: H_id for f in range(90)}

    rows = []
    fmap = {}
    for f in range(20):
        rows.append((f, 50.0, 52.0, 74.0, 122.0, 0.92, "person", 8))
        fmap[f] = im
    # After a 2.0s gap (frames 20..69), ONLY distant teammate #19 (40m away -> impossible 20 m/s!) appears
    for f in range(70, 90):
        rows.append((f, 450.0, 52.0, 474.0, 122.0, 0.92, "person", 19))
        fmap[f] = im

    df_in = pd.DataFrame(rows, columns=cv_service.DET_COLUMNS + ["track_id"])
    stitched, used_tid, diag = stitch_and_verify_chunk_tracks(
        tracks_chunk=df_in,
        frame_img_map=fmap,
        frame_offset=0,
        target_tid=8,
        gallery=gal,
        fps=25.0,
        eff_fps=25.0,
        embedder=None,
        frame_homographies=H_map,
    )
    assert used_tid == 8
    # Distant identical-kit teammate #19 MUST NOT be stitched onto #8!
    assert diag["intra_chunk_stitches"] == 0
    assert int((stitched["track_id"] == 8).sum()) == 20


def test_global_ball_spline_pass_chains_and_attack_map(tmp_path):
    """Verify cross-chunk Catmull-Rom ball spline, numbered pass chains, turnover reset, and attack_map.png."""
    import pandas as pd
    from modules.cv.step_05_chunked_video_orchestration.cv.events import (
        extract_pass_chains,
        interpolate_global_ball_spline,
    )
    from modules.cv.step_05_chunked_video_orchestration.cv.tactical_2d import render_static_attack_map

    # 1. Global spline bridges a 0.8s gap smoothly without overshoot
    sparse_bm = {0: (0.0, 0.0), 5: (4.0, 2.0), 25: (14.0, 4.0), 30: (18.0, 5.0)}
    filled = interpolate_global_ball_spline(sparse_bm, list(range(31)), fps=25.0, max_gap_s=1.45)
    assert 15 in filled
    assert 4.0 < filled[15][0] < 14.0
    assert 1.5 < filled[15][1] < 4.5

    # 2. Extract 2-pass buildup chain (home #1 -> home #2 -> home #3), then turnover to away #10
    p_rows = []
    b_map = {}
    team_map = {1: "home", 2: "home", 3: "home", 10: "away"}
    # Home #1 holds ball at (0, 0) frames 0..10
    for f in range(0, 11):
        p_rows.append((f, 1, 0.0, 0.0, "person"))
        b_map[f] = (0.2, 0.0)
    # Home #2 holds ball at (12, 6) frames 20..32 (pass 1)
    for f in range(20, 33):
        p_rows.append((f, 2, 12.0 + (f - 20) * 0.35, 6.0, "person"))
        b_map[f] = (12.0 + (f - 20) * 0.35 + 0.2, 6.0)
    # Home #3 holds ball at (28, -2) frames 42..52 (pass 2)
    for f in range(42, 53):
        p_rows.append((f, 3, 28.0, -2.0, "person"))
        b_map[f] = (28.2, -2.0)
    # Turnover to away #10 at (31, -2) frames 62..72
    for f in range(62, 73):
        p_rows.append((f, 10, 31.0, -2.0, "person"))
        b_map[f] = (31.2, -2.0)

    pitch_df = pd.DataFrame(p_rows, columns=["frame", "track_id", "x", "y", "cls"])
    chains, owners = extract_pass_chains(pitch_df, b_map, team_map, fps=25.0, eff_fps=25.0)
    assert len(chains) == 1
    assert chains[0]["team"] == "home"
    assert chains[0]["passes_count"] == 2
    assert chains[0]["ended_by"] == "turnover"
    assert chains[0]["total_distance_m"] > 20.0
    assert any(s["type"] == "carry" for s in chains[0]["segments"])
    assert 5 in owners and owners[5][0] == 1
    assert 65 in owners and owners[65][0] == 10

    # 3. Render static attack_map.png
    out_png = tmp_path / "attack_map.png"
    ok = render_static_attack_map(chain=chains[0], out_png=out_png, player_name="Test Mid")
    assert ok is True
    assert out_png.is_file() and out_png.stat().st_size > 15000


def test_ball_tracker_picks_nearest_plausible_candidate_and_rejects_jump():
    """Verify tight 1-frame kinematic gate picks the closest plausible ball over a distant high-conf false positive."""
    import pandas as pd
    from modules.cv.step_05_chunked_video_orchestration.cv.events import _track_and_bridge_ball_chunk

    rows = [
        # Frame 0: clear true ball at (100, 300)
        (0, 95, 295, 105, 305, 0.85, "ball"),
        # Frame 1: BOTH distant high-conf white sock (360, 120, conf=0.88) AND close faint true ball (110, 302, conf=0.18)
        (1, 355, 115, 365, 125, 0.88, "ball"),
        (1, 105, 297, 115, 307, 0.18, "ball"),
        # Frame 2: ONLY impossible distant false positive (500, 100, conf=0.92) -> MUST BE REJECTED & bridged!
        (2, 495, 95, 505, 105, 0.92, "ball"),
        # Frame 3: true ball continues smoothly at (130, 305)
        (3, 125, 300, 135, 310, 0.80, "ball"),
    ]
    balls_df = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"])
    empty_tracks = pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls", "track_id"])

    clean_px, _, clean_state = _track_and_bridge_ball_chunk(
        balls_df, empty_tracks, fps=30.0, eff_fps=30.0, med_h_px=55.0, frame_homographies=None, all_frames=[0, 1, 2, 3]
    )
    # Frame 1 MUST choose the close (110, 302) candidate, NOT the distant 0.88 false positive!
    assert abs(clean_px[1][0] - 110.0) < 12.0
    assert abs(clean_px[1][1] - 302.0) < 12.0
    # Frame 2 MUST be bridged smoothly between frame 1 and frame 3 (never jumping to x=500!)
    assert 108.0 < clean_px[2][0] < 132.0
    assert clean_state[2] == "interpolated"







