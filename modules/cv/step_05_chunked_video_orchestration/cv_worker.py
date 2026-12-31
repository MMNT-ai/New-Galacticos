"""Durable local job store and serialized single-worker orchestration for video CV jobs."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, RLock
from typing import Any, BinaryIO, Callable, Optional

from backend.app.core.config import settings
from backend.app.schemas.api import (
    PositionML,
    TrackCandidate,
    TrackSelectRequest,
    VideoAnalyzePathRequest,
    VideoJobStatus,
    VideoReportResponse,
)
from backend.app.services.cv_service import (
    ALLOWED_VIDEO_EXTS,
    JobCancelledError,
    generate_preview_for_job,
    run_full_video_analysis,
    validate_video_file,
)
from backend.app.services.ml_service import MLScoutingService

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_text(path: Path, retries: int = 10) -> str:
    """Read text file cleanly on Windows even during brief antivirus/poll handle overlaps."""
    for attempt in range(retries):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(min(0.08, 0.015 * (attempt + 1)))
    return path.read_text(encoding="utf-8")


def _atomic_json_write(path: Path, payload: str, retries: int = 15) -> None:
    """Atomic JSON write with Windows-safe retry & direct-write fallback against WinError 5."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".json")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        for attempt in range(retries):
            try:
                tmp_path.replace(path)
                return
            except PermissionError:
                if attempt < retries - 1:
                    time.sleep(min(0.10, 0.02 * (attempt + 1)))
                else:
                    # Windows Defender / external handle blocked Rename: overwrite target cleanly
                    for w_attempt in range(5):
                        try:
                            path.write_text(payload, encoding="utf-8")
                            return
                        except PermissionError:
                            if w_attempt == 4:
                                raise
                            time.sleep(0.05)
    finally:
        tmp_path.unlink(missing_ok=True)


class VideoJobManager:
    """Thread-safe local JSON job store backed by a single serialized GPU/CV worker."""

    def __init__(self, ml_service: MLScoutingService, jobs_dir: Path | None = None):
        self.ml_service = ml_service
        self.jobs_dir = jobs_dir or settings.jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._status_cache: dict[str, VideoJobStatus] = {}
        self._cancel_events: dict[str, Event] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-worker")
        self._recover_interrupted_jobs()

    def _job_dir(self, job_id: str) -> Path:
        safe_id = "".join(ch for ch in job_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_id or safe_id != job_id:
            raise ValueError("Invalid job_id")
        return self.jobs_dir / safe_id

    def _recover_interrupted_jobs(self) -> None:
        for jfile in self.jobs_dir.glob("*/job.json"):
            try:
                data = json.loads(jfile.read_text(encoding="utf-8"))
                status = VideoJobStatus(**data["status_model"])
                if status.status in ("queued", "preparing_preview", "running"):
                    status.status = "failed"
                    status.error_code = "WORKER_RESTARTED"
                    status.error_message = "Analysis interrupted by server restart; please submit the job again."
                    status.updated_at_utc = _utc_now()
                    data["status_model"] = status.model_dump()
                    _atomic_json_write(jfile, json.dumps(data, indent=2))
            except Exception as exc:
                logger.debug("Skipping corrupted job file %s: %s", jfile, exc)

    def _save_job(self, job_dir: Path, status: VideoJobStatus, internal_meta: dict[str, Any]) -> None:
        with self._lock:
            self._status_cache[status.job_id] = status.model_copy(deep=True)
            payload = {
                "status_model": status.model_dump(),
                "internal": internal_meta,
            }
            _atomic_json_write(job_dir / "job.json", json.dumps(payload, indent=2))

    def _make_progress_cb(
        self, job_dir: Path, status: VideoJobStatus, internal: dict[str, Any]
    ) -> Callable[[str, int, Optional[float], str], None]:
        """Update cached + persisted progress cleanly without letting a transient lock abort GPU work."""

        def _cb(stage: str, idx: int, pct: Optional[float], msg: str) -> None:
            status.current_stage = stage
            status.stage_index = idx
            status.progress_percent = pct
            status.message = msg
            status.updated_at_utc = _utc_now()
            try:
                self._save_job(job_dir, status, internal)
            except PermissionError as exc:
                logger.warning("Transient file lock skipped interim job.json flush for %s: %s", status.job_id, exc)

        return _cb

    def _load_job_record(self, job_id: str) -> tuple[Path, VideoJobStatus, dict[str, Any]]:
        with self._lock:
            jdir = self._job_dir(job_id)
            jfile = jdir / "job.json"
            if not jfile.is_file():
                raise FileNotFoundError(f"Job '{job_id}' not found.")
            data = json.loads(_safe_read_text(jfile))
            st = VideoJobStatus(**data["status_model"])
            self._status_cache[job_id] = st.model_copy(deep=True)
            return jdir, st, data.get("internal", {})

    def get_status(self, job_id: str) -> VideoJobStatus:
        with self._lock:
            self._job_dir(job_id)
            cached = self._status_cache.get(job_id)
            if cached is not None:
                return cached.model_copy(deep=True)
        _, status, _ = self._load_job_record(job_id)
        return status

    def list_jobs(self, limit: int = 20) -> list[VideoJobStatus]:
        with self._lock:
            items: list[VideoJobStatus] = []
            for jfile in self.jobs_dir.glob("*/job.json"):
                jid = jfile.parent.name
                cached = self._status_cache.get(jid)
                if cached is not None:
                    items.append(cached.model_copy(deep=True))
                    continue
                try:
                    data = json.loads(_safe_read_text(jfile))
                    st = VideoJobStatus(**data["status_model"])
                    self._status_cache[jid] = st.model_copy(deep=True)
                    items.append(st)
                except Exception:
                    continue
            items.sort(key=lambda s: s.created_at_utc, reverse=True)
            return items[:limit]

    def create_from_path(self, req: VideoAnalyzePathRequest) -> VideoJobStatus:
        video_path = Path(req.video_path).expanduser().resolve()
        fps, n_frames, _, _ = validate_video_file(video_path)
        cal_path = Path(req.calibration_path).expanduser().resolve() if req.calibration_path else None
        if req.calibration_path and (cal_path is None or not cal_path.is_file()):
            raise ValueError(f"Calibration file not found: {req.calibration_path}")

        job_id = uuid.uuid4().hex[:12]
        jdir = self._job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        now = _utc_now()

        status = VideoJobStatus(
            job_id=job_id,
            status="queued",
            current_stage="upload_validation",
            stage_index=1,
            total_stages=14,
            progress_percent=5.0,
            message="Local video path validated cleanly; queued for preview detection.",
            created_at_utc=now,
            updated_at_utc=now,
            player_name=req.player_name,
            position_group=req.position_group,
            video_filename=video_path.name,
            duration_sec=round(n_frames / fps, 2),
            fps=round(fps, 2),
            n_frames=n_frames,
            calibrated=bool(cal_path),
        )
        internal = {
            "video_path": str(video_path),
            "calibration_path": str(cal_path) if cal_path else None,
            "player_name": req.player_name,
            "position_group": req.position_group,
            "player_age": float(req.player_age),
            "height_cm": float(req.height_cm),
            "weight_kg": float(req.weight_kg),
            "league_power_rating": float(req.league_power_rating),
            "use_vlm": bool(req.use_vlm),
        }
        self._save_job(jdir, status, internal)
        self._executor.submit(self._run_preview_worker, job_id)
        return status

    def create_from_upload(
        self,
        *,
        filename: str,
        stream: BinaryIO,
        player_name: str,
        position_group: PositionML,
        player_age: float,
        height_cm: float,
        weight_kg: float,
        league_power_rating: float,
        use_vlm: bool,
    ) -> VideoJobStatus:
        ext = Path(filename or "upload.mp4").suffix.lower() or ".mp4"
        if ext not in ALLOWED_VIDEO_EXTS:
            raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTS)}")

        job_id = uuid.uuid4().hex[:12]
        jdir = self._job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        dest = jdir / f"source{ext}"
        max_bytes = settings.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with dest.open("wb") as out:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError(f"Uploaded file exceeds {settings.max_upload_mb} MB limit.")
                    out.write(chunk)
            fps, n_frames, _, _ = validate_video_file(dest)
        except BaseException:
            shutil.rmtree(jdir, ignore_errors=True)
            raise

        now = _utc_now()
        status = VideoJobStatus(
            job_id=job_id,
            status="queued",
            current_stage="upload_validation",
            stage_index=1,
            total_stages=14,
            progress_percent=5.0,
            message="Video signature and codec verified; queued for preview Track ID scan.",
            created_at_utc=now,
            updated_at_utc=now,
            player_name=player_name,
            position_group=position_group,
            video_filename=Path(filename).name,
            duration_sec=round(n_frames / fps, 2),
            fps=round(fps, 2),
            n_frames=n_frames,
            calibrated=False,
        )
        internal = {
            "video_path": str(dest),
            "calibration_path": None,
            "player_name": player_name,
            "position_group": position_group,
            "player_age": float(player_age),
            "height_cm": float(height_cm),
            "weight_kg": float(weight_kg),
            "league_power_rating": float(league_power_rating),
            "use_vlm": bool(use_vlm),
        }
        self._save_job(jdir, status, internal)
        self._executor.submit(self._run_preview_worker, job_id)
        return status

    def _get_cancel_event(self, job_id: str) -> Event:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                ev = Event()
                self._cancel_events[job_id] = ev
            return ev

    def cancel_job(self, job_id: str) -> VideoJobStatus:
        """Request cooperative cancellation of a queued, previewing, awaiting, or running CV job."""
        jdir, status, internal = self._load_job_record(job_id)
        if status.status in ("completed", "failed", "cancelled"):
            return status
        ev = self._get_cancel_event(job_id)
        ev.set()
        if status.status in ("queued", "awaiting_track_selection"):
            status.status = "cancelled"
            status.current_stage = "cancelled"
            status.message = "Job cancelled by user before full execution."
            status.updated_at_utc = _utc_now()
            self._save_job(jdir, status, internal)
        else:
            status.message = "Cancellation requested — stopping cleanly at next safe checkpoint..."
            status.updated_at_utc = _utc_now()
            self._save_job(jdir, status, internal)
        return status

    def _run_preview_worker(self, job_id: str) -> None:
        cancel_ev = self._get_cancel_event(job_id)
        try:
            jdir, status, internal = self._load_job_record(job_id)
            if cancel_ev.is_set() or status.status == "cancelled":
                raise JobCancelledError("Cancelled before preview started.")
            status.status = "preparing_preview"
            status.updated_at_utc = _utc_now()
            self._save_job(jdir, status, internal)

            candidates, frame_urls, prev_mp4_url, meta = generate_preview_for_job(
                Path(internal["video_path"]),
                jdir,
                job_id,
                progress_cb=self._make_progress_cb(jdir, status, internal),
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                raise JobCancelledError("Cancelled during preview.")
            status.status = "awaiting_track_selection"
            status.current_stage = "target_track_selection"
            status.stage_index = 3
            status.progress_percent = 30.0
            status.message = f"Preview ready: detected {len(candidates)} candidate visual Track IDs. Select the target player to continue."
            status.preview_frames = frame_urls
            status.preview_video_url = prev_mp4_url
            status.track_candidates = candidates
            status.duration_sec = round(meta["duration_sec"], 2)
            status.fps = round(meta["fps"], 2)
            status.n_frames = int(meta["n_frames"])
            status.updated_at_utc = _utc_now()
            self._save_job(jdir, status, internal)
        except JobCancelledError:
            try:
                jdir, status, internal = self._load_job_record(job_id)
                status.status = "cancelled"
                status.current_stage = "cancelled"
                status.message = "Preview cancelled cleanly by user."
                status.updated_at_utc = _utc_now()
                self._save_job(jdir, status, internal)
            except Exception:
                pass
        except Exception as exc:
            logger.exception("Preview job %s failed", job_id)
            try:
                jdir, status, internal = self._load_job_record(job_id)
                status.status = "failed"
                status.error_code = "PREVIEW_FAILED"
                status.error_message = str(exc)[:300]
                status.updated_at_utc = _utc_now()
                self._save_job(jdir, status, internal)
            except Exception:
                pass

    def select_track_and_run(self, job_id: str, req: TrackSelectRequest) -> VideoJobStatus:
        jdir, status, internal = self._load_job_record(job_id)
        if status.status != "awaiting_track_selection":
            raise ValueError(f"Job '{job_id}' is in state '{status.status}', not 'awaiting_track_selection'.")
        valid_ids = {c.track_id for c in status.track_candidates}
        if req.track_id not in valid_ids:
            raise ValueError(f"Track ID #{req.track_id} is not among detected candidates {sorted(valid_ids)}.")

        internal["use_vlm"] = bool(req.use_vlm)
        status.selected_track_id = req.track_id
        status.status = "running"
        status.current_stage = "player_detection"
        status.stage_index = 4
        status.progress_percent = 32.0
        status.message = f"Confirmed visual Target Track #{req.track_id}. Queued full video analysis."
        status.updated_at_utc = _utc_now()
        self._save_job(jdir, status, internal)
        self._executor.submit(self._run_full_worker, job_id)
        return status

    def _run_full_worker(self, job_id: str) -> None:
        cancel_ev = self._get_cancel_event(job_id)
        try:
            jdir, status, internal = self._load_job_record(job_id)
            if cancel_ev.is_set() or status.status == "cancelled":
                raise JobCancelledError("Cancelled before full analysis started.")

            cal_path = Path(internal["calibration_path"]) if internal.get("calibration_path") else None
            report = run_full_video_analysis(
                video_path=Path(internal["video_path"]),
                job_dir=jdir,
                job_id=job_id,
                player_name=str(internal["player_name"]),
                position_group=internal["position_group"],
                player_age=float(internal["player_age"]),
                height_cm=float(internal["height_cm"]),
                weight_kg=float(internal["weight_kg"]),
                league_power_rating=float(internal["league_power_rating"]),
                target_track_id=int(status.selected_track_id or 1),
                use_vlm=bool(internal.get("use_vlm", False)),
                calibration_path=cal_path,
                ml_service=self.ml_service,
                progress_cb=self._make_progress_cb(jdir, status, internal),
                cancel_event=cancel_ev,
            )
            status.status = "completed"
            status.current_stage = "completed"
            status.stage_index = 14
            status.progress_percent = 100.0
            status.calibrated = report.telemetry.calibrated_pitch_metres
            status.message = "Completed video tracking, event bridging, and 3-model ML inference."
            status.updated_at_utc = _utc_now()
            self._save_job(jdir, status, internal)
        except JobCancelledError:
            try:
                jdir, status, internal = self._load_job_record(job_id)
                status.status = "cancelled"
                status.current_stage = "cancelled"
                status.message = "Video analysis cancelled cleanly by user."
                status.updated_at_utc = _utc_now()
                self._save_job(jdir, status, internal)
            except Exception:
                pass
        except Exception as exc:
            logger.exception("Full CV analysis %s failed", job_id)
            try:
                jdir, status, internal = self._load_job_record(job_id)
                status.status = "failed"
                status.error_code = "ANALYSIS_FAILED"
                status.error_message = str(exc)[:300]
                status.updated_at_utc = _utc_now()
                self._save_job(jdir, status, internal)
            except Exception:
                pass

    def get_report(self, job_id: str) -> VideoReportResponse:
        with self._lock:
            jdir, status, _ = self._load_job_record(job_id)
            if status.status != "completed":
                raise ValueError(f"Report unavailable: job status is '{status.status}'.")
            rfile = jdir / "report.json"
            if not rfile.is_file():
                raise FileNotFoundError("Persisted report.json missing for completed job.")
            return VideoReportResponse.model_validate_json(_safe_read_text(rfile))

    def resolve_asset(self, job_id: str, asset_name: str) -> Path:
        jdir = self._job_dir(job_id).resolve()
        clean_name = Path(asset_name).name
        if not clean_name or clean_name != asset_name or clean_name.endswith(".json") or clean_name.startswith("source"):
            raise ValueError("Invalid or restricted asset name.")
        target = (jdir / clean_name).resolve()
        if target.parent != jdir or not target.is_file():
            raise FileNotFoundError(f"Asset '{clean_name}' not found.")
        return target
