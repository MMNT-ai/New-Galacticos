"""Custom Scouting Studio routes (manual stat input & CSV batch evaluation)."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from ..core.state import ensure_initialized, state
from ..schemas.api import CustomCsvUploadResponse, CustomPlayerEvaluateRequest, FullPlayerReport
from ..services.custom_eval import evaluate_custom_csv_bytes, evaluate_custom_player, generate_template_csv

router = APIRouter(tags=["Custom Studio"])


@router.post("/api/custom/evaluate", response_model=FullPlayerReport)
def custom_evaluate_player(req: CustomPlayerEvaluateRequest) -> FullPlayerReport:
    ensure_initialized()
    return evaluate_custom_player(req, ml=state.ml, repo=state.repo, photos=state.photos)


@router.post("/api/custom/upload-csv", response_model=CustomCsvUploadResponse)
def custom_upload_csv(file: UploadFile = File(...)) -> CustomCsvUploadResponse:
    ensure_initialized()
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
    try:
        raw = file.file.read(10 * 1024 * 1024 + 1)
        if len(raw) > 10 * 1024 * 1024:
            raise ValueError("CSV file exceeds 10 MB limit.")
        return evaluate_custom_csv_bytes(raw, ml=state.ml, repo=state.repo, photos=state.photos)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        file.file.close()


@router.get("/api/custom/template-csv")
def custom_template_csv() -> PlainTextResponse:
    return PlainTextResponse(
        content=generate_template_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="new_galacticos_template.csv"'},
    )
