"""Zero-bloat Jersey Number OCR via Sharp Torso Contact Sheet + Single Batched VLM Call.

Avoids heavy multi-GB local OCR downloads on constrained Windows disks by:
  1. Selecting the sharpest upper-torso crops per prominent track (Laplacian sharpness x box height)
  2. Applying CLAHE local contrast enhancement + 2x Lanczos upscale onto a labeled contact sheet
  3. Reading all visible jersey numbers (1..99) in ONE compact multimodal VLM request with strict
     JSON parsing, range validation, and per-team duplicate suppression (falls back cleanly to
     optional local pytesseract/easyocr if installed, or returns `{}` with zero crashes).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class JerseyOcrResult:
    numbers: dict[int, int] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    contact_sheet_path: Optional[Path] = None


def extract_sharp_torso_crop(
    im_bgr: np.ndarray,
    box: tuple[float, float, float, float],
    *,
    tile_size: int = 96,
) -> tuple[Optional[np.ndarray], float]:
    """Extract CLAHE-enhanced upper-torso crop (jersey back/chest zone) + sharpness score."""
    ih, iw = im_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 10.0 or bh < 22.0:
        return None, 0.0

    # Upper-torso band (16%..58% vertically, 12%..88% horizontally) where jersey numbers live
    tx1 = max(0, int(round(x1 + 0.12 * bw)))
    tx2 = min(iw, int(round(x2 - 0.12 * bw)))
    ty1 = max(0, int(round(y1 + 0.16 * bh)))
    ty2 = min(ih, int(round(y1 + 0.58 * bh)))
    if (tx2 - tx1) < 8 or (ty2 - ty1) < 10:
        return None, 0.0

    crop = im_bgr[ty1:ty2, tx1:tx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Weight sharpness by vertical resolution so close, crisp players beat tiny far crops
    score = lap_var * min(2.0, bh / 75.0)

    # Local CLAHE contrast enhancement on L channel makes printed numbers pop under sunlight/shadows
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enh = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Aspect-preserving letterbox upscale onto clean dark tile
    ch, cw = enh.shape[:2]
    sc = min(tile_size / float(max(1, cw)), tile_size / float(max(1, ch)))
    nw, nh = max(2, int(round(cw * sc))), max(2, int(round(ch * sc)))
    resized = cv2.resize(enh, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    tile = np.full((tile_size, tile_size, 3), (18, 22, 28), dtype=np.uint8)
    ox = (tile_size - nw) // 2
    oy = (tile_size - nh) // 2
    tile[oy : oy + nh, ox : ox + nw] = resized
    return tile, score


def parse_jersey_json(raw_text: str, valid_tids: set[int]) -> dict[int, int]:
    """Parse VLM JSON response strictly into `{track_id: jersey_number (1..99)}`."""
    txt = (raw_text or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
    txt = re.sub(r"\s*```$", "", txt)
    s_idx = txt.find("{")
    e_idx = txt.rfind("}")
    if s_idx == -1 or e_idx <= s_idx:
        return {}
    try:
        obj = json.loads(txt[s_idx : e_idx + 1])
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}

    out: dict[int, int] = {}
    for k, v in obj.items():
        m_k = re.search(r"\d+", str(k))
        if not m_k:
            continue
        tid = int(m_k.group(0))
        if valid_tids and tid not in valid_tids:
            continue
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            num = int(round(float(v)))
        else:
            m_v = re.fullmatch(r"\s*#?(\d{1,2})\s*", str(v))
            if not m_v:
                continue
            num = int(m_v.group(1))
        if 1 <= num <= 99:
            out[tid] = num
    return out


class JerseyNumberReader:
    """Collects sharpest upper-torso crops during chunked tracking and resolves jersey numbers 1–99."""

    def __init__(self, *, max_tracks: int = 20, tile_size: int = 96):
        self.max_tracks = max(4, int(max_tracks))
        self.tile_size = max(64, int(tile_size))
        # track_id -> (best_sharpness_score, tile_bgr)
        self._best_crops: dict[int, tuple[float, np.ndarray]] = {}
        self._obs_counts: dict[int, int] = {}

    def update_from_chunk(
        self,
        tracks_chunk: pd.DataFrame,
        frame_img_map: dict[int, np.ndarray],
        frame_offset: int,
        *,
        sample_stride: int = 6,
    ) -> None:
        """Harvest sharpest torso tiles from a chunk with negligible CPU overhead."""
        if tracks_chunk is None or tracks_chunk.empty or not frame_img_map:
            return
        non_ref = tracks_chunk[tracks_chunk["cls"] != "referee"] if "cls" in tracks_chunk.columns else tracks_chunk
        if non_ref.empty:
            return

        for tid_k, grp in non_ref.groupby("track_id"):
            tid = int(tid_k)
            self._obs_counts[tid] = self._obs_counts.get(tid, 0) + len(grp)
            step = max(1, min(sample_stride, max(1, len(grp) // 4)))
            for r in grp.iloc[::step].head(5).itertuples(index=False):
                im = frame_img_map.get(int(r.frame) - frame_offset)
                if im is None:
                    continue
                tile, sc = extract_sharp_torso_crop(
                    im,
                    (float(r.x1), float(r.y1), float(r.x2), float(r.y2)),
                    tile_size=self.tile_size,
                )
                if tile is None or sc <= 5.0:
                    continue
                prev = self._best_crops.get(tid)
                if prev is None or sc > prev[0]:
                    self._best_crops[tid] = (sc, tile)

    def build_contact_sheet(
        self,
        *,
        target_tid: Optional[int] = None,
        out_path: Optional[Path] = None,
    ) -> tuple[Optional[np.ndarray], list[int]]:
        """Render top sharp track torso tiles onto one compact labeled contact sheet."""
        if not self._best_crops:
            return None, []

        # Prioritize target_tid + highest-observation & sharpest tracks
        ranked = sorted(
            self._best_crops.keys(),
            key=lambda t: (
                1 if (target_tid is not None and t == int(target_tid)) else 0,
                self._obs_counts.get(t, 0),
                self._best_crops[t][0],
            ),
            reverse=True,
        )[: self.max_tracks]

        n = len(ranked)
        cols = min(5, n)
        rows = int(math.ceil(n / float(cols)))
        hdr_h = 22
        cell_w = self.tile_size + 8
        cell_h = self.tile_size + hdr_h + 8
        sheet = np.full((rows * cell_h + 8, cols * cell_w + 8, 3), (14, 18, 24), dtype=np.uint8)

        for idx, tid in enumerate(ranked):
            r_i, c_i = divmod(idx, cols)
            x0 = 4 + c_i * cell_w + 4
            y0 = 4 + r_i * cell_h + 4
            cv2.rectangle(sheet, (x0, y0), (x0 + self.tile_size, y0 + hdr_h), (28, 36, 48), -1)
            cv2.putText(
                sheet,
                f"ID:{tid}",
                (x0 + 6, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (77, 255, 200) if (target_tid is not None and tid == int(target_tid)) else (80, 225, 255),
                1,
                cv2.LINE_AA,
            )
            sheet[y0 + hdr_h : y0 + hdr_h + self.tile_size, x0 : x0 + self.tile_size] = self._best_crops[tid][1]

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return sheet, ranked

    @staticmethod
    def _deduplicate_per_team(
        raw_nums: dict[int, int],
        team_map: dict[int, str],
        sharpness_by_tid: dict[int, float],
    ) -> dict[int, int]:
        """Prevent two players on the same team from sharing the exact same jersey number."""
        seen: dict[tuple[str, int], int] = {}
        ordered = sorted(raw_nums.keys(), key=lambda t: sharpness_by_tid.get(t, 0.0), reverse=True)
        clean: dict[int, int] = {}
        for tid in ordered:
            num = raw_nums[tid]
            tm = team_map.get(tid, "unknown")
            key = (tm, num)
            if tm in ("home", "away") and key in seen:
                continue
            seen[key] = tid
            clean[tid] = num
        return clean

    def read_numbers(
        self,
        *,
        target_tid: Optional[int] = None,
        team_map: Optional[dict[int, str]] = None,
        out_sheet_path: Optional[Path] = None,
        use_vlm: bool = True,
        provider: str = "openai_compatible",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        candidate_models: Optional[list[str]] = None,
    ) -> JerseyOcrResult:
        """Read visible jersey numbers (1..99) in 1 batched VLM call (with safe graceful fallback)."""
        sheet, tids = self.build_contact_sheet(target_tid=target_tid, out_path=out_sheet_path)
        if sheet is None or not tids:
            return JerseyOcrResult(diagnostics={"status": "no_crops", "tracks_evaluated": 0})

        tset = set(tids)
        sharp_map = {t: self._best_crops[t][0] for t in tids}
        tmap = team_map or {}
        diag: dict[str, Any] = {
            "status": "skipped",
            "tracks_evaluated": len(tids),
            "attempted_models": [],
            "succeeded_model": None,
            "errors": [],
        }

        if use_vlm and (api_key or (base_url and "11434" in base_url)):
            try:
                import litellm

                litellm.drop_params = True
                litellm.suppress_debug_info = True
                ok_enc, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok_enc:
                    b64_uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
                    prompt = (
                        "You are reading football player jersey numbers from a grid of cropped player torsos.\n"
                        "Each tile has a header label `ID:<number>`.\n"
                        "For each tile where a jersey number (integer 1 to 99) is CLEARLY legible on the shirt, "
                        "output it in a strict JSON object mapping the ID string to the integer jersey number. "
                        "If a tile is blurry, turned sideways, or unreadable, set its value to null — NEVER guess.\n"
                        'Example: {"1": 10, "4": null, "7": 23}\n'
                        "Return ONLY valid JSON."
                    )
                    content = [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": b64_uri}},
                    ]

                    base = (base_url or "").strip().rstrip("/")
                    is_nvidia = "nvidia.com" in base.lower()
                    is_openrouter = "openrouter.ai" in base.lower()
                    models_to_try = list(candidate_models or [])
                    if not models_to_try:
                        if model_name:
                            models_to_try.append(model_name)
                        if is_nvidia:
                            for m_alt in (
                                "qwen/qwen4-35b-a3b",
                                "minimaxai/minimax-m3.1-flash",
                                "stepfun-ai/step-5-preview",
                                "nvidia/nemotron-3.5-super-vl-120b-a12b",
                                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                            ):
                                if m_alt not in models_to_try:
                                    models_to_try.append(m_alt)

                    # Deduplicate while preserving order
                    dedup_models: list[str] = []
                    for m_c in models_to_try:
                        if m_c and m_c not in dedup_models:
                            dedup_models.append(m_c)

                    for m_c in dedup_models[:5]:
                        diag["attempted_models"].append(m_c)
                        if provider == "gemini":
                            lm_m = m_c if m_c.startswith("gemini/") else f"gemini/{m_c}"
                        elif is_openrouter:
                            lm_m = m_c if m_c.startswith("openrouter/") else f"openrouter/{m_c}"
                        else:
                            lm_m = m_c if m_c.startswith("openai/") else f"openai/{m_c}"
                        kw: dict[str, Any] = {
                            "model": lm_m,
                            "api_key": api_key or "ollama",
                            "messages": [{"role": "user", "content": content}],
                            "temperature": 0.0,
                            "max_tokens": 400,
                            "timeout": 25,
                            "num_retries": 0,
                            "drop_params": True,
                        }
                        if provider != "gemini" and not is_openrouter:
                            kw["api_base"] = base or "https://api.openai.com/v1"
                        if is_nvidia and "nemotron" in m_c.lower():
                            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                        try:
                            resp = litellm.completion(**kw)
                            txt = str(getattr(resp.choices[0].message, "content", "") or "").strip()
                            if not txt:
                                continue
                            parsed = parse_jersey_json(txt, tset)
                            clean = self._deduplicate_per_team(parsed, tmap, sharp_map)
                            diag["status"] = "vlm_ok"
                            diag["succeeded_model"] = m_c
                            diag["detected_count"] = len(clean)
                            return JerseyOcrResult(
                                numbers=clean,
                                diagnostics=diag,
                                contact_sheet_path=out_sheet_path if (out_sheet_path and out_sheet_path.is_file()) else None,
                            )
                        except Exception as exc:
                            diag["errors"].append(f"{m_c}: {str(exc)[:110]}")
                            continue
            except Exception as exc:
                diag["errors"].append(str(exc)[:120])

        # Optional lightweight local OCR fallback (only if pytesseract is installed on the host)
        try:
            import pytesseract  # type: ignore[import-not-found]

            local_parsed: dict[int, int] = {}
            for tid in tids:
                tile = self._best_crops[tid][1]
                g = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
                _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                txt = pytesseract.image_to_string(th, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()
                if txt.isdigit() and 1 <= int(txt) <= 99:
                    local_parsed[tid] = int(txt)
            clean = self._deduplicate_per_team(local_parsed, tmap, sharp_map)
            diag["status"] = "pytesseract_fallback"
            diag["detected_count"] = len(clean)
            return JerseyOcrResult(numbers=clean, diagnostics=diag, contact_sheet_path=out_sheet_path)
        except Exception:
            pass

        if diag["status"] == "skipped" and diag["attempted_models"]:
            diag["status"] = "vlm_unavailable"
        return JerseyOcrResult(
            numbers={},
            diagnostics=diag,
            contact_sheet_path=out_sheet_path if (out_sheet_path and out_sheet_path.is_file()) else None,
        )
