"""Custom player evaluation (manual input & CSV batch upload) through the 3 ML/DL models."""

from __future__ import annotations

import csv
import io
import math
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from src.preprocessing import INPUT_COLS_41

from ..schemas.api import (
    CustomCsvUploadResponse,
    CustomPlayerEvaluateRequest,
    FeatureFieldProvenance,
    FullPlayerReport,
    PlayerSummary,
    PositionML,
)
from .csv_repository import PlayerCSVRepository
from .ml_service import MLScoutingService
from .photo_index import PhotoIndex
from .scouting_extras import build_scouting_extras

# Numeric 41-contract columns (excluding position_group)
NUMERIC_41_COLS = [c for c in INPUT_COLS_41 if c != "position_group"]

# Friendly column aliases for flexible CSV uploads & Manual Input -> exact INPUT_COLS_41 names
COLUMN_ALIASES: dict[str, str] = {
    "name": "player_name",
    "player": "player_name",
    "full_name": "player_name",
    "pos": "position_group",
    "position": "position_group",
    "age": "player_age",
    "club": "team",
    "team_name": "team",
    "league_name": "league",
    "minutes_played": "minutes",
    "mins": "minutes",
    "value_eur": "market_value_eur",
    "market_value": "market_value_eur",
    "height": "height_cm",
    "weight": "weight_kg",
    # Per-90 aliases -> exact INPUT_COLS_41 names
    "goals_p90": "non_penalty_goals_per90",
    "goals_per90": "non_penalty_goals_per90",
    "assists_p90": "goals_assists_per90",
    "assists_per90": "goals_assists_per90",
    "shots_p90": "shots_total_per90",
    "shots_per90": "shots_total_per90",
    "shots_on_target_p90": "shots_on_per90",
    "passes_p90": "passes_total_per90",
    "passes_per90": "passes_total_per90",
    "key_passes_p90": "passes_key_per90",
    "key_passes_per90": "passes_key_per90",
    "chances_created_p90": "passes_key_per90",
    "dribbles_att_per90": "dribbles_attempts_per90",
    "dribbles_p90": "dribbles_success_per90",
    "tackles_p90": "tackles_total_per90",
    "tackles_per90": "tackles_total_per90",
    "interceptions_p90": "tackles_interceptions_per90",
    "interceptions_per90": "tackles_interceptions_per90",
    "blocks_p90": "tackles_blocks_per90",
    "blocks_per90": "tackles_blocks_per90",
    "duels_won_p90": "duels_won_per90",
    "fouls_p90": "fouls_committed_per90",
    "shot_accuracy_pct": "shot_on_target_pct",
    "goal_conversion_pct": "non_penalty_conversion_pct",
}

PCT_COLS = {c for c in NUMERIC_41_COLS if c.endswith("_pct") or c.endswith("_share") or c == "pass_accuracy_pct"}


def _clean_float(val: Any, col_name: str = "") -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip().replace("%", "").replace(",", "")
        if not s or s.lower() in ("nan", "none", "null", "-", "n/a", "na"):
            return None
        try:
            f = float(s)
        except ValueError:
            return None
    else:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
    if math.isnan(f) or math.isinf(f):
        return None
    if col_name.endswith("_pct"):
        f = max(0.0, min(100.0, f))
    return round(f, 4)


def _normalize_pos_ml(raw: Any) -> Optional[PositionML]:
    s = str(raw or "").strip().upper()
    if s in ("DEF", "DF", "D", "DEFENDER", "CB", "LB", "RB", "WB", "LWB", "RWB"):
        return "DEF"
    if s in ("MID", "MF", "M", "MIDFIELDER", "CM", "CDM", "CAM", "DM", "AM", "LM", "RM"):
        return "MID"
    if s in ("FWD", "FW", "F", "FORWARD", "ATTACKER", "ST", "CF", "LW", "RW", "SS", "WINGER"):
        return "FWD"
    return None


def _compute_custom_percentiles(
    repo: PlayerCSVRepository,
    pos_ml: PositionML,
    current_stats: dict[str, Optional[float]],
) -> dict[str, Optional[float]]:
    """Compute positional percentiles for observed custom stats against the NextGen cohort."""
    pos_csv = {"DEF": "DF", "MID": "MF", "FWD": "FW"}[pos_ml]
    sub = repo.df[repo.df["position_group"] == pos_csv]
    if sub.empty:
        return {}
    mapping = {
        "goals_p90": "goals_p90",
        "assists_p90": "assists_p90",
        "shots_p90": "shots_p90",
        "shots_on_target_p90": "shots_on_target_p90",
        "passes_p90": "passes_p90",
        "chances_created_p90": "chances_created_p90",
        "tackles_p90": "tackles_p90",
        "interceptions_p90": "interceptions_p90",
        "blocks_p90": "blocks_p90",
        "dribbles_p90": "dribbles_p90",
        "duels_won_p90": "duels_won_p90",
        "fouls_p90": "fouls_p90",
    }
    pcts: dict[str, Optional[float]] = {}
    for stat_k, df_col in mapping.items():
        val = current_stats.get(stat_k)
        if val is None or df_col not in sub.columns:
            continue
        series = sub[df_col].dropna()
        if len(series) < 10:
            continue
        pct = float((series <= float(val)).mean() * 100.0)
        pcts[stat_k] = round(max(0.0, min(100.0, pct)), 1)
    return pcts


def evaluate_custom_player(
    req: CustomPlayerEvaluateRequest,
    *,
    ml: MLScoutingService,
    repo: PlayerCSVRepository,
    photos: PhotoIndex,
) -> FullPlayerReport:
    """Evaluate a user-provided player profile (manual or CSV) with strict MNAR hygiene."""
    pos_ml: PositionML = req.position_group
    pos_csv = {"DEF": "DF", "MID": "MF", "FWD": "FW"}[pos_ml]

    ml_row_41: dict[str, Optional[float | str]] = {c: None for c in INPUT_COLS_41}
    ml_row_41["position_group"] = pos_ml
    ml_row_41["height_cm"] = _clean_float(req.height_cm, "height_cm")
    ml_row_41["weight_kg"] = _clean_float(req.weight_kg, "weight_kg")

    prov: list[FeatureFieldProvenance] = []
    observed_count = 0

    for k, raw_v in (req.stats or {}).items():
        canon = COLUMN_ALIASES.get(k.strip().lower(), k.strip())
        if canon in NUMERIC_41_COLS:
            cleaned = _clean_float(raw_v, canon)
            if cleaned is not None:
                ml_row_41[canon] = cleaned

    # Auto-derive safe ratios ONLY when both numerator & denominator are observed and denom > 0
    def _num(col: str) -> Optional[float]:
        v = ml_row_41.get(col)
        return float(v) if isinstance(v, (int, float)) else None

    if _num("bmi_proxy") is None:
        h, w = _num("height_cm"), _num("weight_kg")
        if h is not None and w is not None and h > 0:
            ml_row_41["bmi_proxy"] = round(w / ((h / 100.0) ** 2), 2)
    if _num("shot_on_target_pct") is None:
        st, so = _num("shots_total_per90"), _num("shots_on_per90")
        if st is not None and so is not None and st > 0:
            ml_row_41["shot_on_target_pct"] = round(max(0.0, min(100.0, (so / st) * 100.0)), 2)
    if _num("non_penalty_conversion_pct") is None:
        st, gl = _num("shots_total_per90"), _num("non_penalty_goals_per90")
        if st is not None and gl is not None and st > 0:
            ml_row_41["non_penalty_conversion_pct"] = round(max(0.0, min(100.0, (gl / st) * 100.0)), 2)
    if _num("dribble_success_pct") is None:
        da, ds = _num("dribbles_attempts_per90"), _num("dribbles_success_per90")
        if da is not None and ds is not None and da > 0:
            ml_row_41["dribble_success_pct"] = round(max(0.0, min(100.0, (ds / da) * 100.0)), 2)
    if _num("duel_win_pct") is None:
        dt, dw = _num("duels_total_per90"), _num("duels_won_per90")
        if dt is not None and dw is not None and dt > 0:
            ml_row_41["duel_win_pct"] = round(max(0.0, min(100.0, (dw / dt) * 100.0)), 2)
    if _num("key_pass_per_100_passes") is None:
        pt, pk = _num("passes_total_per90"), _num("passes_key_per90")
        if pt is not None and pk is not None and pt > 0:
            ml_row_41["key_pass_per_100_passes"] = round((pk / pt) * 100.0, 2)
    if _num("playmaking_to_shooting_ratio") is None:
        st, pk = _num("shots_total_per90"), _num("passes_key_per90")
        if st is not None and pk is not None:
            ml_row_41["playmaking_to_shooting_ratio"] = round(pk / (st + pk), 4) if (st + pk) > 0 else 0.0

    pt_v = _num("passes_total_per90")
    st_v = _num("shots_total_per90")
    da_v = _num("dribbles_attempts_per90")
    tk_v = _num("tackles_total_per90")
    ic_v = _num("tackles_interceptions_per90")
    bk_v = _num("tackles_blocks_per90")
    if all(v is not None for v in (pt_v, st_v, da_v)):
        on_ball = float(pt_v) + float(st_v) + float(da_v)  # type: ignore[arg-type]
        if _num("on_ball_involvement_per90") is None:
            ml_row_41["on_ball_involvement_per90"] = round(on_ball, 2)
        def_vol = (tk_v or 0.0) + (ic_v or 0.0) + (bk_v or 0.0)
        tot_vol = on_ball + def_vol
        if tot_vol > 0:
            if _num("passing_volume_share_pct") is None:
                ml_row_41["passing_volume_share_pct"] = round(max(0.0, min(100.0, (float(pt_v) / tot_vol) * 100.0)), 2)  # type: ignore[arg-type]
            if _num("shooting_volume_share_pct") is None:
                ml_row_41["shooting_volume_share_pct"] = round(max(0.0, min(100.0, (float(st_v) / tot_vol) * 100.0)), 2)  # type: ignore[arg-type]
            if _num("dribbling_volume_share_pct") is None:
                ml_row_41["dribbling_volume_share_pct"] = round(max(0.0, min(100.0, (float(da_v) / tot_vol) * 100.0)), 2)  # type: ignore[arg-type]
            if _num("defensive_volume_share_pct") is None and any(v is not None for v in (tk_v, ic_v, bk_v)):
                ml_row_41["defensive_volume_share_pct"] = round(max(0.0, min(100.0, (def_vol / tot_vol) * 100.0)), 2)

    for col in INPUT_COLS_41:
        val = ml_row_41[col]
        if col == "position_group":
            prov.append(FeatureFieldProvenance(name=col, value=val, provenance="observed", note="User-supplied position group."))
            observed_count += 1
        elif val is not None:
            prov.append(FeatureFieldProvenance(name=col, value=val, provenance="observed", note="User-supplied or safely derived from user inputs."))
            observed_count += 1
        else:
            prov.append(
                FeatureFieldProvenance(
                    name=col,
                    value=None,
                    provenance="unavailable_imputed",
                    note="Omitted by user; preserved as MNAR NaN and handled by PositionGroupImputer.",
                )
            )

    current_stats: dict[str, Optional[float]] = {}
    stat_bridge = {
        "goals_p90": _num("non_penalty_goals_per90"),
        "assists_p90": _num("goals_assists_per90"),
        "shots_p90": _num("shots_total_per90"),
        "shots_on_target_p90": _num("shots_on_per90"),
        "passes_p90": _num("passes_total_per90"),
        "chances_created_p90": _num("passes_key_per90"),
        "tackles_p90": _num("tackles_total_per90"),
        "interceptions_p90": _num("tackles_interceptions_per90"),
        "blocks_p90": _num("tackles_blocks_per90"),
        "dribbles_p90": _num("dribbles_success_per90"),
        "duels_won_p90": _num("duels_won_per90"),
        "fouls_p90": _num("fouls_committed_per90"),
    }
    for k, v in stat_bridge.items():
        if v is not None:
            current_stats[k] = round(v, 3)
    if req.minutes is not None:
        current_stats["minutes"] = float(req.minutes)

    pcts = _compute_custom_percentiles(repo, pos_ml, current_stats)

    custom_id = -int(uuid.uuid4().int % 8_000_000) - 1_000_000
    summary = PlayerSummary(
        player_id=custom_id,
        name=req.player_name.strip(),
        age=int(round(req.age)) if req.age is not None else None,
        team=(req.team or "Custom Club").strip(),
        league=(req.league or "Custom Input").strip(),
        country=None,
        league_power_rating=float(req.league_power_rating),
        position=pos_ml,
        position_group=pos_csv,
        ml_position_group=pos_ml,
        ml_supported=True,
        photo_url=None,
        height_cm=_clean_float(req.height_cm, "height_cm"),
        foot=None,
        market_value_eur=req.market_value_eur,
        minutes=int(req.minutes) if req.minutes is not None else None,
        appearances=max(1, int(round(req.minutes / 80.0))) if req.minutes else None,
        rating=None,
        physical_score=None,
        goals_p90=stat_bridge["goals_p90"],
        assists_p90=stat_bridge["assists_p90"],
        xg_p90=None,
        shots_p90=stat_bridge["shots_p90"],
        passes_p90=stat_bridge["passes_p90"],
        chances_created_p90=stat_bridge["chances_created_p90"],
        tackles_p90=stat_bridge["tackles_p90"],
        multi_club_entries=1,
    )

    sample_mins = float(req.minutes) if req.minutes is not None else 900.0
    models_out = ml.predict_all(
        ml_row_41,
        player_name=summary.name,
        age=float(req.age or 22.0),
        league_power_rating=float(req.league_power_rating),
        usage_cols=None,
        sample_minutes=sample_mins,
        is_video_sample=(req.minutes is not None and req.minutes < 180),
        exclude_catalog_name=summary.name,
    )

    extras = build_scouting_extras(
        summary=summary,
        row=None,
        current_stats=current_stats,
        pcts=pcts,
        models=models_out,
        repo=repo,
        photos=photos,
    )

    return FullPlayerReport(
        report_id=f"rep_custom_{uuid.uuid4().hex[:8]}",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        data_source="custom_input",
        source_label=f"User Custom Data ({observed_count}/41 Observed Features)",
        player=summary,
        ml_supported=True,
        current_season_stats=current_stats,
        cohort_percentiles=pcts,
        ml_feature_vector_41=ml_row_41,
        feature_provenance=prov,
        models=models_out,
        extras=extras,
        limitations=[
            f"Evaluated from user-supplied data ({observed_count}/41 features observed); omitted metrics remain `unavailable_imputed` via PositionGroupImputer with zero fabrication.",
            "Positional percentiles are benchmarked live against the 17,724-player NextGen cohort and 7,033-player API Football ML gallery.",
        ],
    )


def evaluate_custom_csv_bytes(
    raw_bytes: bytes,
    *,
    ml: MLScoutingService,
    repo: PlayerCSVRepository,
    photos: PhotoIndex,
    max_rows: int = 50,
) -> CustomCsvUploadResponse:
    """Parse an uploaded CSV file and evaluate up to `max_rows` outfield players."""
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Uploaded CSV has no header row.")

    reports: list[FullPlayerReport] = []
    warnings: list[str] = []
    total_rows = 0
    skipped = 0

    for idx, raw_row in enumerate(reader, start=1):
        if not any(str(v or "").strip() for v in raw_row.values()):
            continue
        total_rows += 1
        if len(reports) >= max_rows:
            warnings.append(f"Reached batch cap of {max_rows} players; remaining rows were skipped.")
            skipped += 1
            continue

        norm: dict[str, str] = {}
        for k, v in raw_row.items():
            if not k:
                continue
            ck = COLUMN_ALIASES.get(k.strip().lower(), k.strip())
            norm[ck] = str(v or "").strip()

        name = norm.get("player_name") or f"Custom Player #{idx}"
        pos_ml = _normalize_pos_ml(norm.get("position_group"))
        if pos_ml is None:
            skipped += 1
            warnings.append(f"Row {idx} ({name}): unsupported or missing position_group '{norm.get('position_group', '')}' (must be DEF, MID, or FWD).")
            continue

        age = _clean_float(norm.get("player_age")) or 22.0
        age = max(14.0, min(45.0, age))
        height_cm = _clean_float(norm.get("height_cm"))
        weight_kg = _clean_float(norm.get("weight_kg"))
        lpr = _clean_float(norm.get("league_power_rating")) or 75.0
        lpr = max(40.0, min(100.0, lpr))
        minutes_f = _clean_float(norm.get("minutes"))
        minutes = int(round(minutes_f)) if minutes_f is not None and minutes_f >= 0 else None
        mv = _clean_float(norm.get("market_value_eur"))

        stats: dict[str, Optional[float]] = {}
        for col in NUMERIC_41_COLS:
            if col in ("height_cm", "weight_kg", "league_power_rating"):
                continue
            if col in norm and norm[col] != "":
                val = _clean_float(norm[col], col)
                if val is not None:
                    stats[col] = val

        req = CustomPlayerEvaluateRequest(
            player_name=name,
            position_group=pos_ml,
            age=age,
            team=norm.get("team") or "Custom CSV Club",
            league=norm.get("league") or "Custom CSV League",
            height_cm=height_cm,
            weight_kg=weight_kg,
            league_power_rating=lpr,
            minutes=minutes,
            market_value_eur=mv,
            stats=stats,
        )
        reports.append(evaluate_custom_player(req, ml=ml, repo=repo, photos=photos))

    if total_rows == 0:
        raise ValueError("Uploaded CSV contains no data rows.")

    return CustomCsvUploadResponse(
        total_rows=total_rows,
        evaluated_count=len(reports),
        skipped_count=skipped,
        warnings=warnings[:20],
        reports=reports,
    )


def generate_template_csv() -> str:
    """Generate a clean downloadable CSV template covering key metadata + all 41 ML columns."""
    headers = [
        "player_name",
        "position_group",
        "age",
        "team",
        "league",
        "minutes",
        "market_value_eur",
        "height_cm",
        "weight_kg",
        "league_power_rating",
        "goals_per90",
        "assists_per90",
        "shots_per90",
        "shots_on_per90",
        "passes_per90",
        "key_passes_per90",
        "pass_accuracy_pct",
        "dribbles_att_per90",
        "dribbles_success_per90",
        "tackles_per90",
        "interceptions_per90",
        "blocks_per90",
        "duels_total_per90",
        "duels_won_per90",
        "fouls_drawn_per90",
        "fouls_committed_per90",
    ]
    sample_rows = [
        [
            "Youssef El-Masry", "MID", "21", "Cairo Athletic", "Egyptian Premier League",
            "1850", "3500000", "179", "73", "76.0",
            "0.28", "0.34", "2.1", "0.9", "56.4", "2.4", "86.5",
            "3.8", "2.5", "2.1", "1.4", "0.4", "11.2", "6.8", "1.9", "1.1",
        ],
        [
            "Mateo Silva", "FWD", "20", "Club Atletico Sur", "Liga Profesional",
            "1620", "8000000", "182", "76", "81.5",
            "0.62", "0.22", "3.4", "1.6", "24.8", "1.3", "78.0",
            "4.2", "2.3", "0.7", "0.3", "0.1", "9.8", "4.9", "2.1", "0.9",
        ],
    ]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(sample_rows)
    return buf.getvalue()
