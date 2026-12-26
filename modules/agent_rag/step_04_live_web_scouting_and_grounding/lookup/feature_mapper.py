"""Maps verified grounded stats into the 41-column ML vector and finalized FullPlayerReport."""

from __future__ import annotations

import logging
import math
import sys
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from backend.app.core.config import settings
from backend.app.schemas.api import (
    FeatureFieldProvenance, FullPlayerReport, GeminiLookupRequest, GeminiLookupResponse,
    PlayerSummary, PositionML, SourceCitation,
)
from backend.app.services.ml_service import MLScoutingService
from .schema import GroundedPlayerStats, _infer_league_power, _safe_pct

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import BASE_STAT_COLS_40, INPUT_COLS_41  # noqa: E402

logger = logging.getLogger(__name__)


def _grounded_to_ml_vector(
    parsed: GroundedPlayerStats,
    position_override: Optional[PositionML] = None,
) -> tuple[dict[str, Optional[float | str]], dict[str, Optional[float]], list[FeatureFieldProvenance], dict[str, Any]]:
    pos: PositionML = position_override or parsed.position_group or "MID"
    mins = float(parsed.minutes or 0.0)
    scale = 1.0 if parsed.is_per90_already else (90.0 / mins)

    def p90(val: Optional[float]) -> Optional[float]:
        if val is None or not math.isfinite(val):
            return None
        return round(max(0.0, float(val) * scale), 4)

    goals = p90(parsed.goals_total)
    pen_goals = p90(parsed.penalty_goals_total)
    np_goals = max(0.0, round((goals or 0.0) - (pen_goals or 0.0), 4)) if goals is not None else None
    assists = p90(parsed.assists_total)
    # In the 41-col training schema, `goals_assists_per90` is pure assists per 90 (API-Football `goals.assists`).
    ga = assists
    shots = p90(parsed.shots_total)
    shots_on = p90(parsed.shots_on_target_total)
    passes = p90(parsed.passes_total)
    key_passes = p90(parsed.key_passes_total)
    drib_att = p90(parsed.dribbles_attempts_total)
    drib_suc = p90(parsed.dribbles_success_total)
    tackles = p90(parsed.tackles_total)
    interceptions = p90(parsed.interceptions_total)
    blocks = p90(parsed.blocks_total)
    duels_tot = p90(parsed.duels_total)
    duels_won = p90(parsed.duels_won_total)
    fouls_drawn = p90(parsed.fouls_drawn_total)
    fouls_comm = p90(parsed.fouls_committed_total)
    yellow = p90(parsed.yellow_cards_total)
    red = p90(parsed.red_cards_total)

    bmi = None
    if parsed.height_cm and parsed.weight_kg:
        bmi = round(parsed.weight_kg / ((parsed.height_cm / 100.0) ** 2), 2)

    on_ball = round((passes or 0.0) + (shots or 0.0) + (drib_att if drib_att is not None else (drib_suc or 0.0)), 4) if any(v is not None for v in (passes, shots, drib_att, drib_suc)) else None
    def_sum = (tackles or 0.0) + (interceptions or 0.0) + (blocks or 0.0)
    def_intensity = round(def_sum + (duels_tot if duels_tot is not None else (duels_won or 0.0)), 4) if any(v is not None for v in (tackles, interceptions, blocks, duels_tot, duels_won)) else None
    cards_w = round((yellow or 0.0) + 2.0 * (red or 0.0), 4) if (yellow is not None or red is not None) else None

    tot_act = None
    drib_for_vol = drib_att if drib_att is not None else drib_suc
    if any(v is not None for v in (passes, shots, drib_for_vol, tackles, interceptions, blocks)):
        tot = (passes or 0.0) + (shots or 0.0) + (drib_for_vol or 0.0) + def_sum
        tot_act = tot if tot > 0 else None

    play_to_shot = round(key_passes / (shots + key_passes), 4) if (key_passes is not None and shots is not None and (shots + key_passes) > 0) else None
    ret_proxy = None
    if drib_suc is not None and (drib_att is not None or fouls_drawn is not None):
        den = (drib_att or drib_suc or 0.0) + (fouls_drawn or 0.0) + (fouls_comm or 0.0)
        if den > 0:
            ret_proxy = round(min(100.0, ((drib_suc + (fouls_drawn or 0.0)) / den) * 100.0), 2)

    features: dict[str, Optional[float | str]] = {
        "position_group": pos,
        "height_cm": parsed.height_cm,
        "weight_kg": parsed.weight_kg,
        "bmi_proxy": bmi,
        "shot_on_target_pct": _safe_pct(shots_on, shots),
        "non_penalty_conversion_pct": _safe_pct(np_goals, shots),
        "duel_win_pct": _safe_pct(duels_won, duels_tot),
        "dribble_success_pct": _safe_pct(drib_suc, drib_att),
        "passing_volume_share_pct": _safe_pct(passes, tot_act) if passes is not None else None,
        "shooting_volume_share_pct": _safe_pct(shots, tot_act) if shots is not None else None,
        "dribbling_volume_share_pct": _safe_pct(drib_for_vol, tot_act) if drib_for_vol is not None else None,
        "defensive_volume_share_pct": _safe_pct(def_sum, tot_act) if tot_act is not None else None,
        "playmaking_to_shooting_ratio": play_to_shot,
        "key_pass_per_100_passes": _safe_pct(key_passes, passes),
        "ball_retention_under_pressure_proxy": ret_proxy,
        "on_ball_involvement_per90": on_ball,
        "defensive_duel_intensity_per90": def_intensity,
        "discipline_cards_weighted_per90": cards_w,
        "non_penalty_goals_per90": np_goals,
        "goals_assists_per90": ga,
        "shots_total_per90": shots,
        "shots_on_per90": shots_on,
        "passes_total_per90": passes,
        "passes_key_per90": key_passes,
        "dribbles_attempts_per90": drib_att,
        "dribbles_success_per90": drib_suc,
        "tackles_total_per90": tackles,
        "tackles_interceptions_per90": interceptions,
        "tackles_blocks_per90": blocks,
        "duels_total_per90": duels_tot,
        "duels_won_per90": duels_won,
        "fouls_drawn_per90": fouls_drawn,
        "fouls_committed_per90": fouls_comm,
        "team_goals_share_pct": None,
        "team_assists_share_pct": None,
        "team_shots_share_pct": None,
        "team_key_passes_share_pct": None,
        "team_passes_share_pct": None,
        "penalty_scored_per90": pen_goals,
        "cards_yellow_per90": yellow,
        "team_goal_contributions_share_pct": None,
    }

    apps = parsed.appearances
    usage = {
        "start_rate_pct": None,
        "minutes_per_appearance": round(min(120.0, mins / apps), 2) if (apps and apps > 0 and mins > 0) else None,
    }
    prov = [
        FeatureFieldProvenance(
            name=col,
            value=features[col],
            provenance=("observed" if features[col] is not None else "unavailable_imputed"),
            note=("Grounded web search statistic" if features[col] is not None else "Not reported in grounded web sources; imputed via training pipeline"),
        )
        for col in INPUT_COLS_41
    ]
    raw_display = {
        "season": parsed.season,
        "minutes": mins,
        "appearances": apps,
        "rating": parsed.rating,
        "goals_p90": goals,
        "assists_p90": assists,
        "shots_p90": shots,
        "shots_on_target_p90": shots_on,
        "chances_created_p90": key_passes,
        "passes_p90": passes,
        "dribbles_p90": drib_suc,
        "tackles_p90": tackles,
        "interceptions_p90": interceptions,
        "blocks_p90": blocks,
        "duels_won_p90": duels_won,
        "fouls_p90": fouls_comm,
    }
    ordered = {c: features[c] for c in INPUT_COLS_41}
    assert len(ordered) == 41 and len(BASE_STAT_COLS_40) == 40
    return ordered, usage, prov, raw_display


def _finalize_grounded_report(
    parsed: GroundedPlayerStats,
    citations: list[SourceCitation],
    source_label: str,
    req: GeminiLookupRequest,
    ml_service: MLScoutingService,
    photo_url: Optional[str] = None,
    market_value_eur: Optional[float] = None,
    foot: Optional[str] = None,
) -> GeminiLookupResponse:
    """Validate GroundedPlayerStats strictly and convert into a FullPlayerReport without hallucination."""
    if not parsed.data_found or parsed.minutes is None or parsed.minutes <= 0:
        return GeminiLookupResponse(
            status="data_not_available",
            query=req.player_name,
            message=parsed.unavailable_reason
            or "Data Not Available: Retrieved online snippets lacked verified current-season minutes and match stats. Upload a match video for CV scouting.",
            sources=citations,
        )

    populated_stats = sum(
        v is not None
        for v in (
            parsed.goals_total,
            parsed.assists_total,
            parsed.shots_total,
            parsed.passes_total,
            parsed.key_passes_total,
            parsed.tackles_total,
            parsed.dribbles_success_total,
            parsed.duels_won_total,
        )
    )
    if populated_stats < 2:
        return GeminiLookupResponse(
            status="data_not_available",
            query=req.player_name,
            message="Data Not Available: Found player biography online but insufficient verified match statistics (<2 performance metrics) to run ML scouting safely.",
            sources=citations,
        )

    ml_row_41, usage, prov, raw_display = _grounded_to_ml_vector(parsed, position_override=req.position_hint)
    pos_ml = str(ml_row_41["position_group"])
    age_val = float(parsed.age or 23)
    league_power = _infer_league_power(parsed.league, parsed.country_code)

    models_out = ml_service.predict_all(
        ml_row_41,
        player_name=parsed.canonical_name or req.player_name,
        age=age_val,
        league_power_rating=league_power,
        usage_cols=usage,
        sample_minutes=float(parsed.minutes),
        is_video_sample=False,
        exclude_catalog_name=parsed.canonical_name or req.player_name,
    )

    csv_pos_rev = {"DEF": "DF", "MID": "MF", "FWD": "FW"}.get(pos_ml, "MF")
    summary = PlayerSummary(
        player_id=-int(uuid.uuid4().int % 1_000_000_000),
        name=parsed.canonical_name or req.player_name,
        age=parsed.age,
        team=parsed.team or "Unknown Club",
        league=f"{parsed.league or 'Online Source'}" + (f" ({parsed.country_code})" if parsed.country_code else ""),
        country=parsed.country_code,
        league_power_rating=league_power,
        position=parsed.position or pos_ml,
        position_group=csv_pos_rev,
        ml_position_group=pos_ml,  # type: ignore[arg-type]
        ml_supported=True,
        photo_url=photo_url,
        height_cm=parsed.height_cm,
        foot=foot,
        market_value_eur=market_value_eur,
        minutes=int(round(parsed.minutes)),
        appearances=parsed.appearances,
        rating=parsed.rating,
        goals_p90=raw_display.get("goals_p90"),
        assists_p90=raw_display.get("assists_p90"),
        shots_p90=raw_display.get("shots_p90"),
        passes_p90=raw_display.get("passes_p90"),
        chances_created_p90=raw_display.get("chances_created_p90"),
        tackles_p90=raw_display.get("tackles_p90"),
    )

    report = FullPlayerReport(
        report_id=f"rep_web_{uuid.uuid4().hex[:10]}",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        data_source="gemini_web_lookup",
        source_label=source_label,
        source_citations=citations,
        player=summary,
        ml_supported=True,
        current_season_stats=raw_display,
        ml_feature_vector_41=ml_row_41,
        feature_provenance=prov,
        models=models_out,
        limitations=[
            "Statistics retrieved live via grounded web sources; figures depend on source coverage and reporting season.",
            "Unreported sub-metrics remain null (`unavailable_imputed`) and are handled via trained PositionGroupImputer.",
        ],
    )

    return GeminiLookupResponse(
        status="found",
        query=req.player_name,
        message=f"Retrieved verified online statistics for {summary.name} across {len(citations)} grounded source(s).",
        sources=citations,
        report=report,
    )


def _merge_verified_tool_fields(parsed: GroundedPlayerStats, bundle: Any) -> GroundedPlayerStats:
    """Safely fill ONLY missing (None) fields from verified ESPN / Local DB tool outputs (zero fabrication)."""
    data = parsed.model_dump()
    espn = getattr(bundle, "espn_structured", None) or {}
    loc = getattr(bundle, "local_data", None) or {}
    ng = loc.get("nextgen_match") if isinstance(loc, dict) else None
    af = loc.get("api_football_match") if isinstance(loc, dict) else None

    # 1. Fill any missing ESPN verified fields (totals)
    if espn and not data.get("is_per90_already"):
        for k, v in espn.items():
            if k in data and data[k] is None and v is not None:
                data[k] = v

    # 2. Fill missing rating / height / dribbles / duels from verified local match (NextGen or API FB)
    mins = float(data.get("minutes") or 0.0)
    for src in (ng, af):
        if not isinstance(src, dict):
            continue
        if data.get("rating") is None and src.get("rating") is not None:
            data["rating"] = src["rating"]
        if data.get("height_cm") is None and src.get("height_cm") is not None:
            data["height_cm"] = src["height_cm"]
        if data.get("age") is None and src.get("age") is not None:
            data["age"] = src["age"]
        if data.get("position_group") is None and src.get("position_group") is not None:
            data["position_group"] = src["position_group"]
        p90 = src.get("per90_stats") or {}
        if mins > 0 and not data.get("is_per90_already"):
            mult = mins / 90.0
            bridge_map = {
                "dribbles_success_total": ("dribbles_success_per90", "dribbles_p90"),
                "dribbles_attempts_total": ("dribbles_attempts_per90",),
                "duels_won_total": ("duels_won_per90",),
                "duels_total": ("duels_total_per90",),
                "interceptions_total": ("tackles_interceptions_per90", "interceptions_p90"),
                "blocks_total": ("tackles_blocks_per90", "blocks_p90"),
                "tackles_total": ("tackles_total_per90", "tackles_p90"),
                "key_passes_total": ("passes_key_per90", "chances_created_p90"),
                "passes_total": ("passes_total_per90", "passes_p90"),
                "shots_on_target_total": ("shots_on_per90", "shots_on_target_p90"),
                "shots_total": ("shots_total_per90", "shots_p90"),
                "goals_total": ("non_penalty_goals_per90", "goals_p90"),
                "assists_total": ("goals_assists_per90", "assists_p90"),
                "fouls_drawn_total": ("fouls_drawn_per90",),
                "fouls_committed_total": ("fouls_committed_per90", "fouls_p90"),
            }
            for target_k, src_keys in bridge_map.items():
                if data.get(target_k) is None:
                    for sk in src_keys:
                        val = p90.get(sk)
                        if val is not None:
                            data[target_k] = round(float(val) * mult, 3)
                            break

    return GroundedPlayerStats.model_validate(data)
