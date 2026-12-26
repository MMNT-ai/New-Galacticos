"""Deterministic cohort analytics for New Galácticos: radar, medians, strengths/weaknesses, value model, risks & Budget XI."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..schemas.api import (
    AllModelsReport,
    BudgetXIResponse,
    BudgetXISlot,
    DevelopmentMoveOut,
    MarketValueModelOut,
    MedianRowItem,
    MetricStrengthItem,
    PlayerSummary,
    RadarAxisItem,
    RiskFlagItem,
    ScoutingExtras,
)
from .csv_repository import PlayerCSVRepository
from .photo_index import PhotoIndex


STAT_LABELS: list[tuple[str, str]] = [
    ("rating", "Rating"),
    ("goals_p90", "Goals / 90"),
    ("assists_p90", "Assists / 90"),
    ("xg_p90", "xG / 90"),
    ("xa_p90", "xA / 90"),
    ("shots_p90", "Shots / 90"),
    ("chances_created_p90", "Chances / 90"),
    ("passes_p90", "Passes / 90"),
    ("dribbles_p90", "Dribbles / 90"),
    ("tackles_p90", "Tackles / 90"),
    ("interceptions_p90", "Interceptions / 90"),
    ("duels_won_p90", "Duels Won / 90"),
]


def _f(v: Any, digits: int = 2) -> Optional[float]:
    if v is None:
        return None
    try:
        x = float(v)
        if not math.isfinite(x):
            return None
        return round(x, digits)
    except (TypeError, ValueError):
        return None


def derive_style_phrases(pcts: dict[str, Optional[float]], pos_group: str) -> list[str]:
    phrases: list[str] = []
    checks = [
        ("goals_p90", 75, "clinical finishing output"),
        ("xg_p90", 75, "high-danger box movement"),
        ("chances_created_p90", 75, "progressive chance creator"),
        ("passes_p90", 75, "high-tempo ball circulator"),
        ("dribbles_p90", 75, "direct 1v1 ball carrier"),
        ("tackles_p90", 75, "proactive ball winner"),
        ("interceptions_p90", 75, "sharp lane interceptor"),
        ("duels_won_p90", 75, "dominant duel competitor"),
    ]
    for k, thresh, phrase in checks:
        p = pcts.get(k)
        if p is not None and p >= thresh:
            phrases.append(phrase)
        if len(phrases) >= 3:
            break
    if not phrases:
        defaults = {
            "FW": ["balanced forward link-up", "steady positional discipline", "controlled final-third involvement"],
            "MF": ["structured midfield balance", "steady possession tempo", "two-way positional coverage"],
            "DEF": ["disciplined defensive shape", "controlled back-line distribution", "consistent recovery coverage"],
            "GK": ["composed shot-stopping profile", "reliable box command", "measured distribution base"],
        }
        phrases = defaults.get(pos_group, defaults["MF"])
    return phrases[:3]


def enrich_twins(
    models: AllModelsReport,
    repo: PlayerCSVRepository,
    photos: PhotoIndex,
    *,
    prefer_catalog: bool = False,
) -> tuple[dict[str, Any], dict[str, Optional[float]]]:
    """Resolve clickable IDs (API Football catalog OR nextgen CSV), photos, values & stats onto Model 2 twins."""
    top_twin_stats: dict[str, Any] = {}
    top_twin_pcts: dict[str, Optional[float]] = {}
    all_twins = list(models.style_matching.tactical_twins) + list(models.style_matching.cross_position_twins)
    for idx, twin in enumerate(all_twins):
        orig_cat_id = int(twin.player_id)
        if not twin.photo_url:
            twin.photo_url = photos.lookup(twin.player_name)

        matched = None if prefer_catalog else repo.find_best_by_name(twin.player_name, team_hint=twin.teams_played)
        if matched is not None:
            twin.player_id = int(matched["player_id"])
            mv = _f(matched.get("market_value_eur"), 0)
            if mv is not None:
                twin.market_value_eur = mv
            if twin.games_rating is None:
                twin.games_rating = _f(matched.get("rating"), 2)
            if not twin.photo_url:
                twin.photo_url = photos.lookup(str(matched.get("name", "")))
            twin_pcts = repo.cohort_percentiles(matched)
            twin.style_phrases = derive_style_phrases(twin_pcts, str(matched.get("position_group", "MF")))
            if idx == 0:
                top_twin_stats = {k: _f(matched.get(k), 2) for k, _ in STAT_LABELS}
                top_twin_pcts = dict(twin_pcts)
                # Backfill any sparse NextGen N/A stats from API-Football master catalog row
                if orig_cat_id > 0 and any(v is None for v in top_twin_stats.values()):
                    cat_row_fb = repo.get_catalog_row(orig_cat_id)
                    if cat_row_fb is not None:
                        cat_sum_fb, cat_stats_fb, cat_pcts_fb, *_ = repo.catalog_row_to_report_data(cat_row_fb)
                        if twin.games_rating is None and cat_sum_fb.rating is not None:
                            twin.games_rating = cat_sum_fb.rating
                        for k_s, _ in STAT_LABELS:
                            if top_twin_stats.get(k_s) is None and cat_stats_fb.get(k_s) is not None:
                                top_twin_stats[k_s] = _f(cat_stats_fb.get(k_s), 2)
                            if top_twin_pcts.get(k_s) is None and cat_pcts_fb.get(k_s) is not None:
                                top_twin_pcts[k_s] = cat_pcts_fb.get(k_s)
            continue

        cat_row = repo.get_catalog_row(orig_cat_id) if orig_cat_id > 0 else None
        if cat_row is not None:
            cat_sum, cat_stats, cat_pcts, *_ = repo.catalog_row_to_report_data(cat_row)
            twin.player_id = cat_sum.player_id
            twin.player_name = cat_sum.name
            if cat_sum.photo_url:
                twin.photo_url = cat_sum.photo_url
            if cat_sum.market_value_eur is not None:
                twin.market_value_eur = cat_sum.market_value_eur
            if twin.games_rating is None and cat_sum.rating is not None:
                twin.games_rating = cat_sum.rating
            twin.style_phrases = derive_style_phrases(cat_pcts, cat_sum.position_group)
            if idx == 0:
                top_twin_stats = cat_stats
                top_twin_pcts = cat_pcts
        else:
            twin.style_phrases = [twin.primary_tactical_role.replace("_", " ").lower()]

    return top_twin_stats, top_twin_pcts


def build_scouting_extras(
    *,
    summary: PlayerSummary,
    row: Optional[pd.Series],
    current_stats: dict[str, Any],
    pcts: dict[str, Optional[float]],
    models: Optional[AllModelsReport],
    repo: PlayerCSVRepository,
    photos: PhotoIndex,
) -> ScoutingExtras:
    """Compute radar, head-to-head medians, strengths/weaknesses, bargain model, development move & risks."""
    is_api_pool = summary.player_id <= -10_000_000
    twin_stats: dict[str, Any] = {}
    twin_pcts: dict[str, Optional[float]] = {}
    if models is not None:
        twin_stats, twin_pcts = enrich_twins(models, repo, photos, prefer_catalog=is_api_pool)

    pg = summary.position_group or "MF"
    if is_api_pool and not repo.api_df.empty:
        cohort_ref = repo._api_cohort_refs.get(pg, repo.api_df)
    else:
        cohort_ref = repo._cohort_refs.get(pg, repo.df)

    # For CV video / Open Tracking / Custom reports where cohort_percentiles wasn't pre-populated,
    # derive live percentiles from current_stats / summary against the positional cohort reference!
    eff_pcts: dict[str, Optional[float]] = dict(pcts)
    if not eff_pcts and not cohort_ref.empty:
        for k, _ in STAT_LABELS:
            v_him = summary.rating if k == "rating" else _f(current_stats.get(k), 4)
            if v_him is None:
                v_him = _f(getattr(summary, k, None), 4)
            if v_him is not None and k in cohort_ref.columns:
                col_s = cohort_ref[k].dropna()
                if len(col_s) >= 20:
                    eff_pcts[k] = round(float((col_s <= float(v_him)).mean() * 100.0), 1)
    pcts = eff_pcts

    # 1. Six-Axis Radar (Target Lime vs #1 Twin Violet)
    def _avg_pct(keys: list[str], src: dict[str, Optional[float]]) -> Optional[float]:
        vals = [src[k] for k in keys if src.get(k) is not None]
        return round(float(sum(vals) / len(vals)), 1) if vals else None

    axis_defs = [
        ("goal_threat", "Goal Threat", ["goals_p90", "xg_p90", "shots_p90"]),
        ("creation", "Creation", ["chances_created_p90", "assists_p90", "xa_p90"]),
        ("progression", "Progression", ["passes_p90"]),
        ("dribbling", "Dribbling", ["dribbles_p90"]),
        ("defending", "Defending", ["tackles_p90", "interceptions_p90"]),
        ("duels", "Duels / Physical", ["duels_won_p90", "physical_score"]),
    ]
    radar_axes: list[RadarAxisItem] = []
    for k, label, cols in axis_defs:
        him_v = _avg_pct(cols, pcts)
        if him_v is None:
            him_v = round(float(pcts.get("rating") or 50.0), 1)
        tw_v = _avg_pct(cols, twin_pcts) if twin_pcts else None
        radar_axes.append(RadarAxisItem(key=k, label=label, him=him_v, twin=tw_v))

    # 2. Strengths & Weaknesses (ranked by cohort percentiles)
    ranked_metrics: list[MetricStrengthItem] = []
    for k, label in STAT_LABELS:
        if k == "rating":
            val = summary.rating
        else:
            val = _f(current_stats.get(k), 2)
        p = pcts.get(k)
        if p is not None and val is not None:
            ranked_metrics.append(MetricStrengthItem(key=k, label=label, value=val, percentile=round(float(p), 1)))

    strengths = [m for m in sorted(ranked_metrics, key=lambda x: -(x.percentile or 0)) if (m.percentile or 0) >= 60.0 and (m.value or 0) > 0][:4]
    if not strengths:
        strengths = [m for m in sorted(ranked_metrics, key=lambda x: -(x.percentile or 0)) if (m.percentile or 0) >= 50.0 and (m.value or 0) > 0][:3]
    strength_keys = {m.key for m in strengths}

    weaknesses = [
        m for m in sorted(ranked_metrics, key=lambda x: (x.percentile or 100))
        if m.key not in strength_keys and (m.percentile or 100) <= 45.0
    ][:4]
    if not weaknesses and len(ranked_metrics) >= 4:
        weaknesses = [m for m in sorted(ranked_metrics, key=lambda x: (x.percentile or 100)) if m.key not in strength_keys][:2]

    # 3. Median Comparison Table ("Him · Twin · Position Median")
    median_rows: list[MedianRowItem] = []
    for k, label in STAT_LABELS[:9]:
        him_v = _f(summary.rating if k == "rating" else current_stats.get(k), 2)
        tw_v = _f(twin_stats.get(k), 2) if twin_stats else None
        med_series = cohort_ref[k].dropna() if k in cohort_ref.columns else pd.Series(dtype=float)
        med_v = round(float(med_series.median()), 2) if not med_series.empty else None
        if him_v is None and tw_v is None:
            continue
        median_rows.append(
            MedianRowItem(
                key=k,
                label=label,
                him=him_v,
                twin=tw_v,
                median=med_v,
                him_pct=pcts.get(k),
                twin_pct=twin_pcts.get(k),
            )
        )

    # 4. Market Value / Bargain Model
    output_pct: Optional[float] = None
    valid_p = [m.percentile for m in ranked_metrics if m.percentile is not None]
    if valid_p:
        output_pct = round(float(np.mean(valid_p)), 1)
    mv_eur = summary.market_value_eur
    val_pct: Optional[float] = None
    out_per_m: Optional[float] = None
    cheap_rank: Optional[int] = None
    peers_count = 0
    verdict = "Unavailable"

    if mv_eur is not None and mv_eur > 0 and output_pct is not None:
        mv_ref = cohort_ref
        if mv_ref.empty or int((mv_ref["market_value_eur"].notna() & (mv_ref["market_value_eur"] > 0)).sum()) < 25:
            mv_ref = repo._cohort_refs.get(pg, repo.df)
        age = summary.age or 24
        peers = mv_ref[
            (mv_ref["market_value_eur"].notna())
            & (mv_ref["market_value_eur"] > 0)
            & (mv_ref["age"].between(age - 2, age + 2))
        ]
        if len(peers) < 25:
            peers = mv_ref[mv_ref["market_value_eur"].notna() & (mv_ref["market_value_eur"] > 0)]
        peers_count = int(len(peers))
        if peers_count > 0:
            val_pct = round(float((peers["market_value_eur"] <= mv_eur).mean() * 100.0), 1)
            mv_m = max(mv_eur / 1_000_000.0, 0.25)
            out_per_m = round(float(output_pct / mv_m), 1)
            diff = output_pct - val_pct
            cheap_rank = int(round(min(99.0, max(1.0, 50.0 + diff * 0.85))))
            verdict = "Bargain" if cheap_rank >= 62 else ("Fair Value" if cheap_rank >= 38 else "Premium")

    value_model = MarketValueModelOut(
        output_pct=output_pct,
        value_pct=val_pct,
        output_per_million=out_per_m,
        cheap_rank=cheap_rank,
        verdict=verdict,  # type: ignore[arg-type]
        peers_count=peers_count,
    )

    # 5. Risk Flags
    risk_flags: list[RiskFlagItem] = []
    mins = float(summary.minutes or 0)
    if mins > 0 and mins < 450:
        risk_flags.append(RiskFlagItem(flag="Small minute sample", severity="high", value=f"{int(mins)} min"))
    elif mins > 0 and mins < 900:
        risk_flags.append(RiskFlagItem(flag="Moderate minute sample", severity="medium", value=f"{int(mins)} min"))

    if summary.league_power_rating < 74.0:
        risk_flags.append(
            RiskFlagItem(
                flag="Lower league strength factor",
                severity="medium",
                value=f"Power {summary.league_power_rating:.1f}/100",
            )
        )
    if verdict == "Premium" and cheap_rank is not None:
        risk_flags.append(RiskFlagItem(flag="Valuation above output peer median", severity="low", value=f"Cheap rank {cheap_rank}/100"))
    if models is not None and models.decision.sample_confidence_pct < 55.0:
        risk_flags.append(
            RiskFlagItem(
                flag="Limited statistical certainty",
                severity="medium",
                value=f"{models.decision.sample_confidence_pct:.0f}% confidence",
            )
        )

    # 6. "The Move to Try" Development Role
    dev_move: Optional[DevelopmentMoveOut] = None
    if models is not None:
        top_st = [f"{s.label} P{int(round(s.percentile or 50))}" for s in strengths[:2]]
        low_wk = [f"{w.label} P{int(round(w.percentile or 30))}" for w in weaknesses[:2]]
        drag = weaknesses[0] if weaknesses else None
        work_line = (
            f"Raising {drag.label} (currently P{int(round(drag.percentile or 0))}) would directly boost suitability for {models.tactical_role.secondary_role.replace('_', ' ')}."
            if drag
            else f"Maintain current all-around consistency across {models.tactical_role.secondary_role.replace('_', ' ')} tasks."
        )
        dev_move = DevelopmentMoveOut(
            target_role=models.tactical_role.secondary_role,
            fit_pct=models.tactical_role.secondary_prob_pct,
            lacks=low_wk or ["No major positional deficits observed"],
            already_has=top_st or ["Balanced baseline profile"],
            work_on_line=work_line,
        )

    return ScoutingExtras(
        style_phrases=derive_style_phrases(pcts, pg),
        radar_axes=radar_axes,
        strengths=strengths,
        weaknesses=weaknesses,
        median_cohort_label=f"median of {len(cohort_ref):,} active {pg} players",
        median_rows=median_rows,
        value_model=value_model,
        risk_flags=risk_flags,
        development_move=dev_move,
    )


FORMATIONS: dict[str, list[tuple[str, str]]] = {
    "4-3-3": [
        ("GK", "GK"), ("LB", "DF"), ("LCB", "DF"), ("RCB", "DF"), ("RB", "DF"),
        ("LCM", "MF"), ("CDM", "MF"), ("RCM", "MF"),
        ("LW", "FW"), ("ST", "FW"), ("RW", "FW"),
    ],
    "4-2-3-1": [
        ("GK", "GK"), ("LB", "DF"), ("LCB", "DF"), ("RCB", "DF"), ("RB", "DF"),
        ("LDM", "MF"), ("RDM", "MF"),
        ("LAM", "MF"), ("CAM", "MF"), ("RAM", "FW"), ("ST", "FW"),
    ],
    "3-4-3": [
        ("GK", "GK"), ("LCB", "DF"), ("CB", "DF"), ("RCB", "DF"),
        ("LM", "MF"), ("LCM", "MF"), ("RCM", "MF"), ("RM", "MF"),
        ("LW", "FW"), ("ST", "FW"), ("RW", "FW"),
    ],
}


def build_budget_xi(
    repo: PlayerCSVRepository,
    *,
    formation: str = "4-3-3",
    budget_eur: float = 50_000_000.0,
    max_age: int = 25,
    league: Optional[str] = None,
    country: Optional[str] = None,
) -> BudgetXIResponse:
    slots_spec = FORMATIONS.get(formation, FORMATIONS["4-3-3"])
    df = repo.df
    if league:
        lg_terms = repo.expand_geo_aliases(league)
        lg_norm = df["league_norm"].fillna("").astype(str)
        mask = (df["league_display"] == league.strip()) | (df["league"] == league.strip())
        for t in lg_terms:
            if len(t) >= 3:
                mask = mask | lg_norm.str.contains(t, regex=False)
        filtered = df[mask]
        if len(filtered) >= 15:
            df = filtered
    if country:
        ct_terms = repo.expand_geo_aliases(country)
        ct_norm = df["country"].fillna("").astype(str).map(lambda x: x.lower())
        lg_norm = df["league_norm"].fillna("").astype(str)
        mask = pd.Series(False, index=df.index)
        for t in ct_terms:
            if len(t) >= 3:
                mask = mask | ct_norm.str.contains(t, regex=False) | lg_norm.str.contains(t, regex=False)
        filtered = df[mask]
        if len(filtered) >= 15:
            df = filtered
    pool = df[
        (df["minutes"].fillna(0) >= 450)
        & (df["age"].fillna(99) <= max_age)
        & (df["market_value_eur"].notna())
        & (df["market_value_eur"] > 0)
        & (df["rating"].notna())
    ].copy()
    if len(pool) < 11:
        pool = df[
            (df["minutes"].fillna(0) >= 120)
            & (df["age"].fillna(99) <= max_age)
            & (df["market_value_eur"].notna())
            & (df["market_value_eur"] > 0)
        ].copy()
    if len(pool) < 11:
        pool = df[df["minutes"].fillna(0) >= 200].copy()

    # Efficiency per cost score favoring quality + youth + budget feasibility
    pool["_eff"] = pool["rating"].fillna(6.3) * np.log1p(pool["minutes"].fillna(450)) / np.sqrt(np.maximum(pool["market_value_eur"].fillna(1e6) / 1e6, 0.4))
    used_ids: set[int] = set()
    chosen_slots: list[BudgetXISlot] = []
    remaining = float(budget_eur)

    # First reserve average minimum per remaining slot, greedily allocate strongest affordable picks
    for idx, (slot_lbl, pg) in enumerate(slots_spec):
        slots_left = len(slots_spec) - idx
        max_slot_spend = max(500_000.0, remaining * (0.42 if slots_left > 2 else 0.75))
        cand = pool[(pool["position_group"] == pg) & (~pool["player_id"].isin(used_ids))]
        affordable = cand[cand["market_value_eur"] <= max_slot_spend]
        pick_df = affordable.sort_values(["_eff", "rating"], ascending=False) if not affordable.empty else cand.sort_values("market_value_eur", ascending=True)
        if pick_df.empty:
            pick_df = pool[~pool["player_id"].isin(used_ids)].sort_values("market_value_eur", ascending=True)
        row = pick_df.iloc[0]
        summary = repo._row_to_summary(row)
        used_ids.add(summary.player_id)
        remaining = max(0.0, remaining - float(summary.market_value_eur or 0.0))
        chosen_slots.append(BudgetXISlot(slot=slot_lbl, line_role=pg, player=summary))

    spent = sum(float(s.player.market_value_eur or 0.0) for s in chosen_slots)
    ratings = [float(s.player.rating) for s in chosen_slots if s.player.rating is not None]
    avg_rt = round(float(sum(ratings) / len(ratings)), 2) if ratings else 0.0
    return BudgetXIResponse(
        formation=formation if formation in FORMATIONS else "4-3-3",
        max_age=max_age,
        budget_eur=float(budget_eur),
        total_spent_eur=round(spent, 0),
        remaining_eur=round(max(0.0, budget_eur - spent), 0),
        avg_rating=avg_rt,
        slots=chosen_slots,
    )
