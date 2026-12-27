"""Partnership Decision Engine mixin (Tactical Fit + Upside + Sample Confidence)."""

from __future__ import annotations

import math
import sys
from typing import Any, Optional

import numpy as np

from backend.app.core.config import settings
from backend.app.schemas.api import BreakoutOutput, DecisionOutput, TacticalRoleOutput

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import INPUT_COLS_41  # noqa: E402


class DecisionMixin:
    def _compute_decision(
        self,
        *,
        ml_row_41: dict[str, Optional[float | str]],
        role_out: TacticalRoleOutput,
        breakout_out: BreakoutOutput,
        age: float,
        league_power_rating: float,
        sample_minutes: Optional[float],
        is_video_sample: bool,
        calibrated_cv_telemetry: Optional[dict[str, float]],
        uncalibrated_video: bool,
    ) -> DecisionOutput:
        # 1. Tactical Fit (0-100): primary probability dominance + top1-top2 separation
        tactical_fit = min(100.0, max(20.0, role_out.primary_prob_pct * 0.85 + max(0.0, role_out.primary_prob_pct - role_out.secondary_prob_pct) * 0.25))

        # 2. Upside Score (0-100): blend of calibrated power-adjusted elite score and xRating vs Senior q80
        rating_delta = breakout_out.x_rating - breakout_out.senior_q80_cutoff
        rating_norm = min(100.0, max(0.0, 55.0 + rating_delta * 75.0))
        age_bonus = 6.0 if age <= 21.0 else (3.0 if age <= 23.0 else 0.0)
        upside = min(100.0, max(0.0, 0.55 * breakout_out.power_adjusted_score + 0.45 * rating_norm + age_bonus))

        # 3. Physical Telemetry Score (ONLY when pitch-calibrated CV metres exist)
        phys_score: Optional[float] = None
        if calibrated_cv_telemetry is not None:
            top_sp = float(calibrated_cv_telemetry.get("top_speed_kmh", 0.0))
            dist_p90 = float(calibrated_cv_telemetry.get("distance_per90_km", 0.0))
            sp_score = min(100.0, max(0.0, (top_sp / 32.0) * 100.0))
            dist_score = min(100.0, max(0.0, (dist_p90 / 11.5) * 100.0))
            phys_score = round(0.55 * dist_score + 0.45 * sp_score, 1)

        # 4. Sample Coverage Confidence (explicitly distinct from model probabilities)
        mins = float(sample_minutes or 0.0)
        if is_video_sample:
            # 8s clip (~0.13m) yields appropriately cautious low confidence; >= 15m climbs toward 60-75%
            sample_conf = min(85.0, max(12.0, 12.0 + 73.0 * (1.0 - math.exp(-mins / 12.0))))
        else:
            sample_conf = min(96.0, max(20.0, 22.0 + 74.0 * (1.0 - math.exp(-mins / 900.0))))

        if phys_score is not None:
            raw_decision = 0.35 * tactical_fit + 0.45 * upside + 0.20 * phys_score
        else:
            raw_decision = 0.40 * tactical_fit + 0.60 * upside

        # Mildly pull short samples toward 50 neutral baseline so 8s clips never look like 98/100 certainties
        conf_weight = 0.45 + 0.55 * (sample_conf / 100.0)
        decision_score = round(min(100.0, max(0.0, 50.0 + (raw_decision - 50.0) * conf_weight)), 1)

        if decision_score >= 68.0 and sample_conf >= 45.0:
            rec = "Strong Fit"
        elif decision_score >= 48.0:
            rec = "Monitor"
        else:
            rec = "Pass"

        strengths: list[str] = []
        concerns: list[str] = []

        strengths.append(
            f"Clear tactical identity: classified as {role_out.primary_role.replace('_', ' ')} ({role_out.primary_prob_pct:.1f}% model probability)."
        )
        # For very short video clips (<3 min), Empirical-Bayes shrinkage blends positional priors into rates;
        # avoid praising prior-shrunk counts as if they were directly observed in the clip.
        rates_are_shrunk = bool(is_video_sample and mins < 3.0)
        if (not rates_are_shrunk) and ml_row_41.get("passes_key_per90") is not None and float(ml_row_41["passes_key_per90"] or 0) >= 1.2:
            strengths.append(f"High chance-creation rate ({float(ml_row_41['passes_key_per90']):.2f} key passes / 90).")
        elif (not rates_are_shrunk) and ml_row_41.get("non_penalty_goals_per90") is not None and float(ml_row_41["non_penalty_goals_per90"] or 0) >= 0.35:
            strengths.append(f"Productive goal threat ({float(ml_row_41['non_penalty_goals_per90']):.2f} goals / 90).")
        elif phys_score is not None and calibrated_cv_telemetry is not None:
            strengths.append(
                f"Calibrated tracking telemetry recorded {calibrated_cv_telemetry['top_speed_kmh']:.1f} km/h peak speed over the observed clip."
            )
        else:
            strengths.append(f"Model estimates expected rating xRating = {breakout_out.x_rating:.2f} (Senior {role_out.position_group} q80 cutoff: {breakout_out.senior_q80_cutoff:.2f}).")

        if (not rates_are_shrunk) and ml_row_41.get("duels_won_per90") is not None and float(ml_row_41["duels_won_per90"] or 0) >= 4.0:
            strengths.append(f"Strong physical duel output ({float(ml_row_41['duels_won_per90']):.2f} duels won / 90).")
        elif breakout_out.usage_blind_prob_pct >= 35.0:
            strengths.append(f"Strong Usage-Blind per-90 efficiency signal ({breakout_out.usage_blind_prob_pct:.1f}%).")
        else:
            strengths.append(f"League strength calibration applied at {league_power_rating:.1f}/100 post-inference.")

        if sample_conf < 55.0:
            concerns.append(
                f"Small observed sample ({mins:.2f} min -> {sample_conf:.0f}% sample confidence); rates per-90 carry higher variance."
            )
        missing_count = sum(1 for k in INPUT_COLS_41 if ml_row_41.get(k) is None)
        if missing_count >= 12:
            concerns.append(
                f"{missing_count}/40 statistical inputs were unrecorded in this source and imputed via training medians/MNAR zero rules."
            )
        if uncalibrated_video:
            concerns.append("Video camera pitch calibration unavailable; physical distances/speeds in metres are omitted rather than estimated from pixels.")
        if len(concerns) < 2 and breakout_out.x_rating < breakout_out.senior_q80_cutoff:
            concerns.append(
                f"Estimated xRating ({breakout_out.x_rating:.2f}) trails the Senior {role_out.position_group} top-20% cutoff ({breakout_out.senior_q80_cutoff:.2f})."
            )
        if len(concerns) < 2:
            concerns.append(f"League difficulty weighting ({league_power_rating:.1f}/100) tempers raw statistical translation across competitions.")

        return DecisionOutput(
            decision_score=decision_score,
            recommendation=rec,  # type: ignore[arg-type]
            sample_confidence_pct=round(sample_conf, 1),
            tactical_fit_score=round(tactical_fit, 1),
            upside_score=round(upside, 1),
            physical_telemetry_score=phys_score,
            strengths=strengths[:3],
            concerns=concerns[:2],
            disclaimer="Decision support index combining tactical clarity, calibrated xRating/breakout score, and sample coverage. Not a guarantee of future transfer performance.",
        )
