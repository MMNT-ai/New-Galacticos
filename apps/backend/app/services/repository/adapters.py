"""Schema adapters converting API Football & NextGen rows into the 41-feature ML contract."""

from __future__ import annotations

import sys
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.config import settings
from ...schemas.api import FeatureFieldProvenance, PlayerSummary
from .constants import CSV_TO_ML_POSITION, _clean_float, _clean_int, _safe_pct, normalize_text

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import BASE_STAT_COLS_40, INPUT_COLS_41  # noqa: E402


class AdaptersMixin:
    def catalog_row_to_report_data(
        self, cat_row: pd.Series
    ) -> tuple[PlayerSummary, dict[str, Any], dict[str, Optional[float]], dict[str, Optional[float | str]], dict[str, Optional[float]], list[FeatureFieldProvenance]]:
        """Convert a row from `master_players_outfield_clean.csv` into PlayerSummary, stats, percentiles & 41 features."""
        cat_id = int(cat_row["player_id"])
        synthetic_pid = -(10_000_000 + cat_id)
        ml_pg = str(cat_row.get("position_group", "MID"))
        ml_to_csv = {"DEF": "DF", "MID": "MF", "FWD": "FW"}
        csv_pg = ml_to_csv.get(ml_pg, "MF")
        p_name = str(cat_row.get("player_name", "Unknown"))
        np_goals = _clean_float(cat_row.get("non_penalty_goals_per90"), 3)
        # In API-Football training schema, `goals_assists_per90` is pure assists per 90.
        assists_est = _clean_float(cat_row.get("goals_assists_per90"), 3)
        shots_p90 = _clean_float(cat_row.get("shots_total_per90"), 3)
        shots_on_p90 = _clean_float(cat_row.get("shots_on_per90"), 3)
        chances_p90 = _clean_float(cat_row.get("passes_key_per90"), 3)
        passes_p90 = _clean_float(cat_row.get("passes_total_per90"), 2)
        dribbles_p90 = _clean_float(cat_row.get("dribbles_success_per90"), 3)
        tackles_p90 = _clean_float(cat_row.get("tackles_total_per90"), 3)
        interceptions_p90 = _clean_float(cat_row.get("tackles_interceptions_per90"), 3)
        blocks_p90 = _clean_float(cat_row.get("tackles_blocks_per90"), 3)
        duels_won_p90 = _clean_float(cat_row.get("duels_won_per90"), 3)
        fouls_p90 = _clean_float(cat_row.get("fouls_committed_per90"), 3)
        rating = _clean_float(cat_row.get("games_rating"), 2)
        mins = _clean_int(cat_row.get("games_minutes"))
        apps = _clean_int(cat_row.get("games_appearences"))
        age_v = _clean_int(cat_row.get("age_exact") if pd.notna(cat_row.get("age_exact")) else cat_row.get("player_age"))

        api_row = self._api_by_id.get(synthetic_pid)
        if api_row is not None:
            summary = self._row_to_summary(api_row)
        else:
            nextgen_match = self.find_best_by_name(p_name, team_hint=str(cat_row.get("teams_played", "")))
            photo = None
            if self.photo_index is not None:
                photo = self.photo_index.lookup(str(nextgen_match["name"])) if nextgen_match is not None else self.photo_index.lookup(p_name)
            mv_eur = _clean_float(nextgen_match.get("market_value_eur"), 0) if nextgen_match is not None else None
            role_lbl = str(cat_row.get("primary_tactical_role") or ml_pg).replace("_", " ")
            summary = PlayerSummary(
                player_id=synthetic_pid,
                name=p_name,
                age=age_v,
                team=str(cat_row.get("primary_team_name") or cat_row.get("teams_played") or "Unknown"),
                league=str(cat_row.get("league_name_clean") or "API Football"),
                country=None,
                league_power_rating=float(_clean_float(cat_row.get("league_power_rating"), 1) or 75.0),
                position=role_lbl,
                position_group=csv_pg,
                ml_position_group=ml_pg,  # type: ignore[arg-type]
                ml_supported=True,
                photo_url=photo,
                height_cm=_clean_float(cat_row.get("height_cm"), 1),
                foot=None,
                market_value_eur=mv_eur,
                minutes=mins,
                appearances=apps,
                rating=rating,
                physical_score=None,
                goals_p90=np_goals,
                assists_p90=assists_est,
                xg_p90=None,
                shots_p90=shots_p90,
                passes_p90=passes_p90,
                chances_created_p90=chances_p90,
                tackles_p90=tackles_p90,
                multi_club_entries=1,
            )

        current_stats: dict[str, Any] = {
            k: v
            for k, v in {
                "minutes": mins,
                "appearances": apps,
                "rating": rating,
                "goals_p90": np_goals,
                "assists_p90": assists_est,
                "shots_p90": shots_p90,
                "shots_on_target_p90": shots_on_p90,
                "chances_created_p90": chances_p90,
                "passes_p90": passes_p90,
                "dribbles_p90": dribbles_p90,
                "tackles_p90": tackles_p90,
                "interceptions_p90": interceptions_p90,
                "blocks_p90": blocks_p90,
                "duels_won_p90": duels_won_p90,
                "fouls_p90": fouls_p90,
            }.items()
            if v is not None
        }

        ref = self._api_cohort_refs.get(csv_pg, self._cohort_refs.get(csv_pg, self.df))
        pcts: dict[str, Optional[float]] = {}
        for col in [
            "rating", "goals_p90", "assists_p90", "shots_p90", "chances_created_p90",
            "passes_p90", "dribbles_p90", "tackles_p90", "interceptions_p90", "duels_won_p90",
        ]:
            v = _clean_float(current_stats.get(col))
            series = ref[col].dropna() if col in ref.columns else pd.Series(dtype=float)
            pcts[col] = round(float((series <= v).mean() * 100.0), 1) if (v is not None and not series.empty) else None

        ml_row_41: dict[str, Optional[float | str]] = {}
        prov: list[FeatureFieldProvenance] = []
        for col in INPUT_COLS_41:
            if col == "position_group":
                ml_row_41[col] = ml_pg
                prov.append(FeatureFieldProvenance(name=col, value=ml_pg, provenance="observed", note="Reference catalog position_group"))
            else:
                val = _clean_float(cat_row.get(col), 4)
                ml_row_41[col] = val
                prov.append(
                    FeatureFieldProvenance(
                        name=col,
                        value=val,
                        provenance=("observed" if val is not None else "unavailable_imputed"),
                        note=("Model 2 reference gallery statistic" if val is not None else "Imputed via training pipeline"),
                    )
                )

        usage = {
            "start_rate_pct": _clean_float(cat_row.get("start_rate_pct"), 2),
            "minutes_per_appearance": _clean_float(cat_row.get("minutes_per_appearance"), 2),
        }
        return summary, current_stats, pcts, ml_row_41, usage, prov

    def cohort_percentiles(self, row: pd.Series) -> dict[str, Optional[float]]:
        pg = str(row.get("position_group", "MF"))
        ref = self._cohort_refs.get(pg, self.df)
        cols = [
            "rating", "goals_p90", "assists_p90", "xg_p90", "xa_p90",
            "shots_p90", "chances_created_p90", "passes_p90", "dribbles_p90",
            "tackles_p90", "interceptions_p90", "duels_won_p90", "physical_score",
        ]
        out: dict[str, Optional[float]] = {}
        for col in cols:
            val = _clean_float(row.get(col))
            series = ref[col].dropna() if col in ref.columns else pd.Series(dtype=float)
            if val is None or series.empty:
                out[col] = None
            else:
                out[col] = round(float((series <= val).mean() * 100.0), 1)
        return out

    def row_to_ml_inputs(self, row: pd.Series) -> tuple[dict[str, Optional[float | str]], dict[str, Optional[float]], list[FeatureFieldProvenance]]:
        """Map a `nextgen-players-all-4830cb4d.csv` row onto the exact 41 ML features + usage cols + provenance."""
        ml_pos = CSV_TO_ML_POSITION.get(str(row.get("position_group", "")), "MID")
        height_cm = _clean_float(row.get("height_cm"), 1)
        if height_cm is None:
            hm = _clean_float(row.get("height_m"), 3)
            height_cm = round(hm * 100.0, 1) if hm is not None else None

        goals = _clean_float(row.get("goals_p90"))
        assists = _clean_float(row.get("assists_p90"))
        shots = _clean_float(row.get("shots_p90"))
        shots_on = _clean_float(row.get("shots_on_target_p90"))
        chances = _clean_float(row.get("chances_created_p90"))
        passes = _clean_float(row.get("passes_p90"))
        dribbles = _clean_float(row.get("dribbles_p90"))
        tackles = _clean_float(row.get("tackles_p90"))
        interceptions = _clean_float(row.get("interceptions_p90"))
        blocks = _clean_float(row.get("blocks_p90"))
        duels_won = _clean_float(row.get("duels_won_p90"))
        fouls_comm = _clean_float(row.get("fouls_p90"))

        # In the 41-column API-Football training schema, `goals_assists_per90` is pure assists per 90 (`goals.assists`).
        goals_assists = round(assists, 4) if assists is not None else None

        on_ball = None
        if any(v is not None for v in (passes, shots, dribbles)):
            on_ball = round((passes or 0.0) + (shots or 0.0) + (dribbles or 0.0), 4)

        def_sum = (tackles or 0.0) + (interceptions or 0.0) + (blocks or 0.0)
        def_intensity = None
        if any(v is not None for v in (tackles, interceptions, blocks, duels_won)):
            def_intensity = round(def_sum + (duels_won or 0.0), 4)

        total_actions = None
        if any(v is not None for v in (passes, shots, dribbles, tackles, interceptions, blocks)):
            tot = (passes or 0.0) + (shots or 0.0) + (dribbles or 0.0) + def_sum
            total_actions = tot if tot > 0.0 else None

        play_to_shot = None
        if chances is not None and shots is not None and (chances + shots) > 0:
            play_to_shot = round(chances / (shots + chances), 4)

        features: dict[str, Optional[float | str]] = {
            "position_group": ml_pos,
            "height_cm": height_cm,
            "weight_kg": None,
            "bmi_proxy": None,
            "shot_on_target_pct": _safe_pct(shots_on, shots),
            "non_penalty_conversion_pct": _safe_pct(goals, shots),
            "duel_win_pct": None,
            "dribble_success_pct": None,
            "passing_volume_share_pct": _safe_pct(passes, total_actions) if passes is not None else None,
            "shooting_volume_share_pct": _safe_pct(shots, total_actions) if shots is not None else None,
            "dribbling_volume_share_pct": _safe_pct(dribbles, total_actions) if dribbles is not None else None,
            "defensive_volume_share_pct": _safe_pct(def_sum, total_actions) if total_actions is not None else None,
            "playmaking_to_shooting_ratio": play_to_shot,
            "key_pass_per_100_passes": _safe_pct(chances, passes),
            "ball_retention_under_pressure_proxy": None,
            "on_ball_involvement_per90": on_ball,
            "defensive_duel_intensity_per90": def_intensity,
            "discipline_cards_weighted_per90": None,
            "non_penalty_goals_per90": goals,
            "goals_assists_per90": goals_assists,
            "shots_total_per90": shots,
            "shots_on_per90": shots_on,
            "passes_total_per90": passes,
            "passes_key_per90": chances,
            "dribbles_attempts_per90": None,
            "dribbles_success_per90": dribbles,
            "tackles_total_per90": tackles,
            "tackles_interceptions_per90": interceptions,
            "tackles_blocks_per90": blocks,
            "duels_total_per90": None,
            "duels_won_per90": duels_won,
            "fouls_drawn_per90": None,
            "fouls_committed_per90": fouls_comm,
            "team_goals_share_pct": None,
            "team_assists_share_pct": None,
            "team_shots_share_pct": None,
            "team_key_passes_share_pct": None,
            "team_passes_share_pct": None,
            "penalty_scored_per90": None,
            "cards_yellow_per90": None,
            "team_goal_contributions_share_pct": None,
        }

        mins = _clean_float(row.get("minutes"))
        apps = _clean_float(row.get("appearances"))
        usage = {
            "start_rate_pct": None,
            "minutes_per_appearance": round(min(120.0, mins / apps), 2) if (mins and apps and apps > 0) else None,
        }

        provenance_notes: dict[str, tuple[str, str]] = {
            "position_group": ("derived", "Mapped DF/MF/FW -> DEF/MID/FWD"),
            "height_cm": ("observed" if height_cm is not None else "unavailable_imputed", "Converted from height_m * 100"),
            "weight_kg": ("unavailable_imputed", "Absent in current-season CSV; PositionGroupImputer applies positional median"),
            "bmi_proxy": ("unavailable_imputed", "Requires weight_kg; imputed by training positional median"),
            "shot_on_target_pct": ("derived" if features["shot_on_target_pct"] is not None else "unavailable_imputed", "shots_on_target_p90 / shots_p90 * 100"),
            "non_penalty_conversion_pct": ("derived" if features["non_penalty_conversion_pct"] is not None else "unavailable_imputed", "goals_p90 / shots_p90 * 100"),
            "passes_total_per90": ("observed" if passes is not None else "unavailable_imputed", "Mapped from passes_p90"),
            "passes_key_per90": ("observed" if chances is not None else "unavailable_imputed", "Mapped from chances_created_p90"),
            "shots_total_per90": ("observed" if shots is not None else "unavailable_imputed", "Mapped from shots_p90"),
            "shots_on_per90": ("observed" if shots_on is not None else "unavailable_imputed", "Mapped from shots_on_target_p90"),
            "non_penalty_goals_per90": ("observed" if goals is not None else "unavailable_imputed", "Mapped from goals_p90 (no separate penalty column in CSV)"),
            "goals_assists_per90": ("observed" if goals_assists is not None else "unavailable_imputed", "Mapped from assists_p90 (matches API-Football goals.assists schema)"),
            "dribbles_success_per90": ("observed" if dribbles is not None else "unavailable_imputed", "Mapped from dribbles_p90"),
            "tackles_total_per90": ("observed" if tackles is not None else "unavailable_imputed", "Mapped from tackles_p90"),
            "tackles_interceptions_per90": ("observed" if interceptions is not None else "unavailable_imputed", "Mapped from interceptions_p90"),
            "tackles_blocks_per90": ("observed" if blocks is not None else "unavailable_imputed", "Mapped from blocks_p90"),
            "duels_won_per90": ("observed" if duels_won is not None else "unavailable_imputed", "Mapped from duels_won_p90"),
            "fouls_committed_per90": ("observed" if fouls_comm is not None else "unavailable_imputed", "Mapped from fouls_p90"),
        }

        prov_list: list[FeatureFieldProvenance] = []
        for col in INPUT_COLS_41:
            val = features[col]
            if col in provenance_notes:
                status, note = provenance_notes[col]
            elif val is not None:
                status, note = ("derived", "Computed cleanly from available CSV metrics")
            else:
                status, note = ("unavailable_imputed", "Not recorded in nextgen CSV; handled via trained MNAR/median imputer")
            prov_list.append(FeatureFieldProvenance(name=col, value=val, provenance=status, note=note))  # type: ignore[arg-type]

        # Enforce exact 41-column contract ordering
        ordered = {c: features[c] for c in INPUT_COLS_41}
        assert len(ordered) == 41 and len(BASE_STAT_COLS_40) == 40
        return ordered, usage, prov_list
