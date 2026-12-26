"""Core PlayerCSVRepository loading API Football (41/41) and NextGen (17.7k) dual pools."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.config import settings
from ...schemas.api import DatasetPoolKind, DatasetStats, FilterOptions, PlayerSummary
from .adapters import AdaptersMixin
from .constants import (
    CSV_TO_ML_POSITION, LEAGUE_COUNTRY_POWER, _clean_float, _clean_int,
    _league_display, _league_power, _safe_pct, normalize_text,
)
from .search import SearchMixin

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import INPUT_COLS_41  # noqa: E402


class PlayerCSVRepository(AdaptersMixin, SearchMixin):
    """In-memory indexed reader & search engine over `nextgen-players-all-4830cb4d.csv`."""

    def __init__(self, csv_path: Path | None = None, photo_index: Any = None):
        self.csv_path = csv_path or settings.nextgen_csv
        self.photo_index = photo_index
        self.loaded_at_utc = datetime.now(timezone.utc).isoformat()
        self.raw_df = pd.DataFrame()
        self.df = pd.DataFrame()
        self.catalog_df = pd.DataFrame()
        self.api_df = pd.DataFrame()
        self._by_id: dict[int, pd.Series] = {}
        self._catalog_by_id: dict[int, pd.Series] = {}
        self._api_by_id: dict[int, pd.Series] = {}
        self._by_name_norm: dict[str, pd.Series] = {}
        self._by_initial_surname: dict[tuple[str, str], list[pd.Series]] = {}
        self._multi_counts: dict[int, int] = {}
        self._cohort_refs: dict[str, pd.DataFrame] = {}
        self._api_cohort_refs: dict[str, pd.DataFrame] = {}
        self.load()

    def load(self) -> None:
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Current-season CSV dataset not found: {self.csv_path}")

        raw = pd.read_csv(self.csv_path, low_memory=False)
        self.raw_df = raw

        counts = raw["player_id"].value_counts().to_dict()
        self._multi_counts = {int(k): int(v) for k, v in counts.items()}

        # Canonical row per unique player_id (highest season minutes first)
        dedup = raw.sort_values(["minutes", "appearances"], ascending=False).drop_duplicates("player_id", keep="first").reset_index(drop=True)
        dedup["name_norm"] = dedup["name"].map(normalize_text)
        dedup["team_norm"] = dedup["team"].map(normalize_text)
        dedup["league_display"] = [
            _league_display(lg, ct) for lg, ct in zip(dedup["league"], dedup["country"])
        ]
        dedup["league_norm"] = dedup["league_display"].map(normalize_text)
        dedup["league_power_rating"] = [
            _league_power(lg, ct) for lg, ct in zip(dedup["league"], dedup["country"])
        ]
        dedup["height_cm"] = np.where(dedup["height_m"].notna(), np.round(dedup["height_m"] * 100.0, 1), np.nan)
        dedup["ml_position_group"] = dedup["position_group"].map(CSV_TO_ML_POSITION)

        self.df = dedup
        self._by_id = {int(row["player_id"]): row for _, row in dedup.iterrows()}
        self._by_name_norm = {}
        self._by_initial_surname = {}
        for _, row in dedup.iterrows():
            nm = str(row.get("name_norm", ""))
            if nm and nm not in self._by_name_norm:
                self._by_name_norm[nm] = row
            parts = nm.split()
            if len(parts) >= 2 and parts[0]:
                init_ch = parts[0][0]
                surname = parts[-1]
                self._by_initial_surname.setdefault((init_ch, surname), []).append(row)
                if len(parts) >= 3:
                    # Also index hyphen/compound last two tokens joined or second-to-last surname
                    self._by_initial_surname.setdefault((init_ch, parts[1]), []).append(row)

        # Load API Football 7,033-player ML dataset + 100% HD player profiles
        self._catalog_by_id = {}
        self._api_by_id = {}
        self.api_df = pd.DataFrame()
        if settings.master_outfield_csv.is_file():
            try:
                cat_df = pd.read_csv(settings.master_outfield_csv, low_memory=False)
                cat_df = cat_df.drop_duplicates("player_id", keep="first").reset_index(drop=True)
                self.catalog_df = cat_df
                self._catalog_by_id = {int(r["player_id"]): r for _, r in cat_df.iterrows()}
                self._build_api_football_pool(cat_df)
            except Exception:
                self.catalog_df = pd.DataFrame()
                self.api_df = pd.DataFrame()

        # Pre-slice reliable cohort distributions (>=300 mins) for percentile bars
        self._cohort_refs = {
            pg: dedup[(dedup["position_group"] == pg) & (dedup["minutes"].fillna(0) >= 300)].copy()
            for pg in ("DF", "MF", "FW", "GK")
        }
        self._api_cohort_refs = (
            {
                pg: self.api_df[(self.api_df["position_group"] == pg) & (self.api_df["minutes"].fillna(0) >= 300)].copy()
                for pg in ("DF", "MF", "FW")
            }
            if not self.api_df.empty
            else {}
        )
        self.loaded_at_utc = datetime.now(timezone.utc).isoformat()

    def _build_api_football_pool(self, cat_df: pd.DataFrame) -> None:
        """Build full-feature API Football pool joined with player portraits & full names."""
        prof_map: dict[int, dict[str, Any]] = {}
        if settings.master_profiles_csv.is_file():
            try:
                p_df = pd.read_csv(settings.master_profiles_csv, low_memory=False).drop_duplicates("player_id")
                for _, pr in p_df.iterrows():
                    prof_map[int(pr["player_id"])] = {
                        "first": str(pr.get("player_firstname") or "").strip(),
                        "last": str(pr.get("player_lastname") or "").strip(),
                        "photo": str(pr.get("photo") or "").strip() or None,
                        "nat": str(pr.get("nationality") or "").strip() or None,
                    }
            except Exception:
                prof_map = {}

        ml_to_csv = {"DEF": "DF", "MID": "MF", "FWD": "FW"}
        rows: list[dict[str, Any]] = []
        for _, r in cat_df.iterrows():
            cat_id = int(r["player_id"])
            short_nm = str(r.get("player_name") or "Unknown").strip()
            pr = prof_map.get(cat_id, {})
            fn, ln = pr.get("first", ""), pr.get("last", "")
            first_tok = short_nm.split()[0].rstrip(".") if short_nm else ""
            if len(first_tok) <= 2 and fn and ln:
                display_nm = f"{fn.split()[0]} {ln}".strip()
            else:
                display_nm = short_nm
            full_profile_nm = f"{fn} {ln}".strip() if (fn or ln) else short_nm

            np_g = _clean_float(r.get("non_penalty_goals_per90"), 3)
            # In API-Football `master_players_outfield_clean.csv`, `goals_assists_per90` is pure assists per 90 (`goals.assists`).
            ast = _clean_float(r.get("goals_assists_per90"), 3)
            ml_pg = str(r.get("position_group") or "MID")
            csv_pg = ml_to_csv.get(ml_pg, "MF")
            tm = str(r.get("primary_team_name") or r.get("teams_played") or "Unknown").strip()
            lg_disp = str(r.get("league_name_clean") or "API Football").strip()
            age_v = _clean_float(r.get("age_exact") if pd.notna(r.get("age_exact")) else r.get("player_age"), 1)
            raw_role = str(r.get("primary_tactical_role") or "").strip()
            role_disp = (raw_role or ml_pg).replace("_", " ")
            photo_u = pr.get("photo")
            if not photo_u and self.photo_index is not None:
                photo_u = self.photo_index.lookup(display_nm) or self.photo_index.lookup(short_nm)

            ng_match = self.find_best_by_name(display_nm, team_hint=tm)
            if ng_match is None and short_nm != display_nm:
                ng_match = self.find_best_by_name(short_nm, team_hint=tm)
            mv_eur = _clean_float(ng_match.get("market_value_eur"), 0) if ng_match is not None else None
            foot_v = str(ng_match.get("foot")).strip() if (ng_match is not None and pd.notna(ng_match.get("foot"))) else None

            alias_str = " | ".join({normalize_text(display_nm), normalize_text(short_nm), normalize_text(full_profile_nm)})
            rows.append(
                {
                    "player_id": -(10_000_000 + cat_id),
                    "raw_catalog_id": cat_id,
                    "raw_catalog_name": short_nm,
                    "name": display_nm,
                    "name_norm": normalize_text(display_nm),
                    "alias_norm": alias_str,
                    "age": int(round(age_v)) if age_v is not None else None,
                    "team": tm,
                    "team_norm": normalize_text(tm),
                    "league": lg_disp,
                    "league_display": lg_disp,
                    "league_norm": normalize_text(lg_disp),
                    "country": pr.get("nat") or (str(r.get("nationality") or "").strip() or None),
                    "league_power_rating": float(_clean_float(r.get("league_power_rating"), 1) or 75.0),
                    "position": role_disp,
                    "primary_tactical_role": raw_role or None,
                    "position_group": csv_pg,
                    "ml_position_group": ml_pg,
                    "photo_url": photo_u,
                    "height_cm": _clean_float(r.get("height_cm"), 1),
                    "foot": foot_v,
                    "market_value_eur": mv_eur,
                    "minutes": _clean_int(r.get("games_minutes")),
                    "appearances": _clean_int(r.get("games_appearences")),
                    "rating": _clean_float(r.get("games_rating"), 2),
                    "physical_score": None,
                    "goals_p90": np_g,
                    "assists_p90": ast,
                    "xg_p90": None,
                    "shots_p90": _clean_float(r.get("shots_total_per90"), 2),
                    "shots_on_target_p90": _clean_float(r.get("shots_on_per90"), 2),
                    "passes_p90": _clean_float(r.get("passes_total_per90"), 1),
                    "chances_created_p90": _clean_float(r.get("passes_key_per90"), 2),
                    "dribbles_p90": _clean_float(r.get("dribbles_success_per90"), 2),
                    "tackles_p90": _clean_float(r.get("tackles_total_per90"), 2),
                    "interceptions_p90": _clean_float(r.get("tackles_interceptions_per90"), 2),
                    "duels_won_p90": _clean_float(r.get("duels_won_per90"), 2),
                    "multi_club_entries": int(_clean_int(r.get("team_count")) or 1),
                }
            )
        self.api_df = pd.DataFrame(rows)
        self._api_by_id = {int(row["player_id"]): row for _, row in self.api_df.iterrows()}

    def _active_df(self, dataset: DatasetPoolKind = "api_football") -> pd.DataFrame:
        if dataset == "api_football" and not self.api_df.empty:
            return self.api_df
        return self.df

    def stats(
        self,
        ml_gallery_players: int = 0,
        ml_gallery_leagues: int = 0,
        dataset: DatasetPoolKind = "api_football",
    ) -> DatasetStats:
        pool = self._active_df(dataset)
        pos_counts = {str(k): int(v) for k, v in pool["position_group"].value_counts().items()}
        is_api = dataset == "api_football" and not self.api_df.empty
        return DatasetStats(
            total_rows=int(len(pool) if is_api else len(self.raw_df)),
            unique_players=int(len(pool)),
            league_count=int(pool["league_display"].nunique()),
            countries_count=int(pool["country"].dropna().nunique()),
            position_counts=pos_counts,
            ml_gallery_players=ml_gallery_players,
            ml_gallery_leagues=ml_gallery_leagues,
            last_loaded_utc=self.loaded_at_utc,
            dataset_file=(settings.master_outfield_csv.name if is_api else self.csv_path.name),
        )

    def filters(self, dataset: DatasetPoolKind = "api_football") -> FilterOptions:
        pool = self._active_df(dataset)
        pos_groups = ["FW", "MF", "DF"] if (dataset == "api_football" and not self.api_df.empty) else ["FW", "MF", "DF", "GK"]
        roles: list[str] = []
        if not self.catalog_df.empty and "primary_tactical_role" in self.catalog_df.columns:
            roles = sorted(
                {str(r).strip() for r in self.catalog_df["primary_tactical_role"].dropna().tolist() if str(r).strip()}
            )
        return FilterOptions(
            leagues=sorted(pool["league_display"].dropna().unique().tolist()),
            countries=sorted(pool["country"].dropna().unique().tolist()),
            positions=sorted(pool["position"].dropna().unique().tolist()),
            position_groups=pos_groups,
            tactical_roles=roles,
        )

    def _row_to_summary(self, row: pd.Series) -> PlayerSummary:
        pid = int(row["player_id"])
        ml_pg = row.get("ml_position_group")
        ml_pg_clean = str(ml_pg) if pd.notna(ml_pg) and str(ml_pg) in ("DEF", "MID", "FWD") else None
        p_name = str(row["name"])
        raw_photo = row.get("photo_url")
        photo = str(raw_photo) if pd.notna(raw_photo) and str(raw_photo).startswith("http") else (
            self.photo_index.lookup(p_name) if self.photo_index is not None else None
        )
        mc = _clean_int(row.get("multi_club_entries"))
        return PlayerSummary(
            player_id=pid,
            name=p_name,
            age=_clean_int(row.get("age")),
            team=str(row.get("team", "Unknown")),
            league=str(row.get("league_display", row.get("league", "Unknown"))),
            country=str(row["country"]) if pd.notna(row.get("country")) else None,
            league_power_rating=float(row.get("league_power_rating", 68.0)),
            position=str(row.get("position", "Unknown")),
            position_group=str(row.get("position_group", "MF")),
            ml_position_group=ml_pg_clean,  # type: ignore[arg-type]
            ml_supported=ml_pg_clean is not None,
            photo_url=photo,
            height_cm=_clean_float(row.get("height_cm"), 1),
            foot=str(row["foot"]) if pd.notna(row.get("foot")) else None,
            market_value_eur=_clean_float(row.get("market_value_eur"), 0),
            minutes=_clean_int(row.get("minutes")),
            appearances=_clean_int(row.get("appearances")),
            rating=_clean_float(row.get("rating"), 2),
            physical_score=_clean_float(row.get("physical_score"), 1),
            goals_p90=_clean_float(row.get("goals_p90"), 2),
            assists_p90=_clean_float(row.get("assists_p90"), 2),
            xg_p90=_clean_float(row.get("xg_p90"), 2),
            shots_p90=_clean_float(row.get("shots_p90"), 2),
            passes_p90=_clean_float(row.get("passes_p90"), 1),
            chances_created_p90=_clean_float(row.get("chances_created_p90"), 2),
            tackles_p90=_clean_float(row.get("tackles_p90"), 2),
            multi_club_entries=mc if mc is not None else self._multi_counts.get(pid, 1),
        )

    def get_row(self, player_id: int) -> pd.Series | None:
        return self._by_id.get(int(player_id))

    def get_catalog_row(self, catalog_player_id: int) -> pd.Series | None:
        return self._catalog_by_id.get(int(catalog_player_id))

    def get_summary(self, player_id: int) -> PlayerSummary | None:
        if int(player_id) <= -10_000_000:
            api_row = self._api_by_id.get(int(player_id))
            return self._row_to_summary(api_row) if api_row is not None else None
        row = self.get_row(player_id)
        return self._row_to_summary(row) if row is not None else None
