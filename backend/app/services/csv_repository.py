"""Indexed CSV repository, accent-normalized search, and audited schema adapter for nextgen-players."""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..core.config import settings
from ..schemas.api import (
    DatasetPoolKind,
    DatasetStats,
    FeatureFieldProvenance,
    FilterOptions,
    PlayerSearchResponse,
    PlayerSummary,
)

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))

from src.preprocessing import BASE_STAT_COLS_40, INPUT_COLS_41, normalize_text  # noqa: E402


CSV_TO_ML_POSITION: dict[str, str] = {"DF": "DEF", "MF": "MID", "FW": "FWD"}

# Exact (league, country) power rankings calibrated on the 0-100 Opta/UEFA tier scale
LEAGUE_COUNTRY_POWER: dict[tuple[str, str], float] = {
    ("Premier League", "ENG"): 95.0,
    ("LaLiga", "ESP"): 91.5,
    ("Bundesliga", "GER"): 90.5,
    ("Serie A", "ITA"): 90.5,
    ("Ligue 1", "FRA"): 86.5,
    ("Série A", "BRA"): 84.5,
    ("Liga Portugal", "POR"): 82.0,
    ("Eredivisie", "NED"): 80.5,
    ("First Division A", "BEL"): 80.0,
    ("Liga Profesional", "ARG"): 79.0,
    ("Süper Lig", "TUR"): 77.0,
    ("MLS", "USA"): 76.0,
    ("1. Liga", "CZE"): 75.5,
    ("Super League 1", "GRE"): 75.0,
    ("Ekstraklasa", "POL"): 74.5,
    ("Superligaen", "DEN"): 74.0,
    ("Eliteserien", "NOR"): 73.5,
    ("2. Bundesliga", "GER"): 73.0,
    ("LaLiga2", "ESP"): 72.5,
    ("Bundesliga", "AUT"): 72.0,
    ("J. League", "JPN"): 72.0,
    ("Premier League", "RUS"): 71.5,
    ("Serie B", "ITA"): 71.0,
    ("HNL", "CRO"): 71.0,
    ("Premiership", "SCO"): 70.5,
    ("Ligue 2", "FRA"): 70.5,
    ("Allsvenskan", "SWE"): 70.0,
    ("Serie A", "ECU"): 70.0,
    ("Saudi Pro League", "KSA"): 69.5,
    ("K League 1", "KOR"): 68.5,
    ("League One", "ENG"): 68.5,
    ("Eerste Divisie", "NED"): 68.0,
    ("Primera Division", "CHI"): 68.0,
    ("1. Lig", "TUR"): 68.0,
    ("Liga I", "ROU"): 67.5,
    ("Super Liga", "SRB"): 67.5,
    ("Pro League", "UAE"): 67.5,
    ("First Division B", "BEL"): 67.0,
    ("1. Division", "DEN"): 67.0,
    ("Premier League", "EGY"): 66.5,
    ("3. Liga", "GER"): 66.0,
    ("A-League", "AUS"): 66.0,
    ("Ligat ha'Al", "ISR"): 66.0,
    ("League Two", "ENG"): 65.5,
    ("Qatar Stars League", "QAT"): 65.0,
    ("Premier Soccer League", "RSA"): 65.0,
    ("Veikkausliiga", "FIN"): 64.5,
    ("Super League", "CHN"): 64.0,
    ("Primera Division", "BOL"): 63.5,
    ("Primera Division", "VEN"): 63.5,
    ("Premier Division", "IRL"): 63.0,
    ("Besta deildin", "ISL"): 62.5,
    ("K League 2", "KOR"): 62.0,
    ("J. League 3", "JPN"): 61.0,
}


def _clean_float(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if not math.isfinite(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def _clean_int(val: Any) -> Optional[int]:
    f = _clean_float(val, 2)
    return int(round(f)) if f is not None else None


def _safe_pct(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den <= 0.0:
        return None
    val = (num / den) * 100.0
    if not math.isfinite(val):
        return None
    return round(min(100.0, max(0.0, val)), 4)


def _league_display(league: Any, country: Any) -> str:
    lg = str(league or "").strip()
    ct = str(country or "").strip() if pd.notna(country) else ""
    return f"{lg} ({ct})" if ct else lg


def _league_power(league: Any, country: Any) -> float:
    lg = str(league or "").strip()
    ct = str(country or "").strip() if pd.notna(country) else ""
    if (lg, ct) in LEAGUE_COUNTRY_POWER:
        return LEAGUE_COUNTRY_POWER[(lg, ct)]
    for (k_lg, _), score in LEAGUE_COUNTRY_POWER.items():
        if k_lg == lg:
            return score
    return 68.0


class PlayerCSVRepository:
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

    def find_best_by_name(self, name: str, team_hint: Optional[str] = None) -> pd.Series | None:
        norm = normalize_text(name)
        if not norm:
            return None
        exact = self._by_name_norm.get(norm)
        if exact is not None:
            return exact

        parts = norm.split()
        if len(parts) >= 2 and parts[0]:
            init_ch = parts[0][0]
            surname = parts[-1]
            cands = self._by_initial_surname.get((init_ch, surname), [])
            if cands:
                if team_hint:
                    th_norm = normalize_text(team_hint)
                    th_tokens = [tok for tok in th_norm.split() if len(tok) >= 3]
                    for r in cands:
                        tm_norm = str(r.get("team_norm", ""))
                        if th_norm and (th_norm in tm_norm or tm_norm in th_norm):
                            return r
                        if th_tokens and any(tok in tm_norm for tok in th_tokens):
                            return r
                # If no team match, only accept initial+surname fallback when unambiguous or high-minute exact surname
                if len(cands) == 1:
                    return cands[0]
        return None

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

    def get_summary(self, player_id: int) -> PlayerSummary | None:
        if int(player_id) <= -10_000_000:
            api_row = self._api_by_id.get(int(player_id))
            return self._row_to_summary(api_row) if api_row is not None else None
        row = self.get_row(player_id)
        return self._row_to_summary(row) if row is not None else None

    @staticmethod
    def expand_geo_aliases(term: str) -> list[str]:
        """Expand common country/league aliases (EN/AR/ISO3) for flexible filtering."""
        raw = normalize_text(term)
        if not raw:
            return []
        alias_groups = [
            {"egypt", "egy", "egyptian", "مصر", "المصري", "الدوري المصري"},
            {"saudi", "saudi arabia", "saudi-arabia", "ksa", "sau", "السعودي", "السعودية", "روشن"},
            {"england", "eng", "english", "انجلترا", "الانجليزي"},
            {"spain", "esp", "spanish", "اسبانيا", "الاسباني", "لاليغا"},
            {"france", "fra", "french", "فرنسا", "الفرنسي"},
            {"germany", "ger", "deu", "german", "المانيا", "الالماني"},
            {"italy", "ita", "italian", "ايطاليا", "الايطالي"},
            {"brazil", "bra", "brazilian", "البرازيل", "البرازيلي"},
            {"argentina", "arg", "argentine", "الارجنتين"},
            {"portugal", "por", "prt", "portuguese", "البرتغال"},
            {"netherlands", "ned", "nld", "dutch", "هولندا"},
            {"morocco", "mar", "moroccan", "المغرب", "المغربي"},
            {"tunisia", "tun", "tunisian", "تونس", "التونسي"},
            {"qatar", "qat", "qatari", "قطر", "القطري"},
            {"uae", "united arab emirates", "الامارات"},
            {"turkey", "tur", "turkiye", "تركيا"},
            {"belgium", "bel", "بلجيكا"},
            {"usa", "united states", "mls", "امريكا"},
            {"scotland", "sco", "اسكتلندا"},
        ]
        terms = {raw}
        for grp in alias_groups:
            if any(g in raw or raw in g for g in grp if len(g) >= 3):
                terms.update(grp)
        return sorted(terms)

    def resolve_player(
        self,
        *,
        player_id: Optional[int] = None,
        player_name: Optional[str] = None,
        dataset: str = "all",
    ) -> Optional[PlayerSummary]:
        """Resolve a player by ID or fuzzy name across API Football & NextGen pools."""
        if player_id is not None:
            s = self.get_summary(int(player_id))
            if s is not None:
                return s
            # Also accept positive raw catalog ID if caller passed catalog player_id directly
            if int(player_id) > 0:
                s2 = self.get_summary(-(10_000_000 + int(player_id)))
                if s2 is not None:
                    return s2
        if player_name and player_name.strip():
            pools: list[DatasetPoolKind] = (
                ["api_football", "nextgen"]
                if dataset == "all"
                else ([dataset] if dataset in ("api_football", "nextgen") else ["api_football", "nextgen"])  # type: ignore[list-item]
            )
            for p in pools:
                res = self.search(q=player_name.strip(), dataset=p, page=1, page_size=5)
                if res.items:
                    return res.items[0]
        return None

    def search(
        self,
        q: str = "",
        dataset: DatasetPoolKind = "api_football",
        position_group: Optional[str] = None,
        league: Optional[str] = None,
        country: Optional[str] = None,
        tactical_role: Optional[str] = None,
        foot: Optional[str] = None,
        team: Optional[str] = None,
        min_minutes: int = 0,
        min_rating: Optional[float] = None,
        min_age: Optional[int] = None,
        max_age: Optional[int] = None,
        max_value_eur: Optional[float] = None,
        sort_by: str = "relevance",
        sort_dir: str = "desc",
        page: int = 1,
        page_size: int = 24,
    ) -> PlayerSearchResponse:
        sub = self._active_df(dataset)
        if position_group:
            pg = position_group.strip().upper()
            # Accept either CSV (FW/MF/DF/GK) or ML (FWD/MID/DEF) nomenclature
            rev = {"FWD": "FW", "MID": "MF", "DEF": "DF"}.get(pg, pg)
            sub = sub[sub["position_group"] == rev]
        if league:
            lg_clean = league.strip()
            exact_lg = sub[(sub["league_display"] == lg_clean) | (sub["league"] == lg_clean)]
            if not exact_lg.empty:
                sub = exact_lg
            else:
                lg_terms = self.expand_geo_aliases(lg_clean)
                lg_norm_col = sub["league_norm"].fillna("").astype(str)
                mask = pd.Series(False, index=sub.index)
                for t in lg_terms:
                    if len(t) >= 3:
                        mask = mask | lg_norm_col.str.contains(t, regex=False)
                sub = sub[mask]
        if country:
            ct_clean = country.strip()
            ct_col = sub["country"].fillna("").astype(str)
            exact_ct = sub[ct_col.str.upper() == ct_clean.upper()]
            if not exact_ct.empty:
                sub = exact_ct
            else:
                ct_terms = self.expand_geo_aliases(ct_clean)
                ct_norm = ct_col.map(normalize_text)
                lg_norm = sub["league_norm"].fillna("").astype(str)
                mask = pd.Series(False, index=sub.index)
                for t in ct_terms:
                    if len(t) >= 3:
                        mask = mask | ct_norm.str.contains(t, regex=False) | lg_norm.str.contains(t, regex=False)
                sub = sub[mask]
        if tactical_role:
            tr_norm = normalize_text(tactical_role.replace("_", " "))
            if "primary_tactical_role" in sub.columns:
                tr_col = sub["primary_tactical_role"].fillna("").astype(str).str.replace("_", " ").map(normalize_text)
                pos_col = sub["position"].fillna("").astype(str).map(normalize_text)
                sub = sub[tr_col.str.contains(tr_norm, regex=False) | pos_col.str.contains(tr_norm, regex=False)]
            else:
                pos_col = sub["position"].fillna("").astype(str).map(normalize_text)
                sub = sub[pos_col.str.contains(tr_norm, regex=False)]
        if foot:
            f_clean = foot.strip().lower()
            sub = sub[sub["foot"].fillna("").astype(str).str.lower().str.contains(f_clean, regex=False)]
        if team:
            tm_norm = normalize_text(team)
            sub = sub[sub["team_norm"].fillna("").astype(str).str.contains(tm_norm, regex=False)]
        if min_minutes > 0:
            sub = sub[sub["minutes"].fillna(0) >= min_minutes]
        if min_rating is not None:
            sub = sub[sub["rating"].notna() & (sub["rating"] >= float(min_rating))]
        if min_age is not None:
            sub = sub[sub["age"].notna() & (sub["age"] >= min_age)]
        if max_age is not None:
            sub = sub[sub["age"].notna() & (sub["age"] <= max_age)]
        if max_value_eur is not None:
            sub = sub[sub["market_value_eur"].notna() & (sub["market_value_eur"] > 0) & (sub["market_value_eur"] <= max_value_eur)]

        q_clean = q.strip()
        if q_clean:
            q_norm = normalize_text(q_clean)
            if not q_norm:
                sub = sub.iloc[0:0].assign(_score=0.0)
            elif q_clean.lstrip("-").isdigit():
                id_val = int(q_clean)
                mask_id = sub["player_id"] == id_val
                if "raw_catalog_id" in sub.columns:
                    mask_id = mask_id | (sub["raw_catalog_id"] == id_val)
                exact_id = sub[mask_id]
                if not exact_id.empty:
                    sub = exact_id.assign(_score=200.0)
                else:
                    sub = sub.iloc[0:0].assign(_score=0.0)
            else:
                tokens = q_norm.split()
                fuzzy_cutoff = 0.78 if len(tokens) >= 2 else 0.72
                scores = np.zeros(len(sub), dtype=float)
                names = sub["name_norm"].tolist()
                aliases = sub["alias_norm"].tolist() if "alias_norm" in sub.columns else names
                teams = sub["team_norm"].tolist()
                for i, (nm, al, tm) in enumerate(zip(names, aliases, teams)):
                    cands = [nm] + ([p for p in str(al).split(" | ") if p and p != nm] if al != nm else [])
                    best = 0.0
                    for cand in cands:
                        if cand == q_norm:
                            best = max(best, 100.0)
                        elif cand.startswith(q_norm):
                            best = max(best, 88.0)
                        elif tokens and all(t in cand for t in tokens):
                            best = max(best, 74.0)
                        elif q_norm in cand:
                            best = max(best, 62.0)
                    if best == 0.0:
                        if q_norm in tm:
                            best = 45.0
                        else:
                            ratio = SequenceMatcher(None, q_norm, nm).ratio()
                            if ratio >= fuzzy_cutoff:
                                best = round(ratio * 42.0, 2)
                    scores[i] = best
                sub = sub.assign(_score=scores)
                if scores.size > 0 and float(scores.max()) >= 62.0:
                    sub = sub[sub["_score"] >= 62.0]
                else:
                    sub = sub[sub["_score"] > 0.0]
        else:
            sub = sub.assign(_score=1.0)

        ascending = sort_dir.lower() == "asc"
        allowed_sort = {
            "relevance": "_score",
            "rating": "rating",
            "minutes": "minutes",
            "age": "age",
            "goals_p90": "goals_p90",
            "assists_p90": "assists_p90",
            "market_value_eur": "market_value_eur",
            "physical_score": "physical_score",
            "name": "name",
        }
        sort_col = allowed_sort.get(sort_by, "_score")
        if q_clean and sort_by == "relevance":
            sub = sub.sort_values(["_score", "minutes", "rating"], ascending=[False, False, False], na_position="last")
        elif sort_by == "relevance":
            sub = sub.sort_values(["rating", "minutes"], ascending=[False, False], na_position="last")
        else:
            sub = sub.sort_values([sort_col, "minutes"], ascending=[ascending, False], na_position="last")

        total = int(len(sub))
        offset = max(0, (page - 1) * page_size)
        page_rows = sub.iloc[offset : offset + page_size]
        items = [self._row_to_summary(row) for _, row in page_rows.iterrows()]
        return PlayerSearchResponse(query=q, total=total, page=page, page_size=page_size, items=items)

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
