"""Name matching, geo-alias expansion, player resolution & multi-filter search mixin."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...schemas.api import DatasetPoolKind, PlayerSearchResponse, PlayerSummary
from .constants import CSV_TO_ML_POSITION, _clean_float, normalize_text


class SearchMixin:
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
