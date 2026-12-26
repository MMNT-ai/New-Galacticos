"""Model 2 style encoding, NextGen index caching & filtered similarity search mixin."""

from __future__ import annotations

import sys
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import normalize

from backend.app.core.config import settings
from backend.app.schemas.api import StyleTwinItem

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.preprocessing import INPUT_COLS_41, ROLE_TO_POS, mask_and_renormalize, normalize_text  # noqa: E402
from .helpers import _predict_single_gbdt_prob  # noqa: E402


class SimilarityMixin:
    def _encode_query_style(
        self, ml_row_41: dict[str, Optional[float | str]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
        """Compute Model 2 embeddings (43-D tactical, 32-D metric, 32-D pure) + primary role."""
        self.ensure_loaded()
        pos = str(ml_row_41.get("position_group") or "MID")
        if pos not in ("DEF", "MID", "FWD"):
            pos = "MID"

        row_clean = {col: (np.nan if ml_row_41.get(col) is None else ml_row_41.get(col)) for col in INPUT_COLS_41}
        row_clean["position_group"] = pos
        df_41 = pd.DataFrame([row_clean], columns=INPUT_COLS_41)
        for col in INPUT_COLS_41:
            if col != "position_group":
                df_41[col] = pd.to_numeric(df_41[col], errors="coerce")

        rb = self.role_bundle
        classes = np.asarray(rb["classes"])
        weights = rb["ensemble_weights"]
        pos_arr = np.array([pos], dtype=object)
        X_tree = rb["prep_tree"].transform(df_41)
        X_nn = rb["prep_nn"].transform(df_41)
        pos_id_t = torch.tensor([self.pos_to_id[pos]], dtype=torch.long)
        with torch.no_grad():
            l1, _, _ = self.plr_role_arch(torch.from_numpy(X_nn[:, :-3]), pos_id_t)  # type: ignore[misc]
            vmask = torch.tensor([ROLE_TO_POS[c] == pos for c in classes], dtype=torch.bool).unsqueeze(0)
            p1_plr = torch.softmax(l1.masked_fill(~vmask, -1e9), dim=-1).numpy()
        p1_cat = mask_and_renormalize(_predict_single_gbdt_prob(rb["catboost"], X_tree), pos_arr, classes)
        p1_lgb = mask_and_renormalize(_predict_single_gbdt_prob(rb["lightgbm"], X_tree), pos_arr, classes)
        p1_xgb = mask_and_renormalize(_predict_single_gbdt_prob(rb["xgboost"], X_tree), pos_arr, classes)
        p1_plr_m = mask_and_renormalize(p1_plr, pos_arr, classes)
        p1_map = {
            "PLRMultiTaskRoleNet": p1_plr_m,
            "CatBoost": p1_cat,
            "LightGBM": p1_lgb,
            "XGBoost": p1_xgb,
        }
        ens_p1 = sum(weights.get(k, 0.25) * v for k, v in p1_map.items())[0]
        ens_p1 = ens_p1 / max(ens_p1.sum(), 1e-9)
        valid_idx = [i for i in np.argsort(-ens_p1) if ROLE_TO_POS[classes[i]] == pos]
        primary_role = str(classes[valid_idx[0]]) if valid_idx else pos

        sb = self.style_bundle
        style_cols = sb["style_features"]
        df_style_in = df_41[["position_group"] + style_cols]
        df_sem = sb["feature_engineer"].transform(sb["imputer"].transform(df_style_in))
        x_gauss = np.clip(sb["quantile_transformer"].transform(df_sem[sb["sem_num_cols"]]), -3.5, 3.5).astype(np.float32)
        x_pos_ohe = sb["pos_ohe"].transform(df_41[["position_group"]]).astype(np.float32)
        x_metric_in = np.hstack([x_gauss, x_pos_ohe * 1.2])
        with torch.no_grad():
            z_pure_q = self.dae_arch.encode(torch.from_numpy(x_gauss)).numpy()  # type: ignore[misc]
            z_metric_q = self.metric_arch.encode(torch.from_numpy(x_metric_in)).numpy()  # type: ignore[misc]
        r_hellinger_q = normalize(np.sqrt(np.clip(ens_p1.reshape(1, -1), 0.0, 1.0)))
        z_tactical_q = normalize(np.hstack([z_metric_q * 0.80, r_hellinger_q * 0.60])).astype(np.float32)[0]
        z_metric_norm = normalize(z_metric_q).astype(np.float32)[0]
        z_pure_norm = normalize(z_pure_q).astype(np.float32)[0]
        return z_tactical_q, z_metric_norm, z_pure_norm, primary_role, pos

    def _ensure_nextgen_style_index(self, repo: Any) -> dict[str, Any]:
        """Lazily build and cache Model 2 embeddings for all outfield NextGen players (~0.4s once)."""
        if self._nextgen_style_cache is not None:
            return self._nextgen_style_cache

        self.ensure_loaded()
        outfield = repo.df[repo.df["ml_position_group"].isin(["DEF", "MID", "FWD"])].reset_index(drop=True)
        n = len(outfield)
        sb = self.style_bundle
        style_cols = sb["style_features"]

        def _col(name: str) -> np.ndarray:
            if name not in outfield.columns:
                return np.full(n, np.nan, dtype=np.float64)
            return pd.to_numeric(outfield[name], errors="coerce").to_numpy(dtype=np.float64)

        def _safe_pct_vec(num: np.ndarray, den: np.ndarray) -> np.ndarray:
            out = np.full(n, np.nan, dtype=np.float64)
            valid = np.isfinite(num) & np.isfinite(den) & (den > 0.0)
            out[valid] = np.clip((num[valid] / den[valid]) * 100.0, 0.0, 100.0)
            return out

        goals = _col("goals_p90")
        assists = _col("assists_p90")
        shots = _col("shots_p90")
        shots_on = _col("shots_on_target_p90")
        chances = _col("chances_created_p90")
        passes = _col("passes_p90")
        dribbles = _col("dribbles_p90")
        tackles = _col("tackles_p90")
        interceptions = _col("interceptions_p90")
        blocks = _col("blocks_p90")
        duels_won = _col("duels_won_p90")
        fouls_comm = _col("fouls_p90")
        height_cm = _col("height_cm")

        z0 = lambda a: np.where(np.isfinite(a), a, 0.0)
        on_ball = np.where(
            np.isfinite(passes) | np.isfinite(shots) | np.isfinite(dribbles),
            z0(passes) + z0(shots) + z0(dribbles),
            np.nan,
        )
        def_sum = z0(tackles) + z0(interceptions) + z0(blocks)
        def_any = np.isfinite(tackles) | np.isfinite(interceptions) | np.isfinite(blocks)
        def_intensity = np.where(def_any | np.isfinite(duels_won), def_sum + z0(duels_won), np.nan)
        tot_raw = z0(passes) + z0(shots) + z0(dribbles) + def_sum
        tot_act = np.where(
            (np.isfinite(passes) | np.isfinite(shots) | np.isfinite(dribbles) | def_any) & (tot_raw > 0.0),
            tot_raw,
            np.nan,
        )
        play_to_shot = np.full(n, np.nan, dtype=np.float64)
        ps_valid = np.isfinite(chances) & np.isfinite(shots) & ((chances + shots) > 0.0)
        play_to_shot[ps_valid] = chances[ps_valid] / (shots[ps_valid] + chances[ps_valid])

        feat_map: dict[str, Any] = {
            "position_group": outfield["ml_position_group"].astype(str).to_numpy(),
            "height_cm": height_cm,
            "weight_kg": np.full(n, np.nan),
            "bmi_proxy": np.full(n, np.nan),
            "shot_on_target_pct": _safe_pct_vec(shots_on, shots),
            "non_penalty_conversion_pct": _safe_pct_vec(goals, shots),
            "duel_win_pct": np.full(n, np.nan),
            "dribble_success_pct": np.full(n, np.nan),
            "passing_volume_share_pct": np.where(np.isfinite(passes), _safe_pct_vec(passes, tot_act), np.nan),
            "shooting_volume_share_pct": np.where(np.isfinite(shots), _safe_pct_vec(shots, tot_act), np.nan),
            "dribbling_volume_share_pct": np.where(np.isfinite(dribbles), _safe_pct_vec(dribbles, tot_act), np.nan),
            "defensive_volume_share_pct": np.where(np.isfinite(tot_act), _safe_pct_vec(def_sum, tot_act), np.nan),
            "playmaking_to_shooting_ratio": play_to_shot,
            "key_pass_per_100_passes": _safe_pct_vec(chances, passes),
            "ball_retention_under_pressure_proxy": np.full(n, np.nan),
            "on_ball_involvement_per90": on_ball,
            "defensive_duel_intensity_per90": def_intensity,
            "discipline_cards_weighted_per90": np.full(n, np.nan),
            "non_penalty_goals_per90": goals,
            "goals_assists_per90": assists,
            "shots_total_per90": shots,
            "shots_on_per90": shots_on,
            "passes_total_per90": passes,
            "passes_key_per90": chances,
            "dribbles_attempts_per90": np.full(n, np.nan),
            "dribbles_success_per90": dribbles,
            "tackles_total_per90": tackles,
            "tackles_interceptions_per90": interceptions,
            "tackles_blocks_per90": blocks,
            "duels_total_per90": np.full(n, np.nan),
            "duels_won_per90": duels_won,
            "fouls_drawn_per90": np.full(n, np.nan),
            "fouls_committed_per90": fouls_comm,
            "team_goals_share_pct": np.full(n, np.nan),
            "team_assists_share_pct": np.full(n, np.nan),
            "team_shots_share_pct": np.full(n, np.nan),
            "team_key_passes_share_pct": np.full(n, np.nan),
            "team_passes_share_pct": np.full(n, np.nan),
            "penalty_scored_per90": np.full(n, np.nan),
            "cards_yellow_per90": np.full(n, np.nan),
            "team_goal_contributions_share_pct": np.full(n, np.nan),
        }
        df_style_in = pd.DataFrame({c: feat_map[c] for c in ["position_group"] + style_cols})
        df_sem = sb["feature_engineer"].transform(sb["imputer"].transform(df_style_in))
        x_gauss = np.clip(sb["quantile_transformer"].transform(df_sem[sb["sem_num_cols"]]), -3.5, 3.5).astype(np.float32)
        x_pos_ohe = sb["pos_ohe"].transform(df_style_in[["position_group"]]).astype(np.float32)
        x_metric_in = np.hstack([x_gauss, x_pos_ohe * 1.2])

        z_pure_chunks: list[np.ndarray] = []
        z_metric_chunks: list[np.ndarray] = []
        bs = 2048
        with torch.no_grad():
            for i in range(0, n, bs):
                z_pure_chunks.append(self.dae_arch.encode(torch.from_numpy(x_gauss[i : i + bs])).numpy())  # type: ignore[misc]
                z_metric_chunks.append(self.metric_arch.encode(torch.from_numpy(x_metric_in[i : i + bs])).numpy())  # type: ignore[misc]

        Z_pure = normalize(np.vstack(z_pure_chunks)).astype(np.float32)
        Z_metric = normalize(np.vstack(z_metric_chunks)).astype(np.float32)
        self._nextgen_style_cache = {
            "df": outfield,
            "Z_metric": Z_metric,
            "Z_pure": Z_pure,
        }
        return self._nextgen_style_cache

    def find_similar_players(
        self,
        ml_row_41: dict[str, Optional[float | str]],
        *,
        repo: Any,
        exclude_name: str = "",
        exclude_player_id: Optional[int] = None,
        dataset: str = "all",
        league: Optional[str] = None,
        country: Optional[str] = None,
        position_group: Optional[str] = None,
        tactical_role: Optional[str] = None,
        min_age: Optional[int] = None,
        max_age: Optional[int] = None,
        max_value_eur: Optional[float] = None,
        min_minutes: int = 0,
        min_rating: Optional[float] = None,
        same_position_only: bool = True,
        limit: int = 12,
    ) -> tuple[list[StyleTwinItem], str, int]:
        """Server-side filtered Model 2 cosine similarity across API Football & NextGen pools."""
        z_tac_q, z_met_q, z_pure_q, ref_role, q_pos = self._encode_query_style(ml_row_41)
        q_name_norm = normalize_text(exclude_name)

        target_pos: Optional[str] = None
        if position_group:
            pg = position_group.strip().upper()
            target_pos = {"FW": "FWD", "MF": "MID", "DF": "DEF"}.get(pg, pg)
        elif same_position_only:
            target_pos = q_pos

        lg_terms = repo.expand_geo_aliases(league) if league else []
        ct_terms = repo.expand_geo_aliases(country) if country else []
        tr_norm = normalize_text(tactical_role.replace("_", " ")) if tactical_role else ""

        def _matches_geo(lg_str: str, ct_str: str) -> bool:
            lg_n = normalize_text(lg_str)
            ct_n = normalize_text(ct_str)
            if league:
                if lg_str.strip().lower() != league.strip().lower():
                    if not any(t in lg_n for t in lg_terms if len(t) >= 3):
                        return False
            if country:
                if ct_str.strip().lower() != country.strip().lower():
                    if not any((t in ct_n or t in lg_n) for t in ct_terms if len(t) >= 3):
                        return False
            return True

        candidates: list[StyleTwinItem] = []
        checked = 0

        # 1. API Football 7,033-player reference gallery (exact 43-D Hybrid Tactical space)
        if dataset in ("api_football", "all"):
            sb = self.style_bundle
            records = sb["catalog_records"]
            mat = sb["Z_tactical_full"] if (target_pos == q_pos or same_position_only) else sb["Z_pure_deep"]
            q_vec = z_tac_q if mat.shape[1] == z_tac_q.shape[0] else z_pure_q
            cos_all = mat @ q_vec
            order = np.argsort(-cos_all)
            checked += len(records)

            for idx in order:
                rec = records[int(idx)]
                rec_pos = str(rec.get("position_group") or "")
                if target_pos and rec_pos != target_pos:
                    continue
                if not same_position_only and not position_group and rec_pos == q_pos:
                    pass  # allow cross-position & same-position when user untoggles same_position_only

                cat_id = int(rec["player_id"])
                synth_pid = -(10_000_000 + cat_id)
                if exclude_player_id is not None and synth_pid == exclude_player_id:
                    continue

                api_row = repo._api_by_id.get(synth_pid)
                disp_name = str(api_row["name"]) if api_row is not None else str(rec.get("player_name", "Unknown"))
                raw_name = str(rec.get("player_name", ""))
                if q_name_norm and (normalize_text(disp_name) == q_name_norm or normalize_text(raw_name) == q_name_norm):
                    continue

                lg_str = str(api_row["league_display"]) if api_row is not None else str(rec.get("league_name_clean", "Unknown"))
                ct_str = str(api_row["country"]) if (api_row is not None and pd.notna(api_row.get("country"))) else ""
                if not _matches_geo(lg_str, ct_str):
                    continue

                rec_role = str(rec.get("primary_tactical_role") or "")
                if tr_norm and tr_norm not in normalize_text(rec_role.replace("_", " ")):
                    continue

                age_v = float(api_row["age"]) if (api_row is not None and pd.notna(api_row.get("age"))) else (
                    float(rec["player_age"]) if rec.get("player_age") is not None and not pd.isna(rec.get("player_age")) else None
                )
                if min_age is not None and (age_v is None or age_v < min_age):
                    continue
                if max_age is not None and (age_v is None or age_v > max_age):
                    continue

                mv_v = float(api_row["market_value_eur"]) if (api_row is not None and pd.notna(api_row.get("market_value_eur"))) else None
                if max_value_eur is not None and (mv_v is None or mv_v <= 0 or mv_v > max_value_eur):
                    continue

                mins_v = int(api_row["minutes"]) if (api_row is not None and pd.notna(api_row.get("minutes"))) else None
                if min_minutes > 0 and (mins_v is None or mins_v < min_minutes):
                    continue

                rt_v = round(float(rec["games_rating"]), 2) if rec.get("games_rating") is not None and not pd.isna(rec.get("games_rating")) else None
                if min_rating is not None and (rt_v is None or rt_v < min_rating):
                    continue

                sim_pct = round(float(np.clip((cos_all[int(idx)] + 1.0) / 2.0 * 100.0, 0.0, 100.0)), 1)
                photo_u = str(api_row["photo_url"]) if (api_row is not None and pd.notna(api_row.get("photo_url"))) else None
                g_p90 = round(float(api_row["goals_p90"]), 2) if (api_row is not None and pd.notna(api_row.get("goals_p90"))) else None
                a_p90 = round(float(api_row["assists_p90"]), 2) if (api_row is not None and pd.notna(api_row.get("assists_p90"))) else None

                candidates.append(
                    StyleTwinItem(
                        player_id=synth_pid,
                        player_name=disp_name,
                        player_age=round(age_v, 1) if age_v is not None else None,
                        position_group=rec_pos,
                        teams_played=str(api_row["team"]) if api_row is not None else str(rec.get("teams_played", "Unknown")),
                        league_name_clean=lg_str,
                        country=ct_str or None,
                        primary_tactical_role=rec_role or rec_pos,
                        cosine_similarity_score=sim_pct,
                        games_rating=rt_v,
                        minutes=mins_v,
                        goals_p90=g_p90,
                        assists_p90=a_p90,
                        market_value_eur=mv_v,
                        photo_url=photo_u,
                        dataset_source="api_football",
                    )
                )
                if len(candidates) >= limit * 2:
                    break

        # 2. NextGen 2025/26 outfield pool (cached 32-D Metric / Pure Autoencoder space)
        if dataset in ("nextgen", "all"):
            ng_idx = self._ensure_nextgen_style_index(repo)
            ng_df: pd.DataFrame = ng_idx["df"]
            mask = pd.Series(True, index=ng_df.index)
            if target_pos:
                mask = mask & (ng_df["ml_position_group"] == target_pos)
            if min_age is not None:
                mask = mask & ng_df["age"].notna() & (ng_df["age"] >= min_age)
            if max_age is not None:
                mask = mask & ng_df["age"].notna() & (ng_df["age"] <= max_age)
            if max_value_eur is not None:
                mask = mask & ng_df["market_value_eur"].notna() & (ng_df["market_value_eur"] > 0) & (ng_df["market_value_eur"] <= max_value_eur)
            if min_minutes > 0:
                mask = mask & (ng_df["minutes"].fillna(0) >= min_minutes)
            if min_rating is not None:
                mask = mask & ng_df["rating"].notna() & (ng_df["rating"] >= min_rating)
            if league:
                lg_norm = ng_df["league_norm"].fillna("").astype(str)
                lg_m = (ng_df["league_display"].str.lower() == league.strip().lower()) | (ng_df["league"].str.lower() == league.strip().lower())
                for t in lg_terms:
                    if len(t) >= 3:
                        lg_m = lg_m | lg_norm.str.contains(t, regex=False)
                mask = mask & lg_m
            if country:
                ct_norm = ng_df["country"].fillna("").astype(str).map(normalize_text)
                lg_norm = ng_df["league_norm"].fillna("").astype(str)
                ct_m = ng_df["country"].fillna("").astype(str).str.lower() == country.strip().lower()
                for t in ct_terms:
                    if len(t) >= 3:
                        ct_m = ct_m | ct_norm.str.contains(t, regex=False) | lg_norm.str.contains(t, regex=False)
                mask = mask & ct_m
            if tr_norm:
                pos_n = ng_df["position"].fillna("").astype(str).map(normalize_text)
                # Map tactical role hints to NextGen position abbreviations when filtering NextGen directly
                role_pos_hints = {
                    "winger": ["lw", "rw", "lm", "rm", "am"],
                    "striker": ["st", "cf"],
                    "poacher": ["st", "cf"],
                    "playmaker": ["am", "cm", "lw", "rw"],
                    "ball playing": ["cb", "dm", "cm"],
                    "fullback": ["lb", "rb", "lwb", "rwb"],
                    "defender": ["cb", "lb", "rb"],
                    "destroyer": ["dm", "cm", "cb"],
                }
                hints = [k for k in role_pos_hints if k in tr_norm]
                if hints:
                    hint_toks = [tok for k in hints for tok in role_pos_hints[k]]
                    mask = mask & pos_n.apply(lambda p: any(tok in p.split() or tok == p for tok in hint_toks))

            valid_idx_arr = np.flatnonzero(mask.to_numpy())
            checked += int(len(valid_idx_arr))
            if valid_idx_arr.size > 0:
                use_metric = target_pos == q_pos or same_position_only
                mat_ng = ng_idx["Z_metric"][valid_idx_arr] if use_metric else ng_idx["Z_pure"][valid_idx_arr]
                q_v = z_met_q if use_metric else z_pure_q
                cos_ng = mat_ng @ q_v
                top_local = np.argsort(-cos_ng)[: limit * 3]
                for li in top_local:
                    row_i = int(valid_idx_arr[int(li)])
                    r = ng_df.iloc[row_i]
                    pid = int(r["player_id"])
                    if exclude_player_id is not None and pid == exclude_player_id:
                        continue
                    nm = str(r["name"])
                    if q_name_norm and normalize_text(nm) == q_name_norm:
                        continue
                    sim_pct = round(float(np.clip((cos_ng[int(li)] + 1.0) / 2.0 * 100.0, 0.0, 100.0)), 1)
                    photo_u = repo.photo_index.lookup(nm) if repo.photo_index is not None else None
                    candidates.append(
                        StyleTwinItem(
                            player_id=pid,
                            player_name=nm,
                            player_age=round(float(r["age"]), 1) if pd.notna(r.get("age")) else None,
                            position_group=str(r["ml_position_group"]),
                            teams_played=str(r.get("team", "Unknown")),
                            league_name_clean=str(r.get("league_display", r.get("league", "Unknown"))),
                            country=str(r["country"]) if pd.notna(r.get("country")) else None,
                            primary_tactical_role=str(r.get("position", r["ml_position_group"])),
                            cosine_similarity_score=sim_pct,
                            games_rating=round(float(r["rating"]), 2) if pd.notna(r.get("rating")) else None,
                            minutes=int(r["minutes"]) if pd.notna(r.get("minutes")) else None,
                            goals_p90=round(float(r["goals_p90"]), 2) if pd.notna(r.get("goals_p90")) else None,
                            assists_p90=round(float(r["assists_p90"]), 2) if pd.notna(r.get("assists_p90")) else None,
                            market_value_eur=round(float(r["market_value_eur"]), 0) if pd.notna(r.get("market_value_eur")) else None,
                            photo_url=photo_u,
                            dataset_source="nextgen",
                        )
                    )

        # Deduplicate merged API FB + NextGen results by normalized name+team keeping highest similarity
        candidates.sort(key=lambda x: (-x.cosine_similarity_score, -(x.games_rating or 0.0)))
        deduped: list[StyleTwinItem] = []
        seen_keys: set[str] = set()
        for c in candidates:
            key = normalize_text(c.player_name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(c)
            if len(deduped) >= limit:
                break

        return deduped, ref_role, checked
