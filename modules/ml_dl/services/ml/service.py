"""Core MLScoutingService loading persisted bundles and running Models 1–3 inference."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import normalize

from backend.app.core.config import settings
from backend.app.schemas.api import (
    AllModelsReport, BreakoutOutput, DecisionOutput, RoleProbabilityItem,
    StyleMatchingOutput, StyleTwinItem, TacticalRoleOutput,
)
from .decision import DecisionMixin
from .helpers import _predict_single_gbdt_prob, _predict_single_gbdt_reg, _to_logit
from .similarity import SimilarityMixin

if str(settings.ml_dir) not in sys.path:
    sys.path.insert(0, str(settings.ml_dir))
from src.dl_models import _BreakoutMultiTaskArch, _MetricAutoencoderArch, _MultiTaskRoleArchitecture  # noqa: E402
from src.inference import load_artifact_bundle  # noqa: E402
from src.preprocessing import INPUT_COLS_41, ROLE_TO_POS, USAGE_COLS_2, mask_and_renormalize, normalize_text  # noqa: E402


class MLScoutingService(DecisionMixin, SimilarityMixin):
    """Loads persisted ML/DL bundles once and executes reproducible multi-model inference on CPU."""

    def __init__(self, artifacts_dir: Path | None = None):
        self.artifacts_dir = artifacts_dir or settings.ml_artifacts_dir
        self.loaded = False
        self.load_error: Optional[str] = None
        self.role_bundle: dict[str, Any] = {}
        self.role_meta: dict[str, Any] = {}
        self.style_bundle: dict[str, Any] = {}
        self.style_meta: dict[str, Any] = {}
        self.u23_bundle: dict[str, Any] = {}
        self.u23_meta: dict[str, Any] = {}
        self.plr_role_arch: _MultiTaskRoleArchitecture | None = None
        self.dae_arch: _MetricAutoencoderArch | None = None
        self.metric_arch: _MetricAutoencoderArch | None = None
        self.plr_u23_arch: _BreakoutMultiTaskArch | None = None
        self.pos_to_id = {"DEF": 0, "MID": 1, "FWD": 2}
        self._nextgen_style_cache: Optional[dict[str, Any]] = None

    def ensure_loaded(self) -> None:
        if not self.loaded and not self.try_load():
            raise RuntimeError(self.load_error or "ML scouting artifacts failed to load.")

    def try_load(self) -> bool:
        try:
            self.role_bundle, self.role_meta = load_artifact_bundle(self.artifacts_dir, "tactical_role_classifier")
            self.style_bundle, self.style_meta = load_artifact_bundle(self.artifacts_dir, "playing_style_matching")
            self.u23_bundle, self.u23_meta = load_artifact_bundle(self.artifacts_dir, "u23_breakout_detector")

            # Reconstruct CPU PyTorch inference graphs safely (0 MB GPU contention with CV worker)
            rc = self.role_bundle["plr_config"]
            self.plr_role_arch = _MultiTaskRoleArchitecture(
                n_num=rc["n_num"],
                n_classes=len(rc["class_names"]),
                hidden_dim=rc["hidden_dim"],
                embed_dim=rc["embed_dim"],
                n_blocks=rc["n_blocks"],
                dropout=rc["dropout"],
            )
            self.plr_role_arch.load_state_dict(self.role_bundle["plr_state_dict"])
            self.plr_role_arch.eval()

            dc = self.style_bundle["dae_config"]
            self.dae_arch = _MetricAutoencoderArch(
                in_dim=dc["in_dim"], hidden_dim=dc["hidden_dim"], embed_dim=dc["embed_dim"]
            )
            self.dae_arch.load_state_dict(self.style_bundle["dae_state_dict"])
            self.dae_arch.eval()

            mc = self.style_bundle["metric_config"]
            self.metric_arch = _MetricAutoencoderArch(
                in_dim=mc["in_dim"], hidden_dim=mc["hidden_dim"], embed_dim=mc["embed_dim"]
            )
            self.metric_arch.load_state_dict(self.style_bundle["metric_state_dict"])
            self.metric_arch.eval()

            uc = self.u23_bundle["plr_config"]
            self.plr_u23_arch = _BreakoutMultiTaskArch(
                n_num=uc["n_num"],
                hidden_dim=uc["hidden_dim"],
                n_blocks=uc["n_blocks"],
                dropout=uc["dropout"],
            )
            self.plr_u23_arch.load_state_dict(self.u23_bundle["plr_state_dict"])
            self.plr_u23_arch.eval()

            self.loaded = True
            self.load_error = None
            return True
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)
            return False

    def gallery_info(self) -> tuple[int, int]:
        if not self.loaded:
            return 0, 0
        recs = self.style_bundle.get("catalog_records", [])
        leagues = len({r.get("league_name_clean") for r in recs if r.get("league_name_clean")})
        return len(recs), leagues

    def predict_all(
        self,
        ml_row_41: dict[str, Optional[float | str]],
        *,
        player_name: str,
        age: float,
        league_power_rating: float,
        usage_cols: Optional[dict[str, Optional[float]]] = None,
        sample_minutes: Optional[float] = None,
        is_video_sample: bool = False,
        calibrated_cv_telemetry: Optional[dict[str, float]] = None,
        uncalibrated_video: bool = False,
        exclude_catalog_name: Optional[str] = None,
    ) -> AllModelsReport:
        if not self.loaded and not self.try_load():
            raise RuntimeError(f"ML artifacts not loaded: {self.load_error}")

        pos = str(ml_row_41["position_group"])
        df_41 = pd.DataFrame([{k: (np.nan if ml_row_41.get(k) is None else ml_row_41[k]) for k in INPUT_COLS_41}], columns=INPUT_COLS_41)
        pos_arr = np.array([pos], dtype=object)
        pos_id_t = torch.tensor([self.pos_to_id[pos]], dtype=torch.long)

        # ------------------------------------------------------------------
        # Model 1: Tactical Role Classifier
        # ------------------------------------------------------------------
        classes = np.asarray(self.role_bundle["classes"])
        X_tree = self.role_bundle["prep_tree"].transform(df_41)
        X_nn = self.role_bundle["prep_nn"].transform(df_41)
        with torch.no_grad():
            l1, l2, _ = self.plr_role_arch(torch.from_numpy(X_nn[:, :-3]), pos_id_t)  # type: ignore[misc]
            vmask = torch.tensor([ROLE_TO_POS[c] == pos for c in classes], dtype=torch.bool).unsqueeze(0)
            p1_plr = torch.softmax(l1.masked_fill(~vmask, -1e9), dim=-1).numpy()
            top1 = torch.argmax(torch.from_numpy(p1_plr), dim=-1)
            sec_mask = vmask.clone()
            sec_mask[0, int(top1[0])] = False
            p2_plr = torch.softmax(l2.masked_fill(~sec_mask, -1e9), dim=-1).numpy()

        p1_cat = mask_and_renormalize(_predict_single_gbdt_prob(self.role_bundle["catboost"], X_tree), pos_arr, classes)
        p1_lgb = mask_and_renormalize(_predict_single_gbdt_prob(self.role_bundle["lightgbm"], X_tree), pos_arr, classes)
        p1_xgb = mask_and_renormalize(_predict_single_gbdt_prob(self.role_bundle["xgboost"], X_tree), pos_arr, classes)
        p1_plr_clean = mask_and_renormalize(p1_plr, pos_arr, classes)

        weights = self.role_bundle["ensemble_weights"]
        p1_map = {
            "PLRMultiTaskRoleNet": p1_plr_clean,
            "CatBoost": p1_cat,
            "LightGBM": p1_lgb,
            "XGBoost": p1_xgb,
        }
        ens_p1 = sum(weights.get(k, 0.25) * v for k, v in p1_map.items())[0]
        ens_p1 = ens_p1 / max(ens_p1.sum(), 1e-9)
        ens_p2 = (0.65 * mask_and_renormalize(p2_plr, pos_arr, classes)[0]) + (0.35 * ens_p1)

        valid_idx = [i for i in np.argsort(-ens_p1) if ROLE_TO_POS[classes[i]] == pos]
        r1 = valid_idx[0]
        sec_idx = [i for i in np.argsort(-ens_p2) if ROLE_TO_POS[classes[i]] == pos and i != r1]
        r2 = sec_idx[0]
        r3 = sec_idx[1] if len(sec_idx) > 1 else valid_idx[-1]

        role_probs = [
            RoleProbabilityItem(
                role=str(classes[i]),
                probability_pct=round(float(ens_p1[i]) * 100.0, 1),
                position_group=ROLE_TO_POS[str(classes[i])],
            )
            for i in valid_idx
        ]
        sec_role_probs = [
            RoleProbabilityItem(
                role=str(classes[i]),
                probability_pct=round(float(ens_p2[i]) * 100.0, 1),
                position_group=ROLE_TO_POS[str(classes[i])],
            )
            for i in sec_idx
        ]
        primary_pct = role_probs[0].probability_pct if role_probs else round(float(ens_p1[r1]) * 100.0, 1)
        sec_pct = sec_role_probs[0].probability_pct if sec_role_probs else round(float(ens_p2[r2]) * 100.0, 1)
        third_pct = sec_role_probs[1].probability_pct if len(sec_role_probs) > 1 else round(float(ens_p2[r3]) * 100.0, 1)
        member_picks = {name: str(classes[int(np.argmax(arr[0]))]) for name, arr in p1_map.items()}
        role_out = TacticalRoleOutput(
            primary_role=str(classes[r1]),
            primary_prob_pct=primary_pct,
            secondary_role=str(classes[r2]),
            secondary_prob_pct=sec_pct,
            third_role=str(classes[r3]),
            third_prob_pct=third_pct,
            position_group=pos,  # type: ignore[arg-type]
            role_probabilities=role_probs,
            secondary_role_probabilities=sec_role_probs,
            member_predictions=member_picks,
            interpretation=(
                f"Estimated primary profile `{classes[r1]}` ({primary_pct:.1f}%) within the {pos} taxonomy; "
                f"Secondary Adaptability Head identifies `{classes[r2]}` as the strongest alternative tactical role."
            ),
        )

        # ------------------------------------------------------------------
        # Model 2: Playing Style Matching
        # ------------------------------------------------------------------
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
        z_pure_vec = z_pure_q[0]

        records = sb["catalog_records"]
        Z_tac_cat = sb["Z_tactical_full"]
        Z_pure_cat = sb["Z_pure_deep"]
        umap_cat = sb.get("umap_coords")

        q_name_norm = normalize_text(exclude_catalog_name or player_name)

        def _top_twins(q_vec: np.ndarray, mat: np.ndarray, same_pos: bool) -> tuple[list[StyleTwinItem], list[int]]:
            cos_all = mat @ q_vec
            order = np.argsort(-cos_all)
            chosen_idx: list[int] = []
            items: list[StyleTwinItem] = []
            for idx in order:
                rec = records[int(idx)]
                if same_pos and rec.get("position_group") != pos:
                    continue
                if not same_pos and rec.get("position_group") == pos:
                    continue
                if q_name_norm and normalize_text(rec.get("player_name", "")) == q_name_norm:
                    continue
                chosen_idx.append(int(idx))
                sim_pct = round(float(np.clip((cos_all[int(idx)] + 1.0) / 2.0 * 100.0, 0.0, 100.0)), 1)
                items.append(
                    StyleTwinItem(
                        player_id=int(rec["player_id"]),
                        player_name=str(rec["player_name"]),
                        player_age=float(rec["player_age"]) if rec.get("player_age") is not None and not pd.isna(rec.get("player_age")) else None,
                        position_group=str(rec["position_group"]),
                        teams_played=str(rec.get("teams_played", "Unknown")),
                        league_name_clean=str(rec.get("league_name_clean", "Unknown")),
                        primary_tactical_role=str(rec.get("primary_tactical_role", "Unknown")),
                        cosine_similarity_score=sim_pct,
                        games_rating=round(float(rec["games_rating"]), 2) if rec.get("games_rating") is not None and not pd.isna(rec.get("games_rating")) else None,
                    )
                )
                if len(items) >= 5:
                    break
            return items, chosen_idx

        tactical_twins, top_idx = _top_twins(z_tactical_q, Z_tac_cat, same_pos=True)
        cross_twins, _ = _top_twins(z_pure_vec, Z_pure_cat, same_pos=False)

        umap_xy = None
        if umap_cat is not None and top_idx:
            pts = umap_cat[top_idx]
            umap_xy = [round(float(pts[:, 0].mean()), 3), round(float(pts[:, 1].mean()), 3)]

        style_out = StyleMatchingOutput(
            similarity_metric_definition="Normalized Hybrid 43-D Cosine Similarity ((cos + 1)/2 * 100) combining Barlow-Decorrelated 32-D Metric Autoencoder + Hellinger Role Posteriors; measures statistical footprint similarity, not overall quality equivalence.",
            tactical_twins=tactical_twins,
            cross_position_twins=cross_twins,
            query_umap_xy=umap_xy,
        )

        # ------------------------------------------------------------------
        # Model 3: Age-Blind U23 Breakout + xRating
        # ------------------------------------------------------------------
        ub = self.u23_bundle
        usage_map = usage_cols or {}
        full_row = dict(ml_row_41)
        for ucol in USAGE_COLS_2:
            val = usage_map.get(ucol)
            full_row[ucol] = np.nan if val is None else float(val)
        df_u23_full = pd.DataFrame([full_row], columns=ub["input_columns"])
        for c in df_u23_full.columns:
            if c != "position_group":
                df_u23_full[c] = pd.to_numeric(df_u23_full[c], errors="coerce")

        X_u_tree = ub["prep_tree"].transform(df_u23_full)
        X_u_nn = ub["prep_nn"].transform(df_u23_full)
        with torch.no_grad():
            logit_u, r_norm_u = self.plr_u23_arch(torch.from_numpy(X_u_nn[:, :-3]), pos_id_t)  # type: ignore[misc]
            p_plr_u = float(torch.sigmoid(logit_u)[0].item())
            r_plr_u = float(r_norm_u[0].item()) * float(ub["plr_config"]["y_reg_std"]) + float(ub["plr_config"]["y_reg_mean"])

        cls_probs = {
            "PLRBreakoutMultiTaskNet": p_plr_u,
            "CatBoost": float(ub["cat_cls"].predict_proba(X_u_tree)[0, 1]),
            "LightGBM": float(ub["lgb_cls"].predict_proba(X_u_tree)[0, 1]),
            "XGBoost": float(_predict_single_gbdt_prob(ub["xgb_cls"], X_u_tree)[0, 1]),
        }
        w_cls = ub["ensemble_weights"]
        raw_blend_p = sum(w_cls.get(k, 0.25) * v for k, v in cls_probs.items())
        cal_prob = float(ub["calibrator"].predict_proba(_to_logit(np.array([raw_blend_p])))[0, 1])

        reg_preds = {
            "PLRBreakoutMultiTaskNet": r_plr_u,
            "CatBoost": float(ub["cat_reg"].predict(X_u_tree)[0]),
            "LightGBM": float(ub["lgb_reg"].predict(X_u_tree)[0]),
            "XGBoost": _predict_single_gbdt_reg(ub["xgb_reg"], X_u_tree),
        }
        w_reg = ub["reg_weights"]
        x_rating = float(sum(w_reg.get(k, 0.25) * v for k, v in reg_preds.items()))
        x_rating = round(min(10.0, max(4.0, x_rating)), 2)

        # Usage-blind Per-90 model
        df_imp = df_41[ub["impact_input_columns"]]
        X_imp = ub["impact_prep"].transform(df_imp)
        imp_prob = 0.5 * float(ub["cat_impact"].predict_proba(X_imp)[0, 1]) + 0.5 * float(ub["lgb_impact"].predict_proba(X_imp)[0, 1])

        # Use Usage-Blind when analyzing partial/highlight video clips (no full-season start rate)
        effective_prob = imp_prob if is_video_sample else cal_prob
        power_adj = min(100.0, max(0.0, effective_prob * (float(league_power_rating) / 95.0) * 100.0))
        q80_cut = float(ub["senior_q80_cutoffs"].get(pos, 7.08))
        opt_thresh = float(ub.get("optimal_threshold", 0.425)) * 100.0

        cohort_note = (
            "Age <= 23 prospect cohort: model trained strictly on Senior performers (Age > 23) and evaluated zero-shot against Senior q80 elite thresholds."
            if age <= 23.0
            else f"Age {age:.0f} > 23: score represents an age-blind Senior-elite benchmark (Senior {pos} q80 cutoff = {q80_cut:.2f}) rather than an under-23 youth forecast."
        )
        if is_video_sample:
            cohort_note += " Highlight/short video clip uses Usage-Blind Per-90 scoring to avoid seasonal starter bias."

        drivers = [
            d["feature"].replace("_pos_q", " (Within-Pos Rank)").replace("fe_", "Engineered: ")
            for d in ub.get("top_impact_drivers", [])[:5]
        ]

        breakout_out = BreakoutOutput(
            breakout_prob_pct=round(cal_prob * 100.0, 1),
            power_adjusted_score=round(power_adj, 1),
            x_rating=x_rating,
            usage_blind_prob_pct=round(imp_prob * 100.0, 1),
            senior_q80_cutoff=round(q80_cut, 3),
            optimal_threshold_pct=round(opt_thresh, 1),
            cohort_note=cohort_note,
            top_drivers=drivers,
        )

        # ------------------------------------------------------------------
        # Decision Engine (Explainable Decision Support)
        # ------------------------------------------------------------------
        decision_out = self._compute_decision(
            ml_row_41=ml_row_41,
            role_out=role_out,
            breakout_out=breakout_out,
            age=age,
            league_power_rating=league_power_rating,
            sample_minutes=sample_minutes,
            is_video_sample=is_video_sample,
            calibrated_cv_telemetry=calibrated_cv_telemetry,
            uncalibrated_video=uncalibrated_video,
        )

        return AllModelsReport(
            tactical_role=role_out,
            style_matching=style_out,
            u23_breakout=breakout_out,
            decision=decision_out,
        )
