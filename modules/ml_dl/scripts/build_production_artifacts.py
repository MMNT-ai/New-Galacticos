"""Reproducible script to train, benchmark, verify, and persist all 3 ML/DL scouting artifacts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import umap
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, QuantileTransformer, normalize
from xgboost import XGBClassifier, XGBRegressor

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from src.dl_models import (
    PLRBreakoutMultiTaskNet,
    PLRMultiTaskRoleNet,
    TacticalMetricAutoencoder,
    seed_everything,
)
from src.evaluation import (
    bootstrap_metric_ci,
    expected_calibration_error,
    find_optimal_threshold,
    save_artifact_bundle,
)
from src.inference import load_artifact_bundle
from src.preprocessing import (
    BASE_STAT_COLS_40,
    INPUT_COLS_41,
    ORDERED_ROLES,
    ROLE_TO_POS,
    SEED,
    USAGE_COLS_2,
    PositionGroupImputer,
    ScoutingFeatureEngineer,
    build_tabular_preprocessor,
    mask_and_renormalize,
)


def _to_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c)).reshape(-1, 1)


def train_tactical_role_classifier(df: pd.DataFrame, artifacts_dir: Path) -> Path:
    """Train & persist Model 1: Hybrid Multi-Task Role Classifier."""
    print("\n=== [1/3] Training Tactical Role Classifier ===")
    t0 = time.perf_counter()
    le_role = LabelEncoder().fit(ORDERED_ROLES)
    classes = le_role.classes_
    y1_all = le_role.transform(df["primary_tactical_role"])
    y2_all = le_role.transform(df["secondary_tactical_role"])
    pos_all = df["position_group"].to_numpy()

    idx_all = np.arange(len(df))
    dev_idx, test_idx = train_test_split(idx_all, test_size=0.15, stratify=y1_all, random_state=SEED)
    df_dev, df_test = df.iloc[dev_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    X_dev_raw, X_test_raw = df_dev[INPUT_COLS_41].copy(), df_test[INPUT_COLS_41].copy()
    y1_dev, y1_test = y1_all[dev_idx], y1_all[test_idx]
    y2_dev, y2_test = y2_all[dev_idx], y2_all[test_idx]
    pos_dev, pos_test = df_dev["position_group"].to_numpy(), df_test["position_group"].to_numpy()

    xgb_device = "cuda" if torch.cuda.is_available() else "cpu"
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(cv5.split(X_dev_raw, y1_dev))

    members = ["PLRMultiTaskRoleNet", "CatBoost", "LightGBM", "XGBoost"]
    oof_p1 = {m: np.zeros((len(df_dev), len(classes)), dtype=np.float64) for m in members}
    oof_p2_plr = np.zeros((len(df_dev), len(classes)), dtype=np.float64)

    for fold_i, (tr_i, va_i) in enumerate(cv_splits, 1):
        prep_tree = build_tabular_preprocessor(scale=False)
        X_tr_tree = prep_tree.fit_transform(X_dev_raw.iloc[tr_i])
        X_va_tree = prep_tree.transform(X_dev_raw.iloc[va_i])

        prep_nn = build_tabular_preprocessor(scale=True)
        X_tr_nn = prep_nn.fit_transform(X_dev_raw.iloc[tr_i])
        X_va_nn = prep_nn.transform(X_dev_raw.iloc[va_i])

        net = PLRMultiTaskRoleNet(
            class_names=classes, role_to_pos=ROLE_TO_POS,
            hidden_dim=256, embed_dim=64, n_blocks=3, dropout=0.22,
            lr=1.5e-3, epochs=80, patience=12, secondary_loss_weight=0.50, seed=SEED + fold_i,
        ).fit(X_tr_nn[:, :-3], y1_dev[tr_i], pos_dev[tr_i], y_secondary=y2_dev[tr_i])
        p1_nn, p2_nn, _ = net.predict_all(X_va_nn[:, :-3], pos_dev[va_i])
        oof_p1["PLRMultiTaskRoleNet"][va_i] = p1_nn
        oof_p2_plr[va_i] = p2_nn
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cat = CatBoostClassifier(iterations=700, depth=6, learning_rate=0.06, l2_leaf_reg=4.0, random_seed=SEED, verbose=0, thread_count=-1).fit(X_tr_tree, y1_dev[tr_i])
        oof_p1["CatBoost"][va_i] = cat.predict_proba(X_va_tree)

        lgbm = lgb.LGBMClassifier(n_estimators=550, learning_rate=0.04, num_leaves=31, min_child_samples=20, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.2, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1).fit(X_tr_tree, y1_dev[tr_i])
        oof_p1["LightGBM"][va_i] = lgbm.predict_proba(X_va_tree)

        xgb = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.04, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.2, reg_lambda=1.5, tree_method="hist", device=xgb_device, eval_metric="mlogloss", random_state=SEED, n_jobs=-1).fit(X_tr_tree, y1_dev[tr_i])
        oof_p1["XGBoost"][va_i] = xgb.predict_proba(X_va_tree)
        print(f"  Fold {fold_i}/5 complete")

    P_stack = [mask_and_renormalize(oof_p1[m], pos_dev, classes) for m in members]
    fold_weights = []
    for tr_i, _ in cv_splits:
        res = minimize(
            lambda w: log_loss(y1_dev[tr_i], np.clip(sum(wi * Pi[tr_i] for wi, Pi in zip(w, P_stack)), 1e-9, 1.0), labels=np.arange(len(classes))),
            x0=np.ones(len(members)) / len(members),
            bounds=[(0.0, 1.0)] * len(members),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        fold_weights.append(res.x / res.x.sum())
    mean_weights = np.mean(fold_weights, axis=0)
    print("  Ensemble weights:", {m: round(float(w), 3) for m, w in zip(members, mean_weights)})

    # Holdout validation on Dev -> Test
    final_prep_tree = build_tabular_preprocessor(scale=False)
    X_dev_tree = final_prep_tree.fit_transform(X_dev_raw)
    X_test_tree = final_prep_tree.transform(X_test_raw)

    final_prep_nn = build_tabular_preprocessor(scale=True)
    X_dev_nn = final_prep_nn.fit_transform(X_dev_raw)
    X_test_nn = final_prep_nn.transform(X_test_raw)

    plr_final = PLRMultiTaskRoleNet(
        class_names=classes, role_to_pos=ROLE_TO_POS,
        hidden_dim=256, embed_dim=64, n_blocks=3, dropout=0.22,
        lr=1.5e-3, epochs=85, patience=14, secondary_loss_weight=0.50, seed=SEED,
    ).fit(X_dev_nn[:, :-3], y1_dev, pos_dev, y_secondary=y2_dev)
    test_plr_p1, test_plr_p2, _ = plr_final.predict_all(X_test_nn[:, :-3], pos_test)
    cat_final = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.06, l2_leaf_reg=4.0, random_seed=SEED, verbose=0, thread_count=-1).fit(X_dev_tree, y1_dev)
    lgb_final = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.04, num_leaves=31, min_child_samples=20, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.2, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1).fit(X_dev_tree, y1_dev)
    xgb_final = XGBClassifier(n_estimators=550, max_depth=5, learning_rate=0.04, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.2, reg_lambda=1.5, tree_method="hist", device=xgb_device, eval_metric="mlogloss", random_state=SEED, n_jobs=-1).fit(X_dev_tree, y1_dev)

    test_p1_list = [
        mask_and_renormalize(test_plr_p1, pos_test, classes),
        mask_and_renormalize(cat_final.predict_proba(X_test_tree), pos_test, classes),
        mask_and_renormalize(lgb_final.predict_proba(X_test_tree), pos_test, classes),
        mask_and_renormalize(xgb_final.predict_proba(X_test_tree), pos_test, classes),
    ]
    test_ens_p1 = sum(w * p for w, p in zip(mean_weights, test_p1_list))
    test_ens_p2 = 0.65 * mask_and_renormalize(test_plr_p2, pos_test, classes) + 0.35 * test_ens_p1
    pred1 = np.argmax(test_ens_p1, axis=1)
    p2_pick = test_ens_p2.copy()
    p2_pick[np.arange(len(pred1)), pred1] = -1.0
    pred2 = np.argmax(p2_pick, axis=1)

    acc_pt, acc_lo, acc_hi = bootstrap_metric_ci(y1_test, pred1, accuracy_score, n_bootstrap=400, seed=SEED)
    top2_pt = float(top_k_accuracy_score(y1_test, test_ens_p1, k=2, labels=np.arange(len(classes))))
    f1_pt, f1_lo, f1_hi = bootstrap_metric_ci(y1_test, pred1, lambda a, b: f1_score(a, b, average="macro"), n_bootstrap=400, seed=SEED)
    sec_pt, sec_lo, sec_hi = bootstrap_metric_ci(y2_test, pred2, accuracy_score, n_bootstrap=400, seed=SEED)
    ll_pt = float(log_loss(y1_test, test_ens_p1, labels=np.arange(len(classes))))
    print(f"  Holdout Top-1 Acc={acc_pt:.4f}, Top-2={top2_pt:.4f}, Sec Match={sec_pt:.4f}, Macro-F1={f1_pt:.4f}, Log-Loss={ll_pt:.4f}")

    # Full OOF + holdout combined probabilities aligned to df.player_id for Style Matching
    oof_ens_dev = sum(w * p for w, p in zip(mean_weights, P_stack))
    full_p1 = np.zeros((len(df), len(classes)), dtype=np.float64)
    full_p1[dev_idx] = oof_ens_dev
    full_p1[test_idx] = test_ens_p1

    payload = {
        "prep_tree": final_prep_tree,
        "prep_nn": final_prep_nn,
        "catboost": cat_final,
        "lightgbm": lgb_final,
        "xgboost": xgb_final,
        "plr_state_dict": {k: v.cpu() for k, v in plr_final.model_.state_dict().items()},
        "plr_config": {
            "n_num": int(X_dev_nn[:, :-3].shape[1]),
            "class_names": list(classes),
            "role_to_pos": ROLE_TO_POS,
            "hidden_dim": plr_final.hidden_dim,
            "embed_dim": plr_final.embed_dim,
            "n_blocks": plr_final.n_blocks,
            "dropout": plr_final.dropout,
        },
        "ensemble_weights": {m: float(w) for m, w in zip(members, mean_weights)},
        "input_columns": INPUT_COLS_41,
        "classes": list(classes),
    }

    save_artifact_bundle(
        artifacts_dir,
        name="tactical_role_classifier",
        model_obj=payload,
        metadata={
            "dataset_rows": int(len(df)),
            "dev_rows": int(len(df_dev)),
            "test_rows": int(len(df_test)),
            "input_columns": INPUT_COLS_41,
            "classes": list(classes),
            "ensemble_weights": {m: float(w) for m, w in zip(members, mean_weights)},
            "holdout_metrics": {
                "top1_acc": round(acc_pt, 4),
                "top1_acc_ci95": [round(acc_lo, 4), round(acc_hi, 4)],
                "top2_acc": round(top2_pt, 4),
                "macro_f1": round(f1_pt, 4),
                "macro_f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
                "secondary_match": round(sec_pt, 4),
                "secondary_match_ci95": [round(sec_lo, 4), round(sec_hi, 4)],
                "log_loss": round(ll_pt, 4),
            },
            "training_seconds": round(time.perf_counter() - t0, 2),
        },
    )

    role_prob_df = pd.DataFrame(full_p1, columns=[f"pred_prob_{c}" for c in classes])
    role_prob_df.insert(0, "player_id", df["player_id"].to_numpy())
    role_prob_path = artifacts_dir / "tactical_role_classifier" / "oof_role_probabilities.csv"
    role_prob_df.to_csv(role_prob_path, index=False)

    loaded, _ = load_artifact_bundle(artifacts_dir, "tactical_role_classifier")
    assert np.allclose(loaded["lightgbm"].predict_proba(loaded["prep_tree"].transform(X_test_raw.iloc[:5])), lgb_final.predict_proba(X_test_tree[:5]), atol=1e-6)
    print(f"  [OK] tactical_role_classifier verified & saved ({time.perf_counter() - t0:.1f}s)")
    return role_prob_path


def train_playing_style_matching(df: pd.DataFrame, artifacts_dir: Path, oof_prob_path: Path) -> None:
    """Train & persist Model 2: Deep Metric Learning + Hellinger Hybrid Style Index."""
    print("\n=== [2/3] Training Playing Style Matching ===")
    t0 = time.perf_counter()
    le_role = LabelEncoder().fit(ORDERED_ROLES)
    y_role_all = le_role.transform(df["primary_tactical_role"])

    # Out-of-sample 80/20 benchmark
    idx_all = np.arange(len(df))
    gal_idx, qry_idx = train_test_split(idx_all, test_size=0.20, stratify=y_role_all, random_state=SEED)

    imp_g = PositionGroupImputer(group_col="position_group", num_cols=BASE_STAT_COLS_40, semantic=True, add_missing_indicators=False)
    fe_g = ScoutingFeatureEngineer(enabled=True)
    df_gal_sem = fe_g.fit_transform(imp_g.fit_transform(df.iloc[gal_idx][INPUT_COLS_41]))
    df_qry_sem = fe_g.transform(imp_g.transform(df.iloc[qry_idx][INPUT_COLS_41]))
    sem_num_cols = [c for c in df_gal_sem.columns if c != "position_group"]

    qt_g = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED)
    G_gauss = np.clip(qt_g.fit_transform(df_gal_sem[sem_num_cols]), -3.5, 3.5).astype(np.float32)
    Q_gauss = np.clip(qt_g.transform(df_qry_sem[sem_num_cols]), -3.5, 3.5).astype(np.float32)

    ohe_g = OneHotEncoder(categories=[["DEF", "MID", "FWD"]], sparse_output=False)
    G_pos = ohe_g.fit_transform(df.iloc[gal_idx][["position_group"]]).astype(np.float32)
    Q_pos = ohe_g.transform(df.iloc[qry_idx][["position_group"]]).astype(np.float32)

    G_in = np.hstack([G_gauss, G_pos * 1.2])
    Q_in = np.hstack([Q_gauss, Q_pos * 1.2])
    metric_bench = TacticalMetricAutoencoder(embed_dim=32, hidden_dim=224, mask_prob=0.15, supcon_weight=0.22, decorr_weight=1.5, lr=1.8e-3, epochs=95, seed=SEED).fit(G_in, role_labels=y_role_all[gal_idx])
    G_m, Q_m = metric_bench.transform(G_in), metric_bench.transform(Q_in)
    del metric_bench

    rp_df = pd.read_csv(oof_prob_path)
    rp_aligned = df[["player_id"]].merge(rp_df, on="player_id", how="left")
    prob_cols = [c for c in rp_df.columns if c.startswith("pred_prob_")]
    R_all = rp_aligned[prob_cols].fillna(0.0).to_numpy(dtype=np.float32)
    R_gal = normalize(np.sqrt(np.clip(R_all[gal_idx], 0.0, 1.0)))
    R_qry = normalize(np.sqrt(np.clip(R_all[qry_idx], 0.0, 1.0)))

    G_hyb = normalize(np.hstack([G_m * 0.80, R_gal * 0.60]))
    Q_hyb = normalize(np.hstack([Q_m * 0.80, R_qry * 0.60]))

    rel_mask = df.iloc[qry_idx]["games_minutes"].to_numpy() >= 900.0
    eval_pos = np.where(rel_mask)[0]
    sims = Q_hyb[eval_pos] @ G_hyb.T
    top5 = np.argpartition(-sims, 5, axis=1)[:, :5]

    pos_gal, pos_qry = df.iloc[gal_idx]["position_group"].to_numpy(), df.iloc[qry_idx]["position_group"].to_numpy()
    r1_gal, r1_qry = df.iloc[gal_idx]["primary_tactical_role"].to_numpy(), df.iloc[qry_idx]["primary_tactical_role"].to_numpy()
    r2_qry = df.iloc[qry_idx]["secondary_tactical_role"].to_numpy()

    same_pos = float(np.mean([np.mean(pos_gal[top5[j]] == pos_qry[idx]) for j, idx in enumerate(eval_pos)]))
    same_role = float(np.mean([np.mean(r1_gal[top5[j]] == r1_qry[idx]) for j, idx in enumerate(eval_pos)]))
    overlap = float(np.mean([np.mean((r1_gal[top5[j]] == r1_qry[idx]) | (r1_gal[top5[j]] == r2_qry[idx])) for j, idx in enumerate(eval_pos)]))
    sil = float(silhouette_score(Q_hyb[eval_pos], r1_qry[eval_pos], metric="cosine"))
    print(f"  OOS Retrieval: Same-Pos@5={same_pos:.4f}, Same-Role@5={same_role:.4f}, Overlap@5={overlap:.4f}, Silhouette={sil:.4f}")

    # Refit production encoders on full clean catalog
    full_imp = PositionGroupImputer(group_col="position_group", num_cols=BASE_STAT_COLS_40, semantic=True, add_missing_indicators=False)
    full_fe = ScoutingFeatureEngineer(enabled=True)
    df_full_sem = full_fe.fit_transform(full_imp.fit_transform(df[INPUT_COLS_41]))

    full_qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED)
    X_full_gauss = np.clip(full_qt.fit_transform(df_full_sem[sem_num_cols]), -3.5, 3.5).astype(np.float32)

    full_ohe = OneHotEncoder(categories=[["DEF", "MID", "FWD"]], sparse_output=False)
    X_full_pos = full_ohe.fit_transform(df[["position_group"]]).astype(np.float32)

    full_dae = TacticalMetricAutoencoder(embed_dim=32, hidden_dim=192, mask_prob=0.15, supcon_weight=0.0, decorr_weight=1.5, lr=2e-3, epochs=90, seed=SEED).fit(X_full_gauss)
    Z_pure_deep = full_dae.transform(X_full_gauss)

    X_full_metric_in = np.hstack([X_full_gauss, X_full_pos * 1.2])
    full_metric_net = TacticalMetricAutoencoder(embed_dim=32, hidden_dim=224, mask_prob=0.15, supcon_weight=0.22, decorr_weight=1.5, lr=1.8e-3, epochs=100, seed=SEED).fit(X_full_metric_in, role_labels=y_role_all)
    Z_metric_full = full_metric_net.transform(X_full_metric_in)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    R_full = normalize(np.sqrt(np.clip(R_all, 0.0, 1.0)))
    Z_tactical_full = normalize(np.hstack([Z_metric_full * 0.80, R_full * 0.60]))

    reducer = umap.UMAP(n_neighbors=25, min_dist=0.18, metric="cosine", random_state=SEED)
    umap_coords = reducer.fit_transform(Z_tactical_full).astype(np.float32)

    catalog_cols = [
        c for c in (
            "player_id", "player_name", "player_age", "position_group",
            "teams_played", "league_name_clean", "league_power_rating",
            "primary_tactical_role", "secondary_tactical_role",
            "games_minutes", "games_rating",
        ) if c in df.columns
    ]

    bundle = {
        "imputer": full_imp,
        "feature_engineer": full_fe,
        "quantile_transformer": full_qt,
        "pos_ohe": full_ohe,
        "style_features": BASE_STAT_COLS_40,
        "sem_num_cols": sem_num_cols,
        "dae_state_dict": {k: v.cpu() for k, v in full_dae.model_.state_dict().items()},
        "dae_config": {"in_dim": int(X_full_gauss.shape[1]), "hidden_dim": full_dae.hidden_dim, "embed_dim": full_dae.embed_dim},
        "metric_state_dict": {k: v.cpu() for k, v in full_metric_net.model_.state_dict().items()},
        "metric_config": {"in_dim": int(X_full_metric_in.shape[1]), "hidden_dim": full_metric_net.hidden_dim, "embed_dim": full_metric_net.embed_dim},
        "player_ids": df["player_id"].to_numpy(),
        "catalog_records": df[catalog_cols].to_dict(orient="records"),
        "Z_tactical_full": Z_tactical_full.astype(np.float32),
        "Z_pure_deep": Z_pure_deep.astype(np.float32),
        "umap_coords": umap_coords,
    }

    save_artifact_bundle(
        artifacts_dir,
        name="playing_style_matching",
        model_obj=bundle,
        metadata={
            "catalog_players": int(len(df)),
            "style_feature_count": len(BASE_STAT_COLS_40),
            "tactical_embedding_dim": int(Z_tactical_full.shape[1]),
            "pure_deep_embedding_dim": int(Z_pure_deep.shape[1]),
            "oos_benchmark": {
                "same_pos_at_5": round(same_pos, 4),
                "same_role_at_5": round(same_role, 4),
                "role_overlap_at_5": round(overlap, 4),
                "silhouette_cosine": round(sil, 4),
            },
            "training_seconds": round(time.perf_counter() - t0, 2),
        },
    )

    loaded, _ = load_artifact_bundle(artifacts_dir, "playing_style_matching")
    assert np.allclose(loaded["Z_tactical_full"][:10], Z_tactical_full[:10], atol=1e-6)
    print(f"  [OK] playing_style_matching verified & saved ({time.perf_counter() - t0:.1f}s)")


def train_u23_breakout_detector(df_raw: pd.DataFrame, artifacts_dir: Path) -> None:
    """Train & persist Model 3: Age-Blind U23 Breakout + xRating Multi-Task Ensemble."""
    print("\n=== [3/3] Training U23 Breakout Detector ===")
    t0 = time.perf_counter()
    df = df_raw[df_raw["games_rating"].notna() & df_raw["player_age"].notna()].copy().reset_index(drop=True)
    train_df = df[df["player_age"] > 23].copy().reset_index(drop=True)
    u23_df = df[df["player_age"] <= 23].copy().reset_index(drop=True)

    senior_q80 = train_df.groupby("position_group")["games_rating"].quantile(0.80).to_dict()
    train_df["is_elite_performer"] = (train_df["games_rating"] >= train_df["position_group"].map(senior_q80)).astype(int)
    u23_df["is_elite_performer"] = (u23_df["games_rating"] >= u23_df["position_group"].map(senior_q80)).astype(int)

    full_stats = BASE_STAT_COLS_40 + USAGE_COLS_2
    full_input_cols = ["position_group"] + full_stats
    impact_only_cols = INPUT_COLS_41

    X_tr_raw, X_u23_raw = train_df[full_input_cols].copy(), u23_df[full_input_cols].copy()
    y_tr_bin = train_df["is_elite_performer"].to_numpy(dtype=np.int64)
    y_tr_reg = train_df["games_rating"].to_numpy(dtype=np.float32)
    pos_tr = train_df["position_group"].to_numpy()
    y_u23_bin = u23_df["is_elite_performer"].to_numpy(dtype=np.int64)
    y_u23_reg = u23_df["games_rating"].to_numpy(dtype=np.float32)
    pos_u23 = u23_df["position_group"].to_numpy()

    xgb_dev = "cuda" if torch.cuda.is_available() else "cpu"
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(cv5.split(X_tr_raw, y_tr_bin))

    members = ["PLRBreakoutMultiTaskNet", "CatBoost", "LightGBM", "XGBoost"]
    oof_cls = {m: np.zeros(len(train_df), dtype=np.float64) for m in members}
    oof_reg = {m: np.zeros(len(train_df), dtype=np.float64) for m in members}

    for fold_i, (tr_i, va_i) in enumerate(cv_splits, 1):
        pt = build_tabular_preprocessor(num_cols=full_stats, scale=False)
        Xt_tr, Xt_va = pt.fit_transform(X_tr_raw.iloc[tr_i]), pt.transform(X_tr_raw.iloc[va_i])
        pn = build_tabular_preprocessor(num_cols=full_stats, scale=True)
        Xn_tr, Xn_va = pn.fit_transform(X_tr_raw.iloc[tr_i]), pn.transform(X_tr_raw.iloc[va_i])

        net = PLRBreakoutMultiTaskNet(hidden_dim=192, n_blocks=3, dropout=0.25, lr=1.2e-3, epochs=75, patience=12, reg_loss_weight=1.2, seed=SEED + fold_i)
        net.fit(Xn_tr[:, :-3], y_tr_bin[tr_i], y_tr_reg[tr_i], pos_tr[tr_i])
        p_va, r_va = net.predict_both(Xn_va[:, :-3], pos_tr[va_i])
        oof_cls["PLRBreakoutMultiTaskNet"][va_i] = p_va
        oof_reg["PLRBreakoutMultiTaskNet"][va_i] = r_va
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cat_c = CatBoostClassifier(iterations=700, depth=5, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=SEED, verbose=0, thread_count=-1).fit(Xt_tr, y_tr_bin[tr_i])
        cat_r = CatBoostRegressor(iterations=700, depth=5, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=SEED, verbose=0, thread_count=-1).fit(Xt_tr, y_tr_reg[tr_i])
        oof_cls["CatBoost"][va_i], oof_reg["CatBoost"][va_i] = cat_c.predict_proba(Xt_va)[:, 1], cat_r.predict(Xt_va)

        lgb_c = lgb.LGBMClassifier(n_estimators=550, learning_rate=0.03, num_leaves=23, min_child_samples=25, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, random_state=SEED, n_jobs=-1, verbose=-1).fit(Xt_tr, y_tr_bin[tr_i])
        lgb_r = lgb.LGBMRegressor(n_estimators=550, learning_rate=0.03, num_leaves=23, min_child_samples=25, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, random_state=SEED, n_jobs=-1, verbose=-1).fit(Xt_tr, y_tr_reg[tr_i])
        oof_cls["LightGBM"][va_i], oof_reg["LightGBM"][va_i] = lgb_c.predict_proba(Xt_va)[:, 1], lgb_r.predict(Xt_va)

        xgb_c = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", device=xgb_dev, eval_metric="logloss", random_state=SEED, n_jobs=-1).fit(Xt_tr, y_tr_bin[tr_i])
        xgb_r = XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", device=xgb_dev, random_state=SEED, n_jobs=-1).fit(Xt_tr, y_tr_reg[tr_i])
        oof_cls["XGBoost"][va_i], oof_reg["XGBoost"][va_i] = xgb_c.predict_proba(Xt_va)[:, 1], xgb_r.predict(Xt_va)
        print(f"  Fold {fold_i}/5 complete")

    P_list = [oof_cls[m] for m in members]
    fold_w = []
    oof_blend_cal = np.zeros(len(train_df), dtype=np.float64)
    oof_blend_raw = np.zeros(len(train_df), dtype=np.float64)
    for tr_i, va_i in cv_splits:
        res = minimize(
            lambda w: brier_score_loss(y_tr_bin[tr_i], np.clip(sum(wi * pi[tr_i] for wi, pi in zip(w, P_list)), 1e-6, 1.0 - 1e-6)),
            x0=np.ones(len(members)) / len(members),
            bounds=[(0.0, 1.0)] * len(members),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        w_opt = res.x / res.x.sum()
        fold_w.append(w_opt)
        tr_b = sum(wi * pi[tr_i] for wi, pi in zip(w_opt, P_list))
        va_b = sum(wi * pi[va_i] for wi, pi in zip(w_opt, P_list))
        oof_blend_raw[va_i] = va_b
        cal = LogisticRegression(C=10.0).fit(_to_logit(tr_b), y_tr_bin[tr_i])
        oof_blend_cal[va_i] = cal.predict_proba(_to_logit(va_b))[:, 1]

    mean_w = np.mean(fold_w, axis=0)
    opt_thresh, _ = find_optimal_threshold(y_tr_bin, oof_blend_cal)

    R_list = [oof_reg[m] for m in members]
    res_reg = minimize(
        lambda w: np.mean((y_tr_reg - sum(wi * ri for wi, ri in zip(w, R_list))) ** 2),
        x0=np.ones(len(members)) / len(members),
        bounds=[(0.0, 1.0)] * len(members),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    reg_w = res_reg.x / res_reg.x.sum()

    # Final Senior fit & unseen U23 evaluation
    final_pt = build_tabular_preprocessor(num_cols=full_stats, scale=False)
    X_tr_tree, X_u23_tree = final_pt.fit_transform(X_tr_raw), final_pt.transform(X_u23_raw)
    final_pn = build_tabular_preprocessor(num_cols=full_stats, scale=True)
    X_tr_nn, X_u23_nn = final_pn.fit_transform(X_tr_raw), final_pn.transform(X_u23_raw)

    plr_f = PLRBreakoutMultiTaskNet(hidden_dim=192, n_blocks=3, dropout=0.25, lr=1.2e-3, epochs=75, patience=12, reg_loss_weight=1.2, seed=SEED)
    plr_f.fit(X_tr_nn[:, :-3], y_tr_bin, y_tr_reg, pos_tr)
    u23_p_plr, u23_r_plr = plr_f.predict_both(X_u23_nn[:, :-3], pos_u23)

    cat_f = CatBoostClassifier(iterations=750, depth=5, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=SEED, verbose=0, thread_count=-1).fit(X_tr_tree, y_tr_bin)
    cat_rf = CatBoostRegressor(iterations=750, depth=5, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=SEED, verbose=0, thread_count=-1).fit(X_tr_tree, y_tr_reg)
    lgb_f = lgb.LGBMClassifier(n_estimators=550, learning_rate=0.03, num_leaves=23, min_child_samples=25, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, random_state=SEED, n_jobs=-1, verbose=-1).fit(X_tr_tree, y_tr_bin)
    lgb_rf = lgb.LGBMRegressor(n_estimators=550, learning_rate=0.03, num_leaves=23, min_child_samples=25, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, random_state=SEED, n_jobs=-1, verbose=-1).fit(X_tr_tree, y_tr_reg)
    xgb_f = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", device=xgb_dev, eval_metric="logloss", random_state=SEED, n_jobs=-1).fit(X_tr_tree, y_tr_bin)
    xgb_rf = XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", device=xgb_dev, random_state=SEED, n_jobs=-1).fit(X_tr_tree, y_tr_reg)

    u23_cls_list = [u23_p_plr, cat_f.predict_proba(X_u23_tree)[:, 1], lgb_f.predict_proba(X_u23_tree)[:, 1], xgb_f.predict_proba(X_u23_tree)[:, 1]]
    u23_blend_raw = sum(w * p for w, p in zip(mean_w, u23_cls_list))
    final_calibrator = LogisticRegression(C=10.0).fit(_to_logit(oof_blend_raw), y_tr_bin)
    u23_blend_cal = final_calibrator.predict_proba(_to_logit(u23_blend_raw))[:, 1]
    u23_reg_list = [u23_r_plr, cat_rf.predict(X_u23_tree), lgb_rf.predict(X_u23_tree), xgb_rf.predict(X_u23_tree)]
    u23_xrating = sum(w * r for w, r in zip(reg_w, u23_reg_list))

    # Usage-blind per-90 model for super-subs & partial highlight video clips
    impact_prep = build_tabular_preprocessor(num_cols=BASE_STAT_COLS_40, scale=False)
    X_tr_imp = impact_prep.fit_transform(train_df[impact_only_cols])
    X_u23_imp = impact_prep.transform(u23_df[impact_only_cols])
    cat_impact = CatBoostClassifier(iterations=650, depth=5, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=SEED, verbose=0, thread_count=-1).fit(X_tr_imp, y_tr_bin)
    lgb_impact = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=23, random_state=SEED, n_jobs=-1, verbose=-1).fit(X_tr_imp, y_tr_bin)
    u23_imp_prob = 0.5 * cat_impact.predict_proba(X_u23_imp)[:, 1] + 0.5 * lgb_impact.predict_proba(X_u23_imp)[:, 1]

    roc_pt, roc_lo, roc_hi = bootstrap_metric_ci(y_u23_bin, u23_blend_cal, roc_auc_score, n_bootstrap=400, seed=SEED)
    pr_pt, pr_lo, pr_hi = bootstrap_metric_ci(y_u23_bin, u23_blend_cal, average_precision_score, n_bootstrap=400, seed=SEED)
    f1_pt, f1_lo, f1_hi = bootstrap_metric_ci(y_u23_bin, (u23_blend_cal >= opt_thresh).astype(int), f1_score, n_bootstrap=400, seed=SEED)
    brier_pt = float(brier_score_loss(y_u23_bin, u23_blend_cal))
    ece_pt = float(expected_calibration_error(y_u23_bin, u23_blend_cal))
    rmse_pt = float(root_mean_squared_error(y_u23_reg, u23_xrating))
    r2_pt = float(r2_score(y_u23_reg, u23_xrating))
    imp_roc = float(roc_auc_score(y_u23_bin, u23_imp_prob))
    print(f"  Unseen U23 ROC-AUC={roc_pt:.4f}, PR-AUC={pr_pt:.4f}, xRating RMSE={rmse_pt:.4f}, R2={r2_pt:.4f}, UsageBlind ROC={imp_roc:.4f}")

    # Store LightGBM impact feature importances for transparent explanations
    imp_feat_names = impact_prep.named_steps["enc"].feature_names_
    imp_importances = sorted(
        zip(imp_feat_names, lgb_impact.feature_importances_),
        key=lambda x: -x[1],
    )[:15]

    u23_bundle = {
        "prep_tree": final_pt,
        "prep_nn": final_pn,
        "cat_cls": cat_f,
        "lgb_cls": lgb_f,
        "xgb_cls": xgb_f,
        "cat_reg": cat_rf,
        "lgb_reg": lgb_rf,
        "xgb_reg": xgb_rf,
        "plr_state_dict": {k: v.cpu() for k, v in plr_f.model_.state_dict().items()},
        "plr_config": {
            "n_num": int(X_tr_nn[:, :-3].shape[1]),
            "hidden_dim": plr_f.hidden_dim,
            "n_blocks": plr_f.n_blocks,
            "dropout": plr_f.dropout,
            "y_reg_mean": plr_f.y_reg_mean_,
            "y_reg_std": plr_f.y_reg_std_,
        },
        "calibrator": final_calibrator,
        "ensemble_weights": {m: float(w) for m, w in zip(members, mean_w)},
        "reg_weights": {m: float(w) for m, w in zip(members, reg_w)},
        "impact_prep": impact_prep,
        "cat_impact": cat_impact,
        "lgb_impact": lgb_impact,
        "top_impact_drivers": [{"feature": f, "importance": int(v)} for f, v in imp_importances],
        "senior_q80_cutoffs": {str(k): float(v) for k, v in senior_q80.items()},
        "optimal_threshold": float(opt_thresh),
        "input_columns": full_input_cols,
        "impact_input_columns": impact_only_cols,
    }

    save_artifact_bundle(
        artifacts_dir,
        name="u23_breakout_detector",
        model_obj=u23_bundle,
        metadata={
            "senior_train_rows": int(len(train_df)),
            "u23_test_rows": int(len(u23_df)),
            "senior_q80_cutoffs": {str(k): round(float(v), 3) for k, v in senior_q80.items()},
            "optimal_threshold": round(float(opt_thresh), 4),
            "ensemble_weights": {m: round(float(w), 4) for m, w in zip(members, mean_w)},
            "reg_weights": {m: round(float(w), 4) for m, w in zip(members, reg_w)},
            "u23_holdout_metrics": {
                "roc_auc": round(roc_pt, 4),
                "roc_auc_ci95": [round(roc_lo, 4), round(roc_hi, 4)],
                "pr_auc": round(pr_pt, 4),
                "pr_auc_ci95": [round(pr_lo, 4), round(pr_hi, 4)],
                "f1_opt_thresh": round(f1_pt, 4),
                "f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
                "brier": round(brier_pt, 4),
                "ece": round(ece_pt, 4),
                "xrating_rmse": round(rmse_pt, 4),
                "xrating_mae": round(float(mean_absolute_error(y_u23_reg, u23_xrating)), 4),
                "xrating_r2": round(r2_pt, 4),
                "usage_blind_roc_auc": round(imp_roc, 4),
            },
            "training_seconds": round(time.perf_counter() - t0, 2),
        },
    )

    loaded_u23, _ = load_artifact_bundle(artifacts_dir, "u23_breakout_detector")
    assert np.allclose(
        loaded_u23["lgb_cls"].predict_proba(loaded_u23["prep_tree"].transform(X_u23_raw.iloc[:5]))[:, 1],
        u23_cls_list[2][:5],
        atol=1e-6,
    )
    print(f"  [OK] u23_breakout_detector verified & saved ({time.perf_counter() - t0:.1f}s)")


def main() -> None:
    seed_everything(SEED)
    clean_csv = ML_DIR / "Data" / "master_players_outfield_clean.csv"
    artifacts_dir = ML_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(clean_csv, low_memory=False)
    print(f"Loaded {len(df):,} clean outfielders from {clean_csv}")
    oof_prob_path = train_tactical_role_classifier(df, artifacts_dir)
    train_playing_style_matching(df, artifacts_dir, oof_prob_path)
    train_u23_breakout_detector(df, artifacts_dir)
    print("\nAll 3 scouting artifacts built and verified cleanly.")


if __name__ == "__main__":
    main()
