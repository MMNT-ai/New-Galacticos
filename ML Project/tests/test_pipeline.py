"""Smoke & leakage-safety tests for the Football Scouting ML src/ package."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from src.data import build_clean_outfield_dataset, lookup_player, resolve_paths
from src.preprocessing import (
    FrameEncoder,
    PositionGroupImputer,
    ScoutingFeatureEngineer,
    STAT_FEATURES_CORE,
    WithinPositionQuantileTransformer,
)
from src.evaluation import bootstrap_metric_ci, expected_calibration_error, find_optimal_threshold


def run_all_tests() -> None:
    paths = resolve_paths()
    df, audit = build_clean_outfield_dataset()

    # 1. Data hygiene assertions
    assert len(df) >= 8000, f"Expected full 8,697-player dataset, got {len(df)}"
    assert df["player_id"].is_unique, "Duplicate player_id found!"
    assert df["age_exact"].dropna().between(15, 50).all(), "Corrupted age_exact slipped through!"
    assert df["player_age"].dropna().between(15, 50).all(), "Corrupted player_age slipped through!"
    assert (df["non_penalty_conversion_pct"].dropna() <= 100.0).all(), "Impossible >100% conversion!"
    assert (df["dribble_success_pct"].dropna() <= 100.0).all(), "Impossible >100% dribble success!"
    assert df["league_power_rating"].notna().all(), "Unmapped league_power_rating found!"

    # 2. Safe disambiguated player lookup (Jude vs Jobe Bellingham)
    jude = lookup_player(df, "J. Bellingham", team="Real Madrid")
    jobe = lookup_player(df, "J. Bellingham", team="Sunderland")
    assert jude["player_id"] != jobe["player_id"], "Failed to separate Jude and Jobe Bellingham!"

    # 3. Leakage-free preprocessing parity (fit on train slice only, transform on unseen slice)
    cols = ["position_group"] + STAT_FEATURES_CORE
    train_sub = df.iloc[:1000][cols].copy()
    val_sub = df.iloc[1000:1200][cols].copy()

    imp = PositionGroupImputer(group_col="position_group", num_cols=STAT_FEATURES_CORE, semantic=True)
    fe = ScoutingFeatureEngineer(enabled=True)
    qt = WithinPositionQuantileTransformer(group_col="position_group", append=True)
    enc = FrameEncoder(group_col="position_group", scale_numeric=True)

    X_tr = enc.fit_transform(qt.fit_transform(fe.fit_transform(imp.fit_transform(train_sub))))
    X_va = enc.transform(qt.transform(fe.transform(imp.transform(val_sub))))

    assert X_tr.shape[1] == X_va.shape[1], "Train/val feature count mismatch!"
    assert not np.isnan(X_tr).any() and not np.isnan(X_va).any(), "NaNs remained after imputation!"
    assert not np.isinf(X_tr).any() and not np.isinf(X_va).any(), "Infs found after transformation!"

    # 4. Evaluation helpers sanity check
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=200)
    y_prob = np.clip(0.2 + 0.6 * y_true + rng.normal(0, 0.15, size=200), 0.01, 0.99)
    t_opt, f1_opt = find_optimal_threshold(y_true, y_prob)
    ece = expected_calibration_error(y_true, y_prob)
    pt, lo, hi = bootstrap_metric_ci(y_true, (y_prob >= t_opt).astype(int), lambda a, b: float((a == b).mean()), n_bootstrap=100)
    assert 0.0 <= t_opt <= 1.0 and 0.0 <= f1_opt <= 1.0
    assert 0.0 <= ece <= 1.0
    assert lo <= pt <= hi

    print(f"ALL TESTS PASSED | Clean rows={len(df):,} | Encoded features={X_tr.shape[1]} | Audit fixes={audit['impossible_pct_sanitized_to_nan']}")


if __name__ == "__main__":
    run_all_tests()
