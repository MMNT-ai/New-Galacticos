"""Evaluation utilities: bootstrap CIs, calibration, threshold tuning, slice diagnostics, and artifact saving."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_low, ci_high) via paired nonparametric bootstrap."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    point = float(metric_fn(y_true, y_pred))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            scores.append(float(metric_fn(y_true[idx], y_pred[idx])))
        except ValueError:
            continue

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(scores, [alpha, 1.0 - alpha])
    return point, float(lo), float(hi)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute binary Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if b < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 1.0) -> tuple[float, float]:
    """Select the probability threshold maximizing F-beta on validation/OOF predictions only."""
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    denom = (beta**2) * prec[:-1] + rec[:-1]
    f_beta = np.where(denom > 0, (1.0 + beta**2) * prec[:-1] * rec[:-1] / denom, 0.0)
    best_i = int(np.argmax(f_beta))
    return float(thresh[best_i]), float(f_beta[best_i])


def binary_slice_report(
    df: pd.DataFrame,
    slice_col: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Evaluate ROC-AUC, PR-AUC, F1, Brier, and ECE across subgroups."""
    rows = []
    for val, idx in df.groupby(slice_col).groups.items():
        pos = df.index.get_indexer(idx)
        yt = y_true[pos]
        yp = y_prob[pos]
        if len(yt) < 15 or len(np.unique(yt)) < 2:
            continue
        rows.append({
            slice_col: val,
            "n": int(len(yt)),
            "positive_rate": float(yt.mean()),
            "roc_auc": float(roc_auc_score(yt, yp)),
            "pr_auc": float(average_precision_score(yt, yp)),
            "f1": float(f1_score(yt, (yp >= threshold).astype(int))),
            "brier": float(brier_score_loss(yt, yp)),
            "ece": expected_calibration_error(yt, yp),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def save_artifact_bundle(
    artifacts_dir: Path,
    name: str,
    model_obj: Any,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Persist trained model/pipeline alongside JSON metadata for reproducible inference."""
    target_dir = artifacts_dir / name
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / "model.joblib"
    meta_path = target_dir / "metadata.json"

    joblib.dump(model_obj, model_path, compress=3)
    meta_payload = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        **metadata,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return model_path, meta_path
