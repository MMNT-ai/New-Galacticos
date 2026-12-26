"""Low-level logit and CPU-safe GBDT single-row prediction helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


def _to_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c)).reshape(-1, 1)


def _predict_single_gbdt_prob(model: Any, X_row: np.ndarray) -> np.ndarray:
    # Ensure XGBoost does not complain about CPU input vs CUDA booster during lightweight inference
    try:
        if hasattr(model, "set_params") and "device" in model.get_params():
            model.set_params(device="cpu")
    except Exception:
        pass
    return np.asarray(model.predict_proba(X_row), dtype=np.float64)


def _predict_single_gbdt_reg(model: Any, X_row: np.ndarray) -> float:
    try:
        if hasattr(model, "set_params") and "device" in model.get_params():
            model.set_params(device="cpu")
    except Exception:
        pass
    return float(model.predict(X_row)[0])
