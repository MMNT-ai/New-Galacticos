"""Lightweight inference utilities for loading saved scouting models and validating inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def load_artifact_bundle(artifacts_dir: Path, name: str) -> tuple[Any, dict[str, Any]]:
    """Load a persisted model/pipeline and its JSON metadata."""
    target_dir = artifacts_dir / name
    model = joblib.load(target_dir / "model.joblib")
    meta = json.loads((target_dir / "metadata.json").read_text(encoding="utf-8"))
    return model, meta


def validate_input_schema(df: pd.DataFrame, required_columns: list[str]) -> pd.DataFrame:
    """Ensure required columns exist and return an ordered copy."""
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")
    return df[required_columns].copy()


def format_tactical_role_predictions(
    df_meta: pd.DataFrame,
    primary_proba: np.ndarray,
    secondary_proba: np.ndarray | None,
    class_names: list[str] | np.ndarray,
    role_to_pos: dict[str, str],
) -> pd.DataFrame:
    """Turn model probabilities into human-readable Primary, Secondary, and 3rd tactical role picks."""
    class_names = np.asarray(class_names)
    rows = []
    for i in range(len(df_meta)):
        row = df_meta.iloc[i]
        p_grp = row["position_group"]
        p1 = primary_proba[i]
        valid = [idx for idx in np.argsort(-p1) if role_to_pos[class_names[idx]] == p_grp]

        r1 = valid[0]
        if secondary_proba is not None:
            p2 = secondary_proba[i]
            valid_sec = [idx for idx in np.argsort(-p2) if role_to_pos[class_names[idx]] == p_grp and idx != r1]
            r2 = valid_sec[0]
            r2_prob = float(p2[r2])
            r3 = valid_sec[1] if len(valid_sec) > 1 else valid[-1]
            r3_prob = float(p2[r3]) if len(valid_sec) > 1 else float(p1[r3])
        else:
            r2 = valid[1]
            r2_prob = float(p1[r2])
            r3 = valid[2] if len(valid) > 2 else valid[1]
            r3_prob = float(p1[r3])

        rows.append({
            "player_id": int(row["player_id"]),
            "player_name": row["player_name"],
            "teams_played": row.get("teams_played", ""),
            "position_group": p_grp,
            "true_primary_role": row.get("primary_tactical_role", ""),
            "true_secondary_role": row.get("secondary_tactical_role", ""),
            "pred_primary_role": str(class_names[r1]),
            "pred_primary_prob%": round(float(p1[r1]) * 100.0, 1),
            "pred_secondary_role": str(class_names[r2]),
            "pred_secondary_prob%": round(r2_prob * 100.0, 1),
            "pred_third_role": str(class_names[r3]),
            "pred_third_prob%": round(r3_prob * 100.0, 1),
        })
    return pd.DataFrame(rows)
