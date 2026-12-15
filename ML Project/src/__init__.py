"""Shared evaluation, deep learning, and inference utilities for the Football Scouting ML project."""

from .evaluation import (
    binary_slice_report,
    bootstrap_metric_ci,
    expected_calibration_error,
    find_optimal_threshold,
    save_artifact_bundle,
)

__all__ = [
    "binary_slice_report",
    "bootstrap_metric_ci",
    "expected_calibration_error",
    "find_optimal_threshold",
    "save_artifact_bundle",
]
