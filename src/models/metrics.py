"""Shared evaluation helpers for both models (step 3 & 4)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


def classification_report_dict(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[Any]
) -> dict[str, Any]:
    """Accuracy + macro-F1 + per-class + confusion matrix."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(labels),
    }


def regression_report_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE + MAE + R2 for yield prediction."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
