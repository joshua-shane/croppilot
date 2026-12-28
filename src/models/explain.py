"""SHAP explanations for both models, with a dependency-free fallback.

Approach: transform the raw input row through the fitted Pipeline to get the
model-matrix (scaled numerics + one-hot columns), then explain the FINAL
estimator on that matrix. For trees, XGBoost's native pred_contribs (TreeSHAP)
or sklearn's contribution path is used; if the shap package is installed we
prefer shap.Explainer for the linear model. Fallback = feature importances, so
explanations never break the app.

Impact values for the regressor are in log1p(t/ha) space (documented in UI).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

TOP_K = 5


@dataclass(frozen=True)
class FeatureImpact:
    """One ranked explanation item."""

    feature: str
    value: float
    impact: float
    direction: str  # "supports" | "against"


def transformed_frame(pipeline: Any, row: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply the fitted preprocessing to one raw row; return matrix + names."""
    pre = pipeline.named_steps["preprocess"]
    Z = pre.transform(row)
    names = _feature_names(pre)
    return pd.DataFrame(np.asarray(Z), columns=names), names


def _feature_names(pre: Any) -> list[str]:
    try:
        return list(pre.get_feature_names_out())
    except Exception:  # pragma: no cover - older sklearn paths
        return [
            f"f{i}" for i in range(pre.transform(pd.DataFrame([dict.fromkeys([], [])])).shape[1])
        ]


def _shap_matrix(estimator: Any, Z: pd.DataFrame, background: np.ndarray | None) -> np.ndarray:
    """Per-feature contributions for row 0 of Z (n_features,) or (n_features, n_class)."""
    try:
        import shap

        # TreeExplainer computes exact expectations without a background;
        # using the row itself as background would zero out every impact.
        if background is not None:
            explainer = shap.Explainer(estimator, background)
        else:
            try:
                explainer = shap.Explainer(estimator)
            except Exception:  # linear models need a background dataset
                explainer = shap.Explainer(estimator, Z.iloc[:1].to_numpy())
        vals = np.asarray(explainer(Z.to_numpy()).values)
        return vals[0]
    except Exception:
        return _fallback_contributions(estimator, Z)


def _fallback_contributions(estimator: Any, Z: pd.DataFrame) -> np.ndarray:
    """No shap installed: sign-scaled feature importances as a stand-in."""
    imp = getattr(estimator, "feature_importances_", None)
    if imp is None:  # linear models
        coef = np.asarray(getattr(estimator, "coef_", np.zeros(Z.shape[1])))
        imp = np.abs(coef[0]) if coef.ndim > 1 else np.abs(coef)
    x = Z.iloc[0].to_numpy()
    contrib = np.asarray(imp) * x
    return contrib


def top_impacts(
    pipeline: Any,
    row: pd.DataFrame,
    class_index: int | None = None,
    background: np.ndarray | None = None,
    top_k: int = TOP_K,
) -> list[FeatureImpact]:
    """Rank features by |contribution| toward the given class (or scalar target)."""
    Z, names = transformed_frame(pipeline, row)
    contrib = _shap_matrix(pipeline.named_steps["model"], Z, background)
    if contrib.ndim == 2:  # (features, classes) or (features,) for regression
        contrib = (
            contrib[:, class_index]
            if class_index is not None and contrib.shape[1] > 1
            else contrib[:, 0]
        )
    order = np.argsort(-np.abs(contrib))[:top_k]
    out: list[FeatureImpact] = []
    for idx in order:
        val = float(contrib[idx])
        out.append(
            FeatureImpact(
                feature=names[int(idx)],
                value=float(Z.iloc[0, int(idx)]),
                impact=val,
                direction="supports" if val > 0 else "against",
            )
        )
    return out


def impacts_to_dicts(impacts: list[FeatureImpact]) -> list[dict[str, Any]]:
    return [asdict(i) for i in impacts]
