"""Yield regression: Linear, Random Forest, XGBoost on soil+weather+region+crop.

Data-quality handling (viva):
- The raw production frame contains agronomically impossible yields (e.g. 9,801
  t/ha from 1 ha — a source reporting error). We clip to a plausible ceiling
  (default 100 t/ha; the 99.9th percentile is ~77, so this removes ~0.1% of
  rows) as an explicit, documented modelling step, separate from the loader's
  schema cleaning.
- Yield is right-skewed even after clipping, so models train on log1p(yield)
  and metrics are reported in original t/ha units (inverse-transformed), which
  is what a farmer needs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src import config
from src.features.preprocessing import regression_pipeline
from src.models.metrics import regression_report_dict

MAX_YIELD_T_PER_HA = 100.0


def plausible_mask(df: pd.DataFrame, max_yield: float = MAX_YIELD_T_PER_HA) -> pd.Series:
    """Keep rows with agronomically plausible yields."""
    return (df[config.YIELD_TARGET] > 0) & (df[config.YIELD_TARGET] <= max_yield)


def build_regressors(seed: int = config.SEED) -> dict[str, Pipeline]:
    """Three comparable pipelines sharing the identical preprocessing step."""

    def _pipe(model: Any) -> Pipeline:
        base = regression_pipeline()
        return Pipeline([("preprocess", base.named_steps["preprocess"]), ("model", model)])

    return {
        "linear_regression": _pipe(LinearRegression()),
        "random_forest": _pipe(
            RandomForestRegressor(n_estimators=300, max_depth=None, random_state=seed, n_jobs=2)
        ),
        "xgboost": _pipe(
            XGBRegressor(
                n_estimators=400, max_depth=6, learning_rate=0.08, random_state=seed, n_jobs=2
            )
        ),
    }


def maybe_mlflow(enabled: bool, run_name: str):
    if not enabled:
        return None, False
    try:
        import mlflow

        mlflow.set_experiment("croppilot-yield")
        mlflow.start_run(run_name=run_name)
        return mlflow, True
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"mlflow disabled: {exc}")
        return None, False


def train_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str | Path = "models",
    use_mlflow: bool = True,
    log_target: bool = True,
    quick: bool = False,
) -> dict[str, Any]:
    """Fit regressors, evaluate in t/ha, persist, return summary.

    `quick=True` drops XGBoost + MLflow for fast unit tests.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    y_tr_raw = np.asarray(y_train, dtype=float)
    y_te_raw = np.asarray(y_test, dtype=float)
    target_tr = np.log1p(y_tr_raw) if log_target else y_tr_raw

    regressors = build_regressors()
    if quick:
        regressors.pop("xgboost", None)

    mlflow_mod, active = maybe_mlflow(use_mlflow and not quick, "yield")
    summary: dict[str, Any] = {"log_target": log_target, "models": {}}
    for name, model in regressors.items():
        model.fit(X_train, target_tr)
        pred = model.predict(X_test)
        pred_raw = np.expm1(pred) if log_target else pred
        pred_raw = np.clip(pred_raw, 0, None)  # yields are non-negative
        report = regression_report_dict(y_te_raw, pred_raw)
        summary["models"][name] = report
        joblib.dump({"pipeline": model, "log_target": log_target}, output / f"yield_{name}.joblib")
        if active and mlflow_mod is not None:  # pragma: no cover
            try:
                for k, v in report.items():
                    mlflow_mod.log_metric(f"{name}_{k}", v)
            except Exception:  # pragma: no cover
                pass

    best = min(summary["models"], key=lambda m: summary["models"][m]["rmse"])
    summary["best_model"] = best
    summary["best_rmse"] = summary["models"][best]["rmse"]
    summary["best_r2"] = summary["models"][best]["r2"]
    (output / "regression_metrics.json").write_text(json.dumps(summary, indent=2))
    if active and mlflow_mod is not None:  # pragma: no cover
        try:
            mlflow_mod.log_param("best_model", best)
            mlflow_mod.end_run()
        except Exception:  # pragma: no cover
            pass
    return summary
