"""Crop-recommendation classifier: LR, RF, XGBoost, stacked ensemble.

Every estimator is wrapped in the leakage-safe preprocessing Pipeline from
src.features, and evaluated with 5-fold stratified CV plus a held-out test
set. Metrics: accuracy, macro-F1, weighted-F1, confusion matrix. MLflow
tracking is optional and fully guarded so tests/CI never require it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src import config
from src.features.preprocessing import classification_pipeline
from src.models.metrics import classification_report_dict


def build_candidates(seed: int = config.SEED) -> dict[str, Pipeline]:
    """Four comparable pipelines sharing the identical preprocessing step."""

    def _pipe(model: Any) -> Pipeline:
        base = classification_pipeline()
        return Pipeline([("preprocess", base.named_steps["preprocess"]), ("model", model)])

    lr = LogisticRegression(max_iter=2000, random_state=seed)
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=2)
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        random_state=seed,
        n_jobs=2,
        eval_metric="mlogloss",
    )
    stack = StackingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("xgb", xgb)],
        final_estimator=LogisticRegression(max_iter=2000),
        cv=3,
        n_jobs=2,
    )
    return {
        "logistic_regression": _pipe(lr),
        "random_forest": _pipe(rf),
        "xgboost": _pipe(xgb),
        "stacked_ensemble": _pipe(stack),
    }


def evaluate_cv(
    model: Pipeline, X: Any, y: np.ndarray, seed: int = config.SEED
) -> dict[str, float]:
    """5-fold stratified CV accuracy + macro-F1 (mean and std)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    f1 = cross_val_score(model, X, y, cv=cv, scoring="f1_macro")
    return {
        "cv_accuracy_mean": float(acc.mean()),
        "cv_accuracy_std": float(acc.std()),
        "cv_macro_f1_mean": float(f1.mean()),
        "cv_macro_f1_std": float(f1.std()),
    }


def maybe_mlflow(enabled: bool, run_name: str):
    """Start an MLflow run if enabled and importable; returns (mlflow, active)."""
    if not enabled:
        return None, False
    try:
        import mlflow

        mlflow.set_experiment("croppilot-classification")
        mlflow.start_run(run_name=run_name)
        return mlflow, True
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"mlflow disabled: {exc}")
        return None, False


def train_and_compare(
    X_train: Any,
    y_train_encoded: np.ndarray,
    X_test: Any,
    y_test_encoded: np.ndarray,
    class_names: list[str],
    output_dir: str | Path = "models",
    use_mlflow: bool = True,
    quick: bool = False,
) -> dict[str, Any]:
    """Fit all candidates, evaluate, persist best + all, return a summary.

    `quick=True` skips the (slow) stacked ensemble and 5-fold CV for unit tests.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    candidates = build_candidates()
    if quick:
        candidates.pop("stacked_ensemble", None)

    summary: dict[str, Any] = {"classes": class_names, "models": {}}
    mlflow_mod, active = maybe_mlflow(use_mlflow and not quick, "classification")
    for name, model in candidates.items():
        model.fit(X_train, y_train_encoded)
        pred = model.predict(X_test)
        report = classification_report_dict(
            y_test_encoded, pred, labels=list(range(len(class_names)))
        )
        cv = (
            {
                "cv_accuracy_mean": 0.0,
                "cv_accuracy_std": 0.0,
                "cv_macro_f1_mean": 0.0,
                "cv_macro_f1_std": 0.0,
            }
            if quick
            else evaluate_cv(model, X_train, y_train_encoded)
        )
        summary["models"][name] = {**report, **cv}
        joblib.dump(model, output / f"clf_{name}.joblib")
        if active and mlflow_mod is not None:  # pragma: no cover
            try:
                for k, v in {
                    "accuracy": report["accuracy"],
                    "macro_f1": report["macro_f1"],
                    **cv,
                }.items():
                    mlflow_mod.log_metric(f"{name}_{k}", v)
            except Exception:  # pragma: no cover
                pass

    best = max(summary["models"], key=lambda m: summary["models"][m]["macro_f1"])
    summary["best_model"] = best
    summary["best_accuracy"] = summary["models"][best]["accuracy"]
    summary["best_macro_f1"] = summary["models"][best]["macro_f1"]
    (output / "classification_metrics.json").write_text(json.dumps(summary, indent=2))
    if active and mlflow_mod is not None:  # pragma: no cover
        try:
            mlflow_mod.log_param("best_model", best)
            mlflow_mod.end_run()
        except Exception:  # pragma: no cover
            pass
    return summary


def encode_labels(y: Any) -> tuple[LabelEncoder, np.ndarray]:
    """Fit a LabelEncoder on crop names (idempotent, deterministic order)."""
    le = LabelEncoder()
    return le, le.fit_transform(np.asarray(y))
