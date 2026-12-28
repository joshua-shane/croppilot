"""Regression tests: plausibility filter, metrics, persistence, reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.data.loaders import load_regression
from src.features.preprocessing import split_regression
from src.models.regress import build_regressors, plausible_mask, train_and_evaluate


@pytest.fixture(scope="module")
def split():
    df = load_regression()
    clean = df[plausible_mask(df)].copy()
    # subsample for fast unit tests (full-data training happens in the metrics run)
    clean = clean.sample(n=min(6000, len(clean)), random_state=config.SEED)
    Xtr, Xte, ytr, yte = split_regression(clean)
    return Xtr, Xte, ytr, yte


def test_plausible_mask_removes_impossible() -> None:
    df = load_regression()
    assert (df["Yield_ton_per_hec"] > 100).any()  # raw data has bad rows
    clean = df[plausible_mask(df)]
    assert clean["Yield_ton_per_hec"].max() <= 100
    assert len(clean) > 0.99 * len(df)  # only ~0.1% removed


def test_build_regressors_fit(split) -> None:
    Xtr, _, ytr, _ = split
    cands = build_regressors()
    cands.pop("xgboost", None)  # keep unit tests fast; xgboost covered in metrics run
    for pipe in cands.values():
        pipe.fit(Xtr, np.log1p(np.asarray(ytr, float)))
        assert hasattr(pipe, "predict")


def test_train_and_evaluate_quick(tmp_path, split) -> None:
    Xtr, Xte, ytr, yte = split
    summary = train_and_evaluate(
        Xtr, ytr, Xte, yte, output_dir=tmp_path, use_mlflow=False, log_target=True, quick=True
    )
    assert set(summary["models"]) == {"linear_regression", "random_forest"}
    assert summary["log_target"] is True
    for m in summary["models"].values():
        assert m["rmse"] > 0 and m["mae"] > 0
        assert m["r2"] > 0.2  # region+crop+soil explain a meaningful share
    assert summary["best_model"] in summary["models"]
    assert (tmp_path / "regression_metrics.json").exists()
    assert (tmp_path / "yield_random_forest.joblib").exists()


def test_predictions_nonnegative(tmp_path, split) -> None:
    import joblib

    Xtr, Xte, ytr, yte = split
    train_and_evaluate(Xtr, ytr, Xte, yte, tmp_path, use_mlflow=False, quick=True)
    bundle = joblib.load(tmp_path / "yield_random_forest.joblib")
    pred = np.expm1(bundle["pipeline"].predict(Xte))
    assert (pred >= 0).all()


def test_reproducible(split) -> None:
    Xtr, Xte, ytr, _ = split
    a = build_regressors()["random_forest"]
    b = build_regressors()["random_forest"]
    t = np.log1p(np.asarray(ytr, float))
    a.fit(Xtr, t)
    b.fit(Xtr, t)
    assert np.allclose(a.predict(Xte), b.predict(Xte))
