"""Preprocessing tests: pipeline behaviour, splits, and a leakage guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.loaders import load_classification, load_regression
from src.features.preprocessing import (
    classification_pipeline,
    regression_pipeline,
    split_classification,
    split_regression,
)


@pytest.fixture(scope="module")
def cls() -> pd.DataFrame:
    return load_classification()


@pytest.fixture(scope="module")
def reg() -> pd.DataFrame:
    return load_regression()


def test_classification_split_is_stratified(cls: pd.DataFrame) -> None:
    X_tr, X_te, y_tr, y_te = split_classification(cls)
    assert len(X_tr) + len(X_te) == len(cls)
    tr_props = y_tr.value_counts(normalize=True).sort_index()
    te_props = y_te.value_counts(normalize=True).sort_index()
    assert (tr_props - te_props).abs().max() < 0.01  # class ratios preserved
    assert set(y_te.index) & set(y_tr.index) == set()  # no row overlap


def test_classification_pipeline_scales_train_only(cls: pd.DataFrame) -> None:
    X_tr, X_te, _, _ = split_classification(cls)
    pipe = classification_pipeline().fit(X_tr)
    scaler = pipe.named_steps["preprocess"].transformers_[0][1]
    # leakage guard: the scaler's fitted mean equals the TRAIN column mean,
    # and differs from the full-data mean -> test rows never influenced it
    assert np.allclose(scaler.mean_, X_tr[config.CLASS_FEATURES].mean(axis=0))
    assert not np.allclose(scaler.mean_, cls[config.CLASS_FEATURES].mean(axis=0))
    tr_scaled = pipe.transform(X_tr)
    assert np.abs(tr_scaled.mean(axis=0)).max() < 1e-6  # train standardises to ~0


def test_regression_pipeline_shape_and_encoding(reg: pd.DataFrame) -> None:
    X_tr, X_te, _, _ = split_regression(reg)
    pipe = regression_pipeline().fit(X_tr)
    out = pipe.transform(X_te)
    assert out.shape[0] == len(X_te)
    # one-hot of crop+season+state expands columns beyond the 6 numeric
    assert out.shape[1] > 6


def test_regression_split_no_group_leakage(reg: pd.DataFrame) -> None:
    X_tr, X_te, _, _ = split_regression(reg)

    def groups(df: pd.DataFrame) -> set[str]:
        return set(df[config.REGION_COL] + "|" + df[config.CROP_COL] + "|" + df[config.SEASON_COL])

    assert groups(X_tr) & groups(X_te) == set()  # GroupShuffleSplit: zero overlap


def test_deterministic_splits(cls: pd.DataFrame) -> None:
    a = split_classification(cls)[3].index.tolist()
    b = split_classification(cls)[3].index.tolist()
    assert a == b  # same seed -> same split
