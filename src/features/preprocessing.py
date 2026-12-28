"""Preprocessing: leakage-safe sklearn Pipelines + reproducible splits.

Anti-leakage design (the viva answer):
- Every transform (scaling, encoding) lives INSIDE a Pipeline, so calling
  .fit() on a fold only ever sees that fold's training rows. We never scale the
  whole dataset before splitting.
- Classification split is stratified (22 classes, keeps per-class ratios in
  train/val/test). Regression split is grouped by a stable key so the same
  (state, crop, season) combination never appears in both train and test,
  which would otherwise leak region-crop yield patterns.
- One-hot for low-cardinality categoricals; ordinal-free (no false ordering).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def classification_pipeline() -> Pipeline:
    """Scale the 7 numeric soil/weather features; model handles the labels."""
    pre = ColumnTransformer(
        [("num", StandardScaler(), config.CLASS_FEATURES)],
        remainder="drop",
    )
    return Pipeline([("preprocess", pre)])


def regression_pipeline() -> Pipeline:
    """Scale numeric features, one-hot encode crop/season/state categoricals."""
    cat_cols = (config.CROP_COL, config.SEASON_COL, config.REGION_COL)
    numeric = [c for c in config.REG_FEATURES if c not in cat_cols]
    categorical = list(cat_cols)
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocess", pre)])


def split_classification(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = config.SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split on the crop label."""
    X = df[config.CLASS_FEATURES]
    y = df[config.LABEL]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    return X_tr, X_te, y_tr, y_te


def split_regression(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = config.SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Group-aware split via GroupShuffleSplit: every (state, crop, season)
    group lands entirely in train OR test, so region-crop yield patterns
    cannot leak across the boundary."""
    work = df.dropna(subset=[config.YIELD_TARGET]).copy()
    group = work[config.REGION_COL] + "|" + work[config.CROP_COL] + "|" + work[config.SEASON_COL]
    codes, _ = pd.factorize(group)
    X = work[config.REG_FEATURES]
    y = work[config.YIELD_TARGET]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=codes))
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
