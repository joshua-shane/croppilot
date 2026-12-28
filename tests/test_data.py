"""Data-layer tests: schemas, cleaning rules, unit constants."""

from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.data.loaders import load_classification, load_fertilizer, load_regression


@pytest.fixture(scope="module")
def cls_df() -> pd.DataFrame:
    return load_classification()


@pytest.fixture(scope="module")
def reg_df() -> pd.DataFrame:
    return load_regression()


def test_classification_schema(cls_df: pd.DataFrame) -> None:
    assert {*config.CLASS_FEATURES, config.LABEL} <= set(cls_df.columns)
    assert cls_df[config.CLASS_FEATURES].notna().all().all()
    assert cls_df[config.LABEL].nunique() == 22
    assert len(cls_df) == 2200


def test_classification_labels_normalised(cls_df: pd.DataFrame) -> None:
    assert (cls_df[config.LABEL] == cls_df[config.LABEL].str.strip().str.lower()).all()


def test_regression_cleaned(reg_df: pd.DataFrame) -> None:
    assert not any(c.startswith("Unnamed") for c in reg_df.columns)
    assert (reg_df[config.AREA_COL] > 0).all()
    assert (reg_df[config.PRODUCTION_COL] > 0).all()
    recomputed = reg_df[config.PRODUCTION_COL] / reg_df[config.AREA_COL]
    assert (recomputed - reg_df[config.YIELD_TARGET]).abs().max() <= 0.01
    assert (reg_df[config.YIELD_TARGET] > 0).all()


def test_regression_text_normalised(reg_df: pd.DataFrame) -> None:
    for col in (config.REGION_COL, config.SEASON_COL, config.CROP_COL):
        assert (reg_df[col] == reg_df[col].str.strip().str.lower()).all()


def test_fertilizer_has_all_crops(reg_df: pd.DataFrame) -> None:
    fert = load_fertilizer()
    assert {"Crop", "N", "P", "K", "pH"} <= set(fert.columns)
    assert len(fert) > 0


def test_unit_constants() -> None:
    assert config.QUINTALS_PER_TONNE == 10.0  # 1 quintal = 100 kg
    assert config.KG_PER_TONNE == 1000.0
