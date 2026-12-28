"""Load and minimally clean the two datasets (schema normalisation only).

All heavy lifting (encoding, scaling, splitting) lives in src/features so the
raw->frame step stays auditable. Auto-downloads when files are absent.
"""

from __future__ import annotations

import pandas as pd

from src import config


def load_classification(auto_download: bool = True) -> pd.DataFrame:
    """Crop recommendation frame: 7 numeric features + 22-class `label`."""
    path = config.DATA_DIR / config.CROP_REC_FILE
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"missing {path}; run python -m src.data.download")
        from src.data.download import download_all

        download_all()
    df = pd.read_csv(path)
    missing = [c for c in [*config.CLASS_FEATURES, config.LABEL] if c not in df.columns]
    if missing:
        raise ValueError(f"crop recommendation csv missing columns: {missing}")
    df[config.LABEL] = df[config.LABEL].str.strip().str.lower()
    return df.dropna(subset=config.CLASS_FEATURES).reset_index(drop=True)


def load_regression(auto_download: bool = True) -> pd.DataFrame:
    """Production frame with soil+weather+region+yield per crop/season/state.

    Cleansing (documented for the viva):
    - drop the unnamed index column,
    - normalise text columns (strip/lower) so joins and encodings are stable,
    - drop rows with non-positive area/production or missing yield (yield is
      production/area; zero-area rows make it undefined),
    - recompute Yield_ton_per_hec from production/area and keep only rows where
      the provided column agrees (guards against source arithmetic errors).
    """
    path = config.DATA_DIR / config.PRODUCTION_FILE
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"missing {path}; run python -m src.data.download")
        from src.data.download import download_all

        download_all()
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    for col in (config.REGION_COL, config.SEASON_COL, config.CROP_COL):
        df[col] = df[col].astype(str).str.strip().str.lower()
    keep = [*config.REG_FEATURES, config.AREA_COL, config.PRODUCTION_COL, config.YIELD_TARGET]
    df = df.dropna(subset=keep)
    df = df[(df[config.AREA_COL] > 0) & (df[config.PRODUCTION_COL] > 0)]
    recomputed = df[config.PRODUCTION_COL] / df[config.AREA_COL]
    agree = (recomputed - df[config.YIELD_TARGET]).abs() <= 0.01
    df = df[agree].reset_index(drop=True)
    return df


def load_fertilizer(auto_download: bool = True) -> pd.DataFrame:
    """Crop -> suggested N/P/K/pH ranges for the fertilizer module."""
    path = config.DATA_DIR / config.FERTILIZER_FILE
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"missing {path}; run python -m src.data.download")
        from src.data.download import download_all

        download_all()
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["Crop"] = df["Crop"].astype(str).str.strip().str.lower()
    return df
