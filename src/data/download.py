"""Fetch the two public Kaggle datasets into data/ (no raw data committed).

Usage:
    python -m src.data.download

Both datasets are public and download anonymously via kagglehub (no API key).
Files are copied from the kagglehub cache into data/ so the rest of the
project reads from a stable, local path.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from src import config


def _copy_from_cache(slug: str, filename: str, dest_dir: Path) -> Path:
    import kagglehub

    cached = Path(kagglehub.dataset_download(slug))
    match = next(cached.rglob(filename), None)
    if match is None:
        raise FileNotFoundError(f"{filename} not found in {slug} ({cached})")
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    shutil.copyfile(match, target)
    return target


def download_all(dest_dir: Path | None = None) -> dict[str, Path]:
    """Download the classification and regression CSVs; returns name -> path."""
    dest = dest_dir or config.DATA_DIR
    out = {
        "crop_recommendation": _copy_from_cache(config.CROP_REC_SLUG, config.CROP_REC_FILE, dest),
        "crop_production": _copy_from_cache(config.PRODUCTION_SLUG, config.PRODUCTION_FILE, dest),
        "fertilizer": _copy_from_cache(config.PRODUCTION_SLUG, config.FERTILIZER_FILE, dest),
    }
    return out


def main() -> int:
    paths = download_all()
    for name, path in paths.items():
        print(f"{name}: {path} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
