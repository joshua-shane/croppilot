"""Central configuration: seeds, paths, feature/column names, dataset refs.

Single source of truth so every module (data, features, models, api, app)
shares identical constants — a reproducibility requirement (SEED everywhere).
"""

from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Kaggle dataset refs (downloaded anonymously via kagglehub, no key required)
CROP_REC_SLUG = "atharvaingle/crop-recommendation-dataset"
CROP_REC_FILE = "Crop_recommendation.csv"
PRODUCTION_SLUG = "asishpandey/crop-production-in-india"
PRODUCTION_FILE = "Crop_production.csv"
FERTILIZER_FILE = "Fertilizer.csv"

# Classification schema
SOIL_FEATURES = ["N", "P", "K", "ph"]
WEATHER_FEATURES = ["temperature", "humidity", "rainfall"]
CLASS_FEATURES = SOIL_FEATURES + WEATHER_FEATURES
LABEL = "label"

# Regression schema (asishpandey/crop-production-in-india :: Crop_production.csv)
YIELD_TARGET = "Yield_ton_per_hec"
REGION_COL = "State_Name"
SEASON_COL = "Crop_Type"
CROP_COL = "Crop"
AREA_COL = "Area_in_hectares"
PRODUCTION_COL = "Production_in_tons"
REG_FEATURES = [
    "N",
    "P",
    "K",
    "pH",
    "temperature",
    "rainfall",
    CROP_COL,
    SEASON_COL,
    REGION_COL,
]

# Unit conversions for total-harvest reporting
# 1 quintal = 100 kg, 1 tonne = 1000 kg  =>  1 tonne = 10 quintals
QUINTALS_PER_TONNE = 10.0
KG_PER_TONNE = 1000.0
