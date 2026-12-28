"""End-to-end chain: recommend crops -> predict yield -> total harvest + fertilizer.

The two datasets speak different crop vocabularies (the yield data covers major
field crops; the recommendation data includes horticulture). Chaining policy,
made explicit and returned in every response:

- recommended crop present in the yield model  -> model prediction
- otherwise                                    -> median yield for the same
  (state, season) from the production data, flagged method="regional_median"

Harvest = yield_t_per_ha x area_ha, reported in tonnes, quintals (1 t = 10
quintals) and kg.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import config
from src.models.explain import impacts_to_dicts, top_impacts


@dataclass(frozen=True)
class FarmInputs:
    """Everything the chain needs for one advisory request."""

    n: float
    p: float
    k: float
    ph: float
    temperature: float
    humidity: float
    rainfall: float
    area_ha: float
    state: str = "kerala"
    season: str = "kharif"

    def as_row(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "N": self.n,
                    "P": self.p,
                    "K": self.k,
                    "ph": self.ph,
                    "temperature": self.temperature,
                    "humidity": self.humidity,
                    "rainfall": self.rainfall,
                }
            ]
        )

    def as_yield_row(self, crop: str) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "N": self.n,
                    "P": self.p,
                    "K": self.k,
                    "pH": self.ph,
                    "temperature": self.temperature,
                    "rainfall": self.rainfall,
                    config.CROP_COL: crop.lower(),
                    config.SEASON_COL: self.season.lower(),
                    config.REGION_COL: self.state.lower(),
                }
            ]
        )


class CropAdvisor:
    """Loads artifacts once; exposes recommend / predict_yield / advise."""

    def __init__(self, models_dir: str | Path = "models") -> None:
        d = Path(models_dir)
        self.clf = joblib.load(d / "clf_random_forest.joblib")
        self.yield_model = joblib.load(d / "yield_linear_regression.joblib")
        self.classes: list[str] = self._load_classes(d)
        self._reg = self._load_reg_table(d.parent)
        self._fert = self._load_fertilizer(d.parent)

    @staticmethod
    def _load_classes(d: Path) -> list[str]:
        import json

        meta = d / "classification_metrics.json"
        if meta.exists():
            return list(json.loads(meta.read_text())["classes"])
        return list(
            pd.read_csv(config.DATA_DIR / config.CROP_REC_FILE)["label"].str.lower().unique()
        )

    @staticmethod
    def _load_reg_table(root: Path) -> pd.DataFrame:
        from src.data.loaders import load_regression
        from src.models.regress import plausible_mask

        df = load_regression()
        return df[plausible_mask(df)]

    @staticmethod
    def _load_fertilizer(root: Path) -> pd.DataFrame:
        from src.data.loaders import load_fertilizer

        return load_fertilizer()

    # -- step 1: recommendation ------------------------------------------------
    def recommend(self, inputs: FarmInputs, top_k: int = 3) -> list[dict[str, Any]]:
        proba = self.clf.predict_proba(inputs.as_row())[0]
        order = np.argsort(-proba)[:top_k]
        return [
            {"crop": self.classes[i], "probability": float(proba[i])}
            for i in order
            if proba[i] > 0.005
        ]

    # -- step 2: yield ---------------------------------------------------------
    def predict_yield(self, crop: str, inputs: FarmInputs) -> dict[str, Any]:
        crop_l = crop.lower()
        known = set(self._reg[config.CROP_COL].unique())
        if crop_l in known:
            bundle = self.yield_model
            log_target = bundle.get("log_target", False) if isinstance(bundle, dict) else False
            pipeline = bundle["pipeline"] if isinstance(bundle, dict) else bundle
            pred = float(pipeline.predict(inputs.as_yield_row(crop_l))[0])
            value = float(np.expm1(pred)) if log_target else pred
            method = "model"
        else:
            value = float(
                self._reg[
                    (self._reg[config.REGION_COL] == inputs.state.lower())
                    & (self._reg[config.SEASON_COL] == inputs.season.lower())
                ][config.YIELD_TARGET].median()
            )
            method = "regional_median"
            if not np.isfinite(value):  # unknown state/season -> global median
                value = float(self._reg[config.YIELD_TARGET].median())
        return {"crop": crop_l, "yield_t_per_ha": round(max(value, 0.0), 3), "method": method}

    # -- step 3: harvest + fertilizer + explanations ----------------------------
    def advise(self, inputs: FarmInputs) -> dict[str, Any]:
        top = self.recommend(inputs)
        if not top:
            raise ValueError("no confident crop recommendation")
        best = top[0]["crop"]
        y = self.predict_yield(best, inputs)
        t = round(y["yield_t_per_ha"] * inputs.area_ha, 2)  # report base unit first
        fert = self.fertilizer_for(best)
        pred_class = int(np.argmax(self.clf.predict_proba(inputs.as_row())[0]))
        explanation = impacts_to_dicts(
            top_impacts(self.clf, inputs.as_row(), class_index=pred_class, top_k=5)
        )
        return {
            "recommended_crops": top,
            "chosen_crop": best,
            "yield": y,
            "harvest": {
                "tonnes": t,
                "quintals": round(t * config.QUINTALS_PER_TONNE, 1),
                "kg": round(t * config.KG_PER_TONNE, 0),
                "area_ha": inputs.area_ha,
            },
            "fertilizer": fert,
            "explanation": explanation,
        }

    def fertilizer_for(self, crop: str) -> dict[str, Any] | None:
        row = self._fert[self._fert["Crop"] == crop.lower()]
        if row.empty:
            return None
        r = row.iloc[0]
        return {
            "N_kg_ha": float(r["N"]),
            "P_kg_ha": float(r["P"]),
            "K_kg_ha": float(r["K"]),
            "target_pH": float(r["pH"]),
        }
