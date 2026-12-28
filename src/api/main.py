"""FastAPI service: /recommend, /predict-yield, /advise, /health.

All request bodies are Pydantic-validated with physically sensible bounds.
The CropAdvisor (models + data tables) is built once at startup and injected
via app.state, so tests can pass a pre-trained advisor.
"""

from __future__ import annotations

import os
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src import config
from src.models.chain import CropAdvisor, FarmInputs

SEASONS = Literal["kharif", "rabi", "whole year", "summer", "autumn", "winter", "spring"]


class SoilWeather(BaseModel):
    n: float = Field(ge=0, le=200, description="Nitrogen kg/ha")
    p: float = Field(ge=0, le=200, description="Phosphorus kg/ha")
    k: float = Field(ge=0, le=200, description="Potassium kg/ha")
    ph: float = Field(ge=0, le=14)
    temperature: float = Field(ge=-10, le=60)
    humidity: float = Field(ge=0, le=100)
    rainfall: float = Field(ge=0, le=10000)


class RecommendIn(SoilWeather):
    pass


class YieldIn(SoilWeather):
    crop: str = Field(min_length=2, max_length=40)
    area_ha: float = Field(gt=0, le=10_000)
    state: str = Field(default="kerala", max_length=40)
    season: SEASONS = "kharif"


class AdviseIn(SoilWeather):
    area_ha: float = Field(gt=0, le=10_000)
    state: str = Field(default="kerala", max_length=40)
    season: SEASONS = "kharif"


def _inputs(
    body: SoilWeather, area: float = 1.0, state: str = "kerala", season: str = "kharif"
) -> FarmInputs:
    return FarmInputs(
        n=body.n,
        p=body.p,
        k=body.k,
        ph=body.ph,
        temperature=body.temperature,
        humidity=body.humidity,
        rainfall=body.rainfall,
        area_ha=area,
        state=state.lower(),
        season=season.lower(),
    )


def get_advisor(request: Request) -> CropAdvisor:
    advisor: CropAdvisor = request.app.state.advisor
    return advisor


Advisor = Annotated[CropAdvisor, Depends(get_advisor)]


def create_app(advisor: CropAdvisor | None = None) -> FastAPI:
    """App factory; tests inject a trained advisor."""
    app = FastAPI(title="CropPilot API", version="0.1.0")
    app.state.advisor = advisor if advisor is not None else CropAdvisor()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "croppilot"}

    @app.post("/recommend")
    def recommend(body: RecommendIn, advisor: Advisor) -> dict[str, Any]:
        top = advisor.recommend(_inputs(body))
        if not top:
            raise HTTPException(status_code=422, detail="no confident recommendation")
        return {"recommended_crops": top}

    @app.post("/predict-yield")
    def predict_yield(body: YieldIn, advisor: Advisor) -> dict[str, Any]:
        out = advisor.predict_yield(
            body.crop, _inputs(body, area=body.area_ha, state=body.state, season=body.season)
        )
        t = out["yield_t_per_ha"] * body.area_ha
        return {
            **out,
            "harvest": {
                "tonnes": round(t, 2),
                "quintals": round(t * config.QUINTALS_PER_TONNE, 1),
                "kg": round(t * config.KG_PER_TONNE, 0),
            },
        }

    @app.post("/advise")
    def advise(body: AdviseIn, advisor: Advisor) -> dict[str, Any]:
        return advisor.advise(
            _inputs(body, area=body.area_ha, state=body.state, season=body.season)
        )

    return app


# uvicorn entry: only build real artifacts when explicitly started, not on import
app = create_app() if os.environ.get("CROPPLOT_AUTOSTART", "0") == "1" else None
