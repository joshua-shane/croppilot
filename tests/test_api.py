"""API tests: validation, endpoints, error paths (injected trained advisor)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from src import config
from src.api.main import create_app
from src.data.loaders import load_classification, load_regression
from src.features.preprocessing import split_regression
from src.models.chain import CropAdvisor
from src.models.classify import encode_labels, train_and_compare
from src.models.regress import plausible_mask, train_and_evaluate

RICE_LIKE = {
    "n": 90,
    "p": 42,
    "k": 40,
    "ph": 6.6,
    "temperature": 24.0,
    "humidity": 82.0,
    "rainfall": 210.0,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory) -> TestClient:
    d = tmp_path_factory.mktemp("apiartifacts")
    df = load_classification()
    X = df[config.CLASS_FEATURES]
    le, y = encode_labels(df[config.LABEL])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.SEED)
    train_and_compare(
        Xtr, ytr, Xte, yte, list(le.classes_), output_dir=d, use_mlflow=False, quick=True
    )
    reg = load_regression()
    clean = reg[plausible_mask(reg)].sample(n=6000, random_state=config.SEED)
    Xr_tr, Xr_te, yr_tr, yr_te = split_regression(clean)
    train_and_evaluate(Xr_tr, yr_tr, Xr_te, yr_te, output_dir=d, use_mlflow=False, quick=True)
    return TestClient(create_app(CropAdvisor(models_dir=d)))


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "service": "croppilot"}


def test_recommend(client: TestClient) -> None:
    r = client.post("/recommend", json=RICE_LIKE)
    assert r.status_code == 200
    crops = r.json()["recommended_crops"]
    assert 1 <= len(crops) <= 3
    assert crops[0]["probability"] >= crops[-1]["probability"]


def test_predict_yield(client: TestClient) -> None:
    r = client.post(
        "/predict-yield",
        json={**RICE_LIKE, "crop": "rice", "area_ha": 3, "state": "kerala", "season": "kharif"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["yield_t_per_ha"] > 0
    assert body["harvest"]["kg"] == pytest.approx(body["harvest"]["tonnes"] * 1000, abs=1)


def test_validation_rejects_bad_input(client: TestClient) -> None:
    assert client.post("/recommend", json={**RICE_LIKE, "ph": 20}).status_code == 422
    assert client.post("/recommend", json={**RICE_LIKE, "humidity": -5}).status_code == 422
    assert (
        client.post("/predict-yield", json={**RICE_LIKE, "crop": "rice", "area_ha": 0}).status_code
        == 422
    )
    assert (
        client.post(
            "/predict-yield", json={**RICE_LIKE, "crop": "rice", "area_ha": 1, "season": "monsoon"}
        ).status_code
        == 422
    )


def test_advise_full_payload(client: TestClient) -> None:
    r = client.post(
        "/advise", json={**RICE_LIKE, "area_ha": 2.5, "state": "kerala", "season": "kharif"}
    )
    assert r.status_code == 200
    body = r.json()
    for key in (
        "recommended_crops",
        "chosen_crop",
        "yield",
        "harvest",
        "fertilizer",
        "explanation",
    ):
        assert key in body
