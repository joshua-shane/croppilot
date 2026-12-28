"""Step 5 tests: SHAP-style explanations and the full recommend->yield chain."""

from __future__ import annotations

import pytest
from sklearn.model_selection import train_test_split

from src import config
from src.data.loaders import load_classification, load_regression
from src.features.preprocessing import split_regression
from src.models.chain import CropAdvisor, FarmInputs
from src.models.classify import encode_labels, train_and_compare
from src.models.regress import plausible_mask, train_and_evaluate


@pytest.fixture(scope="module")
def advisor(tmp_path_factory) -> CropAdvisor:
    d = tmp_path_factory.mktemp("artifacts")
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
    return CropAdvisor(models_dir=d)


def inputs(area: float = 2.5) -> FarmInputs:
    return FarmInputs(
        n=90,
        p=42,
        k=40,
        ph=6.6,
        temperature=24.0,
        humidity=82.0,
        rainfall=210.0,
        area_ha=area,
        state="kerala",
        season="kharif",
    )


def test_recommend_top3_sorted(advisor: CropAdvisor) -> None:
    top = advisor.recommend(inputs())
    assert 1 <= len(top) <= 3
    probs = [t["probability"] for t in top]
    assert probs == sorted(probs, reverse=True)
    assert all(0 < p <= 1 for p in probs)


def test_yield_model_path_for_known_crop(advisor: CropAdvisor) -> None:
    out = advisor.predict_yield("rice", inputs())
    assert out["method"] == "model"
    assert out["yield_t_per_ha"] > 0


def test_yield_fallback_for_horticulture(advisor: CropAdvisor) -> None:
    out = advisor.predict_yield("apple", inputs())
    assert out["method"] == "regional_median"
    assert out["yield_t_per_ha"] >= 0


def test_harvest_unit_conversions(advisor: CropAdvisor) -> None:
    adv = advisor.advise(inputs(area=2.5))
    h = adv["harvest"]
    y = adv["yield"]["yield_t_per_ha"]
    assert h["tonnes"] == pytest.approx(y * 2.5, abs=0.01)
    assert h["quintals"] == pytest.approx(h["tonnes"] * 10, abs=0.1)
    assert h["kg"] == pytest.approx(h["tonnes"] * 1000, abs=1)


def test_advise_payload(advisor: CropAdvisor) -> None:
    adv = advisor.advise(inputs())
    assert adv["chosen_crop"] == adv["recommended_crops"][0]["crop"]
    assert len(adv["explanation"]) <= 5
    assert {"feature", "value", "impact", "direction"} <= set(adv["explanation"][0])


def test_explanation_deterministic(advisor: CropAdvisor) -> None:
    a = advisor.advise(inputs())["explanation"]
    b = advisor.advise(inputs())["explanation"]
    assert [x["feature"] for x in a] == [x["feature"] for x in b]


def test_fertilizer_lookup(advisor: CropAdvisor) -> None:
    fert = advisor.fertilizer_for("rice")
    if fert:  # fertilizer table is crop-name keyed; rice is present in the source
        assert fert["N_kg_ha"] >= 0
    assert advisor.fertilizer_for("nonexistent-crop") is None
