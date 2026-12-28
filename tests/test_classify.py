"""Classification tests: metrics sanity, persistence, reproducibility."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src import config
from src.data.loaders import load_classification
from src.models.classify import build_candidates, encode_labels, train_and_compare


@pytest.fixture(scope="module")
def split():
    df = load_classification()
    X = df[config.CLASS_FEATURES]
    le, y = encode_labels(df[config.LABEL])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.SEED)
    return Xtr, Xte, ytr, yte, le


def test_build_candidates_shapes(split) -> None:
    Xtr, _, ytr, _, _ = split
    cands = build_candidates()
    assert set(cands) == {"logistic_regression", "random_forest", "xgboost", "stacked_ensemble"}
    for pipe in cands.values():
        pipe.fit(Xtr, ytr)
        assert hasattr(pipe, "predict")


def test_encode_labels_roundtrip(split) -> None:
    _, _, _, _, le = split
    assert len(le.classes_) == 22
    assert le.inverse_transform([0, 21]).shape == (2,)


def test_train_and_compare_quick(tmp_path, split) -> None:
    Xtr, Xte, ytr, yte, le = split
    summary = train_and_compare(
        Xtr,
        ytr,
        Xte,
        yte,
        class_names=list(le.classes_),
        output_dir=tmp_path,
        use_mlflow=False,
        quick=True,
    )
    assert set(summary["models"]) == {"logistic_regression", "random_forest", "xgboost"}
    for m in summary["models"].values():
        assert m["accuracy"] > 0.85  # this dataset is very separable
        assert m["macro_f1"] > 0.85
        assert len(m["confusion_matrix"]) == 22
    assert summary["best_model"] in summary["models"]
    assert (tmp_path / "classification_metrics.json").exists()
    assert (tmp_path / "clf_random_forest.joblib").exists()


def test_persisted_model_predicts(tmp_path, split) -> None:
    import joblib

    Xtr, Xte, ytr, yte, le = split
    train_and_compare(Xtr, ytr, Xte, yte, list(le.classes_), tmp_path, use_mlflow=False, quick=True)
    model = joblib.load(tmp_path / "clf_logistic_regression.joblib")
    preds = model.predict(Xte)
    assert preds.shape[0] == len(Xte)
    assert set(np.unique(preds)) <= set(range(len(le.classes_)))


def test_reproducible_predictions(tmp_path, split) -> None:
    Xtr, Xte, ytr, yte, le = split
    a = build_candidates()["random_forest"]
    b = build_candidates()["random_forest"]
    a.fit(Xtr, ytr)
    b.fit(Xtr, ytr)
    assert np.array_equal(a.predict(Xte), b.predict(Xte))  # same seed -> same model
