import argparse

import numpy as np
from sklearn.datasets import make_regression

from src.predict import build_feature_row, load_model
from src.train import build_model, evaluate_model, train_and_compare


def test_build_model_returns_supported_models():
    assert build_model("linear") is not None
    assert build_model("random_forest") is not None


def test_evaluate_model_returns_all_metrics():
    features, target = make_regression(
        n_samples=100,
        n_features=4,
        noise=0.1,
        random_state=42,
    )
    model = build_model("linear")
    model.fit(features, target)

    metrics = evaluate_model(model, features, target)

    assert set(metrics) == {"rmse", "mae", "r2"}
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["r2"] > 0.9


def test_build_feature_row_uses_dataset_feature_names():
    args = argparse.Namespace(
        med_inc=5.5,
        house_age=30,
        ave_rooms=6,
        ave_bedrms=1,
        population=1500,
        ave_occupancy=3,
        latitude=34,
        longitude=-118,
    )
    feature_names = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
    ]

    values = {
        "MedInc": args.med_inc,
        "HouseAge": args.house_age,
        "AveRooms": args.ave_rooms,
        "AveBedrms": args.ave_bedrms,
        "Population": args.population,
        "AveOccup": args.ave_occupancy,
        "Latitude": args.latitude,
        "Longitude": args.longitude,
    }
    row = build_feature_row(values, feature_names)

    assert row.columns.tolist() == feature_names
    assert row.iloc[0]["AveOccup"] == 3


def test_train_and_compare_uses_cross_validation_results():
    features, target = make_regression(
        n_samples=100,
        n_features=4,
        noise=0.1,
        random_state=42,
    )

    model, results = train_and_compare(features, target)

    assert model is not None
    assert set(results) == {"linear", "random_forest"}
    assert all("cv_rmse" in metrics for metrics in results.values())


def test_load_model_caches_by_path(monkeypatch, tmp_path):
    calls = []
    model_path = tmp_path / "model.joblib"

    def fake_load(path):
        calls.append(path)
        return {"model": "cached"}

    monkeypatch.setattr("src.predict.joblib.load", fake_load)
    load_model.cache_clear()

    assert load_model(model_path) == {"model": "cached"}
    assert load_model(model_path) == {"model": "cached"}
    assert calls == [model_path]


def test_load_model_reloads_when_file_changes(monkeypatch, tmp_path):
    calls = []
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"model")

    def fake_load(path):
        calls.append(path)
        return {"model": len(calls)}

    monkeypatch.setattr("src.predict.joblib.load", fake_load)
    load_model.cache_clear()

    first = load_model(model_path, model_path.stat().st_mtime_ns)
    model_path.write_bytes(b"updated")
    second = load_model(model_path, model_path.stat().st_mtime_ns)

    assert first == {"model": 1}
    assert second == {"model": 2}
    assert calls == [model_path, model_path]

