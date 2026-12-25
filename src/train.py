import argparse
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from src.data import load_housing_data, split_housing_data


def build_model(model_name: str) -> RegressorMixin:
    """Create one of the supported regression models."""
    if model_name == "linear":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("regression", LinearRegression()),
            ]
        )

    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def evaluate_model(model: RegressorMixin, features: pd.DataFrame, target: pd.Series) -> Dict[str, float]:
    """Calculate regression metrics on a dataset."""
    predictions = model.predict(features)
    return {
        "rmse": float(np.sqrt(mean_squared_error(target, predictions))),
        "mae": float(mean_absolute_error(target, predictions)),
        "r2": float(r2_score(target, predictions)),
    }


def train_and_compare(
    features: pd.DataFrame,
    target: pd.Series,
) -> Tuple[RegressorMixin, Dict[str, Dict[str, float]]]:
    """Train both models and return the model with the lowest RMSE."""
    train_x, test_x, train_y, test_y = split_housing_data(features, target)
    results: Dict[str, Dict[str, float]] = {}
    trained_models: Dict[str, RegressorMixin] = {}

    for name in ("linear", "random_forest"):
        model = build_model(name)
        model.fit(train_x, train_y)
        trained_models[name] = model
        results[name] = evaluate_model(model, test_x, test_y)

    best_name = min(results, key=lambda name: results[name]["rmse"])
    return trained_models[best_name], results


def save_model(model: RegressorMixin, feature_names: list[str], output_path: Path) -> None:
    """Persist a model and the metadata needed for prediction."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "target_units": "hundreds_of_thousands_of_dollars",
        },
        output_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare house-price models.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/house_price_model.joblib"),
        help="Where to save the best model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features, target = load_housing_data()
    model, results = train_and_compare(features, target)
    save_model(model, list(features.columns), args.output)

    print("Test-set results:")
    for name, metrics in results.items():
        print(
            f"  {name}: RMSE={metrics['rmse']:.3f}, "
            f"MAE={metrics['mae']:.3f}, R2={metrics['r2']:.3f}"
        )
    print(f"\nSaved the best model to {args.output}")


if __name__ == "__main__":
    main()

