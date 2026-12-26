import argparse
from functools import lru_cache
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a California house value.")
    parser.add_argument("--model", type=Path, default=Path("models/house_price_model.joblib"))
    parser.add_argument("--med-inc", type=float, required=True)
    parser.add_argument("--house-age", type=float, required=True)
    parser.add_argument("--ave-rooms", type=float, required=True)
    parser.add_argument("--ave-bedrms", type=float, required=True)
    parser.add_argument("--population", type=float, required=True)
    parser.add_argument("--ave-occupancy", type=float, required=True)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    return parser.parse_args()


def build_feature_row(values: Dict[str, float], feature_names: list[str]) -> pd.DataFrame:
    """Convert a dictionary of dataset feature names into a model-ready row."""
    missing = [name for name in feature_names if name not in values]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    return pd.DataFrame([[values[name] for name in feature_names]], columns=feature_names)


@lru_cache(maxsize=4)
def load_model(model_path: Path, modified_ns: int = 0) -> Dict[str, object]:
    """Load a model bundle; reload if the file changes."""
    return joblib.load(model_path)


def predict_house(values: Dict[str, float], model_path: Path) -> float:
    """Use a cached model bundle and return a predicted dollar value."""
    bundle = load_model(model_path, model_path.stat().st_mtime_ns)
    features = build_feature_row(values, bundle["feature_names"])
    predicted_units = float(bundle["model"].predict(features)[0])
    return predicted_units * 100_000


def cli_values(args: argparse.Namespace) -> Dict[str, float]:
    """Map CLI argument names to dataset feature names."""
    return {
        "MedInc": args.med_inc,
        "HouseAge": args.house_age,
        "AveRooms": args.ave_rooms,
        "AveBedrms": args.ave_bedrms,
        "Population": args.population,
        "AveOccup": args.ave_occupancy,
        "Latitude": args.latitude,
        "Longitude": args.longitude,
    }


def main() -> None:
    args = parse_args()
    predicted_dollars = predict_house(cli_values(args), args.model)
    print(f"Predicted median house value: ${predicted_dollars:,.0f}")


if __name__ == "__main__":
    main()

