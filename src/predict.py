import argparse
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


def build_feature_row(args: argparse.Namespace, feature_names: list[str]) -> pd.DataFrame:
    """Convert CLI arguments into a model-ready row."""
    values: Dict[str, float] = {
        "MedInc": args.med_inc,
        "HouseAge": args.house_age,
        "AveRooms": args.ave_rooms,
        "AveBedrms": args.ave_bedrms,
        "Population": args.population,
        "AveOccup": args.ave_occupancy,
        "Latitude": args.latitude,
        "Longitude": args.longitude,
    }
    missing = [name for name in feature_names if name not in values]
    if missing:
        raise ValueError(f"Model expects unknown features: {missing}")
    return pd.DataFrame([[values[name] for name in feature_names]], columns=feature_names)


def main() -> None:
    args = parse_args()
    bundle = joblib.load(args.model)
    features = build_feature_row(args, bundle["feature_names"])
    predicted_units = float(bundle["model"].predict(features)[0])
    predicted_dollars = predicted_units * 100_000
    print(f"Predicted median house value: ${predicted_dollars:,.0f}")


if __name__ == "__main__":
    main()

