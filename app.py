import math
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request

from src.predict import predict_house


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"

FEATURE_NAMES = {
    "med_inc": "MedInc",
    "house_age": "HouseAge",
    "ave_rooms": "AveRooms",
    "ave_bedrms": "AveBedrms",
    "population": "Population",
    "ave_occupancy": "AveOccup",
    "latitude": "Latitude",
    "longitude": "Longitude",
}

app = Flask(__name__)


def parse_request_values(payload: Dict[str, Any]) -> Dict[str, float]:
    """Validate and convert API input to model feature values."""
    missing = [name for name in FEATURE_NAMES if name not in payload]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")

    values: Dict[str, float] = {}
    for request_name, feature_name in FEATURE_NAMES.items():
        raw_value = payload[request_name]
        if isinstance(raw_value, bool):
            raise ValueError(f"{request_name} must be a number")
        try:
            values[feature_name] = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{request_name} must be a number") from None
        if not math.isfinite(values[feature_name]):
            raise ValueError(f"{request_name} must be a finite number")

    if values["Latitude"] < -90 or values["Latitude"] > 90:
        raise ValueError("latitude must be between -90 and 90")
    if values["Longitude"] < -180 or values["Longitude"] > 180:
        raise ValueError("longitude must be between -180 and 180")
    if values["Population"] < 0:
        raise ValueError("population cannot be negative")
    for feature_name, request_name in (
        ("AveRooms", "ave_rooms"),
        ("AveBedrms", "ave_bedrms"),
        ("AveOccup", "ave_occupancy"),
    ):
        if values[feature_name] <= 0:
            raise ValueError(f"{request_name} must be above 0")

    return values


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    try:
        values = parse_request_values(payload)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    if not MODEL_PATH.is_file():
        return jsonify(
            {"error": "Model not found. Run 'py -m src.train' first."}
        ), 503

    prediction = predict_house(values, MODEL_PATH)
    return jsonify(
        {
            "prediction": round(prediction, 2),
            "formatted_prediction": f"${prediction:,.0f}",
        }
    )


if __name__ == "__main__":
    app.run()
