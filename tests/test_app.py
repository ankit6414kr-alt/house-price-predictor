import pytest

from app import app, parse_request_values


def test_parse_request_values_maps_frontend_fields():
    payload = {
        "med_inc": "5.5",
        "house_age": "30",
        "ave_rooms": "6",
        "ave_bedrms": "1",
        "population": "1500",
        "ave_occupancy": "3",
        "latitude": "34",
        "longitude": "-118",
    }

    values = parse_request_values(payload)

    assert values["MedInc"] == 5.5
    assert values["AveOccup"] == 3


def test_api_rejects_invalid_json():
    client = app.test_client()

    response = client.post("/api/predict", json={"med_inc": "not-a-number"})

    assert response.status_code == 400
    assert "error" in response.get_json()


def test_frontend_page_loads():
    client = app.test_client()

    response = client.get("/")

    assert response.status_code == 200
    assert b"Estimate a California house value" in response.data
    assert b"Bay Area" in response.data
    assert b"Typical error: about" in response.data


def test_api_predicts_with_bundled_model():
    client = app.test_client()
    payload = {
        "med_inc": "5.5",
        "house_age": "30",
        "ave_rooms": "6",
        "ave_bedrms": "1",
        "population": "1500",
        "ave_occupancy": "3",
        "latitude": "34",
        "longitude": "-118",
    }

    response = client.post("/api/predict", json=payload)

    assert response.status_code == 200
    prediction = response.get_json()["prediction"]
    assert 200_000 < prediction < 300_000


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_parse_request_values_rejects_non_finite_numbers(value):
    payload = {
        "med_inc": value,
        "house_age": "30",
        "ave_rooms": "6",
        "ave_bedrms": "1",
        "population": "1500",
        "ave_occupancy": "3",
        "latitude": "34",
        "longitude": "-118",
    }

    with pytest.raises(ValueError, match="finite number"):
        parse_request_values(payload)


@pytest.mark.parametrize("field", ["ave_rooms", "ave_bedrms", "ave_occupancy"])
def test_parse_request_values_rejects_non_positive_household_values(field):
    payload = {
        "med_inc": "5.5",
        "house_age": "30",
        "ave_rooms": "6",
        "ave_bedrms": "1",
        "population": "1500",
        "ave_occupancy": "3",
        "latitude": "34",
        "longitude": "-118",
    }
    payload[field] = "-5"

    with pytest.raises(ValueError, match="above 0"):
        parse_request_values(payload)
