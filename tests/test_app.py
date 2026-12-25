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
