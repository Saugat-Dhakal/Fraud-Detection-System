
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "Running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_missing_features():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_prediction_invalid_amount():
    payload = {
        "Time": 1000,
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": -10
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_valid_prediction():

    payload = {
        "Time": 1000,
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": 100
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert "fraud_probability" in result
    assert "threshold" in result
    assert "prediction" in result
    assert "result" in result

    assert 0 <= result["fraud_probability"] <= 1
    assert result["prediction"] in [0, 1]
