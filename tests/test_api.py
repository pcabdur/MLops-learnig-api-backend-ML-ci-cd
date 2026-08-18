from fastapi.testclient import TestClient

from backend.app import app


client = TestClient(app)


def test_root():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "ML Ops Learning API"


def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["model_loaded"] is True


def test_prediction():

    response = client.post(
        "/predict",
        json={
            "features": [
                5.1,
                3.5,
                1.4,
                0.2,
            ]
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [
        "setosa",
        "versicolor",
        "virginica",
    ]

    assert 0.0 <= data["confidence"] <= 1.0

    assert "class_probabilities" in data

    assert "model_version" in data


def test_prediction_invalid_feature_count():

    response = client.post(
        "/predict",
        json={
            "features": [
                5.1,
                3.5,
            ]
        },
    )

    assert response.status_code == 422


def test_prediction_too_many_features():

    response = client.post(
        "/predict",
        json={
            "features": [
                5.1,
                3.5,
                1.4,
                0.2,
                999.0,
            ]
        },
    )

    assert response.status_code == 422


def test_prediction_invalid_type():

    response = client.post(
        "/predict",
        json={
            "features": [
                "hello",
                3.5,
                1.4,
                0.2,
            ]
        },
    )

    assert response.status_code == 422