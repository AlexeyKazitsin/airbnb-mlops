import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src import api


@pytest.fixture
def client(monkeypatch, model_file):
    monkeypatch.setattr(
        api,
        "MODEL_PATH",
        model_file,
    )

    with TestClient(api.app) as test_client:
        yield test_client


def test_predict(client, fitted_pipeline):
    payload = {
        "accommodates": 4,
        "bedrooms": 2,
        "beds": 3,
        "room_type": "Entire home/apt",
    }

    response = client.post(
        "/predict",
        json=payload,
    )

    expected = round(
        float(
            fitted_pipeline.predict(
                pd.DataFrame([payload])
            )[0]
        ),
        2,
    )

    assert response.status_code == 200

    assert response.json() == {
        "predicted_price": expected
    }



def test_predict_missing_optional_features(
    client,
    fitted_pipeline,
):
    payload = {
        "accommodates": 2,
        "room_type": "Private room",
    }

    response = client.post(
        "/predict",
        json=payload,
    )

    expected_features = pd.DataFrame([{
        **payload,
        "bedrooms": np.nan,
        "beds": np.nan,
    }])

    expected = round(
        float(
            fitted_pipeline.predict(
                expected_features
            )[0]
        ),
        2,
    )

    assert response.status_code == 200

    assert response.json() == {
        "predicted_price": expected
    }


@pytest.mark.parametrize(
    "payload",
    [
        {
            "accommodates": 0,
            "room_type": "Private room",
        },
        {
            "accommodates": 2,
            "room_type": "",
        },
    ],
)
def test_predict_invalid_input(client, payload):
    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
    }