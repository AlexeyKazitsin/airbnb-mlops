import pickle

import numpy as np
import pandas as pd
import pytest

from src.train import build_pipeline


@pytest.fixture
def training_data():
    X = pd.DataFrame({
        "accommodates": [1, 2, 2, 4, 6, 8],
        "bedrooms": [1, 1, np.nan, 2, 3, 4],
        "beds": [1, 2, 2, np.nan, 4, 5],
        "room_type": [
            "Private room",
            "Private room",
            "Shared room",
            "Entire home/apt",
            "Entire home/apt",
            "Entire home/apt",
        ],
    })

    y = pd.Series([50, 80, 60, 150, 250, 350])

    return X, y


@pytest.fixture
def prediction_data():
    return pd.DataFrame({
        "accommodates": [2, 4, 6],
        "bedrooms": [1, np.nan, 3],
        "beds": [2, 3, np.nan],
        "room_type": [
            "Private room",
            "Unknown room type",
            "Entire home/apt",
        ],
    })


@pytest.fixture
def fitted_pipeline(training_data):
    X, y = training_data

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    return pipeline


@pytest.fixture
def model_file(tmp_path, fitted_pipeline):
    path = tmp_path / "model.pkl"

    with open(path, "wb") as file:
        pickle.dump(
            fitted_pipeline,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    return path