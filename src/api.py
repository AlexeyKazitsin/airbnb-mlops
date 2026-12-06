import logging
import math
import os
import pickle

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field


MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "artifacts/model.pkl")
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    accommodates: int = Field(
        ge=1,
        description="Number of guests",
    )

    bedrooms: int | None = Field(
        default=None,
        ge=0,
        description="Number of bedrooms",
    )

    beds: int | None = Field(
        default=None,
        ge=0,
        description="Number of beds",
    )

    room_type: str = Field(
        min_length=1,
        description="Type of accommodation",
    )


class PredictionResponse(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """агружает обученную модель один раз при запуске приложения."""

    logger.info("Loading model from: %s", MODEL_PATH)

    with open(MODEL_PATH, "rb") as file:
        app.state.model = pickle.load(file)

    logger.info("Model loaded successfully")

    yield

    logger.info("API shutting down")


app = FastAPI(
    title="Airbnb Price Prediction API",
    description=(
        "REST API for predicting Airbnb rental prices "
        "using a trained sklearn Pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "service": "Airbnb Price Prediction API",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": hasattr(
            request.app.state,
            "model",
        ),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    payload: PredictionRequest,
    request: Request,
):
    """Прогнозирует стоимость аренды без переобучения модели"""

    features = pd.DataFrame([
        payload.model_dump()
    ])

    # Convert optional numeric values to NaN
    for column in ["accommodates", "bedrooms", "beds"]:
        features[column] = (
            pd.to_numeric(
                features[column],
                errors="coerce",
            )
            .astype(float)
            .fillna(np.nan)
        )

    model = request.app.state.model

    prediction = float(
        model.predict(features)[0]
    )

    if not math.isfinite(prediction):
        raise HTTPException(
            status_code=500,
            detail="Model returned an invalid prediction",
        )

    return PredictionResponse(
        predicted_price=round(prediction, 2)
    )
