import os

import boto3
import numpy as np
import pandas as pd

from dotenv import load_dotenv


NUMERIC_FEATURES = [
    "accommodates",
    "bedrooms",
    "beds",
]

CATEGORICAL_FEATURES = [
    "room_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "price"


def read_s3_csv() -> pd.DataFrame:

    load_dotenv()

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["S3_REGION"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    )

    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"],
    )

    with response["Body"] as body:
        return pd.read_csv(body)


def prepare_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    
    data = df[FEATURES + [TARGET]].copy()

    data[TARGET] = pd.to_numeric(
        data[TARGET]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False),
        errors="coerce",
    )

    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data[NUMERIC_FEATURES + [TARGET]] = (
        data[NUMERIC_FEATURES + [TARGET]]
        .replace([np.inf, -np.inf], np.nan)
    )

    data = data.dropna(subset=[TARGET])
    data = data[data[TARGET] > 0].copy()

    X = data[FEATURES]
    y = data[TARGET]

    return X, y
