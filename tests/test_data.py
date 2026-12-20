from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src import data


def test_read_s3_csv(monkeypatch):
    csv_content = (
        "accommodates,bedrooms,beds,room_type,price\n"
        "2,1,1,Private room,100\n"
        "4,2,3,Entire home/apt,200\n"
    )

    mock_s3 = Mock()

    mock_s3.get_object.return_value = {
        "Body": BytesIO(csv_content.encode("utf-8"))
    }

    mock_client = Mock(return_value=mock_s3)

    monkeypatch.setattr(
        data.boto3,
        "client",
        mock_client,
    )

    monkeypatch.setattr(
        data,
        "load_dotenv",
        lambda: None,
    )

    fake_env = {
        "S3_ENDPOINT_URL": "https://example.com",
        "S3_REGION": "test-region",
        "AWS_ACCESS_KEY_ID": "test-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret",
        "S3_BUCKET": "test-bucket",
        "S3_KEY": "test.csv",
    }

    for key, value in fake_env.items():
        monkeypatch.setenv(key, value)

    df = data.read_s3_csv()

    assert df.shape == (2, 5)
    assert df["price"].tolist() == [100, 200]

    mock_client.assert_called_once_with(
        "s3",
        endpoint_url="https://example.com",
        region_name="test-region",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
    )

    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv",
    )


def test_prepare_data():
    raw = pd.DataFrame({
        "accommodates": ["2", "4", "2", "1", "3", "2"],
        "bedrooms": ["1", "bad", "1", "1", "2", "1"],
        "beds": ["2", "-inf", "1", "1", "2", "1"],
        "room_type": ["Private room"] * 6,
        "price": [
            "$1,200.50",
            "85",
            "invalid",
            "0",
            "-50",
            "inf",
        ],
    })

    X, y = data.prepare_data(raw)

    assert list(X.columns) == data.FEATURES

    assert len(X) == 2
    assert len(y) == 2

    assert y.tolist() == [1200.5, 85.0]

    assert X.loc[0, "accommodates"] == 2
    assert X.loc[1, "accommodates"] == 4

    assert np.isnan(X.loc[1, "bedrooms"])
    assert np.isnan(X.loc[1, "beds"])

    # исходные данные не должны изменяться
    assert raw.loc[0, "price"] == "$1,200.50"