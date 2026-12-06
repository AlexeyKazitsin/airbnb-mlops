import logging
import os
import pickle

from pathlib import Path

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    read_s3_csv,
    prepare_data,
)


RANDOM_STATE = 42
TEST_SIZE = 0.2

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "artifacts/model.pkl")
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def build_pipeline() -> Pipeline:

    numeric_transformer = SimpleImputer(
        strategy="median",
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ],
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ],
    )


def main() -> None:
    """Запуск всего процесса обучения модели"""

    logger.info("Starting model training")

    # 1. Load data
    logger.info("Loading data from S3")

    df = read_s3_csv()

    logger.info("Dataset shape: %s", df.shape)

    # 2. Prepare data
    X, y = prepare_data(df)

    logger.info("Rows after cleaning: %d", len(X))

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    logger.info("Train shape: %s", X_train.shape)
    logger.info("Test shape: %s", X_test.shape)

    # 4. Build and train pipeline
    pipeline = build_pipeline()

    logger.info("Fitting pipeline")

    pipeline.fit(X_train, y_train)

    # 5. Оценка модели
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    logger.info("MAE: %.2f", mae)
    logger.info("RMSE: %.2f", rmse)
    logger.info("R2: %.4f", r2)

    # 6. Сохраняем пайплайн
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = MODEL_PATH.with_suffix(".tmp")

    with open(temporary_path, "wb") as file:
        pickle.dump(
            pipeline,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    temporary_path.replace(MODEL_PATH)

    logger.info("Модель сохранена в: %s", MODEL_PATH)

    logger.info(
        "Model size: %.2f KB",
        MODEL_PATH.stat().st_size / 1024,
    )

    logger.info("Обучение успешно завершено")


if __name__ == "__main__":
    main()
