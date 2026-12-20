import pickle

import numpy as np


def test_pipeline_preprocessing(
    fitted_pipeline,
    prediction_data,
):
    preprocessor = fitted_pipeline.named_steps[
        "preprocessor"
    ]

    transformed = preprocessor.transform(
        prediction_data
    )

    # 3 числовых признака + 3 категории room_type
    assert transformed.shape == (3, 6)

    # пропуски успешно обработаны
    assert np.isfinite(transformed).all()

    # неизвестная категория обработана без ошибок
    assert np.all(transformed[1, 3:] == 0)


def test_pipeline_predictions(
    fitted_pipeline,
    prediction_data,
):
    predictions = fitted_pipeline.predict(
        prediction_data
    )

    assert predictions.shape == (
        len(prediction_data),
    )

    assert np.isfinite(predictions).all()


def test_pipeline_save_and_load(
    fitted_pipeline,
    model_file,
    prediction_data,
):
    predictions_before = fitted_pipeline.predict(
        prediction_data
    )

    with open(model_file, "rb") as file:
        loaded_pipeline = pickle.load(file)

    predictions_after = loaded_pipeline.predict(
        prediction_data
    )

    np.testing.assert_allclose(
        predictions_before,
        predictions_after,
    )