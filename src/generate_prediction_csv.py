import pickle

from pathlib import Path

import numpy as np
import pandas as pd

from src.train import MODEL_PATH


EXAMPLES_DIR = (
    Path(__file__).resolve().parents[1] / "examples"
)

rng = np.random.default_rng(42)


def generate_features(n, entire_home_share):

    entire_home = rng.random(n) < entire_home_share

    accommodates = np.where(
        entire_home,
        rng.integers(2, 7, size=n),
        rng.integers(1, 3, size=n),
    )

    bedrooms = np.where(
        entire_home,
        (accommodates + 1) // 2,
        1,
    )

    beds = np.where(
        entire_home,
        (accommodates + 1) // 2,
        1,
    )

    return pd.DataFrame({
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "beds": beds,
        "room_type": np.where(
            entire_home,
            "Entire home/apt",
            "Private room",
        ),
    })


def main():

    with open(MODEL_PATH, "rb") as file:
        pipeline = pickle.load(file)

    EXAMPLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configurations = [
        ("baseline_predictions.csv", 300, 0.35),
        ("new_predictions.csv", 200, 0.80),
    ]

    for filename, n, share in configurations:

        features = generate_features(n, share)

        features["predicted_price"] = np.round(
            pipeline.predict(features),
            2,
        )

        path = EXAMPLES_DIR / filename

        features.to_csv(
            path,
            index=False,
            float_format="%.2f",
        )

        print(
            f"{filename}: "
            f"{len(features)} rows, "
            f"mean prediction = "
            f"{features['predicted_price'].mean():.2f}"
        )


if __name__ == "__main__":
    main()