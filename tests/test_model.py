from pathlib import Path

import joblib


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "ml"
    / "model.pkl"
)


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_can_be_loaded():

    model = joblib.load(
        MODEL_PATH
    )

    assert model is not None


def test_model_prediction():

    model = joblib.load(
        MODEL_PATH
    )

    sample = [
        [
            5.1,
            3.5,
            1.4,
            0.2,
        ]
    ]

    prediction = model.predict(sample)

    assert prediction.shape == (1,)

    assert prediction[0] in [0, 1, 2]


def test_model_probabilities():

    model = joblib.load(
        MODEL_PATH
    )

    sample = [
        [
            5.1,
            3.5,
            1.4,
            0.2,
        ]
    ]

    probabilities = model.predict_proba(
        sample
    )

    assert probabilities.shape == (1, 3)

    assert abs(
        probabilities[0].sum() - 1.0
    ) < 0.0001