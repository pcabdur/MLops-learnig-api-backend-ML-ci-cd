from pathlib import Path

import joblib


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "ml"
    / "model.pkl"
)


class ModelService:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

    def predict(self, features: list[float]):
        prediction = self.model.predict(
            [features]
        )

        probabilities = self.model.predict_proba(
            [features]
        )

        return prediction, probabilities

    def is_loaded(self) -> bool:
        return self.model is not None