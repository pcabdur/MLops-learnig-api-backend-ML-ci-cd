from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Four Iris measurements",
    )


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    class_probabilities: dict[str, float]
    model_version: str