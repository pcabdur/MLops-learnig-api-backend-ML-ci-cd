from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.model_service import ModelService
from backend.schemas import (
    PredictionRequest,
    PredictionResponse,
)


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="ML Ops Learning API",
    description="Machine learning inference API",
    version="1.0.0",
)


# --------------------------------------------------
# CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        # Vite development server
        "http://localhost:5173",
        "http://127.0.0.1:5173",

        # Docker/Nginx frontend
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Model
# --------------------------------------------------

model_service = ModelService()


# --------------------------------------------------
# Model classes
# --------------------------------------------------

CLASS_NAMES = [
    "setosa",
    "versicolor",
    "virginica",
]

MODEL_VERSION = "v1.0.0"


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "ML Ops Learning API",
        "version": MODEL_VERSION,
        "docs": "/docs",
        "health": "/health",
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model_service.is_loaded(),
        "model_version": MODEL_VERSION,
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(request: PredictionRequest):

    prediction, probabilities = (
        model_service.predict(
            request.features
        )
    )

    predicted_index = int(
        prediction[0]
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        probabilities[0][predicted_index]
    )

    class_probabilities = {
        class_name: float(probability)
        for class_name, probability in zip(
            CLASS_NAMES,
            probabilities[0],
        )
    }

    return PredictionResponse(
        prediction=predicted_class,
        confidence=confidence,
        class_probabilities=class_probabilities,
        model_version=MODEL_VERSION,
    )