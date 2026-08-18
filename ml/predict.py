from pathlib import Path

import joblib


# --------------------------------------------------
# 1. Load trained model
# --------------------------------------------------

model_path = Path(__file__).parent / "model.pkl"

print(f"Loading model from: {model_path}")

model = joblib.load(model_path)

print("Model loaded successfully.")


# --------------------------------------------------
# 2. Sample input
# --------------------------------------------------

sample = [
    [
        5.1,  # sepal length
        3.5,  # sepal width
        1.4,  # petal length
        0.2,  # petal width
    ]
]


# --------------------------------------------------
# 3. Make prediction
# --------------------------------------------------

prediction = model.predict(sample)

probabilities = model.predict_proba(sample)


# --------------------------------------------------
# 4. Get class name
# --------------------------------------------------

class_names = [
    "setosa",
    "versicolor",
    "virginica",
]

predicted_class = class_names[prediction[0]]

confidence = probabilities[0][prediction[0]]


# --------------------------------------------------
# 5. Display result
# --------------------------------------------------

print("\n========== PREDICTION ==========")

print(f"Input: {sample[0]}")

print(f"Prediction: {predicted_class}")

print(f"Confidence: {confidence:.4f}")

print("\nClass probabilities:")

for class_name, probability in zip(
    class_names,
    probabilities[0],
):
    print(
        f"{class_name}: {probability:.4f}"
    )