from pathlib import Path
import json

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
# thisis used for spliting that data set into tesing and trainging 

import joblib
# used to save model

 # --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
print(" Loading Iris dataset...")
iris= load_iris()
x = iris.data
y= iris.target

print(f"Sample:{len(x)}")
print(f"Features: {x.shape[1]}")
print(f"Classes: {iris.target_names}")

# --------------------------------------------------
# 2. Train/Test split
# --------------------------------------------------

x_train,x_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print(f"Training samples: {len(x_train)}")
print(f"Tesing samples: {len(x_test)}")



# --------------------------------------------------
# 3. Create model
# --------------------------------------------------

model=RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)

# --------------------------------------------------
# 4. Train
# --------------------------------------------------


print("\nTraining model...")
model.fit(x_train, y_train)
print("Training complete.")


# --------------------------------------------------
# 5. Prediction
# --------------------------------------------------

y_pred=model.predict(x_test)


# --------------------------------------------------
# 6. Calculate metrics
# --------------------------------------------------

accuracy =accuracy_score(y_test,y_pred)

precision=precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

cm = confusion_matrix(y_test, y_pred)

# --------------------------------------------------
# 7. Print metrics
# --------------------------------------------------


print("\n========== MODEL METRICS ==========")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)


# --------------------------------------------------
# 8. Save model
# --------------------------------------------------

model_path=Path(__file__).parent / "model.pkl"

joblib.dump(model,model_path)
print(f"\nModel save to:{model_path}")

# --------------------------------------------------
# 9. Save metrics
# --------------------------------------------------


metrics = {
    "model": "RandomForestClassifier",
    "dataset": "Iris",
    "test_size": 0.2,
    "random_state": 42,
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "confusion_matrix": cm.tolist(),
}

metrics_path=Path(__file__).parent / "metrics.json"
with open(metrics_path,"w") as f:
    json.dump(metrics,f,indent=4)
print(f"Metrics save ro :{metrics_path}")
print("\nTraining pipline compleat sucessfully.")