
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# __define-ocg__: Train and evaluate the gesture recognition model.

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "dataset" / "processed" / "landmarks.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "gesture_model.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("RANDOM FOREST MODEL TRAINING")
print("=" * 50)

# Load dataset
if not CSV_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

# Separate features and labels
X = df.drop("label", axis=1)
y = df["label"]

print("\nTotal samples:", len(X))
print("Total features:", X.shape[1])
print("Gesture classes:", sorted(y.unique()))

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

# Train model
print("\nTraining model...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model and feature information
model_data = {
    "model": model,
    "feature_columns": list(X.columns),
    "classes": list(model.classes_)
}

joblib.dump(model_data, MODEL_PATH)

print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETED")
print("=" * 50)

print("Model saved at:", MODEL_PATH)
print("Training completed successfully!")
