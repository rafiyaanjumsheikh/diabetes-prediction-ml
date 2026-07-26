"""
Load the trained model and predict diabetes outcome for a new patient.

Run:
    python src/predict.py
"""

import os
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURE_ORDER = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]


def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    return model, scaler


def predict_patient(model, scaler, patient_dict):
    """patient_dict: dict with keys matching FEATURE_ORDER"""
    values = [patient_dict[feat] for feat in FEATURE_ORDER]
    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0][1]
    return pred, prob


if __name__ == "__main__":
    model, scaler = load_artifacts()

    # Example patient - edit these values to test different cases
    sample_patient = {
        "Pregnancies": 2,
        "Glucose": 130,
        "BloodPressure": 70,
        "SkinThickness": 25,
        "Insulin": 100,
        "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 35,
    }

    pred, prob = predict_patient(model, scaler, sample_patient)
    label = "Diabetic" if pred == 1 else "Not Diabetic"
    print(f"Input: {sample_patient}")
    print(f"Prediction: {label}  (probability of diabetes = {prob:.2%})")
