"""
Simple Flask web app to demo the Diabetes Prediction model in a browser.

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import joblib
import numpy as np
from flask import Flask, request, render_template_string

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

PAGE = """
<!doctype html>
<html>
<head>
    <title>Diabetes Prediction</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 500px; margin: 40px auto; }
        h1 { color: #2c3e50; }
        label { display: block; margin-top: 10px; }
        input { width: 100%; padding: 6px; box-sizing: border-box; }
        button { margin-top: 20px; padding: 10px 20px; background: #2c7be5; color: white; border: none; border-radius: 4px; cursor: pointer; }
        .result { margin-top: 20px; padding: 15px; border-radius: 6px; font-weight: bold; }
        .diabetic { background: #fdecea; color: #b71c1c; }
        .not-diabetic { background: #eafaf1; color: #1e8449; }
    </style>
</head>
<body>
    <h1>Diabetes Prediction</h1>
    <form method="POST">
        {% for f in features %}
            <label>{{ f }}</label>
            <input type="number" step="any" name="{{ f }}" value="{{ values.get(f, '') }}" required>
        {% endfor %}
        <button type="submit">Predict</button>
    </form>
    {% if result %}
        <div class="result {{ 'diabetic' if result.pred == 1 else 'not-diabetic' }}">
            Prediction: {{ 'Diabetic' if result.pred == 1 else 'Not Diabetic' }}
            (probability: {{ '%.1f' % (result.prob * 100) }}%)
        </div>
    {% endif %}
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    values = {}
    if request.method == "POST":
        values = {f: request.form.get(f) for f in FEATURES}
        X = np.array([float(values[f]) for f in FEATURES]).reshape(1, -1)
        X_scaled = scaler.transform(X)
        pred = int(model.predict(X_scaled)[0])
        prob = float(model.predict_proba(X_scaled)[0][1])
        result = {"pred": pred, "prob": prob}
    return render_template_string(PAGE, features=FEATURES, values=values, result=result)


if __name__ == "__main__":
    app.run(debug=True)
