"""
Diabetes Prediction using Machine Learning
--------------------------------------------
Loads the Pima Indians Diabetes dataset, performs EDA, preprocesses data,
trains multiple classifiers, compares them, and saves the best model.

Run:
    python src/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # allows saving plots without a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "diabetes.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df):
    # Columns where 0 is not a physiologically valid value -> treat as missing
    cols_with_invalid_zero = [
        "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"
    ]
    df[cols_with_invalid_zero] = df[cols_with_invalid_zero].replace(0, np.nan)
    # Fill missing values with median of each column
    for col in cols_with_invalid_zero:
        df[col] = df[col].fillna(df[col].median())
    return df


def run_eda(df):
    # Class distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(x="Outcome", data=df)
    plt.title("Class Distribution (0 = No Diabetes, 1 = Diabetes)")
    plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), bbox_inches="tight")
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), bbox_inches="tight")
    plt.close()

    # Feature distributions
    df.hist(figsize=(12, 10), bins=20)
    plt.suptitle("Feature Distributions")
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_distributions.png"), bbox_inches="tight")
    plt.close()

    print("EDA plots saved to outputs/")


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=9),
    }

    results = []
    fitted_models = {}

    plt.figure(figsize=(7, 6))

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        results.append({
            "Model": name, "Accuracy": acc, "Precision": prec,
            "Recall": rec, "F1 Score": f1
        })
        fitted_models[name] = model

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

        print(f"\n{name}")
        print(classification_report(y_test, preds, target_names=["No Diabetes", "Diabetes"]))

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Model Comparison")
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), bbox_inches="tight")
    plt.close()

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
    print("\nModel comparison:\n", results_df.to_string(index=False))

    return results_df, fitted_models


def save_best_model(results_df, fitted_models, X_test, y_test):
    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name} (Accuracy = {results_df.iloc[0]['Accuracy']:.4f})")

    # Confusion matrix for best model
    preds = best_model.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Diabetes", "Diabetes"],
                yticklabels=["No Diabetes", "Diabetes"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_best_model.png"), bbox_inches="tight")
    plt.close()

    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    with open(os.path.join(MODEL_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)
    print(f"Saved best model to models/best_model.pkl")


def main():
    df = load_data()
    df = clean_data(df)
    run_eda(df)

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    results_df, fitted_models = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    save_best_model(results_df, fitted_models, X_test_scaled, y_test)


if __name__ == "__main__":
    main()
