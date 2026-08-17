"""
train_models.py
---------------
Trains every classifier required by the assignment on one dataset, records the
six evaluation metrics for each, and writes out the artefacts the Streamlit app
needs (fitted pipelines, a held-out test CSV, and a metrics summary).

Run once from the project root:
    python train_models.py
"""

import json
import os

import urllib.request

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
MODEL_DIR = "model"
DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "german.csv")   # <-- point this at your own dataset
DATA_URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv")
TARGET_COL = "credit_risk"


def ensure_dataset():
    """Download the raw CSV on first run so a fresh clone works out of the box."""
    if os.path.exists(DATA_FILE):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"{DATA_FILE} not found — downloading from {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    print("Download complete.")


# ---------------------------------------------------------------- load data
def load_dataset():
    """Read the raw file and return a dataframe with a named target column."""
    column_names = [
        "checking_status", "duration_months", "credit_history", "purpose",
        "credit_amount", "savings_status", "employment_since",
        "installment_rate", "personal_status_sex", "other_debtors",
        "residence_since", "property", "age_years", "other_installments",
        "housing", "existing_credits", "job", "liable_people", "telephone",
        "foreign_worker", TARGET_COL,
    ]
    df = pd.read_csv(DATA_FILE, header=None, names=column_names)

    # Original encoding is 1 = good credit, 2 = bad credit.
    # Remap so that 1 marks the "bad credit" class we actually care about
    # catching, which makes precision/recall read the intuitive way.
    df[TARGET_COL] = (df[TARGET_COL] == 2).astype(int)
    return df


def build_preprocessor(X):
    """One-hot the categorical columns, standardise the numeric ones."""
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()

    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", StandardScaler(), numeric),
    ]), categorical, numeric


def get_models():
    """The classifiers required by Step 2, plus one extra ensemble."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000,
                                                  random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10,
                                                random_state=RANDOM_STATE),
        "kNN": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting (Ensemble)": GradientBoostingClassifier(
            random_state=RANDOM_STATE),
    }


def score_model(y_true, y_pred, y_proba):
    """All six metrics the assignment asks for."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "AUC": float(roc_auc_score(y_true, y_proba)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    ensure_dataset()

    df = load_dataset()
    print(f"Dataset loaded: {df.shape[0]} instances, {df.shape[1] - 1} features")
    print(f"Class balance:\n{df[TARGET_COL].value_counts().to_string()}\n")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Stratified split keeps the 70/30 class ratio intact in both halves
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows\n")

    preprocessor, categorical, numeric = build_preprocessor(X)
    print(f"{len(categorical)} categorical and {len(numeric)} numeric columns\n")

    results = {}
    for name, estimator in get_models().items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("clf", estimator),
        ])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results[name] = score_model(y_test, y_pred, y_proba)

        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(pipe, os.path.join(MODEL_DIR, f"{slug}.joblib"))
        print(f"{name:30s} acc={results[name]['Accuracy']:.4f} "
              f"auc={results[name]['AUC']:.4f} mcc={results[name]['MCC']:.4f}")

    # The app reads these back, so they have to live next to the models
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values
    test_df.to_csv("test_data.csv", index=False)

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump({"target_column": TARGET_COL,
                   "feature_columns": X.columns.tolist(),
                   "n_instances": int(df.shape[0]),
                   "n_features": int(df.shape[1] - 1)}, f, indent=2)

    print("\nComparison table\n")
    table = pd.DataFrame(results).T.round(4)
    print(table.to_string())
    table.to_csv(os.path.join(MODEL_DIR, "comparison_table.csv"))
    print(f"\nBest by MCC: {table['MCC'].idxmax()}")


if __name__ == "__main__":
    main()
