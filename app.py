"""
app.py
------
Streamlit front-end for the trained classifiers.

Upload the test CSV, pick a model, and the app scores it live: the six metrics,
a confusion matrix, and the full classification report.
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

MODEL_DIR = "model"

st.set_page_config(page_title="Credit Risk Classifier Comparison",
                   page_icon="📊", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_resource
def load_models():
    """Read every saved pipeline plus the metadata written by train_models.py."""
    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        training_metrics = json.load(f)

    models = {}
    for name in training_metrics:
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        path = os.path.join(MODEL_DIR, f"{slug}.joblib")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models, meta, training_metrics


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


# --------------------------------------------------------------------- page
st.title("Credit Risk Classification — Model Comparison")
st.caption("ML Assignment 2 · Six classifiers trained on the German Credit dataset")

try:
    models, meta, training_metrics = load_models()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_models.py` first.")
    st.stop()

target_col = meta["target_column"]

# ---- Sidebar: upload + model choice -------------------------------------
st.sidebar.header("Controls")

# FEATURE (a): dataset upload
uploaded = st.sidebar.file_uploader(
    "Upload test data (CSV)", type=["csv"],
    help="Only the test split — the free Streamlit tier has limited memory.")

# FEATURE (b): model selection dropdown
model_name = st.sidebar.selectbox("Select model", list(models.keys()))

show_all = st.sidebar.checkbox("Compare all models at once", value=False)

st.sidebar.markdown("---")
st.sidebar.write(f"**Instances trained on:** {meta['n_instances']}")
st.sidebar.write(f"**Features:** {meta['n_features']}")

# ---- Data ----------------------------------------------------------------
if uploaded is None:
    st.info("Upload `test_data.csv` from the repository using the sidebar to "
            "score the models. The table below shows the metrics recorded at "
            "training time.")
    st.subheader("Metrics from training run")
    st.dataframe(pd.DataFrame(training_metrics).T.round(4), width="stretch")
    st.stop()

df = pd.read_csv(uploaded)
st.subheader("Uploaded data")
st.write(f"{df.shape[0]} rows × {df.shape[1]} columns")
st.dataframe(df.head(10), width="stretch")

if target_col not in df.columns:
    st.error(f"The uploaded file needs a `{target_col}` column to score against.")
    st.stop()

X = df[meta["feature_columns"]]
y = df[target_col]

# ---- Scoring -------------------------------------------------------------
if show_all:
    st.subheader("All models on the uploaded data")
    rows = {}
    for name, pipe in models.items():
        pred = pipe.predict(X)
        proba = pipe.predict_proba(X)[:, 1]
        rows[name] = compute_metrics(y, pred, proba)
    table = pd.DataFrame(rows).T.round(4)
    st.dataframe(table.style.highlight_max(axis=0, color="#c6efce"),
                 width="stretch")
    st.success(f"Best by MCC on this data: **{table['MCC'].idxmax()}**")

pipe = models[model_name]
y_pred = pipe.predict(X)
y_proba = pipe.predict_proba(X)[:, 1]
scores = compute_metrics(y, y_pred, y_proba)

# FEATURE (c): evaluation metrics
st.subheader(f"Evaluation metrics — {model_name}")
cols = st.columns(6)
for col, (label, value) in zip(cols, scores.items()):
    col.metric(label, f"{value:.4f}")

# FEATURE (d): confusion matrix and classification report
st.subheader("Confusion matrix and classification report")
left, right = st.columns([1, 1.3])

with left:
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Good", "Bad"], yticklabels=["Good", "Bad"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

with right:
    report = classification_report(y, y_pred, target_names=["Good", "Bad"],
                                   output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).T.round(4), width="stretch")

# ---- ROC curve -----------------------------------------------------------
st.subheader("ROC curve")
fpr, tpr, _ = roc_curve(y, y_proba)
fig2, ax2 = plt.subplots(figsize=(5, 3.6))
ax2.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {scores['AUC']:.4f})")
ax2.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
ax2.set_xlabel("False positive rate")
ax2.set_ylabel("True positive rate")
ax2.legend(loc="lower right")
st.pyplot(fig2)

# ---- Predictions download ------------------------------------------------
out = df.copy()
out["predicted"] = y_pred
out["probability_bad"] = y_proba.round(4)
st.download_button("Download predictions as CSV",
                   out.to_csv(index=False).encode(),
                   file_name="predictions.csv", mime="text/csv")
