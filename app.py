import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Intelligent Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    artifacts = {}

    synthetic_model = ROOT / "models/best_model.joblib"
    synthetic_features = ROOT / "models/features.joblib"
    synthetic_report = ROOT / "reports/metrics.json"

    real_model = ROOT / "models/real_data_best_model.joblib"
    real_features = ROOT / "models/real_data_features.joblib"
    real_report = ROOT / "reports/real_data_metrics.json"

    if synthetic_model.exists() and synthetic_features.exists():
        artifacts["Synthetic Demo"] = {
            "model": joblib.load(synthetic_model),
            "features": joblib.load(synthetic_features),
            "report": json.load(open(synthetic_report)) if synthetic_report.exists() else {}
        }

    if real_model.exists() and real_features.exists():
        report = json.load(open(real_report)) if real_report.exists() else {}
        artifacts["Real Kaggle Data"] = {
            "model": joblib.load(real_model),
            "features": joblib.load(real_features),
            "report": report,
            "threshold": report.get("threshold_selected_on_validation", 0.5)
        }

    return artifacts

try:
    artifacts = load_artifacts()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

if not artifacts:
    st.error("No trained model artifacts found. Train a model first.")
    st.stop()

st.title("🛡️ Intelligent Fraud Detection System")
st.caption("Machine Learning • Transaction Risk Analysis • Batch Prediction")

selected = st.sidebar.selectbox("Choose Model", list(artifacts.keys()))
artifact = artifacts[selected]
model = artifact["model"]
features = artifact["features"]
report = artifact["report"]
threshold = artifact.get("threshold", 0.5)

st.sidebar.markdown("---")
st.sidebar.write(f"**Selected model:** {selected}")
st.sidebar.write(f"**Features required:** {len(features)}")
st.sidebar.write(f"**Fraud threshold:** {threshold:.4f}")

tabs = st.tabs([
    "Dashboard",
    "Single Prediction",
    "Model Evaluation"
])

with tabs[0]:
    st.subheader("Model Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model", selected)
    c2.metric("Input Features", len(features))
    c3.metric("Decision Threshold", f"{threshold:.4f}")

    if "test_metrics" in report:
        metrics = report["test_metrics"]
        cols = st.columns(5)
        for col, key, label in zip(
            cols,
            ["precision", "recall", "f1", "pr_auc", "roc_auc"],
            ["Precision", "Recall", "F1 Score", "PR-AUC", "ROC-AUC"]
        ):
            value = metrics.get(key)
            col.metric(label, f"{value:.2%}" if value is not None else "N/A")
    else:
        st.info("Synthetic model metrics are available in its report.")

    st.info(
        "The real-data model uses the Kaggle ULB credit-card dataset. "
        "The synthetic model is a separate demonstration model."
    )

with tabs[1]:
    st.subheader("Single Transaction Prediction")

    if selected == "Real Kaggle Data":
        st.write("Load an original transaction from the test dataset.")
        genuine_col, fraud_col = st.columns(2)

        def load_sample(class_value):
            sample_path = ROOT / "data/real/sample_transactions.json"
            if not sample_path.exists():
                st.error("Sample transaction file not found.")
                return
            with open(sample_path, "r") as sample_file:
                samples = json.load(sample_file)
            sample = samples["genuine" if class_value == 0 else "fraud"]
            for feature in features:
                st.session_state[f"single_{selected}_{feature}"] = float(sample[feature])

        if genuine_col.button("Load Genuine Sample"):
            load_sample(0)
        if fraud_col.button("Load Fraud Sample"):
            load_sample(1)

    st.write("You can also enter transaction feature values manually.")

    with st.form("single_prediction"):
        values = {}
        cols = st.columns(3)

        for i, feature in enumerate(features):
            key = f"single_{selected}_{feature}"
            if key not in st.session_state:
                st.session_state[key] = 0.0
            with cols[i % 3]:
                values[feature] = st.number_input(
                    feature,
                    format="%.6f",
                    key=key
                )

        submitted = st.form_submit_button("Analyze Transaction")

    if submitted:
        try:
            row = pd.DataFrame([[values[f] for f in features]], columns=features)
            probability = float(model.predict_proba(row)[0, 1])
            st.metric("Fraud Probability", f"{probability:.2%}")
            st.progress(float(np.clip(probability, 0, 1)))

            if probability >= threshold:
                st.error("HIGH RISK — Model flags this transaction as potentially fraudulent.")
            else:
                st.success("LOW RISK — Model does not flag this transaction.")

            st.caption("This is a model estimate, not proof of fraud.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

with tabs[2]:
    st.subheader("Model Evaluation")

    metrics = report.get("test_metrics", {})
    cm = metrics.get("confusion_matrix", report.get("confusion_matrix"))

    if cm:
        cm = np.array(cm)
        fig = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Genuine", "Predicted Fraud"],
            y=["Actual Genuine", "Actual Fraud"],
            color_continuous_scale="Blues",
            title="Confusion Matrix"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Confusion matrix is not available in this report.")

    if metrics:
        st.subheader("Held-out Test Metrics")
        st.json(metrics)

    st.subheader("Feature Importance")
    try:
        fitted = model.named_steps["model"] if hasattr(model, "named_steps") else model
        importance = getattr(fitted, "feature_importances_", None)

        if importance is not None and len(importance) == len(features):
            imp = pd.DataFrame({
                "Feature": features,
                "Importance": importance
            }).sort_values("Importance", ascending=False)

            fig = px.bar(
                imp.head(20),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top Feature Importances"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance is not available for this model.")
    except Exception as e:
        st.warning(str(e))

st.divider()
st.caption(
    "Educational ML prototype. Predictions are estimates, not guarantees. "
    "Not validated or approved for real banking decisions."
)
