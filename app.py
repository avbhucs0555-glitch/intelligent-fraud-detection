import json, os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Fraud Detection AI", page_icon="🛡️",
                   layout="wide")
st.title("🛡️ Intelligent Fraud Detection System")
st.caption("Machine Learning • Transaction Risk Analysis • Explainable AI")

if not os.path.exists("models/best_model.joblib"):
    st.error("Model not trained. Run the training script first.")
    st.stop()

model = joblib.load("models/best_model.joblib")
features = joblib.load("models/features.joblib")
all_models = joblib.load("models/all_models.joblib")
with open("reports/metrics.json") as f:
    report = json.load(f)

st.info("Demo uses synthetic data generated for learning. It is not a real banking fraud model.")

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Overview", "🔍 Predict Transaction", "📊 Model Performance", "📁 Batch CSV"
])

with tab1:
    st.subheader("System Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f'{report["rows"]:,}')
    c2.metric("Fraud rate", f'{report["fraud_rate"]*100:.2f}%')
    c3.metric("Models trained", len(report["metrics"]))
    c4.metric("Best model", report["best_model"])
    st.subheader("Model comparison")
    mdf = pd.DataFrame(report["metrics"])
    st.dataframe(mdf.style.format({
        "accuracy":"{:.3f}", "precision":"{:.3f}", "recall":"{:.3f}",
        "f1":"{:.3f}", "roc_auc":"{:.3f}"
    }), use_container_width=True)
    st.plotly_chart(px.bar(mdf, x="model", y=["precision","recall","f1"],
                           barmode="group", title="Model metric comparison"),
                    use_container_width=True)

with tab2:
    st.subheader("Check a transaction")
    st.write("Enter transaction attributes to estimate its fraud risk.")
    defaults = {
        "amount": 1200.0, "transaction_velocity": 2.0,
        "distance_from_home": 10.0, "unusual_time": 0,
        "merchant_risk": 2.0, "account_age": 365.0,
        "failed_attempts": 0.0, "international": 0,
        "device_risk": 2.0, "previous_fraud": 0,
        "spending_deviation": 1.0, "location_risk": 2.0
    }
    with st.form("prediction_form"):
        vals = {}
        cols = st.columns(3)
        for i, feature in enumerate(features):
            with cols[i % 3]:
                if feature in ["unusual_time", "international", "previous_fraud"]:
                    vals[feature] = st.selectbox(feature.replace("_"," ").title(),
                                                 [0,1], format_func=lambda x: "No" if x == 0 else "Yes")
                else:
                    vals[feature] = st.number_input(
                        feature.replace("_"," ").title(),
                        value=float(defaults[feature]), min_value=0.0
                    )
        submitted = st.form_submit_button("Analyze Transaction", type="primary")
    if submitted:
        row = pd.DataFrame([[vals[x] for x in features]], columns=features)
        probability = float(model.predict_proba(row)[0,1])
        st.subheader("Prediction result")
        st.metric("Estimated fraud probability", f"{probability*100:.2f}%")
        if probability >= 0.5:
            st.error("⚠️ HIGH RISK — Model flags this transaction as potentially fraudulent.")
        else:
            st.success("✅ LOW RISK — Model does not flag this transaction.")
        st.progress(min(max(probability,0),1))
        st.caption("This is a demonstration prediction, not a real financial decision.")

with tab3:
    st.subheader("Evaluation on held-out test data")
    cm = np.array(report["confusion_matrix"])
    fig = px.imshow(cm, text_auto=True, x=["Predicted genuine","Predicted fraud"],
                    y=["Actual genuine","Actual fraud"], color_continuous_scale="Blues",
                    title="Confusion Matrix")
    st.plotly_chart(fig, use_container_width=True)
    st.json(report["classification_report"])
    st.subheader("Feature importance")
    try:
        fitted = model.named_steps["model"] if hasattr(model, "named_steps") else model
        importance = getattr(fitted, "feature_importances_", None)
        if importance is not None:
            imp = pd.DataFrame({"Feature":features,"Importance":importance}).sort_values("Importance",ascending=False)
            st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h"),
                            use_container_width=True)
        else:
            st.write("Feature importance is not available for this model.")
    except Exception as e:
        st.warning(str(e))
    try:
        import shap
        st.caption("SHAP explainability library is installed. For a full SHAP explanation, use a supported tree model and a small sample.")
        if st.button("Show SHAP global explanation"):
            st.info("SHAP is available; global feature importance above is also shown. Full interactive SHAP plots can be added in the next refinement.")
    except ImportError:
        st.caption("Optional SHAP package is not installed. Built-in feature importance is shown where supported.")

with tab4:
    st.subheader("Upload transaction CSV")
    st.write("CSV must contain these columns: " + ", ".join(features))
    upload = st.file_uploader("Choose CSV file", type=["csv"])
    if upload:
        try:
            batch = pd.read_csv(upload)
            missing = [x for x in features if x not in batch.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                probabilities = model.predict_proba(batch[features])[:,1]
                output = batch.copy()
                output["fraud_probability"] = probabilities
                output["prediction"] = np.where(probabilities >= 0.5, "Potential Fraud", "Genuine")
                st.dataframe(output, use_container_width=True)
                st.download_button("Download predictions CSV",
                    output.to_csv(index=False).encode("utf-8"),
                    "fraud_predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not process CSV: {e}")

st.divider()
st.caption("Educational prototype • Verify predictions independently • Do not use for real financial decisions.")
