# Intelligent Fraud Detection System

An end-to-end educational ML prototype built with Python, scikit-learn,
optional XGBoost and SHAP, Streamlit, Plotly and joblib.

## Features
- Reproducible synthetic transaction dataset
- Logistic Regression, Random Forest, Extra Trees and optional XGBoost
- Model comparison using precision, recall, F1 and ROC-AUC
- Single transaction risk prediction
- Real Kaggle credit-card fraud dataset support
- Genuine and fraud sample testing
- Single transaction prediction and model evaluation
- Confusion matrix and feature importance dashboard

## Run
```bash
source .venv/bin/activate
python src/train.py
streamlit run app.py
```

## Important
The included dataset is synthetic and is only for demonstration.
This is not a validated banking fraud detector and must not be used
to make real financial decisions.
