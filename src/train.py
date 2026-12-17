import json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("Generating reproducible synthetic transaction dataset...")
X, y = make_classification(
    n_samples=30000, n_features=12, n_informative=8,
    n_redundant=2, n_repeated=0, n_classes=2,
    weights=[0.985, 0.015], class_sep=1.2,
    flip_y=0.01, random_state=42
)
columns = [
    "amount", "transaction_velocity", "distance_from_home",
    "unusual_time", "merchant_risk", "account_age",
    "failed_attempts", "international", "device_risk",
    "previous_fraud", "spending_deviation", "location_risk"
]
df = pd.DataFrame(X, columns=columns)
# Make selected features easier to interpret in the demo.
df["amount"] = np.abs(df["amount"] * 500 + 800)
df["transaction_velocity"] = np.abs(df["transaction_velocity"] * 3 + 2)
df["distance_from_home"] = np.abs(df["distance_from_home"] * 20 + 10)
df["unusual_time"] = (df["unusual_time"] > 0).astype(int)
df["merchant_risk"] = (df["merchant_risk"] + 3).clip(0, 6)
df["account_age"] = np.abs(df["account_age"] * 100 + 365)
df["failed_attempts"] = np.abs(df["failed_attempts"] * 2).round().clip(0, 10)
df["international"] = (df["international"] > 0).astype(int)
df["device_risk"] = (df["device_risk"] + 3).clip(0, 6)
df["previous_fraud"] = (df["previous_fraud"] > 0).astype(int)
df["spending_deviation"] = np.abs(df["spending_deviation"] * 2)
df["location_risk"] = (df["location_risk"] + 3).clip(0, 6)
df["is_fraud"] = y
df.to_csv("data/transactions.csv", index=False)

X = df[columns]
y = df["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=160, max_depth=14, min_samples_leaf=2,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=160, max_depth=14, min_samples_leaf=2,
        class_weight="balanced", n_jobs=-1, random_state=42
    )
}

try:
    from xgboost import XGBClassifier
    models["XGBoost"] = XGBClassifier(
        n_estimators=140, max_depth=5, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.85,
        eval_metric="logloss", n_jobs=4, random_state=42
    )
except Exception as e:
    print("XGBoost unavailable:", e)

results, fitted = [], {}
for name, model in models.items():
    print("Training:", name)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    scores = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities))
    }
    results.append(scores)
    fitted[name] = model
    print(scores)

best_name = max(results, key=lambda r: r["f1"])["model"]
joblib.dump(fitted[best_name], "models/best_model.joblib")
joblib.dump(columns, "models/features.joblib")
joblib.dump(fitted, "models/all_models.joblib")

best = fitted[best_name]
pred = (best.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
cm = confusion_matrix(y_test, pred).tolist()

with open("reports/metrics.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "metrics": results,
        "confusion_matrix": cm,
        "classification_report": classification_report(
            y_test, pred, output_dict=True, zero_division=0
        ),
        "dataset": "Synthetic demonstration data; not real banking transactions",
        "fraud_rate": float(y.mean()),
        "rows": int(len(df))
    }, f, indent=2)

print("\nBEST MODEL:", best_name)
print("Training complete. Results saved in reports/metrics.json")
