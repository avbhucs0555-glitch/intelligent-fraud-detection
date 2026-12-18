import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, confusion_matrix,
    precision_score, recall_score, f1_score
)

DATA = Path("data/real/creditcard.csv")
df = pd.read_csv(DATA)

if "Class" not in df or df["Class"].nunique() != 2:
    raise ValueError("Invalid fraud dataset or Class column.")

X = df.drop(columns=["Class"])
y = df["Class"].astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced", max_iter=500, solver="lbfgs"
        ))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=2,
        random_state=42
    )
}

results = {}
trained = {}

print("\n===== TRAINING REAL-DATA MODELS =====")
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    val_probs = model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_val, val_probs)
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    best_idx = int(np.argmax(f1_values))
    threshold = float(thresholds[best_idx])

    results[name] = {
        "model": model,
        "threshold": threshold,
        "validation_pr_auc": float(average_precision_score(y_val, val_probs)),
        "validation_f1": float(f1_values[best_idx])
    }
    trained[name] = model
    print(
        f"Validation PR-AUC: {results[name]['validation_pr_auc']:.4f} | "
        f"Best validation F1: {results[name]['validation_f1']:.4f}"
    )

best_name = max(results, key=lambda n: results[n]["validation_pr_auc"])
best = results[best_name]
test_probs = best["model"].predict_proba(X_test)[:, 1]
test_preds = (test_probs >= best["threshold"]).astype(int)

report = {
    "dataset": "Kaggle ULB Credit Card Fraud Detection",
    "rows": int(len(df)),
    "fraud_cases": int(y.sum()),
    "features": list(X.columns),
    "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
    "selected_model": best_name,
    "threshold_selected_on_validation": best["threshold"],
    "validation_comparison": {
        n: {
            "pr_auc": r["validation_pr_auc"],
            "f1": r["validation_f1"]
        } for n, r in results.items()
    },
    "test_metrics": {
        "precision": float(precision_score(y_test, test_preds, zero_division=0)),
        "recall": float(recall_score(y_test, test_preds, zero_division=0)),
        "f1": float(f1_score(y_test, test_preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, test_probs)),
        "roc_auc": float(roc_auc_score(y_test, test_probs)),
        "confusion_matrix": confusion_matrix(y_test, test_preds).tolist()
    }
}

joblib.dump(best["model"], "models/real_data_best_model.joblib")
joblib.dump(list(X.columns), "models/real_data_features.joblib")
with open("reports/real_data_metrics.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n===== FINAL HELD-OUT TEST RESULTS =====")
print("Selected model:", best_name)
print("Threshold:", round(best["threshold"], 6))
for key, value in report["test_metrics"].items():
    print(f"{key}: {value}")

print("\nSaved separate real-data model and report.")
print("Synthetic model artifacts were not changed.")
