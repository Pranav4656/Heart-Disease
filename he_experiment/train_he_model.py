import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "preprocessed_data"
OUT = ROOT / "he_experiment"
OUT.mkdir(exist_ok=True)

X_train = pd.read_csv(DATA / "mechanistic_X_train.csv").to_numpy(dtype=np.float64)
y_train = pd.read_csv(DATA / "mechanistic_y_train.csv").to_numpy().ravel().astype(int)
X_test = pd.read_csv(DATA / "mechanistic_X_test.csv").to_numpy(dtype=np.float64)
y_test = pd.read_csv(DATA / "mechanistic_y_test.csv").to_numpy().ravel().astype(int)

# Separate, HE-oriented baseline. Existing models remain untouched.
model = LogisticRegression(max_iter=2000, solver="lbfgs")
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

metrics = {
    "model": "LogisticRegression",
    "dataset": "mechanistic",
    "test_samples": int(len(y_test)),
    "accuracy": float(accuracy_score(y_test, predictions)),
    "f1": float(f1_score(y_test, predictions)),
    "roc_auc": float(roc_auc_score(y_test, probabilities)),
    "note": "Synthetic-data proof-of-concept; not clinical validation."
}

np.savez(
    OUT / "logistic_regression_mechanistic.npz",
    coef=model.coef_.astype(np.float64),
    intercept=model.intercept_.astype(np.float64),
)

np.savez(
    OUT / "logistic_regression_test_reference.npz",
    probabilities=probabilities,
    predictions=predictions,
    labels=y_test,
)

with open(OUT / "logistic_regression_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("Separate HE-compatible model trained.")
print(json.dumps(metrics, indent=2))
print("Saved model:", OUT / "logistic_regression_mechanistic.npz")
print("Saved reference predictions:", OUT / "logistic_regression_test_reference.npz")
print("Existing models/results were not modified.")
