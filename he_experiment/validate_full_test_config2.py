import json
import time
from pathlib import Path

import numpy as np
import tenseal as ts
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent

MODEL_FILE = ROOT / "logistic_regression_mechanistic.npz"
X_FILE = PROJECT / "preprocessed_data" / "mechanistic_X_test.csv"
Y_FILE = PROJECT / "preprocessed_data" / "mechanistic_y_test.csv"
OUT_FILE = ROOT / "full_test_config2_validation.json"
CHECKPOINT_FILE = ROOT / "full_test_config2_checkpoint.json"

for path in (MODEL_FILE, X_FILE, Y_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

model = np.load(MODEL_FILE)
weights = model["coef"].astype(float).reshape(-1)
bias = float(model["intercept"].reshape(-1)[0])

X = np.loadtxt(X_FILE, delimiter=",", skiprows=1)
y = np.loadtxt(Y_FILE, delimiter=",", skiprows=1).reshape(-1).astype(int)

if X.ndim == 1:
    X = X.reshape(1, -1)

if len(X) != len(y):
    raise ValueError(f"Sample mismatch: X has {len(X)}, y has {len(y)}")
if X.shape[1] != len(weights):
    raise ValueError(
        f"Feature mismatch: X has {X.shape[1]} columns, "
        f"model has {len(weights)} coefficients"
    )

print("Configuration: Config_2")
print("Polynomial modulus degree: 16384")
print("Coefficient modulus bits: [60, 40, 40, 40, 40, 60]")
print("Test samples:", len(X))
print("Features:", X.shape[1])
print("Preparing CKKS context...", flush=True)

ctx = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=16384,
    coeff_mod_bit_sizes=[60, 40, 40, 40, 40, 60],
)
ctx.global_scale = 2**40
ctx.generate_galois_keys()

# Logistic regression decision score: prediction is positive when score >= 0.
plaintext_scores = X @ weights + bias
plaintext_predictions = (plaintext_scores >= 0).astype(int)
plaintext_accuracy = accuracy_score(y, plaintext_predictions)
plaintext_f1 = f1_score(y, plaintext_predictions, zero_division=0)
plaintext_auc = roc_auc_score(y, plaintext_scores)

encrypted_scores = []
errors = []
start = time.perf_counter()

for i, row in enumerate(X):
    encrypted_x = ts.ckks_vector(ctx, row.astype(float).tolist())
    encrypted_score = encrypted_x.dot(weights.tolist()) + bias
    decrypted_score = float(encrypted_score.decrypt()[0])

    encrypted_scores.append(decrypted_score)
    errors.append(abs(float(plaintext_scores[i]) - decrypted_score))

    if (i + 1) % 250 == 0 or i + 1 == len(X):
        elapsed = time.perf_counter() - start
        print(
            f"Processed {i + 1}/{len(X)} samples "
            f"| elapsed {elapsed:.1f}s",
            flush=True,
        )

total_seconds = time.perf_counter() - start
encrypted_scores = np.asarray(encrypted_scores)
errors = np.asarray(errors)
encrypted_predictions = (encrypted_scores >= 0).astype(int)

result = {
    "configuration": "Config_2",
    "poly_modulus_degree": 16384,
    "coeff_mod_bit_sizes": [60, 40, 40, 40, 40, 60],
    "test_samples": int(len(X)),
    "feature_count": int(X.shape[1]),
    "plaintext_accuracy": float(plaintext_accuracy),
    "encrypted_score_accuracy": float(
        accuracy_score(y, encrypted_predictions)
    ),
    "plaintext_f1": float(plaintext_f1),
    "encrypted_score_f1": float(
        f1_score(y, encrypted_predictions, zero_division=0)
    ),
    "plaintext_roc_auc": float(plaintext_auc),
    "encrypted_score_roc_auc": float(
        roc_auc_score(y, encrypted_scores)
    ),
    "prediction_agreement": float(
        np.mean(plaintext_predictions == encrypted_predictions)
    ),
    "mean_absolute_score_error": float(np.mean(errors)),
    "max_absolute_score_error": float(np.max(errors)),
    "total_encrypted_inference_seconds": float(total_seconds),
    "mean_seconds_per_sample": float(total_seconds / len(X)),
    "note": (
        "Synthetic-data experiment; not clinical validation or "
        "a cryptographic security certification."
    ),
}

OUT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
CHECKPOINT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")

print("\nFINAL RESULTS")
print(json.dumps(result, indent=2))
print("\nSaved:", OUT_FILE.resolve())
print("Checkpoint:", CHECKPOINT_FILE.resolve())
