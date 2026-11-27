from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import tenseal as ts
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "preprocessed_data"

saved = np.load(ROOT / "logistic_regression_mechanistic.npz")
weights = saved["coef"].reshape(-1).astype(float)
bias = float(saved["intercept"].reshape(-1)[0])

X = pd.read_csv(DATA / "mechanistic_X_test.csv").to_numpy(dtype=float)
y = pd.read_csv(DATA / "mechanistic_y_test.csv").to_numpy().ravel().astype(int)

plain_scores = X @ weights + bias
plain_probs = 1.0 / (1.0 + np.exp(-np.clip(plain_scores, -500, 500)))
plain_preds = (plain_probs >= 0.5).astype(int)

ctx = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60],
)
ctx.global_scale = 2**40
ctx.generate_galois_keys()

encrypted_scores = np.empty(len(X), dtype=float)
start = time.perf_counter()

for i, x in enumerate(X):
    enc_x = ts.ckks_vector(ctx, x.tolist())
    enc_score = enc_x.dot(weights.tolist()) + bias
    encrypted_scores[i] = float(enc_score.decrypt()[0])

    if (i + 1) % 500 == 0:
        print(f"Processed {i + 1}/{len(X)} samples", flush=True)

elapsed = time.perf_counter() - start
encrypted_probs = 1.0 / (1.0 + np.exp(-np.clip(encrypted_scores, -500, 500)))
encrypted_preds = (encrypted_probs >= 0.5).astype(int)
errors = np.abs(plain_scores - encrypted_scores)

result = {
    "configuration": "Config_1",
    "poly_modulus_degree": 8192,
    "coeff_mod_bit_sizes": [60, 40, 40, 60],
    "test_samples": int(len(y)),
    "plaintext_accuracy": float(accuracy_score(y, plain_preds)),
    "encrypted_score_accuracy": float(accuracy_score(y, encrypted_preds)),
    "plaintext_f1": float(f1_score(y, plain_preds)),
    "encrypted_score_f1": float(f1_score(y, encrypted_preds)),
    "plaintext_roc_auc": float(roc_auc_score(y, plain_probs)),
    "encrypted_score_roc_auc": float(roc_auc_score(y, encrypted_probs)),
    "prediction_agreement": float(np.mean(plain_preds == encrypted_preds)),
    "mean_absolute_score_error": float(errors.mean()),
    "max_absolute_score_error": float(errors.max()),
    "total_encrypted_inference_seconds": round(elapsed, 3),
    "mean_seconds_per_sample": round(elapsed / len(y), 5),
    "note": "Synthetic-data experiment; not clinical validation or a security certification."
}

out = ROOT / "full_test_config1_validation.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")

print("\nFULL TEST SET RESULTS")
print(json.dumps(result, indent=2))
print("\nSaved:", out)
