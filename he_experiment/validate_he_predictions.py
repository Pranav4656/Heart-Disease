from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import tenseal as ts

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "preprocessed_data"

saved = np.load(ROOT / "logistic_regression_mechanistic.npz")
weights = saved["coef"].reshape(-1).astype(float)
bias = float(saved["intercept"].reshape(-1)[0])

X = pd.read_csv(DATA / "mechanistic_X_test.csv").to_numpy(dtype=float)[:30]
y = pd.read_csv(DATA / "mechanistic_y_test.csv").to_numpy().ravel()[:30].astype(int)

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

plain_scores = X @ weights + bias
plain_probs = sigmoid(plain_scores)
plain_preds = (plain_probs >= 0.5).astype(int)

configs = [
    {"name": "Config_1", "degree": 8192, "bits": [60, 40, 40, 60]},
    {"name": "Config_2", "degree": 16384, "bits": [60, 40, 40, 40, 40, 60]},
    {"name": "Config_3", "degree": 32768, "bits": [60, 40, 40, 40, 40, 40, 40, 60]},
]

results = []

for cfg in configs:
    print(f"\nTesting {cfg['name']}...", flush=True)

    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg["degree"],
        coeff_mod_bit_sizes=cfg["bits"],
    )
    ctx.global_scale = 2**40
    ctx.generate_galois_keys()

    encrypted_scores = []
    elapsed = 0.0

    for x in X:
        start = time.perf_counter()
        enc_x = ts.ckks_vector(ctx, x.tolist())
        enc_score = enc_x.dot(weights.tolist()) + bias
        score = float(enc_score.decrypt()[0])
        elapsed += time.perf_counter() - start
        encrypted_scores.append(score)

    encrypted_scores = np.array(encrypted_scores)
    encrypted_probs = sigmoid(encrypted_scores)
    encrypted_preds = (encrypted_probs >= 0.5).astype(int)

    errors = np.abs(plain_scores - encrypted_scores)

    item = {
        "configuration": cfg["name"],
        "samples_tested": len(y),
        "plaintext_accuracy": float(np.mean(plain_preds == y)),
        "encrypted_score_accuracy": float(np.mean(encrypted_preds == y)),
        "prediction_agreement_with_plaintext": float(np.mean(encrypted_preds == plain_preds)),
        "mean_absolute_score_error": float(errors.mean()),
        "max_absolute_score_error": float(errors.max()),
        "total_encrypted_inference_seconds": round(elapsed, 4),
        "mean_seconds_per_sample": round(elapsed / len(y), 4),
    }
    results.append(item)
    print(json.dumps(item, indent=2), flush=True)

out = ROOT / "multi_sample_he_validation.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\nSaved validation:", out)
