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

X_all = pd.read_csv(DATA / "mechanistic_X_test.csv").to_numpy(dtype=float)
y_all = pd.read_csv(DATA / "mechanistic_y_test.csv").to_numpy().ravel().astype(int)

# Reproducible random sample, not just the first rows.
rng = np.random.default_rng(2026)
indices = np.sort(rng.choice(len(y_all), size=200, replace=False))
X = X_all[indices]
y = y_all[indices]

plain_scores = X @ weights + bias
plain_probs = 1.0 / (1.0 + np.exp(-np.clip(plain_scores, -500, 500)))
plain_preds = (plain_probs >= 0.5).astype(int)

configs = [
    {"name": "Config_1", "degree": 8192, "bits": [60, 40, 40, 60]},
    {"name": "Config_2", "degree": 16384, "bits": [60, 40, 40, 40, 40, 60]},
    {"name": "Config_3", "degree": 32768, "bits": [60, 40, 40, 40, 40, 40, 40, 60]},
]

results = []

for cfg in configs:
    print(f"\nTesting {cfg['name']} on 200 random samples...", flush=True)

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
        encrypted_scores.append(float(enc_score.decrypt()[0]))
        elapsed += time.perf_counter() - start

    encrypted_scores = np.array(encrypted_scores)
    encrypted_probs = 1.0 / (1.0 + np.exp(-np.clip(encrypted_scores, -500, 500)))
    encrypted_preds = (encrypted_probs >= 0.5).astype(int)
    errors = np.abs(plain_scores - encrypted_scores)

    item = {
        "configuration": cfg["name"],
        "random_seed": 2026,
        "samples_tested": len(y),
        "positive_labels": int(y.sum()),
        "negative_labels": int(len(y) - y.sum()),
        "plaintext_sample_accuracy": float(np.mean(plain_preds == y)),
        "encrypted_sample_accuracy": float(np.mean(encrypted_preds == y)),
        "prediction_agreement": float(np.mean(encrypted_preds == plain_preds)),
        "mean_absolute_score_error": float(errors.mean()),
        "max_absolute_score_error": float(errors.max()),
        "total_inference_seconds": round(elapsed, 3),
        "mean_seconds_per_sample": round(elapsed / len(y), 4),
    }
    results.append(item)
    print(json.dumps(item, indent=2), flush=True)

out = ROOT / "random_200_sample_validation.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\nSaved:", out)
