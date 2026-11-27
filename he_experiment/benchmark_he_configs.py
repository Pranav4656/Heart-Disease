from pathlib import Path
import json
import time
import numpy as np
import tenseal as ts

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "preprocessed_data"

saved = np.load(ROOT / "logistic_regression_mechanistic.npz")
weights = saved["coef"].reshape(-1).astype(float)
bias = float(saved["intercept"].reshape(-1)[0])

X = np.loadtxt(
    DATA / "mechanistic_X_test.csv",
    delimiter=",",
    skiprows=1
).astype(float)

x = X[0]
plain_score = float(np.dot(x, weights) + bias)

configs = [
    {"name": "Config_1", "degree": 8192, "bits": [60, 40, 40, 60]},
    {"name": "Config_2", "degree": 16384, "bits": [60, 40, 40, 40, 40, 60]},
    {"name": "Config_3", "degree": 32768, "bits": [60, 40, 40, 40, 40, 40, 40, 60]},
]

results = []

for cfg in configs:
    print(f"\nRunning {cfg['name']} (degree={cfg['degree']}) ...", flush=True)

    start_setup = time.perf_counter()

    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg["degree"],
        coeff_mod_bit_sizes=cfg["bits"],
    )
    ctx.global_scale = 2**40
    ctx.generate_galois_keys()

    setup_seconds = time.perf_counter() - start_setup

    start_compute = time.perf_counter()

    encrypted_x = ts.ckks_vector(ctx, x.tolist())
    encrypted_score = encrypted_x.dot(weights.tolist()) + bias
    decrypted_score = float(encrypted_score.decrypt()[0])

    compute_seconds = time.perf_counter() - start_compute
    error = abs(plain_score - decrypted_score)

    item = {
        "configuration": cfg["name"],
        "poly_modulus_degree": cfg["degree"],
        "coeff_mod_bit_sizes": cfg["bits"],
        "total_coeff_modulus_bits": sum(cfg["bits"]),
        "setup_seconds": round(setup_seconds, 4),
        "encrypted_score_seconds": round(compute_seconds, 4),
        "absolute_error": error,
        "numerical_test_passed": bool(error < 1e-3),
        "serialized_result_bytes": len(encrypted_score.serialize()),
        "security_note": "Candidate configuration; not independently security-certified."
    }
    results.append(item)
    print(json.dumps(item, indent=2), flush=True)

output = ROOT / "three_he_config_benchmark.json"
output.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\nSaved benchmark:", output)
