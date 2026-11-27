from pathlib import Path
import json
import numpy as np
import tenseal as ts

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "logistic_regression_mechanistic.npz"
DATA_DIR = ROOT.parent / "preprocessed_data"

model = np.load(MODEL_FILE)
weights = model["coef"].reshape(-1).astype(float)
bias = float(model["intercept"].reshape(-1)[0])

X_test = np.loadtxt(
    DATA_DIR / "mechanistic_X_test.csv",
    delimiter=",",
    skiprows=1
).astype(float)

# Check one real held-out sample.
x = X_test[0]
plaintext_score = float(np.dot(x, weights) + bias)

# CKKS approximate homomorphic encryption.
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60],
)
context.global_scale = 2**40
context.generate_galois_keys()

encrypted_x = ts.ckks_vector(context, x.tolist())
encrypted_score = encrypted_x.dot(weights.tolist()) + bias
decrypted_score = float(encrypted_score.decrypt()[0])

absolute_error = abs(plaintext_score - decrypted_score)

result = {
    "feature_count": int(len(x)),
    "plaintext_linear_score": plaintext_score,
    "decrypted_encrypted_score": decrypted_score,
    "absolute_error": absolute_error,
    "tolerance": 1e-3,
    "numerical_test_passed": bool(absolute_error < 1e-3),
    "note": "Numerical CKKS proof-of-concept; not a security certification."
}

out = ROOT / "ckks_linear_score_test.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")

print(json.dumps(result, indent=2))
print("Saved:", out)
