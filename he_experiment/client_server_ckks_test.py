from pathlib import Path
import json
import time
import numpy as np
import tenseal as ts

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent

model = np.load(ROOT / "logistic_regression_mechanistic.npz")
weights = model["coef"].astype(float).reshape(-1).tolist()
bias = float(model["intercept"].reshape(-1)[0])

x = np.loadtxt(
    PROJECT / "preprocessed_data" / "mechanistic_X_test.csv",
    delimiter=",",
    skiprows=1,
    max_rows=1,
).astype(float).reshape(-1)

if len(x) != len(weights):
    raise ValueError(f"Feature mismatch: {len(x)} inputs, {len(weights)} weights")

plain_score = float(np.dot(x, weights) + bias)

# Client creates and retains its private context.
client_context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60],
)
client_context.global_scale = 2**40
client_context.generate_galois_keys()

# Serialize the secret context, then load a separate server copy.
secret_bytes = client_context.serialize(
    save_public_key=True,
    save_secret_key=True,
    save_galois_keys=True,
    save_relin_keys=True,
)
server_context = ts.context_from(secret_bytes)
server_context.make_context_public()

if server_context.has_secret_key():
    raise RuntimeError("Server context unexpectedly contains the secret key")

# Send encrypted input to the simulated server.
encrypted_input = ts.ckks_vector(client_context, x.tolist())
encrypted_input_bytes = encrypted_input.serialize()

# Server uses public context only.
public_bytes = server_context.serialize(
    save_public_key=True,
    save_secret_key=False,
    save_galois_keys=True,
    save_relin_keys=True,
)
server_context = ts.context_from(public_bytes)
server_input = ts.ckks_vector_from(server_context, encrypted_input_bytes)

start = time.perf_counter()
server_result = server_input.dot(weights) + bias
server_seconds = time.perf_counter() - start
encrypted_result_bytes = server_result.serialize()

# Client decrypts with its original secret context.
client_result = ts.ckks_vector_from(client_context, encrypted_result_bytes)
decrypted_score = float(client_result.decrypt()[0])
error = abs(plain_score - decrypted_score)

result = {
    "experiment": "Client-server CKKS encrypted linear score",
    "feature_count": len(x),
    "server_has_secret_key": bool(server_context.has_secret_key()),
    "server_has_public_key": bool(server_context.has_public_key()),
    "client_has_secret_key": bool(client_context.has_secret_key()),
    "plaintext_score": plain_score,
    "decrypted_encrypted_score": decrypted_score,
    "absolute_error": error,
    "tolerance": 1e-3,
    "passed": (
        not server_context.has_secret_key()
        and client_context.has_secret_key()
        and error < 1e-3
    ),
    "server_compute_seconds": server_seconds,
    "encrypted_input_bytes": len(encrypted_input_bytes),
    "encrypted_result_bytes": len(encrypted_result_bytes),
    "note": "Local simulation only; no network transport or independent security audit. Model weights and bias are sent in plaintext."
}

out = ROOT / "client_server_ckks_test.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
print("Saved:", out)

if not result["passed"]:
    raise SystemExit("Client-server CKKS validation failed")
