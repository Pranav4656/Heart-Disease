import argparse
import json
import time
from pathlib import Path

import numpy as np
import tenseal as ts

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent

MODEL_FILE = ROOT / "logistic_regression_mechanistic.npz"
X_FILE = PROJECT / "preprocessed_data" / "mechanistic_X_test.csv"
Y_FILE = PROJECT / "preprocessed_data" / "mechanistic_y_test.csv"
OUT_FILE = ROOT / "unified_he_prediction_results.json"

CONFIGS = {
    "1": {
        "poly_modulus_degree": 8192,
        "coeff_mod_bit_sizes": [60, 40, 40, 60],
    },
    "2": {
        "poly_modulus_degree": 16384,
        "coeff_mod_bit_sizes": [60, 40, 40, 40, 40, 60],
    },
    "3": {
        "poly_modulus_degree": 32768,
        "coeff_mod_bit_sizes": [60, 40, 40, 40, 40, 40, 40, 60],
    },
}


def create_context(config, secret_key):
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=config["poly_modulus_degree"],
        coeff_mod_bit_sizes=config["coeff_mod_bit_sizes"],
    )
    ctx.global_scale = 2**40
    ctx.generate_galois_keys()

    if not secret_key:
        # Remove the secret key from the server-side context.
        ctx.make_context_public()

    return ctx


def run_prediction(config_id, sample_count):
    if config_id not in CONFIGS:
        raise ValueError("Configuration must be 1, 2, or 3.")

    if not MODEL_FILE.exists() or not X_FILE.exists() or not Y_FILE.exists():
        raise FileNotFoundError(
            "Required model or test data file is missing."
        )

    model = np.load(MODEL_FILE)
    weights = model["coef"].astype(float).reshape(-1)
    bias = float(model["intercept"].reshape(-1)[0])

    X = np.loadtxt(X_FILE, delimiter=",", skiprows=1)
    y = np.loadtxt(Y_FILE, delimiter=",", skiprows=1).reshape(-1).astype(int)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    if X.shape[1] != len(weights):
        raise ValueError(
            f"Expected {len(weights)} features, received {X.shape[1]}."
        )
    if len(X) != len(y):
        raise ValueError("Test feature and label counts do not match.")
    if not np.isfinite(X).all() or not np.isfinite(weights).all():
        raise ValueError("Input features or model coefficients contain NaN/Inf.")

    n = len(X) if sample_count == 0 else min(sample_count, len(X))
    X = X[:n]
    y = y[:n]

    # Plaintext reference, calculated locally for comparison.
    plain_scores = X @ weights + bias
    plain_predictions = (plain_scores >= 0).astype(int)

    config = CONFIGS[config_id]

    print(f"Selected configuration: {config_id}")
    print(f"Polynomial modulus degree: {config['poly_modulus_degree']}")
    print(f"Samples: {n}")
    print("Creating client CKKS context...", flush=True)

    client_ctx = create_context(config, secret_key=True)

    # Export public material only for the simulated server.
    public_bytes = client_ctx.serialize(
        save_public_key=True,
        save_secret_key=False,
        save_galois_keys=True,
        save_relin_keys=True,
    )
    server_ctx = ts.context_from(public_bytes)

    if server_ctx.has_secret_key():
        raise RuntimeError("Security check failed: server has a secret key.")
    if not client_ctx.has_secret_key():
        raise RuntimeError("Client secret key is missing.")

    encrypted_scores = []
    errors = []
    start = time.perf_counter()

    for i, row in enumerate(X):
        # Client encrypts the feature vector.
        encrypted_input = ts.ckks_vector(client_ctx, row.tolist())
        encrypted_input_bytes = encrypted_input.serialize()

        # Server receives only public context and encrypted input.
        server_input = ts.ckks_vector_from(server_ctx, encrypted_input_bytes)

        # The linear score is computed while the input is encrypted.
        # Model weights and bias are plaintext in this prototype.
        encrypted_score = server_input.dot(weights.tolist()) + bias
        encrypted_score_bytes = encrypted_score.serialize()

        # Client receives and decrypts the encrypted score.
        client_score = ts.ckks_vector_from(
            client_ctx, encrypted_score_bytes
        )
        score = float(client_score.decrypt()[0])

        encrypted_scores.append(score)
        errors.append(abs(float(plain_scores[i]) - score))

        if (i + 1) % 25 == 0 or i + 1 == n:
            print(f"Processed {i + 1}/{n}", flush=True)

    elapsed = time.perf_counter() - start
    encrypted_scores = np.asarray(encrypted_scores)
    encrypted_predictions = (encrypted_scores >= 0).astype(int)

    result = {
        "configuration": config_id,
        "poly_modulus_degree": config["poly_modulus_degree"],
        "coeff_mod_bit_sizes": config["coeff_mod_bit_sizes"],
        "samples_tested": int(n),
        "feature_count": int(X.shape[1]),
        "server_has_secret_key": bool(server_ctx.has_secret_key()),
        "client_has_secret_key": bool(client_ctx.has_secret_key()),
        "plaintext_accuracy": float(np.mean(plain_predictions == y)),
        "encrypted_prediction_accuracy": float(
            np.mean(encrypted_predictions == y)
        ),
        "prediction_agreement_with_plaintext": float(
            np.mean(encrypted_predictions == plain_predictions)
        ),
        "mean_absolute_score_error": float(np.mean(errors)),
        "max_absolute_score_error": float(np.max(errors)),
        "elapsed_seconds": float(elapsed),
        "seconds_per_sample": float(elapsed / n),
        "note": (
            "Synthetic data; not clinical validation. Local client-server "
            "simulation, not network deployment or a security audit. "
            "Model weights and bias remain plaintext."
        ),
    }

    OUT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nRESULT")
    print(json.dumps(result, indent=2))
    print("\nSaved:", OUT_FILE.resolve())

    if result["server_has_secret_key"]:
        raise RuntimeError("Server secret-key check failed.")
    if result["prediction_agreement_with_plaintext"] != 1.0:
        print(
            "WARNING: Encrypted and plaintext predictions differ for "
            "some samples."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Client-server CKKS encrypted linear-score prediction."
    )
    parser.add_argument(
        "--config", choices=["1", "2", "3"], default="1",
        help="HE configuration (default: 1)."
    )
    parser.add_argument(
        "--samples", type=int, default=1,
        help="Number of initial test samples; use 0 for the full test set."
    )
    args = parser.parse_args()

    if args.samples < 0:
        parser.error("--samples must be non-negative.")

    run_prediction(args.config, args.samples)


if __name__ == "__main__":
    main()
