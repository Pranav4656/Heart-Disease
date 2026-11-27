
import math
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path

import numpy as np
import pandas as pd
import tenseal as ts
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
HE_DIR = ROOT / "he_experiment"
DATA_DIR = ROOT / "data"
PREPROCESSED_DIR = ROOT / "preprocessed_data"

DATASET_FILE = (
    DATA_DIR / "heart_disease_urine_biomarkers_mechanistic_50000 (1).csv"
)
MODEL_FILE = HE_DIR / "logistic_regression_mechanistic.npz"
TRAIN_FILE = PREPROCESSED_DIR / "mechanistic_X_train.csv"

RANDOM_STATE = 20260903

CKKS_CONFIG = {
    "poly_modulus_degree": 8192,
    "coeff_mod_bit_sizes": [60, 40, 40, 60],
}

NUMERIC_FEATURES = [
    "age_years",
    "bmi_kg_m2",
    "physical_activity_min_week",
    "systolic_bp_mmHg",
    "diastolic_bp_mmHg",
    "resting_heart_rate_bpm",
    "urine_creatinine_mg_dL",
    "urine_albumin_mg_L",
    "uacr_mg_g",
    "urine_KIM1_ng_mL",
    "urine_NGAL_ng_mL",
    "urine_total_protein_mg_dL",
    "urine_glucose_mg_dL",
    "urine_specific_gravity",
    "urine_pH",
    "urine_sodium_mmol_L",
    "urine_potassium_mmol_L",
]

BINARY_FEATURES = [
    "family_history_heart_disease",
    "hypertension",
    "diabetes",
    "urine_blood",
    "urine_ketones",
]

CATEGORICAL_FEATURES = [
    "sex",
    "smoking_status",
    "albuminuria_category",
]

CATEGORY_OPTIONS = {
    "sex": ["Female", "Male"],
    "smoking_status": ["Current", "Former", "Never"],
    "albuminuria_category": ["A1", "A2", "A3"],
}

DISPLAY_NAMES = {
    "age_years": "Age (years)",
    "bmi_kg_m2": "BMI (kg/m²)",
    "physical_activity_min_week": "Physical activity (minutes/week)",
    "systolic_bp_mmHg": "Systolic blood pressure (mmHg)",
    "diastolic_bp_mmHg": "Diastolic blood pressure (mmHg)",
    "resting_heart_rate_bpm": "Resting heart rate (bpm)",
    "urine_creatinine_mg_dL": "Urine creatinine (mg/dL)",
    "urine_albumin_mg_L": "Urine albumin (mg/L)",
    "uacr_mg_g": "Urine albumin-creatinine ratio (mg/g)",
    "urine_KIM1_ng_mL": "Urine KIM-1 (ng/mL)",
    "urine_NGAL_ng_mL": "Urine NGAL (ng/mL)",
    "urine_total_protein_mg_dL": "Urine total protein (mg/dL)",
    "urine_glucose_mg_dL": "Urine glucose (mg/dL)",
    "urine_specific_gravity": "Urine specific gravity",
    "urine_pH": "Urine pH",
    "urine_sodium_mmol_L": "Urine sodium (mmol/L)",
    "urine_potassium_mmol_L": "Urine potassium (mmol/L)",
    "family_history_heart_disease": "Family history of heart disease",
    "hypertension": "Hypertension",
    "diabetes": "Diabetes",
    "urine_blood": "Blood detected in urine",
    "urine_ketones": "Ketones detected in urine",
    "sex": "Sex category used by the dataset",
    "smoking_status": "Smoking status",
    "albuminuria_category": "Albuminuria category",
}


# ============================================================
# APPLICATION
# ============================================================

class EncryptedHeartRiskApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Encrypted Heart Risk Prediction")
        self.root.geometry("1100x850")
        self.root.minsize(760, 600)

        self.variables = {}

        # IMPORTANT: one shared row counter for every form widget.
        # This prevents section headings from overlapping input fields.
        self.form_row = 0

        self.scaler = StandardScaler()
        self.feature_columns = []
        self.weights = None
        self.bias = None
        self.client_context = None
        self.server_context = None

        self.load_artifacts()
        self.build_interface()

    # ========================================================
    # LOAD DATA, MODEL AND CKKS CONTEXTS
    # ========================================================

    def load_artifacts(self):
        required = [DATASET_FILE, MODEL_FILE, TRAIN_FILE]
        missing = [str(path) for path in required if not path.exists()]

        if missing:
            raise FileNotFoundError(
                "Required project files are missing:\n\n"
                + "\n".join(missing)
            )

        # Reproduce the training preprocessing and split.
        data = pd.read_csv(DATASET_FILE)

        target = "heart_disease_risk_binary"
        y = data[target].astype(int)

        X = data.drop(
            columns=[
                "patient_id",
                "heart_disease_risk_probability",
                "heart_disease_risk_binary",
                "heart_disease_risk",
            ]
        )

        X = pd.get_dummies(
            X,
            columns=CATEGORICAL_FEATURES,
            drop_first=False,
            dtype=int,
        )

        X = X.replace([np.inf, -np.inf], np.nan)

        for column in X.columns:
            if X[column].isna().any():
                if pd.api.types.is_numeric_dtype(X[column]):
                    X[column] = X[column].fillna(X[column].median())
                else:
                    X[column] = X[column].fillna(X[column].mode()[0])

        X_train, _, _, _ = train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        # Fit the scaler on the original training split only.
        self.scaler.fit(X_train[NUMERIC_FEATURES])

        # Keep the exact feature order used by the trained model.
        self.feature_columns = pd.read_csv(
            TRAIN_FILE, nrows=0
        ).columns.tolist()

        model = np.load(MODEL_FILE)
        self.weights = model["coef"].astype(float).reshape(-1)
        self.bias = float(model["intercept"].reshape(-1)[0])

        if len(self.feature_columns) != len(self.weights):
            raise ValueError(
                f"Feature mismatch: {len(self.feature_columns)} input "
                f"columns but {len(self.weights)} model weights."
            )

        # Client context owns the secret key.
        self.client_context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=CKKS_CONFIG["poly_modulus_degree"],
            coeff_mod_bit_sizes=CKKS_CONFIG["coeff_mod_bit_sizes"],
        )
        self.client_context.global_scale = 2**40
        self.client_context.generate_galois_keys()

        # Simulated server gets a public-only context.
        public_context_bytes = self.client_context.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=True,
            save_relin_keys=True,
        )
        self.server_context = ts.context_from(public_context_bytes)

        if self.server_context.has_secret_key():
            raise RuntimeError(
                "Safety check failed: server context contains a secret key."
            )

        if not self.client_context.has_secret_key():
            raise RuntimeError("Client secret key is unavailable.")

    # ========================================================
    # USER INTERFACE
    # ========================================================

    def build_interface(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="Encrypted Heart Risk Prediction",
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            outer,
            text=(
                "Enter the input values used by the synthetic dataset. "
                "Inference uses CKKS-encrypted features."
            ),
            wraplength=1000,
        ).pack(anchor="w", pady=(4, 10))

        notice = (
            "Research prototype only: the data are synthetic, not clinical. "
            "This local simulation does not establish clinical validity or "
            "certified cryptographic security."
        )

        ttk.Label(
            outer,
            text=notice,
            wraplength=1000,
            foreground="#9a4d00",
        ).pack(anchor="w", pady=(0, 12))

        # Scrollable input form.
        form_container = ttk.Frame(outer)
        form_container.pack(fill="both", expand=True)

        canvas = tk.Canvas(form_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            form_container,
            orient="vertical",
            command=canvas.yview,
        )

        self.form = ttk.Frame(canvas, padding=(4, 4, 12, 4))

        self.form.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            ),
        )

        canvas_window = canvas.create_window(
            (0, 0),
            window=self.form,
            anchor="nw",
        )

        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(
                canvas_window,
                width=event.width,
            ),
        )

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Mouse-wheel scrolling while the pointer is over the form.
        def scroll_form(event):
            canvas.yview_scroll(int(-event.delta / 120), "units")

        canvas.bind("<MouseWheel>", scroll_form)
        self.form.bind("<MouseWheel>", scroll_form)

        # Sections and fields each get their own unique row.
        self.add_section("Numeric inputs")

        for feature in NUMERIC_FEATURES:
            self.add_input(feature, "numeric")

        self.add_section("Binary inputs (0 = No, 1 = Yes)")

        for feature in BINARY_FEATURES:
            self.add_input(feature, "binary")

        self.add_section("Categorical inputs")

        for feature in CATEGORICAL_FEATURES:
            self.add_input(feature, "category")

        # Action buttons remain outside the scrollable form.
        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(12, 6))

        ttk.Button(
            controls,
            text="Run Encrypted Prediction",
            command=self.predict,
        ).pack(side="left")

        ttk.Button(
            controls,
            text="Clear Inputs",
            command=self.clear_inputs,
        ).pack(side="left", padx=8)

        self.result_label = ttk.Label(
            outer,
            text="Enter all fields, then run the prediction.",
            wraplength=1000,
            justify="left",
            font=("Segoe UI", 10),
        )
        self.result_label.pack(anchor="w", pady=(8, 0))

    # ========================================================
    # FORM BUILDING
    # ========================================================

    def add_section(self, title):
        # Every heading consumes exactly one row.
        row = self.form_row
        self.form_row += 1

        ttk.Label(
            self.form,
            text=title,
            font=("Segoe UI", 11, "bold"),
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(12, 5),
        )

    def add_input(self, feature, kind):
        # Every input consumes a separate row.
        row = self.form_row
        self.form_row += 1

        ttk.Label(
            self.form,
            text=DISPLAY_NAMES.get(feature, feature),
        ).grid(
            row=row,
            column=0,
            sticky="w",
            padx=(0, 14),
            pady=4,
        )

        variable = tk.StringVar(value="")
        self.variables[feature] = variable

        if kind == "category":
            widget = ttk.Combobox(
                self.form,
                textvariable=variable,
                values=CATEGORY_OPTIONS[feature],
                state="readonly",
                width=32,
            )
        elif kind == "binary":
            widget = ttk.Combobox(
                self.form,
                textvariable=variable,
                values=["0", "1"],
                state="readonly",
                width=32,
            )
        else:
            widget = ttk.Entry(
                self.form,
                textvariable=variable,
                width=35,
            )

        widget.grid(
            row=row,
            column=1,
            sticky="ew",
            pady=4,
        )

        self.form.columnconfigure(1, weight=1)

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    def clear_inputs(self):
        for variable in self.variables.values():
            variable.set("")

        self.result_label.config(
            text="Inputs cleared. Enter all fields to run a prediction."
        )

    def collect_raw_inputs(self):
        raw = {}

        for feature in NUMERIC_FEATURES:
            value = self.variables[feature].get().strip()

            if not value:
                raise ValueError(
                    f"Please enter {DISPLAY_NAMES[feature]}."
                )

            try:
                number = float(value)
            except ValueError:
                raise ValueError(
                    f"{DISPLAY_NAMES[feature]} must be numeric."
                )

            if not math.isfinite(number):
                raise ValueError(
                    f"{DISPLAY_NAMES[feature]} must be finite."
                )

            raw[feature] = number

        for feature in BINARY_FEATURES:
            value = self.variables[feature].get().strip()

            if value not in ("0", "1"):
                raise ValueError(
                    f"Select 0 or 1 for {DISPLAY_NAMES[feature]}."
                )

            raw[feature] = int(value)

        for feature in CATEGORICAL_FEATURES:
            value = self.variables[feature].get().strip()

            if value not in CATEGORY_OPTIONS[feature]:
                raise ValueError(
                    f"Select {DISPLAY_NAMES[feature]}."
                )

            raw[feature] = value

        return raw

    # ========================================================
    # FEATURE PREPARATION
    # ========================================================

    def prepare_features(self, raw):
        # One-hot encode categorical values.
        frame = pd.DataFrame([raw])

        frame = pd.get_dummies(
            frame,
            columns=CATEGORICAL_FEATURES,
            drop_first=False,
            dtype=int,
        )

        # Restore exact training feature order.
        frame = frame.reindex(
            columns=self.feature_columns,
            fill_value=0,
        )

        # Standardize numeric columns with the training scaler.
        frame[NUMERIC_FEATURES] = self.scaler.transform(
            frame[NUMERIC_FEATURES]
        )

        values = frame.to_numpy(dtype=np.float64).reshape(-1)

        if len(values) != len(self.weights):
            raise ValueError(
                "Prepared input does not match model dimensions."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Prepared input contains invalid values."
            )

        return values

    # ========================================================
    # CKKS-ENCRYPTED INFERENCE
    # ========================================================

    def encrypted_score(self, features):
        # Client encrypts the input features.
        encrypted_input = ts.ckks_vector(
            self.client_context,
            features.tolist(),
        )

        # Transfer ciphertext to the public-only server context.
        server_input = ts.ckks_vector_from(
            self.server_context,
            encrypted_input.serialize(),
        )

        if self.server_context.has_secret_key():
            raise RuntimeError(
                "Server secret-key check failed."
            )

        # Server evaluates the linear model on encrypted inputs.
        # Model weights and bias remain plaintext in this prototype.
        encrypted_result = (
            server_input.dot(self.weights.tolist()) + self.bias
        )

        # Client receives and decrypts the encrypted score.
        client_result = ts.ckks_vector_from(
            self.client_context,
            encrypted_result.serialize(),
        )

        return float(client_result.decrypt()[0])

    # ========================================================
    # PREDICTION AND RESULT DISPLAY
    # ========================================================

    def predict(self):
        try:
            raw = self.collect_raw_inputs()
            features = self.prepare_features(raw)

            self.result_label.config(
                text="Running encrypted inference..."
            )
            self.root.update_idletasks()

            score = self.encrypted_score(features)

            # Logistic regression class boundary: score >= 0.
            if score >= 0:
                probability = 1.0 / (
                    1.0 + math.exp(-min(score, 700))
                )
            else:
                exp_score = math.exp(max(score, -700))
                probability = exp_score / (1.0 + exp_score)

            predicted_class = int(score >= 0)

            label = (
                "Synthetic label 1"
                if predicted_class == 1
                else "Synthetic label 0"
            )

            self.result_label.config(
                text=(
                    "ENCRYPTED INFERENCE COMPLETED\n\n"
                    f"Predicted class: {label}\n"
                    f"Model probability for class 1: {probability:.4f}\n"
                    f"Decrypted linear score: {score:.6f}\n\n"
                    "Client secret key available: Yes\n"
                    "Server secret key available: No\n\n"
                    "Interpretation: this is a prediction of the synthetic "
                    "dataset label, not a clinical diagnosis or a validated "
                    "estimate of an individual's real-world heart disease risk."
                )
            )

        except Exception as exc:
            messagebox.showerror(
                "Prediction Error",
                str(exc),
                parent=self.root,
            )


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def main():
    root = tk.Tk()
    root.withdraw()

    try:
        app = EncryptedHeartRiskApp(root)
    except Exception as exc:
        messagebox.showerror(
            "Application Startup Error",
            str(exc),
            parent=root,
        )
        root.destroy()
        return

    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
