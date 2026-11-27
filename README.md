# Heart Disease Detection Using Urinary Biomarkers

<p align="center">
  <img src="https://img.shields.io/badge/Python-Research-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Machine_Learning-Model_Comparison-purple?style=for-the-badge" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Privacy-CKKS%20%7C%20HE-teal?style=for-the-badge" alt="Homomorphic Encryption">
  <img src="https://img.shields.io/badge/Status-Research_Prototype-orange?style=for-the-badge" alt="Research Prototype">
</p>

<p align="center">
  <em>Exploring heart disease classification through urinary biomarkers, machine learning, and privacy-preserving computation.</em>
</p>

---

## Overview

Heart disease classification can involve analysing multiple clinical features to identify patterns associated with disease.

This research project explores a machine learning approach using urinary biomarkers and associated clinical features. It combines model development and comparative evaluation with experiments in privacy-preserving prediction using Homomorphic Encryption (HE).

The project investigates two complementary directions:

- **Predictive modelling:** Training and comparing machine learning and deep learning models.
- **Privacy-preserving computation:** Exploring encrypted prediction workflows using CKKS-based Homomorphic Encryption.

The goal is to build an experimental framework for classification, evaluation, and privacy-oriented inference.

> This project is a research prototype and is not intended for clinical diagnosis or medical decision-making.

## Table of Contents

- [Research Objectives](#research-objectives)
- [System Workflow](#system-workflow)
- [Machine Learning Models](#machine-learning-models)
- [Homomorphic Encryption Experiments](#homomorphic-encryption-experiments)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Experiment Results](#experiment-results)
- [Research Notes](#research-notes)
- [Future Directions](#future-directions)

---

## Research Objectives

The project focuses on:

1. Preparing urinary biomarker and associated clinical feature datasets.
2. Training multiple machine learning and deep learning models.
3. Comparing model performance using classification metrics.
4. Generating confusion matrices and visual comparisons.
5. Investigating encrypted prediction using CKKS.
6. Evaluating encrypted prediction workflows across different configurations.
7. Exploring client-server encrypted prediction and integrity validation.

## System Workflow

```mermaid
flowchart TD
    A["Urinary Biomarker Data"] --> B["Preprocessing"]
    B --> C["Feature Preparation"]
    C --> D["Model Training"]

    D --> E["Model Evaluation"]
    E --> F["Model Comparison"]
    F --> G["Metrics and Visualizations"]

    D --> H["HE Experiment"]
    H --> I["CKKS Configuration"]
    I --> J["Encrypted Prediction"]
    J --> K["Prediction Validation"]
    K --> L["HE Comparison and Reports"]
```

<details>
<summary><strong>How the workflow is organised</strong></summary>

- **Data preparation:** Input datasets are processed into suitable formats for model training.
- **Model development:** Multiple algorithms are trained and evaluated.
- **Comparative analysis:** Model results are collected and visualised.
- **HE experiments:** Selected prediction workflows are investigated using encrypted computation.
- **Validation:** Encrypted prediction outputs are compared against reference results.

</details>

---

## Machine Learning Models

The project explores different approaches to classification.

| Model | Approach |
|---|---|
| Random Forest | Tree-based ensemble learning |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CNN | Deep learning |
| CRF | Conditional probabilistic modelling |
| Weighted Mean Swarm MLP | Neural network-based modelling |

The repository also contains probabilistic variants of several model implementations.

### Model Evaluation

The project includes scripts for:

- Model comparison
- Reference model comparison
- Confusion matrix generation
- Evaluation metrics
- Prediction analysis

The evaluation scripts are designed to support comparative analysis across the implemented models.

---

## Homomorphic Encryption Experiments

The `he_experiment/` directory contains experiments investigating prediction with Homomorphic Encryption.

Homomorphic Encryption enables certain computations to be performed directly on encrypted data without first decrypting the input.

### Research Focus

- CKKS-based encrypted computation
- Encrypted linear score testing
- Client-server encrypted prediction
- Multiple HE configuration benchmarks
- Prediction validation
- Reference output comparison
- Experiment result consolidation

### HE Experiment Workflow

```mermaid
flowchart LR
    A["Input Features"] --> B["CKKS Encoding"]
    B --> C["Encryption"]
    C --> D["Encrypted Computation"]
    D --> E["Encrypted Result"]
    E --> F["Decryption"]
    F --> G["Prediction Validation"]
```

### Experiment Components

<details>
<summary><strong>Training and prediction</strong></summary>

| File | Purpose |
|---|---|
| `train_he_model.py` | HE-related model training workflow |
| `run_he_prediction.py` | HE prediction execution |
| `prediction_app.py` | Prediction application |

</details>

<details>
<summary><strong>Configuration benchmarking</strong></summary>

| File | Purpose |
|---|---|
| `benchmark_he_configs.py` | Benchmark HE configurations |
| `build_he_comparison.py` | Build HE comparison outputs |
| `build_he_comparison_v2.py` | Updated comparison workflow |
| `three_he_config_benchmark.json` | Three-configuration benchmark results |

</details>

<details>
<summary><strong>Validation and testing</strong></summary>

| File | Purpose |
|---|---|
| `test_ckks_linear_score.py` | CKKS linear score testing |
| `client_server_ckks_test.py` | Client-server CKKS testing |
| `validate_he_predictions.py` | HE prediction validation |
| `validate_random_samples.py` | Random sample validation |
| `validate_full_test_config1.py` | Configuration 1 validation |
| `validate_full_test_config2.py` | Configuration 2 validation |
| `validate_full_test_config3.py` | Configuration 3 validation |

</details>

### HE Results

The experiment directory contains JSON, CSV, and Markdown outputs documenting:

- Configuration-specific validation
- Prediction comparison results
- Separate experiment results
- Consolidated experiment summaries
- Three-configuration comparison

These files provide the recorded outputs for the experiments. Performance values should be interpreted according to the corresponding experiment configuration and validation method.

---

## Project Structure

```text
Heart-Disease-Urine/
│
├── comparison/
│   └── Model comparison visualizations
│
├── data/
│   └── Input datasets
│
├── preprocessed_data/
│   └── Processed datasets
│
├── results/
│   └── Model evaluation outputs
│
├── he_experiment/
│   ├── Model training and prediction
│   ├── CKKS experiments
│   ├── Configuration benchmarks
│   ├── Validation scripts
│   └── Experiment reports
│
├── preprocess.py
├── compare_all_models.py
├── reference_model_comparison.py
├── create_confusion_matrices.py
│
├── train_random_forest.py
├── train_xgboost.py
├── train_lightgbm.py
├── train_cnn.py
├── train_crf.py
├── train_swarm_mlp.py
│
├── requirements.txt
└── README.md
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, pandas |
| Machine Learning | scikit-learn |
| Boosting | XGBoost, LightGBM |
| Deep Learning | TensorFlow / Keras |
| Probabilistic Modelling | sklearn-crfsuite |
| Homomorphic Encryption | CKKS-based experiments |
| Visualisation | Matplotlib |
| Model Utilities | Joblib |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Pranav4656/Heart-Disease-Urine.git
```

Navigate to the project directory:

```bash
cd Heart-Disease-Urine
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

### 1. Preprocessing

```bash
python preprocess.py
```

### 2. Model Training

Run the required model training scripts from the project root.

Example:

```bash
python train_random_forest.py
```

Other available training scripts include:

```bash
python train_xgboost.py
python train_lightgbm.py
python train_cnn.py
python train_crf.py
python train_swarm_mlp.py
```

### 3. Model Comparison

```bash
python compare_all_models.py
```

### 4. Confusion Matrices

```bash
python create_confusion_matrices.py
```

### 5. HE Experiments

The HE experiment scripts are located in:

```text
he_experiment/
```

Run the relevant training, prediction, benchmark, or validation script according to the experiment being reproduced.

For example:

```bash
python he_experiment/test_ckks_linear_score.py
```

The HE experiments may require additional configuration or dependencies beyond the main model workflow.

---

## Experiment Results

The repository contains experiment outputs in multiple formats.

| Directory | Contents |
|---|---|
| `results/` | Model evaluation outputs |
| `comparison/` | Comparison plots and confusion matrices |
| `he_experiment/` | HE experiment metrics, validation outputs, and reports |

The HE experiment results include configuration comparisons and validation records.

No performance claims are made here without reference to the corresponding recorded experiment results.

---

## Research Notes

This project is an experimental investigation of machine learning and privacy-preserving computation using urinary biomarker-related data.

Important considerations:

- Model performance depends on dataset quality and experimental design.
- Results should be interpreted in the context of the available data.
- Homomorphic Encryption introduces computational and numerical considerations.
- Encrypted prediction results should be evaluated against appropriate reference outputs.
- The project does not establish clinical validity or replace professional medical evaluation.

---

## Future Directions

Potential directions for further research include:

- Further evaluation of encrypted prediction accuracy
- Optimisation of HE computation and inference time
- Additional privacy-preserving validation
- Improved experiment reproducibility
- Expanded model comparison
- Clearer documentation of dataset provenance and experimental methodology

---

<p align="center">
  <strong>Heart Disease Detection Using Urinary Biomarkers</strong>
  <br>
  <em>Machine Learning · Biomarker Research · Privacy-Preserving Computation</em>
</p>
