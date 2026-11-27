# HE Experiment Results — Separate Evaluations

Each section below comes from its own original JSON file. Metrics from different experiments are not merged or substituted.

## three_he_config_benchmark.json

| Record | configuration | poly_modulus_degree | coeff_mod_bit_sizes | total_coeff_modulus_bits | setup_seconds | encrypted_score_seconds | absolute_error | numerical_test_passed | serialized_result_bytes | security_note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Config_1 | 8192 | [60, 40, 40, 60] | 200 | 0.2355 | 0.0173 | 3.3585265164504108e-06 | True | 235059 | Candidate configuration; not independently security-certified. |
| 2 | Config_2 | 16384 | [60, 40, 40, 40, 40, 60] | 280 | 1.1259 | 0.0845 | 3.974468892309346e-05 | True | 855685 | Candidate configuration; not independently security-certified. |
| 3 | Config_3 | 32768 | [60, 40, 40, 40, 40, 40, 40, 60] | 360 | 4.8456 | 1.1695 | 2.2764615938086763e-05 | True | 2503405 | Candidate configuration; not independently security-certified. |

## multi_sample_he_validation.json

| Record | configuration | samples_tested | plaintext_accuracy | encrypted_score_accuracy | prediction_agreement_with_plaintext | mean_absolute_score_error | max_absolute_score_error | total_encrypted_inference_seconds | mean_seconds_per_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Config_1 | 30 | 1.0 | 1.0 | 1.0 | 5.298393391006684e-06 | 8.358701560240434e-06 | 0.6492 | 0.0216 |
| 2 | Config_2 | 30 | 1.0 | 1.0 | 1.0 | 3.066363376156289e-05 | 9.944803866801522e-05 | 2.6977 | 0.0899 |
| 3 | Config_3 | 30 | 1.0 | 1.0 | 1.0 | 4.8136023799901416e-05 | 7.775633784135039e-05 | 10.9444 | 0.3648 |

## random_200_sample_validation.json

| Record | configuration | random_seed | samples_tested | positive_labels | negative_labels | plaintext_sample_accuracy | encrypted_sample_accuracy | prediction_agreement | mean_absolute_score_error | max_absolute_score_error | total_inference_seconds | mean_seconds_per_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Config_1 | 2026 | 200 | 94 | 106 | 0.985 | 0.985 | 1.0 | 5.061564407916053e-06 | 2.662584785184663e-05 | 3.348 | 0.0167 |
| 2 | Config_2 | 2026 | 200 | 94 | 106 | 0.985 | 0.985 | 1.0 | 3.378953297546769e-05 | 0.0002332259283264193 | 20.844 | 0.1042 |
| 3 | Config_3 | 2026 | 200 | 94 | 106 | 0.985 | 0.985 | 1.0 | 4.186717679586227e-05 | 0.0002695337566365197 | 86.19 | 0.4309 |

## full_test_config1_validation.json

| Record | configuration | poly_modulus_degree | coeff_mod_bit_sizes | test_samples | plaintext_accuracy | encrypted_score_accuracy | plaintext_f1 | encrypted_score_f1 | plaintext_roc_auc | encrypted_score_roc_auc | prediction_agreement | mean_absolute_score_error | max_absolute_score_error | total_encrypted_inference_seconds | mean_seconds_per_sample | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Config_1 | 8192 | [60, 40, 40, 60] | 7500 | 0.9824 | 0.9824 | 0.9790409653858367 | 0.9790409653858367 | 0.9987671078914065 | 0.9987671078914065 | 1.0 | 5.660597937692721e-06 | 3.423326828055906e-05 | 205.903 | 0.02745 | Synthetic-data experiment; not clinical validation or a security certification. |

## client_server_ckks_test.json

| Record | experiment | feature_count | server_has_secret_key | server_has_public_key | client_has_secret_key | plaintext_score | decrypted_encrypted_score | absolute_error | tolerance | passed | server_compute_seconds | encrypted_input_bytes | encrypted_result_bytes | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Client-server CKKS encrypted linear score | 30 | False | True | True | -23.545284365829264 | -23.54528389982006 | 4.660092045583042e-07 | 0.001 | True | 0.01833009999973001 | 331120 | 235079 | Local simulation only; no network transport or independent security audit. Model weights and bias are sent in plaintext. |

## logistic_regression_metrics.json

| Record | model | dataset | test_samples | accuracy | f1 | roc_auc | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | LogisticRegression | mechanistic | 7500 | 0.9824 | 0.9790409653858367 | 0.9987671078914065 | Synthetic-data proof-of-concept; not clinical validation. |

