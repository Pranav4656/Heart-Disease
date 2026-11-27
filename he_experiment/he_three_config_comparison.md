# Three-Configuration CKKS Experiment Comparison

Values below are extracted from existing experiment JSON files. Blank cells mean the source did not report that metric.

| configuration | poly_modulus_degree | coeff_mod_bit_sizes | test_samples | prediction_agreement | mean_absolute_score_error | max_absolute_score_error | mean_seconds_per_sample | encrypted_score_seconds | serialized_result_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Config_1 | 8192 | [60, 40, 40, 60] | 7500 | 1.0 | 5.660597937692721e-06 | 3.423326828055906e-05 | 0.02745 | 0.0173 | 235059 |
| Config_2 | 16384 | [60, 40, 40, 40, 40, 60] |  | 1.0 | 3.378953297546769e-05 | 0.0002332259283264193 | 0.1042 | 0.0845 | 855685 |
| Config_3 | 32768 | [60, 40, 40, 40, 40, 40, 40, 60] |  | 1.0 | 4.186717679586227e-05 | 0.0002695337566365197 | 0.4309 | 1.1695 | 2503405 |

## Additional experiments

### client_server_ckks_test.json

- **experiment:** Client-server CKKS encrypted linear score
- **feature_count:** 30
- **server_has_secret_key:** False
- **server_has_public_key:** True
- **client_has_secret_key:** True
- **plaintext_score:** -23.545284365829264
- **decrypted_encrypted_score:** -23.54528389982006
- **absolute_error:** 4.660092045583042e-07
- **tolerance:** 0.001
- **passed:** True
- **server_compute_seconds:** 0.01833009999973001
- **encrypted_input_bytes:** 331120
- **encrypted_result_bytes:** 235079
- **note:** Local simulation only; no network transport or independent security audit. Model weights and bias are sent in plaintext.

### logistic_regression_metrics.json

- **model:** LogisticRegression
- **dataset:** mechanistic
- **test_samples:** 7500
- **accuracy:** 0.9824
- **f1:** 0.9790409653858367
- **roc_auc:** 0.9987671078914065
- **note:** Synthetic-data proof-of-concept; not clinical validation.

