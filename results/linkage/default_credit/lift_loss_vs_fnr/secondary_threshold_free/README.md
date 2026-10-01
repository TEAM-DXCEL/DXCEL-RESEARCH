# Fidelity–utility linkage (cell level)

Eligible cells: External Test fraud n ≥ 30 and EXP-003 cell_status == ok. ΔFNR = FNR_TSTR − FNR_TRTR (threshold as in the prediction files).
Permutation: 10000 cell-label shuffles. Paired bootstrap: 10000 replicates, 95% percentile CI. Seed 42.

## Association

| analysis              | fidelity   | utility         |   n_cells |   spearman_rho | expected_sign   |   p_perm_one_sided |   p_perm_two_sided |   bootstrap_ci_lower |   bootstrap_ci_upper |   bootstrap_valid_replicates |
|:----------------------|:-----------|:----------------|----------:|---------------:|:----------------|-------------------:|-------------------:|---------------------:|---------------------:|-----------------------------:|
| robust_primary        | lift_loss  | delta_auc       |         6 |         0.6571 | +               |             0.0858 |             0.1707 |              -0.0857 |               0.8286 |                        10000 |
| robust_secondary_prob | lift_loss  | delta_mean_prob |         6 |         0.8857 | +               |             0.0181 |             0.0342 |               0.3714 |               0.9429 |                        10000 |

## Coverage

|                                      |     value |
|:-------------------------------------|----------:|
| test_rows                            | 3000.0000 |
| test_fraud                           |  664.0000 |
| test_rows_outside_real_amount_range  |    0.0000 |
| test_fraud_outside_real_amount_range |    0.0000 |
| test_fraud_in_eligible_cells         |  433.0000 |
| n_cells                              |   55.0000 |
| n_eligible_cells                     |    6.0000 |
| overall_fnr_trtr                     |    0.6431 |
| overall_fnr_tstr                     |    0.6521 |

## Eligible cells (sorted by LiftLoss)

|   PAY_0 | amount_bin   |   amount_lower |   amount_upper |   test_fraud_n |   real_lift |   synthetic_lift |   lift_loss |   share_loss |   fnr_trtr |   fnr_tstr |   auc_trtr |   auc_tstr |   delta_auc |   delta_auc_ci_lower |   delta_auc_ci_upper |   mean_prob_trtr |   mean_prob_tstr |   delta_mean_prob |
|--------:|:-------------|---------------:|---------------:|---------------:|------------:|-----------------:|------------:|-------------:|-----------:|-----------:|-----------:|-----------:|------------:|---------------------:|---------------------:|-----------------:|-----------------:|------------------:|
|      -1 | B01          |     10000.0000 |    140000.0000 |             50 |      1.0499 |           0.7384 |      0.3115 |       0.0133 |     0.9600 |     0.9400 |     0.8111 |     0.7496 |      0.0615 |               0.0164 |               0.1109 |           0.2971 |           0.2384 |            0.0587 |
|       1 | B01          |     10000.0000 |    140000.0000 |             54 |      1.7972 |           1.6516 |      0.1456 |       0.0200 |     0.6481 |     0.7037 |     0.9248 |     0.9190 |      0.0058 |              -0.0102 |               0.0226 |           0.4294 |           0.4168 |            0.0126 |
|       0 | B01          |     10000.0000 |    140000.0000 |            133 |      0.7378 |           0.6168 |      0.1210 |       0.0438 |     0.9774 |     1.0000 |     0.6757 |     0.5744 |      0.1014 |               0.0679 |               0.1355 |           0.2139 |           0.1742 |            0.0396 |
|      -1 | B02          |    140000.0000 |    240000.0000 |             37 |      0.7156 |           0.7662 |     -0.0506 |       0.0013 |     1.0000 |     0.9730 |     0.6658 |     0.6822 |     -0.0164 |              -0.0796 |               0.0471 |           0.1928 |           0.1983 |           -0.0056 |
|       2 | B01          |     10000.0000 |    140000.0000 |            129 |      3.1491 |           3.2290 |     -0.0800 |       0.0197 |     0.0155 |     0.0233 |     0.9834 |     0.9819 |      0.0015 |              -0.0008 |               0.0041 |           0.7146 |           0.7136 |            0.0010 |
|       0 | B02          |    140000.0000 |    240000.0000 |             30 |      0.3953 |           0.4755 |     -0.0802 |      -0.0103 |     1.0000 |     1.0000 |     0.4019 |     0.4045 |     -0.0026 |              -0.1004 |               0.0963 |           0.1139 |           0.1307 |           -0.0168 |
