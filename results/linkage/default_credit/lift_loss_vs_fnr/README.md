# Fidelity–utility linkage (cell level)

Eligible cells: External Test fraud n ≥ 30 and EXP-003 cell_status == ok. ΔFNR = FNR_TSTR − FNR_TRTR (threshold as in the prediction files).
Permutation: 10000 cell-label shuffles. Paired bootstrap: 10000 replicates, 95% percentile CI. Seed 42.

## Association

| analysis        | fidelity      | utility       |   n_cells |   spearman_rho | expected_sign   |   p_perm_one_sided |   p_perm_two_sided |   bootstrap_ci_lower |   bootstrap_ci_upper |   bootstrap_valid_replicates |
|:----------------|:--------------|:--------------|----------:|---------------:|:----------------|-------------------:|-------------------:|---------------------:|---------------------:|-----------------------------:|
| primary         | lift_loss     | delta_fnr     |         6 |         0.1429 | +               |             0.3946 |             0.8019 |              -0.5768 |               0.7827 |                         9997 |
| secondary_abs   | abs_lift_loss | abs_delta_fnr |         6 |         0.1429 | +               |             0.4070 |             0.7978 |              -0.5161 |               0.8986 |                         9997 |
| secondary_share | share_loss    | delta_fnr     |         6 |         0.7714 | +               |             0.0474 |             0.1002 |               0.0857 |               0.8804 |                         9997 |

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

|   PAY_0 | amount_bin   |   amount_lower |   amount_upper |   test_fraud_n |   real_lift |   synthetic_lift |   lift_loss |   share_loss |   fnr_trtr |   fnr_tstr |   delta_fnr |   delta_fnr_ci_lower |   delta_fnr_ci_upper |
|--------:|:-------------|---------------:|---------------:|---------------:|------------:|-----------------:|------------:|-------------:|-----------:|-----------:|------------:|---------------------:|---------------------:|
|      -1 | B01          |     10000.0000 |    140000.0000 |             50 |      1.0499 |           0.7384 |      0.3115 |       0.0133 |     0.9600 |     0.9400 |     -0.0200 |              -0.0800 |               0.0400 |
|       1 | B01          |     10000.0000 |    140000.0000 |             54 |      1.7972 |           1.6516 |      0.1456 |       0.0200 |     0.6481 |     0.7037 |      0.0556 |              -0.0556 |               0.1667 |
|       0 | B01          |     10000.0000 |    140000.0000 |            133 |      0.7378 |           0.6168 |      0.1210 |       0.0438 |     0.9774 |     1.0000 |      0.0226 |               0.0000 |               0.0526 |
|      -1 | B02          |    140000.0000 |    240000.0000 |             37 |      0.7156 |           0.7662 |     -0.0506 |       0.0013 |     1.0000 |     0.9730 |     -0.0270 |              -0.0811 |               0.0000 |
|       2 | B01          |     10000.0000 |    140000.0000 |            129 |      3.1491 |           3.2290 |     -0.0800 |       0.0197 |     0.0155 |     0.0233 |      0.0078 |              -0.0155 |               0.0310 |
|       0 | B02          |    140000.0000 |    240000.0000 |             30 |      0.3953 |           0.4755 |     -0.0802 |      -0.0103 |     1.0000 |     1.0000 |      0.0000 |               0.0000 |               0.0000 |
