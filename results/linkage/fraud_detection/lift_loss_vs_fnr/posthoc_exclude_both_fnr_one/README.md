# Fidelity–utility linkage (cell level)

Eligible cells: External Test fraud n ≥ 30 and EXP-003 cell_status == ok. ΔFNR = FNR_TSTR − FNR_TRTR (threshold as in the prediction files).
Permutation: 10000 cell-label shuffles. Paired bootstrap: 10000 replicates, 95% percentile CI. Seed 42.

## Association

| analysis        | fidelity      | utility       |   n_cells |   spearman_rho | expected_sign   |   p_perm_one_sided |   p_perm_two_sided |   bootstrap_ci_lower |   bootstrap_ci_upper |   bootstrap_valid_replicates |
|:----------------|:--------------|:--------------|----------:|---------------:|:----------------|-------------------:|-------------------:|---------------------:|---------------------:|-----------------------------:|
| primary         | lift_loss     | delta_fnr     |         9 |         0.4000 | +               |             0.1374 |             0.2822 |               0.1667 |               0.6167 |                        10000 |
| secondary_abs   | abs_lift_loss | abs_delta_fnr |         9 |         0.1333 | +               |             0.3645 |             0.7464 |              -0.1500 |               0.4100 |                        10000 |
| secondary_share | share_loss    | delta_fnr     |         9 |         0.3000 | +               |             0.2199 |             0.4324 |               0.1167 |               0.5000 |                        10000 |

## Coverage

|                                      |       value |
|:-------------------------------------|------------:|
| test_rows                            | 555719.0000 |
| test_fraud                           |   2145.0000 |
| test_rows_outside_real_amount_range  |      0.0000 |
| test_fraud_outside_real_amount_range |      0.0000 |
| test_fraud_in_eligible_cells         |   1829.0000 |
| n_cells                              |     70.0000 |
| n_eligible_cells                     |      9.0000 |
| overall_fnr_trtr                     |      0.3427 |
| overall_fnr_tstr                     |      0.4149 |

## Eligible cells (sorted by LiftLoss)

| category      | amount_bin   |   amount_lower |   amount_upper |   test_fraud_n |   real_lift |   synthetic_lift |   lift_loss |   share_loss |   fnr_trtr |   fnr_tstr |   delta_fnr |   delta_fnr_ci_lower |   delta_fnr_ci_upper |
|:--------------|:-------------|---------------:|---------------:|---------------:|------------:|-----------------:|------------:|-------------:|-----------:|-----------:|------------:|---------------------:|---------------------:|
| misc_net      | B05          |       196.0600 |     27390.1200 |            267 |     23.3708 |          14.0165 |      9.3543 |       0.0472 |     0.2172 |     0.3745 |      0.1573 |               0.1124 |               0.2022 |
| shopping_net  | B05          |       196.0600 |     27390.1200 |            506 |     30.9247 |          23.3097 |      7.6150 |       0.0308 |     0.2016 |     0.2727 |      0.0711 |               0.0474 |               0.0968 |
| home          | B05          |       196.0600 |     27390.1200 |             65 |     12.9072 |           5.9080 |      6.9992 |       0.0120 |     0.8000 |     1.0000 |      0.2000 |               0.1077 |               0.2923 |
| grocery_pos   | B05          |       196.0600 |     27390.1200 |            485 |     22.5359 |          17.1718 |      5.3641 |       0.0845 |     0.0227 |     0.0412 |      0.0186 |               0.0021 |               0.0351 |
| gas_transport | B01          |         1.0000 |        47.4900 |            154 |      5.4331 |           4.7206 |      0.7126 |       0.0116 |     0.0325 |     0.3961 |      0.3636 |               0.2857 |               0.4416 |
| grocery_net   | B01          |         1.0000 |        47.4900 |             41 |      1.2210 |           1.2480 |     -0.0270 |       0.0002 |     1.0000 |     0.9756 |     -0.0244 |              -0.0732 |               0.0000 |
| misc_pos      | B01          |         1.0000 |        47.4900 |             39 |      0.4285 |           1.0285 |     -0.6001 |      -0.0256 |     1.0000 |     0.8718 |     -0.1282 |              -0.2308 |              -0.0256 |
| entertainment | B05          |       196.0600 |     27390.1200 |             59 |      9.6307 |          11.3230 |     -1.6924 |      -0.0096 |     0.6102 |     0.6949 |      0.0847 |              -0.0508 |               0.2203 |
| shopping_pos  | B05          |       196.0600 |     27390.1200 |            213 |     15.2170 |          18.7871 |     -3.5702 |      -0.0519 |     0.3615 |     0.4131 |      0.0516 |               0.0094 |               0.0939 |
