# Fidelity–utility linkage (cell level)

Eligible cells: External Test fraud n ≥ 30 and EXP-003 cell_status == ok. ΔFNR = FNR_TSTR − FNR_TRTR (threshold as in the prediction files).
Permutation: 10000 cell-label shuffles. Paired bootstrap: 10000 replicates, 95% percentile CI. Seed 42.

## Association

| analysis        | fidelity      | utility       |   n_cells |   spearman_rho | expected_sign   |   p_perm_one_sided |   p_perm_two_sided |   bootstrap_ci_lower |   bootstrap_ci_upper |   bootstrap_valid_replicates |
|:----------------|:--------------|:--------------|----------:|---------------:|:----------------|-------------------:|-------------------:|---------------------:|---------------------:|-----------------------------:|
| primary         | lift_loss     | delta_fnr     |        14 |         0.7260 | +               |             0.0018 |             0.0034 |               0.4518 |               0.7440 |                        10000 |
| secondary_abs   | abs_lift_loss | abs_delta_fnr |        14 |         0.3349 | +               |             0.1178 |             0.2408 |               0.2135 |               0.5237 |                        10000 |
| secondary_share | share_loss    | delta_fnr     |        14 |         0.7800 | +               |             0.0008 |             0.0015 |               0.5124 |               0.7845 |                        10000 |

## Coverage

|                                      | value                  |
|:-------------------------------------|:-----------------------|
| test_rows                            | 555719                 |
| test_fraud                           | 2145                   |
| test_rows_outside_real_amount_range  | 0                      |
| test_fraud_outside_real_amount_range | 0                      |
| test_fraud_in_eligible_cells         | 2089                   |
| n_cells                              | 70                     |
| n_eligible_cells                     | 14                     |
| overall_fnr_trtr                     | 0.34265734265734266    |
| overall_fnr_tstr                     | 0.3473193473193473     |
| tstr_matched_threshold               | 0.42054462000000004    |
| calibration_normals                  | 276787                 |
| evaluation_normals                   | 276787                 |
| calibration_fp_trtr                  | 136                    |
| calibration_fp_tstr_matched          | 136                    |
| evaluation_fpr_trtr                  | 0.00038296596299681703 |
| evaluation_fpr_tstr_matched          | 0.000401030395213648   |
| split_seed                           | SeedSequence([42, 7])  |

## Eligible cells (sorted by LiftLoss)

| category       | amount_bin   |   amount_lower |   amount_upper |   test_fraud_n |   real_lift |   synthetic_lift |   lift_loss |   share_loss |   fnr_trtr |   fnr_tstr |   delta_fnr |   delta_fnr_ci_lower |   delta_fnr_ci_upper |
|:---------------|:-------------|---------------:|---------------:|---------------:|------------:|-----------------:|------------:|-------------:|-----------:|-----------:|------------:|---------------------:|---------------------:|
| misc_net       | B05          |       196.0600 |     27390.1200 |            267 |     23.3708 |          14.0165 |      9.3543 |       0.0472 |     0.2172 |     0.2846 |      0.0674 |               0.0187 |               0.1161 |
| shopping_net   | B05          |       196.0600 |     27390.1200 |            506 |     30.9247 |          23.3097 |      7.6150 |       0.0308 |     0.2016 |     0.1581 |     -0.0435 |              -0.0731 |              -0.0138 |
| home           | B05          |       196.0600 |     27390.1200 |             65 |     12.9072 |           5.9080 |      6.9992 |       0.0120 |     0.8000 |     1.0000 |      0.2000 |               0.1077 |               0.3077 |
| grocery_pos    | B05          |       196.0600 |     27390.1200 |            485 |     22.5359 |          17.1718 |      5.3641 |       0.0845 |     0.0227 |     0.0289 |      0.0062 |              -0.0082 |               0.0206 |
| food_dining    | B03          |        83.0600 |       136.5800 |             44 |      2.1604 |           1.3177 |      0.8427 |       0.0074 |     1.0000 |     1.0000 |      0.0000 |               0.0000 |               0.0000 |
| gas_transport  | B01          |         1.0000 |        47.4900 |            154 |      5.4331 |           4.7206 |      0.7126 |       0.0116 |     0.0325 |     0.3312 |      0.2987 |               0.2273 |               0.3701 |
| kids_pets      | B01          |         1.0000 |        47.4900 |             65 |      0.7087 |           0.4796 |      0.2291 |       0.0098 |     1.0000 |     1.0000 |      0.0000 |               0.0000 |               0.0000 |
| travel         | B01          |         1.0000 |        47.4900 |             40 |      0.5994 |           0.3939 |      0.2055 |       0.0057 |     1.0000 |     1.0000 |      0.0000 |               0.0000 |               0.0000 |
| personal_care  | B01          |         1.0000 |        47.4900 |             59 |      0.5780 |           0.4726 |      0.1054 |       0.0051 |     1.0000 |     1.0000 |      0.0000 |               0.0000 |               0.0000 |
| health_fitness | B01          |         1.0000 |        47.4900 |             52 |      0.5245 |           0.4382 |      0.0863 |       0.0030 |     1.0000 |     1.0000 |      0.0000 |               0.0000 |               0.0000 |
| grocery_net    | B01          |         1.0000 |        47.4900 |             41 |      1.2210 |           1.2480 |     -0.0270 |       0.0002 |     1.0000 |     0.9024 |     -0.0976 |              -0.1951 |              -0.0244 |
| misc_pos       | B01          |         1.0000 |        47.4900 |             39 |      0.4285 |           1.0285 |     -0.6001 |      -0.0256 |     1.0000 |     0.8205 |     -0.1795 |              -0.3077 |              -0.0769 |
| entertainment  | B05          |       196.0600 |     27390.1200 |             59 |      9.6307 |          11.3230 |     -1.6924 |      -0.0096 |     0.6102 |     0.5254 |     -0.0847 |              -0.2203 |               0.0508 |
| shopping_pos   | B05          |       196.0600 |     27390.1200 |            213 |     15.2170 |          18.7871 |     -3.5702 |      -0.0519 |     0.3615 |     0.2629 |     -0.0986 |              -0.1455 |              -0.0563 |
