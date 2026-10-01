# Amount--Fraud Structure Fidelity

Real `amt` quantiles define 5 fixed bins.  The exact edges are in `real_amount_bin_definitions.csv`; the same edges are applied to Synthetic. `UNDERFLOW` and `OVERFLOW` rows are retained if Synthetic falls outside the Real observed range.

## Conditional Amount distributions

- Normal: KS=0.0229, Wasserstein=23.3851
- Fraud: KS=0.2548, Wasserstein=3038.1580

Fraud has substantially fewer observations, so bin-level Fraud differences should be interpreted together with the raw counts in `bin_counts_and_fraud_rates.csv`.

## Amount concentration

The largest Real-vs-Synthetic difference is `fraud` top 10%: 55.40% percentage points. Concentration is the share of that group's total Amount contributed by its highest-Amount transactions; ties are handled by taking `ceil(group rows × percentile)` rows.

## Joint distribution

| metric                             |    value | definition                                                      |
|:-----------------------------------|---------:|:----------------------------------------------------------------|
| Jensen-Shannon divergence (base 2) | 0.001274 | Squared Jensen-Shannon distance between P(Amount bin, is_fraud) |
| Jensen-Shannon distance (base 2)   | 0.035700 | sqrt(JSD); 0 indicates identical joint distributions            |
| Total variation distance           | 0.029112 | 0.5 × L1 distance between P(Amount bin, is_fraud)               |

`amount_bin_is_fraud_joint_distribution.csv` contains the cell-level probabilities used by these distances. A distance of zero would mean that both Amount-bin allocation and overall fraud prevalence match exactly.

---

# Z-conditional analysis (Z = `category`)

Bootstrap: 1000 replicates, percentile 95% CI, seed 42. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, category) — fraud group, sorted by KS complement

Subgroups need Real n ≥ 50 and Synthetic n ≥ 50 for `ok`. All subgroups are kept.
Normal group KS complement: min 0.7797, median 0.8986.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

| category       |   real_n |   synthetic_n | sample_status   |   ks_complement | ks_complement_95ci   |   wasserstein_distance |   q50_gap |    q90_gap |
|:---------------|---------:|--------------:|:----------------|----------------:|:---------------------|-----------------------:|----------:|-----------:|
| grocery_net    |      110 |           155 | ok              |          0.0839 | [0.0450, 0.1227]     |               568.5271 |  132.2892 |   969.3689 |
| gas_transport  |      517 |           262 | ok              |          0.1145 | [0.0802, 0.1565]     |               217.3244 |   78.3266 |   211.2210 |
| kids_pets      |      190 |           234 | ok              |          0.1197 | [0.0812, 0.1624]     |              1897.1984 |  167.3905 |  1369.1650 |
| health_fitness |      113 |           118 | ok              |          0.2203 | [0.1525, 0.2894]     |               377.7854 |   79.3763 |   638.0445 |
| travel         |       98 |            77 | ok              |          0.2597 | [0.1685, 0.3636]     |              6324.5820 |  550.3718 | 27153.0118 |
| shopping_pos   |      691 |           357 | ok              |          0.3697 | [0.3193, 0.4191]     |              4360.7810 | -684.3368 | 22670.4952 |
| home           |      156 |           284 | ok              |          0.4354 | [0.3720, 0.4888]     |              1144.2249 |  -84.1958 |   657.7259 |
| grocery_pos    |     1395 |           560 | ok              |          0.4579 | [0.4125, 0.4951]     |              2330.3673 |  173.5074 |  2550.5884 |
| personal_care  |      185 |            87 | ok              |          0.4760 | [0.3678, 0.5584]     |               152.8975 |   35.7344 |   411.0132 |
| entertainment  |      177 |           213 | ok              |          0.4836 | [0.4131, 0.5494]     |              3339.5092 | -165.4753 | 18900.3528 |
| food_dining    |      125 |           204 | ok              |          0.4853 | [0.4118, 0.5490]     |              2015.1007 |   39.2873 |  1254.4905 |
| misc_net       |      738 |           442 | ok              |          0.5321 | [0.4864, 0.5760]     |              4385.4529 |  -73.2402 | 22698.4810 |
| shopping_net   |     1398 |           601 | ok              |          0.5322 | [0.4916, 0.5738]     |              6892.9384 | -128.5585 | 26263.0780 |
| misc_pos       |      206 |           164 | ok              |          0.5735 | [0.4814, 0.6465]     |              3791.8205 |  163.4652 | 23741.0642 |

## E (global bins): P(Fraud | Amount bin, category)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 65 of 98 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_global.csv`, `z_bin_class_shares_global.csv`.

### Distances of P(category, bin | class) and P(category | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.005807 |   0.005674 |   0.005950 |
| synthetic_overall_fraud_rate | all     |         0.003220 |   0.003119 |   0.003312 |
| tvd_z_bin_share              | normal  |         0.097667 |   0.096455 |   0.099045 |
| jsd_z_bin_share              | normal  |         0.016324 |   0.016078 |   0.016619 |
| tvd_z_share                  | normal  |         0.052086 |   0.050763 |   0.053401 |
| tvd_z_bin_share              | fraud   |         0.493817 |   0.477320 |   0.511270 |
| jsd_z_bin_share              | fraud   |         0.310157 |   0.298434 |   0.324462 |
| tvd_z_share                  | fraud   |         0.192923 |   0.176601 |   0.212648 |

### Ten `ok` cells with the largest |lift gap|

| category       | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|:---------------|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
| shopping_net   | B05          |       196.0600 |     27390.1200 |         7785 |            0.1796 |                 0.0578 |     30.9247 |          17.9394 |   -12.9854 |
| grocery_pos    | B05          |       196.0600 |     27390.1200 |        10660 |            0.1309 |                 0.0362 |     22.5359 |          11.2341 |   -11.3018 |
| kids_pets      | B05          |       196.0600 |     27390.1200 |         1918 |            0.0000 |                 0.0304 |      0.0000 |           9.4283 |     9.4283 |
| food_dining    | B05          |       196.0600 |     27390.1200 |         1266 |            0.0000 |                 0.0302 |      0.0000 |           9.3716 |     9.3716 |
| shopping_pos   | B05          |       196.0600 |     27390.1200 |         7820 |            0.0884 |                 0.0248 |     15.2170 |           7.7095 |    -7.5075 |
| health_fitness | B05          |       196.0600 |     27390.1200 |         1286 |            0.0000 |                 0.0193 |      0.0000 |           6.0031 |     6.0031 |
| misc_net       | B05          |       196.0600 |     27390.1200 |         5438 |            0.1357 |                 0.0942 |     23.3708 |          29.2420 |     5.8712 |
| travel         | B05          |       196.0600 |     27390.1200 |         4331 |            0.0000 |                 0.0163 |      0.0000 |           5.0709 |     5.0709 |
| home           | B05          |       196.0600 |     27390.1200 |         2028 |            0.0750 |                 0.0264 |     12.9072 |           8.1940 |    -4.7132 |
| gas_transport  | B01          |         1.0000 |        47.4900 |        16387 |            0.0315 |                 0.0024 |      5.4331 |           0.7381 |    -4.6950 |

## E (within_z bins): P(Fraud | Amount bin, category)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 70 of 98 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_within_z.csv`, `z_bin_class_shares_within_z.csv`.

### Distances of P(category, bin | class) and P(category | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.005807 |   0.005660 |   0.005949 |
| synthetic_overall_fraud_rate | all     |         0.003220 |   0.003122 |   0.003327 |
| tvd_z_bin_share              | normal  |         0.098278 |   0.097112 |   0.099672 |
| jsd_z_bin_share              | normal  |         0.017461 |   0.017224 |   0.017736 |
| tvd_z_share                  | normal  |         0.052086 |   0.050784 |   0.053340 |
| tvd_z_bin_share              | fraud   |         0.704152 |   0.690994 |   0.719588 |
| jsd_z_bin_share              | fraud   |         0.526285 |   0.512092 |   0.543399 |
| tvd_z_share                  | fraud   |         0.192923 |   0.175793 |   0.212089 |

### Ten `ok` cells with the largest |lift gap|

| category      | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|:--------------|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
| grocery_pos   | B05          |       215.5500 |       397.9700 |         5000 |            0.2790 |                 0.0157 |     48.0465 |           4.8895 |   -43.1570 |
| shopping_net  | B05          |       452.3500 |      9555.2600 |         3945 |            0.3544 |                 0.0740 |     61.0263 |          22.9721 |   -38.0543 |
| shopping_pos  | B05          |       362.2590 |      9754.7200 |         4730 |            0.1461 |                 0.0338 |     25.1579 |          10.4927 |   -14.6652 |
| travel        | B05          |       523.7960 |     27390.1200 |         1641 |            0.0000 |                 0.0395 |      0.0000 |          12.2743 |    12.2743 |
| misc_net      | B04          |       208.3360 |       379.5380 |         2558 |            0.0000 |                 0.0253 |      0.0000 |           7.8496 |     7.8496 |
| entertainment | B05          |       182.4700 |       895.0600 |         3818 |            0.0464 |                 0.0126 |      7.9835 |           3.9229 |    -4.0606 |
| food_dining   | B05          |       143.4300 |       663.9200 |         3712 |            0.0013 |                 0.0127 |      0.2320 |           3.9478 |     3.7158 |
| shopping_net  | B04          |       192.6400 |       452.3500 |         3946 |            0.0000 |                 0.0116 |      0.0000 |           3.5998 |     3.5998 |
| kids_pets     | B05          |       154.1980 |       586.3400 |         4584 |            0.0000 |                 0.0105 |      0.0000 |           3.2468 |     3.2468 |
| food_dining   | B04          |       111.7100 |       143.4300 |         3713 |            0.0242 |                 0.0036 |      4.1742 |           1.1232 |    -3.0510 |
