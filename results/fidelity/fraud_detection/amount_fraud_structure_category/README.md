# Amount--Fraud Structure Fidelity

Real `amt` quantiles define 5 fixed bins.  The exact edges are in `real_amount_bin_definitions.csv`; the same edges are applied to Synthetic. `UNDERFLOW` and `OVERFLOW` rows are retained if Synthetic falls outside the Real observed range.

## Conditional Amount distributions

- Normal: KS=0.0105, Wasserstein=5.2745
- Fraud: KS=0.1362, Wasserstein=117.1426

Fraud has substantially fewer observations, so bin-level Fraud differences should be interpreted together with the raw counts in `bin_counts_and_fraud_rates.csv`.

## Amount concentration

The largest Real-vs-Synthetic difference is `fraud` top 25%: 10.14% percentage points. Concentration is the share of that group's total Amount contributed by its highest-Amount transactions; ties are handled by taking `ceil(group rows × percentile)` rows.

## Joint distribution

| metric                             |    value | definition                                                      |
|:-----------------------------------|---------:|:----------------------------------------------------------------|
| Jensen-Shannon divergence (base 2) | 0.000653 | Squared Jensen-Shannon distance between P(Amount bin, is_fraud) |
| Jensen-Shannon distance (base 2)   | 0.025545 | sqrt(JSD); 0 indicates identical joint distributions            |
| Total variation distance           | 0.011364 | 0.5 × L1 distance between P(Amount bin, is_fraud)               |

`amount_bin_is_fraud_joint_distribution.csv` contains the cell-level probabilities used by these distances. A distance of zero would mean that both Amount-bin allocation and overall fraud prevalence match exactly.

---

# Z-conditional analysis (Z = `category`)

Bootstrap: 1000 replicates, percentile 95% CI, seed 42. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, category) — fraud group, sorted by KS complement

Subgroups need Real n ≥ 50 and Synthetic n ≥ 50 for `ok`. All subgroups are kept.
Normal group KS complement: min 0.9155, median 0.9742.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

| category       |   real_n |   synthetic_n | sample_status   |   ks_complement | ks_complement_95ci   |   wasserstein_distance |   q50_gap |   q90_gap |
|:---------------|---------:|--------------:|:----------------|----------------:|:---------------------|-----------------------:|----------:|----------:|
| home           |      156 |           308 | ok              |          0.4797 | [0.4087, 0.5381]     |                85.5179 |  -56.0493 |   42.0952 |
| health_fitness |      113 |           237 | ok              |          0.4953 | [0.4125, 0.5570]     |                25.9768 |    5.9840 |   55.2634 |
| entertainment  |      177 |           550 | ok              |          0.6058 | [0.5602, 0.6404]     |               120.3320 |  -56.2583 |   -6.2353 |
| misc_net       |      738 |           918 | ok              |          0.6235 | [0.5854, 0.6548]     |               178.0975 |  -61.9687 |   43.9891 |
| food_dining    |      125 |           388 | ok              |          0.6418 | [0.5801, 0.6675]     |                54.1401 |    1.4072 |  102.7369 |
| grocery_net    |      110 |           263 | ok              |          0.6426 | [0.5733, 0.6950]     |                29.4751 |   -0.2157 |   94.5627 |
| misc_pos       |      206 |           928 | ok              |          0.6449 | [0.5764, 0.7177]     |               107.3827 |   25.9589 | -311.8029 |
| kids_pets      |      190 |           296 | ok              |          0.6457 | [0.5844, 0.6960]     |                21.6508 |   -0.3379 |   43.2009 |
| personal_care  |      185 |           295 | ok              |          0.6934 | [0.6041, 0.7454]     |                17.6171 |    3.8314 |   24.4351 |
| grocery_pos    |     1395 |          1884 | ok              |          0.6967 | [0.6697, 0.7182]     |                47.0636 |  -12.4718 |   45.9501 |
| travel         |       98 |           133 | ok              |          0.7019 | [0.6090, 0.7675]     |                20.6332 |   -0.0505 |   28.9346 |
| shopping_net   |     1398 |          2451 | ok              |          0.7051 | [0.6775, 0.7236]     |               258.7512 |  -63.0702 |   23.6030 |
| shopping_pos   |      691 |          2007 | ok              |          0.7443 | [0.7134, 0.7634]     |               225.8138 |  -35.2274 |   40.9490 |
| gas_transport  |      517 |           975 | ok              |          0.7794 | [0.7495, 0.8019]     |                19.9482 |    0.4246 |   39.3323 |

## E (global bins): P(Fraud | Amount bin, category)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 65 of 98 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_global.csv`, `z_bin_class_shares_global.csv`.

### Distances of P(category, bin | class) and P(category | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.005807 |   0.005674 |   0.005950 |
| synthetic_overall_fraud_rate | all     |         0.009968 |   0.009786 |   0.010130 |
| tvd_z_bin_share              | normal  |         0.018441 |   0.017901 |   0.020190 |
| jsd_z_bin_share              | normal  |         0.001061 |   0.001019 |   0.001156 |
| tvd_z_share                  | normal  |         0.006167 |   0.005059 |   0.007514 |
| tvd_z_bin_share              | fraud   |         0.219194 |   0.206143 |   0.233375 |
| jsd_z_bin_share              | fraud   |         0.082982 |   0.078891 |   0.088901 |
| tvd_z_share                  | fraud   |         0.143659 |   0.132652 |   0.159526 |

### Ten `ok` cells with the largest |lift gap|

| category      | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|:--------------|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
| misc_net      | B05          |       196.0600 |     27390.1200 |         5438 |            0.1357 |                 0.1397 |     23.3708 |          14.0165 |    -9.3543 |
| shopping_net  | B05          |       196.0600 |     27390.1200 |         7785 |            0.1796 |                 0.2324 |     30.9247 |          23.3097 |    -7.6150 |
| home          | B05          |       196.0600 |     27390.1200 |         2028 |            0.0750 |                 0.0589 |     12.9072 |           5.9080 |    -6.9992 |
| grocery_pos   | B05          |       196.0600 |     27390.1200 |        10660 |            0.1309 |                 0.1712 |     22.5359 |          17.1718 |    -5.3641 |
| food_dining   | B05          |       196.0600 |     27390.1200 |         1266 |            0.0000 |                 0.0416 |      0.0000 |           4.1755 |     4.1755 |
| shopping_pos  | B05          |       196.0600 |     27390.1200 |         7820 |            0.0884 |                 0.1873 |     15.2170 |          18.7871 |     3.5702 |
| food_dining   | B04          |       136.5800 |       196.0600 |         3073 |            0.0036 |                 0.0259 |      0.6164 |           2.5950 |     1.9785 |
| entertainment | B05          |       196.0600 |     27390.1200 |         3165 |            0.0559 |                 0.1129 |      9.6307 |          11.3230 |     1.6924 |
| shopping_net  | B04          |       136.5800 |       196.0600 |         2102 |            0.0000 |                 0.0149 |      0.0000 |           1.4951 |     1.4951 |
| misc_pos      | B03          |        83.0600 |       136.5800 |         4199 |            0.0000 |                 0.0137 |      0.0000 |           1.3734 |     1.3734 |

## E (within_z bins): P(Fraud | Amount bin, category)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 70 of 98 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_within_z.csv`, `z_bin_class_shares_within_z.csv`.

### Distances of P(category, bin | class) and P(category | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.005807 |   0.005660 |   0.005949 |
| synthetic_overall_fraud_rate | all     |         0.009968 |   0.009790 |   0.010159 |
| tvd_z_bin_share              | normal  |         0.024416 |   0.023544 |   0.026011 |
| jsd_z_bin_share              | normal  |         0.001490 |   0.001441 |   0.001589 |
| tvd_z_share                  | normal  |         0.006167 |   0.005096 |   0.007552 |
| tvd_z_bin_share              | fraud   |         0.260910 |   0.249023 |   0.275025 |
| jsd_z_bin_share              | fraud   |         0.117822 |   0.113112 |   0.124364 |
| tvd_z_share                  | fraud   |         0.143659 |   0.132401 |   0.160382 |

### Ten `ok` cells with the largest |lift gap|

| category     | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|:-------------|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
| misc_net     | B05          |       379.5380 |      4084.3400 |         2558 |            0.2885 |                 0.2659 |     49.6836 |          26.6700 |   -23.0136 |
| shopping_net | B05          |       452.3500 |      9555.2600 |         3945 |            0.3544 |                 0.3819 |     61.0263 |          38.3112 |   -22.7151 |
| grocery_pos  | B05          |       215.5500 |       397.9700 |         5000 |            0.2790 |                 0.3228 |     48.0465 |          32.3816 |   -15.6648 |
| shopping_pos | B05          |       362.2590 |      9754.7200 |         4730 |            0.1461 |                 0.2854 |     25.1579 |          28.6288 |     3.4709 |
| shopping_net | B04          |       192.6400 |       452.3500 |         3946 |            0.0000 |                 0.0319 |      0.0000 |           3.2046 |     3.2046 |
| food_dining  | B05          |       143.4300 |       663.9200 |         3712 |            0.0013 |                 0.0316 |      0.2320 |           3.1712 |     2.9393 |
| misc_net     | B04          |       208.3360 |       379.5380 |         2558 |            0.0000 |                 0.0247 |      0.0000 |           2.4816 |     2.4816 |
| food_dining  | B04          |       111.7100 |       143.4300 |         3713 |            0.0242 |                 0.0191 |      4.1742 |           1.9209 |    -2.2533 |
| home         | B05          |       150.3800 |       560.8100 |         4975 |            0.0314 |                 0.0326 |      5.3999 |           3.2679 |    -2.1320 |
| shopping_pos | B04          |       163.4560 |       362.2590 |         4729 |            0.0000 |                 0.0174 |      0.0000 |           1.7491 |     1.7491 |
