# Amount--Fraud Structure Fidelity

Real `amt` quantiles define 5 fixed bins.  The exact edges are in `real_amount_bin_definitions.csv`; the same edges are applied to Synthetic. `UNDERFLOW` and `OVERFLOW` rows are retained if Synthetic falls outside the Real observed range.

## Conditional Amount distributions

- Normal: KS=0.0020, Wasserstein=0.4164
- Fraud: KS=0.0486, Wasserstein=11.7016

Fraud has substantially fewer observations, so bin-level Fraud differences should be interpreted together with the raw counts in `bin_counts_and_fraud_rates.csv`.

## Amount concentration

The largest Real-vs-Synthetic difference is `fraud` top 1%: 0.40% percentage points. Concentration is the share of that group's total Amount contributed by its highest-Amount transactions; ties are handled by taking `ceil(group rows × percentile)` rows.

## Joint distribution

| metric                             |    value | definition                                                      |
|:-----------------------------------|---------:|:----------------------------------------------------------------|
| Jensen-Shannon divergence (base 2) | 0.000011 | Squared Jensen-Shannon distance between P(Amount bin, is_fraud) |
| Jensen-Shannon distance (base 2)   | 0.003286 | sqrt(JSD); 0 indicates identical joint distributions            |
| Total variation distance           | 0.000759 | 0.5 × L1 distance between P(Amount bin, is_fraud)               |

`amount_bin_is_fraud_joint_distribution.csv` contains the cell-level probabilities used by these distances. A distance of zero would mean that both Amount-bin allocation and overall fraud prevalence match exactly.

---

# Z-conditional analysis (Z = `category`)

Bootstrap: 1000 replicates, percentile 95% CI, seed 42. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, category) — fraud group, sorted by KS complement

Subgroups need Real n ≥ 50 and Synthetic n ≥ 50 for `ok`. All subgroups are kept.
Normal group KS complement: min 0.9535, median 0.9955.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

| category       |   real_n |   synthetic_n | sample_status   |   ks_complement | ks_complement_95ci   |   wasserstein_distance |   q50_gap |   q90_gap |
|:---------------|---------:|--------------:|:----------------|----------------:|:---------------------|-----------------------:|----------:|----------:|
| personal_care  |      185 |           195 | ok              |          0.3879 | [0.3102, 0.4592]     |                 6.9286 |   -4.7900 |   -6.0240 |
| kids_pets      |      190 |           211 | ok              |          0.4133 | [0.3322, 0.4765]     |                 4.4925 |   -5.6550 |   -1.7870 |
| health_fitness |      113 |           147 | ok              |          0.4497 | [0.3557, 0.5253]     |                 7.6753 |   -3.8300 |   24.4940 |
| misc_net       |      738 |           812 | ok              |          0.5269 | [0.4827, 0.5659]     |               119.1042 |  118.1700 |  169.2350 |
| home           |      156 |           174 | ok              |          0.6006 | [0.5113, 0.6735]     |                30.6698 |  -30.7000 |   31.8220 |
| travel         |       98 |           115 | ok              |          0.6435 | [0.5478, 0.7217]     |                 2.7786 |   -0.1250 |    7.9980 |
| shopping_net   |     1398 |          1541 | ok              |          0.7258 | [0.6891, 0.7485]     |                85.7206 |  -71.0600 |  -51.1720 |
| entertainment  |      177 |           176 | ok              |          0.7742 | [0.6841, 0.8310]     |                23.8211 |    9.8500 |  -19.7010 |
| grocery_net    |      110 |           133 | ok              |          0.8005 | [0.6777, 0.8574]     |                 1.6288 |    1.3900 |    3.6110 |
| food_dining    |      125 |           132 | ok              |          0.8044 | [0.6819, 0.8778]     |                 3.7255 |   -4.6900 |    1.7440 |
| shopping_pos   |      691 |           798 | ok              |          0.8217 | [0.7636, 0.8566]     |                46.0489 |   51.6600 |   51.7110 |
| gas_transport  |      517 |           571 | ok              |          0.8356 | [0.7753, 0.8887]     |                 0.8830 |    1.5900 |   -0.9220 |
| misc_pos       |      206 |           226 | ok              |          0.8667 | [0.7802, 0.8912]     |                36.3383 |    0.4400 |  108.2050 |
| grocery_pos    |     1395 |          1521 | ok              |          0.9556 | [0.9227, 0.9692]     |                 2.0681 |   -0.4600 |   -2.4060 |

## E (global bins): P(Fraud | Amount bin, category)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 65 of 98 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_global.csv`, `z_bin_class_shares_global.csv`.

### Distances of P(category, bin | class) and P(category | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.005807 |   0.005674 |   0.005950 |
| synthetic_overall_fraud_rate | all     |         0.005786 |   0.005654 |   0.005924 |
| tvd_z_bin_share              | normal  |         0.008728 |   0.009156 |   0.011271 |
| jsd_z_bin_share              | normal  |         0.000219 |   0.000210 |   0.000277 |
| tvd_z_share                  | normal  |         0.001964 |   0.001771 |   0.003770 |
| tvd_z_bin_share              | fraud   |         0.021609 |   0.024460 |   0.046076 |
| jsd_z_bin_share              | fraud   |         0.004531 |   0.003831 |   0.007493 |
| tvd_z_share                  | fraud   |         0.011049 |   0.015155 |   0.036407 |

### Ten `ok` cells with the largest |lift gap|

| category      | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|:--------------|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
| home          | B05          |       196.0600 |     27390.1200 |         2028 |            0.0750 |                 0.0588 |     12.9072 |          10.1578 |    -2.7494 |
| home          | B04          |       136.5800 |       196.0600 |         4504 |            0.0009 |                 0.0087 |      0.1529 |           1.4953 |     1.3423 |
| entertainment | B05          |       196.0600 |     27390.1200 |         3165 |            0.0559 |                 0.0504 |      9.6307 |           8.7062 |    -0.9244 |
| misc_pos      | B02          |        47.4900 |        83.0600 |         4462 |            0.0074 |                 0.0034 |      1.2736 |           0.5952 |    -0.6785 |
| misc_net      | B05          |       196.0600 |     27390.1200 |         5438 |            0.1357 |                 0.1315 |     23.3708 |          22.7353 |    -0.6355 |
| shopping_pos  | B05          |       196.0600 |     27390.1200 |         7820 |            0.0884 |                 0.0909 |     15.2170 |          15.7037 |     0.4867 |
| grocery_pos   | B05          |       196.0600 |     27390.1200 |        10660 |            0.1309 |                 0.1280 |     22.5359 |          22.1211 |    -0.4147 |
| personal_care | B02          |        47.4900 |        83.0600 |        15983 |            0.0021 |                 0.0007 |      0.3556 |           0.1260 |    -0.2296 |
| shopping_net  | B05          |       196.0600 |     27390.1200 |         7785 |            0.1796 |                 0.1776 |     30.9247 |          30.6955 |    -0.2293 |
| food_dining   | B04          |       136.5800 |       196.0600 |         3073 |            0.0036 |                 0.0047 |      0.6164 |           0.8070 |     0.1905 |

## E (within_z bins): P(Fraud | Amount bin, category)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 70 of 98 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_within_z.csv`, `z_bin_class_shares_within_z.csv`.

### Distances of P(category, bin | class) and P(category | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.005807 |   0.005660 |   0.005949 |
| synthetic_overall_fraud_rate | all     |         0.005786 |   0.005662 |   0.005913 |
| tvd_z_bin_share              | normal  |         0.010301 |   0.010710 |   0.012865 |
| jsd_z_bin_share              | normal  |         0.000292 |   0.000274 |   0.000352 |
| tvd_z_share                  | normal  |         0.001964 |   0.001779 |   0.003725 |
| tvd_z_bin_share              | fraud   |         0.019870 |   0.023910 |   0.046304 |
| jsd_z_bin_share              | fraud   |         0.004016 |   0.003774 |   0.006951 |
| tvd_z_share                  | fraud   |         0.011049 |   0.015126 |   0.036989 |

### Ten `ok` cells with the largest |lift gap|

| category       | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|:---------------|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
| grocery_pos    | B05          |       215.5500 |       397.9700 |         5000 |            0.2790 |                 0.3023 |     48.0465 |          52.2431 |     4.1966 |
| food_dining    | B04          |       111.7100 |       143.4300 |         3713 |            0.0242 |                 0.0177 |      4.1742 |           3.0656 |    -1.1086 |
| entertainment  | B05          |       182.4700 |       895.0600 |         3818 |            0.0464 |                 0.0419 |      7.9835 |           7.2376 |    -0.7459 |
| shopping_pos   | B05          |       362.2590 |      9754.7200 |         4730 |            0.1461 |                 0.1493 |     25.1579 |          25.7997 |     0.6418 |
| misc_net       | B05          |       379.5380 |      4084.3400 |         2558 |            0.2885 |                 0.2907 |     49.6836 |          50.2409 |     0.5573 |
| food_dining    | B03          |        68.6400 |       111.7100 |        11138 |            0.0027 |                 0.0043 |      0.4638 |           0.7443 |     0.2805 |
| misc_pos       | B05          |       286.4800 |      2703.6200 |         3233 |            0.0167 |                 0.0179 |      2.8764 |           3.0987 |     0.2223 |
| travel         | B02          |         6.2700 |         8.9900 |         8199 |            0.0020 |                 0.0031 |      0.3361 |           0.5330 |     0.1969 |
| health_fitness | B02          |        42.8700 |        75.4700 |        17350 |            0.0000 |                 0.0010 |      0.0000 |           0.1795 |     0.1795 |
| personal_care  | B02          |        32.4600 |        70.8900 |        18381 |            0.0020 |                 0.0011 |      0.3466 |           0.1977 |    -0.1489 |
