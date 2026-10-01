# Amount--Fraud Structure Fidelity

Real `LIMIT_BAL` quantiles define 5 fixed bins.  The exact edges are in `real_amount_bin_definitions.csv`; the same edges are applied to Synthetic. `UNDERFLOW` and `OVERFLOW` rows are retained if Synthetic falls outside the Real observed range.

## Conditional Amount distributions

- Normal: KS=0.0203, Wasserstein=5353.3306
- Fraud: KS=0.0951, Wasserstein=24631.5243

Fraud has substantially fewer observations, so bin-level Fraud differences should be interpreted together with the raw counts in `bin_counts_and_fraud_rates.csv`.

## Amount concentration

The largest Real-vs-Synthetic difference is `fraud` top 25%: 2.29% percentage points. Concentration is the share of that group's total Amount contributed by its highest-Amount transactions; ties are handled by taking `ceil(group rows × percentile)` rows.

## Joint distribution

| metric                             |    value | definition                                                      |
|:-----------------------------------|---------:|:----------------------------------------------------------------|
| Jensen-Shannon divergence (base 2) | 0.002084 | Squared Jensen-Shannon distance between P(Amount bin, is_fraud) |
| Jensen-Shannon distance (base 2)   | 0.045651 | sqrt(JSD); 0 indicates identical joint distributions            |
| Total variation distance           | 0.036173 | 0.5 × L1 distance between P(Amount bin, is_fraud)               |

`amount_bin_is_fraud_joint_distribution.csv` contains the cell-level probabilities used by these distances. A distance of zero would mean that both Amount-bin allocation and overall fraud prevalence match exactly.

---

# Z-conditional analysis (Z = `PAY_0`)

Bootstrap: 1000 replicates, percentile 95% CI, seed 42. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, PAY_0) — fraud group, sorted by KS complement

Subgroups need Real n ≥ 50 and Synthetic n ≥ 50 for `ok`. All subgroups are kept.
Normal group KS complement: min 0.4731, median 0.7241.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

|   PAY_0 |   real_n |   synthetic_n | sample_status       |   ks_complement | ks_complement_95ci   |   wasserstein_distance |      q50_gap |      q90_gap |
|--------:|---------:|--------------:|:--------------------|----------------:|:---------------------|-----------------------:|-------------:|-------------:|
|       7 |        7 |             5 | insufficient_sample |          0.4286 | [0.1393, 0.6857]     |             91142.8571 | -150000.0000 | -150000.0000 |
|       8 |        8 |            10 | insufficient_sample |          0.5000 | [0.1250, 0.7000]     |             50500.0000 |   75000.0000 |   90000.0000 |
|       6 |        6 |             7 | insufficient_sample |          0.6190 | [0.1429, 0.7619]     |             63080.1905 |   35000.0000 |  123000.0000 |
|       4 |       40 |            32 | insufficient_sample |          0.6500 | [0.4373, 0.8313]     |             47884.5312 |   45000.0000 |  121895.3000 |
|       5 |       10 |            13 | insufficient_sample |          0.6538 | [0.2769, 0.8000]     |             45769.2308 |   50000.0000 |  -23000.0000 |
|      -2 |      297 |           283 | ok                  |          0.7331 | [0.6498, 0.7943]     |             75994.1252 |  -70000.0000 |  -90000.0000 |
|       3 |      190 |           174 | ok                  |          0.7768 | [0.6724, 0.8351]     |             50529.5348 |   30000.0000 |  100000.0000 |
|       0 |     1522 |          1471 | ok                  |          0.8650 | [0.8264, 0.8904]     |             35677.4483 |   30000.0000 |   80000.0000 |
|       1 |     1035 |          1048 | ok                  |          0.8808 | [0.8319, 0.9098]     |             29493.6630 |   50000.0000 |   40000.0000 |
|      -1 |      759 |           772 | ok                  |          0.8842 | [0.8326, 0.9164]     |             34142.7013 |   30000.0000 |   80000.0000 |
|       2 |     1501 |          1555 | ok                  |          0.9004 | [0.8657, 0.9279]     |             22014.2594 |   10000.0000 |   60000.0000 |

## E (global bins): P(Fraud | Amount bin, PAY_0)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 21 of 77 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_global.csv`, `z_bin_class_shares_global.csv`.

### Distances of P(PAY_0, bin | class) and P(PAY_0 | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.221193 |   0.216419 |   0.226626 |
| synthetic_overall_fraud_rate | all     |         0.220988 |   0.216049 |   0.226175 |
| tvd_z_bin_share              | normal  |         0.047977 |   0.044138 |   0.060689 |
| jsd_z_bin_share              | normal  |         0.005608 |   0.005074 |   0.007702 |
| tvd_z_share                  | normal  |         0.006522 |   0.003808 |   0.017981 |
| tvd_z_bin_share              | fraud   |         0.123708 |   0.110818 |   0.145347 |
| jsd_z_bin_share              | fraud   |         0.018562 |   0.017678 |   0.026169 |
| tvd_z_share                  | fraud   |         0.016590 |   0.010775 |   0.039478 |

### Ten `ok` cells with the largest |lift gap|

|   PAY_0 | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|--------:|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
|      -1 | B04          |    360000.0000 |    430000.0000 |          196 |            0.0408 |                 0.2178 |      0.1845 |           0.9857 |     0.8011 |
|      -1 | B05          |    430000.0000 |   1000000.0000 |          319 |            0.0972 |                 0.1793 |      0.4393 |           0.8115 |     0.3722 |
|       1 | B02          |    140000.0000 |    240000.0000 |          757 |            0.2774 |                 0.3481 |      1.2542 |           1.5750 |     0.3209 |
|      -1 | B01          |     10000.0000 |    140000.0000 |         1520 |            0.2322 |                 0.1632 |      1.0499 |           0.7384 |    -0.3115 |
|      -2 | B05          |    430000.0000 |   1000000.0000 |          224 |            0.1429 |                 0.0840 |      0.6458 |           0.3800 |    -0.2659 |
|       0 | B05          |    430000.0000 |   1000000.0000 |          516 |            0.0543 |                 0.1091 |      0.2453 |           0.4935 |     0.2482 |
|       0 | B04          |    360000.0000 |    430000.0000 |          370 |            0.0622 |                 0.1097 |      0.2810 |           0.4962 |     0.2152 |
|       2 | B03          |    240000.0000 |    360000.0000 |          143 |            0.6294 |                 0.6723 |      2.8453 |           3.0424 |     0.1971 |
|       0 | B03          |    240000.0000 |    360000.0000 |         1512 |            0.0807 |                 0.1239 |      0.3648 |           0.5604 |     0.1957 |
|      -2 | B03          |    240000.0000 |    360000.0000 |          660 |            0.1439 |                 0.1038 |      0.6507 |           0.4695 |    -0.1812 |

## E (within_z bins): P(Fraud | Amount bin, PAY_0)

Cells need Real and Synthetic total rows ≥ 100 for `ok`; 24 of 77 bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_within_z.csv`, `z_bin_class_shares_within_z.csv`.

### Distances of P(PAY_0, bin | class) and P(PAY_0 | class)

| quantity                     | group   |   observed_value |   ci_lower |   ci_upper |
|:-----------------------------|:--------|-----------------:|-----------:|-----------:|
| real_overall_fraud_rate      | all     |         0.221193 |   0.215634 |   0.226214 |
| synthetic_overall_fraud_rate | all     |         0.220988 |   0.216172 |   0.226049 |
| tvd_z_bin_share              | normal  |         0.036080 |   0.031547 |   0.048448 |
| jsd_z_bin_share              | normal  |         0.002893 |   0.002778 |   0.004613 |
| tvd_z_share                  | normal  |         0.006522 |   0.003847 |   0.018500 |
| tvd_z_bin_share              | fraud   |         0.123167 |   0.110590 |   0.143387 |
| jsd_z_bin_share              | fraud   |         0.018509 |   0.017680 |   0.026619 |
| tvd_z_share                  | fraud   |         0.016590 |   0.010640 |   0.040220 |

### Ten `ok` cells with the largest |lift gap|

|   PAY_0 | amount_bin   |   amount_lower |   amount_upper |   real_total |   real_fraud_rate |   synthetic_fraud_rate |   real_lift |   synthetic_lift |   lift_gap |
|--------:|:-------------|---------------:|---------------:|-------------:|------------------:|-----------------------:|------------:|-----------------:|-----------:|
|       1 | B05          |    380000.0000 |    750000.0000 |          150 |            0.1933 |                 0.3256 |      0.8740 |           1.4733 |     0.5993 |
|      -1 | B04          |    390000.0000 |    480000.0000 |          231 |            0.0693 |                 0.1688 |      0.3131 |           0.7640 |     0.4508 |
|      -1 | B05          |    480000.0000 |    750000.0000 |          214 |            0.0935 |                 0.1896 |      0.4225 |           0.8578 |     0.4353 |
|       1 | B04          |    340000.0000 |    380000.0000 |          152 |            0.3224 |                 0.2556 |      1.4574 |           1.1568 |    -0.3006 |
|       1 | B02          |    120000.0000 |    210000.0000 |          724 |            0.2818 |                 0.3463 |      1.2739 |           1.5669 |     0.2930 |
|      -2 | B04          |    430000.0000 |    500000.0000 |          195 |            0.1538 |                 0.0893 |      0.6955 |           0.4040 |    -0.2915 |
|       0 | B05          |    420000.0000 |   1000000.0000 |          544 |            0.0551 |                 0.1127 |      0.2493 |           0.5099 |     0.2606 |
|       2 | B05          |    310000.0000 |    740000.0000 |          108 |            0.6296 |                 0.6847 |      2.8465 |           3.0985 |     0.2520 |
|       1 | B03          |    210000.0000 |    340000.0000 |          429 |            0.2797 |                 0.3327 |      1.2646 |           1.5057 |     0.2411 |
|      -1 | B03          |    285000.0000 |    390000.0000 |          702 |            0.1026 |                 0.1527 |      0.4637 |           0.6908 |     0.2271 |
