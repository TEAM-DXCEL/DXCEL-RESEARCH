# Conditional distribution fidelity of `LIMIT_BAL`

---

# Z-conditional analysis (Z = `EDUCATION`)

Bootstrap: 1000 replicates, percentile 95% CI, seed 42. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, EDUCATION) — fraud group, sorted by KS complement

Subgroups need Real n ≥ 50 and Synthetic n ≥ 50 for `ok`. All subgroups are kept.
Normal group KS complement: min 0.7611, median 0.9537.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

|   EDUCATION |   real_n |   synthetic_n | sample_status       |   ks_complement | ks_complement_95ci   |   excess_d |   p_perm |   p_perm_bh_within_group |   wasserstein_distance |     q50_gap |     q90_gap |
|------------:|---------:|--------------:|:--------------------|----------------:|:---------------------|-----------:|---------:|-------------------------:|-----------------------:|------------:|------------:|
|           4 |        4 |            20 | insufficient_sample |          0.2500 | [0.0500, 0.4000]     |     0.3464 |   0.0171 |                   0.0256 |            135865.6000 | 135000.0000 | 203000.0000 |
|           6 |        6 |             6 | insufficient_sample |          0.5000 | [0.0000, 0.6667]     |     0.0711 |   0.4708 |                   0.4708 |            124487.3333 |  85000.0000 | 208462.0000 |
|           5 |       15 |            67 | insufficient_sample |          0.7721 | [0.4905, 0.8338]     |     0.0119 |   0.3514 |                   0.4216 |             43137.8458 |  20000.0000 | -20000.0000 |
|           3 |      987 |           893 | ok                  |          0.8923 | [0.8436, 0.9225]     |     0.0737 |   0.0001 |                   0.0002 |             17482.7738 |  30000.0000 |  20000.0000 |
|           1 |     1672 |          1771 | ok                  |          0.9014 | [0.8667, 0.9288]     |     0.0718 |   0.0001 |                   0.0002 |             26811.9684 |  40000.0000 |  40000.0000 |
|           2 |     2691 |          2609 | ok                  |          0.9160 | [0.8856, 0.9386]     |     0.0631 |   0.0001 |                   0.0002 |             21299.8979 |  10000.0000 |  50000.0000 |
|           0 |        0 |             4 | empty               |        nan      |                      |   nan      | nan      |                 nan      |               nan      |    nan      |    nan      |
