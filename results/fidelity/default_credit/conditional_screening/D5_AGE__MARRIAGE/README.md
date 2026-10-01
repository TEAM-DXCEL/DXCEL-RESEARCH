# Conditional distribution fidelity of `AGE`

---

# Z-conditional analysis (Z = `MARRIAGE`)

Bootstrap: 1000 replicates, percentile 95% CI, seed 42. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, MARRIAGE) — fraud group, sorted by KS complement

Subgroups need Real n ≥ 50 and Synthetic n ≥ 50 for `ok`. All subgroups are kept.
Normal group KS complement: min 0.8460, median 0.9424.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

|   MARRIAGE |   real_n |   synthetic_n | sample_status       |   ks_complement | ks_complement_95ci   |   excess_d |   p_perm |   p_perm_bh_within_group |   wasserstein_distance |   q50_gap |   q90_gap |
|-----------:|---------:|--------------:|:--------------------|----------------:|:---------------------|-----------:|---------:|-------------------------:|-----------------------:|----------:|----------:|
|          0 |        5 |            12 | insufficient_sample |          0.7500 | [0.2825, 0.7667]     |    -0.1414 |   0.9283 |                   0.9283 |                 3.2500 |   -1.5000 |    8.3000 |
|          3 |       66 |            52 | ok                  |          0.8572 | [0.6724, 0.8934]     |     0.0014 |   0.4234 |                   0.5645 |                 2.2179 |    2.5000 |    2.0000 |
|          2 |     2727 |          2933 | ok                  |          0.9632 | [0.9409, 0.9801]     |     0.0171 |   0.0207 |                   0.0828 |                 0.3064 |    0.0000 |    0.0000 |
|          1 |     2577 |          2373 | ok                  |          0.9692 | [0.9384, 0.9807]     |     0.0093 |   0.1139 |                   0.2278 |                 0.5316 |    0.0000 |   -0.4000 |
