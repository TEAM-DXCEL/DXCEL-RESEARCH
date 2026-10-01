# Conditional distribution fidelity of `amt`

---

# Z-conditional analysis (Z = `gender`)

Bootstrap: 1000 replicates, percentile 95% CI, seed 42. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, gender) — fraud group, sorted by KS complement

Subgroups need Real n ≥ 50 and Synthetic n ≥ 50 for `ok`. All subgroups are kept.
Normal group KS complement: min 0.9874, median 0.9898.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

| gender   |   real_n |   synthetic_n | sample_status   |   ks_complement | ks_complement_95ci   |   excess_d |   p_perm |   p_perm_bh_within_group |   wasserstein_distance |   q50_gap |   q90_gap |
|:---------|---------:|--------------:|:----------------|----------------:|:---------------------|-----------:|---------:|-------------------------:|-----------------------:|----------:|----------:|
| M        |     3062 |          5635 | ok              |          0.8115 | [0.7902, 0.8293]     |     0.1692 |   0.0001 |                   0.0001 |               148.3289 | -346.0415 |  -40.6620 |
| F        |     3037 |          5998 | ok              |          0.9141 | [0.8931, 0.9231]     |     0.0667 |   0.0001 |                   0.0001 |                90.2417 |   -0.7553 |    2.1654 |
