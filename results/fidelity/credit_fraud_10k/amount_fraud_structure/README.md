# Amount--Fraud Structure Fidelity

Real `amount` quantiles define 10 fixed bins.  The exact edges are in `real_amount_bin_definitions.csv`; the same edges are applied to Synthetic. `UNDERFLOW` and `OVERFLOW` rows are retained if Synthetic falls outside the Real observed range.

## Conditional Amount distributions

- Normal: KS=0.0076, Wasserstein=2.4016
- Fraud: KS=0.1475, Wasserstein=40.6219

Fraud has substantially fewer observations, so bin-level Fraud differences should be interpreted together with the raw counts in `bin_counts_and_fraud_rates.csv`.

## Amount concentration

The largest Real-vs-Synthetic difference is `fraud` top 25%: 8.53% percentage points. Concentration is the share of that group's total Amount contributed by its highest-Amount transactions; ties are handled by taking `ceil(group rows × percentile)` rows.

## Joint distribution

| metric                             |    value | definition                                                      |
|:-----------------------------------|---------:|:----------------------------------------------------------------|
| Jensen-Shannon divergence (base 2) | 0.000733 | Squared Jensen-Shannon distance between P(Amount bin, is_fraud) |
| Jensen-Shannon distance (base 2)   | 0.027070 | sqrt(JSD); 0 indicates identical joint distributions            |
| Total variation distance           | 0.013806 | 0.5 × L1 distance between P(Amount bin, is_fraud)               |

`amount_bin_is_fraud_joint_distribution.csv` contains the cell-level probabilities used by these distances. A distance of zero would mean that both Amount-bin allocation and overall fraud prevalence match exactly.
