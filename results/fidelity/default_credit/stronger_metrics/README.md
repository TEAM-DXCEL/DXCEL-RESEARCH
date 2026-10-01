# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 5370 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 2685, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9878 0.9878 0.9878     1
                W2  fraud 0.9696 0.9695 0.9698    30
       W2-classbin  fraud 0.9647 0.9645 0.9648    30
W2-floor-real-real  fraud 0.9875 0.9811 0.9924    30
 W2-floor-real-syn  fraud 0.9684 0.9619 0.9733    30
                W2 normal 0.9862 0.9811 0.9903    30
       W2-classbin normal 0.9865 0.9814 0.9903    30
W2-floor-real-real normal 0.9865 0.9807 0.9899    30
 W2-floor-real-syn normal 0.9832 0.9776 0.9874    30
```

### Floor gap

```
 group   mean    p2_5  p97_5
 fraud 0.0191  0.0120 0.0249
normal 0.0033 -0.0001 0.0079
```

## XGB-C2ST (auc_paper = mean of max(0.5, fold AUC))

```
analysis  group   mean   p2_5  p97_5  runs  raw_auc_mean
      C1    all 0.8666 0.8666 0.8666     1        0.8666
      C2  fraud 0.8513 0.8453 0.8571    30        0.8513
      C2 normal 0.7718 0.7590 0.7836    30        0.7718
```

## Focus pairs

```
          analysis  group  column_a                   column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
                W1    all LIMIT_BAL                      PAY_0    0.0369         0.0130    0.0239  0.0500        0.0000                 51
                W1    all LIMIT_BAL default payment next month    0.0137         0.0025    0.0112  0.0162        0.0000                 89
                W1    all     PAY_0 default payment next month    0.0778         0.0812    0.0033  0.1590        0.0000                 69
                W2  fraud LIMIT_BAL                      PAY_0    0.0439         0.0166    0.0273  0.0605        0.0000                 64
       W2-classbin  fraud LIMIT_BAL                      PAY_0    0.0435         0.0176    0.0259  0.0611        0.0000                 69
W2-floor-real-real  fraud LIMIT_BAL                      PAY_0    0.0460         0.0480    0.0048  0.0940        0.0000                 87
 W2-floor-real-syn  fraud LIMIT_BAL                      PAY_0    0.0460         0.0206    0.0255  0.0666        0.0000                 73
                W2 normal LIMIT_BAL                      PAY_0    0.0326         0.0137    0.0188  0.0463        0.0000                 77
       W2-classbin normal LIMIT_BAL                      PAY_0    0.0326         0.0137    0.0188  0.0463        0.0000                 77
W2-floor-real-real normal LIMIT_BAL                      PAY_0    0.0359         0.0352    0.0054  0.0711        0.0000                 93
 W2-floor-real-syn normal LIMIT_BAL                      PAY_0    0.0359         0.0154    0.0205  0.0513        0.0000                 83
```

## Top-10 pair contributions (W1, W2)

```
analysis  group  column_a  column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W2 normal BILL_AMT4 BILL_AMT5    0.5253         0.4938    0.0316  1.0191        0.0009                  1
      W2  fraud BILL_AMT2 BILL_AMT4    0.5650         0.4856    0.0794  1.0506        0.0025                  1
      W1    all BILL_AMT4 BILL_AMT5    0.5269         0.4870    0.0399  1.0139        0.0011                  1
      W2 normal BILL_AMT1 BILL_AMT6    0.3761         0.3457    0.0304  0.7218        0.0006                  2
      W1    all BILL_AMT1 BILL_AMT6    0.3902         0.3518    0.0383  0.7420        0.0008                  2
      W2  fraud BILL_AMT3 BILL_AMT4    0.5455         0.4778    0.0676  1.0233        0.0021                  2
      W2  fraud BILL_AMT1 BILL_AMT6    0.4640         0.3888    0.0753  0.8528        0.0019                  3
      W1    all BILL_AMT2 BILL_AMT6    0.3418         0.3142    0.0275  0.6560        0.0005                  3
      W2 normal BILL_AMT2     PAY_3    0.1783         0.1194    0.0589  0.2977        0.0005                  3
      W1    all BILL_AMT2 BILL_AMT5    0.3672         0.3427    0.0245  0.7098        0.0005                  4
      W2  fraud BILL_AMT4 BILL_AMT5    0.5363         0.4767    0.0596  1.0130        0.0018                  4
      W2 normal BILL_AMT5 BILL_AMT6    0.3926         0.3714    0.0212  0.7640        0.0004                  4
      W2 normal BILL_AMT3     PAY_4    0.2183         0.1786    0.0398  0.3969        0.0004                  5
      W1    all BILL_AMT3 BILL_AMT4    0.5017         0.4840    0.0176  0.9857        0.0005                  5
      W2  fraud BILL_AMT2 BILL_AMT3    0.5238         0.4689    0.0549  0.9926        0.0016                  5
      W2  fraud BILL_AMT2 BILL_AMT6    0.4023         0.3301    0.0722  0.7324        0.0016                  6
      W2 normal BILL_AMT2 BILL_AMT5    0.3677         0.3465    0.0213  0.7142        0.0004                  6
      W1    all BILL_AMT5 BILL_AMT6    0.3890         0.3673    0.0217  0.7564        0.0005                  6
      W1    all BILL_AMT3 BILL_AMT5    0.4318         0.4137    0.0181  0.8455        0.0004                  7
      W2 normal BILL_AMT3     PAY_3    0.1990         0.1569    0.0421  0.3560        0.0004                  7
      W2  fraud BILL_AMT1 BILL_AMT4    0.4209         0.3667    0.0542  0.7875        0.0013                  7
      W2 normal BILL_AMT2     PAY_2    0.1608         0.1057    0.0551  0.2666        0.0004                  8
      W2  fraud BILL_AMT3 BILL_AMT5    0.4660         0.4236    0.0424  0.8896        0.0011                  8
      W1    all BILL_AMT4 BILL_AMT6    0.4142         0.3954    0.0188  0.8096        0.0004                  8
      W1    all BILL_AMT2     PAY_3    0.1568         0.1028    0.0541  0.2596        0.0004                  9
      W2  fraud BILL_AMT1 BILL_AMT2    0.5229         0.4894    0.0335  1.0123        0.0010                  9
      W2 normal BILL_AMT4 BILL_AMT6    0.4102         0.3934    0.0173  0.8035        0.0004                  9
      W1    all BILL_AMT1 BILL_AMT5    0.3003         0.2764    0.0239  0.5768        0.0004                 10
      W2 normal BILL_AMT2 BILL_AMT4    0.4882         0.4918    0.0141  0.9800        0.0004                 10
      W2  fraud BILL_AMT1 BILL_AMT5    0.3240         0.2749    0.0490  0.5989        0.0009                 10
```
