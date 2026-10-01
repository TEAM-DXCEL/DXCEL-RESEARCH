# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 5370 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 2685, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9840 0.9840 0.9840     1
                W2  fraud 0.9640 0.9639 0.9641    30
       W2-classbin  fraud 0.9624 0.9623 0.9625    30
W2-floor-real-real  fraud 0.9910 0.9882 0.9927    30
 W2-floor-real-syn  fraud 0.9636 0.9599 0.9664    30
                W2 normal 0.9831 0.9809 0.9846    30
       W2-classbin normal 0.9831 0.9809 0.9847    30
W2-floor-real-real normal 0.9906 0.9874 0.9931    30
 W2-floor-real-syn normal 0.9816 0.9777 0.9850    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0273 0.0242 0.0303
normal 0.0090 0.0049 0.0135
```

## XGB-C2ST (auc_paper = mean of max(0.5, fold AUC))

```
Empty DataFrame
Columns: []
Index: []
```

## Focus pairs

```
          analysis  group  column_a                   column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
                W1    all LIMIT_BAL                      PAY_0    0.0350         0.0121    0.0229  0.0471        0.0000                115
                W1    all LIMIT_BAL default payment next month    0.0116         0.0020    0.0096  0.0135        0.0000                180
                W1    all     PAY_0 default payment next month    0.0778         0.0812    0.0033  0.1590        0.0000                143
                W2  fraud LIMIT_BAL                      PAY_0    0.0400         0.0165    0.0236  0.0565        0.0000                130
       W2-classbin  fraud LIMIT_BAL                      PAY_0    0.0386         0.0151    0.0235  0.0537        0.0000                136
W2-floor-real-real  fraud LIMIT_BAL                      PAY_0    0.0427         0.0446    0.0034  0.0873        0.0000                168
 W2-floor-real-syn  fraud LIMIT_BAL                      PAY_0    0.0427         0.0209    0.0218  0.0637        0.0000                143
                W2 normal LIMIT_BAL                      PAY_0    0.0325         0.0134    0.0191  0.0459        0.0000                140
       W2-classbin normal LIMIT_BAL                      PAY_0    0.0306         0.0127    0.0178  0.0433        0.0000                148
W2-floor-real-real normal LIMIT_BAL                      PAY_0    0.0364         0.0356    0.0042  0.0720        0.0000                165
 W2-floor-real-syn normal LIMIT_BAL                      PAY_0    0.0364         0.0160    0.0203  0.0524        0.0000                145
```

## Top-10 pair contributions (W1, W2)

```
analysis  group  column_a  column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W1    all BILL_AMT2     PAY_3    0.2263         0.1150    0.1113  0.3413        0.0007                  1
      W2  fraud BILL_AMT1 BILL_AMT2    0.6320         0.5381    0.0939  1.1701        0.0019                  1
      W2 normal BILL_AMT1     PAY_0    0.2134         0.0820    0.1314  0.2955        0.0007                  1
      W2  fraud BILL_AMT2 BILL_AMT3    0.5989         0.5104    0.0885  1.1093        0.0017                  2
      W2 normal BILL_AMT2     PAY_3    0.2329         0.1253    0.1076  0.3582        0.0007                  2
      W1    all BILL_AMT1     PAY_2    0.2066         0.0888    0.1178  0.2954        0.0006                  2
      W1    all BILL_AMT1     PAY_0    0.1931         0.0715    0.1216  0.2647        0.0006                  3
      W2 normal BILL_AMT1     PAY_2    0.2167         0.0981    0.1186  0.3148        0.0007                  3
      W2  fraud BILL_AMT1 BILL_AMT3    0.5067         0.4166    0.0901  0.9233        0.0014                  3
      W1    all BILL_AMT3     PAY_4    0.2321         0.1550    0.0771  0.3871        0.0005                  4
      W2  fraud BILL_AMT5 BILL_AMT6    0.5904         0.5236    0.0668  1.1140        0.0013                  4
      W2 normal BILL_AMT3     PAY_4    0.2388         0.1650    0.0739  0.4038        0.0005                  4
      W1    all BILL_AMT5 BILL_AMT6    0.5059         0.4776    0.0284  0.9835        0.0005                  5
      W2  fraud BILL_AMT3 BILL_AMT4    0.5546         0.4870    0.0676  1.0415        0.0012                  5
      W2 normal BILL_AMT2     PAY_2    0.2004         0.1099    0.0905  0.3103        0.0005                  5
      W1    all BILL_AMT4 BILL_AMT5    0.4756         0.4458    0.0298  0.9214        0.0005                  6
      W2 normal BILL_AMT3     PAY_3    0.2105         0.1385    0.0719  0.3490        0.0004                  6
      W2  fraud BILL_AMT4 BILL_AMT5    0.5508         0.4938    0.0570  1.0446        0.0010                  6
      W2  fraud BILL_AMT1 BILL_AMT4    0.4144         0.3353    0.0791  0.7498        0.0010                  7
      W2 normal BILL_AMT4 BILL_AMT5    0.4593         0.4366    0.0227  0.8960        0.0004                  7
      W1    all BILL_AMT2     PAY_2    0.1929         0.1002    0.0927  0.2931        0.0005                  7
      W2  fraud BILL_AMT2 BILL_AMT4    0.4631         0.3944    0.0687  0.8575        0.0010                  8
      W2 normal BILL_AMT1     PAY_3    0.1773         0.1106    0.0666  0.2879        0.0003                  8
      W1    all BILL_AMT3     PAY_3    0.2039         0.1285    0.0753  0.3324        0.0004                  8
      W2  fraud BILL_AMT1 BILL_AMT5    0.3789         0.2919    0.0870  0.6709        0.0010                  9
      W1    all BILL_AMT2 BILL_AMT3    0.4990         0.4780    0.0211  0.9770        0.0004                  9
      W2 normal BILL_AMT5 BILL_AMT6    0.4877         0.4679    0.0198  0.9556        0.0003                  9
      W2  fraud BILL_AMT1 BILL_AMT6    0.3498         0.2667    0.0831  0.6165        0.0009                 10
      W1    all BILL_AMT1     PAY_3    0.1714         0.1006    0.0709  0.2720        0.0003                 10
      W2 normal  PAY_AMT2     PAY_3    0.1429         0.0528    0.0901  0.1957        0.0003                 10
```
