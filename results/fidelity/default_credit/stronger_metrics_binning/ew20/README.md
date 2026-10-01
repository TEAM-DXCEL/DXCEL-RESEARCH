# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 5370 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 2685, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9856 0.9856 0.9856     1
                W2  fraud 0.9671 0.9670 0.9673    30
       W2-classbin  fraud 0.9630 0.9629 0.9631    30
W2-floor-real-real  fraud 0.9888 0.9837 0.9929    30
 W2-floor-real-syn  fraud 0.9661 0.9620 0.9709    30
                W2 normal 0.9849 0.9810 0.9886    30
       W2-classbin normal 0.9853 0.9818 0.9885    30
W2-floor-real-real normal 0.9879 0.9832 0.9909    30
 W2-floor-real-syn normal 0.9825 0.9771 0.9859    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0227 0.0173 0.0284
normal 0.0054 0.0007 0.0101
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
                W1    all LIMIT_BAL                      PAY_0    0.0343         0.0124    0.0219  0.0467        0.0000                 57
                W1    all LIMIT_BAL default payment next month    0.0112         0.0024    0.0088  0.0136        0.0000                103
                W1    all     PAY_0 default payment next month    0.0778         0.0812    0.0033  0.1590        0.0000                 70
                W2  fraud LIMIT_BAL                      PAY_0    0.0421         0.0176    0.0244  0.0597        0.0000                 70
       W2-classbin  fraud LIMIT_BAL                      PAY_0    0.0432         0.0180    0.0251  0.0612        0.0000                 80
W2-floor-real-real  fraud LIMIT_BAL                      PAY_0    0.0455         0.0475    0.0041  0.0931        0.0000                100
 W2-floor-real-syn  fraud LIMIT_BAL                      PAY_0    0.0455         0.0229    0.0227  0.0684        0.0000                 79
                W2 normal LIMIT_BAL                      PAY_0    0.0323         0.0143    0.0179  0.0466        0.0000                 84
       W2-classbin normal LIMIT_BAL                      PAY_0    0.0323         0.0143    0.0179  0.0466        0.0000                 87
W2-floor-real-real normal LIMIT_BAL                      PAY_0    0.0364         0.0355    0.0041  0.0719        0.0000                101
 W2-floor-real-syn normal LIMIT_BAL                      PAY_0    0.0364         0.0171    0.0193  0.0535        0.0000                 87
```

## Top-10 pair contributions (W1, W2)

```
analysis  group  column_a  column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W1    all BILL_AMT4 BILL_AMT5    0.5271         0.4875    0.0396  1.0146        0.0011                  1
      W2 normal BILL_AMT1     PAY_2    0.2258         0.1080    0.1178  0.3338        0.0010                  1
      W2  fraud BILL_AMT2 BILL_AMT4    0.5472         0.4769    0.0702  1.0241        0.0020                  1
      W1    all BILL_AMT5 BILL_AMT6    0.4975         0.4583    0.0392  0.9558        0.0010                  2
      W2  fraud BILL_AMT3 BILL_AMT4    0.5664         0.5006    0.0658  1.0671        0.0019                  2
      W2 normal BILL_AMT5 BILL_AMT6    0.4987         0.4617    0.0370  0.9604        0.0009                  2
      W2 normal BILL_AMT4 BILL_AMT5    0.5264         0.4929    0.0334  1.0193        0.0009                  3
      W2  fraud BILL_AMT1 BILL_AMT5    0.3966         0.3194    0.0772  0.7160        0.0015                  3
      W1    all BILL_AMT1     PAY_2    0.2135         0.0972    0.1163  0.3107        0.0010                  3
      W2  fraud BILL_AMT2 BILL_AMT3    0.5585         0.5096    0.0489  1.0680        0.0014                  4
      W1    all BILL_AMT4 BILL_AMT6    0.4499         0.4208    0.0291  0.8707        0.0007                  4
      W2 normal BILL_AMT1     PAY_0    0.1908         0.0888    0.1020  0.2796        0.0007                  4
      W2  fraud BILL_AMT3 BILL_AMT5    0.4924         0.4385    0.0539  0.9309        0.0014                  5
      W2 normal BILL_AMT4 BILL_AMT6    0.4462         0.4197    0.0265  0.8659        0.0006                  5
      W1    all BILL_AMT1     PAY_0    0.1671         0.0762    0.0909  0.2433        0.0006                  5
      W1    all BILL_AMT1     PAY_3    0.1834         0.1104    0.0730  0.2938        0.0006                  6
      W2 normal BILL_AMT1     PAY_3    0.1895         0.1224    0.0671  0.3118        0.0005                  6
      W2  fraud BILL_AMT4 BILL_AMT5    0.5430         0.4948    0.0482  1.0378        0.0014                  6
      W2 normal BILL_AMT2 BILL_AMT6    0.3416         0.3175    0.0244  0.6591        0.0004                  7
      W1    all BILL_AMT3 BILL_AMT4    0.5253         0.5053    0.0199  1.0306        0.0005                  7
      W2  fraud BILL_AMT5 BILL_AMT6    0.5188         0.4692    0.0496  0.9881        0.0014                  7
      W1    all BILL_AMT2 BILL_AMT6    0.3474         0.3185    0.0289  0.6659        0.0005                  8
      W2  fraud BILL_AMT2 BILL_AMT6    0.4076         0.3476    0.0600  0.7551        0.0012                  8
      W2 normal BILL_AMT2 BILL_AMT5    0.3655         0.3456    0.0201  0.7112        0.0004                  8
      W1    all BILL_AMT3 BILL_AMT5    0.4498         0.4288    0.0210  0.8786        0.0005                  9
      W2 normal BILL_AMT2     PAY_3    0.1619         0.1093    0.0526  0.2712        0.0004                  9
      W2  fraud BILL_AMT1 BILL_AMT4    0.4092         0.3536    0.0556  0.7628        0.0012                  9
      W2  fraud BILL_AMT3 BILL_AMT6    0.3879         0.3371    0.0508  0.7249        0.0010                 10
      W2 normal BILL_AMT3 BILL_AMT6    0.3536         0.3337    0.0201  0.6873        0.0004                 10
      W1    all BILL_AMT1 BILL_AMT5    0.3269         0.2982    0.0287  0.6251        0.0005                 10
```
