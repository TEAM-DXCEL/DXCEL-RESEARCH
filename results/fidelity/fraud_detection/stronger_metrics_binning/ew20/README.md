# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 6099 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 3049, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9353 0.9353 0.9353     1
           W1-noHC    all 0.9891 0.9891 0.9891     1
                W2  fraud 0.9173 0.9157 0.9186    30
           W2-noHC  fraud 0.9819 0.9797 0.9840    30
       W2-classbin  fraud 0.9140 0.9124 0.9153    30
W2-floor-real-real  fraud 0.9964 0.9947 0.9978    30
 W2-floor-real-syn  fraud 0.9335 0.9314 0.9365    30
                W2 normal 0.9686 0.9659 0.9715    30
           W2-noHC normal 0.9904 0.9853 0.9946    30
       W2-classbin normal 0.9683 0.9655 0.9713    30
W2-floor-real-real normal 0.9965 0.9949 0.9977    30
 W2-floor-real-syn normal 0.9761 0.9733 0.9791    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0629 0.0601 0.0654
normal 0.0204 0.0178 0.0232
```

## XGB-C2ST (auc_paper = mean of max(0.5, fold AUC))

```
Empty DataFrame
Columns: []
Index: []
```

## Focus pairs

```
          analysis  group column_a column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
                W1    all      amt category    0.0014         0.0010    0.0005  0.0024        0.0000                 64
                W1    all      amt is_fraud    0.0002         0.0068    0.0066  0.0070        0.0000                 49
                W1    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 62
           W1-noHC    all      amt category    0.0014         0.0010    0.0005  0.0024        0.0000                 29
           W1-noHC    all      amt is_fraud    0.0002         0.0068    0.0066  0.0070        0.0000                 20
           W1-noHC    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 28
                W2  fraud      amt category    0.0006         0.0107    0.0100  0.0113        0.0000                 85
           W2-noHC  fraud      amt category    0.0006         0.0107    0.0100  0.0113        0.0000                 33
       W2-classbin  fraud      amt category    0.5873         0.3122    0.2751  0.8995        0.0070                  2
W2-floor-real-real  fraud      amt category    0.0006         0.0007    0.0006  0.0013        0.0000                109
 W2-floor-real-syn  fraud      amt category    0.0006         0.0113    0.0107  0.0119        0.0000                 89
                W2 normal      amt category    0.0019         0.0014    0.0008  0.0033        0.0000                105
           W2-noHC normal      amt category    0.0019         0.0014    0.0008  0.0033        0.0000                 53
       W2-classbin normal      amt category    0.0019         0.0014    0.0008  0.0033        0.0000                105
W2-floor-real-real normal      amt category    0.0021         0.0019    0.0012  0.0040        0.0000                105
 W2-floor-real-syn normal      amt category    0.0021         0.0018    0.0014  0.0039        0.0000                105
```

## Top-10 pair contributions (W1, W2)

```
analysis  group          column_a column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W1    all              city      job    0.9342         0.7564    0.1777  1.6906        0.0126                  1
      W2 normal              city      job    0.9375         0.8589    0.0786  1.7964        0.0042                  1
      W2  fraud              city      job    0.9388         0.7804    0.1585  1.7192        0.0082                  1
      W2 normal             state      job    0.6265         0.5372    0.0893  1.1637        0.0031                  2
      W1    all             state      job    0.6159         0.4615    0.1544  1.0774        0.0070                  2
      W2  fraud transaction_month     city    0.5187         0.1785    0.3402  0.6972        0.0072                  2
      W1    all               age     city    0.5383         0.3943    0.1441  0.9326        0.0056                  3
      W2 normal               age     city    0.5498         0.4642    0.0857  1.0140        0.0026                  3
      W2  fraud               age     city    0.5919         0.3838    0.2081  0.9757        0.0061                  3
      W2  fraud             state      job    0.6301         0.4432    0.1868  1.0733        0.0060                  4
      W1    all             state     city    0.7052         0.6159    0.0893  1.3211        0.0049                  4
      W2 normal               age      job    0.4643         0.3697    0.0946  0.8340        0.0024                  4
      W2 normal             state     city    0.7107         0.6625    0.0482  1.3732        0.0020                  5
      W2  fraud transaction_month      job    0.4377         0.1157    0.3220  0.5534        0.0054                  5
      W1    all               age      job    0.4483         0.3050    0.1432  0.7533        0.0045                  5
      W1    all              long      job    0.4058         0.2996    0.1062  0.7053        0.0031                  6
      W2 normal              long      job    0.4156         0.3439    0.0717  0.7595        0.0016                  6
      W2  fraud               age      job    0.5117         0.2916    0.2200  0.8033        0.0053                  6
      W1    all               lat      job    0.3837         0.2790    0.1047  0.6627        0.0029                  7
      W2 normal               lat      job    0.3942         0.3191    0.0751  0.7133        0.0016                  7
      W2  fraud             state     city    0.7141         0.6021    0.1120  1.3162        0.0044                  7
      W2  fraud              long      job    0.4208         0.2624    0.1583  0.6832        0.0033                  8
      W2 normal               lat     city    0.4875         0.4383    0.0492  0.9258        0.0014                  8
      W1    all               lat     city    0.4823         0.4093    0.0731  0.8916        0.0027                  8
      W2  fraud               lat      job    0.3938         0.2387    0.1551  0.6325        0.0030                  9
      W2 normal              long     city    0.5082         0.4648    0.0434  0.9730        0.0013                  9
      W1    all              long     city    0.5034         0.4355    0.0680  0.9389        0.0027                  9
      W1    all        merch_long      job    0.3602         0.2707    0.0895  0.6309        0.0024                 10
      W2 normal        merch_long      job    0.3760         0.3162    0.0598  0.6922        0.0012                 10
      W2  fraud              long     city    0.5141         0.4119    0.1023  0.9260        0.0029                 10
```
