# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 6099 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 3049, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9052 0.9052 0.9052     1
           W1-noHC    all 0.8940 0.8940 0.8940     1
                W2  fraud 0.9188 0.9182 0.9192    30
           W2-noHC  fraud 0.9013 0.8996 0.9027    30
       W2-classbin  fraud 0.9199 0.9194 0.9206    30
W2-floor-real-real  fraud 0.9964 0.9948 0.9976    30
 W2-floor-real-syn  fraud 0.9331 0.9304 0.9352    30
                W2 normal 0.9417 0.9394 0.9443    30
           W2-noHC normal 0.9027 0.8972 0.9136    30
       W2-classbin normal 0.9419 0.9399 0.9443    30
W2-floor-real-real normal 0.9965 0.9947 0.9976    30
 W2-floor-real-syn normal 0.9530 0.9501 0.9548    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0633 0.0604 0.0654
normal 0.0435 0.0404 0.0464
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
                W1    all      amt category    0.0005         0.0005    0.0001  0.0010        0.0000                 80
                W1    all      amt is_fraud    0.0001         0.0000    0.0001  0.0001        0.0000                 86
                W1    all category is_fraud    0.0016         0.0016    0.0000  0.0032        0.0000                 78
           W1-noHC    all      amt category    0.0005         0.0005    0.0001  0.0010        0.0000                 32
           W1-noHC    all      amt is_fraud    0.0001         0.0000    0.0001  0.0001        0.0000                 35
           W1-noHC    all category is_fraud    0.0016         0.0016    0.0000  0.0032        0.0000                 30
                W2  fraud      amt category    0.0000         0.0006    0.0006  0.0006        0.0000                116
           W2-noHC  fraud      amt category    0.0000         0.0006    0.0006  0.0006        0.0000                 62
       W2-classbin  fraud      amt category    0.6111         0.5385    0.0726  1.1496        0.0026                  8
W2-floor-real-real  fraud      amt category    0.0000         0.0000    0.0000  0.0000        0.0000                106
 W2-floor-real-syn  fraud      amt category    0.0000         0.0007    0.0007  0.0007        0.0000                118
                W2 normal      amt category    0.0008         0.0007    0.0005  0.0015        0.0000                105
           W2-noHC normal      amt category    0.0008         0.0007    0.0005  0.0015        0.0000                 55
       W2-classbin normal      amt category    0.0008         0.0007    0.0005  0.0015        0.0000                105
W2-floor-real-real normal      amt category    0.0005         0.0007    0.0009  0.0012        0.0000                110
 W2-floor-real-syn normal      amt category    0.0005         0.0006    0.0006  0.0011        0.0000                107
```

## Top-10 pair contributions (W1, W2)

```
analysis  group            column_a   column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W2 normal                city        job    0.9375         0.6889    0.2487  1.6264        0.0144                  1
      W1    all                city        job    0.9342         0.5567    0.3774  1.4909        0.0282                  1
      W2  fraud                city        job    0.9388         0.7003    0.2385  1.6391        0.0134                  1
      W2  fraud   transaction_month       city    0.5187         0.1686    0.3501  0.6873        0.0082                  2
      W2 normal                long merch_long    0.8467         0.6966    0.1501  1.5433        0.0082                  2
      W1    all                long merch_long    0.8475         0.6920    0.1555  1.5395        0.0120                  2
      W2  fraud                long merch_long    0.8498         0.6978    0.1519  1.5476        0.0081                  3
      W2 normal                 lat  merch_lat    0.7247         0.5530    0.1717  1.2777        0.0078                  3
      W1    all                 lat  merch_lat    0.7237         0.5521    0.1716  1.2758        0.0110                  3
      W2 normal                 age       city    0.4546         0.2012    0.2534  0.6558        0.0059                  4
      W1    all                 age       city    0.4460         0.1101    0.3359  0.5562        0.0094                  4
      W2  fraud                 lat  merch_lat    0.7191         0.5469    0.1722  1.2661        0.0075                  4
      W2  fraud                 age       city    0.4831         0.2129    0.2702  0.6960        0.0064                  5
      W1    all                 age        job    0.3558         0.0720    0.2838  0.4277        0.0061                  5
      W2 normal                 age        job    0.3688         0.1405    0.2282  0.5093        0.0041                  5
      W1    all               state       city    0.7052         0.6414    0.0638  1.3465        0.0043                  6
      W2 normal               state       city    0.7104         0.6575    0.0529  1.3679        0.0026                  6
      W2  fraud   transaction_month        job    0.4377         0.1095    0.3282  0.5472        0.0062                  6
      W1    all               state        job    0.6159         0.5519    0.0640  1.1679        0.0037                  7
      W2  fraud                 age        job    0.4029         0.1499    0.2530  0.5528        0.0048                  7
      W2 normal               state        job    0.6263         0.5737    0.0527  1.2000        0.0022                  7
      W2 normal                 lat       city    0.3637         0.3029    0.0608  0.6666        0.0014                  8
      W1    all                 lat       city    0.3605         0.2881    0.0724  0.6486        0.0024                  8
      W2  fraud transaction_weekday       city    0.2992         0.1108    0.1884  0.4100        0.0026                  8
      W1    all                long       city    0.3851         0.3326    0.0525  0.7177        0.0019                  9
      W2  fraud               state       city    0.7141         0.6580    0.0562  1.3721        0.0026                  9
      W2 normal                long      state    0.5204         0.4890    0.0314  1.0095        0.0011                  9
      W2  fraud               state        job    0.6301         0.5736    0.0565  1.2037        0.0023                 10
      W2 normal                long       city    0.3887         0.3457    0.0430  0.7344        0.0011                 10
      W1    all                long      state    0.5195         0.4853    0.0341  1.0048        0.0017                 10
```
