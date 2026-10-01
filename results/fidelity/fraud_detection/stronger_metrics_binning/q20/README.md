# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 6099 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 3049, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9191 0.9191 0.9191     1
           W1-noHC    all 0.9856 0.9856 0.9856     1
                W2  fraud 0.9062 0.9049 0.9073    30
           W2-noHC  fraud 0.9545 0.9534 0.9558    30
       W2-classbin  fraud 0.9056 0.9042 0.9069    30
W2-floor-real-real  fraud 0.9971 0.9962 0.9979    30
 W2-floor-real-syn  fraud 0.9264 0.9244 0.9290    30
                W2 normal 0.9636 0.9615 0.9657    30
           W2-noHC normal 0.9874 0.9841 0.9904    30
       W2-classbin normal 0.9636 0.9615 0.9657    30
W2-floor-real-real normal 0.9973 0.9961 0.9979    30
 W2-floor-real-syn normal 0.9734 0.9710 0.9760    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0707 0.0679 0.0728
normal 0.0239 0.0208 0.0262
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
                W1    all      amt category    0.1220         0.1066    0.0154  0.2286        0.0001                 31
                W1    all      amt is_fraud    0.0078         0.0096    0.0018  0.0174        0.0000                 53
                W1    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 72
           W1-noHC    all      amt category    0.1220         0.1066    0.0154  0.2286        0.0006                  7
           W1-noHC    all      amt is_fraud    0.0078         0.0096    0.0018  0.0174        0.0000                 20
           W1-noHC    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 34
                W2  fraud      amt category    0.4562         0.2604    0.1958  0.7166        0.0036                 14
           W2-noHC  fraud      amt category    0.4562         0.2604    0.1958  0.7166        0.0192                  1
       W2-classbin  fraud      amt category    0.5302         0.2911    0.2391  0.8213        0.0050                  5
W2-floor-real-real  fraud      amt category    0.4585         0.4567    0.0051  0.9152        0.0001                  3
 W2-floor-real-syn  fraud      amt category    0.4585         0.2688    0.1898  0.7273        0.0031                 11
                W2 normal      amt category    0.1296         0.1131    0.0166  0.2427        0.0001                 31
           W2-noHC normal      amt category    0.1296         0.1131    0.0166  0.2427        0.0006                  7
       W2-classbin normal      amt category    0.1291         0.1128    0.0163  0.2418        0.0001                 31
W2-floor-real-real normal      amt category    0.1364         0.1362    0.0047  0.2726        0.0000                 40
 W2-floor-real-syn normal      amt category    0.1364         0.1220    0.0146  0.2584        0.0001                 31
```

## Top-10 pair contributions (W1, W2)

```
analysis  group          column_a column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W2 normal              city      job    0.9375         0.8589    0.0786  1.7964        0.0036                  1
      W1    all              city      job    0.9342         0.7564    0.1777  1.6906        0.0110                  1
      W2  fraud              city      job    0.9388         0.7804    0.1585  1.7192        0.0070                  1
      W2  fraud transaction_month     city    0.5187         0.1785    0.3402  0.6972        0.0061                  2
      W1    all          city_pop     city    0.6169         0.4601    0.1569  1.0770        0.0062                  2
      W2 normal             state      job    0.6265         0.5372    0.0893  1.1637        0.0026                  2
      W2  fraud               age     city    0.6046         0.4002    0.2045  1.0048        0.0053                  3
      W1    all             state      job    0.6159         0.4615    0.1544  1.0774        0.0061                  3
      W2 normal          city_pop     city    0.6224         0.5326    0.0897  1.1550        0.0026                  3
      W2  fraud             state      job    0.6301         0.4432    0.1868  1.0733        0.0051                  4
      W1    all          city_pop      job    0.5153         0.3511    0.1642  0.8664        0.0052                  4
      W2 normal          city_pop      job    0.5264         0.4236    0.1028  0.9499        0.0025                  4
      W1    all               age     city    0.5510         0.4024    0.1486  0.9534        0.0052                  5
      W2 normal               lat      job    0.5290         0.4342    0.0947  0.9632        0.0023                  5
      W2  fraud          city_pop     city    0.6258         0.4464    0.1793  1.0722        0.0049                  5
      W2  fraud               age      job    0.5271         0.3061    0.2210  0.8333        0.0047                  6
      W1    all               lat      job    0.5181         0.3671    0.1509  0.8852        0.0049                  6
      W2 normal              long      job    0.5297         0.4385    0.0912  0.9682        0.0022                  6
      W1    all              long      job    0.5191         0.3731    0.1460  0.8922        0.0048                  7
      W2 normal               age     city    0.5648         0.4830    0.0819  1.0478        0.0022                  7
      W2  fraud transaction_month      job    0.4377         0.1157    0.3220  0.5534        0.0046                  7
      W1    all               lat     city    0.6152         0.5017    0.1135  1.1169        0.0047                  8
      W2  fraud          city_pop      job    0.5307         0.3269    0.2037  0.8576        0.0045                  8
      W2 normal               age      job    0.4831         0.3904    0.0927  0.8735        0.0021                  8
      W2  fraud               lat      job    0.5332         0.3400    0.1932  0.8733        0.0043                  9
      W2 normal               lat     city    0.6208         0.5523    0.0685  1.1730        0.0020                  9
      W1    all             state     city    0.7052         0.6159    0.0893  1.3211        0.0043                  9
      W2  fraud              long      job    0.5353         0.3459    0.1895  0.8812        0.0043                 10
      W2 normal              long     city    0.6207         0.5611    0.0596  1.1818        0.0018                 10
      W1    all               age      job    0.4649         0.3146    0.1503  0.7795        0.0043                 10
```
