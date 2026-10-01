# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 6099 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 3049, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9327 0.9327 0.9327     1
           W1-noHC    all 0.9925 0.9925 0.9925     1
                W2  fraud 0.9134 0.9121 0.9147    30
           W2-noHC  fraud 0.9595 0.9576 0.9618    30
       W2-classbin  fraud 0.9123 0.9109 0.9135    30
W2-floor-real-real  fraud 0.9970 0.9963 0.9978    30
 W2-floor-real-syn  fraud 0.9313 0.9294 0.9333    30
                W2 normal 0.9682 0.9666 0.9703    30
           W2-noHC normal 0.9927 0.9891 0.9968    30
       W2-classbin normal 0.9682 0.9666 0.9703    30
W2-floor-real-real normal 0.9972 0.9960 0.9981    30
 W2-floor-real-syn normal 0.9764 0.9747 0.9788    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0656 0.0637 0.0673
normal 0.0208 0.0183 0.0228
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
                W1    all      amt category    0.1275         0.1135    0.0141  0.2410        0.0001                 27
                W1    all      amt is_fraud    0.0071         0.0095    0.0024  0.0166        0.0000                 49
                W1    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 68
           W1-noHC    all      amt category    0.1275         0.1135    0.0141  0.2410        0.0007                  3
           W1-noHC    all      amt is_fraud    0.0071         0.0095    0.0024  0.0166        0.0000                 17
           W1-noHC    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 30
                W2  fraud      amt category    0.4566         0.2606    0.1961  0.7172        0.0041                  7
           W2-noHC  fraud      amt category    0.4566         0.2606    0.1961  0.7172        0.0235                  1
       W2-classbin  fraud      amt category    0.5621         0.3047    0.2574  0.8668        0.0064                  3
W2-floor-real-real  fraud      amt category    0.4574         0.4574    0.0066  0.9148        0.0001                  3
 W2-floor-real-syn  fraud      amt category    0.4574         0.2641    0.1933  0.7216        0.0036                  5
                W2 normal      amt category    0.1322         0.1169    0.0153  0.2491        0.0001                 27
           W2-noHC normal      amt category    0.1322         0.1169    0.0153  0.2491        0.0007                  3
       W2-classbin normal      amt category    0.1324         0.1170    0.0154  0.2494        0.0001                 27
W2-floor-real-real normal      amt category    0.1355         0.1361    0.0051  0.2716        0.0000                 30
 W2-floor-real-syn normal      amt category    0.1355         0.1225    0.0130  0.2580        0.0001                 27
```

## Top-10 pair contributions (W1, W2)

```
analysis  group          column_a column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W2 normal              city      job    0.9375         0.8589    0.0786  1.7964        0.0041                  1
      W1    all              city      job    0.9342         0.7564    0.1777  1.6906        0.0123                  1
      W2  fraud              city      job    0.9388         0.7804    0.1585  1.7192        0.0079                  1
      W2  fraud transaction_month     city    0.5187         0.1785    0.3402  0.6972        0.0069                  2
      W2 normal             state      job    0.6265         0.5372    0.0893  1.1637        0.0030                  2
      W1    all             state      job    0.6159         0.4615    0.1544  1.0774        0.0068                  2
      W2 normal          city_pop     city    0.5145         0.4358    0.0787  0.9503        0.0022                  3
      W1    all             state     city    0.7052         0.6159    0.0893  1.3211        0.0048                  3
      W2  fraud             state      job    0.6301         0.4432    0.1868  1.0733        0.0058                  3
      W2 normal               age     city    0.4791         0.4034    0.0758  0.8825        0.0019                  4
      W1    all          city_pop     city    0.5095         0.3823    0.1273  0.8918        0.0046                  4
      W2  fraud transaction_month      job    0.4377         0.1157    0.3220  0.5534        0.0052                  4
      W2 normal             state     city    0.7107         0.6625    0.0482  1.3732        0.0019                  5
      W1    all               age     city    0.4694         0.3451    0.1243  0.8145        0.0041                  5
      W2  fraud             state     city    0.7141         0.6021    0.1120  1.3162        0.0043                  5
      W1    all          city_pop      job    0.4005         0.2724    0.1280  0.6729        0.0035                  6
      W2 normal          city_pop      job    0.4115         0.3227    0.0887  0.7342        0.0019                  6
      W2  fraud               age     city    0.4977         0.3237    0.1739  0.8214        0.0042                  6
      W2  fraud               amt category    0.4566         0.2606    0.1961  0.7172        0.0041                  7
      W2 normal               lat      job    0.4146         0.3347    0.0799  0.7492        0.0017                  7
      W1    all               lat      job    0.4040         0.2876    0.1165  0.6916        0.0033                  7
      W1    all               lat     city    0.5085         0.4240    0.0845  0.9326        0.0032                  8
      W2  fraud          city_pop     city    0.5184         0.3588    0.1596  0.8772        0.0041                  8
      W2 normal               age      job    0.3928         0.3088    0.0840  0.7015        0.0017                  8
      W1    all               age      job    0.3786         0.2569    0.1216  0.6355        0.0032                  9
      W2 normal              long      job    0.4159         0.3416    0.0744  0.7575        0.0016                  9
      W2  fraud               age      job    0.4147         0.2327    0.1821  0.6474        0.0034                  9
      W1    all              long      job    0.4057         0.2959    0.1098  0.7015        0.0032                 10
      W2 normal               lat     city    0.5135         0.4599    0.0536  0.9735        0.0015                 10
      W2  fraud          city_pop      job    0.4185         0.2409    0.1777  0.6594        0.0034                 10
```
