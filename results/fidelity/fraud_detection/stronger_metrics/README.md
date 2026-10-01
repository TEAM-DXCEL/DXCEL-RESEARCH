# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 6099 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 3049, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9438 0.9438 0.9438     1
           W1-noHC    all 0.9904 0.9904 0.9904     1
                W2  fraud 0.9254 0.9237 0.9265    30
           W2-noHC  fraud 0.9884 0.9852 0.9913    30
       W2-classbin  fraud 0.9193 0.9175 0.9204    30
W2-floor-real-real  fraud 0.9962 0.9945 0.9977    30
 W2-floor-real-syn  fraud 0.9393 0.9375 0.9418    30
                W2 normal 0.9729 0.9708 0.9753    30
           W2-noHC normal 0.9900 0.9835 0.9964    30
       W2-classbin normal 0.9727 0.9706 0.9751    30
W2-floor-real-real normal 0.9963 0.9948 0.9977    30
 W2-floor-real-syn normal 0.9792 0.9763 0.9825    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0569 0.0543 0.0596
normal 0.0171 0.0140 0.0195
```

## XGB-C2ST (auc_paper = mean of max(0.5, fold AUC))

```
analysis  group   mean   p2_5  p97_5  runs  raw_auc_mean
      C1    all 0.6326 0.6326 0.6326     1        0.6326
 C1-noHC    all 0.6745 0.6745 0.6745     1        0.6745
      C2  fraud 0.8382 0.8307 0.8447    30        0.8382
 C2-noHC  fraud 0.8635 0.8572 0.8703    30        0.8635
      C2 normal 0.5238 0.5115 0.5385    30        0.5238
 C2-noHC normal 0.5278 0.5125 0.5388    30        0.5278
```

## Focus pairs

```
          analysis  group column_a column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
                W1    all      amt category    0.0005         0.0006    0.0001  0.0011        0.0000                 84
                W1    all      amt is_fraud    0.0001         0.0031    0.0030  0.0032        0.0000                 55
                W1    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 62
           W1-noHC    all      amt category    0.0005         0.0006    0.0001  0.0011        0.0000                 34
           W1-noHC    all      amt is_fraud    0.0001         0.0031    0.0030  0.0032        0.0000                 23
           W1-noHC    all category is_fraud    0.0016         0.0021    0.0005  0.0038        0.0000                 28
                W2  fraud      amt category    0.0000         0.0050    0.0050  0.0050        0.0000                 90
           W2-noHC  fraud      amt category    0.0000         0.0050    0.0050  0.0050        0.0000                 36
       W2-classbin  fraud      amt category    0.6111         0.3281    0.2830  0.9391        0.0085                  2
W2-floor-real-real  fraud      amt category    0.0000         0.0000    0.0000  0.0000        0.0000                106
 W2-floor-real-syn  fraud      amt category    0.0000         0.0053    0.0053  0.0053        0.0000                106
                W2 normal      amt category    0.0006         0.0010    0.0005  0.0016        0.0000                104
           W2-noHC normal      amt category    0.0006         0.0010    0.0005  0.0016        0.0000                 54
       W2-classbin normal      amt category    0.0006         0.0010    0.0005  0.0016        0.0000                104
W2-floor-real-real normal      amt category    0.0006         0.0006    0.0006  0.0012        0.0000                106
 W2-floor-real-syn normal      amt category    0.0006         0.0011    0.0009  0.0017        0.0000                107
```

## Top-10 pair contributions (W1, W2)

```
analysis  group            column_a  column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W2  fraud                city       job    0.9388         0.7804    0.1585  1.7192        0.0094                  1
      W1    all                city       job    0.9342         0.7564    0.1777  1.6906        0.0144                  1
      W2 normal                city       job    0.9375         0.8589    0.0786  1.7964        0.0049                  1
      W2  fraud   transaction_month      city    0.5187         0.1785    0.3402  0.6972        0.0082                  2
      W2 normal               state       job    0.6265         0.5372    0.0893  1.1637        0.0036                  2
      W1    all               state       job    0.6159         0.4615    0.1544  1.0774        0.0080                  2
      W1    all               state      city    0.7052         0.6159    0.0893  1.3211        0.0057                  3
      W2  fraud               state       job    0.6301         0.4432    0.1868  1.0733        0.0069                  3
      W2 normal               state      city    0.7107         0.6625    0.0482  1.3732        0.0023                  3
      W2 normal                 age      city    0.4546         0.3772    0.0774  0.8319        0.0022                  4
      W1    all                 age      city    0.4460         0.3282    0.1178  0.7743        0.0044                  4
      W2  fraud   transaction_month       job    0.4377         0.1157    0.3220  0.5534        0.0061                  4
      W2 normal                 age       job    0.3683         0.2865    0.0818  0.6549        0.0018                  5
      W2  fraud               state      city    0.7141         0.6021    0.1120  1.3162        0.0051                  5
      W1    all                 age       job    0.3558         0.2432    0.1126  0.5990        0.0032                  5
      W2  fraud                 age      city    0.4831         0.3057    0.1774  0.7887        0.0048                  6
      W1    all                long       job    0.2890         0.2205    0.0686  0.5095        0.0017                  6
      W2 normal                long     state    0.5204         0.4928    0.0276  1.0132        0.0010                  6
      W2 normal                long       job    0.2979         0.2493    0.0486  0.5472        0.0009                  7
      W2  fraud                 age       job    0.4029         0.2212    0.1817  0.6241        0.0039                  7
      W1    all                long      city    0.3851         0.3408    0.0443  0.7259        0.0015                  7
      W2 normal                 lat       job    0.2722         0.2228    0.0494  0.4949        0.0008                  8
      W1    all            category  merchant    0.5679         0.5396    0.0283  1.1074        0.0015                  8
      W2  fraud transaction_weekday      city    0.2992         0.1125    0.1867  0.4117        0.0026                  8
      W2  fraud                long       job    0.3069         0.1848    0.1221  0.4918        0.0021                  9
      W1    all                 lat      city    0.3605         0.3147    0.0459  0.6752        0.0015                  9
      W2 normal          merch_long     state    0.5022         0.4777    0.0244  0.9799        0.0008                  9
      W1    all                long     state    0.5195         0.4892    0.0303  1.0087        0.0015                 10
      W2 normal                 lat merch_lat    0.7265         0.7108    0.0166  1.4373        0.0008                 10
      W2  fraud                long     state    0.5198         0.4634    0.0564  0.9832        0.0019                 10
```
