# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = 5370 (30 draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = 2685, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
          analysis  group   mean   p2_5  p97_5  runs
                W1    all 0.9842 0.9842 0.9842     1
                W2  fraud 0.9637 0.9636 0.9638    30
       W2-classbin  fraud 0.9634 0.9633 0.9635    30
W2-floor-real-real  fraud 0.9916 0.9890 0.9934    30
 W2-floor-real-syn  fraud 0.9640 0.9605 0.9664    30
                W2 normal 0.9843 0.9822 0.9857    30
       W2-classbin normal 0.9843 0.9823 0.9859    30
W2-floor-real-real normal 0.9914 0.9883 0.9934    30
 W2-floor-real-syn normal 0.9830 0.9796 0.9858    30
```

### Floor gap

```
 group   mean   p2_5  p97_5
 fraud 0.0277 0.0239 0.0303
normal 0.0085 0.0043 0.0117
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
                W1    all LIMIT_BAL                      PAY_0    0.0317         0.0114    0.0203  0.0430        0.0000                125
                W1    all LIMIT_BAL default payment next month    0.0098         0.0017    0.0081  0.0116        0.0000                183
                W1    all     PAY_0 default payment next month    0.0778         0.0812    0.0033  0.1590        0.0000                142
                W2  fraud LIMIT_BAL                      PAY_0    0.0401         0.0175    0.0226  0.0576        0.0000                134
       W2-classbin  fraud LIMIT_BAL                      PAY_0    0.0395         0.0175    0.0220  0.0570        0.0000                136
W2-floor-real-real  fraud LIMIT_BAL                      PAY_0    0.0445         0.0464    0.0036  0.0909        0.0000                169
 W2-floor-real-syn  fraud LIMIT_BAL                      PAY_0    0.0445         0.0238    0.0207  0.0682        0.0000                141
                W2 normal LIMIT_BAL                      PAY_0    0.0303         0.0140    0.0163  0.0443        0.0000                144
       W2-classbin normal LIMIT_BAL                      PAY_0    0.0307         0.0141    0.0166  0.0448        0.0000                143
W2-floor-real-real normal LIMIT_BAL                      PAY_0    0.0351         0.0348    0.0037  0.0700        0.0000                169
 W2-floor-real-syn normal LIMIT_BAL                      PAY_0    0.0351         0.0182    0.0169  0.0534        0.0000                144
```

## Top-10 pair contributions (W1, W2)

```
analysis  group  column_a  column_b  nmi_real  nmi_synthetic  abs_diff  weight  contribution  contribution_rank
      W2 normal BILL_AMT1     PAY_0    0.1967         0.0725    0.1242  0.2692        0.0006                  1
      W2  fraud BILL_AMT1 BILL_AMT2    0.5935         0.5010    0.0925  1.0945        0.0018                  1
      W1    all BILL_AMT5 BILL_AMT6    0.4759         0.4417    0.0342  0.9176        0.0006                  1
      W2 normal BILL_AMT1     PAY_2    0.1906         0.0858    0.1048  0.2764        0.0005                  2
      W1    all BILL_AMT4 BILL_AMT5    0.4453         0.4113    0.0340  0.8567        0.0006                  2
      W2  fraud BILL_AMT2 BILL_AMT3    0.5633         0.4775    0.0858  1.0409        0.0016                  2
      W2  fraud BILL_AMT1 BILL_AMT3    0.4889         0.3959    0.0930  0.8848        0.0015                  3
      W1    all BILL_AMT2     PAY_3    0.1963         0.1001    0.0963  0.2964        0.0005                  3
      W2 normal BILL_AMT2     PAY_3    0.2025         0.1099    0.0925  0.3124        0.0005                  3
      W2  fraud BILL_AMT5 BILL_AMT6    0.5674         0.4915    0.0759  1.0589        0.0014                  4
      W2 normal BILL_AMT4 BILL_AMT5    0.4343         0.4066    0.0278  0.8409        0.0004                  4
      W1    all BILL_AMT1     PAY_0    0.1791         0.0620    0.1170  0.2411        0.0005                  4
      W2 normal BILL_AMT3     PAY_4    0.2078         0.1450    0.0629  0.3528        0.0004                  5
      W2  fraud BILL_AMT2 BILL_AMT4    0.4606         0.3766    0.0839  0.8372        0.0012                  5
      W1    all BILL_AMT1     PAY_2    0.1816         0.0764    0.1052  0.2580        0.0005                  5
      W2 normal BILL_AMT5 BILL_AMT6    0.4623         0.4384    0.0239  0.9008        0.0004                  6
      W2  fraud BILL_AMT3 BILL_AMT4    0.5340         0.4677    0.0662  1.0017        0.0012                  6
      W1    all BILL_AMT3     PAY_4    0.2019         0.1352    0.0667  0.3371        0.0004                  6
      W2 normal BILL_AMT2     PAY_2    0.1748         0.0969    0.0780  0.2717        0.0004                  7
      W2  fraud BILL_AMT1 BILL_AMT4    0.4141         0.3255    0.0886  0.7396        0.0012                  7
      W1    all BILL_AMT4 BILL_AMT6    0.3655         0.3362    0.0293  0.7017        0.0004                  7
      W2  fraud BILL_AMT3 BILL_AMT5    0.4498         0.3724    0.0773  0.8222        0.0011                  8
      W2 normal BILL_AMT3     PAY_3    0.1834         0.1229    0.0605  0.3063        0.0003                  8
      W1    all BILL_AMT2     PAY_2    0.1675         0.0871    0.0803  0.2546        0.0004                  8
      W2  fraud BILL_AMT4 BILL_AMT5    0.5290         0.4706    0.0584  0.9995        0.0010                  9
      W1    all BILL_AMT3 BILL_AMT5    0.3483         0.3204    0.0279  0.6687        0.0004                  9
      W2 normal  PAY_AMT2     PAY_3    0.1389         0.0518    0.0872  0.1907        0.0003                  9
      W2  fraud BILL_AMT4 BILL_AMT6    0.4647         0.3980    0.0667  0.8626        0.0010                 10
      W2 normal  PAY_AMT1     PAY_2    0.1281         0.0364    0.0917  0.1644        0.0003                 10
      W1    all BILL_AMT3     PAY_3    0.1772         0.1130    0.0642  0.2901        0.0004                 10
```
