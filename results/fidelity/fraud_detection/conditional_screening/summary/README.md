# Conditional fidelity screening (EXP-004)

Primary subgroups: normal / fraud groups with Real and Synthetic n >= min_subgroup_n. All subgroups are in `screening_all_subgroups.csv`.
excess D = observed KS D − mean permutation-null D (Real/Synthetic sizes kept). p_bh_primary = BH-FDR over primary subgroups, per group, across all combinations.

## Fraud − Normal contrast of median excess D

| combo_id   | x        | z                |   fraud_median_excess_d |   normal_median_excess_d |   fraud_minus_normal |
|:-----------|:---------|:-----------------|------------------------:|-------------------------:|---------------------:|
| S1         | amt      | category         |                  0.2723 |                   0.0214 |               0.2509 |
| S2         | amt      | transaction_hour |                  0.1072 |                   0.0094 |               0.0978 |
| S3         | amt      | gender           |                  0.1179 |                   0.0086 |               0.1094 |
| S4         | age      | category         |                  0.0421 |                   0.0268 |               0.0153 |
| S5         | city_pop | category         |                  0.0262 |                   0.0215 |               0.0047 |

## Summary per combination × group

| combo_id   | x        | z                | group   |   n_subgroups |   n_primary |   median_excess_d |   weighted_mean_excess_d |   min_excess_d |   max_excess_d |   median_ks_distance |   median_null_d_mean |   n_bh_primary_significant |   share_bh_primary_significant |   median_ks_complement_reference |   min_real_n_primary |
|:-----------|:---------|:-----------------|:--------|--------------:|------------:|------------------:|-------------------------:|---------------:|---------------:|---------------------:|---------------------:|---------------------------:|-------------------------------:|---------------------------------:|---------------------:|
| S1         | amt      | category         | normal  |            14 |          14 |            0.0214 |                   0.0229 |         0.0083 |         0.0780 |               0.0258 |               0.0044 |                         14 |                         1.0000 |                           0.9742 |                32717 |
| S1         | amt      | category         | fraud   |            14 |          14 |            0.2723 |                   0.2699 |         0.1742 |         0.4368 |               0.3547 |               0.0766 |                         14 |                         1.0000 |                           0.6453 |                   98 |
| S2         | amt      | transaction_hour | normal  |            24 |          24 |            0.0094 |                   0.0091 |         0.0031 |         0.0138 |               0.0147 |               0.0058 |                         22 |                         0.9167 |                           0.9853 |                33804 |
| S2         | amt      | transaction_hour | fraud   |            24 |          17 |            0.1072 |                   0.1358 |         0.0060 |         0.2019 |               0.2117 |               0.1161 |                         15 |                         0.8824 |                           0.7883 |                   50 |
| S3         | amt      | gender           | normal  |             2 |           2 |            0.0086 |                   0.0088 |         0.0061 |         0.0110 |               0.0102 |               0.0017 |                          2 |                         1.0000 |                           0.9898 |               472545 |
| S3         | amt      | gender           | fraud   |             2 |           2 |            0.1179 |                   0.1181 |         0.0667 |         0.1692 |               0.1372 |               0.0193 |                          2 |                         1.0000 |                           0.8628 |                 3037 |
| S4         | age      | category         | normal  |            14 |          14 |            0.0268 |                   0.0285 |         0.0129 |         0.1012 |               0.0308 |               0.0040 |                         14 |                         1.0000 |                           0.9692 |                32717 |
| S4         | age      | category         | fraud   |            14 |          14 |            0.0421 |                   0.0634 |         0.0073 |         0.2623 |               0.1109 |               0.0703 |                          9 |                         0.6429 |                           0.8891 |                   98 |
| S5         | city_pop | category         | normal  |            14 |          14 |            0.0215 |                   0.0262 |         0.0175 |         0.0701 |               0.0268 |               0.0043 |                         14 |                         1.0000 |                           0.9732 |                32717 |
| S5         | city_pop | category         | fraud   |            14 |          14 |            0.0262 |                   0.0260 |        -0.0325 |         0.0780 |               0.0992 |               0.0760 |                          5 |                         0.3571 |                           0.9008 |                   98 |

## All fraud subgroups (primary and non-primary)

| combo_id   | x        | z                | z_value        |   real_n |   synthetic_n | primary   |   ks_distance |   null_d_mean |   excess_d |    p_perm |   p_bh_primary |   ks_complement |
|:-----------|:---------|:-----------------|:---------------|---------:|--------------:|:----------|--------------:|--------------:|-----------:|----------:|---------------:|----------------:|
| S1         | amt      | category         | home           |      156 |           308 | True      |       0.5203  |       0.0835  |   0.4368   | 9.999e-05 |      0.0002346 |          0.4797 |
| S1         | amt      | category         | health_fitness |      113 |           237 | True      |       0.5047  |       0.09628 |   0.4084   | 9.999e-05 |      0.0002346 |          0.4953 |
| S1         | amt      | category         | misc_net       |      738 |           918 | True      |       0.3765  |       0.04239 |   0.3341   | 9.999e-05 |      0.0002346 |          0.6235 |
| S1         | amt      | category         | entertainment  |      177 |           550 | True      |       0.3942  |       0.07365 |   0.3205   | 9.999e-05 |      0.0002346 |          0.6058 |
| S1         | amt      | category         | misc_pos       |      206 |           928 | True      |       0.3551  |       0.06553 |   0.2896   | 9.999e-05 |      0.0002346 |          0.6449 |
| S1         | amt      | category         | kids_pets      |      190 |           296 | True      |       0.3543  |       0.07949 |   0.2748   | 9.999e-05 |      0.0002346 |          0.6457 |
| S1         | amt      | category         | grocery_pos    |     1395 |          1884 | True      |       0.3033  |       0.03035 |   0.2729   | 9.999e-05 |      0.0002346 |          0.6967 |
| S1         | amt      | category         | food_dining    |      125 |           388 | True      |       0.3582  |       0.08659 |   0.2717   | 9.999e-05 |      0.0002346 |          0.6418 |
| S1         | amt      | category         | shopping_net   |     1398 |          2451 | True      |       0.2949  |       0.02883 |   0.2661   | 9.999e-05 |      0.0002346 |          0.7051 |
| S1         | amt      | category         | grocery_net    |      110 |           263 | True      |       0.3574  |       0.09551 |   0.2619   | 9.999e-05 |      0.0002346 |          0.6426 |
| S1         | amt      | category         | personal_care  |      185 |           295 | True      |       0.3066  |       0.07971 |   0.2269   | 9.999e-05 |      0.0002346 |          0.6934 |
| S1         | amt      | category         | shopping_pos   |      691 |          2007 | True      |       0.2557  |       0.03795 |   0.2178   | 9.999e-05 |      0.0002346 |          0.7443 |
| S1         | amt      | category         | travel         |       98 |           133 | True      |       0.2981  |       0.1108  |   0.1872   | 9.999e-05 |      0.0002346 |          0.7019 |
| S1         | amt      | category         | gas_transport  |      517 |           975 | True      |       0.2206  |       0.04642 |   0.1742   | 9.999e-05 |      0.0002346 |          0.7794 |
| S2         | amt      | transaction_hour | 14             |       71 |           330 | True      |       0.3122  |       0.1104  |   0.2019   | 9.999e-05 |      0.0002346 |          0.6878 |
| S2         | amt      | transaction_hour | 20             |       50 |           273 | True      |       0.3044  |       0.1296  |   0.1748   | 0.0007999 |      0.001574  |          0.6956 |
| S2         | amt      | transaction_hour | 22             |     1568 |          2213 | True      |       0.2016  |       0.02827 |   0.1734   | 9.999e-05 |      0.0002346 |          0.7984 |
| S2         | amt      | transaction_hour | 23             |     1539 |          2236 | True      |       0.1828  |       0.02859 |   0.1542   | 9.999e-05 |      0.0002346 |          0.8172 |
| S2         | amt      | transaction_hour | 12             |       53 |           296 | True      |       0.2617  |       0.1251  |   0.1366   | 0.0032    |      0.006099  |          0.7383 |
| S2         | amt      | transaction_hour | 3              |      497 |           659 | True      |       0.1782  |       0.05094 |   0.1273   | 9.999e-05 |      0.0002346 |          0.8218 |
| S2         | amt      | transaction_hour | 21             |       59 |           285 | True      |       0.2435  |       0.1202  |   0.1232   | 0.005099  |      0.009149  |          0.7565 |
| S2         | amt      | transaction_hour | 16             |       62 |           331 | True      |       0.2383  |       0.1166  |   0.1217   | 0.005399  |      0.00941   |          0.7617 |
| S2         | amt      | transaction_hour | 1              |      535 |           793 | True      |       0.1554  |       0.04827 |   0.1072   | 9.999e-05 |      0.0002346 |          0.8446 |
| S2         | amt      | transaction_hour | 18             |       60 |           296 | True      |       0.2245  |       0.1192  |   0.1053   | 0.0101    |      0.01621   |          0.7755 |
| S2         | amt      | transaction_hour | 5              |       51 |           179 | True      |       0.2341  |       0.1328  |   0.1013   | 0.0206    |      0.02856   |          0.7659 |
| S2         | amt      | transaction_hour | 17             |       65 |           320 | True      |       0.2125  |       0.1148  |   0.09766  | 0.014     |      0.02033   |          0.7875 |
| S2         | amt      | transaction_hour | 2              |      515 |           715 | True      |       0.1456  |       0.0495  |   0.09614  | 9.999e-05 |      0.0002346 |          0.8544 |
| S2         | amt      | transaction_hour | 19             |       63 |           293 | True      |       0.2117  |       0.1174  |   0.09427  | 0.0164    |      0.02326   |          0.7883 |
| S2         | amt      | transaction_hour | 0              |      524 |           710 | True      |       0.1326  |       0.04954 |   0.08305  | 9.999e-05 |      0.0002346 |          0.8674 |
| S2         | amt      | transaction_hour | 4              |       38 |           153 | False     |       0.2208  |       0.1508  |   0.07007  | 0.08329   |    nan         |          0.7792 |
| S2         | amt      | transaction_hour | 9              |       41 |           166 | False     |       0.2151  |       0.1455  |   0.06965  | 0.07659   |    nan         |          0.7849 |
| S2         | amt      | transaction_hour | 10             |       31 |           153 | False     |       0.2252  |       0.1643  |   0.0609   | 0.1256    |    nan         |          0.7748 |
| S2         | amt      | transaction_hour | 7              |       43 |           177 | False     |       0.2005  |       0.1424  |   0.05811  | 0.1069    |    nan         |          0.7995 |
| S2         | amt      | transaction_hour | 8              |       40 |           179 | False     |       0.1828  |       0.1449  |   0.03789  | 0.1885    |    nan         |          0.8172 |
| S2         | amt      | transaction_hour | 6              |       34 |           158 | False     |       0.1955  |       0.1586  |   0.03689  | 0.2092    |    nan         |          0.8045 |
| S2         | amt      | transaction_hour | 11             |       34 |           153 | False     |       0.1895  |       0.1581  |   0.03147  | 0.2463    |    nan         |          0.8105 |
| S2         | amt      | transaction_hour | 13             |       65 |           284 | True      |       0.13    |       0.1161  |   0.01381  | 0.3058    |      0.3331    |          0.87   |
| S2         | amt      | transaction_hour | 15             |       61 |           281 | True      |       0.1249  |       0.1189  |   0.00602  | 0.3807    |      0.387     |          0.8751 |
| S3         | amt      | gender           | M              |     3062 |          5635 | True      |       0.1885  |       0.01937 |   0.1692   | 9.999e-05 |      0.0002346 |          0.8115 |
| S3         | amt      | gender           | F              |     3037 |          5998 | True      |       0.08588 |       0.01918 |   0.0667   | 9.999e-05 |      0.0002346 |          0.9141 |
| S4         | age      | category         | misc_pos       |      206 |           928 | True      |       0.3234  |       0.06118 |   0.2623   | 9.999e-05 |      0.0002346 |          0.6766 |
| S4         | age      | category         | home           |      156 |           308 | True      |       0.2673  |       0.07642 |   0.1909   | 9.999e-05 |      0.0002346 |          0.7327 |
| S4         | age      | category         | health_fitness |      113 |           237 | True      |       0.2339  |       0.0895  |   0.1444   | 0.0003    |      0.0006535 |          0.7661 |
| S4         | age      | category         | kids_pets      |      190 |           296 | True      |       0.1788  |       0.07226 |   0.1065   | 0.0004    |      0.0008133 |          0.8212 |
| S4         | age      | category         | shopping_net   |     1398 |          2451 | True      |       0.1063  |       0.02672 |   0.07962  | 9.999e-05 |      0.0002346 |          0.8937 |
| S4         | age      | category         | shopping_pos   |      691 |          2007 | True      |       0.09512 |       0.03498 |   0.06014  | 0.0002    |      0.0004518 |          0.9049 |
| S4         | age      | category         | grocery_pos    |     1395 |          1884 | True      |       0.07058 |       0.02827 |   0.04231  | 0.0004    |      0.0008133 |          0.9294 |
| S4         | age      | category         | food_dining    |      125 |           388 | True      |       0.1216  |       0.07981 |   0.04181  | 0.07209   |      0.08975   |          0.8784 |
| S4         | age      | category         | gas_transport  |      517 |           975 | True      |       0.08333 |       0.04344 |   0.03989  | 0.0112    |      0.01666   |          0.9167 |
| S4         | age      | category         | grocery_net    |      110 |           263 | True      |       0.1188  |       0.09039 |   0.02845  | 0.1594    |      0.1906    |          0.8812 |
| S4         | age      | category         | misc_net       |      738 |           918 | True      |       0.06661 |       0.0392  |   0.02741  | 0.0336    |      0.04554   |          0.9334 |
| S4         | age      | category         | entertainment  |      177 |           550 | True      |       0.0841  |       0.0683  |   0.0158   | 0.2196    |      0.2527    |          0.9159 |
| S4         | age      | category         | travel         |       98 |           133 | True      |       0.1155  |       0.1045  |   0.01092  | 0.3233    |      0.3439    |          0.8845 |
| S4         | age      | category         | personal_care  |      185 |           295 | True      |       0.08044 |       0.0731  |   0.007338 | 0.327     |      0.3439    |          0.9196 |
| S5         | city_pop | category         | home           |      156 |           308 | True      |       0.1613  |       0.08331 |   0.07803  | 0.007899  |      0.01338   |          0.8387 |
| S5         | city_pop | category         | kids_pets      |      190 |           296 | True      |       0.1488  |       0.07881 |   0.07001  | 0.0109    |      0.01662   |          0.8512 |
| S5         | city_pop | category         | entertainment  |      177 |           550 | True      |       0.1381  |       0.07324 |   0.06491  | 0.0106    |      0.01658   |          0.8619 |
| S5         | city_pop | category         | food_dining    |      125 |           388 | True      |       0.134   |       0.08622 |   0.04778  | 0.05309   |      0.06747   |          0.866  |
| S5         | city_pop | category         | grocery_net    |      110 |           263 | True      |       0.1411  |       0.096   |   0.0451   | 0.08099   |      0.09881   |          0.8589 |
| S5         | city_pop | category         | misc_net       |      738 |           918 | True      |       0.08685 |       0.04223 |   0.04462  | 0.0036    |      0.006654  |          0.9131 |
| S5         | city_pop | category         | gas_transport  |      517 |           975 | True      |       0.07302 |       0.04649 |   0.02653  | 0.0495    |      0.06424   |          0.927  |
| S5         | city_pop | category         | shopping_net   |     1398 |          2451 | True      |       0.05465 |       0.02876 |   0.02589  | 0.008999  |      0.01484   |          0.9454 |
| S5         | city_pop | category         | travel         |       98 |           133 | True      |       0.1359  |       0.1112  |   0.02468  | 0.2192    |      0.2527    |          0.8641 |
| S5         | city_pop | category         | grocery_pos    |     1395 |          1884 | True      |       0.04808 |       0.03015 |   0.01793  | 0.0466    |      0.06179   |          0.9519 |
| S5         | city_pop | category         | health_fitness |      113 |           237 | True      |       0.1115  |       0.09583 |   0.01566  | 0.2612    |      0.295     |          0.8885 |
| S5         | city_pop | category         | misc_pos       |      206 |           928 | True      |       0.07168 |       0.06553 |   0.006148 | 0.3342    |      0.3455    |          0.9283 |
| S5         | city_pop | category         | shopping_pos   |      691 |          2007 | True      |       0.0428  |       0.03783 |   0.004968 | 0.2935    |      0.3255    |          0.9572 |
| S5         | city_pop | category         | personal_care  |      185 |           295 | True      |       0.04672 |       0.07926 |  -0.03253  | 0.952     |      0.952     |          0.9533 |
