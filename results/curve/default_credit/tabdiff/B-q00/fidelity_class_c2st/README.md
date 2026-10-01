# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.5878  0.5803 0.5970    30
normal         full 0.5877  0.5724 0.6017    30
 fraud         marg 0.5456  0.5370 0.5539    30
normal         marg 0.5312  0.5155 0.5447    30
 fraud          dep 0.0422  0.0321 0.0556    30
normal          dep 0.0565  0.0402 0.0738    30
 fraud        cross 0.5856  0.5756 0.5943    30
normal        cross 0.5833  0.5736 0.5943    30
 fraud    dep_cross 0.0022 -0.0096 0.0098    30
normal    dep_cross 0.0044 -0.0079 0.0165    30
 fraud ff_reference 0.9998  0.9997 0.9999    30
normal ff_reference 0.9997  0.9996 0.9998    30
```
