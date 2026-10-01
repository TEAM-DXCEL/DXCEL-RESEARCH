# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.6029  0.5966 0.6112    30
normal         full 0.6041  0.5902 0.6187    30
 fraud         marg 0.5547  0.5480 0.5625    30
normal         marg 0.5339  0.5207 0.5532    30
 fraud          dep 0.0482  0.0370 0.0584    30
normal          dep 0.0702  0.0520 0.0958    30
 fraud        cross 0.6018  0.5936 0.6114    30
normal        cross 0.5983  0.5858 0.6150    30
 fraud    dep_cross 0.0011 -0.0064 0.0099    30
normal    dep_cross 0.0058 -0.0087 0.0216    30
 fraud ff_reference 0.9998  0.9998 0.9999    30
normal ff_reference 0.9997  0.9995 0.9998    30
```
