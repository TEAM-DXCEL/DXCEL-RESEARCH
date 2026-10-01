# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4937, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.5883  0.5795 0.5977    30
normal         full 0.5900  0.5766 0.5976    30
 fraud         marg 0.5460  0.5341 0.5538    30
normal         marg 0.5312  0.5161 0.5496    30
 fraud          dep 0.0424  0.0290 0.0525    30
normal          dep 0.0588  0.0413 0.0728    30
 fraud        cross 0.5875  0.5796 0.5972    30
normal        cross 0.5851  0.5724 0.5949    30
 fraud    dep_cross 0.0009 -0.0131 0.0133    30
normal    dep_cross 0.0049 -0.0062 0.0184    30
 fraud ff_reference 0.9999  0.9997 0.9999    30
normal ff_reference 0.9998  0.9996 0.9999    30
```
