# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.5888  0.5793 0.5976    30
normal         full 0.5872  0.5760 0.6037    30
 fraud         marg 0.5455  0.5349 0.5514    30
normal         marg 0.5281  0.5057 0.5418    30
 fraud          dep 0.0434  0.0310 0.0566    30
normal          dep 0.0591  0.0472 0.0779    30
 fraud        cross 0.5872  0.5772 0.5981    30
normal        cross 0.5825  0.5698 0.5927    30
 fraud    dep_cross 0.0016 -0.0095 0.0114    30
normal    dep_cross 0.0047 -0.0070 0.0147    30
 fraud ff_reference 0.9998  0.9997 0.9999    30
normal ff_reference 0.9997  0.9996 0.9998    30
```
