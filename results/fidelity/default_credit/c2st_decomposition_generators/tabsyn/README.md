# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4937, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.6610  0.6543 0.6712    30
normal         full 0.6529  0.6417 0.6627    30
 fraud         marg 0.5441  0.5351 0.5570    30
normal         marg 0.5451  0.5294 0.5576    30
 fraud          dep 0.1169  0.1020 0.1303    30
normal          dep 0.1078  0.0920 0.1226    30
 fraud        cross 0.6498  0.6358 0.6591    30
normal        cross 0.6450  0.6322 0.6579    30
 fraud    dep_cross 0.0112 -0.0017 0.0254    30
normal    dep_cross 0.0078 -0.0031 0.0160    30
 fraud ff_reference 0.9998  0.9997 0.9999    30
normal ff_reference 0.9997  0.9996 0.9999    30
```
