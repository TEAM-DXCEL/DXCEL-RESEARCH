# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.5984  0.5887 0.6096    30
normal         full 0.6044  0.5918 0.6137    30
 fraud         marg 0.5570  0.5495 0.5651    30
normal         marg 0.5614  0.5418 0.5823    30
 fraud          dep 0.0414  0.0284 0.0558    30
normal          dep 0.0430  0.0218 0.0602    30
 fraud        cross 0.5970  0.5870 0.6047    30
normal        cross 0.6037  0.5937 0.6130    30
 fraud    dep_cross 0.0014 -0.0073 0.0092    30
normal    dep_cross 0.0007 -0.0100 0.0134    30
 fraud ff_reference 0.9998  0.9997 0.9999    30
normal ff_reference 0.9997  0.9996 0.9998    30
```
