# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.5886  0.5783 0.5982    30
normal         full 0.5875  0.5707 0.6004    30
 fraud         marg 0.5450  0.5354 0.5548    30
normal         marg 0.5301  0.5146 0.5459    30
 fraud          dep 0.0437  0.0322 0.0552    30
normal          dep 0.0574  0.0370 0.0802    30
 fraud        cross 0.5873  0.5762 0.5996    30
normal        cross 0.5833  0.5702 0.5991    30
 fraud    dep_cross 0.0013 -0.0115 0.0114    30
normal    dep_cross 0.0042 -0.0062 0.0170    30
 fraud ff_reference 0.9998  0.9997 0.9999    30
normal ff_reference 0.9997  0.9996 0.9998    30
```
