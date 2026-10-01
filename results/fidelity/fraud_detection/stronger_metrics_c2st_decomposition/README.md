# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 6099, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.8382  0.8307 0.8447    30
normal         full 0.5238  0.5115 0.5385    30
 fraud         marg 0.7638  0.7573 0.7705    30
normal         marg 0.5142  0.5025 0.5244    30
 fraud          dep 0.0744  0.0660 0.0830    30
normal          dep 0.0096 -0.0029 0.0207    30
 fraud        cross 0.7889  0.7809 0.7973    30
normal        cross 0.5183  0.5043 0.5331    30
 fraud    dep_cross 0.0493  0.0408 0.0597    30
normal    dep_cross 0.0055 -0.0054 0.0155    30
 fraud ff_reference 0.9994  0.9991 0.9998    30
normal ff_reference 0.9989  0.9983 0.9994    30
```
