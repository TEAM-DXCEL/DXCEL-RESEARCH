# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity    mean    p2_5   p97_5  runs
 fraud         full  0.6475  0.6380  0.6540    30
normal         full  0.7257  0.7179  0.7342    30
 fraud         marg  0.6647  0.6530  0.6774    30
normal         marg  0.7267  0.7072  0.7393    30
 fraud          dep -0.0173 -0.0325 -0.0068    30
normal          dep -0.0010 -0.0177  0.0239    30
 fraud        cross  0.6542  0.6458  0.6610    30
normal        cross  0.7269  0.7178  0.7364    30
 fraud    dep_cross -0.0067 -0.0168  0.0003    30
normal    dep_cross -0.0012 -0.0106  0.0069    30
 fraud ff_reference  0.9998  0.9997  0.9999    30
normal ff_reference  0.9997  0.9996  0.9998    30
```
