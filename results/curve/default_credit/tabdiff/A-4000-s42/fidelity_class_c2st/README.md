# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity    mean    p2_5  p97_5  runs
 fraud         full  0.5879  0.5761 0.5958    30
normal         full  0.5866  0.5726 0.5995    30
 fraud         marg  0.5492  0.5357 0.5608    30
normal         marg  0.5318  0.5192 0.5442    30
 fraud          dep  0.0386  0.0243 0.0554    30
normal          dep  0.0548  0.0407 0.0716    30
 fraud        cross  0.5885  0.5740 0.6007    30
normal        cross  0.5838  0.5741 0.5949    30
 fraud    dep_cross -0.0006 -0.0094 0.0102    30
normal    dep_cross  0.0028 -0.0060 0.0126    30
 fraud ff_reference  0.9998  0.9997 0.9999    30
normal ff_reference  0.9997  0.9996 0.9998    30
```
