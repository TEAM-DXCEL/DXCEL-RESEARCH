# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity    mean    p2_5  p97_5  runs
 fraud         full  0.6078  0.5976 0.6158    30
normal         full  0.6399  0.6246 0.6535    30
 fraud         marg  0.5882  0.5768 0.5990    30
normal         marg  0.6225  0.6057 0.6389    30
 fraud          dep  0.0196  0.0043 0.0330    30
normal          dep  0.0173 -0.0017 0.0420    30
 fraud        cross  0.6080  0.6005 0.6140    30
normal        cross  0.6378  0.6231 0.6499    30
 fraud    dep_cross -0.0002 -0.0114 0.0088    30
normal    dep_cross  0.0020 -0.0090 0.0115    30
 fraud ff_reference  0.9998  0.9997 0.9999    30
normal ff_reference  0.9997  0.9996 0.9998    30
```
