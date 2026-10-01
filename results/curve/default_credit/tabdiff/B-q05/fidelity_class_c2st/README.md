# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4899, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean    p2_5  p97_5  runs
 fraud         full 0.5948  0.5865 0.6029    30
normal         full 0.5945  0.5844 0.6081    30
 fraud         marg 0.5494  0.5374 0.5607    30
normal         marg 0.5429  0.5263 0.5575    30
 fraud          dep 0.0454  0.0301 0.0613    30
normal          dep 0.0515  0.0347 0.0741    30
 fraud        cross 0.5912  0.5795 0.6009    30
normal        cross 0.5900  0.5762 0.6033    30
 fraud    dep_cross 0.0036 -0.0060 0.0159    30
normal    dep_cross 0.0045 -0.0024 0.0148    30
 fraud ff_reference 0.9998  0.9997 0.9999    30
normal ff_reference 0.9997  0.9996 0.9998    30
```
