# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4937, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean   p2_5  p97_5  runs
 fraud         full 0.8467 0.8413 0.8525    30
normal         full 0.7655 0.7571 0.7734    30
 fraud         marg 0.5869 0.5731 0.5997    30
normal         marg 0.5141 0.5022 0.5275    30
 fraud          dep 0.2598 0.2490 0.2778    30
normal          dep 0.2514 0.2337 0.2649    30
 fraud        cross 0.6714 0.6633 0.6800    30
normal        cross 0.5967 0.5814 0.6127    30
 fraud    dep_cross 0.1753 0.1668 0.1865    30
normal    dep_cross 0.1687 0.1559 0.1824    30
 fraud ff_reference 0.9998 0.9997 0.9999    30
normal ff_reference 0.9997 0.9996 0.9998    30
```
