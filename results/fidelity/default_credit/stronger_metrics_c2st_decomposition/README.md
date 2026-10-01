# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 5370, 30 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean   p2_5  p97_5  runs
 fraud         full 0.8513 0.8453 0.8571    30
normal         full 0.7718 0.7590 0.7836    30
 fraud         marg 0.5883 0.5823 0.5965    30
normal         marg 0.5138 0.5033 0.5287    30
 fraud          dep 0.2631 0.2525 0.2726    30
normal          dep 0.2580 0.2422 0.2758    30
 fraud        cross 0.6763 0.6675 0.6844    30
normal        cross 0.6023 0.5908 0.6195    30
 fraud    dep_cross 0.1751 0.1656 0.1846    30
normal    dep_cross 0.1694 0.1517 0.1864    30
 fraud ff_reference 0.9999 0.9998 0.9999    30
normal ff_reference 0.9997 0.9996 0.9998    30
```
