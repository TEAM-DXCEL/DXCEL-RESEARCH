# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = 4937, 1 draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
 group     quantity   mean   p2_5  p97_5  runs
 fraud         full 0.5892 0.5892 0.5892     1
normal         full 0.5998 0.5998 0.5998     1
 fraud         marg 0.5458 0.5458 0.5458     1
normal         marg 0.5376 0.5376 0.5376     1
 fraud          dep 0.0434 0.0434 0.0434     1
normal          dep 0.0622 0.0622 0.0622     1
 fraud        cross 0.5840 0.5840 0.5840     1
normal        cross 0.5888 0.5888 0.5888     1
 fraud    dep_cross 0.0052 0.0052 0.0052     1
normal    dep_cross 0.0111 0.0111 0.0111     1
 fraud ff_reference 0.9998 0.9998 0.9998     1
normal ff_reference 0.9997 0.9997 0.9997     1
```
