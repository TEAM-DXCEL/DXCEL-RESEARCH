# Final paper vs official commits

Reference: [AISTATS 2026 final paper](https://proceedings.mlr.press/v300/li26h.html), especially Section 3.3 and Appendix A.1–A.4; [official source](https://github.com/li-jiayu-ljy/tabtreeformer).

| Requirement | Final paper | Official local worktree `c080cf0` | Official latest `8c49334` | Audit |
|---|---|---|---|---|
| Tree | LightGBM, designated target, Optuna 50, 3-fold CV, weighted F1 | `LightGBMModel.fit` implements these, but uses wrong categorical indices | Same `dsml.py`, plus missing `create_model` factory | Broken on Default |
| Variant | Masked TTF-S ≈5M or masked TTF-L ≈40M; NM not main privacy variant | `distilgpt2` forced hidden 256, 8 heads; prior smoke 4,995,584 params = **S-like** | `distilgpt2` defaults hidden 768, 12 heads = **L-like**; actual param count not measured because import fails | Prefer masked **TTF-L** only after working paper-aligned implementation, resource permitting; do not call current S-like version TTF-M |
| Training rows | Tree sees full Train; each final Transformer sees one half after shared prefix | Single Transformer on 24,300 | Shared prefix on 24,300; two final halves of 12,150, opposing half for validation | Latest design aligns, but broken execution |
| Shared prefix | `min(20 epochs' steps, 1/10 total steps)` | None | Implemented as `min(ceil(n/batch)*20, max_steps//10)` | Latest intent aligns |
| Optimizer schedule | Batch 128/device, lr 5e-4, FP16, up to 5000 steps; validate each 100, patience 3 | Batch 128, lr 5e-4, FP16, **30 steps**, no validation/early stop | Defaults 128 / 5e-4 / FP16 / 5000, eval 100, patience 3 | 30 is old abbreviated code, not the final protocol |
| Masking | Tree 0.5–0.75; data 0.25–0.5 | 0.2–0.4; 0.1–0.4 | Paper ratios as defaults | Latest intent aligns |
| Embedding/loss | Ordinal quantile embedding and ordinal cross-entropy | Ordinal loss path, no new quantile embedding | `DataEmbedding` and soft-loss args added | Latest API/reload path not aligned with unchanged support modules |
| Inference | Half samples from each model; categorical temperature 2.0, numerical 1.0 | One model, global 0.7 | Two models, global default 1.0 | Per-type temperature absent; cannot claim final-paper sampling |
| Validation / checkpoint | Opposite half, best validation checkpoint, early stopping | None | Cross-half intent, but output/collator/reload not validated | Blocked |

The paper has only **S and L** size names in Table 7 (hidden 256 vs 768; heads 8 vs 12) and a separate **NM** no-mask variant. The paper states approximate parameter counts for another dataset, so the exact Default TTF-L count must be measured after a functioning import. The paper's own benchmark split is 4:1; this project deliberately retains the already fixed 24,300/2,700/3,000 common split for cross-generator fairness, and would describe that protocol difference explicitly. External Test must remain isolated.
