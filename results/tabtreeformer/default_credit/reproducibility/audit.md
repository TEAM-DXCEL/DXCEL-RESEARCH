# TabTreeFormer / Default: reproducibility audit (2026-09-27 UTC)

## Decision

**C — the published implementation cannot yet be used as a defensible final-paper baseline under the requested A–D-only minimal-fix policy.** This is a *hold*, not a claim that TabTreeFormer is intrinsically unsuitable. Do not start final training or call the earlier component smoke an end-to-end paper reproduction.

Sources: [final AISTATS 2026 paper](https://proceedings.mlr.press/v300/li26h.html), [official repository](https://github.com/li-jiayu-ljy/tabtreeformer), [official commit comparison](https://github.com/li-jiayu-ljy/tabtreeformer/compare/c080cf03a72a...8c4933482dd8). The exact PDF inspected is `final_aistats_2026_paper.pdf` beside this report.

The local `.git/HEAD` is a detached checkout at `c080cf03a72ae3a4c18dd1d6510f0bd4893b349f`; the local `main` and packed `origin/main` refs are at `8c4933482dd8338b91d6baaa94b3cf0b00411f28`. Treat the **worktree** as `c080`, and do not overwrite it. The host has no `git` executable; the official GitHub commits/compare API was used for log/diff-equivalent inspection. There are nine official commits, January–May 2025. No official commit after May 2025 was visible in this audit.

| Official commit | Import / execution | Categorical index | Training | Final-paper alignment |
|---|---|---|---|---|
| `cccaee0` through `c080cf0` | Local `c080` imports and component smoke runs | Wrong; target index 23 is out of range | One LM, `max_steps=30`, masks 0.2–0.4/0.1–0.4, no validation | Not aligned; 30 is a hardcoded abbreviated implementation, not a documented paper setting |
| `9143b27` | New `model.py` uses undefined `create_model`; import still names old `LightGBMModel` | Same unchanged `dsml.py` bug | Adds two LMs, 5000-step default, early stopping, paper masks | Algorithm closer, but public modules out of sync |
| `8c49334` (latest) | `from .dsml import ... create_model` fails: `create_model` does not exist | Same unchanged `dsml.py` bug | Two LMs, 5000-step default, paper masks | Closest stated protocol, but multiple incompatible APIs and data/label bugs remain |

The [older-to-current diff](https://github.com/li-jiayu-ljy/tabtreeformer/compare/cccaee0d2e05...c080cf03a72a) changes only README/evaluation and two model lines; the 30-step logic is not a documented smoke toggle. The [current-to-latest diff](https://github.com/li-jiayu-ljy/tabtreeformer/compare/c080cf03a72a...8c4933482dd8) changes **only `tabtreeformer/model.py`**, leaving older `data.py` and `dsml.py`. This explains the broken interfaces; the final May 2025 `Update imports` commit changes import statements only, not those interfaces.

## Actual fixed Train / LightGBM input audit

Only `data/processed/default_credit/train.csv` and `data/model_inputs/default_credit/tabtreeformer/train.csv` were read. The latter is a reversible string-tag serialization of the same 24,300 Train rows; no Validation or External Test was read. `ID` is removed. Target is `default payment next month` (original index 23). There are 14 numerical and 9 categorical *features*.

Original CSV columns: `0 LIMIT_BAL, 1 SEX, 2 EDUCATION, 3 MARRIAGE, 4 AGE, 5 PAY_0, 6 PAY_2, 7 PAY_3, 8 PAY_4, 9 PAY_5, 10 PAY_6, 11 BILL_AMT1, 12 BILL_AMT2, 13 BILL_AMT3, 14 BILL_AMT4, 15 BILL_AMT5, 16 BILL_AMT6, 17 PAY_AMT1, 18 PAY_AMT2, 19 PAY_AMT3, 20 PAY_AMT4, 21 PAY_AMT5, 22 PAY_AMT6, 23 default payment next month`. After target removal, the other 23 original-order feature names remain. Official `Dataset.transformed` reorders them to **categorical first, then numerical**, so `X.shape=(24300,23)`.

| Actual X index | Column | Type | Passed as categorical by official `dsml.py`? |
|---:|---|---|---|
| 0 | SEX | categorical | no |
| 1 | EDUCATION | categorical | yes |
| 2 | MARRIAGE | categorical | yes |
| 3 | PAY_0 | categorical | yes |
| 4 | PAY_2 | categorical | no |
| 5 | PAY_3 | categorical | yes |
| 6 | PAY_4 | categorical | yes |
| 7 | PAY_5 | categorical | yes |
| 8 | PAY_6 | categorical | yes |
| 9 | LIMIT_BAL | numerical | **yes, wrong** |
| 10 | AGE | numerical | **yes, wrong** |
| 11–22 | BILL_AMT1–6, PAY_AMT1–6 | numerical | no |
| 23 | **out of range** | none | **yes, wrong; original target index** |

`dsml.py` currently passes `[1,2,3,5,6,7,8,9,10,23]`. Correct *X-relative* positions are `[0,1,2,3,4,5,6,7,8]`. A name-based mapping is preferable only if fitting a named DataFrame and the scikit-learn/LightGBM API accepts those names consistently through the official CV; here `X` is a NumPy array, so X-relative integer indices are the minimally compatible fix. The target should never appear in `categorical_feature`.

PAY_0, PAY_2, PAY_3 and PAY_4 contain raw integers `-2,-1,0,...,8`; PAY_5 and PAY_6 contain `-2,-1,0,2,...,8`. The reversible adapter stores values such as `PAY_4=-2` as strings; the official `OrdinalEncoder` then maps each categorical feature to nonnegative float IDs. Observed minima/maxima immediately before tree fitting: SEX 0–1, EDUCATION 0–6, MARRIAGE 0–3, PAY_0/2/3/4 0–10, PAY_5/6 0–9. Thus the *current adapter path* avoids negative categorical IDs; loading the raw numeric CSV directly would also cause the heuristic to infer PAY_0–PAY_4 (11 unique values) as numerical, violating the common schema. The adapter is reversible and no values/rows are changed.

## Additional blockers in latest official code

Static inspection of the exact latest `model.py` and unchanged official `data.py`/`dsml.py` gives the following sequential failures, beyond the single import and index issue:

1. `model.py:14` imports `create_model`, absent from `dsml.py`; import fails before training. In previous `9143b27`, that name is *used* but not imported, so execution later fails.
2. `model.py:426` calls `Dataset(..., n_bins=...)`; `data.py:14` constructor accepts only `(data,target,ttype)`.
3. `model.py:312` passes `soft`, `sigma`, `min_weight` to its `Trainer`; its constructor forwards them to Hugging Face `Trainer`, which does not implement these paper-specific keyword arguments. Paper's ordinal loss/embedding pathway consequently is not verified.
4. `model.py:268,273` slices leaf rows with `shape[-1]//2` (number of trees/2), while dataset halves use `shape[0]//2` (number of records/2). This corrupts the split-specific collator's leaf dimensions/context.
5. Sampling calls `CausalInferenceDataCollator(..., provide_tree=...)` and `_DataLogitsProcessor(..., tree_mask_ratio=...)`, but unchanged `data.py` constructors do not accept these arguments.
6. The latest `DataEmbedding` is saved through a generic `AutoModelForCausalLM.from_pretrained` path for two model copies. Whether custom embedding weights reload exactly is unverified and needs a round-trip checkpoint test.
7. Latest `sample(..., temperature=1.0)` exposes one scalar; final paper Appendix A.4.5 specifies categorical temperature 2.0 and numerical temperature 1.0. No per-token temperature path is visible in the public code. A workaround would alter inference logic, not merely fix a typo.

These are *source/static* findings. We did not claim to have executed the latest commit end-to-end. Resolving all of them would need synchronized changes across model, data, loss/Trainer and generation; this exceeds the specifically allowed A–D minimal bugfixes. An isolated worktree and `patch.diff` were **not** created because no safe, validated *minimal* patch exists yet. The original source was not edited.

## Existing test and gate

The previous `smoke/smoke_result.json` is `COMPONENT_SMOKE_PASS`: a diagnostic 10-tree LightGBM **bypassed** official 50-trial fitting, then official components built tokens and produced 100 rows. It is not proof of official end-to-end 50-trial → masked two-model → 100-row generation. The latest official commit cannot import unchanged. Therefore no new official full-data smoke, no final full training, and no generation/evaluation were started in this audit. No GPU was allocated to this audit; GPU ID/PID/training ETA are not applicable.

To move from C to B, obtain a synchronized author release or explicitly authorize a separately versioned, reviewed multi-file paper-aligned implementation. Required proof: import, 50-trial/3-fold LightGBM with correct indices, both half-models and cross-validation/early stopping, quantile embedding/loss checkpoint round trip, paper mask ratios and per-type temperatures, then full-data smoke including 100 valid rows. Only after that gate should final training start on one free GPU. Keep the same fixed Train membership and exclude External Test throughout.
