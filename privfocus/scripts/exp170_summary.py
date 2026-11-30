"""EXP-170 pre-registered summary (reads saved outputs and Holdout only; protocol.json['verdict']).

Cells (5 runs each): FULL = EXP-170, PTRES = EXP-165, ATOM = EXP-168, AMIX = EXP-161, PT32 = EXP-149.
Q1 main: FULL_UNIF vs PTRES_UNIF (21 cells), reference MID.  Q2: FULL vs ATOM.  Q3: FULL vs AMIX.  Q4: FULL vs PT32.
Monitoring: special-value share error (FULL - PTRES, FULL - ATOM), wsd1, per-column 1-way Wasserstein / range, kept codes,
PrivTree bins, merged code-only bins, decoding collisions. Independent bootstrap 95% (10000 draws, seed 170000).
--self-test substitutes EXP-165 for FULL: every FULL - PTRES difference must be 0 and the decision "keep PTRES".
"""
import argparse
import json
import numpy as np
import pandas as pd
import exp170_common as K

C = K.patch()
import exp149_summary as S  # noqa: E402
import exp170_setup as U  # noqa: E402
import exp168_summary as Y  # noqa: E402  (boot, columns, column_rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--self-test', action='store_true'); a = ap.parse_args()
    out = C.RESULT / ('tests/summary_selftest' if a.self_test else 'summary'); out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(170000); root = K.E165 if a.self_test else C.RESULT
    cells = dict(U.CONTROLS, FULL_UNIF=lambda d, r: root / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
                 FULL_MID=lambda d, r: root / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json')
    rows, cols_rows, runs = [], [], []
    for ds in C.DATASETS:
        for label, fp in cells.items():
            for r in range(5):
                flat = C.read(fp(ds, r)); rows.append(dict(dataset=ds, cell=label, rep=r, **{k: flat.get(k) for k in S.KEYS}))
        schema, cols = Y.columns(ds)
        hold = pd.read_csv(C.folder(ds) / 'holdout.csv', usecols=[c for c, _ in cols])
        for r in range(5):
            for arm, base in (('FULL', root), ('PTRES', K.E165), ('ATOM', K.E168)):
                cols_rows += Y.column_rows(ds, arm, r, base / 'runs' / ds / 'PT_UNIF' / f'rep{r}' / 'synthetic.csv', hold, schema, cols)
            if not a.self_test:
                rel = C.read(C.RESULT / 'releases' / ds / f'rep{r}' / 'release.json'); integ = C.read(C.RESULT / 'runs' / ds / 'PT_UNIF' / f'rep{r}' / 'integrity.json')
                r168 = C.read(K.E168 / 'releases' / ds / f'rep{r}' / 'release.json'); r165 = C.read(K.E165 / 'releases' / ds / f'rep{r}' / 'release.json')
                runs.append(dict(dataset=ds, rep=r, kept=json.dumps(rel['atoms']), kept_cells=sum(len(v) for v in rel['atoms'].values()),
                                 mean_bins=float(np.mean([v['n_bins'] for v in rel['columns'].values()])),
                                 mean_bins_atom168=float(np.mean([v['n_bins'] for v in r168['columns'].values()])),
                                 mean_bins_ptres=float(np.mean([v['n_bins'] for v in r165['columns'].values()])),
                                 merged=sum(v['code_only_bins_merged'] for v in rel['columns'].values()),
                                 collisions_moved=sum(v['collisions_moved'] for v in integ['special_cells'].values()),
                                 collisions_left=sum(v['collisions_left'] for v in integ['special_cells'].values())))
    df, cdf = pd.DataFrame(rows), pd.DataFrame(cols_rows); cdf['share_error'] = (cdf.share_synthetic - cdf.share_holdout).abs()
    df.to_csv(out / 'per_run.csv', index=False); cdf.to_csv(out / 'columns.csv', index=False); pd.DataFrame(runs).to_csv(out / 'special_cells.csv', index=False)
    df.groupby(['dataset', 'cell'])[S.KEYS].agg(['mean', 'std']).to_csv(out / 'mean_sd.csv')
    cdf.groupby(['dataset', 'column', 'arm'])[['share_holdout', 'share_synthetic', 'share_error', 'wd1_over_range']].mean().round(4).to_csv(out / 'columns_mean.csv')
    get = lambda ds, cell, k: df[(df.dataset == ds) & (df.cell == cell)].sort_values('rep')[k].tolist()
    share = lambda ds, arm: cdf[(cdf.dataset == ds) & (cdf.arm == arm)].groupby('rep').share_error.mean().sort_index().tolist()
    keys = lambda ds: ('xgb_rmse' if ds == 'california_housing' else 'xgb_cn', 'wsd3', 'spear')
    comp = {}
    for name, x, y in (('Q1 FULL_UNIF vs PTRES_UNIF', 'FULL_UNIF', 'PTRES_UNIF'), ('Q1ref FULL_MID vs PTRES_MID', 'FULL_MID', 'PTRES_MID'),
                       ('Q2 FULL_UNIF vs ATOM_UNIF', 'FULL_UNIF', 'ATOM_UNIF'), ('Q3 FULL_UNIF vs AMIX_UNIF', 'FULL_UNIF', 'AMIX_UNIF'),
                       ('Q4 FULL_UNIF vs PT32_UNIF', 'FULL_UNIF', 'PT32_UNIF')):
        cs = {f'{ds}|{k}': S.cell(get(ds, x, k), get(ds, y, k), k, rng) for ds in C.DATASETS for k in keys(ds)}
        comp[name] = dict(S.verdict(list(cs.values())), cells=cs)
    mon = dict(special_share_error_vs_PTRES={ds: Y.boot(share(ds, 'FULL'), share(ds, 'PTRES'), rng) for ds in C.DATASETS},
               special_share_error_vs_ATOM={ds: Y.boot(share(ds, 'FULL'), share(ds, 'ATOM'), rng) for ds in C.DATASETS},
               wsd1_vs_PTRES={ds: Y.boot(get(ds, 'FULL_UNIF', 'wsd1'), get(ds, 'PTRES_UNIF', 'wsd1'), rng) for ds in C.DATASETS},
               wsd1_vs_ATOM={ds: Y.boot(get(ds, 'FULL_UNIF', 'wsd1'), get(ds, 'ATOM_UNIF', 'wsd1'), rng) for ds in C.DATASETS})
    q1 = comp['Q1 FULL_UNIF vs PTRES_UNIF']; se = mon['special_share_error_vs_PTRES']
    share_better = [ds for ds in C.DATASETS if se[ds]['below0']]; share_worse = [ds for ds in C.DATASETS if se[ds]['above0']]
    adopt = q1['label'] == 'R1' or (q1['worse'] == 0 and share_better and not share_worse)
    statement = dict(Q1_label=q1['label'], Q1_counts=f"{q1['better']}/{q1['worse']}/{q1['indistinct']}", decision='adopt' if adopt else 'keep PTRES',
                     share_error_better=share_better, share_error_worse=share_worse,
                     wsd1_better_vs_PTRES=[ds for ds in C.DATASETS if mon['wsd1_vs_PTRES'][ds]['below0']],
                     wsd1_worse_vs_PTRES=[ds for ds in C.DATASETS if mon['wsd1_vs_PTRES'][ds]['above0']])
    res = dict(statement=statement, labels={k: v['label'] for k, v in comp.items()}, comparisons=comp, monitoring=mon,
               self_test=a.self_test, created_kst=C.now(), rules=C.read(C.PROTOCOL)['verdict'],
               wording='rules fixed before any private run; labels are not significance claims; all 5 runs of every cell')
    C.save(out / 'verdict.json', res)
    print(json.dumps(dict(statement=statement, labels={k: f"{v['better']}/{v['worse']}/{v['indistinct']} {v['label']}" for k, v in comp.items()}), ensure_ascii=False, indent=1))
    if a.self_test:
        zero = all(abs(v['diff']) < 1e-12 for k in ('Q1 FULL_UNIF vs PTRES_UNIF', 'Q1ref FULL_MID vs PTRES_MID') for v in comp[k]['cells'].values())
        zero = zero and all(abs(v[ds]['diff']) < 1e-12 for k in ('special_share_error_vs_PTRES', 'wsd1_vs_PTRES') for v in [mon[k]] for ds in C.DATASETS)
        ok = bool(zero and q1['better'] == 0 and statement['decision'] == 'keep PTRES')
        C.save(C.RESULT / 'tests/summary_selftest.json', dict(passed=ok, zero_differences=bool(zero), decision=statement['decision'], finished_kst=C.now()))
        assert ok


if __name__ == '__main__':
    main()
