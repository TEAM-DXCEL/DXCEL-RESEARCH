"""EXP-168 pre-registered summary (reads saved outputs and Holdout only; protocol.json['verdict']).

Cells (5 runs each): ATOM = EXP-168, PTRES = EXP-165, AMIX = EXP-161, PT32 = EXP-149.
Q1 main: ATOM_UNIF vs PTRES_UNIF (21 cells), reference MID.  Q2: ATOM_UNIF vs AMIX_UNIF.  Q3: ATOM_UNIF vs PT32_UNIF.
Monitoring: special-value share error per dataset, wsd1, per-column 1-way Wasserstein / range, kept codes, decoding collisions.
Independent bootstrap 95% (10000 draws, seed 168000).
--self-test substitutes EXP-165 for ATOM: every ATOM - PTRES difference must be 0 and the decision "keep PTRES".
"""
import argparse
import json
import numpy as np
import pandas as pd
import exp168_common as K

C = K.patch()
import exp149_summary as S  # noqa: E402
import exp168_setup as U  # noqa: E402
import exp168_atoms as X  # noqa: E402


def boot(x, y, rng, draws=10000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(draws)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(diff=float(x.mean() - y.mean()), lo=float(lo), hi=float(hi), above0=bool(lo > 0), below0=bool(hi < 0))


def columns(ds):
    """PrivTree columns with at least one special code (public schema; the same for every run)."""
    schema = C.read(C.folder(ds) / 'schema.json'); cols = C.read(K.E165 / 'releases' / ds / 'rep0' / 'release.json')['eligible']
    mine = C.RESULT / 'releases' / ds / 'rep0' / 'release.json'
    assert not mine.exists() or C.read(mine)['eligible'] == cols
    return schema, [(c, X.special_codes(schema['fields'][c])) for c in cols if X.special_codes(schema['fields'][c])]


def column_rows(ds, arm, rep, path, hold, schema, cols):
    from scipy.stats import wasserstein_distance
    syn = pd.read_csv(path, usecols=[c for c, _ in cols]); out = []
    for c, codes in cols:
        f = schema['fields'][c]; s, h = syn[c].to_numpy(float), hold[c].to_numpy(float)
        out.append(dict(dataset=ds, arm=arm, rep=rep, column=c, codes=codes, share_holdout=float(np.isin(h, codes).mean()),
                        share_synthetic=float(np.isin(s, codes).mean()), wd1_over_range=float(wasserstein_distance(s, h) / (f['max'] - f['min']))))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--self-test', action='store_true'); a = ap.parse_args()
    out = C.RESULT / ('tests/summary_selftest' if a.self_test else 'summary'); out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(168000); root = K.E165 if a.self_test else C.RESULT
    cells = dict(U.CONTROLS, ATOM_UNIF=lambda d, r: root / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
                 ATOM_MID=lambda d, r: root / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json')
    rows, cols_rows, runs = [], [], []
    for ds in C.DATASETS:
        for label, fp in cells.items():
            for r in range(5):
                flat = C.read(fp(ds, r)); rows.append(dict(dataset=ds, cell=label, rep=r, **{k: flat.get(k) for k in S.KEYS}))
        schema, cols = columns(ds)
        hold = pd.read_csv(C.folder(ds) / 'holdout.csv', usecols=[c for c, _ in cols])
        for r in range(5):
            for arm, base in (('ATOM', root), ('PTRES', K.E165)):
                cols_rows += column_rows(ds, arm, r, base / 'runs' / ds / 'PT_UNIF' / f'rep{r}' / 'synthetic.csv', hold, schema, cols)
            if not a.self_test:
                rel = C.read(C.RESULT / 'releases' / ds / f'rep{r}' / 'release.json'); integ = C.read(C.RESULT / 'runs' / ds / 'PT_UNIF' / f'rep{r}' / 'integrity.json')
                runs.append(dict(dataset=ds, rep=r, kept=json.dumps(rel['atoms']), kept_cells=sum(len(v) for v in rel['atoms'].values()),
                                 candidates=rel['atom_selection']['candidates'], threshold=rel['atom_selection']['threshold'],
                                 mean_bins=float(np.mean([v['n_bins'] for v in rel['columns'].values()])),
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
    for name, x, y in (('Q1 ATOM_UNIF vs PTRES_UNIF', 'ATOM_UNIF', 'PTRES_UNIF'), ('Q1ref ATOM_MID vs PTRES_MID', 'ATOM_MID', 'PTRES_MID'),
                       ('Q2 ATOM_UNIF vs AMIX_UNIF', 'ATOM_UNIF', 'AMIX_UNIF'), ('Q3 ATOM_UNIF vs PT32_UNIF', 'ATOM_UNIF', 'PT32_UNIF')):
        cs = {f'{ds}|{k}': S.cell(get(ds, x, k), get(ds, y, k), k, rng) for ds in C.DATASETS for k in keys(ds)}
        comp[name] = dict(S.verdict(list(cs.values())), cells=cs)
    mon = dict(special_share_error={ds: boot(share(ds, 'ATOM'), share(ds, 'PTRES'), rng) for ds in C.DATASETS},
               wsd1_unif={ds: boot(get(ds, 'ATOM_UNIF', 'wsd1'), get(ds, 'PTRES_UNIF', 'wsd1'), rng) for ds in C.DATASETS})
    q1 = comp['Q1 ATOM_UNIF vs PTRES_UNIF']; se = mon['special_share_error']
    share_better = [ds for ds in C.DATASETS if se[ds]['below0']]; share_worse = [ds for ds in C.DATASETS if se[ds]['above0']]
    adopt = q1['label'] == 'R1' or (q1['worse'] == 0 and share_better and not share_worse)
    statement = dict(Q1_label=q1['label'], Q1_counts=f"{q1['better']}/{q1['worse']}/{q1['indistinct']}", decision='adopt' if adopt else 'keep PTRES',
                     share_error_better=share_better, share_error_worse=share_worse,
                     wsd1_better=[ds for ds in C.DATASETS if mon['wsd1_unif'][ds]['below0']], wsd1_worse=[ds for ds in C.DATASETS if mon['wsd1_unif'][ds]['above0']])
    res = dict(statement=statement, labels={k: v['label'] for k, v in comp.items()}, comparisons=comp, monitoring=mon,
               self_test=a.self_test, created_kst=C.now(), rules=C.read(C.PROTOCOL)['verdict'],
               wording='rules fixed before any private run; labels are not significance claims; all 5 runs of every cell')
    C.save(out / 'verdict.json', res)
    print(json.dumps(dict(statement=statement, labels={k: f"{v['better']}/{v['worse']}/{v['indistinct']} {v['label']}" for k, v in comp.items()}), ensure_ascii=False, indent=1))
    if a.self_test:
        zero = all(abs(v['diff']) < 1e-12 for k in ('Q1 ATOM_UNIF vs PTRES_UNIF', 'Q1ref ATOM_MID vs PTRES_MID') for v in comp[k]['cells'].values())
        zero = zero and all(abs(v[ds]['diff']) < 1e-12 for v in mon.values() for ds in C.DATASETS)
        ok = bool(zero and q1['better'] == 0 and statement['decision'] == 'keep PTRES')
        C.save(C.RESULT / 'tests/summary_selftest.json', dict(passed=ok, zero_differences=bool(zero), decision=statement['decision'], finished_kst=C.now()))
        assert ok


if __name__ == '__main__':
    main()
