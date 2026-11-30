"""EXP-164 pre-registered summary (reads saved outputs only; protocol.json['verdict']).

Cells (5 runs each): PTMIX = EXP-164, PT32 = EXP-149, PT16 = EXP-155 b16, AMIX = EXP-161, MIX = EXP-160.
Q1  main: AMIX_UNIF vs PTMIX_UNIF (21 cells);  Q1b MIX_UNIF vs PTMIX_UNIF;  MID references
Q2  PTMIX_UNIF vs PT32_UNIF (and MID);  Q3 PTMIX_UNIF vs PT16_UNIF
Reported separately: numeric x numeric 2-way measurements and 1-way re-measurement rounds per run, wsd1 AMIX - PTMIX,
PrivTree bins per column. Independent bootstrap 95% (10000 draws, seed 164000).
--self-test substitutes EXP-149 for PTMIX: every PTMIX - PT32 difference must be 0.
"""
import argparse
import json
import numpy as np
import pandas as pd
import exp164_common as K

C = K.patch()
import exp149_summary as S  # noqa: E402
import exp164_setup as U  # noqa: E402
import exp156_pair_diagnosis as D  # noqa: E402

RUNS = dict(AMIX=lambda d, r: U.E161 / 'runs' / d / 'AUTOLATE' / f'rep{r}', MIX=lambda d, r: U.E160 / 'runs' / d / 'COVLATE' / f'rep{r}')


def numeric(ds):
    s = D.schema(ds); return {c for c in s['columns'] if s['fields'][c]['type'] != 'cat'}


def rounds_of(run, ds):
    num = numeric(ds); rounds = [tuple(r['clique']) for r in C.read(run / 'round_audit.json')]
    late = [tuple(r['clique']) for r in C.read(run / 'late_measurements.json')] if (run / 'late_measurements.json').exists() else []
    return dict(rounds=len(rounds), one_way_rounds=sum(len(c) == 1 for c in rounds), nn_total=sum(len(c) == 2 and set(c) <= num for c in rounds + late))


def boot(x, y, rng, draws=10000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(draws)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(diff=float(x.mean() - y.mean()), lo=float(lo), hi=float(hi), above0=bool(lo > 0), below0=bool(hi < 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--self-test', action='store_true'); a = ap.parse_args()
    out = C.RESULT / ('tests/summary_selftest' if a.self_test else 'summary'); out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(164000); root = K.E149 if a.self_test else C.RESULT
    cells = dict(U.CONTROLS, PTMIX_UNIF=lambda d, r: root / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
                 PTMIX_MID=lambda d, r: root / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json')
    rows, mech, bins = [], [], []
    for ds in C.DATASETS:
        for label, fp in cells.items():
            for r in range(5):
                flat = C.read(fp(ds, r)); rows.append(dict(dataset=ds, cell=label, rep=r, **{k: flat.get(k) for k in S.KEYS}))
        for r in range(5):
            for arm, rd in RUNS.items(): mech.append(dict(dataset=ds, arm=arm, rep=r, **rounds_of(rd(ds, r), ds)))
            run = root / 'runs' / ds / 'PT_UNIF' / f'rep{r}'
            if not a.self_test: mech.append(dict(dataset=ds, arm='PTMIX', rep=r, **rounds_of(run, ds)))
            for c, n in C.read(run / 'run_metadata.json')['bins'].items(): bins.append(dict(dataset=ds, rep=r, column=c, bins=n))
    df, mech, bins = pd.DataFrame(rows), pd.DataFrame(mech), pd.DataFrame(bins)
    df.to_csv(out / 'per_run.csv', index=False); mech.to_csv(out / 'mechanism.csv', index=False); bins.to_csv(out / 'privtree_bins.csv', index=False)
    df.groupby(['dataset', 'cell'])[S.KEYS].agg(['mean', 'std']).to_csv(out / 'mean_sd.csv')
    get = lambda ds, cell, k: df[(df.dataset == ds) & (df.cell == cell)].sort_values('rep')[k].tolist()
    keys = lambda ds: ('xgb_rmse' if ds == 'california_housing' else 'xgb_cn', 'wsd3', 'spear')
    comp = {}
    for name, x, y in (('Q1 AMIX_UNIF vs PTMIX_UNIF', 'AMIX_UNIF', 'PTMIX_UNIF'), ('Q1ref AMIX_MID vs PTMIX_MID', 'AMIX_MID', 'PTMIX_MID'),
                       ('Q1b MIX_UNIF vs PTMIX_UNIF', 'MIX_UNIF', 'PTMIX_UNIF'), ('Q1bref MIX_MID vs PTMIX_MID', 'MIX_MID', 'PTMIX_MID'),
                       ('Q2 PTMIX_UNIF vs PT32_UNIF', 'PTMIX_UNIF', 'PT32_UNIF'), ('Q2ref PTMIX_MID vs PT32_MID', 'PTMIX_MID', 'PT32_MID'),
                       ('Q3 PTMIX_UNIF vs PT16_UNIF', 'PTMIX_UNIF', 'PT16_UNIF')):
        cs = {f'{ds}|{k}': S.cell(get(ds, x, k), get(ds, y, k), k, rng) for ds in C.DATASETS for k in keys(ds)}
        comp[name] = dict(S.verdict(list(cs.values())), cells=cs)
    wsd1 = {ds: boot(get(ds, 'AMIX_UNIF', 'wsd1'), get(ds, 'PTMIX_UNIF', 'wsd1'), rng) for ds in C.DATASETS}
    q1 = comp['Q1 AMIX_UNIF vs PTMIX_UNIF']['label']; q2 = comp['Q2 PTMIX_UNIF vs PT32_UNIF']['label']
    statement = dict(Q1_label=q1, Q1b_label=comp['Q1b MIX_UNIF vs PTMIX_UNIF']['label'], Q2_label=q2,
        Q1_statement={'R1': 'representation contributes', 'R3': 'PrivTree binning is better under the same relation measurement',
                      'R2': 'no evidence that our representation matters; claim limited to the relation measurement'}[q1],
        Q2_statement={'R1': 'our relation measurement also improves PrivTree binning', 'R3': 'our relation measurement hurts PrivTree binning',
                      'R2': 'no clear transfer of the relation measurement to PrivTree binning'}[q2])
    res = dict(statement=statement, labels={k: v['label'] for k, v in comp.items()}, comparisons=comp, wsd1_amix_minus_ptmix_unif=wsd1,
               mechanism_mean=mech.groupby(['dataset', 'arm'])[['rounds', 'one_way_rounds', 'nn_total']].mean().round(2).reset_index().to_dict('records'),
               privtree_bins_mean=bins.groupby(['dataset', 'column'])['bins'].mean().round(1).reset_index().to_dict('records'),
               self_test=a.self_test, created_kst=C.now(), rules=C.read(C.PROTOCOL)['verdict'],
               wording='rules fixed before any private run; labels are not significance claims; all 5 runs of every cell')
    C.save(out / 'verdict.json', res)
    print(json.dumps(dict(statement=statement, labels={k: f"{v['better']}/{v['worse']}/{v['indistinct']} {v['label']}" for k, v in comp.items()}), ensure_ascii=False, indent=1))
    if a.self_test:
        zero = all(abs(v['diff']) < 1e-12 for k in ('Q2 PTMIX_UNIF vs PT32_UNIF', 'Q2ref PTMIX_MID vs PT32_MID') for v in comp[k]['cells'].values())
        none = all(comp[k]['better'] == 0 and comp[k]['worse'] == 0 for k in ('Q2 PTMIX_UNIF vs PT32_UNIF', 'Q2ref PTMIX_MID vs PT32_MID'))
        ok = bool(zero and none and q2 == 'R2')
        C.save(C.RESULT / 'tests/summary_selftest.json', dict(passed=ok, zero_differences=bool(zero), self_comparison_indistinct=bool(none), finished_kst=C.now()))
        assert ok


if __name__ == '__main__':
    main()
