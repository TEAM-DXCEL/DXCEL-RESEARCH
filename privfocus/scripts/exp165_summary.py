"""EXP-165 pre-registered summary (reads saved outputs only; protocol.json['verdict']).

Cells (5 runs each): PTRES = EXP-165, PTMIX = EXP-164, PT32 = EXP-149, PT16 = EXP-155 b16, AMIX = EXP-161.
P3  main: PTRES_UNIF vs PTMIX_UNIF (21 cells); reference MID.   P4: PTRES_UNIF vs PT32_UNIF, PT16_UNIF, AMIX_UNIF
Monitoring: wsd1 difference, 1-way re-measurement rounds, numeric x numeric measurements, level shares, mean level in the
first vs second half of the AIM rounds. Independent bootstrap 95% (10000 draws, seed 165000).
--self-test substitutes EXP-164 for PTRES: every PTRES - PTMIX difference must be 0.
"""
import argparse
import json
import numpy as np
import pandas as pd
import exp165_common as K

C = K.patch()
import exp149_summary as S  # noqa: E402
import exp165_setup as U  # noqa: E402
import exp156_pair_diagnosis as D  # noqa: E402


def numeric(ds):
    s = D.schema(ds); return {c for c in s['columns'] if s['fields'][c]['type'] != 'cat'}


def mechanism(run, ds):
    num = numeric(ds); ra = C.read(run / 'round_audit.json'); late = C.read(run / 'late_measurements.json') if (run / 'late_measurements.json').exists() else []
    nn = [r for r in ra if len(r['clique']) == 2 and set(r['clique']) <= num]
    out = dict(rounds=len(ra), one_way_rounds=sum(len(r['clique']) == 1 for r in ra),
               nn_total=len(nn) + sum(len(r['clique']) == 2 and set(r['clique']) <= num for r in late), nn_distinct=len({tuple(sorted(r['clique'])) for r in nn}))
    lv = [r.get('level') for r in nn if r.get('level') is not None]
    if lv:
        out.update({f'share_L{L}': float(np.mean([x == L for x in lv])) for L in K.LEVELS})
        idx = [i for i, r in enumerate(ra) if r in nn and r.get('level') is not None]; half = len(ra) / 2
        first, second = [ra[i]['level'] for i in idx if i < half], [ra[i]['level'] for i in idx if i >= half]
        out.update(level_first_half=float(np.mean(first)) if first else None, level_second_half=float(np.mean(second)) if second else None)
    return out


def boot(x, y, rng, draws=10000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(draws)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(diff=float(x.mean() - y.mean()), lo=float(lo), hi=float(hi), above0=bool(lo > 0), below0=bool(hi < 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--self-test', action='store_true'); a = ap.parse_args()
    out = C.RESULT / ('tests/summary_selftest' if a.self_test else 'summary'); out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(165000); root = K.E164 if a.self_test else C.RESULT
    cells = dict(U.CONTROLS, PTRES_UNIF=lambda d, r: root / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
                 PTRES_MID=lambda d, r: root / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json')
    rows, mech = [], []
    for ds in C.DATASETS:
        for label, fp in cells.items():
            for r in range(5):
                flat = C.read(fp(ds, r)); rows.append(dict(dataset=ds, cell=label, rep=r, **{k: flat.get(k) for k in S.KEYS}))
        for r in range(5):
            for arm, base in (('PTRES', root), ('PTMIX', K.E164)):
                mech.append(dict(dataset=ds, arm=arm, rep=r, **mechanism(base / 'runs' / ds / 'PT_UNIF' / f'rep{r}', ds)))
    df, mech = pd.DataFrame(rows), pd.DataFrame(mech)
    df.to_csv(out / 'per_run.csv', index=False); mech.to_csv(out / 'mechanism.csv', index=False)
    df.groupby(['dataset', 'cell'])[S.KEYS].agg(['mean', 'std']).to_csv(out / 'mean_sd.csv')
    get = lambda ds, cell, k: df[(df.dataset == ds) & (df.cell == cell)].sort_values('rep')[k].tolist()
    mget = lambda ds, arm, k: mech[(mech.dataset == ds) & (mech.arm == arm)].sort_values('rep')[k].tolist()
    keys = lambda ds: ('xgb_rmse' if ds == 'california_housing' else 'xgb_cn', 'wsd3', 'spear')
    comp = {}
    for name, x, y in (('P3 PTRES_UNIF vs PTMIX_UNIF', 'PTRES_UNIF', 'PTMIX_UNIF'), ('P3ref PTRES_MID vs PTMIX_MID', 'PTRES_MID', 'PTMIX_MID'),
                       ('P4 PTRES_UNIF vs PT32_UNIF', 'PTRES_UNIF', 'PT32_UNIF'), ('P4 PTRES_UNIF vs PT16_UNIF', 'PTRES_UNIF', 'PT16_UNIF'),
                       ('P4 PTRES_UNIF vs AMIX_UNIF', 'PTRES_UNIF', 'AMIX_UNIF')):
        cs = {f'{ds}|{k}': S.cell(get(ds, x, k), get(ds, y, k), k, rng) for ds in C.DATASETS for k in keys(ds)}
        comp[name] = dict(S.verdict(list(cs.values())), cells=cs)
    mon = dict(wsd1_unif={ds: boot(get(ds, 'PTRES_UNIF', 'wsd1'), get(ds, 'PTMIX_UNIF', 'wsd1'), rng) for ds in C.DATASETS},
               one_way_rounds={ds: boot(mget(ds, 'PTRES', 'one_way_rounds'), mget(ds, 'PTMIX', 'one_way_rounds'), rng) for ds in C.DATASETS},
               nn_total={ds: boot(mget(ds, 'PTRES', 'nn_total'), mget(ds, 'PTMIX', 'nn_total'), rng) for ds in C.DATASETS},
               nn_distinct={ds: boot(mget(ds, 'PTRES', 'nn_distinct'), mget(ds, 'PTMIX', 'nn_distinct'), rng) for ds in C.DATASETS})
    lcols = [c for c in mech.columns if c.startswith('share_L') or c.startswith('level_')]
    levels = mech[mech.arm == 'PTRES'].groupby('dataset')[lcols].mean().round(3).reset_index().to_dict('records') if lcols else []
    main_label = comp['P3 PTRES_UNIF vs PTMIX_UNIF']['label']
    statement = dict(P3_main_label=main_label, decision='effective' if main_label == 'R1' else 'not effective' if main_label == 'R3' else 'inconclusive (keep the EXP-164 rule)',
                     wsd1_better=[ds for ds in C.DATASETS if mon['wsd1_unif'][ds]['below0']], wsd1_worse=[ds for ds in C.DATASETS if mon['wsd1_unif'][ds]['above0']])
    res = dict(statement=statement, labels={k: v['label'] for k, v in comp.items()}, comparisons=comp, monitoring=mon, level_usage=levels,
               self_test=a.self_test, created_kst=C.now(), rules=C.read(C.PROTOCOL)['verdict'],
               wording='rules fixed before any private run; labels are not significance claims; all 5 runs of every cell')
    C.save(out / 'verdict.json', res)
    print(json.dumps(dict(statement=statement, labels={k: f"{v['better']}/{v['worse']}/{v['indistinct']} {v['label']}" for k, v in comp.items()}, level_usage=levels), ensure_ascii=False, indent=1))
    if a.self_test:
        zero = all(abs(v['diff']) < 1e-12 for k in ('P3 PTRES_UNIF vs PTMIX_UNIF', 'P3ref PTRES_MID vs PTMIX_MID') for v in comp[k]['cells'].values())
        zero = zero and all(abs(v[ds]['diff']) < 1e-12 for v in mon.values() for ds in C.DATASETS)
        ok = bool(zero and comp['P3 PTRES_UNIF vs PTMIX_UNIF']['better'] == 0 and statement['decision'].startswith('inconclusive'))
        C.save(C.RESULT / 'tests/summary_selftest.json', dict(passed=ok, zero_differences=bool(zero), finished_kst=C.now()))
        assert ok


if __name__ == '__main__':
    main()
