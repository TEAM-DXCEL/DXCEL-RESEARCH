"""EXP-149 pre-registered summary (reads saved evaluations only).

Cells: PT_UNIF, PT_MID (EXP-149, 5 reps), C0 = EXP-124 BASE (5 reps), AIM_PAPER = the result-table AIM column (3 reps).
Primary verdict (protocol.verdict): C0 vs PT_UNIF on 7 datasets x {XGB (PR-AUC, Housing RMSE), wsd3, spear}; independent
bootstrap 95% interval (10000 draws, seed 149000) of mean(C0) - mean(PT_UNIF), oriented so that "better" follows each metric's
direction. Secondary: PT_UNIF vs AIM_PAPER (same rule), PT_MID - PT_UNIF paired. All reps, no combined score.
Usage: exp149_summary.py --out DIR | --self-test (PT_UNIF and PT_MID read C0 outputs: every C0-PT difference must be 0, verdict R2)
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import exp149_common as C

KEYS = ['xgb_cn', 'rf_cn', 'xgb_rmse', 'rf_rmse', 'wsd1', 'wsd3', 'spear', 'mia_cn_max', 'mia_full_max']
LOWER = {'xgb_rmse', 'rf_rmse', 'wsd1', 'wsd3', 'spear'}
E124 = C.ROOT / 'results/exp124_slaim_auto_relations'
SELF = {}


def c0(ds):
    rows = []
    for r in range(5):
        f = C.read(E124 / 'evaluation' / ds / 'BASE' / f'rep{r}' / 'flat_metrics.json'); rows.append(dict({k: f.get(k) for k in KEYS}, rep=r))
    return rows


def aim_paper(ds):
    if ds in ('adult', 'default_credit'):
        vals = {}
        for r in csv.DictReader(open(C.ROOT / 'results/exp104_v3_paper_aligned/summary/by_setting.csv')):
            if r['label'] == 'AIM (paper_aligned)' and r['dataset'] == ds and r['metric'] in KEYS: vals[r['metric']] = json.loads(r['values'])
        n = len(vals['wsd3']); return [dict({k: (v[i] if k in vals else None) for k, v in [(k, vals.get(k)) for k in KEYS]}, rep=i) for i in range(n)]
    rows = []
    for s in range(3):
        m = C.read(C.ROOT / 'results/exp114_five_dataset_benchmark/evaluation' / ds / 'aim' / f'seed{s}' / 'metrics.json'); u = m['utility_common']; reg = 'rmse' in u['xgb']
        rows.append(dict(xgb_cn=None if reg else u['xgb']['pr_auc'], rf_cn=None if reg else u['rf']['pr_auc'], xgb_rmse=u['xgb']['rmse'] if reg else None,
                         rf_rmse=u['rf']['rmse'] if reg else None, wsd1=m['official_wsd']['wsd1'], wsd3=m['official_wsd']['wsd3'],
                         spear=m['relations']['spearman_error'], mia_cn_max=m['mia_common']['max_auc'], mia_full_max=m['mia_release']['max_auc'], rep=s))
    return rows


def pt(ds, arm):
    if arm in SELF: return c0(ds)
    return [dict({k: C.read(C.eval_dir(ds, arm, r) / 'flat_metrics.json').get(k) for k in KEYS}, rep=r) for r in range(5)]


def boot(x, y, rng, draws=10000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(draws)]
    lo, hi = np.percentile(d, [2.5, 97.5]); return float(x.mean() - y.mean()), float(lo), float(hi)


def cell(a, b, key, rng):
    """'better' when a beats b with the interval excluding 0, in the metric's direction."""
    d, lo, hi = boot(a, b, rng); sign = -1 if key in LOWER else 1
    better = (sign * lo > 0) if sign > 0 else (hi < 0); worse = (hi < 0) if sign > 0 else (lo > 0)
    return dict(diff=d, lo=lo, hi=hi, result='better' if better else 'worse' if worse else 'indistinct')


def verdict(cells):
    b = sum(v['result'] == 'better' for v in cells); w = sum(v['result'] == 'worse' for v in cells)
    return dict(better=b, worse=w, indistinct=len(cells) - b - w, label='R1' if b > w and w <= 2 else 'R3' if w > b + 2 else 'R2')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--self-test', action='store_true'); a = ap.parse_args()
    if a.self_test: SELF.update(PT_UNIF='C0', PT_MID='C0'); out = C.RESULT / 'tests/summary_selftest'
    else: out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False); rng = np.random.default_rng(149000)
    data = {ds: dict(C0=c0(ds), AIM_PAPER=aim_paper(ds), PT_UNIF=pt(ds, 'PT_UNIF'), PT_MID=pt(ds, 'PT_MID')) for ds in C.DATASETS}
    rows = [dict(r, dataset=ds, cell=k) for ds, v in data.items() for k, rs in v.items() for r in rs]
    pd.DataFrame(rows).to_csv(out / 'per_output.csv', index=False)
    agg = pd.DataFrame(rows).groupby(['dataset', 'cell'])[KEYS].agg(['mean', 'std', 'count']); agg.to_csv(out / 'mean_sd.csv')
    primary, secondary, paired = {}, {}, {}
    for ds, v in data.items():
        xk = 'xgb_rmse' if ds == 'california_housing' else 'xgb_cn'
        for key in (xk, 'wsd3', 'spear'):
            g = lambda c: [r[key] for r in v[c]]
            primary[f'{ds}|{key}'] = cell(g('C0'), g('PT_UNIF'), key, rng)
            secondary[f'{ds}|{key}'] = cell(g('PT_UNIF'), g('AIM_PAPER'), key, rng)
            dd = np.asarray(g('PT_MID'), float) - np.asarray(g('PT_UNIF'), float)
            bs = [dd[rng.integers(0, 5, 5)].mean() for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
            paired[f'{ds}|{key}'] = dict(diff=float(dd.mean()), lo=float(lo), hi=float(hi))
    res = dict(primary=dict(cells=primary, **verdict(list(primary.values())), comparison='C0 (EXP-124 BASE) vs PT_UNIF; "better" = C0 better'),
               secondary_PT_vs_AIM_PAPER=dict(cells=secondary, **verdict(list(secondary.values())), comparison='PT_UNIF vs AIM paper setting; "better" = PT better'),
               paired_MID_minus_UNIF=paired, rules=C.read(C.PROTOCOL)['verdict'], self_test=a.self_test, created_kst=C.now(),
               wording='post-hoc labels are not significance claims; R1/R2/R3 fixed before results; AIM paper setting has 3 reps')
    C.save(out / 'verdict.json', res)
    if a.self_test:
        assert all(v['diff'] == 0 and v['result'] == 'indistinct' for v in primary.values()) and res['primary']['label'] == 'R2'
        assert all(v['diff'] == 0 for v in paired.values())
        C.save(C.RESULT / 'tests/summary_selftest.json', dict(passed=True, mode='PT cells mapped to C0 outputs: 21 primary cells indistinct with diff 0, verdict R2, paired 0',
                                                             finished_kst=C.now()))
    print(json.dumps(dict(primary={k: res['primary'][k] for k in ('better', 'worse', 'indistinct', 'label')},
                          secondary={k: res['secondary_PT_vs_AIM_PAPER'][k] for k in ('better', 'worse', 'indistinct', 'label')}), ensure_ascii=False))


if __name__ == '__main__':
    main()
