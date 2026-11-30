"""EXP-165 post-hoc analysis (user request 2026-11-19 "165 결과 분석해줘"). Not pre-registered; saved artifacts only
(no generation, evaluation rerun or DP query). Reference data: Privacy Holdout (never Test).

Compares PTRES (EXP-165) with PTMIX (EXP-164) and, for 1-way, PT32 (EXP-149), all uniform decoding, rep0-4:
  A. pair level: for every numeric pair, |Spearman_hold - Spearman_syn| and whether the run measured that pair
     (a measured 2-way clique containing both columns, from measurement_metadata.json); decomposes the change of the
     mean Spearman error into pairs whose measurement rate rose by >= 0.4 ("newly measured"), fell by >= 0.4, or neither.
  B. target relation: MI retention and target pairs measured (same definitions as exp166_diag_prediction).
  C. 1-way per column: numeric = Wasserstein(syn, hold) / std(hold); categorical = TVD.
  D. chosen resolution per measured numeric pair (level from measurement_metadata.json).
Writes results/exp165_privtree_resolution_selection/posthoc_analysis/ (exist_ok=False).
"""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
import exp149_common as C
import exp166_diag_prediction as D

R = C.ROOT / 'results'
OUT = R / 'exp165_privtree_resolution_selection/posthoc_analysis'
RUNS = {'PTRES': lambda d, r: R / f'exp165_privtree_resolution_selection/runs/{d}/PT_UNIF/rep{r}',
        'PTMIX': lambda d, r: R / f'exp164_privtree_covlate_mixed/runs/{d}/PT_UNIF/rep{r}',
        'PT32': lambda d, r: R / f'exp149_aim_privtree_baseline/runs/{d}/PT_UNIF/rep{r}'}


def read(path, schema):
    cats = {c: str for c in schema['columns'] if schema['fields'][c]['type'] == 'cat'}
    return pd.read_csv(path, dtype=cats, keep_default_na=True)


def pairs_measured(run):
    p = run / 'measurement_metadata.json'
    if not p.exists(): return None, []
    meas, levels = set(), []
    for m in C.read(p):
        cl = m['clique']
        if len(cl) >= 2:
            for a, b in itertools.combinations(sorted(cl), 2): meas.add((a, b))
            if len(cl) == 2: levels.append(dict(pair='|'.join(sorted(cl)), level=m.get('level'), cells=m['cells']))
    return meas, levels


def spearman(df, a, b):
    x, y = pd.to_numeric(df[a], errors='coerce'), pd.to_numeric(df[b], errors='coerce'); ok = x.notna() & y.notna()
    v = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 2 else np.nan
    return 0.0 if not np.isfinite(v) else float(v)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    pair_rows, one_rows, tgt_rows, lvl_rows = [], [], [], []
    for ds in C.DATASETS:
        f = C.folder(ds); schema = C.read(f / 'schema.json'); y = schema['target']
        hold = read(f / 'holdout.csv', schema); enc = D.coder(hold, schema); H = enc(hold)
        nums = [c for c in schema['columns'] if schema['fields'][c]['type'] != 'cat']; feats = [c for c in schema['columns'] if c != y]
        rho_h = {(a, b): spearman(hold, a, b) for a, b in itertools.combinations(sorted(nums), 2)}
        mi_h = {c: D.mi(H[c], H[y]) for c in feats}
        for cond, fp in RUNS.items():
            for r in range(5):
                run = fp(ds, r); syn = read(run / 'synthetic.csv', schema); meas, levels = pairs_measured(run)
                for c in schema['columns']:
                    if schema['fields'][c]['type'] == 'cat':
                        ph = hold[c].fillna(D.MISSING).value_counts(normalize=True); ps = syn[c].fillna(D.MISSING).value_counts(normalize=True)
                        err = 0.5 * float(ph.subtract(ps, fill_value=0).abs().sum()); kind = 'tvd'
                    else:
                        h = pd.to_numeric(hold[c], errors='coerce').dropna(); s = pd.to_numeric(syn[c], errors='coerce').dropna()
                        err = float(wasserstein_distance(h, s) / h.std()); kind = 'wd/std'
                    one_rows.append(dict(dataset=ds, condition=cond, rep=r, column=c, kind=kind, error=err))
                if cond == 'PT32': continue
                for (a, b), rh in rho_h.items():
                    pair_rows.append(dict(dataset=ds, condition=cond, rep=r, pair=f'{a}|{b}', rho_hold=rh, rho_syn=spearman(syn, a, b),
                                          measured=(a, b) in meas))
                S = enc(syn); tm = D.measured(run, y)
                tgt_rows.append(dict(dataset=ds, condition=cond, rep=r, mi_retention=sum(D.mi(S[c], S[y]) for c in feats) / sum(mi_h.values()),
                                     target_pairs_measured=len(tm)))
                for l in levels: lvl_rows.append(dict(dataset=ds, condition=cond, rep=r, **l))
    P = pd.DataFrame(pair_rows); P['err'] = (P.rho_hold - P.rho_syn).abs(); P.to_csv(OUT / 'pairs_per_run.csv', index=False)
    O = pd.DataFrame(one_rows); O.to_csv(OUT / 'one_way_per_run.csv', index=False)
    T = pd.DataFrame(tgt_rows); T.to_csv(OUT / 'target_per_run.csv', index=False)
    L = pd.DataFrame(lvl_rows); L.to_csv(OUT / 'levels_per_run.csv', index=False)
    # A. decomposition of the Spearman change
    g = P.groupby(['dataset', 'pair', 'condition']).agg(err=('err', 'mean'), rate=('measured', 'mean'), rho_hold=('rho_hold', 'first')).unstack('condition')
    g.columns = [f'{a}_{b}' for a, b in g.columns]; g = g.reset_index()
    g['d_err'] = g.err_PTRES - g.err_PTMIX; g['d_rate'] = g.rate_PTRES - g.rate_PTMIX
    g['group'] = np.where(g.d_rate >= .4, 'newly_measured', np.where(g.d_rate <= -.4, 'dropped', 'same'))
    g.to_csv(OUT / 'pairs_summary.csv', index=False)
    dec = g.groupby(['dataset', 'group']).agg(pairs=('pair', 'count'), sum_d_err=('d_err', 'sum'), mean_err_PTMIX=('err_PTMIX', 'mean'),
                                              mean_err_PTRES=('err_PTRES', 'mean')).reset_index()
    tot = g.groupby('dataset').agg(n_pairs=('pair', 'count'), total_d_err=('d_err', 'sum')).reset_index()
    dec = dec.merge(tot, on='dataset'); dec['share_of_change'] = dec.sum_d_err / dec.total_d_err; dec['contrib_to_mean'] = dec.sum_d_err / dec.n_pairs
    dec.to_csv(OUT / 'spearman_decomposition.csv', index=False)
    # C. 1-way summary
    one = O.groupby(['dataset', 'column', 'condition']).error.mean().unstack('condition').reset_index(); one.to_csv(OUT / 'one_way_summary.csv', index=False)
    tgt = T.groupby(['dataset', 'condition'])[['mi_retention', 'target_pairs_measured']].mean().unstack('condition'); tgt.to_csv(OUT / 'target_summary.csv')
    lv = L.groupby(['dataset', 'condition', 'level']).size().unstack(fill_value=0); lv.to_csv(OUT / 'levels_summary.csv')
    C.save(OUT / 'meta.json', dict(created_kst=C.now(), pre_registered=False, reference='Privacy Holdout (Test not used)',
                                   wording='post-hoc analysis requested after results; descriptive, not a significance claim'))
    pd.set_option('display.width', 220)
    print(dec.round(4).to_string()); print(tgt.round(3).to_string())
    print(one[one.dataset == 'california_housing'].round(3).to_string()); print(lv.to_string())


if __name__ == '__main__':
    main()
