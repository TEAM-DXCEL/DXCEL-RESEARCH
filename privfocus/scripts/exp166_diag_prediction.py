"""EXP-166 post-hoc diagnosis (user request 2026-11-19 "PA 예측이 낮은 원인을 확인해봐"): why PA / PU predict poorly.

Not pre-registered; reads saved artifacts only (no generation, no evaluation rerun, no DP query). Reference data is the
Privacy Holdout (never Test). For each condition (OURS = EXP-165 PTRES, PA, PU, PT32 = EXP-149), dataset and rep:
  * target pairs measured: features f for which a measured clique contains both f and the target
    (PA / PU / OURS: measurement_metadata.json; PT32 stores no cliques -> not reported)
  * for PA / PU: boxes / full cells of measured target cliques vs other measured 2-way cliques (round_audit.json)
  * target relation in the synthetic table vs Holdout, per feature f:
      MI(f; y) (plug-in, nats) and conditional error CE(f) = sum_v P_hold(f=v) * TVD(P_syn(y | f=v), P_hold(y | f=v))
    numeric columns use 10 Holdout quantile bins (Housing target too); categorical as is.
Summaries: MI retention = sum_f MI_syn / sum_f MI_hold; mean CE over measured vs unmeasured target pairs.
Writes results/exp166_ppsyn_comparison/diagnosis_prediction/ (exist_ok=False).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import exp149_common as C

ROOT = C.ROOT; R = ROOT / 'results'
E166 = R / 'exp166_ppsyn_comparison'; OUT = E166 / 'diagnosis_prediction'
RUNS = {'OURS': lambda d, r: R / f'exp165_privtree_resolution_selection/runs/{d}/PT_UNIF/rep{r}',
        'PA': lambda d, r: E166 / f'PA/runs/{d}/PT_UNIF/rep{r}',
        'PU': lambda d, r: E166 / f'PU/runs/{d}/PT_UNIF/rep{r}',
        'PT32': lambda d, r: R / f'exp149_aim_privtree_baseline/runs/{d}/PT_UNIF/rep{r}'}
MISSING = '__MISSING__'


def coder(hold, schema):
    """Discretizer fitted on the Holdout only: numeric -> 10 quantile bins, categorical -> string."""
    enc = {}
    for c in schema['columns']:
        if schema['fields'][c]['type'] == 'cat': enc[c] = None
        else:
            x = pd.to_numeric(hold[c], errors='coerce').dropna().to_numpy()
            enc[c] = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
    def apply(df):
        out = {}
        for c, e in enc.items():
            if e is None: out[c] = df[c].astype(str).where(df[c].notna(), MISSING).replace('nan', MISSING)
            else:
                v = pd.to_numeric(df[c], errors='coerce'); b = np.searchsorted(e, v.to_numpy(), side='right').astype(object)
                b[v.isna().to_numpy()] = MISSING; out[c] = pd.Series(b, index=df.index).astype(str)
        return pd.DataFrame(out)
    return apply


def mi(f, y):
    t = pd.crosstab(f, y).to_numpy().astype(float); p = t / t.sum(); pf, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0; return float((p[nz] * np.log(p[nz] / (pf @ py)[nz])).sum())


def cond_err(fs, ys, fh, yh):
    ylev = sorted(set(yh) | set(ys)); ps_y = ys.value_counts(normalize=True).reindex(ylev, fill_value=0).to_numpy()
    th = pd.crosstab(fh, yh).reindex(columns=ylev, fill_value=0); ts = pd.crosstab(fs, ys).reindex(columns=ylev, fill_value=0)
    w = th.sum(1) / th.to_numpy().sum(); err = 0.0
    for v in th.index:
        ph = th.loc[v].to_numpy() / th.loc[v].sum()
        ps = ts.loc[v].to_numpy() / ts.loc[v].sum() if v in ts.index and ts.loc[v].sum() > 0 else ps_y
        err += w[v] * 0.5 * np.abs(ph - ps).sum()
    return float(err)


def measured(run, target):
    p = run / 'measurement_metadata.json'
    if not p.exists(): return None
    pairs = set()
    for m in C.read(p):
        cl = m['clique']
        if target in cl and len(cl) >= 2: pairs.update(c for c in cl if c != target)
    return pairs


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    rows, boxes = [], []
    for ds in C.DATASETS:
        f = C.folder(ds); schema = C.read(f / 'schema.json'); y = schema['target']
        hold = pd.read_csv(f / 'holdout.csv', dtype={c: str for c in schema['columns'] if schema['fields'][c]['type'] == 'cat'}, keep_default_na=True)
        enc = coder(hold, schema); H = enc(hold); feats = [c for c in schema['columns'] if c != y]
        mi_h = {c: mi(H[c], H[y]) for c in feats}
        for cond, fp in RUNS.items():
            for r in range(5):
                run = fp(ds, r)
                syn = pd.read_csv(run / 'synthetic.csv', dtype={c: str for c in schema['columns'] if schema['fields'][c]['type'] == 'cat'}, keep_default_na=True)
                S = enc(syn); meas = measured(run, y) if cond != 'PT32' else None
                for c in feats:
                    rows.append(dict(dataset=ds, condition=cond, rep=r, feature=c, mi_hold=mi_h[c], mi_syn=mi(S[c], S[y]),
                                     cond_err=cond_err(S[c], S[y], H[c], H[y]), measured=None if meas is None else c in meas))
                if cond in ('PA', 'PU'):
                    for a in C.read(run / 'round_audit.json'):
                        boxes.append(dict(dataset=ds, condition=cond, rep=r, target_clique=y in a['clique'], boxes=a['cells'], full_cells=a['full_cells'],
                                          ratio=a['cells'] / a['full_cells'], clique='|'.join(a['clique'])))
    df = pd.DataFrame(rows); df.to_csv(OUT / 'per_feature.csv', index=False)
    bx = pd.DataFrame(boxes); bx.to_csv(OUT / 'boxes.csv', index=False)
    g = df.groupby(['dataset', 'condition', 'rep'])
    run = pd.DataFrame(dict(mi_retention=g.apply(lambda x: x.mi_syn.sum() / x.mi_hold.sum()), cond_err_mean=g.cond_err.mean(),
                            target_pairs_measured=g.apply(lambda x: x.measured.sum() if x.measured.notna().all() else np.nan),
                            n_features=g.feature.count(),
                            ce_measured=g.apply(lambda x: x[x.measured == True].cond_err.mean() if x.measured.notna().all() else np.nan),  # noqa: E712
                            ce_unmeasured=g.apply(lambda x: x[x.measured == False].cond_err.mean() if x.measured.notna().all() else np.nan))).reset_index()  # noqa: E712
    run.to_csv(OUT / 'per_run.csv', index=False)
    summ = run.groupby(['dataset', 'condition'])[['mi_retention', 'cond_err_mean', 'target_pairs_measured', 'n_features', 'ce_measured', 'ce_unmeasured']].mean().reset_index()
    summ.to_csv(OUT / 'summary.csv', index=False)
    bs = bx.groupby(['dataset', 'condition', 'target_clique'])[['ratio', 'boxes', 'full_cells']].mean().reset_index(); bs.to_csv(OUT / 'boxes_summary.csv', index=False)
    C.save(OUT / 'meta.json', dict(created_kst=C.now(), pre_registered=False, reference='Privacy Holdout (Test not used)',
                                   wording='post-hoc diagnosis requested after PA results; descriptive, not a significance claim',
                                   runs={k: str(v('<ds>', '<r>').relative_to(ROOT)) for k, v in RUNS.items()}))
    pd.set_option('display.width', 200)
    print(summ.round(3).to_string()); print(bs.round(3).to_string())


if __name__ == '__main__':
    main()
