"""EXP-170 post-hoc analysis (user request 2026-11-19/20 "170 분석해봐"). Not pre-registered; saved artifacts only
(no generation, evaluation rerun or DP query). Reference data: Privacy Holdout (never Test, never Train).

Why does FULL (EXP-170) lose Shoppers wsd1/wsd3 against PTRES (EXP-165) while special-value shares improve?
The official Tab-PE WSD scales every column by the min/max of a 1,000-row reference sample, so synthetic values far
outside that range dominate it. Per dataset, condition (FULL, ATOM = EXP-168, PTRES = EXP-165), rep and numeric column:
  * wd_official_like: 1-D Wasserstein after scaling by a 1,000-row Holdout sample's min/max (proxy of the official
    1-way term; the official reference is a Train sample)
  * wd_nonspecial: same, but both sides restricted to rows that are not the column's special value (0 / -1)
  * share_out: share of synthetic rows above the Holdout maximum; max_ratio: synthetic max / Holdout max
  * bins: number of PrivTree bins and how many bins lie above the Holdout 99th percentile (from inverse.json)
Writes results/exp170_privtree_full_tree_atoms/posthoc_analysis/ (exist_ok=False).
"""
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
import exp149_common as C

R = C.ROOT / 'results'
OUT = R / 'exp170_privtree_full_tree_atoms/posthoc_analysis'
RUNS = {'FULL': lambda d, r: R / f'exp170_privtree_full_tree_atoms/runs/{d}/PT_UNIF/rep{r}',
        'ATOM': lambda d, r: R / f'exp168_privtree_special_atoms/runs/{d}/PT_UNIF/rep{r}',
        'PTRES': lambda d, r: R / f'exp165_privtree_resolution_selection/runs/{d}/PT_UNIF/rep{r}'}
SPECIAL = (0.0, -1.0)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for ds in C.DATASETS:
        schema = C.read(C.folder(ds) / 'schema.json')
        nums = [c for c in schema['columns'] if schema['fields'][c]['type'] != 'cat' and c != schema['target']]
        hold = pd.read_csv(C.folder(ds) / 'holdout.csv', usecols=nums)
        ref = hold.sample(n=min(1000, len(hold)), random_state=42)
        for cond, fp in RUNS.items():
            for r in range(5):
                run = fp(ds, r); syn = pd.read_csv(run / 'synthetic.csv', usecols=nums); inv = C.read(run / 'inverse.json')
                for c in nums:
                    h, s, rf = (pd.to_numeric(x[c], errors='coerce').dropna().to_numpy() for x in (hold, syn, ref))
                    lo, span = rf.min(), (rf.max() - rf.min()) or 1.0
                    sp = [v for v in SPECIAL if (h == v).mean() > .01]
                    keep = lambda x: x[~np.isin(x, sp)] if sp else x
                    hn, sn = keep(h), keep(s)
                    edges = inv[c].get('edges') if isinstance(inv.get(c), dict) else None
                    p99 = np.quantile(h, .99)
                    rows.append(dict(dataset=ds, condition=cond, rep=r, column=c, special=str(sp),
                                     wd_official_like=float(wasserstein_distance((s - lo) / span, (rf - lo) / span)),
                                     wd_nonspecial=float(wasserstein_distance((sn - lo) / span, (hn - lo) / span)) if len(sn) and len(hn) else np.nan,
                                     share_special_hold=float(np.isin(h, sp).mean()) if sp else 0.0,
                                     share_special_syn=float(np.isin(s, sp).mean()) if sp else 0.0,
                                     share_out=float((s > h.max()).mean()), max_ratio=float(s.max() / h.max()) if h.max() > 0 else np.nan,
                                     bins=len(edges) - 1 if edges else np.nan,
                                     bins_above_p99=int(sum(e > p99 for e in edges[:-1])) if edges else np.nan))
    df = pd.DataFrame(rows); df.to_csv(OUT / 'columns_per_run.csv', index=False)
    agg = df.groupby(['dataset', 'column', 'condition'])[['wd_official_like', 'wd_nonspecial', 'share_special_hold', 'share_special_syn', 'share_out',
                                                          'max_ratio', 'bins', 'bins_above_p99']].mean().reset_index()
    agg.to_csv(OUT / 'columns_mean.csv', index=False)
    tot = df.groupby(['dataset', 'condition', 'rep'])[['wd_official_like', 'wd_nonspecial']].mean().groupby(['dataset', 'condition']).mean().unstack('condition')
    tot.to_csv(OUT / 'dataset_mean.csv')
    C.save(OUT / 'meta.json', dict(created_kst=C.now(), pre_registered=False, reference='Privacy Holdout (1,000-row sample for scaling; Test/Train not used)',
                                   wording='post-hoc analysis requested after results; descriptive; official_like is a proxy, not the official metric'))
    pd.set_option('display.width', 220)
    print(tot.round(4).to_string())
    print(agg[agg.dataset.isin(['shoppers', 'acs_mobility_ca'])].round(4).to_string())


if __name__ == '__main__':
    main()
