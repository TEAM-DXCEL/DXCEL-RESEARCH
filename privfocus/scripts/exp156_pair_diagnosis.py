"""EXP-156: pair-level relation diagnosis of stored outputs (no new DP, no generation).

A  EXP-154: the same DP run decoded two ways (stored MID vs uniform re-decoding). Per numeric pair:
   rho_train, rho_mid, rho_unif and |rho_train - rho|; attenuation = same sign and |rho_unif| < |rho_mid|.
B  EXP-149/155: PrivTree caps b = 16/32/64 (UNIF, MID) and COVLATE (reference). Per numeric pair Spearman error, per column
   pair 2-way TVD and per column 1-way TVD on a Train decile grid (categories as they are); AIM measurement structure from
   aim_costs.json (cells and sigma of each Gaussian measurement; names of measured cliques are not stored).
Spearman follows the evaluators: exp099_common.spearman_matrix (average ranks), Train as reference, all numeric pairs,
undefined synthetic rho -> 0. The pair mean is checked against the stored `spear` of every output (check step).
Train / Holdout are read as evaluation references only.
Usage: exp156_pair_diagnosis.py {a,b,summary} [--workers 16]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp149_common as C149  # noqa: E402
import exp154_common as C154  # noqa: E402
from exp099_common import spearman_matrix  # noqa: E402

ROOT = C149.ROOT
OUT = ROOT / 'results/exp156_pair_relation_diagnosis'
E149 = ROOT / 'results/exp149_aim_privtree_baseline'
E155 = ROOT / 'results/exp155_privtree_bin_cap'
E147 = ROOT / 'results/exp147_c0_coverage_defer_late'
DATASETS = C149.DATASETS
CORES = list(range(44, 64))
TOL = 1e-9
_REF = {}


def schema(ds):
    return C149.read(C149.folder(ds) / 'schema.json')


def frame(ds, path):
    s = schema(ds)
    return pd.read_csv(path, dtype={c: str for c, f in s['fields'].items() if f['type'] == 'cat'}, keep_default_na=False)[s['columns']]


def nums(ds):
    s = schema(ds)
    return [c for c in s['columns'] if s['fields'][c]['type'] != 'cat']


def ref(ds):
    """Train (reference) statistics, cached per process: rho matrix, decile grid, 1-way / 2-way Train distributions."""
    if ds in _REF: return _REF[ds]
    s = schema(ds); tr = frame(ds, C149.folder(ds) / 'train.csv'); nm = nums(ds)
    grid = {}
    for c in s['columns']:
        if s['fields'][c]['type'] == 'cat':
            cats = sorted(set(tr[c]))
            grid[c] = ('cat', cats)
        else:
            x = tr[c].to_numpy(float)
            grid[c] = ('num', np.unique(np.quantile(x, np.arange(1, 10) / 10)))
    _REF[ds] = dict(train=tr, rho=spearman_matrix(tr, nm), nums=nm, grid=grid, cols=s['columns'])
    _REF[ds]['codes_train'] = codes(ds, tr)
    return _REF[ds]


def codes(ds, df):
    """Column -> (integer code array, number of codes) on the Train decile grid; unseen categories get one extra code."""
    g = _REF[ds]['grid'] if ds in _REF else ref(ds)['grid']
    out = {}
    for c, (kind, v) in g.items():
        if kind == 'cat':
            m = {k: i for i, k in enumerate(v)}
            out[c] = (np.array([m.get(x, len(v)) for x in df[c]], dtype=np.int64), len(v) + 1)
        else:
            out[c] = (np.searchsorted(v, df[c].to_numpy(float), side='right').astype(np.int64), len(v) + 1)
    return out


def tvd1(a, b, k):
    p = np.bincount(a, minlength=k) / len(a); q = np.bincount(b, minlength=k) / len(b)
    return .5 * float(np.abs(p - q).sum())


def tvd2(a1, a2, b1, b2, k1, k2):
    return tvd1(a1 * k2 + a2, b1 * k2 + b2, k1 * k2)


def pair_spearman(ds, df):
    r = ref(ds); rs = spearman_matrix(df, r['nums']); nm = r['nums']
    rows = []
    for i in range(len(nm)):
        for j in range(i + 1, len(nm)):
            v = rs[i, j]; und = not np.isfinite(v); v = 0. if und else float(v)
            rows.append(dict(col_i=nm[i], col_j=nm[j], rho_train=float(r['rho'][i, j]), rho=v, undefined=und, err=abs(float(r['rho'][i, j]) - v)))
    return rows


def nunique(df, cols):
    return {c: int(df[c].nunique()) for c in cols}


# ---------------------------------------------------------------- A
def a_items():
    for arm, spec in C154.ARMS.items():
        for ds in DATASETS:
            for rep in range(spec['reps']):
                yield arm, ds, rep


def a_one(item):
    arm, ds, rep = item
    mid_path = C154.source_run(arm, ds, rep) / 'synthetic.csv'
    mid = frame(ds, mid_path); nm = ref(ds)['nums']
    pm = pair_spearman(ds, mid); nu_mid = nunique(mid, nm)
    rows, checks = [], []
    stored_mid = C154.stored_flat(arm, ds, rep).get('spear')
    checks.append(dict(arm=arm, dataset=ds, rep=rep, decoder='MID', mean=float(np.mean([x['err'] for x in pm])), stored=stored_mid))
    for dec in C154.ARMS[arm]['decoders']:
        d = C154.run_dir(arm, ds, dec, rep); u = frame(ds, d / 'synthetic.csv'); pu = pair_spearman(ds, u); nu_u = nunique(u, nm)
        stored = C154.read(C154.eval_dir(arm, ds, dec, rep) / 'flat_metrics.json').get('spear')
        checks.append(dict(arm=arm, dataset=ds, rep=rep, decoder=dec, mean=float(np.mean([x['err'] for x in pu])), stored=stored))
        for x, y in zip(pm, pu):
            assert (x['col_i'], x['col_j']) == (y['col_i'], y['col_j'])
            rows.append(dict(arm=arm, dataset=ds, rep=rep, decoder=dec, col_i=x['col_i'], col_j=x['col_j'], rho_train=x['rho_train'],
                             rho_mid=x['rho'], rho_unif=y['rho'], err_mid=x['err'], err_unif=y['err'], delta=y['err'] - x['err'],
                             undef_mid=x['undefined'], undef_unif=y['undefined'],
                             nuniq_mid_i=nu_mid[x['col_i']], nuniq_mid_j=nu_mid[x['col_j']],
                             nuniq_unif_i=nu_u[x['col_i']], nuniq_unif_j=nu_u[x['col_j']]))
    return rows, checks


# ---------------------------------------------------------------- B
def b_items():
    for ds in DATASETS:
        for rep in range(5):
            for b in (16, 32, 64):
                for arm in ('PT_UNIF', 'PT_MID'):
                    yield ('PT', b, arm, ds, rep)
            yield ('COVLATE', 32, 'COVLATE', ds, rep)
        yield ('HOLDOUT', 0, 'HOLDOUT', ds, 0)


def b_paths(kind, b, arm, ds, rep):
    if kind == 'HOLDOUT': return C149.folder(ds) / 'holdout.csv', None, None
    if kind == 'COVLATE':
        d = E147 / 'runs' / ds / 'COVLATE' / f'rep{rep}'
        return d / 'synthetic.csv', None, E147 / 'evaluation' / ds / 'COVLATE' / f'rep{rep}' / 'flat_metrics.json'
    base = E149 if b == 32 else E155 / f'b{b}'
    d = base / 'runs' / ds / arm / f'rep{rep}'
    return d / 'synthetic.csv', d, base / 'evaluation' / ds / arm / f'rep{rep}' / 'flat_metrics.json'


def aim_structure(run, ds):
    """Gaussian measurements of one PrivTree+AIM run: the first len(columns) are the 1-way initialisation; the rest are rounds.
    A round measurement is 2-way when its cell count equals a product of two column domain sizes and no single domain size."""
    s = schema(ds); dom = {c: int(v) for c, v in C149.read(run / 'domain.json').items()}  # the AIM domain of this run
    assert set(dom) == set(s['columns']), (set(dom) ^ set(s['columns']))
    a = [x for x in C149.read(run / 'aim_costs.json') if x['operation'] == 'gaussian']
    k = len(s['columns']); init, rounds = a[:k], a[k:]
    single = set(dom.values()); cols = s['columns']; numc = set(nums(ds))
    prods = {}
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            prods.setdefault(dom[cols[i]] * dom[cols[j]], set()).add('num_num' if cols[i] in numc and cols[j] in numc else 'mixed')
    kinds = []
    for x in rounds:
        c = x['cells']
        if c in single and c not in prods: kinds.append('one_way')
        elif c in prods and c not in single: kinds.append('/'.join(sorted(prods[c])))
        else: kinds.append('ambiguous')
    return dict(rounds=len(rounds), sigma_init=float(np.mean([x['sigma'] for x in init])),
                sigma_round_mean=float(np.mean([x['sigma'] for x in rounds])) if rounds else None,
                sigma_round_last=float(rounds[-1]['sigma']) if rounds else None,
                cells_round_mean=float(np.mean([x['cells'] for x in rounds])) if rounds else None,
                n_num_num=kinds.count('num_num'), n_mixed=sum('mixed' in x and 'num_num' not in x for x in kinds),
                n_one_way=kinds.count('one_way'), n_ambiguous=sum(x == 'ambiguous' or x == 'mixed/num_num' for x in kinds),
                rho_rounds=float(sum(x['rho'] for x in rounds)), rho_init=float(sum(x['rho'] for x in init)))


def b_one(item):
    kind, b, arm, ds, rep = item
    path, run, flat = b_paths(kind, b, arm, ds, rep)
    df = frame(ds, path); r = ref(ds); key = dict(kind=kind, b=b, arm=arm, dataset=ds, rep=rep)
    ps = pair_spearman(ds, df)
    check = dict(**key, mean=float(np.mean([x['err'] for x in ps])), stored=C149.read(flat).get('spear') if flat else None)
    cs, ct = codes(ds, df), r['codes_train']; cols = r['cols']
    one = [dict(**key, col=c, tvd1=tvd1(cs[c][0], ct[c][0], ct[c][1])) for c in cols]
    two = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, bb = cols[i], cols[j]
            two.append(dict(**key, col_i=a, col_j=bb, tvd2=tvd2(cs[a][0], cs[bb][0], ct[a][0], ct[bb][0], ct[a][1], ct[bb][1])))
    sp = [dict(**key, **x) for x in ps]
    # one DP run gives both PT_UNIF and PT_MID (decoding only); its AIM log sits in the PT_UNIF folder
    aim = dict(**key, **aim_structure(run, ds)) if arm == 'PT_UNIF' else None
    return sp, one, two, check, aim


def pool_map(fn, items, workers):
    os.sched_setaffinity(0, set(CORES))
    with Pool(workers) as p:
        return p.map(fn, items, chunksize=1)


def check_frame(checks, name):
    c = pd.DataFrame(checks); c['abs_diff'] = (c['mean'] - c['stored']).abs()
    c['ok'] = c['stored'].isna() | (c['abs_diff'] <= TOL)
    c.to_csv(OUT / name / 'check_spear_reproduction.csv', index=False)
    bad = c[~c.ok]
    print(f'{name}: reproduced {int(c.ok.sum())}/{len(c)} (stored missing {int(c.stored.isna().sum())}), max |diff| {c.abs_diff.max():.2e}')
    if len(bad): print(bad.head(20).to_string())
    return c


def run_a(workers):
    out = OUT / 'A'; out.mkdir(parents=True, exist_ok=False)
    res = pool_map(a_one, list(a_items()), workers)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(out / 'pairs.csv.gz', index=False)
    check_frame([c for x in res for c in x[1]], 'A')


def run_b(workers):
    out = OUT / 'B'; out.mkdir(parents=True, exist_ok=False)
    res = pool_map(b_one, list(b_items()), workers)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(out / 'pairs_spearman.csv.gz', index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(out / 'columns_tvd1.csv.gz', index=False)
    pd.DataFrame([r for x in res for r in x[2]]).to_csv(out / 'pairs_tvd2.csv.gz', index=False)
    pd.DataFrame([x[4] for x in res if x[4] is not None]).to_csv(out / 'aim_structure.csv', index=False)
    check_frame([x[3] for x in res], 'B')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('step', choices=('a', 'b')); p.add_argument('--workers', type=int, default=16)
    a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    {'a': run_a, 'b': run_b}[a.step](a.workers)
