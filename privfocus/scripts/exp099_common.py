"""EXP-099 evaluation protocol v3: shared metric code.

The project evaluators (evaluate_exp026_run.py, evaluate_exp027_job.py, evaluate_exp068.py) are sha-frozen in earlier
experiments' source manifests, so v3 logic lives here instead of editing them. Legacy values are still produced by the
unchanged evaluators (exp074_common.evaluate). Every random stream has its own fixed seed from protocol.json, independent
of synthetic N and of the order in which metrics are computed."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/exp022_dp_benchmark'
RESULT = ROOT / 'results/exp099_evaluation_protocol_v3'
WORKLOAD = ROOT / 'results/exp027_aim_tabpe_warmstart/wd_workload.json'


def read(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=float))
    tmp.replace(p)


def load_split(dataset):
    """schema, train, holdout, test with categorical columns as strings (same reading rule as the project evaluator)."""
    schema = read(DATA / dataset / 'schema.json')
    dt = {c: str for c, f in schema['fields'].items() if f['type'] == 'cat'}
    frames = [pd.read_csv(DATA / dataset / f'{s}.csv', dtype=dt, keep_default_na=False) for s in ('train', 'holdout', 'test')]
    return (schema, *frames)


def columns(schema):
    f = schema['fields']
    cats = [c for c in schema['columns'] if f[c]['type'] == 'cat']
    nums = [c for c in schema['columns'] if f[c]['type'] != 'cat']
    return cats, nums


def profile_keys(frame, cols):
    """Exact-value profile key per row (categoricals as read strings, numerics as read values)."""
    return pd.util.hash_pandas_object(frame[cols].astype(str), index=False).to_numpy()


class ECDF:
    """Mid-rank ECDF of a reference column: ties get the average rank; values outside the range map to 0 or 1."""
    def __init__(self, values):
        self.sorted = np.sort(np.asarray(values, dtype=float))

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        lo = np.searchsorted(self.sorted, x, 'left')
        hi = np.searchsorted(self.sorted, x, 'right')
        return (lo + hi) / (2. * len(self.sorted))


# ----------------------------------------------------------------------------------------------- fidelity: WD

def view_list(dataset):
    views = read(WORKLOAD)[dataset]['views']
    return {int(o): (v if int(o) == 1 else v[:20]) for o, v in views.items()}


def wd_once(real, synth, schema, dataset, n, seed, cost, rank_ref=None, permute_numeric=False, views=None):
    """Projected empirical W1 over the fixed EXP-027 view workload on equal-size subsamples.
    cost='public': |x-y| / public range (legacy).  cost='rank': |F(x)-F(y)| with F = Train mid-rank ECDF (v3).
    permute_numeric=True independently permutes each numeric column of the SAME sampled synthetic rows (control)."""
    import ot
    rng = np.random.default_rng(seed)
    n = min(n, len(real), len(synth))
    a = real.iloc[np.sort(rng.choice(len(real), n, replace=False))].reset_index(drop=True)
    b = synth.iloc[np.sort(rng.choice(len(synth), n, replace=False))].reset_index(drop=True)
    fields = schema['fields']
    if permute_numeric:
        prng = np.random.default_rng(seed + 7_000_000)
        b = b.copy()
        for c in columns(schema)[1]:
            b[c] = prng.permutation(b[c].to_numpy())
    dist = {}
    for c, f in fields.items():
        if f['type'] == 'cat':
            dist[c] = (a[c].to_numpy()[:, None] != b[c].to_numpy()[None, :]).astype(np.float32)
        elif cost == 'public':
            dist[c] = (np.abs(a[c].to_numpy(float)[:, None] - b[c].to_numpy(float)[None, :]) / (f['max'] - f['min'])).astype(np.float32)
        else:
            F = rank_ref[c]
            dist[c] = np.abs(F(a[c])[:, None] - F(b[c])[None, :]).astype(np.float32)
    w = np.full(n, 1. / n)
    out = {}
    for order, vs in (views or view_list(dataset)).items():
        vals = [float(ot.emd2(w, w, (sum(dist[c] for c in v) / len(v)).astype(np.float64), numThreads=1)) for v in vs]
        out[f'wd{order}'] = float(np.mean(vals))
        out[f'wd{order}_views'] = vals
    return out


def rank_reference(train, schema):
    return {c: ECDF(train[c]) for c in columns(schema)[1]}


# ----------------------------------------------------------------------------------------------- fidelity: relations

def spearman_matrix(frame, nums):
    r = frame[nums].rank(method='average')
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.corrcoef(r.to_numpy(dtype=float), rowvar=False)


def spearman_error(real, synth, nums):
    """Mean |rho_real - rho_synth| over all numeric pairs. Undefined synthetic rho (constant column) is NOT dropped:
    it is set to 0 (error = |rho_real|) and counted."""
    rr, rs = spearman_matrix(real, nums), spearman_matrix(synth, nums)
    iu = np.triu_indices(len(nums), 1)
    a, b = rr[iu], rs[iu]
    undefined = ~np.isfinite(b)
    b = np.where(undefined, 0., b)
    return dict(spearman_error=float(np.mean(np.abs(a - b))), spearman_undefined_pairs=int(undefined.sum()),
                spearman_pairs=int(len(a)))


def strong_pairs(train, nums, threshold=.5):
    m = spearman_matrix(train, nums)
    return [(nums[i], nums[j], float(m[i, j])) for i in range(len(nums)) for j in range(i + 1, len(nums))
            if abs(m[i, j]) >= threshold]


# ----------------------------------------------------------------------------------------------- privacy: MIA v3

def fixed_queries(train, holdout, schema, seeds):
    """Members = |Holdout| Train rows (fixed RNG); nonmembers = all Holdout. Folds for A3 split each side by profile group."""
    cols = schema['columns']
    mem_idx = np.sort(np.random.default_rng(seeds['members']).choice(len(train), len(holdout), replace=False))
    members = train.iloc[mem_idx].reset_index(drop=True)
    nonmembers = holdout.reset_index(drop=True)
    frng = np.random.default_rng(seeds['folds'])
    def fold_of(frame):
        keys = profile_keys(frame, cols)
        uniq = np.unique(keys)
        assign = dict(zip(uniq, frng.integers(0, 2, len(uniq))))
        return np.array([assign[k] for k in keys]), keys
    mfold, mkeys = fold_of(members)
    hfold, hkeys = fold_of(nonmembers)
    return dict(members=members, nonmembers=nonmembers, member_index=mem_idx, member_fold=mfold, nonmember_fold=hfold,
                member_keys=mkeys, nonmember_keys=hkeys)


def embed_public(frame, schema):
    from sklearn.preprocessing import OneHotEncoder
    cats, nums = columns(schema)
    f = schema['fields']
    enc = OneHotEncoder(categories=[f[c]['categories'] for c in cats], handle_unknown='ignore', sparse_output=False)
    enc.fit(pd.DataFrame({c: [f[c]['categories'][0]] for c in cats}))
    num = np.column_stack([(frame[c].to_numpy(float) - f[c]['min']) / (f[c]['max'] - f[c]['min']) for c in nums])
    return np.column_stack([num, enc.transform(frame[cats]) / np.sqrt(2)]).astype('float32')


def embed_rank(frame, schema, ecdfs):
    from sklearn.preprocessing import OneHotEncoder
    cats, nums = columns(schema)
    f = schema['fields']
    enc = OneHotEncoder(categories=[f[c]['categories'] for c in cats], handle_unknown='ignore', sparse_output=False)
    enc.fit(pd.DataFrame({c: [f[c]['categories'][0]] for c in cats}))
    num = np.column_stack([ecdfs[c](frame[c]) for c in nums])
    return np.column_stack([num, enc.transform(frame[cats]) / np.sqrt(2)]).astype('float32')


def knn_dist(reference, query, k=1, n_jobs=1):
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=k, algorithm='brute', n_jobs=n_jobs).fit(reference).kneighbors(query)[0][:, k - 1]


def attack_scores(synth, q, schema, n_jobs=1):
    """A1 legacy public-range NN distance, A2 synthetic-ECDF rank NN distance, A3 10-NN density ratio with
    cross-fold auxiliary Holdout reference (both members and nonmembers of a fold use the other fold's nonmembers)."""
    cats, nums = columns(schema)
    query = pd.concat([q['members'], q['nonmembers']], ignore_index=True)
    truth = np.r_[np.ones(len(q['members']), int), np.zeros(len(q['nonmembers']), int)]
    fold = np.r_[q['member_fold'], q['nonmember_fold']]
    s_pub = embed_public(synth, schema)
    q_pub = embed_public(query, schema)
    a1 = -knn_dist(s_pub, q_pub, 1, n_jobs)
    ecdfs = {c: ECDF(synth[c]) for c in nums}
    a2 = -knn_dist(embed_rank(synth, schema, ecdfs), embed_rank(query, schema, ecdfs), 1, n_jobs)
    a3 = np.empty(len(query))
    ds = knn_dist(s_pub, q_pub, 10, n_jobs)
    for f in (0, 1):
        aux = q['nonmembers'][q['nonmember_fold'] == 1 - f]
        sel = fold == f
        dh = knn_dist(embed_public(aux, schema), q_pub[sel], 10, n_jobs)
        a3[sel] = np.log(dh + 1e-8) - np.log(ds[sel] + 1e-8)
    return dict(A1=a1, A2=a2, A3=a3), truth, fold


def auc_ties_half(score, truth):
    from scipy.stats import rankdata
    r = rankdata(score, method='average')
    p, n = truth.sum(), len(truth) - truth.sum()
    return float((r[truth == 1].sum() - p * (p + 1) / 2) / (p * n))


def tpr_at_fpr(score, truth, alpha=.01):
    """Deterministic: max TPR over thresholds with empirical FPR <= alpha, whole tie groups (same as exp089 score_metrics).
    Randomized: boundary tie group included with probability so that the EXPECTED FPR equals alpha."""
    order = np.argsort(-score, kind='stable')
    y, s = truth[order], score[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp, fp = np.r_[0, np.cumsum(y)[ends]], np.r_[0, np.cumsum(1 - y)[ends]]
    P, N = y.sum(), len(y) - y.sum()
    budget = alpha * N
    ok = np.flatnonzero(fp <= budget)
    det = float(tp[ok].max() / P)
    j = ok.max()
    if j + 1 < len(fp):
        frac = (budget - fp[j]) / (fp[j + 1] - fp[j])
        rnd = float((tp[j] + frac * (tp[j + 1] - tp[j])) / P)
    else:
        rnd = det
    top_tie = int(ends[0] + 1)
    return det, rnd, top_tie


def attack_metrics(scores, truth):
    out = {}
    for name, s in scores.items():
        det, rnd, tie = tpr_at_fpr(s, truth)
        out[name] = dict(auc=auc_ties_half(s, truth), tpr1_det=det, tpr1_rand=rnd, top_tie_group=tie)
    out['max_auc'] = max(out[k]['auc'] for k in scores)
    return out


def cluster_bootstrap(scores, truth, fold, keys, reps, seed):
    """Scores, folds and auxiliary references fixed; resample query profile clusters within (membership x fold) strata.
    The interval is the sensitivity to query composition only (no reference redraw, no attack re-run)."""
    rng = np.random.default_rng(seed)
    strata = []
    for m in (0, 1):
        for f in (0, 1):
            idx = np.flatnonzero((truth == m) & (fold == f))
            uk, inv = np.unique(keys[idx], return_inverse=True)
            groups = [idx[inv == g] for g in range(len(uk))]
            strata.append(groups)
    res = {k: [] for k in list(scores) + ['max_auc']}
    for _ in range(reps):
        pick = np.concatenate([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for g in strata])
        aucs = {k: auc_ties_half(v[pick], truth[pick]) for k, v in scores.items()}
        for k, v in aucs.items():
            res[k].append(v)
        res['max_auc'].append(max(aucs.values()))
    return {k: (float(np.quantile(v, .025)), float(np.quantile(v, .975))) for k, v in res.items()}


# ----------------------------------------------------------------------------------------------- utility: RF v3

def rf_select(train, schema, candidates, seeds, n_jobs=1):
    """Choose min_samples_leaf by group CV inside the learning data only (group = exact feature profile X).
    Order: group 3-fold over the seed list -> group 2-fold -> 'cv_unavailable'. Both classes must appear in every
    training and validation fold. Ties go to the larger leaf. Never reads Test."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import average_precision_score
    cats, nums = columns(schema)
    target = schema['target']
    feats = [c for c in cats if c != target] + nums
    y = (train[target] == schema['fields'][target]['categories'][1]).astype(int).to_numpy()
    groups = profile_keys(train, feats)
    split = None
    for k in (3, 2):
        for s in seeds:
            folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=s).split(train, y, groups))
            if all(len(np.unique(y[a])) == 2 and len(np.unique(y[b])) == 2 for a, b in folds):
                split = dict(k=k, seed=s, folds=folds)
                break
        if split:
            break
    if split is None:
        return dict(status='cv_unavailable')
    scores = {}
    for leaf in candidates:
        aps = []
        for a, b in split['folds']:
            m = rf_model(schema, leaf, n_jobs).fit(train.iloc[a][feats], y[a])
            aps.append(average_precision_score(y[b], m.predict_proba(train.iloc[b][feats])[:, 1]))
        scores[leaf] = float(np.mean(aps))
    best = max(scores.values())
    chosen = max(l for l, v in scores.items() if math.isclose(v, best, rel_tol=0, abs_tol=1e-12))
    return dict(status='ok', k=split['k'], cv_seed=split['seed'], cv_ap=scores, chosen_leaf=chosen,
                duplicate_feature_rows=float(pd.Series(groups).duplicated(keep=False).mean()))


def rf_model(schema, leaf, n_jobs=1):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    cats, nums = columns(schema)
    cats = [c for c in cats if c != schema['target']]
    f = schema['fields']
    pre = ColumnTransformer([('cats', OneHotEncoder(categories=[f[c]['categories'] for c in cats], handle_unknown='ignore'), cats),
                             ('nums', 'passthrough', nums)])
    return Pipeline([('input', pre), ('model', RandomForestClassifier(random_state=42, n_jobs=n_jobs, min_samples_leaf=leaf))])


def block_test_reads():
    """Audit hook: any later open() of an evaluation Test file raises (used during RF selection)."""
    import os
    import sys
    def hook(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)) and os.fsdecode(args[0]).endswith('/test.csv'):
            raise RuntimeError('Test read forbidden during RF selection')
    sys.addaudithook(hook)
