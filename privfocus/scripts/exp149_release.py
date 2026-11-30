"""EXP-149 step 1 (dpmm env, CPU): PrivTree bin edges for one DP run.

For each equal-width 'bin' column c of the existing AIM baseline input (exp131_132_atoms.eligible, k columns):
  PublicThetaPrivTree(public_n, n_bins=32, epsilon=eps_c, lower, upper)   (EXP-070, dpmm 0.1.9 unchanged except public theta)
  eps_c = sqrt(2 * rho_tree / k), rho_tree = 0.1 * rho(eps=1, delta=1e-6); pure eps_c-DP => eps_c^2/2-zCDP; k columns compose.
Integer columns use the half-open integer domain [min, max+1); float columns [min, max] (public schema bounds).
Only Train is read (audit hook). The DP release is the edges; noise is OpenDP Laplace (OS entropy, not stored).
Usage: exp149_release.py --dataset adult --rep 0 [--public --out DIR]
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import exp149_common as C
import exp131_132_atoms as A


def fixture(schema, n=4096, seed=149):
    rng = np.random.default_rng(seed); out = {}
    for c, f in schema['fields'].items():
        if f['type'] == 'cat': out[c] = rng.choice(f['categories'], n)
        elif f['type'] == 'int': out[c] = rng.integers(int(f['min']), int(f['max']) + 1, n)
        else: out[c] = rng.uniform(f['min'], f['max'], n)
        if f['type'] != 'cat': out[c][:n // 2] = f['min']
    return pd.DataFrame(out)[schema['columns']]


def guard(source):
    source = Path(source).resolve()
    def check(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)): return
        p = Path(os.fsdecode(args[0])).resolve()
        if p.suffix.lower() in ('.csv', '.npz', '.parquet') and 'data' in p.parts and p != source / 'train.csv':
            raise PermissionError('Release may read only the AIM baseline Train: ' + str(p))
    sys.addaudithook(check)


def bounds(field):
    lo, hi = float(field['min']), float(field['max'])
    return (lo, hi + 1.) if field['type'] == 'int' else (lo, hi)


def release(frame, schema, inverse, rho_total, public_n, journal):
    from privtree_public import PublicThetaPrivTree
    cols = A.eligible(schema, inverse); k = len(cols)
    rho_tree = C.TREE_FRACTION * rho_total if k else 0.
    eps_c = math.sqrt(2 * rho_tree / k) if k else 0.
    out = {}
    for c in cols:
        lo, hi = bounds(schema['fields'][c])
        journal.append(dict(operation='privtree_column', column=c, epsilon=eps_c, rho=eps_c ** 2 / 2, reserved_kst=C.now()))
        tree = PublicThetaPrivTree(public_n=public_n, n_bins=C.MAX_BINS, epsilon=eps_c, lower=lo, upper=hi, enforce_bins=True)
        tree.fit(frame[c].to_numpy(dtype=float))
        assert abs(tree.spent_epsilon - eps_c) < 1e-12, (tree.spent_epsilon, eps_c)
        assert abs(tree.scale - 3. / eps_c) < 1e-9 * tree.scale and abs(tree.theta - public_n / C.MAX_BINS) < 1e-9
        edges = [float(x) for x in tree.bins]
        assert edges[0] == lo and edges[-1] == hi and all(b > a for a, b in zip(edges, edges[1:])) and len(edges) - 1 <= C.MAX_BINS
        out[c] = dict(edges=edges, n_bins=len(edges) - 1, lower=lo, upper=hi, integer=schema['fields'][c]['type'] == 'int',
                      epsilon=eps_c, laplace_scale=float(tree.scale), depth_bias=float(tree.decay), theta=float(tree.theta))
    return dict(columns=out, eligible=cols, k=k, rho_total=rho_total, rho_tree=rho_tree, epsilon_per_column=eps_c,
                rho_tree_recomputed=sum(v['epsilon'] ** 2 / 2 for v in out.values()), public_n=public_n, max_bins=C.MAX_BINS,
                fanout=2, composition='each column pure eps_c-DP (PrivTree Corollary 1) -> eps_c^2/2-zCDP; sum over k columns',
                theta_rule='public_n / max_bins (public_n = 0.8 x public dataset size), not from Train')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', choices=C.DATASETS, required=True)
    p.add_argument('--rep', type=int, choices=range(5), default=0); p.add_argument('--public', action='store_true'); p.add_argument('--out')
    a = p.parse_args()
    cfg = C.read(C.PROTOCOL) if a.public else C.verify()
    src = C.folder(a.dataset); schema, inverse = C.read(src / 'schema.json'), C.read(src / 'inverse.json')
    out = Path(a.out) if a.public else C.release_dir(a.dataset, a.rep); out.mkdir(parents=True, exist_ok=True)
    marker = out / ('public_started.json' if a.public else 'private_started.json')
    with marker.open('x') as f: f.write(C.now() + '\n')  # never retry a private start
    guard(src); t0 = time.monotonic(); journal = []
    frame = fixture(schema) if a.public else pd.read_csv(src / 'train.csv', dtype={c: str for c, f in schema['fields'].items() if f['type'] == 'cat'},
                                                         keep_default_na=False)[schema['columns']]
    try:
        rel = release(frame, schema, inverse, cfg['rho_total'], C.public_n(a.dataset), journal)
        assert abs(rel['rho_tree_recomputed'] - rel['rho_tree']) < 1e-12 * max(1, rel['rho_tree'])
        rel.update(experiment='EXP-149', dataset=a.dataset, rep=a.rep, public_fixture=a.public, journal=journal,
                   train_sha256=None if a.public else C.sha(src / 'train.csv'), protocol_sha256=C.sha(C.PROTOCOL),
                   private_rng='OpenDP Laplace (OS entropy), not stored', finished_kst=C.now(), seconds=time.monotonic() - t0, status='passed')
        C.save(out / 'release.json', rel)
        print('RELEASED', a.dataset, a.rep, {c: v['n_bins'] for c, v in rel['columns'].items()}, flush=True)
    except BaseException as e:
        C.save(out / 'release_failed.json', dict(error=repr(e), journal=journal, finished_kst=C.now())); raise


if __name__ == '__main__':
    main()
