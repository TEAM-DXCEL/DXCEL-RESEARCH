"""EXP-149 public-only tests (no private data). One mode per environment.

  privtree (dpmm env)  P1 per-column accounting: eps_c = sqrt(2*0.1*rho/k), sum eps_c^2/2 = 0.1 rho, Laplace scale 3/eps_c,
                          theta = public_n/32 unchanged by deleting a row (the dpmm default n/32 changes), edges = public bounds,
                          <= 32 bins, on all 7 public schemas (fixture data)
                       P2 enforce_bins is post-processing: identical node noise -> capped tree = truncation of the uncapped tree
  aim (aim env)        A1 LedgerAIM (rho = full) = reference AIM.run bit for bit (same public RNG): synthetic table, noise calls;
                          recorded costs sum to rho; A2 with rho = 0.9 rho_total the recorded costs sum to 0.9 rho_total
                       K1 codec on all 7 schemas: encode(decode(code)) == code for non-empty bins (MID and UNIF), values inside
                          schema bounds, integer columns integral, UNIF reproducible for a fixed seed
  eval (privpgd env)   E1 exp149_evaluate.evaluate reproduces stored EXP-139 flat metrics (Adult rep1 via eval_v3,
                          Housing rep0 via EXP-114 metrics): every numeric key within 1e-9
"""
import math
import os
import sys
import numpy as np
import exp149_common as C


def schemas():
    for ds in C.DATASETS:
        src = C.folder(ds); yield ds, C.read(src / 'schema.json'), C.read(src / 'inverse.json')


def privtree():
    import exp131_132_atoms as A
    from exp149_release import fixture, release, bounds
    from privtree_public import PublicThetaPrivTree
    from dpmm.processing.binners import PrivTreeBinner
    rho = C.read(C.PROTOCOL)['rho_total']; rep = {}
    for ds, schema, inv in schemas():
        frame = fixture(schema); journal = []
        rel = release(frame, schema, inv, rho, C.public_n(ds), journal)
        k = len(A.eligible(schema, inv)); e = math.sqrt(2 * .1 * rho / k)
        assert rel['k'] == k and abs(rel['epsilon_per_column'] - e) < 1e-15 and abs(rel['rho_tree_recomputed'] - .1 * rho) < 1e-15
        assert len(journal) == k and abs(sum(x['rho'] for x in journal) - .1 * rho) < 1e-15
        for c, v in rel['columns'].items():
            lo, hi = bounds(schema['fields'][c])
            assert v['edges'][0] == lo and v['edges'][-1] == hi and v['n_bins'] <= 32 and abs(v['laplace_scale'] - 3 / e) < 1e-9 * v['laplace_scale']
            assert abs(v['theta'] - C.public_n(ds) / 32) < 1e-9
        c0 = rel['eligible'][0]; lo, hi = bounds(schema['fields'][c0]); x = frame[c0].to_numpy(float)
        t1 = PublicThetaPrivTree(public_n=C.public_n(ds), n_bins=32, epsilon=e, lower=lo, upper=hi).fit(x)
        t2 = PublicThetaPrivTree(public_n=C.public_n(ds), n_bins=32, epsilon=e, lower=lo, upper=hi).fit(x[1:])
        d1 = PrivTreeBinner(n_bins=32, epsilon=e, lower=lo, upper=hi); d1.fit(x); d2 = PrivTreeBinner(n_bins=32, epsilon=e, lower=lo, upper=hi); d2.fit(x[1:])
        assert t1.theta == t2.theta and d1.theta != d2.theta
        rep[ds] = dict(k=k, epsilon_per_column=e, bins={c: v['n_bins'] for c, v in rel['columns'].items()})
    # P2: enforce_bins is post-processing (EXP-070 T3 functions reused: node-keyed noise, truncation of the uncapped tree)
    import dpmm.processing.binners as B
    from test_exp070_privtree import keyed_noise, truncate
    orig, ok, trials = B.laplace_noise, 0, 100
    try:
        g = np.random.default_rng(1490)
        for t in range(trials):
            x = g.gamma(2., 3000., int(g.integers(500, 5000))); kt = int(g.integers(4, 40)); et = float(g.choice([.01, .03, .1, 1.]))
            B.laplace_noise = keyed_noise(t)
            lim = PublicThetaPrivTree(public_n=2000, n_bins=kt, epsilon=et, lower=0, upper=100000).fit(x)
            full = PublicThetaPrivTree(public_n=2000, n_bins=kt, epsilon=et, lower=0, upper=100000, enforce_bins=False).fit(x)
            ok += [float(v) for v in lim.bins] == truncate(full, kt)
    finally:
        B.laplace_noise = orig
    assert ok == trials, (ok, trials)
    C.save(C.RESULT / 'tests/privtree.json', dict(passed=True, report=rep, P2_capped_equals_truncated=ok, P2_trials=trials,
        note='P2 reuses EXP-070 T3 (node-keyed noise); formal argument EXP-070 3.3',
        private_queries=0, finished_kst=C.now()))
    print('privtree ok', rep, 'P2', ok, flush=True)


def aim():
    import pandas as pd
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    from aim import AIM
    from mbi import Domain, Dataset
    import exp131_132_atoms as A
    from exp149_generate import ledger_aim, binned_inverse, decode
    from exp149_release import fixture
    rho_total = C.read(C.PROTOCOL)['rho_total']; L = ledger_aim(); out = {}
    for ds in ('magic', 'adult'):
        src = C.folder(ds); schema, inv = C.read(src / 'schema.json'), C.read(src / 'inverse.json')
        frame = fixture(schema, n=1024); enc = A.baseline_encode(frame, schema, inv); dom = C.read(src / 'domain.json')
        work = [(tuple(x['columns']), x['weight']) for x in C.read(src / 'workload.json')['pairs']]
        res = []
        for cls in (AIM, L):
            m = cls(1., 1e-6, prng=np.random.default_rng(7), max_model_size=80, max_iters=2, rounds=len(schema['columns']))
            if cls is L: m.costs = []
            np.random.seed(11); _, s = m.run(Dataset(enc.to_dict('list'), Domain.fromdict(dom)), work, num_synth_rows=200)
            res.append((pd.DataFrame(s.to_dict()), m))
        assert res[0][0].equals(res[1][0]), 'LedgerAIM differs from reference AIM'
        assert abs(sum(x['rho'] for x in res[1][1].costs) - res[1][1].rho) < 1e-9 * res[1][1].rho
        m = L(1., 1e-6, prng=np.random.default_rng(8), max_model_size=80, max_iters=2, rounds=len(schema['columns'])); m.costs = []; m.rho = .9 * rho_total
        np.random.seed(12); m.run(Dataset(enc.to_dict('list'), Domain.fromdict(dom)), work, num_synth_rows=50)
        assert abs(sum(x['rho'] for x in m.costs) - .9 * rho_total) < 1e-9 * rho_total
        out[ds] = dict(parity=True, calls=len(res[1][1].costs))
    C.save(C.RESULT / 'tests/aim_parity.json', dict(passed=True, A1='LedgerAIM == reference AIM.run (synthetic table equal, same public RNG)',
                                                    A2='rho = 0.9 rho_total fully and exactly spent', report=out, finished_kst=C.now()))
    # K1 codec with synthetic random edges (inside public bounds)
    from exp149_release import bounds
    codec = {}
    for ds, schema, inv in schemas():
        cols = A.eligible(schema, inv); g = np.random.default_rng(3); rel = dict(columns={})
        for c in cols:
            lo, hi = bounds(schema['fields'][c]); inner = np.sort(g.uniform(lo, hi, 20))
            if schema['fields'][c]['type'] == 'int': inner = np.unique(np.concatenate([inner, np.floor(inner) + .5]))
            rel['columns'][c] = dict(edges=[lo] + [float(x) for x in inner if lo < x < hi] + [hi], integer=schema['fields'][c]['type'] == 'int')
        pinv = binned_inverse(inv, rel)
        codes = pd.DataFrame({c: g.integers(0, len(pinv[c]['edges']) - 1, 500) if c in cols else A.baseline_encode(__import__('exp149_release').fixture(schema, 500), schema, inv)[c]
                              for c in schema['columns']})
        for mode in ('MID', 'UNIF'):
            d1 = decode(codes, schema, pinv, rel, mode, np.random.default_rng(5)); d2 = decode(codes, schema, pinv, rel, mode, np.random.default_rng(5))
            assert d1.equals(d2)
            re = A.baseline_encode(d1, schema, pinv)
            for c in cols:
                e = np.asarray(pinv[c]['edges']); lo, hi = e[codes[c]], e[codes[c] + 1]
                nonempty = (np.ceil(hi) - 1 >= np.ceil(lo)) if schema['fields'][c]['type'] == 'int' else np.ones(len(lo), bool)
                assert (re[c][nonempty] == codes[c][nonempty]).all(), (ds, c, mode)
                v = d1[c].to_numpy(float); f = schema['fields'][c]
                assert v.min() >= f['min'] and v.max() <= f['max'] and (f['type'] != 'int' or np.array_equal(v, np.rint(v)))
        codec[ds] = len(cols)
    C.save(C.RESULT / 'tests/codec.json', dict(passed=True, K1='encode(decode(code)) == code for non-empty bins, bounds, integrality, seed reproducibility',
                                               columns=codec, finished_kst=C.now()))
    print('aim ok', out, codec, flush=True)


def evaluation():
    import shutil
    from exp149_evaluate import evaluate
    E139 = C.ROOT / 'results/exp139_atom_coverage_defer'; arm = 'AIM_ATOM_QBIN_COVERAGE_DEFER'; rows = {}
    for ds, rep in (('adult', 1), ('california_housing', 0)):
        run = E139 / 'runs' / ds / arm / f'rep{rep}'; out = C.RESULT / 'tests/eval_reproduction' / ds
        if out.exists(): shutil.rmtree(out)
        new = evaluate(ds, run / 'synthetic.csv', run / 'run_metadata.json', out, f'exp139_{ds}_{arm}_rep{rep}', rep)
        old = C.read(E139 / 'evaluation' / ds / arm / f'rep{rep}' / 'flat_metrics.json'); diff = {}
        for k, v in old.items():
            if k == 'eval_seconds' or not isinstance(v, (int, float)) or isinstance(v, bool) or (isinstance(v, float) and math.isnan(v)): continue
            w = new.get(k)
            if w is None or abs(w - v) > 1e-9 * max(1, abs(v)): diff[k] = (v, w)
        rows[ds] = dict(compared=len([1 for v in old.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]), mismatches=diff)
    C.save(C.RESULT / 'tests/eval_reproduction.json', dict(passed=all(not r['mismatches'] for r in rows.values()), outputs=rows,
                                                         scope='eval_v3 branch (Adult) and EXP-114 branch (Housing)', finished_kst=C.now()))
    print(rows, flush=True)


if __name__ == '__main__':
    {'privtree': privtree, 'aim': aim, 'eval': evaluation}[sys.argv[1]]()
