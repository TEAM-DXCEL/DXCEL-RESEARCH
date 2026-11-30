"""EXP-168 public-only tests (aim env, CPU; public schemas, public fixture rows, synthetic bin edges) -> tests/validation.json.

T1 selection: candidates = EXP-153 atoms_of on every PrivTree column of the 7 schemas; adding one record changes the count
   vector in at most one candidate per column by 1 (L2^2 <= k_a); sigma^2 = k_a / (2 rho_sel), threshold z sigma; budget
   rho_sel + k eps_c^2 / 2 = 10% of rho.
T2 states: without kept codes encode / decode are exp131_132_atoms.baseline_encode / exp149_generate.decode bit for bit
   (both decodings); with kept codes a code value goes to its own state, other values to the shifted bin, special states
   decode to exactly the code, bin states to a value inside the bin that is not a kept code (integer edge cases included).
T3 pair resolution: with special cells, every (clique, level) variant of ResolutionAIM keeps each special state in its own
   cell (never merged with a bin), has min(states, L) cells per axis and changes by exactly 1 in one cell per added record.
T4 generation copy: with a release without kept codes, exp168_entry.generate gives the same synthetic tables (both
   decodings, same seeds) as exp165_entry.generate (run in a separate process) on 2 public schemas.
"""
import hashlib
import os
import subprocess
import numpy as np
import pandas as pd
import exp168_common as K

C = K.patch()
import exp164_common as K164  # noqa: E402
import exp168_atoms as X  # noqa: E402


def schema_of(ds):
    src = C.folder(ds); return C.read(src / 'schema.json'), C.read(src / 'inverse.json')


def synthetic_release(ds, rng, atoms=True, sizes=None):
    import exp131_132_atoms as A
    schema, base_inv = schema_of(ds); fields = schema['fields']; cols = A.eligible(schema, base_inv); out = {}
    for c in cols:
        kept = X.special_codes(fields[c]) if atoms else []
        n = (int(rng.integers(4, 33 - len(kept))) if sizes is None else sizes - len(kept))
        lo, hi = float(fields[c]['min']), float(fields[c]['max']) + (1. if fields[c]['type'] == 'int' else 0.)
        e = np.linspace(lo, hi, n + 1); e = np.unique(np.rint(e)) if fields[c]['type'] == 'int' else e
        out[c] = dict(edges=e.tolist(), n_bins=len(e) - 1, integer=fields[c]['type'] == 'int', atoms=kept, states=len(kept) + len(e) - 1)
    rho = C.read(C.PROTOCOL)['rho_total']; k = len(cols)
    return dict(columns=out, eligible=cols, k=k, atoms={c: v['atoms'] for c, v in out.items() if v['atoms']}, rho_total=rho,
                rho_atom_selection=K.SELECTION_FRACTION * rho, rho_privtree=K.TREE_FRACTION * rho, rho_tree_recomputed=.1 * rho,
                epsilon_per_column=float(np.sqrt(2 * K.TREE_FRACTION * rho / k)) if k else 0., status='passed', dataset=ds, public_fixture=True)


def selection(ds, rng):
    import exp131_132_atoms as A
    import exp153_common as E153
    from exp149_release import fixture
    schema, inv = schema_of(ds); cols = A.eligible(schema, inv); cand = X.candidates(schema, cols)
    assert cand == [(c, float(a)) for c in cols for a in sorted(E153.atoms_of(schema['fields'][c]))], ds
    frame = fixture(schema); rho = C.read(C.PROTOCOL)['rho_total']; journal = []
    sel = X.select(frame, schema, cols, K.SELECTION_FRACTION * rho, np.random.default_rng(1), journal)
    k_a = len({c for c, _ in cand}); assert sel['l2_sensitivity_sq'] == k_a
    if cand:
        assert abs(k_a / (2 * sel['sigma'] ** 2) - K.SELECTION_FRACTION * rho) < 1e-15
        assert abs(sel['threshold'] - np.sqrt(2 * np.log(len(cand) / K.ALPHA)) * sel['sigma']) < 1e-9
    worst = 0
    for _ in range(50):
        i = int(rng.integers(0, len(frame))); row = frame.iloc[[i]].copy()
        for c, a in cand:
            if rng.random() < .5: row[c] = a
        d = X.exact_counts(pd.concat([frame, row], ignore_index=True), cand) - X.exact_counts(frame, cand)
        per = {}
        for (c, _), v in zip(cand, d): per[c] = per.get(c, 0) + abs(v)
        assert all(v <= 1 for v in per.values()) and set(np.unique(d)) <= {0., 1.}; worst = max(worst, float((d ** 2).sum()))
    assert worst <= k_a
    eps_c = np.sqrt(2 * K.TREE_FRACTION * rho / len(cols)) if cols else 0.
    assert abs(K.SELECTION_FRACTION * rho + len(cols) * eps_c ** 2 / 2 - .1 * rho) < 1e-15
    return dict(columns=len(cols), candidates=len(cand), k_a=k_a, sigma=sel['sigma'], threshold=sel['threshold'], max_l2_sq_change=worst,
                kept_on_fixture=sel['kept'])


def states(ds, rng):
    import exp131_132_atoms as A
    import exp149_generate as G
    from exp149_release import fixture
    schema, base = schema_of(ds); frame = fixture(schema)
    rel0 = synthetic_release(ds, rng, atoms=False); inv0 = X.inverse_with_atoms(base, rel0)
    assert X.encode(frame, schema, inv0).equals(A.baseline_encode(frame, schema, G.binned_inverse(base, rel0)))
    dom0 = X.domain(inv0); disc0 = pd.DataFrame({c: rng.integers(0, dom0[c], 500) for c in schema['columns']})
    for mode in ('UNIF', 'MID'):
        a, _ = X.decode(disc0, schema, inv0, rel0, mode, np.random.default_rng(5))
        assert a.equals(G.decode(disc0, schema, G.binned_inverse(base, rel0), rel0, mode, np.random.default_rng(5))), (ds, mode)
    rel = synthetic_release(ds, rng); inv = X.inverse_with_atoms(base, rel); dom = X.domain(inv); enc = X.encode(frame, schema, inv)
    moved = left = 0
    for c, r in rel['columns'].items():
        atoms = r['atoms']; x = frame[c].to_numpy(float); e = enc[c].to_numpy()
        assert dom[c] == r['states'] and e.min() >= 0 and e.max() < dom[c]
        for i, v in enumerate(atoms): assert np.array_equal(e == i, x == v), (ds, c, v)
        if atoms: assert np.array_equal(e[~np.isin(x, atoms)], len(atoms) + A.baseline_encode(frame, schema, G.binned_inverse(base, rel))[c].to_numpy()[~np.isin(x, atoms)])
    disc = pd.DataFrame({c: rng.integers(0, dom[c], 3000) for c in schema['columns']})
    for mode in ('UNIF', 'MID'):
        out, st = X.decode(disc, schema, inv, rel, mode, np.random.default_rng(6)); G.integrity(out, schema, 3000)
        for c, r in rel['columns'].items():
            atoms = r['atoms']; a = len(atoms); ids = disc[c].to_numpy(); x = out[c].to_numpy(float)
            if not a: continue
            assert np.array_equal(x[ids < a], np.asarray(atoms)[ids[ids < a]])
            edges = np.asarray(r['edges']); j = ids[ids >= a] - a; xb = x[ids >= a]
            assert np.all(xb >= edges[j]) and np.all(xb <= edges[j + 1])
            assert int(np.isin(xb, atoms).sum()) == st[c]['collisions_left']; moved += st[c]['collisions_moved']; left += st[c]['collisions_left']
    return dict(no_atom_identical=True, columns_with_cells=len(rel['atoms']), collisions_moved=moved, collisions_left=left)


def edge_cases():
    """Integer bins around the codes: [-1, 2) with codes -1, 0 -> only 1; [0, 1) with code 0 -> no other integer (left)."""
    schema = dict(columns=['v'], fields=dict(v=dict(type='int', min=-5, max=9)))
    rel = dict(columns=dict(v=dict(edges=[-5., -1., 2., 3., 10.], integer=True, atoms=[-1., 0.], n_bins=4)))
    inv = dict(v=dict(kind='bin', edges=rel['columns']['v']['edges'], centers=[0.] * 4, integer=True, atoms=[-1., 0.]))
    disc = pd.DataFrame(dict(v=np.repeat(np.arange(6), 200)))
    for mode in ('UNIF', 'MID'):
        out, st = X.decode(disc, schema, inv, rel, mode, np.random.default_rng(7)); x = out['v'].to_numpy()
        assert set(x[:200]) == {-1} and set(x[200:400]) == {0} and set(x[600:800]) == {1}, (mode, set(x[600:800]))
        assert set(x[400:600]) <= {-5, -4, -3, -2} and set(x[800:1000]) == {2} and set(x[1000:]) <= set(range(3, 10))
    rel2 = dict(columns=dict(v=dict(edges=[-5., 0., 1., 10.], integer=True, atoms=[0.], n_bins=3)))
    inv2 = dict(v=dict(kind='bin', edges=[-5., 0., 1., 10.], centers=[0.] * 3, integer=True, atoms=[0.]))
    out, st = X.decode(pd.DataFrame(dict(v=[2] * 10)), schema, inv2, rel2, 'UNIF', np.random.default_rng(8))
    assert st['v']['collisions_left'] == 10 and set(out['v']) == {0}
    return dict(passed=True, empty_bin_left_as_code=True)


def pair_resolution(ds, rng):
    import exp165_mechanism as R
    from aim_multires_exp068 import compile_workload
    from mbi import Domain, Dataset
    from exp149_release import fixture
    schema, base = schema_of(ds); rel = synthetic_release(ds, rng); inv = X.inverse_with_atoms(base, rel)
    raw = X.domain(inv); dom = Domain.fromdict(raw); enc = X.encode(fixture(schema), schema, inv)
    work = [(tuple(x['columns']), x['weight']) for x in C.read(C.folder(ds) / 'workload.json')['pairs']]
    data = Dataset(enc.to_dict('list'), dom); row = {c: int(rng.integers(0, raw[c])) for c in raw}
    plus = Dataset({c: list(enc[c]) + [row[c]] for c in enc.columns}, dom); n = dict(pairs=0, with_special=0, variants=0)

    class Factor:
        def __init__(self, v): self.v = v
        def datavector(self): return self.v

    def merge(size, a, L):  # independent of aim_multires_exp068.coarsen
        if size <= L: return np.arange(size)
        return np.array([i if i < a else a + ((i - a) * (L - a)) // (size - a) for i in range(size)])
    for c in compile_workload(work):
        if not K164.is_bin_pair(c, inv): continue
        n['pairs'] += 1; a0, b0 = c; sa, sb = len(inv[a0].get('atoms', [])), len(inv[b0].get('atoms', [])); n['with_special'] += bool(sa or sb)
        f0, f1 = np.asarray(data.project(c).datavector(), float), np.asarray(plus.project(c).datavector(), float)
        for L, q, cells in R.variants(c, dom, schema['fields'], inv, R.LEVELS):
            n['variants'] += 1; ma, mb = merge(raw[a0], sa, L), merge(raw[b0], sb, L)
            assert cells == min(raw[a0], L) * min(raw[b0], L) and cells == (ma.max() + 1) * (mb.max() + 1)
            for m, s in ((ma, sa), (mb, sb)):
                for i in range(s): assert (m == m[i]).sum() == 1, (c, L)
            if q is None: y0, y1 = f0, f1
            else:
                assert np.array_equal(np.asarray(q.index).reshape(raw[a0], raw[b0]), ma[:, None] * (mb.max() + 1) + mb[None, :]), (c, L)
                y0, y1 = np.asarray(q(Factor(f0))), np.asarray(q(Factor(f1)))
            d = y1 - y0; assert abs(y0.sum() - len(enc)) < 1e-3 and abs(np.abs(d).sum() - 1) < 1e-4 and (np.abs(d) > .5).sum() == 1, (c, L)
    return n


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def generation_copy(ds, rng):
    import exp168_entry as E
    base = C.RESULT / 'tests/generation_copy' / ds; rel = synthetic_release(ds, rng, atoms=False)
    C.save(base / 'release' / 'release.json', rel)
    env = C.env(0); env.update(EXP149_SLOT='0')
    argv = ['--dataset', ds, '--public', '--out', str(base / 'exp165'), '--release', str(base / 'release')]
    code = ('import exp165_common as K; K.CORES = list(range(0, 28)); import exp165_entry as E; '   # EXP-165 code unchanged; cores 0-3 (not EXP-166's)
            f'E.generate({argv!r})')
    p = subprocess.run([str(C.AIM_PY), '-c', code], cwd=C.ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    keep = K.SEED_BASE; K.SEED_BASE = 1650000   # the EXP-165 public seeds, this test only
    try: E.generate(['--dataset', ds, '--public', '--out', str(base / 'exp168'), '--release', str(base / 'release')])
    finally: K.SEED_BASE = keep; K.patch()
    same = {arm: sha(C.run_dir(ds, arm, 0, base / 'exp165') / 'synthetic.csv') == sha(C.run_dir(ds, arm, 0, base / 'exp168') / 'synthetic.csv') for arm in C.ARMS}
    import gzip   # the gzip header holds the write time: compare the decompressed table
    unz = lambda run: hashlib.sha256(gzip.open(C.run_dir(ds, 'PT_MID', 0, run) / 'synthetic_discrete.csv.gz').read()).hexdigest()
    same['discrete'] = unz(base / 'exp165') == unz(base / 'exp168')
    assert all(same.values()), (ds, same)
    return same


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'
    rng = np.random.default_rng(168); rep = {}
    for ds in C.DATASETS: rep[ds] = dict(selection=selection(ds, rng), states=states(ds, rng), pair_resolution=pair_resolution(ds, rng))
    rep['edge_cases'] = edge_cases()
    for ds in ('magic', 'california_housing'): rep[ds]['generation_copy'] = generation_copy(ds, rng)
    C.save(C.RESULT / 'tests/validation.json', dict(passed=True, datasets=rep, data='public schemas, public fixture rows and synthetic bin edges only',
        finished_kst=C.now(), source_sha256={str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted((C.ROOT / 'scripts').glob('exp168_*.py'))}))
    print({ds: v for ds, v in rep.items()}, flush=True)


if __name__ == '__main__':
    run()
