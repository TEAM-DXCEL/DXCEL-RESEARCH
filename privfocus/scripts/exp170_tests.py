"""EXP-170 public-only tests (dpmm env, CPU; public schemas and public fixture rows) -> tests/validation.json.

T1 merge: integer bins whose integers are all kept codes are merged into a neighbour; other bins and float columns unchanged.
T2 release on the 7 public schemas (public fixture, public RNG): the release used is exp170_atoms.release (patched into
   exp168_atoms); every tree is built on all rows (journal), bins <= 32 - #kept, theta = public_n / (32 - #kept), edges a
   subset of the tree edges with the public bounds kept, no remaining code-only integer bin, states <= 32, budget
   rho_sel + k eps_c^2 / 2 = 10% of rho; selection identical to EXP-168 (same candidates, sigma, threshold).
Encoding, decoding and the mechanism are the EXP-168 code (tested in EXP-168 tests/validation.json).
"""
import math
import numpy as np
import exp170_common as K

C = K.patch()
import exp168_atoms as X  # noqa: E402
import exp170_atoms as F  # noqa: E402


def merge_cases():
    e, m = F.merge_code_only_bins([-5., -1., 1., 3., 10.], [-1., 0.], True); assert e == [-5., -1., 3., 10.] and m == 1, e  # [-1,1) = {-1,0} -> into [1,3)
    e, m = F.merge_code_only_bins([0., 1., 2., 10.], [0.], True); assert e == [0., 2., 10.] and m == 1, e                     # [0,1) = {0}
    e, m = F.merge_code_only_bins([-3., 0., 0.5, 1., 4.], [0.], True); assert e == [-3., 0., 4.] and m == 2, e               # [0,0.5) = {0} -> [0,1) = {0} -> into [1,4)
    e, m = F.merge_code_only_bins([5., 9., 10.], [9.], True); assert e == [5., 10.] and m == 1, e                              # last bin [9,10) = {9}
    e, m = F.merge_code_only_bins([0., 1., 2.], [0.], False); assert e == [0., 1., 2.] and m == 0                                # float column untouched
    e, m = F.merge_code_only_bins([0., 4., 9.], [], True); assert e == [0., 4., 9.] and m == 0
    return dict(passed=True, cases=6)


def release(ds):
    import exp131_132_atoms as A
    from exp149_release import fixture
    assert X.release is F.release
    src = C.folder(ds); schema, inv = C.read(src / 'schema.json'), C.read(src / 'inverse.json'); rho = C.read(C.PROTOCOL)['rho_total']
    frame = fixture(schema); journal = []
    rel = X.release(frame, schema, inv, rho, C.public_n(ds), np.random.default_rng(170), journal)
    sel = X.select(frame, schema, A.eligible(schema, inv), K.K168.SELECTION_FRACTION * rho, np.random.default_rng(170), [])
    assert rel['atom_selection']['rows'] == sel['rows'] and rel['atom_selection']['threshold'] == sel['threshold']
    assert abs(rel['rho_tree_recomputed'] - .1 * rho) < 1e-12 and abs(rel['rho_privtree'] - K.K168.TREE_FRACTION * rho) < 1e-12
    trees = [j for j in journal if j['operation'] == 'privtree_column']; assert len(trees) == rel['k'] and all(j['tree_input'] == 'all rows' for j in trees)
    for c, r in rel['columns'].items():
        a = len(r['atoms']); f = schema['fields'][c]
        assert r['tree_bins'] <= 32 - a and r['n_bins'] == r['tree_bins'] - r['code_only_bins_merged'] and r['states'] == a + r['n_bins'] <= 32
        assert abs(r['theta'] - C.public_n(ds) / (32 - a)) < 1e-9 and r['edges'][0] == r['lower'] and r['edges'][-1] == r['upper']
        if f['type'] == 'int' and a:
            codes = {int(x) for x in r['atoms']}
            for lo, hi in zip(r['edges'], r['edges'][1:]):
                ints = set(range(math.ceil(lo), math.ceil(hi)))
                assert not (ints and ints <= codes), (ds, c, lo, hi)
    return dict(kept=rel['atoms'], tree_bins={c: r['tree_bins'] for c, r in rel['columns'].items()},
                merged={c: r['code_only_bins_merged'] for c, r in rel['columns'].items() if r['code_only_bins_merged']})


def run():
    rep = dict(merge=merge_cases())
    for ds in C.DATASETS: rep[ds] = release(ds)
    C.save(C.RESULT / 'tests/validation.json', dict(passed=True, results=rep, data='public schemas and public fixture rows only', finished_kst=C.now(),
        source_sha256={str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted((C.ROOT / 'scripts').glob('exp170_*.py'))}))
    print(rep, flush=True)


if __name__ == '__main__':
    run()
