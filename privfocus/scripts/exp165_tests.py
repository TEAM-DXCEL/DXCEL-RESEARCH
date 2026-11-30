"""EXP-165 public-only tests (aim env, CPU, public fixtures with synthetic PrivTree-like bins) -> tests/validation.json.

T1 identity: levels = (16,) gives the EXP-164 mechanism bit for bit (CoverageLateAIM + exp160 mixed query) and
   levels = (32,), late level 32 gives the EXP-147 CoverageLateAIM bit for bit (2 schemas, same seeded RNG).
T2 variants: per clique one variant per distinct resolution; the level-L map of a bin pair is the independently written
   order-preserving merge to min(bins, L) cells per axis; total mass kept; non-bin-pair cliques have exactly one variant.
T3 sensitivity: adding one record changes every variant's answer by exactly 1 in one cell (L1 = L2 = 1), so the
   score sensitivity max|w| of the exponential mechanism is the EXP-147 one.
"""
import os
import numpy as np
import exp165_common as K

C = K.patch()
import exp164_common as K164  # noqa: E402
import exp165_mechanism as R  # noqa: E402


def setting(ds, rng, sizes=None):
    import exp149_generate as G
    import exp131_132_atoms as A
    from exp149_release import fixture
    from mbi import Domain, Dataset
    src = C.folder(ds); schema, base_inv = C.read(src / 'schema.json'), C.read(src / 'inverse.json'); fields = schema['fields']
    rel = dict(columns={})
    for c in A.eligible(schema, base_inv):
        n = int(rng.integers(18, 33)) if sizes is None else sizes
        lo, hi = float(fields[c]['min']), float(fields[c]['max']) + (1. if fields[c]['type'] == 'int' else 0.)
        rel['columns'][c] = dict(edges=np.linspace(lo, hi, n + 1).tolist(), integer=fields[c]['type'] == 'int', n_bins=n)
    inv = G.binned_inverse(base_inv, rel); frame = fixture(schema); enc = A.baseline_encode(frame, schema, inv)
    raw = {c: len(v['values']) if v['kind'] == 'cat' else int(v['max'] - v['min'] + 1) if v['kind'] == 'integer' else len(v['edges']) - 1 for c, v in inv.items()}
    work = [(tuple(x['columns']), x['weight']) for x in C.read(src / 'workload.json')['pairs']]
    return schema, inv, raw, Domain.fromdict(raw), enc, work, Dataset


def identity(ds):
    import exp141_tests as T
    import exp147_common as C147
    import exp147_mechanism as M
    from aim_multires_exp068 import query_for as original
    T.clear_after_fit()
    schema, inv, raw, dom, enc, work, Dataset = setting(ds, np.random.default_rng(1651))
    pairs = C147.doc_pairs(ds); hp = dict(T.HP, rounds=len(raw) + 5); out = {}
    def go(build, seed, **kw):
        mech = build(schema, inv, np.random.default_rng(seed), hp, pairs, C147.RESERVE, seed, C147.COVERAGE_STRENGTH, C147.DEFER, **kw)
        _, synth = mech.run(Dataset(enc.to_dict('list'), dom), work, 64)
        return T.transcript(mech, synth), mech
    M.query_for = original; a32, _ = go(M.build, 7)
    b32, m32 = go(R.build, 7, levels=(32,), late_level=32)
    M.query_for = K164.mixed_query_for; a16, _ = go(M.build, 7)
    M.query_for = original
    b16, m16 = go(R.build, 7, levels=(16,), late_level=16)
    _, m3 = go(R.build, 7)
    out = dict(levels32_equals_exp147=bool(T.same(a32, b32)), levels16_equals_exp164_mechanism=bool(T.same(a16, b16)),
               differs_between_16_and_32=not T.same(a16, a32), rounds=len(m16.round_audit),
               default_levels_selected=sorted({str(r['level']) for r in m3.round_audit}))
    assert out['levels32_equals_exp147'] and out['levels16_equals_exp164_mechanism'], (ds, out)
    return out


def variants_and_sensitivity(ds, rng):
    from aim_multires_exp068 import compile_workload
    schema, inv, raw, dom, enc, work, Dataset = setting(ds, rng); fields = schema['fields']
    data = Dataset(enc.to_dict('list'), dom); row = {c: int(rng.integers(0, raw[c])) for c in raw}
    plus = Dataset({c: list(enc[c]) + [row[c]] for c in enc.columns}, dom); counts = dict(cliques=0, variants=0, bin_pairs=0)

    class Factor:
        def __init__(self, v): self.v = v
        def datavector(self): return self.v
    for c in compile_workload(work):
        vs = R.variants(c, dom, fields, inv, R.LEVELS); counts['cliques'] += 1; counts['variants'] += len(vs)
        if not K164.is_bin_pair(c, inv):
            assert len(vs) == 1 and vs[0][0] is None and vs[0][1] is None and vs[0][2] == dom.size(c); continue
        counts['bin_pairs'] += 1; a, b = c
        assert len({x[2] for x in vs}) == len(vs) and [x[0] for x in vs] == sorted([x[0] for x in vs], reverse=True)
        assert {x[2] for x in vs} == {min(raw[a], L) * min(raw[b], L) for L in R.LEVELS}
        f0, f1 = np.asarray(data.project(c).datavector(), float), np.asarray(plus.project(c).datavector(), float)
        for L, q, cells in vs:
            ma, mb = np.asarray(K164.independent_coarse(raw[a], L)), np.asarray(K164.independent_coarse(raw[b], L))
            if q is None:
                assert cells == raw[a] * raw[b] and ma.max() + 1 == raw[a] and mb.max() + 1 == raw[b]; y0, y1 = f0, f1
            else:
                assert np.array_equal(np.asarray(q.index).reshape(raw[a], raw[b]), ma[:, None] * (mb.max() + 1) + mb[None, :]), (c, L)
                y0, y1 = np.asarray(q(Factor(f0))), np.asarray(q(Factor(f1)))
            assert len(y0) == cells and abs(y0.sum() - len(enc)) < 1e-3
            d = y1 - y0; assert abs(np.abs(d).sum() - 1) < 1e-4 and abs(np.sqrt((d ** 2).sum()) - 1) < 1e-4 and (np.abs(d) > .5).sum() == 1, (c, L)
    return counts


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'
    rng = np.random.default_rng(165); rep = {}
    for ds in C.DATASETS: rep[ds] = dict(variants=variants_and_sensitivity(ds, rng))
    for ds in ('magic', 'california_housing'): rep[ds]['identity'] = identity(ds)
    C.save(C.RESULT / 'tests/validation.json', dict(passed=True, datasets=rep, levels=list(R.LEVELS), late_level=R.LATE_LEVEL,
        sensitivity='every (clique, level) answer changes by exactly 1 in one cell when a record is added: score sensitivity max|w| as EXP-147',
        data='public schemas, public fixture rows and synthetic bin edges only', finished_kst=C.now(),
        source_sha256={str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted((C.ROOT / 'scripts').glob('exp165_*.py'))}))
    print({ds: v for ds, v in rep.items()}, flush=True)


if __name__ == '__main__':
    run()
