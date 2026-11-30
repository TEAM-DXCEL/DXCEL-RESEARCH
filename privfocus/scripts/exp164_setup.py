"""EXP-164 registration, query test, pre-query freeze and authorization record.

  setup        protocol.json (EXP-149 release settings + EXP-147 mechanism settings + EXP-160 pair resolution, verdict)
  test-query   (aim env) public schemas with synthetic PrivTree-like edges (2..32 bins, random): coarse = 32 gives the
               unaggregated query for every candidate; coarse = 16 changes exactly the bin x bin pairs with a column over
               16 bins, to min(size, 16) cells per axis by an order-preserving many-to-one map equal to an independently
               written rule, mass kept; the bin x bin pair sets equal those of EXP-160/161 (same columns)
  freeze       requires every test record; hashes import closure, inputs, raw splits, controls, protocol
  authorize    writes authorization_private.json with the user's message
"""
import argparse
import numpy as np
import exp164_common as K

C = K.patch()

TESTS = ['query.json', 'public_generation.json', 'supervisor.json', 'summary_selftest.json']
R = C.ROOT / 'results'
E160, E161, E154, E155 = R / 'exp160_covlate_mixed_resolution', R / 'exp161_autolate_mixed_resolution', R / 'exp154_uniform_redecoding', R / 'exp155_privtree_bin_cap/b16'
CONTROLS = dict(
    PT32_UNIF=lambda d, r: K.E149 / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
    PT32_MID=lambda d, r: K.E149 / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json',
    PT16_UNIF=lambda d, r: E155 / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
    AMIX_UNIF=lambda d, r: E161 / 'redecode/evaluation/AMIX' / d / 'UNIF_REP' / f'rep{r}' / 'flat_metrics.json',
    AMIX_MID=lambda d, r: E161 / 'evaluation' / d / 'AUTOLATE' / f'rep{r}' / 'flat_metrics.json',
    MIX_UNIF=lambda d, r: E160 / 'redecode/evaluation/MIX' / d / 'UNIF_REP' / f'rep{r}' / 'flat_metrics.json',
    MIX_MID=lambda d, r: E160 / 'evaluation' / d / 'COVLATE' / f'rep{r}' / 'flat_metrics.json')
BIN_PAIRS = dict(acs_mobility_ca=3, default_credit=91, bank_marketing=10, shoppers=45, adult=6, magic=45, california_housing=36)  # EXP-160/161 tests


def setup():
    assert not C.PROTOCOL.exists() and not (C.RESULT / 'runs').exists() and not (C.RESULT / 'releases').exists(), 'EXP-164 already registered'
    p149, p147 = C.read(K.E149 / 'protocol.json'), C.read(K.E147 / 'protocol.json')
    assert p149['rho_total'] == p147['rho_total'] and p149['synthetic_n'] == p147['synthetic_n'] and p149['aim'] == p147['aim']
    for name, fp in CONTROLS.items():
        for ds in C.DATASETS:
            for r in range(5): assert fp(ds, r).is_file(), (name, ds, r)
    cfg = dict(experiment='EXP-164', created_kst=C.now(), approved_for_private_run=False,
        private_run_requires='authorization_private.json written only after the user approval and passing public tests',
        user_request='2026-11-16 "2 진행해" (item 2 of the plan: PrivTree binning + our relation measurement, to test whether the numeric representation contributes)',
        epsilon=1., delta=1e-6, rho_total=p149['rho_total'], adjacency='row add/remove', datasets=list(C.DATASETS), arms=list(C.ARMS), labels=C.LABELS,
        repetitions=5, planned_dp_runs=35, planned_outputs=70, inputs=p149['inputs'], synthetic_n=p149['synthetic_n'], common_n=p149['common_n'],
        privtree=p149['privtree'], aim=p147['aim'], documentation_pairs=p147['documentation_pairs'],
        reserve_fraction_of_rho=p147['reserve_fraction_of_rho'], coverage_strength=p147['coverage_strength'],
        defer_coverage_annealing=p147['defer_coverage_annealing'],
        mechanism=dict(binning='exp149_release.main unchanged: PrivTree, 10% of rho split equally over the equal-width bin columns, <= 32 bins, public theta',
                       generation='exp147_mechanism.CoverageLateAIM unchanged (COVERAGE_DEFER + late documentation pairs, 5% reserve) with rho = 90% of rho_total',
                       pair_resolution='exp160_common.mixed_query_for: a pair of two bin columns is measured on min(bins, 16) merged cells per axis '
                                       '(order-preserving merge of the PrivTree bins; PGM domain and 1-way stay at the PrivTree bins)',
                       sensitivity='each record in exactly one cell: add/remove L2 sensitivity 1; zCDP = rho_tree + EXP-147 ledger',
                       difference_from_EXP149='reference AIM loop -> CoverageLateAIM (SL-AIM loop + coverage defer + late pairs) + mixed pair resolution',
                       difference_from_EXP161='numeric representation: DP-chosen LIN/SL/AL with special-code cells (1% of rho) -> PrivTree bins (10% of rho); '
                                              'the mechanism code and its settings are the same'),
        decoding=dict(PT_UNIF='uniform inside the bin (exp149_generate.decode); primary', PT_MID='bin midpoint', seed_base=C.SEED_BASE),
        evaluation=p149['evaluation'],
        controls=dict(PT32='EXP-149 PT_UNIF / PT_MID (PrivTree + reference AIM)', PT16_UNIF='EXP-155 b16', AMIX='EXP-161 (UNIF_REP re-decoding, MID)',
                      MIX='EXP-160 (UNIF_REP re-decoding, MID)', reps='rep0-4 of each'),
        verdict=dict(
            bootstrap=dict(draws=10000, seed=164000, kind='independent (different DP runs)'),
            cells21='7 datasets x {xgb_cn (Housing xgb_rmse), wsd3, spear}; EXP-149 labels: R1 better>worse and worse<=2; R3 worse>better+2; else R2; no combined score',
            Q1='main: AMIX_UNIF vs PTMIX_UNIF (same relation measurement, representation differs). R1 -> "representation contributes"; '
               'R3 -> "PrivTree binning is better under the same relation measurement"; R2 -> "no evidence that our representation matters; '
               'the claim is limited to the relation measurement (and to the smaller budget share 1% vs 10% and the handling of special values, reported separately)"',
            Q1b='MIX_UNIF vs PTMIX_UNIF (manual SL representation); MID references for Q1 and Q1b',
            Q2='PTMIX_UNIF vs PT32_UNIF (same PrivTree binning, relation measurement differs): does our relation measurement transfer to another binning?',
            Q3='PTMIX_UNIF vs PT16_UNIF (reference)',
            reported_separately=['numeric x numeric 2-way measurements and 1-way re-measurement rounds per run (PTMIX, AMIX, MIX)', 'wsd1 AMIX - PTMIX (UNIF)',
                                 'PrivTree bins per column', 'MIA'],
            all_reps=True, note='same 7 development datasets as EXP-147-161; AMIX/MIX settings were chosen on these datasets, PrivTree settings are the literature defaults'),
        execution=dict(device='CPU only', cores=C.CORES, workers=C.WORKERS, cores_per_worker=4, jax_platforms='cpu', private_auto_retry=False,
                       checkpoint=False, other_sessions_untouched='cores 32-35 left to EXP-163 (another session)', gpu_used=False),
        result_tables_modified=False)
    C.save(C.PROTOCOL, cfg); print('Registered EXP-164', flush=True)


def test_query():
    import exp149_generate as G
    from mbi import Domain
    from aim_multires_exp068 import query_for, compile_workload
    import exp131_132_atoms as A
    rng = np.random.default_rng(164); rows = []

    class Factor:
        def __init__(self, v): self.v = v
        def datavector(self): return self.v
    for ds in C.DATASETS:
        src = C.folder(ds); schema, base_inv = C.read(src / 'schema.json'), C.read(src / 'inverse.json'); fields = schema['fields']
        cols = A.eligible(schema, base_inv); assert sorted(cols) == sorted(c for c, v in base_inv.items() if v['kind'] == 'bin'), ds
        work = [(tuple(x['columns']), x['weight']) for x in C.read(src / 'workload.json')['pairs']]; cand = list(compile_workload(work))
        changed_total = 0
        for trial, sizes in enumerate((None, 32, 16, 5)):   # None = random 2..32 bins per column
            rel = dict(columns={})
            for c in cols:
                n = int(rng.integers(2, 33)) if sizes is None else sizes
                lo, hi = float(fields[c]['min']), float(fields[c]['max']) + (1. if fields[c]['type'] == 'int' else 0.)
                rel['columns'][c] = dict(edges=np.linspace(lo, hi, n + 1).tolist(), integer=fields[c]['type'] == 'int', n_bins=n)
            inv = G.binned_inverse(base_inv, rel)
            raw = {c: len(v['values']) if v['kind'] == 'cat' else int(v['max'] - v['min'] + 1) if v['kind'] == 'integer' else len(v['edges']) - 1 for c, v in inv.items()}
            domain = Domain.fromdict(raw); binpairs = changed = 0
            for c in cand:
                q0, n0 = query_for(c, domain, fields, inv, False); q32, n32 = K.mixed_query_for(c, domain, fields, inv, False, coarse=32)
                assert q0 is None and q32 is None and n0 == n32 == domain.size(c), c
                q, n = K.mixed_query_for(c, domain, fields, inv, False)
                assert K.expected_cells(c, raw, inv) == (q is not None, n), c
                bp = K.is_bin_pair(c, inv); binpairs += bp
                if not bp or all(raw[x] <= 16 for x in c):
                    assert q is None and n == n0, c; continue
                changed += 1; a, b = c; ma, mb = np.asarray(K.independent_coarse(raw[a])), np.asarray(K.independent_coarse(raw[b]))
                index = np.asarray(q.index); assert n == (ma.max() + 1) * (mb.max() + 1) == min(raw[a], 16) * min(raw[b], 16)
                assert np.array_equal(index.reshape(raw[a], raw[b]), ma[:, None] * (mb.max() + 1) + mb[None, :]), c
                assert (np.diff(ma) >= 0).all() and (np.diff(mb) >= 0).all()
                v = rng.random(raw[a] * raw[b]); got = np.asarray(q(Factor(v)))
                want = np.zeros(n); np.add.at(want, index, v); assert np.allclose(got, want, atol=1e-4) and abs(got.sum() - v.sum()) < 1e-3
                assert q.norm_sq == int(np.bincount(index, minlength=n).max())
            assert binpairs == BIN_PAIRS[ds], (ds, binpairs)
            if sizes == 32: assert changed == binpairs
            if sizes in (16, 5): assert changed == 0
            changed_total += changed
        rows.append(dict(dataset=ds, candidates=len(cand), bin_columns=len(cols), bin_pairs=binpairs, changed_over_trials=changed_total))
    C.save(C.RESULT / 'tests/query.json', dict(passed=True, datasets=rows, data='public schemas and synthetic edges only', finished_kst=C.now(),
        source_sha256={str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted((C.ROOT / 'scripts').glob('exp164_*.py')) + [C.ROOT / 'scripts/exp160_common.py']}))
    print(rows, flush=True)


def freeze():
    assert not C.FREEZE.exists() and not list((C.RESULT / 'releases').glob('*/rep*/private_started.json'))
    for n in TESTS: assert C.read(C.RESULT / 'tests' / n)['passed'], n
    v = C.read(C.RESULT / 'tests/query.json')
    for rel, h in v['source_sha256'].items():
        if rel.endswith(('exp164_common.py', 'exp164_entry.py', 'exp160_common.py')): assert C.sha(C.ROOT / rel) == h, 'tests ran on other source: ' + rel
    cfg = C.read(C.PROTOCOL); cfg['public_validation_passed'] = True; cfg['public_tests'] = TESTS; C.save(C.PROTOCOL, cfg)
    from exp122_setup import closure
    S = C.ROOT / 'scripts'
    paths = closure(list(S.glob('exp164_*.py')) + list(S.glob('exp149_*.py')) + [S / n for n in (
        'exp160_common.py', 'exp147_mechanism.py', 'exp147_common.py', 'exp141_mechanism.py', 'exp138_lists.py', 'aim_multires_exp068.py',
        'privtree_public.py', 'exp131_132_atoms.py', 'exp131_132_common.py', 'exp102_baseline_secret_rng.py', 'exp139_evaluate.py', 'exp139_common.py',
        'exp114_evaluate.py', 'exp114_common.py', 'eval_v3.py', 'eval_v3_runner.py', 'exp149_summary.py', 'exp156_pair_diagnosis.py')])
    for folder in (C.ROOT / 'third_party/aim-reference-exp022', C.ROOT / '.runtime/exp034_deps'): paths.update(folder.rglob('*.py'))
    import glob
    from pathlib import Path
    paths.update(Path(p) for p in glob.glob(str(C.ROOT / '.runtime/envs/dpmm/lib/python*/site-packages/dpmm/processing/binners.py')))
    for ds in C.DATASETS:
        for n in ('schema.json', 'domain.json', 'inverse.json', 'workload.json', 'train.csv', 'train_discrete.csv'): paths.add(C.folder(ds) / n)
    paths.update([C.BINDINGS, C.ROOT / 'results/exp114_five_dataset_benchmark/protocol.json', K.E149 / 'protocol.json', K.E147 / 'protocol.json'])
    gen = {str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted(paths) if p.is_file() and p.is_relative_to(C.ROOT)}
    full = dict(gen)
    for ds in C.DATASETS:
        for n in ('holdout.csv', 'test.csv'): full[str((C.folder(ds) / n).relative_to(C.ROOT))] = C.sha(C.folder(ds) / n)
        for fp in CONTROLS.values():
            for r in range(5): full[str(fp(ds, r).relative_to(C.ROOT))] = C.sha(fp(ds, r))
    C.save(C.FREEZE, dict(frozen_kst=C.now(), protocol_sha256=C.sha(C.PROTOCOL), generation_sha256=gen, sha256=full, private_queries_before_freeze=0, public_tests=TESTS))
    print('FROZEN', len(gen), len(full), flush=True)


def authorize(quote):
    assert C.FREEZE.exists() and not C.AUTH.exists()
    C.verify(); C.verify(evaluation=True)
    C.save(C.AUTH, dict(approved=True, approved_kst=C.now(), user_message=quote,
                        scope='35 private DP runs (PrivTree release + generation, 7 datasets x 5) + 70 evaluations',
                        protocol_sha256=C.sha(C.PROTOCOL), freeze_sha256=C.sha(C.FREEZE)))
    print('AUTHORIZED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'test-query', 'freeze', 'authorize'])
    p.add_argument('--quote', default=''); a = p.parse_args()
    {'setup': setup, 'test-query': test_query, 'freeze': freeze, 'authorize': lambda: authorize(a.quote)}[a.mode]()
