"""EXP-165 registration, pre-query freeze and authorization record.
  setup      protocol.json = EXP-164 protocol with the resolution block and the verdict (refuses if registered)
  freeze     requires every test record; hashes import closure, inputs, raw splits, controls, protocol
  authorize  writes authorization_private.json with the user's message
"""
import argparse
import exp165_common as K

C = K.patch()
import exp164_setup as U164  # noqa: E402  (CONTROLS paths only; its module-level K.patch() is idempotent here)

TESTS = ['validation.json', 'public_generation.json', 'supervisor.json', 'summary_selftest.json']
CONTROLS = dict({k: U164.CONTROLS[k] for k in ('PT32_UNIF', 'PT16_UNIF', 'AMIX_UNIF')},
                PTMIX_UNIF=lambda d, r: K.E164 / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
                PTMIX_MID=lambda d, r: K.E164 / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json')


def setup():
    assert not C.PROTOCOL.exists() and not (C.RESULT / 'runs').exists() and not (C.RESULT / 'releases').exists(), 'EXP-165 already registered'
    old = C.read(K.E164 / 'protocol.json'); assert C.read(K.E164 / 'supervisor_status.json')['stage'] == '생성·평가·요약 완료'
    for name, fp in CONTROLS.items():
        for ds in C.DATASETS:
            for r in range(5): assert fp(ds, r).is_file(), (name, ds, r)
    keep = ('epsilon', 'delta', 'rho_total', 'adjacency', 'datasets', 'arms', 'repetitions', 'planned_dp_runs', 'planned_outputs', 'inputs', 'synthetic_n',
            'common_n', 'privtree', 'aim', 'documentation_pairs', 'reserve_fraction_of_rho', 'coverage_strength', 'defer_coverage_annealing', 'evaluation')
    cfg = dict(experiment='EXP-165', created_kst=C.now(), approved_for_private_run=False,
        private_run_requires='authorization_private.json written only after the user approval and passing public tests',
        user_request='2026-11-17 "진행하면서 ppsyn도 준비해" (A on top of EXP-164: pair resolution chosen by the AIM selection; PPSyn comparison prepared in parallel)',
        **{k: old[k] for k in keep}, labels=C.LABELS,
        resolution=dict(levels=list(K.LEVELS), late_level=K.LATE_LEVEL,
            rule='every pair of two numeric bin columns is a candidate once per level L: measured on min(bins, L) merged cells per axis; '
                 'identical variants kept once; the exponential mechanism of AIM chooses (clique, level) with the usual score computed on that variant',
            privacy='each variant answer changes by 1 in one cell per record: score sensitivity max|w| and eps^2/8 cost unchanged; no extra mechanism, no extra budget',
            unchanged='PrivTree release (10% of rho), coverage bonus, annealing rule, model-size filter (per clique), late pairs at level 16, accounting',
            code='exp165_mechanism.ResolutionAIM (CoverageLateAIM.run copied, changes marked # RES)',
            relation_to_exp164='levels = (16,) is the EXP-164 mechanism bit for bit (tests/validation.json)'),
        decoding=old['decoding'] | dict(seed_base=C.SEED_BASE),
        controls=dict(PTMIX='EXP-164 PT_UNIF / PT_MID (fixed level 16)', PT32_UNIF='EXP-149', PT16_UNIF='EXP-155 b16', AMIX_UNIF='EXP-161', reps='rep0-4 of each'),
        verdict=dict(
            bootstrap=dict(draws=10000, seed=165000, kind='independent (different DP runs)'),
            cells21='7 datasets x {xgb_cn (Housing xgb_rmse), wsd3, spear}; EXP-149 labels: R1 better>worse and worse<=2; R3 worse>better+2; else R2; no combined score',
            P3='main: PTRES_UNIF vs PTMIX_UNIF (same binning and mechanism; fixed level 16 vs selected level); reference MID',
            P4='secondary: PTRES_UNIF vs PT32_UNIF, vs PT16_UNIF, vs AMIX_UNIF',
            monitoring=['wsd1 PTRES - PTMIX (UNIF) per dataset, datasets with interval > 0 or < 0', '1-way re-measurement rounds and numeric x numeric measurements per run',
                        'share of numeric-pair selections at each level, and mean level in the first vs second half of the rounds (coarse-to-fine?)',
                        'Housing wsd1 / wsd3 per run (the weakness seen in EXP-160/161/164)'],
            decision='"effective" (ResolutionAIM becomes the method) iff P3 label is R1; "not effective" iff R3; otherwise "inconclusive" and the simpler EXP-164 rule is kept',
            method_freeze='this is the last method change on the 7 development datasets; afterwards the method is frozen and checked on new datasets and an epsilon curve',
            all_reps=True),
        execution=dict(device='CPU only', cores=C.CORES, workers=C.WORKERS, cores_per_worker=4, jax_platforms='cpu', private_auto_retry=False,
                       checkpoint=False, other_sessions_untouched='cores 32-35 left to EXP-163 (another session)', gpu_used=False),
        result_tables_modified=False)
    C.save(C.PROTOCOL, cfg); print('Registered EXP-165', flush=True)


def freeze():
    assert not C.FREEZE.exists() and not list((C.RESULT / 'releases').glob('*/rep*/private_started.json'))
    for n in TESTS: assert C.read(C.RESULT / 'tests' / n)['passed'], n
    v = C.read(C.RESULT / 'tests/validation.json')
    for rel, h in v['source_sha256'].items():
        if rel.endswith(('exp165_common.py', 'exp165_entry.py', 'exp165_mechanism.py')): assert C.sha(C.ROOT / rel) == h, 'tests ran on other source: ' + rel
    cfg = C.read(C.PROTOCOL); cfg['public_validation_passed'] = True; cfg['public_tests'] = TESTS; C.save(C.PROTOCOL, cfg)
    from exp122_setup import closure
    S = C.ROOT / 'scripts'
    paths = closure(list(S.glob('exp165_*.py')) + list(S.glob('exp164_*.py')) + list(S.glob('exp149_*.py')) + [S / n for n in (
        'exp160_common.py', 'exp147_mechanism.py', 'exp147_common.py', 'exp141_mechanism.py', 'exp138_lists.py', 'aim_multires_exp068.py',
        'privtree_public.py', 'exp131_132_atoms.py', 'exp131_132_common.py', 'exp102_baseline_secret_rng.py', 'exp139_evaluate.py', 'exp139_common.py',
        'exp114_evaluate.py', 'exp114_common.py', 'eval_v3.py', 'eval_v3_runner.py', 'exp149_summary.py', 'exp156_pair_diagnosis.py')])
    for folder in (C.ROOT / 'third_party/aim-reference-exp022', C.ROOT / '.runtime/exp034_deps'): paths.update(folder.rglob('*.py'))
    import glob
    from pathlib import Path
    paths.update(Path(p) for p in glob.glob(str(C.ROOT / '.runtime/envs/dpmm/lib/python*/site-packages/dpmm/processing/binners.py')))
    for ds in C.DATASETS:
        for n in ('schema.json', 'domain.json', 'inverse.json', 'workload.json', 'train.csv', 'train_discrete.csv'): paths.add(C.folder(ds) / n)
    paths.update([C.BINDINGS, C.ROOT / 'results/exp114_five_dataset_benchmark/protocol.json', K.E164 / 'protocol.json'])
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
    C.save(C.AUTH, dict(approved=True, approved_kst=C.now(), user_message=quote, scope='35 private DP runs (PrivTree release + generation, 7 datasets x 5) + 70 evaluations',
                        protocol_sha256=C.sha(C.PROTOCOL), freeze_sha256=C.sha(C.FREEZE)))
    print('AUTHORIZED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'freeze', 'authorize']); p.add_argument('--quote', default=''); a = p.parse_args()
    {'setup': setup, 'freeze': freeze, 'authorize': lambda: authorize(a.quote)}[a.mode]()
