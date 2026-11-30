"""EXP-170 registration, pre-query freeze and authorization record.
  setup      protocol.json = EXP-168 protocol with the tree-input change and the verdict (refuses if registered)
  freeze     requires every test record; hashes import closure, inputs, raw splits, controls, protocol
  authorize  writes authorization_private.json with the user's message
"""
import argparse
import exp170_common as K

C = K.patch()
import exp168_setup as U168  # noqa: E402  (CONTROLS paths only; its module-level patch() is idempotent here)

TESTS = ['validation.json', 'public_generation.json', 'supervisor.json', 'summary_selftest.json']
CONTROLS = dict(U168.CONTROLS,
                ATOM_UNIF=lambda d, r: K.E168 / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
                ATOM_MID=lambda d, r: K.E168 / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json')
SYNTHETIC = dict(U168.SYNTHETIC, ATOM_UNIF=lambda d, r: K.E168 / 'runs' / d / 'PT_UNIF' / f'rep{r}' / 'synthetic.csv')


def setup():
    assert not C.PROTOCOL.exists() and not (C.RESULT / 'runs').exists() and not (C.RESULT / 'releases').exists(), 'EXP-170 already registered'
    old = C.read(K.E168 / 'protocol.json'); assert C.read(K.E168 / 'supervisor_status.json')['stage'] == '생성·평가·요약 완료'
    for fp in list(CONTROLS.values()) + list(SYNTHETIC.values()):
        for ds in C.DATASETS:
            for r in range(5): assert fp(ds, r).is_file(), (ds, r)
    keep = ('epsilon', 'delta', 'rho_total', 'adjacency', 'datasets', 'arms', 'repetitions', 'planned_dp_runs', 'planned_outputs', 'inputs', 'synthetic_n',
            'common_n', 'aim', 'documentation_pairs', 'reserve_fraction_of_rho', 'coverage_strength', 'defer_coverage_annealing', 'evaluation', 'resolution')
    sv = dict(old['special_values'], code='scripts/exp170_atoms.py (release); exp168_atoms encode/decode; exp168_entry unchanged')
    pt = dict(old['privtree'], input='ALL rows of the column (as PTRES); kept codes are taken out of their bins afterwards',
              theta='public_n / (32 - #kept) (public_n / 32 without a kept code, exactly as PTRES)',
              post_processing='integer bins whose integers are all kept codes are merged into the neighbouring bin')
    cfg = dict(experiment='EXP-170', created_kst=C.now(), approved_for_private_run=False,
        private_run_requires='authorization_private.json written only after the user approval and passing public tests',
        user_request='2026-11-19 "그 실험 진행해줘" (after EXP-168: build the tree on all rows, then take the special codes out of their bins)',
        **{k: old[k] for k in keep}, labels=C.LABELS, privtree=pt, special_values=sv,
        change_from_EXP168='PrivTree input: rows that are not a kept code -> all rows; theta n_c / (32 - #kept) -> public_n / (32 - #kept); '
                           'code-only integer bins merged. Selection, budgets (1% + 9% + 90%), mechanism, encoding, decoding unchanged',
        decoding=dict(old['decoding'], seed_base=C.SEED_BASE),
        controls=dict(PTRES='EXP-165 PT_UNIF / PT_MID (the adopted method)', ATOM='EXP-168 PT_UNIF / PT_MID (special rows removed before the tree)',
                      AMIX_UNIF='EXP-161', PT32_UNIF='EXP-149', reps='rep0-4 of each'),
        verdict=dict(
            bootstrap=dict(draws=10000, seed=170000, kind='independent (different DP runs)'),
            cells21='7 datasets x {xgb_cn (Housing xgb_rmse), wsd3, spear}; EXP-149 labels: R1 better>worse and worse<=2; R3 worse>better+2; else R2; no combined score',
            Q1='main: FULL_UNIF vs PTRES_UNIF; reference MID',
            Q2='FULL_UNIF vs ATOM_UNIF (does building the tree on all rows remove the EXP-168 wsd3 losses: Default, Shoppers)',
            Q3='FULL_UNIF vs AMIX_UNIF', Q4='FULL_UNIF vs PT32_UNIF',
            monitoring=['special-value share error per dataset (FULL vs PTRES, FULL vs ATOM), bootstrap', 'wsd1 FULL - PTRES and FULL - ATOM (UNIF) per dataset',
                        'per candidate column 1-way Wasserstein / public range', 'kept codes per run, PrivTree bins per column, merged code-only bins',
                        'decoding collisions moved / left'],
            decision='"adopt" iff Q1 label is R1, or Q1 has 0 worse cells and the special-value share error interval (FULL - PTRES) is below 0 '
                     'in at least one dataset and above 0 in none; otherwise "keep PTRES" (same rule as EXP-168)',
            all_reps=True),
        execution=dict(device='CPU only', cores=C.CORES, workers=C.WORKERS, cores_per_worker=4, jax_platforms='cpu', private_auto_retry=False,
                       checkpoint=False, other_sessions_untouched='cores 32-63 left to other sessions', gpu_used=False),
        result_tables_modified=False)
    C.save(C.PROTOCOL, cfg); print('Registered EXP-170', flush=True)


def freeze():
    assert not C.FREEZE.exists() and not list((C.RESULT / 'releases').glob('*/rep*/private_started.json'))
    for n in TESTS: assert C.read(C.RESULT / 'tests' / n)['passed'], n
    v = C.read(C.RESULT / 'tests/validation.json')
    for rel, h in v['source_sha256'].items(): assert C.sha(C.ROOT / rel) == h, 'tests ran on other source: ' + rel
    cfg = C.read(C.PROTOCOL); cfg['public_validation_passed'] = True; cfg['public_tests'] = TESTS; C.save(C.PROTOCOL, cfg)
    from exp122_setup import closure
    S = C.ROOT / 'scripts'
    paths = closure(list(S.glob('exp170_*.py')) + list(S.glob('exp168_*.py')) + list(S.glob('exp165_*.py')) + list(S.glob('exp164_*.py')) + list(S.glob('exp149_*.py')) + [S / n for n in (
        'exp160_common.py', 'exp147_mechanism.py', 'exp147_common.py', 'exp141_mechanism.py', 'exp138_lists.py', 'aim_multires_exp068.py',
        'privtree_public.py', 'exp131_132_atoms.py', 'exp131_132_common.py', 'exp102_baseline_secret_rng.py', 'exp139_evaluate.py', 'exp139_common.py',
        'exp114_evaluate.py', 'exp114_common.py', 'eval_v3.py', 'eval_v3_runner.py', 'exp149_summary.py', 'exp156_pair_diagnosis.py')])
    for folder in (C.ROOT / 'third_party/aim-reference-exp022', C.ROOT / '.runtime/exp034_deps'): paths.update(folder.rglob('*.py'))
    import glob
    from pathlib import Path
    paths.update(Path(p) for p in glob.glob(str(C.ROOT / '.runtime/envs/dpmm/lib/python*/site-packages/dpmm/processing/binners.py')))
    for ds in C.DATASETS:
        for n in ('schema.json', 'domain.json', 'inverse.json', 'workload.json', 'train.csv', 'train_discrete.csv'): paths.add(C.folder(ds) / n)
    paths.update([C.BINDINGS, C.ROOT / 'results/exp114_five_dataset_benchmark/protocol.json', K.E165 / 'protocol.json', K.E168 / 'protocol.json'])
    gen = {str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted(paths) if p.is_file() and p.is_relative_to(C.ROOT)}
    full = dict(gen)
    for ds in C.DATASETS:
        for n in ('holdout.csv', 'test.csv'): full[str((C.folder(ds) / n).relative_to(C.ROOT))] = C.sha(C.folder(ds) / n)
        for fp in list(CONTROLS.values()) + list(SYNTHETIC.values()):
            for r in range(5): full[str(fp(ds, r).relative_to(C.ROOT))] = C.sha(fp(ds, r))
    C.save(C.FREEZE, dict(frozen_kst=C.now(), protocol_sha256=C.sha(C.PROTOCOL), generation_sha256=gen, sha256=full, private_queries_before_freeze=0, public_tests=TESTS))
    print('FROZEN', len(gen), len(full), flush=True)


def authorize(quote):
    assert C.FREEZE.exists() and not C.AUTH.exists()
    C.verify(); C.verify(evaluation=True)
    C.save(C.AUTH, dict(approved=True, approved_kst=C.now(), user_message=quote,
                        scope='35 private DP runs (special-value selection + PrivTree on all rows + generation, 7 datasets x 5) + 70 evaluations',
                        protocol_sha256=C.sha(C.PROTOCOL), freeze_sha256=C.sha(C.FREEZE)))
    print('AUTHORIZED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'freeze', 'authorize']); p.add_argument('--quote', default=''); a = p.parse_args()
    {'setup': setup, 'freeze': freeze, 'authorize': lambda: authorize(a.quote)}[a.mode]()
