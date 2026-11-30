"""EXP-168 registration, pre-query freeze and authorization record.
  setup      protocol.json = EXP-165 protocol with the special-value block and the verdict (refuses if registered)
  freeze     requires every test record; hashes import closure, inputs, raw splits, controls, protocol
  authorize  writes authorization_private.json with the user's message
"""
import argparse
import exp168_common as K

C = K.patch()
import exp164_setup as U164  # noqa: E402  (CONTROLS paths only; its module-level patch() is idempotent here)

TESTS = ['validation.json', 'public_generation.json', 'supervisor.json', 'summary_selftest.json']
CONTROLS = dict({k: U164.CONTROLS[k] for k in ('PT32_UNIF', 'AMIX_UNIF')},
                PTRES_UNIF=lambda d, r: K.E165 / 'evaluation' / d / 'PT_UNIF' / f'rep{r}' / 'flat_metrics.json',
                PTRES_MID=lambda d, r: K.E165 / 'evaluation' / d / 'PT_MID' / f'rep{r}' / 'flat_metrics.json')
SYNTHETIC = dict(PTRES_UNIF=lambda d, r: K.E165 / 'runs' / d / 'PT_UNIF' / f'rep{r}' / 'synthetic.csv',
                 PTRES_MID=lambda d, r: K.E165 / 'runs' / d / 'PT_MID' / f'rep{r}' / 'synthetic.csv')


def setup():
    assert not C.PROTOCOL.exists() and not (C.RESULT / 'runs').exists() and not (C.RESULT / 'releases').exists(), 'EXP-168 already registered'
    old = C.read(K.E165 / 'protocol.json'); assert C.read(K.E165 / 'supervisor_status.json')['stage'] == '생성·평가·요약 완료'
    assert C.read(K.E165 / 'summary/verdict.json')['statement']['decision'] == 'effective'
    for fp in list(CONTROLS.values()) + list(SYNTHETIC.values()):
        for ds in C.DATASETS:
            for r in range(5): assert fp(ds, r).is_file(), (ds, r)
    keep = ('epsilon', 'delta', 'rho_total', 'adjacency', 'datasets', 'arms', 'repetitions', 'planned_dp_runs', 'planned_outputs', 'inputs', 'synthetic_n',
            'common_n', 'aim', 'documentation_pairs', 'reserve_fraction_of_rho', 'coverage_strength', 'defer_coverage_annealing', 'evaluation', 'resolution')
    pt = dict(old['privtree'], rho_fraction=K.TREE_FRACTION, epsilon_per_column=f'sqrt(2 * {K.TREE_FRACTION} * rho / k)',
              theta='public_n / 32 without a kept code; n_c / (32 - #kept), n_c = max(public_n - kept noisy counts, public_n / 32), with kept codes',
              input='rows of the column whose value is not a kept code')
    cfg = dict(experiment='EXP-168', created_kst=C.now(), approved_for_private_run=False,
        private_run_requires='authorization_private.json written only after the user approval and passing public tests',
        user_request='2026-11-18 "0,-1로 하고 153처럼 하는게 낫지 않아? 추천해줘" -> recommendation (DP count check, then PrivTree on the rest) -> "진행해"',
        **{k: old[k] for k in keep}, labels=C.LABELS, privtree=pt,
        special_values=dict(
            codes='schema `special_values` per column, default (0, -1) (EXP-153 rule), kept when inside the public range; the 7 datasets use the default',
            columns='the PrivTree columns (exp131_132_atoms.eligible), same as EXP-149/164/165',
            query='exact counts of rows equal to each (column, code) candidate; one joint Gaussian query, L2 sensitivity^2 = columns with a candidate',
            budget=dict(selection=K.SELECTION_FRACTION, privtree=K.TREE_FRACTION, mechanism=1 - K.SELECTION_FRACTION - K.TREE_FRACTION,
                        note='representation share 10% as EXP-165 (selection 1% + PrivTree 9%); mechanism 90% unchanged'),
            rule=f'keep iff noisy count >= z sigma, z = sqrt(2 ln(M / {K.ALPHA})), M = candidates of the dataset (EXP-123 rule)',
            states='kept codes first (ascending), then <= 32 - #kept PrivTree bins of the remaining rows; aim_multires_exp068.coarsen keeps them apart',
            decoding='a special state gives exactly its code; bins as exp149_generate.decode; integer values equal to a kept code inside a bin are '
                     'redrawn among the other integers of the bin (UNIF) or moved to the nearest other integer (MID)',
            code='scripts/exp168_atoms.py; generation exp168_entry.generate = exp164_entry.generate copied with # ATOM lines',
            public_sources_checked='2026-11-18 public documentation survey: only ACS WKHP 99 and PINCP -19998 are documented codes other than 0/-1; '
                                   'not used (user decision: 0 and -1)'),
        decoding=dict(old['decoding'], seed_base=C.SEED_BASE, PT_UNIF='uniform inside the bin; special states exact; primary'),
        controls=dict(PTRES='EXP-165 PT_UNIF / PT_MID (the adopted method)', AMIX_UNIF='EXP-161 (our LIN/SL/AL representation with special cells)',
                      PT32_UNIF='EXP-149 (AIM + PrivTree baseline)', reps='rep0-4 of each'),
        verdict=dict(
            bootstrap=dict(draws=10000, seed=168000, kind='independent (different DP runs)'),
            cells21='7 datasets x {xgb_cn (Housing xgb_rmse), wsd3, spear}; EXP-149 labels: R1 better>worse and worse<=2; R3 worse>better+2; else R2; no combined score',
            Q1='main: ATOM_UNIF vs PTRES_UNIF (one change: special-value cells); reference MID',
            Q2='ATOM_UNIF vs AMIX_UNIF (does the gap to our representation in EXP-164 close: Default wsd3, Bank Spearman)',
            Q3='ATOM_UNIF vs PT32_UNIF (baseline)',
            monitoring=['special-value share error per dataset: mean over candidate columns of |share(synthetic) - share(Holdout)|, share = rows equal to '
                        'a candidate code of the column; ATOM vs PTRES (UNIF), bootstrap',
                        'wsd1 ATOM - PTRES (UNIF) per dataset', 'per candidate column 1-way Wasserstein / public range, ATOM vs PTRES (UNIF)',
                        'kept codes per run and PrivTree bins per column', 'decoding collisions moved / left'],
            decision='"adopt" (special cells become part of the method) iff Q1 label is R1, or Q1 has 0 worse cells and the special-value share error '
                     'interval is below 0 in at least one dataset and above 0 in none; otherwise "keep PTRES"',
            note='EXP-165 was registered as the last method change; this experiment reopens the representation at the user request (2026-11-18)',
            all_reps=True),
        execution=dict(device='CPU only', cores=C.CORES, workers=C.WORKERS, cores_per_worker=4, jax_platforms='cpu', private_auto_retry=False,
                       checkpoint=False, other_sessions_untouched='cores 32-63 left to EXP-163 / EXP-166 (other sessions)', gpu_used=False),
        result_tables_modified=False)
    C.save(C.PROTOCOL, cfg); print('Registered EXP-168', flush=True)


def freeze():
    assert not C.FREEZE.exists() and not list((C.RESULT / 'releases').glob('*/rep*/private_started.json'))
    for n in TESTS: assert C.read(C.RESULT / 'tests' / n)['passed'], n
    v = C.read(C.RESULT / 'tests/validation.json')
    for rel, h in v['source_sha256'].items(): assert C.sha(C.ROOT / rel) == h, 'tests ran on other source: ' + rel
    cfg = C.read(C.PROTOCOL); cfg['public_validation_passed'] = True; cfg['public_tests'] = TESTS; C.save(C.PROTOCOL, cfg)
    from exp122_setup import closure
    S = C.ROOT / 'scripts'
    paths = closure(list(S.glob('exp168_*.py')) + list(S.glob('exp165_*.py')) + list(S.glob('exp164_*.py')) + list(S.glob('exp149_*.py')) + [S / n for n in (
        'exp160_common.py', 'exp147_mechanism.py', 'exp147_common.py', 'exp141_mechanism.py', 'exp138_lists.py', 'aim_multires_exp068.py',
        'privtree_public.py', 'exp131_132_atoms.py', 'exp131_132_common.py', 'exp102_baseline_secret_rng.py', 'exp139_evaluate.py', 'exp139_common.py',
        'exp114_evaluate.py', 'exp114_common.py', 'eval_v3.py', 'eval_v3_runner.py', 'exp149_summary.py', 'exp156_pair_diagnosis.py')])
    for folder in (C.ROOT / 'third_party/aim-reference-exp022', C.ROOT / '.runtime/exp034_deps'): paths.update(folder.rglob('*.py'))
    import glob
    from pathlib import Path
    paths.update(Path(p) for p in glob.glob(str(C.ROOT / '.runtime/envs/dpmm/lib/python*/site-packages/dpmm/processing/binners.py')))
    for ds in C.DATASETS:
        for n in ('schema.json', 'domain.json', 'inverse.json', 'workload.json', 'train.csv', 'train_discrete.csv'): paths.add(C.folder(ds) / n)
    paths.update([C.BINDINGS, C.ROOT / 'results/exp114_five_dataset_benchmark/protocol.json', K.E165 / 'protocol.json'])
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
                        scope='35 private DP runs (special-value selection + PrivTree release + generation, 7 datasets x 5) + 70 evaluations',
                        protocol_sha256=C.sha(C.PROTOCOL), freeze_sha256=C.sha(C.FREEZE)))
    print('AUTHORIZED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'freeze', 'authorize']); p.add_argument('--quote', default=''); a = p.parse_args()
    {'setup': setup, 'freeze': freeze, 'authorize': lambda: authorize(a.quote)}[a.mode]()
