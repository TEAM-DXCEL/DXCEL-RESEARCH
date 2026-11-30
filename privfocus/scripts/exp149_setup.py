"""EXP-149 registration and pre-query freeze.
  setup   protocol.json (settings, literature basis, pre-registered verdict) — refuses if already registered
  freeze  requires every public test record; hashes sources, dpmm/aim reference code, inputs, Holdout/Test, protocol
"""
import sys
import exp149_common as C

TESTS = ['privtree.json', 'aim_parity.json', 'codec.json', 'public_generation.json', 'eval_reproduction.json', 'supervisor.json', 'summary_selftest.json']


def setup():
    assert not C.PROTOCOL.exists() and not (C.RESULT / 'runs').exists(), 'EXP-149 already registered'
    sys.path.insert(0, str(C.ROOT / 'third_party/aim-reference-exp022/mechanisms'))
    from cdp2adp import cdp_rho
    b = C.read(C.BINDINGS); rho = float(cdp_rho(1., 1e-6))
    cfg = dict(experiment='EXP-149', created_kst=C.now(), approved_for_private_run=False,
        user_request='2026-11-11 "AIM+PrivTree baseline (같은 ε, 7개 데이터셋, 5회) ... 이거 진행하자"; keep the paper AIM column, add a separate column',
        epsilon=1., delta=1e-6, rho_total=rho, adjacency='row add/remove', datasets=list(C.DATASETS), arms=list(C.ARMS), labels=C.LABELS,
        repetitions=5, planned_dp_runs=35, planned_outputs=70,
        inputs={ds: str(C.folder(ds)) for ds in C.DATASETS}, synthetic_n={ds: b['bindings'][ds]['synthetic_n'] for ds in C.DATASETS},
        common_n={ds: b['bindings'][ds]['common_n'] for ds in C.DATASETS}, aim=b['aim'],
        privtree=dict(rho_fraction=C.TREE_FRACTION, aim_rho_fraction=1 - C.TREE_FRACTION, split='equal over the k equal-width bin columns of the AIM baseline input',
                      epsilon_per_column='sqrt(2 * 0.1 * rho / k)', composition='pure eps-DP -> eps^2/2-zCDP (Bun-Steinke Prop 1.4), summed with AIM zCDP',
                      max_bins=C.MAX_BINS, fanout=2, theta='public_n / 32', public_size=C.PUBLIC_SIZE, split_fraction=C.SPLIT_FRACTION,
                      bounds='public schema; integer columns [min, max+1)', implementation='scripts/privtree_public.py (EXP-070) on dpmm 0.1.9, unchanged except public theta'),
        literature=dict(ganev_ccs2025=dict(ref='arXiv 2504.06923v4', budget='"10% to discretization, divided equally across columns, and 90% to modeling" (Sec. 3.5)',
                                           threshold='"tau is set to 1/b, making b an upper limit for the actual number of bins" (Sec. 4)',
                                           decoding='"we use the uniform sampling by default" (Sec. 5.2)'),
                        chen_2025=dict(ref='arXiv 2504.14061v2', budget='"privacy budget proportion allocated to the preprocessing step to 10%" (App. D.3)',
                                       composition='Renyi DP (Sec. 2, App. B.1)', delta='1e-5 (this experiment keeps the table delta 1e-6)'),
                        tao_2022=dict(ref='arXiv 2112.09238', note='PrivTree used but "Details omitted due to space" -> no settings taken'),
                        researcher_choices=['max_bins 32 (AIM paper 32 bins / C0 32 states; Ganev sweeps b)', 'theta from public_n', 'delta 1e-6']),
        aim_generation='third_party/aim-reference-exp022 AIM.run unchanged; rho set to 0.9 rho_total; costs recorded per private call',
        decoding=dict(PT_UNIF='uniform inside the bin (integers: uniform over integers in the bin); benchmark default; result-table column',
                      PT_MID='bin midpoint (integers: nearest integer inside the bin); same rule as the paper AIM column',
                      seed_base=C.SEED_BASE, note='both are post-processing of one DP synthetic table'),
        evaluation=dict(adult_default='eval_v3 v3.4 unchanged', five='exp114_evaluate.metrics with the EXP-114 protocol', same_as='EXP-139 evaluation path'),
        comparators=dict(C0='EXP-124 BASE (SL-AIM, 5 reps): results/exp124_slaim_auto_relations/evaluation/<ds>/BASE/rep*/flat_metrics.json',
                         AIM_PAPER='Adult/Default: results/exp104_v3_paper_aligned/summary/by_setting.csv "AIM (paper_aligned)"; five: results/exp114_five_dataset_benchmark/evaluation/<ds>/aim/seed*/metrics.json (3 reps)'),
        verdict=dict(primary='C0 vs PT_UNIF; 7 datasets x 3 metrics (XGB PR-AUC or Housing XGB RMSE, wsd3, spear) = 21 cells; independent bootstrap 95% interval '
                             '(10000 draws, seed 149000): C0 better / worse / indistinct',
                     R1='C0 better cells > worse cells AND worse cells <= 2', R3='worse cells > better cells + 2', R2='otherwise (claim becomes "same performance with zero budget")',
                     secondary=['PT_UNIF vs AIM_PAPER (same cell rule, 3 reps for the paper AIM)', 'PT_MID - PT_UNIF paired (decoding only)', 'MIA reported'],
                     all_reps=True, no_combined_score=True),
        execution=dict(device='CPU only', cores=C.CORES, workers=C.WORKERS, cores_per_worker=4, private_auto_retry=False, gpu_used=False),
        result_tables_modified=False)
    C.save(C.PROTOCOL, cfg); print('Registered EXP-149', flush=True)


def freeze():
    assert not C.FREEZE.exists() and not list((C.RESULT / 'releases').glob('*/rep*/private_started.json'))
    for n in TESTS: assert C.read(C.RESULT / 'tests' / n)['passed'], n
    cfg = C.read(C.PROTOCOL); cfg['public_validation_passed'] = True; cfg['public_tests'] = TESTS; C.save(C.PROTOCOL, cfg)
    paths = set((C.ROOT / 'scripts').glob('exp149_*.py'))
    paths.update(C.ROOT / 'scripts' / n for n in ('privtree_public.py', 'exp131_132_atoms.py', 'exp131_132_common.py', 'exp102_baseline_secret_rng.py',
                                                 'exp139_evaluate.py', 'exp139_common.py', 'exp114_evaluate.py', 'exp114_common.py', 'eval_v3.py', 'eval_v3_runner.py'))
    for folder in (C.ROOT / 'third_party/aim-reference-exp022', C.ROOT / '.runtime/exp034_deps'): paths.update(folder.rglob('*.py'))
    import glob
    paths.update(map(lambda p: __import__('pathlib').Path(p), glob.glob(str(C.ROOT / '.runtime/envs/dpmm/lib/python*/site-packages/dpmm/processing/binners.py'))))
    for ds in C.DATASETS:
        for n in ('schema.json', 'domain.json', 'inverse.json', 'workload.json', 'train.csv', 'train_discrete.csv'): paths.add(C.folder(ds) / n)
    paths.update([C.BINDINGS, C.ROOT / 'results/exp114_five_dataset_benchmark/protocol.json'])
    gen = {str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted(paths) if p.is_file()}
    full = dict(gen)
    for ds in C.DATASETS:
        for n in ('holdout.csv', 'test.csv'): full[str((C.folder(ds) / n).relative_to(C.ROOT))] = C.sha(C.folder(ds) / n)
    C.save(C.FREEZE, dict(frozen_kst=C.now(), protocol_sha256=C.sha(C.PROTOCOL), generation_sha256=gen, sha256=full, private_queries_before_freeze=0, public_tests=TESTS))
    print('FROZEN', len(gen), len(full), flush=True)


if __name__ == '__main__':
    {'setup': setup, 'freeze': freeze}[sys.argv[1]]()
