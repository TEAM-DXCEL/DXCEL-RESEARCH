"""EXP-175 registration, public tests, pre-query freeze and authorization record.
  setup      protocol.json (verdict, conditions) + F_RAG/protocol.json, F_NOLATE/protocol.json (EXP-170 protocol with the
             condition fields replaced); refuses if already registered
  public     public-fixture generation for 2 conditions x 7 datasets (EXP-170 public releases, 64 rows, max_iters 2) and
             exp175_common.validate on each; tests/public_generation.json
  freeze     requires the test records; hashes the import closure, inputs, EXP-170 releases, controls and protocols
  authorize  authorization_private.json with the user's message
"""
import argparse
import subprocess
import exp175_common as K

C = K.patch('F_RAG')   # module globals only (paths of this process); setup writes only under results/exp175_full_nocov_late
CHANGED = ('documentation_pairs', 'coverage_strength', 'defer_coverage_annealing', 'reserve_fraction_of_rho')
TESTS = ['public_generation.json', 'summary_selftest.json']
CONTROLS = {'FULL': lambda d, a, r: K.E170 / 'evaluation' / d / a / f'rep{r}' / 'flat_metrics.json',
            'PT32': lambda d, a, r: K.E149 / 'evaluation' / d / a / f'rep{r}' / 'flat_metrics.json'}


def setup():
    assert not K.PROTOCOL.exists() and not K.RESULT.exists(), 'EXP-175 already registered'
    old = K.read(K.E170 / 'protocol.json'); assert K.read(K.E170 / 'supervisor_status.json')['stage'] == '생성·평가·요약 완료'
    rag = K.read(K.RAG_PROTOCOL)['documentation_pairs']; assert sum(map(len, rag.values())) == 47 and set(rag) == set(K.DATASETS)
    for ds in K.DATASETS:
        for r in range(5):
            assert K.read(K.release_dir(ds, r) / 'release.json')['status'] == 'passed'
            for fp in CONTROLS.values():
                for arm in K.ARMS: assert fp(ds, arm, r).is_file(), (ds, arm, r)
    cond = {'F_RAG': dict(documentation_pairs=rag, coverage_strength=0., defer_coverage_annealing=False, reserve_fraction_of_rho=old['reserve_fraction_of_rho']),
            'F_NOLATE': dict(documentation_pairs={ds: [] for ds in K.DATASETS}, coverage_strength=0., defer_coverage_annealing=False, reserve_fraction_of_rho=0.)}
    K.RESULT.mkdir(parents=True)
    for c, v in cond.items():
        p = {k: x for k, x in old.items() if k not in ('created_kst', 'public_validation_passed', 'public_tests', 'verdict', 'controls', 'execution', 'labels')}
        p.update(v, experiment='EXP-175', condition=c, created_kst=K.now(), labels=K.LABELS[c], parent_protocol='results/exp170_privtree_full_tree_atoms/protocol.json',
                 parent_protocol_sha256=K.sha(K.E170 / 'protocol.json'), reuses_releases_from='results/exp170_privtree_full_tree_atoms/releases',
                 changed_from_EXP170={k: dict(EXP170=old[k] if k != 'documentation_pairs' else 'manual (exp138 lists)', EXP175=v[k] if k != 'documentation_pairs' else
                                              ('frozen EXP-169 v2 RAG47 = results/exp171_nocov_manual_vs_rag/B/protocol.json' if c == 'F_RAG' else 'none')) for k in CHANGED},
                 rag_source_sha256=K.sha(K.RAG_PROTOCOL) if c == 'F_RAG' else None)
        K.branch(c).mkdir(); K.save(K.cond_protocol(c), p)
    top = dict(experiment='EXP-175', created_kst=K.now(), user_request='2026-11-21 "일단 그럼 해볼게. late 넣고(llm,rag 버전), privtree에 특수값, coverage_defer 뺴고, '
               '해상도 여러개인거 버전 하고" -> 두 조건 제안 -> "둘 다 진행해봐"', parent='EXP-170 FULL (adopted condition)',
               conditions={'F_RAG': 'FULL + coverage 0 + defer off + LATE on RAG47 (reserve 5% of the mechanism rho, as EXP-170)',
                           'F_NOLATE': 'FULL + coverage 0 + defer off + no LATE, reserve 0 (mechanism uses all of its 90%)'},
               budget=dict(epsilon=old['epsilon'], delta=old['delta'], rho_total=old['rho_total'], adjacency=old['adjacency'],
                           shares='special-value selection 1% + PrivTree 9% (EXP-170 releases, reused) + mechanism 90%',
                           joint_release='each output is (1, 1e-6)-DP; outputs of several conditions / reps / earlier experiments on the same Train compose (not a joint epsilon 1)'),
               reuse='EXP-170 releases rep0-4 reused per dataset / rep (shared binning blocks with FULL); AIM private RNG new (OS entropy, not stored)',
               decoding=dict(seed_base=K.SEED_BASE, note='public decoding / sampling seed = 1700000 + rep, as EXP-170'),
               controls=dict(FULL='EXP-170 PT_UNIF / PT_MID', PT32='EXP-149 PT_UNIF / PT_MID (paper-style AIM + PrivTree baseline)', reps='rep0-4'),
               verdict=dict(
                   bootstrap=dict(draws=10000, seed=175000, kind='independent (different AIM runs; releases shared with FULL, so intervals are conservative)'),
                   cells21='7 datasets x {xgb_cn (Housing xgb_rmse), wsd3, spear}, PT_UNIF; EXP-149 labels: R1 better>worse and worse<=2; '
                           'R3 worse>better+2; else R2; no combined score',
                   Q1='main: F_RAG vs FULL. adopt F_RAG iff label R1, or label R2 with worse <= 2 (equal quality with the simpler, automated '
                      'relation list); otherwise keep FULL',
                   Q2='LATE: F_NOLATE vs F_RAG. R1 -> drop LATE (final F_NOLATE, if Q3 is not R3); R3 -> keep LATE; R2 -> not decided by this '
                      'experiment (report per-dataset cells; user decision)',
                   Q3='F_NOLATE vs FULL (same adopt rule as Q1)',
                   Q4='reference: F_RAG vs PT32, F_NOLATE vs PT32; MID decoding Q1-Q3 as reference only',
                   monitoring=['special-value share error (F_* vs FULL)', 'Shoppers wsd1 / wsd3', 'LATE pairs measured / skipped per run',
                               'AIM rounds, rho per component'],
                   all_reps=True, rules_fixed_before_private_runs=True),
               execution=dict(device='CPU only', cores=K.CORES, workers=K.WORKERS, cores_per_worker=4, gpu_used=False, private_auto_retry=False,
                              order='Housing rep0 of both conditions first (pilot, part of the 5 reps); the rest only after both pass',
                              other_sessions='cores 0-31 left to EXP-174; no other process touched'),
               result_tables_modified=False, approved_for_private_run=False)
    K.save(K.PROTOCOL, top); print('Registered EXP-175', flush=True)


def public():
    out = K.RESULT / 'tests/public_generation'; out.mkdir(parents=True, exist_ok=True); res = {}
    for c in K.CONDITIONS:
        for i, ds in enumerate(K.DATASETS):
            o = out / c / ds; done = K.run_dir(c, ds, 'PT_UNIF', 0, o) / 'ablation_check.json'
            if done.exists() and K.read(done)['passed']:   # public fixture already passed (resume after an interrupted test session)
                res[f'{c}/{ds}'] = dict(returncode=0, passed=True, check=K.read(done), reused=True); continue
            if o.exists():                                   # interrupted public attempt: keep it, start a fresh public run
                keep = K.RESULT / 'tests/public_generation_interrupted' / c / ds; keep.parent.mkdir(parents=True, exist_ok=True); o.rename(keep)
            o.mkdir(parents=True); log = o / 'generate.log'
            with log.open('x') as f:
                rc = subprocess.run(['taskset', '-c', ','.join(map(str, K.CORES[:4])), str(K.AIM_PY), str(K.ROOT / 'scripts/exp175_entry.py'), 'generate',
                                     '--condition', c, '--dataset', ds, '--rep', '0', '--public', '--out', str(o)],
                                    cwd=K.ROOT, env=C.env(0), stdout=f, stderr=subprocess.STDOUT).returncode
            chk = K.read(K.run_dir(c, ds, 'PT_UNIF', 0, o) / 'ablation_check.json') if rc == 0 else None
            res[f'{c}/{ds}'] = dict(returncode=rc, passed=rc == 0 and chk['passed'], check=chk)
            print(c, ds, rc, chk and {k: chk[k] for k in ('rounds', 'candidates', 'late_pairs', 'rho_unspent')}, flush=True)
    K.save(K.RESULT / 'tests/public_generation.json', dict(passed=all(v['passed'] for v in res.values()), results=res, finished_kst=K.now(),
                                                         source_sha256={f'scripts/{n}': K.sha(K.ROOT / 'scripts' / n) for n in
                                                                        ('exp175_common.py', 'exp175_entry.py', 'exp175_setup.py')}))


def freeze():
    assert not K.FREEZE.exists() and not list(K.RESULT.glob('*/runs/*/PT_UNIF/rep*/private_started.json'))
    for n in TESTS: assert K.read(K.RESULT / 'tests' / n)['passed'], n
    for rel, h in K.read(K.RESULT / 'tests/public_generation.json')['source_sha256'].items(): assert K.sha(K.ROOT / rel) == h, 'tests ran on other source: ' + rel
    top = K.read(K.PROTOCOL); top.update(public_validation_passed=True, public_tests=TESTS); K.save(K.PROTOCOL, top)
    from exp122_setup import closure
    S = K.ROOT / 'scripts'
    paths = closure(list(S.glob('exp175_*.py')) + list(S.glob('exp170_*.py')) + list(S.glob('exp168_*.py')) + list(S.glob('exp165_*.py')) +
                    list(S.glob('exp164_*.py')) + list(S.glob('exp149_*.py')) + [S / n for n in (
                        'exp160_common.py', 'exp147_mechanism.py', 'exp147_common.py', 'exp141_mechanism.py', 'exp138_lists.py', 'aim_multires_exp068.py',
                        'privtree_public.py', 'exp131_132_atoms.py', 'exp131_132_common.py', 'exp102_baseline_secret_rng.py', 'exp139_evaluate.py',
                        'exp139_common.py', 'exp114_evaluate.py', 'exp114_common.py', 'eval_v3.py', 'eval_v3_runner.py', 'exp149_summary.py')])
    for folder in (K.ROOT / 'third_party/aim-reference-exp022', K.ROOT / '.runtime/exp034_deps'): paths.update(folder.rglob('*.py'))
    for ds in K.DATASETS:
        for n in ('schema.json', 'domain.json', 'inverse.json', 'workload.json', 'train.csv', 'train_discrete.csv'): paths.add(C.folder(ds) / n)
        for r in range(5): paths.add(K.release_dir(ds, r) / 'release.json')
    paths.update([C.BINDINGS, K.ROOT / 'results/exp114_five_dataset_benchmark/protocol.json', K.E170 / 'protocol.json', K.RAG_PROTOCOL])
    gen = {str(p.relative_to(K.ROOT)): K.sha(p) for p in sorted(paths) if p.is_file() and p.is_relative_to(K.ROOT)}
    full = dict(gen)
    for ds in K.DATASETS:
        for n in ('holdout.csv', 'test.csv'): full[str((C.folder(ds) / n).relative_to(K.ROOT))] = K.sha(C.folder(ds) / n)
        for fp in CONTROLS.values():
            for arm in K.ARMS:
                for r in range(5): full[str(fp(ds, arm, r).relative_to(K.ROOT))] = K.sha(fp(ds, arm, r))
    K.save(K.FREEZE, dict(frozen_kst=K.now(), protocol_sha256=K.sha(K.PROTOCOL),
                          condition_protocol_sha256={c: K.sha(K.cond_protocol(c)) for c in K.CONDITIONS},
                          generation_sha256=gen, sha256=full, private_queries_before_freeze=0, public_tests=TESTS))
    print('FROZEN', len(gen), len(full), flush=True)


def authorize(quote):
    assert K.FREEZE.exists() and not K.AUTH.exists()
    for c in (None,) + K.CONDITIONS: K.verify(False, c); K.verify(True, c)
    K.save(K.AUTH, dict(approved=True, approved_kst=K.now(), user_message=quote,
                        scope='70 private AIM runs (2 conditions x 7 datasets x 5, EXP-170 releases reused) + 140 evaluations',
                        protocol_sha256=K.sha(K.PROTOCOL), freeze_sha256=K.sha(K.FREEZE)))
    print('AUTHORIZED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'public', 'freeze', 'authorize']); p.add_argument('--quote', default=''); a = p.parse_args()
    {'setup': setup, 'public': public, 'freeze': freeze, 'authorize': lambda: authorize(a.quote)}[a.mode]()
