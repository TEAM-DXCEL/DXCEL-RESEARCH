"""EXP-141 public-only tests (CPU, fixed public RNG, no private data). Writes results/.../tests/validation.json.

T1 LateGuaranteeAIM with r = 0 and no documentation pairs = frozen EXP-124 BASE, bit for bit (charged rho sequence,
   DP measurements, rounds, synthetic sample), on all 7 public domains; AIM95 output = LATE output in that case.
T2 r = 5% with the documentation pairs: late pairs = documentation pairs not selected in this run's AIM rounds (exact
   set and list order); each measured once at sqrt(m_u / (2 r rho)) after all rounds; late rho = reserve; first AIM
   round sigma/epsilon = BASE with the same public round count; independent ledger; epsilon <= 1; AIM95 sample differs
   from LATE only through the late step (same sampling seed; AIM95 model marginals are the pre-late fit).
T3 m_u = 0 (documentation pairs = pairs this run's AIM selected): reserve unspent, no late charge, LATE == AIM95.
T4 size rule: when the public junction-tree check rejects every late pair, all are skipped and the reserve is unspent.
T5 protocol: documentation pairs = EXP-138 lists / EXP-124 Default manual pairs; reserve 5% of rho; EXP-124 settings.
T6 queue and controls: 35 unique DP runs; EXP-124 BASE/AUTO and the initial-forcing arm 5/5 passed, evaluated and
   with restricted diagnostics on every dataset.
"""
import os
import numpy as np
import exp141_common as C

SOURCES = ['common', 'mechanism', 'generate', 'evaluate', 'tests']
HP = dict(max_model_size=80, max_iters=3, rounds=None)


def fixture(ds):
    from mbi import Domain, Dataset
    import pandas as pd
    src = C.RESULT / 'public' / ds
    schema, inv = C.read(src / 'schema.json'), C.read(src / 'inverse.json'); dom = Domain.fromdict(C.read(src / 'domain.json'))
    work = [(tuple(v['columns']), v['weight']) for v in C.read(src / 'workload.json')['pairs']]
    return schema, inv, Dataset(pd.read_csv(src / 'train_discrete.csv').to_dict('list'), dom), work


def clear_after_fit():
    import gc
    import jax
    from mbi import estimation
    if getattr(estimation.MirrorDescent.estimate, 'exp141_patched', False): return
    original = estimation.MirrorDescent.estimate
    def estimate(self, *args, **kw):
        value = original(self, *args, **kw); jax.clear_caches(); gc.collect(); return value
    estimate.exp141_patched = True; estimation.MirrorDescent.estimate = estimate


def transcript(mech, synth):
    return dict(rho=[e['rho'] for e in mech.costs], ops=[e['operation'] for e in mech.costs],
                rounds=[(tuple(r['clique']), r['sigma'], r['selection_rho'], r['measurement_rho']) for r in mech.round_audit],
                cliques=[tuple(m['clique']) for m in mech.measurements_saved], sigmas=[m['stddev'] for m in mech.measurements_saved],
                noisy=[m['noisy'] for m in mech.measurements_saved], synth=np.column_stack([np.asarray(v) for v in synth.to_dict().values()]))


def same(a, b):
    return (a['rho'] == b['rho'] and a['ops'] == b['ops'] and a['rounds'] == b['rounds'] and a['cliques'] == b['cliques'] and
            all(np.array_equal(x, y) for x, y in zip(a['noisy'], b['noisy'])) and np.array_equal(a['synth'], b['synth']))


def run_base(ds, seed, rounds):
    from exp124_mechanism import build
    schema, inv, data, work = fixture(ds)
    mech = build('BASE', schema, inv, np.random.default_rng(seed), dict(HP, rounds=rounds), [], 0)
    np.random.seed(seed); _, synth = mech.run(data, work, 64)
    return mech, transcript(mech, synth)


def run_late(ds, seed, rounds, pairs, r):
    from exp141_mechanism import build
    schema, inv, data, work = fixture(ds)
    mech = build(schema, inv, np.random.default_rng(seed), dict(HP, rounds=rounds), pairs, r, seed)
    _, synth = mech.run(data, work, 64)
    return mech, transcript(mech, synth), np.column_stack([np.asarray(v) for v in mech.synth_aim95.to_dict().values()])


def key(c):
    return tuple(sorted(c))


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'
    clear_after_fit()
    import exp141_mechanism as M
    from cdp2adp import cdp_eps
    cfg = C.read(C.PROTOCOL); old = C.read(C.REFERENCE / 'protocol.json'); checks, report = [], {}
    for ds in C.DATASETS:
        d = len(fixture(ds)[2].domain); rounds = d + 4; pairs = C.doc_pairs(ds); r = report.setdefault(ds, {})
        _, tb = run_base(ds, 1411, rounds)  # T1
        m0, t0, s95 = run_late(ds, 1411, rounds, [], 0.)
        assert same(tb, t0) and np.array_equal(s95, t0['synth']) and m0.audit['rho_unspent_reserve'] == 0.
        m, t, s95 = run_late(ds, 1412, rounds, pairs, C.RESERVE)  # T2
        _, tq = run_base(ds, 1412, rounds)
        assert t['rounds'][0][1:] == tq['rounds'][0][1:], 'first AIM round sigma/epsilon must equal BASE'
        sel = {key(x['clique']) for x in m.round_audit}
        want = [p for p in pairs if key(p) not in sel]
        assert [tuple(p) for p in m.audit['late_pairs']] == want and not m.audit['late_skipped_model_size']
        nl = len(want); n0 = d + len(m.round_audit)
        assert t['cliques'][n0:] == want and len(t['cliques']) == n0 + nl
        if nl:
            s = np.sqrt(nl / (2 * C.RESERVE * m.rho))
            assert all(abs(x - s) < 1e-9 * s for x in t['sigmas'][n0:])
            assert abs(m.audit['rho_late'] - C.RESERVE * m.rho) < 1e-12 and m.audit['rho_unspent_reserve'] < 1e-15
            assert not np.array_equal(s95, t['synth']) or nl == 0
        acc = M.ledger(m); eps = float(cdp_eps(acc['rho_recomputed'], 1e-6)); assert eps <= 1 + 1e-9
        r.update(d=d, documentation_pairs=len(pairs), public_rounds=len(m.round_audit), late=nl, aim_selected=len(pairs) - nl,
                 sigma_late=m.audit['late_sigma'], epsilon=eps, unspent=m.audit['rho_unspent_reserve'] / m.rho)
        if ds in ('shoppers', 'adult'):  # T3: documentation pairs all selected by this run's AIM -> nothing late
            m1, t1, s1 = run_late(ds, 1413, rounds, [], C.RESERVE)
            chosen = [tuple(x['clique']) for x in m1.round_audit if len(x['clique']) == 2][:2]
            m3, t3, s3 = run_late(ds, 1413, rounds, chosen, C.RESERVE)
            assert m3.audit['late_pairs'] == [] and abs(m3.audit['rho_unspent_reserve'] - C.RESERVE * m3.rho) < 1e-12
            assert 'late_pairs' not in M.ledger(m3)['phase_rho'] and np.array_equal(s3, t3['synth']) and same(t1, t3)
            r['m_u_zero_checked'] = True
    checks += ['T1 r=0, no pairs = frozen EXP-124 BASE bit for bit on 7 public domains; AIM95 = LATE then',
               'T2 late pairs = unselected documentation pairs in list order, sigma_late formula, late rho = reserve, first round = BASE, ledger, epsilon<=1',
               'T3 m_u = 0: reserve unspent, no late charge, LATE == AIM95 (Shoppers, Adult)']
    class Reject:  # T4: the late-step size check rejects everything (AIM loop keeps its own aim.filter_candidates)
        @staticmethod
        def hypothetical_model_size(domain, cliques): return 1e9
    real = M.junction_tree; M.junction_tree = Reject
    try:
        m4, t4, s4 = run_late('magic', 1414, 15, C.doc_pairs('magic'), C.RESERVE)
    finally:
        M.junction_tree = real
    assert m4.audit['late_pairs'] == [] and m4.audit['late_skipped_model_size'] and abs(m4.audit['rho_unspent_reserve'] - C.RESERVE * m4.rho) < 1e-12
    assert np.array_equal(s4, t4['synth'])
    checks.append('T4 size rule: rejected late pairs skipped, reserve unspent, LATE == AIM95')
    for ds in C.DATASETS:  # T5
        assert cfg['documentation_pairs'][ds] == [list(p) for p in C.doc_pairs(ds)]
        if ds == 'default_credit': assert cfg['documentation_pairs'][ds] == old['manual_pairs']
        else: assert cfg['documentation_pairs'][ds] == C.read(C.EXP138 / 'protocol.json')['forced_pairs'][ds]
    assert cfg['reserve_fraction_of_rho'] == C.RESERVE == .05
    for k in ('aim', 'evaluation', 'max_cells'): assert cfg[k] == old[k]
    assert all(cfg['synthetic_n'][d] == old['synthetic_n'][d] and cfg['common_n'][d] == old['common_n'][d] for d in C.DATASETS)
    checks.append('T5 protocol lists = EXP-138 / EXP-124 manual pairs; reserve 5% of rho; EXP-124 settings copied')
    js = C.jobs(); assert len(js) == len(set(js)) == 35 + len(C.replacements())  # T6
    for ds in C.DATASETS:
        for arm in ('BASE', 'AUTO', C.manual_arm(ds)):
            for rr in range(5):
                assert C.read(C.run_dir(ds, arm, rr) / 'run_metadata.json')['status'] == 'passed'
                assert C.read(C.eval_dir(ds, arm, rr) / 'completion.json')['passed'] and (C.restricted_dir(ds, arm, rr) / 'all_pairs.json').exists()
    checks.append(f'T6 {len(js)} unique DP runs (35 planned + {len(C.replacements())} approved replacement); BASE/AUTO/initial-forcing controls 5/5 passed+evaluated+diagnosed on 7 datasets')
    C.save(C.RESULT / 'tests/validation.json', dict(passed=True, checks=checks, report=report, public_only=True, private_queries=0,
        source_sha256={f'scripts/exp141_{n}.py': C.sha(C.ROOT / f'scripts/exp141_{n}.py') for n in SOURCES}, finished_kst=C.now()))
    print('\n'.join(checks), flush=True)


if __name__ == '__main__':
    run()
