"""EXP-175: EXP-170 FULL (PrivTree on all rows + special-value cells + ResolutionAIM 32/16/8) with COVERAGE / DEFER off,
in two conditions (user request 2026-11-21 "둘 다 진행해봐"):

  F_RAG     coverage 0, defer off, LATE on the frozen EXP-169 v2 LLM+RAG list (the 47 pairs used by EXP-171 B / EXP-173),
            reserve 5% of the mechanism rho as in EXP-170 / EXP-171
  F_NOLATE  coverage 0, defer off, no LATE pairs, reserve 0 (the mechanism keeps 90% of rho, as EXP-172 C)

The EXP-170 DP releases (special-value selection 1% + PrivTree 9% of rho, results/exp170_privtree_full_tree_atoms/releases)
are reused per dataset / rep (same rule as EXP-171 reusing EXP-165 releases), so only the AIM part is new. All other
settings (inputs, N, workload, ResolutionAIM, encoding, decodings, evaluation, public decoding seed 1700000 + rep) are the
EXP-170 ones. The frozen EXP-168 / EXP-170 sources are not edited: `patch(cond)` re-points their module globals in this
process only (exp170_common -> exp168_common -> exp165_common -> exp164_common -> exp149_common) and routes
exp147_common.doc_pairs to the condition protocol.
"""
from pathlib import Path
import exp149_common as C
import exp170_common as K170

ROOT = C.ROOT
RESULT = ROOT / 'results/exp175_full_nocov_late'
PROTOCOL = RESULT / 'protocol.json'
FREEZE = RESULT / 'freeze_record.json'
AUTH = RESULT / 'authorization_private.json'
STATE = RESULT / 'supervisor_status.json'
PROGRESS = RESULT / 'progress.md'
DOC = ROOT / 'experiments/EXP-175_full_nocov_late.md'
E170 = K170.RESULT
E149 = ROOT / 'results/exp149_aim_privtree_baseline'
RAG_PROTOCOL = ROOT / 'results/exp171_nocov_manual_vs_rag/B/protocol.json'
CONDITIONS = ('F_RAG', 'F_NOLATE')
ARMS = ('PT_UNIF', 'PT_MID')
DATASETS = C.DATASETS
CORES = list(range(32, 64))   # 8 workers x 4 cores; 0-31 are used by EXP-174 (CPU 0-23 + GPU feeders 24-31)
WORKERS = 8
SEED_BASE = K170.SEED_BASE    # 1700000: same public decoding seeds as EXP-170 FULL
LABELS = {'F_RAG': dict(PT_UNIF='EXP175 F_RAG: FULL, no Coverage/Defer, LATE = RAG47 (uniform decoding)',
                        PT_MID='EXP175 F_RAG: FULL, no Coverage/Defer, LATE = RAG47 (bin-midpoint decoding)'),
          'F_NOLATE': dict(PT_UNIF='EXP175 F_NOLATE: FULL, no Coverage/Defer/LATE (uniform decoding)',
                           PT_MID='EXP175 F_NOLATE: FULL, no Coverage/Defer/LATE (bin-midpoint decoding)')}
read, save, sha, now, atomic_text = C.read, C.save, C.sha, C.now, C.atomic_text
AIM_PY, EVAL_PY = C.AIM_PY, C.EVAL_PY


def branch(cond):
    return RESULT / cond


def cond_protocol(cond):
    return branch(cond) / 'protocol.json'


def release_dir(ds, rep):
    return E170 / 'releases' / ds / f'rep{rep}'


def run_dir(cond, ds, arm, rep, base=None):
    return (base or branch(cond) / 'runs') / ds / arm / f'rep{rep}'


def eval_dir(cond, ds, arm, rep):
    return branch(cond) / 'evaluation' / ds / arm / f'rep{rep}'


def verify(evaluation=False, cond=None):
    """Frozen protocol / sources / inputs unchanged; returns the condition protocol (or the top protocol)."""
    f = read(FREEZE)
    assert sha(PROTOCOL) == f['protocol_sha256'], 'EXP-175 protocol changed after freeze'
    for p, h in f['sha256' if evaluation else 'generation_sha256'].items():
        assert sha(ROOT / p) == h, 'Frozen file changed: ' + p
    if cond is None: return read(PROTOCOL)
    assert sha(cond_protocol(cond)) == f['condition_protocol_sha256'][cond], 'condition protocol changed: ' + cond
    return read(cond_protocol(cond))


def patch(cond):
    """Point the EXP-170 chain at branch(cond) (this process only) and return exp149_common."""
    assert cond in CONDITIONS
    K170.RESULT, K170.DOC, K170.LABELS, K170.CORES, K170.WORKERS = branch(cond), DOC, LABELS[cond], CORES, WORKERS
    out = K170.patch()
    assert out.RESULT == branch(cond) and out.SEED_BASE == SEED_BASE and out.PROTOCOL == cond_protocol(cond)
    out.release_dir = lambda ds, rep, base=None: (base / ds / f'rep{rep}') if base else release_dir(ds, rep)
    out.verify = lambda evaluation=False: verify(evaluation, cond)
    import exp147_common as M
    M.doc_pairs = lambda ds: [tuple(p) for p in read(cond_protocol(cond))['documentation_pairs'][ds]]   # read at call time
    return out


def jobs():
    """Housing rep0 of both conditions first (pilot, part of the registered 5 reps), then longest datasets first."""
    blocks = [('california_housing', 0)] + [(d, r) for d in DATASETS for r in range(5) if (d, r) != ('california_housing', 0)]
    return [dict(condition=c, dataset=d, rep=r) for d, r in blocks for c in (CONDITIONS if r % 2 == 0 else CONDITIONS[::-1])]


def validate(rd, cond):
    """Run-level checks from saved public files: ablation state, LATE rule, budget identity, resolution rule."""
    m, a = read(rd / 'run_metadata.json'), read(rd / 'accounting.json'); cfg = read(cond_protocol(cond))
    assert m['status'] == 'passed' and a['passed'] and a['epsilon_upper_bound'] <= 1 + 1e-9
    assert m['coverage_strength'] == 0. and m['defer_coverage_annealing'] is False
    assert m['documentation_pairs'] == cfg['documentation_pairs'][m['dataset']]
    assert m['reserve_fraction_of_rho'] == cfg['reserve_fraction_of_rho']
    ca, ra = read(rd / 'coverage_audit.json'), read(rd / 'round_audit.json')
    assert all(x['strength'] == 0. and x['bonus'] == 0. for x in ca) and not any(x['deferred_for_coverage'] for x in ra)
    assert K170.check_run(rd)['passed']
    rows = read(rd / 'measurement_metadata.json')
    measure = sum(.5 / x['stddev'] ** 2 for x in rows); select = sum(.5 / x['sigma'] ** 2 / 9 for x in ra)
    assert abs(measure + select - a['rho_aim']) < 1e-11
    assert abs(a['rho_used'] - (measure + select + a['rho_tree'])) < 1e-11
    assert abs(a['rho_used'] + a['rho_unspent_reserve'] - a['rho_total_target']) < 1e-11
    late = [tuple(sorted(p)) for p in a['audit']['late_pairs']]; late_rows = read(rd / 'late_measurements.json')
    if cond == 'F_NOLATE':
        assert not late and not late_rows and a['audit']['rho_late'] == 0 and a['audit']['rho_reserve'] == 0 and a['rho_unspent_reserve'] == 0
        assert abs(a['rho_used'] - a['rho_total_target']) < 1e-11
        skipped = []
    else:
        cand = {tuple(sorted(p)) for p in m['documentation_pairs']}; sel = {tuple(sorted(x['clique'])) for x in ra}
        skipped = [tuple(sorted(p)) for p in a['audit']['late_skipped_model_size']]
        assert set(late).isdisjoint(sel) and set(late) <= cand and set(late).isdisjoint(skipped)
        assert cand - sel == set(late) | set(skipped)
    return dict(passed=True, condition=cond, rounds=len(ra), measurements=len(rows), gaussian_rho=measure, selection_rho=select,
                rho_tree=a['rho_tree'], rho_used=a['rho_used'], rho_unspent=a['rho_unspent_reserve'], epsilon_upper=a['epsilon_upper_bound'],
                candidates=len(m['documentation_pairs']), late_pairs=late, skipped_model_size=skipped)
