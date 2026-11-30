"""EXP-165: EXP-164 (PrivTree binning + CoverageLateAIM + pair resolution 16) with the pair resolution chosen by the AIM
selection among 32 / 16 / 8 cells per axis (exp165_mechanism.ResolutionAIM). Everything else is the EXP-164 code:
`patch()` re-points exp164_common / exp149_common (this process only) and `patch_mechanism()` makes the EXP-164
generation step build ResolutionAIM instead of CoverageLateAIM.
"""
import numpy as np
import exp149_common as C
import exp164_common as K164

ROOT = C.ROOT
RESULT = ROOT / 'results/exp165_privtree_resolution_selection'
DOC = ROOT / 'experiments/EXP-165_privtree_resolution_selection.md'
E164 = ROOT / 'results/exp164_privtree_covlate_mixed'
LEVELS, LATE_LEVEL = (32, 16, 8), 16   # must equal exp165_mechanism.LEVELS / LATE_LEVEL (checked in patch_mechanism; that module needs the aim env)
CORES = list(range(36, 64))   # 7 workers x 4 cores (32-35: another session's EXP-163)
WORKERS = 7
SEED_BASE = 1650000
LABELS = dict(PT_UNIF='PrivTree + CoverageDefer + LateDoc + selected pair resolution (uniform decoding)',
              PT_MID='PrivTree + CoverageDefer + LateDoc + selected pair resolution (bin-midpoint decoding)')


def allowed_cells(clique, domain, inverse):
    """{level: cells} a measurement of this clique may have under the rule (public)."""
    full = int(np.prod([domain[c] for c in clique]))
    if not K164.is_bin_pair(clique, inverse): return {None: full}
    return {L: int(np.prod([min(domain[c], L) for c in clique])) for L in LEVELS}


def check_run(run):
    """Every saved measurement is one of the registered variants; late pairs are at LATE_LEVEL (run-level public files only)."""
    dom, inv = C.read(run / 'domain.json'), C.read(run / 'inverse.json'); rows = C.read(run / 'measurement_metadata.json'); bad = []
    late = {tuple(sorted(x['clique'])) for x in C.read(run / 'late_measurements.json')} if (run / 'late_measurements.json').exists() else set()
    n_round = len(C.read(run / 'round_audit.json')); n_late = len(late); n0 = len(rows) - n_round - n_late
    for i, m in enumerate(rows):
        ok = allowed_cells(m['clique'], dom, inv); full = int(np.prod([dom[c] for c in m['clique']]))
        good = m.get('level') in ok and ok[m['level']] == int(m['cells']) and bool(m['aggregated']) == (int(m['cells']) != full)
        if i >= n0 + n_round: good = good and int(m['cells']) == allowed_cells(m['clique'], dom, inv).get(LATE_LEVEL if K164.is_bin_pair(m['clique'], inv) else None)
        if not good: bad.append(m)
    return dict(passed=not bad, measurements=len(rows), aggregated=int(sum(bool(m['aggregated']) for m in rows)),
                levels={str(L): int(sum(m.get('level') == L for m in rows[n0:n0 + n_round])) for L in (None,) + tuple(LEVELS)}, mismatches=bad)


def patch():
    K164.RESULT, K164.DOC, K164.SEED_BASE, K164.LABELS, K164.CORES, K164.WORKERS = RESULT, DOC, SEED_BASE, LABELS, CORES, WORKERS
    K164.check_run = check_run
    return K164.patch()


def patch_mechanism():
    """exp164_entry.generate does `from exp147_mechanism import build, ledger` at call time."""
    import exp147_mechanism as M
    import exp165_mechanism as R
    assert R.LEVELS == LEVELS and R.LATE_LEVEL == LATE_LEVEL
    M.build = R.build
    return M


def relabel(path, **extra):
    m = C.read(path); m.update(experiment='EXP-165', resolution_levels=list(LEVELS), late_level=LATE_LEVEL,
                               code='exp164_entry unchanged with exp165_mechanism.ResolutionAIM (exp165_common.patch)', **extra)
    m.pop('numeric_pair_measurement_cells', None); C.save(path, m)
