"""EXP-160: EXP-147 COVLATE with mixed resolution (follow-up of EXP-156/157/159).

The AIM input stays the EXP-124 32-state SL representation (1-way and numeric x categorical measurements unchanged).
Only the 2-way measurement of a pair of two numeric 'bin' columns changes: it is the 32 x 32 marginal aggregated by a
public many-to-one map to 16 x 16 (aim_multires_exp068.coarsen: dedicated 0/-1 atom cells kept, the remaining cells
merged in order into 16 - #atoms groups). Every record still falls in exactly one cell, so the add/remove L2
sensitivity of the histogram stays 1 and the zCDP accounting of EXP-147 is unchanged.

`patch()` re-points exp147_common (this process only): RESULT, PROTOCOL, FREEZE, STATE, AUTH, DOC, PROGRESS, CORES,
WORKERS, SEED_BASE.  `patch_mechanism()` replaces the name `query_for` looked up by exp147_mechanism.CoverageLateAIM.run
with `mixed_query_for`; the run loop, selection score, coverage bonus, annealing and late step are the EXP-147 code.
With COARSE = 32 `mixed_query_for` returns exactly what the original `query_for` returns (tested).
"""
import math
import numpy as np
import exp147_common as C

COARSE = 16
ROOT = C.ROOT
RESULT = ROOT / 'results/exp160_covlate_mixed_resolution'
DOC = ROOT / 'experiments/EXP-160_covlate_mixed_resolution.md'
E147 = ROOT / 'results/exp147_c0_coverage_defer_late'
CORES = list(range(32, 64))   # 8 workers x 4 cores
WORKERS = 8
SEED_BASE = 1600000


def is_bin_pair(clique, inverse):
    return len(clique) == 2 and all(inverse[c]['kind'] == 'bin' for c in clique)


def mixed_query_for(clique, domain, fields, inverse, multires, coarse=None):
    """exp147's query_for with one change: a pair of two numeric bin columns is measured on the coarse x coarse grid."""
    from aim_multires_exp068 import query_for, coarsen, AggregatedQuery
    coarse = COARSE if coarse is None else coarse
    assert multires is False
    if not is_bin_pair(clique, inverse):
        return query_for(clique, domain, fields, inverse, False)
    maps = [coarsen(domain[c], coarse, len(inverse[c].get('atoms', []))) for c in clique]
    if all(np.array_equal(m, np.arange(domain[c])) for c, m in zip(clique, maps)):
        return None, domain.size(clique)
    shape = tuple(int(m.max()) + 1 for m in maps)
    grid = np.meshgrid(*maps, indexing='ij')
    index = np.ravel_multi_index([g.ravel() for g in grid], shape)
    count = math.prod(shape)
    norm_sq = int(np.bincount(index, minlength=count).max())
    return AggregatedQuery(tuple(index.tolist()), count, norm_sq), count


def patch():
    C.RESULT = RESULT; C.PROTOCOL = RESULT / 'protocol.json'; C.FREEZE = RESULT / 'freeze_record.json'
    C.STATE = RESULT / 'supervisor_status.json'; C.AUTH = RESULT / 'authorization_private.json'; C.DOC = DOC
    C.PROGRESS = RESULT / 'progress.md'; C.CORES, C.WORKERS, C.SEED_BASE = CORES, WORKERS, SEED_BASE
    return C


def patch_mechanism():
    import exp147_mechanism as M
    M.query_for = mixed_query_for
    return M


def expected_cells(clique, domain, inverse):
    """Public expectation used by the checks: (aggregated?, number of measured cells)."""
    if is_bin_pair(clique, inverse):
        return True, COARSE * COARSE
    return False, int(np.prod([domain[c] for c in clique]))


def check_run(run, ds):
    """Every saved measurement of a run has the resolution of the rule (reads public metadata of the run only)."""
    src = C.source(ds); dom, inv = C.read(src / 'domain.json'), C.read(src / 'inverse.json')
    rows = C.read(run / 'measurement_metadata.json'); bad = []
    for m in rows:
        agg, cells = expected_cells(m['clique'], dom, inv)
        if bool(m['aggregated']) != agg or int(m['cells']) != cells: bad.append(m)
    return dict(passed=not bad, measurements=len(rows), aggregated=int(sum(bool(m['aggregated']) for m in rows)), mismatches=bad)


def relabel(path, **extra):
    """EXP-147 writers stamp experiment='EXP-147'; restamp an EXP-160 output after it was written."""
    m = C.read(path); m.update(experiment='EXP-160', numeric_pair_measurement_cells=COARSE, one_way_states=32, **extra); C.save(path, m)
