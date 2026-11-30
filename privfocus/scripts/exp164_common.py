"""EXP-164: PrivTree binning (EXP-149 release, unchanged) + our relation measurement (EXP-147 CoverageLateAIM with the
EXP-160 mixed-resolution pair query). Component ablation: is the gain of EXP-160/161 over AIM + PrivTree due to the numeric
representation or to the relation measurement?

Per DP run:  release (dpmm env)  exp149_release.main unchanged: PrivTree edges, 10% of rho, <= 32 bins per column
             generate (aim env)  Train re-encoded with the released edges (exp149_generate functions), then
                                 exp147_mechanism.CoverageLateAIM (COVERAGE_DEFER + late documentation pairs, EXP-147
                                 settings) with rho = 90% and exp160_common.mixed_query_for (numeric bin x bin pairs measured
                                 on at most 16 x 16 merged cells); decoded PT_UNIF (uniform in bin) and PT_MID (EXP-149 decode)
             evaluate            exp149_evaluate.evaluate unchanged
`patch()` re-points exp149_common (this process only).
"""
import numpy as np
import exp149_common as C
import exp160_common as K160

ROOT = C.ROOT
RESULT = ROOT / 'results/exp164_privtree_covlate_mixed'
DOC = ROOT / 'experiments/EXP-164_privtree_covlate_mixed.md'
E147 = ROOT / 'results/exp147_c0_coverage_defer_late'
E149 = ROOT / 'results/exp149_aim_privtree_baseline'
COARSE = K160.COARSE
CORES = list(range(36, 64))   # 7 workers x 4 cores (32-35 are used by another session's EXP-163)
WORKERS = 7
SEED_BASE = 1640000
LABELS = dict(PT_UNIF='PrivTree + CoverageDefer + LateDoc + mixed resolution (uniform decoding)',
              PT_MID='PrivTree + CoverageDefer + LateDoc + mixed resolution (bin-midpoint decoding)')
is_bin_pair, mixed_query_for, patch_mechanism = K160.is_bin_pair, K160.mixed_query_for, K160.patch_mechanism


def patch():
    assert C.RESULT in (E149, RESULT)
    C.RESULT = RESULT; C.PROTOCOL = RESULT / 'protocol.json'; C.FREEZE = RESULT / 'freeze_record.json'
    C.STATE = RESULT / 'supervisor_status.json'; C.AUTH = RESULT / 'authorization_private.json'; C.DOC = DOC
    C.PROGRESS = RESULT / 'progress.md'; C.CORES, C.WORKERS, C.SEED_BASE, C.LABELS = CORES, WORKERS, SEED_BASE, LABELS
    assert C.MAX_BINS == 32 and C.TREE_FRACTION == .1
    return C


def independent_coarse(size, cells=COARSE):
    """Written separately from aim_multires_exp068.coarsen (no special-code cells in a PrivTree column)."""
    return list(range(size)) if size <= cells else [(i * cells) // size for i in range(size)]


def expected_cells(clique, domain, inverse):
    """(aggregated?, measured cells): a pair of two bin columns is measured on min(size, 16) merged cells per axis."""
    full = int(np.prod([domain[c] for c in clique]))
    if is_bin_pair(clique, inverse) and any(domain[c] > COARSE for c in clique):
        return True, int(np.prod([min(domain[c], COARSE) for c in clique]))
    return False, full


def check_run(run):
    """Every saved measurement of a run has the resolution of the rule (run-level public files only)."""
    dom, inv = C.read(run / 'domain.json'), C.read(run / 'inverse.json'); rows = C.read(run / 'measurement_metadata.json'); bad = []
    for m in rows:
        agg, cells = expected_cells(m['clique'], dom, inv)
        if bool(m['aggregated']) != agg or int(m['cells']) != cells: bad.append(m)
    return dict(passed=not bad, measurements=len(rows), aggregated=int(sum(bool(m['aggregated']) for m in rows)), mismatches=bad)
