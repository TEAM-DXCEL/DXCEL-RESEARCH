"""EXP-168: EXP-165 PTRES (PrivTree binning + ResolutionAIM) with dedicated special-value cells chosen by DP.

One change from EXP-165: before the PrivTree release, one joint Gaussian count query asks, for every PrivTree column and
every special code of that column (schema `special_values`, default 0 and -1, kept when inside the public range; the
EXP-153 rule), how many Train rows have exactly that value. A code whose noisy count passes the EXP-123 threshold gets its
own state; PrivTree then bins only the remaining rows of the column (exp168_atoms). The mechanism (ResolutionAIM, 90% of
rho), the workload, the evaluation and the decodings are the EXP-165 ones; the representation share stays 10% of rho
(1% selection + 9% PrivTree instead of 10% PrivTree).

`patch()` re-points exp165_common -> exp164_common -> exp149_common to the EXP-168 paths (this process only).
"""
import exp149_common as C
import exp164_common as K164
import exp165_common as K165

ROOT = C.ROOT
RESULT = ROOT / 'results/exp168_privtree_special_atoms'
DOC = ROOT / 'experiments/EXP-168_privtree_special_atoms.md'
E165 = K165.RESULT
E161 = ROOT / 'results/exp161_autolate_mixed_resolution'
CORES = list(range(0, 28))   # 7 workers x 4 cores (32-63: other sessions' EXP-163 / EXP-166)
WORKERS = 7
SEED_BASE = 1680000
LABELS = dict(PT_UNIF='PrivTree + special-value cells + CoverageDefer + LateDoc + selected pair resolution (uniform decoding)',
              PT_MID='PrivTree + special-value cells + CoverageDefer + LateDoc + selected pair resolution (bin-midpoint decoding)')
SPECIAL_DEFAULT = (0, -1)       # EXP-153: schema `special_values`, default 0 and -1, kept if inside [min, max]
SELECTION_FRACTION = .01        # of rho_total, joint Gaussian count query
TREE_FRACTION = .09             # of rho_total, PrivTree (EXP-165: .10); mechanism keeps 1 - .10 = 90%
ALPHA = .01                     # EXP-123: P(any candidate with true count 0 is kept) <= ALPHA (Gaussian union bound)


def patch():
    K165.RESULT, K165.DOC, K165.SEED_BASE, K165.LABELS, K165.CORES, K165.WORKERS = RESULT, DOC, SEED_BASE, LABELS, CORES, WORKERS
    out = K165.patch()
    assert K164.RESULT == RESULT and out.RESULT == RESULT and abs(SELECTION_FRACTION + TREE_FRACTION - out.TREE_FRACTION) < 1e-15
    return out


def check_run(run):
    """EXP-165 resolution check (min(states, L) cells per axis; aim_multires_exp068.coarsen keeps the special cells apart)."""
    return K165.check_run(run)
