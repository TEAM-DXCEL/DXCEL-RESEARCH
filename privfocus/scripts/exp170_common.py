"""EXP-170: EXP-168 with one change — the PrivTree of a column with kept special codes is built on ALL rows of the column
(as PTRES / EXP-165), and the special codes are taken out of their bins afterwards (exp170_atoms.release).

EXP-168 removed the special-code rows before the tree; with the PrivTree depth penalty the remaining mass no longer drove
the fine splits near 0 (post-hoc: Shoppers 32 -> 13-24 bins) and Default/Shoppers wsd3 got worse. Here the tree input,
theta rule (public_n / bins) and bin count rule are those of PTRES except that the tree has at most 32 - #kept bins.
Selection (1% of rho), PrivTree budget (9%), mechanism (ResolutionAIM, 90%), encoding, decoding and evaluation are the
EXP-168 code. `patch()` re-points exp168_common -> exp165_common -> exp164_common -> exp149_common to the EXP-170 paths.
"""
import exp149_common as C
import exp168_common as K168

ROOT = C.ROOT
RESULT = ROOT / 'results/exp170_privtree_full_tree_atoms'
DOC = ROOT / 'experiments/EXP-170_privtree_full_tree_atoms.md'
E168 = K168.RESULT
E165 = K168.E165
CORES = list(range(0, 28))   # 7 workers x 4 cores (32-63: other sessions)
WORKERS = 7
SEED_BASE = 1700000
LABELS = dict(PT_UNIF='PrivTree on all rows + special-value cells taken out + PTRES mechanism (uniform decoding)',
              PT_MID='PrivTree on all rows + special-value cells taken out + PTRES mechanism (bin-midpoint decoding)')


def patch():
    K168.RESULT, K168.DOC, K168.SEED_BASE, K168.LABELS, K168.CORES, K168.WORKERS = RESULT, DOC, SEED_BASE, LABELS, CORES, WORKERS
    out = K168.patch()
    assert out.RESULT == RESULT
    import exp168_atoms as X
    import exp170_atoms as F
    X.release = F.release   # the only behavioural change (used by exp168_entry.release)
    return out


def check_run(run):
    return K168.check_run(run)
