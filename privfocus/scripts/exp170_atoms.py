"""EXP-170 release: exp168_atoms.release copied; lines that differ are marked # FULL.

Per DP run: the EXP-168 special-value selection (one joint Gaussian count query, 1% of rho, EXP-123 threshold), then per
PrivTree column a PublicThetaPrivTree on ALL rows of the column (# FULL; EXP-168 used only the rows that are not a kept code)
with at most 32 - #kept bins and theta = public_n / (32 - #kept) (the EXP-149 rule; without a kept code 32 bins and
public_n / 32 exactly as PTRES), pure eps_c-DP with eps_c = sqrt(2 * 9% rho / k).
Post-processing (public, after the tree): an integer bin whose integers are all kept codes holds no row once the codes have
their own states; it is merged into its neighbour (the next bin, the previous one for the last bin) (# FULL).
States, encoding and decoding are exp168_atoms (kept codes first, then the bins; a code value never decodes from a bin).
"""
import math
import numpy as np
import exp168_atoms as X

K = X.K


def merge_code_only_bins(edges, atoms, integer):
    """Remove the edges of integer bins [a, b) whose integers ceil(a) .. ceil(b)-1 are all kept codes (public post-processing)."""
    e = [float(x) for x in edges]
    if not integer or not atoms: return e, 0
    merged = 0
    while len(e) > 2:
        bad = [i for i in range(len(e) - 1) if math.ceil(e[i]) <= math.ceil(e[i + 1]) - 1
               and set(range(math.ceil(e[i]), math.ceil(e[i + 1]))) <= {int(a) for a in atoms}]
        if not bad: break
        i = bad[0]; del e[i + 1 if i + 1 < len(e) - 1 else i]; merged += 1
    return e, merged


def release(frame, schema, inverse, rho_total, public_n, rng, journal):
    """Special-value selection (rho_sel) then one PrivTree per column on all rows (rho_tree); returns the release record."""
    from privtree_public import PublicThetaPrivTree
    import exp131_132_atoms as A
    from exp149_release import bounds
    C = K.C
    cols = A.eligible(schema, inverse); k = len(cols)
    rho_sel, rho_tree = K.SELECTION_FRACTION * rho_total, K.TREE_FRACTION * rho_total
    sel = X.select(frame, schema, cols, rho_sel, rng, journal)
    noisy = {(r['column'], r['code']): r['noisy_count'] for r in sel['rows']}
    eps_c = math.sqrt(2 * rho_tree / k) if k else 0.
    out = {}
    for c in cols:
        f = schema['fields'][c]; atoms = sel['kept'].get(c, []); lo, hi = bounds(f); nb = C.MAX_BINS - len(atoms)
        n_c = public_n  # FULL: theta = public_n / nb (EXP-149 rule on all rows)
        v = frame[c].to_numpy(dtype=float)  # FULL: all rows go into the tree
        journal.append(dict(operation='privtree_column', column=c, epsilon=eps_c, rho=eps_c ** 2 / 2, atoms=atoms, tree_input='all rows', reserved_kst=C.now()))
        tree = PublicThetaPrivTree(public_n=n_c, n_bins=nb, epsilon=eps_c, lower=lo, upper=hi, enforce_bins=True)
        tree.fit(v)
        assert abs(tree.spent_epsilon - eps_c) < 1e-12, (tree.spent_epsilon, eps_c)
        assert abs(tree.scale - 3. / eps_c) < 1e-9 * tree.scale and abs(tree.theta - n_c / nb) < 1e-9 * max(1., n_c / nb)
        raw = [float(x) for x in tree.bins]
        assert raw[0] == lo and raw[-1] == hi and all(b > a for a, b in zip(raw, raw[1:])) and len(raw) - 1 <= nb
        edges, merged = merge_code_only_bins(raw, atoms, f['type'] == 'int')  # FULL
        assert edges[0] == lo and edges[-1] == hi and set(edges) <= set(raw)
        out[c] = dict(edges=edges, n_bins=len(edges) - 1, tree_bins=len(raw) - 1, code_only_bins_merged=merged, atoms=atoms,  # FULL
                      atom_noisy_counts=[noisy[(c, a)] for a in atoms], states=len(atoms) + len(edges) - 1, tree_public_n=n_c, lower=lo, upper=hi,
                      integer=f['type'] == 'int', epsilon=eps_c, laplace_scale=float(tree.scale), depth_bias=float(tree.decay), theta=float(tree.theta))
    rho_pt = sum(x['epsilon'] ** 2 / 2 for x in out.values())
    return dict(columns=out, eligible=cols, k=k, rho_total=rho_total, rho_atom_selection=rho_sel, rho_privtree=rho_pt, rho_privtree_target=rho_tree,
                rho_tree_recomputed=rho_sel + rho_pt, epsilon_per_column=eps_c, public_n=public_n, max_states=C.MAX_BINS, fanout=2,
                atom_selection={k_: v for k_, v in sel.items() if k_ != 'kept'}, atoms={c: v['atoms'] for c, v in out.items() if v['atoms']},
                composition='Gaussian special-value counts (rho_sel-zCDP) then per column pure eps_c-DP PrivTree on all rows (eps_c^2/2-zCDP); '
                            'rho_tree_recomputed = rho_sel + sum over k columns (= 10% of rho)',
                theta_rule='public_n / (32 - #kept) on all rows of the column; code-only integer bins merged afterwards (post-processing)',
                code='exp170_atoms.release (exp168_atoms.release copied, # FULL lines)')
