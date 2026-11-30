"""EXP-168 special-value cells for the PrivTree columns (release in the dpmm env, encoding/decoding in the aim env).

Selection — one joint Gaussian count query before the trees:
  candidates  (column c, code a) for every PrivTree column c (exp131_132_atoms.eligible, the EXP-149/164/165 columns) and
              every special code a of c: schema `special_values`, default (0, -1), kept when min <= a <= max (EXP-153 rule;
              public schema only, the seven datasets use the default)
  answer      exact number of Train rows with value == a. A row has one value per column, so adding or removing a row
              changes at most one candidate per column, by 1: L2 sensitivity sqrt(k_a), k_a = columns with a candidate
  noise       N(0, sigma^2), sigma^2 = k_a / (2 rho_sel)  ->  rho_sel-zCDP (rho_sel = 1% of rho)
  rule        keep (c, a) iff noisy count >= z sigma, z = sqrt(2 ln(M / alpha)), M = candidates, alpha = 0.01 (EXP-123):
              a candidate with true count 0 is kept with probability <= alpha / M, all candidates together <= alpha
Trees — each PrivTree column, pure eps_c-DP, eps_c = sqrt(2 rho_tree / k), rho_tree = 9% of rho, k = all PrivTree columns:
  no kept code  PublicThetaPrivTree(public_n, 32, ...) on the column, as EXP-149/165
  kept codes    rows with a kept code are removed; PublicThetaPrivTree(n_c, 32 - #kept, ...) on the remaining rows, with
                n_c = max(public_n - sum of the kept noisy counts, public_n / 32): theta = n_c / (32 - #kept) is the EXP-149
                rule (public n / bins) applied to the rows the tree bins; n_c is post-processing of the selection output
States — kept codes first (ascending), then the PrivTree bins: aim_multires_exp068.coarsen keeps the first
  len(inverse[c]['atoms']) states apart at every pair resolution, so the special cells are never merged with a bin.
Decoding — a special state gives exactly its code; a bin state is decoded by exp149_generate.decode (unchanged); an
  integer value that falls on a kept code inside a bin is redrawn among the bin's other integers (UNIF) or moved to the
  nearest other integer of the bin (MID); a float value equal to a kept code is moved to the next float toward the bin end.
"""
import math
import numpy as np
import pandas as pd
import exp168_common as K


def special_codes(field):
    """EXP-153 rule (exp153_common.atoms_of): documented codes, default 0 and -1, inside the public range."""
    return sorted({float(a) for a in field.get('special_values', K.SPECIAL_DEFAULT) if float(field['min']) <= float(a) <= float(field['max'])})


def candidates(schema, cols):
    return [(c, a) for c in cols for a in special_codes(schema['fields'][c])]


def scale(cand, rho_sel, alpha=K.ALPHA):
    k_a, m = len({c for c, _ in cand}), len(cand)
    if not m: return dict(columns_with_candidates=0, candidates=0, sigma=None, z=None, threshold=None, l2_sensitivity_sq=0)
    sigma = math.sqrt(k_a / (2 * rho_sel)); z = math.sqrt(2 * math.log(m / alpha))
    return dict(columns_with_candidates=k_a, candidates=m, sigma=sigma, z=z, threshold=z * sigma, l2_sensitivity_sq=k_a, alpha=alpha)


def exact_counts(frame, cand):
    """Kept local; never saved."""
    return np.array([float(np.sum(frame[c].to_numpy(dtype=float) == a)) for c, a in cand])


def select(frame, schema, cols, rho_sel, rng, journal):
    cand = candidates(schema, cols); sc = scale(cand, rho_sel)
    journal.append(dict(operation='special_value_counts', candidates=len(cand), l2_sensitivity_sq=sc['l2_sensitivity_sq'], sigma=sc['sigma'],
                        rho=rho_sel, reserved_kst=K.C.now()))
    if not cand: return dict(sc, rows=[], kept={}, rho=rho_sel, exact_counts_saved=False)
    noisy = exact_counts(frame, cand) + np.asarray(rng.normal(0., sc['sigma'], len(cand)), dtype=float)
    rows = [dict(column=c, code=a, noisy_count=float(v), kept=bool(v >= sc['threshold'])) for (c, a), v in zip(cand, noisy)]
    kept = {}
    for r in rows:
        if r['kept']: kept.setdefault(r['column'], []).append(r['code'])
    return dict(sc, rows=rows, kept={c: sorted(v) for c, v in kept.items()}, rho=rho_sel, exact_counts_saved=False,
                noise='one Gaussian draw per candidate from the private RNG (secret, not stored)')


def release(frame, schema, inverse, rho_total, public_n, rng, journal):
    """Special-value selection (rho_sel) then one PrivTree per column (rho_tree); returns the release record."""
    from privtree_public import PublicThetaPrivTree
    import exp131_132_atoms as A
    from exp149_release import bounds
    C = K.C
    cols = A.eligible(schema, inverse); k = len(cols)
    rho_sel, rho_tree = K.SELECTION_FRACTION * rho_total, K.TREE_FRACTION * rho_total
    sel = select(frame, schema, cols, rho_sel, rng, journal)
    noisy = {(r['column'], r['code']): r['noisy_count'] for r in sel['rows']}
    eps_c = math.sqrt(2 * rho_tree / k) if k else 0.
    out = {}
    for c in cols:
        f = schema['fields'][c]; atoms = sel['kept'].get(c, []); lo, hi = bounds(f); nb = C.MAX_BINS - len(atoms)
        n_c = max(public_n - sum(noisy[(c, a)] for a in atoms), public_n / C.MAX_BINS) if atoms else public_n
        v = frame[c].to_numpy(dtype=float); rest = v[~np.isin(v, atoms)] if atoms else v
        journal.append(dict(operation='privtree_column', column=c, epsilon=eps_c, rho=eps_c ** 2 / 2, atoms=atoms, reserved_kst=C.now()))
        tree = PublicThetaPrivTree(public_n=n_c, n_bins=nb, epsilon=eps_c, lower=lo, upper=hi, enforce_bins=True)
        tree.fit(rest)
        assert abs(tree.spent_epsilon - eps_c) < 1e-12, (tree.spent_epsilon, eps_c)
        assert abs(tree.scale - 3. / eps_c) < 1e-9 * tree.scale and abs(tree.theta - n_c / nb) < 1e-9 * max(1., n_c / nb)
        edges = [float(x) for x in tree.bins]
        assert edges[0] == lo and edges[-1] == hi and all(b > a for a, b in zip(edges, edges[1:])) and len(edges) - 1 <= nb
        out[c] = dict(edges=edges, n_bins=len(edges) - 1, atoms=atoms, atom_noisy_counts=[noisy[(c, a)] for a in atoms],
                      states=len(atoms) + len(edges) - 1, tree_public_n=n_c, lower=lo, upper=hi, integer=f['type'] == 'int',
                      epsilon=eps_c, laplace_scale=float(tree.scale), depth_bias=float(tree.decay), theta=float(tree.theta))
    rho_pt = sum(x['epsilon'] ** 2 / 2 for x in out.values())
    return dict(columns=out, eligible=cols, k=k, rho_total=rho_total, rho_atom_selection=rho_sel, rho_privtree=rho_pt, rho_privtree_target=rho_tree,
                rho_tree_recomputed=rho_sel + rho_pt, epsilon_per_column=eps_c, public_n=public_n, max_states=C.MAX_BINS, fanout=2,
                atom_selection={k_: v for k_, v in sel.items() if k_ != 'kept'}, atoms={c: v['atoms'] for c, v in out.items() if v['atoms']},
                composition='Gaussian special-value counts (rho_sel-zCDP) then per column pure eps_c-DP PrivTree (eps_c^2/2-zCDP); '
                            'rho_tree_recomputed = rho_sel + sum over k columns (= 10% of rho, the EXP-165 representation share)',
                theta_rule='columns without a kept code: public_n / 32 (EXP-149); with kept codes: n_c / (32 - #kept), '
                           'n_c = max(public_n - kept noisy counts, public_n / 32)')


def plain(inverse):
    return {c: {k_: x for k_, x in v.items() if k_ != 'atoms'} for c, v in inverse.items()}


def inverse_with_atoms(base_inverse, rel):
    import exp149_generate as G
    inv = G.binned_inverse(base_inverse, rel)
    for c, r in rel['columns'].items():
        if r.get('atoms'): inv[c] = dict(inv[c], atoms=sorted(float(a) for a in r['atoms']), source='EXP-168 special-value cells + PrivTree release')
    return inv


def domain(inverse):
    return {c: len(v['values']) if v['kind'] == 'cat' else int(v['max'] - v['min'] + 1) if v['kind'] == 'integer'
            else len(v.get('atoms', [])) + len(v['edges']) - 1 for c, v in inverse.items()}


def encode(frame, schema, inverse):
    """exp131_132_atoms.baseline_encode on the bins, shifted by the number of kept codes; a kept code goes to its own state."""
    import exp131_132_atoms as A
    out = A.baseline_encode(frame, schema, plain(inverse))
    for c, v in inverse.items():
        atoms = v.get('atoms', [])
        if not atoms: continue
        x = frame[c].to_numpy(dtype=float); code = out[c].to_numpy(dtype=np.int64) + len(atoms)
        for i, a in enumerate(atoms): code = np.where(x == a, i, code)
        out[c] = code
    return out


def decode(discrete, schema, inverse, rel, mode, rng):
    """Returns (frame, per-column stats). Without kept codes this is exp149_generate.decode exactly (same RNG draws)."""
    import exp149_generate as G
    shifted, special = discrete.copy(), {}
    for c, v in inverse.items():
        a = len(v.get('atoms', []))
        if a:
            ids = np.asarray(discrete[c], dtype=np.int64); special[c] = ids < a; shifted[c] = np.where(ids < a, 0, ids - a)
    out = G.decode(shifted, schema, plain(inverse), rel, mode, rng); stats = {}
    for c, mask in special.items():
        atoms = np.asarray(inverse[c]['atoms'], float); ids = np.asarray(discrete[c], dtype=np.int64); f = schema['fields'][c]
        e = np.asarray(inverse[c]['edges'], float); j = np.asarray(shifted[c], dtype=np.int64); lo, hi = e[j], e[j + 1]
        val = out[c].to_numpy(dtype=float).copy(); hit = ~mask & np.isin(val, atoms); fallback = 0
        if hit.any() and f['type'] == 'int':
            a_, b_ = np.ceil(lo[hit]), np.ceil(hi[hit]) - 1
            inside = np.stack([(a_ <= x) & (x <= b_) for x in atoms])
            count = b_ - a_ + 1 - inside.sum(axis=0); ok = count >= 1; fallback = int((~ok).sum())
            if mode == 'UNIF':
                r = np.floor(rng.random(int(hit.sum())) * np.maximum(count, 1)); new = a_ + r
                for x, ins in zip(atoms, inside): new = new + (ins & (new >= x))
            else:
                mid = (lo[hit] + hi[hit]) / 2; base = np.clip(np.rint(mid), a_, np.maximum(a_, b_)); best = np.full(base.shape, np.nan)
                for d in (0, -1, 1, -2, 2, -3, 3):
                    cand = base + d; good = np.isnan(best) & (cand >= a_) & (cand <= b_) & ~np.isin(cand, atoms)
                    best = np.where(good, cand, best)
                ok = ok & ~np.isnan(best); fallback = int((~ok).sum()); new = np.where(np.isnan(best), base, best)
            idx = np.flatnonzero(hit); val[idx[ok]] = new[ok]
        elif hit.any():
            val[hit] = np.nextafter(val[hit], hi[hit])
        val[mask] = atoms[ids[mask]]
        assert not np.isin(val[~mask], atoms).any() or fallback > 0
        out[c] = np.clip(val, f['min'], f['max']).astype(np.int64) if f['type'] == 'int' else np.clip(val, f['min'], f['max'])
        stats[c] = dict(atoms=atoms.tolist(), special_rows=int(mask.sum()), collisions_moved=int(hit.sum()) - fallback, collisions_left=fallback)
    return out[schema['columns']], stats
