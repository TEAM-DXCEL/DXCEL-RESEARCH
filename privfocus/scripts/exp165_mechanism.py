"""EXP-165 ResolutionAIM = EXP-147 CoverageLateAIM with the pair resolution chosen by the AIM selection itself.

The run loop below is exp147_mechanism.CoverageLateAIM.run copied line for line (EXP-147 is frozen); the only changes are
marked "# RES":
  * every pair of two numeric bin columns enters the candidate set once per level L in `levels` (e.g. 32, 16, 8): the
    same clique measured on min(bins, L) merged cells per axis (exp160_common.mixed_query_for, order-preserving merge).
    Variants with the same number of cells are the same query and are kept once. All other cliques have one variant.
  * the selection score of a variant uses its own cells and its own aggregated error (same formula as before); the
    exponential mechanism chooses a (clique, level). Adding/removing one record changes every variant's answer by 1 in
    one cell, so each score still has sensitivity w_c: the mechanism's sensitivity max|w| and its eps^2/8 zCDP cost are
    unchanged. A larger candidate set does not change the privacy cost.
  * the model-size filter, the coverage bonus fraction, the late documentation pairs (measured at level `late_level`)
    and the accounting are per clique, as before.
With levels = (16,) and late_level = 16 this class is bit-identical to CoverageLateAIM under exp160's mixed query
(= the EXP-164 mechanism); with levels = (32,) to CoverageLateAIM (tested).
"""
import numpy as np
from exp141_mechanism import key, ledger  # noqa: F401
from exp147_mechanism import CoverageLateAIM
from exp160_common import mixed_query_for, is_bin_pair
from aim_multires_exp068 import compile_workload, filter_candidates
from mbi import LinearMeasurement, estimation, junction_tree

LEVELS = (32, 16, 8)
LATE_LEVEL = 16


def variants(clique, domain, fields, inverse, levels):
    """[(level or None, query, cells)] of a clique: one per distinct resolution (public domain and representation only)."""
    if not is_bin_pair(clique, inverse):
        q, cells = mixed_query_for(clique, domain, fields, inverse, False, coarse=max(domain[c] for c in clique))
        assert q is None
        return [(None, q, cells)]
    out, seen = [], set()
    for level in levels:
        q, cells = mixed_query_for(clique, domain, fields, inverse, False, coarse=level)
        if cells in seen: continue
        seen.add(cells); out.append((level, q, cells))
    return out


class ResolutionAIM(CoverageLateAIM):
    def __init__(self, *args, levels=LEVELS, late_level=LATE_LEVEL, **kw):
        super().__init__(*args, **kw)
        self.levels = tuple(int(x) for x in levels); self.late_level = int(late_level)

    def run(self, data, workload, num_synth_rows, progress=None):
        assert not self.multires and not self.triples and not self.forced
        candidates = compile_workload(workload)
        # RES: operators / answers are keyed by (clique, level); keys_of[c] lists the variants of a clique
        operators, keys_of = {}, {}
        for c in candidates:
            keys_of[c] = []
            for level, q, cells in variants(c, data.domain, self.fields, self.inverse, self.levels):
                operators[(c, level)] = (q, cells); keys_of[c].append((c, level))
        def apply(factor, k):
            q, _ = operators[k]
            return np.asarray(q(factor) if q is not None else factor.datavector())
        def project(model, k):
            return apply(model.project(k[0]), k)
        answers = {k: project(data, k) for k in operators}  # never serialized
        def late_key(p):  # RES: resolution of a late documentation pair (same rule as EXP-160/164)
            if not is_bin_pair(p, self.inverse): return (p, None)
            _, cells = mixed_query_for(p, data.domain, self.fields, self.inverse, False, coarse=self.late_level)
            return next(k for k in keys_of[p] if operators[k][1] == cells) if any(operators[k][1] == cells for k in keys_of[p]) else None
        oneway = [c for c in candidates if len(c) == 1]
        initial = list(dict.fromkeys(oneway))
        rounds = self.rounds or 16 * len(data.domain)
        sigma = np.sqrt(rounds / (2 * .9 * self.rho))
        eps = np.sqrt(8 * .1 * self.rho / rounds)
        reserve = self.reserve_fraction * self.rho
        used = len(initial) * .5 / sigma**2 + reserve
        assert used < self.rho
        measurements = []
        def measure(k, std):
            q, cells = operators[k]
            y = answers[k] + self.gaussian_noise(std, cells)
            kw = {} if q is None else {'query': q}
            measurements.append(LinearMeasurement(y, k[0], stddev=std, **kw))
            self.measurements_saved.append(dict(clique=k[0], stddev=float(std), cells=cells, level=k[1],
                                                aggregated=q is not None, noisy=y.copy()))
        self.phase = 'initial_1way'
        for c in initial:
            measure((c, None), sigma)
        def fit(warm_start=None):
            totals = [float(np.sum(m.noisy_measurement)) for m in measurements]
            variances = [float(m.stddev**2 * np.size(m.noisy_measurement)) for m in measurements]
            total = max(1., float(np.average(totals, weights=1/np.asarray(variances))))
            return estimation.MirrorDescent().estimate(data.domain, measurements, known_total=total,
                        iters=self.max_iters, warm_start=warm_start)
        model = fit()
        self.phase = 'aim'
        t, stop, potentials = 0, False, None
        while not stop:
            t += 1
            if self.rho - used < 2 * (.5 / sigma**2 + eps**2 / 8):
                remaining = self.rho - used
                sigma = np.sqrt(1 / (2 * .9 * remaining))
                eps = np.sqrt(8 * .1 * remaining)
                stop = True
            selection_rho, measurement_rho = eps**2 / 8, .5 / sigma**2
            used += selection_rho + measurement_rho
            small = filter_candidates(candidates, model, self.max_model_size * used / self.rho)
            if not small:
                raise RuntimeError('No candidate fits public PGM size limit')
            covered = {v for m in measurements if len(m.clique) == 2 for v in m.clique}
            errors, bonus = {}, {}
            for c, w in small.items():
                factor = model.project(c)
                fraction = sum(v not in covered for v in c) / 2 if len(c) == 2 else 0.
                for k in keys_of[c]:  # RES: one score per (clique, level)
                    bias = np.sqrt(2 / np.pi) * sigma * operators[k][1]
                    bonus[k] = self.coverage_strength * w * bias * fraction
                    errors[k] = w * (np.linalg.norm(answers[k] - apply(factor, k), 1) - bias) + bonus[k]
            k = self.exponential_mechanism(errors, eps, max(abs(w) for w in small.values()))
            c = k[0]
            positive = bool(bonus[k] > 0)
            self.coverage_audit.append(dict(round=t, clique=list(c), level=k[1], bonus=float(bonus[k]), covered_before=sorted(covered),
                                            strength=self.coverage_strength, candidates=len(errors), cliques=len(small), exact_scores_saved=False))
            measure(k, sigma)
            z = project(model, k)
            cliques = list(set(m.clique for m in measurements))
            potentials = model.potentials.expand(cliques)
            model = fit(potentials)
            change = float(np.linalg.norm(project(model, k) - z, 1))
            raw = change <= sigma * np.sqrt(2 / np.pi) * operators[k][1]
            deferred = bool(self.defer_coverage_annealing and raw and positive)
            self.round_audit.append(dict(round=t, clique=c, level=k[1], cells=operators[k][1],
                 sigma=float(sigma), selection_rho=float(selection_rho), measurement_rho=float(measurement_rho),
                 rho_used=float(used - reserve), dp_model_change=change,
                 coverage_bonus_positive=positive, raw_anneal_trigger=bool(raw), deferred_for_coverage=deferred))
            if progress:
                progress(dict(round=t, rho_used=float(used - reserve), rho_budget=float(self.rho), clique=list(c), stage='aim'))
            print(f'round={t} clique={c} level={k[1]} cells={operators[k][1]} rho={used/self.rho:.6f} bonus={bonus[k]:.3g} deferred={deferred}', flush=True)
            if raw and not deferred:
                sigma /= 2
                eps *= 2
        model = fit(potentials)
        assert used <= self.rho * (1 + 1e-10)
        spent_aim = used - reserve
        aim_last_sigma = float(sigma)
        self.model_aim95, self.synth_aim95 = model, self.sample(model, num_synth_rows)
        self.cliques_aim95 = sorted({key(m.clique) for m in measurements})
        selected = {key(r['clique']) for r in self.round_audit}
        unmeasured = [p for p in self.late_pairs if key(p) not in selected]
        current = [tuple(m.clique) for m in measurements]
        late, skipped = [], []
        for p in unmeasured:
            ok = junction_tree.hypothetical_model_size(data.domain, current + late + [p]) <= self.max_model_size
            (late if ok else skipped).append(p)
        spent_late = 0.
        if late:
            self.phase = 'late_pairs'
            sigma_late = float(np.sqrt(len(late) / (2 * reserve)))
            for p in late:
                k = late_key(p); assert k is not None and k in operators, p
                measure(k, sigma_late); spent_late += .5 / sigma_late**2
                self.late_audit.append(dict(clique=list(p), level=k[1], cells=operators[k][1], sigma=sigma_late, rho=.5 / sigma_late**2))
            potentials = model.potentials.expand(list(set(m.clique for m in measurements)))
            model = fit(potentials)
            if progress:
                progress(dict(round=t, rho_used=float(spent_aim + spent_late), rho_budget=float(self.rho), stage='late_pairs'))
        self.phase = 'done'
        unspent = reserve - spent_late
        assert unspent > -1e-12 * self.rho
        self.audit = dict(adjacency='add/remove', bounded=self.bounded, rho_budget=float(self.rho),
                          rho_used=float(spent_aim + spent_late), rho_used_aim=float(spent_aim), rho_late=float(spent_late),
                          rho_reserve=float(reserve), rho_unspent_reserve=float(max(0., unspent)),
                          reserve_fraction_of_rho=self.reserve_fraction, aim_last_sigma=aim_last_sigma,
                          initial_rho=float(len(initial) / (2 * (np.sqrt(rounds/(2*.9*self.rho)))**2)),
                          initial_cliques=[list(c) for c in initial], rounds=t,
                          documentation_pairs=[list(p) for p in self.late_pairs], aim_selected_documentation_pairs=[list(p) for p in self.late_pairs if key(p) in selected],
                          late_pairs=[list(p) for p in late], late_skipped_model_size=[list(p) for p in skipped],
                          late_sigma=float(np.sqrt(len(late) / (2 * reserve))) if late else None,
                          late_decided_from='DP selection transcript (round_audit) and public domain only',
                          coverage_strength=self.coverage_strength, defer_coverage_annealing=self.defer_coverage_annealing,
                          coverage_rounds_positive=int(sum(r['coverage_bonus_positive'] for r in self.round_audit)),
                          deferred_rounds=int(sum(r['deferred_for_coverage'] for r in self.round_audit)),
                          coverage_uses='public weights, public domain sizes, DP transcript (measured cliques); no extra private query',
                          resolution_levels=list(self.levels), late_level=self.late_level,
                          resolution_uses='public domain sizes and representation; the level is chosen by the same exponential mechanism as the clique',
                          private_rng='fresh OS-entropy Generator; seed/state not saved',
                          histogram_l2_sensitivity=1, max_model_size=self.max_model_size,
                          pair_weights_unchanged=True, all_measurements_jointly_fitted=True)
        return model, self.sample(model, num_synth_rows)


def build(schema, inverse, rng, hp, late_pairs, reserve_fraction, sample_seed, coverage_strength, defer, debit=None, levels=LEVELS, late_level=LATE_LEVEL):
    return ResolutionAIM(1., 1e-6, prng=rng, fields=schema['fields'], inverse=inverse, multires=False, triples=[],
                         forced=[], debit=debit, late_pairs=late_pairs, reserve_fraction=reserve_fraction,
                         sample_seed=sample_seed, coverage_strength=coverage_strength, defer_coverage_annealing=defer,
                         levels=levels, late_level=late_level, **hp)
