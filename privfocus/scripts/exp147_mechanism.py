"""EXP-147 CoverageLateAIM = EXP-141 LateGuaranteeAIM + EXP-139 COVERAGE_DEFER, nothing else.

The run loop below is exp141_mechanism.LateGuaranteeAIM.run copied line for line (EXP-141 is frozen and cannot be
refactored); the only additions are marked "# COVERAGE":
  * selection score of a pair c gets  + strength * w_c * sqrt(2/pi) * sigma * cells_c * (#endpoints of c not yet in any
    measured 2-way clique) / 2   (EXP-139 exp139_aim.DurableAIM.worst_approximated). It depends only on the public
    weight, public domain and the DP transcript (which cliques were measured), so the exponential mechanism's
    sensitivity max|w| and its eps^2/8 zCDP cost are unchanged.
  * annealing: when the usual sigma-halving trigger fires but the selected pair had a positive bonus, sigma/eps are not
    changed that round (EXP-139 annealing_decision). The trigger itself is computed from the DP model as before.
With strength = 0 and defer = False this class is bit-identical to LateGuaranteeAIM (tested, T1).
Budget: identical to EXP-141 (reserve r*rho counted as used throughout the AIM schedule; late pairs sigma = sqrt(m_u/(2 r rho))).
"""
import numpy as np
from exp141_mechanism import LateGuaranteeAIM, key, ledger  # noqa: F401  (ledger re-exported: same accounting)
from aim_multires_exp068 import compile_workload, filter_candidates, query_for
from mbi import LinearMeasurement, estimation, junction_tree


class CoverageLateAIM(LateGuaranteeAIM):
    def __init__(self, *args, coverage_strength, defer_coverage_annealing, **kw):
        super().__init__(*args, **kw)
        self.coverage_strength = float(coverage_strength); self.defer_coverage_annealing = bool(defer_coverage_annealing)
        self.coverage_audit = []

    def run(self, data, workload, num_synth_rows, progress=None):
        assert not self.multires and not self.triples and not self.forced
        candidates = compile_workload(workload)
        operators = {c: query_for(c, data.domain, self.fields, self.inverse, False) for c in candidates}
        def project(model, c):
            q, _ = operators[c]
            f = model.project(c)
            return np.asarray(q(f) if q is not None else f.datavector())
        answers = {c: project(data, c) for c in candidates}  # never serialized
        oneway = [c for c in candidates if len(c) == 1]
        initial = list(dict.fromkeys(oneway))
        rounds = self.rounds or 16 * len(data.domain)
        sigma = np.sqrt(rounds / (2 * .9 * self.rho))
        eps = np.sqrt(8 * .1 * self.rho / rounds)
        reserve = self.reserve_fraction * self.rho
        used = len(initial) * .5 / sigma**2 + reserve  # reserve counted as used in the whole AIM schedule
        assert used < self.rho
        measurements = []
        def measure(c, std):
            q, cells = operators[c]
            y = answers[c] + self.gaussian_noise(std, cells)
            kw = {} if q is None else {'query': q}
            measurements.append(LinearMeasurement(y, c, stddev=std, **kw))
            self.measurements_saved.append(dict(clique=c, stddev=float(std), cells=cells,
                                                aggregated=q is not None, noisy=y.copy()))
        self.phase = 'initial_1way'
        for c in initial:
            measure(c, sigma)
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
            # COVERAGE: columns already in a measured 2-way clique (DP transcript only)
            covered = {v for m in measurements if len(m.clique) == 2 for v in m.clique}
            errors, bonus = {}, {}
            for c, w in small.items():
                bias = np.sqrt(2 / np.pi) * sigma * operators[c][1]
                fraction = sum(v not in covered for v in c) / 2 if len(c) == 2 else 0.
                bonus[c] = self.coverage_strength * w * bias * fraction
                errors[c] = w * (np.linalg.norm(answers[c] - project(model, c), 1) - bias) + bonus[c]
            c = self.exponential_mechanism(errors, eps, max(abs(w) for w in small.values()))
            positive = bool(bonus[c] > 0)
            self.coverage_audit.append(dict(round=t, clique=list(c), bonus=float(bonus[c]), covered_before=sorted(covered),
                                            strength=self.coverage_strength, candidates=len(small), exact_scores_saved=False))
            measure(c, sigma)
            z = project(model, c)
            cliques = list(set(m.clique for m in measurements))
            potentials = model.potentials.expand(cliques)
            model = fit(potentials)
            change = float(np.linalg.norm(project(model, c) - z, 1))
            raw = change <= sigma * np.sqrt(2 / np.pi) * operators[c][1]
            deferred = bool(self.defer_coverage_annealing and raw and positive)  # COVERAGE
            self.round_audit.append(dict(round=t, clique=c, cells=operators[c][1],
                 sigma=float(sigma), selection_rho=float(selection_rho), measurement_rho=float(measurement_rho),
                 rho_used=float(used - reserve), dp_model_change=change,
                 coverage_bonus_positive=positive, raw_anneal_trigger=bool(raw), deferred_for_coverage=deferred))
            if progress:
                progress(dict(round=t, rho_used=float(used - reserve), rho_budget=float(self.rho), clique=list(c), stage='aim'))
            print(f'round={t} clique={c} cells={operators[c][1]} rho={used/self.rho:.6f} bonus={bonus[c]:.3g} deferred={deferred}', flush=True)
            if raw and not deferred:
                sigma /= 2
                eps *= 2
        model = fit(potentials)
        assert used <= self.rho * (1 + 1e-10)
        spent_aim = used - reserve
        aim_last_sigma = float(sigma)
        # ---- COV95: post-processing of the DP measurements so far (no new query) ----
        self.model_aim95, self.synth_aim95 = model, self.sample(model, num_synth_rows)
        self.cliques_aim95 = sorted({key(m.clique) for m in measurements})
        # ---- COVLATE: documentation pairs never selected by this run's AIM (DP transcript only) ----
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
                assert p in operators, p
                measure(p, sigma_late); spent_late += .5 / sigma_late**2
                self.late_audit.append(dict(clique=list(p), cells=operators[p][1], sigma=sigma_late, rho=.5 / sigma_late**2))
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
                          private_rng='fresh OS-entropy Generator; seed/state not saved',
                          histogram_l2_sensitivity=1, max_model_size=self.max_model_size,
                          pair_weights_unchanged=True, all_measurements_jointly_fitted=True)
        return model, self.sample(model, num_synth_rows)


def build(schema, inverse, rng, hp, late_pairs, reserve_fraction, sample_seed, coverage_strength, defer, debit=None):
    return CoverageLateAIM(1., 1e-6, prng=rng, fields=schema['fields'], inverse=inverse, multires=False, triples=[],
                           forced=[], debit=debit, late_pairs=late_pairs, reserve_fraction=reserve_fraction,
                           sample_seed=sample_seed, coverage_strength=coverage_strength, defer_coverage_annealing=defer, **hp)
