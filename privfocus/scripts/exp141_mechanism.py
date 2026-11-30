"""EXP-141 late relation guarantee on SL-AIM (EXP-124 BASE path).

LateGuaranteeAIM runs the unchanged EXP-124 BASE/AIM loop (aim_multires_exp068.MultiResolutionAIM.run, copied here
line for line) with a public reserve r*rho counted as already used in the AIM schedule (sigma, epsilon, stop rule and
model-size ramp see a (1-r)*rho budget). After the loop:
  AIM-95  the final AIM model (all DP measurements so far) is kept and sampled (post-processing only);
  LATE    the documentation pairs that this run's AIM never selected (decided from the DP selection transcript only)
          are measured once each at sigma_late = sqrt(m_u / (2 * r * rho)), all measurements are refitted and sampled.
Pairs whose addition would push the public junction-tree size over max_model_size are skipped in list order; an
unspent reserve (m_u = 0 or skipped pairs) is never reallocated. r = 0 and no pairs reproduces EXP-124 BASE exactly.
Gaussian histograms have L2 sensitivity 1 (add/remove); each costs 1/(2 sigma^2) zCDP; EM costs eps^2/8.
"""
import numpy as np
from exp108_generate import JournaledAIM
from aim_multires_exp068 import compile_workload, filter_candidates, query_for
from mbi import LinearMeasurement, estimation, junction_tree


def key(c):
    return tuple(sorted(c))


class LateGuaranteeAIM(JournaledAIM):
    def __init__(self, *args, late_pairs, reserve_fraction, sample_seed, **kw):
        super().__init__(*args, **kw)
        self.late_pairs = [tuple(p) for p in late_pairs]; self.reserve_fraction = float(reserve_fraction)
        self.sample_seed = int(sample_seed); self.phase = 'aim'; self.late_audit = []

    def charge(self, kind, rho, **detail):
        super().charge(kind, rho, phase=self.phase, **detail)

    def sample(self, model, n):
        np.random.seed(self.sample_seed)  # public sampling RNG; identical for AIM-95 and LATE outputs
        return model.synthetic_data(rows=n)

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
            errors = {c: w * (np.linalg.norm(answers[c] - project(model, c), 1)
                       - np.sqrt(2 / np.pi) * sigma * operators[c][1]) for c, w in small.items()}
            c = self.exponential_mechanism(errors, eps, max(abs(w) for w in small.values()))
            measure(c, sigma)
            z = project(model, c)
            cliques = list(set(m.clique for m in measurements))
            potentials = model.potentials.expand(cliques)
            model = fit(potentials)
            change = float(np.linalg.norm(project(model, c) - z, 1))
            self.round_audit.append(dict(round=t, clique=c, cells=operators[c][1],
                 sigma=float(sigma), selection_rho=float(selection_rho), measurement_rho=float(measurement_rho),
                 rho_used=float(used - reserve), dp_model_change=change))
            if progress:
                progress(dict(round=t, rho_used=float(used - reserve), rho_budget=float(self.rho), clique=list(c), stage='aim'))
            print(f'round={t} clique={c} cells={operators[c][1]} rho={used/self.rho:.6f}', flush=True)
            if change <= sigma * np.sqrt(2 / np.pi) * operators[c][1]:
                sigma /= 2
                eps *= 2
        model = fit(potentials)
        assert used <= self.rho * (1 + 1e-10)
        spent_aim = used - reserve
        aim_last_sigma = float(sigma)
        # ---- AIM-95: post-processing of the DP measurements so far (no new query) ----
        self.model_aim95, self.synth_aim95 = model, self.sample(model, num_synth_rows)
        self.cliques_aim95 = sorted({key(m.clique) for m in measurements})
        # ---- LATE: documentation pairs never selected by this run's AIM (DP transcript only) ----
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
                          private_rng='fresh OS-entropy Generator; seed/state not saved',
                          histogram_l2_sensitivity=1, max_model_size=self.max_model_size,
                          pair_weights_unchanged=True, all_measurements_jointly_fitted=True)
        return model, self.sample(model, num_synth_rows)


def build(schema, inverse, rng, hp, late_pairs, reserve_fraction, sample_seed, debit=None):
    return LateGuaranteeAIM(1., 1e-6, prng=rng, fields=schema['fields'], inverse=inverse, multires=False, triples=[],
                            forced=[], debit=debit, late_pairs=late_pairs, reserve_fraction=reserve_fraction,
                            sample_seed=sample_seed, **hp)


def ledger(mech):
    """Independent recomputation: every charge = a saved measurement or a round selection; total + unspent = rho."""
    a = mech.audit; rounds = mech.round_audit; n0 = len(a['initial_cliques']); nl = len(mech.late_audit)
    measured = sum(.5 / m['stddev']**2 for m in mech.measurements_saved)
    selected = sum(r['selection_rho'] for r in rounds)
    debited = sum(e['rho'] for e in mech.costs)
    assert len(mech.measurements_saved) == n0 + len(rounds) + nl
    assert len(mech.costs) == n0 + 2 * len(rounds) + nl
    assert sum(e['operation'] == 'exponential_selection' for e in mech.costs) == len(rounds)
    assert abs(measured + selected - debited) < 1e-12 and abs(debited - a['rho_used']) < 1e-12
    assert abs(a['rho_used'] + a['rho_unspent_reserve'] - mech.rho) < 1e-10 * mech.rho and not mech.bounded
    phase = {}
    for e in mech.costs: phase[e['phase']] = phase.get(e['phase'], 0.) + e['rho']
    assert abs(phase.get('late_pairs', 0.) - a['rho_late']) < 1e-12
    return dict(rho_recomputed=float(debited), rho_budget=float(mech.rho), rho_unspent_reserve=a['rho_unspent_reserve'],
                phase_rho=phase, initial_queries=n0, selection_queries=len(rounds), late_queries=nl,
                initial_rho=a['initial_rho'], passed=True)
