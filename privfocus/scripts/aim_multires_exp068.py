"""AIM with public many-to-one histogram queries; private PRNG is independent.

The finite PGM domain stays at the existing 32 states. Numerical states are
merged for pair/triple queries. Every record contributes to exactly one cell,
so add/remove L2 sensitivity remains 1. Full-domain model-size filtering is
retained: fewer measured cells do not imply smaller junction trees.
"""
import dataclasses
import math
import sys
import numpy as np
from exp068_common import ROOT
sys.path.insert(0, str(ROOT / 'third_party/aim-reference-exp022/mechanisms'))
from aim import AIM, compile_workload, filter_candidates
from mbi import estimation, LinearMeasurement
import jax.numpy as jnp


def coarsen(size, cells, atom_count=0):
    if size <= cells:
        return np.arange(size, dtype=np.int32)
    assert 0 <= atom_count < cells
    tail = size - atom_count
    code = np.arange(size, dtype=np.int32)
    code[atom_count:] = atom_count + np.arange(tail) * (cells - atom_count) // tail
    assert code.max() + 1 == cells and np.array_equal(code[:atom_count], np.arange(atom_count))
    return code


@dataclasses.dataclass(frozen=True, eq=False)
class AggregatedQuery:
    index: tuple
    cells: int
    norm_sq: int
    use_for_total_estimation: bool = False

    def __call__(self, factor):
        return jnp.zeros(self.cells).at[jnp.asarray(self.index)].add(factor.datavector())

    def op_norm_sq(self):
        return float(self.norm_sq)

    __hash__ = object.__hash__


def query_for(clique, domain, fields, inverse, multires):
    order = len(clique)
    limit = 8 if order == 3 else (16 if multires and order == 2 else 32)
    maps = []
    for c in clique:
        n = domain[c]
        maps.append(coarsen(n, limit, len(inverse[c].get('atoms', [])))
                    if fields[c]['type'] != 'cat' and order > 1 else np.arange(n))
    if all(np.array_equal(m, np.arange(domain[c])) for c, m in zip(clique, maps)):
        return None, domain.size(clique)
    shape = tuple(int(m.max()) + 1 for m in maps)
    grid = np.meshgrid(*maps, indexing='ij')
    index = np.ravel_multi_index([g.ravel() for g in grid], shape)
    count = math.prod(shape)
    norm_sq = int(np.bincount(index, minlength=count).max())
    return AggregatedQuery(tuple(index.tolist()), count, norm_sq), count


class MultiResolutionAIM(AIM):
    def __init__(self, *args, fields, inverse, multires, triples, forced=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.fields, self.inverse = fields, inverse
        self.multires, self.triples, self.forced = multires, list(triples), list(forced)
        self.measurements_saved, self.audit, self.round_audit = [], {}, []

    def run(self, data, workload, num_synth_rows, progress=None):
        # Preserve the common pair-selection weights; do not let added triples
        # indirectly change every pair's weight in the 2x2 ablation.
        candidates = compile_workload(workload)
        median_weight = float(np.median([w for c, w in candidates.items() if len(c) == 2]))
        candidates.update({c: median_weight for c in self.triples})
        operators = {c: query_for(c, data.domain, self.fields, self.inverse, self.multires) for c in candidates}
        def project(model, c):
            q, _ = operators[c]
            f = model.project(c)
            return np.asarray(q(f) if q is not None else f.datavector())
        answers = {c: project(data, c) for c in candidates}  # never serialized
        oneway = [c for c in candidates if len(c) == 1]
        initial = list(dict.fromkeys(oneway + self.forced))
        assert all(c in candidates for c in initial)
        rounds = self.rounds or 16 * len(data.domain)
        sigma = np.sqrt(rounds / (2 * .9 * self.rho))
        eps = np.sqrt(8 * .1 * self.rho / rounds)
        used = len(initial) * .5 / sigma**2
        assert used < self.rho
        measurements = []
        def measure(c, std):
            q, cells = operators[c]
            y = answers[c] + self.gaussian_noise(std, cells)
            kw = {} if q is None else {'query': q}
            measurements.append(LinearMeasurement(y, c, stddev=std, **kw))
            self.measurements_saved.append(dict(clique=c, stddev=float(std), cells=cells,
                                                aggregated=q is not None, noisy=y.copy()))
        for c in initial:
            measure(c, sigma)
        def fit(warm_start=None):
            # All operators preserve total mass. The reference estimator only
            # recognizes identity queries; generalize the same inverse-variance
            # total estimate so coarse measurements are not silently excluded.
            totals = [float(np.sum(m.noisy_measurement)) for m in measurements]
            variances = [float(m.stddev**2 * np.size(m.noisy_measurement)) for m in measurements]
            total = max(1., float(np.average(totals, weights=1/np.asarray(variances))))
            return estimation.MirrorDescent().estimate(data.domain, measurements, known_total=total,
                        iters=self.max_iters, warm_start=warm_start)
        model = fit()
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
                 rho_used=float(used), dp_model_change=change))
            if progress:
                progress(dict(round=t, rho_used=float(used), rho_budget=float(self.rho), clique=list(c)))
            print(f'round={t} clique={c} cells={operators[c][1]} rho={used/self.rho:.6f}', flush=True)
            if change <= sigma * np.sqrt(2 / np.pi) * operators[c][1]:
                sigma /= 2
                eps *= 2
        model = fit(potentials)
        assert used <= self.rho * (1 + 1e-10)
        self.audit = dict(adjacency='add/remove', bounded=self.bounded, rho_budget=float(self.rho),
                          rho_used=float(used), initial_rho=float(len(initial) / (2 * (np.sqrt(rounds/(2*.9*self.rho)))**2)),
                          initial_cliques=[list(c) for c in initial], rounds=t,
                          private_rng='fresh OS-entropy Generator; seed/state not saved',
                          score_l1_sensitivity='abs(public weight); many-to-one cell contribution exactly 1',
                          histogram_l2_sensitivity=1, max_model_size=self.max_model_size,
                          pair_weights_unchanged=True, all_measurements_jointly_fitted=True)
        return model, model.synthetic_data(rows=num_synth_rows)
