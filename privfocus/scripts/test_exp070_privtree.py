"""EXP-070 implementation checks for PublicThetaPrivTree (dpmm env). Diagnostics only; the DP argument is the paper's
Corollary 1 matched to the code (see EXP-070 doc). Writes results/exp070_privtree_binning/verification/."""
import inspect
import json
import numpy as np
import dpmm.processing.binners as B
from privtree_public import PublicThetaPrivTree
from exp022_common import ROOT

OUT = ROOT / 'results/exp070_privtree_binning/verification'
RNG = np.random.default_rng(70)


class Guard(np.ndarray):
    """Array whose min/max raise: proves the fit never reads private extrema."""
    def min(self, *a, **k):
        raise AssertionError('private min read')

    def max(self, *a, **k):
        raise AssertionError('private max read')


def data(n=3000, upper=100000):
    x = np.where(RNG.random(n) < 0.3, 0, np.exp(RNG.normal(8, 1.5, n)))
    return np.clip(np.rint(x), 0, upper).astype(np.int64)


def record_noise(log):
    def noise(scale, size=None):
        log.append(scale)
        return float(RNG.laplace(0, scale))
    return noise


def keyed_noise(seed):
    """Laplace noise fixed per tree node (keyed by its interval), so two runs see identical node noise."""
    def noise(scale, size=None):
        lo, hi, _ = inspect.currentframe().f_back.f_locals['node_domain']
        r = np.random.default_rng([seed, abs(hash((float(lo[0]), float(hi[0])))) % (2 ** 32)])
        return float(r.laplace(0, scale))
    return noise


def truncate(full, k):
    """BFS with dpmm's leaf limit, using only the split decisions of the un-limited tree (post-processing)."""
    key = lambda v: (float(full.domains[v][0][0]), float(full.domains[v][1][0]))
    unvisited, leaves = ['v_0'], []
    while unvisited:
        v, unvisited = unvisited[0], unvisited[1:]
        if v in full.children and len(leaves) + len(unvisited) + 2 <= k:
            unvisited += full.children[v]
        else:
            leaves.append(v)
    leaves = sorted(leaves, key=key)
    return [key(v)[0] for v in leaves] + [key(leaves[-1])[1]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    orig = B.laplace_noise
    try:
        # T1 public bounds: no private min/max, edges span the public range.
        x = data()
        b = PublicThetaPrivTree(public_n=3000, n_bins=16, epsilon=1.0, lower=0, upper=100000).fit(x.view(Guard))
        report['T1_public_bounds'] = dict(passed=bool(b.bins[0] == 0 and b.bins[-1] == 100000), n_bins=b.n_bins)

        # T2 noise diagnostic: scale = 3/eps on every visited node, delta = scale ln 2, theta public and n-free.
        log = []
        B.laplace_noise = record_noise(log)
        eps, k = 0.05, 32
        b = PublicThetaPrivTree(public_n=3000, n_bins=k, epsilon=eps, lower=0, upper=100000).fit(x)
        b2 = PublicThetaPrivTree(public_n=3000, n_bins=k, epsilon=eps, lower=0, upper=100000).fit(x[:-1])
        d1 = B.PrivTreeBinner(n_bins=k, epsilon=eps, lower=0, upper=100000)
        d1.fit(x)
        d2 = B.PrivTreeBinner(n_bins=k, epsilon=eps, lower=0, upper=100000)
        d2.fit(x[:-1])
        report['T2_noise'] = dict(passed=bool(np.allclose(log[:len(b.domains)], 3 / eps) and np.isclose(b.decay, 3 / eps * np.log(2))
                                              and b.theta == b2.theta == 3000 / 32),
                                  calls_first_fit=len(b.domains), scale=3 / eps, decay=float(b.decay), public_theta=[b.theta, b2.theta],
                                  dpmm_theta_D_vs_neighbour=[d1.theta, d2.theta], spent_epsilon=b.spent_epsilon)

        # T3 leaf limit is post-processing: limited run == truncate(unlimited run) under identical node noise.
        same, trials = 0, 300
        for t in range(trials):
            xt, kt, et = data(int(RNG.integers(500, 5000))), int(RNG.integers(4, 40)), float(RNG.choice([0.01, 0.1, 1.0]))
            B.laplace_noise = keyed_noise(t)
            lim = PublicThetaPrivTree(public_n=2000, n_bins=kt, epsilon=et, lower=0, upper=100000).fit(xt)
            full = PublicThetaPrivTree(public_n=2000, n_bins=kt, epsilon=et, lower=0, upper=100000, enforce_bins=False).fit(xt)
            same += [float(v) for v in lim.bins] == truncate(full, kt)
        report['T3_enforce_bins_postprocessing'] = dict(passed=same == trials, equal=same, trials=trials)

        # T4 neighbour sanity (statistical, not a proof): D vs D + one record at the public upper bound.
        B.laplace_noise = orig
        xs = data(800)
        xn = np.append(xs, 100000)
        runs, eps, k = 1500, 1.0, 6
        hist = [{}, {}]
        for i, arr in enumerate((xs, xn)):
            for _ in range(runs):
                e = tuple(PublicThetaPrivTree(public_n=800, n_bins=k, epsilon=eps, lower=0, upper=100000).fit(arr).bins)
                hist[i][e] = hist[i].get(e, 0) + 1
        common = [e for e in hist[0] if hist[0][e] >= 50 and hist[1].get(e, 0) >= 50]
        ratios = [abs(np.log(hist[0][e] / hist[1][e])) for e in common]
        report['T4_neighbour_sanity'] = dict(epsilon=eps, runs_each=runs, events_compared=len(common),
                                             max_abs_log_ratio=float(max(ratios)) if ratios else None,
                                             note='frequent outputs only; sampling error about 0.2-0.3 at 50 counts; flag only if far above epsilon')
        report['T4_neighbour_sanity']['passed'] = bool(ratios) and max(ratios) <= eps + 0.35
    finally:
        B.laplace_noise = orig
    (OUT / 'tests.json').write_text(json.dumps(report, indent=2, default=float))
    for k_, v in report.items():
        print(k_, 'PASS' if v.get('passed') else 'FAIL', {a: b for a, b in v.items() if a != 'passed'})


if __name__ == '__main__':
    main()
