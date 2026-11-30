"""EXP-070: dpmm PrivTreeBinner with a PUBLIC split threshold theta (dpmm itself is not modified).

dpmm 0.1.9 sets theta = arr.shape[0] / n_bins, i.e. from the exact private row count. Zhang et al. (SIGMOD 2016,
Theorem 3.1 / Corollary 1) prove epsilon-DP under insert/delete neighbours for a GIVEN theta; a data-dependent theta is
outside the theorem. This subclass only replaces that one line with theta = public_n / n_bins, where public_n comes from the
public protocol (split fraction x public benchmark size), never from the data. Noise scale lambda = 3/eps and the depth
bias delta = lambda ln 2 are inherited unchanged (Corollary 1, fanout beta = 2). Bounds must be the public domain."""
import numpy as np
from dpmm.processing.binners import Binner, PrivTreeBinner


class PublicThetaPrivTree(PrivTreeBinner):
    def __init__(self, public_n, n_bins, epsilon, lower, upper, enforce_bins=True):
        assert epsilon and epsilon > 0 and lower is not None and upper is not None and isinstance(n_bins, int)
        super().__init__(n_bins=n_bins, enforce_bins=enforce_bins, epsilon=epsilon, lower=lower, upper=upper)
        self.public_n = float(public_n)

    def fit(self, arr):
        """PrivTreeBinner.fit with theta from public_n; everything else as in dpmm 0.1.9."""
        Binner.fit(self, arr)
        self.theta = self.public_n / self.n_bins
        assert self.has_bounds
        eps = self.epsilon
        self.scale = (2 * self.beta - 1) / ((self.beta - 1) * self.spend_epsilon(eps))
        self.decay = self.scale * np.log(2)
        self.domains, self.children, self.counts, self.depths, self.leaf_nodes = self.priv_tree(data=arr, eps=eps)
        leaves = sorted(self.leaf_nodes, key=lambda x: tuple(self.domains[x][0]))
        self.bins = [self.domains[v][0][0] for v in leaves] + [self.domains[leaves[-1]][1][0]]
        self.n_bins = len(self.bins) - 1
        return self
