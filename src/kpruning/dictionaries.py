"""
Dictionaries of observables Psi = [psi_1, ..., psi_s].

Every dictionary has ``n`` (state dimension), ``s`` (number of functions) and
``evaluate(X, W=None)``, which returns Psi(X) of shape (N, s), or Psi(X) @ W when a
coefficient matrix W (s, s') describing a (pruned) subspace is given.
"""
import itertools

import numpy as np
from sklearn.cluster import KMeans

from kpruning.kernels import Kernel


def total_degree_exponents(n, d):
    """All multi-indices e in N^n with |e| <= d, ordered by total degree."""
    return [np.array(e, dtype=int)
            for deg in range(d + 1)
            for e in itertools.product(range(deg + 1), repeat=n) if sum(e) == deg]


def grid_centers(box, num_per_dim):
    """Uniform tensor grid of ``num_per_dim`` points per dimension over box (n, 2)."""
    box = np.asarray(box, dtype=float)
    axes = [np.linspace(lo, hi, num_per_dim) for lo, hi in box]
    return np.array(list(itertools.product(*axes)))


class Dictionary:
    n: int
    s: int

    def _evaluate(self, X):
        raise NotImplementedError

    def evaluate(self, X, W=None):
        X = np.atleast_2d(X)
        assert X.shape[1] == self.n, f"Expected input dimension {self.n}, got {X.shape[1]}"
        Phi = self._evaluate(X)
        if W is None:
            return Phi
        W = np.asarray(W)
        assert W.shape[0] == Phi.shape[1], f"W must have {Phi.shape[1]} rows, got {W.shape}"
        return Phi @ W

    __call__ = evaluate

    def __repr__(self):
        return f"{type(self).__name__}(n={self.n}, s={self.s})"


class Polynomial(Dictionary):
    """Monomials x^e with total degree |e| <= d."""

    def __init__(self, n, d):
        self.n, self.d = n, d
        self.exponents = total_degree_exponents(n, d)
        self.s = len(self.exponents)

    def _evaluate(self, X):
        return np.stack([np.prod(X**e, axis=1) for e in self.exponents], axis=1)


class Legendre(Dictionary):
    """Tensor-product Legendre polynomials prod_i P_{e_i}(x_i) with |e| <= d."""

    def __init__(self, n, d):
        self.n, self.d = n, d
        self.exponents = total_degree_exponents(n, d)
        self.s = len(self.exponents)

    @staticmethod
    def legendre_1d(x, max_deg):
        P = np.empty((x.shape[0], max_deg + 1))
        P[:, 0] = 1.0
        if max_deg >= 1:
            P[:, 1] = x
        for k in range(1, max_deg):
            P[:, k + 1] = ((2 * k + 1) * x * P[:, k] - k * P[:, k - 1]) / (k + 1)
        return P

    def _evaluate(self, X):
        leg = [self.legendre_1d(X[:, i], self.d) for i in range(self.n)]
        cols = []
        for e in self.exponents:
            vals = np.ones(X.shape[0])
            for i, ei in enumerate(e):
                vals *= leg[i][:, ei]
            cols.append(vals)
        return np.stack(cols, axis=1)


class Fourier(Dictionary):
    """cos(2 pi k.x) and sin(2 pi k.x) for integer k in [-d, d]^n, k != 0."""

    def __init__(self, n, d):
        self.n, self.d = n, d
        self.frequencies = [np.array(k) for k in itertools.product(range(-d, d + 1), repeat=n)
                            if any(k)]
        self.s = 2 * len(self.frequencies)

    def _evaluate(self, X):
        cols = []
        for k in self.frequencies:
            dot = 2 * np.pi * X @ k
            cols += [np.cos(dot), np.sin(dot)]
        return np.stack(cols, axis=1)


class _Centered(Dictionary):
    def __init__(self, centers):
        self.centers = np.atleast_2d(np.asarray(centers, dtype=float))
        self.n = self.centers.shape[1]
        self.s = self.centers.shape[0]

    def _dists(self, X):
        return np.linalg.norm(X[:, None, :] - self.centers[None, :, :], axis=2)


class ThinPlateSpline(_Centered):
    """r^2 log r around each center."""

    def _evaluate(self, X):
        r = self._dists(X)
        Phi = np.zeros_like(r)
        mask = r > 1e-10
        Phi[mask] = r[mask] ** 2 * np.log(r[mask])
        return Phi


class InverseMultiquadric(_Centered):
    """1 / sqrt(r^2 + c^2) around each center."""

    def __init__(self, centers, c=1.0):
        super().__init__(centers)
        self.c = c

    def _evaluate(self, X):
        return 1.0 / np.sqrt(self._dists(X) ** 2 + self.c**2)


class GaussianRBF(_Centered):
    """
    exp(-gamma_j ||x - c_j||^2). Centers either given, or a uniform grid of ``d`` points per
    dimension over ``box`` (original ``RadialBasis``); see also ``from_kmeans``.
    """

    def __init__(self, n=None, d=None, gamma=1.0, box=None, centers=None, gammas=None):
        if centers is None:
            assert n is not None and d is not None, "Give either centers or (n, d)."
            box = np.tile([[0.0, 1.0]], (n, 1)) if box is None else np.asarray(box, dtype=float)
            centers = grid_centers(box, d)
        super().__init__(centers)
        self.gammas = np.full(self.s, float(gamma)) if gammas is None else np.asarray(gammas, float)
        assert self.gammas.shape == (self.s,)

    def _evaluate(self, X):
        distsq = np.sum((X[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        return np.exp(-self.gammas[None, :] * distsq)

    @classmethod
    def from_kmeans(cls, X, n_centers, random_state=0, min_cluster_size=2, eps=1e-8):
        """Centers from k-means on X; gamma_j = 1 / (2 var_j) from the cluster spread."""
        km = KMeans(n_clusters=n_centers, n_init=10, random_state=random_state).fit(X)
        centers, labels = km.cluster_centers_, km.labels_
        global_var = np.mean(np.sum((X - centers[labels]) ** 2, axis=1))
        gammas = np.empty(n_centers)
        for j in range(n_centers):
            pts = X[labels == j]
            var = np.mean(np.sum((pts - centers[j]) ** 2, axis=1)) if len(pts) >= min_cluster_size else np.nan
            if not np.isfinite(var) or var <= 0:
                var = global_var
            gammas[j] = 1.0 / (2.0 * (var + eps))
        return cls(centers=centers, gammas=gammas), km


class CenteredPolynomial(Dictionary):
    """(x - c_j)^e for every center c_j and |e| <= degree; ordered center-major."""

    def __init__(self, centers, degree):
        self.centers = np.atleast_2d(np.asarray(centers, dtype=float))
        self.n = self.centers.shape[1]
        self.degree = degree
        self.exponents = np.array(total_degree_exponents(self.n, degree))
        self.s = self.centers.shape[0] * self.exponents.shape[0]

    def _evaluate(self, X):
        delta = X[:, None, None, :] - self.centers[None, :, None, :]
        return np.prod(delta ** self.exponents[None, None, :, :], axis=-1).reshape(X.shape[0], -1)


class KernelSections(Dictionary):
    """Kernel sections k(., c_j) at the given centers, e.g. Wendland functions on a grid."""

    def __init__(self, kernel: Kernel, centers):
        self.kernel = kernel
        self.centers = np.atleast_2d(np.asarray(centers, dtype=float))
        self.n = self.centers.shape[1]
        self.s = self.centers.shape[0]

    def _evaluate(self, X):
        return self.kernel.evaluate(X, self.centers)


class Combined(Dictionary):
    """Concatenation [Psi_1, Psi_2, ...] of dictionaries on the same state space."""

    def __init__(self, *dictionaries):
        assert len({d.n for d in dictionaries}) == 1, "All dictionaries must share n."
        self.parts = dictionaries
        self.n = dictionaries[0].n
        self.s = sum(d.s for d in dictionaries)

    def _evaluate(self, X):
        return np.hstack([d.evaluate(X) for d in self.parts])
