"""
Positive-definite kernels k(x, y) and finite-dimensional kernel approximations.

* ``Kernel(name, params)``: Gaussian, Laplacian, Wendland (compact support), mollified Wendland.
* ``NystromApproximation``: data-driven features psi(x) = Lambda_L^{-1/2} U_L^T k_L(x)
  (kernel paper, Sec. V), so that K_XX ~= Psi(X) Psi(X)^T.
* ``RandomFourierFeatures``: data-blind alternative for shift-invariant kernels.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist
from scipy.special import gamma
from tabulate import tabulate


def evaluate_gaussian(X1, X2, params):
    dists_sq = cdist(X1, X2, metric="sqeuclidean")
    return params["variance"] * np.exp(-dists_sq / (2 * params["lengthscale"] ** 2))


def fourier_transform_gaussian(omega, D, params):
    variance, ell = params["variance"], params["lengthscale"]
    scaling = variance * ((2 * np.pi * ell**2) ** (D / 2.0))
    return scaling * np.exp(-(ell**2 * np.sum(omega**2, axis=1)) / 2.0)


def evaluate_laplacian(X1, X2, params):
    return params["variance"] * np.exp(-cdist(X1, X2, metric="euclidean") / params["lengthscale"])


def fourier_transform_laplacian(omega, D, params):
    variance, ell = params["variance"], params["lengthscale"]
    numerator = variance * (2**D * np.pi ** ((D - 1) / 2.0) * gamma((D + 1) / 2.0) * ell**D)
    return numerator / (1 + ell**2 * np.sum(omega**2, axis=1)) ** ((D + 1) / 2.0)


def wendland_profile(r, k_smoothness):
    """Wendland radial profile phi(r) for r = dist / support (zero for r >= 1)."""
    phi = np.zeros_like(r)
    mask = r < 1.0
    rs = r[mask]
    if k_smoothness == 1:
        phi[mask] = np.power(1 - rs, 4) * (4 * rs + 1)
    elif k_smoothness == 2:
        phi[mask] = np.power(1 - rs, 6) * (35 * rs**2 + 18 * rs + 3)
    else:
        raise ValueError("Wendland kernel implemented for k_smoothness in {1, 2}.")
    return phi


def evaluate_wendland(X1, X2, params):
    """Compactly supported Wendland kernel with support radius R = support_factor * delta."""
    R = params["support_factor"] * params["delta"]
    return wendland_profile(cdist(X1, X2, metric="euclidean") / R, params["k_smoothness"])


def build_mollified_wendland_interpolator(params, d, epsilon=0.05, num_radii=500, mc_samples=100000):
    """1D cubic lookup table of the Wendland kernel convolved with a Gaussian of variance 2 eps^2 (MC)."""
    R = params["support_factor"] * params["delta"]
    radii = np.linspace(0, R + 4 * epsilon, num_radii)
    Y_samples = np.random.normal(0, np.sqrt(2) * epsilon, size=(mc_samples, d))
    kappa = np.zeros_like(radii)
    for i, r in enumerate(radii):
        x = np.zeros(d)
        x[0] = r
        dists = np.linalg.norm(Y_samples - x, axis=1)
        kappa[i] = np.mean(wendland_profile(dists / R, params["k_smoothness"]))
    return interp1d(radii, kappa, kind="cubic", bounds_error=False, fill_value=0.0)


def evaluate_mollified_wendland(X1, X2, params):
    if params.get("interpolator") is None:
        raise ValueError("Build params['interpolator'] with build_mollified_wendland_interpolator first.")
    return params["interpolator"](cdist(X1, X2, metric="euclidean"))


KERNELS = {
    "gaussian": ("Gaussian (squared-exponential) RBF kernel", evaluate_gaussian,
                 fourier_transform_gaussian, {"variance": 1.0, "lengthscale": 1.0}),
    "laplacian": ("Laplacian (exponential) RBF kernel", evaluate_laplacian,
                  fourier_transform_laplacian, {"variance": 1.0, "lengthscale": 1.0}),
    "wendland": ("Compactly supported Wendland kernel (k = 1 or 2)", evaluate_wendland, None,
                 {"k_smoothness": 1, "support_factor": 18.0, "delta": 0.1}),
    "mollified_wendland": ("Twice-mollified Wendland kernel (spline lookup)", evaluate_mollified_wendland,
                           None, {"k_smoothness": 1, "support_factor": 18.0, "delta": 0.1,
                                  "interpolator": None}),
}


def list_kernels():
    print(tabulate([[k, v[0], v[3]] for k, v in KERNELS.items()],
                   ["Kernel", "Description", "Default params"], tablefmt="github"))


class Kernel:
    """Kernel by name; ``evaluate(X1, X2)`` returns the (N1, N2) kernel matrix."""

    def __init__(self, name, params=None):
        name = name.lower()
        if name not in KERNELS:
            raise ValueError(f"Kernel '{name}' not found. Available: {list(KERNELS)}")
        self.name = name
        _, self._eval, self._ft, defaults = KERNELS[name]
        self.params = {**defaults, **(params or {})}

    def __repr__(self):
        shown = {k: v for k, v in self.params.items() if k != "interpolator"}
        return f"Kernel('{self.name}', {shown})"

    def evaluate(self, X1, X2):
        return self._eval(np.atleast_2d(X1), np.atleast_2d(X2), self.params)

    __call__ = evaluate

    def fourier_transform(self, omega, D=1):
        if self._ft is None:
            raise NotImplementedError(f"No closed-form Fourier transform for '{self.name}'.")
        return self._ft(omega, D, self.params)


class NystromApproximation:
    """Nyström features from ``n_components`` landmarks sampled uniformly (without replacement) from X."""

    def __init__(self, kernel, n_components=100, random_state=None, eig_tol=1e-12):
        self.kernel = kernel
        self.n_components = n_components
        self.random_state = random_state
        self.eig_tol = eig_tol
        self.components_ = None
        self.normalization_ = None

    def fit(self, X):
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(X.shape[0], size=min(self.n_components, X.shape[0]), replace=False)
        self.components_ = X[idx]
        evals, U = np.linalg.eigh(self.kernel.evaluate(self.components_, self.components_))
        keep = evals > self.eig_tol
        self.normalization_ = U[:, keep] @ np.diag(1.0 / np.sqrt(evals[keep]))
        return self

    def transform(self, X):
        if self.components_ is None:
            raise RuntimeError("Call fit(X) before transform(X).")
        return self.kernel.evaluate(X, self.components_) @ self.normalization_


class RandomFourierFeatures:
    """Random (optionally orthogonal) Fourier features for Gaussian and Laplacian kernels."""

    def __init__(self, kernel, n_features=100):
        self.kernel = kernel
        self.n_features = n_features
        self.W = None
        self.b = None

    def _gaussian_frequencies(self, D, orthogonal):
        if not orthogonal:
            return np.random.randn(self.n_features, D)
        blocks = []
        for _ in range(int(np.ceil(self.n_features / D))):
            Q, R = np.linalg.qr(np.random.randn(D, D))
            Q = Q @ np.diag(np.sign(np.diag(R)))
            blocks.append(Q * np.sqrt(np.random.chisquare(D, size=(D, 1))))
        return np.vstack(blocks)[: self.n_features, :]

    def fit(self, n, orthogonal=True):
        ell = self.kernel.params.get("lengthscale", 1.0)
        W = self._gaussian_frequencies(n, orthogonal)
        if self.kernel.name == "gaussian":
            self.W = W / ell
        elif self.kernel.name == "laplacian":
            self.W = (W / np.sqrt(np.random.chisquare(df=1, size=(self.n_features, 1)))) / ell
        else:
            raise ValueError(f"RFF sampling for '{self.kernel.name}' is not supported.")
        self.b = np.random.uniform(0, 2 * np.pi, size=(self.n_features, 1))
        return self

    def transform(self, X):
        if self.W is None:
            raise RuntimeError("Call fit() before transform().")
        variance = self.kernel.params.get("variance", 1.0)
        return np.sqrt(2 * variance / self.n_features) * np.cos(X @ self.W.T + self.b.T)
