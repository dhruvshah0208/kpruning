"""
Geometry backends: principal angles between a subspace S and its Koopman image KS under a
chosen inner product, plus the operation of dropping the last k principal vectors.

Common interface (used by ``kpruning.pruning.prune``):

    backend.dim          current dimension of S
    backend.sines()      sin(theta_i), ascending; sines()[-1] is the invariance proximity
    backend.drop_last(k) S <- span of the first dim - k principal vectors (smallest angles)
    backend.coeffs       coefficients (s0, dim) of the current principal-vector basis of S with
                         respect to the *initial* basis (initial dictionary / initial W_V)

Backends:
  * ``L2Backend``           empirical L2(mu_X) inner product (TAC paper), with rank-one updates
  * ``RKHSExactBackend``    exact RKHS inner product (kernel paper, Algorithm 1)
  * ``RKHSNystromBackend``  Nystrom approximation of the RKHS geometry (kernel paper, Algorithm 2)
"""
import time

import numpy as np
import scipy.linalg

from kpruning.geometry.angles import principal_args
from kpruning.geometry.rank_one import drop_principal_vectors


# --------------------------------------------------------------------------- linear-algebra helpers

def gram_qr_factor(M, tol=1e-8):
    """
    Truncated QR factor of an implicit basis from its Gram matrix M = R^T R (kernel paper,
    lemma "obtaining QR decompositions via spectral truncation"). Eigenvalues <= tol are discarded.
    Returns (R, R_pinv) with R (r, s) and R_pinv (s, r) such that R_pinv^T M R_pinv = I_r.
    """
    evals, V = scipy.linalg.eigh(M)
    keep = evals > tol
    if not np.any(keep):
        n = M.shape[0]
        return np.zeros((0, n)), np.zeros((n, 0))
    sqrt_evals = np.sqrt(evals[keep])
    V_r = V[:, keep]
    Q, R = scipy.linalg.qr(np.diag(sqrt_evals) @ V_r.T, mode="economic")
    return R, V_r @ np.diag(1.0 / sqrt_evals) @ Q


def truncated_svd(A, tau):
    """SVD keeping singular values >= tau * sigma_max (relative threshold)."""
    U, S, Vh = np.linalg.svd(A, full_matrices=False)
    keep = S >= tau * (S[0] if S.size else 0.0)
    return U[:, keep], S[keep], Vh[keep, :]


# --------------------------------------------------------------------------- L2(mu_X)

class L2Backend:
    """
    Empirical L2(mu_X) geometry for S = span(Psi(X) c), KS = span(Psi(Y) c) (TAC paper).

    Parameters
    ----------
    Psi_X, Psi_Y : (N, s0) dictionary evaluated on snapshot pairs.
    rank_one : use the rank-one update / incremental-QR scheme (TAC Sec. VI) after the first
        SVD; otherwise recompute principal angles from scratch at every step.
    use_lapack : use the compiled DLAED9 routine for the rank-one updates when available.

    Note: as in the original code, only min(rank Psi(X), rank Psi(Y)) principal vectors are kept.
    """

    def __init__(self, Psi_X, Psi_Y, rank_one=True, use_lapack=True):
        assert Psi_X.ndim == 2 and Psi_X.shape == Psi_Y.shape
        self.Psi_X, self.Psi_Y = Psi_X, Psi_Y
        self.rank_one, self.use_lapack = rank_one, use_lapack
        t0 = time.time()
        theta, self.Q_U, _ = principal_args(Psi_X, Psi_Y)
        self._sin = np.sin(theta)
        self.coeffs = np.linalg.lstsq(Psi_X, self.Q_U, rcond=None)[0]      # Q_U = Psi_X @ coeffs
        self.KQ_U = Psi_Y @ self.coeffs
        if rank_one:
            self.W, self.R = np.linalg.qr(self.KQ_U, mode="reduced")
        self.time_first_computation = time.time() - t0

    @property
    def dim(self):
        return self.Q_U.shape[1]

    def sines(self):
        return self._sin

    @property
    def basis(self):
        """Current orthonormal principal-vector basis of S evaluated on X, shape (N, dim)."""
        return self.Q_U

    def drop_last(self, k):
        if self.rank_one:
            self._sin, T, self.W, self.R = drop_principal_vectors(
                self.Q_U, self.W, self.R, self._sin, k, self.use_lapack)
            self.Q_U = self.Q_U @ T
            self.coeffs = self.coeffs @ T
        else:
            S, KS, C = self.Q_U[:, :-k], self.KQ_U[:, :-k], self.coeffs[:, :-k]
            theta, self.Q_U, _ = principal_args(S, KS)
            self._sin = np.sin(theta)
            reorder = np.linalg.lstsq(S, self.Q_U, rcond=None)[0]
            self.KQ_U = KS @ reorder
            self.coeffs = C @ reorder


# --------------------------------------------------------------------------- RKHS (exact)

class RKHSExactBackend:
    """
    Exact RKHS geometry for S = span(Phi_X W_V) (kernel paper, Sec. IV / Algorithm 1).

    K_XX = k(X, X), K_YX = k(Y, X) with Y = T(X). W_KV solves (K_XX + reg I) W_KV = K_YX W_V,
    and the Gram matrices M_V, M_KV, M_cross give the principal angles via the cosine matrix
    M = (R_V^+)^T M_cross R_KV^+. O(N^3) because of the solve for W_KV.
    """

    def __init__(self, kernel, X, Y, W_V, reg=1e-8, eig_tol=1e-8, K_XX=None, K_YX=None):
        self.kernel, self.X, self.Y = kernel, X, Y
        self.reg, self.eig_tol = reg, eig_tol
        self.K_XX = kernel.evaluate(X, X) if K_XX is None else K_XX
        self.K_YX = kernel.evaluate(Y, X) if K_YX is None else K_YX
        self.coeffs = np.eye(W_V.shape[1])
        self.set_basis(W_V)

    def set_basis(self, W_V):
        """(Re)compute all Gram matrices and QR factors from scratch for S = span(Phi_X W_V)."""
        self.W_V = W_V
        self.M_V = (W_V.T @ self.K_XX) @ W_V
        self.M_cross = (W_V.T @ self.K_YX) @ W_V
        N = self.K_XX.shape[0]
        self.W_KV = np.linalg.lstsq(self.K_XX + self.reg * np.eye(N), self.K_YX @ W_V, rcond=None)[0]
        self.M_KV = (self.W_KV.T @ self.K_XX) @ self.W_KV
        self._refresh()

    def _refresh(self):
        self.R_V, self.R_V_inv = gram_qr_factor(self.M_V, self.eig_tol)
        self.R_KV, self.R_KV_inv = gram_qr_factor(self.M_KV, self.eig_tol)
        self._args = None

    def principal_args(self):
        """(theta ascending, A_V, A_KV): principal vectors are Phi_X W_V A_V and K(Phi_X W_V) A_KV."""
        if self._args is None:
            M = self.R_V_inv.T @ self.M_cross @ self.R_KV_inv
            U, sigma, VT = np.linalg.svd(M)
            theta = np.arccos(np.clip(sigma, -1.0, 1.0))
            self._args = (theta, self.R_V_inv @ U, self.R_KV_inv @ VT.T)
        return self._args

    @property
    def dim(self):
        return self.W_V.shape[1]

    def sines(self):
        return np.sin(self.principal_args()[0])

    def restrict(self, W_mult):
        """S <- span(Phi_X W_V W_mult), updating all Gram matrices by congruence."""
        self.W_V = self.W_V @ W_mult
        self.M_V = W_mult.T @ self.M_V @ W_mult
        self.M_cross = W_mult.T @ self.M_cross @ W_mult
        self.W_KV = self.W_KV @ W_mult
        self.M_KV = W_mult.T @ self.M_KV @ W_mult
        self.coeffs = self.coeffs @ W_mult
        self._refresh()

    def drop_last(self, k):
        self.restrict(self.principal_args()[1][:, :-k])

    def sines_of(self, W_mult):
        """sin(theta) (ascending) of span(Phi_X W_V W_mult), by congruence; does not modify the backend."""
        M_V = W_mult.T @ self.M_V @ W_mult
        M_KV = W_mult.T @ self.M_KV @ W_mult
        M_cross = W_mult.T @ self.M_cross @ W_mult
        _, R_V_inv = gram_qr_factor(M_V, self.eig_tol)
        _, R_KV_inv = gram_qr_factor(M_KV, self.eig_tol)
        sigma = np.linalg.svd(R_V_inv.T @ M_cross @ R_KV_inv, compute_uv=False)
        return np.sin(np.arccos(np.clip(sigma, -1.0, 1.0)))

    def orthonormality_residuals(self, R_V_pinv, R_KV_pinv):
        """||Q~^T Q~ - I||_F for approximate bases Q~ = V R_V_pinv, KV R_KV_pinv (kernel paper, Sec. VI)."""
        a = R_V_pinv.T @ self.M_V @ R_V_pinv
        b = R_KV_pinv.T @ self.M_KV @ R_KV_pinv
        return np.linalg.norm(a - np.eye(a.shape[0])), np.linalg.norm(b - np.eye(b.shape[0]))


# --------------------------------------------------------------------------- RKHS (Nystrom)

class RKHSNystromBackend:
    """
    Nystrom approximation of the RKHS geometry (kernel paper, Sec. V / Algorithm 2).

    Psi(X), Psi(Y) are the (D, N) Nystrom feature matrices. Target matrices
    Z_V = Psi(X) W_V and Z_KV = (Psi(X) Psi(X)^T + lam I)^{-1} Psi(X) Psi(Y)^T Z_V are truncated
    at relative SVD thresholds tau_V, tau_KV. Cost O(N D s + D^3).
    """

    def __init__(self, nystrom, X, Y, W_V, tau_V=1e-6, tau_KV=1e-6, lam=1e-6):
        self.nystrom, self.X, self.Y = nystrom, X, Y
        self.tau_V, self.tau_KV, self.lam = tau_V, tau_KV, lam
        nystrom.fit(X)
        self.Psi_X = nystrom.transform(X).T
        self.Psi_Y = nystrom.transform(Y).T
        self.coeffs = np.eye(W_V.shape[1])
        self.set_basis(W_V)

    def set_basis(self, W_V):
        self.W_V = W_V
        self.Z_V = self.Psi_X @ W_V
        rhs = self.Psi_X @ (self.Psi_Y.T @ self.Z_V)
        G = self.Psi_X @ self.Psi_X.T + self.lam * np.eye(self.Psi_X.shape[0])
        self.Z_KV = scipy.linalg.solve(G, rhs, assume_a="pos")
        self.M_cross = W_V.T @ self.Psi_Y.T @ self.Psi_X @ W_V
        self._refresh()

    def _refresh(self):
        _, S_V, Vh_V = truncated_svd(self.Z_V, self.tau_V)
        _, S_KV, Vh_KV = truncated_svd(self.Z_KV, self.tau_KV)
        self.R_V_pinv = Vh_V.T @ np.diag(1.0 / S_V)
        self.R_KV_pinv = Vh_KV.T @ np.diag(1.0 / S_KV)
        self._args = None

    def principal_args(self):
        if self._args is None:
            M = self.R_V_pinv.T @ self.M_cross @ self.R_KV_pinv
            U, sigma, Vh = np.linalg.svd(M, full_matrices=False)
            theta = np.arccos(np.clip(sigma, 0.0, 1.0))
            self._args = (theta, self.R_V_pinv @ U, self.R_KV_pinv @ Vh.T)
        return self._args

    @property
    def dim(self):
        return self.W_V.shape[1]

    def sines(self):
        return np.sin(self.principal_args()[0])

    def restrict(self, W_mult):
        self.W_V = self.W_V @ W_mult
        self.Z_V = self.Z_V @ W_mult
        self.Z_KV = self.Z_KV @ W_mult
        self.M_cross = W_mult.T @ self.M_cross @ W_mult
        self.coeffs = self.coeffs @ W_mult
        self._refresh()

    def drop_last(self, k):
        self.restrict(self.principal_args()[1][:, :-k])
