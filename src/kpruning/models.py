"""
Lifted linear models  z+ = A z,  x_hat = C z,  z = lift(x)  (TAC Sec. VII).

Conventions: A (s, s) acts on column lifted states; its transpose A^T is the Koopman matrix acting
on observable coefficients, i.e. for f = Psi c,  f(T^k(x)) ~= Psi(x) (A^T)^k c.

Constructors:
  fit_edmd             EDMD on a (pruned) dictionary in L2(mu_X)
  fit_kernel_edmd      kernel EDMD on span(Phi_X W_V), orthogonal projection in the RKHS
  fit_kernel_edmd_nystrom   kernel EDMD from the Nystrom geometry
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class LiftedLinearModel:
    A: np.ndarray                       # (s, s)
    C: Optional[np.ndarray]             # (n, s); None if no reconstruction map is available
    lift: Callable[[np.ndarray], np.ndarray]   # (N, n) -> (N, s)

    @property
    def s(self):
        return self.A.shape[0]

    @property
    def koopman_matrix(self):
        """Matrix acting on observable coefficients (A^T)."""
        return self.A.T

    def rollout(self, x0, steps):
        """
        Predict from x0 (n,) or (N, n). Returns (x, z) with shapes (steps, n), (steps, s) or
        (steps, N, n), (steps, N, s). The first state is x0 itself (as in the original code).
        """
        if self.C is None:
            raise ValueError("This model has no state-reconstruction map C.")
        x0 = np.asarray(x0, dtype=float)
        single = x0.ndim == 1
        X0 = np.atleast_2d(x0)
        Z = np.zeros((steps, X0.shape[0], self.s))
        Z[0] = self.lift(X0)
        for t in range(1, steps):
            Z[t] = Z[t - 1] @ self.A.T
        Xp = Z @ self.C.T
        Xp[0] = X0
        return (Xp[:, 0], Z[:, 0]) if single else (Xp, Z)

    def k_step_error(self, system, X0, k_steps):
        """k-step state and lifted-state prediction errors over initial conditions X0 (N, n)."""
        if self.C is None:
            raise ValueError("This model has no state-reconstruction map C.")
        Z = self.lift(X0)
        X = X0
        for _ in range(k_steps):
            Z = Z @ self.A.T
            X = system.state_update(X)
        X_pred = Z @ self.C.T
        Z_true = self.lift(X)
        err = np.linalg.norm(X - X_pred, axis=1)
        z_err = np.linalg.norm(Z - Z_true, axis=1)
        return {
            "RMSE": np.sqrt(np.mean(err**2)),
            "Z_RMSE": np.sqrt(np.mean(z_err**2)),
            "relative_RMSE": np.sqrt(np.mean((err / (np.linalg.norm(X, axis=1) + 1e-12)) ** 2)),
            "relative_Z_RMSE": np.sqrt(np.mean((z_err / (np.linalg.norm(Z_true, axis=1) + 1e-12)) ** 2)),
            "error": err, "Z_error": z_err, "X_pred": X_pred, "X_true": X,
        }

    def observable_error(self, f_coeff, X_eval, Y_eval, T_steps):
        """
        |(K^T f)(x) - f(T^T(x))| on X_eval, with Y_eval = T^{T_steps}(X_eval), after normalizing f so
        that max |f(X_eval)| = 1 (kernel paper, Fig. 2).
        """
        L = self.lift(X_eval)
        f_X = L @ f_coeff
        f_Y = self.lift(Y_eval) @ f_coeff
        scale = np.max(np.abs(f_X)) + 1e-12
        c = f_coeff
        for _ in range(T_steps):
            c = self.A.T @ c
        return np.abs((L @ c) / scale - f_Y / scale)

    def eigs(self, sort_by_distance_to=1.0):
        """Eigenvalues and coefficient eigenvectors of the Koopman matrix A^T (eigenfunctions Psi v)."""
        lam, V = np.linalg.eig(self.A.T)
        if sort_by_distance_to is not None:
            idx = np.argsort(np.abs(lam - sort_by_distance_to))
            lam, V = lam[idx], V[:, idx]
        return lam, V


def fit_edmd(Psi, X, Y, W=None, reg_C=1e-8):
    """
    EDMD on span(Psi W) (W = None: the full dictionary). A solves the least-squares problem
    Psi(X) W K = Psi(Y) W (A = K^T); C is the ridge least-squares state reconstruction
    x ~= C Psi(x) W (TAC Sec. VII-A). Port of the original ``compute_lifting_matrices``.
    """
    Phi_X, Phi_Y = Psi.evaluate(X), Psi.evaluate(Y)
    W = np.eye(Phi_X.shape[1]) if W is None else W
    S, KS = Phi_X @ W, Phi_Y @ W
    s = S.shape[1]
    C_T = np.linalg.lstsq(np.vstack([S, np.sqrt(reg_C) * np.eye(s)]),
                          np.vstack([X, np.zeros((s, X.shape[1]))]), rcond=None)[0]
    K = np.linalg.lstsq(S, KS, rcond=None)[0]
    return LiftedLinearModel(A=K.T, C=C_T.T, lift=lambda x: Psi.evaluate(x, W))


def fit_kernel_edmd(kernel, X, Y, W_V=None, reg=1e-8):
    """
    Kernel EDMD on span(Phi_X W_V) (W_V = None: all kernel sections, i.e. standard kEDMD).
    Koopman matrix (M_V + reg I)^{-1} M_cross and reconstruction (M_V + reg I)^{-1} W_V^T X
    (kernel paper eq. for K_kEDMD; port of ``KernelEDMD_exact.build_kEDMD_model``).
    """
    W_V = np.eye(X.shape[0]) if W_V is None else W_V
    K_XX, K_YX = kernel.evaluate(X, X), kernel.evaluate(Y, X)
    M_V = (W_V.T @ K_XX) @ W_V
    M_cross = (W_V.T @ K_YX) @ W_V
    G = M_V + reg * np.eye(M_V.shape[0])
    K = np.linalg.lstsq(G, M_cross, rcond=None)[0]
    C_recons = np.linalg.lstsq(G, (X.T @ W_V).T, rcond=None)[0]
    return LiftedLinearModel(A=K.T, C=C_recons.T, lift=lambda x: kernel.evaluate(x, X) @ W_V)


def fit_kernel_edmd_nystrom(backend):
    """Kernel EDMD from a ``RKHSNystromBackend`` (Koopman matrix R~ R~^T M~_cross, no reconstruction map)."""
    K = backend.R_V_pinv @ backend.R_V_pinv.T @ backend.M_cross
    post = backend.Psi_X @ backend.W_V
    return LiftedLinearModel(A=K.T, C=None, lift=lambda x: backend.nystrom.transform(x) @ post)
