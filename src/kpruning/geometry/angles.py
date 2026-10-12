"""
Principal angles and vectors between column spaces in R^N (TAC Thm. "Computation via SVD",
Bjorck & Golub 1973). With the empirical measure, R(Psi(X)) is isometric to the function space
span(Psi) in L2(mu_X), so these are also the L2(mu_X) principal angles (TAC Prop. on L2(mu_X)).
"""
import numpy as np
from scipy.linalg import subspace_angles


def orthonormal_basis(X, tol=None):
    """Orthonormal basis of range(X) via SVD, with LAPACK-style rank tolerance eps * max(m, n) * s_max."""
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return np.zeros((X.shape[0], 0))
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    if tol is None:
        tol = np.finfo(float).eps * max(X.shape) * (s[0] if s.size else 1.0)
    r = int(np.sum(s > tol))
    return U[:, :r]


def principal_args(A, B):
    """
    Principal angles theta (ascending, radians) and paired principal vectors between range(A) and
    range(B), A: (N, a), B: (N, b). Returns (theta, pvecs_A, pvecs_B), each pvecs of shape (N, r)
    with r = min(rank A, rank B).
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    assert A.ndim == B.ndim == 2 and A.shape[0] == B.shape[0]
    QA, QB = orthonormal_basis(A), orthonormal_basis(B)
    r = min(QA.shape[1], QB.shape[1])
    if r == 0:
        empty = np.zeros((A.shape[0], 0))
        return np.zeros(0), empty, empty.copy()
    U, s, Vt = np.linalg.svd(QA.T @ QB, full_matrices=False)
    U, s, V = U[:, :r], s[:r], Vt.T[:, :r]
    theta = np.arccos(np.clip(s, 0.0, 1.0))
    order = np.argsort(theta)
    return theta[order], QA @ U[:, order], QB @ V[:, order]


def angles(A, B):
    """Principal angles via scipy (radians)."""
    return subspace_angles(orthonormal_basis(A), orthonormal_basis(B))


def max_sin(A, B):
    """Invariance-proximity-style quantity sin(theta_max) between range(A) and range(B)."""
    return float(np.sin(np.max(angles(A, B))))


def min_sin(A, B):
    return float(np.sin(np.min(angles(A, B))))
