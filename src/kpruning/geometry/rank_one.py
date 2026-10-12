"""
Efficient recomputation of principal arguments after dropping principal vectors
(TAC Sec. VI: rank-one updates N_l = N_{l-1} + Lambda_cos d (Lambda_cos d)^T, incremental QR).

The symmetric rank-one eigen-update uses LAPACK DLAED9 through ``_dlaed9`` when the extension is
compiled; otherwise it falls back to ``np.linalg.eigh`` (same eigenpairs, O(n^3) per update).
"""
import numpy as np

try:
    from kpruning.geometry._dlaed9 import secular_update_eigsystem as _dlaed9_update
    HAVE_DLAED9 = True
except ImportError:  # pragma: no cover - exercised only without a compiled extension
    _dlaed9_update = None
    HAVE_DLAED9 = False


def _eigh_update(d, z, rho):
    evals, S = np.linalg.eigh(np.diag(d) + rho * np.outer(z, z))
    return evals, S


def secular_update_eigsystem(d, z, rho, use_lapack=True):
    """Eigenpairs (ascending) of diag(d) + rho z z^T, rho > 0."""
    if use_lapack and HAVE_DLAED9:
        return _dlaed9_update(d, z, rho)
    return _eigh_update(np.asarray(d, float), np.asarray(z, float).ravel(), rho)


def _cluster_equal_values(d, tol=0.0):
    """Index groups of (approximately) equal entries of d."""
    order = np.argsort(d)
    ds = d[order]
    clusters, start = [], 0
    for i in range(1, ds.size + 1):
        if i == ds.size or abs(ds[i] - ds[start]) > tol:
            clusters.append(order[start:i])
            start = i
    return clusters


def _householder_to_minus_sigma_e1(z1):
    r = z1.size
    sigma = np.linalg.norm(z1)
    if sigma == 0.0:
        return np.eye(r)
    u = z1.copy()
    u[0] += (1.0 if z1[0] >= 0.0 else -1.0) * sigma
    nu = np.linalg.norm(u)
    if nu == 0.0:
        H = np.eye(r)
        H[0, 0] = -1.0
        return H
    v = u / nu
    return np.eye(r) - 2.0 * np.outer(v, v)


def deflate_rank1_update(Q, d, b, tol_equal=0.0, tol_zero=0.0):
    """
    Deflation for Q diag(d) Q^T + rho b b^T: rotate within clusters of repeated eigenvalues and
    move components with z = Q^T b ~ 0 to the front. Returns (Q_defl, d_perm, z_perm, cut).
    """
    Q = np.asarray(Q, dtype=float, order="F")
    d = np.asarray(d, dtype=float).reshape(-1)
    z = Q.T @ np.asarray(b, dtype=float).reshape(-1)
    active = np.abs(z) > tol_zero
    Qtil, z_work = Q.copy(), z.copy()
    for idx in _cluster_equal_values(d, tol_equal):
        if idx.size <= 1:
            continue
        z1 = z_work[idx]
        if np.linalg.norm(z1) <= tol_zero:
            active[idx] = False
            continue
        H = _householder_to_minus_sigma_e1(z1)
        Qtil[:, idx] = Qtil[:, idx] @ H.T
        z_work[idx] = H @ z1
        active[idx[1:]] = False
        if abs(z_work[idx[0]]) <= tol_zero:
            active[idx[0]] = False
    active &= np.abs(z_work) > tol_zero
    P = np.concatenate([np.where(~active)[0], np.where(active)[0]])
    return Qtil[:, P], d[P], z_work[P], int(np.sum(~active))


def update_eigsystem_rank_one(d, Q, b, rho, use_lapack=True):
    """Eigendecomposition (ascending) of Q diag(d) Q^T + rho b b^T given (d, Q)."""
    if rho < 0.0:
        evals, Qn = update_eigsystem_rank_one(-d[::-1], Q[:, ::-1], b, -rho, use_lapack)
        return -evals[::-1], Qn[:, ::-1]
    Q_defl, d_perm, z_perm, cut = deflate_rank1_update(Q, d, b, tol_equal=1e-12, tol_zero=1e-14)
    lam_active, U_active = secular_update_eigsystem(d_perm[cut:], z_perm[cut:], rho, use_lapack)
    E = np.eye(d_perm.size)
    E[cut:, cut:] = U_active
    Q_new = Q_defl @ E
    evals = np.concatenate([d_perm[:cut], lam_active])
    idx = np.argsort(evals)
    return evals[idx], Q_new[:, idx]


def nk_tilde_eigsystem(d0, LD, use_lapack=True):
    """
    Eigenpairs of N~_k = diag(d0[:-k]) + sum_l a_l a_l^T (TAC eq. for the rank-one matrices N_l,
    truncated), with a_l the first s - k entries of the columns of LD (s x k).
    """
    k = LD.shape[1]
    d = np.asarray(d0, dtype=float)[:-k]
    Q = np.eye(d.size)
    LD = LD[:-k, :]
    for l in range(k):
        d, Q = update_eigsystem_rank_one(d, Q, LD[:, l], 1.0, use_lapack)
    return d, Q


def drop_principal_vectors(Q_U, W, R, sin_theta, k, use_lapack=True):
    """
    TAC algorithm "Efficient computation of principal arguments": drop the last k principal
    vectors of S (columns of Q_U, ascending angles) given the thin QR  K Q_U = W R.

    Returns (sin_theta_new, E, W_new, R_new) where Q_U_new = Q_U @ [E; 0] are the new principal
    vectors (ascending angles) and K Q_U_new = W_new R_new. E is (s, s-k) padded with zeros.
    """
    s = Q_U.shape[1]
    assert 0 < k < s, "k must satisfy 0 < k < number of principal vectors."
    LD = Q_U.T @ W[:, -k:]                         # columns d^{omega_l} cos(theta) (TAC Alg. step 2)
    d_k, E = nk_tilde_eigsystem(np.asarray(sin_theta) ** 2, LD, use_lapack)
    T = np.vstack([E, np.zeros((k, E.shape[1]))])
    Q_C, R_new = np.linalg.qr(R @ T, mode="reduced")
    return np.sqrt(np.clip(d_k, 0.0, None)), T, W @ Q_C, R_new
