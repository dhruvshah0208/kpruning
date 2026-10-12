"""Phase 3: principal angles and rank-one updates vs. original src/utils.py and the original DLAED9 extension."""
import numpy as np
import pytest

from kpruning.geometry import angles, rank_one


def _subspace_gap(A, B):
    """sin of the largest principal angle between range(A) and range(B) (0 => same subspace)."""
    return angles.max_sin(A, B) if A.shape[1] else 0.0


@pytest.fixture(scope="module")
def sys1_data():
    from kpruning.dictionaries import Combined, GaussianRBF, Polynomial
    from kpruning.systems import System
    s = System("sys1")
    np.random.seed(0)
    X, Y = s.gather_traj_data(num_traj=40, traj_length=30)
    Psi = Combined(Polynomial(2, 4), GaussianRBF(n=2, d=6, gamma=10.0, box=s.X))
    return Psi.evaluate(X), Psi.evaluate(Y)


# --------------------------------------------------------------------------- DLAED9

@pytest.mark.parametrize("n", [1, 2, 7, 40])
def test_dlaed9_matches_original_and_eigh(n, orig_mpv):
    rng = np.random.default_rng(n)
    d = np.sort(rng.uniform(0, 1, n))
    z = rng.standard_normal(n)
    rho = 0.7
    new_vals, new_S = rank_one.secular_update_eigsystem(d, z, rho)
    old_vals, old_S = orig_mpv.utils.secular_update_eigsystem(d, z, rho)
    np.testing.assert_allclose(new_vals, old_vals, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(new_S, old_S, rtol=1e-12, atol=1e-13)
    ref_vals = np.linalg.eigvalsh(np.diag(d) + rho * np.outer(z, z))
    np.testing.assert_allclose(new_vals, ref_vals, atol=1e-12)
    M = np.diag(d) + rho * np.outer(z, z)
    np.testing.assert_allclose(new_S @ np.diag(new_vals) @ new_S.T, M, atol=1e-12)


@pytest.mark.parametrize("use_lapack", [True, False])
def test_update_eigsystem_with_repeated_eigenvalues(use_lapack, orig_mpv):
    rng = np.random.default_rng(3)
    d = np.array([0.1, 0.1, 0.1, 0.4, 0.4, 0.9])
    Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    b = rng.standard_normal(6)
    vals, Qn = rank_one.update_eigsystem_rank_one(d, Q, b, 0.5, use_lapack=use_lapack)
    M = Q @ np.diag(d) @ Q.T + 0.5 * np.outer(b, b)
    np.testing.assert_allclose(Qn @ np.diag(vals) @ Qn.T, M, atol=1e-12)
    old_vals, _ = orig_mpv.utils.update_eigsystem_rank_one(d, Q, b, 0.5)
    np.testing.assert_allclose(vals, old_vals, atol=1e-13)


def test_negative_rho_update(orig_mpv):
    rng = np.random.default_rng(4)
    d = np.sort(rng.uniform(1, 2, 5))
    b = 0.3 * rng.standard_normal(5)
    vals, Qn = rank_one.update_eigsystem_rank_one(d, np.eye(5), b, -1.0)
    np.testing.assert_allclose(vals, np.linalg.eigvalsh(np.diag(d) - np.outer(b, b)), atol=1e-12)
    np.testing.assert_allclose(vals, orig_mpv.utils.update_eigsystem_rank_one(d, np.eye(5), b, -1.0)[0], atol=1e-13)


# --------------------------------------------------------------------------- principal angles

def test_principal_args_matches_original(sys1_data, orig_mpv):
    A, B = sys1_data
    t_new, pa_new, pb_new = angles.principal_args(A, B)
    t_old, pa_old, pb_old = orig_mpv.utils.compute_principal_args(A, B)
    np.testing.assert_array_equal(t_new, t_old)
    np.testing.assert_array_equal(pa_new, pa_old)
    np.testing.assert_array_equal(pb_new, pb_old)
    assert angles.max_sin(A, B) == orig_mpv.utils.max_sin(A, B)


def test_principal_args_rank_deficient_and_zero_rank():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((50, 3)) @ rng.standard_normal((3, 6))      # rank 3
    B = rng.standard_normal((50, 4))
    t, pa, pb = angles.principal_args(A, B)
    assert t.shape == (3,) and pa.shape == (50, 3) and pb.shape == (50, 3)
    np.testing.assert_allclose(pa.T @ pa, np.eye(3), atol=1e-12)
    # Zero-rank branch: the original returned (theta, B, A) in swapped order; here order is (theta, A, B).
    t0, pa0, pb0 = angles.principal_args(np.zeros((10, 2)), B[:10])
    assert t0.size == 0 and pa0.shape == (10, 0) and pb0.shape == (10, 0)


def test_principal_vector_identities(sys1_data):
    """<u_i, v_j> = delta_ij cos(theta_i) (TAC, principal-vector remark)."""
    A, B = sys1_data
    t, pa, pb = angles.principal_args(A, B)
    np.testing.assert_allclose(pa.T @ pb, np.diag(np.cos(t)), atol=1e-10)


def test_consistency_matrix_eigenvalues_are_squared_sines(sys1_data):
    """TAC lemma 'spectral characterization of consistency': eig(I - K_f K_b) = sin^2(theta)."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((400, 12))
    B = A @ rng.standard_normal((12, 12)) + 0.3 * rng.standard_normal((400, 12))
    Kf = np.linalg.pinv(A) @ B
    Kb = np.linalg.pinv(B) @ A
    ev = np.sort(np.linalg.eigvals(np.eye(12) - Kf @ Kb).real)
    t, pa, _ = angles.principal_args(A, B)
    np.testing.assert_allclose(ev, np.sort(np.sin(t) ** 2), atol=1e-10)
    # eigenvector of largest eigenvalue <-> principal vector of largest angle
    w, V = np.linalg.eig(np.eye(12) - Kf @ Kb)
    v = V[:, np.argmax(w.real)].real
    assert _subspace_gap((A @ v)[:, None], pa[:, -1:]) < 1e-8


# --------------------------------------------------------------------------- k-step rank-one update

def _initial_state(A, B):
    t, Q_U, _ = angles.principal_args(A, B)
    C = np.linalg.lstsq(A, Q_U, rcond=None)[0]
    W, R = np.linalg.qr(B @ C, mode="reduced")
    return np.sin(t), Q_U, W, R, C


@pytest.mark.parametrize("k", [1, 3, 10])
def test_drop_k_matches_original(k, sys1_data, orig_mpv):
    A, B = sys1_data
    sin_t, Q_U, W, R, _ = _initial_state(A, B)
    sn, T, Wn, Rn = rank_one.drop_principal_vectors(Q_U, W, R, sin_t, k)
    so, Q_Uo, Wo, Ro = orig_mpv.utils.compute_principal_args_k_steps_new(Q_U, W, R, sin_t, k)
    np.testing.assert_allclose(sn, so, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(Q_U @ T, Q_Uo, atol=1e-11)
    np.testing.assert_allclose(Wn @ Rn, Wo @ Ro, atol=1e-10)


@pytest.mark.parametrize("use_lapack", [True, False])
@pytest.mark.parametrize("k", [1, 5])
def test_drop_k_equals_recomputation(k, use_lapack):
    """TAC theorem on efficient computation of principal arguments + incremental QR lemma.

    Uses well-conditioned data satisfying the standing assumption dim S = dim KS = s
    (the sys1 dictionary above has rank Psi(Y) < rank Psi(X), where the theorem does not apply).
    """
    rng = np.random.default_rng(7)
    A = rng.standard_normal((500, 20))
    B = A @ rng.standard_normal((20, 20)) + 0.5 * rng.standard_normal((500, 20))
    sin_t, Q_U, W, R, C = _initial_state(A, B)
    sn, T, Wn, Rn = rank_one.drop_principal_vectors(Q_U, W, R, sin_t, k, use_lapack=use_lapack)
    s = Q_U.shape[1]
    # Recompute from scratch on S_new = span(first s-k principal vectors) and K S_new.
    t_ref, pa_ref, _ = angles.principal_args(Q_U[:, : s - k], (B @ C)[:, : s - k])
    np.testing.assert_allclose(sn, np.sin(t_ref), atol=1e-8)
    # New principal vectors and QR of their image.
    Q_new = Q_U @ T
    np.testing.assert_allclose(Wn @ Rn, B @ C @ T, atol=1e-8)
    np.testing.assert_allclose(Wn.T @ Wn, np.eye(s - k), atol=1e-10)
    assert _subspace_gap(Q_new[:, -1:], pa_ref[:, -1:]) < 1e-6
