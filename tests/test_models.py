"""Phase 5: lifted linear models vs. original helper_functions.py, dynamical_systems.py and kernel_EDMD.py."""
import numpy as np
import pytest
import scipy.linalg

from kpruning.dictionaries import Combined, GaussianRBF, KernelSections, Polynomial
from kpruning.geometry.backends import L2Backend, RKHSNystromBackend
from kpruning.kernels import Kernel, NystromApproximation
from kpruning.models import fit_edmd, fit_kernel_edmd, fit_kernel_edmd_nystrom
from kpruning.pruning import mpv_spv
from kpruning.systems import System


@pytest.fixture(scope="module")
def edmd_setup(orig_mpv):
    sysn = System("sys1")
    np.random.seed(0)
    X, Y = sysn.gather_traj_data(num_traj=40, traj_length=30)
    new_psi = Combined(Polynomial(2, 3), GaussianRBF(n=2, d=5, gamma=5.0, box=sysn.X))
    ob = orig_mpv.basis
    old_psi = ob.CombinedDictionary(ob.PolynomialBasis(2, 3), ob.RadialBasis(n=2, d=5, gamma=5.0, X_region=sysn.X))
    Phi_X, Phi_Y = new_psi.evaluate(X), new_psi.evaluate(Y)
    _, info_out = orig_mpv.pruning.MPV_SPV_rank_one(Phi_X, Phi_Y, 1e-3, info={"epsilon_pre_pruning": 0.1},
                                                    skip_all_plots=True)
    info = {"S_saved": info_out["S_saved"], "Phi_X": Phi_X, "Phi_Y": Phi_Y, "X": X}
    return sysn, X, Y, new_psi, old_psi, info


@pytest.mark.parametrize("dim", [-1, "pruned"])
def test_fit_edmd_matches_compute_lifting_matrices(dim, edmd_setup, orig_mpv):
    sysn, X, Y, new_psi, old_psi, info = edmd_setup
    d = list(info["S_saved"])[-3] if dim == "pruned" else -1
    old = orig_mpv.helpers.compute_lifting_matrices(d, dict(info))
    W = None if d == -1 else old["D_pruning"]
    model = fit_edmd(new_psi, X, Y, W=W)
    np.testing.assert_allclose(model.A, old["K_EDMD"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(model.C, old["C_x"], rtol=1e-5, atol=1e-6)

    # Rollout and k-step errors equal the original system methods using the same matrices.
    x0 = np.array([1.2, 0.7])
    x_old, z_old = orig_mpv.systems.systems("sys1").simulate_trajectory_lifted(
        x0, old_psi, old["D_pruning"], old["K_EDMD"], old["C_x"], time_horizon=60)
    x_new, z_new = model.rollout(x0, 60)
    np.testing.assert_allclose(z_new, z_old, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(x_new, x_old, rtol=1e-5, atol=1e-7)

    X0 = sysn.sample_states(200, rng=np.random.default_rng(1))
    e_old = orig_mpv.systems.systems("sys1").compute_k_step_prediction_error(
        X0, old_psi, old["D_pruning"], old["K_EDMD"], old["C_x"], k_steps=5)
    e_new = model.k_step_error(sysn, X0, 5)
    for key in ["RMSE", "Z_RMSE", "relative_RMSE", "relative_Z_RMSE"]:
        np.testing.assert_allclose(e_new[key], e_old[key], rtol=1e-5)


def test_fit_edmd_with_pruning_coefficients(edmd_setup):
    """Using the new coefficient history directly gives the same model as recovering D by least squares."""
    sysn, X, Y, new_psi, _, info = edmd_setup
    res = mpv_spv(L2Backend(info["Phi_X"], info["Phi_Y"]), 1e-3, coarse=[0.1])
    d = list(res.records())[-3]
    m1 = fit_edmd(new_psi, X, Y, W=res.coeffs[d])
    D_ls = np.linalg.lstsq(info["Phi_X"], info["S_saved"][d], rcond=None)[0]
    m2 = fit_edmd(new_psi, X, Y, W=D_ls)
    # Same subspace, possibly different basis: compare the spectra of the Koopman matrices.
    np.testing.assert_allclose(np.sort_complex(np.linalg.eigvals(m1.A)),
                               np.sort_complex(np.linalg.eigvals(m2.A)), atol=1e-6)


@pytest.fixture(scope="module")
def kernel_setup():
    duff = System("duffing_undamped")
    np.random.seed(2)
    X, Y = duff.gather_data(num_samples=300)
    W_V = np.zeros((300, 50))
    W_V[np.random.default_rng(0).choice(300, 50, replace=False), np.arange(50)] = 1.0
    params = {"k_smoothness": 2, "support_factor": 2.0, "delta": 0.5}
    return duff, X, Y, W_V, params


def test_fit_kernel_edmd_matches_original(kernel_setup, orig_kernel):
    duff, X, Y, W_V, params = kernel_setup
    old = orig_kernel.kedmd.KernelEDMD_exact(n=2, kernel_obj=orig_kernel.kernels.Kernel("wendland", params),
                                             X_train=X, Y_train=Y)
    old.compute_kernel_matrices()
    old.W_V = W_V
    old.build_kEDMD_model()
    model = fit_kernel_edmd(Kernel("wendland", params), X, Y, W_V)
    np.testing.assert_allclose(model.A, old.K_edmd.T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.C, old.C_recons.T, rtol=1e-10, atol=1e-12)

    X0 = duff.sample_states(4, rng=np.random.default_rng(3))
    x_old, z_old = old.predict_trajectory(X0, steps=40)
    x_new, z_new = model.rollout(X0, 40)
    np.testing.assert_allclose(x_new, x_old, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(z_new, z_old, rtol=1e-9, atol=1e-11)

    lam, V = model.eigs()
    f = V[:, 1].real
    X_eval = duff.sample_states(100, rng=np.random.default_rng(4))
    Y_eval = duff.simulate(X_eval, 6)[5]
    np.testing.assert_allclose(model.observable_error(f, X_eval, Y_eval, 5),
                               old.compute_observable_prediction_error(X_eval, Y_eval, f, 5), rtol=1e-8, atol=1e-12)


def test_full_kernel_edmd_matches_van_der_pol_notebook_class():
    """kEDMD with all kernel sections equals the KernelEDMD class of van_der_pol.ipynb (cell 15),
    which built the 'Kernel EDMD' baseline of the TAC Van der Pol figure."""
    vdp = System("van_der_pol")
    grid = np.arange(-4.0, 4.0 + 1e-9, 1.0)
    X = np.array([[a, b] for a in grid for b in grid])
    Y = vdp.state_update(X)
    params = {"k_smoothness": 2, "support_factor": 18.0, "delta": 1.0}
    k = Kernel("wendland", params)
    # notebook formulas: K_edmd = K(X,Y) (K_xx + reg I)^-1, C = X^T (K_xx + reg I)^-1, lift(x) = k(X_train, x)^T
    inv = scipy.linalg.inv(k(X, X) + 1e-8 * np.eye(len(X)))
    K_nb, C_nb = k(X, Y) @ inv, X.T @ inv
    model = fit_kernel_edmd(k, X, Y, reg=1e-8)
    np.testing.assert_allclose(model.A, K_nb, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(model.C, C_nb, rtol=1e-6, atol=1e-8)
    x0 = np.array([2.97474822, -3.76602174])
    z = k(X, x0[None])[:, 0]
    traj = [x0]
    for _ in range(20):
        z = K_nb @ z
        traj.append(C_nb @ z)
    np.testing.assert_allclose(model.rollout(x0, 21)[0], np.array(traj), rtol=1e-5, atol=1e-7)


def test_fit_kernel_edmd_nystrom_matches_original(kernel_setup, orig_kernel):
    duff, X, Y, W_V, params = kernel_setup
    onys = orig_kernel.kernels.NystromApproximation(orig_kernel.kernels.Kernel("wendland", params), 200, random_state=1)
    old = orig_kernel.kedmd.KernelEDMD_approx(n=2, nystrom_obj=onys, X=X, Y=Y, D=200, tau_V=1e-5, tau_KV=1e-5)
    old.W_V = W_V
    old.compute_utils()
    old.build_kEDMD_model()
    b = RKHSNystromBackend(NystromApproximation(Kernel("wendland", params), 200, random_state=1), X, Y, W_V, 1e-5, 1e-5)
    model = fit_kernel_edmd_nystrom(b)
    np.testing.assert_allclose(model.A, old.K_edmd.T, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(model.lift(X[:20]), old.lift(X[:20]), rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError):
        model.rollout(X[0], 5)


def test_kernel_sections_dictionary_edmd_equals_l2_edmd_on_wendland():
    """fit_edmd on a KernelSections dictionary is the L2 (data-measure) EDMD used for the TAC VdP figure."""
    vdp = System("van_der_pol")
    np.random.seed(0)
    X, Y = vdp.gather_traj_data(5, 50)
    centers = np.array([[a, b] for a in np.arange(-4, 4.01, 2.0) for b in np.arange(-4, 4.01, 2.0)])
    psi = KernelSections(Kernel("wendland", {"k_smoothness": 2, "support_factor": 18.0, "delta": 0.5}), centers)
    m = fit_edmd(psi, X, Y)
    K = np.linalg.lstsq(psi(X), psi(Y), rcond=None)[0]
    np.testing.assert_allclose(m.A, K.T, atol=1e-10)
