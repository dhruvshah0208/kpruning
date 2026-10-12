"""Phase 4: geometry backends + unified pruning loop vs. original pruning_algorithms.py and kernel_EDMD.py."""
import numpy as np
import pytest
from scipy.linalg import null_space

from kpruning.dictionaries import Combined, GaussianRBF, Polynomial
from kpruning.geometry.angles import max_sin, principal_args
from kpruning.geometry.backends import L2Backend, RKHSExactBackend, RKHSNystromBackend
from kpruning.kernels import Kernel, NystromApproximation
from kpruning.pruning import mpv, mpv_spv, prune, spv
from kpruning.systems import System


@pytest.fixture(scope="module")
def l2_data():
    s = System("sys1")
    np.random.seed(0)
    X, Y = s.gather_traj_data(num_traj=40, traj_length=30)
    Psi = Combined(Polynomial(2, 3), GaussianRBF(n=2, d=5, gamma=5.0, box=s.X))
    return Psi.evaluate(X), Psi.evaluate(Y)


def _compare_l2(result, Psi_X, info_old, ipt_rtol=1e-8, span_tol=1e-6):
    old = info_old["sin_decreasing"]
    new = result.records()
    assert list(new) == list(old), f"retained dims differ:\n new={list(new)}\n old={list(old)}"
    np.testing.assert_allclose(list(new.values()), list(old.values()), rtol=ipt_rtol, atol=1e-12)
    for d in new:
        assert max_sin(Psi_X @ result.coeffs[d], info_old["S_saved"][d]) < span_tol
    assert result.final_dim == list(old)[-1]


EPS = 1e-3


def test_spv_recompute_matches_original(l2_data, orig_mpv):
    A, B = l2_data
    _, info = orig_mpv.pruning.SPV(A, B, EPS, skip_all_plots=True)
    _compare_l2(spv(L2Backend(A, B, rank_one=False), EPS), A, info)


def test_mpv_recompute_matches_original(l2_data, orig_mpv):
    A, B = l2_data
    _, info = orig_mpv.pruning.MPV(A, B, EPS, skip_all_plots=True)
    _compare_l2(mpv(L2Backend(A, B, rank_one=False), EPS), A, info)


def test_spv_rank_one_matches_original(l2_data, orig_mpv):
    A, B = l2_data
    _, info = orig_mpv.pruning.SPV_rank_one_update(A, B, EPS, skip_all_plots=True)
    _compare_l2(spv(L2Backend(A, B), EPS), A, info)


def test_mpv_rank_one_matches_original(l2_data, orig_mpv):
    A, B = l2_data
    _, info = orig_mpv.pruning.MPV_rank_one_update(A, B, EPS, skip_all_plots=True)
    _compare_l2(mpv(L2Backend(A, B), EPS), A, info)


def test_mpv_spv_matches_original(l2_data, orig_mpv):
    A, B = l2_data
    _, info = orig_mpv.pruning.MPV_SPV_rank_one(A, B, EPS, info={"epsilon_pre_pruning": 0.1},
                                                skip_all_plots=True)
    _compare_l2(mpv_spv(L2Backend(A, B), EPS, coarse=[0.1]), A, info)


def test_mpv_spv_sequence_matches_original(l2_data, orig_mpv):
    A, B = l2_data
    _, info = orig_mpv.pruning.MPV_SPV_sequence(A, B, EPS, info={"epsilon_pre_pruning_sequence": [0.8, 0.1]},
                                                skip_all_plots=True)
    _compare_l2(mpv_spv(L2Backend(A, B), EPS, coarse=[0.8, 0.1]), A, info)


def test_rank_one_without_lapack_matches(l2_data):
    A, B = l2_data
    r1 = spv(L2Backend(A, B), EPS)
    r2 = spv(L2Backend(A, B, use_lapack=False), EPS)
    assert list(r1.records()) == list(r2.records())
    np.testing.assert_allclose(list(r1.records().values()), list(r2.records().values()), rtol=1e-6, atol=1e-10)


def test_spv_equals_rfb_edmd(l2_data):
    """TAC theorem on algorithmic equivalence: RFB-EDMD (consistency-matrix eigenvector removal)
    and SPV remove the same direction at every step."""
    A, B = l2_data
    res = spv(L2Backend(A, B, rank_one=False), 0.0, store="all", max_steps=12)
    # RFB-EDMD from scratch, in coefficient space, starting from the same initial basis.
    C = np.linalg.lstsq(A, principal_args(A, B)[1], rcond=None)[0]
    for d, ipt in res.steps[:12]:
        assert C.shape[1] == d
        SA, SB = A @ C, B @ C
        Mc = np.eye(d) - np.linalg.pinv(SA) @ SB @ np.linalg.pinv(SB) @ SA
        w, V = np.linalg.eig(Mc)
        np.testing.assert_allclose(np.sqrt(max(w.real.max(), 0.0)), ipt, rtol=1e-6, atol=1e-9)
        v = V[:, np.argmax(w.real)].real
        C = C @ null_space((SA @ v)[None, :] @ SA)          # S \ span(Psi v_max)
        assert max_sin(A @ C, A @ res.coeffs[d - 1]) < 1e-6 if d - 1 in res.coeffs else True


# --------------------------------------------------------------------------- RKHS

@pytest.fixture(scope="module")
def rkhs_data():
    duff = System("duffing_undamped")
    np.random.seed(1)
    X, Y = duff.gather_data(num_samples=400)
    s = 60
    idx = np.random.default_rng(42).choice(400, size=s, replace=False)
    W_V = np.zeros((400, s))
    W_V[idx, np.arange(s)] = 1.0
    params = {"k_smoothness": 2, "support_factor": 2.0, "delta": 0.5}
    return X, Y, W_V, params


def test_kernel_exact_spv_matches_original(rkhs_data, orig_kernel):
    X, Y, W_V, params = rkhs_data
    ok = orig_kernel.kernels.Kernel("wendland", params)
    old = orig_kernel.kedmd.KernelEDMD_exact(n=2, kernel_obj=ok, X_train=X, Y_train=Y)
    old.compute_kernel_matrices()
    old.W_V = W_V
    old.compute_gram_matrices_QR_factors()
    W_hist, sin_hist = old.SPV_pruning(epsilon=0.01, dim_S_min=5)

    backend = RKHSExactBackend(Kernel("wendland", params), X, Y, W_V)
    res = spv(backend, 0.01, min_dim=5, store="all")
    assert list(res.ipt) == list(sin_hist)
    np.testing.assert_allclose(list(res.ipt.values()), list(sin_hist.values()), rtol=1e-8, atol=1e-12)
    for d in sin_hist:
        np.testing.assert_allclose(W_V @ res.coeffs[d], W_hist[d], rtol=1e-6, atol=1e-8)


def test_kernel_nystrom_spv_matches_original(rkhs_data, orig_kernel):
    X, Y, W_V, params = rkhs_data
    ok = orig_kernel.kernels.Kernel("wendland", params)
    onys = orig_kernel.kernels.NystromApproximation(ok, n_components=250, random_state=42)
    old = orig_kernel.kedmd.KernelEDMD_approx(n=2, nystrom_obj=onys, X=X, Y=Y, D=250, tau_V=1e-5, tau_KV=1e-5)
    old.W_V = W_V
    old.compute_utils()
    W_hist, sin_hist = old.SPV_pruning(epsilon=0.01, dim_S_min=5)

    nys = NystromApproximation(Kernel("wendland", params), n_components=250, random_state=42)
    res = spv(RKHSNystromBackend(nys, X, Y, W_V, tau_V=1e-5, tau_KV=1e-5), 0.01, min_dim=5, store="all")
    assert list(res.ipt) == list(sin_hist)
    np.testing.assert_allclose(list(res.ipt.values()), list(sin_hist.values()), rtol=1e-8, atol=1e-12)
    for d in sin_hist:
        np.testing.assert_allclose(W_V @ res.coeffs[d], W_hist[d], rtol=1e-6, atol=1e-8)


def test_exact_kernel_principal_args_match_original(rkhs_data, orig_kernel):
    X, Y, W_V, params = rkhs_data
    old = orig_kernel.kedmd.KernelEDMD_exact(n=2, kernel_obj=orig_kernel.kernels.Kernel("wendland", params),
                                             X_train=X, Y_train=Y)
    old.compute_kernel_matrices()
    old.W_V = W_V
    old.compute_gram_matrices_QR_factors()
    t_old, AV_old, _ = old.compute_principal_args()
    t_new, AV_new, _ = RKHSExactBackend(Kernel("wendland", params), X, Y, W_V).principal_args()
    np.testing.assert_allclose(t_new, t_old, atol=1e-12)
    np.testing.assert_allclose(AV_new, AV_old, atol=1e-10)


def test_nystrom_full_rank_matches_exact():
    """Nystrom with D = N landmarks, negligible regularization and no truncation reproduces the exact angles."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(120, 2))
    Y = System("duffing_undamped").state_update(X)
    k = Kernel("gaussian", {"lengthscale": 0.8})
    W_V = np.eye(120)[:, :15]
    exact = np.sort(RKHSExactBackend(k, X, Y, W_V, reg=1e-12, eig_tol=1e-12).sines())
    approx = np.sort(RKHSNystromBackend(NystromApproximation(k, 120, random_state=0), X, Y, W_V,
                                        tau_V=1e-12, tau_KV=1e-12, lam=1e-12).sines())
    np.testing.assert_allclose(approx, exact, atol=1e-4)


@pytest.mark.parametrize("which", ["exact", "nystrom"])
def test_new_capability_kernel_mpv_spv(which, rkhs_data):
    """MPV-SPV in the RKHS (not in the original code): terminates below tolerance and the reported
    final IPT agrees with an independent recomputation on the selected subspace."""
    X, Y, W_V, params = rkhs_data
    k = Kernel("wendland", params)
    make = (lambda W: RKHSExactBackend(k, X, Y, W)) if which == "exact" else \
        (lambda W: RKHSNystromBackend(NystromApproximation(k, 250, random_state=42), X, Y, W, 1e-5, 1e-5))
    res = mpv_spv(make(W_V), 0.05, coarse=[0.3])
    recs = res.records()
    assert recs[res.final_dim] <= 0.05
    assert all(np.diff(list(recs.values())) <= 0)
    fresh = make(W_V @ res.final_coeffs)
    np.testing.assert_allclose(fresh.sines()[-1], recs[res.final_dim], rtol=1e-4, atol=1e-8)


def test_prune_respects_min_dim_and_max_steps(l2_data):
    A, B = l2_data
    r = spv(L2Backend(A, B), 0.0, min_dim=20)
    assert min(r.ipt) == 20
    r = spv(L2Backend(A, B), 0.0, max_steps=3)
    assert len(r.steps) == 4


def test_callback_sees_record_bases(l2_data, orig_mpv):
    A, B = l2_data
    seen = {}
    res = spv(L2Backend(A, B), EPS, callback=lambda d, ipt, b: seen.__setitem__(d, b.basis.copy()))
    assert list(seen) == list(res.records())
    _, info = orig_mpv.pruning.SPV_rank_one_update(A, B, EPS, skip_all_plots=True)
    for d in seen:
        assert max_sin(seen[d], info["S_saved"][d]) < 1e-6   # same subspace (bases may rotate)


def test_exact_sines_of_matches_restrict(rkhs_data, orig_kernel):
    X, Y, W_V, params = rkhs_data
    b = RKHSExactBackend(Kernel("wendland", params), X, Y, W_V)
    W_mult = np.linalg.qr(np.random.default_rng(0).standard_normal((W_V.shape[1], 12)))[0]
    s1 = b.sines_of(W_mult)
    b.restrict(W_mult)
    np.testing.assert_allclose(s1, b.sines(), atol=1e-12)
    # Original compute_true_IPTs path (reset_matrices + update_matrices) gives the same value.
    old = orig_kernel.kedmd.KernelEDMD_exact(n=2, kernel_obj=orig_kernel.kernels.Kernel("wendland", params),
                                             X_train=X, Y_train=Y)
    old.compute_kernel_matrices()
    old.reset_matrices(W_V)
    old.update_matrices(W_mult)
    np.testing.assert_allclose(s1[-1], np.sin(max(old.compute_principal_args()[0])), atol=1e-12)
