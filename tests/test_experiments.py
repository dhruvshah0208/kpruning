"""Phase 7: experiment pipelines vs. the original code paths (reduced sizes), and quick-mode smoke runs."""
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from kpruning.dictionaries import KernelSections
from kpruning.geometry.backends import L2Backend
from kpruning.kernels import Kernel
from kpruning.models import fit_edmd
from kpruning.pruning import mpv_spv
from kpruning.systems import System

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "cdc_kernel"))


def test_embed_centers_matches_obtain_W_V(orig_kernel):
    from eigenfunction_quality import embed_centers
    rng = np.random.default_rng(0)
    centers = rng.uniform(-2, 2, (30, 2))
    X_full = np.vstack([centers, rng.uniform(-2, 2, (200, 2))])
    X_new, W_V = embed_centers(X_full, centers)
    X_old, W_old = orig_kernel.utils.obtain_W_V(X_full, centers)
    np.testing.assert_array_equal(X_new, X_old)
    np.testing.assert_array_equal(W_V, W_old)


def test_van_der_pol_pipeline_matches_original(orig_mpv):
    """New VdP pipeline (KernelSections + MPV-SPV + fit_edmd + rollout) vs the notebook's original
    calls (WendlandBasis + MPV_SPV_rank_one + compute_lifting_matrices + simulate_trajectory_lifted)."""
    vdp = System("van_der_pol")
    np.random.seed(42)
    X, Y = vdp.gather_traj_data(num_traj=40, traj_length=100)
    grid = np.arange(-4.0, 4.0 + 1e-9, 1.0)
    centers = np.array(list(product(grid, grid)))
    psi = KernelSections(Kernel("wendland", {"k_smoothness": 2, "support_factor": 18.0, "delta": 1.0}), centers)
    old_psi = orig_mpv.basis.WendlandBasis(k_smoothness=2, support_factor=18.0, delta=1.0, X_data=centers)
    Phi_X, Phi_Y = old_psi.evaluate(X), old_psi.evaluate(Y)

    _, info = orig_mpv.pruning.MPV_SPV_rank_one(Phi_X, Phi_Y, 0.01, skip_all_plots=True)
    res = mpv_spv(L2Backend(psi(X), psi(Y)), 0.01, coarse=[0.1])
    assert list(res.records()) == list(info["sin_decreasing"])
    np.testing.assert_allclose(list(res.records().values()), list(info["sin_decreasing"].values()), rtol=1e-8)

    dim = list(res.records())[len(res.records()) // 2]
    old = orig_mpv.helpers.compute_lifting_matrices(dim, {"S_saved": info["S_saved"], "Phi_X": Phi_X,
                                                          "Phi_Y": Phi_Y, "X": X})
    x0 = np.array([2.97474822, -3.76602174])
    x_old, z_old = orig_mpv.systems.systems("van-der-pol").simulate_trajectory_lifted(
        x0, old_psi, old["D_pruning"], old["K_EDMD"], old["C_x"], time_horizon=300)
    model = fit_edmd(psi, X, Y, W=res.coeffs[dim])
    x_new, _ = model.rollout(x0, 300)
    # Same subspace, different (but equivalent) basis: the state predictions must coincide.
    np.testing.assert_allclose(x_new, x_old, rtol=1e-5, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("script", ["tac/sys1_accuracy.py", "tac/timing_table.py", "tac/van_der_pol.py",
                                    "cdc_kernel/nystrom_convergence.py", "cdc_kernel/eigenfunction_quality.py"])
def test_experiment_quick_mode(script):
    r = subprocess.run([sys.executable, "-B", str(ROOT / "experiments" / script), "all", "--quick"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
