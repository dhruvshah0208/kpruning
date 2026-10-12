"""
Kernel paper, Sec. VI, Fig. 2: 5-step prediction error |K^5 phi - lambda^5 phi| of the leading
Koopman eigenfunction (lambda ~ 1) from kernel EDMD before pruning and after Approximate Kernel-SPV.

Reproduces what experiments/test_eigenfunc_quality_Kernel_SPV.py (run_everything) did:
  * undamped Duffing; np.random.seed(42); 300 centre points + 4000 extra points in [-2, 2]^2;
    the subspace S is spanned by the kernel sections at the 300 centres (W_V selector);
  * Wendland kernel k = 2, support_factor 2.0, delta 0.5;
  * exact Kernel-SPV (epsilon 0.01) and Approximate Kernel-SPV (epsilon 0.001, D = 6000
    landmarks, tau = 1e-5) on the data augmented with 30 trajectories of 200 steps;
  * pruned models of dimension 10 rebuilt with exact kernel EDMD on the original data;
  * errors on a 100 x 100 grid, eigenfunction = eigenvector closest to lambda = 1.

    python experiments/cdc_kernel/eigenfunction_quality.py [run|plot|all] [--quick]
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import pairwise_distances_argmin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, load_json, out_dir, save_json  # noqa: E402

from kpruning import plotting as P  # noqa: E402
from kpruning.geometry.backends import RKHSExactBackend, RKHSNystromBackend  # noqa: E402
from kpruning.kernels import Kernel, NystromApproximation  # noqa: E402
from kpruning.models import fit_kernel_edmd  # noqa: E402
from kpruning.pruning import spv  # noqa: E402
from kpruning.systems import System  # noqa: E402

NAME = "cdc_eigenfunction_quality"
PARAMS = {"k_smoothness": 2, "support_factor": 2.0, "delta": 0.5}
T_STEPS = 5
PRUNED_DIM = 10


def embed_centers(X_full, centers):
    """
    Replace the points of X_full closest to ``centers`` by the centers themselves, appended at the end;
    returns (X_new, W_V) with W_V (N, s) selecting the centers, i.e. X_new^T W_V = centers^T.
    (Port of the original utils.obtain_W_V.)
    """
    drop = np.unique(pairwise_distances_argmin(centers, X_full))
    X_new = np.vstack([np.delete(X_full, drop, axis=0), centers])
    W_V = np.zeros((X_new.shape[0], centers.shape[0]))
    W_V[-centers.shape[0]:, :] = np.eye(centers.shape[0])
    return X_new, W_V


def leading_eigenfunction_error(model, X_eval, Y_eval):
    lam, V = model.eigs(sort_by_distance_to=1.0)
    return lam[0], model.observable_error(V[:, 0], X_eval, Y_eval, T_STEPS)


def run(quick=False):
    n_centers, n_extra, D, n_grid = (100, 1000, 1000, 40) if quick else (300, 4000, 6000, 100)
    duffing = System("duffing_undamped")
    np.random.seed(42)
    X_train = np.random.uniform(-2, 2, (n_centers, 2))
    X_full = np.vstack([X_train, np.random.uniform(-2, 2, (n_extra, 2))])
    X_new, W_V = embed_centers(X_full, X_train)
    Y_new = duffing.state_update(X_new)
    X_eval, (x_grid, v_grid) = duffing.grid(n_grid)
    Y_eval = duffing.simulate(X_eval, T_STEPS + 1)[T_STEPS]
    kernel = Kernel("wendland", PARAMS)

    # Unpruned kernel EDMD on span of the centre sections.
    lam0, err_unpruned = leading_eigenfunction_error(fit_kernel_edmd(kernel, X_new, Y_new, W_V), X_eval, Y_eval)

    # Exact Kernel-SPV.
    exact = spv(RKHSExactBackend(kernel, X_new, Y_new, W_V), 0.01, min_dim=5, store="all")
    print(f"exact Kernel-SPV: IPT at dim {PRUNED_DIM} = {exact.ipt[PRUNED_DIM]:.4f}", flush=True)

    # Approximate Kernel-SPV on the data augmented with trajectories (global RNG continues as in the original).
    X_tr, Y_tr = duffing.gather_traj_data(num_traj=30, traj_length=201)
    X_extra, Y_extra = np.vstack([X_tr, X_new]), np.vstack([Y_tr, Y_new])
    W_V_extra = np.zeros((X_extra.shape[0], n_centers))
    W_V_extra[-n_centers:, :] = np.eye(n_centers)
    nys = NystromApproximation(kernel, n_components=D, random_state=42)
    approx = spv(RKHSNystromBackend(nys, X_extra, Y_extra, W_V_extra, tau_V=1e-5, tau_KV=1e-5),
                 0.001, min_dim=5, store="all")
    print(f"approx Kernel-SPV (D={D}): IPT at dim {PRUNED_DIM} = {approx.ipt[PRUNED_DIM]:.4f}", flush=True)

    # Pruned models rebuilt with exact kernel EDMD on the original data (both bases live on the centres).
    lam_r, err_refined = leading_eigenfunction_error(
        fit_kernel_edmd(kernel, X_new, Y_new, W_V @ exact.coeffs[PRUNED_DIM]), X_eval, Y_eval)
    lam_a, err_approx = leading_eigenfunction_error(
        fit_kernel_edmd(kernel, X_new, Y_new, W_V @ approx.coeffs[PRUNED_DIM]), X_eval, Y_eval)
    out = {"x_grid": x_grid, "v_grid": v_grid,
           "eigenvalue": {k: [float(np.real(v)), float(np.imag(v))] for k, v in
                          [("unpruned", lam0), ("exact_SPV", lam_r), ("approx_SPV", lam_a)]},
           "errors": {"unpruned": err_unpruned, "exact_SPV": err_refined, "approx_SPV": err_approx},
           "ipt": {"exact_SPV": exact.ipt[PRUNED_DIM], "approx_SPV": approx.ipt[PRUNED_DIM]}}
    for k, e in out["errors"].items():
        print(f"{k:11s} lambda = {out['eigenvalue'][k][0]:.5f}  max error {np.max(e):.3e}  mean {np.mean(e):.3e}")
    save_json(out, out_dir(NAME) / ("results_quick.json" if quick else "results.json"))


def plot(quick=False):
    d = out_dir(NAME)
    r = load_json(d / ("results_quick.json" if quick else "results.json"))
    P.paper_style()
    xg, vg = np.asarray(r["x_grid"]), np.asarray(r["v_grid"])
    names = ["unpruned", "approx_SPV", "exact_SPV"]
    files = ["unpruned_eigfunc.png", "pruned_eigenfunc.png", "pruned_exact_eigenfunc.png"]
    for fig, f in zip(P.plot_error_contours(xg, vg, [np.asarray(r["errors"][n]) for n in names]), files):
        P.savefig(fig, d / "figures" / f)
    print(f"Figures written to {d / 'figures'}")


if __name__ == "__main__":
    cli(run, plot, __doc__)
