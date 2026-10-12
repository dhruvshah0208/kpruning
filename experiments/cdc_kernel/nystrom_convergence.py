"""
Kernel paper, Sec. VI, Fig. 1:
  (left)  orthonormality residuals eps_V, eps_KV of the Nystrom bases vs the number of landmarks D;
  (right) true (exact-RKHS) IPT along exact Kernel-SPV and along Approximate Kernel-SPV for each D.

Reproduces what experiments/Nystrom_expts.py + plots/plot_results_nystrom_expt_pa.py did:
  * undamped Duffing (RK4, dt = 0.01); N = 5000 uniform samples in [-2, 2]^2 (np.random.seed(42));
  * Wendland kernel k = 2, support_factor 2.0, delta 0.5; s = 200 kernel sections at random data
    points (default_rng(42));
  * D in {800, 1000, 2000, 3000, 4000}, tau_V = tau_KV = 1e-5, lambda = 1e-6;
  * Kernel-SPV with epsilon = 0.01 down to dimension 10.

    python experiments/cdc_kernel/nystrom_convergence.py [run|plot|all] [--quick]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, int_keys, load_json, out_dir, save_json  # noqa: E402

from kpruning import plotting as P  # noqa: E402
from kpruning.geometry.backends import RKHSExactBackend, RKHSNystromBackend  # noqa: E402
from kpruning.kernels import Kernel, NystromApproximation  # noqa: E402
from kpruning.models import fit_kernel_edmd_nystrom  # noqa: E402
from kpruning.pruning import spv  # noqa: E402
from kpruning.systems import System  # noqa: E402

NAME = "cdc_nystrom_convergence"
PARAMS = {"k_smoothness": 2, "support_factor": 2.0, "delta": 0.5}
SEED = 42
TAU_V = TAU_KV = 1e-5
EPSILON, MIN_DIM = 0.01, 10


def run(quick=False):
    N, s = (1000, 60) if quick else (5000, 200)
    D_values = [200, 400, 800] if quick else [800, 1000, 2000, 3000, 4000]
    duffing = System("duffing_undamped")
    np.random.seed(SEED)
    X, Y = duffing.gather_data(num_samples=N)
    idx = np.random.default_rng(SEED).choice(N, size=s, replace=False)
    W_V = np.zeros((N, s))
    W_V[idx, np.arange(s)] = 1.0
    kernel = Kernel("wendland", PARAMS)

    t0 = time.time()
    exact = RKHSExactBackend(kernel, X, Y, W_V)
    exact.principal_args()
    K_exact = np.linalg.lstsq(exact.M_V + 1e-8 * np.eye(s), exact.M_cross, rcond=None)[0]
    time_exact = time.time() - t0
    print(f"exact baseline: {time_exact:.2f}s", flush=True)
    # Snapshot of the unpruned exact geometry for residuals and true IPTs (sines_of works by congruence).
    reference = RKHSExactBackend(kernel, X, Y, W_V, K_XX=exact.K_XX, K_YX=exact.K_YX)
    exact_ipt = spv(exact, EPSILON, min_dim=MIN_DIM).ipt

    out = {"D_values": D_values, "res_V_list": [], "res_KV_list": [], "err_K_list": [],
           "time_exact": time_exact, "time_approx_list": [], "exact_true_IPTs": exact_ipt,
           "approx_IPT_hists": {}}
    for D in D_values:
        t0 = time.time()
        nys = NystromApproximation(kernel, n_components=D, random_state=SEED)
        approx = RKHSNystromBackend(nys, X, Y, W_V, tau_V=TAU_V, tau_KV=TAU_KV)
        approx.principal_args()
        K_approx = fit_kernel_edmd_nystrom(approx).A.T
        out["time_approx_list"].append(time.time() - t0)
        res_V, res_KV = reference.orthonormality_residuals(approx.R_V_pinv, approx.R_KV_pinv)
        out["res_V_list"].append(res_V)
        out["res_KV_list"].append(res_KV)
        out["err_K_list"].append(np.linalg.norm(K_exact - K_approx) / np.linalg.norm(K_exact))
        hist = spv(approx, EPSILON, min_dim=MIN_DIM, store="all")
        out["approx_IPT_hists"][D] = {d: float(reference.sines_of(c)[-1]) for d, c in hist.coeffs.items()}
        print(f"D = {D}: res_V {res_V:.2e}, res_KV {res_KV:.2e}, err_K {out['err_K_list'][-1]:.2e}, "
              f"{out['time_approx_list'][-1]:.2f}s", flush=True)
    save_json(out, out_dir(NAME) / ("experiment_logs_quick.json" if quick else "experiment_logs.json"))


def plot(quick=False):
    d = out_dir(NAME)
    r = load_json(d / ("experiment_logs_quick.json" if quick else "experiment_logs.json"))
    P.paper_style()
    P.savefig(P.plot_residuals_vs_D(r["D_values"], r["res_V_list"], r["res_KV_list"]),
              d / "figures" / "residual_D_Wendland.png")
    approx = {int(D): int_keys(h) for D, h in r["approx_IPT_hists"].items()}
    P.savefig(P.plot_exact_vs_approx_ipt(int_keys(r["exact_true_IPTs"]), approx),
              d / "figures" / "kernel_SPV_IPTs_Wendland.png")
    labels = ["Exact \n Baseline"] + [f"$D={D}$" for D in r["D_values"]]
    P.savefig(P.plot_timing_bars(labels, [r["time_exact"]] + r["time_approx_list"]),
              d / "figures" / "computation_times.png")
    print(f"Figures written to {d / 'figures'}")


if __name__ == "__main__":
    cli(run, plot, __doc__)
