"""
TAC paper, Sec. VIII-C, Van der Pol oscillator:
  * figure "Invariance analysis": IPT of the nested MPV-SPV subspaces (IPT <= 0.1 shown);
  * figure "Performance comparison": x1, x2 trajectories and lifted / state prediction errors of
    the pruned model (dim 12), kernel EDMD and vanilla EDMD (both on 289 Wendland functions).

Reproduces what van_der_pol.ipynb did (cells 5, 15-27):
  * Euler VdP with mu = 0.5, dt = 0.025; np.random.seed(42); 500 trajectories x 400 states
    from U([-4, 4]^2) (199,500 snapshot pairs);
  * Wendland kernel (k = 2, support_factor 18, delta 0.5) sections centred on the grid
    np.arange(-4, 4 + 1e-9, 0.5)^2 (289 functions);
  * MPV-SPV in L2(mu_X): epsilon = 0.01, coarse 0.1; pruned model of dimension 12;
  * kernel EDMD on the 289 grid points (reg 1e-8); vanilla EDMD on the full Wendland dictionary;
  * x0 = [2.97474822, -3.76602174], 3000 steps.

    python experiments/tac/van_der_pol.py [run|plot|all] [--quick]
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, int_keys, load_json, out_dir, save_json  # noqa: E402

from kpruning import plotting as P  # noqa: E402
from kpruning.dictionaries import KernelSections  # noqa: E402
from kpruning.geometry.backends import L2Backend  # noqa: E402
from kpruning.kernels import Kernel  # noqa: E402
from kpruning.models import fit_edmd, fit_kernel_edmd  # noqa: E402
from kpruning.pruning import mpv_spv  # noqa: E402
from kpruning.systems import System  # noqa: E402

NAME = "tac_van_der_pol"
DELTA = 0.5
WENDLAND = {"k_smoothness": 2, "support_factor": 18.0, "delta": DELTA}
EPSILON, COARSE = 0.01, [0.1]
PRUNED_DIM = 12
X0 = np.array([2.97474822, -3.76602174])
STEPS, DT = 3000, 2.5e-2


def run(quick=False):
    vdp = System("van_der_pol")
    np.random.seed(42)
    X, Y = vdp.gather_traj_data(num_traj=50 if quick else 500, traj_length=400)
    grid = np.arange(vdp.X[0, 0], vdp.X[0, 1] + 1e-9, DELTA)
    centers = np.array(list(product(grid, grid)))
    kernel = Kernel("wendland", WENDLAND)
    psi = KernelSections(kernel, centers)
    print(f"N = {len(X)} snapshot pairs, s = {psi.s} Wendland functions", flush=True)

    res = mpv_spv(L2Backend(psi(X), psi(Y)), EPSILON, coarse=COARSE)
    records = res.records()
    dim = PRUNED_DIM if PRUNED_DIM in res.coeffs else min(res.coeffs, key=lambda d: abs(d - PRUNED_DIM))
    print(f"pruned to {res.final_dim} (IPT {records[res.final_dim]:.2e}); using dim {dim} "
          f"(IPT {records[dim]:.3e})", flush=True)

    models = {
        "MPV-SPV EDMD": fit_edmd(psi, X, Y, W=res.coeffs[dim]),
        "Kernel EDMD": fit_kernel_edmd(kernel, centers, vdp.state_update(centers), reg=1e-8),
        "Vanilla EDMD": fit_edmd(psi, X, Y),
    }
    x_true = vdp.simulate(X0, STEPS)
    out = {"ipt": records, "dim": dim, "x_true": x_true, "x": {}, "state_error": {}, "lifted_error": {}}
    for label, m in models.items():
        x_pred, z_pred = m.rollout(X0, STEPS)
        out["x"][label] = x_pred
        out["state_error"][label] = np.linalg.norm(x_true - x_pred, axis=1)
        out["lifted_error"][label] = np.linalg.norm(m.lift(x_true) - z_pred, axis=1)
        print(f"{label:13s} s = {m.s:3d}  max state error {out['state_error'][label].max():.3e}", flush=True)
    save_json(out, out_dir(NAME) / ("results_quick.json" if quick else "results.json"))


def plot(quick=False):
    d = out_dir(NAME)
    r = load_json(d / ("results_quick.json" if quick else "results.json"))
    f = d / "figures"
    t = np.arange(STEPS) * DT
    P.paper_style()
    P.savefig(P.plot_nested_ipt(int_keys(r["ipt"]), threshold=0.1), f / "van_der_pol_pruning.png")
    order = ["MPV-SPV EDMD", "Kernel EDMD", "Vanilla EDMD"]
    for i in range(2):
        series = {k: np.asarray(r["x"][k])[:, i] for k in order[:2]}
        series["True Dynamics"] = np.asarray(r["x_true"])[:, i]
        series["Vanilla EDMD"] = np.asarray(r["x"]["Vanilla EDMD"])[:, i]
        P.savefig(P.plot_time_series(t, series, ylabel=f"$x_{i + 1}$", ylim=(-6, 6)), f / f"x{i + 1}_traj_vdp.png")
    lifted = {k: np.asarray(r["lifted_error"][k]) for k in ["Kernel EDMD", "MPV-SPV EDMD", "Vanilla EDMD"]}
    P.savefig(P.plot_time_series(t, lifted, logy=True, ylim=(1e-5, 1e2)), f / "lifted_error_vdp.png")
    state = {k: np.asarray(r["state_error"][k]) for k in ["Kernel EDMD", "MPV-SPV EDMD", "Vanilla EDMD"]}
    P.savefig(P.plot_time_series(t, state), f / "state_error_vdp.png")
    print(f"Figures written to {f}")


if __name__ == "__main__":
    cli(run, plot, __doc__)
