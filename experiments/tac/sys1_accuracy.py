"""
TAC paper, Sec. VIII-A, figure "Comparison of pruning algorithms":
(a) maximum distance to the reference eigenfunctions and (b) invariance proximity (IPT) vs subspace
dimension, for MPV-SPV, SPV and MPV (all with rank-one updates).

Reproduces what the figure-generating code did (numerical_issues_scaling.ipynb, cell 4, with
test_speed_accuracy_all_pruning.run_all_pruning_algorithms(skip_SPV=True)):
  * sys1, 500 trajectories x 100 steps from U([0, 2]^2) (np.random.seed(42));
  * dictionary: Legendre degree 4 (15) + 40 x 40 Gaussian RBF grid, gamma = 10 -> 1615 functions
    (numerical rank ~ 274 after SVD truncation, the "rank-revealing" step of the paper);
  * epsilon = 0.01; MPV-SPV coarse schedule [0.8, 0.1];
  * reference eigenfunctions: the SPV-pruned (eps = 1e-3) subspace of a degree-2 polynomial dictionary.

    python experiments/tac/sys1_accuracy.py [run|plot|all] [--quick]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, int_keys, load_json, out_dir, save_json  # noqa: E402

from kpruning import plotting as P  # noqa: E402
from kpruning.dictionaries import Combined, GaussianRBF, Legendre, Polynomial  # noqa: E402
from kpruning.geometry.backends import L2Backend  # noqa: E402
from kpruning.pruning import mpv, mpv_spv, spv  # noqa: E402
from kpruning.systems import System  # noqa: E402

NAME = "tac_sys1_accuracy"
EPSILON = 0.01
COARSE = [0.8, 0.1]


def projection_distance(F, S):
    """max_j ||f_j - P_S f_j|| over the columns f_j of F (original compute_projection_error)."""
    coef = np.linalg.lstsq(S, F, rcond=None)[0]
    return float(np.max(np.linalg.norm(F - S @ coef, axis=0)))


def reference_eigenfunctions(X, Y):
    psi = Polynomial(2, 2)
    holder = {}
    spv(L2Backend(psi(X), psi(Y)), 1e-3, callback=lambda d, ipt, b: holder.update(F=b.basis.copy()))
    return holder["F"]


def run(quick=False):
    system = System("sys1")
    np.random.seed(42)
    X, Y = system.gather_traj_data(num_traj=100 if quick else 500, traj_length=100)
    psi = Combined(Legendre(2, 4), GaussianRBF(n=2, d=10 if quick else 40, gamma=10.0, box=system.X))
    Psi_X, Psi_Y = psi(X), psi(Y)
    F = reference_eigenfunctions(X, Y)
    print(f"N = {len(X)}, s = {psi.s}, reference eigenfunctions: {F.shape[1]}")

    algorithms = {
        "MPV_SPV": lambda b, cb: mpv_spv(b, EPSILON, coarse=COARSE, callback=cb),
        "SPV": lambda b, cb: spv(b, EPSILON, callback=cb),
        "MPV": lambda b, cb: mpv(b, EPSILON, callback=cb),
    }
    results = {"s": psi.s, "N": len(X), "epsilon": EPSILON, "ipt": {}, "distance": {}, "time": {}}
    for label, algo in algorithms.items():
        dist = {}
        t0 = time.time()
        backend = L2Backend(Psi_X, Psi_Y)
        res = algo(backend, lambda d, ipt, b: dist.__setitem__(d, projection_distance(F, b.basis)))
        results["time"][label] = time.time() - t0
        results["ipt"][label] = res.records()
        results["distance"][label] = dist
        print(f"{label:8s} initial dim {res.steps[0][0]}, final dim {res.final_dim}, "
              f"IPT {res.records()[res.final_dim]:.2e}, {results['time'][label]:.1f}s (incl. distances)")
    save_json(results, out_dir(NAME) / ("results_quick.json" if quick else "results.json"))


def plot(quick=False):
    d = out_dir(NAME)
    r = load_json(d / ("results_quick.json" if quick else "results.json"))
    P.paper_style()
    P.savefig(P.plot_dim_curves({k: int_keys(v) for k, v in r["distance"].items()}, "Distance"),
              d / "figures" / "numerical_accuracy1.png")
    P.savefig(P.plot_dim_curves({k: int_keys(v) for k, v in r["ipt"].items()}, "IPT"),
              d / "figures" / "numerical_accuracy2.png")
    print(f"Figures written to {d / 'figures'}")


if __name__ == "__main__":
    cli(run, plot, __doc__)
