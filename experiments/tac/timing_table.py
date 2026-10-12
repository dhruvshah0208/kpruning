"""
TAC paper, Sec. VIII-B, table "Wall-clock time comparison": runtime of SPV / MPV with full
recomputation vs with rank-one updates, MPV-SPV (rank-one), and the first SVD computation.

Reproduces what test_speed_accuracy_all_pruning.run_timing_script / summarize_timing_comparisons did:
  * sys1, 500 trajectories x 100 steps from U([0, 2]^2) (np.random.seed(42));
  * dictionaries: Polynomial(degree POLY_DEGREE) + d x d Gaussian RBF grid (gamma = 1), d in {5, 10, 20, 30};
  * epsilon = 0.01; MPV-SPV coarse schedule [0.8, 0.1].

Note: the current original code uses POLY_DEGREE = 1 (dictionary sizes 28/103/403/903), while the
sizes printed in the paper table (53/128/428/928) correspond to POLY_DEGREE = 6.

    python experiments/tac/timing_table.py [run|plot|all] [--quick]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli, load_json, out_dir, save_json  # noqa: E402

from kpruning.dictionaries import Combined, GaussianRBF, Polynomial  # noqa: E402
from kpruning.geometry.backends import L2Backend  # noqa: E402
from kpruning.pruning import mpv, mpv_spv, spv  # noqa: E402
from kpruning.systems import System  # noqa: E402

NAME = "tac_timing_table"
POLY_DEGREE = 1
RBF_GRID = [5, 10, 20, 30]
EPSILON = 0.01
COLUMNS = ["SPV", "SPV (Rank-1)", "MPV", "MPV (Rank-1)", "MPV-SPV (Rank-1)", "First Comp."]


def _timed(fn):
    t0 = time.time()
    out = fn()
    return time.time() - t0, out


def run(quick=False):
    system = System("sys1")
    np.random.seed(42)
    X, Y = system.gather_traj_data(num_traj=100 if quick else 500, traj_length=100)
    rows = {}
    for d in RBF_GRID[:2] if quick else RBF_GRID:
        psi = Combined(Polynomial(2, POLY_DEGREE), GaussianRBF(n=2, d=d, gamma=1.0, box=system.X))
        A, B = psi(X), psi(Y)
        row = {}
        row["MPV-SPV (Rank-1)"], _ = _timed(lambda: mpv_spv(L2Backend(A, B), EPSILON, coarse=[0.8, 0.1]))
        row["SPV"], _ = _timed(lambda: spv(L2Backend(A, B, rank_one=False), EPSILON))
        row["MPV"], _ = _timed(lambda: mpv(L2Backend(A, B, rank_one=False), EPSILON))
        row["SPV (Rank-1)"], res = _timed(lambda: spv(L2Backend(A, B), EPSILON))
        row["First Comp."] = res.timings["first_computation"]
        row["MPV (Rank-1)"], _ = _timed(lambda: mpv(L2Backend(A, B), EPSILON))
        rows[psi.s] = row
        print(f"s = {psi.s:4d}: " + "  ".join(f"{c} {row[c]:.3f}s" for c in COLUMNS), flush=True)
    save_json(rows, out_dir(NAME) / ("timings_quick.json" if quick else "timings.json"))


def plot(quick=False):
    d = out_dir(NAME)
    rows = load_json(d / ("timings_quick.json" if quick else "timings.json"))
    header = "| Init. Dim. | " + " | ".join(COLUMNS) + " |"
    lines = [header, "|" + "---|" * (len(COLUMNS) + 1)]
    for s, row in rows.items():
        lines.append(f"| {s} | " + " | ".join(f"{row[c]:.4f}" for c in COLUMNS) + " |")
    table = "\n".join(lines)
    (d / ("timing_table_quick.md" if quick else "timing_table.md")).write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    cli(run, plot, __doc__)
