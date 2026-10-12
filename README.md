# kpruning

Koopman subspace pruning via principal vectors, in $L_2(\mu_X)$ and in reproducing kernel Hilbert
spaces. The package implements the methods of two papers:

| Paper | Methods |
|---|---|
| TAC paper | SPV / MPV / MPV-SPV pruning with rank-one updates |
| Kernel paper | exact and Nyström Kernel-SPV |

See `docs/IMPLEMENTATION_PLAN.md` for the design and conventions.

The paper sources (`*.tex`, `*.pdf`) and everything under `outputs/` are not tracked in git; the
experiment scripts below regenerate `outputs/`.

## Install

```bash
git clone https://github.com/<your-username>/kpruning.git
cd kpruning
conda create -n kpruning python=3.11.4
conda activate kpruning
pip install numpy==2.2.6 scipy==1.13.1 scikit-learn==1.7.2 matplotlib==3.9.2 tabulate==0.9.0 Cython==3.1.6 pytest
pip install --no-build-isolation -e .
```

This compiles a small Cython wrapper around LAPACK `DLAED9`, taken from SciPy's
`cython_lapack`, so no separate BLAS linking is needed. If the extension cannot be built, a
NumPy fallback is used automatically.

## Quick example

```python
import numpy as np
from kpruning.systems import System
from kpruning.dictionaries import Combined, Polynomial, GaussianRBF
from kpruning.geometry.backends import L2Backend
from kpruning.pruning import mpv_spv
from kpruning.models import fit_edmd

sys1 = System("sys1")
X, Y = sys1.gather_traj_data(num_traj=200, traj_length=100, rng=np.random.default_rng(0))
psi = Combined(Polynomial(2, 4), GaussianRBF(n=2, d=10, gamma=10.0, box=sys1.X))

result = mpv_spv(L2Backend(psi(X), psi(Y)), epsilon=1e-3, coarse=[0.1])
print(result.records())                    # nested subspaces: dimension -> invariance proximity
model = fit_edmd(psi, X, Y, W=result.final_coeffs)
x_pred, z_pred = model.rollout(np.array([1.0, 1.0]), steps=50)
```

RKHS pruning uses the same loop with a different backend:

```python
from kpruning.kernels import Kernel, NystromApproximation
from kpruning.geometry.backends import RKHSExactBackend, RKHSNystromBackend
from kpruning.pruning import spv

k = Kernel("wendland", {"k_smoothness": 2, "support_factor": 2.0, "delta": 0.5})
Xs, Ys = X[:2000], Y[:2000]                # exact RKHS geometry costs O(N^3)
W_V = np.eye(len(Xs))[:, :200]             # S = span(Phi_X W_V): kernel sections at 200 data points
exact = spv(RKHSExactBackend(k, Xs, Ys, W_V), 0.01)                               # Algorithm 1
approx = spv(RKHSNystromBackend(NystromApproximation(k, 1000), Xs, Ys, W_V), 0.01)  # Algorithm 2
```

## Package layout

| Module | Contents |
|---|---|
| `kpruning.systems` | `System(name)`: dynamics registry, data generation, simulation |
| `kpruning.dictionaries` | Polynomial, Legendre, Fourier, GaussianRBF, ThinPlateSpline, InverseMultiquadric, CenteredPolynomial, KernelSections, Combined |
| `kpruning.kernels` | `Kernel` (gaussian, laplacian, wendland, mollified_wendland), `NystromApproximation`, `RandomFourierFeatures` |
| `kpruning.geometry.angles` | principal angles and vectors, `max_sin` |
| `kpruning.geometry.rank_one` | rank-one eigen-updates (DLAED9), efficient recomputation after dropping principal vectors |
| `kpruning.geometry.backends` | `L2Backend`, `RKHSExactBackend`, `RKHSNystromBackend` |
| `kpruning.pruning` | `prune`, `spv`, `mpv`, `mpv_spv`, `PruningResult` |
| `kpruning.models` | `LiftedLinearModel`, `fit_edmd`, `fit_kernel_edmd`, `fit_kernel_edmd_nystrom` |
| `kpruning.plotting` | paper figure functions |

## Tutorials

| Notebook | Contents |
|---|---|
| `notebooks/01_van_der_pol_mpv_spv.ipynb` | MPV-SPV in $L_2(\mu_X)$ step by step: invariance proximity, coarse/fine stages, MPV vs MPV-SPV, pruned vs kernel/vanilla EDMD, invariance–reconstruction trade-off, Koopman spectrum |
| `notebooks/02_duffing_kernel_mpv_spv.ipynb` | Kernel pruning in the RKHS: exact geometry, Kernel-SPV vs Kernel-MPV-SPV, Nyström approximation, eigenfunction prediction errors |

Open them with the `Python (kpruning)` Jupyter kernel. They are stored with their outputs (about 1 min each to re-run).

## Reproducing the paper figures

Each script has a `run` stage (computes and saves to `outputs/<name>/`), a `plot` stage (writes
`outputs/<name>/figures/`) and `--quick` for a small smoke test. Run them from the `kpruning/` folder.

| Command | Reproduces |
|---|---|
| `python experiments/tac/sys1_accuracy.py` | TAC: distance to eigenfunctions and IPT vs dimension (SPV / MPV / MPV-SPV) |
| `python experiments/tac/timing_table.py` | TAC: wall-clock time table (rank-one vs recomputation) |
| `python experiments/tac/van_der_pol.py` | TAC: Van der Pol nested-IPT figure and the 4-panel prediction comparison |
| `python experiments/cdc_kernel/nystrom_convergence.py` | Kernel paper Fig. 1: Nyström residuals vs D, exact vs approximate Kernel-SPV |
| `python experiments/cdc_kernel/eigenfunction_quality.py` | Kernel paper Fig. 2: 5-step eigenfunction error before and after pruning |

Where the scripts differ from the paper text, `docs/IMPLEMENTATION_PLAN.md` (section 4) explains why.

## Tests

```bash
pytest                 # everything, including quick runs of all experiments
pytest -m "not slow"   # skip the experiment smoke runs
```
