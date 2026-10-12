# kpruning — Implementation and Testing Plan

This document describes how the two existing research codebases are merged into a
single, compact package called **`kpruning`**, and how every step is verified against
the original code.

| Original codebase | Paper (copied into `docs/`) |
|---|---|
| `../MPV-SPV-pruning-code/` | `MPV-SPV-TAC.tex`: SPV / MPV / MPV-SPV pruning in $L_2(\mu_X)$, rank-one updates |
| `../Kernel-MPV-SPV_v2/` | `kernel-SPV-8pages.tex`: exact and Nyström Kernel-SPV in an RKHS |

---

## 0. Ground rules

> **The original folders are read-only. No file inside `../MPV-SPV-pruning-code/` or
> `../Kernel-MPV-SPV_v2/` is ever created, modified, moved, or deleted. This includes
> code, notebooks, build artifacts, `outputs/`, and `__pycache__`.**

How this is enforced:

1. **Checksum manifest.** In Phase 0, a SHA-256 manifest of every file in both
   original folders is written to `kpruning/tests/reference/originals_manifest.json`.
   A test (`tests/test_originals_untouched.py`) re-hashes the folders and fails on any
   difference. It runs at the end of every phase.
2. **Read-only imports.** Tests import original modules only through an explicit
   `sys.path` loader (`tests/reference/load_originals.py`). The loader asserts that each
   imported module's `__file__` lies inside `Pruning-Code-combined/`. This matters
   because `macbook_env` also has an editable install of a *different* copy of
   `MPV-SPV-pruning-code` (outside this folder). The bare `import src` could silently
   resolve to that copy.
3. **No writes from originals.** Original functions are called only with in-memory
   inputs. Plots are disabled (`skip_all_plots=True`, matplotlib `Agg` backend). Original
   functions that write files (e.g. `Nystrom_expts.run_experiment`, which writes to
   `outputs/logs`) are never called. Only their computational building blocks are.
4. **No re-installation.** The originals are not re-installed or rebuilt. The original
   compiled `rank1_dlaed9.cpython-311-darwin.so` is used as-is for reference tests.
5. **New outputs stay new.** All new outputs go to `kpruning/outputs/`.

Other rules:

- Each phase ends only when its tests pass. Later phases may not start on a red suite.
- When new code intentionally deviates from the original (bug fix, convention change),
  the test documents the deviation explicitly instead of loosening tolerances silently.
- Outdated original scripts and notebooks are not used as references. Many notebooks
  call superseded APIs, such as 3-value returns from the pruning functions and
  `compute_lifting_matrices(dim_recons, dim_S, info)`. References are taken only from
  the *current* function implementations in `src/` and `src/kernel_mpv_spv/`.

---

## 1. Environment

- **Reference environment:** `~/miniconda3/envs/macbook_env`. It has Python 3.11.4 (the
  version stated in both papers), numpy 2.2.6, scipy 1.13.1, scikit-learn 1.7.2,
  Cython 3.1.6, and torch. Both original packages and the original compiled DLAED9
  extension import correctly here (verified).
- **Development environment (as implemented):** a fresh conda env `kpruning` with Python 3.11.4
  and pip-pinned packages at exactly the versions `macbook_env` imports: numpy 2.2.6,
  scipy 1.13.1, scikit-learn 1.7.2, matplotlib 3.9.2, tabulate 0.9.0, Cython 3.1.6, plus
  pytest. `kpruning` is installed with `pip install --no-build-isolation -e .`.
  `macbook_env` itself is left untouched.
  - The originally planned `conda create --clone macbook_env` was abandoned. `macbook_env`
    mixes conda- and pip-installed numpy/scipy, so the clone ended up with a stale numpy 1.26
    next to scipy 1.14 and `scipy.interpolate` failed to import.
  - torch is not installed. The original MPV `dynamical_systems.py` imports it only for the
    Deep-Koopman methods, so the reference loader inserts an empty placeholder module when
    torch is absent.
- The new DLAED9 extension `cimport`s `dlaed9` from `scipy.linalg.cython_lapack`. Its
  availability was verified in SciPy 1.13.1. This removes the OpenBLAS/conda rpath
  linking used by the original `src/LAPACK/setup.py`. A pure-NumPy fallback
  (`np.linalg.eigh`) is used if the extension is not compiled.

---

## 2. Target layout

```
kpruning/
├── pyproject.toml              # package "kpruning"; extras: [dev] (pytest), [deep] (unused for now)
├── README.md
├── docs/
│   ├── MPV-SPV-TAC.tex
│   ├── kernel-SPV-8pages.tex
│   └── IMPLEMENTATION_PLAN.md  # this file
├── src/kpruning/
│   ├── __init__.py
│   ├── systems.py              # dynamics registry + data generation (no plotting, no torch)
│   ├── dictionaries.py         # Polynomial, Legendre, Fourier, ThinPlate, IMQ, CenteredPolynomial,
│   │                           #   GaussianRBF (grid / k-means), KernelSections, Combined(*dicts)
│   ├── kernels.py              # Kernel registry (gaussian, laplacian, wendland, mollified_wendland),
│   │                           #   NystromApproximation, RandomFourierFeatures
│   ├── geometry/
│   │   ├── angles.py           # orthonormal_basis, principal_args, max_sin
│   │   ├── rank_one.py         # deflation, rank-one eigen-update, N_k recursion, incremental QR
│   │   ├── _dlaed9.pyx         # cimport from scipy.linalg.cython_lapack
│   │   └── backends.py         # L2Backend, RKHSExactBackend, RKHSNystromBackend
│   ├── pruning.py              # prune() + spv/mpv/mpv_spv wrappers, PruningResult
│   ├── models.py               # LiftedLinearModel, fit_edmd, fit_kernel_edmd; rollouts, errors
│   └── plotting.py             # shared style + figure functions used by the experiments
├── experiments/
│   ├── tac/                    # one script per TAC figure/table
│   └── cdc_kernel/             # one script per kernel-paper figure
├── tests/
│   ├── reference/              # load_originals.py, originals_manifest.json
│   └── test_*.py
└── outputs/                    # generated data and figures (not inputs to anything)
```

### Conventions (fixed once, used everywhere)

| Quantity | Convention |
|---|---|
| State data `X`, `Y` | shape `(N, n)`, one sample per row |
| Dictionary evaluation | `Psi(X)` has shape `(N, s)` |
| Subspace basis | coefficient matrix `W` of shape `(s0, s)` with respect to the **initial** dictionary, so the basis is `Psi(X) @ W`. Pruning histories store `W`, never `N x s` data. |
| Lifted model | `z⁺ = A z`, `x̂ = C z` (column convention, as in TAC eq. for the lifted dynamics). `A` is `s × s` and `C` is `n × s`. |
| Trajectories | shape `(T, N_ic, n)`, time first (the kernel-code convention) |
| Angles | ascending θ; `sines()[-1]` is the invariance proximity |

Storing `W` as `s0 × s` matters in practice. The original kernel histories store
`N × s` matrices per step. The saved pickles in `Kernel-MPV-SPV_v2/outputs/pkl/` are
3.7 GB and 1.5 GB.

---

## 3. Phases

Each phase lists **what is built**, **how it is tested against the originals**, and its
**exit criterion**. Default numerical tolerance for "equal to original" is
`rtol=1e-10` for deterministic linear algebra. A looser tolerance is used only when
justified, such as through iterative pruning. Principal vectors are compared through
the subspaces they span (principal angles ≈ 0), not elementwise, because signs and
rotations within repeated angles are not unique.

### Phase 0: Scaffold and safety net
- Create `pyproject.toml`, `src/kpruning/__init__.py`, `tests/conftest.py` (Agg backend, fixed seeds).
- `tests/reference/load_originals.py`: functions `original_mpv()` and `original_kernel()`
  return the original modules, with the path assertion from §0.
- Write `originals_manifest.json` and `test_originals_untouched.py`.
- Smoke test: originals import, `kpruning` imports.
- **Exit:** `pytest` passes; manifest is recorded.

### Phase 1: `systems.py`
- Merge both `dynamical_systems.py` forks into one registry. Dynamics functions and data
  generation only. Plotting moves to `plotting.py`; lifted-model simulation moves to
  `models.py`; the torch import is removed.
- The Duffing fork divergence becomes explicit:
  - `duffing_damped`: the MPV version, RK4 with `-0.5 x2 + x1 - x1³`;
  - `duffing_undamped`: the kernel version, RK4 with `x1 - 3 x1³`.
- Keep `gather_data`, `gather_traj_data`, `simulate_trajectory` (single and batched).
  Seeding goes through an explicit `rng` argument, with the legacy global-seed path kept
  so reference data can be reproduced exactly.
- **Tests:**
  - Every `state_update` matches the original on random inputs.
  - `gather_data` and `gather_traj_data` with the same `np.random.seed` reproduce the
    original arrays exactly.
  - Batched trajectories equal the kernel original's `(T, N, n)` output and the
    transposed MPV original's output.
- **Fixed bug (documented):** the original `plot_data_scatter(X, Y)` call crashes when
  `plot_results=True`.
- **Exit:** all system tests pass.

### Phase 2: `dictionaries.py` and `kernels.py`
- One `Dictionary` base class: `evaluate(X)` returns `(N, s)`, plus an optional
  coefficient matrix. This removes the `C_FB` boilerplate repeated in every class.
- `Combined(*dicts)` generalizes `CombinedDictionary(poly, rbf)`.
- `KernelSections(kernel, centers)` replaces the Wendland implementations: the original
  `WendlandBasis`, the kernel-code `evaluate_Wendland`, and the notebook `WendlandKernel`.
- Kernels, `NystromApproximation`, and `RandomFourierFeatures` are moved with behaviour
  unchanged. `test_rff_approximation` and `test_approximations` become optional
  diagnostics, not library code.
- **Tests:**
  - Every dictionary equals the corresponding original class on random inputs,
    including `RadialBasis.from_kmeans` with a fixed seed.
  - All three original Wendland variants equal `KernelSections(Kernel("wendland"), centers)`.
  - Nyström features with the same seed equal the original.
- **Exit:** all dictionary and kernel tests pass.

### Phase 3: `geometry/angles.py` and `geometry/rank_one.py`
- Port `get_orthonormal_basis`, `compute_principal_args`, `max_sin`, the deflation
  helpers, `update_eigsystem_rank_one`, `compute_Nk_tilde_eigsystem`, and
  `compute_principal_args_k_steps_new`.
- Build `_dlaed9.pyx` against `scipy.linalg.cython_lapack`.
- **Fixed bug (documented):** the zero-rank branch of `compute_principal_args` returns
  `(theta, B, A)` in swapped order.
- **Tests:**
  - New `secular_update_eigsystem` equals the original compiled extension and equals
    `np.linalg.eigh` of `diag(d) + ρ z zᵀ`.
  - `principal_args` equals the original on random matrices, including rank-deficient ones.
  - The k-step rank-one update equals the original. It also equals recomputing angles
    from scratch, which tests the TAC theorem on efficient computation of principal arguments and the lemma on correctness of the incremental QR
    directly.
  - Theory checks: the eigenvalues of `I − K_f K_b` equal `sin² θ` (TAC lemma, spectral
    characterization of consistency).
- **Exit:** all geometry tests pass, with and without the compiled extension.

### Phase 4: backends and the unified pruning loop
- `backends.py` defines one interface:
  `sines()`, `drop_last(k)`, `W` (coefficients with respect to the initial dictionary), `dim`.
  - `L2Backend(Psi_X, Psi_Y, rank_one=True)`: rank-one path (TAC algorithm for efficient computation of principal arguments) or
    full recompute. It tracks `W` by composing the small `E`-padding matrices instead of
    calling `lstsq(Phi_X, S)`.
  - `RKHSExactBackend(kernel, X, Y, W_V)`: CDC Algorithm 1. `drop_last(k)` applies
    `update_matrices(A_V[:, :-k])`.
  - `RKHSNystromBackend(nystrom, X, Y, W_V, tau_V, tau_KV, lam)`: CDC Algorithm 2.
- `pruning.py`: a single `prune(backend, epsilon, coarse=(), batch_final=False)`, plus thin
  wrappers `spv`, `mpv`, and `mpv_spv(coarse=[...])`. It returns
  `PruningResult(history: {dim: (ipt, W)}, timings, final)`. The loop does no
  plotting and no printing (an optional `verbose` logger only).
- **Tests (new vs original, same inputs):** these use small `sys1` problems (polynomial
  plus RBF dictionaries, about 30–150 functions).
  - `spv(rank_one=False)` vs original `SPV`.
  - `mpv(rank_one=False)` vs `MPV`.
  - `spv` vs `SPV_rank_one_update`.
  - `mpv` vs `MPV_rank_one_update`.
  - `mpv_spv(coarse=[0.1])` vs `MPV_SPV_rank_one`.
  - `mpv_spv(coarse=[0.8, 0.1])` vs `MPV_SPV_sequence`.

  In every case:
  - the same set of retained dimensions;
  - IPT values equal to `rtol=1e-8`;
  - `Psi_X @ W[d]` spans the same subspace as the original `S_saved[d]`, with
    `max_sin ≈ 0`.

  Kernel checks:
  - `prune(RKHSExactBackend)` vs `KernelEDMD_exact.SPV_pruning`;
  - `prune(RKHSNystromBackend)` vs `KernelEDMD_approx.SPV_pruning`;
  - both on a small Duffing (undamped) problem with `N` around 500, comparing the
    `sin_theta_max_hist` dictionaries.
- **Tests (theory):**
  - SPV and RFB-EDMD remove the same direction at every step (TAC theorem on algorithmic equivalence).
  - Nyström with `D = N` and zero thresholds gives the same angles as the exact RKHS
    routine.
- **New capability (tested for consistency, not against an original):** MPV and
  MPV-SPV with the RKHS backends. Their IPT histories must decrease to below `epsilon`,
  and the final IPT must agree with an exact recomputation.
- **Exit:** all equivalence tests pass.

### Phase 5: `models.py`
- `LiftedLinearModel(A, C, lift)` with `rollout(x0, T)` (batched), `k_step_error(X0, k, system)`,
  and `observable_error(f_coeff, X_eval, Y_eval, T)`.
- Constructors:
  - `fit_edmd(Psi, X, Y, W=None, reg)`: replaces `compute_lifting_matrices`.
  - `fit_kernel_edmd(backend_or_kernel, ...)`: replaces both `build_kEDMD_model`
    methods and the notebook `KernelEDMD` class used for the Van der Pol figure.
- **Tests:**
  - `A` and `C` equal the original `compute_lifting_matrices` result (transposed per the
    column convention).
  - Kernel models equal `KernelEDMD_exact.build_kEDMD_model` / `KernelEDMD_approx`.
  - The notebook `KernelEDMD` (VdP cell 15) is copied *into the test file* as a reference
    implementation, since it exists only in a notebook.
  - Rollouts equal the originals: `simulate_trajectory_lifted` and `predict_trajectory`.
  - k-step and observable errors equal `compute_k_step_prediction_error` and
    `compute_observable_prediction_error`.
- **Exit:** all model tests pass.

### Phase 6: `plotting.py`
- One `rcParams` style, shared by the TAC and kernel figures.
- Figure functions return `Figure` objects; experiments decide whether to save or show.
- Covers: IPT vs dimension, eigenfunction distance vs dimension, Van der Pol trajectories
  and errors, Nyström residuals vs D, combined IPT curves, error contour plots.
- **Tests:** smoke tests on the Agg backend. Every function runs on small synthetic
  inputs and returns a figure.
- **Exit:** all plotting tests pass.

### Phase 7: paper experiments
Each experiment is split into `run_*.py`, which computes and saves small `.json`/`.npz`
files to `outputs/`, and `plot_*.py`, which loads those files and writes figures to
`outputs/figures/`. Parameters live at the top of each script.

| Script | Reproduces | Original source |
|---|---|---|
| `tac/sys1_accuracy.py` | TAC Fig. (max distance to the 4 eigenfunctions, and IPT vs dimension, for SPV / MPV / MPV-SPV) | `numerical_issues_scaling.ipynb` cell 4 + `test_speed_accuracy_all_pruning.py` |
| `tac/timing_table.py` | TAC Table (wall-clock time, dictionary sizes 53/128/428/928) | `test_speed_accuracy_all_pruning.run_timing_script` |
| `tac/van_der_pol.py` | TAC Van der Pol figures (IPT vs dimension, x₁ and x₂ trajectories, lifted and state errors) | `van_der_pol.ipynb` cells 5, 15–27 |
| `cdc_kernel/nystrom_convergence.py` | Kernel Fig. 1 (residuals vs D; exact vs approximate Kernel-SPV IPTs) | `experiments/Nystrom_expts.py` + `plots/plot_results_nystrom_expt_pa.py` |
| `cdc_kernel/eigenfunction_quality.py` | Kernel Fig. 2 (5-step eigenfunction error, before and after approximate Kernel-SPV) | `experiments/test_eigenfunc_quality_Kernel_SPV.py` + `plots/plot_lifted_errors.py` |

- **Validation:**
  - Deterministic sub-results are compared numerically with the original code path at
    reduced size (Phases 3–5 already cover the pieces).
  - `nystrom_convergence.py` is compared with the stored
    `Kernel-MPV-SPV_v2/outputs/logs/experiment_logs_Wendland.txt` (residuals, `err_K`,
    IPT histories) for the same seed.
  - Figures are compared visually with the paper figures.
  - Timings are expected to differ in absolute value. Only the ordering and ratios are
    checked.
- **Exit:** every figure and table in both `.tex` files can be regenerated by one command each.

### Phase 8: README and cleanup
- README: install, run tests, regenerate each paper figure.
- A final `test_originals_untouched.py` run.

---

## 4. Discrepancies between paper text and figure-generating code (need a decision)

These were found while mapping the experiments. **Proposed default:** reproduce what the
code that produced the published figure actually did, so the figures match. Expose each
item as a parameter, and list the text mismatches so the paper or the code can be
reconciled.

| # | Experiment | Paper text says | Code that made the figure does |
|---|---|---|---|
| 1 | TAC sys1 accuracy | ε_tol = 10⁻³, ε_coarse = 0.1 | ε = 0.01; MPV-SPV via `MPV_SPV_sequence` with coarse schedule `[0.8, 0.1]` |
| 2 | TAC sys1 accuracy | Distance to the 4 analytical eigenfunctions (1, x₁, x₁², 1 − 10x₁ − x₂²) | Reference eigenfunctions are an SPV-pruned degree-2 polynomial subspace (`obtain_eigenfunctions`) |
| 3 | TAC sys1 accuracy | "rank-revealing QR" reduces 1615 functions to s = 274 | No explicit RRQR. The reduction happens implicitly through SVD rank truncation in `get_orthonormal_basis`. |
| 4 | TAC timing table | Dictionary sizes 53/128/428/928 (that is, 28 polynomial terms, degree 6, + 5²…30² RBFs) | Current `summarize_timing_comparisons` uses polynomial degree 1 (sizes 28/103/403/903) |
| 5 | TAC Van der Pol | x₂⁺ = x₂ + Δt((1 − x₁²)x₂ − x₁) (μ = 1) | `van_der_pol_dynamics` uses μ = 0.5 |
| 6 | Kernel paper Duffing | Euler step: x₂⁺ = x₂ + Δt(x₁ − 3x₁³) | RK4 integration of the same vector field |
| 7 | Kernel Fig. 2 | D = 2000 Nyström samples, pruned dimension s* = 5 | `test_eigenfunc_quality_Kernel_SPV.py`: D = 6000, dimension 10. The notebook `test_pred_errors.ipynb`: D = 6000, dimension 5. |

---

## 5. Out of scope

- Exploratory work not in either paper: anti-pruning, Riemannian GD retention, Deep
  Koopman, conservatism IPT / Krylov IPT, damped-Duffing eigenfunction plots, the Lorenz
  and Duffing pruning notebooks, Wendland-basis exploration, and the RFF vs Nyström
  diagnostics.
  - The library still supports the systems and dictionaries these used: the Lorenz,
    yeast-glycolysis, bistable, pendulum, and linear systems.
- Outdated original scripts and notebooks that no longer run against their own `src/`.
- Any change to the original folders (see §0).

---

## 6. Implementation status

All phases are implemented. Run `pytest` from `kpruning/` for the full suite (83 tests,
including quick runs of every experiment); `pytest -m "not slow"` runs the 78 equivalence tests
in a few seconds.

| Phase | Result |
|---|---|
| 0 | Reference loader, checksum manifest of the 99 original files, `test_originals_untouched` |
| 1 | `systems.py`: all 9 systems match the originals; data generation bit-for-bit identical |
| 2 | `dictionaries.py`, `kernels.py`: exact equality; the 3 Wendland implementations unified |
| 3 | `geometry/`: new DLAED9 (SciPy LAPACK) matches the original extension to 1e-14; rank-one update = recomputation |
| 4 | `backends.py`, `pruning.py`: one loop reproduces all 6 original MPV-SPV functions and both Kernel-SPV routines |
| 5 | `models.py`: matches `compute_lifting_matrices`, both `KernelEDMD` classes, and the VdP notebook `KernelEDMD` |
| 6 | `plotting.py`: one function per paper figure |
| 7 | 5 experiment scripts; end-to-end VdP pipeline test against the original notebook calls |
| 8 | README |

### Intentional differences from the original code
- **Termination test:** `sin(theta_max) <= epsilon`, as in the paper algorithms. The original
  MPV-SPV code used `<`; this only differs on exact ties.
- **`compute_principal_args` zero-rank branch:** now returns `(theta, A, B)` in that order.
- **Rank-one update:** the squared sines are clipped at 0 before the square root (avoids `nan`
  from round-off).
- **Pruning histories store coefficients** (`s0 x dim`) relative to the initial basis, and only
  for record dimensions unless `store="all"`.
- **Kernel-SPV with `min_dim`** stops at `min_dim`. The original pruned one extra (unrecorded)
  step below `dim_S_min`; the recorded history is identical.
- **Wendland** with `k_smoothness` outside {1, 2} raises an error instead of returning zeros.

### Behaviour kept from the original (worth knowing)
- **Rank mismatch.** If rank Psi(Y) < rank Psi(X), `L2Backend` keeps only
  min(rank Psi(X), rank Psi(Y)) paired principal vectors, exactly like the original. This is
  outside the papers' standing assumption dim S = dim KS.
- **Exact RKHS backend.** It uses the full left singular basis when r_V > r_KV, exactly like the
  original `KernelEDMD_exact`.

