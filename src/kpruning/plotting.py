"""
Figure functions used by the paper experiments. Every function returns a matplotlib Figure;
callers decide whether to save or show it. ``paper_style()`` applies the shared rcParams.
"""
import matplotlib.pyplot as plt
import numpy as np

PAPER_RC = {
    "font.family": "serif",
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "legend.fontsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "lines.linewidth": 2,
    "lines.markersize": 6,
}

# Line styles of the TAC Van der Pol figures.
METHOD_STYLES = {
    "MPV-SPV EDMD": dict(color="b", linestyle="-"),
    "Kernel EDMD": dict(color="r", linestyle="--"),
    "Vanilla EDMD": dict(color="g", linestyle="-."),
    "True Dynamics": dict(color="k", linestyle=":", linewidth=2),
}


def paper_style():
    plt.rcParams.update(PAPER_RC)


def savefig(fig, path, dpi=200):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_dim_curves(curves, ylabel, logy=True, figsize=(7, 5), linewidth=3.0, markersize=8.0,
                    legend_fontsize=16, styles=None, max_value=None):
    """
    Curves over subspace dimension: ``curves`` maps label -> {dim: value}. Used for IPT and
    eigenfunction-distance plots (read right to left: pruning reduces the dimension).
    ``max_value`` hides points above a threshold (e.g. only IPT <= 0.1).
    """
    fig, ax = plt.subplots(figsize=figsize)
    for label, curve in curves.items():
        dims = sorted(curve)
        vals = [curve[d] for d in dims]
        if max_value is not None:
            dims, vals = zip(*[(d, v) for d, v in zip(dims, vals) if v <= max_value]) if any(
                v <= max_value for v in vals) else ([], [])
        ax.plot(dims, vals, marker="o", linewidth=linewidth, markersize=markersize, label=label,
                **(styles or {}).get(label, {}))
    ax.set_xlabel("Subspace dimension")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(True)
    ax.locator_params(axis="x", nbins=10)
    if len(curves) > 1:
        ax.legend(fontsize=legend_fontsize)
    fig.tight_layout()
    return fig


def plot_nested_ipt(ipt, threshold=0.1, figsize=(8, 5)):
    """TAC Van der Pol 'invariance analysis' figure: IPT of the nested pruned subspaces below a threshold."""
    dims = [d for d, v in ipt.items() if v <= threshold]
    vals = [ipt[d] for d in dims]
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(dims, vals, marker="o", color="blue", markersize=10, linewidth=3, label="Invariance Proximity")
    ticks = []
    for d in sorted(set(int(d) for d in dims)):
        if not ticks or abs(d - ticks[-1]) >= 2:
            ticks.append(d)
    ax.set_xticks(ticks)
    yt = sorted(set(round(v, 3) for v in vals))[::3]
    ax.set_yticks(yt, labels=[str(y) for y in yt])
    ax.tick_params(labelsize=12)
    ax.set_xlabel("Subspace Dimension", fontsize=14)
    ax.set_ylabel("IPT", fontsize=14)
    ax.grid(True, which="major")
    fig.tight_layout()
    return fig


def plot_time_series(t, series, ylabel=None, logy=False, ylim=None, figsize=(6, 5), styles=METHOD_STYLES):
    """One figure with label -> (T,) curves over time (trajectory components or errors)."""
    fig, ax = plt.subplots(figsize=figsize)
    for label, y in series.items():
        ax.plot(t, y, label=label, **styles.get(label, {}))
    if logy:
        ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Time (s)", fontsize=14)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=14)
    ax.grid(True)
    ax.legend(fontsize=12)
    fig.tight_layout()
    return fig


def plot_residuals_vs_D(D_values, res_V, res_KV, figsize=(6, 5)):
    """Kernel paper Fig. 1 (left): orthonormality residuals of the Nystrom bases vs D."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(D_values, res_V, marker="o", label="Residual V", color="#1f77b4")
    ax.plot(D_values, res_KV, marker="s", label="Residual KV", color="#ff7f0e")
    ax.set_xlabel("Number of Nystrom Features ($D$)")
    ax.set_ylabel("Subspace Residual Norm")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.5)
    fig.tight_layout()
    return fig


def plot_exact_vs_approx_ipt(exact, approx_by_D, figsize=(6, 5)):
    """Kernel paper Fig. 1 (right): true IPT along exact and approximate Kernel-SPV."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot([int(k) for k in exact], list(exact.values()), color="black", label="Exact SPV", zorder=10)
    for D, curve in approx_by_D.items():
        ax.plot([int(k) for k in curve], list(curve.values()), linestyle="--", label=f"Approx SPV ($D={D}$)")
    ax.set_xlabel("Subspace Dimension")
    ax.set_ylabel(r"$\sin \theta_{max}$")
    ax.legend()
    ax.grid(True, ls="--", alpha=0.5)
    fig.tight_layout()
    return fig


def plot_timing_bars(labels, times, highlight_first=True, figsize=(6, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    colors = (["#d62728"] if highlight_first else []) + ["#1f77b4"] * (len(times) - int(highlight_first))
    bars = ax.bar(labels, times, color=colors, edgecolor="black", zorder=3)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.01, f"{b.get_height():.2f}s",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Computation Time (seconds)")
    ax.grid(True, axis="y", ls="--", alpha=0.5, zorder=0)
    fig.tight_layout()
    return fig


def plot_error_contours(x_grid, v_grid, errors, shared_scale=True, colorbar_labelsize=16, figsize=(8, 6)):
    """
    Kernel paper Fig. 2: one contour figure per error array (reshaped to the grid), all on a shared
    color scale. Returns a list of figures.
    """
    vmin = min(np.min(e) for e in errors) if shared_scale else None
    vmax = max(np.max(e) for e in errors) if shared_scale else None
    figs = []
    for e in errors:
        vals = np.asarray(e).reshape(x_grid.shape)
        lo, hi = (vmin, vmax) if shared_scale else (vals.min(), vals.max())
        fig, ax = plt.subplots(figsize=figsize)
        cs = ax.contourf(x_grid, v_grid, vals, levels=np.linspace(lo, hi, 100), cmap="jet", vmin=lo, vmax=hi)
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        cbar = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04, aspect=15)
        cbar.set_ticks(np.linspace(lo, hi, 5))
        cbar.ax.tick_params(labelsize=colorbar_labelsize)
        fig.tight_layout()
        figs.append(fig)
    return figs


def plot_phase_portrait(system, num_per_dim=20, arrow_length=0.25, trajectories=None, figsize=(6, 6)):
    """Normalized direction field of a 2D map with optional (T, n) trajectories overlaid."""
    pts, _ = system.grid(num_per_dim)
    d = system.state_update(pts) - pts
    d = arrow_length * d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    fig, ax = plt.subplots(figsize=figsize)
    ax.quiver(pts[:, 0], pts[:, 1], d[:, 0], d[:, 1], angles="xy", scale_units="xy", scale=1,
              width=0.003, pivot="mid")
    for tr in trajectories or []:
        ax.plot(tr[:, 0], tr[:, 1], linewidth=1.5)
        ax.plot(tr[0, 0], tr[0, 1], "o", markersize=4)
    ax.set_xlim(*system.X[0])
    ax.set_ylim(*system.X[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    fig.tight_layout()
    return fig
