"""Phase 6: smoke tests for kpruning.plotting (Agg backend; every function returns figures)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from kpruning import plotting as P
from kpruning.systems import System


def test_all_plot_functions(tmp_path):
    P.paper_style()
    curves = {"MPV_SPV": {30: 1e-1, 20: 1e-2, 10: 1e-3}, "SPV": {30: 2e-1, 15: 5e-3}}
    t = np.arange(50) * 0.025
    figs = [
        P.plot_dim_curves(curves, "IPT"),
        P.plot_dim_curves(curves, "Distance", max_value=0.05),
        P.plot_nested_ipt({40: 0.09, 30: 0.05, 20: 0.02, 12: 0.008, 5: 0.001}),
        P.plot_time_series(t, {"MPV-SPV EDMD": np.exp(-t), "Kernel EDMD": np.exp(t)}, logy=True),
        P.plot_residuals_vs_D([800, 1000], [1.0, 0.5], [2.0, 0.7]),
        P.plot_exact_vs_approx_ipt({10: 0.1, 5: 0.01}, {800: {10: 0.2, 5: 0.02}}),
        P.plot_timing_bars(["Exact", "D=800"], [3.0, 1.0]),
        P.plot_phase_portrait(System("van_der_pol"), num_per_dim=8,
                              trajectories=[System("van_der_pol").simulate(np.array([1.0, 0.0]), 50)]),
    ]
    xg, vg = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
    figs += P.plot_error_contours(xg, vg, [np.random.rand(100), np.random.rand(100)])
    assert all(isinstance(f, Figure) for f in figs)
    P.savefig(figs[0], tmp_path / "a" / "ipt.png")
    assert (tmp_path / "a" / "ipt.png").exists()
    plt.close("all")
