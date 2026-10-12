"""Phase 1: kpruning.systems vs. the two original dynamical_systems.py forks."""
import numpy as np
import pytest

from kpruning.systems import SYSTEMS, System

# new name -> (original codebase, original name)
MAPPING = {
    "sys1": ("mpv", "sys1"),
    "van_der_pol": ("mpv", "van-der-pol"),
    "duffing_damped": ("mpv", "duffing_eqn"),
    "duffing_undamped": ("kernel", "duffing_eqn"),
    "lorenz": ("mpv", "Lorenz_system"),
    "linear_system": ("mpv", "linear_system"),
    "inverted_pendulum": ("mpv", "inverted_pendulum"),
    "bistable": ("mpv", "bistable"),
    "yeast_glycolysis": ("mpv", "yeast_glycolysis"),
}


def _orig(orig_mpv, orig_kernel, which, name):
    mod = orig_mpv.systems if which == "mpv" else orig_kernel.systems
    return mod.systems(name=name)


def test_all_systems_mapped():
    assert set(MAPPING) == set(SYSTEMS)


@pytest.mark.parametrize("name", list(MAPPING))
def test_state_update_matches_original(name, orig_mpv, orig_kernel):
    which, orig_name = MAPPING[name]
    orig, new = _orig(orig_mpv, orig_kernel, which, orig_name), System(name)
    assert new.n == orig.n
    np.testing.assert_array_equal(new.X, orig.X)
    rng = np.random.default_rng(0)
    X = rng.uniform(new.X[:, 0], new.X[:, 1], size=(200, new.n))
    np.testing.assert_allclose(new.state_update(X), orig.state_update(X), rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("name", ["sys1", "van_der_pol", "duffing_damped"])
def test_gather_traj_data_reproduces_original(name, orig_mpv, orig_kernel):
    which, orig_name = MAPPING[name]
    orig, new = _orig(orig_mpv, orig_kernel, which, orig_name), System(name)
    np.random.seed(42)
    Xo, Yo = orig.gather_traj_data(num_traj=7, traj_length=30)
    np.random.seed(42)
    Xn, Yn = new.gather_traj_data(num_traj=7, traj_length=30)
    np.testing.assert_array_equal(Xn, Xo)
    np.testing.assert_array_equal(Yn, Yo)


def test_gather_data_reproduces_kernel_original(orig_kernel):
    orig, new = orig_kernel.systems.systems(name="duffing_eqn"), System("duffing_undamped")
    np.random.seed(3)
    Xo, Yo = orig.gather_data(num_samples=500)
    np.random.seed(3)
    Xn, Yn = new.gather_data(num_samples=500)
    np.testing.assert_array_equal(Xn, Xo)
    np.testing.assert_array_equal(Yn, Yo)


def test_simulate_matches_both_forks(orig_mpv, orig_kernel):
    X0 = np.random.default_rng(1).uniform(-2, 2, size=(5, 2))
    new = System("duffing_undamped").simulate(X0, 50)                          # (T, N, n)
    kern = orig_kernel.systems.systems(name="duffing_eqn").simulate_trajectory_true_multiple(X0, 50)
    np.testing.assert_array_equal(new, kern)                                    # kernel fork: (T, N, n)
    mpv_new = System("duffing_damped").simulate(X0, 50)
    mpv = orig_mpv.systems.systems(name="duffing_eqn").simulate_trajectory_true_multiple(X0, 50)
    np.testing.assert_array_equal(mpv_new, mpv.transpose(1, 0, 2))             # MPV fork: (N, T, n)
    single = orig_mpv.systems.systems(name="duffing_eqn").simulate_trajectory_true(X0[0], 50)
    np.testing.assert_array_equal(System("duffing_damped").simulate(X0[0], 50), single)


def test_seeded_rng_is_reproducible():
    s = System("sys1")
    a = s.gather_traj_data(3, 10, rng=np.random.default_rng(5))
    b = s.gather_traj_data(3, 10, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a[0], b[0])
