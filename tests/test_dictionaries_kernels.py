"""Phase 2: kpruning.dictionaries / kpruning.kernels vs. original basis_functions.py and kernel_functions.py."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from kpruning import dictionaries as D
from kpruning.kernels import Kernel, NystromApproximation, RandomFourierFeatures

RNG = np.random.default_rng(0)
X2 = RNG.uniform(-2, 2, size=(300, 2))
W_RAND = RNG.standard_normal((28, 5))


def test_polynomial(orig_mpv):
    o, n = orig_mpv.basis.PolynomialBasis(n=2, d=6), D.Polynomial(2, 6)
    assert n.s == o.s == 28
    np.testing.assert_array_equal(n.evaluate(X2), o.evaluate(X2))
    np.testing.assert_array_equal(n.evaluate(X2, W_RAND), o.evaluate(X2, W_RAND))


def test_legendre(orig_mpv):
    o, n = orig_mpv.basis.LegendreBasis(n=2, d=4), D.Legendre(2, 4)
    assert n.s == o.s
    np.testing.assert_array_equal(n.evaluate(X2 / 2), o.evaluate(X2 / 2))


def test_fourier(orig_mpv):
    o, n = orig_mpv.basis.FourierBasis(n=2, d=2), D.Fourier(2, 2)
    assert n.s == o.s
    np.testing.assert_array_equal(n.evaluate(X2), o.evaluate(X2))


def test_gaussian_rbf_grid(orig_mpv):
    box = np.array([[0, 2], [0, 2]])
    o = orig_mpv.basis.RadialBasis(n=2, d=7, gamma=10.0, X_region=box)
    n = D.GaussianRBF(n=2, d=7, gamma=10.0, box=box)
    np.testing.assert_array_equal(n.centers, o.centers)
    np.testing.assert_array_equal(n.evaluate(X2), o.evaluate(X2))


def test_gaussian_rbf_kmeans(orig_mpv):
    o, _ = orig_mpv.basis.RadialBasis.from_kmeans(X2, n_centers=8, random_state=0)
    n, _ = D.GaussianRBF.from_kmeans(X2, n_centers=8, random_state=0)
    np.testing.assert_allclose(n.centers, o.centers)
    np.testing.assert_allclose(n.gammas, o.gammas)
    np.testing.assert_allclose(n.evaluate(X2), o.evaluate(X2))


def test_tps_imq_centered_poly(orig_mpv):
    C = RNG.uniform(-2, 2, size=(6, 2))
    np.testing.assert_array_equal(D.ThinPlateSpline(C).evaluate(X2),
                                  orig_mpv.basis.ThinPlateSpline(2, C).evaluate(X2))
    np.testing.assert_array_equal(D.InverseMultiquadric(C, c=0.7).evaluate(X2),
                                  orig_mpv.basis.InverseMultiquadric(2, C, c=0.7).evaluate(X2))
    np.testing.assert_array_equal(D.CenteredPolynomial(C, 2).evaluate(X2),
                                  orig_mpv.basis.CenteredPolynomialBasis(C, 2).evaluate(X2))


def test_combined(orig_mpv):
    box = np.array([[0, 2], [0, 2]])
    o = orig_mpv.basis.CombinedDictionary(orig_mpv.basis.LegendreBasis(2, 4),
                                          orig_mpv.basis.RadialBasis(n=2, d=5, gamma=10.0, X_region=box))
    n = D.Combined(D.Legendre(2, 4), D.GaussianRBF(n=2, d=5, gamma=10.0, box=box))
    assert n.s == o.s
    np.testing.assert_array_equal(n.evaluate(X2), o.evaluate(X2))


@pytest.mark.parametrize("k", [1, 2])
def test_all_wendland_variants_agree(k, orig_mpv, orig_kernel):
    """Original WendlandBasis, kernel-code evaluate_Wendland, notebook WendlandKernel and KernelSections."""
    centers = RNG.uniform(-4, 4, size=(40, 2))
    delta, factor = 0.5, 18.0
    params = {"k_smoothness": k, "support_factor": factor, "delta": delta}
    new = D.KernelSections(Kernel("wendland", params), centers).evaluate(X2)

    basis = orig_mpv.basis.WendlandBasis(k_smoothness=k, support_factor=factor, delta=delta, X_data=centers)
    np.testing.assert_array_equal(new, basis.evaluate(X2))
    np.testing.assert_array_equal(new, orig_kernel.kernels.Kernel("wendland", params).evaluate(X2, centers))

    # Copy of the WendlandKernel class defined in van_der_pol.ipynb (cell 15), used for the TAC VdP figure.
    r = cdist(X2, centers) / (factor * delta)
    nb = np.zeros_like(r)
    m = r < 1.0
    nb[m] = (1 - r[m]) ** 4 * (4 * r[m] + 1) if k == 1 else (1 - r[m]) ** 6 * (35 * r[m] ** 2 + 18 * r[m] + 3)
    np.testing.assert_array_equal(new, nb)


@pytest.mark.parametrize("name,params", [("gaussian", {"variance": 1.3, "lengthscale": 0.5}),
                                         ("laplacian", {"variance": 1.0, "lengthscale": 0.8})])
def test_kernels_and_fourier_transforms(name, params, orig_kernel):
    o, n = orig_kernel.kernels.Kernel(name, params), Kernel(name, params)
    Y = RNG.uniform(-2, 2, size=(50, 2))
    np.testing.assert_array_equal(n.evaluate(X2, Y), o.evaluate(X2, Y))
    om = RNG.standard_normal((20, 2))
    np.testing.assert_allclose(n.fourier_transform(om, 2), o.fourier_transform(om, 2))


def test_nystrom_matches_original(orig_kernel):
    params = {"k_smoothness": 2, "support_factor": 2.0, "delta": 0.5}
    o = orig_kernel.kernels.NystromApproximation(orig_kernel.kernels.Kernel("wendland", params),
                                                 n_components=120, random_state=42)
    n = NystromApproximation(Kernel("wendland", params), n_components=120, random_state=42)
    o.fit(X2)
    n.fit(X2)
    np.testing.assert_array_equal(n.components_, o.components_)
    np.testing.assert_allclose(n.transform(X2), o.transform(X2), rtol=1e-12, atol=1e-12)


def test_nystrom_full_rank_reproduces_kernel():
    k = Kernel("gaussian", {"lengthscale": 1.0})
    Z = NystromApproximation(k, n_components=60, random_state=0).fit(X2[:60]).transform(X2[:60])
    np.testing.assert_allclose(Z @ Z.T, k.evaluate(X2[:60], X2[:60]), atol=1e-8)


def test_rff_matches_original(orig_kernel):
    params = {"variance": 1.0, "lengthscale": 0.7}
    o = orig_kernel.kernels.RandomFourierFeatures(orig_kernel.kernels.Kernel("gaussian", params), 64)
    n = RandomFourierFeatures(Kernel("gaussian", params), 64)
    np.random.seed(1)
    o.fit(2, orthogonal=True)
    np.random.seed(1)
    n.fit(2, orthogonal=True)
    np.testing.assert_array_equal(n.transform(X2), o.transform(X2))
