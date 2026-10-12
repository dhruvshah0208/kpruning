# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""
LAPACK DLAED9 (secular-equation eigen-update of a diagonal matrix plus a rank-one term),
called through SciPy's Cython LAPACK bindings, so no separate BLAS/LAPACK linking is needed.
Port of the original src/LAPACK/rank1_dlaed9.pyx.
"""
import numpy as np
cimport numpy as cnp
from scipy.linalg.cython_lapack cimport dlaed9

cnp.import_array()


def secular_update_eigsystem(object d, object z, double rho):
    """
    Eigenpairs of diag(d) + rho z z^T for ascending d and rho > 0.

    Returns (d_new ascending, S) where the columns of S are the eigenvectors in the basis
    in which the base matrix is diagonal.
    """
    cdef cnp.ndarray[cnp.float64_t, ndim=1] d_in = np.ascontiguousarray(d, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] z_in = np.ascontiguousarray(z, dtype=np.float64).ravel()
    cdef Py_ssize_t n = d_in.shape[0]
    if z_in.shape[0] != n:
        raise ValueError("d and z must have the same length.")
    if n == 0:
        return np.empty(0), np.empty((0, 0))
    if rho <= 0.0:
        raise ValueError("rho must be > 0 for DLAED9.")

    # Normalize z and fold its norm into rho.
    cdef double zn = np.linalg.norm(z_in)
    if zn == 0.0:
        return d_in.copy(), np.eye(n)
    cdef double RHO = rho * zn * zn
    z_in = z_in / zn

    # DLAED9 needs strictly increasing poles: nudge ties.
    cdef cnp.ndarray[cnp.float64_t, ndim=1] dlamda = d_in.copy()
    cdef Py_ssize_t i
    for i in range(n - 1):
        if not (dlamda[i] < dlamda[i + 1]):
            dlamda[i + 1] = np.nextafter(dlamda[i], np.inf)

    cdef cnp.ndarray[cnp.float64_t, ndim=1] dnew = np.empty(n)
    cdef cnp.ndarray[cnp.float64_t, ndim=2, mode="fortran"] Qwrk = np.empty((n, n), order="F")
    cdef cnp.ndarray[cnp.float64_t, ndim=1] W = z_in.copy()
    cdef cnp.ndarray[cnp.float64_t, ndim=2, mode="fortran"] S = np.empty((n, n), order="F")
    cdef int N = <int> n, K = <int> n, KSTART = 1, KSTOP = <int> n, LDQ = <int> n, LDS = <int> n
    cdef int info = 0

    with nogil:
        dlaed9(&K, &KSTART, &KSTOP, &N, &dnew[0], &Qwrk[0, 0], &LDQ,
               &RHO, &dlamda[0], &W[0], &S[0, 0], &LDS, &info)
    if info != 0:
        raise ValueError(f"DLAED9 failed, INFO={info}")
    return dnew, S
