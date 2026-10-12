"""Build the optional DLAED9 Cython extension (falls back to NumPy if it cannot be built)."""
from setuptools import setup

ext_modules = []
try:
    import numpy as np
    from Cython.Build import cythonize
    from setuptools import Extension

    ext_modules = cythonize(
        [Extension("kpruning.geometry._dlaed9", ["src/kpruning/geometry/_dlaed9.pyx"],
                   include_dirs=[np.get_include()])],
        language_level="3",
    )
except Exception as exc:  # pragma: no cover
    print(f"[kpruning] DLAED9 extension not built ({exc}); using NumPy fallback.")

setup(ext_modules=ext_modules)
