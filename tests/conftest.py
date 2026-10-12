import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).parent / "reference"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def orig_mpv():
    from load_originals import original_mpv
    return original_mpv()


@pytest.fixture(scope="session")
def orig_kernel():
    from load_originals import original_kernel
    return original_kernel()
