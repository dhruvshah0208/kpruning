"""
Read-only access to the two ORIGINAL codebases, used as references in tests.

Rules (see docs/IMPLEMENTATION_PLAN.md, section 0):
  * originals are imported by explicit path only, and we assert that every imported
    module really lives inside Pruning-Code-combined/ (macbook_env also has an editable
    install of a *different* MPV-SPV-pruning-code copy);
  * bytecode writing is disabled so no __pycache__ files are created inside originals;
  * nothing here ever writes to the original folders.
"""
import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True

COMBINED_ROOT = Path(__file__).resolve().parents[3]
MPV_ROOT = COMBINED_ROOT / "MPV-SPV-pruning-code"
KERNEL_ROOT = COMBINED_ROOT / "Kernel-MPV-SPV_v2"
ORIGINAL_ROOTS = (MPV_ROOT, KERNEL_ROOT)


def _check_inside(module, root):
    path = Path(module.__file__).resolve()
    assert root.resolve() in path.parents, f"{module.__name__} loaded from {path}, expected inside {root}"


def _import_from(root, names):
    root_str = str(root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    return [importlib.import_module(n) for n in names]


_cache = {}


def _torch_placeholder():
    """Both original dynamical_systems.py forks import torch at module level but only use it in the
    Deep-Koopman methods (out of scope); a placeholder module avoids a torch dependency."""
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        sys.modules["torch"] = ModuleType("torch")


def original_mpv():
    """Modules of MPV-SPV-pruning-code/src (pruning, utils, basis, systems, helpers)."""
    if "mpv" not in _cache:
        import matplotlib
        matplotlib.use("Agg")
        top = sys.modules.get("src")
        if top is not None and MPV_ROOT.resolve() not in Path(top.__file__ or ".").resolve().parents:
            for key in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
                del sys.modules[key]
        _torch_placeholder()
        names = ["src.utils", "src.pruning_algorithms", "src.basis_functions",
                 "src.dynamical_systems", "src.helper_functions"]
        mods = _import_from(MPV_ROOT, names)
        for m in mods:
            _check_inside(m, MPV_ROOT)
        utils, pruning, basis, systems, helpers = mods
        _cache["mpv"] = SimpleNamespace(utils=utils, pruning=pruning, basis=basis,
                                        systems=systems, helpers=helpers)
    return _cache["mpv"]


def original_kernel():
    """Modules of Kernel-MPV-SPV_v2/src/kernel_mpv_spv."""
    if "kernel" not in _cache:
        import matplotlib
        matplotlib.use("Agg")
        _torch_placeholder()
        names = ["kernel_mpv_spv.utils", "kernel_mpv_spv.kernel_functions",
                 "kernel_mpv_spv.kernel_EDMD", "kernel_mpv_spv.dynamical_systems"]
        mods = _import_from(KERNEL_ROOT / "src", names)
        for m in mods:
            _check_inside(m, KERNEL_ROOT)
        utils, kernels, kedmd, systems = mods
        _cache["kernel"] = SimpleNamespace(utils=utils, kernels=kernels, kedmd=kedmd, systems=systems)
    return _cache["kernel"]
