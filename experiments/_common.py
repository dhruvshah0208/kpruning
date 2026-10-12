"""Shared helpers for the paper experiments: output folders, JSON I/O and a run/plot CLI."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def out_dir(name):
    d = ROOT / "outputs" / name
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def save_json(obj, path):
    Path(path).write_text(json.dumps(_jsonable(obj), indent=1))


def load_json(path):
    return json.loads(Path(path).read_text())


def int_keys(d):
    """JSON turns dict keys into strings; restore integer subspace dimensions."""
    return {int(k): v for k, v in d.items()}


def cli(run, plot, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("stage", nargs="?", default="all", choices=["run", "plot", "all"])
    p.add_argument("--quick", action="store_true", help="small problem sizes (smoke test)")
    a = p.parse_args()
    if a.stage in ("run", "all"):
        run(quick=a.quick)
    if a.stage in ("plot", "all"):
        plot(quick=a.quick)
