"""
Subspace pruning via principal vectors (TAC Algorithms SPV, MPV and MPV-SPV; kernel paper
Kernel-SPV / Approximate Kernel-SPV). One loop serves every geometry backend:

    for eps in (*coarse, epsilon):            # coarse stages are MPV (batch) stages
        while sin(theta_max) > eps:
            drop 1 principal vector (SPV) or all with sin(theta) > eps (MPV)

    spv(b, eps)                    single-vector pruning
    mpv(b, eps)                    batch pruning at the final tolerance
    mpv_spv(b, eps, coarse=[0.1])  hybrid: MPV down to each coarse tolerance, then SPV
"""
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PruningResult:
    """
    steps    : visited (dim, ipt) pairs in order (ipt = sin theta_max of the subspace at that dim)
    coeffs   : dim -> (s0, dim) coefficients of the principal-vector basis w.r.t. the initial basis
               (for record dims only with store="records", for every visited dim with store="all")
    """
    steps: list = field(default_factory=list)
    coeffs: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)

    @property
    def ipt(self):
        """dim -> IPT for every visited dimension."""
        return {d: v for d, v in self.steps}

    def records(self):
        """
        Monotone 'record' curve dim -> IPT: dimensions whose IPT is <= every earlier IPT (and < 1).
        Identical to the original ``sin_decreasing`` output of the MPV-SPV codebase.
        """
        out, running_min = {}, 1.0
        for d, v in self.steps:
            if v <= running_min:
                if v < 1.0:
                    out[d] = v
                running_min = v
        return out

    @property
    def final_dim(self):
        """Dimension of the best (last record) subspace, as returned by the original code."""
        return list(self.records())[-1]

    @property
    def final_coeffs(self):
        return self.coeffs[self.final_dim]


def prune(backend, epsilon, coarse=(), batch_final=False, min_dim=1, store="records", max_steps=None,
          callback=None):
    """
    Iteratively prune ``backend`` until sin(theta_max) <= epsilon.

    coarse      : tolerances of preliminary MPV (batch) stages, e.g. [0.1] for MPV-SPV
    batch_final : drop all violating vectors at the final tolerance too (MPV) instead of one (SPV)
    min_dim     : never prune below this dimension
    store       : "records" keeps coefficients only for record dims; "all" for every visited dim
    max_steps   : optional cap on the number of pruning steps
    callback    : optional f(dim, ipt, backend), called whenever a new record (lowest IPT so far)
                  is reached, e.g. to evaluate metrics on ``backend.basis`` without storing it
    """
    assert store in ("records", "all")
    t0 = time.time()
    result = PruningResult()
    running_min, n_steps = np.inf, 0
    stages = [(eps, True) for eps in coarse] + [(epsilon, batch_final)]

    def record(dim, ipt):
        nonlocal running_min
        if result.steps and result.steps[-1][0] == dim:
            return
        result.steps.append((dim, ipt))
        if store == "all" or ipt <= running_min:
            result.coeffs[dim] = backend.coeffs.copy()
        if callback is not None and ipt <= running_min and ipt < 1.0:
            callback(dim, ipt, backend)
        running_min = min(running_min, ipt)

    for eps, batch in stages:
        while True:
            sines = backend.sines()
            ipt = float(sines[-1])
            record(backend.dim, ipt)
            if ipt <= eps or backend.dim <= min_dim:
                break
            if max_steps is not None and n_steps >= max_steps:
                break
            k = int(np.sum(sines > eps)) if batch else 1
            if k == 0 or k >= backend.dim:
                k = 1
            backend.drop_last(min(k, backend.dim - min_dim))
            n_steps += 1

    if store == "records":
        keep = set(result.records())
        result.coeffs = {d: c for d, c in result.coeffs.items() if d in keep}
    result.timings = {"total": time.time() - t0,
                      "first_computation": getattr(backend, "time_first_computation", None)}
    return result


def spv(backend, epsilon, **kw):
    """Single-Principal-Vector pruning (TAC Algorithm SPV; equivalent to RFB-EDMD)."""
    return prune(backend, epsilon, **kw)


def mpv(backend, epsilon, **kw):
    """Multiple-Principal-Vector pruning (TAC Algorithm MPV)."""
    return prune(backend, epsilon, batch_final=True, **kw)


def mpv_spv(backend, epsilon, coarse=(0.1,), **kw):
    """Hybrid MPV-SPV pruning (TAC Algorithm MPV-SPV); ``coarse`` may hold several tolerances."""
    return prune(backend, epsilon, coarse=tuple(coarse), **kw)
