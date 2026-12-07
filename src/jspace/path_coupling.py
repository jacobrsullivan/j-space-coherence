"""Sharp maximum mass on disjoint legal paths with partially specified marginals."""

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog


@lru_cache(maxsize=16)
def _constraints(roles: int, width: int) -> np.ndarray:
    # Columns contain first the legal masses, then excess above each marginal floor.
    n = roles * width
    m = np.zeros((n + roles + 1, width + n))
    m[:n, :width] = np.tile(np.eye(width), (roles, 1))
    m[:n, width:] = -np.eye(n)
    m[n:-1, width:] = np.repeat(np.eye(roles), width, axis=1)
    m[-1, :width] = 1
    return m


def minimum_path_conflict(floors, eligible):
    """Each column identifies the same path across roles; non-path mass is free."""
    p = np.asarray(floors, dtype=float)
    allowed = np.asarray(eligible, dtype=bool)
    if p.ndim != 2 or p.shape[0] < 1 or allowed.shape != (p.shape[1],):
        raise ValueError("Expected a role-by-path array and one eligibility bit per path")
    if not np.isfinite(p).all() or (p < 0).any() or (p.sum(axis=1) > 1 + 1e-10).any():
        raise ValueError("Invalid marginal floor probabilities")
    if not allowed.any():
        return 1.0
    roles, width = p.shape
    mat = _constraints(roles, width)
    rhs = np.r_[p.ravel(), np.maximum(0.0, 1.0 - p.sum(axis=1)), 1.0]
    loss = np.r_[-np.ones(width), np.zeros(p.size)]
    bounds = [(0, int(a)) for a in allowed] + [(0, None)] * p.size
    result = linprog(
        loss,
        A_ub=mat,
        b_ub=rhs,
        bounds=bounds,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Legal path LP failed: {result.message}")
    x = result.x[:width]
    assert max(abs(x[~allowed]), default=0) < 1e-8 and x.min() >= -1e-8
    assert np.all(np.maximum(p, x).sum(axis=1) <= 1 + 1e-8)
    assert -1e-8 <= 1 + result.fun <= 1 + 1e-8
    return float(np.clip(1 + result.fun, 0, 1))
