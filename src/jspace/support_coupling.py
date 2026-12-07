"""Sharp bounds for agreement on two sets, each specified by two endpoints."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def implied_status(values):
    """Index of Yes, No or Unknown for four concrete endpoints in AABB order."""
    a, b = set(values[:2]), set(values[2:])
    if a == b and len(a) == 1:
        return 0
    return 1 if a.isdisjoint(b) else 2


def marginal_floors(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid resolved mass")
    totals = values.sum(axis=-1, keepdims=True)
    if np.any(totals > 1.00001):
        raise ValueError("Resolved probability exceeds the numerical tolerance")
    # Only remove excess from floating-point summation. All positive slack is free.
    return values / np.maximum(1, totals)


@lru_cache(maxsize=5)
def _transport(n):
    if n < 1:
        raise ValueError("An endpoint needs at least one possible label")
    parts = [
        p
        for p in product(range(min(n, 4)), repeat=4)
        if p[0] == 0 and all(p[i] <= 1 + max(p[:i]) for i in range(1, 4))
    ]
    count = len(parts)
    eq = [{i: 1 for i in range(count)}]
    ub = [{} for _ in range(4 * n + 3)]
    by_status = [dict() for _ in range(3)]
    start = count
    for part_id, part in enumerate(parts):
        by_status[implied_status(part)][part_id] = -1
        groups = max(part) + 1
        assignment = np.arange(start, start + groups * n).reshape(groups, n)
        start += groups * n
        for row in assignment:
            eq.append({part_id: -1, **{i: 1 for i in row}})
        for col in assignment.T:
            ub.append({part_id: -1, **{i: 1 for i in col}})
        for role, group in enumerate(part):
            for label, idx in enumerate(assignment[group]):
                ub[role * n + label][idx] = -1

    # Couple each implied status to a completed observed verdict.
    joint = np.arange(start, start + 9).reshape(3, 3)
    for s in range(3):
        eq.append({**by_status[s], **{i: 1 for i in joint[s]}})
        ub[4 * n + s] = {i: -1 for i in joint[:, s]}
    size = start + 9

    def matrix(rows):
        rr, cc, vv = [], [], []
        for r, row in enumerate(rows):
            for c, v in row.items():
                rr.append(r)
                cc.append(c)
                vv.append(v)
        return csr_matrix((vv, (rr, cc)), shape=(len(rows), size))

    objective = np.zeros(size)
    objective[joint[~np.eye(3, dtype=bool)]] = 1
    return matrix(eq), matrix(ub), objective


def support_bounds(ends, verdict):
    """Obtain the minimum and maximum violation over all compatible couplings."""
    ends, verdict = marginal_floors(ends), marginal_floors(verdict)
    if ends.ndim != 2 or ends.shape[0] != 4 or verdict.shape != (3,):
        raise ValueError("Expected four endpoint marginals and one three-status verdict")
    eq, ub, objective = _transport(ends.shape[1])
    equal = np.zeros(eq.shape[0])
    equal[0] = 1
    upper = np.zeros(ub.shape[0])
    floors = np.r_[ends.ravel(), verdict]
    upper[: len(floors)] = -floors
    extrema = []
    retries = 0
    for sign in (1, -1):
        for presolve in (True, False):
            fit = linprog(
                sign * objective,
                A_eq=eq,
                b_eq=equal,
                A_ub=ub,
                b_ub=upper,
                method="highs",
                options={
                    "presolve": presolve,
                    "primal_feasibility_tolerance": 1e-8,
                    "dual_feasibility_tolerance": 1e-8,
                },
            )
            # Inspect residuals as well as the optimizer's status on sparse constraints.
            if (
                fit.success
                and np.max(abs(eq @ fit.x - equal)) <= 1e-6
                and np.max(ub @ fit.x - upper) <= 1e-6
                and min(fit.x) >= -1e-6
            ):
                break
            retries += 1
        else:
            raise ValueError(f"Could not solve agreement coupling: {fit.message}")
        extrema.append(float(np.clip(sign * fit.fun, 0, 1)))
    if extrema[1] + 1e-6 < extrema[0]:
        raise ValueError("Inverted extrema")
    return *extrema, retries
