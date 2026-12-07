"""Sharp incompatibility for two observed first words and only the public set sizes."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from jspace.support_coupling import marginal_floors

STATUSES = ("Yes", "No", "Unknown")


@lru_cache(maxsize=32)
def completion_costs(words, sizes, ordered):
    """A literal completion is a singleton or a distinct second name in the same role."""
    if len(set(words)) != len(words) or not words or sizes not in ((1, 1), (1, 2), (2, 1)):
        raise ValueError("Expected a unique vocabulary and at most one two-valued route")

    def options(first, n):
        if n == 1:
            return [{first}]
        return [{first, end} for end in words if end != first and (not ordered or end > first)]

    lower = np.ones((len(words), len(words), 3))
    upper = np.ones_like(lower)
    for i, a in enumerate(words):
        for j, b in enumerate(words):
            possible = set()
            for left, right in product(options(a, sizes[0]), options(b, sizes[1])):
                possible.add(
                    "No"
                    if left.isdisjoint(right)
                    else "Yes"
                    if len(left) == len(right) == 1
                    else "Unknown"
                )
            if possible:
                lower[i, j] = [float(v not in possible) for v in STATUSES]
                upper[i, j] = [float(any(other != v for other in possible)) for v in STATUSES]
    lower.setflags(write=False)
    upper.setflags(write=False)
    return lower, upper


@lru_cache(maxsize=4)
def constraints(n):
    a, b, v = np.indices((n, n, 3)).reshape(3, -1)
    col = np.arange(len(a))
    matrix = csr_matrix(
        (np.full(3 * len(a), -1.0), (np.r_[a, n + b, 2 * n + v], np.tile(col, 3))),
        shape=(2 * n + 3, len(a)),
    )
    return matrix, csr_matrix(np.ones((1, len(a))))


def partial_bounds(first_a, first_b, verdict, words, sizes, ordered):
    n = len(words)
    if any(np.shape(p) != (n,) for p in (first_a, first_b)) or np.shape(verdict) != (3,):
        raise ValueError("Mismatched observed marginals")
    ub, eq = constraints(n)
    target = -np.concatenate([marginal_floors(p) for p in (first_a, first_b, verdict)])
    bounds = []
    for sign, cost in zip((1, -1), completion_costs(words, sizes, ordered), strict=True):
        for presolve in (True, False):
            ans = linprog(
                sign * cost.ravel(),
                A_ub=ub,
                b_ub=target,
                A_eq=eq,
                b_eq=[1],
                method="highs",
                options={
                    "presolve": presolve,
                    "primal_feasibility_tolerance": 1e-8,
                    "dual_feasibility_tolerance": 1e-8,
                },
            )
            if (
                ans.success
                and np.max(ub @ ans.x - target) <= 1e-6
                and abs(ans.x.sum() - 1) <= 1e-6
                and ans.x.min() >= -1e-6
            ):
                break
        else:
            raise ValueError("Unsolved partial-support LP: " + ans.message)
        bounds.append(float(np.clip(sign * ans.fun, 0, 1)))
    if bounds[0] > bounds[1] + 1e-6:
        raise ValueError("Inverted partial-support interval")
    return bounds
