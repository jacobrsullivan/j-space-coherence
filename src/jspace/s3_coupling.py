"""Sharp incompatibility for two item projections, two zone reads and one binary verdict."""

from functools import cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack


@cache
def atoms(sizes):
    assignments = np.indices(sizes).reshape(len(sizes), -1)
    n = assignments.shape[1]
    offsets = np.cumsum([0, *sizes[:-1]])
    rows = (assignments + offsets[:, None]).ravel()
    cols = np.tile(np.arange(n), len(sizes))
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(sum(sizes), n)).tocsr()
    return assignments, matrix, csr_matrix(np.ones((1, n)))


def optimize(cost, lower, matrix, total):
    for presolve in (True, False):
        result = linprog(
            cost,
            A_ub=-matrix,
            b_ub=-lower,
            A_eq=total,
            b_eq=[1.0],
            bounds=(0.0, None),
            method="highs",
            options={"presolve": presolve},
        )
        if result.success:
            return float(result.fun)
    raise ValueError(result.message)


def interval(floors, event):
    sizes = tuple(len(p) for p in floors)
    _, matrix, total = atoms(sizes)
    p = np.concatenate(floors)
    if any(np.sum(x) > 1 + 1e-9 for x in floors) or (p < 0).any() or not np.isfinite(p).all():
        raise ValueError("Invalid marginal probability floor")
    cost = event.astype(float)
    low = optimize(cost, p, matrix, total)
    high = -optimize(-cost, p, matrix, total)
    assert -2e-7 <= low <= high + 2e-7 and high <= 1 + 2e-7
    return max(0.0, low), min(1.0, high)


def event_capacity(floors, event):
    """Independent LP for the maximum mass supported on the selected atoms."""
    sizes = tuple(len(p) for p in floors)
    _, matrix, total = atoms(sizes)
    if not event.any():
        return 0.0
    sub = matrix[:, event]
    width = sub.shape[1]
    # After placing event mass y, each marginal can spend its remaining 1-sum(y)
    # on every deficit between its floors and the mass already assigned to that label.
    block = coo_matrix(
        (np.ones(sum(sizes)), (np.repeat(np.arange(len(sizes)), sizes), np.arange(sum(sizes)))),
        shape=(len(sizes), sum(sizes)),
    ).tocsr()
    left = vstack([total[:, event]] * len(sizes))
    mat = vstack([hstack([-sub, -eye(sum(sizes))]), hstack([left, block])], format="csr")
    rhs = np.r_[-np.concatenate(floors), np.ones(len(sizes))]
    result = linprog(
        np.r_[-np.ones(width), np.zeros(sum(sizes))],
        A_ub=mat,
        b_ub=rhs,
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success:
        raise ValueError(result.message)
    return -float(result.fun)


@cache
def events(n, active):
    a, b, z, w, y = atoms((n, n, n, n, 2))[0]
    first = (a != z) | (z >= active)
    second = (b != w) | (w >= active)
    verdict = (z >= active) | (w >= active) | ((z == w) != (y == 0))
    x1, x2 = atoms((n, n))[0]
    left, right, v = atoms((n, n, 2))[0]
    single = (x1 != x2) | (x2 >= active)
    agreement = (left >= active) | (right >= active) | ((left == right) != (v == 0))
    return first | second | verdict, single, agreement


def bounds(floors, active, *, verify=False):
    a, b, z, w, v = floors
    n = len(a)
    assert all(len(x) == n for x in [b, z, w]) and len(v) == 2
    global_event, single, agreement = events(n, active)
    lo, hi = interval(floors, global_event)
    locals_ = [interval(x, single)[0] for x in ((a, z), (b, w))]
    locals_.append(interval((z, w, v), agreement)[0])
    items = interval((a, b, v), agreement)
    assert lo + 3e-7 >= max(*locals_, items[0])
    if verify:
        alternative = (
            1 - event_capacity(floors, ~global_event),
            event_capacity(floors, global_event),
        )
        np.testing.assert_allclose([lo, hi], alternative, rtol=0, atol=3e-7)
    return dict(
        lower=lo,
        upper=hi,
        local_first=locals_[0],
        local_second=locals_[1],
        local_agreement=locals_[2],
        tightening=lo - max(locals_),
        items_lower=items[0],
        items_upper=items[1],
    )
