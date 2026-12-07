"""Sharp pairwise violation bounds when unresolved probability can take any value."""

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron, vstack


@lru_cache(maxsize=8)
def _marginal_constraints(n, k):
    return -vstack((kron(eye(n), np.ones((1, k))), kron(np.ones((1, n)), eye(k))), format="csr")


def slack_bounds(p, mass_p, q, mass_q, valid):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if (
        valid.shape != (len(p), len(q))
        or not (0 <= mass_p <= 1 and 0 <= mass_q <= 1)
        or np.any(p < 0)
        or np.any(q < 0)
        or not np.isclose(p.sum(), 1)
        or not np.isclose(q.sum(), 1)
    ):
        raise ValueError("Invalid probability marginals, resolved mass or support")
    # Renormalize floating-point roundoff of the archived conditional probabilities only.
    lower = np.r_[mass_p * p / p.sum(), mass_q * q / q.sum()]
    objective = (~np.asarray(valid, dtype=bool)).flatten().astype(float)
    args = dict(
        A_ub=_marginal_constraints(len(p), len(q)),
        b_ub=-lower,
        A_eq=csr_matrix(np.ones((1, objective.size))),
        b_eq=[1.0],
        method="highs",
    )
    bounds = []
    for sign in (1, -1):
        result = linprog(sign * objective, **args)
        if not result.success:
            result = linprog(sign * objective, options={"presolve": False}, **args)
        if not result.success:
            raise ValueError(result.message)
        bounds.append(float(np.clip(sign * result.fun, 0, 1)))
    return tuple(bounds)
