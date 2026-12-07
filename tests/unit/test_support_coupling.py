"""Check the compact matching LP against enumeration of every endpoint and answer."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from jspace.support_coupling import implied_status, marginal_floors, support_bounds


def exhaustive(ends: np.ndarray, verdict: np.ndarray) -> list[float]:
    n = ends.shape[1]
    atoms = np.asarray([(*x, v) for x in product(range(n), repeat=4) for v in range(3)])
    columns = [(atoms[:, r] == word).astype(float) for r in range(4) for word in range(n)]
    columns.extend((atoms[:, 4] == v).astype(float) for v in range(3))
    cost = []
    for a, b, c, d, v in atoms:
        if a == b == c == d:
            expected = 0
        elif a != c and a != d and b != c and b != d:
            expected = 1
        else:
            expected = 2
        cost.append(float(v != expected))
    bounds = []
    for sign in (1, -1):
        result = linprog(
            sign * np.array(cost),
            A_ub=-np.array(columns),
            b_ub=-np.r_[ends.ravel(), verdict],
            A_eq=np.ones((1, len(atoms))),
            b_eq=[1],
            method="highs",
        )
        assert result.success
        bounds.append(float(sign * result.fun))
    return bounds


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_flows_match_explicit_joint(n: int) -> None:
    rng = np.random.default_rng(7 + n)
    for slack in [False, True]:
        for _ in range(5):
            ends = rng.dirichlet(np.full(n, 0.4), 4)
            verdict = rng.dirichlet([0.5] * 3)
            if slack:
                ends *= rng.uniform(0.7, 1, (4, 1))
                verdict *= 0.86
            assert np.allclose(
                support_bounds(ends, verdict)[:2], exhaustive(ends, verdict), atol=1e-7
            )


def test_corrected_verdict_slack_and_distinct_truth_conditions() -> None:
    ends = np.zeros((4, 16))
    ends[:, 5] = 1
    probs = np.array([[0.6, 0, 0], [0.6, 0.25, 0], [0, 0, 1]])
    expected_lower = np.array([0.0, 0.25, 1.0])
    for v, lo in zip(probs, expected_lower, strict=True):
        assert np.allclose(support_bounds(ends, v)[:2], [lo, 1 - v[0]])
    assert support_bounds(ends * 0, probs[0] * 0)[:2] == (0, 1)
    for seq, expected in [([3, 3, 3, 3], 0), ([3, 3, 4, 5], 1), ([3, 3, 3, 5], 2)]:
        assert implied_status(seq) == expected
    assert marginal_floors([0.59, 0.4]).sum() == pytest.approx(0.99)
    assert marginal_floors([0.6, 0.4000005]).sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        marginal_floors([0.6, 0.401])
