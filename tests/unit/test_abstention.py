import numpy as np
import pytest

from jspace.abstention import slack_bounds


def test_equality_frechet_and_missing_mass():
    p = np.array([0.8, 0.2])
    q = np.array([0.3, 0.7])
    valid = np.eye(2, dtype=bool)
    assert slack_bounds(p, 1, q, 1, valid) == pytest.approx((0.5, 0.9))
    # With b anchored at class zero and a free, both agreement and disagreement are feasible.
    assert slack_bounds(p, 0, [1, 0], 1, valid) == pytest.approx((0, 1))
    assert slack_bounds([1, 0], 1, [1, 0], 1, valid) == pytest.approx((0, 0))
    assert slack_bounds([1, 0], 1, [0, 1], 1, valid) == pytest.approx((1, 1))
    assert slack_bounds([0.5, 0.5], 1, [0.5, 0.5], 1, valid) == pytest.approx((0, 1))
    # A second coherent world can be wrong relative to the first world's grounded assignment.
    grounded = np.array([[True, False], [False, False]])
    assert slack_bounds([0, 1], 1, [0, 1], 1, valid) == pytest.approx((0, 0))
    assert slack_bounds([0, 1], 1, [0, 1], 1, grounded) == pytest.approx((1, 1))
    before = (1, 0)
    for mass in [1, 0.8, 0.2, 0]:
        lo, hi = slack_bounds(p, mass, q, mass, valid)
        assert lo <= before[0] + 1e-8 and hi >= before[1] - 1e-8
        before = lo, hi
