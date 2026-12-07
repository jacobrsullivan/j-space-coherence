import numpy as np
import pytest

from jspace.s3_coupling import bounds


def test_deterministic_table_and_verdict():
    first, second, invalid = np.eye(3)
    for verdict, violation in [([0, 1], 0), ([1, 0], 1)]:
        scores = bounds([first, second, first, second, verdict], 2, verify=True)
        assert (scores["lower"], scores["upper"]) == (violation, violation)
    for target in range(4):
        floors = [first, second, first, second, [0, 1]]
        floors[target] = invalid
        assert bounds(floors, 2, verify=True)["lower"] == 1


def test_conflict_can_require_the_whole_joint():
    first, second = np.eye(2)
    mixed = np.full(2, 0.5)
    scores = bounds([first, second, mixed, mixed, [1, 0]], 2, verify=True)
    assert scores["local_first"] == scores["local_second"] == 0.5
    assert scores["local_agreement"] == 0
    assert scores["lower"] == scores["items_lower"] == 1
    assert scores["tightening"] == 0.5


def test_unresolved_and_partial_marginals():
    scores = bounds([np.zeros(2)] * 5, 2, verify=True)
    assert (scores["lower"], scores["upper"]) == (0, 1)
    rng = np.random.default_rng(531)
    for active in (2, 3):
        for _ in range(6):
            floors = [rng.dirichlet(np.ones(n)) * rng.random() for n in (3, 3, 3, 3, 2)]
            bounds(floors, active, verify=True)
    with pytest.raises(ValueError, match="floor"):
        bounds([np.ones(2)] * 5, 2)
