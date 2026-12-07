"""Verify disjoint legal-path capacity LP against exhaustive joint-atom enumeration."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from jspace.path_coupling import minimum_path_conflict


def _rotation(allowed: np.ndarray) -> np.ndarray:
    order = np.arange(len(allowed))
    for flag in (False, True):
        idx = np.flatnonzero(allowed == flag)
        if len(idx) > 1:
            order[idx] = np.roll(idx, 1)
    return order


def _atom_conflict(floors: np.ndarray, allowed: np.ndarray) -> float:
    roles, width = floors.shape
    atoms = np.asarray(list(product(range(width + 1), repeat=roles)))
    cols = [(atoms[:, r] == c).astype(float) for r in range(roles) for c in range(width)]
    valid = np.zeros(len(atoms), dtype=bool)
    for c in np.flatnonzero(allowed):
        valid |= (atoms == c).all(axis=1)
    res = linprog(
        (~valid).astype(float),
        A_ub=-np.asarray(cols),
        b_ub=-floors.ravel(),
        A_eq=np.ones((1, len(atoms))),
        b_eq=[1.0],
        method="highs",
    )
    assert res.success
    return float(res.fun)


def test_certain_paths_unknown_roles_empty_verdict_and_rewiring() -> None:
    p = np.zeros((4, 4))
    allowed = np.array([True, True, False, False])
    assert minimum_path_conflict(p, allowed) == 0
    assert minimum_path_conflict(p, ~np.ones(4, bool)) == 1
    p[:, 0] = 1
    assert minimum_path_conflict(p, allowed) == 0
    alt = p.copy()
    order = _rotation(allowed)
    alt[2:4] = alt[2:4, order]
    np.testing.assert_array_equal(allowed, allowed[order])
    assert minimum_path_conflict(alt, allowed) == 1
    alt *= 0.4
    assert minimum_path_conflict(alt, allowed) == 0


def test_disjoint_path_capacity_matches_full_joint_atom_lp() -> None:
    rng = np.random.default_rng(301121)
    for r in (1, 2, 4, 5):
        for _ in range(12):
            p = rng.dirichlet([1, 1, 1], size=r) * rng.uniform(0, 1, (r, 1))
            a = rng.random(3) > 0.4
            assert abs(minimum_path_conflict(p, a) - _atom_conflict(p, a)) < 1e-8
    with pytest.raises(ValueError):
        minimum_path_conflict([[0.8, 0.9]], [True, False])
