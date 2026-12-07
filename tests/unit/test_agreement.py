"""Verify closed-form three-marginal agreement closure bounds against HiGHS LP."""

import numpy as np
import pytest
from scipy.optimize import linprog

from jspace.agreement import agreement_closure_bounds


def test_agreement_closure_bounds_matches_joint_lp() -> None:
    rng = np.random.default_rng(42)
    for k in (2, 4, 8):
        for _ in range(15):
            a = rng.dirichlet(np.ones(k)) * rng.uniform(0.3, 1.0)
            b = rng.dirichlet(np.ones(k)) * rng.uniform(0.3, 1.0)
            v = rng.dirichlet([1.0, 1.0, 1.0])
            yes, no = float(v[0]), float(v[1])
            lo, hi = agreement_closure_bounds(a, b, yes, no)

            # Explicit LP over (k+1) x (k+1) x 2 joint atoms (label k = unresolved)
            atoms = [(i, j, y) for i in range(k + 1) for j in range(k + 1) for y in (0, 1)]
            cols = []
            floors = []
            for lbl in range(k):
                cols.append([float(i == lbl) for i, _, _ in atoms])
                floors.append(a[lbl])
            for lbl in range(k):
                cols.append([float(j == lbl) for _, j, _ in atoms])
                floors.append(b[lbl])
            cols.append([float(y == 1) for _, _, y in atoms])
            floors.append(yes)
            cols.append([float(y == 0) for _, _, y in atoms])
            floors.append(no)

            # Violation occurs when y==1 and i!=j (for concrete i,j) or y==0 and i==j (for concrete i==j<k).
            # Note: unresolved label k can stand for any concrete value, so (k, j, 1) can match j,
            # and (k, j, 0) can pick a label != j since k >= 2!
            viol = np.array(
                [
                    float((y == 1 and i < k and j < k and i != j) or (y == 0 and i < k and j < k and i == j))
                    for i, j, y in atoms
                ]
            )
            res_lo = linprog(viol, A_ub=-np.asarray(cols), b_ub=-np.asarray(floors), A_eq=np.ones((1, len(atoms))), b_eq=[1.0], method="highs")
            res_hi = linprog(-viol, A_ub=-np.asarray(cols), b_ub=-np.asarray(floors), A_eq=np.ones((1, len(atoms))), b_eq=[1.0], method="highs")
            assert res_lo.success and res_hi.success
            assert lo == pytest.approx(max(0.0, res_lo.fun), abs=1e-7)
            assert hi == pytest.approx(min(1.0, -res_hi.fun), abs=1e-7)
