"""Check compressed completion costs against independently generated finite sets."""

from itertools import combinations, product

import numpy as np
import pytest

from jspace.partial_support import STATUSES, completion_costs, partial_bounds


def test_completion_costs_agree_with_explicit_sets():
    words = ("Oak", "Bay", "Elm", "Ash")
    for sizes, ordered in product(((1, 1), (2, 1), (1, 2)), (True, False)):
        lo, hi = completion_costs(words, sizes, ordered)
        sets = [[set(s) for s in combinations(words, n)] for n in sizes]
        for i, j, k in np.ndindex(lo.shape):
            outcomes = []
            for a, b in product(*sets):
                if not all(
                    (w == min(s) if ordered else w in s)
                    for w, s in zip((words[i], words[j]), (a, b), strict=True)
                ):
                    continue
                y = (
                    "No"
                    if not a.intersection(b)
                    else "Yes"
                    if a == b and len(a) == 1
                    else "Unknown"
                )
                outcomes.append(float(y != STATUSES[k]))
            assert (lo[i, j, k], hi[i, j, k]) == (
                min(outcomes, default=1),
                max(outcomes, default=1),
            )


def test_partial_support_unresolved_and_exact_marginals():
    words = ("A", "B", "C")
    eye = np.eye(3)
    assert partial_bounds(*[np.zeros(3)] * 3, words, (1, 2), True) == pytest.approx([0, 1])
    assert partial_bounds(eye[0], eye[1], eye[1], words, (1, 2), True) == pytest.approx([0, 0])
    assert partial_bounds(eye[0], eye[1], eye[2], words, (1, 2), True) == pytest.approx([1, 1])
    assert partial_bounds(eye[0], eye[1], eye[2], words, (1, 2), False) == pytest.approx([0, 1])
    assert partial_bounds(eye[2], eye[2], eye[2], words, (1, 2), True) == pytest.approx([1, 1])
    assert partial_bounds(0.8 * eye[0], 0.9 * eye[1], 0.7 * eye[2], words, (1, 2), True)[
        0
    ] == pytest.approx(0.4)
