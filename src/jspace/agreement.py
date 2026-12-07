"""Sharp closure bounds for two destination distributions and an uncertain agreement verdict."""

import numpy as np


def agreement_closure_bounds(left, right, yes, no):
    """Sharp disagreement range for two categorical roles and their binary agreement verdict.

    Inputs are lower bounds on concrete probability masses. Unassigned mass can take
    any value. Both destination arrays must be in the same semantic label order.
    """
    a, b = (np.asarray(v, dtype=np.float64) for v in (left, right))
    if a.ndim != 1 or len(a) < 2 or a.shape != b.shape:
        raise ValueError("Expected two aligned one-dimensional domains with at least two labels")
    for v in (a, b, np.array([yes, no])):
        if not np.isfinite(v).all() or np.any(v < 0) or v.sum() > 1 + 1e-12:
            raise ValueError("Concrete masses must be nonnegative and sum to at most one")
    # Largest unavoidable same-label overlap, and total concrete mass that
    # cannot fit if all paired labels are required to agree.
    eq_low = max(0.0, float(np.max(a + b) - 1))
    eq_high = 1 - max(0.0, float(np.maximum(a, b).sum() - 1))
    low = max(0.0, yes - eq_high, eq_low - (1 - no))
    high = 1 - max(0.0, no - eq_high, eq_low - (1 - yes))
    return float(np.clip(low, 0, 1)), float(np.clip(high, 0, 1))
