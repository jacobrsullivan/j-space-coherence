"""Factor compatibility metrics, premise satisfiability oracle, and `SciPy HiGHS` LP bounds.

Implements Sections 4.1 and 5.1–5.3 of `constraint_consistent_coupling_and_j_space_logical_coherence_v2.md`
and `BL-007`:
- Separates unsatisfiable premise sets (`C_x == empty`, returning `status="unsatisfiable_premises"`,
  null LP bounds, and `0` calls to `HiGHS`) from numerical LP solver failures (`status="solver_error"`).
- Computes factor-level product-of-marginals residuals `R_f^ind`.
- Solves exact conservative joint compatibility bounds `[R_min, R_max]` over nonnegative joint
  distributions matching observed marginals (or relaxed within total-variation distance `TV(q_i, p_i) <= eps_i`).
- Aggregates coverage-weighted residuals without silently mapping zero observed factors to `0.0`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FactorSpec:
    """Hard or soft factor over a subset of discrete role-bound variables."""

    name: str
    scope: tuple[str, ...]
    kind: str  # "structural" | "grounding" | "scope"
    predicate: Callable[[tuple[str, ...]], bool]
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.scope:
            raise ValueError(f"factor {self.name!r} must have non-empty scope")
        if self.kind not in ("structural", "grounding", "scope"):
            raise ValueError(f"factor {self.name!r} has invalid kind {self.kind!r}")
        if self.weight < 0.0:
            raise ValueError(f"factor {self.name!r} weight must be >= 0")


@dataclass(frozen=True)
class ConstraintEvaluation:
    """Outcome of premise-oracle check and LP compatibility bound evaluation."""

    status: str  # "ok" | "unsatisfiable_premises" | "unobserved" | "infeasible_marginals" | "solver_error"
    num_total_assignments: int
    num_valid_assignments: int
    observed_variables: tuple[str, ...]
    r_min: float | None
    r_max: float | None
    highs_invocations: int
    detail: str = ""
    presolve_fallback_used: bool = False


MAX_EXHAUSTIVE_ASSIGNMENTS: int = 4_096


def enumerate_assignments(
    variable_domains: Mapping[str, Sequence[str]],
    variable_order: Sequence[str] | None = None,
    *,
    max_assignments: int = MAX_EXHAUSTIVE_ASSIGNMENTS,
) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    """Deterministically enumerate all joint assignments in `variable_order` (`BL-032` bounded)."""
    order = tuple(variable_order) if variable_order is not None else tuple(variable_domains.keys())
    if not order:
        raise ValueError("variable_domains must contain at least one variable")
    domains: list[tuple[str, ...]] = []
    prod_count = 1
    for var in order:
        dom = tuple(variable_domains.get(var) or ())
        if not dom:
            raise ValueError(f"variable {var!r} has an empty domain")
        domains.append(dom)
        prod_count *= len(dom)
        if prod_count > max_assignments:
            raise ValueError(
                f"Cartesian assignment count exceeds max_assignments={max_assignments} "
                f"(reached {prod_count} at variable {var!r}); use compute_valid_support_lp_bounds "
                "or factor-scoped projection (`BL-032`)."
            )
    assignments = list(itertools.product(*domains))
    return order, assignments


def assignment_is_valid(
    assignment: tuple[str, ...],
    var_index: Mapping[str, int],
    factors: Sequence[FactorSpec],
) -> bool:
    """Return True iff `assignment` satisfies every factor in `factors`."""
    for factor in factors:
        sub_tuple = tuple(assignment[var_index[var]] for var in factor.scope)
        if not factor.predicate(sub_tuple):
            return False
    return True


def check_premise_satisfiability(
    variable_domains: Mapping[str, Sequence[str]],
    factors: Sequence[FactorSpec],
    *,
    variable_order: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], list[tuple[str, ...]], np.ndarray]:
    """Symbolic premise oracle check (`BL-007`).

    Returns `(order, all_assignments, valid_mask)` before any numerical LP solver is invoked.
    """
    order, assignments = enumerate_assignments(variable_domains, variable_order)
    var_index = {var: idx for idx, var in enumerate(order)}
    valid_mask = np.array(
        [assignment_is_valid(a, var_index, factors) for a in assignments],
        dtype=bool,
    )
    return order, assignments, valid_mask


def compute_independence_residual(
    factor: FactorSpec,
    marginals: Mapping[str, Mapping[str, float]],
    variable_domains: Mapping[str, Sequence[str]],
) -> float:
    """Product-of-marginals diagnostic `R_f^ind = 1 - sum_{a} phi_f(a) prod_i p_i(a_i)`."""
    for var in factor.scope:
        if var not in marginals:
            return float("nan")
    domains = [tuple(variable_domains[var]) for var in factor.scope]
    compatible_mass = 0.0
    for sub_tuple in itertools.product(*domains):
        if factor.predicate(sub_tuple):
            prod = 1.0
            for var, val in zip(factor.scope, sub_tuple, strict=True):
                prod *= float(marginals[var].get(val, 0.0))
            compatible_mass += prod
    return float(np.clip(1.0 - compatible_mass, 0.0, 1.0))


def _validate_marginal(var: str, dist: Mapping[str, float], domain: Sequence[str]) -> np.ndarray:
    vec = np.array([float(dist.get(label, 0.0)) for label in domain], dtype=np.float64)
    if np.any(np.isnan(vec)) or np.any(vec < -1e-7):
        raise ValueError(f"marginal for {var!r} contains negative or NaN values: {vec}")
    vec = np.maximum(vec, 0.0)
    total = float(vec.sum())
    if not math.isclose(total, 1.0, abs_tol=1e-4):
        raise ValueError(f"marginal for {var!r} sums to {total}, expected 1.0")
    return vec / total


def compute_pairwise_equality_frechet_bounds(
    domain: Sequence[str],
    marginal_1: Mapping[str, float],
    marginal_2: Mapping[str, float],
) -> tuple[float, float]:
    """Exact analytical Fréchet `[R_min, R_max]` bounds for `2`-variable equality (`BL-038`).

    Over `D x D` with violation `I[a_1 != a_2]`:
      - `max P(a_1 == a_2) = sum_v min(p_1(v), p_2(v))` -> `R_min = 1 - sum_v min(p_1(v), p_2(v))`
      - `min P(a_1 == a_2) = sum_v max(0, p_1(v) + p_2(v) - 1)` -> `R_max = 1 - sum_v max(0, p_1(v) + p_2(v) - 1)`
    """
    dom_t = tuple(domain)
    if not dom_t:
        raise ValueError("domain must be non-empty")
    p1 = _validate_marginal("D1", marginal_1, dom_t)
    p2 = _validate_marginal("D2", marginal_2, dom_t)
    max_eq = float(np.minimum(p1, p2).sum())
    min_eq = float(np.maximum(0.0, p1 + p2 - 1.0).sum())
    r_min = float(np.clip(1.0 - max_eq, 0.0, 1.0))
    r_max = float(np.clip(1.0 - min_eq, 0.0, 1.0))
    return r_min, r_max


def compute_lp_compatibility_bounds(
    variable_domains: Mapping[str, Sequence[str]],
    factors: Sequence[FactorSpec],
    observed_marginals: Mapping[str, Mapping[str, float]],
    *,
    tv_epsilons: Mapping[str, float] | None = None,
    variable_order: Sequence[str] | None = None,
    linprog_fn: Callable[..., object] | None = None,
) -> ConstraintEvaluation:
    """Compute conservative `[R_min, R_max]` compatibility bounds via `SciPy HiGHS` (`BL-007`).

    1. Runs the symbolic premise oracle first. If `num_valid_assignments == 0`, returns
       `status="unsatisfiable_premises"` with `(None, None)` and `0` `HiGHS` calls.
    2. Missing/unobserved variables in `variable_domains` are left unconstrained in `Pi(p)`,
       allowing all valid extensions over unobserved roles (Proposal §5.2).
    3. If `observed_marginals` is empty, returns `status="unobserved"` with `(None, None)`.
    4. Distinguishes infeasible marginal constraints (`infeasible_marginals`) from solver errors
       (`solver_error`).
    """
    order, assignments, valid_mask = check_premise_satisfiability(
        variable_domains, factors, variable_order=variable_order
    )
    num_total = len(assignments)
    num_valid = int(valid_mask.sum())
    observed_vars = tuple(var for var in order if var in observed_marginals)

    if num_valid == 0:
        return ConstraintEvaluation(
            status="unsatisfiable_premises",
            num_total_assignments=num_total,
            num_valid_assignments=0,
            observed_variables=observed_vars,
            r_min=None,
            r_max=None,
            highs_invocations=0,
            detail="empty configuration set C_x under supplied factors",
        )

    if not observed_vars:
        return ConstraintEvaluation(
            status="unobserved",
            num_total_assignments=num_total,
            num_valid_assignments=num_valid,
            observed_variables=(),
            r_min=None,
            r_max=None,
            highs_invocations=0,
            detail="no observed slot marginals supplied",
        )

    var_index = {var: idx for idx, var in enumerate(order)}
    violation_indicator = (~valid_mask).astype(np.float64)

    # Decision vector x = [q_0, ..., q_{N-1}, (optional L1 slacks u_{i,v}, w_{i,v})] >= 0
    # For TV(q_i, p_i) = 0.5 * sum_v |q_i(v) - p_i(v)| <= eps_i:
    #   sum_{a: a_i = v} q(a) - u_{i,v} + w_{i,v} = p_i(v), and sum_v (u_{i,v} + w_{i,v}) <= 2 * eps_i.
    tv_eps = tv_epsilons or {}
    slack_Layout: list[tuple[str, int, float]] = []
    total_slack_vars = 0
    for var in observed_vars:
        eps = float(tv_eps.get(var, 0.0))
        if eps < 0.0:
            raise ValueError(f"tv_epsilon for {var!r} must be >= 0, got {eps}")
        if eps > 0.0:
            dom_len = len(variable_domains[var])
            slack_Layout.append((var, total_slack_vars, eps))
            total_slack_vars += 2 * dom_len

    num_decision_vars = num_total + total_slack_vars
    eq_rows: list[np.ndarray] = []
    eq_rhs: list[float] = []

    # Normalization constraint: sum_a q(a) = 1
    norm_row = np.zeros(num_decision_vars, dtype=np.float64)
    norm_row[:num_total] = 1.0
    eq_rows.append(norm_row)
    eq_rhs.append(1.0)

    slack_lookup = {var: (offset, eps) for var, offset, eps in slack_Layout}
    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []

    a_arange = np.arange(num_total)
    for var in observed_vars:
        domain = tuple(variable_domains[var])
        p_vec = _validate_marginal(var, observed_marginals[var], domain)
        v_idx = var_index[var]
        slack_info = slack_lookup.get(var)
        lbl_to_pos = {lbl: pos for pos, lbl in enumerate(domain)}
        pos_arr = np.fromiter((lbl_to_pos[a[v_idx]] for a in assignments), dtype=np.intp, count=num_total)
        block = np.zeros((len(domain), num_decision_vars), dtype=np.float64)
        block[pos_arr, a_arange] = 1.0
        if slack_info is not None:
            offset, _ = slack_info
            d_idx = np.arange(len(domain))
            u_cols = num_total + offset + 2 * d_idx
            block[d_idx, u_cols] = -1.0
            block[d_idx, u_cols + 1] = 1.0
        eq_rows.append(block)
        eq_rhs.extend(p_vec.tolist())

        if slack_info is not None:
            offset, eps = slack_info
            ineq = np.zeros((1, num_decision_vars), dtype=np.float64)
            ineq[0, num_total + offset : num_total + offset + 2 * len(domain)] = 1.0
            ub_rows.append(ineq)
            ub_rhs.append(2.0 * eps)

    a_eq = np.vstack(eq_rows)
    b_eq = np.array(eq_rhs, dtype=np.float64)
    a_ub = np.vstack(ub_rows) if ub_rows else None
    b_ub = np.array(ub_rhs, dtype=np.float64) if ub_rhs else None
    bounds = (0.0, None)

    c_min = np.zeros(num_decision_vars, dtype=np.float64)
    c_min[:num_total] = violation_indicator
    c_max = -c_min

    is_default_highs = linprog_fn is None
    if linprog_fn is None:
        from scipy.optimize import linprog as linprog_fn
    highs_calls = 0
    presolve_fallback = False
    try:
        highs_calls += 1
        res_min = linprog_fn(
            c_min, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
        highs_calls += 1
        res_max = linprog_fn(
            c_max, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
    except Exception as exc:
        return ConstraintEvaluation(
            status="solver_error",
            num_total_assignments=num_total,
            num_valid_assignments=num_valid,
            observed_variables=observed_vars,
            r_min=None,
            r_max=None,
            highs_invocations=highs_calls,
            detail=f"exception during HiGHS solve: {exc}",
        )

    status_min = int(getattr(res_min, "status", -1))
    status_max = int(getattr(res_max, "status", -1))
    success_min = bool(getattr(res_min, "success", False))
    success_max = bool(getattr(res_max, "success", False))

    # BL-038: Valid simplex marginals always admit the product coupling `prod_i p_i`, so HiGHS
    # presolve `status == 2` is a numerical presolver artifact; retry with `presolve=False` and record it.
    if not (success_min and success_max) and is_default_highs and (status_min == 2 or status_max == 2):
        try:
            presolve_fallback = True
            highs_calls += 1
            res_min = linprog_fn(
                c_min,
                A_ub=a_ub,
                b_ub=b_ub,
                A_eq=a_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
                options={"presolve": False},
            )
            highs_calls += 1
            res_max = linprog_fn(
                c_max,
                A_ub=a_ub,
                b_ub=b_ub,
                A_eq=a_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
                options={"presolve": False},
            )
            status_min = int(getattr(res_min, "status", -1))
            status_max = int(getattr(res_max, "status", -1))
            success_min = bool(getattr(res_min, "success", False))
            success_max = bool(getattr(res_max, "success", False))
        except Exception as exc:
            return ConstraintEvaluation(
                status="solver_error",
                num_total_assignments=num_total,
                num_valid_assignments=num_valid,
                observed_variables=observed_vars,
                r_min=None,
                r_max=None,
                highs_invocations=highs_calls,
                detail=f"exception during HiGHS presolve=False retry: {exc}",
                presolve_fallback_used=True,
            )

    if not (success_min and success_max):
        if status_min == 2 or status_max == 2:
            return ConstraintEvaluation(
                status="infeasible_marginals",
                num_total_assignments=num_total,
                num_valid_assignments=num_valid,
                observed_variables=observed_vars,
                r_min=None,
                r_max=None,
                highs_invocations=highs_calls,
                detail=f"marginal polytope Pi(p) empty (status_min={status_min}, status_max={status_max})",
                presolve_fallback_used=presolve_fallback,
            )
        return ConstraintEvaluation(
            status="solver_error",
            num_total_assignments=num_total,
            num_valid_assignments=num_valid,
            observed_variables=observed_vars,
            r_min=None,
            r_max=None,
            highs_invocations=highs_calls,
            detail=f"HiGHS non-optimal status (min={status_min}: {getattr(res_min, 'message', '')}; "
            f"max={status_max}: {getattr(res_max, 'message', '')})",
            presolve_fallback_used=presolve_fallback,
        )

    r_min = float(np.clip(res_min.fun, 0.0, 1.0))
    r_max = float(np.clip(-res_max.fun, 0.0, 1.0))
    if r_min > r_max and math.isclose(r_min, r_max, abs_tol=1e-7):
        mid = 0.5 * (r_min + r_max)
        r_min, r_max = mid, mid

    return ConstraintEvaluation(
        status="ok",
        num_total_assignments=num_total,
        num_valid_assignments=num_valid,
        observed_variables=observed_vars,
        r_min=r_min,
        r_max=r_max,
        highs_invocations=highs_calls,
        detail="repaired_highs_presolve_status2_via_presolve_false" if presolve_fallback else "",
        presolve_fallback_used=presolve_fallback,
    )


def summarize_factor_residuals(
    factor_residuals: Mapping[str, float],
    factor_observed: Mapping[str, bool],
    factor_weights: Mapping[str, float] | None = None,
) -> tuple[float, float]:
    """Compute `(coverage_C, weighted_mean_residual_R_bar)` per Proposal §5.3.

    Returns `R_bar = NaN` (never `0.0`) when zero factors are observed (`coverage == 0.0`).
    """
    if not factor_observed:
        return 0.0, float("nan")
    weights = factor_weights or {name: 1.0 for name in factor_observed}
    total_weight = sum(float(weights[name]) for name in factor_observed)
    if total_weight <= 0.0:
        return 0.0, float("nan")

    observed_weight = 0.0
    weighted_residual_sum = 0.0
    for name, is_obs in factor_observed.items():
        w = float(weights[name])
        if is_obs:
            res = float(factor_residuals[name])
            if math.isnan(res):
                continue
            observed_weight += w
            weighted_residual_sum += w * res

    coverage = observed_weight / total_weight
    if observed_weight == 0.0:
        return 0.0, float("nan")
    return float(coverage), float(weighted_residual_sum / observed_weight)



@dataclass(frozen=True)
class ValidSupportLPEvaluation:
    """Tractable global compatibility evaluation via projected valid tuples (`BL-032`)."""

    status: str  # "ok" | "unsatisfiable_premises" | "unobserved" | "insufficient_observed_roles" | "solver_error"
    num_valid_projected_tuples: int
    observed_variables: tuple[str, ...]
    r_min: float | None
    r_max_upper: float | None
    bound_mode: str
    highs_invocations: int
    detail: str = ""
    presolve_fallback_used: bool = False


def compute_valid_support_lp_bounds(
    variable_domains: Mapping[str, Sequence[str]],
    valid_global_assignments: Sequence[Mapping[str, str]],
    observed_marginals: Mapping[str, Mapping[str, float]],
    *,
    variable_order: Sequence[str] | None = None,
    min_observed_roles: int = 2,
    tv_epsilons: Mapping[str, float] | None = None,
    factor_r_max_bounds: Sequence[float] | None = None,
    linprog_fn: Callable[..., object] | None = None,
) -> ValidSupportLPEvaluation:
    """Compute exact global `R_min(p; C_x)` in `O(|pi_O(C_x)|)` variables (`BL-032`).

    For any valid global set `C_x != empty` and observed variable subset `O`:
        R_min(p; C_x) = 1 - max_{w >= 0} sum_{t in V_O} w_t
        s.t. sum_{t in V_O} w_t <= 1,
             sum_{t in V_O: t_i = v} w_t - u_{i,v} <= p_i(v)   for all i in O, v in D_i,
             sum_{v in D_i} u_{i,v} <= eps_i                    for all i in O.
    This compact LP is mathematically identical to `compute_lp_compatibility_bounds` over the
    full Cartesian product `prod_{i in O} D_i`, avoiding exponential enumeration (`16^5+`).
    """
    order = tuple(variable_order) if variable_order is not None else tuple(variable_domains.keys())
    if not order:
        raise ValueError("variable_domains must contain at least one variable")
    for var in order:
        if not variable_domains.get(var):
            raise ValueError(f"variable {var!r} has an empty domain")

    observed_vars = tuple(var for var in order if var in observed_marginals)
    if not valid_global_assignments:
        return ValidSupportLPEvaluation(
            status="unsatisfiable_premises",
            num_valid_projected_tuples=0,
            observed_variables=observed_vars,
            r_min=None,
            r_max_upper=None,
            bound_mode="exact_rmin_factor_union_rmax",
            highs_invocations=0,
            detail="empty valid_global_assignments supplied",
        )

    if not observed_vars:
        return ValidSupportLPEvaluation(
            status="unobserved",
            num_valid_projected_tuples=0,
            observed_variables=(),
            r_min=None,
            r_max_upper=None,
            bound_mode="exact_rmin_factor_union_rmax",
            highs_invocations=0,
            detail="no observed slot marginals supplied",
        )

    if len(observed_vars) < min_observed_roles:
        return ValidSupportLPEvaluation(
            status="insufficient_observed_roles",
            num_valid_projected_tuples=0,
            observed_variables=observed_vars,
            r_min=None,
            r_max_upper=None,
            bound_mode="exact_rmin_factor_union_rmax",
            highs_invocations=0,
            detail=f"observed {len(observed_vars)} roles < min_observed_roles={min_observed_roles}",
        )

    # Deduplicate valid assignments projected onto `observed_vars`
    projected_set: dict[tuple[str, ...], None] = {}
    for assign in valid_global_assignments:
        tup = tuple(str(assign[v]) for v in observed_vars)
        projected_set[tup] = None
    valid_tuples = list(projected_set.keys())
    n_valid = len(valid_tuples)

    tv_eps = tv_epsilons or {}
    slack_layout: list[tuple[str, int, float]] = []
    total_slack = 0
    for var in observed_vars:
        eps = float(tv_eps.get(var, 0.0))
        if eps < 0.0:
            raise ValueError(f"tv_epsilon for {var!r} must be >= 0, got {eps}")
        if eps > 0.0:
            dom_len = len(variable_domains[var])
            slack_layout.append((var, total_slack, eps))
            total_slack += dom_len

    slack_lookup = {var: (off, eps) for var, off, eps in slack_layout}
    num_dec = n_valid + total_slack

    c_obj = np.zeros(num_dec, dtype=np.float64)
    c_obj[:n_valid] = -1.0  # maximize sum_{t in V_O} w_t

    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []

    sum_row = np.zeros(num_dec, dtype=np.float64)
    sum_row[:n_valid] = 1.0
    ub_rows.append(sum_row)
    ub_rhs.append(1.0)

    t_arange = np.arange(n_valid)
    for v_idx, var in enumerate(observed_vars):
        domain = tuple(variable_domains[var])
        p_vec = _validate_marginal(var, observed_marginals[var], domain)
        s_info = slack_lookup.get(var)
        lbl_to_pos = {lbl: pos for pos, lbl in enumerate(domain)}
        pos_arr = np.fromiter((lbl_to_pos[tup[v_idx]] for tup in valid_tuples), dtype=np.intp, count=n_valid)
        block = np.zeros((len(domain), num_dec), dtype=np.float64)
        block[pos_arr, t_arange] = 1.0
        if s_info is not None:
            off, _ = s_info
            d_idx = np.arange(len(domain))
            block[d_idx, n_valid + off + d_idx] = -1.0
        ub_rows.append(block)
        ub_rhs.extend(p_vec.tolist())
        if s_info is not None:
            off, eps = s_info
            erow = np.zeros((1, num_dec), dtype=np.float64)
            erow[0, n_valid + off : n_valid + off + len(domain)] = 1.0
            ub_rows.append(erow)
            ub_rhs.append(eps)

    is_default_highs = linprog_fn is None
    if linprog_fn is None:
        from scipy.optimize import linprog as linprog_fn
    bounds = (0.0, None)
    a_ub_mat = np.vstack(ub_rows)
    b_ub_vec = np.array(ub_rhs, dtype=np.float64)
    highs_calls = 0
    presolve_fallback = False
    try:
        highs_calls += 1
        res = linprog_fn(
            c_obj,
            A_ub=a_ub_mat,
            b_ub=b_ub_vec,
            bounds=bounds,
            method="highs",
        )
    except Exception as exc:
        return ValidSupportLPEvaluation(
            status="solver_error",
            num_valid_projected_tuples=n_valid,
            observed_variables=observed_vars,
            r_min=None,
            r_max_upper=None,
            bound_mode="exact_rmin_factor_union_rmax",
            highs_invocations=highs_calls,
            detail=f"exception during Valid-Support HiGHS solve: {exc}",
        )

    if (
        not bool(getattr(res, "success", False))
        and is_default_highs
        and int(getattr(res, "status", -1)) == 2
    ):
        try:
            presolve_fallback = True
            highs_calls += 1
            res = linprog_fn(
                c_obj,
                A_ub=a_ub_mat,
                b_ub=b_ub_vec,
                bounds=bounds,
                method="highs",
                options={"presolve": False},
            )
        except Exception as exc:
            return ValidSupportLPEvaluation(
                status="solver_error",
                num_valid_projected_tuples=n_valid,
                observed_variables=observed_vars,
                r_min=None,
                r_max_upper=None,
                bound_mode="exact_rmin_factor_union_rmax",
                highs_invocations=highs_calls,
                detail=f"exception during Valid-Support HiGHS presolve=False retry: {exc}",
                presolve_fallback_used=True,
            )

    if not bool(getattr(res, "success", False)):
        return ValidSupportLPEvaluation(
            status="solver_error",
            num_valid_projected_tuples=n_valid,
            observed_variables=observed_vars,
            r_min=None,
            r_max_upper=None,
            bound_mode="exact_rmin_factor_union_rmax",
            highs_invocations=highs_calls,
            detail=f"HiGHS non-optimal status={getattr(res, 'status', -1)}: {getattr(res, 'message', '')}",
            presolve_fallback_used=presolve_fallback,
        )

    r_min = float(np.clip(1.0 + float(res.fun), 0.0, 1.0))
    if factor_r_max_bounds is not None and len(factor_r_max_bounds) > 0:
        valid_f = [float(x) for x in factor_r_max_bounds if not math.isnan(float(x))]
        r_max_upper: float | None = float(min(1.0, max(r_min, sum(valid_f)))) if valid_f else 1.0
    else:
        r_max_upper = 1.0

    return ValidSupportLPEvaluation(
        status="ok",
        num_valid_projected_tuples=n_valid,
        observed_variables=observed_vars,
        r_min=r_min,
        r_max_upper=r_max_upper,
        bound_mode="exact_rmin_factor_union_rmax",
        highs_invocations=highs_calls,
        detail="repaired_highs_presolve_status2_via_presolve_false" if presolve_fallback else "",
        presolve_fallback_used=presolve_fallback,
    )
