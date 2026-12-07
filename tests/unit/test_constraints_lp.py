"""Unit tests for premise satisfiability oracle, factor residuals, and `HiGHS` LP bounds (`BL-007`)."""

from __future__ import annotations

import math

import pytest

from jspace.constraints import (
    FactorSpec,
    compute_independence_residual,
    compute_lp_compatibility_bounds,
    summarize_factor_residuals,
)


def test_france_japan_capital_bounds_and_independence_diagnostic() -> None:
    domains = {
        "country": ("France", "Japan"),
        "capital": ("Paris", "Tokyo"),
    }
    valid_pairs = {("France", "Paris"), ("Japan", "Tokyo")}
    cap_factor = FactorSpec(
        name="capital_of",
        scope=("country", "capital"),
        kind="structural",
        predicate=lambda pair: pair in valid_pairs,
    )

    # Proposal §4.3 & §5.2: uniform marginals -> R_ind = 0.50, [R_min, R_max] = [0.0, 1.0]
    uniform = {
        "country": {"France": 0.5, "Japan": 0.5},
        "capital": {"Paris": 0.5, "Tokyo": 0.5},
    }
    r_ind = compute_independence_residual(cap_factor, uniform, domains)
    assert math.isclose(r_ind, 0.50, abs_tol=1e-9)

    ev_uniform = compute_lp_compatibility_bounds(domains, [cap_factor], uniform)
    assert ev_uniform.status == "ok"
    assert ev_uniform.highs_invocations == 2
    assert ev_uniform.r_min is not None and math.isclose(ev_uniform.r_min, 0.0, abs_tol=1e-7)
    assert ev_uniform.r_max is not None and math.isclose(ev_uniform.r_max, 1.0, abs_tol=1e-7)

    # Proposal §5.2: p_A(France)=0.95, p_B(Paris)=0.10 -> [R_min, R_max] = [0.85, 0.95]
    skewed = {
        "country": {"France": 0.95, "Japan": 0.05},
        "capital": {"Paris": 0.10, "Tokyo": 0.90},
    }
    ev_skewed = compute_lp_compatibility_bounds(domains, [cap_factor], skewed)
    assert ev_skewed.status == "ok"
    assert ev_skewed.r_min is not None and math.isclose(ev_skewed.r_min, 0.85, abs_tol=1e-7)
    assert ev_skewed.r_max is not None and math.isclose(ev_skewed.r_max, 0.95, abs_tol=1e-7)

    # TV relaxation eps_i = 0.05 on both variables reduces lower bound from 0.85 to 0.75
    ev_relaxed = compute_lp_compatibility_bounds(
        domains,
        [cap_factor],
        skewed,
        tv_epsilons={"country": 0.05, "capital": 0.05},
    )
    assert ev_relaxed.status == "ok"
    assert ev_relaxed.r_min is not None and math.isclose(ev_relaxed.r_min, 0.75, abs_tol=1e-6)


def test_odd_cycle_premise_oracle_vs_solver_error() -> None:
    """`BL-007`: 3 pairwise-unequal binary roles are edgewise compatible yet globally unsatisfiable."""
    domains = {
        "x1": ("0", "1"),
        "x2": ("0", "1"),
        "x3": ("0", "1"),
    }
    f12 = FactorSpec("neq_12", ("x1", "x2"), "structural", lambda t: t[0] != t[1])
    f23 = FactorSpec("neq_23", ("x2", "x3"), "structural", lambda t: t[0] != t[1])
    f13 = FactorSpec("neq_13", ("x1", "x3"), "structural", lambda t: t[0] != t[1])
    marginals = {
        "x1": {"0": 0.5, "1": 0.5},
        "x2": {"0": 0.5, "1": 0.5},
        "x3": {"0": 0.5, "1": 0.5},
    }

    # Each individual edge is satisfiable and admits R_min == 0.0
    for edge in (f12, f23, f13):
        ev_edge = compute_lp_compatibility_bounds(domains, [edge], marginals)
        assert ev_edge.status == "ok"
        assert ev_edge.highs_invocations == 2
        assert ev_edge.r_min is not None and math.isclose(ev_edge.r_min, 0.0, abs_tol=1e-7)

    # Full 3-cycle has 0/8 valid assignments -> oracle short-circuits BEFORE calling HiGHS!
    def _forbidden_solver(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("HiGHS must NOT be called when premises are unsatisfiable")

    ev_cycle = compute_lp_compatibility_bounds(
        domains, [f12, f23, f13], marginals, linprog_fn=_forbidden_solver
    )
    assert ev_cycle.num_total_assignments == 8
    assert ev_cycle.num_valid_assignments == 0
    assert ev_cycle.status == "unsatisfiable_premises"
    assert ev_cycle.r_min is None and ev_cycle.r_max is None
    assert ev_cycle.highs_invocations == 0

    # Satisfiable graph with broken solver returns "solver_error", distinct from "unsatisfiable_premises"
    def _broken_solver(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("simulated numerical failure")

    ev_err = compute_lp_compatibility_bounds(
        domains, [f12], marginals, linprog_fn=_broken_solver
    )
    assert ev_err.status == "solver_error"
    assert ev_err.num_valid_assignments == 4
    assert ev_err.highs_invocations == 1
    assert ev_err.r_min is None and ev_err.r_max is None


def test_missingness_and_zero_coverage_return_nan_never_zero() -> None:
    cov, r_bar = summarize_factor_residuals(
        factor_residuals={"f1": 0.4, "f2": 0.8},
        factor_observed={"f1": False, "f2": False},
    )
    assert cov == 0.0
    assert math.isnan(r_bar)

    cov_half, r_half = summarize_factor_residuals(
        factor_residuals={"f1": 0.4, "f2": 0.8},
        factor_observed={"f1": True, "f2": False},
        factor_weights={"f1": 1.0, "f2": 3.0},
    )
    assert math.isclose(cov_half, 0.25)
    assert math.isclose(r_half, 0.4)

    with pytest.raises(ValueError, match="sums to"):
        compute_lp_compatibility_bounds(
            {"a": ("0", "1")},
            [FactorSpec("all", ("a",), "structural", lambda _: True)],
            {"a": {"0": 0.2, "1": 0.2}},
        )


def test_bl038_highs_presolve_status2_fallback_and_closed_form_frechet_bounds() -> None:
    """Regression test on 3 real `status=2` simplex probability pairs from `p1_20261201_e0_r2_a40` (`BL-038`)."""
    from scipy.optimize import linprog as scipy_linprog

    from jspace.constraints import compute_pairwise_equality_frechet_bounds
    from jspace.tasks import score_pairwise_equality_closure

    labels = tuple(f"L{i:02d}" for i in range(16))
    domains = {"D1": labels, "D2": labels}
    eq_factor = FactorSpec("route_equality", ("D1", "D2"), "structural", lambda t: t[0] == t[1])

    captured_pairs = [
        # 1. full_residual_linear_probe | s3_dev_eval_b00_011_ablated_pair_agree
        (
            [
                0.029355201870203018, 0.0698421522974968, 0.10899174213409424, 0.005875885020941496,
                0.23875945806503296, 0.016092658042907715, 0.10434980690479279, 0.008105011656880379,
                0.0968637615442276, 0.01971232332289219, 0.037966594099998474, 0.10441611707210541,
                0.008187968283891678, 0.11154986917972565, 0.020969057455658913, 0.018962381407618523,
            ],
            [
                3.7214256735751405e-05, 1.6830709625992313e-07, 6.626377853535814e-06, 7.884455044404604e-08,
                8.341136708622798e-05, 5.1379720389377326e-05, 0.9910844564437866, 1.0726528643090205e-07,
                2.1548884898692222e-09, 5.010555526041571e-08, 0.00015504698967561126, 8.032434806182209e-08,
                3.084276656295515e-08, 0.008580385707318783, 9.411745054421772e-07, 3.898207623365124e-08,
            ],
        ),
        # 2. jpp_slot_linear_probe | s1_dev_eval_b00_008_ablated_final
        (
            [
                0.014244877733290195, 0.00699168536812067, 0.020664555951952934, 0.051795702427625656,
                0.020385121926665306, 0.16916751861572266, 0.03467536345124245, 0.028809327632188797,
                0.06703241914510727, 0.01437445916235447, 0.05512159317731857, 0.005447174422442913,
                0.00807750690728426, 0.0283601526170969, 0.40831345319747925, 0.06653907895088196,
            ],
            [
                1.3312101998508297e-07, 2.4219154681759392e-08, 1.887766956087944e-07, 0.9988089203834534,
                0.0006178989424370229, 2.963433232139323e-08, 2.6873980818464815e-09, 2.1911851945333183e-05,
                6.232914893189445e-05, 8.168088427851217e-10, 0.00042413215851411223, 8.584142818790497e-08,
                6.1402505302510235e-09, 6.432799273170531e-05, 9.16970943620754e-11, 2.2266207974630525e-11,
            ],
        ),
        # 3. full_residual_linear_probe | s2_dev_eval_b00_001_qagree_1
        (
            [
                0.5407235026359558, 0.020999226719141006, 0.00695193512365222, 0.0017865600530058146,
                0.15973727405071259, 0.03137616068124771, 0.007152346894145012, 0.014388078823685646,
                0.0011198715073987842, 0.02116139605641365, 0.004096505232155323, 0.051478322595357895,
                0.008143365383148193, 0.11557426303625107, 0.013604601845145226, 0.0017065806314349174,
            ],
            [
                0.29051312804222107, 0.0024638662580400705, 1.903736261965605e-07, 1.6008570469239203e-08,
                4.253159204381518e-05, 0.09719961881637573, 0.00041206463356502354, 0.4250207841396332,
                1.0165744015466771e-06, 8.494907524436712e-05, 9.807439482756308e-08, 0.1689537614583969,
                0.0006409232737496495, 0.014568599872291088, 9.616852184990421e-05, 2.2629033082921524e-06,
            ],
        ),
    ]

    for p1_vec, p2_vec in captured_pairs:
        m1 = dict(zip(labels, p1_vec, strict=True))
        m2 = dict(zip(labels, p2_vec, strict=True))

        # Raw HiGHS with default presolve=True (bypassing fallback via explicit linprog_fn) triggers status=2
        ev_raw = compute_lp_compatibility_bounds(
            domains,
            [eq_factor],
            {"D1": m1, "D2": m2},
            linprog_fn=lambda *a, **kw: scipy_linprog(*a, **kw),
        )
        assert ev_raw.status == "infeasible_marginals"
        assert ev_raw.presolve_fallback_used is False

        # Production solver retries with presolve=False, logs presolve_fallback_used, and matches Fréchet bounds
        ev_prod = score_pairwise_equality_closure(labels, m1, m2)
        cf_rmin, cf_rmax = compute_pairwise_equality_frechet_bounds(labels, m1, m2)
        assert ev_prod.status == "ok"
        assert ev_prod.presolve_fallback_used is True
        assert ev_prod.highs_invocations == 4
        assert ev_prod.r_min is not None and math.isclose(ev_prod.r_min, cf_rmin, abs_tol=1e-8)
        assert ev_prod.r_max is not None and math.isclose(ev_prod.r_max, cf_rmax, abs_tol=1e-8)
