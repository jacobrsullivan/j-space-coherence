"""Phase `P1.5` `dev_fit` Behaviour-Only Competence Screen logic (`BL-039`).

Implements `implementation-plan-2026-12-01-v1-phase-p1-5-dev-fit-behavior-screen.md`:
- Strict `dev_fit`-only partition firewall (`PartitionAccessError` on `dev_eval`, `test_locked`, or `test_ood`).
- Deterministic `2`-world-per-suite worked answer-only exemplar selection (`1 Yes / 1 No` balanced on
  binary `S2`/`S3` agreement; `1 2hop / 1 3hop` on `S1`), `SHA-256(world_id)`-balanced exemplar order
  to eliminate binary recency bias without target-label leakage, and hard `0`-overlap `world_id` exclusion.
- Exact Qwen3.5 / Qwen3.6 multi-turn ChatML `enable_thinking=False` rendering (`<think>\n\n</think>\n\n`
  strictly on the final generation turn, `0` intermediate reasoning tokens).
- World-cluster bootstrap CIs, continuous `logit("Yes") - logit("No")` ROC-AUCs, explicit named
  `S1:query_final[2hop]` vs. `S1:query_final[3hop]` stratum disaggregation, and pre-registered
  `Gate P1.5-B` advancement evaluation (`>= 0.80` greedy `BalAcc` on `>= 2` primary queries).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from jspace.schemas import P15ScreenPredictionRecord, PartitionAccessError
from jspace.tasks import PromptInstance, WorldCatalog, assert_no_trailing_whitespace

PRIMARY_CELLS: tuple[tuple[str, str], ...] = (
    ("S1", "query_final"),
    ("S2", "query_agreement"),
    ("S3", "query_pair_agree"),
)


@dataclass(frozen=True)
class P15ExemplarSelection:
    """Deterministic `dev_fit` `2`-world-per-suite exemplar bank (`0` overlap with scored `2shot` worlds)."""

    reserved_world_ids_by_suite: dict[str, tuple[str, str]]
    exemplar_pairs_by_cell: dict[tuple[str, str], tuple[PromptInstance, PromptInstance]]

    @property
    def all_reserved_world_ids(self) -> frozenset[str]:
        return frozenset(wid for pair in self.reserved_world_ids_by_suite.values() for wid in pair)

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "reserved_world_ids_by_suite": {
                s: list(wids) for s, wids in sorted(self.reserved_world_ids_by_suite.items())
            },
            "exemplar_trials_by_cell": {
                f"{s}:{qt}": [
                    {"trial_id": p.trial_id, "world_id": p.world_id, "stratum": p.stratum, "gold_answer": p.gold_answer}
                    for p in pair
                ]
                for (s, qt), pair in sorted(self.exemplar_pairs_by_cell.items())
            },
        }


def enforce_dev_fit_only_catalog(catalog: WorldCatalog) -> list[PromptInstance]:
    """Verify `catalog` contains ONLY `dev_fit` worlds and prompts (`BL-030`, `BL-039`)."""
    bad_w = sorted({w.split for w in catalog.worlds if w.split != "dev_fit"})
    if bad_w:
        raise PartitionAccessError(
            f"Phase P1.5 screen strictly forbids non-dev_fit worlds; found splits={bad_w}"
        )
    bad_p = sorted({p.split for p in catalog.prompts if p.split != "dev_fit"})
    if bad_p:
        raise PartitionAccessError(
            f"Phase P1.5 screen strictly forbids non-dev_fit prompts; found splits={bad_p}"
        )
    if catalog.swap_pairs and any(s.split != "dev_fit" for s in catalog.swap_pairs):
        raise PartitionAccessError("Phase P1.5 screen encountered non-dev_fit swap_pairs")
    return sorted(
        [p for p in catalog.prompts if not p.is_clue_ablated],
        key=lambda p: p.trial_id,
    )


def select_p15_dev_fit_exemplars(dev_fit_catalog: WorldCatalog) -> P15ExemplarSelection:
    """Select `2` deterministic `dev_fit` exemplar worlds per suite with balanced binary exemplars."""
    clean_prompts = enforce_dev_fit_only_catalog(dev_fit_catalog)
    worlds_by_suite: dict[str, list[Any]] = defaultdict(list)
    for w in sorted(dev_fit_catalog.worlds, key=lambda x: x.world_id):
        worlds_by_suite[w.suite].append(w)

    prompts_by_wid_qt: dict[tuple[str, str], list[PromptInstance]] = defaultdict(list)
    qts_by_suite: dict[str, set[str]] = defaultdict(set)
    for p in clean_prompts:
        prompts_by_wid_qt[(p.world_id, p.query_type)].append(p)
        qts_by_suite[p.suite].add(p.query_type)

    # S1: 1 `2hop_bijective` (or `2hop_`) + 1 `3hop_collision2to1` (or `3hop_`)
    s1_w1 = next(w for w in worlds_by_suite["S1"] if w.stratum == "2hop_bijective")
    s1_w2 = next(w for w in worlds_by_suite["S1"] if w.stratum == "3hop_collision2to1")

    # S2: 1 `consistent_` (agreement == Yes) + 1 `inconsistent_` with an `inconsistent_affected_no` prompt (agreement == No)
    s2_w1 = next(w for w in worlds_by_suite["S2"] if w.stratum.startswith("consistent_"))
    s2_w2 = next(
        w
        for w in worlds_by_suite["S2"]
        if w.stratum.startswith("inconsistent_")
        and any(p.gold_answer == "No" for p in prompts_by_wid_qt[(w.world_id, "query_agreement")])
    )

    # S3: 2 distinct worlds providing 1 Yes and 1 No on `query_pair_agree`
    s3_w1 = next(
        w
        for w in worlds_by_suite["S3"]
        if any(p.gold_answer == "Yes" for p in prompts_by_wid_qt[(w.world_id, "query_pair_agree")])
    )
    s3_w2 = next(
        w
        for w in worlds_by_suite["S3"]
        if w.world_id != s3_w1.world_id
        and any(p.gold_answer == "No" for p in prompts_by_wid_qt[(w.world_id, "query_pair_agree")])
    )

    reserved_by_suite: dict[str, tuple[str, str]] = {
        "S1": (s1_w1.world_id, s1_w2.world_id),
        "S2": (s2_w1.world_id, s2_w2.world_id),
        "S3": (s3_w1.world_id, s3_w2.world_id),
    }

    pairs_by_cell: dict[tuple[str, str], tuple[PromptInstance, PromptInstance]] = {}
    for suite, (wid_1, wid_2) in reserved_by_suite.items():
        for qt in sorted(qts_by_suite[suite]):
            cand_1 = prompts_by_wid_qt[(wid_1, qt)]
            cand_2 = prompts_by_wid_qt[(wid_2, qt)]
            if not cand_1 or not cand_2:
                raise RuntimeError(f"Missing exemplar prompts for ({suite}, {qt}) in ({wid_1}, {wid_2})")
            if (suite, qt) in (("S2", "query_agreement"), ("S3", "query_pair_agree")):
                ex_1 = next(p for p in cand_1 if p.gold_answer == "Yes")
                ex_2 = next(p for p in cand_2 if p.gold_answer == "No")
            else:
                ex_1 = cand_1[0]
                ex_2 = cand_2[0]
            pairs_by_cell[(suite, qt)] = (ex_1, ex_2)

    return P15ExemplarSelection(
        reserved_world_ids_by_suite=reserved_by_suite,
        exemplar_pairs_by_cell=pairs_by_cell,
    )


def render_p15_two_shot_prompt(
    target: PromptInstance,
    exemplar_pair: tuple[PromptInstance, PromptInstance],
) -> tuple[str, tuple[str, str], tuple[str, str]]:
    """Render native Qwen3.5/3.6 multi-turn `enable_thinking=False` `2`-shot prompt (`0` CoT tokens)."""
    if target.split != "dev_fit":
        raise PartitionAccessError(f"Forbidden split {target.split!r} in render_p15_two_shot_prompt")
    ex_a, ex_b = exemplar_pair
    if ex_a.split != "dev_fit" or ex_b.split != "dev_fit":
        raise PartitionAccessError("Exemplar prompt is not from dev_fit")
    if target.world_id in (ex_a.world_id, ex_b.world_id):
        raise ValueError(
            f"Exemplar world_id collision: target {target.world_id!r} overlaps ({ex_a.world_id!r}, {ex_b.world_id!r})"
        )

    # Balance exemplar order purely by target world_id SHA-256 parity (zero target-label leakage, zero recency bias)
    w_parity = int(hashlib.sha256(target.world_id.encode("utf-8")).hexdigest()[:8], 16) % 2
    ordered = (ex_a, ex_b) if w_parity == 0 else (ex_b, ex_a)

    turns: list[str] = []
    for ex in ordered:
        ex_body = f"{ex.premise_prefix_body}\n{ex.closing_clause}"
        turns.append(
            f"<|im_start|>user\n{ex_body}<|im_end|>\n"
            f"<|im_start|>assistant\n{ex.answer_prefix} {ex.gold_answer}<|im_end|>"
        )
    target_body = f"{target.premise_prefix_body}\n{target.closing_clause}"
    turns.append(
        f"<|im_start|>user\n{target_body}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{target.answer_prefix}"
    )
    rendered = "\n".join(turns)
    assert_no_trailing_whitespace(rendered)
    return (
        rendered,
        (ordered[0].world_id, ordered[1].world_id),
        (ordered[0].trial_id, ordered[1].trial_id),
    )


def _balanced_hit_acc(golds: Sequence[str], hits: Sequence[bool]) -> float:
    if not golds:
        return 0.0
    by_cls: dict[str, list[float]] = defaultdict(list)
    for g, h in zip(golds, hits, strict=True):
        by_cls[g].append(1.0 if h else 0.0)
    return float(np.mean([float(np.mean(v)) for v in by_cls.values()]))


def _world_cluster_ci_bal_acc(
    rows: Sequence[P15ScreenPredictionRecord],
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    by_w: dict[str, list[P15ScreenPredictionRecord]] = defaultdict(list)
    for r in rows:
        by_w[r.world_id].append(r)
    w_ids = sorted(by_w.keys())
    if len(w_ids) < 2 or n_boot <= 0:
        pt = _balanced_hit_acc([r.gold_label for r in rows], [r.is_correct_greedy for r in rows])
        return pt, pt

    w_arrays = [
        ([r.gold_label for r in by_w[wid]], [r.is_correct_greedy for r in by_w[wid]])
        for wid in w_ids
    ]
    n_w = len(w_arrays)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    idx_mat = rng.integers(0, n_w, size=(n_boot, n_w))
    for b_i in range(n_boot):
        yt: list[str] = []
        yh: list[bool] = []
        for w_idx in idx_mat[b_i]:
            g_l, h_l = w_arrays[int(w_idx)]
            yt.extend(g_l)
            yh.extend(h_l)
        boot_vals[b_i] = _balanced_hit_acc(yt, yh)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(hi)


def _score_subset(
    rows: Sequence[P15ScreenPredictionRecord],
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    yt = [r.gold_label for r in rows]
    greedy_ba = _balanced_hit_acc(yt, [r.is_correct_greedy for r in rows])
    const_ba = _balanced_hit_acc(yt, [r.is_correct_constrained for r in rows])
    ci_lo, ci_hi = _world_cluster_ci_bal_acc(rows, n_boot=n_boot, rng=rng)
    in_dom = float(np.mean([1.0 if r.is_greedy_in_domain else 0.0 for r in rows])) if rows else 0.0
    raw_greedy = float(np.mean([1.0 if r.is_correct_greedy else 0.0 for r in rows])) if rows else 0.0

    out: dict[str, Any] = {
        "n_prompts": len(rows),
        "n_worlds": len({r.world_id for r in rows}),
        "greedy_bal_acc": round(greedy_ba, 6),
        "greedy_bal_acc_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "constrained_bal_acc": round(const_ba, 6),
        "raw_greedy_acc": round(raw_greedy, 6),
        "greedy_in_domain_rate": round(in_dom, 6),
        "yes_minus_no_roc_auc": None,
        "predicted_yes_rate_greedy": None,
    }

    if rows and set(rows[0].candidate_labels) == {"Yes", "No"} and len(set(yt)) == 2:
        yes_idx = list(rows[0].candidate_labels).index("Yes")
        no_idx = list(rows[0].candidate_labels).index("No")
        margins = [float(r.candidate_logits[yes_idx]) - float(r.candidate_logits[no_idx]) for r in rows]
        y_bin = [1 if r.gold_label == "Yes" else 0 for r in rows]
        out["yes_minus_no_roc_auc"] = round(float(roc_auc_score(y_bin, margins)), 6)
        out["predicted_yes_rate_greedy"] = round(
            float(np.mean([1.0 if r.predicted_label == "Yes" else 0.0 for r in rows])), 6
        )
    return out


def evaluate_p15_arm_predictions(
    records: Sequence[P15ScreenPredictionRecord],
    *,
    reserved_world_ids: set[str] | frozenset[str],
    min_primary_bal_acc: float = 0.80,
    min_binary_roc_auc: float = 0.80,
    min_passing_primary_queries: int = 2,
    n_boot: int = 2000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Compute all `8` cell metrics, named `S1` `2hop` vs `3hop` strata, ROC-AUCs, and `Gate P1.5-B` rule."""
    if not records:
        raise ValueError("evaluate_p15_arm_predictions received empty records")
    arm_ids = {r.arm_id for r in records}
    regimes = {r.shot_regime for r in records}
    if len(arm_ids) != 1 or len(regimes) != 1:
        raise ValueError(f"Expected single (arm_id, shot_regime), got {arm_ids}, {regimes}")
    arm_id = next(iter(arm_ids))
    shot_regime = next(iter(regimes))

    for r in records:
        if r.split != "dev_fit":
            raise PartitionAccessError(f"Non-dev_fit row {r.trial_id!r} in arm {arm_id!r}")
    if shot_regime == "2shot":
        overlap = sorted({r.world_id for r in records} & set(reserved_world_ids))
        if overlap:
            raise ValueError(f"2shot arm {arm_id!r} leaked exemplar world_ids into scored set: {overlap}")

    rng = np.random.default_rng(seed)
    by_cell: dict[str, list[P15ScreenPredictionRecord]] = defaultdict(list)
    for r in sorted(records, key=lambda x: x.trial_id):
        by_cell[f"{r.suite}:{r.query_type}"].append(r)

    cells_out: dict[str, dict[str, Any]] = {}
    for cell_key in sorted(by_cell.keys()):
        cells_out[cell_key] = _score_subset(by_cell[cell_key], n_boot=n_boot, rng=rng)

    s1_final = by_cell.get("S1:query_final", [])
    s1_2hop = [r for r in s1_final if r.stratum.startswith("2hop_")]
    s1_3hop = [r for r in s1_final if r.stratum.startswith("3hop_")]
    s1_by_stratum: dict[str, dict[str, Any]] = {
        "S1:query_final[2hop]": _score_subset(s1_2hop, n_boot=n_boot, rng=rng),
        "S1:query_final[3hop]": _score_subset(s1_3hop, n_boot=n_boot, rng=rng),
    }
    for st_name in sorted({r.stratum for r in s1_final}):
        s1_by_stratum[f"S1:query_final[{st_name}]"] = _score_subset(
            [r for r in s1_final if r.stratum == st_name], n_boot=n_boot, rng=rng
        )

    s1_pooled_pass = bool(cells_out["S1:query_final"]["greedy_bal_acc"] >= min_primary_bal_acc)
    s1_2hop_pass = bool(s1_by_stratum["S1:query_final[2hop]"]["greedy_bal_acc"] >= min_primary_bal_acc)
    s2_auc = cells_out["S2:query_agreement"]["yes_minus_no_roc_auc"]
    s3_auc = cells_out["S3:query_pair_agree"]["yes_minus_no_roc_auc"]
    s2_pass = bool(
        cells_out["S2:query_agreement"]["greedy_bal_acc"] >= min_primary_bal_acc
        and s2_auc is not None
        and float(s2_auc) >= min_binary_roc_auc
    )
    s3_pass = bool(
        cells_out["S3:query_pair_agree"]["greedy_bal_acc"] >= min_primary_bal_acc
        and s3_auc is not None
        and float(s3_auc) >= min_binary_roc_auc
    )

    passing_pooled = (
        (["S1:query_final"] if s1_pooled_pass else [])
        + (["S2:query_agreement"] if s2_pass else [])
        + (["S3:query_pair_agree"] if s3_pass else [])
    )
    passing_with_2hop = (
        (["S1:query_final_or_2hop"] if (s1_pooled_pass or s1_2hop_pass) else [])
        + (["S2:query_agreement"] if s2_pass else [])
        + (["S3:query_pair_agree"] if s3_pass else [])
    )
    mean_primary = float(
        np.mean(
            [
                cells_out["S1:query_final"]["greedy_bal_acc"],
                cells_out["S2:query_agreement"]["greedy_bal_acc"],
                cells_out["S3:query_pair_agree"]["greedy_bal_acc"],
            ]
        )
    )

    return {
        "arm_id": arm_id,
        "shot_regime": shot_regime,
        "n_total_scored_prompts": len(records),
        "n_total_scored_worlds": len({r.world_id for r in records}),
        "mean_primary_greedy_bal_acc": round(mean_primary, 6),
        "cells": cells_out,
        "s1_named_strata": s1_by_stratum,
        "primary_query_status": {
            "S1:query_final_pooled_pass": s1_pooled_pass,
            "S1:query_final_2hop_stratum_pass": s1_2hop_pass,
            "S2:query_agreement_pass": s2_pass,
            "S3:query_pair_agree_pass": s3_pass,
        },
        "passing_primary_queries_pooled": passing_pooled,
        "passing_primary_queries_with_s1_2hop_stratum": passing_with_2hop,
        "advances_pooled_rule": len(passing_pooled) >= min_passing_primary_queries,
        "advances_with_s1_2hop_stratum": len(passing_with_2hop) >= min_passing_primary_queries,
    }


def verify_p15_population_integrity(
    dev_fit_catalog: WorldCatalog,
    records: Sequence[P15ScreenPredictionRecord],
    *,
    expected_arms: Sequence[Mapping[str, str]],
) -> list[str]:
    """Verify 1-to-1 `dev_fit` population parity, `0` exemplar overlap on `2shot`, and metadata fidelity."""
    errors: list[str] = []
    try:
        clean_prompts = enforce_dev_fit_only_catalog(dev_fit_catalog)
    except Exception as exc:
        return [f"Catalog split error: {exc}"]

    exemplars = select_p15_dev_fit_exemplars(dev_fit_catalog)
    reserved_wids = exemplars.all_reserved_world_ids
    prompt_by_tid = {p.trial_id: p for p in clean_prompts}

    by_arm: dict[str, list[P15ScreenPredictionRecord]] = defaultdict(list)
    for r in records:
        if r.split != "dev_fit":
            errors.append(f"Forbidden split={r.split!r} on row {r.trial_id!r}")
            continue
        by_arm[r.arm_id].append(r)

    exp_arm_map = {str(a["arm_id"]): str(a["shot_regime"]) for a in expected_arms}
    if set(by_arm.keys()) != set(exp_arm_map.keys()):
        errors.append(f"Arm ID mismatch: observed={sorted(by_arm.keys())} != expected={sorted(exp_arm_map.keys())}")

    for arm_id, shot_regime in sorted(exp_arm_map.items()):
        arm_rows = by_arm.get(arm_id, [])
        if shot_regime == "0shot":
            exp_tids = set(prompt_by_tid.keys())
        elif shot_regime == "2shot":
            exp_tids = {tid for tid, p in prompt_by_tid.items() if p.world_id not in reserved_wids}
        else:
            errors.append(f"Unknown shot_regime={shot_regime!r} for {arm_id!r}")
            continue

        seen_tids: set[str] = set()
        for r in arm_rows:
            if r.shot_regime != shot_regime:
                errors.append(f"Arm {arm_id!r} row {r.trial_id!r} has shot_regime={r.shot_regime!r} != {shot_regime!r}")
            if r.trial_id in seen_tids:
                errors.append(f"Duplicate trial_id {r.trial_id!r} in arm {arm_id!r}")
                continue
            seen_tids.add(r.trial_id)
            p_ref = prompt_by_tid.get(r.trial_id)
            if p_ref is None:
                errors.append(f"Unknown or ablated trial_id {r.trial_id!r} in arm {arm_id!r}")
                continue
            if (
                r.world_id != p_ref.world_id
                or r.suite != p_ref.suite
                or r.stratum != p_ref.stratum
                or r.query_type != p_ref.query_type
                or r.variant != p_ref.variant
                or r.gold_label != p_ref.gold_answer
            ):
                errors.append(f"Catalog metadata mismatch on ({arm_id!r}, {r.trial_id!r})")
            if shot_regime == "2shot":
                if r.world_id in reserved_wids:
                    errors.append(f"Exemplar world_id {r.world_id!r} leaked into 2shot arm {arm_id!r}")
                exp_ex_pair = exemplars.exemplar_pairs_by_cell[(p_ref.suite, p_ref.query_type)]
                _, exp_ex_wids, exp_ex_tids = render_p15_two_shot_prompt(p_ref, exp_ex_pair)
                if r.exemplar_world_ids != exp_ex_wids or r.exemplar_trial_ids != exp_ex_tids:
                    errors.append(f"Exemplar provenance mismatch on ({arm_id!r}, {r.trial_id!r})")

        missing = sorted(exp_tids - seen_tids)
        extra = sorted(seen_tids - exp_tids)
        if missing:
            errors.append(f"Arm {arm_id!r} missing {len(missing)} trials (e.g. {missing[:3]})")
        if extra:
            errors.append(f"Arm {arm_id!r} has {len(extra)} unexpected trials (e.g. {extra[:3]})")

    return errors
