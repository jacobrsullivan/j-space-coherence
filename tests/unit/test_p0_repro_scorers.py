"""Offline unit tests for `P0-C3`, `P0-C4`, and `P0-C5` scoring & provenance (`BL-010`–`BL-024`)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from lens_evals.causal_evals.runner import SwapTrial
from lens_evals.readout_evals.readout_eval_items import ReadoutEvalItem

from jspace.p0_scoring import (
    EXPECTED_MACRO_EVALS,
    ExpectedSwapPopulation,
    SplitProvenanceRecord,
    build_r2_split_provenance,
    compute_usd_per_1000_trials,
    derive_geometry_skip_flags,
    evaluate_p0_c3_readout,
    evaluate_p0_c5_telemetry,
    expected_telemetry_grid_keys,
    parse_upstream_fit_weights_stamp,
    preaudit_probe_swap_tokenizer,
    reconcile_and_score_p0_c4,
)


def test_c3_weighting_complete_intermediates_and_sidecar_stamps(tmp_path: Path) -> None:
    """`BL-016`, `BL-017`, `BL-023`: Reconcile per-lens `(eval, item, intermediate, layer)` keys & stamps."""
    rows: list[dict[str, object]] = []
    fit_items: list[ReadoutEvalItem] = []
    hold_items: list[ReadoutEvalItem] = []
    layers = (4, 8)

    # In each of the 5 macro evals:
    # - item_a has 1 intermediate (`i0`): HIT (rank 2 <= 10) -> item score = 1.0
    # - item_b has 10 intermediates (`m0..m9`): 1 HIT + 9 MISSES -> item score = 0.10
    # Item-weighted macro = (1.0 + 0.10) / 2 = 0.55 (PASSES); pair-weighted = 2/11 = 0.1818 (FAILS).
    for slug in EXPECTED_MACRO_EVALS:
        fit_items.append(ReadoutEvalItem(slug, f"{slug}_fit", "p", "t", ("fx",)))
        hold_items.append(ReadoutEvalItem(slug, f"{slug}_a", "p", "t", ("i0",)))
        hold_items.append(
            ReadoutEvalItem(slug, f"{slug}_b", "p", "t", tuple(f"m{idx}" for idx in range(10)))
        )
        for ly in layers:
            rows.append(
                {"eval": slug, "lens": "jpp", "item": f"{slug}_a", "intermediate": "i0", "layer": ly, "rank": 2}
            )
            rows.append(
                {"eval": slug, "lens": "logit", "item": f"{slug}_a", "intermediate": "i0", "layer": ly, "rank": 50}
            )
            for idx in range(10):
                rows.append(
                    {
                        "eval": slug,
                        "lens": "jpp",
                        "item": f"{slug}_b",
                        "intermediate": f"m{idx}",
                        "layer": ly,
                        "rank": 3 if idx == 0 else 50,
                    }
                )
                rows.append(
                    {
                        "eval": slug,
                        "lens": "logit",
                        "item": f"{slug}_b",
                        "intermediate": f"m{idx}",
                        "layer": ly,
                        "rank": 60,
                    }
                )

    ranks_df = pd.DataFrame(rows)
    prov = build_r2_split_provenance(
        fit_items,
        hold_items,
        upstream_fitting_item_names=None,
        upstream_stamp_status="absent_at_pinned_revision",
    )
    assert prov.original_fit_overlap == "unverified_no_upstream_stamp"
    assert prov.local_splits_disjoint

    verdict_item, pass_df = evaluate_p0_c3_readout(
        ranks_df, prov, expected_layers=layers, primary_weighting="item"
    )
    assert verdict_item.passed
    assert abs(verdict_item.jpp_item_macro_recall_at_10 - 0.55) < 1e-9
    assert abs(verdict_item.jpp_pair_macro_recall_at_10 - (2.0 / 11.0)) < 1e-9
    assert set(pass_df["weighting"].unique()) == {"item", "pair"}

    verdict_pair, _ = evaluate_p0_c3_readout(
        ranks_df, prov, expected_layers=layers, primary_weighting="pair"
    )
    assert not verdict_pair.passed

    # BL-023 Refinement #5: Delete ALL layer rows of one missed intermediate (`m9` on `multilingual_b`)
    # from BOTH `jpp` and `logit`. Surviving intermediates have complete layer coverage and Recall@10
    # would inflate, so C3 MUST reject against `prov.held_out_intermediate_keys`!
    dropped_inter_df = ranks_df[
        ~((ranks_df["item"] == "multilingual_b") & (ranks_df["intermediate"] == "m9"))
    ]
    v_dropped_inter, _ = evaluate_p0_c3_readout(
        dropped_inter_df, prov, expected_layers=layers, primary_weighting="item"
    )
    assert not v_dropped_inter.passed
    assert any("missing" in r for r in v_dropped_inter.failure_reasons)

    # Tampered split SHA-256 must fail C3
    tampered_prov = SplitProvenanceRecord(
        fit_item_keys=prov.fit_item_keys,
        held_out_item_keys=prov.held_out_item_keys,
        held_out_intermediate_keys=prov.held_out_intermediate_keys,
        fit_keys_sha256=prov.fit_keys_sha256,
        held_out_keys_sha256="0" * 64,
        held_out_intermediate_keys_sha256=prov.held_out_intermediate_keys_sha256,
        local_splits_disjoint=True,
        upstream_stamp_status="absent_at_pinned_revision",
        original_fit_overlap="unverified_no_upstream_stamp",
        overlapping_upstream_keys=(),
    )
    v_tampered, _ = evaluate_p0_c3_readout(ranks_df, tampered_prov, expected_layers=layers)
    assert not v_tampered.passed

    # Real-format upstream `<stem>_stamp.json` sidecar (`stage == "fit-weights"`, `fitting_item_names: list[str]`)
    disjoint_stamp = tmp_path / "lens_stamp.json"
    disjoint_stamp.write_text(
        json.dumps({"stage": "fit-weights", "fitting_item_names": ["multihop_fit", "typo_fit"]})
    )
    parsed_disjoint = parse_upstream_fit_weights_stamp(disjoint_stamp)
    prov_disjoint = build_r2_split_provenance(
        fit_items, hold_items, upstream_fitting_item_names=parsed_disjoint
    )
    assert prov_disjoint.original_fit_overlap == "verified_disjoint"
    v_disj, _ = evaluate_p0_c3_readout(ranks_df, prov_disjoint, expected_layers=layers)
    assert v_disj.passed

    overlap_stamp = tmp_path / "overlap_stamp.json"
    overlap_stamp.write_text(
        json.dumps({"stage": "fit-weights", "fitting_item_names": ["multihop_a"]})
    )
    parsed_overlap = parse_upstream_fit_weights_stamp(overlap_stamp)
    prov_overlap = build_r2_split_provenance(
        fit_items, hold_items, upstream_fitting_item_names=parsed_overlap
    )
    assert prov_overlap.original_fit_overlap == "overlap_detected"
    assert prov_overlap.overlapping_upstream_keys == (("multihop", "multihop_a"),)
    v_ov, _ = evaluate_p0_c3_readout(ranks_df, prov_overlap, expected_layers=layers)
    assert not v_ov.passed

    # Passing a bare string instead of list[str] must raise TypeError (never split string into chars!)
    with pytest.raises(TypeError, match="sequence of item-name strings"):
        build_r2_split_provenance(fit_items, hold_items, upstream_fitting_item_names="multihop_a")


class _FixtureTokenizer:
    """Mock tokenizer reproducing single-token vs. multi-token exclusions."""

    def __init__(self, multi_token_words: set[str]) -> None:
        self._multi = {w.lower() for w in multi_token_words}

    def __call__(self, text: str, *, add_special_tokens: bool = False):
        del add_special_tokens
        word = text.strip().lower()
        if word in self._multi:
            return type("Enc", (), {"input_ids": [10, 11]})()
        return type("Enc", (), {"input_ids": [abs(hash(text)) % 5000 + 100]})()


def _build_swap_fixture() -> tuple[list[SwapTrial], _FixtureTokenizer]:
    tok = _FixtureTokenizer({"rupee", "acorn"})
    trials: list[SwapTrial] = []
    specs = [
        *[(f"ok_{i}", "src", "tgt", "ans", "swp") for i in range(10)],
        ("toronto_mumbai", "Canada", "India", "Canadian", "rupee"),
        ("oak_cone", "oak", "pine", "acorn", "cone"),
    ]
    for name, inter, swp_to, ans, swp_ans in specs:
        ans_s = (ans, f" {ans}")
        swp_s = (swp_ans, f" {swp_ans}")
        trials.append(SwapTrial("probe-swap", name, "P", inter, swp_to, swp_s, ans_s, "cat", "main"))
        trials.append(SwapTrial("probe-swap", name, "P", ans, swp_ans, swp_s, ans_s, "cat", "answer_swap"))
        trials.append(SwapTrial("probe-swap", name, "P", inter, "table", swp_s, ans_s, "cat", "random_null"))
    return trials, tok


def test_c4_partial_items_frozen_population_same_count_substitution_and_cosines() -> None:
    """`BL-008`, `BL-013`, `BL-014`, `BL-018`, `BL-023`: Reconciliation, frozen population & cosines."""
    trials, tok = _build_swap_fixture()
    audit = preaudit_probe_swap_tokenizer(tok, trials)

    assert len(audit.common83_items) == 10
    assert audit.excluded_item_ids == frozenset({"toronto_mumbai", "oak_cone"})
    assert len(audit.expected_dropped_triples) == 3

    clean_base = {f"ok_{i}": 1 for i in range(10)}
    clean_base["toronto_mumbai"] = 1
    clean_base["oak_cone"] = -1
    clean_succ = {it: 20 for it in audit.assigned_items}

    raw_rows: list[dict[str, object]] = []
    for i in range(10):
        item = f"ok_{i}"
        raw_rows.append(
            {
                "eval": "probe-swap",
                "item": item,
                "variant": "main",
                "lens": "jpp",
                "scale": 2.0,
                "clean_baseline_word_rank": 1,
                "clean_success_word_rank": 20,
                "success_word_rank": 1 if i < 2 else 5,
                "baseline_word_rank": 3,
                "n_swapped_layers": 7,
                "n_skipped_layers": 0,
                "edit_norm_ratio": 0.12,
            }
        )
        raw_rows.append(
            {
                "eval": "probe-swap",
                "item": item,
                "variant": "answer_swap",
                "lens": "jpp",
                "scale": 2.0,
                "clean_baseline_word_rank": 1,
                "clean_success_word_rank": 20,
                "success_word_rank": 1 if i < 3 else 4,
                "baseline_word_rank": 3,
                "n_swapped_layers": 7,
                "n_skipped_layers": 0,
                "edit_norm_ratio": 0.15,
            }
        )
        raw_rows.append(
            {
                "eval": "probe-swap",
                "item": item,
                "variant": "random_null",
                "lens": "jpp",
                "scale": 2.0,
                "clean_baseline_word_rank": 1,
                "clean_success_word_rank": 20,
                "success_word_rank": 10,
                "baseline_word_rank": 1,
                "n_swapped_layers": 7,
                "n_skipped_layers": 0,
                "edit_norm_ratio": 0.11,
            }
        )
    for var, rank in (("main", 1), ("random_null", 12)):
        raw_rows.append(
            {
                "eval": "probe-swap",
                "item": "oak_cone",
                "variant": var,
                "lens": "jpp",
                "scale": 2.0,
                "clean_baseline_word_rank": -1,
                "clean_success_word_rank": 20,
                "success_word_rank": rank,
                "baseline_word_rank": -1,
                "n_swapped_layers": 7,
                "n_skipped_layers": 0,
                "edit_norm_ratio": 0.10,
            }
        )

    raw_df = pd.DataFrame(raw_rows)
    verdict, _, _ = reconcile_and_score_p0_c4(
        raw_trials_df=raw_df,
        clean_baseline_word_ranks=clean_base,
        clean_success_word_ranks=clean_succ,
        tokenizer_audit=audit,
        observed_dropped_triples=audit.expected_dropped_triples,
        geometry_all_parallel_keys={},
        lenses=["jpp"],
        scales=[2.0],
        answer_swap_min=0.30,
        main_minus_null_min=0.20,
        random_null_max=0.00,
    )
    assert verdict.status == "passed"
    assert abs(verdict.rates_observed_all_assigned["main"] - (3.0 / 12.0)) < 1e-9
    assert abs(verdict.rates_common_all_assigned["main"] - (2.0 / 12.0)) < 1e-9

    # Unexpected observed row on a non-runnable trial (`oak_cone`, `answer_swap`) -> `incomplete`!
    extra_row_df = pd.concat(
        [
            raw_df,
            pd.DataFrame(
                [
                    {
                        "eval": "probe-swap",
                        "item": "oak_cone",
                        "variant": "answer_swap",
                        "lens": "jpp",
                        "scale": 2.0,
                        "clean_baseline_word_rank": -1,
                        "clean_success_word_rank": 20,
                        "success_word_rank": 1,
                        "baseline_word_rank": -1,
                        "n_swapped_layers": 7,
                        "n_skipped_layers": 0,
                        "edit_norm_ratio": 0.1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    v_unexpected, _, _ = reconcile_and_score_p0_c4(
        raw_trials_df=extra_row_df,
        clean_baseline_word_ranks=clean_base,
        clean_success_word_ranks=clean_succ,
        tokenizer_audit=audit,
        observed_dropped_triples=audit.expected_dropped_triples,
        geometry_all_parallel_keys={},
        lenses=["jpp"],
        scales=[2.0],
    )
    assert v_unexpected.status == "incomplete"

    # BL-023: Shortened 12-item dataset against 90-item production ExpectedSwapPopulation -> `incomplete`!
    prod_pop = ExpectedSwapPopulation(
        dataset_sha256="a0edd27ca23f7b4d0fbe90448c2ddcc7457a3d812121bf024ed12a032ff86796",
        n_assigned=90,
        n_common83=83,
        excluded_item_ids=("chem-bones-Z",),
        expected_dropped_triples=(("probe-swap", "chem-bones-Z", "20"),),
        runnable_counts_by_variant={"main": 85, "answer_swap": 83, "random_null": 85},
    )
    v_shortened, _, _ = reconcile_and_score_p0_c4(
        raw_trials_df=raw_df,
        clean_baseline_word_ranks=clean_base,
        clean_success_word_ranks=clean_succ,
        tokenizer_audit=audit,
        observed_dropped_triples=audit.expected_dropped_triples,
        geometry_all_parallel_keys={},
        expected_population=prod_pop,
        observed_dataset_sha256=prod_pop.dataset_sha256,
        lenses=["jpp"],
        scales=[2.0],
    )
    assert v_shortened.status == "incomplete"

    # BL-023 Refinement #5: Same-count substitution (`12` assigned, `10` common, `2` excluded IDs,
    # `3` drop triples where BOTH replay & observed drops agree, but frozen population expects `other_oak`
    # instead of `oak_cone`) -> MUST return `incomplete`!
    same_count_frozen = ExpectedSwapPopulation(
        dataset_sha256="fixture_sha",
        n_assigned=12,
        n_common83=10,
        excluded_item_ids=("toronto_mumbai", "other_oak"),
        expected_dropped_triples=(
            ("probe-swap", "toronto_mumbai", "success:rupee| rupee"),
            ("probe-swap", "toronto_mumbai", "rupee"),
            ("probe-swap", "other_oak", "acorn"),
        ),
        runnable_counts_by_variant={"main": 11, "answer_swap": 10, "random_null": 11},
    )
    v_same_count_sub, _, _ = reconcile_and_score_p0_c4(
        raw_trials_df=raw_df,
        clean_baseline_word_ranks=clean_base,
        clean_success_word_ranks=clean_succ,
        tokenizer_audit=audit,
        observed_dropped_triples=audit.expected_dropped_triples,
        geometry_all_parallel_keys={},
        expected_population=same_count_frozen,
        observed_dataset_sha256="fixture_sha",
        lenses=["jpp"],
        scales=[2.0],
    )
    assert v_same_count_sub.status == "incomplete"

    # Layer-keyed finite cosine derivation (`derive_geometry_skip_flags`)
    band = [4, 8, 12, 16, 20, 24, 28]
    cos_map = {
        (it, var, "jpp"): {ly: 0.9995 if (it == "ok_9" and var == "main") else 0.25 for ly in band}
        for (it, var) in audit.runnable_keys
    }
    flags, g_errs = derive_geometry_skip_flags(
        cos_map, runnable_keys=audit.runnable_keys, lenses=["jpp"], band_layers=band
    )
    assert not g_errs
    assert flags[("ok_9", "main", "jpp")] is True
    assert flags[("ok_0", "main", "jpp")] is False

    # NaN cosine or missing layer must produce geometry validation errors -> `incomplete`!
    bad_cos = dict(cos_map)
    bad_cos[("ok_0", "main", "jpp")] = {ly: float("nan") if ly == 28 else 0.3 for ly in band}
    _, nan_errs = derive_geometry_skip_flags(
        bad_cos, runnable_keys=audit.runnable_keys, lenses=["jpp"], band_layers=band
    )
    assert nan_errs


def test_c5_96_cell_coverage_distinct_trials_zero_completed_and_config_mismatch() -> None:
    """`BL-010`, `BL-024`: Reject zero-completed/NaN-cost/partial grids; accept full 96-cell grid."""
    grid_cfg = {
        "prompt_lengths": [128, 256, 512, 1024],
        "batch_sizes": [1, 4, 8, 16],
        "lens_residency": ["all_31_layers", "selective_7_layers"],
        "modes": ["base_forward", "jpp_7layer_candidate_readout", "jpp_swap_hook_plus_readout"],
    }
    exp_96 = expected_telemetry_grid_keys(grid_cfg)
    assert len(exp_96) == 96

    # Reviewer's failure fixture: 1 row per GPU, 0 completed examples, NaN cost -> MUST FAIL!
    zero_df = pd.DataFrame(
        [
            {
                "gpu_name": "NVIDIA A40",
                "hourly_rate_usd": 0.59,
                "prompt_length": 512,
                "batch_size": 4,
                "lens_residency": "selective_7_layers",
                "mode": "jpp_swap_hook_plus_readout",
                "status": "ok",
                "timed_seconds": 0.0,
                "gpu_timed_seconds": 0.0,
                "completed_examples": 0,
                "unique_trials_measured": 0,
                "layers_per_trial": 7,
                "parquet_bytes_per_trial": 0.0,
                "peak_vram_reserved_gib": 25.0,
            }
        ]
    )
    v_zero = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": zero_df, "NVIDIA L40S": zero_df.assign(gpu_name="NVIDIA L40S")}
    )
    assert v_zero.status == "failed"

    def _full_grid(gpu: str, rate: float, *, uniq_trials: int = 40) -> pd.DataFrame:
        rows = []
        for pl, bs, res, md in sorted(exp_96):
            is_oom = pl == 1024 and bs == 16 and res == "all_31_layers"
            comp = 0 if is_oom else bs * 10
            rows.append(
                {
                    "gpu_name": gpu,
                    "hourly_rate_usd": rate,
                    "prompt_length": pl,
                    "batch_size": bs,
                    "lens_residency": res,
                    "mode": md,
                    "status": "oom" if is_oom else "ok",
                    "warmup_iters": 3,
                    "timed_iters": 10,
                    "timed_seconds": 0.0 if is_oom else 3.6,
                    "gpu_timed_seconds": 0.0 if is_oom else 3.2,
                    "completed_examples": comp,
                    "unique_trials_measured": 0 if is_oom else (uniq_trials if (pl == 512 and bs == 4) else comp),
                    "layers_per_trial": 0 if (is_oom or md == "base_forward") else 7,
                    "parquet_bytes_per_trial": float("nan") if is_oom else (0.0 if md == "base_forward" else 4110.0),
                    "peak_vram_reserved_gib": float("nan") if is_oom else 27.5,
                    "usd_per_1000_trials": float("nan")
                    if is_oom
                    else compute_usd_per_1000_trials(rate, 3.6, comp),
                }
            )
        return pd.DataFrame(rows)

    a40_df = _full_grid("NVIDIA A40", 0.59)
    ada_df = _full_grid("NVIDIA RTX 6000 Ada Generation", 1.09)

    v_ok = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": a40_df, "NVIDIA RTX 6000 Ada Generation": ada_df},
        expected_grid_keys=exp_96,
        expected_config_sha256="cfg_sha_1",
        observed_config_sha256_by_device={
            "NVIDIA A40": "cfg_sha_1",
            "NVIDIA RTX 6000 Ada Generation": "cfg_sha_1",
        },
        expected_timed_iters=10,
        expected_warmup_iters=3,
    )
    assert v_ok.status == "passed"
    assert v_ok.unmeasured_l40s is True

    # Stage 1f (`WS1f.4`, Finding 4): Dropping mandatory measurement columns -> failed (`0` fallback inference)!
    dropped_ada = ada_df.drop(
        columns=["timed_iters", "unique_trials_measured", "layers_per_trial", "gpu_timed_seconds"]
    )
    v_dropped_cols = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": a40_df, "NVIDIA RTX 6000 Ada Generation": dropped_ada},
        expected_grid_keys=exp_96,
        expected_timed_iters=10,
        expected_warmup_iters=3,
    )
    assert v_dropped_cols.status == "failed"
    assert any("missing required telemetry column(s)" in r for r in v_dropped_cols.reasons)

    # Stage 1f (`WS1f.4`, Finding 4): Non-reference `batch_size=1` `ok` cell with `timed_iters=1` (`!= 10`) -> failed!
    iters1_ada = ada_df.copy()
    iters1_mask = (
        (iters1_ada["prompt_length"] == 128)
        & (iters1_ada["batch_size"] == 1)
        & (iters1_ada["lens_residency"] == "selective_7_layers")
        & (iters1_ada["mode"] == "jpp_7layer_candidate_readout")
    )
    iters1_ada.loc[iters1_mask, "timed_iters"] = 1
    iters1_ada.loc[iters1_mask, "completed_examples"] = 1
    iters1_ada.loc[iters1_mask, "unique_trials_measured"] = 1
    iters1_ada.loc[iters1_mask, "usd_per_1000_trials"] = compute_usd_per_1000_trials(1.09, 3.6, 1)
    v_iters1 = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": a40_df, "NVIDIA RTX 6000 Ada Generation": iters1_ada},
        expected_grid_keys=exp_96,
        expected_timed_iters=10,
        expected_warmup_iters=3,
    )
    assert v_iters1.status == "failed"
    assert any("timed_iters=1 != expected 10" in r for r in v_iters1.reasons)

    # Stage 1e (`WS1e.7`): Mutating `usd_per_1000_trials` on a non-reference `ok` cell (`0.109 -> 999.0`) -> failed!
    bad_nonref_ada = ada_df.copy()
    nonref_mask = (
        (bad_nonref_ada["prompt_length"] == 128)
        & (bad_nonref_ada["batch_size"] == 1)
        & (bad_nonref_ada["lens_residency"] == "selective_7_layers")
        & (bad_nonref_ada["mode"] == "jpp_7layer_candidate_readout")
    )
    assert abs(float(bad_nonref_ada.loc[nonref_mask, "usd_per_1000_trials"].iloc[0]) - 0.109) < 1e-9
    bad_nonref_ada.loc[nonref_mask, "usd_per_1000_trials"] = 999.0
    v_bad_nonref_cost = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": a40_df, "NVIDIA RTX 6000 Ada Generation": bad_nonref_ada},
        expected_grid_keys=exp_96,
    )
    assert v_bad_nonref_cost.status == "failed"
    assert any("999.0" in r and "usd_per_1000_trials" in r for r in v_bad_nonref_cost.reasons)

    # Non-reference `oom` row with nonzero `completed_examples` -> failed!
    bad_oom_a40 = a40_df.copy()
    bad_oom_a40.loc[bad_oom_a40["status"] == "oom", "completed_examples"] = 4
    v_bad_oom = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": bad_oom_a40, "NVIDIA RTX 6000 Ada Generation": ada_df},
        expected_grid_keys=exp_96,
    )
    assert v_bad_oom.status == "failed"

    # Config SHA-256 mismatch -> failed
    v_cfg_bad = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": a40_df, "NVIDIA RTX 6000 Ada Generation": ada_df},
        expected_grid_keys=exp_96,
        expected_config_sha256="cfg_sha_1",
        observed_config_sha256_by_device={
            "NVIDIA A40": "cfg_sha_1",
            "NVIDIA RTX 6000 Ada Generation": "different_sha",
        },
    )
    assert v_cfg_bad.status == "failed"

    # Partial grid (< 96 cells) -> failed
    v_partial = evaluate_p0_c5_telemetry(
        {"NVIDIA A40": a40_df.iloc[:95], "NVIDIA RTX 6000 Ada Generation": ada_df},
        expected_grid_keys=exp_96,
    )
    assert v_partial.status == "failed"

    # Repeated trial IDs (`unique_trials_measured = 4 != 40`) -> failed
    v_dup_trials = evaluate_p0_c5_telemetry(
        {
            "NVIDIA A40": _full_grid("NVIDIA A40", 0.59, uniq_trials=4),
            "NVIDIA RTX 6000 Ada Generation": ada_df,
        },
        expected_grid_keys=exp_96,
    )
    assert v_dup_trials.status == "failed"
