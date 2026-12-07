"""Parquet record parsers for offline Experiment E0 archive verification."""

from __future__ import annotations

import io

import pandas as pd

from jspace.provenance import CustodyVerificationError
from jspace.schemas import (
    E0EvaluatedSlotRecord,
    E0LPDiagnosticRecord,
    E0PromptPredictionRecord,
    E0SwapTrialRecord,
)


def parse_prompt_prediction_rows(raw_parquet: bytes) -> list[E0PromptPredictionRecord]:
    df = pd.read_parquet(io.BytesIO(raw_parquet))
    if df.empty:
        raise CustodyVerificationError("e0_dev_eval_prompt_predictions.parquet is empty")
    return [
        E0PromptPredictionRecord(
            trial_id=str(row["trial_id"]),
            world_id=str(row["world_id"]),
            suite=str(row["suite"]),
            split=str(row["split"]),
            stratum=str(row["stratum"]),
            query_type=str(row["query_type"]),
            variant=str(row["variant"]),
            wrapper_name=str(row["wrapper_name"]),
            seq_len=int(row["seq_len"]),
            gold_label=str(row["gold_label"]),
            predicted_label=str(row["predicted_label"]),
            is_correct=bool(row["is_correct"]),
            top1_full_vocab_token_id=int(row["top1_full_vocab_token_id"]),
            top1_full_vocab_token_str=str(row["top1_full_vocab_token_str"]),
            top1_semantic_token_id=int(row["top1_semantic_token_id"]),
            top1_semantic_token_str=str(row["top1_semantic_token_str"]),
            is_greedy_in_domain=bool(row["is_greedy_in_domain"]),
            is_correct_greedy=bool(row["is_correct_greedy"]),
            constrained_pred_label=str(row["constrained_pred_label"]),
            is_correct_constrained=bool(row["is_correct_constrained"]),
            is_clue_ablated=bool(row["is_clue_ablated"]),
            candidate_labels=tuple(str(x) for x in row["candidate_labels"]),
            candidate_logits=tuple(float(x) for x in row["candidate_logits"]),
            logsumexp_full_vocab=float(row["logsumexp_full_vocab"]),
            logsumexp_semantic_vocab=float(row["logsumexp_semantic_vocab"]),
            semantic_mass_score=float(row["logsumexp_semantic_vocab"] - row["logsumexp_full_vocab"])
            if "semantic_mass_score" not in row
            else float(row["semantic_mass_score"]),
        )
        for row in df.to_dict(orient="records")
    ]


def parse_slot_rows(raw_parquet: bytes, *, artifact_name: str) -> list[E0EvaluatedSlotRecord]:
    df = pd.read_parquet(io.BytesIO(raw_parquet))
    if df.empty:
        raise CustodyVerificationError(f"{artifact_name} is empty")
    return [
        E0EvaluatedSlotRecord(
            trial_id=str(row["trial_id"]),
            world_id=str(row["world_id"]),
            suite=str(row["suite"]),
            split=str(row["split"]),
            stratum=str(row["stratum"]),
            query_type=str(row["query_type"]),
            variant=str(row["variant"]),
            is_clue_ablated=bool(row["is_clue_ablated"]),
            slot_name=str(row["slot_name"]),
            decoder_name=str(row["decoder_name"]),
            is_null_decoder=bool(row["is_null_decoder"]),
            layer=int(row["layer"]),
            site_name=str(row["site_name"]),
            token_position=int(row["token_position"]),
            gold_label=str(row["gold_label"]),
            predicted_label=str(row["predicted_label"]),
            is_correct_raw=bool(row["is_correct_raw"]),
            is_covered=bool(row["is_covered"]),
            is_correct_all_assigned=bool(row["is_correct_all_assigned"]),
            semantic_mass_score=float(row["semantic_mass_score"]),
            threshold_tau=float(row["threshold_tau"]),
            temperature=float(row["temperature"]),
            candidate_labels=tuple(str(x) for x in row["candidate_labels"]),
            candidate_logits=tuple(float(x) for x in row["candidate_logits"]),
            candidate_probs=tuple(float(x) for x in row["candidate_probs"]),
        )
        for row in df.to_dict(orient="records")
    ]


def parse_swap_rows(raw_parquet: bytes) -> list[E0SwapTrialRecord]:
    df = pd.read_parquet(io.BytesIO(raw_parquet))
    if df.empty:
        raise CustodyVerificationError("e0_dev_eval_swap_trials.parquet is empty")
    return [
        E0SwapTrialRecord(
            swap_trial_id=str(row["swap_trial_id"]),
            pair_id=str(row["pair_id"]),
            cohort=str(row["cohort"]),
            world_id=str(row["world_id"]),
            suite=str(row["suite"]),
            stratum=str(row["stratum"]),
            query_type=str(row["query_type"]),
            swap_kind=str(row["swap_kind"]),
            condition=str(row["condition"]),
            clean_role_value=str(row["clean_role_value"]),
            alt_role_value=str(row["alt_role_value"]),
            clean_swap_token_id=int(row["clean_swap_token_id"]),
            alt_swap_token_id=int(row["alt_swap_token_id"]),
            max_abs_basis_cosine=float(row["max_abs_basis_cosine"]),
            is_geometry_skipped=bool(row["is_geometry_skipped"]),
            clean_gold_answer=str(row["clean_gold_answer"]),
            surgical_target_answer=str(row["surgical_target_answer"]),
            clean_pred_answer=str(row["clean_pred_answer"]),
            edited_pred_answer=str(row["edited_pred_answer"]),
            edited_constrained_pred_answer=str(row["edited_constrained_pred_answer"]),
            edited_top1_full_vocab_token_id=int(row["edited_top1_full_vocab_token_id"]),
            edited_top1_full_vocab_token_str=str(row["edited_top1_full_vocab_token_str"]),
            edited_top1_semantic_token_id=int(row["edited_top1_semantic_token_id"]),
            edited_top1_semantic_token_str=str(row["edited_top1_semantic_token_str"]),
            is_edited_greedy_in_domain=bool(row["is_edited_greedy_in_domain"]),
            is_clean_correct=bool(row["is_clean_correct"]),
            is_clean_correct_constrained=bool(row["is_clean_correct_constrained"]),
            hit_surgical_target=bool(row["hit_surgical_target"]),
            hit_surgical_target_constrained=bool(row["hit_surgical_target_constrained"]),
            preserved_clean_answer=bool(row["preserved_clean_answer"]),
            preserved_clean_answer_constrained=bool(row["preserved_clean_answer_constrained"]),
            clean_bridge_value=str(row["clean_bridge_value"]),
            target_bridge_value=str(row["target_bridge_value"]),
            verifier_layer=int(row["verifier_layer"]),
            verifier_site_name=str(row["verifier_site_name"]),
            is_verifier_site_unedited=bool(row["is_verifier_site_unedited"]),
            downstream_pred_bridge=str(row["downstream_pred_bridge"]),
            downstream_source_verified=bool(row["downstream_source_verified"]),
            nondescendant_slot_name=str(row["nondescendant_slot_name"]),
            nondescendant_tv_shift=float(row["nondescendant_tv_shift"]),
            mean_edit_l2_norm=float(row["mean_edit_l2_norm"]),
            mean_relative_edit_norm=float(row["mean_relative_edit_norm"]),
            achieved_layer_edit_l2_json=str(row["achieved_layer_edit_l2_json"]),
            max_abs_logit_diff_vs_clean=float(row["max_abs_logit_diff_vs_clean"]),
        )
        for row in df.to_dict(orient="records")
    ]


def _opt_float(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)  # type: ignore[arg-type]


def parse_lp_diagnostic_rows(raw_parquet: bytes) -> list[E0LPDiagnosticRecord]:
    df = pd.read_parquet(io.BytesIO(raw_parquet))
    if df.empty:
        raise CustodyVerificationError("e0_dev_eval_lp_diagnostics.parquet is empty")
    return [
        E0LPDiagnosticRecord(
            decoder_name=str(row["decoder_name"]),
            trial_id=str(row["trial_id"]),
            world_id=str(row["world_id"]),
            suite=str(row["suite"]),
            stratum=str(row["stratum"]),
            query_type=str(row["query_type"]),
            variant=str(row["variant"]),
            is_clue_ablated=bool(row["is_clue_ablated"]),
            scope_id=str(row["scope_id"]),
            lp_scope_type=str(row["lp_scope_type"]),
            conditioning_factors=tuple(str(x) for x in row["conditioning_factors"]),
            valid_support_size=int(row["valid_support_size"]),
            observed_roles=tuple(str(x) for x in row["observed_roles"]),
            n_observed_roles=int(row["n_observed_roles"]),
            n_world_roles=int(row["n_world_roles"]),
            all_roles_covered=bool(row["all_roles_covered"]),
            status=str(row["status"]),
            r_min_exact=_opt_float(row["r_min_exact"]),
            r_max_exact=_opt_float(row["r_max_exact"]),
            r_min_tv_relaxed=_opt_float(row["r_min_tv_relaxed"]),
            factor_union_upper_bound=_opt_float(row["factor_union_upper_bound"]),
            presolve_fallback_used=bool(row.get("presolve_fallback_used", False)),
        )
        for row in df.to_dict(orient="records")
    ]
