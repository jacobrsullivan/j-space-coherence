"""Deterministic offline scoring, split-provenance, and reconciliation logic for Phase `P0`.

Implements `implementation-plan-2026-11-28-v6-phase-p0-reproduction-and-harness.md`
(`BL-008`–`BL-027`):
- `score_p0_c2_from_observations`: reconstructs `P0-C2` sham bit-identity from archived per-prompt
  finite flags, hook call counts across all 7 band layers, and pin/stamp precheck status.
- `evaluate_p0_c3_readout`: binds `R2` ranks per lens to archived scoreable `(eval, item, intermediate)`
  keys + SHA-256 digests and real-format `<stem>_stamp.json` sidecar names (`BL-023`).
- `ExpectedSwapPopulation`, `derive_geometry_skip_flags`, & `reconcile_and_score_p0_c4`: enforces
  frozen `90 / 83 / 7 / 13 / (85,83,85)` identities, exact drop triples, finite layer-keyed cosines,
  and zero unexpected observed rows (`BL-023`).
- `evaluate_p0_c5_telemetry`: enforces matching `config_sha256`, row-level `(run_id, gpu_name)`
  binding, complete `96`-cell coverage, `40` distinct reference trials x `7` layers, and reconciles
  measured Parquet file bytes/trial against the telemetry row and `< 5,000` limit (`BL-024`).
- `evaluate_p0_c6_custody`: requires session-scoped verified custody and zero-burn teardown proof
  for the selected Ada and `A40` pods while ignoring unrelated historical pod losses (`BL-025`/`BL-026`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from lens_evals.causal_evals.runner import SwapTrial
from lens_evals.eval_utils import candidate_token_ids, resolve_swap_token, single_token_ids
from lens_evals.readout_evals.readout_eval_items import (
    MACRO_EVALS,
    READOUT_EVAL_SPECS,
    ReadoutEvalItem,
)
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_by_weighting

from jspace.provenance import extract_immutable_manifest_fields, normalize_artifact_digests
from jspace.schemas import RunManifest, SwapReconciliationRecord

EXPECTED_MACRO_EVALS: tuple[str, ...] = ("multihop", "multilingual", "typo", "association", "poetry")
PROBE_SWAP_VARIANTS: tuple[str, ...] = ("main", "answer_swap", "random_null")
DEFAULT_RECIPE_LAYERS: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 28)


def _canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# P0-C2: Per-prompt sham bit-identity observations & independent scorer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class P0C2PromptObservation:
    """Archived raw observation for one `P0-C2` sham-comparison prompt (`BL-022`)."""

    prompt_id: str
    clean_logits_finite: bool
    sham_logits_finite: bool
    max_abs_logit_diff: float
    hook_calls_by_layer: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "clean_logits_finite": self.clean_logits_finite,
            "sham_logits_finite": self.sham_logits_finite,
            "max_abs_logit_diff": self.max_abs_logit_diff,
            "hook_calls_by_layer": {str(k): int(v) for k, v in sorted(self.hook_calls_by_layer.items())},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> P0C2PromptObservation:
        return cls(
            prompt_id=str(raw["prompt_id"]),
            clean_logits_finite=bool(raw["clean_logits_finite"]),
            sham_logits_finite=bool(raw["sham_logits_finite"]),
            max_abs_logit_diff=float(raw["max_abs_logit_diff"]),
            hook_calls_by_layer={
                int(k): int(v) for k, v in dict(raw["hook_calls_by_layer"]).items()
            },
        )


@dataclass(frozen=True)
class P0C2Verdict:
    """Reconstructed `P0-C2` verdict (`BL-022`)."""

    passed: bool
    operator_name: str
    parameter_name: str
    parameter_value: float
    required_prompts: int
    prompts_checked: int
    unique_prompts_checked: int
    all_logits_finite: bool
    all_expected_hooks_exercised: bool
    max_abs_logit_diff: float
    threshold_max_abs_logit_diff: float
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_p0_c2_from_observations(
    observations: Sequence[P0C2PromptObservation],
    *,
    expected_layers: Sequence[int],
    required_prompts: int = 10,
    max_abs_logit_diff_threshold: float = 0.0,
    operator_name: str = "jspace_interpolated_swap",
    parameter_name: str = "alpha",
    parameter_value: float = 0.0,
    pin_verification_passed: bool = True,
    pin_verification_error: str | None = None,
) -> P0C2Verdict:
    """Independently score `P0-C2` from archived per-prompt observations (`BL-022`)."""
    failures: list[str] = []
    if not pin_verification_passed:
        failures.append(f"pin_verification_failed: {pin_verification_error or 'unspecified'}")

    exp_hook_map = {int(layer): 1 for layer in sorted(set(expected_layers))}
    if operator_name != "jspace_interpolated_swap" or parameter_name != "alpha" or parameter_value != 0.0:
        failures.append(
            f"invalid C2 operator metadata: ({operator_name}, {parameter_name}={parameter_value})"
        )

    n_checked = len(observations)
    unique_ids = {obs.prompt_id for obs in observations if obs.prompt_id.strip()}
    n_unique = len(unique_ids)
    if n_checked != required_prompts:
        failures.append(f"insufficient_or_excess_prompts: checked={n_checked}, required={required_prompts}")
    if n_unique != n_checked:
        failures.append(f"duplicate_or_empty_prompt_ids: unique={n_unique}, total={n_checked}")

    all_finite = True
    all_hooks_ok = True
    finite_diffs: list[float] = []

    for obs in observations:
        if (
            not obs.clean_logits_finite
            or not obs.sham_logits_finite
            or not math.isfinite(obs.max_abs_logit_diff)
            or obs.max_abs_logit_diff < 0.0
        ):
            all_finite = False
            failures.append(f"nonfinite_logits_or_diff on prompt {obs.prompt_id!r}")
        else:
            finite_diffs.append(float(obs.max_abs_logit_diff))

        norm_hooks = {int(k): int(v) for k, v in obs.hook_calls_by_layer.items()}
        if norm_hooks != exp_hook_map:
            all_hooks_ok = False
            failures.append(
                f"hook_calls_mismatch on {obs.prompt_id!r}: observed={norm_hooks}, expected={exp_hook_map}"
            )

    max_diff = max(finite_diffs) if (finite_diffs and all_finite and n_checked > 0) else float("nan")
    if math.isfinite(max_diff):
        if max_diff > max_abs_logit_diff_threshold:
            failures.append(
                f"max_abs_logit_diff {max_diff:.8g} > threshold {max_abs_logit_diff_threshold:.8g}"
            )
    else:
        failures.append("undefined_or_nonfinite_max_abs_logit_diff")

    return P0C2Verdict(
        passed=len(failures) == 0,
        operator_name=operator_name,
        parameter_name=parameter_name,
        parameter_value=float(parameter_value),
        required_prompts=int(required_prompts),
        prompts_checked=n_checked,
        unique_prompts_checked=n_unique,
        all_logits_finite=all_finite and (n_checked > 0),
        all_expected_hooks_exercised=all_hooks_ok and (n_checked > 0),
        max_abs_logit_diff=max_diff,
        threshold_max_abs_logit_diff=float(max_abs_logit_diff_threshold),
        failure_reasons=tuple(failures),
    )


# ---------------------------------------------------------------------------
# P0-C3: R2 split provenance, upstream sidecar stamp, and intermediate-bound scorer
# ---------------------------------------------------------------------------


def parse_upstream_fit_weights_stamp(stamp_path: str | Path | None) -> tuple[str, ...] | None:
    """Parse upstream `<stem>_stamp.json` (`jpp_cli.py` `fit-weights`) into item names (`BL-023`)."""
    if stamp_path is None:
        return None
    p = Path(stamp_path)
    if not p.is_file():
        return None
    payload = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("stage") != "fit-weights":
        raise ValueError(f"Stamp {p} is not a fit-weights stamp (stage={payload.get('stage')!r})")
    raw_names = payload.get("fitting_item_names")
    if not isinstance(raw_names, list) or not all(
        isinstance(nm, str) and nm.strip() for nm in raw_names
    ):
        raise ValueError(f"Stamp {p} has invalid fitting_item_names={raw_names!r}")
    return tuple(str(nm) for nm in raw_names)


def extract_expected_held_out_intermediate_keys(
    tokenizer: Any, held_out_items: Sequence[ReadoutEvalItem]
) -> tuple[tuple[str, str, str], ...]:
    """Compute pre-ranking scoreable `(eval_slug, item_name, intermediate)` triples (`BL-023`)."""
    triples: list[tuple[str, str, str]] = []
    for item in held_out_items:
        spec = READOUT_EVAL_SPECS[item.eval_slug]
        for inter in item.intermediates:
            c_ids = candidate_token_ids(
                tokenizer, inter, expand_order_ops_synonyms=spec.expand_order_ops_synonyms
            )
            if c_ids:
                triples.append((item.eval_slug, item.name, inter))
    return tuple(triples)


@dataclass(frozen=True)
class SplitProvenanceRecord:
    """Serialized split membership, scoreable intermediate keys, and overlap status (`BL-017`/`BL-023`)."""

    fit_item_keys: tuple[tuple[str, str], ...]
    held_out_item_keys: tuple[tuple[str, str], ...]
    held_out_intermediate_keys: tuple[tuple[str, str, str], ...]
    fit_keys_sha256: str
    held_out_keys_sha256: str
    held_out_intermediate_keys_sha256: str
    local_splits_disjoint: bool
    upstream_stamp_status: str  # "absent_at_pinned_revision" | "present" | "unresolved_lookup_error"
    original_fit_overlap: str  # "unverified_no_upstream_stamp" | "verified_disjoint" | "overlap_detected" | "unresolved_lookup_error"
    overlapping_upstream_keys: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["fit_item_keys"] = [list(k) for k in self.fit_item_keys]
        out["held_out_item_keys"] = [list(k) for k in self.held_out_item_keys]
        out["held_out_intermediate_keys"] = [list(k) for k in self.held_out_intermediate_keys]
        out["overlapping_upstream_keys"] = [list(k) for k in self.overlapping_upstream_keys]
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SplitProvenanceRecord:
        return cls(
            fit_item_keys=tuple((str(a), str(b)) for a, b in raw["fit_item_keys"]),
            held_out_item_keys=tuple((str(a), str(b)) for a, b in raw["held_out_item_keys"]),
            held_out_intermediate_keys=tuple(
                (str(a), str(b), str(c)) for a, b, c in raw["held_out_intermediate_keys"]
            ),
            fit_keys_sha256=str(raw["fit_keys_sha256"]),
            held_out_keys_sha256=str(raw["held_out_keys_sha256"]),
            held_out_intermediate_keys_sha256=str(raw["held_out_intermediate_keys_sha256"]),
            local_splits_disjoint=bool(raw["local_splits_disjoint"]),
            upstream_stamp_status=str(raw.get("upstream_stamp_status", "absent_at_pinned_revision")),
            original_fit_overlap=str(raw["original_fit_overlap"]),
            overlapping_upstream_keys=tuple(
                (str(a), str(b)) for a, b in raw["overlapping_upstream_keys"]
            ),
        )


def build_r2_split_provenance(
    fitting_items: Sequence[ReadoutEvalItem],
    held_out_items: Sequence[ReadoutEvalItem],
    *,
    held_out_intermediate_keys: Sequence[tuple[str, str, str]] | None = None,
    upstream_fitting_item_names: Sequence[str] | None = None,
    upstream_stamp_status: str = "absent_at_pinned_revision",
) -> SplitProvenanceRecord:
    """Hash local `fit:0`, `held-out:0`, and scoreable intermediates; check upstream stamp (`BL-023`)."""
    fit_keys = tuple((it.eval_slug, it.name) for it in fitting_items)
    hold_keys = tuple((it.eval_slug, it.name) for it in held_out_items)
    if held_out_intermediate_keys is None:
        inter_keys = tuple(
            (it.eval_slug, it.name, inter) for it in held_out_items for inter in it.intermediates
        )
    else:
        inter_keys = tuple((str(a), str(b), str(c)) for a, b, c in held_out_intermediate_keys)

    fit_sha = _canonical_json_sha256(fit_keys)
    hold_sha = _canonical_json_sha256(hold_keys)
    inter_sha = _canonical_json_sha256(inter_keys)
    local_disjoint = len(set(fit_keys) & set(hold_keys)) == 0

    if upstream_stamp_status == "unresolved_lookup_error":
        overlap_status = "unresolved_lookup_error"
        overlap_keys: tuple[tuple[str, str], ...] = ()
    elif upstream_fitting_item_names is None:
        overlap_status = "unverified_no_upstream_stamp"
        overlap_keys = ()
    else:
        if isinstance(upstream_fitting_item_names, (str, bytes)):
            raise TypeError("upstream_fitting_item_names must be a sequence of item-name strings, not a bare str")
        fit_name_set: set[str] = set()
        for entry in upstream_fitting_item_names:
            if not isinstance(entry, str) or not entry.strip():
                raise TypeError(
                    f"upstream_fitting_item_names entries must be non-empty str item names, got {entry!r}"
                )
            fit_name_set.add(entry)
        overlap = sorted((ev, nm) for (ev, nm) in hold_keys if nm in fit_name_set)
        overlap_keys = tuple(overlap)
        overlap_status = "verified_disjoint" if not overlap_keys else "overlap_detected"
        upstream_stamp_status = "present"

    return SplitProvenanceRecord(
        fit_item_keys=fit_keys,
        held_out_item_keys=hold_keys,
        held_out_intermediate_keys=inter_keys,
        fit_keys_sha256=fit_sha,
        held_out_keys_sha256=hold_sha,
        held_out_intermediate_keys_sha256=inter_sha,
        local_splits_disjoint=local_disjoint,
        upstream_stamp_status=upstream_stamp_status,
        original_fit_overlap=overlap_status,
        overlapping_upstream_keys=overlap_keys,
    )


@dataclass(frozen=True)
class P0C3Verdict:
    """Deterministic `P0-C3` readout reproduction verdict (`BL-012`, `BL-016`, `BL-017`, `BL-023`)."""

    passed: bool
    primary_weighting: str
    target_recall_at_10: float
    tolerance: float
    jpp_item_macro_recall_at_10: float
    jpp_pair_macro_recall_at_10: float
    logit_item_macro_recall_at_10: float
    logit_pair_macro_recall_at_10: float
    evaluated_evals: tuple[str, ...]
    split_provenance: SplitProvenanceRecord
    failure_reasons: tuple[str, ...]


def evaluate_p0_c3_readout(
    ranks_df: pd.DataFrame,
    split_provenance: SplitProvenanceRecord,
    *,
    expected_layers: Sequence[int] = DEFAULT_RECIPE_LAYERS,
    primary_weighting: str = "item",
    jpp_lens_name: str = "jpp",
    logit_lens_name: str = "logit",
    k: int = 10,
    target_recall_at_10: float = 0.55,
    tolerance: float = 0.005,
) -> tuple[P0C3Verdict, pd.DataFrame]:
    """Score `ranks_df`, reconciling complete `(eval, item, intermediate, layer)` keys per lens (`BL-023`)."""
    if primary_weighting not in ("item", "pair"):
        raise ValueError(f"primary_weighting must be 'item' or 'pair', got {primary_weighting!r}")
    if tuple(MACRO_EVALS) != EXPECTED_MACRO_EVALS:
        raise RuntimeError(f"Unexpected upstream MACRO_EVALS={MACRO_EVALS}")

    failures: list[str] = []

    recomputed_fit_sha = _canonical_json_sha256(split_provenance.fit_item_keys)
    recomputed_hold_sha = _canonical_json_sha256(split_provenance.held_out_item_keys)
    recomputed_inter_sha = _canonical_json_sha256(split_provenance.held_out_intermediate_keys)
    if recomputed_fit_sha != split_provenance.fit_keys_sha256:
        failures.append("fit_keys_sha256 mismatch in SplitProvenanceRecord")
    if recomputed_hold_sha != split_provenance.held_out_keys_sha256:
        failures.append("held_out_keys_sha256 mismatch in SplitProvenanceRecord")
    if recomputed_inter_sha != split_provenance.held_out_intermediate_keys_sha256:
        failures.append("held_out_intermediate_keys_sha256 mismatch in SplitProvenanceRecord")

    hold_item_set = set(split_provenance.held_out_item_keys)
    fit_item_set = set(split_provenance.fit_item_keys)
    hold_inter_set = set(split_provenance.held_out_intermediate_keys)
    if not hold_item_set or not hold_inter_set:
        failures.append("held_out_item_keys / held_out_intermediate_keys must be non-empty")
    if not split_provenance.local_splits_disjoint or (fit_item_set & hold_item_set):
        failures.append("local fit:0 and held-out:0 splits are not disjoint")
    projected_items = {(ev, it) for ev, it, _ in hold_inter_set}
    if projected_items != hold_item_set:
        failures.append(
            "held_out_intermediate_keys item projection disagrees with held_out_item_keys"
        )
    if split_provenance.upstream_stamp_status == "unresolved_lookup_error" or (
        split_provenance.original_fit_overlap == "unresolved_lookup_error"
    ):
        failures.append("upstream fitting stamp lookup was unresolved")
    if split_provenance.original_fit_overlap == "overlap_detected":
        failures.append(
            f"held-out split overlaps upstream fitting items: {split_provenance.overlapping_upstream_keys}"
        )
    if split_provenance.upstream_stamp_status == "absent_at_pinned_revision":
        if split_provenance.original_fit_overlap != "unverified_no_upstream_stamp":
            failures.append(
                f"absent upstream stamp must record 'unverified_no_upstream_stamp', got {split_provenance.original_fit_overlap!r}"
            )

    present_evals = tuple(sorted(set(ranks_df["eval"].astype(str).unique()))) if not ranks_df.empty else ()
    if set(present_evals) != set(EXPECTED_MACRO_EVALS):
        failures.append(
            f"evaluated evals {present_evals} != EXPECTED_MACRO_EVALS {EXPECTED_MACRO_EVALS}"
        )

    exp_layers = tuple(sorted(int(ly) for ly in set(expected_layers)))
    if not exp_layers:
        failures.append("expected_layers must be non-empty")

    expected_full_keys = {
        (ev, it, inter, ly) for (ev, it, inter) in hold_inter_set for ly in exp_layers
    }
    required_lenses = (jpp_lens_name, logit_lens_name)
    present_lenses = set(ranks_df["lens"].astype(str).unique()) if not ranks_df.empty else set()
    extra_lenses = sorted(present_lenses - set(required_lenses))
    if extra_lenses:
        failures.append(f"unexpected lenses in ranks_df: {extra_lenses}")

    for req_lens in required_lenses:
        l_df = ranks_df[ranks_df["lens"] == req_lens]
        if l_df.empty:
            failures.append(f"missing all rank rows for lens {req_lens!r}")
            continue
        if bool(l_df.duplicated(subset=["eval", "item", "intermediate", "layer"]).any()):
            failures.append(f"duplicate (eval, item, intermediate, layer) rows for lens {req_lens!r}")
        obs_keys = {
            (str(r.eval), str(r.item), str(r.intermediate), int(r.layer))
            for r in l_df[["eval", "item", "intermediate", "layer"]].itertuples(index=False)
        }
        missing_k = sorted(expected_full_keys - obs_keys)
        extra_k = sorted(obs_keys - expected_full_keys)
        if missing_k:
            failures.append(
                f"lens {req_lens!r} missing {len(missing_k)} expected (eval,item,intermediate,layer) keys: {missing_k[:5]}"
            )
        if extra_k:
            failures.append(
                f"lens {req_lens!r} has {len(extra_k)} unexpected/unarchived keys: {extra_k[:5]}"
            )
        if bool((l_df["rank"] < 1).any()) or bool(l_df["rank"].isna().any()):
            failures.append(f"lens {req_lens!r} contains invalid rank < 1 or NaN")

    pass_df = (
        pass_at_k_by_weighting(ranks_df, ks=[1, 5, k] if k not in (1, 5) else [1, 5, 10])
        if not ranks_df.empty
        else pd.DataFrame(columns=["eval", "lens", "k", "weighting", "pass_at_k"])
    )

    def _lookup(lens_name: str, weighting: str) -> float:
        sub = pass_df[
            (pass_df["eval"] == "macro")
            & (pass_df["lens"] == lens_name)
            & (pass_df["k"] == k)
            & (pass_df["weighting"] == weighting)
        ]
        if len(sub) != 1:
            return float("nan")
        return float(sub["pass_at_k"].iloc[0])

    jpp_item = _lookup(jpp_lens_name, "item")
    jpp_pair = _lookup(jpp_lens_name, "pair")
    logit_item = _lookup(logit_lens_name, "item")
    logit_pair = _lookup(logit_lens_name, "pair")

    primary_jpp = jpp_item if primary_weighting == "item" else jpp_pair
    primary_logit = logit_item if primary_weighting == "item" else logit_pair

    if math.isnan(primary_jpp) or math.isnan(primary_logit):
        failures.append(
            f"missing macro@{k} row for primary_weighting={primary_weighting!r} "
            f"(jpp={primary_jpp}, logit={primary_logit})"
        )
    else:
        low = target_recall_at_10 - tolerance
        high = target_recall_at_10 + tolerance
        if not (low - 1e-12 <= primary_jpp <= high + 1e-12):
            failures.append(
                f"primary {primary_weighting} macro@{k} {primary_jpp:.6f} outside [{low:.4f}, {high:.4f}]"
            )
        if not (primary_jpp > primary_logit):
            failures.append(
                f"primary {primary_weighting} macro@{k} jpp ({primary_jpp:.6f}) <= logit ({primary_logit:.6f})"
            )

    verdict = P0C3Verdict(
        passed=len(failures) == 0,
        primary_weighting=primary_weighting,
        target_recall_at_10=target_recall_at_10,
        tolerance=tolerance,
        jpp_item_macro_recall_at_10=jpp_item,
        jpp_pair_macro_recall_at_10=jpp_pair,
        logit_item_macro_recall_at_10=logit_item,
        logit_pair_macro_recall_at_10=logit_pair,
        evaluated_evals=present_evals,
        split_provenance=split_provenance,
        failure_reasons=tuple(failures),
    )
    return verdict, pass_df


# ---------------------------------------------------------------------------
# P0-C4: Frozen population identities, cosine-derived geometry skips & scorer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedSwapPopulation:
    """Frozen `probe-swap.json` & `Qwen/Qwen3.5-9B` population invariants (`BL-023`)."""

    dataset_sha256: str
    n_assigned: int
    n_common83: int
    excluded_item_ids: tuple[str, ...]
    expected_dropped_triples: tuple[tuple[str, str, str], ...]
    runnable_counts_by_variant: dict[str, int]

    @classmethod
    def from_config_dict(cls, raw: Mapping[str, Any]) -> ExpectedSwapPopulation:
        return cls(
            dataset_sha256=str(raw["dataset_sha256"]),
            n_assigned=int(raw["n_assigned"]),
            n_common83=int(raw["n_common83"]),
            excluded_item_ids=tuple(str(x) for x in raw["excluded_item_ids"]),
            expected_dropped_triples=tuple(
                (str(a), str(b), str(c)) for a, b, c in raw["expected_dropped_triples"]
            ),
            runnable_counts_by_variant={
                str(k): int(v) for k, v in dict(raw["runnable_counts_by_variant"]).items()
            },
        )


@dataclass(frozen=True)
class TokenizerSwapAudit:
    """Deterministic pre-execution replay of `SwapEvalRunner` token resolution (`BL-018`/`BL-023`)."""

    assigned_items: tuple[str, ...]
    item_categories: dict[str, str]
    runnable_keys: frozenset[tuple[str, str]]
    common83_items: frozenset[str]
    excluded_item_ids: frozenset[str]
    expected_dropped_triples: tuple[tuple[str, str, str], ...]
    exclusion_reasons_by_key: dict[tuple[str, str], str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "assigned_items": list(self.assigned_items),
            "item_categories": dict(self.item_categories),
            "runnable_keys": [list(k) for k in sorted(self.runnable_keys)],
            "common83_items": sorted(self.common83_items),
            "excluded_item_ids": sorted(self.excluded_item_ids),
            "expected_dropped_triples": [list(t3) for t3 in self.expected_dropped_triples],
            "exclusion_reasons_by_key": {
                f"{it}::{var}": reason
                for (it, var), reason in sorted(self.exclusion_reasons_by_key.items())
            },
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TokenizerSwapAudit:
        excl_by_key: dict[tuple[str, str], str] = {}
        for k_str, reason in dict(raw["exclusion_reasons_by_key"]).items():
            it, var = str(k_str).split("::", 1)
            excl_by_key[(it, var)] = str(reason)
        return cls(
            assigned_items=tuple(str(x) for x in raw["assigned_items"]),
            item_categories={str(k): str(v) for k, v in dict(raw["item_categories"]).items()},
            runnable_keys=frozenset((str(a), str(b)) for a, b in raw["runnable_keys"]),
            common83_items=frozenset(str(x) for x in raw["common83_items"]),
            excluded_item_ids=frozenset(str(x) for x in raw["excluded_item_ids"]),
            expected_dropped_triples=tuple(
                (str(a), str(b), str(c)) for a, b, c in raw["expected_dropped_triples"]
            ),
            exclusion_reasons_by_key=excl_by_key,
        )


def preaudit_probe_swap_tokenizer(
    tokenizer: Any,
    trials: Sequence[SwapTrial],
) -> TokenizerSwapAudit:
    """Replay upstream `SwapEvalRunner` single-token resolution over `trials` (`BL-018`)."""
    assigned_order: list[str] = []
    categories: dict[str, str] = {}
    dropped_triples: list[tuple[str, str, str]] = []
    runnable_keys: set[tuple[str, str]] = set()
    exclusion_reasons: dict[tuple[str, str], str] = {}
    has_single_baseline_by_item: dict[str, bool] = {}

    def _record_drop(ev: str, nm: str, concept: str) -> None:
        entry = (ev, nm, concept)
        if entry not in dropped_triples:
            dropped_triples.append(entry)

    for tr in trials:
        if tr.name not in categories:
            assigned_order.append(tr.name)
            categories[tr.name] = tr.category or ""

        src_id, _ = resolve_swap_token(tokenizer, tr.source)
        if src_id is None:
            _record_drop(tr.eval_slug, tr.name, tr.source)
        tgt_id, _ = resolve_swap_token(tokenizer, tr.target)
        if tgt_id is None:
            _record_drop(tr.eval_slug, tr.name, tr.target)

        if src_id is None or tgt_id is None:
            missing_parts = []
            if src_id is None:
                missing_parts.append(f"source:{tr.source}")
            if tgt_id is None:
                missing_parts.append(f"target:{tr.target}")
            exclusion_reasons[(tr.name, tr.variant)] = ",".join(missing_parts)
            continue

        succ_ids = single_token_ids(tokenizer, tr.success_surfaces)
        if not succ_ids:
            desc = f"success:{'|'.join(tr.success_surfaces[:3])}"
            _record_drop(tr.eval_slug, tr.name, desc)
            exclusion_reasons[(tr.name, tr.variant)] = desc
            continue

        base_ids = single_token_ids(tokenizer, tr.baseline_surfaces)
        has_single_baseline_by_item[tr.name] = len(base_ids) > 0
        runnable_keys.add((tr.name, tr.variant))

    common_items = frozenset(
        item
        for item in assigned_order
        if all((item, var) in runnable_keys for var in PROBE_SWAP_VARIANTS)
        and has_single_baseline_by_item.get(item, False)
    )
    excluded_ids = frozenset(set(assigned_order) - common_items)

    return TokenizerSwapAudit(
        assigned_items=tuple(assigned_order),
        item_categories=categories,
        runnable_keys=frozenset(runnable_keys),
        common83_items=common_items,
        excluded_item_ids=excluded_ids,
        expected_dropped_triples=tuple(dropped_triples),
        exclusion_reasons_by_key=exclusion_reasons,
    )


def derive_geometry_skip_flags(
    geometry_cosines_by_key: Mapping[tuple[str, str, str], Mapping[int, float]],
    *,
    runnable_keys: frozenset[tuple[str, str]],
    lenses: Sequence[str],
    band_layers: Sequence[int],
    near_parallel_abs_cosine: float = 0.999,
) -> tuple[dict[tuple[str, str, str], bool], list[str]]:
    """Derive `all_layers_near_parallel` from finite layer-keyed cosines (`BL-023`)."""
    errors: list[str] = []
    flags: dict[tuple[str, str, str], bool] = {}
    exp_layers = [int(ly) for ly in sorted(set(band_layers))]
    if not exp_layers:
        return {}, ["band_layers must be non-empty for geometry skip derivation"]

    expected_keys = {
        (item, variant, str(lens_name))
        for (item, variant) in runnable_keys
        for lens_name in lenses
    }
    extra_keys = sorted(set(geometry_cosines_by_key.keys()) - expected_keys)
    if extra_keys:
        errors.append(f"unexpected keys in geometry_cosines_by_key: {extra_keys[:5]}")

    for key in sorted(expected_keys):
        if key not in geometry_cosines_by_key:
            errors.append(f"missing geometry cosine entry for runnable key {key}")
            continue
        layer_map = {int(k): float(v) for k, v in geometry_cosines_by_key[key].items()}
        if sorted(layer_map.keys()) != exp_layers:
            errors.append(
                f"geometry cosine layers {sorted(layer_map.keys())} != {exp_layers} for {key}"
            )
            continue
        vals = [layer_map[ly] for ly in exp_layers]
        if not all(math.isfinite(v) and -1e-6 <= v <= 1.0 + 1e-4 for v in vals):
            errors.append(f"non-finite or out-of-range geometry cosine on {key}: {vals}")
            continue
        flags[key] = all(v > near_parallel_abs_cosine for v in vals)

    return flags, errors


@dataclass(frozen=True)
class P0C4Verdict:
    """Reconciled `R3` (`P0-C4`) evaluation outcome (`BL-008`, `BL-013`, `BL-014`, `BL-018`, `BL-023`)."""

    status: str  # "passed" | "failed" | "incomplete"
    primary_lens: str
    primary_scale: float
    n_assigned: int
    n_common_scorable: int
    n_excluded_items: int
    n_expected_drop_triples: int
    n_observed_drop_triples: int
    n_eligible_common: int
    rates_conditional_common: dict[str, float]
    rates_observed_all_assigned: dict[str, float]
    rates_common_all_assigned: dict[str, float]
    counts_by_variant: dict[str, dict[str, int]]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reconcile_and_score_p0_c4(
    *,
    raw_trials_df: pd.DataFrame,
    clean_baseline_word_ranks: Mapping[str, int],
    clean_success_word_ranks: Mapping[str, int],
    tokenizer_audit: TokenizerSwapAudit,
    observed_dropped_triples: Sequence[tuple[str, str, str]],
    geometry_all_parallel_keys: Mapping[tuple[str, str, str], bool],
    lenses: Sequence[str],
    scales: Sequence[float],
    expected_population: ExpectedSwapPopulation | None = None,
    observed_dataset_sha256: str | None = None,
    geometry_validation_errors: Sequence[str] = (),
    primary_lens: str = "jpp",
    primary_scale: float = 2.0,
    answer_swap_min: float = 0.25,
    main_minus_null_min: float = 0.10,
    random_null_max: float = 0.05,
    operator_name: str = "upstream_scaled_clamp_swap",
    parameter_name: str = "scale",
) -> tuple[P0C4Verdict, list[SwapReconciliationRecord], pd.DataFrame]:
    """Reconcile all `assigned x 3 x L x S` cells and compute the `P0-C4` verdict (`BL-018`/`BL-023`)."""
    incomplete_reasons: list[str] = list(geometry_validation_errors)
    assigned_items = tokenizer_audit.assigned_items
    assigned_set = set(assigned_items)
    n_assigned = len(assigned_items)

    missing_clean_b = sorted(assigned_set - set(clean_baseline_word_ranks.keys()))
    extra_clean_b = sorted(set(clean_baseline_word_ranks.keys()) - assigned_set)
    missing_clean_s = sorted(assigned_set - set(clean_success_word_ranks.keys()))
    extra_clean_s = sorted(set(clean_success_word_ranks.keys()) - assigned_set)
    if missing_clean_b or extra_clean_b:
        incomplete_reasons.append(
            f"clean_baseline_word_ranks key mismatch: missing={missing_clean_b}, extra={extra_clean_b}"
        )
    if missing_clean_s or extra_clean_s:
        incomplete_reasons.append(
            f"clean_success_word_ranks key mismatch: missing={missing_clean_s}, extra={extra_clean_s}"
        )

    obs_triples_set = {(str(a), str(b), str(c)) for a, b, c in observed_dropped_triples}
    exp_triples_set = set(tokenizer_audit.expected_dropped_triples)
    if obs_triples_set != exp_triples_set:
        incomplete_reasons.append(
            f"dropped_concepts triple mismatch: expected {len(exp_triples_set)}, "
            f"observed {len(obs_triples_set)}; sym_diff={sorted(obs_triples_set ^ exp_triples_set)}"
        )

    obs_dropped_ids = {tr[1] for tr in obs_triples_set}
    if obs_dropped_ids != set(tokenizer_audit.excluded_item_ids):
        incomplete_reasons.append(
            f"projected dropped item IDs {sorted(obs_dropped_ids)} != "
            f"expected excluded_item_ids {sorted(tokenizer_audit.excluded_item_ids)}"
        )

    if expected_population is not None:
        if observed_dataset_sha256 != expected_population.dataset_sha256:
            incomplete_reasons.append(
                f"probe-swap dataset_sha256 {observed_dataset_sha256!r} != frozen {expected_population.dataset_sha256!r}"
            )
        if n_assigned != expected_population.n_assigned:
            incomplete_reasons.append(
                f"n_assigned {n_assigned} != frozen {expected_population.n_assigned}"
            )
        if len(tokenizer_audit.common83_items) != expected_population.n_common83:
            incomplete_reasons.append(
                f"n_common83 {len(tokenizer_audit.common83_items)} != frozen {expected_population.n_common83}"
            )
        frozen_excl_ids = set(expected_population.excluded_item_ids)
        if set(tokenizer_audit.excluded_item_ids) != frozen_excl_ids or obs_dropped_ids != frozen_excl_ids:
            incomplete_reasons.append(
                f"excluded_item_ids mismatch vs frozen population: replay={sorted(tokenizer_audit.excluded_item_ids)}, "
                f"observed={sorted(obs_dropped_ids)}, frozen={sorted(frozen_excl_ids)}"
            )
        frozen_triples = set(expected_population.expected_dropped_triples)
        if exp_triples_set != frozen_triples or obs_triples_set != frozen_triples:
            incomplete_reasons.append(
                f"dropped_triples mismatch vs frozen population: sym_diff_replay={sorted(exp_triples_set ^ frozen_triples)}, "
                f"sym_diff_obs={sorted(obs_triples_set ^ frozen_triples)}"
            )
        for var in PROBE_SWAP_VARIANTS:
            obs_runnable_n = sum(1 for (_, v) in tokenizer_audit.runnable_keys if v == var)
            exp_runnable_n = int(expected_population.runnable_counts_by_variant.get(var, -1))
            if obs_runnable_n != exp_runnable_n:
                incomplete_reasons.append(
                    f"runnable count for variant {var!r}: {obs_runnable_n} != frozen {exp_runnable_n}"
                )

    key_cols = ["item", "variant", "lens", "scale"]
    if not raw_trials_df.empty:
        dup_mask = raw_trials_df.duplicated(subset=key_cols, keep=False)
        if bool(dup_mask.any()):
            dups = raw_trials_df.loc[dup_mask, key_cols].to_dict(orient="records")
            incomplete_reasons.append(f"duplicate trial rows detected: {dups[:5]}")

    allowed_lenses = {str(l_nm) for l_nm in lenses}
    allowed_scales = {float(sc) for sc in scales}
    raw_lookup: dict[tuple[str, str, str, float], Mapping[str, Any]] = {}
    unexpected_observed: list[tuple[str, str, str, float]] = []

    for row in raw_trials_df.to_dict(orient="records"):
        key = (str(row["item"]), str(row["variant"]), str(row["lens"]), float(row["scale"]))
        if (
            key[0] not in assigned_set
            or key[1] not in PROBE_SWAP_VARIANTS
            or key[2] not in allowed_lenses
            or key[3] not in allowed_scales
            or (key[0], key[1]) not in tokenizer_audit.runnable_keys
        ):
            unexpected_observed.append(key)
        if key not in raw_lookup:
            raw_lookup[key] = row

    if unexpected_observed:
        incomplete_reasons.append(
            f"unexpected observed trial rows ({len(unexpected_observed)}): {unexpected_observed[:5]}"
        )

    reconciled_records: list[SwapReconciliationRecord] = []
    unexpected_missing: list[tuple[str, str, str, float]] = []

    for lens_name in lenses:
        for scale in scales:
            scale_f = float(scale)
            for item in assigned_items:
                in_common = item in tokenizer_audit.common83_items
                c_base_rank = int(clean_baseline_word_ranks.get(item, -1))
                c_succ_rank = int(clean_success_word_ranks.get(item, -1))
                cat = tokenizer_audit.item_categories.get(item, "")

                for variant in PROBE_SWAP_VARIANTS:
                    runnable = (item, variant) in tokenizer_audit.runnable_keys
                    all_parallel = bool(
                        geometry_all_parallel_keys.get((item, variant, str(lens_name)), False)
                    )
                    raw_row = raw_lookup.get((item, variant, str(lens_name), scale_f))

                    if not runnable:
                        reconciled_records.append(
                            SwapReconciliationRecord(
                                eval_slug="probe-swap",
                                item=item,
                                category=cat,
                                variant=variant,
                                lens=str(lens_name),
                                operator_name=operator_name,
                                parameter_name=parameter_name,
                                parameter_value=scale_f,
                                in_common83=in_common,
                                runnable_by_tokenizer=False,
                                all_layers_near_parallel=False,
                                row_status="excluded_multi_token",
                                clean_baseline_word_rank=c_base_rank,
                                clean_success_word_rank=c_succ_rank,
                                success_word_rank=-1,
                                baseline_word_rank=-1,
                                success_word_top1=False,
                                success_word_top5=False,
                                n_swapped_layers=0,
                                n_skipped_layers=0,
                                edit_norm_ratio=0.0,
                                exclusion_detail=tokenizer_audit.exclusion_reasons_by_key.get(
                                    (item, variant), "multi_token"
                                ),
                            )
                        )
                    elif raw_row is not None:
                        s_w_rank = int(raw_row["success_word_rank"])
                        b_w_rank = int(raw_row["baseline_word_rank"])
                        reconciled_records.append(
                            SwapReconciliationRecord(
                                eval_slug=str(raw_row.get("eval", "probe-swap")),
                                item=item,
                                category=cat,
                                variant=variant,
                                lens=str(lens_name),
                                operator_name=operator_name,
                                parameter_name=parameter_name,
                                parameter_value=scale_f,
                                in_common83=in_common,
                                runnable_by_tokenizer=True,
                                all_layers_near_parallel=all_parallel,
                                row_status="observed",
                                clean_baseline_word_rank=int(
                                    raw_row.get("clean_baseline_word_rank", c_base_rank)
                                ),
                                clean_success_word_rank=int(
                                    raw_row.get("clean_success_word_rank", c_succ_rank)
                                ),
                                success_word_rank=s_w_rank,
                                baseline_word_rank=b_w_rank,
                                success_word_top1=bool(s_w_rank == 1),
                                success_word_top5=bool(1 <= s_w_rank <= 5),
                                n_swapped_layers=int(raw_row.get("n_swapped_layers", 0)),
                                n_skipped_layers=int(raw_row.get("n_skipped_layers", 0)),
                                edit_norm_ratio=float(raw_row.get("edit_norm_ratio", 0.0)),
                            )
                        )
                    elif all_parallel:
                        reconciled_records.append(
                            SwapReconciliationRecord(
                                eval_slug="probe-swap",
                                item=item,
                                category=cat,
                                variant=variant,
                                lens=str(lens_name),
                                operator_name=operator_name,
                                parameter_name=parameter_name,
                                parameter_value=scale_f,
                                in_common83=in_common,
                                runnable_by_tokenizer=True,
                                all_layers_near_parallel=True,
                                row_status="skipped_all_layers_near_parallel",
                                clean_baseline_word_rank=c_base_rank,
                                clean_success_word_rank=c_succ_rank,
                                success_word_rank=-1,
                                baseline_word_rank=-1,
                                success_word_top1=False,
                                success_word_top5=False,
                                n_swapped_layers=0,
                                n_skipped_layers=7,
                                edit_norm_ratio=0.0,
                                exclusion_detail="all_band_layers_abs_cos_gt_threshold",
                            )
                        )
                    else:
                        unexpected_missing.append((item, variant, str(lens_name), scale_f))
                        reconciled_records.append(
                            SwapReconciliationRecord(
                                eval_slug="probe-swap",
                                item=item,
                                category=cat,
                                variant=variant,
                                lens=str(lens_name),
                                operator_name=operator_name,
                                parameter_name=parameter_name,
                                parameter_value=scale_f,
                                in_common83=in_common,
                                runnable_by_tokenizer=True,
                                all_layers_near_parallel=False,
                                row_status="missing_unexpected",
                                clean_baseline_word_rank=c_base_rank,
                                clean_success_word_rank=c_succ_rank,
                                success_word_rank=-1,
                                baseline_word_rank=-1,
                                success_word_top1=False,
                                success_word_top5=False,
                                n_swapped_layers=0,
                                n_skipped_layers=0,
                                edit_norm_ratio=0.0,
                                exclusion_detail="missing_without_geometry_evidence",
                            )
                        )

    if unexpected_missing:
        incomplete_reasons.append(
            f"unexpected missing runnable rows ({len(unexpected_missing)}): {unexpected_missing[:5]}"
        )

    eligible_common_items = frozenset(
        item
        for item in tokenizer_audit.common83_items
        if clean_baseline_word_ranks.get(item, -1) == 1
    )
    n_elig = len(eligible_common_items)
    if n_elig == 0:
        incomplete_reasons.append("zero clean-eligible items in common83 set (N_elig == 0)")

    rec_df = pd.DataFrame([r.to_row_dict() for r in reconciled_records])
    summary_rows: list[dict[str, Any]] = []
    if not rec_df.empty:
        for (lens_name, scale_val, variant), grp in rec_df.groupby(
            ["lens", "parameter_value", "variant"], sort=True
        ):
            elig_grp = grp[grp["item"].isin(eligible_common_items)]
            common_grp = grp[grp["in_common83"]]
            hits_elig = int(elig_grp["success_word_top1"].sum())
            hits_obs_all = int(grp["success_word_top1"].sum())
            hits_common_all = int(common_grp["success_word_top1"].sum())
            n_runnable = int(grp["runnable_by_tokenizer"].sum())
            n_observed = int((grp["row_status"] == "observed").sum())
            n_geom_skip = int((grp["row_status"] == "skipped_all_layers_near_parallel").sum())
            n_missing = int((grp["row_status"] == "missing_unexpected").sum())

            summary_rows.append(
                {
                    "lens": str(lens_name),
                    "scale": float(scale_val),
                    "variant": str(variant),
                    "n_assigned": n_assigned,
                    "n_runnable_by_tokenizer": n_runnable,
                    "n_observed": n_observed,
                    "n_geometry_skipped": n_geom_skip,
                    "n_missing_unexpected": n_missing,
                    "n_common83": len(tokenizer_audit.common83_items),
                    "n_eligible_common83": n_elig,
                    "hits_eligible_common83": hits_elig,
                    "hits_observed_all_assigned": hits_obs_all,
                    "hits_common83_all_assigned": hits_common_all,
                    "conditional_common83_rate": (hits_elig / n_elig) if n_elig > 0 else float("nan"),
                    "observed_all_assigned_rate": (
                        hits_obs_all / n_assigned if n_assigned > 0 else float("nan")
                    ),
                    "common83_all_assigned_rate": (
                        hits_common_all / n_assigned if n_assigned > 0 else float("nan")
                    ),
                }
            )
    summary_df = pd.DataFrame(summary_rows)

    primary_sub = (
        summary_df[
            (summary_df["lens"] == primary_lens)
            & (summary_df["scale"].sub(float(primary_scale)).abs() < 1e-9)
        ]
        if not summary_df.empty
        else pd.DataFrame()
    )
    cond_rates: dict[str, float] = {}
    obs_rates: dict[str, float] = {}
    common_rates: dict[str, float] = {}
    counts_map: dict[str, dict[str, int]] = {}

    for var in PROBE_SWAP_VARIANTS:
        vrow = primary_sub[primary_sub["variant"] == var] if not primary_sub.empty else pd.DataFrame()
        if len(vrow) != 1:
            incomplete_reasons.append(
                f"missing primary summary row for lens={primary_lens}, scale={primary_scale}, variant={var}"
            )
            continue
        r0 = vrow.iloc[0]
        cond_rates[var] = float(r0["conditional_common83_rate"])
        obs_rates[var] = float(r0["observed_all_assigned_rate"])
        common_rates[var] = float(r0["common83_all_assigned_rate"])
        counts_map[var] = {
            "n_assigned": int(r0["n_assigned"]),
            "n_runnable_by_tokenizer": int(r0["n_runnable_by_tokenizer"]),
            "n_observed": int(r0["n_observed"]),
            "n_geometry_skipped": int(r0["n_geometry_skipped"]),
            "n_missing_unexpected": int(r0["n_missing_unexpected"]),
            "n_eligible_common83": int(r0["n_eligible_common83"]),
            "hits_eligible_common83": int(r0["hits_eligible_common83"]),
            "hits_observed_all_assigned": int(r0["hits_observed_all_assigned"]),
            "hits_common83_all_assigned": int(r0["hits_common83_all_assigned"]),
        }

    if incomplete_reasons:
        return (
            P0C4Verdict(
                status="incomplete",
                primary_lens=primary_lens,
                primary_scale=float(primary_scale),
                n_assigned=n_assigned,
                n_common_scorable=len(tokenizer_audit.common83_items),
                n_excluded_items=len(tokenizer_audit.excluded_item_ids),
                n_expected_drop_triples=len(exp_triples_set),
                n_observed_drop_triples=len(obs_triples_set),
                n_eligible_common=n_elig,
                rates_conditional_common=cond_rates,
                rates_observed_all_assigned=obs_rates,
                rates_common_all_assigned=common_rates,
                counts_by_variant=counts_map,
                reasons=tuple(incomplete_reasons),
            ),
            reconciled_records,
            summary_df,
        )

    threshold_failures: list[str] = []
    ans_rate = cond_rates["answer_swap"]
    main_rate = cond_rates["main"]
    null_rate = cond_rates["random_null"]

    if not (ans_rate >= answer_swap_min - 1e-12):
        threshold_failures.append(
            f"answer_swap rate {ans_rate:.6f} < minimum {answer_swap_min:.4f}"
        )
    if not ((main_rate - null_rate) >= main_minus_null_min - 1e-12):
        threshold_failures.append(
            f"main - random_null ({main_rate - null_rate:.6f}) < minimum {main_minus_null_min:.4f}"
        )
    if not (null_rate <= random_null_max + 1e-12):
        threshold_failures.append(
            f"random_null rate {null_rate:.6f} > maximum {random_null_max:.4f}"
        )

    status = "passed" if not threshold_failures else "failed"
    return (
        P0C4Verdict(
            status=status,
            primary_lens=primary_lens,
            primary_scale=float(primary_scale),
            n_assigned=n_assigned,
            n_common_scorable=len(tokenizer_audit.common83_items),
            n_excluded_items=len(tokenizer_audit.excluded_item_ids),
            n_expected_drop_triples=len(exp_triples_set),
            n_observed_drop_triples=len(obs_triples_set),
            n_eligible_common=n_elig,
            rates_conditional_common=cond_rates,
            rates_observed_all_assigned=obs_rates,
            rates_common_all_assigned=common_rates,
            counts_by_variant=counts_map,
            reasons=tuple(threshold_failures),
        ),
        reconciled_records,
        summary_df,
    )


# ---------------------------------------------------------------------------
# P0-C5: Distinct-trial 96-cell telemetry scorer with measured file byte reconciliation
# ---------------------------------------------------------------------------


def compute_usd_per_1000_trials(
    hourly_rate_usd: float, timed_seconds: float, completed_examples: int
) -> float:
    """Compute `hourly_rate * timed_seconds * 1000 / (3600 * completed_examples)` (`P0-C5`)."""
    if (
        completed_examples <= 0
        or not math.isfinite(timed_seconds)
        or timed_seconds <= 0.0
        or not math.isfinite(hourly_rate_usd)
        or hourly_rate_usd <= 0.0
    ):
        return float("nan")
    return float(hourly_rate_usd * timed_seconds * 1000.0 / (3600.0 * completed_examples))


@dataclass(frozen=True)
class P0C5Verdict:
    """`P0-C5` two-device telemetry comparison verdict (`BL-010`, `BL-024`)."""

    status: str  # "passed" | "failed" | "pending"
    measured_gpus: tuple[str, ...]
    unmeasured_l40s: bool
    usd_per_1000_by_gpu: dict[str, float]
    parquet_bytes_by_gpu: dict[str, float]
    peak_reserved_gib_by_gpu: dict[str, float]
    reasons: tuple[str, ...]


def expected_telemetry_grid_keys(grid_cfg: Mapping[str, Any]) -> frozenset[tuple[int, int, str, str]]:
    """Build the 96-cell Cartesian product of `(prompt_length, batch_size, lens_residency, mode)`."""
    return frozenset(
        (int(pl), int(bs), str(res), str(md))
        for pl in grid_cfg["prompt_lengths"]
        for bs in grid_cfg["batch_sizes"]
        for res in grid_cfg["lens_residency"]
        for md in grid_cfg["modes"]
    )


def evaluate_p0_c5_telemetry(
    telemetry_by_device: Mapping[str, pd.DataFrame],
    *,
    expected_grid_keys: frozenset[tuple[int, int, str, str]] | None = None,
    expected_config_sha256: str | None = None,
    observed_config_sha256_by_device: Mapping[str, str] | None = None,
    expected_run_id_by_device: Mapping[str, str] | None = None,
    expected_hourly_rate_by_device: Mapping[str, float | None] | None = None,
    measured_ref_bytes_by_device: Mapping[str, float] | None = None,
    prompt_length: int = 512,
    batch_size: int = 4,
    lens_residency: str = "selective_7_layers",
    mode: str = "jpp_swap_hook_plus_readout",
    expected_completed_examples: int = 40,
    expected_timed_iters: int = 10,
    expected_warmup_iters: int | None = None,
    expected_layers_per_trial: int = 7,
    max_parquet_bytes_per_trial: float = 5000.0,
    max_peak_reserved_gib: float = 36.0,
) -> P0C5Verdict:
    """Score `P0-C5` across `A40` + (`L40S` or `RTX 6000 Ada`), verifying explicit measurement columns, iteration counts, ledger hourly rates, and measured Parquet bytes (`BL-024`)."""
    measured = tuple(telemetry_by_device.keys())
    has_a40 = any("A40" in g for g in measured)
    has_l40s = any("L40S" in g for g in measured)
    has_6000_ada = any("6000 Ada" in g for g in measured)

    required_cols: tuple[str, ...] = (
        "gpu_name",
        "hourly_rate_usd",
        "prompt_length",
        "batch_size",
        "lens_residency",
        "mode",
        "status",
        "timed_iters",
        "completed_examples",
        "unique_trials_measured",
        "layers_per_trial",
        "timed_seconds",
        "gpu_timed_seconds",
        "peak_vram_reserved_gib",
        "parquet_bytes_per_trial",
        "usd_per_1000_trials",
    )

    def _safe_int(val: Any) -> int | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fval) or int(fval) != fval:
            return None
        return int(fval)

    def _safe_float(val: Any) -> float:
        if val is None or isinstance(val, bool):
            return float("nan")
        try:
            return float(val)
        except (TypeError, ValueError):
            return float("nan")

    usd_map: dict[str, float] = {}
    bytes_map: dict[str, float] = {}
    vram_map: dict[str, float] = {}
    reasons: list[str] = []
    pending_reasons: list[str] = []

    if expected_config_sha256 is not None:
        if observed_config_sha256_by_device is None:
            reasons.append("missing observed_config_sha256_by_device for C5 config check")
        else:
            for gpu_label in measured:
                obs_sha = observed_config_sha256_by_device.get(gpu_label)
                if obs_sha != expected_config_sha256:
                    reasons.append(
                        f"{gpu_label}: config_sha256 {obs_sha!r} != expected {expected_config_sha256!r}"
                    )

    for gpu_label, df in telemetry_by_device.items():
        if df.empty:
            reasons.append(f"{gpu_label}: empty telemetry DataFrame")
            continue

        needed_cols = list(required_cols)
        if expected_warmup_iters is not None:
            needed_cols.append("warmup_iters")
        if expected_run_id_by_device is not None:
            needed_cols.append("run_id")

        missing_cols = [c for c in needed_cols if c not in df.columns]
        if missing_cols:
            reasons.append(
                f"{gpu_label}: missing required telemetry column(s) {missing_cols} in telemetry_grid.parquet"
            )
            continue

        # Bind every row's `gpu_name`, `run_id`, and `hourly_rate_usd` (`BL-024`)
        obs_gpus = sorted(set(df["gpu_name"].astype(str).unique()))
        if obs_gpus != [gpu_label]:
            reasons.append(
                f"{gpu_label}: telemetry rows contain mismatched gpu_name values {obs_gpus}"
            )

        if expected_run_id_by_device is not None:
            exp_rid = expected_run_id_by_device.get(gpu_label)
            obs_rids = sorted(set(df["run_id"].astype(str).unique()))
            if obs_rids != [str(exp_rid)]:
                reasons.append(
                    f"{gpu_label}: telemetry rows run_id {obs_rids} != manifest run_id {exp_rid!r}"
                )

        rates_col = [_safe_float(v) for v in df["hourly_rate_usd"].tolist()]
        if not rates_col or not all(math.isfinite(v) and v > 0.0 for v in rates_col):
            reasons.append(f"{gpu_label}: non-finite or non-positive hourly_rate_usd in grid")
        elif max(rates_col) - min(rates_col) > 1e-6:
            reasons.append(f"{gpu_label}: inconsistent hourly_rate_usd values across grid rows")
        elif expected_hourly_rate_by_device is not None:
            exp_rate = expected_hourly_rate_by_device.get(gpu_label)
            if exp_rate is None or not (math.isfinite(float(exp_rate)) and float(exp_rate) > 0.0):
                pending_reasons.append(
                    f"{gpu_label}: missing ledger pod allocation cost_per_hr for rate verification"
                )
            elif abs(rates_col[0] - float(exp_rate)) > 1e-6:
                reasons.append(
                    f"{gpu_label}: telemetry hourly_rate_usd {rates_col[0]:.4f} != "
                    f"allocated pod ledger cost_per_hr {float(exp_rate):.4f}"
                )

        cell_cols = ["prompt_length", "batch_size", "lens_residency", "mode"]
        if bool(df.duplicated(subset=cell_cols).any()):
            reasons.append(f"{gpu_label}: duplicate telemetry grid cells")

        if expected_grid_keys is not None:
            obs_grid: set[tuple[int, int, str, str]] = set()
            bad_coord_rows = 0
            for r_dict in df[cell_cols].to_dict(orient="records"):
                r_pl = _safe_int(r_dict["prompt_length"])
                r_bs = _safe_int(r_dict["batch_size"])
                if r_pl is None or r_bs is None:
                    bad_coord_rows += 1
                    continue
                obs_grid.add((r_pl, r_bs, str(r_dict["lens_residency"]), str(r_dict["mode"])))
            if bad_coord_rows > 0:
                reasons.append(f"{gpu_label}: {bad_coord_rows} row(s) with non-integer grid coordinates")
            if obs_grid != expected_grid_keys:
                missing_c = len(expected_grid_keys - obs_grid)
                extra_c = len(obs_grid - expected_grid_keys)
                reasons.append(
                    f"{gpu_label}: incomplete/mismatched grid coverage (observed={len(obs_grid)}, "
                    f"expected={len(expected_grid_keys)}, missing={missing_c}, extra={extra_c})"
                )
            bad_statuses = sorted(set(df["status"].astype(str).unique()) - {"ok", "oom"})
            if bad_statuses:
                reasons.append(f"{gpu_label}: invalid cell statuses {bad_statuses}")

        # Full-grid per-cell measurement, iteration-count, and cost validation across all rows (`WS1f.4`, `BL-024`):
        # NO `.get(...)` fallback substitutions permitted!
        for row_dict in df.to_dict(orient="records"):
            c_pl = _safe_int(row_dict["prompt_length"])
            c_bs = _safe_int(row_dict["batch_size"])
            c_id = (
                c_pl if c_pl is not None else -1,
                c_bs if c_bs is not None else -1,
                str(row_dict["lens_residency"]),
                str(row_dict["mode"]),
            )
            r_status = str(row_dict["status"])
            if r_status == "oom":
                oom_comp = _safe_int(row_dict["completed_examples"])
                oom_uniq = _safe_int(row_dict["unique_trials_measured"])
                if oom_comp != 0 or oom_uniq != 0:
                    reasons.append(
                        f"{gpu_label}: oom cell {c_id} must have 0 completed/unique trials "
                        f"(got completed={oom_comp}, unique={oom_uniq})"
                    )
                continue
            if r_status != "ok":
                reasons.append(f"{gpu_label}: cell {c_id} has invalid status {r_status!r}")
                continue
            if c_bs is None or c_bs <= 0:
                reasons.append(f"{gpu_label}: ok cell {c_id} invalid batch_size={row_dict['batch_size']!r}")
                continue

            c_iters = _safe_int(row_dict["timed_iters"])
            if c_iters != expected_timed_iters:
                reasons.append(
                    f"{gpu_label}: ok cell {c_id} timed_iters={c_iters} != expected {expected_timed_iters}"
                )

            if expected_warmup_iters is not None:
                c_warm = _safe_int(row_dict["warmup_iters"])
                if c_warm != expected_warmup_iters:
                    reasons.append(
                        f"{gpu_label}: ok cell {c_id} warmup_iters={c_warm} != expected {expected_warmup_iters}"
                    )

            c_comp = _safe_int(row_dict["completed_examples"])
            exp_cell_comp = c_bs * expected_timed_iters
            if c_comp is None or c_comp <= 0 or c_comp != exp_cell_comp:
                reasons.append(
                    f"{gpu_label}: ok cell {c_id} completed_examples={c_comp} != "
                    f"batch_size({c_bs}) * expected_timed_iters({expected_timed_iters})={exp_cell_comp}"
                )

            c_uniq = _safe_int(row_dict["unique_trials_measured"])
            if c_uniq is None or c_comp is None or c_uniq != c_comp:
                reasons.append(
                    f"{gpu_label}: ok cell {c_id} unique_trials_measured={c_uniq} != completed_examples={c_comp}"
                )

            exp_cell_layers = 0 if c_id[3] == "base_forward" else expected_layers_per_trial
            c_layers = _safe_int(row_dict["layers_per_trial"])
            if c_layers != exp_cell_layers:
                reasons.append(
                    f"{gpu_label}: ok cell {c_id} layers_per_trial={c_layers} != expected {exp_cell_layers}"
                )

            c_tsec = _safe_float(row_dict["timed_seconds"])
            c_gsec = _safe_float(row_dict["gpu_timed_seconds"])
            c_vram = _safe_float(row_dict["peak_vram_reserved_gib"])
            if not (
                math.isfinite(c_tsec)
                and c_tsec > 0.0
                and math.isfinite(c_gsec)
                and c_gsec > 0.0
                and math.isfinite(c_vram)
                and c_vram > 0.0
            ):
                reasons.append(
                    f"{gpu_label}: ok cell {c_id} non-finite or non-positive timing/VRAM "
                    f"(timed={c_tsec}, gpu={c_gsec}, vram={c_vram})"
                )

            c_pbytes = _safe_float(row_dict["parquet_bytes_per_trial"])
            if c_id[3] == "base_forward":
                if not (math.isfinite(c_pbytes) and c_pbytes == 0.0):
                    reasons.append(
                        f"{gpu_label}: base_forward cell {c_id} parquet_bytes_per_trial={c_pbytes} != 0.0"
                    )
            elif not (math.isfinite(c_pbytes) and c_pbytes > 0.0):
                reasons.append(
                    f"{gpu_label}: readout cell {c_id} non-finite or non-positive parquet_bytes_per_trial={c_pbytes}"
                )

            c_rate = _safe_float(row_dict["hourly_rate_usd"])
            recomp_cell_usd = (
                compute_usd_per_1000_trials(c_rate, c_tsec, c_comp)
                if (c_comp is not None and c_comp > 0)
                else float("nan")
            )
            rep_cell_usd = _safe_float(row_dict["usd_per_1000_trials"])
            if not (
                math.isfinite(rep_cell_usd)
                and math.isfinite(recomp_cell_usd)
                and recomp_cell_usd > 0.0
                and abs(rep_cell_usd - recomp_cell_usd) <= 1e-6
            ):
                reasons.append(
                    f"{gpu_label}: ok cell {c_id} reported usd_per_1000_trials {rep_cell_usd} != "
                    f"recomputed {recomp_cell_usd}"
                )

        cell = df[
            (df["prompt_length"] == prompt_length)
            & (df["batch_size"] == batch_size)
            & (df["lens_residency"] == lens_residency)
            & (df["mode"] == mode)
        ]
        if len(cell) != 1:
            reasons.append(f"{gpu_label}: missing or duplicate C5 reference cell")
            continue
        row = cell.iloc[0]
        if str(row["status"]) != "ok":
            reasons.append(f"{gpu_label}: reference cell status={row['status']!r}")
            continue

        ref_iters = _safe_int(row["timed_iters"])
        comp_ex_opt = _safe_int(row["completed_examples"])
        uniq_tr_opt = _safe_int(row["unique_trials_measured"])
        layers_tr_opt = _safe_int(row["layers_per_trial"])
        comp_ex = -1 if comp_ex_opt is None else comp_ex_opt
        uniq_tr = -1 if uniq_tr_opt is None else uniq_tr_opt
        layers_tr = -1 if layers_tr_opt is None else layers_tr_opt
        t_sec = _safe_float(row["timed_seconds"])
        g_sec = _safe_float(row["gpu_timed_seconds"])
        rate_hr = _safe_float(row["hourly_rate_usd"])
        reported_p_bytes = _safe_float(row["parquet_bytes_per_trial"])
        p_vram = _safe_float(row["peak_vram_reserved_gib"])
        usd_1k = compute_usd_per_1000_trials(rate_hr, t_sec, comp_ex) if comp_ex > 0 else float("nan")
        reported_usd_1k = _safe_float(row["usd_per_1000_trials"])
        if not (
            math.isfinite(reported_usd_1k)
            and math.isfinite(usd_1k)
            and abs(reported_usd_1k - usd_1k) <= 1e-6
        ):
            reasons.append(
                f"{gpu_label}: reported usd_per_1000_trials {reported_usd_1k} != recomputed {usd_1k}"
            )
        if ref_iters != expected_timed_iters:
            reasons.append(
                f"{gpu_label}: reference cell timed_iters {ref_iters} != expected {expected_timed_iters}"
            )

        if not (math.isfinite(reported_p_bytes) and reported_p_bytes > 0.0):
            reasons.append(
                f"{gpu_label}: non-finite or non-positive reported parquet_bytes_per_trial={reported_p_bytes}"
            )

        effective_p_bytes = reported_p_bytes
        if measured_ref_bytes_by_device is not None:
            if gpu_label not in measured_ref_bytes_by_device:
                reasons.append(f"{gpu_label}: missing measured reference Parquet byte ratio")
                effective_p_bytes = float("nan")
            else:
                meas_b = float(measured_ref_bytes_by_device[gpu_label])
                effective_p_bytes = meas_b
                if not (
                    math.isfinite(reported_p_bytes)
                    and math.isfinite(meas_b)
                    and abs(reported_p_bytes - meas_b) <= 1e-6
                ):
                    reasons.append(
                        f"{gpu_label}: reference_parquet_bytes_disagreement "
                        f"(telemetry_row={reported_p_bytes} vs measured_file={meas_b})"
                    )

        usd_map[gpu_label] = usd_1k
        bytes_map[gpu_label] = effective_p_bytes
        vram_map[gpu_label] = p_vram

        if comp_ex != expected_completed_examples:
            reasons.append(
                f"{gpu_label}: completed_examples {comp_ex} != expected {expected_completed_examples}"
            )
        if uniq_tr != expected_completed_examples:
            reasons.append(
                f"{gpu_label}: unique_trials_measured {uniq_tr} != expected {expected_completed_examples}"
            )
        if layers_tr != expected_layers_per_trial:
            reasons.append(
                f"{gpu_label}: layers_per_trial {layers_tr} != expected {expected_layers_per_trial}"
            )
        if not (math.isfinite(t_sec) and t_sec > 0.0 and math.isfinite(g_sec) and g_sec > 0.0):
            reasons.append(
                f"{gpu_label}: non-finite or non-positive timing (timed={t_sec}, gpu={g_sec})"
            )
        if not (math.isfinite(rate_hr) and rate_hr > 0.0 and math.isfinite(usd_1k) and usd_1k > 0.0):
            reasons.append(
                f"{gpu_label}: non-finite or non-positive cost (rate={rate_hr}, usd_1k={usd_1k})"
            )
        if not (math.isfinite(effective_p_bytes) and 0.0 < effective_p_bytes < max_parquet_bytes_per_trial):
            reasons.append(
                f"{gpu_label}: parquet_bytes_per_trial {effective_p_bytes} not in (0, {max_parquet_bytes_per_trial:.1f})"
            )
        if not (math.isfinite(p_vram) and 0.0 < p_vram < max_peak_reserved_gib):
            reasons.append(
                f"{gpu_label}: peak_vram_reserved_gib {p_vram} not in (0, {max_peak_reserved_gib:.2f})"
            )

    pair_complete = has_a40 and (has_l40s or has_6000_ada)
    if reasons:
        status = "failed"
        all_reasons = tuple(reasons + pending_reasons)
    elif not pair_complete:
        status = "pending"
        all_reasons = tuple(
            [
                *pending_reasons,
                f"incomplete C5 device pair: measured={measured} (need A40 + L40S or RTX 6000 Ada)",
            ]
        )
    elif pending_reasons:
        status = "pending"
        all_reasons = tuple(pending_reasons)
    else:
        status = "passed"
        all_reasons = ()

    return P0C5Verdict(
        status=status,
        measured_gpus=measured,
        unmeasured_l40s=not has_l40s,
        usd_per_1000_by_gpu=usd_map,
        parquet_bytes_by_gpu=bytes_map,
        peak_reserved_gib_by_gpu=vram_map,
        reasons=all_reasons,
    )


# ---------------------------------------------------------------------------
# P0-C6: Session-scoped teardown/custody proof & four-bundle binding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class P0C6Verdict:
    """`P0-C6` custody, four-bundle binding, and zero-burn verdict (`BL-025`/`BL-026`)."""

    status: str  # "passed" | "failed" | "incomplete"
    bound_ada_pod_id: str | None
    bound_a40_pod_id: str | None
    forced_evidence_loss_events: int
    unrelated_historical_loss_pods: tuple[str, ...]
    billing_statuses: dict[str, str]
    reasons: tuple[str, ...]
    evidence_limits: tuple[str, ...] = ()


def evaluate_p0_c6_custody(
    *,
    ada_repro_manifest: RunManifest | None,
    ada_telemetry_manifest: RunManifest | None,
    a40_repro_manifest: RunManifest | None,
    a40_telemetry_manifest: RunManifest | None,
    expected_repro_config_sha256: str,
    expected_telemetry_config_sha256: str,
    ledger_events: Sequence[Mapping[str, Any]] = (),
    selected_pod_ids: Sequence[str] | None = None,
    committed_manifests_by_run: Mapping[str, RunManifest | None] | None = None,
) -> P0C6Verdict:
    """Verify four-bundle pairing, first-sync-receipt provenance, and zero-burn teardown (`BL-025`)."""
    incomplete: list[str] = []
    failures: list[str] = []
    evidence_limits: list[str] = []

    bundles = {
        "ada_repro": ada_repro_manifest,
        "ada_telemetry": ada_telemetry_manifest,
        "a40_repro": a40_repro_manifest,
        "a40_telemetry": a40_telemetry_manifest,
    }
    missing = [name for name, mf in bundles.items() if mf is None]
    if missing:
        incomplete.append(f"missing required qualification bundles: {missing}")

    billing_statuses = {
        mf.run_id: mf.billing_status for mf in bundles.values() if mf is not None
    }

    if ada_repro_manifest is not None and ada_telemetry_manifest is not None:
        if not ada_repro_manifest.pod_id or ada_repro_manifest.pod_id != ada_telemetry_manifest.pod_id:
            failures.append(
                f"Ada pair pod_id mismatch: repro={ada_repro_manifest.pod_id!r}, "
                f"telemetry={ada_telemetry_manifest.pod_id!r}"
            )
        if ada_repro_manifest.hardware.gpu_name != ada_telemetry_manifest.hardware.gpu_name:
            failures.append(
                f"Ada pair gpu_name mismatch: {ada_repro_manifest.hardware.gpu_name!r} vs "
                f"{ada_telemetry_manifest.hardware.gpu_name!r}"
            )
        if not any(
            sku in ada_repro_manifest.hardware.gpu_name for sku in ("L40S", "6000 Ada")
        ):
            failures.append(
                f"Ada pair observed GPU {ada_repro_manifest.hardware.gpu_name!r} is neither L40S nor RTX 6000 Ada"
            )
        if ada_repro_manifest.stages != "full":
            failures.append(f"Ada repro stages={ada_repro_manifest.stages!r} != 'full'")

    if a40_repro_manifest is not None and a40_telemetry_manifest is not None:
        if not a40_repro_manifest.pod_id or a40_repro_manifest.pod_id != a40_telemetry_manifest.pod_id:
            failures.append(
                f"A40 pair pod_id mismatch: repro={a40_repro_manifest.pod_id!r}, "
                f"telemetry={a40_telemetry_manifest.pod_id!r}"
            )
        if a40_repro_manifest.hardware.gpu_name != a40_telemetry_manifest.hardware.gpu_name:
            failures.append(
                f"A40 pair gpu_name mismatch: {a40_repro_manifest.hardware.gpu_name!r} vs "
                f"{a40_telemetry_manifest.hardware.gpu_name!r}"
            )
        if "A40" not in a40_repro_manifest.hardware.gpu_name:
            failures.append(
                f"A40 pair observed GPU {a40_repro_manifest.hardware.gpu_name!r} is not NVIDIA A40"
            )
        if a40_repro_manifest.stages != "c2_r1_only":
            failures.append(f"A40 repro stages={a40_repro_manifest.stages!r} != 'c2_r1_only'")

    if (
        ada_repro_manifest is not None
        and a40_repro_manifest is not None
        and ada_repro_manifest.pod_id
        and ada_repro_manifest.pod_id == a40_repro_manifest.pod_id
    ):
        failures.append("Ada and A40 manifests share the same pod_id")

    present_mfs = [mf for mf in bundles.values() if mf is not None]
    if len(present_mfs) >= 2:
        ref = present_mfs[0]
        for other in present_mfs[1:]:
            for attr in (
                "git_commit_sha",
                "jpp_submodule_sha",
                "model_repo",
                "model_revision_sha",
                "tokenizer_repo",
                "tokenizer_revision_sha",
                "lens_repo",
                "lens_revision_sha",
                "lens_sha256",
            ):
                if getattr(other, attr) != getattr(ref, attr):
                    failures.append(
                        f"cross-bundle {attr} mismatch between {ref.run_id} and {other.run_id}"
                    )

    for nm, exp_sha in (
        ("ada_repro", expected_repro_config_sha256),
        ("a40_repro", expected_repro_config_sha256),
        ("ada_telemetry", expected_telemetry_config_sha256),
        ("a40_telemetry", expected_telemetry_config_sha256),
    ):
        mf = bundles[nm]
        if mf is not None and mf.config_sha256 != exp_sha:
            failures.append(f"{nm} ({mf.run_id}): config_sha256 {mf.config_sha256!r} != {exp_sha!r}")

    # Scope ledger inspection strictly to selected session pods (`Finding #3`)
    if selected_pod_ids is not None:
        target_pods = {str(p) for p in selected_pod_ids if p}
    elif present_mfs:
        target_pods = {mf.pod_id for mf in present_mfs if mf.pod_id}
    else:
        # No manifests survived (e.g. inspecting an aborted session ledger): inspect latest pod_id in ledger
        all_pids = [str(ev["pod_id"]) for ev in ledger_events if ev.get("pod_id")]
        target_pods = {all_pids[-1]} if all_pids else set()

    selected_loss_events: list[Mapping[str, Any]] = []
    unrelated_loss_pods: set[str] = set()
    for ev in ledger_events:
        c_out = ev.get("custody_outcome")
        is_loss = (
            c_out == "forced_loss_recorded"
            or bool(ev.get("unverified_run_ids"))
            or (c_out is None and bool(ev.get("force_discard_unverified", False)))
        )
        if not is_loss:
            continue
        pid = str(ev.get("pod_id") or "")
        if pid in target_pods:
            selected_loss_events.append(ev)
        elif pid:
            unrelated_loss_pods.add(pid)

    if selected_loss_events:
        failures.append(
            f"selected session pod(s) recorded {len(selected_loss_events)} forced evidence-loss event(s)"
        )

    # Require positive custody, synced artifact digest agreement, & explicit zero-burn teardown (`BL-025`)
    expected_runs_by_pod: list[tuple[str, str | None, list[RunManifest]]] = []
    ada_mfs = [m for m in (ada_repro_manifest, ada_telemetry_manifest) if m is not None]
    if ada_mfs:
        expected_runs_by_pod.append(("Ada", ada_mfs[0].pod_id, ada_mfs))
    a40_mfs = [m for m in (a40_repro_manifest, a40_telemetry_manifest) if m is not None]
    if a40_mfs:
        expected_runs_by_pod.append(("A40", a40_mfs[0].pod_id, a40_mfs))

    for label, pod_id, pod_mfs in expected_runs_by_pod:
        if not pod_id:
            failures.append(f"{label} pair missing pod_id in manifest")
            continue
        pod_evs = [ev for ev in ledger_events if ev.get("pod_id") == pod_id]
        if not pod_evs:
            incomplete.append(f"{label} pod {pod_id!r}: missing ledger custody & teardown evidence")
            continue

        allocs = [
            ev
            for ev in pod_evs
            if ev.get("event") in ("pod_allocated", "pod_reconciled_after_error")
        ]
        if not allocs:
            incomplete.append(f"{label} pod {pod_id!r}: missing ledger pod allocation record")

        for mf in pod_mfs:
            contradiction_evs = [
                ev
                for ev in pod_evs
                if ev.get("event") == "run_sync_contradiction" and ev.get("run_id") == mf.run_id
            ]
            if contradiction_evs:
                failures.append(
                    f"{label} pod {pod_id!r}: ledger recorded sync receipt contradiction for {mf.run_id!r}"
                )

            ver_evs = [
                ev
                for ev in pod_evs
                if ev.get("event") == "run_bundle_verified" and ev.get("run_id") == mf.run_id
            ]
            if not ver_evs:
                incomplete.append(
                    f"{label} pod {pod_id!r}: missing ledger run_bundle_verified record for {mf.run_id!r}"
                )
                continue

            # Anchor strictly to the FIRST verified sync receipt (`ver_evs[0]`), never `ver_evs[-1]` (`BL-025`)
            first_ver = ver_evs[0]
            if first_ver.get("terminal_status") != "completed":
                failures.append(
                    f"{label} pod {pod_id!r}: first sync receipt for {mf.run_id!r} has "
                    f"terminal_status={first_ver.get('terminal_status')!r} != 'completed'"
                )
            raw_inv = first_ver.get("verified_artifacts")
            norm_sync: dict[str, dict[str, Any]] | None = None
            if not isinstance(raw_inv, Mapping) or len(raw_inv) == 0:
                incomplete.append(
                    f"{label} pod {pod_id!r}: first sync receipt for {mf.run_id!r} missing verified_artifacts inventory"
                )
            else:
                try:
                    norm_sync = normalize_artifact_digests(raw_inv)
                    norm_mf = normalize_artifact_digests(mf.artifacts)
                except Exception:
                    incomplete.append(
                        f"{label} pod {pod_id!r}: malformed verified_artifacts in first sync receipt for {mf.run_id!r}"
                    )
                else:
                    if norm_sync != norm_mf:
                        failures.append(
                            f"{label} pod {pod_id!r}: contradiction between first sync receipt verified_artifacts "
                            f"and verified bundle manifest on {mf.run_id!r}"
                        )

            raw_immut = first_ver.get("immutable_manifest_fields")
            orig_immut: dict[str, Any] | None = None
            if not isinstance(raw_immut, Mapping) or len(raw_immut) == 0:
                limit_msg = (
                    f"{label} pod {pod_id!r}: legacy_missing_immutable_manifest_fields on first sync "
                    f"receipt for {mf.run_id!r}"
                )
                evidence_limits.append(limit_msg)
                incomplete.append(
                    f"{label} pod {pod_id!r}: first sync receipt for {mf.run_id!r} missing "
                    "immutable_manifest_fields (insufficient provenance evidence)"
                )
            else:
                orig_immut = dict(json.loads(json.dumps(dict(raw_immut), sort_keys=True)))
                obs_immut = extract_immutable_manifest_fields(mf)
                if obs_immut != orig_immut:
                    failures.append(
                        f"{label} pod {pod_id!r}: bundle manifest immutable_manifest_fields on "
                        f"{mf.run_id!r} disagree with first sync receipt"
                    )
                if (
                    committed_manifests_by_run is not None
                    and committed_manifests_by_run.get(mf.run_id) is not None
                ):
                    comm_mf = committed_manifests_by_run[mf.run_id]
                    assert comm_mf is not None
                    if extract_immutable_manifest_fields(comm_mf) != orig_immut:
                        failures.append(
                            f"{label} pod {pod_id!r}: committed manifest immutable_manifest_fields on "
                            f"{mf.run_id!r} disagree with first sync receipt"
                        )

            # Reject any subsequent `run_bundle_verified` event that contradicts `first_ver`
            for dup_ev in ver_evs[1:]:
                if dup_ev.get("terminal_status") != first_ver.get("terminal_status"):
                    failures.append(
                        f"{label} pod {pod_id!r}: contradictory duplicate run_bundle_verified "
                        f"terminal_status on {mf.run_id!r}"
                    )
                dup_raw_inv = dup_ev.get("verified_artifacts")
                try:
                    dup_norm_inv = (
                        normalize_artifact_digests(dup_raw_inv)
                        if isinstance(dup_raw_inv, Mapping) and dup_raw_inv
                        else None
                    )
                except Exception:
                    dup_norm_inv = None
                if norm_sync is not None and dup_norm_inv != norm_sync:
                    failures.append(
                        f"{label} pod {pod_id!r}: contradictory duplicate run_bundle_verified "
                        f"verified_artifacts on {mf.run_id!r}"
                    )
                dup_raw_immut = dup_ev.get("immutable_manifest_fields")
                dup_norm_immut = (
                    dict(json.loads(json.dumps(dict(dup_raw_immut), sort_keys=True)))
                    if isinstance(dup_raw_immut, Mapping) and dup_raw_immut
                    else None
                )
                if orig_immut != dup_norm_immut:
                    failures.append(
                        f"{label} pod {pod_id!r}: contradictory duplicate run_bundle_verified "
                        f"immutable_manifest_fields on {mf.run_id!r}"
                    )

        destroys = [ev for ev in pod_evs if ev.get("event") == "pod_destroyed"]
        if not destroys:
            incomplete.append(f"{label} pod {pod_id!r}: missing ledger pod_destroyed teardown proof")
        else:
            dev = destroys[-1]
            unver_on_destroy = {str(x) for x in (dev.get("unverified_run_ids") or [])}
            for mf in pod_mfs:
                if mf.run_id in unver_on_destroy:
                    failures.append(
                        f"{label} pod {pod_id!r}: {mf.run_id!r} is marked unverified in pod_destroyed"
                    )
            has_rem = "remaining_pods" in dev and isinstance(dev["remaining_pods"], list)
            raw_spend = dev.get("current_spend_per_hr_after") if "current_spend_per_hr_after" in dev else None
            spend_val: float | None = None
            if raw_spend is not None and not isinstance(raw_spend, bool):
                try:
                    cand_s = float(raw_spend)
                    if math.isfinite(cand_s):
                        spend_val = cand_s
                except (TypeError, ValueError):
                    spend_val = None

            if not has_rem or spend_val is None:
                incomplete.append(
                    f"{label} pod {pod_id!r}: pod_destroyed receipt missing explicit zero-burn "
                    "observations (remaining_pods list and finite current_spend_per_hr_after)"
                )
            elif len(dev["remaining_pods"]) > 0 or spend_val != 0.0:
                failures.append(
                    f"{label} pod {pod_id!r}: teardown left active pods or nonzero spend "
                    f"(pods={dev['remaining_pods']}, spend={spend_val})"
                )
            if dev.get("custody_outcome") != "verified_ordinary_teardown":
                failures.append(
                    f"{label} pod {pod_id!r}: custody_outcome={dev.get('custody_outcome')!r} != 'verified_ordinary_teardown'"
                )

    if failures:
        status = "failed"
        reasons = tuple(failures + incomplete)
    elif incomplete:
        status = "incomplete"
        reasons = tuple(incomplete)
    else:
        status = "passed"
        reasons = ()

    return P0C6Verdict(
        status=status,
        bound_ada_pod_id=None if ada_repro_manifest is None else ada_repro_manifest.pod_id,
        bound_a40_pod_id=None if a40_repro_manifest is None else a40_repro_manifest.pod_id,
        forced_evidence_loss_events=len(selected_loss_events),
        unrelated_historical_loss_pods=tuple(sorted(unrelated_loss_pods)),
        billing_statuses=billing_statuses,
        reasons=reasons,
        evidence_limits=tuple(evidence_limits),
    )
