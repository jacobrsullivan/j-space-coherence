"""Typed records and explicit PyArrow schemas for readouts, trials, telemetry, and manifests.

Enforces the Full-Vocab Logit Storage Guard (`BL-004`): trial-level records may serialize at
most `MAX_SERIALIZED_CANDIDATES` candidate logits per role slot, preventing accidental 248k-float
vocabulary dumps while preserving exact full-vocabulary probabilities via `logsumexp` normalizers.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa

MAX_SERIALIZED_CANDIDATES: int = 256
MAX_TOP_K_TOKENS: int = 64


class SchemaValidationError(ValueError):
    """Raised when a trial, readout, or manifest violates schema or storage invariants."""


class PartitionAccessError(RuntimeError):
    """Raised when a pilot/qualification runner attempts to access test_locked or test_ood."""


@dataclass(frozen=True)
class CandidateDomainSpec:
    """Complete finite candidate domain for one role-bound semantic slot."""

    slot_name: str
    labels: tuple[str, ...]
    label_token_ids: dict[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        if not self.slot_name.strip():
            raise SchemaValidationError("slot_name must be non-empty")
        if not self.labels:
            raise SchemaValidationError(f"slot {self.slot_name!r} has an empty candidate domain")
        if len(self.labels) > MAX_SERIALIZED_CANDIDATES:
            raise SchemaValidationError(
                f"slot {self.slot_name!r} has {len(self.labels)} candidates, exceeding "
                f"MAX_SERIALIZED_CANDIDATES={MAX_SERIALIZED_CANDIDATES} (Full-Vocab Logit Trap guard)"
            )
        if len(set(self.labels)) != len(self.labels):
            raise SchemaValidationError(f"slot {self.slot_name!r} contains duplicate labels")
        if set(self.label_token_ids.keys()) != set(self.labels):
            raise SchemaValidationError(
                f"label_token_ids keys {sorted(self.label_token_ids)} do not match labels {list(self.labels)}"
            )
        for label, ids in self.label_token_ids.items():
            if not ids:
                raise SchemaValidationError(
                    f"slot {self.slot_name!r} label {label!r} has zero single-token surface IDs"
                )


@dataclass(frozen=True)
class SlotReadoutRecord:
    """Compact, exact readout summary for one `(trial_id, slot_name, layer, position)`."""

    trial_id: str
    slot_name: str
    lens_name: str
    layer: int
    token_position: int
    candidate_labels: tuple[str, ...]
    candidate_logits: tuple[float, ...]
    candidate_probs_domain: tuple[float, ...]
    logsumexp_full_vocab: float
    logsumexp_semantic_vocab: float
    top_k_raw_ids: tuple[int, ...]
    top_k_raw_logits: tuple[float, ...]
    top_k_semantic_ids: tuple[int, ...]
    top_k_semantic_logits: tuple[float, ...]
    temperature: float
    coverage: float

    def __post_init__(self) -> None:
        n_cand = len(self.candidate_labels)
        if n_cand == 0 or n_cand > MAX_SERIALIZED_CANDIDATES:
            raise SchemaValidationError(
                f"candidate count {n_cand} outside [1, {MAX_SERIALIZED_CANDIDATES}]"
            )
        if len(self.candidate_logits) != n_cand or len(self.candidate_probs_domain) != n_cand:
            raise SchemaValidationError("candidate labels, logits, and domain probs must match in length")
        if len(self.top_k_raw_ids) > MAX_TOP_K_TOKENS or len(self.top_k_semantic_ids) > MAX_TOP_K_TOKENS:
            raise SchemaValidationError(f"top-k lists exceed MAX_TOP_K_TOKENS={MAX_TOP_K_TOKENS}")
        if len(self.top_k_raw_ids) != len(self.top_k_raw_logits):
            raise SchemaValidationError("top_k_raw_ids and top_k_raw_logits length mismatch")
        if len(self.top_k_semantic_ids) != len(self.top_k_semantic_logits):
            raise SchemaValidationError("top_k_semantic_ids and top_k_semantic_logits length mismatch")
        if not (0.0 <= self.coverage <= 1.0):
            raise SchemaValidationError(f"coverage must be in [0, 1], got {self.coverage}")
        if self.temperature <= 0.0:
            raise SchemaValidationError(f"temperature must be > 0, got {self.temperature}")

    def to_row_dict(self) -> dict[str, Any]:
        row = dataclasses.asdict(self)
        for key, value in list(row.items()):
            if isinstance(value, tuple):
                row[key] = list(value)
        return row


SLOT_READOUT_ARROW_SCHEMA = pa.schema(
    [
        ("trial_id", pa.string()),
        ("slot_name", pa.string()),
        ("lens_name", pa.string()),
        ("layer", pa.int32()),
        ("token_position", pa.int32()),
        ("candidate_labels", pa.list_(pa.string())),
        ("candidate_logits", pa.list_(pa.float32())),
        ("candidate_probs_domain", pa.list_(pa.float32())),
        ("logsumexp_full_vocab", pa.float32()),
        ("logsumexp_semantic_vocab", pa.float32()),
        ("top_k_raw_ids", pa.list_(pa.int32())),
        ("top_k_raw_logits", pa.list_(pa.float32())),
        ("top_k_semantic_ids", pa.list_(pa.int32())),
        ("top_k_semantic_logits", pa.list_(pa.float32())),
        ("temperature", pa.float32()),
        ("coverage", pa.float32()),
    ]
)


@dataclass(frozen=True)
class SwapReconciliationRecord:
    """Reconciled per-(item, variant, lens, scale) record for `R3` (`BL-018`, `BL-019`)."""

    eval_slug: str
    item: str
    category: str
    variant: str
    lens: str
    operator_name: str
    parameter_name: str
    parameter_value: float
    in_common83: bool
    runnable_by_tokenizer: bool
    all_layers_near_parallel: bool
    row_status: str  # "observed" | "excluded_multi_token" | "skipped_all_layers_near_parallel" | "missing_unexpected"
    clean_baseline_word_rank: int
    clean_success_word_rank: int
    success_word_rank: int
    baseline_word_rank: int
    success_word_top1: bool
    success_word_top5: bool
    n_swapped_layers: int
    n_skipped_layers: int
    edit_norm_ratio: float
    exclusion_detail: str = ""

    def to_row_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


SWAP_RECONCILIATION_ARROW_SCHEMA = pa.schema(
    [
        ("eval_slug", pa.string()),
        ("item", pa.string()),
        ("category", pa.string()),
        ("variant", pa.string()),
        ("lens", pa.string()),
        ("operator_name", pa.string()),
        ("parameter_name", pa.string()),
        ("parameter_value", pa.float32()),
        ("in_common83", pa.bool_()),
        ("runnable_by_tokenizer", pa.bool_()),
        ("all_layers_near_parallel", pa.bool_()),
        ("row_status", pa.string()),
        ("clean_baseline_word_rank", pa.int32()),
        ("clean_success_word_rank", pa.int32()),
        ("success_word_rank", pa.int32()),
        ("baseline_word_rank", pa.int32()),
        ("success_word_top1", pa.bool_()),
        ("success_word_top5", pa.bool_()),
        ("n_swapped_layers", pa.int32()),
        ("n_skipped_layers", pa.int32()),
        ("edit_norm_ratio", pa.float32()),
        ("exclusion_detail", pa.string()),
    ]
)


@dataclass(frozen=True)
class TelemetryRecord:
    """Single cell measurement in the Phase `P0` hardware benchmark grid (`P0-C5`, `BL-024`)."""

    run_id: str
    gpu_name: str
    hourly_rate_usd: float
    prompt_length: int
    batch_size: int
    lens_residency: str
    mode: str
    status: str  # "ok" | "oom"
    warmup_iters: int
    timed_iters: int
    completed_examples: int
    unique_trials_measured: int
    layers_per_trial: int
    timed_seconds: float
    gpu_timed_seconds: float
    latency_ms_per_pass: float
    latency_ms_per_example: float
    peak_vram_allocated_gib: float
    peak_vram_reserved_gib: float
    host_cgroup_rss_gib: float
    host_cgroup_max_gib: float
    parquet_bytes_per_trial: float
    usd_per_1000_trials: float

    def to_row_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


TELEMETRY_ARROW_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("gpu_name", pa.string()),
        ("hourly_rate_usd", pa.float64()),
        ("prompt_length", pa.int32()),
        ("batch_size", pa.int32()),
        ("lens_residency", pa.string()),
        ("mode", pa.string()),
        ("status", pa.string()),
        ("warmup_iters", pa.int32()),
        ("timed_iters", pa.int32()),
        ("completed_examples", pa.int32()),
        ("unique_trials_measured", pa.int32()),
        ("layers_per_trial", pa.int32()),
        ("timed_seconds", pa.float64()),
        ("gpu_timed_seconds", pa.float64()),
        ("latency_ms_per_pass", pa.float64()),
        ("latency_ms_per_example", pa.float64()),
        ("peak_vram_allocated_gib", pa.float64()),
        ("peak_vram_reserved_gib", pa.float64()),
        ("host_cgroup_rss_gib", pa.float64()),
        ("host_cgroup_max_gib", pa.float64()),
        ("parquet_bytes_per_trial", pa.float64()),
        ("usd_per_1000_trials", pa.float64()),
    ]
)


@dataclass(frozen=True)
class ArtifactDigest:
    """Relative off-repo artifact file size and SHA-256 digest."""

    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class HardwareSpec:
    """Observed execution host and runtime library versions."""

    hostname: str
    platform: str
    gpu_name: str
    vram_mib: int
    cuda_version: str
    driver_version: str
    torch_version: str
    transformers_version: str
    cgroup_memory_max_bytes: int | None


@dataclass(frozen=True)
class RunManifest:
    """Immutable JSON provenance manifest written to `results/manifests/<run_id>.json` (`BL-025`/`BL-026`)."""

    run_id: str
    started_at_utc: str
    completed_at_utc: str
    git_commit_sha: str
    jpp_submodule_sha: str
    git_clean: bool
    plan_doc: str
    flight_recorder_doc: str
    config_path: str
    config_sha256: str
    dataset_id: str
    dataset_sha256: str
    split: str
    model_repo: str
    model_revision_sha: str
    tokenizer_repo: str
    tokenizer_revision_sha: str
    lens_repo: str
    lens_revision_sha: str
    lens_filename: str
    lens_sha256: str
    hardware: HardwareSpec
    seeds: dict[str, int]
    artifacts: dict[str, dict[str, Any]]
    compute_cost_usd: float
    pod_id: str | None = None
    experiment: str = "reproduction"
    stages: str = "full"
    terminal_status: str = "completed"
    billing_status: str = "unreconciled"
    cost_source: str = "unrecorded"
    estimated_cost_usd: float = 0.0
    settled_cost_usd: float | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> RunManifest:
        hw_raw = dict(payload["hardware"])
        hw = HardwareSpec(
            hostname=str(hw_raw["hostname"]),
            platform=str(hw_raw["platform"]),
            gpu_name=str(hw_raw["gpu_name"]),
            vram_mib=int(hw_raw["vram_mib"]),
            cuda_version=str(hw_raw["cuda_version"]),
            driver_version=str(hw_raw["driver_version"]),
            torch_version=str(hw_raw["torch_version"]),
            transformers_version=str(hw_raw["transformers_version"]),
            cgroup_memory_max_bytes=(
                None
                if hw_raw.get("cgroup_memory_max_bytes") is None
                else int(hw_raw["cgroup_memory_max_bytes"])
            ),
        )
        settled_raw = payload.get("settled_cost_usd")
        return cls(
            run_id=str(payload["run_id"]),
            started_at_utc=str(payload["started_at_utc"]),
            completed_at_utc=str(payload["completed_at_utc"]),
            git_commit_sha=str(payload["git_commit_sha"]),
            jpp_submodule_sha=str(payload["jpp_submodule_sha"]),
            git_clean=bool(payload["git_clean"]),
            plan_doc=str(payload["plan_doc"]),
            flight_recorder_doc=str(payload["flight_recorder_doc"]),
            config_path=str(payload["config_path"]),
            config_sha256=str(payload["config_sha256"]),
            dataset_id=str(payload["dataset_id"]),
            dataset_sha256=str(payload["dataset_sha256"]),
            split=str(payload["split"]),
            model_repo=str(payload["model_repo"]),
            model_revision_sha=str(payload["model_revision_sha"]),
            tokenizer_repo=str(payload["tokenizer_repo"]),
            tokenizer_revision_sha=str(payload["tokenizer_revision_sha"]),
            lens_repo=str(payload["lens_repo"]),
            lens_revision_sha=str(payload["lens_revision_sha"]),
            lens_filename=str(payload["lens_filename"]),
            lens_sha256=str(payload["lens_sha256"]),
            hardware=hw,
            seeds={str(k): int(v) for k, v in dict(payload.get("seeds") or {}).items()},
            artifacts={str(k): dict(v) for k, v in dict(payload.get("artifacts") or {}).items()},
            compute_cost_usd=float(payload["compute_cost_usd"]),
            pod_id=None if payload.get("pod_id") is None else str(payload["pod_id"]),
            experiment=str(payload.get("experiment", "reproduction")),
            stages=str(payload.get("stages", "full")),
            terminal_status=str(payload.get("terminal_status", "completed")),
            billing_status=str(payload.get("billing_status", "unreconciled")),
            cost_source=str(payload.get("cost_source", "unrecorded")),
            estimated_cost_usd=float(payload.get("estimated_cost_usd", 0.0)),
            settled_cost_usd=None if settled_raw is None else float(settled_raw),
            extra_metadata=dict(payload.get("extra_metadata") or {}),
        )


# ---------------------------------------------------------------------------
# Phase P1 / E0 typed records & PyArrow schemas (`BL-030`–`BL-036`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class E0PromptPredictionRecord:
    """Clean or clue-ablated model prediction record for one rendered `E0` prompt (`BL-033`).
    `is_correct` aliases primary `is_correct_greedy` (semantic-vocab greedy top-1 match);
    `constrained_pred_label` and `is_correct_constrained` record constrained-choice diagnostics."""

    trial_id: str
    world_id: str
    suite: str
    split: str
    stratum: str
    query_type: str
    variant: str
    wrapper_name: str
    seq_len: int
    gold_label: str
    predicted_label: str
    is_correct: bool
    is_clue_ablated: bool
    top1_full_vocab_token_id: int
    top1_full_vocab_token_str: str
    top1_semantic_token_id: int
    top1_semantic_token_str: str
    is_greedy_in_domain: bool
    is_correct_greedy: bool
    constrained_pred_label: str
    is_correct_constrained: bool
    candidate_labels: tuple[str, ...]
    candidate_logits: tuple[float, ...]
    logsumexp_full_vocab: float
    logsumexp_semantic_vocab: float
    semantic_mass_score: float

    def __post_init__(self) -> None:
        if len(self.candidate_labels) == 0 or len(self.candidate_labels) > MAX_SERIALIZED_CANDIDATES:
            raise SchemaValidationError(f"Invalid candidate_labels len={len(self.candidate_labels)}")
        if len(self.candidate_logits) != len(self.candidate_labels):
            raise SchemaValidationError("candidate_logits length mismatch")
        if not (0.0 <= self.semantic_mass_score <= 1.0 + 1e-5):
            raise SchemaValidationError(f"Invalid semantic_mass_score={self.semantic_mass_score}")
        if self.is_correct != self.is_correct_greedy:
            raise SchemaValidationError("is_correct must match primary is_correct_greedy")

    def to_row_dict(self) -> dict[str, Any]:
        row = dataclasses.asdict(self)
        row["candidate_labels"] = list(self.candidate_labels)
        row["candidate_logits"] = list(self.candidate_logits)
        return row


E0_PROMPT_PREDICTION_ARROW_SCHEMA = pa.schema(
    [
        ("trial_id", pa.string()),
        ("world_id", pa.string()),
        ("suite", pa.string()),
        ("split", pa.string()),
        ("stratum", pa.string()),
        ("query_type", pa.string()),
        ("variant", pa.string()),
        ("wrapper_name", pa.string()),
        ("seq_len", pa.int32()),
        ("gold_label", pa.string()),
        ("predicted_label", pa.string()),
        ("is_correct", pa.bool_()),
        ("is_clue_ablated", pa.bool_()),
        ("top1_full_vocab_token_id", pa.int32()),
        ("top1_full_vocab_token_str", pa.string()),
        ("top1_semantic_token_id", pa.int32()),
        ("top1_semantic_token_str", pa.string()),
        ("is_greedy_in_domain", pa.bool_()),
        ("is_correct_greedy", pa.bool_()),
        ("constrained_pred_label", pa.string()),
        ("is_correct_constrained", pa.bool_()),
        ("candidate_labels", pa.list_(pa.string())),
        ("candidate_logits", pa.list_(pa.float32())),
        ("logsumexp_full_vocab", pa.float32()),
        ("logsumexp_semantic_vocab", pa.float32()),
        ("semantic_mass_score", pa.float32()),
    ]
)


@dataclass(frozen=True)
class E0EvaluatedSlotRecord:
    """Evaluated role-slot decoder prediction (`dev_fit` OOF or `dev_eval` held-out)."""

    trial_id: str
    world_id: str
    suite: str
    split: str
    stratum: str
    query_type: str
    variant: str
    is_clue_ablated: bool
    slot_name: str
    decoder_name: str
    is_null_decoder: bool
    layer: int
    site_name: str
    token_position: int
    gold_label: str
    predicted_label: str
    is_correct_raw: bool
    is_covered: bool
    is_correct_all_assigned: bool
    semantic_mass_score: float
    threshold_tau: float
    temperature: float
    candidate_labels: tuple[str, ...]
    candidate_logits: tuple[float, ...]
    candidate_probs: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.candidate_labels)
        if n == 0 or n > MAX_SERIALIZED_CANDIDATES:
            raise SchemaValidationError(f"Invalid candidate_labels len={n}")
        if len(self.candidate_logits) != n or len(self.candidate_probs) != n:
            raise SchemaValidationError("candidate logits/probs length mismatch")
        if self.temperature <= 0.0:
            raise SchemaValidationError(f"temperature must be > 0, got {self.temperature}")

    def to_row_dict(self) -> dict[str, Any]:
        row = dataclasses.asdict(self)
        row["candidate_labels"] = list(self.candidate_labels)
        row["candidate_logits"] = list(self.candidate_logits)
        row["candidate_probs"] = list(self.candidate_probs)
        return row


E0_EVALUATED_SLOT_ARROW_SCHEMA = pa.schema(
    [
        ("trial_id", pa.string()),
        ("world_id", pa.string()),
        ("suite", pa.string()),
        ("split", pa.string()),
        ("stratum", pa.string()),
        ("query_type", pa.string()),
        ("variant", pa.string()),
        ("is_clue_ablated", pa.bool_()),
        ("slot_name", pa.string()),
        ("decoder_name", pa.string()),
        ("is_null_decoder", pa.bool_()),
        ("layer", pa.int32()),
        ("site_name", pa.string()),
        ("token_position", pa.int32()),
        ("gold_label", pa.string()),
        ("predicted_label", pa.string()),
        ("is_correct_raw", pa.bool_()),
        ("is_covered", pa.bool_()),
        ("is_correct_all_assigned", pa.bool_()),
        ("semantic_mass_score", pa.float32()),
        ("threshold_tau", pa.float32()),
        ("temperature", pa.float32()),
        ("candidate_labels", pa.list_(pa.string())),
        ("candidate_logits", pa.list_(pa.float32())),
        ("candidate_probs", pa.list_(pa.float32())),
    ]
)


@dataclass(frozen=True)
class E0SwapTrialRecord:
    """Surgical intervention trial record (`Cohort A` or `Cohort B`) with greedy + constrained
    predictions, frozen downstream verifier metadata, and live per-hook edit norms (`BL-033`)."""

    swap_trial_id: str
    pair_id: str
    cohort: str
    world_id: str
    suite: str
    stratum: str
    query_type: str
    swap_kind: str
    condition: str
    clean_role_value: str
    alt_role_value: str
    clean_swap_token_id: int
    alt_swap_token_id: int
    max_abs_basis_cosine: float
    is_geometry_skipped: bool
    clean_gold_answer: str
    surgical_target_answer: str
    clean_pred_answer: str
    edited_pred_answer: str
    edited_constrained_pred_answer: str
    edited_top1_full_vocab_token_id: int
    edited_top1_full_vocab_token_str: str
    edited_top1_semantic_token_id: int
    edited_top1_semantic_token_str: str
    is_edited_greedy_in_domain: bool
    is_clean_correct: bool
    is_clean_correct_constrained: bool
    hit_surgical_target: bool
    hit_surgical_target_constrained: bool
    preserved_clean_answer: bool
    preserved_clean_answer_constrained: bool
    clean_bridge_value: str
    target_bridge_value: str
    verifier_layer: int
    verifier_site_name: str
    is_verifier_site_unedited: bool
    downstream_pred_bridge: str
    downstream_source_verified: bool
    nondescendant_slot_name: str
    nondescendant_tv_shift: float
    mean_edit_l2_norm: float
    mean_relative_edit_norm: float
    achieved_layer_edit_l2_json: str
    max_abs_logit_diff_vs_clean: float

    def to_row_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


E0_SWAP_TRIAL_ARROW_SCHEMA = pa.schema(
    [
        ("swap_trial_id", pa.string()),
        ("pair_id", pa.string()),
        ("cohort", pa.string()),
        ("world_id", pa.string()),
        ("suite", pa.string()),
        ("stratum", pa.string()),
        ("query_type", pa.string()),
        ("swap_kind", pa.string()),
        ("condition", pa.string()),
        ("clean_role_value", pa.string()),
        ("alt_role_value", pa.string()),
        ("clean_swap_token_id", pa.int32()),
        ("alt_swap_token_id", pa.int32()),
        ("max_abs_basis_cosine", pa.float32()),
        ("is_geometry_skipped", pa.bool_()),
        ("clean_gold_answer", pa.string()),
        ("surgical_target_answer", pa.string()),
        ("clean_pred_answer", pa.string()),
        ("edited_pred_answer", pa.string()),
        ("edited_constrained_pred_answer", pa.string()),
        ("edited_top1_full_vocab_token_id", pa.int32()),
        ("edited_top1_full_vocab_token_str", pa.string()),
        ("edited_top1_semantic_token_id", pa.int32()),
        ("edited_top1_semantic_token_str", pa.string()),
        ("is_edited_greedy_in_domain", pa.bool_()),
        ("is_clean_correct", pa.bool_()),
        ("is_clean_correct_constrained", pa.bool_()),
        ("hit_surgical_target", pa.bool_()),
        ("hit_surgical_target_constrained", pa.bool_()),
        ("preserved_clean_answer", pa.bool_()),
        ("preserved_clean_answer_constrained", pa.bool_()),
        ("clean_bridge_value", pa.string()),
        ("target_bridge_value", pa.string()),
        ("verifier_layer", pa.int32()),
        ("verifier_site_name", pa.string()),
        ("is_verifier_site_unedited", pa.bool_()),
        ("downstream_pred_bridge", pa.string()),
        ("downstream_source_verified", pa.bool_()),
        ("nondescendant_slot_name", pa.string()),
        ("nondescendant_tv_shift", pa.float32()),
        ("mean_edit_l2_norm", pa.float32()),
        ("mean_relative_edit_norm", pa.float32()),
        ("achieved_layer_edit_l2_json", pa.string()),
        ("max_abs_logit_diff_vs_clean", pa.float32()),
    ]
)


@dataclass(frozen=True)
class E0LPDiagnosticRecord:
    """Per-scope LP diagnostic record uniquely keyed by `(decoder_name, trial_id, scope_id)` (`BL-032`)."""

    decoder_name: str
    trial_id: str
    world_id: str
    suite: str
    stratum: str
    query_type: str
    variant: str
    is_clue_ablated: bool
    scope_id: str
    lp_scope_type: str
    conditioning_factors: tuple[str, ...]
    valid_support_size: int
    observed_roles: tuple[str, ...]
    n_observed_roles: int
    n_world_roles: int
    all_roles_covered: bool
    status: str
    r_min_exact: float | None
    r_max_exact: float | None
    r_min_tv_relaxed: float | None
    factor_union_upper_bound: float | None
    presolve_fallback_used: bool = False

    def to_row_dict(self) -> dict[str, Any]:
        row = dataclasses.asdict(self)
        row["conditioning_factors"] = list(self.conditioning_factors)
        row["observed_roles"] = list(self.observed_roles)
        return row


E0_LP_DIAGNOSTIC_ARROW_SCHEMA = pa.schema(
    [
        ("decoder_name", pa.string()),
        ("trial_id", pa.string()),
        ("world_id", pa.string()),
        ("suite", pa.string()),
        ("stratum", pa.string()),
        ("query_type", pa.string()),
        ("variant", pa.string()),
        ("is_clue_ablated", pa.bool_()),
        ("scope_id", pa.string()),
        ("lp_scope_type", pa.string()),
        ("conditioning_factors", pa.list_(pa.string())),
        ("valid_support_size", pa.int32()),
        ("observed_roles", pa.list_(pa.string())),
        ("n_observed_roles", pa.int32()),
        ("n_world_roles", pa.int32()),
        ("all_roles_covered", pa.bool_()),
        ("status", pa.string()),
        ("r_min_exact", pa.float32()),
        ("r_max_exact", pa.float32()),
        ("r_min_tv_relaxed", pa.float32()),
        ("factor_union_upper_bound", pa.float32()),
        ("presolve_fallback_used", pa.bool_()),
    ]
)



@dataclass(frozen=True)
class P15ScreenPredictionRecord:
    """Single prompt behavioral prediction row from the Phase P1.5 `dev_fit` screen (`BL-039`)."""

    arm_id: str
    shot_regime: str  # "0shot" | "2shot"
    trial_id: str
    world_id: str
    suite: str
    split: str
    stratum: str
    query_type: str
    variant: str
    wrapper_name: str
    seq_len: int
    exemplar_world_ids: tuple[str, ...]
    exemplar_trial_ids: tuple[str, ...]
    gold_label: str
    predicted_label: str
    is_correct_greedy: bool
    constrained_pred_label: str
    is_correct_constrained: bool
    is_greedy_in_domain: bool
    top1_full_vocab_token_id: int
    top1_full_vocab_token_str: str
    top1_semantic_token_id: int
    top1_semantic_token_str: str
    candidate_labels: tuple[str, ...]
    candidate_logits: tuple[float, ...]
    logsumexp_full_vocab: float
    logsumexp_semantic_vocab: float
    semantic_mass_score: float

    def __post_init__(self) -> None:
        if self.split != "dev_fit":
            raise PartitionAccessError(
                f"P15ScreenPredictionRecord forbidden on split={self.split!r}; strictly 'dev_fit' allowed"
            )
        if self.shot_regime not in ("0shot", "2shot"):
            raise SchemaValidationError(f"Invalid shot_regime={self.shot_regime!r}")
        if self.shot_regime == "2shot":
            if len(self.exemplar_world_ids) != 2 or self.world_id in self.exemplar_world_ids:
                raise SchemaValidationError(
                    f"2shot world_id firewall violation: target={self.world_id!r}, exemplars={self.exemplar_world_ids!r}"
                )

    def to_row_dict(self) -> dict[str, Any]:
        row = dataclasses.asdict(self)
        row["exemplar_world_ids"] = list(self.exemplar_world_ids)
        row["exemplar_trial_ids"] = list(self.exemplar_trial_ids)
        row["candidate_labels"] = list(self.candidate_labels)
        row["candidate_logits"] = [float(x) for x in self.candidate_logits]
        return row


P15_SCREEN_PREDICTION_ARROW_SCHEMA = pa.schema(
    [
        ("arm_id", pa.string()),
        ("shot_regime", pa.string()),
        ("trial_id", pa.string()),
        ("world_id", pa.string()),
        ("suite", pa.string()),
        ("split", pa.string()),
        ("stratum", pa.string()),
        ("query_type", pa.string()),
        ("variant", pa.string()),
        ("wrapper_name", pa.string()),
        ("seq_len", pa.int32()),
        ("exemplar_world_ids", pa.list_(pa.string())),
        ("exemplar_trial_ids", pa.list_(pa.string())),
        ("gold_label", pa.string()),
        ("predicted_label", pa.string()),
        ("is_correct_greedy", pa.bool_()),
        ("constrained_pred_label", pa.string()),
        ("is_correct_constrained", pa.bool_()),
        ("is_greedy_in_domain", pa.bool_()),
        ("top1_full_vocab_token_id", pa.int32()),
        ("top1_full_vocab_token_str", pa.string()),
        ("top1_semantic_token_id", pa.int32()),
        ("top1_semantic_token_str", pa.string()),
        ("candidate_labels", pa.list_(pa.string())),
        ("candidate_logits", pa.list_(pa.float32())),
        ("logsumexp_full_vocab", pa.float32()),
        ("logsumexp_semantic_vocab", pa.float32()),
        ("semantic_mass_score", pa.float32()),
    ]
)
