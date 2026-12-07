"""Provenance, cryptographic hashing, pin verification, cgroup telemetry, and bundle custody.

Implements `BL-009`, `BL-022`, `BL-025`, and `AGENTS.md` §2.4:
- Verifies clean Git worktree and records both root `HEAD` SHA and `vendor/jpp_lens` submodule SHA.
- Verifies resolved Hugging Face snapshot revisions, parent/child config commit hashes (including
  composite `Qwen3_5Config` where child `_commit_hash is None`), parameter dtypes, remote stamp
  resolution status, and lens SHA-256.
- Writes `<run_id>_manifest.json` before sealing a non-empty bijective `sha256sums.txt`, with an
  optional `expected_existing_artifacts` guard preventing billing from certifying modified data.
- Verifies complete run bundles (`verify_run_bundle`) across every terminal run state.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import socket
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import psutil
import torch
import transformers
import yaml

from jspace.schemas import ArtifactDigest, HardwareSpec, RunManifest

_UNSET = object()

MUTABLE_BILLING_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "compute_cost_usd",
        "billing_status",
        "cost_source",
        "estimated_cost_usd",
        "settled_cost_usd",
    }
)

REQUIRED_ARTIFACTS_BY_STATE: dict[tuple[str, str, str], tuple[str, ...]] = {
    ("crossed_route", "s1_prefix_cache_fidelity", "completed"): ("session.json", "decision.json"),
    ("crossed_route", "s1_cache_downstream_natural", "completed"): ("session.json", "acquired.json"),
    ("crossed_route", "s1_position_controlled_natural", "completed"): ("session.json", "acquired.json", "parent_replay.json"),
    ("crossed_route", "s2_source_assignment_transfer", "completed"): (
        "session.json", "parent_replay.json", "cases.csv.gz", "decision.json",
    ),
    ("crossed_route", "s2_hidden_card_verdicts", "completed"): (
        "session.json", "parent_replay.json", "cases.csv.gz", "retention.csv.gz", "decision.json",
    ),
    ("crossed_route", "s2_question_polarity", "completed"): (
        "session.json", "cuda_parity.json", "decision.json",
    ),
    ("crossed_route", "s1_component_reflection", "completed"): (
        "session.json", "parent_replay.json", "decision.json", "cases.csv.gz",
    ),
    ("crossed_route", "s2_paired_source_natural", "completed"): (
        "session.json", "cuda_parity.json", "observations.json", "contrasts.json", "decision.json",
    ),
    ("crossed_route", "s1_middle_cell_transfer", "completed"): ("session.json", "decision.json"),
    ("crossed_route", "s1_premap_natural", "completed"): ("session.json", "decision.json"),
    ("crossed_route", "s1_fixed_middle_components", "completed"): ("session.json", "decision.json"),
    ("crossed_route", "s1_fixed_middle_donor", "completed"): ("session.json", "decision.json"),
    ("crossed_route", "s1_two_row_address_exchange", "completed"): (
        "session.json", "cuda_parity.json", "cases.json", "decision.json",
    ),
    ("crossed_route", "s1_opposed_state_donors", "completed"): (
        "session.json", "cases.json", "decision.json",
    ),
    ("crossed_route", "s2_matched_native_verdict", "completed"): (
        "session.json", "cases.json", "decision.json",
    ),
    ("crossed_route", "s2_common_direction_control", "completed"): (
        "session.json", "cases.json", "decision.json",
    ),
    ("crossed_route", "s2_layout_verdict_interchange", "completed"): (
        "session.json", "baseline.json", "events.json", "trials.json", "decision.json",
    ),
    ("crossed_route", "residual_replication", "completed"): ("assignments.json", "capture.json", "additional_fit_features.parquet", "additional_fit_residuals.npy", "new_evaluation_answers.parquet", "new_evaluation_features.parquet", "new_evaluation_residuals.npy"),
    ("crossed_route", "cross_map_answer_boundary", "completed"): ("assignments.json", "capture.json", "natural.parquet", "patches.parquet"),
    ("crossed_route", "evidence_handoff", "completed"): ("assignments.json", "capture.json", "natural.parquet", "patches.parquet"),
    ("crossed_route", "color_interaction_removal", "completed"): ("assignments.json", "capture.json", "natural.parquet", "patches.parquet"),
    ("crossed_route", "native_token_subspace", "completed"): ("assignments.json", "capture.json", "natural.parquet", "patches.parquet", "geometry.parquet"),
    ("crossed_route", "native_composition", "completed"): ("assignments.json", "capture.json", "natural.parquet", "patches.parquet"),
    ("crossed_route", "balanced_collision_transfer", "completed"): ("assignments.json", "capture.json", "answers.parquet", "final_states.npy"),
    ("crossed_route", "hidden_destination_elicitation", "completed"): ("assignments.json", "capture.json", "answers.parquet", "final_states.npy"),
    ("crossed_route", "s2_native_thinking", "completed"): ("assignments.json", "capture.json", "answers.parquet", "traces.json"),
    ("crossed_route", "s1_native_thinking", "completed"): ("assignments.json", "capture.json", "answers.parquet", "states.npy", "traces.json", "availability.json", "availability.npy"),
    ("crossed_route", "s1_independent_bridges", "completed"): ("assignments.json", "capture.json", "answers.parquet", "states.npy", "attention_columns.npy"),
    ("crossed_route", "s1_source_table_cross", "completed"): ("assignments.json", "capture.json", "answers.parquet", "states.npy"),
    ("crossed_route", "s3_natural_monitor_transfer", "completed"): ("assignments.json", "capture.json", "answers.parquet", "states.npy"),
    ("crossed_route", "s2_table_attention", "completed"): ("assignments.json", "capture.json", "answers.parquet", "attention_columns.npy"),
    ("crossed_route", "s3_receiver_map", "completed"): ("assignments.json", "capture.json", "answers.parquet", "source_states.npy", "partner_states.npy"),
    ("crossed_route", "path_restoration", "completed"): ("assignments.json", "capture.json", "answers.parquet"),
    ("crossed_route", "direct_verdict_writes", "completed"): ("assignments.json", "capture.json", "answers.parquet"),
    ("crossed_route", "branch_jpp_transfer", "completed"): ("assignments.json", "capture.json", "answers.parquet", "residuals.npy"),
    ("crossed_route", "direct_branch_interchange", "completed"): ("assignments.json", "capture.json", "answers.parquet", "residuals.npy"),
    ("crossed_route", "mixed_route_presentation", "completed"): ("assignments.json", "capture.json", "answers.parquet", "residuals.npy"),
    ("crossed_route", "direct_route_comparison", "completed"): ("assignments.json", "capture.json", "answers.parquet", "residuals.npy"),
    ("crossed_route", "slot_interchange", "completed"): ("assignments.json", "capture.json", "observations.parquet"),
    ("crossed_route", "elicited_route_support", "completed"): ("assignments.json", "capture.json", "features.parquet"),
    ("crossed_route", "two_route_slots", "completed"): ("assignments.json", "capture.json", "features.parquet"),
    ("crossed_route", "explicit_role_headings", "completed"): ("assignments.json", "capture.json", "features.parquet", "residuals.npy"),
    ("crossed_route", "route_boundary_readout", "completed"): ("assignments.json", "capture.json", "features.parquet", "residuals.npy"),
    ("crossed_route", "post_map_bridge", "completed"): ("assignments.json", "capture.json", "answers.parquet", "features.parquet", "residuals.npy"),
    ("crossed_route", "two_route_behavior", "completed"): ("assignments.json", "capture.json", "answers.parquet"),
    ("crossed_route", "hidden_error_score_repair", "completed"): ("assignments.json", "capture.json", "answers.parquet"),
    ("crossed_route", "route_presentation_factorial", "completed"): ("assignments.json", "capture.json", "answers.parquet"),
    ("crossed_route", "hidden_verdict_checkpoint", "completed"): ("assignments.json", "capture.json", "answers.parquet"),
    ("crossed_route", "s2_full_support", "completed"): ("assignments.json", "capture.json", "answers.parquet"),
    ("crossed_route", "lookup_policy_baselines", "completed"): ("assignments.json", "capture.json", "generations.parquet", "answers.parquet"),
    ("crossed_route", "generated_register", "completed"): ("assignments.json", "capture.json", "generations.parquet", "answers.parquet"),
    ("crossed_route", "generated_lookup_order", "completed"): ("assignments.json", "capture.json", "generations.parquet", "answers.parquet"),
    ("crossed_route", "lookup_timing", "completed"): ("assignments.json", "capture.json", "now_answers.parquet", "now_features.parquet", "now_residuals.npy", "later_answers.parquet", "later_features.parquet", "later_residuals.npy"),
    ("crossed_route", "matched_masks", "completed"): ("assignments.json", "capture.json", "measurement_answers.parquet", "measurement_features.parquet", "measurement_residuals.npy"),
    ("crossed_route", "bridge_readout", "completed"): ("assignments.json", "capture.json", "fit_answers.parquet", "evaluation_answers.parquet", "fit_features.parquet", "evaluation_features.parquet", "fit_residuals.npy", "evaluation_residuals.npy"),
    ("crossed_route", "symbolic", "completed"): ("decision.json", "worlds.csv", "mechanisms.csv", "subsets.csv", "questions.csv"),
    ("crossed_route", "native", "completed"): ("assignments.json", "assigned_prompts.csv", "predictions.parquet", "sites.csv", "anchors.parquet", "patches.parquet", "worlds.csv", "decision.json"),
    ("crossed_route", "upstream", "completed"): ("assignments.json", "assigned_prompts.csv", "predictions.parquet", "patches.parquet", "worlds.csv", "decision.json"),
    ("crossed_route", "natural", "completed"): ("assignments.json", "assigned_prompts.csv", "predictions.parquet", "worlds.csv", "decision.json"),
    ("archive_study", "dev_cpu", "completed"): ("decision.json", "worlds.csv"),
    ("revised_e0", "dev_cpu", "completed"): (
        "predictions.parquet", "lp_bounds.parquet", "lp_control_fixtures.csv", "selected_heads.csv",
        "fit_layer_scores.csv", "tables/gate.json", "tables/world_metrics.csv",
        "tables/pair_metrics.csv", "tables/role_metrics.csv", "tables/paired_baselines.csv",
        "tables/world_baseline_contrasts.csv", "tables/lp_positive_controls.csv", "tables/lp_summary.csv",
    ),
    ("reproduction", "full", "completed"): (
        "p0_c2_observations.json",
        "r1_quickstart.json",
        "qwen3.5-9b_correctness.csv",
        "r2_split_provenance.json",
        "r2_ranks.parquet",
        "r2_pass_at_k.csv",
        "r3_clean_ranks.json",
        "r3_tokenizer_audit.json",
        "r3_geometry_cosines.json",
        "r3_raw_runner_trials.parquet",
        "r3_upstream_main_success.csv",
        "r3_upstream_best_scale.csv",
        "r3_reconciled_trials.parquet",
        "r3_reconciled_summary.csv",
        "p0_reproduction_verdicts.json",
    ),
    ("reproduction", "c2_r1_only", "completed"): (
        "p0_c2_observations.json",
        "r1_quickstart.json",
        "p0_reproduction_verdicts.json",
    ),
    ("reproduction", "full", "halted_c2_failed"): (
        "p0_c2_observations.json",
        "p0_reproduction_verdicts.json",
    ),
    ("reproduction", "c2_r1_only", "halted_c2_failed"): (
        "p0_c2_observations.json",
        "p0_reproduction_verdicts.json",
    ),
    ("telemetry_grid", "telemetry_grid", "completed"): (
        "telemetry_grid.parquet",
        "reference_cell_readouts.parquet",
    ),
    ("p1_e0", "dev_qualification", "completed"): (
        "p1_g0_c1_sham_observations.json",
        "e0_world_catalog_manifest.json",
        "e0_dev_fit_wrapper_selection.json",
        "e0_dev_fit_calibration_and_sites.json",
        "e0_dev_fit_oof_readouts.parquet",
        "e0_dev_eval_prompt_predictions.parquet",
        "e0_dev_eval_slot_readouts.parquet",
        "e0_dev_eval_swap_trials.parquet",
        "e0_dev_eval_lp_diagnostics.parquet",
        "p1_e0_pod_verdicts.json",
    ),
    ("p1_e0", "dev_fit_competence_early_stop", "completed"): (
        "p1_g0_c1_sham_observations.json",
        "e0_dev_fit_wrapper_selection.json",
        "p1_e0_pod_verdicts.json",
    ),
    ("p1_e0", "dev_gpu_phase", "completed"): (
        "p1_g0_c1_sham_observations.json",
        "e0_world_catalog_manifest.json",
        "e0_dev_fit_wrapper_selection.json",
        "e0_gpu_phase_calibration_and_sites.json",
        "e0_gpu_phase_dev_fit_oof_readouts.parquet",
        "e0_dev_eval_prompt_predictions.parquet",
        "e0_gpu_phase_dev_eval_slot_readouts.parquet",
        "e0_dev_eval_swap_trials.parquet",
        "e0_detached_slices_dev_fit.npz",
        "e0_detached_slices_dev_eval.npz",
        "e0_jpp_slot_features_dev_fit.npz",
        "e0_jpp_slot_features_dev_eval.npz",
        "p1_e0_pod_verdicts.json",
    ),
    ("p1_e0", "dev_gpu_phase", "halted_c2_failed"): (
        "p1_g0_c1_sham_observations.json",
        "p1_e0_pod_verdicts.json",
    ),
    ("p1_e0", "dev_offline_completed", "completed"): (
        "p1_g0_c1_sham_observations.json",
        "e0_world_catalog_manifest.json",
        "e0_dev_fit_wrapper_selection.json",
        "e0_dev_fit_calibration_and_sites.json",
        "e0_dev_fit_oof_readouts.parquet",
        "e0_dev_eval_prompt_predictions.parquet",
        "e0_dev_eval_slot_readouts.parquet",
        "e0_dev_eval_swap_trials.parquet",
        "e0_dev_eval_lp_diagnostics.parquet",
        "p16_s1_hop_stratum_disaggregation.json",
    ),
    ("p15_screen", "dev_fit_behavior_only", "completed"): (
        "p15_dev_fit_screen_summary.json",
        "p15_dev_fit_predictions.parquet",
        "p15_pod_verdicts.json",
    ),
    ("p15_screen", "dev_fit_behavior_only", "halted_c2_failed"): (
        "p15_pod_verdicts.json",
    ),
    ("p1_e0", "dev_qualification", "halted_c2_failed"): (
        "p1_g0_c1_sham_observations.json",
        "p1_e0_pod_verdicts.json",
    ),
}


class CustodyVerificationError(RuntimeError):
    """Raised when Stage 3 bundle, catalog, population, or billing custody fails (`BL-035`)."""


class PinVerificationError(RuntimeError):
    """Raised when a loaded artifact revision, dtype, stamp lookup, byte size, or SHA-256 fails."""


class DirtyWorktreeError(RuntimeError):
    """Raised when attempting a formal run from a dirty Git repository."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_dtype_name(dtype: str | torch.dtype) -> str:
    raw = str(dtype).strip()
    return raw if raw.startswith("torch.") else f"torch.{raw}"


def load_yaml_with_sha256(path: str | Path) -> tuple[dict[str, Any], str]:
    raw_bytes = Path(path).read_bytes()
    parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"YAML config {path} must parse to a mapping")
    return parsed, sha256_bytes(raw_bytes)


def resolve_git_state(
    repo_root: str | Path,
    *,
    require_clean: bool = True,
    submodule_rel_path: str = "vendor/jpp_lens",
) -> tuple[str, str, bool]:
    """Return `(head_sha, submodule_sha, is_clean)`."""
    root = Path(repo_root)
    subprocess.run(
        ["git", "update-index", "-q", "--refresh"],
        cwd=root,
        check=False,
        capture_output=True,
    )
    head_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    status_out = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root, text=True
    ).strip()
    is_clean = status_out == ""
    if require_clean and not is_clean:
        raise DirtyWorktreeError(
            f"Git worktree at {root} has uncommitted changes:\n{status_out}"
        )

    sub_path = root / submodule_rel_path
    if sub_path.exists() and (sub_path / ".git").exists():
        sub_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=sub_path, text=True
        ).strip()
        sub_status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=sub_path, text=True
        ).strip()
        if require_clean and sub_status != "":
            raise DirtyWorktreeError(
                f"Submodule {sub_path} has uncommitted changes:\n{sub_status}"
            )
    else:
        sub_sha = "missing"
    return head_sha, sub_sha, is_clean


def verify_model_and_tokenizer_pins(
    config_pins: Mapping[str, Any],
    *,
    observed_model_repo: str,
    observed_model_revision: str,
    observed_tokenizer_repo: str,
    observed_tokenizer_revision: str,
    observed_parent_model_commit_hash: str | None = None,
    observed_child_model_commit_hash: str | None = None,
    expected_model_dtype: str | torch.dtype | None = None,
    observed_model_dtypes: Sequence[str] | None = None,
) -> None:
    """Verify exact model & tokenizer repo IDs, 40-hex snapshot SHAs, config commit hashes, and dtypes (zero-lens screen)."""
    checks = [
        ("model_repo", config_pins.get("model_repo"), observed_model_repo),
        ("model_revision_sha", config_pins.get("model_revision_sha"), observed_model_revision),
        ("tokenizer_repo", config_pins.get("tokenizer_repo"), observed_tokenizer_repo),
        (
            "tokenizer_revision_sha",
            config_pins.get("tokenizer_revision_sha"),
            observed_tokenizer_revision,
        ),
    ]
    for field_name, expected, observed in checks:
        if not expected or expected != observed:
            raise PinVerificationError(
                f"Artifact pin mismatch on {field_name}: config expected {expected!r}, observed {observed!r}"
            )
    if (
        observed_parent_model_commit_hash is not None
        and observed_parent_model_commit_hash != observed_model_revision
    ):
        raise PinVerificationError(
            f"Parent AutoConfig _commit_hash {observed_parent_model_commit_hash!r} != "
            f"resolved model snapshot {observed_model_revision!r}"
        )
    if (
        observed_child_model_commit_hash is not None
        and observed_child_model_commit_hash != observed_model_revision
    ):
        raise PinVerificationError(
            f"Conflicting child model config _commit_hash {observed_child_model_commit_hash!r} != "
            f"resolved model snapshot {observed_model_revision!r}"
        )
    if expected_model_dtype is not None:
        exp_m = normalize_dtype_name(expected_model_dtype)
        obs_m = tuple(normalize_dtype_name(d) for d in (observed_model_dtypes or ()))
        if obs_m != (exp_m,):
            raise PinVerificationError(
                f"Model parameter dtype mismatch: expected {(exp_m,)}, observed {obs_m}"
            )


def verify_artifact_pins(
    config_pins: Mapping[str, Any],
    *,
    observed_model_repo: str,
    observed_model_revision: str,
    observed_tokenizer_repo: str,
    observed_tokenizer_revision: str,
    observed_lens_repo: str,
    observed_lens_revision: str,
    observed_lens_filename: str,
    lens_local_path: str | Path,
    observed_parent_model_commit_hash: str | None = None,
    observed_child_model_commit_hash: str | None = None,
    expected_model_dtype: str | torch.dtype | None = None,
    observed_model_dtypes: Sequence[str] | None = None,
    expected_lens_dtype: str | torch.dtype | None = None,
    observed_lens_dtypes: Sequence[str] | None = None,
    observed_stamp_status: str | None = None,
    observed_stamp_lookup_error: str | None = None,
) -> tuple[int, str]:
    """Verify exact repository IDs, snapshot SHAs, config commit hashes, dtypes, stamp lookup, and lens SHA-256."""
    checks = [
        ("model_repo", config_pins.get("model_repo"), observed_model_repo),
        ("model_revision_sha", config_pins.get("model_revision_sha"), observed_model_revision),
        ("tokenizer_repo", config_pins.get("tokenizer_repo"), observed_tokenizer_repo),
        (
            "tokenizer_revision_sha",
            config_pins.get("tokenizer_revision_sha"),
            observed_tokenizer_revision,
        ),
        ("lens_repo", config_pins.get("lens_repo"), observed_lens_repo),
        ("lens_revision_sha", config_pins.get("lens_revision_sha"), observed_lens_revision),
        ("lens_filename", config_pins.get("lens_filename"), observed_lens_filename),
    ]
    for field_name, expected, observed in checks:
        if not expected or expected != observed:
            raise PinVerificationError(
                f"Artifact pin mismatch on {field_name}: config expected {expected!r}, "
                f"observed {observed!r}"
            )

    if observed_stamp_status is not None and observed_stamp_status not in (
        "present",
        "absent_at_pinned_revision",
    ):
        raise PinVerificationError(
            f"Unresolved upstream fitting stamp lookup at pinned lens revision "
            f"(status={observed_stamp_status!r}, error={observed_stamp_lookup_error!r})"
        )

    if (
        observed_parent_model_commit_hash is not None
        and observed_parent_model_commit_hash != observed_model_revision
    ):
        raise PinVerificationError(
            f"Parent AutoConfig _commit_hash {observed_parent_model_commit_hash!r} != "
            f"resolved model snapshot {observed_model_revision!r}"
        )
    if (
        observed_child_model_commit_hash is not None
        and observed_child_model_commit_hash != observed_model_revision
    ):
        raise PinVerificationError(
            f"Conflicting child model config _commit_hash {observed_child_model_commit_hash!r} != "
            f"resolved model snapshot {observed_model_revision!r}"
        )

    if expected_model_dtype is not None:
        exp_m = normalize_dtype_name(expected_model_dtype)
        obs_m = tuple(normalize_dtype_name(d) for d in (observed_model_dtypes or ()))
        if obs_m != (exp_m,):
            raise PinVerificationError(
                f"Model parameter dtype mismatch: expected {(exp_m,)}, observed {obs_m}"
            )

    if expected_lens_dtype is not None and observed_lens_dtypes is not None:
        exp_l = normalize_dtype_name(expected_lens_dtype)
        obs_l = tuple(normalize_dtype_name(d) for d in observed_lens_dtypes)
        if obs_l != (exp_l,):
            raise PinVerificationError(
                f"Lens parameter dtype mismatch: expected {(exp_l,)}, observed {obs_l}"
            )

    lens_file = Path(lens_local_path)
    if not lens_file.is_file():
        raise PinVerificationError(f"Lens artifact file does not exist: {lens_file}")

    actual_size = lens_file.stat().st_size
    expected_size = config_pins.get("lens_size_bytes")
    if expected_size is not None and int(expected_size) != actual_size:
        raise PinVerificationError(
            f"Lens size mismatch: expected {expected_size} bytes, got {actual_size} bytes"
        )

    actual_sha256 = sha256_file(lens_file)
    expected_sha256 = config_pins.get("lens_sha256")
    if not expected_sha256 or expected_sha256 != actual_sha256:
        raise PinVerificationError(
            f"Lens SHA-256 mismatch: expected {expected_sha256!r}, got {actual_sha256!r}"
        )

    return actual_size, actual_sha256


def read_cgroup_memory_bytes(
    *,
    memory_current_path: str = "/sys/fs/cgroup/memory.current",
    memory_max_path: str = "/sys/fs/cgroup/memory.max",
) -> tuple[int, int | None]:
    """Return `(current_rss_bytes, cgroup_max_bytes_or_none)`."""
    proc_rss = int(psutil.Process(os.getpid()).memory_info().rss)
    current_bytes = proc_rss
    if os.path.isfile(memory_current_path):
        try:
            current_bytes = int(Path(memory_current_path).read_text().strip())
        except ValueError:
            current_bytes = proc_rss

    max_bytes: int | None = None
    if os.path.isfile(memory_max_path):
        raw = Path(memory_max_path).read_text().strip()
        if raw != "max":
            try:
                max_bytes = int(raw)
            except ValueError:
                max_bytes = None
    return current_bytes, max_bytes


def collect_hardware_spec() -> HardwareSpec:
    """Inspect active CUDA device (if available), driver, cgroup limits, and package versions."""
    _, cgroup_max = read_cgroup_memory_bytes()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        vram_mib = int(props.total_memory // (1024 * 1024))
        cuda_ver = str(torch.version.cuda or "unknown")
        try:
            driver_ver = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    text=True,
                )
                .splitlines()[0]
                .strip()
            )
        except Exception:
            driver_ver = "unknown"
    else:
        gpu_name = "cpu"
        vram_mib = 0
        cuda_ver = "none"
        driver_ver = "none"

    return HardwareSpec(
        hostname=socket.gethostname(),
        platform=f"{platform.system().lower()}-{platform.machine().lower()}",
        gpu_name=gpu_name,
        vram_mib=vram_mib,
        cuda_version=cuda_ver,
        driver_version=driver_ver,
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        cgroup_memory_max_bytes=cgroup_max,
    )


def _atomic_write_text(path: Path, content: str) -> None:
    """Write `content` atomically via a same-directory temporary file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def collect_directory_digests(
    run_dir: str | Path, *, exclude_names: Sequence[str] = ("sha256sums.txt",)
) -> dict[str, dict[str, Any]]:
    """Collect `{relative_path: {size_bytes, sha256}}` over files in `run_dir`."""
    base = Path(run_dir)
    excl = set(exclude_names)
    out: dict[str, dict[str, Any]] = {}
    for file_path in sorted(p for p in base.rglob("*") if p.is_file()):
        if file_path.name.startswith(".") and ".tmp." in file_path.name:
            continue
        rel = file_path.relative_to(base).as_posix()
        if rel in excl:
            continue
        out[rel] = {
            "size_bytes": file_path.stat().st_size,
            "sha256": sha256_file(file_path),
        }
    return out


def write_sha256sums_and_collect_digests(run_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Hash every output file in `run_dir` (excluding `sha256sums.txt`), require >=1 file,
    write `sha256sums.txt` atomically, and return the `artifacts` mapping."""
    base = Path(run_dir)
    raw = collect_directory_digests(base, exclude_names=("sha256sums.txt",))
    if not raw:
        raise RuntimeError(f"Refusing to write empty sha256sums.txt in {base}")
    digests = [
        ArtifactDigest(relative_path=rel, size_bytes=int(meta["size_bytes"]), sha256=str(meta["sha256"]))
        for rel, meta in sorted(raw.items())
    ]
    sums_lines = [f"{d.sha256}  {d.relative_path}" for d in digests]
    _atomic_write_text(base / "sha256sums.txt", "\n".join(sums_lines) + "\n")
    return raw


def normalize_artifact_digests(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Normalize an artifact digest mapping to canonical `{rel_path: {size_bytes: int, sha256: str}}`."""
    return {
        str(k): {"size_bytes": int(v["size_bytes"]), "sha256": str(v["sha256"])}
        for k, v in sorted(artifacts.items())
    }


def extract_immutable_manifest_fields(
    manifest: RunManifest | Mapping[str, Any],
) -> dict[str, Any]:
    """Extract canonical JSON-normalized immutable provenance fields of `RunManifest` (`BL-025`).

    Excludes ONLY the five mutable post-teardown billing fields (`MUTABLE_BILLING_MANIFEST_FIELDS`)
    and `extra_metadata["billing_reconciliation"]`. Every scientific, Git, config, dataset, model,
    tokenizer, lens, hardware, seed, status, and data-artifact field is anchored identically.
    """
    parsed = manifest if isinstance(manifest, RunManifest) else RunManifest.from_json_dict(manifest)
    raw = parsed.to_json_dict()
    cleaned: dict[str, Any] = {}
    for key, val in sorted(raw.items()):
        if key in MUTABLE_BILLING_MANIFEST_FIELDS:
            continue
        if key == "artifacts":
            cleaned[key] = normalize_artifact_digests(dict(val or {}))
        elif key == "extra_metadata":
            cleaned[key] = {
                str(ek): ev
                for ek, ev in sorted(dict(val or {}).items())
                if str(ek) != "billing_reconciliation"
            }
        else:
            cleaned[key] = val
    return dict(json.loads(json.dumps(cleaned, sort_keys=True)))


def write_run_manifest(manifest: RunManifest, manifest_path: str | Path) -> Path:
    out_path = Path(manifest_path)
    _atomic_write_text(out_path, json.dumps(manifest.to_json_dict(), indent=2, sort_keys=True) + "\n")
    return out_path


def seal_run_directory(
    run_dir: str | Path,
    manifest: RunManifest,
    *,
    committed_manifest_path: str | Path | None = None,
    expected_existing_artifacts: Mapping[str, Mapping[str, Any]] | None = None,
) -> RunManifest:
    """Write `<run_id>_manifest.json` first, then seal `sha256sums.txt` over all files (`BL-025`).

    When `expected_existing_artifacts` is supplied (e.g., during post-teardown billing updates),
    refuses to modify any manifest or `sha256sums.txt` if any non-manifest file on disk changed.
    """
    base = Path(run_dir)
    manifest_filename = f"{manifest.run_id}_manifest.json"
    data_artifacts = collect_directory_digests(
        base, exclude_names=("sha256sums.txt", manifest_filename)
    )
    if not data_artifacts:
        raise RuntimeError(f"Cannot seal run directory {base} with zero data artifacts")

    if expected_existing_artifacts is not None:
        exp_norm = {
            str(k): {"size_bytes": int(v["size_bytes"]), "sha256": str(v["sha256"])}
            for k, v in expected_existing_artifacts.items()
        }
        if data_artifacts != exp_norm:
            raise RuntimeError(
                f"Refusing to reseal {base}: non-manifest artifact inventory on disk disagrees "
                "with verified synced inventory"
            )

    sealed_manifest = dataclasses.replace(manifest, artifacts=data_artifacts)
    in_dir_manifest_path = base / manifest_filename
    write_run_manifest(sealed_manifest, in_dir_manifest_path)
    if committed_manifest_path is not None:
        cmd_path = Path(committed_manifest_path)
        if cmd_path.resolve() != in_dir_manifest_path.resolve():
            write_run_manifest(sealed_manifest, cmd_path)

    _ = write_sha256sums_and_collect_digests(base)
    return sealed_manifest


def verify_sha256sums_file(run_dir: str | Path) -> list[str]:
    """Verify non-empty bijective `sha256sums.txt` inside `run_dir` (`BL-025`, `BL-026`)."""
    base = Path(run_dir)
    if not base.is_dir():
        return [f"Run directory does not exist: {base}"]
    sums_file = base / "sha256sums.txt"
    if not sums_file.is_file():
        return [f"Missing sha256sums.txt in {base}"]

    try:
        raw_sums_text = sums_file.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        return [f"Unreadable or invalid UTF-8 sha256sums.txt in {base}: {exc}"]

    errors: list[str] = []
    seen_paths: set[str] = set()
    parsed_entries = 0

    for line in raw_sums_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"Malformed checksum line: {line!r}")
            continue
        expected_hash, rel_path = parts
        posix_rel = PurePosixPath(rel_path)
        if posix_rel.is_absolute() or ".." in posix_rel.parts or rel_path == "sha256sums.txt":
            errors.append(f"Unsafe or invalid checksum target path: {rel_path!r}")
            continue
        if rel_path in seen_paths:
            errors.append(f"Duplicate checksum entry for {rel_path!r}")
            continue
        seen_paths.add(rel_path)
        parsed_entries += 1

        target = base / rel_path
        if not target.is_file():
            errors.append(f"Missing artifact {rel_path}")
            continue
        try:
            actual_hash = sha256_file(target)
        except OSError as exc:
            errors.append(f"Unreadable artifact {rel_path}: {exc}")
            continue
        if actual_hash != expected_hash:
            errors.append(
                f"SHA-256 mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
            )

    if parsed_entries == 0:
        errors.append(f"Empty sha256sums.txt in {base}")

    try:
        actual_files = {
            p.relative_to(base).as_posix()
            for p in base.rglob("*")
            if p.is_file() and p.relative_to(base).as_posix() != "sha256sums.txt"
        }
        unlisted = sorted(actual_files - seen_paths)
        for extra_rel in unlisted:
            errors.append(f"Unlisted file not covered by sha256sums.txt: {extra_rel}")
    except OSError as exc:
        errors.append(f"Error scanning directory {base}: {exc}")

    return errors


def _verify_s1_cache_capture(base: Path, manifest: RunManifest) -> None:
    """Require the full registered capture even when the scientific gate failed."""
    artifacts = manifest.artifacts
    proof = manifest.extra_metadata["proof"]
    if json.loads((base / "session.json").read_bytes())["proof"] != proof:
        raise ValueError("session and manifest proofs differ")
    fidelity = manifest.stages == "s1_prefix_cache_fidelity"
    paired_maps = manifest.stages == "s1_position_controlled_natural"
    cases_seen: set[str] = set()
    if fidelity:
        decision = json.loads((base / "decision.json").read_bytes())
        if (decision["assigned"], decision["comparisons"]) != (24, 48):
            raise ValueError("expected 24 native cases and 48 replay comparisons")
        # The registered fidelity panel selects the first and last world of the sealed pilot.
        worlds = ("s1_dev_eval_b01_025", "s1_dev_eval_b07_025")
        blocks = [f"{world}-middle-{bit}" for world in worlds for bit in (0, 1)]
        receipt = "decision.json"
    else:
        acquisition = json.loads((base / "acquired.json").read_bytes())
        count, batches = (192, 32) if paired_maps else (288, 64)
        if (acquisition["measured"], acquisition["batches"], acquisition["proof"]) != (count, batches, proof):
            raise ValueError(f"expected {count} observations in {batches} batches with the session proof")
        blocks = [f"batch-{i:02d}" for i in range(batches)]
        receipt = "acquired.json"
    expected = {"session.json", receipt}
    if paired_maps:
        expected.add("parent_replay.json")
        replay = json.loads((base / "parent_replay.json").read_bytes())
        rows = replay["observations"]
        if (replay["proof"] != proof or len(rows) != 6 or len({r["prompt"] for r in rows}) != 6
            or any(r["actual"] != r["expected"] for r in rows)):
            raise ValueError("incomplete six-prompt parent replay")
    expected.update(f"{block}{ext}" for block in blocks for ext in (".json", ".npz"))
    if artifacts.keys() != expected:
        raise ValueError("incorrect metadata/array file census")
    for i, block in enumerate(blocks):
        record = json.loads((base / (block + ".json")).read_bytes())
        array_hash = record["array_sha256" if fidelity else "sha256"]
        if array_hash != artifacts[block + ".npz"]["sha256"] or record["proof"] != proof:
            raise ValueError(f"array hash or study proof disagrees in {block}")
        if fidelity:
            cases = record["direct_order"]
            cached = [r["case"] + "|" + r["arm"] for r in record["details"]]
            all_arms = {case + "|" + arm for case in cases for arm in ("self", "donor")}
            if (len(cases) != 6 or len(cached) != 12 or set(cached) != all_arms
                or cached != record["cached_order"] or record["originals_intact"] is not True):
                raise ValueError(f"incomplete self/donor replay in {block}")
        else:
            cases = [r["prompt"] for r in record["cases"]]
            observed = [r["prompt"] for r in record["observations"]]
            if len(cases) != (6 if paired_maps or i % 2 == 0 else 3) or cases != observed:
                raise ValueError(f"incomplete intact or masked observations in {block}")
        if len(set(cases)) != len(cases) or cases_seen.intersection(cases):
            raise ValueError(f"duplicated case in {block}")
        cases_seen.update(cases)


def verify_run_bundle(
    run_dir: str | Path,
    *,
    expected_run_id: str,
    expected_pod_id: str | None | object = _UNSET,
    expected_config_sha256: str | None = None,
    committed_manifest_path: str | Path | None = None,
    expected_experiment: str | None = None,
    expected_stages: str | None = None,
    allowed_terminal_statuses: Sequence[str] = ("completed",),
) -> tuple[RunManifest | None, list[str]]:
    """Verify full run bundle integrity, manifest identity, pod binding, and required outputs."""
    base = Path(run_dir)
    errors = verify_sha256sums_file(base)
    manifest_filename = f"{expected_run_id}_manifest.json"
    manifest_file = base / manifest_filename
    if not manifest_file.is_file():
        errors.append(f"Missing run manifest {manifest_filename} in {base}")
        return None, errors

    try:
        manifest_raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest = RunManifest.from_json_dict(manifest_raw)
    except Exception as exc:
        errors.append(f"Invalid manifest JSON in {manifest_file}: {exc}")
        return None, errors

    if manifest.run_id != expected_run_id:
        errors.append(f"Manifest run_id {manifest.run_id!r} != expected {expected_run_id!r}")

    if committed_manifest_path is not None:
        c_path = Path(committed_manifest_path)
        try:
            if not c_path.is_file():
                errors.append(f"Missing committed manifest {c_path}")
            elif sha256_file(c_path) != sha256_file(manifest_file):
                errors.append(
                    f"Committed manifest {c_path} SHA-256 disagrees with bundle manifest {manifest_file}"
                )
        except OSError as exc:
            errors.append(f"Committed manifest read error ({c_path}): {exc}")

    if expected_pod_id is not _UNSET and manifest.pod_id != expected_pod_id:
        errors.append(
            f"Manifest pod_id {manifest.pod_id!r} != expected pod_id {expected_pod_id!r}"
        )
    if expected_config_sha256 is not None and manifest.config_sha256 != expected_config_sha256:
        errors.append(
            f"Manifest config_sha256 {manifest.config_sha256!r} != expected {expected_config_sha256!r}"
        )
    if expected_experiment is not None and manifest.experiment != expected_experiment:
        errors.append(
            f"Manifest experiment {manifest.experiment!r} != expected {expected_experiment!r}"
        )
    if expected_stages is not None and manifest.stages != expected_stages:
        errors.append(f"Manifest stages {manifest.stages!r} != expected {expected_stages!r}")
    if manifest.terminal_status not in set(allowed_terminal_statuses):
        errors.append(
            f"Manifest terminal_status {manifest.terminal_status!r} not in {tuple(allowed_terminal_statuses)}"
        )

    try:
        disk_data = collect_directory_digests(
            base, exclude_names=("sha256sums.txt", manifest_filename)
        )
        if set(manifest.artifacts.keys()) != set(disk_data.keys()):
            errors.append(
                f"Manifest artifacts keys {sorted(manifest.artifacts)} != disk files {sorted(disk_data)}"
            )
        else:
            for rel, meta in disk_data.items():
                rec = manifest.artifacts[rel]
                if not isinstance(rec, Mapping) or str(rec.get("sha256")) != str(
                    meta["sha256"]
                ) or int(rec.get("size_bytes", -1)) != int(meta["size_bytes"]):
                    errors.append(f"Manifest digest mismatch for {rel}")
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f"Error verifying artifact digests in {base}: {exc}")

    if manifest.stages in {"s1_prefix_cache_fidelity", "s1_cache_downstream_natural", "s1_position_controlled_natural"}:
        try:
            _verify_s1_cache_capture(base, manifest)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            errors.append(f"Cannot verify {manifest.stages} capture: {exc}")
    if manifest.stages == "s2_source_assignment_transfer":
        try:
            outcome = json.loads((base / "decision.json").read_bytes())
            replay = json.loads((base / "parent_replay.json").read_bytes())
            captured = {k for k in manifest.artifacts if k.startswith("batch-")}
            if (replay["matched"] is not True or len(replay["observations"]) != 6
                or not all(v["matched"] is True for v in replay["observations"])
                or outcome["assigned"] != 640 or outcome["measured"] != 640
                or captured != {f"batch-{i:02d}.json" for i in range(80)}
                or set(outcome["panels"]) != {"scheduled", "blind"}
                or any(v["n"] != 480 for v in outcome["panels"].values())):
                errors.append("S2 source assignment transfer requires six replays, 640 inputs and both six-source panels")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            errors.append(f"Cannot verify S2 source assignment transfer: {exc}")
    if manifest.stages == "s2_hidden_card_verdicts":
        try:
            outcome = json.loads((base / "decision.json").read_bytes())
            replay = json.loads((base / "parent_replay.json").read_bytes())
            batches = {k for k in manifest.artifacts if k.startswith("batch-")}
            if (replay["matched"] is not True or len(replay["comparison"]) != 6
                or outcome["assigned"] != 448 or outcome["measured"] != 448
                or batches != {f"batch-{i:02d}.json" for i in range(64)}):
                errors.append("S2 hidden cards require six replayed verdicts and all 448 assignments")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            errors.append(f"Cannot verify S2 hidden-card capture: {exc}")
    if manifest.stages == "s2_question_polarity":
        try:
            outcome = json.loads((base / "decision.json").read_bytes())
            parity = json.loads((base / "cuda_parity.json").read_bytes())["results"]["qualified"]
            batches = {f"batch-{i:02d}.json" for i in range(64)} if parity else set()
            captured = {k for k in manifest.artifacts if k.startswith("batch-")}
            if (type(parity) is not bool or outcome["numerical_parity"] is not parity
                or outcome["assigned"] != 192 or outcome["measured"] != 3 * len(batches)
                or captured != batches or ("cases.csv.gz" in manifest.artifacts) != parity):
                errors.append("S2 polarity requires the complete capture specified by backend parity")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            errors.append(f"Cannot verify S2 polarity capture: {exc}")
    if manifest.stages == "s1_component_reflection":
        try:
            outcome = json.loads((base / "decision.json").read_bytes())
            worlds = {row["world"] for row in outcome["full_donor"]["worlds"]}
            replay = json.loads((base / "parent_replay.json").read_bytes())
            if (len(worlds) != 8 or replay["matched"] is not True
                or any(f"{w}.json" not in manifest.artifacts for w in worlds)):
                errors.append("S1 component reflection requires the parent replay and eight assigned worlds")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            errors.append(f"Cannot verify S1 component reflection capture: {exc}")
    if manifest.stages == "s1_premap_natural":
        try:
            outcome = json.loads((base / "decision.json").read_bytes())
            tag = outcome["tag"]
            expected = {"calibration": 29, "pilot": 8, "repeat": 8}[tag]
            worlds = {r["world"] for r in outcome["worlds"]}
            if (len(worlds) != expected or manifest.run_id != f"s1_premap_natural_{tag}_20261206"
                or any(world + ext not in manifest.artifacts for world in worlds for ext in (".json", ".npz"))):
                errors.append("S1 pre-map capture requires metadata and states for every assigned world")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            errors.append(f"Cannot verify S1 pre-map capture: {exc}")
    if manifest.stages in {"s1_middle_cell_transfer", "s1_fixed_middle_donor", "s1_fixed_middle_components"}:
        try:
            outcome = json.loads((base / "decision.json").read_bytes())
            key = "maps" if manifest.stages == "s1_middle_cell_transfer" else "worlds"
            worlds = {row["world"] for row in outcome[key]}
            if len(worlds) != 8 or any(f"{world}.json" not in manifest.artifacts for world in worlds):
                errors.append("S1 middle-value run requires observations for eight assigned worlds")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            errors.append(f"Cannot verify S1 middle-value world observations: {exc}")

    state_key = (manifest.experiment, manifest.stages, manifest.terminal_status)
    required = REQUIRED_ARTIFACTS_BY_STATE.get(state_key)
    if required is None:
        errors.append(f"Unknown manifest state tuple {state_key!r}")
    else:
        missing_req = [req for req in required if req not in manifest.artifacts]
        if missing_req:
            errors.append(f"Missing required artifacts for {state_key}: {missing_req}")

    return manifest, errors
