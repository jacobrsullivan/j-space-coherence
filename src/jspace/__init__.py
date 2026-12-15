"""jspace: Constraint-Consistent Coupling in J-Space core research library."""

from __future__ import annotations

from typing import Any

__version__ = "3.0.0"

from jspace.constraints import (
    MAX_EXHAUSTIVE_ASSIGNMENTS,
    ConstraintEvaluation,
    FactorSpec,
    ValidSupportLPEvaluation,
    check_premise_satisfiability,
    compute_independence_residual,
    compute_lp_compatibility_bounds,
    compute_pairwise_equality_frechet_bounds,
    compute_valid_support_lp_bounds,
    summarize_factor_residuals,
)
from jspace.schemas import (
    MAX_SERIALIZED_CANDIDATES,
    ArtifactDigest,
    CandidateDomainSpec,
    E0EvaluatedSlotRecord,
    E0LPDiagnosticRecord,
    E0PromptPredictionRecord,
    E0SwapTrialRecord,
    HardwareSpec,
    P15ScreenPredictionRecord,
    PartitionAccessError,
    RunManifest,
    SchemaValidationError,
    SlotReadoutRecord,
    SwapReconciliationRecord,
    TelemetryRecord,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BasisDiagnostics": ("jspace.interventions", "BasisDiagnostics"),
    "CoordinateInterchange": ("jspace.interventions", "CoordinateInterchange"),
    "IdentityNoopIntervention": ("jspace.interventions", "IdentityNoopIntervention"),
    "NormMatchedRandomIntervention": ("jspace.interventions", "NormMatchedRandomIntervention"),
    "SubspaceProjectorIntervention": ("jspace.interventions", "SubspaceProjectorIntervention"),
    "UpstreamScaledClampSwap": ("jspace.interventions", "UpstreamScaledClampSwap"),
    "compute_basis_diagnostics": ("jspace.interventions", "compute_basis_diagnostics"),
    "measure_interchange_edit_norms": ("jspace.interventions", "measure_interchange_edit_norms"),
    "CustodyVerificationError": ("jspace.provenance", "CustodyVerificationError"),
    "PinVerificationError": ("jspace.provenance", "PinVerificationError"),
    "BatchedBehavioralPredictions": ("jspace.readouts", "BatchedBehavioralPredictions"),
    "ZeroParamLensOOFResult": ("jspace.readouts", "ZeroParamLensOOFResult"),
    "extract_batched_behavioral_predictions": ("jspace.readouts", "extract_batched_behavioral_predictions"),
    "fit_zero_param_lens_oof": ("jspace.readouts", "fit_zero_param_lens_oof"),
    "agreement_closure_bounds": ("jspace.agreement", "agreement_closure_bounds"),
    "support_bounds": ("jspace.support_coupling", "support_bounds"),
    "partial_bounds": ("jspace.partial_support", "partial_bounds"),
    "minimum_path_conflict": ("jspace.path_coupling", "minimum_path_conflict"),
    "data_root": ("jspace.paths", "data_root"),
    "runs_root": ("jspace.paths", "runs_root"),
    "export_serialized_catalog": ("jspace.tasks", "export_serialized_catalog"),
    "load_serialized_catalog": ("jspace.tasks", "load_serialized_catalog"),
    "VALID_HYBRID_CACHE_MODES": ("jspace.hybrid_cache", "VALID_MODES"),
    "cache_fingerprint": ("jspace.hybrid_cache", "cache_fingerprint"),
    "cache_layer_fingerprint": ("jspace.hybrid_cache", "cache_layer_fingerprint"),
    "compose_hybrid_cache": ("jspace.hybrid_cache", "compose_hybrid_cache"),
    "extract_single_cache": ("jspace.hybrid_cache", "extract_single_cache"),
    "load_offloaded_bf16_model": ("jspace.hybrid_cache", "load_offloaded_bf16_model"),
    "stack_single_caches": ("jspace.hybrid_cache", "stack_single_caches"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'jspace' has no attribute {name!r}")


__all__ = [
    "__version__",
    "ArtifactDigest",
    "BasisDiagnostics",
    "BatchedBehavioralPredictions",
    "CandidateDomainSpec",
    "ConstraintEvaluation",
    "CoordinateInterchange",
    "CustodyVerificationError",
    "E0EvaluatedSlotRecord",
    "E0LPDiagnosticRecord",
    "E0PromptPredictionRecord",
    "E0SwapTrialRecord",
    "FactorSpec",
    "HardwareSpec",
    "IdentityNoopIntervention",
    "MAX_EXHAUSTIVE_ASSIGNMENTS",
    "MAX_SERIALIZED_CANDIDATES",
    "NormMatchedRandomIntervention",
    "P15ScreenPredictionRecord",
    "PartitionAccessError",
    "PinVerificationError",
    "RunManifest",
    "SchemaValidationError",
    "SlotReadoutRecord",
    "SubspaceProjectorIntervention",
    "SwapReconciliationRecord",
    "TelemetryRecord",
    "UpstreamScaledClampSwap",
    "ValidSupportLPEvaluation",
    "ZeroParamLensOOFResult",
    "check_premise_satisfiability",
    "compute_basis_diagnostics",
    "compute_independence_residual",
    "compute_lp_compatibility_bounds",
    "compute_pairwise_equality_frechet_bounds",
    "compute_valid_support_lp_bounds",
    "extract_batched_behavioral_predictions",
    "fit_zero_param_lens_oof",
    "measure_interchange_edit_norms",
    "summarize_factor_residuals",
]
