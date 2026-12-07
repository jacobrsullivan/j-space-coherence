"""Decoders, `K+1` `NULL_UNRESOLVED` probes, world-clustered inference, `scope_id`-keyed LP
diagnostics, intervention cohort scoring, and exhaustive 7-row `Gate G0` decision engine (`Phase P1`).

Implements `implementation-plan-2026-11-30-v5-phase-p1-synthetic-worlds-and-e0-qualification.md`
(`BL-031`, `BL-032`, `BL-033`, `BL-034`, `BL-035`):
- Keeps heavy `sklearn` / `scipy` imports lazy inside fitting/LP functions so cold CPU import stays fast.
- Fits `K+1` (`16` domain labels + `NULL_UNRESOLVED` from `dev_fit` `clue_ablated` states) regularized
  multinomial probes via `world_id`-grouped CV, plus `world_id`-grouped `shuffled_label_probe` controls.
- Computes all-assigned vs. conditional balanced accuracy (assigning conservative `0.0` recall to any
  gold class with zero covered instances), `covered_nll_clean` tie-breaking, `15`-bin `ECE_L1`
  (`tv_epsilon = 0.5 * ECE_L1`), `AURC`, and same-pass simultaneous pair metrics (`C_12`, divergent accuracy).
- Emits and re-verifies `scope_id`-keyed `E0LPDiagnosticRecord`s across per-suite ablated LP controls
  (`ablated_s1_3hop_step2_edge`, `ablated_s2_dest_eq`, `ablated_s3_item_eq`, `ablated_s3_zone_eq_companion`),
  clean pairwise `G_eq`, and separated `world_global_unanchored_tables` vs. `world_global_prompt_conditioned`
  Valid-Support `HiGHS` LPs with `factor_union_upper_bound`.
- Enforces 100% catalog population & field completeness (`verify_e0_population_integrity`), `50%`
  assigned-world `G0-C6` support floors (`7/14` `S1`, `10/20` `S2`), and the exhaustive first-match
  7-row `Gate G0` precedence matrix (`Row 1`–`Row 6`).
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from jspace.constraints import (
    ConstraintEvaluation,
    FactorSpec,
    ValidSupportLPEvaluation,
    compute_lp_compatibility_bounds,
    compute_valid_support_lp_bounds,
)
from jspace.schemas import (
    E0EvaluatedSlotRecord,
    E0LPDiagnosticRecord,
    E0PromptPredictionRecord,
    E0SwapTrialRecord,
    SchemaValidationError,
)
from jspace.tasks import (
    INVARIANT_COHORT,
    VERIFIED_POOLS,
    PromptInstance,
    WorldCatalog,
    WorldSpec,
    build_unanchored_valid_global_assignments,
    score_pairwise_equality_closure,
)


def _softmax_temp_np(logits_MK: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0.0:
        raise SchemaValidationError(f"temperature must be > 0, got {temperature}")
    arr = np.asarray(logits_MK, dtype=np.float64) / float(temperature)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    return (exp_v / np.sum(exp_v, axis=-1, keepdims=True)).astype(np.float64)

PRIMARY_ROLE_PAIRS: tuple[dict[str, Any], ...] = (
    {
        "pair_id": "Pair_1_S1_3hop_bridges",
        "suite": "S1",
        "query_type": "query_final",
        "stratum_prefix": "3hop_",
        "role_1": "X_bridge_1",
        "role_2": "X_bridge_2",
        "shared_domain": False,
        "eligible_sites": ("pos_close_source", "pos_final_pre_answer"),
        "causal_cohort_endpoint": "S1:query_final_16way",
    },
    {
        "pair_id": "Pair_2_S2_diamond_destinations",
        "suite": "S2",
        "query_type": "query_agreement",
        "stratum_prefix": "",
        "role_1": "X_route1_dest",
        "role_2": "X_route2_dest",
        "shared_domain": True,
        "eligible_sites": (
            "pos_route1_cue",
            "pos_route2_cue",
            "pos_close_source",
            "pos_final_pre_answer",
        ),
        "causal_cohort_endpoint": "S2:query_route1_dest_16way",
    },
    {
        "pair_id": "Pair_3_S3_role_bound_items",
        "suite": "S3",
        "query_type": "query_pair_agree",
        "stratum_prefix": "",
        "role_1": "X_e1_item",
        "role_2": "X_e2_item",
        "shared_domain": True,
        "eligible_sites": ("pos_close_e1", "pos_close_e2", "pos_final_pre_answer"),
        "causal_cohort_endpoint": None,
    },
)

AUXILIARY_LP_ROLE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "aux_group_id": "Aux_S1_3hop_endpoints",
        "suite": "S1",
        "query_type": "query_final",
        "stratum_prefix": "3hop_",
        "roles": ("X_source", "X_target"),
        "shared_domain": False,
        "eligible_sites": ("pos_close_source", "pos_final_pre_answer"),
    },
    {
        "aux_group_id": "Aux_S1_2hop_chain",
        "suite": "S1",
        "query_type": "query_final",
        "stratum_prefix": "2hop_",
        "roles": ("X_source", "X_bridge_1", "X_target"),
        "shared_domain": False,
        "eligible_sites": ("pos_close_source", "pos_final_pre_answer"),
    },
    {
        "aux_group_id": "Aux_S2_source_and_bridges",
        "suite": "S2",
        "query_type": "query_agreement",
        "stratum_prefix": "",
        "roles": ("X_source", "X_route1_bridge", "X_route2_bridge"),
        "shared_domain": False,
        "eligible_sites": (
            "pos_route1_cue",
            "pos_route2_cue",
            "pos_close_source",
            "pos_final_pre_answer",
        ),
    },
    {
        "aux_group_id": "Aux_S3_colors",
        "suite": "S3",
        "query_type": "query_pair_agree",
        "stratum_prefix": "",
        "roles": ("X_e1_color", "X_e2_color"),
        "shared_domain": True,
        "eligible_sites": ("pos_close_e1", "pos_close_e2", "pos_final_pre_answer"),
    },
    {
        "aux_group_id": "Aux_S3_zones",
        "suite": "S3",
        "query_type": "query_pair_agree",
        "stratum_prefix": "",
        "roles": ("X_e1_zone", "X_e2_zone"),
        "shared_domain": True,
        "eligible_sites": ("pos_close_e1", "pos_close_e2", "pos_final_pre_answer"),
    },
)

ALL_PRIMARY_DECODERS: tuple[str, ...] = (
    "jpp_temp",
    "logit_temp",
    "random_subspace_temp",
    "jpp_temp_permuted_labels",
    "jpp_slot_linear_probe",
    "jpp_slot_shuffled_probe",
    "full_residual_linear_probe",
    "full_residual_shuffled_probe",
)
NON_NULL_DECODERS: tuple[str, ...] = (
    "jpp_temp",
    "logit_temp",
    "jpp_slot_linear_probe",
    "full_residual_linear_probe",
)
MAIN_GATING_DECODERS: tuple[str, ...] = (
    "jpp_temp",
    "jpp_slot_linear_probe",
    "full_residual_linear_probe",
)
AUX_LP_DECODERS: tuple[str, ...] = ("jpp_temp", "logit_temp")

COHORT_A_CONDITIONS: tuple[str, ...] = (
    "sham_alpha0",
    "jpp_7L_alpha1",
    "jpp_7L_alpha2",
    "jpp_early3L_alpha2",
    "random_plane_7L_alpha2",
    "norm_matched_random_7L_alpha2",
    "unrelated_role_7L_alpha2",
)
COHORT_B_CONDITIONS: tuple[str, ...] = (
    "sham_alpha0",
    "jpp_early3L_alpha2",
    "jpp_7L_alpha2",
    "norm_matched_random_early3L_alpha2",
    "norm_matched_random_7L_alpha2",
)

DEFAULT_G0_THRESHOLDS: dict[str, float | int] = {
    "min_competence_bal_acc": 0.80,
    "min_competence_ci_low": 0.65,
    "marginal_competence_floor": 0.70,
    "min_conditional_role_bal_acc": 0.80,
    "min_marginal_coverage": 0.80,
    "min_joint_pair_coverage": 0.70,
    "min_unconditional_role_bal_acc": 0.64,
    "min_unconditional_ci_low": 0.50,
    "min_shared_divergent_cond_acc": 0.64,
    "min_shared_divergent_uncond_acc": 0.50,
    "min_selectivity_ci_low": 0.25,
    "holm_alpha": 0.05,
    "max_ablated_chance_margin": 0.08,
    "max_ablated_lp_median_r_min": 0.10,
    "min_swap_jpp_minus_null": 0.10,
    "max_swap_16way_random_null": 0.10,
    "min_c6_eligible_worlds_s1": 7,
    "min_c6_eligible_pairs_s1": 20,
    "min_c6_eligible_worlds_s2": 10,
    "min_c6_eligible_pairs_s2": 16,
}


def role_derangement_seed(base_seed: int, suite: str, role_name: str) -> int:
    """Deterministic `PYTHONHASHSEED`-invariant 32-bit seed for permuted-label nulls (`BL-034`)."""
    digest = hashlib.sha256(f"perm_role::{int(base_seed)}::{suite}::{role_name}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def make_derangement_indices(n: int, *, seed: int = 0) -> tuple[int, ...]:
    """Deterministic `n`-element permutation with zero fixed points (`pi[i] != i`, `n >= 2`)."""
    if n < 2:
        raise ValueError(f"Derangement requires n >= 2, got {n}")
    rng = np.random.default_rng(int(seed))
    for _ in range(10_000):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return tuple(int(x) for x in perm)
    return tuple((i + 1) % n for i in range(n))


def build_world_shuffled_labels(
    world_ids: Sequence[str],
    gold_labels: Sequence[str | None],
    is_clue_ablated: Sequence[bool],
    domain_labels: Sequence[str],
    *,
    seed: int = 0,
) -> list[str | None]:
    """World-grouped shuffled labels (`BL-034`): keeps `clue_ablated -> None` (`NULL_UNRESOLVED`)
    intact while applying a seeded per-world label derangement so all prompts inside the same
    `world_id` transform consistently without leaking within-world correlations across CV folds."""
    k = len(domain_labels)
    lbl_to_idx = {lbl: idx for idx, lbl in enumerate(domain_labels)}
    unique_worlds = sorted(set(world_ids))
    perm_by_world: dict[str, tuple[int, ...]] = {}
    for w_idx, wid in enumerate(unique_worlds):
        h = int.from_bytes(
            hashlib.sha256(f"shuffle::{seed}::{wid}".encode()).digest()[:4], "big"
        )
        perm_by_world[wid] = make_derangement_indices(k, seed=h + w_idx)

    shuffled: list[str | None] = []
    for wid, gl, ab in zip(world_ids, gold_labels, is_clue_ablated, strict=True):
        if ab or gl is None:
            shuffled.append(None)
        else:
            p = perm_by_world[wid]
            shuffled.append(domain_labels[p[lbl_to_idx[gl]]])
    return shuffled


@dataclass
class FittedKPlus1Probe:
    """Trained `K+1`-class (`domain_labels` + `NULL_UNRESOLVED`) regularized linear probe."""

    domain_labels: tuple[str, ...]
    best_c: float
    scaler: Any
    clf: Any
    class_index_map: dict[int, int]  # full class id `0..K` -> column in `clf.classes_`
    weights_sha256: str
    oof_cand_logits_NK: np.ndarray
    oof_cand_probs_NK: np.ndarray
    oof_sem_mass_N: np.ndarray

    def predict(self, features_MK: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(cand_logits_MK, cand_probs_MK, sem_mass_M)` on held-out features."""
        x_scaled = self.scaler.transform(np.asarray(features_MK, dtype=np.float32))
        n = x_scaled.shape[0]
        k = len(self.domain_labels)
        raw_dec = np.asarray(self.clf.decision_function(x_scaled), dtype=np.float64)
        if raw_dec.ndim == 1:
            raw_dec = np.column_stack([-raw_dec, raw_dec])
        raw_probs = np.asarray(self.clf.predict_proba(x_scaled), dtype=np.float64)

        full_logits = np.full((n, k + 1), -30.0, dtype=np.float64)
        full_probs = np.zeros((n, k + 1), dtype=np.float64)
        for cls_id, col_idx in self.class_index_map.items():
            full_logits[:, cls_id] = raw_dec[:, col_idx]
            full_probs[:, cls_id] = raw_probs[:, col_idx]

        p_null = np.clip(full_probs[:, k], 0.0, 1.0 - 1e-9)
        sem_mass = np.clip(1.0 - p_null, 0.0, 1.0).astype(np.float32)
        cand_logits = full_logits[:, :k].astype(np.float32)
        cand_probs_raw = full_probs[:, :k]
        denom = np.sum(cand_probs_raw, axis=-1, keepdims=True)
        cand_probs = np.where(denom > 1e-12, cand_probs_raw / np.maximum(denom, 1e-12), 1.0 / k)
        return cand_logits, cand_probs.astype(np.float32), sem_mass


def fit_kplus1_probe_cv(
    features_ND: np.ndarray,
    gold_labels: Sequence[str | None],
    is_clue_ablated: Sequence[bool],
    world_ids: Sequence[str],
    domain_labels: Sequence[str],
    *,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    n_splits: int = 4,
    seed: int = 0,
    max_iter: int = 250,
    balance_clean_by: Sequence[str] | None = None,
    selection_mask: Sequence[bool] | None = None,
) -> FittedKPlus1Probe:
    """Fit `K+1`-class (`0..K-1` candidates + `K = NULL_UNRESOLVED`) probe via `world_id` GroupKFold."""
    from contextlib import nullcontext

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    x_mat = np.asarray(features_ND, dtype=np.float32)
    n = x_mat.shape[0]
    k = len(domain_labels)
    lbl_to_idx = {lbl: idx for idx, lbl in enumerate(domain_labels)}

    y_arr = np.empty(n, dtype=np.int64)
    is_ab = np.asarray(is_clue_ablated, dtype=bool)
    for idx in range(n):
        if is_ab[idx] or gold_labels[idx] is None:
            y_arr[idx] = k  # NULL_UNRESOLVED class
        else:
            y_arr[idx] = lbl_to_idx[str(gold_labels[idx])]

    n_clean = max(1, int(np.sum(y_arr < k)))
    n_null = max(1, int(np.sum(y_arr == k)))
    sample_weights = np.where(y_arr < k, 0.80 * n / n_clean, 0.20 * n / n_null).astype(np.float64)
    selection = y_arr < k
    if selection_mask is not None:
        selection &= np.asarray(selection_mask, dtype=bool)
    if selection_mask is not None and not selection.any():
        raise ValueError("Regularization selection requires clean scoring rows")

    def fit_weights(indices: np.ndarray) -> np.ndarray:
        if balance_clean_by is None:
            return sample_weights[indices]
        strata = np.asarray(balance_clean_by)[indices]
        clean = y_arr[indices] < k
        levels = np.unique(strata[clean])
        if len(levels) != len(set(balance_clean_by)) or clean.all():
            raise ValueError("Training fold lacks clean depth support or ablations")
        weights = np.full(len(indices), 0.20 * len(indices) / (~clean).sum())
        for level in levels:
            keep = clean & (strata == level)
            weights[keep] = 0.80 * len(indices) / (len(levels) * keep.sum())
        return weights

    groups = np.asarray(world_ids)
    eff_splits = min(int(n_splits), len(set(world_ids)))
    gkf = GroupKFold(n_splits=max(2, eff_splits))

    best_c = float(c_grid[0])
    best_oof_score = -1.0
    best_oof_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    if sys.platform.startswith("linux") or (os.cpu_count() or 1) > 16:
        from threadpoolctl import threadpool_limits

        blas_ctx: Any = threadpool_limits(limits=1)
    else:
        blas_ctx = nullcontext()
    with blas_ctx:
        for c_val in c_grid:
            oof_logits = np.zeros((n, k), dtype=np.float32)
            oof_probs = np.full((n, k), 1.0 / k, dtype=np.float32)
            oof_mass = np.zeros(n, dtype=np.float32)

            for tr_idx, va_idx in gkf.split(x_mat, y_arr, groups):
                x_tr_raw = x_mat[tr_idx].astype(np.float64)
                mu = np.mean(x_tr_raw, axis=0)
                sd = np.std(x_tr_raw, axis=0)
                sd[sd == 0.0] = 1.0
                x_tr = (x_tr_raw - mu) / sd
                x_va = (x_mat[va_idx].astype(np.float64) - mu) / sd
                clf = LogisticRegression(
                    C=float(c_val), max_iter=int(max_iter), random_state=int(seed)
                )
                clf.fit(x_tr, y_arr[tr_idx], sample_weight=fit_weights(tr_idx))

                c_map = {int(cls_v): col_i for col_i, cls_v in enumerate(clf.classes_)}
                raw_d = np.asarray(clf.decision_function(x_va), dtype=np.float64)
                if raw_d.ndim == 1:
                    raw_d = np.column_stack([-raw_d, raw_d])
                raw_p = np.asarray(clf.predict_proba(x_va), dtype=np.float64)

                fl = np.full((len(va_idx), k + 1), -30.0, dtype=np.float64)
                fp = np.zeros((len(va_idx), k + 1), dtype=np.float64)
                for cls_v, col_i in c_map.items():
                    fl[:, cls_v] = raw_d[:, col_i]
                    fp[:, cls_v] = raw_p[:, col_i]

                pn = np.clip(fp[:, k], 0.0, 1.0 - 1e-9)
                oof_mass[va_idx] = np.clip(1.0 - pn, 0.0, 1.0).astype(np.float32)
                oof_logits[va_idx] = fl[:, :k].astype(np.float32)
                cp_raw = fp[:, :k]
                den = np.sum(cp_raw, axis=-1, keepdims=True)
                oof_probs[va_idx] = np.where(
                    den > 1e-12, cp_raw / np.maximum(den, 1e-12), 1.0 / k
                ).astype(np.float32)

            clean_mask = selection
            preds_clean = np.argmax(oof_probs[clean_mask], axis=-1)
            acc = float(np.mean(preds_clean == y_arr[clean_mask])) if np.any(clean_mask) else 0.0
            if acc > best_oof_score + 1e-12:
                best_oof_score = acc
                best_c = float(c_val)
                best_oof_tuple = (oof_logits, oof_probs, oof_mass)

        assert best_oof_tuple is not None
        full_scaler = StandardScaler()
        x_all = full_scaler.fit_transform(x_mat)
        full_clf = LogisticRegression(C=best_c, max_iter=int(max_iter), random_state=int(seed))
        full_clf.fit(x_all, y_arr, sample_weight=fit_weights(np.arange(n)))
    full_map = {int(cls_v): col_i for col_i, cls_v in enumerate(full_clf.classes_)}

    coef_bytes = np.asarray(full_clf.coef_, dtype=np.float32).tobytes() + np.asarray(
        full_clf.intercept_, dtype=np.float32
    ).tobytes()
    w_sha = hashlib.sha256(coef_bytes).hexdigest()

    return FittedKPlus1Probe(
        domain_labels=tuple(domain_labels),
        best_c=best_c,
        scaler=full_scaler,
        clf=full_clf,
        class_index_map=full_map,
        weights_sha256=w_sha,
        oof_cand_logits_NK=best_oof_tuple[0],
        oof_cand_probs_NK=best_oof_tuple[1],
        oof_sem_mass_N=best_oof_tuple[2],
    )


def init_single_thread_probe_worker() -> None:
    """Pin BLAS/OpenMP threadpools to `1` inside parallel CPU probe workers (`BL-039`, `BL-040`)."""
    for env_k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_k] = "1"


def select_youden_tau_np(
    clean_scores: Sequence[float] | np.ndarray,
    ablated_scores: Sequence[float] | np.ndarray,
) -> float:
    """Pure-NumPy Youden `tau in [0, 1]` selector (`TPR_clean(tau) - FPR_ablated(tau)`)."""
    c_arr = np.asarray(clean_scores, dtype=np.float64)
    a_arr = np.asarray(ablated_scores, dtype=np.float64)
    if c_arr.size == 0 or a_arr.size == 0:
        return 0.0
    uniq = np.unique(np.clip(np.concatenate([np.array([0.0]), c_arr, a_arr, np.array([1.0])]), 0.0, 1.0))
    mids = 0.5 * (uniq[:-1] + uniq[1:]) if uniq.size > 1 else np.array([], dtype=np.float64)
    candidates = np.unique(np.concatenate([uniq, mids]))
    tprs = np.mean(c_arr[:, None] >= candidates[None, :], axis=0)
    fprs = np.mean(a_arr[:, None] >= candidates[None, :], axis=0)
    j_vals = tprs - fprs
    best_tau = candidates[0]
    best_j = -2.0
    for idx_c in range(len(candidates)):
        jv = float(j_vals[idx_c])
        if jv > best_j + 1e-12:
            best_j = jv
            best_tau = float(candidates[idx_c])
    return float(np.clip(best_tau, 0.0, 1.0))


def fit_kplus1_probe_task(
    payload: tuple[
        Any,
        np.ndarray,
        list[str | None],
        list[bool],
        list[str],
        tuple[str, ...],
        list[float],
        int,
        int,
        int,
    ],
) -> tuple[Any, FittedKPlus1Probe, float]:
    """Picklable top-level worker executing `fit_kplus1_probe_cv` + Youden `tau` (`BL-039`)."""
    task_key, feat_mat, labels_seq, ab_seq, w_seq, dom_labels, c_grid, cv_splits, seed, max_iter = payload
    pr = fit_kplus1_probe_cv(
        feat_mat,
        labels_seq,
        ab_seq,
        w_seq,
        dom_labels,
        c_grid=c_grid,
        n_splits=cv_splits,
        seed=seed,
        max_iter=max_iter,
    )
    ab_arr = np.asarray(ab_seq, dtype=bool)
    clean_arr = ~ab_arr
    full_tau = select_youden_tau_np(
        pr.oof_sem_mass_N[clean_arr], pr.oof_sem_mass_N[ab_arr]
    )
    return task_key, pr, float(full_tau)


# ---------------------------------------------------------------------------
# Role-Slot Calibration, Covered NLL, AURC & Simultaneous Pair Metrics (`BL-031`)
# ---------------------------------------------------------------------------


def compute_ece_l1(confidences: np.ndarray, accuracies: np.ndarray, *, n_bins: int = 15) -> float:
    """Equal-width `n_bins` L1 Expected Calibration Error (`tv_epsilon = 0.5 * ECE_L1`)."""
    if confidences.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(confidences.size)
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        mask = (confidences >= lo) & (confidences <= hi if b_idx == n_bins - 1 else confidences < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def compute_aurc(scores: np.ndarray, is_correct: np.ndarray) -> float:
    """Area Under the Risk-Coverage Curve (`AURC`, lower is better)."""
    if scores.size == 0:
        return 1.0
    order = np.argsort(-scores, kind="mergesort")
    sorted_err = (~is_correct[order]).astype(np.float64)
    cum_risk = np.cumsum(sorted_err) / np.arange(1, sorted_err.size + 1, dtype=np.float64)
    return float(np.mean(cum_risk))


def _unconditional_bal_acc_from_slot_rows(rows: Sequence[E0EvaluatedSlotRecord]) -> float:
    """Balanced accuracy over present `gold_label` classes using `is_correct_all_assigned`."""
    if not rows:
        return 0.0
    by_cls: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_cls[r.gold_label].append(bool(r.is_correct_all_assigned))
    return float(np.mean([np.mean(v) for v in by_cls.values()])) if by_cls else 0.0


def compute_role_slot_metrics(
    records: Sequence[E0EvaluatedSlotRecord],
    *,
    domain_labels: Sequence[str],
) -> dict[str, Any]:
    """Compute unconditional & conditional `BalAcc`, coverage, `covered_nll_clean`, `NLL`, `Brier`,
    `ECE_L1`, and `AURC` (`BL-031`)."""
    clean_recs = [r for r in records if not r.is_clue_ablated]
    ablated_recs = [r for r in records if r.is_clue_ablated]
    if not clean_recs:
        return {
            "n_clean": 0,
            "n_covered_clean": 0,
            "coverage_c": 0.0,
            "unconditional_bal_acc": 0.0,
            "conditional_bal_acc": 0.0,
            "raw_bal_acc": 0.0,
            "missing_covered_classes_count": 0,
            "covered_nll_clean": float("inf"),
            "nll_clean": float("nan"),
            "nll_uncalibrated_t1": float("nan"),
            "brier_clean": float("nan"),
            "brier_uncalibrated_t1": float("nan"),
            "ece_l1_15bin": float("nan"),
            "tv_epsilon": 0.0,
            "aurc": 1.0,
            "ablated_unconditional_bal_acc": _unconditional_bal_acc_from_slot_rows(ablated_recs),
            "ablated_coverage_rate": (
                sum(1 for r in ablated_recs if r.is_covered) / len(ablated_recs)
                if ablated_recs
                else 0.0
            ),
        }

    lbl_to_idx = {lbl: i for i, lbl in enumerate(domain_labels)}
    by_class_total: dict[str, list[E0EvaluatedSlotRecord]] = defaultdict(list)
    for r in clean_recs:
        by_class_total[r.gold_label].append(r)

    present_classes = sorted(by_class_total.keys())
    recalls_all: list[float] = []
    recalls_raw: list[float] = []
    recalls_cond: list[float] = []
    missing_cov_classes = 0

    for cls_lbl in present_classes:
        cls_items = by_class_total[cls_lbl]
        n_c = len(cls_items)
        recalls_all.append(sum(1 for r in cls_items if r.is_correct_all_assigned) / n_c)
        recalls_raw.append(sum(1 for r in cls_items if r.is_correct_raw) / n_c)
        cov_items = [r for r in cls_items if r.is_covered]
        if not cov_items:
            missing_cov_classes += 1
            recalls_cond.append(0.0)
        else:
            recalls_cond.append(sum(1 for r in cov_items if r.is_correct_raw) / len(cov_items))

    n_clean = len(clean_recs)
    n_cov = sum(1 for r in clean_recs if r.is_covered)
    cov_c = n_cov / n_clean

    probs_mat = np.asarray([r.candidate_probs for r in clean_recs], dtype=np.float64)
    logits_mat = np.asarray([r.candidate_logits for r in clean_recs], dtype=np.float64)
    probs_t1 = _softmax_temp_np(logits_mat, 1.0)
    gold_idx = np.asarray([lbl_to_idx[r.gold_label] for r in clean_recs], dtype=np.int64)
    row_arange = np.arange(n_clean)

    p_gold = np.clip(probs_mat[row_arange, gold_idx], 1e-12, 1.0)
    p_gold_t1 = np.clip(probs_t1[row_arange, gold_idx], 1e-12, 1.0)
    nll_clean = float(-np.mean(np.log(p_gold)))
    nll_t1 = float(-np.mean(np.log(p_gold_t1)))

    cov_mask = np.asarray([r.is_covered for r in clean_recs], dtype=bool)
    covered_nll_clean = float(-np.mean(np.log(p_gold[cov_mask]))) if np.any(cov_mask) else float("inf")

    one_hot = np.zeros_like(probs_mat)
    one_hot[row_arange, gold_idx] = 1.0
    brier_clean = float(np.mean(np.sum((probs_mat - one_hot) ** 2, axis=-1)))
    brier_t1 = float(np.mean(np.sum((probs_t1 - one_hot) ** 2, axis=-1)))

    confs = np.max(probs_mat, axis=-1)
    accs = np.asarray([r.is_correct_raw for r in clean_recs], dtype=np.float64)
    if np.any(cov_mask):
        ece_val = compute_ece_l1(confs[cov_mask], accs[cov_mask], n_bins=15)
    else:
        ece_val = compute_ece_l1(confs, accs, n_bins=15)

    mass_scores = np.asarray([r.semantic_mass_score for r in clean_recs], dtype=np.float64)
    raw_ok = np.asarray([r.is_correct_raw for r in clean_recs], dtype=bool)
    aurc_val = compute_aurc(mass_scores, raw_ok)

    ab_bal_acc = _unconditional_bal_acc_from_slot_rows(ablated_recs)
    ab_cov = sum(1 for r in ablated_recs if r.is_covered) / len(ablated_recs) if ablated_recs else 0.0

    return {
        "n_clean": n_clean,
        "n_covered_clean": n_cov,
        "coverage_c": float(cov_c),
        "unconditional_bal_acc": float(np.mean(recalls_all)),
        "conditional_bal_acc": float(np.mean(recalls_cond)),
        "raw_bal_acc": float(np.mean(recalls_raw)),
        "missing_covered_classes_count": int(missing_cov_classes),
        "covered_nll_clean": covered_nll_clean,
        "nll_clean": nll_clean,
        "nll_uncalibrated_t1": nll_t1,
        "brier_clean": brier_clean,
        "brier_uncalibrated_t1": brier_t1,
        "ece_l1_15bin": float(ece_val),
        "tv_epsilon": float(0.5 * ece_val),
        "aurc": float(aurc_val),
        "ablated_unconditional_bal_acc": float(ab_bal_acc),
        "ablated_coverage_rate": float(ab_cov),
    }


def compute_simultaneous_pair_metrics(
    records_1: Sequence[E0EvaluatedSlotRecord],
    records_2: Sequence[E0EvaluatedSlotRecord],
) -> dict[str, Any]:
    """Same-pass simultaneous pair coverage `C_12` and divergent-value pair accuracy (`BL-031`)."""
    r1_map = {r.trial_id: r for r in records_1 if not r.is_clue_ablated}
    r2_map = {r.trial_id: r for r in records_2 if not r.is_clue_ablated}
    common_ids = sorted(set(r1_map.keys()) & set(r2_map.keys()))
    if not common_ids:
        return {
            "n_common_clean": 0,
            "marginal_coverage_1": 0.0,
            "marginal_coverage_2": 0.0,
            "joint_pair_coverage": 0.0,
            "all_pair_unconditional_acc": 0.0,
            "all_pair_conditional_acc": 0.0,
            "n_divergent": 0,
            "n_divergent_joint_covered": 0,
            "divergent_pair_unconditional_acc": 0.0,
            "divergent_pair_conditional_acc": 0.0,
        }

    n_tot = len(common_ids)
    cov1 = sum(1 for tid in common_ids if r1_map[tid].is_covered) / n_tot
    cov2 = sum(1 for tid in common_ids if r2_map[tid].is_covered) / n_tot
    joint_cov_ids = [tid for tid in common_ids if r1_map[tid].is_covered and r2_map[tid].is_covered]
    c_12 = len(joint_cov_ids) / n_tot

    both_ok_all = sum(
        1 for tid in common_ids if r1_map[tid].is_correct_all_assigned and r2_map[tid].is_correct_all_assigned
    )
    both_ok_cond = (
        sum(1 for tid in joint_cov_ids if r1_map[tid].is_correct_raw and r2_map[tid].is_correct_raw)
        / len(joint_cov_ids)
        if joint_cov_ids
        else 0.0
    )

    div_ids = [tid for tid in common_ids if r1_map[tid].gold_label != r2_map[tid].gold_label]
    div_joint_ids = [tid for tid in div_ids if r1_map[tid].is_covered and r2_map[tid].is_covered]
    div_uncond = (
        sum(
            1
            for tid in div_ids
            if r1_map[tid].is_correct_all_assigned and r2_map[tid].is_correct_all_assigned
        )
        / len(div_ids)
        if div_ids
        else 0.0
    )
    div_cond = (
        sum(
            1
            for tid in div_joint_ids
            if r1_map[tid].is_correct_raw and r2_map[tid].is_correct_raw
        )
        / len(div_joint_ids)
        if div_joint_ids
        else 0.0
    )

    return {
        "n_common_clean": n_tot,
        "marginal_coverage_1": float(cov1),
        "marginal_coverage_2": float(cov2),
        "joint_pair_coverage": float(c_12),
        "all_pair_unconditional_acc": float(both_ok_all / n_tot),
        "all_pair_conditional_acc": float(both_ok_cond),
        "n_divergent": len(div_ids),
        "n_divergent_joint_covered": len(div_joint_ids),
        "divergent_pair_unconditional_acc": float(div_uncond),
        "divergent_pair_conditional_acc": float(div_cond),
    }


def select_dev_fit_site_winner(
    candidates_by_layer_site: Mapping[tuple[int, str], Sequence[E0EvaluatedSlotRecord]],
    *,
    domain_labels: Sequence[str],
    site_order: Sequence[str],
    min_coverage: float = 0.80,
) -> tuple[tuple[int, str], dict[str, Any]]:
    """Deterministic `dev_fit` site selection (`BL-031`, `v5` §4.3):
    Maximize `unconditional_bal_acc` among `coverage_c >= min_coverage` (else unconstrained),
    tie-breaking by `(covered_nll_clean ASC, nll_clean ASC, layer ASC, site_order_index ASC)`."""
    s_rank = {s: idx for idx, s in enumerate(site_order)}
    scored: list[tuple[tuple[int, str], dict[str, Any]]] = []
    for key, recs in candidates_by_layer_site.items():
        m = compute_role_slot_metrics(recs, domain_labels=domain_labels)
        scored.append((key, m))

    eligible = [item for item in scored if item[1]["coverage_c"] >= min_coverage]
    pool = eligible if eligible else scored

    def _sort_key(item: tuple[tuple[int, str], dict[str, Any]]) -> tuple[float, float, float, int, int]:
        (layer, site), m = item
        cov_nll = float(m["covered_nll_clean"]) if math.isfinite(float(m["covered_nll_clean"])) else 1e9
        nll = float(m["nll_clean"]) if math.isfinite(float(m["nll_clean"])) else 1e9
        return (
            -round(float(m["unconditional_bal_acc"]), 12),
            round(cov_nll, 12),
            round(nll, 12),
            int(layer),
            s_rank.get(site, 999),
        )

    pool.sort(key=_sort_key)
    return pool[0]


def select_shared_domain_pair_sites(
    role1_by_ls: Mapping[tuple[int, str], Sequence[E0EvaluatedSlotRecord]],
    role2_by_ls: Mapping[tuple[int, str], Sequence[E0EvaluatedSlotRecord]],
    *,
    domain_labels: Sequence[str],
    site_order: Sequence[str],
    require_distinct_for_zero_param: bool = True,
    min_coverage: float = 0.80,
) -> dict[str, Any]:
    """Select `(layer1, site1)` and `(layer2, site2)` on `dev_fit` for shared-domain pairs (`BL-031`)."""
    w1_unc, m1_unc = select_dev_fit_site_winner(
        role1_by_ls, domain_labels=domain_labels, site_order=site_order, min_coverage=min_coverage
    )
    w2_unc, m2_unc = select_dev_fit_site_winner(
        role2_by_ls, domain_labels=domain_labels, site_order=site_order, min_coverage=min_coverage
    )
    unc_pair = compute_simultaneous_pair_metrics(role1_by_ls[w1_unc], role2_by_ls[w2_unc])

    if not require_distinct_for_zero_param or w1_unc != w2_unc:
        return {
            "winner_1": w1_unc,
            "winner_2": w2_unc,
            "unconstrained_collided": w1_unc == w2_unc,
            "unconstrained_winner_1": w1_unc,
            "unconstrained_winner_2": w2_unc,
            "unconstrained_pair_metrics": unc_pair,
            "selected_pair_metrics": unc_pair,
            "metrics_1": m1_unc,
            "metrics_2": m2_unc,
        }

    s_rank = {s: i for i, s in enumerate(site_order)}
    m1_cache = {
        ls: compute_role_slot_metrics(recs, domain_labels=domain_labels) for ls, recs in role1_by_ls.items()
    }
    m2_cache = {
        ls: compute_role_slot_metrics(recs, domain_labels=domain_labels) for ls, recs in role2_by_ls.items()
    }

    any_cov_pair = any(
        ls1 != ls2
        and m1_cache[ls1]["coverage_c"] >= min_coverage
        and m2_cache[ls2]["coverage_c"] >= min_coverage
        for ls1 in role1_by_ls
        for ls2 in role2_by_ls
    )

    best_pair_key: tuple[tuple[int, str], tuple[int, str]] | None = None
    best_tuple: tuple[float, float, float, int, int, int, int] | None = None
    best_pm: dict[str, Any] = unc_pair

    for ls1, recs1 in role1_by_ls.items():
        for ls2, recs2 in role2_by_ls.items():
            if ls1 == ls2:
                continue
            if any_cov_pair and (
                m1_cache[ls1]["coverage_c"] < min_coverage or m2_cache[ls2]["coverage_c"] < min_coverage
            ):
                continue
            pm = compute_simultaneous_pair_metrics(recs1, recs2)
            cn1 = float(m1_cache[ls1]["covered_nll_clean"])
            cn2 = float(m2_cache[ls2]["covered_nll_clean"])
            cov_nll_sum = (cn1 if math.isfinite(cn1) else 1e9) + (cn2 if math.isfinite(cn2) else 1e9)
            cand_sort = (
                -round(float(pm["divergent_pair_unconditional_acc"]), 12),
                -round(
                    float(m1_cache[ls1]["unconditional_bal_acc"] + m2_cache[ls2]["unconditional_bal_acc"]),
                    12,
                ),
                round(cov_nll_sum, 12),
                int(ls1[0]),
                s_rank.get(ls1[1], 999),
                int(ls2[0]),
                s_rank.get(ls2[1], 999),
            )
            if best_tuple is None or cand_sort < best_tuple:
                best_tuple = cand_sort
                best_pair_key = (ls1, ls2)
                best_pm = pm

    assert best_pair_key is not None
    ls1_f, ls2_f = best_pair_key
    return {
        "winner_1": ls1_f,
        "winner_2": ls2_f,
        "unconstrained_collided": True,
        "unconstrained_winner_1": w1_unc,
        "unconstrained_winner_2": w2_unc,
        "unconstrained_pair_metrics": unc_pair,
        "selected_pair_metrics": best_pm,
        "metrics_1": m1_cache[ls1_f],
        "metrics_2": m2_cache[ls2_f],
    }


def reselect_all_dev_fit_winners_from_oof_records(
    fit_oof_rows: Sequence[E0EvaluatedSlotRecord],
    *,
    min_coverage: float = 0.80,
) -> dict[str, Any]:
    """Independently re-select all primary and auxiliary `(layer, site)` winners and `tv_epsilon`s
    strictly from archived `e0_dev_fit_oof_readouts.parquet` rows (`BL-035`, `v5` §4.3)."""
    by_filter: dict[tuple[str, str, str, str], dict[tuple[int, str], list[E0EvaluatedSlotRecord]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for r in fit_oof_rows:
        if r.split != "dev_fit":
            continue
        by_filter[(r.suite, r.query_type, r.slot_name, r.decoder_name)][(int(r.layer), r.site_name)].append(r)

    def _subset_ls_map(
        suite: str,
        qtype: str,
        sprefix: str,
        slot_name: str,
        dec_name: str,
    ) -> dict[tuple[int, str], list[E0EvaluatedSlotRecord]]:
        raw_map = by_filter.get((suite, qtype, slot_name, dec_name), {})
        if not sprefix:
            return {ls: list(rows) for ls, rows in raw_map.items() if rows}
        filtered: dict[tuple[int, str], list[E0EvaluatedSlotRecord]] = {}
        for ls, rows in raw_map.items():
            sub = [r for r in rows if r.stratum.startswith(sprefix)]
            if sub:
                filtered[ls] = sub
        return filtered

    primary_winners: dict[str, dict[str, Any]] = {}
    tv_eps_by_dec: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)

    for p_spec in PRIMARY_ROLE_PAIRS:
        pid = p_spec["pair_id"]
        suite = p_spec["suite"]
        qtype = p_spec["query_type"]
        sprefix = p_spec["stratum_prefix"]
        r1_name, r2_name = p_spec["role_1"], p_spec["role_2"]
        is_shared = bool(p_spec["shared_domain"])
        elig_sites = tuple(p_spec["eligible_sites"])

        pair_out: dict[str, Any] = {}
        for dec_name in NON_NULL_DECODERS:
            r1_map = _subset_ls_map(suite, qtype, sprefix, r1_name, dec_name)
            r2_map = _subset_ls_map(suite, qtype, sprefix, r2_name, dec_name)
            if not r1_map or not r2_map:
                continue
            dom1 = next(iter(r1_map.values()))[0].candidate_labels
            dom2 = next(iter(r2_map.values()))[0].candidate_labels
            zero_param = dec_name in ("jpp_temp", "logit_temp")

            if is_shared:
                sel = select_shared_domain_pair_sites(
                    r1_map,
                    r2_map,
                    domain_labels=dom1,
                    site_order=elig_sites,
                    require_distinct_for_zero_param=zero_param,
                    min_coverage=min_coverage,
                )
                ls1, ls2 = tuple(sel["winner_1"]), tuple(sel["winner_2"])
                m1, m2 = sel["metrics_1"], sel["metrics_2"]
            else:
                ls1, m1 = select_dev_fit_site_winner(
                    r1_map, domain_labels=dom1, site_order=elig_sites, min_coverage=min_coverage
                )
                ls2, m2 = select_dev_fit_site_winner(
                    r2_map, domain_labels=dom2, site_order=elig_sites, min_coverage=min_coverage
                )

            tv_eps_by_dec[dec_name][(suite, r1_name)] = float(m1["tv_epsilon"])
            tv_eps_by_dec[dec_name][(suite, r2_name)] = float(m2["tv_epsilon"])
            pair_out[dec_name] = {
                "role_1": (int(ls1[0]), str(ls1[1])),
                "role_2": (int(ls2[0]), str(ls2[1])),
                "tv_epsilon_1": float(m1["tv_epsilon"]),
                "tv_epsilon_2": float(m2["tv_epsilon"]),
            }
        primary_winners[pid] = pair_out

    aux_winners: dict[str, dict[str, dict[str, tuple[int, str]]]] = {}
    for aux_spec in AUXILIARY_LP_ROLE_SPECS:
        gid = aux_spec["aux_group_id"]
        suite = aux_spec["suite"]
        qtype = aux_spec["query_type"]
        sprefix = aux_spec["stratum_prefix"]
        roles = tuple(aux_spec["roles"])
        is_shared = bool(aux_spec["shared_domain"])
        elig_sites = tuple(aux_spec["eligible_sites"])

        grp_out: dict[str, dict[str, tuple[int, str]]] = {}
        for dec_name in AUX_LP_DECODERS:
            if is_shared and len(roles) == 2:
                m_a = _subset_ls_map(suite, qtype, sprefix, roles[0], dec_name)
                m_b = _subset_ls_map(suite, qtype, sprefix, roles[1], dec_name)
                if not m_a or not m_b:
                    continue
                dom_a = next(iter(m_a.values()))[0].candidate_labels
                sel_ab = select_shared_domain_pair_sites(
                    m_a,
                    m_b,
                    domain_labels=dom_a,
                    site_order=elig_sites,
                    require_distinct_for_zero_param=True,
                    min_coverage=min_coverage,
                )
                w_a, w_b = tuple(sel_ab["winner_1"]), tuple(sel_ab["winner_2"])
                grp_out[dec_name] = {
                    roles[0]: (int(w_a[0]), str(w_a[1])),
                    roles[1]: (int(w_b[0]), str(w_b[1])),
                }
                tv_eps_by_dec[dec_name].setdefault((suite, roles[0]), float(sel_ab["metrics_1"]["tv_epsilon"]))
                tv_eps_by_dec[dec_name].setdefault((suite, roles[1]), float(sel_ab["metrics_2"]["tv_epsilon"]))
            else:
                role_map_out: dict[str, tuple[int, str]] = {}
                for r_name in roles:
                    m_r = _subset_ls_map(suite, qtype, sprefix, r_name, dec_name)
                    if not m_r:
                        continue
                    dom_r = next(iter(m_r.values()))[0].candidate_labels
                    w_r, met_r = select_dev_fit_site_winner(
                        m_r, domain_labels=dom_r, site_order=elig_sites, min_coverage=min_coverage
                    )
                    role_map_out[r_name] = (int(w_r[0]), str(w_r[1]))
                    tv_eps_by_dec[dec_name].setdefault((suite, r_name), float(met_r["tv_epsilon"]))
                if role_map_out:
                    grp_out[dec_name] = role_map_out
        aux_winners[gid] = grp_out

    return {
        "primary_winners": primary_winners,
        "auxiliary_winners": aux_winners,
        "tv_epsilons_by_decoder": dict(tv_eps_by_dec),
    }


# ---------------------------------------------------------------------------
# World-Clustered Bootstrap CIs, Paired Sign-Flip Permutation & Holm Adjustment (`BL-034`)
# ---------------------------------------------------------------------------


def world_cluster_bootstrap_ci(
    items_by_cluster: Mapping[str, Any],
    estimator_fn: Callable[[list[Any]], float],
    *,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Cluster bootstrap percentile CI resampling whole `world_id` clusters (`BL-034`)."""
    cluster_keys = sorted(items_by_cluster.keys())
    n_clusters = len(cluster_keys)
    if n_clusters == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0}

    flat_orig: list[Any] = []
    cluster_lists = [items_by_cluster[k] for k in cluster_keys]
    for cl in cluster_lists:
        if isinstance(cl, list):
            flat_orig.extend(cl)
        else:
            flat_orig.append(cl)
    point = float(estimator_fn(flat_orig))
    if n_clusters < 2 or n_boot <= 0:
        return {"point": point, "ci_low": point, "ci_high": point, "n_clusters": n_clusters}

    rng = np.random.default_rng(int(seed))
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        sampled: list[Any] = []
        for c_i in idx:
            cl = cluster_lists[int(c_i)]
            if isinstance(cl, list):
                sampled.extend(cl)
            else:
                sampled.append(cl)
        boot_vals[b_i] = float(estimator_fn(sampled))

    lo = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return {"point": point, "ci_low": lo, "ci_high": hi, "n_clusters": n_clusters}



def _vectorized_cluster_bal_acc_draws(
    rows_by_world: Mapping[str, Sequence[Any]],
    cluster_keys: Sequence[str],
    idx_BM: np.ndarray | None,
    gold_fn: Callable[[Any], str],
    hit_fn: Callable[[Any], bool],
) -> tuple[float, np.ndarray | None]:
    all_lbls = sorted({gold_fn(r) for k in cluster_keys for r in rows_by_world.get(k, ())})
    m = len(cluster_keys)
    l_cnt = len(all_lbls)
    if m == 0 or l_cnt == 0:
        return 0.0, (np.zeros(idx_BM.shape[0], dtype=np.float64) if idx_BM is not None else None)
    lbl_to_i = {lbl: i for i, lbl in enumerate(all_lbls)}
    hits_ML = np.zeros((m, l_cnt), dtype=np.float64)
    cnts_ML = np.zeros((m, l_cnt), dtype=np.float64)
    for m_i, wid in enumerate(cluster_keys):
        for r in rows_by_world.get(wid, ()):
            li = lbl_to_i[gold_fn(r)]
            cnts_ML[m_i, li] += 1.0
            if hit_fn(r):
                hits_ML[m_i, li] += 1.0
    tot_c = cnts_ML.sum(axis=0)
    point = float(np.mean(hits_ML.sum(axis=0) / tot_c))
    if idx_BM is None:
        return point, None
    b_cnts = cnts_ML[idx_BM].sum(axis=1)
    b_hits = hits_ML[idx_BM].sum(axis=1)
    pres = b_cnts > 0.0
    recs = np.where(pres, b_hits / np.maximum(b_cnts, 1.0), 0.0)
    n_pres = np.sum(pres, axis=1)
    draws = np.where(n_pres > 0, np.sum(recs, axis=1) / np.maximum(n_pres, 1), 0.0)
    return point, draws


def fast_world_cluster_bal_acc_ci(
    rows_by_world: Mapping[str, Sequence[Any]],
    *,
    gold_fn: Callable[[Any], str],
    hit_fn: Callable[[Any], bool],
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact vectorized world-cluster `BalAcc` bootstrap percentile CI (`50x` faster than Python loops)."""
    keys = sorted(rows_by_world.keys())
    m = len(keys)
    if m == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0}
    if m < 2 or n_boot <= 0:
        pt, _ = _vectorized_cluster_bal_acc_draws(rows_by_world, keys, None, gold_fn, hit_fn)
        return {"point": pt, "ci_low": pt, "ci_high": pt, "n_clusters": m}
    rng = np.random.default_rng(int(seed))
    idx_BM = rng.integers(0, m, size=(n_boot, m))
    pt, draws = _vectorized_cluster_bal_acc_draws(rows_by_world, keys, idx_BM, gold_fn, hit_fn)
    assert draws is not None
    return {
        "point": pt,
        "ci_low": float(np.percentile(draws, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(draws, 100.0 * (1.0 - alpha / 2.0))),
        "n_clusters": m,
    }


def fast_world_paired_bal_acc_diff_ci(
    real_by_world: Mapping[str, Sequence[E0EvaluatedSlotRecord]],
    null_by_world: Mapping[str, Sequence[E0EvaluatedSlotRecord]],
    *,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact vectorized paired `BalAcc(real[W_b]) - BalAcc(null[W_b])` cluster bootstrap CI."""
    keys = sorted(real_by_world.keys())
    m = len(keys)
    if m == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0}
    g_fn = lambda r: r.gold_label  # noqa: E731
    h_fn = lambda r: bool(r.is_correct_all_assigned)  # noqa: E731
    if m < 2 or n_boot <= 0:
        pr, _ = _vectorized_cluster_bal_acc_draws(real_by_world, keys, None, g_fn, h_fn)
        pn, _ = _vectorized_cluster_bal_acc_draws(null_by_world, keys, None, g_fn, h_fn)
        pt = pr - pn
        return {"point": pt, "ci_low": pt, "ci_high": pt, "n_clusters": m}
    rng = np.random.default_rng(int(seed))
    idx_BM = rng.integers(0, m, size=(n_boot, m))
    pr, dr = _vectorized_cluster_bal_acc_draws(real_by_world, keys, idx_BM, g_fn, h_fn)
    pn, dn = _vectorized_cluster_bal_acc_draws(null_by_world, keys, idx_BM, g_fn, h_fn)
    assert dr is not None and dn is not None
    diffs = dr - dn
    pt = pr - pn
    return {
        "point": pt,
        "ci_low": float(np.percentile(diffs, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0))),
        "n_clusters": m,
    }


def world_paired_permutation_p(
    cluster_diffs: Mapping[str, float],
    *,
    n_perm: int = 2_000,
    seed: int = 0,
    two_sided: bool = True,
) -> float:
    """Paired cluster-level sign-flip permutation test over independent `world_id` differences."""
    keys = sorted(cluster_diffs.keys())
    if not keys:
        return 1.0
    diffs = np.asarray([float(cluster_diffs[k]) for k in keys], dtype=np.float64)
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, diffs.size))
    perm_means = np.mean(signs * diffs[None, :], axis=-1)
    if two_sided:
        exceed = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
    else:
        exceed = int(np.sum(perm_means >= obs - 1e-12))
    return float((exceed + 1) / (n_perm + 1))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni multiplicity adjustment preserving input order (`Proposal §8.1`)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda t: t[1])
    adjusted_sorted = [0.0] * m
    running_max = 0.0
    for rank, (_, p_raw) in enumerate(indexed):
        adj = min(1.0, p_raw * (m - rank))
        running_max = max(running_max, adj)
        adjusted_sorted[rank] = running_max
    out = [0.0] * m
    for rank, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = adjusted_sorted[rank]
    return out


# ---------------------------------------------------------------------------
# `scope_id`-Keyed LP Controls, Global Conditioning Separation & Summary (`BL-032`, `BL-035`)
# ---------------------------------------------------------------------------


def world_lp_role_order(world: WorldSpec) -> tuple[str, ...]:
    """Canonical world-LP variable ordering (`3` or `4` roles on `S1`, `5` on `S2`, `6` on `S3`)."""
    if world.suite == "S1":
        if bool(world.extra.get("is_3hop")):
            return ("X_source", "X_bridge_1", "X_bridge_2", "X_target")
        return ("X_source", "X_bridge_1", "X_target")
    if world.suite == "S2":
        return ("X_source", "X_route1_bridge", "X_route2_bridge", "X_route1_dest", "X_route2_dest")
    if world.suite == "S3":
        return ("X_e1_color", "X_e2_color", "X_e1_item", "X_e2_item", "X_e1_zone", "X_e2_zone")
    raise ValueError(f"Unknown suite {world.suite!r}")


def score_s1_step2_edge_closure(
    world: WorldSpec,
    marginal_b1: Mapping[str, float],
    marginal_b2: Mapping[str, float],
    *,
    tv_eps_1: float = 0.0,
    tv_eps_2: float = 0.0,
) -> ConstraintEvaluation:
    """Exact `[R_min, R_max]` for `S1` `3hop_*` `Table Step-2` (`g_bc`) over declared role pools (`256` pairs)."""
    if not bool(world.extra.get("is_3hop")) or "g_bc" not in world.tables:
        raise ValueError(f"World {world.world_id} is not a 3-hop S1 world with g_bc")
    dom_b1 = VERIFIED_POOLS[world.role_pools["X_bridge_1"]]
    dom_b2 = VERIFIED_POOLS[world.role_pools["X_bridge_2"]]
    g_bc = world.tables["g_bc"]
    vdoms = {"X_bridge_1": dom_b1, "X_bridge_2": dom_b2}
    edge_factor = FactorSpec(
        "step2_g_bc",
        ("X_bridge_1", "X_bridge_2"),
        "structural",
        lambda tup, g=g_bc: (tup[0] in g) and (tup[1] == g[tup[0]]),
    )
    eps = {"X_bridge_1": tv_eps_1, "X_bridge_2": tv_eps_2} if (tv_eps_1 > 0.0 or tv_eps_2 > 0.0) else None
    return compute_lp_compatibility_bounds(
        vdoms,
        [edge_factor],
        {"X_bridge_1": marginal_b1, "X_bridge_2": marginal_b2},
        tv_epsilons=eps,
    )


def _world_binary_factors(world: WorldSpec, *, include_prompt_conditioning: bool) -> list[FactorSpec]:
    """Binary structural (and optional prompt-conditioning) factors for `factor_union_upper_bound`."""
    factors: list[FactorSpec] = []
    if world.suite == "S1":
        f_ab = world.tables["f_ab"]
        factors.append(
            FactorSpec("f_ab", ("X_source", "X_bridge_1"), "structural", lambda t, m=f_ab: (t[0] in m) and (t[1] == m[t[0]]))
        )
        if bool(world.extra.get("is_3hop")):
            g_bc = world.tables["g_bc"]
            r_cd = world.tables["r_cd"]
            factors.append(
                FactorSpec("g_bc", ("X_bridge_1", "X_bridge_2"), "structural", lambda t, m=g_bc: (t[0] in m) and (t[1] == m[t[0]]))
            )
            factors.append(
                FactorSpec("r_cd", ("X_bridge_2", "X_target"), "structural", lambda t, m=r_cd: (t[0] in m) and (t[1] == m[t[0]]))
            )
        else:
            r_bc = world.tables["r_bc"]
            factors.append(
                FactorSpec("r_bc", ("X_bridge_1", "X_target"), "structural", lambda t, m=r_bc: (t[0] in m) and (t[1] == m[t[0]]))
            )
        return factors

    if world.suite == "S2":
        for fname, v1, v2 in (
            ("f_ab", "X_source", "X_route1_bridge"),
            ("g_ac", "X_source", "X_route2_bridge"),
            ("r_bd1", "X_route1_bridge", "X_route1_dest"),
            ("s_cd2", "X_route2_bridge", "X_route2_dest"),
        ):
            tbl = world.tables[fname]
            factors.append(
                FactorSpec(fname, (v1, v2), "structural", lambda t, m=tbl: (t[0] in m) and (t[1] == m[t[0]]))
            )
        if include_prompt_conditioning:
            factors.append(
                FactorSpec("dest_equality", ("X_route1_dest", "X_route2_dest"), "scope", lambda t: t[0] == t[1])
            )
        return factors

    f_ci = world.tables["f_color_item"]
    g_iz = world.tables["g_item_zone"]
    factors.extend(
        [
            FactorSpec("f_e1", ("X_e1_color", "X_e1_item"), "structural", lambda t, m=f_ci: (t[0] in m) and (t[1] == m[t[0]])),
            FactorSpec("f_e2", ("X_e2_color", "X_e2_item"), "structural", lambda t, m=f_ci: (t[0] in m) and (t[1] == m[t[0]])),
            FactorSpec("g_e1", ("X_e1_item", "X_e1_zone"), "structural", lambda t, m=g_iz: (t[0] in m) and (t[1] == m[t[0]])),
            FactorSpec("g_e2", ("X_e2_item", "X_e2_zone"), "structural", lambda t, m=g_iz: (t[0] in m) and (t[1] == m[t[0]])),
        ]
    )
    if include_prompt_conditioning:
        factors.append(
            FactorSpec("distinct_entity_colors", ("X_e1_color", "X_e2_color"), "scope", lambda t: t[0] != t[1])
        )
    return factors


def score_world_global_lp_scope(
    world: WorldSpec,
    observed_marginals: Mapping[str, Mapping[str, float]],
    *,
    scope_id: str = "world_global_unanchored_tables",
    tv_epsilons: Mapping[str, float] | None = None,
    factor_rmax_cache: dict[str, float] | None = None,
) -> tuple[ValidSupportLPEvaluation, ValidSupportLPEvaluation | None, tuple[str, ...], int]:
    """Solve Valid-Support `HiGHS` global LP under `"world_global_unanchored_tables"` or
    `"world_global_prompt_conditioned"` (`BL-032`, `v5` §4.5, Probe `P8`).

    Returns `(exact_eval, tv_relaxed_eval_or_None, conditioning_factors, valid_support_size)`.
    """
    unanchored = build_unanchored_valid_global_assignments(world)
    if not unanchored:
        raise RuntimeError(f"World {world.world_id} produced 0 unanchored valid tuples")

    if scope_id == "world_global_unanchored_tables":
        cond_factors: tuple[str, ...] = ()
        valid_tuples = unanchored
        include_cond = False
    elif scope_id == "world_global_prompt_conditioned":
        include_cond = True
        if world.suite == "S2":
            cond_factors = ("dest_equality",)
            valid_tuples = [t for t in unanchored if t["X_route1_dest"] == t["X_route2_dest"]]
        elif world.suite == "S3":
            cond_factors = ("distinct_entity_colors",)
            valid_tuples = [t for t in unanchored if t["X_e1_color"] != t["X_e2_color"]]
        else:
            raise ValueError(f"world_global_prompt_conditioned is not defined for suite {world.suite!r}")
    else:
        raise ValueError(f"Unknown global LP scope_id={scope_id!r}")

    w_roles = world_lp_role_order(world)
    var_doms = {r: VERIFIED_POOLS[world.role_pools[r]] for r in w_roles}
    obs_sub = {r: observed_marginals[r] for r in w_roles if r in observed_marginals}

    rmax_bounds: list[float] = []
    if len(obs_sub) >= 2:
        for f_spec in _world_binary_factors(world, include_prompt_conditioning=include_cond):
            v1, v2 = f_spec.scope
            if v1 in obs_sub and v2 in obs_sub:
                if factor_rmax_cache is not None and f_spec.name in factor_rmax_cache:
                    rmax_bounds.append(factor_rmax_cache[f_spec.name])
                else:
                    f_ev = compute_lp_compatibility_bounds(
                        {v1: var_doms[v1], v2: var_doms[v2]},
                        [f_spec],
                        {v1: obs_sub[v1], v2: obs_sub[v2]},
                    )
                    if f_ev.r_max is not None:
                        val_rmax = float(f_ev.r_max)
                        if factor_rmax_cache is not None:
                            factor_rmax_cache[f_spec.name] = val_rmax
                        rmax_bounds.append(val_rmax)

    ev_exact = compute_valid_support_lp_bounds(
        var_doms,
        valid_tuples,
        obs_sub,
        factor_r_max_bounds=rmax_bounds if rmax_bounds else None,
        variable_order=w_roles,
    )
    ev_relaxed: ValidSupportLPEvaluation | None = None
    if tv_epsilons is not None and len(obs_sub) >= 2:
        eps_sub = {r: float(tv_epsilons.get(r, 0.0)) for r in obs_sub}
        ev_relaxed = compute_valid_support_lp_bounds(
            var_doms,
            valid_tuples,
            obs_sub,
            tv_epsilons=eps_sub,
            factor_r_max_bounds=rmax_bounds if rmax_bounds else None,
            variable_order=w_roles,
        )

    return ev_exact, ev_relaxed, cond_factors, len(valid_tuples)


def expected_lp_diagnostic_keys(catalog: WorldCatalog) -> set[tuple[str, str, str]]:
    """Deterministic expected `(decoder_name, trial_id, scope_id)` key set on `dev_eval` (`v5` §§4.2.1, 4.5)."""
    expected: set[tuple[str, str, str]] = set()
    for p in catalog.prompts:
        if p.split != "dev_eval":
            continue
        if p.is_clue_ablated:
            if p.suite == "S1" and p.query_type == "query_final" and p.stratum.startswith("3hop_"):
                for dec in NON_NULL_DECODERS:
                    expected.add((dec, p.trial_id, "ablated_s1_3hop_step2_edge"))
            elif p.suite == "S2" and p.query_type == "query_agreement":
                for dec in NON_NULL_DECODERS:
                    expected.add((dec, p.trial_id, "ablated_s2_dest_eq"))
            elif p.suite == "S3" and p.query_type == "query_pair_agree":
                for dec in NON_NULL_DECODERS:
                    expected.add((dec, p.trial_id, "ablated_s3_item_eq"))
                for dec in AUX_LP_DECODERS:
                    expected.add((dec, p.trial_id, "ablated_s3_zone_eq_companion"))
        else:
            if p.suite == "S1" and p.query_type == "query_final":
                for dec in AUX_LP_DECODERS:
                    expected.add((dec, p.trial_id, "world_global_unanchored_tables"))
            elif p.suite == "S2" and p.query_type == "query_agreement":
                for dec in NON_NULL_DECODERS:
                    expected.add((dec, p.trial_id, "pairwise_s2_clean_dest_eq"))
                for dec in AUX_LP_DECODERS:
                    expected.add((dec, p.trial_id, "world_global_unanchored_tables"))
                    expected.add((dec, p.trial_id, "world_global_prompt_conditioned"))
            elif p.suite == "S3" and p.query_type == "query_pair_agree":
                for dec in AUX_LP_DECODERS:
                    expected.add((dec, p.trial_id, "world_global_unanchored_tables"))
                    expected.add((dec, p.trial_id, "world_global_prompt_conditioned"))
    return expected


def build_e0_lp_diagnostic_records(
    catalog: WorldCatalog,
    slot_records: Sequence[E0EvaluatedSlotRecord],
    *,
    tv_epsilons_by_decoder_suite_slot: Mapping[str, Mapping[tuple[str, str], float]] | None = None,
) -> list[E0LPDiagnosticRecord]:
    """Solve and emit all `scope_id`-keyed `E0LPDiagnosticRecord`s from `dev_eval` slot readouts (`BL-032`)."""
    world_by_id = {w.world_id: w for w in catalog.worlds}
    by_dec_trial: dict[tuple[str, str], dict[str, E0EvaluatedSlotRecord]] = defaultdict(dict)
    for r in slot_records:
        if r.split == "dev_eval" and not r.is_null_decoder:
            by_dec_trial[(r.decoder_name, r.trial_id)][r.slot_name] = r

    tv_all = tv_epsilons_by_decoder_suite_slot or {}
    out: list[E0LPDiagnosticRecord] = []

    for p in catalog.prompts:
        if p.split != "dev_eval":
            continue
        w = world_by_id[p.world_id]

        # 1. Clue-ablated per-suite LP controls
        if p.is_clue_ablated:
            if p.suite == "S1" and p.query_type == "query_final" and p.stratum.startswith("3hop_"):
                for dec in NON_NULL_DECODERS:
                    slots = by_dec_trial.get((dec, p.trial_id), {})
                    r1, r2 = slots.get("X_bridge_1"), slots.get("X_bridge_2")
                    if r1 is not None and r2 is not None:
                        m1 = dict(zip(r1.candidate_labels, r1.candidate_probs, strict=True))
                        m2 = dict(zip(r2.candidate_labels, r2.candidate_probs, strict=True))
                        ev = score_s1_step2_edge_closure(w, m1, m2)
                        e1 = float(tv_all.get(dec, {}).get(("S1", "X_bridge_1"), 0.0))
                        e2 = float(tv_all.get(dec, {}).get(("S1", "X_bridge_2"), 0.0))
                        ev_rel = score_s1_step2_edge_closure(w, m1, m2, tv_eps_1=e1, tv_eps_2=e2)
                        out.append(
                            E0LPDiagnosticRecord(
                                decoder_name=dec,
                                trial_id=p.trial_id,
                                world_id=p.world_id,
                                suite=p.suite,
                                stratum=p.stratum,
                                query_type=p.query_type,
                                variant=p.variant,
                                is_clue_ablated=True,
                                scope_id="ablated_s1_3hop_step2_edge",
                                lp_scope_type="ablated_control",
                                conditioning_factors=("step2_g_bc",),
                                valid_support_size=ev.num_valid_assignments,
                                observed_roles=("X_bridge_1", "X_bridge_2"),
                                n_observed_roles=2,
                                n_world_roles=2,
                                all_roles_covered=bool(r1.is_covered and r2.is_covered),
                                status=ev.status,
                                r_min_exact=ev.r_min,
                                r_max_exact=ev.r_max,
                                r_min_tv_relaxed=ev_rel.r_min,
                                factor_union_upper_bound=ev.r_max,
                                presolve_fallback_used=bool(
                                    ev.presolve_fallback_used or ev_rel.presolve_fallback_used
                                ),
                            )
                        )
            elif p.suite == "S2" and p.query_type == "query_agreement":
                for dec in NON_NULL_DECODERS:
                    slots = by_dec_trial.get((dec, p.trial_id), {})
                    r1, r2 = slots.get("X_route1_dest"), slots.get("X_route2_dest")
                    if r1 is not None and r2 is not None:
                        m1 = dict(zip(r1.candidate_labels, r1.candidate_probs, strict=True))
                        m2 = dict(zip(r2.candidate_labels, r2.candidate_probs, strict=True))
                        ev = score_pairwise_equality_closure(r1.candidate_labels, m1, m2)
                        e1 = float(tv_all.get(dec, {}).get(("S2", "X_route1_dest"), 0.0))
                        e2 = float(tv_all.get(dec, {}).get(("S2", "X_route2_dest"), 0.0))
                        ev_rel = score_pairwise_equality_closure(
                            r1.candidate_labels, m1, m2, tv_eps_1=e1, tv_eps_2=e2
                        )
                        out.append(
                            E0LPDiagnosticRecord(
                                decoder_name=dec,
                                trial_id=p.trial_id,
                                world_id=p.world_id,
                                suite=p.suite,
                                stratum=p.stratum,
                                query_type=p.query_type,
                                variant=p.variant,
                                is_clue_ablated=True,
                                scope_id="ablated_s2_dest_eq",
                                lp_scope_type="ablated_control",
                                conditioning_factors=("route_equality",),
                                valid_support_size=ev.num_valid_assignments,
                                observed_roles=("X_route1_dest", "X_route2_dest"),
                                n_observed_roles=2,
                                n_world_roles=2,
                                all_roles_covered=bool(r1.is_covered and r2.is_covered),
                                status=ev.status,
                                r_min_exact=ev.r_min,
                                r_max_exact=ev.r_max,
                                r_min_tv_relaxed=ev_rel.r_min,
                                factor_union_upper_bound=ev.r_max,
                                presolve_fallback_used=bool(
                                    ev.presolve_fallback_used or ev_rel.presolve_fallback_used
                                ),
                            )
                        )
            elif p.suite == "S3" and p.query_type == "query_pair_agree":
                for dec in NON_NULL_DECODERS:
                    slots = by_dec_trial.get((dec, p.trial_id), {})
                    ri1, ri2 = slots.get("X_e1_item"), slots.get("X_e2_item")
                    if ri1 is not None and ri2 is not None:
                        m1 = dict(zip(ri1.candidate_labels, ri1.candidate_probs, strict=True))
                        m2 = dict(zip(ri2.candidate_labels, ri2.candidate_probs, strict=True))
                        ev = score_pairwise_equality_closure(ri1.candidate_labels, m1, m2)
                        e1 = float(tv_all.get(dec, {}).get(("S3", "X_e1_item"), 0.0))
                        e2 = float(tv_all.get(dec, {}).get(("S3", "X_e2_item"), 0.0))
                        ev_rel = score_pairwise_equality_closure(
                            ri1.candidate_labels, m1, m2, tv_eps_1=e1, tv_eps_2=e2
                        )
                        out.append(
                            E0LPDiagnosticRecord(
                                decoder_name=dec,
                                trial_id=p.trial_id,
                                world_id=p.world_id,
                                suite=p.suite,
                                stratum=p.stratum,
                                query_type=p.query_type,
                                variant=p.variant,
                                is_clue_ablated=True,
                                scope_id="ablated_s3_item_eq",
                                lp_scope_type="ablated_control",
                                conditioning_factors=("item_equality",),
                                valid_support_size=ev.num_valid_assignments,
                                observed_roles=("X_e1_item", "X_e2_item"),
                                n_observed_roles=2,
                                n_world_roles=2,
                                all_roles_covered=bool(ri1.is_covered and ri2.is_covered),
                                status=ev.status,
                                r_min_exact=ev.r_min,
                                r_max_exact=ev.r_max,
                                r_min_tv_relaxed=ev_rel.r_min,
                                factor_union_upper_bound=ev.r_max,
                                presolve_fallback_used=bool(
                                    ev.presolve_fallback_used or ev_rel.presolve_fallback_used
                                ),
                            )
                        )
                for dec in AUX_LP_DECODERS:
                    slots = by_dec_trial.get((dec, p.trial_id), {})
                    rz1, rz2 = slots.get("X_e1_zone"), slots.get("X_e2_zone")
                    if rz1 is not None and rz2 is not None:
                        m1 = dict(zip(rz1.candidate_labels, rz1.candidate_probs, strict=True))
                        m2 = dict(zip(rz2.candidate_labels, rz2.candidate_probs, strict=True))
                        ev = score_pairwise_equality_closure(rz1.candidate_labels, m1, m2)
                        e1 = float(tv_all.get(dec, {}).get(("S3", "X_e1_zone"), 0.0))
                        e2 = float(tv_all.get(dec, {}).get(("S3", "X_e2_zone"), 0.0))
                        ev_rel = score_pairwise_equality_closure(
                            rz1.candidate_labels, m1, m2, tv_eps_1=e1, tv_eps_2=e2
                        )
                        out.append(
                            E0LPDiagnosticRecord(
                                decoder_name=dec,
                                trial_id=p.trial_id,
                                world_id=p.world_id,
                                suite=p.suite,
                                stratum=p.stratum,
                                query_type=p.query_type,
                                variant=p.variant,
                                is_clue_ablated=True,
                                scope_id="ablated_s3_zone_eq_companion",
                                lp_scope_type="ablated_control",
                                conditioning_factors=("zone_equality",),
                                valid_support_size=ev.num_valid_assignments,
                                observed_roles=("X_e1_zone", "X_e2_zone"),
                                n_observed_roles=2,
                                n_world_roles=2,
                                all_roles_covered=bool(rz1.is_covered and rz2.is_covered),
                                status=ev.status,
                                r_min_exact=ev.r_min,
                                r_max_exact=ev.r_max,
                                r_min_tv_relaxed=ev_rel.r_min,
                                factor_union_upper_bound=ev.r_max,
                                presolve_fallback_used=bool(
                                    ev.presolve_fallback_used or ev_rel.presolve_fallback_used
                                ),
                            )
                        )
            continue

        # 2. Clean `S2` pairwise destination equality (`pairwise_s2_clean_dest_eq`)
        if p.suite == "S2" and p.query_type == "query_agreement":
            for dec in NON_NULL_DECODERS:
                slots = by_dec_trial.get((dec, p.trial_id), {})
                r1, r2 = slots.get("X_route1_dest"), slots.get("X_route2_dest")
                if r1 is not None and r2 is not None:
                    cov_roles = tuple(
                        rn
                        for rn, rc in (("X_route1_dest", r1), ("X_route2_dest", r2))
                        if rc.is_covered
                    )
                    if len(cov_roles) == 2:
                        m1 = dict(zip(r1.candidate_labels, r1.candidate_probs, strict=True))
                        m2 = dict(zip(r2.candidate_labels, r2.candidate_probs, strict=True))
                        ev = score_pairwise_equality_closure(r1.candidate_labels, m1, m2)
                        e1 = float(tv_all.get(dec, {}).get(("S2", "X_route1_dest"), 0.0))
                        e2 = float(tv_all.get(dec, {}).get(("S2", "X_route2_dest"), 0.0))
                        ev_rel = score_pairwise_equality_closure(
                            r1.candidate_labels, m1, m2, tv_eps_1=e1, tv_eps_2=e2
                        )
                        out.append(
                            E0LPDiagnosticRecord(
                                decoder_name=dec,
                                trial_id=p.trial_id,
                                world_id=p.world_id,
                                suite=p.suite,
                                stratum=p.stratum,
                                query_type=p.query_type,
                                variant=p.variant,
                                is_clue_ablated=False,
                                scope_id="pairwise_s2_clean_dest_eq",
                                lp_scope_type="pairwise_eq",
                                conditioning_factors=("route_equality",),
                                valid_support_size=ev.num_valid_assignments,
                                observed_roles=cov_roles,
                                n_observed_roles=2,
                                n_world_roles=2,
                                all_roles_covered=True,
                                status=ev.status,
                                r_min_exact=ev.r_min,
                                r_max_exact=ev.r_max,
                                r_min_tv_relaxed=ev_rel.r_min,
                                factor_union_upper_bound=ev.r_max,
                                presolve_fallback_used=bool(
                                    ev.presolve_fallback_used or ev_rel.presolve_fallback_used
                                ),
                            )
                        )
                    else:
                        out.append(
                            E0LPDiagnosticRecord(
                                decoder_name=dec,
                                trial_id=p.trial_id,
                                world_id=p.world_id,
                                suite=p.suite,
                                stratum=p.stratum,
                                query_type=p.query_type,
                                variant=p.variant,
                                is_clue_ablated=False,
                                scope_id="pairwise_s2_clean_dest_eq",
                                lp_scope_type="pairwise_eq",
                                conditioning_factors=("route_equality",),
                                valid_support_size=len(r1.candidate_labels),
                                observed_roles=cov_roles,
                                n_observed_roles=len(cov_roles),
                                n_world_roles=2,
                                all_roles_covered=False,
                                status="unobserved" if len(cov_roles) == 0 else "insufficient_observed_roles",
                                r_min_exact=None,
                                r_max_exact=None,
                                r_min_tv_relaxed=None,
                                factor_union_upper_bound=None,
                            )
                        )

        # 3. Clean multi-role global world LP (`world_global_unanchored_tables` & `world_global_prompt_conditioned`)
        if (p.suite, p.query_type) in {
            ("S1", "query_final"),
            ("S2", "query_agreement"),
            ("S3", "query_pair_agree"),
        }:
            w_roles = world_lp_role_order(w)
            scopes_for_p = (
                ("world_global_unanchored_tables",)
                if p.suite == "S1"
                else ("world_global_unanchored_tables", "world_global_prompt_conditioned")
            )
            for dec in AUX_LP_DECODERS:
                slots = by_dec_trial.get((dec, p.trial_id), {})
                if not all(rn in slots for rn in w_roles):
                    continue
                obs_margs = {
                    rn: dict(zip(slots[rn].candidate_labels, slots[rn].candidate_probs, strict=True))
                    for rn in w_roles
                    if slots[rn].is_covered
                }
                eps_map = {rn: float(tv_all.get(dec, {}).get((p.suite, rn), 0.0)) for rn in w_roles}
                rmax_cache: dict[str, float] = {}
                for sc_id in scopes_for_p:
                    ev_ex, ev_rel, c_facs, sup_sz = score_world_global_lp_scope(
                        w,
                        obs_margs,
                        scope_id=sc_id,
                        tv_epsilons=eps_map,
                        factor_rmax_cache=rmax_cache,
                    )
                    out.append(
                        E0LPDiagnosticRecord(
                            decoder_name=dec,
                            trial_id=p.trial_id,
                            world_id=p.world_id,
                            suite=p.suite,
                            stratum=p.stratum,
                            query_type=p.query_type,
                            variant=p.variant,
                            is_clue_ablated=False,
                            scope_id=sc_id,
                            lp_scope_type="world_global",
                            conditioning_factors=c_facs,
                            valid_support_size=sup_sz,
                            observed_roles=ev_ex.observed_variables,
                            n_observed_roles=len(ev_ex.observed_variables),
                            n_world_roles=len(w_roles),
                            all_roles_covered=(len(ev_ex.observed_variables) == len(w_roles)),
                            status=ev_ex.status,
                            r_min_exact=ev_ex.r_min,
                            r_max_exact=None,
                            r_min_tv_relaxed=ev_rel.r_min if ev_rel is not None else None,
                            factor_union_upper_bound=ev_ex.r_max_upper,
                            presolve_fallback_used=bool(
                                ev_ex.presolve_fallback_used
                                or (ev_rel is not None and ev_rel.presolve_fallback_used)
                            ),
                        )
                    )

    out.sort(key=lambda r: (r.decoder_name, r.scope_id, r.trial_id))
    return out


def summarize_e0_lp_diagnostics(
    lp_records: Sequence[E0LPDiagnosticRecord],
    *,
    decoder_name: str,
    n_boot: int = 2_000,
) -> dict[str, Any]:
    """Summarize per-suite ablated medians, `S2` affected-vs-unaffected contrast, and separated
    unanchored vs. prompt-conditioned global `R_min` medians from `E0LPDiagnosticRecord`s."""
    dec_rows = [r for r in lp_records if r.decoder_name == decoder_name]
    by_scope: dict[str, list[E0LPDiagnosticRecord]] = defaultdict(list)
    for r in dec_rows:
        by_scope[r.scope_id].append(r)

    def _finite_median(scope_id: str) -> tuple[int, float]:
        vals = [
            float(r.r_min_exact)
            for r in by_scope.get(scope_id, ())
            if r.r_min_exact is not None and math.isfinite(float(r.r_min_exact))
        ]
        return len(vals), (float(np.median(vals)) if vals else float("nan"))

    n_s1, med_s1 = _finite_median("ablated_s1_3hop_step2_edge")
    n_s2, med_s2 = _finite_median("ablated_s2_dest_eq")
    n_s3_item, med_s3_item = _finite_median("ablated_s3_item_eq")
    n_s3_zone, med_s3_zone = _finite_median("ablated_s3_zone_eq_companion")

    s2_incons_by_world: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"aff": [], "unaff": []})
    for r in by_scope.get("pairwise_s2_clean_dest_eq", ()):
        if r.status == "ok" and r.r_min_exact is not None and math.isfinite(float(r.r_min_exact)):
            if r.variant == "inconsistent_affected_no":
                s2_incons_by_world[r.world_id]["aff"].append(float(r.r_min_exact))
            elif r.variant == "inconsistent_unaffected_yes":
                s2_incons_by_world[r.world_id]["unaff"].append(float(r.r_min_exact))

    paired_world_diffs: dict[str, list[float]] = {}
    raw_world_diffs: dict[str, float] = {}
    for wid, buckets in s2_incons_by_world.items():
        if buckets["aff"] and buckets["unaff"]:
            diff = float(np.mean(buckets["aff"]) - np.mean(buckets["unaff"]))
            paired_world_diffs[wid] = [diff]
            raw_world_diffs[wid] = diff

    s2_diff_ci = world_cluster_bootstrap_ci(
        paired_world_diffs,
        lambda xs: float(np.mean(xs)) if xs else 0.0,
        n_boot=n_boot,
        seed=17,
    )
    s2_perm_p = world_paired_permutation_p(raw_world_diffs, n_perm=n_boot, seed=17, two_sided=False)

    def _global_scope_summary(scope_id: str) -> dict[str, Any]:
        rows_g = [r for r in by_scope.get(scope_id, ()) if r.status == "ok" and r.r_min_exact is not None]
        ex_vals = [float(r.r_min_exact) for r in rows_g if r.r_min_exact is not None]
        rel_vals = [float(r.r_min_tv_relaxed) for r in rows_g if r.r_min_tv_relaxed is not None]
        ub_vals = [float(r.factor_union_upper_bound) for r in rows_g if r.factor_union_upper_bound is not None]
        return {
            "n_evaluated": len(rows_g),
            "n_all_roles_covered": sum(1 for r in rows_g if r.all_roles_covered),
            "median_r_min_exact": float(np.median(ex_vals)) if ex_vals else float("nan"),
            "median_r_min_tv_relaxed": float(np.median(rel_vals)) if rel_vals else float("nan"),
            "median_factor_union_upper_bound": float(np.median(ub_vals)) if ub_vals else float("nan"),
        }

    return {
        "decoder_name": decoder_name,
        "ablated_s1_3hop_step2_n": n_s1,
        "ablated_s1_3hop_step2_median_r_min": med_s1,
        "ablated_s2_dest_eq_n": n_s2,
        "ablated_s2_dest_eq_median_r_min": med_s2,
        "ablated_s3_item_eq_n": n_s3_item,
        "ablated_s3_item_eq_median_r_min": med_s3_item,
        "companion_diagnostics": {
            "ablated_s3_zone_eq_n": n_s3_zone,
            "ablated_s3_zone_eq_median_r_min": med_s3_zone,
            "ablated_s3_zone_eq_exceeded_0_10": (
                bool(med_s3_zone > 0.10) if math.isfinite(med_s3_zone) else None
            ),
        },
        "s2_inconsistent_paired_worlds": len(raw_world_diffs),
        "s2_aff_minus_unaff_r_min": s2_diff_ci,
        "s2_aff_minus_unaff_one_sided_p": s2_perm_p,
        "world_global_unanchored_tables": _global_scope_summary("world_global_unanchored_tables"),
        "world_global_prompt_conditioned": _global_scope_summary("world_global_prompt_conditioned"),
    }


def reconstruct_lp_diagnostics_from_readouts(
    catalog: WorldCatalog,
    slot_records: Sequence[E0EvaluatedSlotRecord],
    *,
    decoder_name: str,
    tv_epsilons_by_suite_slot: Mapping[tuple[str, str], float] | None = None,
    n_boot: int = 2_000,
) -> dict[str, Any]:
    """Compatibility wrapper building `E0LPDiagnosticRecord`s and summarizing for `decoder_name`."""
    tv_wrap = {decoder_name: tv_epsilons_by_suite_slot} if tv_epsilons_by_suite_slot is not None else None
    recs = build_e0_lp_diagnostic_records(
        catalog, slot_records, tv_epsilons_by_decoder_suite_slot=tv_wrap
    )
    return summarize_e0_lp_diagnostics(recs, decoder_name=decoder_name, n_boot=n_boot)


# ---------------------------------------------------------------------------
# Catalog & Population Completeness / Uniqueness Verifier (`BL-032`, `BL-034`, `BL-035`)
# ---------------------------------------------------------------------------


def _expected_slot_gold_label(p: PromptInstance, slot_name: str) -> str:
    if p.is_clue_ablated:
        if slot_name in p.withheld_slot_values:
            return str(p.withheld_slot_values[slot_name])
        raise KeyError(f"Clue-ablated prompt {p.trial_id} missing withheld_slot_values[{slot_name!r}]")
    val = p.slot_values.get(slot_name)
    if val is None:
        raise KeyError(f"Clean prompt {p.trial_id} missing slot_values[{slot_name!r}]")
    return str(val)


def verify_e0_population_integrity(
    *,
    catalog: WorldCatalog,
    sham_observations: Mapping[str, Any],
    prompt_predictions: Sequence[E0PromptPredictionRecord],
    slot_records: Sequence[E0EvaluatedSlotRecord],
    swap_records: Sequence[E0SwapTrialRecord],
    lp_diagnostic_records: Sequence[E0LPDiagnosticRecord],
    expected_sham_prompts: int = 10,
) -> list[str]:
    """Verify 1-to-1 catalog population uniqueness, completeness, field parity, and finite LP controls."""
    errors: list[str] = []
    eval_prompts = {p.trial_id: p for p in catalog.prompts if p.split == "dev_eval"}
    dev_prompt_count = sum(1 for p in catalog.prompts if p.split in ("dev_fit", "dev_eval"))

    # 1. G0-C1 sham observations check
    if not bool(sham_observations.get("pins_verified", False)):
        errors.append(f"sham_observations.pins_verified is False ({sham_observations.get('pin_verification_error')})")
    req_sham = min(int(expected_sham_prompts), dev_prompt_count if dev_prompt_count > 0 else len(eval_prompts))
    per_prompt_sham = sham_observations.get("per_prompt")
    if not isinstance(per_prompt_sham, list) or len(per_prompt_sham) != req_sham:
        errors.append(
            f"sham_observations.per_prompt count={len(per_prompt_sham) if isinstance(per_prompt_sham, list) else None} != expected {req_sham}"
        )
    else:
        seen_sham_ids: set[str] = set()
        for sh in per_prompt_sham:
            tid = str(sh.get("trial_id", ""))
            seen_sham_ids.add(tid)
            d_val = sh.get("max_abs_logit_diff")
            if d_val is None or not math.isfinite(float(d_val)) or float(d_val) != 0.0:
                errors.append(f"Sham prompt {tid!r} non-zero max_abs_logit_diff={d_val!r}")
        if len(seen_sham_ids) != req_sham:
            errors.append("Duplicate trial_ids in sham_observations.per_prompt")
    top_sham = sham_observations.get("max_abs_logit_diff")
    if top_sham is None or not math.isfinite(float(top_sham)) or float(top_sham) != 0.0:
        errors.append(f"sham_observations.max_abs_logit_diff={top_sham!r} != 0.0")

    # 2. Prompt predictions 1-to-1 check
    seen_preds: dict[str, E0PromptPredictionRecord] = {}
    for pr in prompt_predictions:
        if pr.trial_id in seen_preds:
            errors.append(f"Duplicate prompt_prediction trial_id {pr.trial_id!r}")
            continue
        seen_preds[pr.trial_id] = pr
        p_exp = eval_prompts.get(pr.trial_id)
        if p_exp is None:
            errors.append(f"Unexpected prompt_prediction trial_id {pr.trial_id!r} not in dev_eval catalog")
            continue
        if (
            pr.world_id != p_exp.world_id
            or pr.suite != p_exp.suite
            or pr.split != p_exp.split
            or pr.stratum != p_exp.stratum
            or pr.query_type != p_exp.query_type
            or pr.variant != p_exp.variant
            or pr.gold_label != p_exp.gold_answer
            or pr.is_clue_ablated != p_exp.is_clue_ablated
        ):
            errors.append(f"Catalog metadata mismatch on prompt_prediction {pr.trial_id!r}")

    missing_preds = sorted(set(eval_prompts.keys()) - set(seen_preds.keys()))
    if missing_preds:
        errors.append(f"Missing {len(missing_preds)} dev_eval prompt_predictions (e.g. {missing_preds[:3]})")

    # 3. Evaluated slot readouts 1-to-1 check (primary + auxiliary world-LP roles)
    expected_slot_keys: set[tuple[str, str, str]] = set()
    for p in eval_prompts.values():
        for p_spec in PRIMARY_ROLE_PAIRS:
            if (
                p.suite == p_spec["suite"]
                and p.query_type == p_spec["query_type"]
                and (not p_spec["stratum_prefix"] or p.stratum.startswith(p_spec["stratum_prefix"]))
            ):
                for r_name in (p_spec["role_1"], p_spec["role_2"]):
                    for dec in ALL_PRIMARY_DECODERS:
                        expected_slot_keys.add((p.trial_id, r_name, dec))
        for aux_spec in AUXILIARY_LP_ROLE_SPECS:
            if (
                p.suite == aux_spec["suite"]
                and p.query_type == aux_spec["query_type"]
                and (not aux_spec["stratum_prefix"] or p.stratum.startswith(aux_spec["stratum_prefix"]))
            ):
                for r_name in aux_spec["roles"]:
                    for dec in AUX_LP_DECODERS:
                        expected_slot_keys.add((p.trial_id, r_name, dec))

    seen_slot_keys: set[tuple[str, str, str]] = set()
    for sr in slot_records:
        if sr.split != "dev_eval":
            errors.append(f"Non-dev_eval slot_record {sr.trial_id!r} (split={sr.split!r}) in dev_eval slots")
            continue
        s_key = (sr.trial_id, sr.slot_name, sr.decoder_name)
        if s_key in seen_slot_keys:
            errors.append(f"Duplicate slot_record key {s_key!r}")
            continue
        seen_slot_keys.add(s_key)
        p_exp = eval_prompts.get(sr.trial_id)
        if p_exp is None:
            errors.append(f"Unexpected slot_record trial_id {sr.trial_id!r}")
            continue
        exp_gold = _expected_slot_gold_label(p_exp, sr.slot_name)
        if (
            sr.world_id != p_exp.world_id
            or sr.suite != p_exp.suite
            or sr.stratum != p_exp.stratum
            or sr.query_type != p_exp.query_type
            or sr.variant != p_exp.variant
            or sr.is_clue_ablated != p_exp.is_clue_ablated
            or sr.gold_label != exp_gold
        ):
            errors.append(f"Catalog/gold metadata mismatch on slot_record {s_key!r}")

    missing_slots = sorted(expected_slot_keys - seen_slot_keys)
    extra_slots = sorted(seen_slot_keys - expected_slot_keys)
    if missing_slots:
        errors.append(f"Missing {len(missing_slots)} expected slot_records (e.g. {missing_slots[:3]})")
    if extra_slots:
        errors.append(f"Unexpected {len(extra_slots)} extra slot_records (e.g. {extra_slots[:3]})")

    # 4. Swap trial records 1-to-1 key & catalog-field check
    eval_swaps = {sw.pair_id: sw for sw in catalog.swap_pairs if sw.split == "dev_eval"}
    expected_swap_keys: set[tuple[str, str]] = set()
    for sw in eval_swaps.values():
        conds = COHORT_A_CONDITIONS if sw.cohort == "cohort_a_answer_changing" else COHORT_B_CONDITIONS
        for c_name in conds:
            expected_swap_keys.add((sw.pair_id, c_name))

    seen_swap_keys: dict[tuple[str, str], E0SwapTrialRecord] = {}
    by_pair_flags: dict[str, set[tuple[bool, bool]]] = defaultdict(set)
    for sw_r in swap_records:
        sk = (sw_r.pair_id, sw_r.condition)
        if sk in seen_swap_keys:
            errors.append(f"Duplicate swap_record key {sk!r}")
            continue
        seen_swap_keys[sk] = sw_r
        sw_exp = eval_swaps.get(sw_r.pair_id)
        if sw_exp is None:
            errors.append(f"Unexpected swap pair_id {sw_r.pair_id!r} not in dev_eval catalog")
            continue
        if (
            sw_r.cohort != sw_exp.cohort
            or sw_r.world_id != sw_exp.world_id
            or sw_r.suite != sw_exp.suite
            or sw_r.stratum != sw_exp.stratum
            or sw_r.query_type != sw_exp.query_type
            or sw_r.swap_kind != sw_exp.swap_kind
            or sw_r.clean_role_value != sw_exp.clean_role_value
            or sw_r.alt_role_value != sw_exp.alt_role_value
            or sw_r.clean_gold_answer != sw_exp.clean_gold_answer
            or sw_r.surgical_target_answer != sw_exp.surgical_target_answer
            or sw_r.clean_bridge_value != sw_exp.clean_bridge_value
            or sw_r.target_bridge_value != sw_exp.target_bridge_value
            or sw_r.nondescendant_slot_name != sw_exp.nondescendant_slot_name
        ):
            errors.append(f"Swap catalog field mismatch on {sk!r} (suite={sw_r.suite!r} vs {sw_exp.suite!r})")
        if sw_r.condition == "sham_alpha0" and (
            not math.isfinite(float(sw_r.max_abs_logit_diff_vs_clean))
            or float(sw_r.max_abs_logit_diff_vs_clean) != 0.0
        ):
            errors.append(
                f"Swap sham_alpha0 non-zero max_abs_logit_diff_vs_clean={sw_r.max_abs_logit_diff_vs_clean} on {sw_r.pair_id!r}"
            )
        by_pair_flags[sw_r.pair_id].add((bool(sw_r.is_clean_correct), bool(sw_r.is_geometry_skipped)))

    missing_swaps = sorted(expected_swap_keys - set(seen_swap_keys.keys()))
    extra_swaps = sorted(set(seen_swap_keys.keys()) - expected_swap_keys)
    if missing_swaps:
        errors.append(f"Missing {len(missing_swaps)} expected swap_records (e.g. {missing_swaps[:3]})")
    if extra_swaps:
        errors.append(f"Unexpected {len(extra_swaps)} extra swap_records (e.g. {extra_swaps[:3]})")
    for pid, flag_set in by_pair_flags.items():
        if len(flag_set) > 1:
            errors.append(f"Inconsistent (is_clean_correct, is_geometry_skipped) across conditions for {pid!r}")

    # 5. `scope_id`-keyed LP diagnostic records 1-to-1 completeness & finite ablated control check
    exp_lp_keys = expected_lp_diagnostic_keys(catalog)
    seen_lp_keys: set[tuple[str, str, str]] = set()
    for lr in lp_diagnostic_records:
        l_key = (lr.decoder_name, lr.trial_id, lr.scope_id)
        if l_key in seen_lp_keys:
            errors.append(f"Duplicate LP diagnostic key {l_key!r}")
            continue
        seen_lp_keys.add(l_key)
        p_exp = eval_prompts.get(lr.trial_id)
        if p_exp is None:
            errors.append(f"Unexpected LP diagnostic trial_id {lr.trial_id!r}")
            continue
        if (
            lr.world_id != p_exp.world_id
            or lr.suite != p_exp.suite
            or lr.stratum != p_exp.stratum
            or lr.query_type != p_exp.query_type
            or lr.variant != p_exp.variant
            or lr.is_clue_ablated != p_exp.is_clue_ablated
        ):
            errors.append(f"LP diagnostic catalog metadata mismatch on {l_key!r}")
        if lr.status == "solver_error":
            errors.append(f"LP solver_error on {l_key!r}")
        if lr.lp_scope_type == "ablated_control":
            if (
                lr.status != "ok"
                or lr.r_min_exact is None
                or not math.isfinite(float(lr.r_min_exact))
                or lr.r_max_exact is None
                or not math.isfinite(float(lr.r_max_exact))
            ):
                errors.append(
                    f"Non-finite or non-ok ablated LP control {l_key!r} (status={lr.status!r}, r_min={lr.r_min_exact!r})"
                )
        else:
            # BL-038 (Gate P1-C Finding 4): Fail closed on non-`ok` LP rows across ALL scopes;
            # `insufficient_observed_roles` is admissible ONLY when < 2 roles were covered.
            if lr.status == "ok":
                if (
                    lr.n_observed_roles < 2
                    or lr.r_min_exact is None
                    or not math.isfinite(float(lr.r_min_exact))
                ):
                    errors.append(
                        f"Malformed ok LP row {l_key!r} (n_observed={lr.n_observed_roles}, r_min={lr.r_min_exact!r})"
                    )
            elif lr.status == "insufficient_observed_roles":
                if lr.n_observed_roles != 1 or lr.all_roles_covered or lr.r_min_exact is not None:
                    errors.append(
                        f"Invalid insufficient_observed_roles LP row {l_key!r} with n_observed={lr.n_observed_roles}"
                    )
            elif lr.status == "unobserved":
                if lr.n_observed_roles != 0 or lr.all_roles_covered or lr.r_min_exact is not None:
                    errors.append(
                        f"Invalid unobserved LP row {l_key!r} with n_observed={lr.n_observed_roles}"
                    )
            else:
                errors.append(
                    f"Non-ok LP diagnostic row {l_key!r} in scope {lr.lp_scope_type!r} (status={lr.status!r})"
                )

    missing_lp = sorted(exp_lp_keys - seen_lp_keys)
    extra_lp = sorted(seen_lp_keys - exp_lp_keys)
    if missing_lp:
        errors.append(f"Missing {len(missing_lp)} expected LP diagnostic rows (e.g. {missing_lp[:3]})")
    if extra_lp:
        errors.append(f"Unexpected {len(extra_lp)} extra LP diagnostic rows (e.g. {extra_lp[:3]})")

    return errors


# ---------------------------------------------------------------------------
# Swap Cohort Summarizer (`Cohort A` vs. `Cohort B` & `50%` World Floors, `BL-033`, `BL-034`)
# ---------------------------------------------------------------------------


def summarize_e0_swaps(
    swap_records: Sequence[E0SwapTrialRecord],
    *,
    catalog: WorldCatalog | None = None,
    thresholds: Mapping[str, float | int] | None = None,
    n_boot: int = 2_000,
) -> dict[str, Any]:
    """Score `Cohort A` (`16`-way & binary) and `Cohort B` with identical per-suite eligible pair sets
    `E_s` and `50%` assigned-world `G0-C6` support floors (`BL-033`, `BL-034`, `v5` §4.2.2)."""
    th = dict(DEFAULT_G0_THRESHOLDS)
    if thresholds is not None:
        th.update(thresholds)

    cohort_a = [r for r in swap_records if r.cohort == "cohort_a_answer_changing"]
    cohort_b = [r for r in swap_records if r.cohort == INVARIANT_COHORT]

    def _cond_table(rows: Sequence[E0SwapTrialRecord], is_cohort_a: bool) -> dict[str, Any]:
        by_cond: dict[str, list[E0SwapTrialRecord]] = defaultdict(list)
        for r in rows:
            by_cond[r.condition].append(r)
        out_c: dict[str, Any] = {}
        for cond, items in sorted(by_cond.items()):
            n_ass = len(items)
            elig = [r for r in items if r.is_clean_correct and not r.is_geometry_skipped]
            elig_con = [r for r in items if r.is_clean_correct_constrained and not r.is_geometry_skipped]
            src_v = [r for r in elig if r.downstream_source_verified]
            unedited_v = [r for r in elig if r.is_verifier_site_unedited]
            if is_cohort_a:
                out_c[cond] = {
                    "n_assigned": n_ass,
                    "n_clean_correct": len(elig),
                    "n_clean_correct_constrained": len(elig_con),
                    "n_source_verified": len(src_v),
                    "n_verifier_site_unedited": len(unedited_v),
                    "iia_flip_all_assigned": sum(1 for r in items if r.hit_surgical_target) / max(1, n_ass),
                    "iia_flip_conditional": (
                        sum(1 for r in elig if r.hit_surgical_target) / len(elig) if elig else 0.0
                    ),
                    "iia_flip_conditional_constrained": (
                        sum(1 for r in elig_con if r.hit_surgical_target_constrained) / len(elig_con)
                        if elig_con
                        else 0.0
                    ),
                    "iia_flip_source_verified": (
                        sum(1 for r in src_v if r.hit_surgical_target) / len(src_v) if src_v else 0.0
                    ),
                    "mean_edit_l2_norm": float(np.mean([r.mean_edit_l2_norm for r in items])),
                    "mean_relative_edit_norm": float(np.mean([r.mean_relative_edit_norm for r in items])),
                    "mean_nondescendant_tv_shift": float(np.mean([r.nondescendant_tv_shift for r in items])),
                }
            else:
                out_c[cond] = {
                    "n_assigned": n_ass,
                    "n_clean_correct": len(elig),
                    "n_clean_correct_constrained": len(elig_con),
                    "n_source_verified": len(src_v),
                    "n_verifier_site_unedited": len(unedited_v),
                    "bridge_transfer_all_assigned": (
                        sum(1 for r in items if r.downstream_source_verified) / max(1, n_ass)
                    ),
                    "bridge_transfer_conditional": (
                        sum(1 for r in elig if r.downstream_source_verified) / len(elig) if elig else 0.0
                    ),
                    "invariant_answer_preserved_conditional": (
                        sum(1 for r in elig if r.preserved_clean_answer) / len(elig) if elig else 0.0
                    ),
                    "invariant_answer_preserved_conditional_constrained": (
                        sum(1 for r in elig_con if r.preserved_clean_answer_constrained) / len(elig_con)
                        if elig_con
                        else 0.0
                    ),
                    "mean_edit_l2_norm": float(np.mean([r.mean_edit_l2_norm for r in items])),
                }
        return out_c

    ca_16way = [r for r in cohort_a if r.query_type != "query_agreement"]
    ca_binary = [r for r in cohort_a if r.query_type == "query_agreement"]

    by_pair_16: dict[str, dict[str, E0SwapTrialRecord]] = defaultdict(dict)
    for r in ca_16way:
        by_pair_16[r.pair_id][r.condition] = r

    world_pair_diffs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _, cmap in sorted(by_pair_16.items()):
        r_jpp = cmap.get("jpp_7L_alpha2")
        r_nrand = cmap.get("norm_matched_random_7L_alpha2")
        r_rplane = cmap.get("random_plane_7L_alpha2")
        if (
            r_jpp is not None
            and r_nrand is not None
            and r_rplane is not None
            and r_jpp.is_clean_correct
            and not r_jpp.is_geometry_skipped
        ):
            world_pair_diffs[r_jpp.world_id].append(
                (int(r_jpp.hit_surgical_target), int(r_nrand.hit_surgical_target))
            )

    contrast_16way = world_cluster_bootstrap_ci(
        world_pair_diffs,
        lambda pairs: float(np.mean([a - b for a, b in pairs])) if pairs else 0.0,
        n_boot=n_boot,
        seed=23,
    )

    min_worlds_map = {
        "S1": int(th["min_c6_eligible_worlds_s1"]),
        "S2": int(th["min_c6_eligible_worlds_s2"]),
    }
    min_pairs_map = {
        "S1": int(th["min_c6_eligible_pairs_s1"]),
        "S2": int(th["min_c6_eligible_pairs_s2"]),
    }
    min_effect = float(th["min_swap_jpp_minus_null"])
    max_rnull = float(th["max_swap_16way_random_null"])

    contrast_by_suite: dict[str, Any] = {}
    c6_by_suite: dict[str, dict[str, Any]] = {}

    for s_name in ("S1", "S2"):
        if catalog is not None:
            assigned_specs = [
                sw
                for sw in catalog.swap_pairs
                if sw.split == "dev_eval"
                and sw.cohort == "cohort_a_answer_changing"
                and sw.query_type != "query_agreement"
                and sw.suite == s_name
            ]
            assigned_pair_ids = sorted(sw.pair_id for sw in assigned_specs)
            assigned_worlds = sorted({sw.world_id for sw in assigned_specs})
        else:
            assigned_pair_ids = sorted(
                pid for pid, cm in by_pair_16.items() if next(iter(cm.values())).suite == s_name
            )
            assigned_worlds = sorted(
                {by_pair_16[pid][next(iter(by_pair_16[pid]))].world_id for pid in assigned_pair_ids}
            )

        eligible_pids: list[str] = []
        s_world_diffs: dict[str, list[tuple[int, int]]] = defaultdict(list)
        jpp_hits: list[int] = []
        nrand_hits: list[int] = []
        rplane_hits: list[int] = []

        for pid in assigned_pair_ids:
            cmap = by_pair_16.get(pid, {})
            r_j = cmap.get("jpp_7L_alpha2")
            r_nr = cmap.get("norm_matched_random_7L_alpha2")
            r_rp = cmap.get("random_plane_7L_alpha2")
            if (
                r_j is not None
                and r_nr is not None
                and r_rp is not None
                and r_j.suite == s_name
                and r_j.is_clean_correct
                and not r_j.is_geometry_skipped
            ):
                eligible_pids.append(pid)
                s_world_diffs[r_j.world_id].append((int(r_j.hit_surgical_target), int(r_nr.hit_surgical_target)))
                jpp_hits.append(int(r_j.hit_surgical_target))
                nrand_hits.append(int(r_nr.hit_surgical_target))
                rplane_hits.append(int(r_rp.hit_surgical_target))

        s_ci = world_cluster_bootstrap_ci(
            s_world_diffs,
            lambda pairs: float(np.mean([a - b for a, b in pairs])) if pairs else 0.0,
            n_boot=n_boot,
            seed=29,
        )
        contrast_by_suite[s_name] = s_ci

        elig_worlds = sorted(s_world_diffs.keys())
        jpp_rate = float(np.mean(jpp_hits)) if jpp_hits else 0.0
        nrand_rate = float(np.mean(nrand_hits)) if nrand_hits else 0.0
        rplane_rate = float(np.mean(rplane_hits)) if rplane_hits else 0.0
        suite_rand_null = max(rplane_rate, nrand_rate)

        req_w = min_worlds_map[s_name]
        req_p = min_pairs_map[s_name]
        if len(elig_worlds) < req_w or len(eligible_pids) < req_p:
            c6_status = "insufficient_eligible_support"
            c6_passed = False
        elif float(s_ci["point"]) >= min_effect and float(s_ci["ci_low"]) > 0.0 and suite_rand_null <= max_rnull:
            c6_status = "passed"
            c6_passed = True
        else:
            c6_status = "failed_effect_or_null"
            c6_passed = False

        c6_by_suite[s_name] = {
            "suite": s_name,
            "causal_endpoint": "S1:query_final_16way" if s_name == "S1" else "S2:query_route1_dest_16way",
            "status": c6_status,
            "passed": c6_passed,
            "min_eligible_worlds_required": req_w,
            "min_eligible_pairs_required": req_p,
            "n_assigned_worlds": len(assigned_worlds),
            "n_assigned_pairs": len(assigned_pair_ids),
            "n_eligible_worlds": len(elig_worlds),
            "n_eligible_pairs": len(eligible_pids),
            "eligible_pair_ids": eligible_pids,
            "jpp_7L_alpha2_iia_flip": jpp_rate,
            "norm_matched_random_7L_alpha2_iia_flip": nrand_rate,
            "random_plane_7L_alpha2_iia_flip": rplane_rate,
            "max_random_null_iia_flip": suite_rand_null,
            "jpp_minus_norm_random": s_ci,
        }

    sham_rows = [r for r in swap_records if r.condition == "sham_alpha0"]
    max_sham_diff = max((float(r.max_abs_logit_diff_vs_clean) for r in sham_rows), default=0.0)

    return {
        "sham_alpha0_max_abs_logit_diff": max_sham_diff,
        "cohort_a_16way_summary": _cond_table(ca_16way, True),
        "cohort_a_binary_agree_summary": _cond_table(ca_binary, True),
        "cohort_a_all_summary": _cond_table(cohort_a, True),
        "cohort_b_invariant_summary": _cond_table(cohort_b, False),
        "cohort_a_16way_jpp_minus_norm_random": contrast_16way,
        "cohort_a_16way_jpp_minus_norm_random_by_suite": contrast_by_suite,
        "c6_by_suite": c6_by_suite,
        "c6_suite_status": {s: c6_by_suite[s]["status"] for s in ("S1", "S2")},
    }


# ---------------------------------------------------------------------------
# Exhaustive Set-Based First-Match 7-Row `Gate G0` Decision Engine (`BL-034`, `v5` §4.2.3)
# ---------------------------------------------------------------------------


def classify_gate_g0_sets(
    *,
    i_ok: bool,
    k_suites: set[str],
    j_zero_suites: set[str],
    j_probe_suites: set[str],
    p_suites: set[str],
    c_suites: set[str],
    max_comp_point: float,
    marginal_floor: float = 0.70,
    competence_cutoff: float = 0.80,
) -> tuple[str, str, list[str], str]:
    """Pure set-based 7-row `Gate G0` precedence classifier (`5,832` admissible states verified).

    Returns `(overall_verdict, matched_precedence_row, advancing_suites, competence_zone)`.
    """
    j_all = j_zero_suites | j_probe_suites
    if not i_ok:
        return "HALTED_INVALID", "Row_1", [], "invalid_run"
    if len(j_all & c_suites) >= 1:
        return "PASS_JPP", "Row_2", sorted(j_all & c_suites), "competent"
    if len(j_all & {"S1", "S2"}) >= 1:
        return "DIAGNOSTIC_READOUT_ONLY", "Row_3a", [], "competent"
    if j_all == {"S3"}:
        return "DIAGNOSTIC_S3_READOUT_ONLY_NO_CAUSAL_COHORT", "Row_3b", [], "competent"
    if len(p_suites) >= 1:
        return "PARTIAL_PROBE_ONLY", "Row_4", sorted(p_suites), "competent"
    if len(k_suites) < 2:
        if max_comp_point < marginal_floor:
            cz = "clear_competence_failure_below_0.70"
        elif max_comp_point < competence_cutoff:
            cz = "marginal_competence_grey_zone_0.70_to_0.80"
        else:
            cz = "inconclusive_underpowered_wide_ci"
        return "INCONCLUSIVE_COMPETENCE", "Row_5", [], cz
    return "FAIL_INSTRUMENT_BOUNDARY", "Row_6", [], "competent_all_decoders_failed"


def evaluate_p1_gate_g0(
    *,
    sham_observations: Mapping[str, Any],
    catalog: WorldCatalog,
    prompt_predictions: Sequence[E0PromptPredictionRecord],
    slot_records: Sequence[E0EvaluatedSlotRecord],
    swap_records: Sequence[E0SwapTrialRecord],
    lp_diagnostic_records: Sequence[E0LPDiagnosticRecord] | None = None,
    tv_epsilons_by_decoder_suite_slot: Mapping[str, Mapping[tuple[str, str], float]] | None = None,
    thresholds: Mapping[str, float | int] | None = None,
    expected_sham_prompts: int = 10,
    custody_errors: Sequence[str] = (),
    n_boot: int = 2_000,
) -> dict[str, Any]:
    """Reconstruct all `G0-C1`–`G0-C6` metrics and emit the exhaustive 7-row `Gate G0` verdict."""
    th = dict(DEFAULT_G0_THRESHOLDS)
    if thresholds is not None:
        th.update(thresholds)

    tv_all = tv_epsilons_by_decoder_suite_slot or {}
    lp_rows = (
        list(lp_diagnostic_records)
        if lp_diagnostic_records is not None
        else build_e0_lp_diagnostic_records(
            catalog, slot_records, tv_epsilons_by_decoder_suite_slot=tv_all
        )
    )

    integrity_errors = verify_e0_population_integrity(
        catalog=catalog,
        sham_observations=sham_observations,
        prompt_predictions=prompt_predictions,
        slot_records=slot_records,
        swap_records=swap_records,
        lp_diagnostic_records=lp_rows,
        expected_sham_prompts=expected_sham_prompts,
    )
    swap_summary = summarize_e0_swaps(
        swap_records, catalog=catalog, thresholds=th, n_boot=n_boot
    )
    all_integrity_and_custody_errors = [*custody_errors, *integrity_errors]
    i_ok = (
        len(all_integrity_and_custody_errors) == 0
        and bool(sham_observations.get("pins_verified", False))
        and float(sham_observations.get("max_abs_logit_diff", 1.0)) == 0.0
        and float(swap_summary["sham_alpha0_max_abs_logit_diff"]) == 0.0
    )

    # 2. G0-C2: Base-model clean greedy competence per `(suite, query_type)` (+ diagnostic constrained)
    competence_by_sq: dict[str, dict[str, Any]] = {}
    clean_preds = [p for p in prompt_predictions if not p.is_clue_ablated and p.split == "dev_eval"]
    sq_groups: dict[tuple[str, str], list[E0PromptPredictionRecord]] = defaultdict(list)
    for p in clean_preds:
        sq_groups[(p.suite, p.query_type)].append(p)

    for (suite, qtype), items in sorted(sq_groups.items()):
        by_w: dict[str, list[E0PromptPredictionRecord]] = defaultdict(list)
        for it in items:
            by_w[it.world_id].append(it)

        def _greedy_bal_acc(recs: list[E0PromptPredictionRecord]) -> float:
            by_c: dict[str, list[bool]] = defaultdict(list)
            for r in recs:
                by_c[r.gold_label].append(bool(r.is_correct_greedy))
            return float(np.mean([np.mean(v) for v in by_c.values()])) if by_c else 0.0

        def _constrained_bal_acc(recs: list[E0PromptPredictionRecord]) -> float:
            by_c: dict[str, list[bool]] = defaultdict(list)
            for r in recs:
                by_c[r.gold_label].append(bool(r.is_correct_constrained))
            return float(np.mean([np.mean(v) for v in by_c.values()])) if by_c else 0.0

        ci = fast_world_cluster_bal_acc_ci(
            by_w, gold_fn=lambda r: r.gold_label, hit_fn=lambda r: bool(r.is_correct_greedy), n_boot=n_boot, seed=31
        )
        competence_by_sq[f"{suite}:{qtype}"] = {
            "suite": suite,
            "query_type": qtype,
            "n_prompts": len(items),
            "greedy_in_domain_rate": float(np.mean([p.is_greedy_in_domain for p in items])),
            "constrained_bal_acc_diagnostic": _constrained_bal_acc(items),
            **ci,
        }

    s2_inc_preds = [
        p
        for p in clean_preds
        if p.suite == "S2" and p.query_type == "query_agreement" and p.variant.startswith("inconsistent_")
    ]
    if s2_inc_preds:
        by_w_inc: dict[str, list[E0PromptPredictionRecord]] = defaultdict(list)
        for p in s2_inc_preds:
            by_w_inc[p.world_id].append(p)
        competence_by_sq["S2:query_agreement_inconsistent_only"] = world_cluster_bootstrap_ci(
            by_w_inc,
            lambda recs: float(
                np.mean(
                    [
                        np.mean([r.is_correct_greedy for r in recs if r.gold_label == lbl])
                        for lbl in sorted({r.gold_label for r in recs})
                    ]
                )
            ),
            n_boot=n_boot,
            seed=37,
        )

    # 3. LP diagnostics per non-null decoder (`BL-032`)
    lp_by_decoder: dict[str, Any] = {
        dec: summarize_e0_lp_diagnostics(lp_rows, decoder_name=dec, n_boot=n_boot)
        for dec in NON_NULL_DECODERS
    }

    # 4. Evaluate the `M = 3` Primary Role Pairs across each gating decoder class (`BL-031`, `BL-034`)
    matched_nulls_by_decoder: dict[str, tuple[str, ...]] = {
        "jpp_temp": ("random_subspace_temp", "jpp_temp_permuted_labels"),
        "jpp_slot_linear_probe": ("jpp_slot_shuffled_probe",),
        "full_residual_linear_probe": ("full_residual_shuffled_probe",),
    }
    lp_cutoff = float(th["max_ablated_lp_median_r_min"])

    pair_evaluations: dict[str, dict[str, Any]] = {}
    for dec in MAIN_GATING_DECODERS:
        raw_p_vals: list[float] = []
        pair_entries: list[dict[str, Any]] = []

        for p_spec in PRIMARY_ROLE_PAIRS:
            pid = p_spec["pair_id"]
            suite = p_spec["suite"]
            qtype = p_spec["query_type"]
            sprefix = p_spec["stratum_prefix"]
            r1_name, r2_name = p_spec["role_1"], p_spec["role_2"]
            is_shared = bool(p_spec["shared_domain"])

            def _filter_slot(
                s_name: str,
                d_name: str,
                *,
                s: str = suite,
                q: str = qtype,
                spf: str = sprefix,
            ) -> list[E0EvaluatedSlotRecord]:
                return [
                    r
                    for r in slot_records
                    if r.split == "dev_eval"
                    and r.suite == s
                    and r.query_type == q
                    and (not spf or r.stratum.startswith(spf))
                    and r.slot_name == s_name
                    and r.decoder_name == d_name
                ]

            recs_r1 = _filter_slot(r1_name, dec)
            recs_r2 = _filter_slot(r2_name, dec)
            dom1 = recs_r1[0].candidate_labels if recs_r1 else VERIFIED_POOLS["landmarks_16"]
            dom2 = recs_r2[0].candidate_labels if recs_r2 else VERIFIED_POOLS["landmarks_16"]

            m1 = compute_role_slot_metrics(recs_r1, domain_labels=dom1)
            m2 = compute_role_slot_metrics(recs_r2, domain_labels=dom2)
            pm = compute_simultaneous_pair_metrics(recs_r1, recs_r2)

            role_sel_details: dict[str, Any] = {}
            worst_perm_p = 0.0
            for r_name, recs_real, m_real, dom_lbls in (
                (r1_name, recs_r1, m1, dom1),
                (r2_name, recs_r2, m2, dom2),
            ):
                chance_rate = 1.0 / len(dom_lbls)
                abl_real_rows = [r for r in recs_real if r.is_clue_ablated]
                null_candidates: list[tuple[str, float, list[E0EvaluatedSlotRecord]]] = [
                    ("clue_ablated", float(m_real["ablated_unconditional_bal_acc"]), abl_real_rows)
                ]
                for null_dec in matched_nulls_by_decoder[dec]:
                    n_recs = [r for r in _filter_slot(r_name, null_dec) if not r.is_clue_ablated]
                    if n_recs:
                        nm_acc = _unconditional_bal_acc_from_slot_rows(n_recs)
                        null_candidates.append((null_dec, nm_acc, n_recs))

                strongest_null_name, strongest_null_acc, strongest_null_rows = max(
                    null_candidates, key=lambda t: t[1]
                )

                real_clean_by_w: dict[str, list[E0EvaluatedSlotRecord]] = defaultdict(list)
                for r in recs_real:
                    if not r.is_clue_ablated:
                        real_clean_by_w[r.world_id].append(r)

                null_by_w: dict[str, list[E0EvaluatedSlotRecord]] = defaultdict(list)
                for r in strongest_null_rows:
                    null_by_w[r.world_id].append(r)

                world_diff_means: dict[str, float] = {}
                for wid in sorted(real_clean_by_w.keys()):
                    r_w = real_clean_by_w[wid]
                    n_w = null_by_w.get(wid, [])
                    world_diff_means[wid] = _unconditional_bal_acc_from_slot_rows(r_w) - (
                        _unconditional_bal_acc_from_slot_rows(n_w) if n_w else 0.0
                    )

                sel_ci = fast_world_paired_bal_acc_diff_ci(
                    real_clean_by_w,
                    null_by_w,
                    n_boot=n_boot,
                    seed=41,
                )
                uncond_ci = fast_world_cluster_bal_acc_ci(
                    real_clean_by_w,
                    gold_fn=lambda r: r.gold_label,
                    hit_fn=lambda r: bool(r.is_correct_all_assigned),
                    n_boot=n_boot,
                    seed=43,
                )
                perm_p = world_paired_permutation_p(world_diff_means, n_perm=n_boot, seed=47, two_sided=True)
                worst_perm_p = max(worst_perm_p, perm_p)
                role_sel_details[r_name] = {
                    "strongest_null_name": strongest_null_name,
                    "strongest_null_bal_acc": strongest_null_acc,
                    "selectivity": sel_ci,
                    "unconditional_bal_acc_ci": uncond_ci,
                    "raw_perm_p": perm_p,
                    "chance_rate": chance_rate,
                }

            raw_p_vals.append(worst_perm_p)
            pair_entries.append(
                {
                    "pair_id": pid,
                    "suite": suite,
                    "query_type": qtype,
                    "shared_domain": is_shared,
                    "role_1": r1_name,
                    "role_2": r2_name,
                    "metrics_1": m1,
                    "metrics_2": m2,
                    "pair_metrics": pm,
                    "selectivity_by_role": role_sel_details,
                    "raw_pair_p": worst_perm_p,
                }
            )

        holm_ps = holm_bonferroni_adjust(raw_p_vals)
        dec_lp = lp_by_decoder[dec]

        for entry, h_p in zip(pair_entries, holm_ps, strict=True):
            entry["holm_adjusted_p"] = h_p
            s_entry = entry["suite"]
            comp = competence_by_sq.get(
                f"{s_entry}:{entry['query_type']}", {"point": 0.0, "ci_low": 0.0}
            )
            same_suite_comp_ok = (
                float(comp["point"]) >= float(th["min_competence_bal_acc"])
                and float(comp["ci_low"]) >= float(th["min_competence_ci_low"])
            )

            if s_entry == "S1":
                suite_abl_med = float(dec_lp["ablated_s1_3hop_step2_median_r_min"])
                suite_lp_scope = "ablated_s1_3hop_step2_edge"
            elif s_entry == "S2":
                suite_abl_med = float(dec_lp["ablated_s2_dest_eq_median_r_min"])
                suite_lp_scope = "ablated_s2_dest_eq"
            else:
                suite_abl_med = float(dec_lp["ablated_s3_item_eq_median_r_min"])
                suite_lp_scope = "ablated_s3_item_eq"

            suite_lp_ok = math.isfinite(suite_abl_med) and (suite_abl_med <= lp_cutoff)
            entry["suite_ablated_lp_scope_id"] = suite_lp_scope
            entry["suite_ablated_lp_median_r_min"] = suite_abl_med
            entry["suite_ablated_lp_ok"] = suite_lp_ok

            m1, m2 = entry["metrics_1"], entry["metrics_2"]
            pm = entry["pair_metrics"]
            sel1 = entry["selectivity_by_role"][entry["role_1"]]
            sel2 = entry["selectivity_by_role"][entry["role_2"]]
            log_k = math.log(16.0)

            obs_ok = (
                float(m1["conditional_bal_acc"]) >= float(th["min_conditional_role_bal_acc"])
                and float(m2["conditional_bal_acc"]) >= float(th["min_conditional_role_bal_acc"])
                and int(m1["missing_covered_classes_count"]) == 0
                and int(m2["missing_covered_classes_count"]) == 0
                and float(m1["coverage_c"]) >= float(th["min_marginal_coverage"])
                and float(m2["coverage_c"]) >= float(th["min_marginal_coverage"])
                and float(pm["joint_pair_coverage"]) >= float(th["min_joint_pair_coverage"])
                and float(m1["unconditional_bal_acc"]) >= float(th["min_unconditional_role_bal_acc"])
                and float(m2["unconditional_bal_acc"]) >= float(th["min_unconditional_role_bal_acc"])
                and float(sel1["unconditional_bal_acc_ci"]["ci_low"]) >= float(th["min_unconditional_ci_low"])
                and float(sel2["unconditional_bal_acc_ci"]["ci_low"]) >= float(th["min_unconditional_ci_low"])
            )
            if entry["shared_domain"]:
                obs_ok = obs_ok and (
                    float(pm["divergent_pair_conditional_acc"]) >= float(th["min_shared_divergent_cond_acc"])
                    and float(pm["divergent_pair_unconditional_acc"]) > float(th["min_shared_divergent_uncond_acc"])
                )

            sel_ok = (
                h_p < float(th["holm_alpha"])
                and float(sel1["selectivity"]["ci_low"]) > float(th["min_selectivity_ci_low"])
                and float(sel2["selectivity"]["ci_low"]) > float(th["min_selectivity_ci_low"])
                and float(m1["ablated_unconditional_bal_acc"])
                <= float(sel1["chance_rate"]) + float(th["max_ablated_chance_margin"])
                and float(m2["ablated_unconditional_bal_acc"])
                <= float(sel2["chance_rate"]) + float(th["max_ablated_chance_margin"])
            )
            cal_ok = (
                float(m1["nll_clean"]) < log_k
                and float(m2["nll_clean"]) < log_k
                and float(m1["brier_clean"]) <= float(m1["brier_uncalibrated_t1"]) + 1e-4
                and float(m2["brier_clean"]) <= float(m2["brier_uncalibrated_t1"]) + 1e-4
                and suite_lp_ok
            )

            entry["same_suite_competence_ok"] = same_suite_comp_ok
            entry["observability_ok"] = obs_ok
            entry["selectivity_ok"] = sel_ok
            entry["calibration_lp_ok"] = cal_ok
            entry["pair_qualified"] = bool(same_suite_comp_ok and obs_ok and sel_ok and cal_ok)

        pair_evaluations[dec] = {
            "pairs": pair_entries,
            "qualified_pair_ids": [e["pair_id"] for e in pair_entries if e["pair_qualified"]],
            "qualified_suites": sorted({e["suite"] for e in pair_entries if e["pair_qualified"]}),
        }

    # 5. Compute suite sets `(I_ok, K, J_zero, J_probe, J, P, C)` and apply 7-row precedence table (`v5` §4.2.3)
    primary_sq_map = {
        "S1": "S1:query_final",
        "S2": "S2:query_agreement",
        "S3": "S3:query_pair_agree",
    }
    k_suites = {
        s_name
        for s_name, sq_key in primary_sq_map.items()
        if float(competence_by_sq.get(sq_key, {}).get("point", 0.0)) >= float(th["min_competence_bal_acc"])
        and float(competence_by_sq.get(sq_key, {}).get("ci_low", 0.0)) >= float(th["min_competence_ci_low"])
    }
    max_comp_point = max(
        (float(competence_by_sq.get(sq_key, {}).get("point", 0.0)) for sq_key in primary_sq_map.values()),
        default=0.0,
    )

    j_zero_suites = set(pair_evaluations["jpp_temp"]["qualified_suites"])
    j_probe_suites = set(pair_evaluations["jpp_slot_linear_probe"]["qualified_suites"])
    j_suites = j_zero_suites | j_probe_suites
    p_suites = set(pair_evaluations["full_residual_linear_probe"]["qualified_suites"])
    c_suites = {
        s_name
        for s_name in ("S1", "S2")
        if bool(swap_summary["c6_by_suite"][s_name]["passed"])
    }

    overall_verdict, matched_row, advancing_suites, competence_zone = classify_gate_g0_sets(
        i_ok=i_ok,
        k_suites=k_suites,
        j_zero_suites=j_zero_suites,
        j_probe_suites=j_probe_suites,
        p_suites=p_suites,
        c_suites=c_suites,
        max_comp_point=max_comp_point,
        marginal_floor=float(th["marginal_competence_floor"]),
        competence_cutoff=float(th["min_competence_bal_acc"]),
    )

    spec_by_suite = {sp["suite"]: sp for sp in PRIMARY_ROLE_PAIRS}
    qualified_attribution: list[dict[str, Any]] = []
    for s_name in sorted(j_suites | p_suites):
        sp = spec_by_suite[s_name]
        qual_jpp_decs = [
            d_n
            for d_n in ("jpp_temp", "jpp_slot_linear_probe")
            if s_name in pair_evaluations[d_n]["qualified_suites"]
        ]
        qualified_attribution.append(
            {
                "suite": s_name,
                "qualifying_jpp_decoders": qual_jpp_decs,
                "is_zero_param_jpp_qualified": s_name in j_zero_suites,
                "is_trained_jpp_probe_qualified": s_name in j_probe_suites,
                "is_residual_probe_qualified": s_name in p_suites,
                "readout_pair_id": sp["pair_id"],
                "readout_query_type": sp["query_type"],
                "causal_cohort_endpoint": sp["causal_cohort_endpoint"],
                "causal_c6_passed": s_name in c_suites,
            }
        )

    s3_readout_note = (
        "S3 passed J++ readout qualification (Pair_3_S3_role_bound_items); E0 registers no S3 causal swap cohort."
        if "S3" in j_suites
        else None
    )
    s2_closure_status = (
        "SIMULTANEOUS_JPP_QUALIFIED"
        if "S2" in j_zero_suites
        else (
            "JPP_SLOT_PROBE_QUALIFIED"
            if "S2" in j_probe_suites
            else (
                "PROBE_QUALIFIED_JPP_UNRESOLVED"
                if "S2" in p_suites
                else "CLOSURE_UNRESOLVED_AT_E0"
            )
        )
    )

    return {
        "overall_gate_g0_verdict": overall_verdict,
        "matched_precedence_row": matched_row,
        "advancing_suites": advancing_suites,
        "competence_zone": competence_zone,
        "s2_closure_status": s2_closure_status,
        "s3_readout_note": s3_readout_note,
        "g0_c1_passed": i_ok,
        "g0_c6_passed_suites": sorted(c_suites),
        "g0_c6_overall_passed": len(c_suites) >= 1,
        "suite_sets": {
            "I_ok": i_ok,
            "K": sorted(k_suites),
            "J_zero": sorted(j_zero_suites),
            "J_probe": sorted(j_probe_suites),
            "J": sorted(j_suites),
            "P": sorted(p_suites),
            "C": sorted(c_suites),
            "J_inter_C": sorted(j_suites & c_suites),
        },
        "qualified_suite_attribution": qualified_attribution,
        "custody_errors": list(custody_errors),
        "population_integrity_errors": integrity_errors,
        "competence_by_suite_query": competence_by_sq,
        "pair_evaluations_by_decoder": pair_evaluations,
        "lp_diagnostics_by_decoder": lp_by_decoder,
        "swap_summary": swap_summary,
    }
