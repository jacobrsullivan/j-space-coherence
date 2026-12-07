"""Candidate-domain readout extraction, BPE contextual checks, OOF calibration, and behavioral decoding.

Implements Proposal §4.2 and `BL-003` / `BL-004` / `BL-031` / `BL-033`:
- Extracts compact `SlotReadoutRecord`s containing exact unmasked candidate logits, full-vocab
  and semantic-filtered `logsumexp` normalizers, and top-`k` raw/semantic token IDs without
  ever serializing dense 248k-float vocabulary tensors.
- Extracts batched greedy full-vocab/semantic top-1 predictions alongside candidate-constrained
  predictions (`extract_batched_behavioral_predictions`, `BL-033`).
- Fits `world_id`-grouped `K`-fold out-of-fold `(temperature, tau)` calibrations for zero-parameter
  lenses (`fit_zero_param_lens_oof`, `BL-031`) while fitting full-`dev_fit` `(T_full, tau_full)`
  strictly for held-out `dev_eval` inference.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch as t
from jlens.protocol import LensModel
from lens_evals.eval_utils import single_token_ids, surface_forms
from workspace_lens.lenses.base_lens import BaseLens

from jspace.schemas import (
    MAX_SERIALIZED_CANDIDATES,
    CandidateDomainSpec,
    SchemaValidationError,
    SlotReadoutRecord,
)


class PromptWhitespaceError(ValueError):
    """Raised when a project-generated synthetic prompt ends with trailing whitespace."""


class BatchedBehavioralPredictions(NamedTuple):
    """Greedy full-vocab/semantic top-1 and candidate-constrained predictions (`BL-033`)."""

    cand_logits_MK: np.ndarray
    lse_full_M: np.ndarray
    lse_sem_M: np.ndarray
    sem_mass_M: np.ndarray
    top1_full_ids: list[int]
    top1_full_strs: list[str]
    top1_sem_ids: list[int]
    top1_sem_strs: list[str]
    is_greedy_in_domain_M: list[bool]
    greedy_matched_labels_M: list[str]
    constrained_pred_labels_M: list[str]


class ZeroParamLensOOFResult(NamedTuple):
    """Out-of-fold `dev_fit` probabilities/thresholds and full-`dev_fit` `(T_full, tau_full)` (`BL-031`)."""

    oof_probs_NK: np.ndarray
    oof_temperatures_N: np.ndarray
    oof_taus_N: np.ndarray
    oof_is_covered_N: np.ndarray
    full_temperature: float
    full_tau: float


def assert_no_trailing_whitespace(prompt: str) -> None:
    """Guard synthetic prompt templates against trailing-space BPE token splitting."""
    if not prompt or prompt[-1].isspace():
        raise PromptWhitespaceError(
            f"Synthetic prompt ends with trailing whitespace ({prompt[-10:]!r}); "
            "trailing spaces block leading-space BPE answer tokens."
        )


def verify_contextual_domain_tokens(
    tokenizer: Any,
    slot_name: str,
    labels: Sequence[str],
    *,
    prompt_prefix: str | None = None,
    forbid_trailing_whitespace: bool = True,
) -> CandidateDomainSpec:
    """Build a `CandidateDomainSpec` verifying every label has >=1 single-token BPE surface.

    When `prompt_prefix` is supplied and `forbid_trailing_whitespace=True`, also verifies that
    `prompt_prefix` has no trailing whitespace and that `prompt_prefix + " " + label` appends
    exactly one token beyond `prompt_prefix`.
    """
    if len(labels) > MAX_SERIALIZED_CANDIDATES:
        raise SchemaValidationError(
            f"slot {slot_name!r} has {len(labels)} labels > MAX_SERIALIZED_CANDIDATES={MAX_SERIALIZED_CANDIDATES}"
        )
    if prompt_prefix is not None and forbid_trailing_whitespace:
        assert_no_trailing_whitespace(prompt_prefix)

    prefix_ids: list[int] | None = None
    if prompt_prefix is not None:
        prefix_ids = list(tokenizer(prompt_prefix, add_special_tokens=False).input_ids)

    label_map: dict[str, tuple[int, ...]] = {}
    for label in labels:
        stripped = label.strip()
        if not stripped:
            raise SchemaValidationError(f"slot {slot_name!r} contains empty/whitespace label {label!r}")
        ids = single_token_ids(tokenizer, surface_forms(stripped))
        if not ids:
            raise SchemaValidationError(
                f"slot {slot_name!r} label {stripped!r} has no single-token BPE surface"
            )
        if prefix_ids is not None:
            combined_ids = list(
                tokenizer(f"{prompt_prefix} {stripped}", add_special_tokens=False).input_ids
            )
            if len(combined_ids) != len(prefix_ids) + 1 or combined_ids[: len(prefix_ids)] != prefix_ids:
                raise SchemaValidationError(
                    f"slot {slot_name!r} label {stripped!r} splits or merges across prompt boundary "
                    f"(prefix={len(prefix_ids)} toks, combined={len(combined_ids)} toks)"
                )
        label_map[stripped] = tuple(ids)

    return CandidateDomainSpec(
        slot_name=slot_name,
        labels=tuple(lbl.strip() for lbl in labels),
        label_token_ids=label_map,
    )


@t.no_grad()
def extract_slot_readout_from_logits(
    logits_V: t.Tensor,
    domain: CandidateDomainSpec,
    *,
    trial_id: str,
    lens_name: str,
    layer: int,
    token_position: int,
    non_semantic_mask_Bool_V: t.Tensor | None = None,
    top_k: int = 20,
    temperature: float = 1.0,
    coverage_logit_margin_threshold: float | None = None,
) -> SlotReadoutRecord:
    """Extract a compact `SlotReadoutRecord` from a 1D `[vocab_size]` FP32 logit vector (`BL-004`)."""
    if logits_V.ndim != 1:
        raise ValueError(f"Expected 1D logits_V [vocab_size], got shape {tuple(logits_V.shape)}")
    if temperature <= 0.0:
        raise SchemaValidationError(f"temperature must be > 0, got {temperature}")

    vec_f32 = logits_V.detach().float().cpu()
    vocab_size = int(vec_f32.shape[0])
    k_eff = min(int(top_k), vocab_size)

    lse_full = float(t.logsumexp(vec_f32, dim=0).item())
    raw_topk = vec_f32.topk(k_eff)

    if non_semantic_mask_Bool_V is not None:
        sem_logits = vec_f32.masked_fill(non_semantic_mask_Bool_V.cpu(), float("-inf"))
    else:
        sem_logits = vec_f32
    lse_sem = float(t.logsumexp(sem_logits, dim=0).item())
    sem_topk = sem_logits.topk(k_eff)

    cand_logits: list[float] = []
    for label in domain.labels:
        surf_ids = list(domain.label_token_ids[label])
        label_logit = float(t.logsumexp(vec_f32[surf_ids], dim=0).item())
        cand_logits.append(label_logit)

    scaled_cand = t.tensor(cand_logits, dtype=t.float64) / float(temperature)
    cand_probs = t.softmax(scaled_cand, dim=0).tolist()

    cand_lse = float(t.logsumexp(t.tensor(cand_logits, dtype=t.float64), dim=0).item())
    domain_mass_sem = float(min(1.0, math.exp(cand_lse - lse_sem))) if math.isfinite(lse_sem) else 0.0
    if coverage_logit_margin_threshold is not None:
        best_cand = max(cand_logits)
        best_overall_sem = float(sem_topk.values[0].item())
        coverage = 1.0 if (best_cand - best_overall_sem) >= coverage_logit_margin_threshold else 0.0
    else:
        coverage = domain_mass_sem

    return SlotReadoutRecord(
        trial_id=trial_id,
        slot_name=domain.slot_name,
        lens_name=lens_name,
        layer=int(layer),
        token_position=int(token_position),
        candidate_labels=domain.labels,
        candidate_logits=tuple(cand_logits),
        candidate_probs_domain=tuple(float(p) for p in cand_probs),
        logsumexp_full_vocab=lse_full,
        logsumexp_semantic_vocab=lse_sem,
        top_k_raw_ids=tuple(int(i) for i in raw_topk.indices.tolist()),
        top_k_raw_logits=tuple(float(v) for v in raw_topk.values.tolist()),
        top_k_semantic_ids=tuple(int(i) for i in sem_topk.indices.tolist()),
        top_k_semantic_logits=tuple(float(v) for v in sem_topk.values.tolist()),
        temperature=float(temperature),
        coverage=float(max(0.0, min(1.0, coverage))),
    )


@t.no_grad()
def readout_residual_slot(
    model: LensModel,
    lens: BaseLens,
    residual_N: t.Tensor,
    *,
    domain: CandidateDomainSpec,
    trial_id: str,
    lens_name: str,
    layer: int,
    token_position: int,
    non_semantic_mask_Bool_V: t.Tensor | None = None,
    top_k: int = 20,
    temperature: float = 1.0,
) -> SlotReadoutRecord:
    """Transport `residual_N` (`[d_model]`) through `lens` at `layer`, unembed, and extract compact record."""
    transported_1F = lens.transport(residual_N.float()[None, :], layer)
    logits_V = model.unembed(transported_1F)[0].float()
    return extract_slot_readout_from_logits(
        logits_V,
        domain,
        trial_id=trial_id,
        lens_name=lens_name,
        layer=layer,
        token_position=token_position,
        non_semantic_mask_Bool_V=non_semantic_mask_Bool_V,
        top_k=top_k,
        temperature=temperature,
    )


def recover_full_vocab_candidate_probs(record: SlotReadoutRecord) -> dict[str, float]:
    """Recover exact full-vocabulary probabilities `exp(logit_c - lse_full)` without storing 248k logits."""
    return {
        label: float(math.exp(logit - record.logsumexp_full_vocab))
        for label, logit in zip(record.candidate_labels, record.candidate_logits, strict=True)
    }


def recover_semantic_vocab_candidate_probs(record: SlotReadoutRecord) -> dict[str, float]:
    """Recover exact semantic-filtered probabilities `exp(logit_c - lse_sem)`."""
    return {
        label: float(math.exp(logit - record.logsumexp_semantic_vocab))
        for label, logit in zip(record.candidate_labels, record.candidate_logits, strict=True)
    }


# ---------------------------------------------------------------------------
# Phase P1 batched multi-site lens extraction, OOF calibration & behavioral decoding (`BL-031`, `BL-033`)
# ---------------------------------------------------------------------------


def build_orthogonal_random_bases(
    d_model: int,
    layers: Sequence[int],
    *,
    seed: int = 0,
) -> dict[int, t.Tensor]:
    """Build deterministic Haar-orthogonal `[d_model, d_model]` FP32 matrices per layer."""
    gen = t.Generator(device="cpu").manual_seed(int(seed))
    out: dict[int, t.Tensor] = {}
    for layer in sorted(int(x) for x in layers):
        raw = t.randn(d_model, d_model, generator=gen, dtype=t.float32)
        q, r = t.linalg.qr(raw)
        diag_sign = t.diagonal(r).sign()
        diag_sign = t.where(diag_sign == 0, t.ones_like(diag_sign), diag_sign)
        out[layer] = q * diag_sign.unsqueeze(0)
    return out


@t.no_grad()
def compute_batched_lens_logits(
    model: LensModel,
    residual_MN: t.Tensor,
    *,
    lens_mode: str,
    layer: int,
    jpp_lens: BaseLens | None = None,
    random_orth_by_layer: Mapping[int, t.Tensor] | None = None,
    normalize_unembed_rows: bool = False,
) -> t.Tensor:
    """Project `[M, d_model]` residuals at `layer` to `[M, vocab_size]` FP32 logits."""
    if lens_mode == "jpp":
        if jpp_lens is None:
            raise ValueError("jpp_lens required when lens_mode=jpp")
        mapped_MF = jpp_lens.transport(residual_MN.float(), layer)
    elif lens_mode == "logit":
        mapped_MF = residual_MN
    elif lens_mode == "random_subspace":
        if random_orth_by_layer is None or layer not in random_orth_by_layer:
            raise ValueError(f"Missing random orthogonal matrix for layer {layer}")
        q_NN = random_orth_by_layer[layer].to(residual_MN.device)
        mapped_MF = (residual_MN.float() @ q_NN.T).to(residual_MN.dtype)
    else:
        raise ValueError(f"Unknown lens_mode={lens_mode!r}")

    logits_MV = model.unembed(mapped_MF).float()
    if normalize_unembed_rows:
        w_u = getattr(model, "unembed_weight", None)
        if w_u is None:
            w_u = getattr(getattr(model, "_lm_head", None), "weight", None)
        if w_u is not None:
            norms = w_u.detach().float().norm(dim=-1).clamp_min(1e-8).to(logits_MV.device)
            logits_MV = logits_MV / norms.unsqueeze(0)
    return logits_MV


@t.no_grad()
def forward_final_position_logits(model: LensModel, input_ids_BS: t.Tensor) -> t.Tensor:
    """Run `model.forward(input_ids_BS)` and project only the final post-norm position `[B, -1, :]`
    through `_lm_head` (+ optional `_logit_softcap`) to `[B, vocab_size]` FP32 logits."""
    out = model.forward(input_ids_BS)
    if t.is_tensor(out):
        if out.ndim == 3:
            return out[:, -1, :].float()
        raise ValueError(f"Unexpected tensor output shape from model.forward: {tuple(out.shape)}")
    last_hidden_BSN = out.last_hidden_state
    normed_BN = last_hidden_BSN[:, -1, :]
    lm_head = getattr(model, "_lm_head", None)
    if lm_head is None:
        return model.unembed(normed_BN).float()
    target_device = lm_head.weight.device
    target_dtype = lm_head.weight.dtype
    logits_BV = lm_head(normed_BN.to(target_dtype).to(target_device))
    softcap = getattr(model, "_logit_softcap", None)
    if softcap is not None:
        logits_BV = softcap * t.tanh(logits_BV / softcap)
    return logits_BV.float()


@t.no_grad()
def extract_batched_candidate_stats(
    logits_MV: t.Tensor,
    domain: CandidateDomainSpec,
    *,
    non_semantic_mask_Bool_V: t.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized extraction of `(cand_logits_MK, lse_full_M, lse_sem_M, sem_mass_M)`."""
    if logits_MV.ndim != 2:
        raise ValueError(f"Expected 2D [M, V] logits, got {tuple(logits_MV.shape)}")
    vec_MV = logits_MV.detach().float()
    lse_full = t.logsumexp(vec_MV, dim=-1)

    if non_semantic_mask_Bool_V is not None:
        mask_dev = non_semantic_mask_Bool_V.to(vec_MV.device)
        sem_MV = vec_MV.masked_fill(mask_dev.unsqueeze(0), float("-inf"))
    else:
        sem_MV = vec_MV
    lse_sem = t.logsumexp(sem_MV, dim=-1)

    cand_cols: list[t.Tensor] = []
    for label in domain.labels:
        surf_ids = list(domain.label_token_ids[label])
        sub = vec_MV[:, surf_ids]
        cand_cols.append(t.logsumexp(sub, dim=-1))
    cand_MK = t.stack(cand_cols, dim=-1)
    cand_lse = t.logsumexp(cand_MK, dim=-1)
    sem_mass = t.clamp(t.exp(cand_lse - lse_sem), min=0.0, max=1.0)
    sem_mass = t.where(t.isfinite(lse_sem), sem_mass, t.zeros_like(sem_mass))

    return (
        cand_MK.cpu().numpy().astype(np.float32),
        lse_full.cpu().numpy().astype(np.float32),
        lse_sem.cpu().numpy().astype(np.float32),
        sem_mass.cpu().numpy().astype(np.float32),
    )


@t.no_grad()
def extract_batched_behavioral_predictions(
    logits_MV: t.Tensor,
    domain: CandidateDomainSpec,
    tokenizer: Any,
    *,
    non_semantic_mask_Bool_V: t.Tensor | None = None,
) -> BatchedBehavioralPredictions:
    """Extract greedy full-vocab/semantic top-1 tokens and candidate-constrained predictions (`BL-033`).

    `greedy_matched_labels_M[i]` equals the matched candidate label if `top1_sem_ids[i]` belongs
    to `domain.label_token_ids[lbl]`, otherwise the decoded out-of-domain semantic token string
    `top1_sem_strs[i]` (so an out-of-domain greedy token such as `"Unknown"` never masquerades as
    a candidate-domain hit).
    """
    if logits_MV.ndim != 2:
        raise ValueError(f"Expected 2D [M, V] logits, got {tuple(logits_MV.shape)}")
    vec_MV = logits_MV.detach().float()
    lse_full = t.logsumexp(vec_MV, dim=-1)
    top1_full_ids = [int(x) for x in vec_MV.argmax(dim=-1).cpu().tolist()]

    if non_semantic_mask_Bool_V is not None:
        mask_dev = non_semantic_mask_Bool_V.to(vec_MV.device)
        sem_MV = vec_MV.masked_fill(mask_dev.unsqueeze(0), float("-inf"))
    else:
        sem_MV = vec_MV
    lse_sem = t.logsumexp(sem_MV, dim=-1)
    top1_sem_ids = [int(x) for x in sem_MV.argmax(dim=-1).cpu().tolist()]

    cand_cols: list[t.Tensor] = []
    tok_to_label: dict[int, str] = {}
    for label in domain.labels:
        surf_ids = list(domain.label_token_ids[label])
        for tid in surf_ids:
            tok_to_label.setdefault(int(tid), label)
        cand_cols.append(t.logsumexp(vec_MV[:, surf_ids], dim=-1))
    cand_MK = t.stack(cand_cols, dim=-1)
    cand_lse = t.logsumexp(cand_MK, dim=-1)
    sem_mass = t.clamp(t.exp(cand_lse - lse_sem), min=0.0, max=1.0)
    sem_mass = t.where(t.isfinite(lse_sem), sem_mass, t.zeros_like(sem_mass))

    cand_np = cand_MK.cpu().numpy().astype(np.float32)
    constrained_idx = np.argmax(cand_np, axis=-1)

    top1_full_strs = [str(tokenizer.decode([tid])) for tid in top1_full_ids]
    top1_sem_strs = [str(tokenizer.decode([tid])) for tid in top1_sem_ids]
    is_in_dom: list[bool] = []
    greedy_labels: list[str] = []
    constrained_labels: list[str] = []

    for idx_m, sem_id in enumerate(top1_sem_ids):
        in_d = sem_id in tok_to_label
        is_in_dom.append(in_d)
        greedy_labels.append(tok_to_label[sem_id] if in_d else top1_sem_strs[idx_m])
        constrained_labels.append(domain.labels[int(constrained_idx[idx_m])])

    return BatchedBehavioralPredictions(
        cand_logits_MK=cand_np,
        lse_full_M=lse_full.cpu().numpy().astype(np.float32),
        lse_sem_M=lse_sem.cpu().numpy().astype(np.float32),
        sem_mass_M=sem_mass.cpu().numpy().astype(np.float32),
        top1_full_ids=top1_full_ids,
        top1_full_strs=top1_full_strs,
        top1_sem_ids=top1_sem_ids,
        top1_sem_strs=top1_sem_strs,
        is_greedy_in_domain_M=is_in_dom,
        greedy_matched_labels_M=greedy_labels,
        constrained_pred_labels_M=constrained_labels,
    )


def softmax_with_temperature(logits_MK: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax over candidate logits with scalar `temperature > 0`."""
    if temperature <= 0.0:
        raise SchemaValidationError(f"temperature must be > 0, got {temperature}")
    arr = np.asarray(logits_MK, dtype=np.float64) / float(temperature)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    return (exp_v / np.sum(exp_v, axis=-1, keepdims=True)).astype(np.float64)


def fit_temperature_scaling(
    cand_logits_NK: np.ndarray,
    gold_indices_N: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Fit positive scalar temperature `T > 0` minimizing cross-entropy NLL on `dev_fit`."""
    from scipy.optimize import minimize_scalar

    logits = np.asarray(cand_logits_NK, dtype=np.float64)
    targets = np.asarray(gold_indices_N, dtype=np.int64)
    if logits.shape[0] == 0:
        return 1.0

    centered = logits - np.max(logits, axis=-1, keepdims=True)
    gold_centered = centered[np.arange(logits.shape[0]), targets]

    def _nll(temp: float) -> float:
        inv_t = 1.0 / float(temp)
        lse = np.log(np.sum(np.exp(centered * inv_t), axis=-1))
        return float(np.mean(lse - gold_centered * inv_t))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded", options={"xatol": 1e-3})
    best_t = float(res.x) if bool(getattr(res, "success", True)) else 1.0
    return float(np.clip(best_t, bounds[0], bounds[1]))


def select_youden_coverage_threshold(
    clean_scores: Sequence[float] | np.ndarray,
    ablated_scores: Sequence[float] | np.ndarray,
) -> float:
    """Select `tau in [0, 1]` on `dev_fit` maximizing `TPR_clean(tau) - FPR_ablated(tau)` (`BL-031`)."""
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


def fit_zero_param_lens_oof(
    cand_logits_NK: np.ndarray,
    sem_mass_N: np.ndarray,
    clean_mask_N: Sequence[bool] | np.ndarray,
    clean_or_all_gold_indices: Sequence[int] | np.ndarray,
    world_ids_N: Sequence[str],
    *,
    n_splits: int = 4,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> ZeroParamLensOOFResult:
    """Fit `world_id`-grouped out-of-fold `(T_fold, tau_fold)` on `dev_fit` plus `(T_full, tau_full)` (`BL-031`).

    `clean_or_all_gold_indices` may have length `sum(clean_mask_N)` (clean rows only) or length `N`
    (with arbitrary placeholders on ablated rows).
    """
    from sklearn.model_selection import GroupKFold

    logits = np.asarray(cand_logits_NK, dtype=np.float32)
    mass = np.clip(np.asarray(sem_mass_N, dtype=np.float32), 0.0, 1.0)
    c_mask = np.asarray(clean_mask_N, dtype=bool)
    n, k = logits.shape
    gold_in = np.asarray(clean_or_all_gold_indices, dtype=np.int64)

    y_full = np.full(n, -1, dtype=np.int64)
    if gold_in.shape[0] == int(np.sum(c_mask)):
        y_full[c_mask] = gold_in
    elif gold_in.shape[0] == n:
        y_full[c_mask] = gold_in[c_mask]
    else:
        raise ValueError(
            f"clean_or_all_gold_indices length {gold_in.shape[0]} matches neither n_clean={int(np.sum(c_mask))} nor N={n}"
        )

    t_full = fit_temperature_scaling(logits[c_mask], y_full[c_mask], bounds=bounds)
    tau_full = select_youden_coverage_threshold(mass[c_mask], mass[~c_mask])

    unique_worlds = set(world_ids_N)
    if n == 0 or len(unique_worlds) < 2 or int(n_splits) < 2:
        probs_all = softmax_with_temperature(logits, t_full).astype(np.float32)
        return ZeroParamLensOOFResult(
            oof_probs_NK=probs_all,
            oof_temperatures_N=np.full(n, t_full, dtype=np.float32),
            oof_taus_N=np.full(n, tau_full, dtype=np.float32),
            oof_is_covered_N=(mass >= tau_full),
            full_temperature=t_full,
            full_tau=tau_full,
        )

    eff_splits = min(int(n_splits), len(unique_worlds))
    gkf = GroupKFold(n_splits=max(2, eff_splits))
    groups = np.asarray(world_ids_N)

    oof_probs = np.full((n, k), 1.0 / max(1, k), dtype=np.float32)
    oof_temps = np.ones(n, dtype=np.float32)
    oof_taus = np.zeros(n, dtype=np.float32)

    dummy_y = np.zeros(n, dtype=np.int64)
    for tr_idx, va_idx in gkf.split(logits, dummy_y, groups):
        tr_clean = tr_idx[c_mask[tr_idx]]
        tr_abl = tr_idx[~c_mask[tr_idx]]
        t_fold = fit_temperature_scaling(logits[tr_clean], y_full[tr_clean], bounds=bounds)
        tau_fold = select_youden_coverage_threshold(mass[tr_clean], mass[tr_abl])
        oof_probs[va_idx] = softmax_with_temperature(logits[va_idx], t_fold).astype(np.float32)
        oof_temps[va_idx] = float(t_fold)
        oof_taus[va_idx] = float(tau_fold)

    oof_cov = mass >= oof_taus
    return ZeroParamLensOOFResult(
        oof_probs_NK=oof_probs,
        oof_temperatures_N=oof_temps,
        oof_taus_N=oof_taus,
        oof_is_covered_N=oof_cov,
        full_temperature=t_full,
        full_tau=tau_full,
    )
