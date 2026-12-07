"""Residual-stream interventions with explicit operator identity, batched per-example edits,
and conditioning diagnostics.

Implements `WS3` & `WS1b.6` (`BL-019`, `BL-033`):
- `IdentityNoopIntervention` (`operator_name="identity_noop"`): explicit no-op forward hook.
- `CoordinateInterchange` (`operator_name="jspace_interpolated_swap"`, `parameter_name="alpha"`):
    h' = h + alpha * V @ (sigma(c) - c),   where c = pinv(V) @ h.
  Supports both `[d_model, K]` shared bases and `[B, d_model, K]` per-example batched bases plus
  optional `per_example_positions`. Exact bit-identity (`h' == h`) at `alpha = 0.0`.
- `UpstreamScaledClampSwap` (`operator_name="upstream_scaled_clamp_swap"`, `parameter_name="scale"`).
- `SubspaceProjectorIntervention` (`operator_name="jspace_subspace_projector"`).
- `NormMatchedRandomIntervention` (`operator_name="jspace_norm_matched_random"`, `parameter_name="alpha"`):
    h' = h + alpha * target_norm_{b,p,l} * u_{b,p,l},   where ||u_{b,p,l}||_2 == 1.
  Supports both single-example and batched per-example unit directions, live target norms, and
  optional `per_example_positions`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch as t
from workspace_lens.interventions.base import Intervention
from workspace_lens.interventions.interventions import (
    NEAR_PARALLEL_ABS_COSINE,
    abs_cosine_between,
)


@dataclass(frozen=True)
class BasisDiagnostics:
    """Gram conditioning and pairwise cosine diagnostics for a `[d_model, K]` basis `V`."""

    rank: int
    sigma_min: float
    sigma_max: float
    condition_number: float
    max_abs_pairwise_cosine: float
    is_near_parallel: bool


def compute_basis_diagnostics(
    basis_NK: t.Tensor,
    *,
    near_parallel_threshold: float = NEAR_PARALLEL_ABS_COSINE,
) -> BasisDiagnostics:
    """Compute singular values, condition number, and max pairwise `|cos theta|` of `basis_NK`."""
    if basis_NK.ndim == 1:
        basis_NK = basis_NK[:, None]
    if basis_NK.ndim != 2 or basis_NK.shape[1] == 0:
        raise ValueError(f"basis_NK must have shape [d_model, K>=1], got {tuple(basis_NK.shape)}")

    mat = basis_NK.detach().float()
    svals = t.linalg.svdvals(mat)
    sigma_max = float(svals[0].item())
    sigma_min = float(svals[-1].item())
    cond = float(sigma_max / sigma_min) if sigma_min > 0.0 else float("inf")
    rank = int((svals > max(mat.shape) * sigma_max * 1e-7).sum().item())

    k = mat.shape[1]
    max_cos = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            cos_ij = abs_cosine_between(mat[:, i], mat[:, j])
            if cos_ij > max_cos:
                max_cos = cos_ij

    return BasisDiagnostics(
        rank=rank,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        condition_number=cond,
        max_abs_pairwise_cosine=max_cos,
        is_near_parallel=max_cos > near_parallel_threshold,
    )


def orthogonal_projector(basis_NK: t.Tensor) -> t.Tensor:
    """Orthogonal projector `P_S = V (V^T V)^+ V^T` onto `span(V)` in `float32`."""
    mat = basis_NK[:, None].float() if basis_NK.ndim == 1 else basis_NK.float()
    gram_KK = mat.T @ mat
    gram_pinv_KK = t.linalg.pinv(gram_KK)
    return mat @ gram_pinv_KK @ mat.T


class IdentityNoopIntervention(Intervention):
    """Explicit no-op intervention (`operator_name = "identity_noop"`) returning `h` untouched."""

    operator_name: str = "identity_noop"
    parameter_name: str = "noop"
    parameter_value: float = 0.0

    def edit(self, residual_BSN: t.Tensor, layer: int) -> t.Tensor:
        if layer not in self.layers:
            raise ValueError(f"no intervention configured for layer {layer}; layers={self.layers}")
        if residual_BSN.shape[-1] != self.d_model:
            raise ValueError(
                f"residual has d_model={residual_BSN.shape[-1]}, expected {self.d_model}"
            )
        return residual_BSN.clone()

    def _edit_selected(self, residual_BPN: t.Tensor, layer: int) -> t.Tensor:
        return residual_BPN


class CoordinateInterchange(Intervention):
    """Project interpolated coordinate interchange (`BL-019`, `BL-033`):

        h' = h + alpha * V @ (sigma(c) - c),   where c = pinv(V) @ h.

    Supports shared `[d_model, K]` or per-example batched `[B, d_model, K]` bases, plus optional
    `per_example_positions`. At `alpha == 0.0`, exact bit-level identity for any clean coordinates.
    """

    operator_name: str = "jspace_interpolated_swap"
    parameter_name: str = "alpha"

    def __init__(
        self,
        bases_by_layer: Mapping[int, t.Tensor],
        *,
        alpha: float = 1.0,
        permutation: Sequence[int] = (1, 0),
        token_positions: Sequence[int] | None = None,
        per_example_positions: Sequence[Sequence[int]] | None = None,
        near_parallel_threshold: float = NEAR_PARALLEL_ABS_COSINE,
    ) -> None:
        if not bases_by_layer:
            raise ValueError("bases_by_layer must be non-empty")
        if token_positions is not None and per_example_positions is not None:
            raise ValueError("Specify at most one of token_positions and per_example_positions")

        first = next(iter(bases_by_layer.values()))
        if first.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D [d_model, K] or 3D [B, d_model, K] basis, got shape {tuple(first.shape)}"
            )
        is_batched = first.ndim == 3
        batch_size = int(first.shape[0]) if is_batched else None
        d_model = int(first.shape[-2])
        k = int(first.shape[-1])
        if sorted(permutation) != list(range(k)):
            raise ValueError(f"permutation {permutation} is not a valid permutation of 0..{k - 1}")
        if per_example_positions is not None and is_batched and len(per_example_positions) != batch_size:
            raise ValueError(
                f"per_example_positions len={len(per_example_positions)} != basis batch_size={batch_size}"
            )

        self.alpha = float(alpha)
        self.parameter_value = self.alpha
        self.permutation = tuple(int(p) for p in permutation)
        self.is_batched = is_batched
        self.per_example_positions: tuple[tuple[int, ...], ...] | None = (
            tuple(tuple(int(p) for p in pos) for pos in per_example_positions)
            if per_example_positions is not None
            else None
        )
        self.bases_by_layer: dict[int, t.Tensor] = {}
        self.pinvs_by_layer: dict[int, t.Tensor] = {}
        self.diagnostics_by_layer: dict[int, BasisDiagnostics] = {}

        for layer, basis_raw in bases_by_layer.items():
            if is_batched:
                if basis_raw.shape != (batch_size, d_model, k):
                    raise ValueError(
                        f"layer {layer} batched basis shape {tuple(basis_raw.shape)} != {(batch_size, d_model, k)}"
                    )
                diags = [
                    compute_basis_diagnostics(
                        basis_raw[b_i], near_parallel_threshold=near_parallel_threshold
                    )
                    for b_i in range(int(batch_size))
                ]
                worst_diag = max(diags, key=lambda d: d.max_abs_pairwise_cosine)
                if any(d.is_near_parallel for d in diags):
                    raise ValueError(
                        f"layer {layer} batched basis has near-parallel item "
                        f"(|cos|={worst_diag.max_abs_pairwise_cosine:.6f} > {near_parallel_threshold})"
                    )
                mat_f32 = basis_raw.detach().float()
                self.bases_by_layer[int(layer)] = mat_f32
                self.pinvs_by_layer[int(layer)] = t.linalg.pinv(mat_f32)
                self.diagnostics_by_layer[int(layer)] = worst_diag
            else:
                if basis_raw.shape != (d_model, k):
                    raise ValueError(
                        f"layer {layer} basis shape {tuple(basis_raw.shape)} != {(d_model, k)}"
                    )
                diag = compute_basis_diagnostics(
                    basis_raw, near_parallel_threshold=near_parallel_threshold
                )
                if diag.is_near_parallel:
                    raise ValueError(
                        f"layer {layer} basis is near-parallel "
                        f"(|cos|={diag.max_abs_pairwise_cosine:.6f} > {near_parallel_threshold})"
                    )
                mat_f32 = basis_raw.detach().float()
                self.bases_by_layer[int(layer)] = mat_f32
                self.pinvs_by_layer[int(layer)] = t.linalg.pinv(mat_f32)
                self.diagnostics_by_layer[int(layer)] = diag

        super().__init__(
            layers=list(self.bases_by_layer.keys()),
            d_model=d_model,
            token_positions=token_positions,
        )

    def resolve_edited_positions(self, batch_idx: int, seq_len: int) -> list[int]:
        """Resolve non-negative edited token indices for `batch_idx` on sequence length `seq_len`."""
        if self.per_example_positions is not None:
            raw_pos = self.per_example_positions[batch_idx]
            return [p if p >= 0 else seq_len + p for p in raw_pos]
        if self.token_positions is not None:
            return [p if p >= 0 else seq_len + p for p in self.token_positions]
        return list(range(seq_len))

    def edit(self, residual_BSN: t.Tensor, layer: int) -> t.Tensor:
        if layer not in self.layers:
            raise ValueError(f"no vector for layer {layer}; layers={self.layers}")
        if residual_BSN.shape[-1] != self.d_model:
            raise ValueError(
                f"residual has d_model={residual_BSN.shape[-1]}, expected {self.d_model}"
            )
        if self.alpha == 0.0:
            return residual_BSN.clone()

        if self.per_example_positions is not None:
            bsz, seq_len, _ = residual_BSN.shape
            if len(self.per_example_positions) != bsz:
                raise ValueError(
                    f"per_example_positions len={len(self.per_example_positions)} != batch={bsz}"
                )
            orig_dtype = residual_BSN.dtype
            dev = residual_BSN.device
            out_BSN = residual_BSN.clone()
            bases_L = self.bases_by_layer[layer].to(dev)
            pinvs_L = self.pinvs_by_layer[layer].to(dev)
            perm_list = list(self.permutation)
            for b_i in range(bsz):
                idx = self.resolve_edited_positions(b_i, seq_len)
                if not idx:
                    continue
                h_PN = residual_BSN[b_i, idx, :].float()
                b_NK = bases_L[b_i] if self.is_batched else bases_L
                p_KN = pinvs_L[b_i] if self.is_batched else pinvs_L
                coords_PK = h_PN @ p_KN.T
                swapped_PK = coords_PK[..., perm_list]
                delta_PN = (swapped_PK - coords_PK) @ b_NK.T
                out_BSN[b_i, idx, :] = (h_PN + self.alpha * delta_PN).to(orig_dtype)
            return out_BSN

        return super().edit(residual_BSN, layer)

    def _edit_selected(self, residual_BPN: t.Tensor, layer: int) -> t.Tensor:
        orig_dtype = residual_BPN.dtype
        dev = residual_BPN.device
        h_f32 = residual_BPN.float()
        perm_list = list(self.permutation)
        if self.is_batched:
            basis_BNK = self.bases_by_layer[layer].to(dev)
            pinv_BKN = self.pinvs_by_layer[layer].to(dev)
            coords_BPK = t.einsum("bpn,bkn->bpk", h_f32, pinv_BKN)
            swapped_BPK = coords_BPK[..., perm_list]
            delta_BPN = t.einsum("bpk,bnk->bpn", swapped_BPK - coords_BPK, basis_BNK)
        else:
            basis_NK = self.bases_by_layer[layer].to(dev)
            pinv_KN = self.pinvs_by_layer[layer].to(dev)
            coords_BPK = h_f32 @ pinv_KN.T
            swapped_BPK = coords_BPK[..., perm_list]
            delta_BPN = (swapped_BPK - coords_BPK) @ basis_NK.T
        return (h_f32 + self.alpha * delta_BPN).to(orig_dtype)


class UpstreamScaledClampSwap(Intervention):
    """Explicit representation of upstream `SwapEvalRunner._swapped_coordinate_clamp` (`BL-019`)."""

    operator_name: str = "upstream_scaled_clamp_swap"
    parameter_name: str = "scale"

    def __init__(
        self,
        bases_by_layer: Mapping[int, t.Tensor],
        clean_residuals_by_layer: Mapping[int, t.Tensor],
        *,
        scale: float = 1.0,
        token_positions: Sequence[int] | None = None,
        near_parallel_threshold: float = NEAR_PARALLEL_ABS_COSINE,
    ) -> None:
        if not bases_by_layer:
            raise ValueError("bases_by_layer must be non-empty")
        first = next(iter(bases_by_layer.values()))
        if first.ndim != 2 or first.shape[1] != 2:
            raise ValueError(f"Expected [d_model, 2] basis, got {tuple(first.shape)}")
        d_model = first.shape[0]
        self.scale = float(scale)
        self.parameter_value = self.scale
        self.bases_by_layer: dict[int, t.Tensor] = {}
        self.pinvs_by_layer: dict[int, t.Tensor] = {}
        self.targets_by_layer: dict[int, t.Tensor] = {}

        for layer, basis_N2 in bases_by_layer.items():
            diag = compute_basis_diagnostics(
                basis_N2, near_parallel_threshold=near_parallel_threshold
            )
            if diag.is_near_parallel:
                raise ValueError(
                    f"layer {layer} basis is near-parallel "
                    f"(|cos|={diag.max_abs_pairwise_cosine:.6f} > {near_parallel_threshold})"
                )
            mat_f32 = basis_N2.detach().float()
            pinv_2N = t.linalg.pinv(mat_f32)
            clean_PN = clean_residuals_by_layer[layer].detach().float()
            clean_coords_P2 = clean_PN @ pinv_2N.T
            targets_P2 = t.stack(
                [self.scale * clean_coords_P2[..., 1], self.scale * clean_coords_P2[..., 0]],
                dim=-1,
            )
            self.bases_by_layer[int(layer)] = mat_f32
            self.pinvs_by_layer[int(layer)] = pinv_2N
            self.targets_by_layer[int(layer)] = targets_P2

        super().__init__(
            layers=list(self.bases_by_layer.keys()),
            d_model=d_model,
            token_positions=token_positions,
        )

    def _edit_selected(self, residual_BPN: t.Tensor, layer: int) -> t.Tensor:
        orig_dtype = residual_BPN.dtype
        dev = residual_BPN.device
        h_f32 = residual_BPN.float()
        basis_N2 = self.bases_by_layer[layer].to(dev)
        pinv_2N = self.pinvs_by_layer[layer].to(dev)
        targets_P2 = self.targets_by_layer[layer].to(dev)
        current_BP2 = h_f32 @ pinv_2N.T
        return (h_f32 + (targets_P2 - current_BP2) @ basis_N2.T).to(orig_dtype)


class SubspaceProjectorIntervention(Intervention):
    """Orthogonal subspace donor patch / clean-value clamp (`Proposal §7.4–7.5`)."""

    operator_name: str = "jspace_subspace_projector"
    parameter_name: str = "alpha"

    def __init__(
        self,
        bases_by_layer: Mapping[int, t.Tensor],
        target_residuals_by_layer: Mapping[int, t.Tensor],
        *,
        alpha: float = 1.0,
        token_positions: Sequence[int] | None = None,
        near_parallel_threshold: float = NEAR_PARALLEL_ABS_COSINE,
    ) -> None:
        if not bases_by_layer:
            raise ValueError("bases_by_layer must be non-empty")
        first = next(iter(bases_by_layer.values()))
        d_model = first.shape[0]
        self.alpha = float(alpha)
        self.parameter_value = self.alpha
        self.projectors_by_layer: dict[int, t.Tensor] = {}
        self.targets_by_layer: dict[int, t.Tensor] = {}
        self.diagnostics_by_layer: dict[int, BasisDiagnostics] = {}

        for layer, basis_NK in bases_by_layer.items():
            mat = basis_NK[:, None] if basis_NK.ndim == 1 else basis_NK
            diag = compute_basis_diagnostics(
                mat, near_parallel_threshold=near_parallel_threshold
            )
            if diag.is_near_parallel:
                raise ValueError(
                    f"layer {layer} subspace basis is near-parallel "
                    f"(|cos|={diag.max_abs_pairwise_cosine:.6f} > {near_parallel_threshold})"
                )
            self.projectors_by_layer[int(layer)] = orthogonal_projector(mat.detach().float())
            self.targets_by_layer[int(layer)] = target_residuals_by_layer[layer].detach().float()
            self.diagnostics_by_layer[int(layer)] = diag

        super().__init__(
            layers=list(self.projectors_by_layer.keys()),
            d_model=d_model,
            token_positions=token_positions,
        )

    def _edit_selected(self, residual_BPN: t.Tensor, layer: int) -> t.Tensor:
        if self.alpha == 0.0:
            return residual_BPN
        orig_dtype = residual_BPN.dtype
        dev = residual_BPN.device
        h_f32 = residual_BPN.float()
        proj_NN = self.projectors_by_layer[layer].to(dev)
        target_PN = self.targets_by_layer[layer].to(dev)
        diff_BPN = target_PN - h_f32
        return (h_f32 + self.alpha * (diff_BPN @ proj_NN.T)).to(orig_dtype)


class NormMatchedRandomIntervention(Intervention):
    """Exact L2-norm-matched random residual perturbation (`BL-033`, Proposal §5.4):

        h' = h + alpha * target_norm_{b,p,l} * u_{b,p,l},   where ||u_{b,p,l}||_2 == 1.

    Supports shared/single-example tensors or per-example sequences (`per_example_positions`)
    for batched swap passes driven by live per-hook `jpp_*_alpha2` trajectory norms.
    """

    operator_name: str = "jspace_norm_matched_random"
    parameter_name: str = "alpha"

    def __init__(
        self,
        unit_directions_by_layer: Mapping[int, t.Tensor | Sequence[t.Tensor]],
        target_norms_by_layer: Mapping[int, t.Tensor | float | Sequence[t.Tensor | float]],
        *,
        alpha: float = 1.0,
        token_positions: Sequence[int] | None = None,
        per_example_positions: Sequence[Sequence[int]] | None = None,
    ) -> None:
        if not unit_directions_by_layer:
            raise ValueError("unit_directions_by_layer must be non-empty")
        if token_positions is not None and per_example_positions is not None:
            raise ValueError("Specify at most one of token_positions and per_example_positions")

        layers = sorted(int(k) for k in unit_directions_by_layer)
        first_raw = unit_directions_by_layer[layers[0]]
        first_ten = first_raw[0] if isinstance(first_raw, (list, tuple)) else first_raw
        d_model = int(first_ten.shape[-1])
        super().__init__(layers=layers, d_model=d_model, token_positions=token_positions)
        self.alpha = float(alpha)
        self.parameter_value = float(alpha)
        self.per_example_positions: tuple[tuple[int, ...], ...] | None = (
            tuple(tuple(int(p) for p in pos) for pos in per_example_positions)
            if per_example_positions is not None
            else None
        )

        self.unit_dirs_by_layer: dict[int, t.Tensor | tuple[t.Tensor, ...]] = {}
        self.norms_by_layer: dict[int, t.Tensor | tuple[t.Tensor, ...]] = {}
        for layer in layers:
            raw_u = unit_directions_by_layer[layer]
            if isinstance(raw_u, (list, tuple)):
                u_list: list[t.Tensor] = []
                for u_item in raw_u:
                    u_f = u_item.detach().float()
                    if u_f.shape[-1] != d_model:
                        raise ValueError(f"layer {layer} unit_dir d_model={u_f.shape[-1]} != {d_model}")
                    u_list.append(u_f / u_f.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                self.unit_dirs_by_layer[layer] = tuple(u_list)
            else:
                u = raw_u.detach().float()
                if u.shape[-1] != d_model:
                    raise ValueError(f"layer {layer} unit_dir d_model={u.shape[-1]} != {d_model}")
                self.unit_dirs_by_layer[layer] = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)

            raw_n = target_norms_by_layer[layer]
            if isinstance(raw_n, (list, tuple)):
                n_list = [
                    t.tensor(float(x), dtype=t.float32)
                    if isinstance(x, (int, float))
                    else x.detach().float()
                    for x in raw_n
                ]
                self.norms_by_layer[layer] = tuple(n_list)
            else:
                self.norms_by_layer[layer] = (
                    t.tensor(float(raw_n), dtype=t.float32)
                    if isinstance(raw_n, (int, float))
                    else raw_n.detach().float()
                )

    def resolve_edited_positions(self, batch_idx: int, seq_len: int) -> list[int]:
        """Resolve non-negative edited token indices for `batch_idx` on sequence length `seq_len`."""
        if self.per_example_positions is not None:
            raw_pos = self.per_example_positions[batch_idx]
            return [p if p >= 0 else seq_len + p for p in raw_pos]
        if self.token_positions is not None:
            return [p if p >= 0 else seq_len + p for p in self.token_positions]
        return list(range(seq_len))

    def edit(self, residual_BSN: t.Tensor, layer: int) -> t.Tensor:
        if layer not in self.unit_dirs_by_layer:
            raise ValueError(f"no intervention configured for layer {layer}")
        if residual_BSN.shape[-1] != self.d_model:
            raise ValueError(f"residual d_model={residual_BSN.shape[-1]} != {self.d_model}")
        if self.alpha == 0.0:
            return residual_BSN.clone()

        u_raw = self.unit_dirs_by_layer[layer]
        n_raw = self.norms_by_layer[layer]
        if self.per_example_positions is not None or isinstance(u_raw, tuple) or isinstance(n_raw, tuple):
            bsz, seq_len, _ = residual_BSN.shape
            orig_dtype = residual_BSN.dtype
            dev = residual_BSN.device
            out_BSN = residual_BSN.clone()
            for b_i in range(bsz):
                idx = self.resolve_edited_positions(b_i, seq_len)
                if not idx:
                    continue
                h_PN = residual_BSN[b_i, idx, :].float()
                u_b = (u_raw[b_i] if isinstance(u_raw, tuple) else (u_raw[b_i] if u_raw.ndim == 3 else u_raw)).to(dev)
                n_b = (n_raw[b_i] if isinstance(n_raw, tuple) else (n_raw[b_i] if n_raw.ndim >= 2 else n_raw)).to(dev)
                while n_b.ndim < h_PN.ndim:
                    n_b = n_b.unsqueeze(-1)
                delta_PN = (self.alpha * n_b) * u_b
                out_BSN[b_i, idx, :] = (h_PN + delta_PN).to(orig_dtype)
            return out_BSN

        return super().edit(residual_BSN, layer)

    def _edit_selected(self, residual_BPN: t.Tensor, layer: int) -> t.Tensor:
        if self.alpha == 0.0:
            return residual_BPN
        orig_dtype = residual_BPN.dtype
        dev = residual_BPN.device
        u_raw = self.unit_dirs_by_layer[layer]
        n_raw = self.norms_by_layer[layer]
        assert isinstance(u_raw, t.Tensor) and isinstance(n_raw, t.Tensor)
        u = u_raw.to(dev)
        n_val = n_raw.to(dev)
        while n_val.ndim < residual_BPN.ndim:
            n_val = n_val.unsqueeze(-1)
        delta_BPN = (self.alpha * n_val) * u
        return (residual_BPN.float() + delta_BPN).to(orig_dtype)


def measure_interchange_edit_norms(
    intervention: CoordinateInterchange,
    clean_activations_by_layer: Mapping[int, t.Tensor],
) -> tuple[dict[int, t.Tensor], float, float]:
    """Compute offline single-step per-layer/position L2 edit norms on static activations."""
    norms_by_layer: dict[int, t.Tensor] = {}
    all_l2: list[float] = []
    all_rel: list[float] = []
    pos_list = intervention.token_positions

    for layer in intervention.layers:
        h_BSN = clean_activations_by_layer[layer]
        edited_BSN = intervention.edit(h_BSN, layer)
        if intervention.per_example_positions is not None:
            bsz, seq_len, _ = h_BSN.shape
            rows_d: list[t.Tensor] = []
            for b_i in range(bsz):
                idx = intervention.resolve_edited_positions(b_i, seq_len)
                h_sel = h_BSN[b_i, idx, :].float()
                e_sel = edited_BSN[b_i, idx, :].float()
                d_norm = (e_sel - h_sel).norm(dim=-1)
                b_norm = h_sel.norm(dim=-1).clamp_min(1e-12)
                rows_d.append(d_norm.detach().cpu())
                all_l2.extend(float(x) for x in d_norm.reshape(-1).tolist())
                all_rel.extend(float(x) for x in (d_norm / b_norm).reshape(-1).tolist())
            norms_by_layer[layer] = t.stack(rows_d, dim=0)
        elif pos_list is None:
            h_sel = h_BSN.float()
            e_sel = edited_BSN.float()
            diff_norm_BP = (e_sel - h_sel).norm(dim=-1)
            base_norm_BP = h_sel.norm(dim=-1).clamp_min(1e-12)
            rel_norm_BP = diff_norm_BP / base_norm_BP
            norms_by_layer[layer] = diff_norm_BP.detach().cpu()
            all_l2.extend(float(x) for x in diff_norm_BP.reshape(-1).tolist())
            all_rel.extend(float(x) for x in rel_norm_BP.reshape(-1).tolist())
        else:
            seq_len = h_BSN.shape[1]
            idx = [p if p >= 0 else seq_len + p for p in pos_list]
            h_sel = h_BSN[:, idx, :].float()
            e_sel = edited_BSN[:, idx, :].float()
            diff_norm_BP = (e_sel - h_sel).norm(dim=-1)
            base_norm_BP = h_sel.norm(dim=-1).clamp_min(1e-12)
            rel_norm_BP = diff_norm_BP / base_norm_BP
            norms_by_layer[layer] = diff_norm_BP.detach().cpu()
            all_l2.extend(float(x) for x in diff_norm_BP.reshape(-1).tolist())
            all_rel.extend(float(x) for x in rel_norm_BP.reshape(-1).tolist())

    mean_l2 = float(sum(all_l2) / len(all_l2)) if all_l2 else 0.0
    mean_rel = float(sum(all_rel) / len(all_rel)) if all_rel else 0.0
    return norms_by_layer, mean_l2, mean_rel
