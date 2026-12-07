"""Unit tests for intervention operators, zero-dose sham vs. upstream `scale=0`, and projection math (`BL-019`)."""

from __future__ import annotations

import pytest
import torch as t

from jspace.interventions import (
    CoordinateInterchange,
    IdentityNoopIntervention,
    SubspaceProjectorIntervention,
    UpstreamScaledClampSwap,
    orthogonal_projector,
)


def _make_well_conditioned_basis(d_model: int = 16, seed: int = 42) -> t.Tensor:
    gen = t.Generator().manual_seed(seed)
    raw = t.randn(d_model, 2, generator=gen)
    u0 = raw[:, 0] / raw[:, 0].norm()
    # Non-orthogonal but well-conditioned second direction (cos ~ 0.35)
    u1 = 0.35 * u0 + 0.9367 * (raw[:, 1] - t.dot(u0, raw[:, 1]) * u0)
    u1 = u1 / u1.norm()
    return t.stack([u0, u1], dim=1)


def test_alpha_zero_identity_vs_upstream_scale_zero_subspace_ablation() -> None:
    """`BL-019`: On nonzero unequal clean coordinates, `alpha=0` is exact identity while `scale=0` ablates span(V)."""
    basis_N2 = _make_well_conditioned_basis(d_model=16, seed=7)
    pinv_2N = t.linalg.pinv(basis_N2)
    proj_NN = orthogonal_projector(basis_N2)

    # Construct residual with explicit nonzero unequal coordinates c = [2.5, -1.2] + orthogonal remainder
    gen = t.Generator().manual_seed(99)
    orth_raw = t.randn(2, 4, 16, generator=gen)
    orth_BSN = orth_raw - (orth_raw @ proj_NN.T)
    target_coords = t.tensor([2.5, -1.2], dtype=t.float32)
    h_f32 = orth_BSN + target_coords @ basis_N2.T
    h_bf16 = h_f32.to(t.bfloat16)

    # 1. jspace CoordinateInterchange(alpha=0.0) & IdentityNoopIntervention -> exact bit-identity in f32 & bf16
    sham_swap = CoordinateInterchange({0: basis_N2}, alpha=0.0)
    noop = IdentityNoopIntervention(layers=[0], d_model=16)
    assert sham_swap.operator_name == "jspace_interpolated_swap"
    assert sham_swap.parameter_name == "alpha"
    assert t.equal(sham_swap.edit(h_f32, 0), h_f32)
    assert t.equal(sham_swap.edit(h_bf16, 0), h_bf16)
    assert t.equal(noop.edit(h_bf16, 0), h_bf16)

    # 2. UpstreamScaledClampSwap(scale=0.0) -> zeroes V^+ h' (subspace ablation, NOT identity!)
    clean_PN = h_f32[0]  # [S=4, N=16]
    upstream_zero = UpstreamScaledClampSwap({0: basis_N2}, {0: clean_PN}, scale=0.0)
    assert upstream_zero.operator_name == "upstream_scaled_clamp_swap"
    assert upstream_zero.parameter_name == "scale"
    out_zero = upstream_zero.edit(h_f32[:1], 0)
    coords_after_zero = out_zero[0] @ pinv_2N.T
    assert float(coords_after_zero.abs().max().item()) < 1e-6
    assert float((out_zero - h_f32[:1]).norm().item()) > 1.0  # strictly non-zero edit!

    # 3. At alpha=1.0 and scale=1.0, both exchange coordinates [c0, c1] -> [c1, c0] and preserve (I - P_S)h
    jspace_one = CoordinateInterchange({0: basis_N2}, alpha=1.0)
    upstream_one = UpstreamScaledClampSwap({0: basis_N2}, {0: clean_PN}, scale=1.0)
    out_jspace = jspace_one.edit(h_f32[:1], 0)
    out_upstream = upstream_one.edit(h_f32[:1], 0)
    assert t.allclose(out_jspace, out_upstream, atol=1e-5)

    swapped_coords = out_jspace[0] @ pinv_2N.T
    expected_swapped = t.tensor([[-1.2, 2.5]] * 4)
    assert t.allclose(swapped_coords, expected_swapped, atol=1e-5)

    orth_after = out_jspace[0] - (out_jspace[0] @ proj_NN.T)
    assert t.allclose(orth_after, orth_BSN[0], atol=1e-6)


def test_subspace_projector_idempotence_and_collinearity_rejection() -> None:
    basis_N2 = _make_well_conditioned_basis(d_model=16, seed=11)
    proj_NN = orthogonal_projector(basis_N2)
    gen = t.Generator().manual_seed(12)
    h_in = t.randn(1, 3, 16, generator=gen)
    h_donor = t.randn(3, 16, generator=gen)

    clamp = SubspaceProjectorIntervention({2: basis_N2}, {2: h_donor}, alpha=1.0)
    once = clamp.edit(h_in, 2)
    twice = clamp.edit(once, 2)
    assert t.allclose(once, twice, atol=1e-6)
    assert t.allclose(once[0] @ proj_NN.T, h_donor @ proj_NN.T, atol=1e-5)
    assert t.allclose(
        once[0] - (once[0] @ proj_NN.T), h_in[0] - (h_in[0] @ proj_NN.T), atol=1e-6
    )

    # Near-collinear basis (|cos| > 0.999) must be rejected loudly
    v = basis_N2[:, 0]
    collinear = t.stack([v, v + 1e-5 * basis_N2[:, 1]], dim=1)
    with pytest.raises(ValueError, match="near-parallel"):
        CoordinateInterchange({0: collinear}, alpha=1.0)
