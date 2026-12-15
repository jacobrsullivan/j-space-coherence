"""Unit tests for Paper 3 hybrid GatedDeltaNet + Full-Attention cache mediation & table reproduction."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.cache_utils import DynamicLayer

from jspace.hybrid_cache import (
    VALID_MODES,
    cache_fingerprint,
    compose_hybrid_cache,
    extract_single_cache,
    stack_single_caches,
)
from jspace.paths import REPO_ROOT


def _make_mini_hybrid_model() -> Qwen3_5ForCausalLM:
    torch.manual_seed(19)
    cfg = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        attn_implementation="sdpa",
    )
    return Qwen3_5ForCausalLM(cfg).eval()


@torch.inference_mode()
def test_hybrid_cache_modes_immutability_and_batch_stacking() -> None:
    model = _make_mini_hybrid_model()
    prefixes = torch.tensor(
        [
            [4, 11, 22, 33, 44, 55, 66, 77, 18, 29, 31, 13],
            [4, 81, 22, 91, 44, 55, 66, 77, 18, 29, 31, 13],
        ],
        dtype=torch.long,
    )
    suffix = torch.tensor([[50, 61, 72, 83, 14]], dtype=torch.long)

    batched_kv = model.model(input_ids=prefixes, use_cache=True).past_key_values
    c0 = extract_single_cache(batched_kv, 0)
    c1 = extract_single_cache(batched_kv, 1)
    fp0_before = cache_fingerprint(c0)
    fp1_before = cache_fingerprint(c1)

    single_logits = []
    composed_list = []
    for mode in VALID_MODES:
        comp_a = compose_hybrid_cache(c0, c1, mode, clue_start=8)
        comp_b = compose_hybrid_cache(c0, c1, mode, clue_start=8)
        out_single = model(input_ids=suffix, past_key_values=comp_a, use_cache=True).logits[:, -1]
        single_logits.append(out_single)
        composed_list.append(comp_b)

    direct0 = model(input_ids=torch.cat([prefixes[0:1], suffix], dim=1), use_cache=False).logits[:, -1]
    direct1 = model(input_ids=torch.cat([prefixes[1:2], suffix], dim=1), use_cache=False).logits[:, -1]
    assert (single_logits[0] - direct0).abs().max().item() < 5e-5
    assert (single_logits[1] - direct1).abs().max().item() < 5e-5

    stacked = stack_single_caches(composed_list)
    batched_out = model(
        input_ids=suffix.expand(len(VALID_MODES), -1),
        past_key_values=stacked,
        use_cache=True,
    ).logits[:, -1]
    for i in range(len(VALID_MODES)):
        assert (batched_out[i : i + 1] - single_logits[i]).abs().max().item() < 1e-5

    assert cache_fingerprint(c0) == fp0_before
    assert cache_fingerprint(c1) == fp1_before


def test_gqa_kv_head_subset_slicing_and_isolation() -> None:
    base = torch.arange(1 * 4 * 10 * 3, dtype=torch.float32).reshape(1, 4, 10, 3)

    def make_layer(offset: float) -> DynamicLayer:
        layer = DynamicLayer()
        layer.update(base + offset, base + 20.0 + offset)
        return layer

    rec = make_layer(0.0)
    don = make_layer(1000.0)
    for mask in range(16):
        keys = rec.keys.clone()
        values = rec.values.clone()
        for h in range(4):
            if mask & (1 << h):
                keys[:, h, 2:7, :] = don.keys[:, h, 2:7, :]
                values[:, h, 2:7, :] = don.values[:, h, 2:7, :]
        view = SimpleNamespace(keys=keys, values=values)
        for h in range(4):
            for pos in range(10):
                expected = don if (bool(mask & (1 << h)) and 2 <= pos < 7) else rec
                assert torch.equal(view.keys[:, h, pos], expected.keys[:, h, pos])
                assert torch.equal(view.values[:, h, pos], expected.values[:, h, pos])
        assert torch.equal(rec.keys, base)


def test_paper3_tier1_tables_match_committed_outputs() -> None:
    script = REPO_ROOT / "papers" / "2026_hybrid_cache" / "reproduce_tables.py"
    spec = importlib.util.spec_from_file_location("p3_reproduce_tables", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    generated = mod.generate_all()
    assert len(generated) == 6
    for name, content in generated.items():
        committed = (REPO_ROOT / "papers" / "2026_hybrid_cache" / "tables" / name).read_text(
            encoding="utf-8"
        )
        assert committed == content, f"Mismatch in {name}"
