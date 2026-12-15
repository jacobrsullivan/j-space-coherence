"""Hybrid GatedDeltaNet (LinearAttentionLayer) + Full-Attention (DynamicLayer) cache utilities."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from accelerate import init_empty_weights
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from accelerate.utils.offload import OffloadedWeightsLoader
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

VALID_MODES = (
    "self",
    "whole",
    "linear_only",
    "attention_only",
    "attention_tables_only",
    "attention_clue_only",
)


def load_offloaded_bf16_model(
    snapshot: Path,
    device: str,
    *,
    resident_layers: int = 0,
) -> tuple[Any, dict[str, str]]:
    """Load an unquantized BF16 CausalLM, optionally pinning `resident_layers` blocks in Unified Memory."""
    from safetensors.torch import load_file

    config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    model.eval()
    mapping: dict[str, str] = json.loads(
        (snapshot / "model.safetensors.index.json").read_bytes()
    )["weight_map"]
    model.model.rotary_emb.to(device)
    modules: list[tuple[str, Any, bool]] = [
        ("model.embed_tokens", model.model.embed_tokens, resident_layers > 0),
        ("model.norm", model.model.norm, resident_layers > 0),
        ("lm_head", model.lm_head, resident_layers > 0),
    ]
    modules.extend(
        (f"model.layers.{i}", block, i < resident_layers)
        for i, block in enumerate(model.model.layers)
    )

    shard_cache: dict[str, dict[str, torch.Tensor]] = {}
    for name, mod, pin_resident in modules:
        if pin_resident and device != "cpu":
            state: dict[str, torch.Tensor] = {}
            for local, _ in mod.named_parameters():
                key = (
                    f"{name}.{local}".replace("model.", "model.language_model.", 1)
                    if name.startswith("model.")
                    else f"{name}.{local}"
                )
                shard_name = mapping[key]
                if shard_name not in shard_cache:
                    shard_cache.clear()
                    shard_cache[shard_name] = load_file(str(snapshot / shard_name), device="cpu")
                state[local] = shard_cache[shard_name][key].to(dtype=torch.bfloat16, device=device)
            mod.load_state_dict(state, assign=True)
            for bname, buf in list(mod.named_buffers(recurse=True)):
                if buf.is_meta:
                    raise RuntimeError(f"Unexpected meta buffer {bname} in {name}")
            continue

        index = {}
        for local, _ in mod.named_parameters():
            key = (
                f"{name}.{local}".replace("model.", "model.language_model.", 1)
                if name.startswith("model.")
                else f"{name}.{local}"
            )
            index[local] = {
                "safetensors_file": str(snapshot / mapping[key]),
                "weight_name": key,
                "dtype": "bfloat16",
            }
        add_hook_to_module(
            mod,
            AlignDevicesHook(
                execution_device=device,
                offload=True,
                place_submodules=True,
                weights_map=OffloadedWeightsLoader(index=index),
            ),
        )
    shard_cache.clear()
    return model, mapping


def _iter_state_tensors(state: Any) -> list[torch.Tensor]:
    if isinstance(state, dict):
        return [state[k] for k in sorted(state)]
    if torch.is_tensor(state):
        return [state]
    return []


def cache_layer_fingerprint(layer: Any) -> str:
    """Compute an exact byte-level SHA-256 digest of a single DynamicLayer or LinearAttentionLayer."""
    if type(layer) is DynamicLayer:
        tensors = [layer.keys, layer.values]
    elif type(layer) is LinearAttentionLayer:
        tensors = [*_iter_state_tensors(layer.conv_states), *_iter_state_tensors(layer.recurrent_states)]
    else:
        raise TypeError(f"Unsupported cache layer type: {type(layer)!r}")
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode("utf-8"))
        digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def cache_fingerprint(cache: Any) -> str:
    """Compute an aggregate SHA-256 digest over all layers of a hybrid cache."""
    agg = hashlib.sha256()
    for layer in cache.layers:
        agg.update(cache_layer_fingerprint(layer).encode("utf-8"))
    return agg.hexdigest()


def _clone_linear_field(field: Any, batch_slice: slice | None = None, target_device: str | None = None) -> Any:
    if isinstance(field, dict):
        return {
            k: ((v[batch_slice] if batch_slice is not None else v).to(target_device).clone() if target_device else (v[batch_slice].clone() if batch_slice is not None else v.clone()))
            for k, v in field.items()
        }
    sub = field[batch_slice] if batch_slice is not None else field
    return sub.to(target_device).clone() if target_device else sub.clone()


def extract_single_cache(batched_cache: Any, batch_idx: int, *, target_device: str | None = None) -> Any:
    """Extract batch index `batch_idx` as an isolated single-sequence `[1, ...]` hybrid cache."""
    sl = slice(batch_idx, batch_idx + 1)
    out = copy.copy(batched_cache)
    out.layers = []
    for layer in batched_cache.layers:
        nl = copy.copy(layer)
        if type(layer) is DynamicLayer:
            nl.keys = layer.keys[sl].to(target_device).clone() if target_device else layer.keys[sl].clone()
            nl.values = layer.values[sl].to(target_device).clone() if target_device else layer.values[sl].clone()
        elif type(layer) is LinearAttentionLayer:
            nl.conv_states = _clone_linear_field(layer.conv_states, sl, target_device)
            nl.recurrent_states = _clone_linear_field(layer.recurrent_states, sl, target_device)
        else:
            raise TypeError(f"Unsupported cache layer type: {type(layer)!r}")
        out.layers.append(nl)
    return out


def compose_hybrid_cache(
    receiver_cache: Any,
    donor_cache: Any,
    mode: str,
    *,
    clue_start: int | None = None,
) -> Any:
    """Create an isolated hybrid cache combining receiver and donor memory families without mutating inputs."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown hybrid cache mode {mode!r}; expected one of {VALID_MODES}")
    if receiver_cache.get_seq_length() != donor_cache.get_seq_length():
        raise ValueError("Receiver and donor caches must have identical prefix token length")
    if mode in ("attention_tables_only", "attention_clue_only"):
        seq_len = receiver_cache.get_seq_length()
        if clue_start is None or not (0 < clue_start < seq_len):
            raise ValueError(f"Invalid clue_start={clue_start!r} for seq_len={seq_len}")

    out = copy.copy(receiver_cache)
    out.layers = []
    for rl, dl in zip(receiver_cache.layers, donor_cache.layers, strict=True):
        if type(rl) is not type(dl):
            raise TypeError(f"Mismatched cache layer types: {type(rl)!r} vs {type(dl)!r}")
        nl = copy.copy(rl)
        if type(rl) is DynamicLayer:
            if mode in ("whole", "attention_only"):
                nl.keys = dl.keys.clone()
                nl.values = dl.values.clone()
            elif mode == "attention_tables_only":
                nl.keys = rl.keys.clone()
                nl.values = rl.values.clone()
                nl.keys[:, :, :clue_start, :] = dl.keys[:, :, :clue_start, :]
                nl.values[:, :, :clue_start, :] = dl.values[:, :, :clue_start, :]
            elif mode == "attention_clue_only":
                nl.keys = rl.keys.clone()
                nl.values = rl.values.clone()
                nl.keys[:, :, clue_start:, :] = dl.keys[:, :, clue_start:, :]
                nl.values[:, :, clue_start:, :] = dl.values[:, :, clue_start:, :]
            else:
                nl.keys = rl.keys.clone()
                nl.values = rl.values.clone()
        elif type(rl) is LinearAttentionLayer:
            src = dl if mode in ("whole", "linear_only") else rl
            nl.conv_states = _clone_linear_field(src.conv_states)
            nl.recurrent_states = _clone_linear_field(src.recurrent_states)
        else:
            raise TypeError(f"Unsupported cache layer type: {type(rl)!r}")
        out.layers.append(nl)
    return out


def stack_single_caches(caches: list[Any], *, target_device: str | None = None) -> Any:
    """Stack `N` single-sequence `[1, ...]` hybrid caches along batch dimension 0 for batched suffix runs."""
    if not caches:
        raise ValueError("Cannot stack an empty list of caches")
    out = copy.copy(caches[0])
    out.layers = []
    num_layers = len(caches[0].layers)
    for idx_l in range(num_layers):
        l0 = caches[0].layers[idx_l]
        nl = copy.copy(l0)
        if type(l0) is DynamicLayer:
            k_cat = torch.cat([c.layers[idx_l].keys for c in caches], dim=0)
            v_cat = torch.cat([c.layers[idx_l].values for c in caches], dim=0)
            nl.keys = k_cat.to(target_device) if target_device else k_cat
            nl.values = v_cat.to(target_device) if target_device else v_cat
        elif type(l0) is LinearAttentionLayer:
            if isinstance(l0.conv_states, dict):
                nl.conv_states = {
                    k: torch.cat([c.layers[idx_l].conv_states[k] for c in caches], dim=0)
                    for k in l0.conv_states
                }
                if target_device:
                    nl.conv_states = {k: v.to(target_device) for k, v in nl.conv_states.items()}
                nl.recurrent_states = {
                    k: torch.cat([c.layers[idx_l].recurrent_states[k] for c in caches], dim=0)
                    for k in l0.recurrent_states
                }
                if target_device:
                    nl.recurrent_states = {k: v.to(target_device) for k, v in nl.recurrent_states.items()}
            else:
                c_cat = torch.cat([c.layers[idx_l].conv_states for c in caches], dim=0)
                r_cat = torch.cat([c.layers[idx_l].recurrent_states for c in caches], dim=0)
                nl.conv_states = c_cat.to(target_device) if target_device else c_cat
                nl.recurrent_states = r_cat.to(target_device) if target_device else r_cat
        else:
            raise TypeError(f"Unsupported cache layer type: {type(l0)!r}")
        out.layers.append(nl)
    return out
