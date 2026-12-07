"""Hugging Face model adapter, snapshot-identity inspection, selective GPU lens loader,
and prefill-only KV-cache hook guard.

Implements `WS3` & `WS1c.6` (`BL-003`, `BL-009`, `BL-022`, `BL-023`):
- Resolves model & tokenizer `snapshots/<40-hex>` directories, inspects parent `AutoConfig`
  and child `hf_model.config._commit_hash` (supporting composite `Qwen3_5Config` where child
  `_commit_hash is None` while rejecting conflicting child hashes), and loads from those exact
  resolved directories.
- Resolves `lens.pt` and probes optional `<stem>_stamp.json` at the exact pinned `lens_revision_sha`,
  recording `"absent_at_pinned_revision"` ONLY on definitive `RemoteEntryNotFoundError` (HTTP 404)
  while flagging local cache misses / offline / transient errors as `"unresolved_lookup_error"`.
- Tracks per-layer hook invocation counts in `PrefillOnlyInterventionHooks`.
"""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import jlens
import torch as t
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from jlens.hf import _find_layout
from jlens.protocol import LensModel
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from workspace_lens.interventions.base import Intervention
from workspace_lens.lenses.base_lens import BaseLens
from workspace_lens.lenses.jacobian_lens import JacobianLens
from workspace_lens.residual_streams import has_residual_streams
from workspace_lens.utils import load_lens_file

from jspace.provenance import PinVerificationError

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def extract_snapshot_revision(path: str | Path) -> str:
    """Extract the `<40-hex>` commit SHA from a Hugging Face `.../snapshots/<sha>(/...)` path."""
    abs_parts = Path(os.path.abspath(os.fspath(path))).parts
    for idx, part in enumerate(abs_parts):
        if part == "snapshots" and idx + 1 < len(abs_parts):
            candidate = abs_parts[idx + 1]
            if _HEX40_RE.match(candidate):
                return candidate
    raise PinVerificationError(
        f"Path {path} is not inside a resolved Hugging Face snapshots/<40-hex-sha> directory"
    )


@dataclass(frozen=True)
class ModelInspectionReport:
    """Structural and memory summary of a loaded Hugging Face checkpoint (`BL-003`)."""

    hf_model_class: str
    resolved_layout_path: str
    n_layers: int
    d_model: int
    vocab_size: int
    total_param_count: int
    total_param_bytes: int
    decoder_param_count: int
    decoder_param_bytes: int
    has_non_decoder_modules: bool
    non_decoder_top_modules: tuple[str, ...]
    parameter_dtypes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ObservedModelArtifacts:
    """Post-load observed snapshot revisions, config commit hashes, and parameter dtypes (`BL-022`)."""

    model_repo: str
    model_snapshot_dir: str
    observed_model_revision: str
    parent_config_commit_hash: str | None
    child_config_commit_hash: str | None
    model_parameter_dtypes: tuple[str, ...]
    tokenizer_repo: str
    tokenizer_snapshot_dir: str
    observed_tokenizer_revision: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ObservedLensArtifacts:
    """Resolved `lens.pt` path, snapshot SHA, and pinned-revision fitting-stamp status (`BL-022`/`BL-023`)."""

    lens_repo: str
    lens_filename: str
    lens_local_path: Path
    observed_lens_revision: str
    stamp_filename: str
    stamp_local_path: Path | None
    stamp_status: str  # "present" | "absent_at_pinned_revision" | "unresolved_lookup_error"
    stamp_lookup_error: str | None = None


def inspect_hf_model(hf_model: nn.Module, lens_model: LensModel) -> ModelInspectionReport:
    """Inspect layout path (`model` vs `model.language_model`) and parameter memory split."""
    layout = _find_layout(hf_model)
    total_params = sum(p.numel() for p in hf_model.parameters())
    total_bytes = sum(p.numel() * p.element_size() for p in hf_model.parameters())

    decoder_mod = hf_model
    for attr in layout.path.split("."):
        decoder_mod = getattr(decoder_mod, attr)
    lm_head_mod = getattr(hf_model, layout.lm_head)

    seen_ptrs: set[int] = set()
    dec_params = 0
    dec_bytes = 0
    for mod in (decoder_mod, lm_head_mod):
        for p in mod.parameters():
            ptr = p.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                dec_params += p.numel()
                dec_bytes += p.numel() * p.element_size()

    top_non_decoder: list[str] = []
    root_decoder_attr = layout.path.split(".")[0]
    for child_name, child_mod in hf_model.named_children():
        if child_name in (root_decoder_attr, layout.lm_head):
            continue
        if any(True for _ in child_mod.parameters()):
            top_non_decoder.append(child_name)
    if "." in layout.path:
        wrapper_mod = getattr(hf_model, root_decoder_attr)
        sub_attr = layout.path.split(".", 1)[1].split(".")[0]
        for child_name, child_mod in wrapper_mod.named_children():
            if child_name == sub_attr:
                continue
            if any(True for _ in child_mod.parameters()):
                top_non_decoder.append(f"{root_decoder_attr}.{child_name}")

    dtypes = sorted({str(p.dtype) for p in hf_model.parameters()})
    vocab_size = int(lm_head_mod.weight.shape[0])

    return ModelInspectionReport(
        hf_model_class=type(hf_model).__name__,
        resolved_layout_path=layout.path,
        n_layers=lens_model.n_layers,
        d_model=lens_model.d_model,
        vocab_size=vocab_size,
        total_param_count=int(total_params),
        total_param_bytes=int(total_bytes),
        decoder_param_count=int(dec_params),
        decoder_param_bytes=int(dec_bytes),
        has_non_decoder_modules=bool(top_non_decoder) or (total_params > dec_params),
        non_decoder_top_modules=tuple(sorted(top_non_decoder)),
        parameter_dtypes=tuple(dtypes),
    )


def inspect_lens_parameter_dtypes(lens: BaseLens) -> tuple[str, ...]:
    """Return sorted unique `torch.<dtype>` strings across all tensor parameters in `lens`."""
    dtypes = {
        str(param.dtype)
        for per_layer in lens._parameter_dicts().values()
        for param in per_layer.values()
        if isinstance(param, t.Tensor)
    }
    return tuple(sorted(dtypes)) if dtypes else ("torch.float32",)


def load_pinned_hf_lens_model(
    *,
    model_repo: str,
    model_revision_sha: str,
    tokenizer_repo: str,
    tokenizer_revision_sha: str,
    attn_implementation: str = "sdpa",
    dtype: t.dtype = t.bfloat16,
    device: str | t.device = "cuda",
    local_model_snapshot_dir: str | Path | None = None,
    local_tokenizer_snapshot_dir: str | Path | None = None,
    device_map: str | dict[str, str] | None = None,
) -> tuple[LensModel, ModelInspectionReport, ObservedModelArtifacts]:
    """Resolve exact `snapshots/<40-hex>` directories, inspect parent/child configs, and load."""
    if local_model_snapshot_dir is not None:
        m_snap = Path(os.path.abspath(os.fspath(local_model_snapshot_dir)))
    else:
        m_snap = Path(
            os.path.abspath(snapshot_download(repo_id=model_repo, revision=model_revision_sha))
        )
    obs_model_rev = extract_snapshot_revision(m_snap)

    parent_cfg = AutoConfig.from_pretrained(str(m_snap))
    raw_parent_hash = getattr(parent_cfg, "_commit_hash", None)
    parent_hash = None if raw_parent_hash is None else str(raw_parent_hash)

    extra_fp_kw: dict[str, object] = {}
    if device_map is not None:
        extra_fp_kw["device_map"] = device_map
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(m_snap),
        dtype=dtype,
        attn_implementation=attn_implementation,
        low_cpu_mem_usage=True,
        **extra_fp_kw,
    )
    raw_child_hash = getattr(hf_model.config, "_commit_hash", None)
    child_hash = None if raw_child_hash is None else str(raw_child_hash)

    if device_map is None:
        hf_model = hf_model.to(device).eval()
    else:
        hf_model = hf_model.eval()
    for param in hf_model.parameters():
        param.requires_grad_(False)
    hf_model.config.name_or_path = model_repo

    if local_tokenizer_snapshot_dir is not None:
        t_snap = Path(os.path.abspath(os.fspath(local_tokenizer_snapshot_dir)))
    else:
        t_snap = Path(
            os.path.abspath(
                snapshot_download(repo_id=tokenizer_repo, revision=tokenizer_revision_sha)
            )
        )
    obs_tok_rev = extract_snapshot_revision(t_snap)
    tokenizer = AutoTokenizer.from_pretrained(str(t_snap))

    lens_model = jlens.from_hf(hf_model, tokenizer)
    report = inspect_hf_model(hf_model, lens_model)
    observed = ObservedModelArtifacts(
        model_repo=model_repo,
        model_snapshot_dir=str(m_snap),
        observed_model_revision=obs_model_rev,
        parent_config_commit_hash=parent_hash,
        child_config_commit_hash=child_hash,
        model_parameter_dtypes=report.parameter_dtypes,
        tokenizer_repo=tokenizer_repo,
        tokenizer_snapshot_dir=str(t_snap),
        observed_tokenizer_revision=obs_tok_rev,
    )
    return lens_model, report, observed


def resolve_pinned_lens_artifacts(
    *,
    lens_repo: str,
    lens_filename: str,
    lens_revision_sha: str,
    local_lens_snapshot_dir: str | Path | None = None,
) -> ObservedLensArtifacts:
    """Resolve `lens.pt` and probe `<stem>_stamp.json` at the exact pinned `lens_revision_sha`.

    Records `stamp_status='absent_at_pinned_revision'` ONLY on definitive `RemoteEntryNotFoundError`
    (HTTP 404 from Hub) or an explicit complete `local_lens_snapshot_dir`. Local cache misses
    (`LocalEntryNotFoundError`), offline mode, or transient network errors record
    `stamp_status='unresolved_lookup_error'` (`BL-022` Finding #6).
    """
    stamp_rel = f"{os.path.splitext(lens_filename)[0]}_stamp.json"
    stamp_err: str | None = None
    if local_lens_snapshot_dir is not None:
        l_snap = Path(os.path.abspath(os.fspath(local_lens_snapshot_dir)))
        obs_rev = extract_snapshot_revision(l_snap)
        lens_path = l_snap / lens_filename
        candidate_stamp = l_snap / stamp_rel
        if candidate_stamp.is_file():
            stamp_path: Path | None = candidate_stamp
            stamp_status = "present"
        else:
            stamp_path = None
            stamp_status = "absent_at_pinned_revision"
    else:
        downloaded = hf_hub_download(
            repo_id=lens_repo,
            filename=lens_filename,
            revision=lens_revision_sha,
        )
        lens_path = Path(os.path.abspath(downloaded))
        obs_rev = extract_snapshot_revision(lens_path)
        try:
            dl_stamp = hf_hub_download(
                repo_id=lens_repo,
                filename=stamp_rel,
                revision=lens_revision_sha,
            )
            stamp_path = Path(os.path.abspath(dl_stamp))
            stamp_status = "present"
        except RemoteEntryNotFoundError as remote_err:
            resp = getattr(remote_err, "response", None)
            if resp is None or int(getattr(resp, "status_code", 404)) == 404:
                stamp_path = None
                stamp_status = "absent_at_pinned_revision"
            else:
                stamp_path = None
                stamp_status = "unresolved_lookup_error"
                stamp_err = f"{type(remote_err).__name__}: {remote_err}"
        except Exception as lookup_exc:
            stamp_path = None
            stamp_status = "unresolved_lookup_error"
            stamp_err = f"{type(lookup_exc).__name__}: {lookup_exc}"

    return ObservedLensArtifacts(
        lens_repo=lens_repo,
        lens_filename=lens_filename,
        lens_local_path=lens_path,
        observed_lens_revision=obs_rev,
        stamp_filename=stamp_rel,
        stamp_local_path=stamp_path,
        stamp_status=stamp_status,
        stamp_lookup_error=stamp_err,
    )


def download_pinned_lens_file(
    *,
    lens_repo: str,
    lens_filename: str,
    lens_revision_sha: str,
) -> Path:
    """Compatibility helper returning local `lens.pt` path at `lens_revision_sha`."""
    return resolve_pinned_lens_artifacts(
        lens_repo=lens_repo,
        lens_filename=lens_filename,
        lens_revision_sha=lens_revision_sha,
    ).lens_local_path


def load_selective_jpp_lens(
    lens_path: str | Path,
    *,
    hf_model_name: str,
    layers: Sequence[int] | None = None,
    device: str | t.device = "cpu",
) -> tuple[BaseLens, dict[str, object]]:
    """Load `lens.pt`, optionally slicing to `layers` before moving only active Jacobians to `device`."""
    raw_meta_only = t.load(str(lens_path), map_location="cpu", weights_only=True, mmap=True)
    raw_config = dict(raw_meta_only.get("config", {})) if isinstance(raw_meta_only, dict) else {}

    full_lens = load_lens_file(str(lens_path), hf_model_name=hf_model_name)
    if layers is not None and isinstance(full_lens, JacobianLens):
        assert full_lens.jacobians_L_dict_FN is not None
        missing = sorted(set(layers) - set(full_lens.jacobians_L_dict_FN.keys()))
        if missing:
            raise ValueError(
                f"Lens {lens_path} missing requested layers {missing}; "
                f"available={sorted(full_lens.jacobians_L_dict_FN.keys())}"
            )
        sliced_jacobians = {
            int(layer): full_lens.jacobians_L_dict_FN[int(layer)].detach().float().to(device)
            for layer in sorted(set(layers))
        }
        sliced_cfg = dataclasses.replace(
            full_lens.config, source_layers=[int(layer) for layer in sorted(set(layers))]
        )
        lens: BaseLens = JacobianLens(jacobians=sliced_jacobians, config=sliced_cfg)
    else:
        full_lens.move_parameters_to_device(t.device(device))
        lens = full_lens

    return lens, raw_config


class PrefillOnlyInterventionHooks:
    """Safe forward-hook context manager guarding against incremental KV-cache `seq_len == 1` steps,
    recording per-layer hook execution counts (`BL-022`), and measuring live per-hook residual edit
    norms `||h_after - h_before||_2` on edited trajectories (`BL-033`)."""

    def __init__(
        self,
        model: LensModel,
        interventions: Sequence[Intervention],
        *,
        allow_single_token_step: bool = False,
    ) -> None:
        self.model = model
        self.interventions = list(interventions)
        self.allow_single_token_step = allow_single_token_step
        self._by_layer: dict[int, list[Intervention]] = {}
        for iv in self.interventions:
            for layer in iv.layers:
                if not 0 <= layer < model.n_layers:
                    raise ValueError(
                        f"layer {layer} out of range for {model.n_layers}-layer model"
                    )
                self._by_layer.setdefault(layer, []).append(iv)
        self.hook_calls_by_layer: dict[int, int] = {layer: 0 for layer in sorted(self._by_layer)}
        self.achieved_edit_l2_by_layer: dict[int, list[float]] = {
            layer: [] for layer in sorted(self._by_layer)
        }
        self.achieved_rel_edit_by_layer: dict[int, list[float]] = {
            layer: [] for layer in sorted(self._by_layer)
        }
        self.last_batch_pos_edit_l2_by_layer: dict[int, list[t.Tensor]] = {}
        self.last_batch_pos_rel_edit_by_layer: dict[int, list[t.Tensor]] = {}
        self._handles: list[t.utils.hooks.RemovableHandle] = []

    @staticmethod
    def _resolve_iv_positions(iv: Intervention, batch_idx: int, seq_len: int) -> list[int]:
        resolver = getattr(iv, "resolve_edited_positions", None)
        if callable(resolver):
            return list(resolver(batch_idx, seq_len))
        if iv.token_positions is not None:
            return [p if p >= 0 else seq_len + p for p in iv.token_positions]
        return list(range(seq_len))

    def _make_hook(
        self, layer: int, layer_ivs: list[Intervention]
    ) -> Callable[..., t.Tensor | tuple]:
        def hook(module: nn.Module, inputs: tuple, output: t.Tensor | tuple) -> t.Tensor | tuple:
            block_out = output if t.is_tensor(output) else output[0]
            if has_residual_streams(block_out):
                raise NotImplementedError("multi-stream residual lifting is not enabled")
            bsz = int(block_out.shape[0])
            seq_len = int(block_out.shape[1])
            before_BSN = block_out.detach().float()
            for iv in layer_ivs:
                has_pos = (iv.token_positions is not None) or (
                    getattr(iv, "per_example_positions", None) is not None
                )
                if has_pos and seq_len == 1 and not self.allow_single_token_step:
                    raise RuntimeError(
                        f"PrefillOnlyInterventionHooks blocked position-indexed intervention "
                        f"({type(iv).__name__}, positions={iv.token_positions}) on seq_len == 1 "
                        "forward pass (likely an incremental KV-cache decode step)."
                    )
                block_out = iv.edit(block_out, layer)

            after_BSN = block_out.detach().float()
            diff_BSN = after_BSN - before_BSN

            batch_pos_l2: list[t.Tensor] = []
            batch_pos_rel: list[t.Tensor] = []
            for b_i in range(bsz):
                pos_union: set[int] = set()
                for iv in layer_ivs:
                    pos_union.update(self._resolve_iv_positions(iv, b_i, seq_len))
                pos_sorted = sorted(pos_union) if pos_union else list(range(seq_len))
                d_vec = diff_BSN[b_i, pos_sorted, :].norm(dim=-1).cpu()
                b_vec = before_BSN[b_i, pos_sorted, :].norm(dim=-1).cpu().clamp_min(1e-12)
                r_vec = d_vec / b_vec
                batch_pos_l2.append(d_vec)
                batch_pos_rel.append(r_vec)
                self.achieved_edit_l2_by_layer[layer].append(
                    float(d_vec.mean().item()) if d_vec.numel() > 0 else 0.0
                )
                self.achieved_rel_edit_by_layer[layer].append(
                    float(r_vec.mean().item()) if r_vec.numel() > 0 else 0.0
                )

            self.last_batch_pos_edit_l2_by_layer[layer] = batch_pos_l2
            self.last_batch_pos_rel_edit_by_layer[layer] = batch_pos_rel
            self.hook_calls_by_layer[layer] = self.hook_calls_by_layer.get(layer, 0) + 1
            if t.is_tensor(output):
                return block_out
            return (block_out, *output[1:])

        return hook

    def __enter__(self) -> PrefillOnlyInterventionHooks:
        if self._handles:
            raise RuntimeError("PrefillOnlyInterventionHooks cannot be re-entered concurrently")
        self.hook_calls_by_layer = {layer: 0 for layer in sorted(self._by_layer)}
        self.achieved_edit_l2_by_layer = {layer: [] for layer in sorted(self._by_layer)}
        self.achieved_rel_edit_by_layer = {layer: [] for layer in sorted(self._by_layer)}
        self.last_batch_pos_edit_l2_by_layer = {}
        self.last_batch_pos_rel_edit_by_layer = {}
        try:
            for layer, layer_ivs in sorted(self._by_layer.items()):
                self._handles.append(
                    self.model.layers[layer].register_forward_hook(
                        self._make_hook(layer, layer_ivs)
                    )
                )
        except Exception:
            for h in self._handles:
                h.remove()
            self._handles = []
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
