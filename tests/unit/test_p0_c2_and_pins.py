"""Unit tests for composite `Qwen3_5Config` snapshot verification, Hub sidecar probing,
and `P0-C2` per-prompt sham bit-identity scoring (`BL-022`, `BL-023`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as t
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
from workspace_lens.config import LensConfig
from workspace_lens.lenses.jacobian_lens import JacobianLens
from workspace_lens.tests.tiny_qwen import _tiny_hybrid_config_kwargs, build_tiny_qwen3_5

import jspace.model_adapter as model_adapter
from jspace.model_adapter import (
    inspect_lens_parameter_dtypes,
    load_pinned_hf_lens_model,
    load_selective_jpp_lens,
    resolve_pinned_lens_artifacts,
)
from jspace.p0_scoring import P0C2PromptObservation, score_p0_c2_from_observations
from jspace.provenance import PinVerificationError, sha256_file, verify_artifact_pins


def _save_tiny_composite_qwen_snapshot(snap_dir: Path) -> None:
    snap_dir.mkdir(parents=True, exist_ok=True)
    hf_tiny = build_tiny_qwen3_5(seed=0, num_layers=6).to(t.bfloat16)
    hf_tiny.save_pretrained(str(snap_dir))

    # Overwrite config.json with a composite `Qwen3_5Config` wrapping `text_config` (`Refinement #4`)
    text_cfg = Qwen3_5TextConfig(**_tiny_hybrid_config_kwargs(6))
    comp_cfg = Qwen3_5Config(text_config=text_cfg.to_dict())
    comp_cfg.save_pretrained(str(snap_dir))

    vocab = {"<unk>": 0, "Fact": 1, "world": 2, "test": 3}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, unk_token="<unk>")
    fast_tok.save_pretrained(str(snap_dir))


def test_composite_qwen35_snapshot_identity_dtype_and_sidecar_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`BL-022` & `BL-023` (Refinement #4): Composite `Qwen3_5Config` leaves child `_commit_hash=None`;
    verify snapshot + parent config passes, while wrong snapshot, conflicting child hash, or wrong dtype fails."""
    valid_model_sha = "a" * 40
    wrong_model_sha = "b" * 40
    valid_lens_sha = "c" * 40

    model_snap = tmp_path / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots" / valid_model_sha
    _save_tiny_composite_qwen_snapshot(model_snap)

    wrong_snap = tmp_path / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots" / wrong_model_sha
    shutil.copytree(model_snap, wrong_snap)

    lens_snap = tmp_path / "hub" / "models--koayon--jpp-lenses" / "snapshots" / valid_lens_sha
    (lens_snap / "qwen3.5-9b").mkdir(parents=True)
    lens_file = lens_snap / "qwen3.5-9b" / "lens.pt"
    tiny_lens = JacobianLens(
        jacobians={0: t.eye(32), 2: t.eye(32)},
        config=LensConfig(
            hf_model_name="Qwen/Qwen3.5-9B",
            checkpoint_name="tiny_fold0",
            source_layers=[0, 2],
            d_model=32,
        ),
    )
    tiny_lens.save(str(lens_file), dtype=t.float32)

    _, report, obs_model = load_pinned_hf_lens_model(
        model_repo="Qwen/Qwen3.5-9B",
        model_revision_sha=valid_model_sha,
        tokenizer_repo="Qwen/Qwen3.5-9B",
        tokenizer_revision_sha=valid_model_sha,
        attn_implementation="eager",
        dtype=t.bfloat16,
        device="cpu",
        local_model_snapshot_dir=model_snap,
        local_tokenizer_snapshot_dir=model_snap,
    )
    # Confirm composite Qwen3_5Config leaves child `_commit_hash` as None while parameters are BF16!
    assert obs_model.child_config_commit_hash is None
    assert obs_model.observed_model_revision == valid_model_sha
    assert obs_model.model_parameter_dtypes == ("torch.bfloat16",)
    assert report.parameter_dtypes == ("torch.bfloat16",)

    obs_lens = resolve_pinned_lens_artifacts(
        lens_repo="koayon/jpp-lenses",
        lens_filename="qwen3.5-9b/lens.pt",
        lens_revision_sha=valid_lens_sha,
        local_lens_snapshot_dir=lens_snap,
    )
    assert obs_lens.stamp_status == "absent_at_pinned_revision"
    loaded_lens, _ = load_selective_jpp_lens(
        obs_lens.lens_local_path, hf_model_name="Qwen/Qwen3.5-9B", layers=[0, 2], device="cpu"
    )
    lens_dtypes = inspect_lens_parameter_dtypes(loaded_lens)
    assert lens_dtypes == ("torch.float32",)

    pins = {
        "model_repo": "Qwen/Qwen3.5-9B",
        "model_revision_sha": valid_model_sha,
        "tokenizer_repo": "Qwen/Qwen3.5-9B",
        "tokenizer_revision_sha": valid_model_sha,
        "lens_repo": "koayon/jpp-lenses",
        "lens_revision_sha": valid_lens_sha,
        "lens_filename": "qwen3.5-9b/lens.pt",
        "lens_size_bytes": lens_file.stat().st_size,
        "lens_sha256": sha256_file(lens_file),
    }

    # Valid composite Qwen3_5 BF16 snapshot MUST pass!
    verify_artifact_pins(
        pins,
        observed_model_repo=obs_model.model_repo,
        observed_model_revision=obs_model.observed_model_revision,
        observed_tokenizer_repo=obs_model.tokenizer_repo,
        observed_tokenizer_revision=obs_model.observed_tokenizer_revision,
        observed_lens_repo=obs_lens.lens_repo,
        observed_lens_revision=obs_lens.observed_lens_revision,
        observed_lens_filename=obs_lens.lens_filename,
        lens_local_path=obs_lens.lens_local_path,
        observed_parent_model_commit_hash=obs_model.parent_config_commit_hash,
        observed_child_model_commit_hash=obs_model.child_config_commit_hash,
        expected_model_dtype="bfloat16",
        observed_model_dtypes=obs_model.model_parameter_dtypes,
        expected_lens_dtype="float32",
        observed_lens_dtypes=lens_dtypes,
    )

    # Loading from genuinely wrong snapshot SHA directory MUST fail!
    _, _, obs_wrong = load_pinned_hf_lens_model(
        model_repo="Qwen/Qwen3.5-9B",
        model_revision_sha=valid_model_sha,
        tokenizer_repo="Qwen/Qwen3.5-9B",
        tokenizer_revision_sha=valid_model_sha,
        attn_implementation="eager",
        dtype=t.bfloat16,
        device="cpu",
        local_model_snapshot_dir=wrong_snap,
        local_tokenizer_snapshot_dir=model_snap,
    )
    with pytest.raises(PinVerificationError, match="model_revision_sha"):
        verify_artifact_pins(
            pins,
            observed_model_repo=obs_wrong.model_repo,
            observed_model_revision=obs_wrong.observed_model_revision,
            observed_tokenizer_repo=obs_wrong.tokenizer_repo,
            observed_tokenizer_revision=obs_wrong.observed_tokenizer_revision,
            observed_lens_repo=obs_lens.lens_repo,
            observed_lens_revision=obs_lens.observed_lens_revision,
            observed_lens_filename=obs_lens.lens_filename,
            lens_local_path=obs_lens.lens_local_path,
        )

    # Present conflicting child `_commit_hash` MUST fail!
    with pytest.raises(PinVerificationError, match="Conflicting child model config _commit_hash"):
        verify_artifact_pins(
            pins,
            observed_model_repo=obs_model.model_repo,
            observed_model_revision=obs_model.observed_model_revision,
            observed_tokenizer_repo=obs_model.tokenizer_repo,
            observed_tokenizer_revision=obs_model.observed_tokenizer_revision,
            observed_lens_repo=obs_lens.lens_repo,
            observed_lens_revision=obs_lens.observed_lens_revision,
            observed_lens_filename=obs_lens.lens_filename,
            lens_local_path=obs_lens.lens_local_path,
            observed_child_model_commit_hash="d" * 40,
        )

    # Model dtype mismatch (`float32` vs expected `bfloat16`) MUST fail!
    with pytest.raises(PinVerificationError, match="Model parameter dtype mismatch"):
        verify_artifact_pins(
            pins,
            observed_model_repo=obs_model.model_repo,
            observed_model_revision=obs_model.observed_model_revision,
            observed_tokenizer_repo=obs_model.tokenizer_repo,
            observed_tokenizer_revision=obs_model.observed_tokenizer_revision,
            observed_lens_repo=obs_lens.lens_repo,
            observed_lens_revision=obs_lens.observed_lens_revision,
            observed_lens_filename=obs_lens.lens_filename,
            lens_local_path=obs_lens.lens_local_path,
            expected_model_dtype="bfloat16",
            observed_model_dtypes=("torch.float32",),
        )

    # Verify Hub-mode `resolve_pinned_lens_artifacts` probes `qwen3.5-9b/lens_stamp.json` at exact revision
    probed_calls: list[tuple[str, str, str]] = []

    def _fake_hf_download_404(*, repo_id: str, filename: str, revision: str) -> str:
        probed_calls.append((repo_id, filename, revision))
        if filename.endswith("_stamp.json"):
            raise RemoteEntryNotFoundError(
                "404 stamp absent at revision",
                response=SimpleNamespace(status_code=404, headers={}, request=None),  # type: ignore[arg-type]
            )
        return str(lens_file)

    monkeypatch.setattr(model_adapter, "hf_hub_download", _fake_hf_download_404)
    hub_obs = resolve_pinned_lens_artifacts(
        lens_repo="koayon/jpp-lenses",
        lens_filename="qwen3.5-9b/lens.pt",
        lens_revision_sha=valid_lens_sha,
    )
    assert hub_obs.stamp_status == "absent_at_pinned_revision"
    assert ("koayon/jpp-lenses", "qwen3.5-9b/lens_stamp.json", valid_lens_sha) in probed_calls

    # Finding #6 (`BL-022`): Local cache miss (`LocalEntryNotFoundError`) or transient error MUST NOT
    # be misclassified as `absent_at_pinned_revision` and MUST fail `verify_artifact_pins`!
    def _fake_hf_download_local_miss(*, repo_id: str, filename: str, revision: str) -> str:
        del repo_id, revision
        if filename.endswith("_stamp.json"):
            raise LocalEntryNotFoundError("offline mode / not in local cache")
        return str(lens_file)

    monkeypatch.setattr(model_adapter, "hf_hub_download", _fake_hf_download_local_miss)
    miss_obs = resolve_pinned_lens_artifacts(
        lens_repo="koayon/jpp-lenses",
        lens_filename="qwen3.5-9b/lens.pt",
        lens_revision_sha=valid_lens_sha,
    )
    assert miss_obs.stamp_status == "unresolved_lookup_error"
    assert miss_obs.stamp_lookup_error is not None
    assert "LocalEntryNotFoundError" in miss_obs.stamp_lookup_error

    with pytest.raises(PinVerificationError, match="Unresolved upstream fitting stamp lookup"):
        verify_artifact_pins(
            pins,
            observed_model_repo=obs_model.model_repo,
            observed_model_revision=obs_model.observed_model_revision,
            observed_tokenizer_repo=obs_model.tokenizer_repo,
            observed_tokenizer_revision=obs_model.observed_tokenizer_revision,
            observed_lens_repo=miss_obs.lens_repo,
            observed_lens_revision=miss_obs.observed_lens_revision,
            observed_lens_filename=miss_obs.lens_filename,
            lens_local_path=miss_obs.lens_local_path,
            observed_stamp_status=miss_obs.stamp_status,
            observed_stamp_lookup_error=miss_obs.stamp_lookup_error,
        )

    # And when stamp IS present at pinned revision, `stamp_status == "present"`
    stamp_file = lens_snap / "qwen3.5-9b" / "lens_stamp.json"
    stamp_file.write_text(json.dumps({"stage": "fit-weights", "fitting_item_names": ["i1"]}))
    present_obs = resolve_pinned_lens_artifacts(
        lens_repo="koayon/jpp-lenses",
        lens_filename="qwen3.5-9b/lens.pt",
        lens_revision_sha=valid_lens_sha,
        local_lens_snapshot_dir=lens_snap,
    )
    assert present_obs.stamp_status == "present"
    assert present_obs.stamp_local_path == stamp_file


def test_p0_c2_observations_scorer_all_failure_branches() -> None:
    """`BL-022`: Require 10 unique finite zero-diff comparisons with all 7 band hooks exercised."""
    layers = [4, 8, 12, 16, 20, 24, 28]
    hooks_ok = {ly: 1 for ly in layers}
    good_obs = [
        P0C2PromptObservation(f"p_{i}", True, True, 0.0, dict(hooks_ok)) for i in range(10)
    ]

    v_ok = score_p0_c2_from_observations(good_obs, expected_layers=layers, required_prompts=10)
    assert v_ok.passed
    assert v_ok.max_abs_logit_diff == 0.0

    # Zero prompts & 9 prompts must fail (never vacuously pass max_diff=0.0!)
    assert not score_p0_c2_from_observations([], expected_layers=layers, required_prompts=10).passed
    assert not score_p0_c2_from_observations(
        good_obs[:9], expected_layers=layers, required_prompts=10
    ).passed

    # Duplicate prompt IDs must fail
    dup_obs = [*good_obs[:9], P0C2PromptObservation("p_0", True, True, 0.0, dict(hooks_ok))]
    assert not score_p0_c2_from_observations(dup_obs, expected_layers=layers, required_prompts=10).passed

    # NaN diff or non-finite logits must fail (never masked by `max(0.0, nan)`!)
    nan_obs = [*good_obs[:9], P0C2PromptObservation("p_9", True, False, float("nan"), dict(hooks_ok))]
    assert not score_p0_c2_from_observations(nan_obs, expected_layers=layers, required_prompts=10).passed

    # Unexercised hook on layer 28 must fail
    bad_hooks = dict(hooks_ok)
    bad_hooks[28] = 0
    unhooked_obs = [*good_obs[:9], P0C2PromptObservation("p_9", True, True, 0.0, bad_hooks)]
    assert not score_p0_c2_from_observations(
        unhooked_obs, expected_layers=layers, required_prompts=10
    ).passed

    # Non-zero logit diff must fail
    nonzero_obs = [*good_obs[:9], P0C2PromptObservation("p_9", True, True, 1e-5, dict(hooks_ok))]
    assert not score_p0_c2_from_observations(
        nonzero_obs, expected_layers=layers, required_prompts=10
    ).passed
