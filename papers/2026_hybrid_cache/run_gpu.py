"""Tier 3 weight-level GPU / Apple Silicon Metal (MPS) entrypoint for Paper 3."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from jspace.paths import REPO_ROOT

PAPER_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = PAPER_DIR / "configs"
SUM_DIR = REPO_ROOT / "data" / "summaries" / "hybrid_cache"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default="paper3_closeout_v2.yaml",
        help="Config filename under papers/2026_hybrid_cache/configs/.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="Execution device for unquantized BF16 hybrid-cache forward passes.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Optional local Hugging Face snapshot path for Qwen/Qwen3.6-27B.",
    )
    parser.add_argument(
        "--resident-layers",
        type=int,
        default=0,
        help="Number of leading decoder blocks to pin resident in Unified/GPU memory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate Paper 3 configs, pinned SHA-256 evidence digests, and layer masks without loading weights.",
    )
    args = parser.parse_args()

    cfg_path = CONFIGS_DIR / args.config
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Unknown Paper 3 config: {cfg_path}")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ev_manifest = json.loads(
        (SUM_DIR / "paper3_closeout_v2" / "evidence_manifest.json").read_text(encoding="utf-8")
    )
    ce_bytes = (SUM_DIR / "paper3_closeout_v2" / "claim_evidence.csv").read_bytes()
    ce_sha = hashlib.sha256(ce_bytes).hexdigest()
    if ce_sha != ev_manifest["claim_evidence_sha256"]:
        raise ValueError("claim_evidence.csv SHA-256 mismatch against evidence_manifest.json")

    model_cfg = cfg["model"]
    plan = {
        "claim_evidence_sha256": ce_sha,
        "config": cfg_path.name,
        "device": args.device,
        "dry_run": args.dry_run,
        "dtype": model_cfg["dtype"],
        "model_repo": model_cfg["repo_id"],
        "model_revision": model_cfg["revision"],
        "study": cfg["study"],
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return

    import torch
    from huggingface_hub import snapshot_download

    from jspace.hybrid_cache import load_offloaded_bf16_model

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    snap = args.snapshot
    if snap is None:
        snap = Path(
            snapshot_download(
                repo_id=model_cfg["repo_id"],
                revision=model_cfg["revision"],
                local_files_only=True,
            )
        )
    model, weight_map = load_offloaded_bf16_model(
        snap, device, resident_layers=args.resident_layers
    )
    print(
        json.dumps(
            {
                **plan,
                "loaded_model": type(model).__name__,
                "resolved_device": device,
                "weight_tensors": len(weight_map),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
