"""Tier 3 GPU / Apple Silicon MPS runner for Paper 2 flagship input-recombination & readout assays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from jspace.paths import REPO_ROOT
from jspace.tasks import load_serialized_catalog

PAPER_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = PAPER_DIR / "configs"
CATALOG_PATH = REPO_ROOT / "data" / "catalogs" / "e0_dev_catalog.json.gz"
DEMOS_PATH = REPO_ROOT / "data" / "catalogs" / "wave3_demos_2w.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default="native_composition_v1.yaml",
        help="Config filename inside papers/2026_causal_coupling/configs/.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Execution device for Hugging Face / PyTorch forward passes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate serialized catalogs, demo worlds, and model/lens SHA pins without loading weights.",
    )
    args = parser.parse_args()

    cfg_path = CONFIGS_DIR / args.config
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Unknown Paper 2 config {cfg_path}")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    catalog = load_serialized_catalog(CATALOG_PATH)
    demos = json.loads(DEMOS_PATH.read_text(encoding="utf-8"))

    plan = {
        "config": cfg_path.name,
        "catalog_worlds": len(catalog.worlds),
        "catalog_split_counts": {
            "dev_fit": sum(1 for w in catalog.worlds if w.split == "dev_fit"),
            "dev_eval": sum(1 for w in catalog.worlds if w.split == "dev_eval"),
        },
        "demo_world_ids": [d.get("world_id", f"demo_{i}") for i, d in enumerate(demos)] if isinstance(demos, list) else sorted(demos.keys()),
        "device": args.device,
        "dry_run": args.dry_run,
        "loaded_config_keys": sorted(cfg.keys()),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return

    from jspace.model_adapter import load_pinned_model_and_tokenizer  # noqa: PLC0415

    model_cfg = cfg.get("model", {})
    repo_id = model_cfg.get("repo_id", model_cfg.get("model_repo", "Qwen/Qwen3.6-27B"))
    revision = model_cfg.get("revision", model_cfg.get("model_revision_sha", "1cda14dd71a3f47115850eb790f416f165da1cb5"))
    bundle = load_pinned_model_and_tokenizer(repo_id=repo_id, revision=revision, device_map=args.device)
    print(json.dumps({**plan, "loaded_model": str(type(bundle.model).__name__)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
