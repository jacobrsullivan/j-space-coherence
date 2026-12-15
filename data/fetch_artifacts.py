"""Download and SHA-256-verify off-repo Parquet/NPZ/NPY/Safetensors bundles for Papers 1, 2, and 3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from jspace.paths import REPO_ROOT, data_root

MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"
DEFAULT_HF_REPO = "jacobrsullivan/j-space-coherence-artifacts"

PAPER_MAP = {
    "e0": {"2026_e0_qualification"},
    "coupling": {"2026_causal_coupling"},
    "hybrid": {"2026_hybrid_cache"},
    "all": {"2026_e0_qualification", "2026_causal_coupling", "2026_hybrid_cache"},
}


def select_manifests(paper: str, manifests_dir: Path = MANIFESTS_DIR) -> list[dict]:
    allowed = PAPER_MAP[paper]
    selected = []
    for fp in sorted(manifests_dir.glob("*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        if payload.get("paper") in allowed:
            selected.append(payload)
    if not selected:
        raise RuntimeError(f"No manifests matched paper={paper!r} in {manifests_dir}")
    return selected


def verify_local_file(fp: Path, expected_size: int, expected_sha256: str) -> bool:
    if not fp.is_file() or fp.stat().st_size != expected_size:
        return False
    with fp.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest == expected_sha256


def sync_manifests(
    manifests: list[dict],
    target_root: Path,
    *,
    verify_only: bool = False,
    hf_repo: str = DEFAULT_HF_REPO,
) -> dict[str, int]:
    verified_files = 0
    downloaded_files = 0
    verified_bytes = 0

    for mf in manifests:
        run_id = mf["run_id"]
        subdir = mf.get("archive_root", "runs")
        for rel_name, meta in sorted(mf["artifacts"].items()):
            dest = target_root / subdir / run_id / rel_name
            if verify_local_file(dest, meta["size_bytes"], meta["sha256"]):
                verified_files += 1
                verified_bytes += meta["size_bytes"]
                continue
            if verify_only:
                raise FileNotFoundError(
                    f"Missing or mismatched artifact: {dest} (expected {meta['size_bytes']} B, sha256={meta['sha256'][:12]}...)"
                )

            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            remote_filename = f"{subdir}/{run_id}/{rel_name}"
            cached_path = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    repo_type="dataset",
                    filename=remote_filename,
                )
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_path, dest)
            if not verify_local_file(dest, meta["size_bytes"], meta["sha256"]):
                raise ValueError(f"Downloaded file failed SHA-256 verification: {dest}")
            downloaded_files += 1
            verified_files += 1
            verified_bytes += meta["size_bytes"]

    return {
        "manifests_checked": len(manifests),
        "files_verified": verified_files,
        "files_downloaded": downloaded_files,
        "bytes_verified": verified_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper",
        choices=("e0", "coupling", "hybrid", "all"),
        default="all",
        help="Which paper's artifact bundles to fetch/verify.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Destination root directory (defaults to $JSPACE_DATA_DIR or ./data).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=os.environ.get("JSPACE_HF_DATASET_REPO", DEFAULT_HF_REPO),
        help="Hugging Face dataset repository ID hosting the artifact bundles.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing local bundles against SHA-256 manifests without network downloads.",
    )
    args = parser.parse_args()

    target = args.data_dir if args.data_dir is not None else data_root()
    manifests = select_manifests(args.paper)
    report = sync_manifests(manifests, target, verify_only=args.verify_only, hf_repo=args.repo_id)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
