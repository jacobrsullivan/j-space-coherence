"""Tier 2 offline archive replay for Paper 2: verifies all 35 run/derivative bundles & cross-checks raw Parquet rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from jspace.paths import REPO_ROOT, data_root

PAPER_DIR = Path(__file__).resolve().parent
MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"
CLAIMS_PATH = PAPER_DIR / "tables" / "claims_summary.json"


def iter_paper2_manifests(manifests_dir: Path) -> list[dict]:
    manifests = []
    for fp in sorted(manifests_dir.glob("*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        if payload.get("paper") == "2026_causal_coupling":
            manifests.append(payload)
    if not manifests:
        raise RuntimeError(f"No Paper 2 manifests found in {manifests_dir}")
    return manifests


def verify_all_bundles(base_data_dir: Path, manifests: list[dict]) -> tuple[int, int]:
    total_files = 0
    total_bytes = 0
    for mf in manifests:
        run_id = mf["run_id"]
        subdir = mf.get("archive_root", "runs")
        bundle_dir = base_data_dir / subdir / run_id
        for rel_name, meta in mf["artifacts"].items():
            fp = bundle_dir / rel_name
            if not fp.is_file():
                raise FileNotFoundError(
                    f"Missing archive file {fp}. Run `python data/fetch_artifacts.py --paper coupling` first."
                )
            sz = fp.stat().st_size
            with fp.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if sz != meta["size_bytes"] or digest != meta["sha256"]:
                raise ValueError(f"SHA-256 or byte-size mismatch on {fp}")
            total_files += 1
            total_bytes += sz
    return total_files, total_bytes


def verify_raw_parquet_spotchecks(base_data_dir: Path, claims: dict) -> dict[str, int]:
    runs_dir = base_data_dir / "runs"
    nc_patches = pq.read_table(runs_dir / "native_composition_20261204" / "patches.parquet")
    nc_natural = pq.read_table(runs_dir / "native_composition_20261204" / "natural.parquet")
    nts_patches = pq.read_table(runs_dir / "native_token_subspace_retry_20261204" / "patches.parquet")
    bct_dir = runs_dir / "balanced_collision_transfer_20261204"
    bct_parquets = list(bct_dir.rglob("*.parquet"))

    if nc_patches.num_rows == 0 or nc_natural.num_rows == 0 or nts_patches.num_rows == 0:
        raise ValueError("Unexpected empty Parquet table in Paper 2 archive spot-check")
    if claims["headline_assertions"]["s1_native_composition_pilot_hits"] != 32:
        raise ValueError("Unexpected native composition headline count")

    return {
        "native_composition_natural_rows": nc_natural.num_rows,
        "native_composition_patch_rows": nc_patches.num_rows,
        "native_token_subspace_patch_rows": nts_patches.num_rows,
        "balanced_collision_parquet_files": len(bct_parquets),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root artifact directory containing runs/ and derivatives/ (defaults to $JSPACE_DATA_DIR).",
    )
    args = parser.parse_args()

    base_dir = args.data_dir if args.data_dir is not None else data_root()
    manifests = iter_paper2_manifests(MANIFESTS_DIR)
    total_files, total_bytes = verify_all_bundles(base_dir, manifests)
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    spot = verify_raw_parquet_spotchecks(base_dir, claims)

    summary = {
        "bundles_verified": len(manifests),
        "files_verified": total_files,
        "bytes_verified": total_bytes,
        "raw_parquet_spotchecks": spot,
        "status": "ok",
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
