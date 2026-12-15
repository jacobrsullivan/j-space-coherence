"""Tier 2 offline archive replay for Paper 3: verifies all 8 bundles & recounts 150,656 raw endpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file

from jspace.paths import REPO_ROOT, data_root

PAPER_DIR = Path(__file__).resolve().parent
MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"
CLAIMS_PATH = PAPER_DIR / "tables" / "claims_summary.json"


def _verify_file(fp: Path, size_bytes: int, sha256: str) -> None:
    if not fp.is_file():
        raise FileNotFoundError(f"Missing artifact file: {fp}")
    actual_size = fp.stat().st_size
    if actual_size != size_bytes:
        raise ValueError(f"Size mismatch on {fp}: {actual_size} != {size_bytes}")
    with fp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(f"SHA-256 mismatch on {fp}: {digest} != {sha256}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root directory containing runs/ (defaults to $JSPACE_DATA_DIR or ./data).",
    )
    args = parser.parse_args()

    root = args.data_dir if args.data_dir is not None else data_root()
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    expected_counts: dict[str, int] = claims["bundle_observation_counts"]

    manifests = []
    for fp in sorted(MANIFESTS_DIR.glob("*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        if payload.get("paper") == "2026_hybrid_cache":
            manifests.append(payload)

    if len(manifests) != 8:
        raise RuntimeError(f"Expected 8 Paper 3 manifests, found {len(manifests)}")

    verified_files = 0
    verified_bytes = 0
    recounted_rows: dict[str, int] = {}

    for mf in manifests:
        run_id = mf["run_id"]
        run_dir = root / mf.get("archive_root", "runs") / run_id
        for rel, meta in sorted(mf["artifacts"].items()):
            fp = run_dir / rel
            _verify_file(fp, int(meta["size_bytes"]), meta["sha256"])
            verified_files += 1
            verified_bytes += int(meta["size_bytes"])

        if run_id == "paper3_cache_parity_20261211_v2":
            tensors = load_file(str(run_dir / "hidden.safetensors"), device="cpu")
            if not tensors or not all(torch.isfinite(t.float()).all() for t in tensors.values()):
                raise ValueError("Non-finite or empty hidden.safetensors in parity bundle")
            continue

        obs_fp = run_dir / "observations.parquet"
        if obs_fp.is_file():
            recounted_rows[run_id] = pq.read_metadata(obs_fp).num_rows
        else:
            total_split_rows = 0
            for rel in mf["artifacts"]:
                if rel.endswith(".parquet"):
                    total_split_rows += pq.read_metadata(run_dir / rel).num_rows
            recounted_rows[run_id] = total_split_rows

    if recounted_rows != expected_counts:
        raise ValueError(f"Endpoint count mismatch: {recounted_rows} != {expected_counts}")

    total_obs = sum(recounted_rows.values())
    if total_obs != int(claims["total_campaign_observations"]):
        raise ValueError(f"Total campaign endpoint mismatch: {total_obs}")

    report = {
        "bundles_verified": len(manifests),
        "bytes_verified": verified_bytes,
        "endpoint_counts": recounted_rows,
        "files_verified": verified_files,
        "total_endpoints_verified": total_obs,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
