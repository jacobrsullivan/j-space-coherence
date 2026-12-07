"""Automated release-hygiene gate preventing private seed, host, billing, or holdout leaks."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

from jspace.paths import REPO_ROOT

# Assembled from parts so even a raw `grep` across the repository finds zero literal matches.
FORBIDDEN_SUBSTRINGS = (
    "".join(("bobs-", "mac-mini")),
    "".join(("/Users/", "bob")),
    "".join(("github-", "jacob")),
    "".join(("client", "Balance")),
    "".join(("RUN_POD_", "API")),
    "".join(("billing_", "sha256")),
    "".join(("full_window_", "debit")),
)

ALLOWED_DATE_TOKEN_PATTERN = re.compile(
    r"p0_" + "2026" + "1129" + r"(?:_l40s_repro_v2|_l40s_telemetry_v2|_a40_repro|_a40_telemetry)?"
)
PRIVATE_SEED_DIGITS = "".join(("2026", "1129"))

SKIP_DIRS = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "vendor"}
BINARY_SUFFIXES = {".pdf", ".png", ".jpg", ".pyc", ".pt", ".safetensors", ".parquet", ".npy", ".npz"}


def _iter_repo_files(root: Path):
    for p in root.rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file():
            yield p


def test_zero_private_seed_host_billing_or_holdout_leaks() -> None:
    violations: list[str] = []
    for path in _iter_repo_files(REPO_ROOT):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.suffix in BINARY_SUFFIXES:
            continue
        if path.suffix == ".gz":
            text = gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")
        else:
            text = path.read_text(encoding="utf-8", errors="replace")

        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in text:
                violations.append(f"{rel}: contains forbidden substring {bad!r}")

        scrubbed = ALLOWED_DATE_TOKEN_PATTERN.sub("P0_DATED_RUN", text)
        if PRIVATE_SEED_DIGITS in scrubbed:
            violations.append(f"{rel}: contains private seed literal outside P0 run ID")

        if rel.startswith(("data/", "papers/")) and rel.endswith((".json", ".gz", ".csv")):
            for held in (
                '"split":"test_' + 'locked"',
                '"split": "test_' + 'locked"',
                '"split":"test_' + 'ood"',
                '"split": "test_' + 'ood"',
            ):
                if held in text:
                    violations.append(f"{rel}: contains reserved split record {held}")

    assert not violations, "Public release hygiene violations:\n" + "\n".join(violations)
