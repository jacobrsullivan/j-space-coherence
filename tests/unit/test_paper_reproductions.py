"""Unit tests verifying Tier 1 table reproductions and public manifest integrity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from jspace.paths import REPO_ROOT


def test_paper1_tables_check() -> None:
    script = REPO_ROOT / "papers" / "2026_e0_qualification" / "reproduce_tables.py"
    res = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Paper 1 reproduce_tables.py --check failed:\n{res.stdout}\n{res.stderr}"


def test_paper2_tables_check() -> None:
    script = REPO_ROOT / "papers" / "2026_causal_coupling" / "reproduce_tables.py"
    if not script.is_file():
        pytest.skip("Paper 2 package not present on v1.0.0-e0-qualification tag")
    res = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Paper 2 reproduce_tables.py --check failed:\n{res.stdout}\n{res.stderr}"


def test_all_manifests_schema_and_counts() -> None:
    sys.path.insert(0, str(REPO_ROOT / "data"))
    import fetch_artifacts  # noqa: PLC0415

    e0_mfs = fetch_artifacts.select_manifests("e0")
    assert len(e0_mfs) == 10
    has_p2 = (REPO_ROOT / "papers" / "2026_causal_coupling").is_dir()
    all_mfs = fetch_artifacts.select_manifests("all")
    if has_p2:
        p2_mfs = fetch_artifacts.select_manifests("coupling")
        assert len(p2_mfs) == 42
        assert len(all_mfs) == 52
    else:
        assert len(all_mfs) == 10

    for mf in all_mfs:
        assert mf["run_id"]
        assert mf["archive_root"] in {"runs", "derivatives"}
        assert len(mf["artifacts"]) >= 1
        for rel, meta in mf["artifacts"].items():
            assert len(meta["sha256"]) == 64
            assert meta["size_bytes"] >= 0
            assert ".." not in Path(rel).parts
