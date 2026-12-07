"""Verify serialized development-only world catalog integrity and partition guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from jspace.paths import data_root
from jspace.schemas import PartitionAccessError
from jspace.tasks import (
    REDACTED_MASTER_SEED,
    build_world_catalog,
    export_serialized_catalog,
    load_serialized_catalog,
    verify_prompt_metalevel_satisfiability,
)


def test_e0_dev_catalog_integrity_and_redaction() -> None:
    cat_file = data_root() / "catalogs/e0_dev_catalog.json.gz"
    sums_file = data_root() / "catalogs/SHA256SUMS"
    expected_sha = next(
        line.split()[0]
        for line in sums_file.read_text(encoding="utf-8").splitlines()
        if line.endswith("e0_dev_catalog.json.gz")
    )
    cat = load_serialized_catalog(cat_file, expected_sha256=expected_sha)
    assert cat.master_seed == REDACTED_MASTER_SEED
    assert len(cat.worlds) == 200
    assert len(cat.prompts) == 2020
    assert len(cat.swap_pairs) == 420
    assert {w.split for w in cat.worlds} == {"dev_fit", "dev_eval"}
    assert {p.split for p in cat.prompts} == {"dev_fit", "dev_eval"}
    assert {s.split for s in cat.swap_pairs} == {"dev_fit", "dev_eval"}

    world_by_id = {w.world_id: w for w in cat.worlds}
    for prompt in cat.prompts[:25]:
        ev = verify_prompt_metalevel_satisfiability(world_by_id[prompt.world_id], prompt)
        assert ev.status == "ok"


def test_export_serialized_catalog_rejects_locked_splits_when_redacting(tmp_path: Path) -> None:
    full_cat = build_world_catalog(master_seed=101, num_blocks=1, development_only=False)
    with pytest.raises(PartitionAccessError):
        export_serialized_catalog(full_cat, tmp_path / "bad.json.gz", redact_master_seed=True)
