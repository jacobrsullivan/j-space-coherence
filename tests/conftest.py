"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import pytest

from jspace.tasks import WorldCatalog, build_world_catalog


@pytest.fixture(scope="session")
def session_v2_catalog() -> WorldCatalog:
    """Deterministic single-block synthetic world catalog using public test seed 101."""
    return build_world_catalog(master_seed=101, num_blocks=1)
