"""Environment-configurable repository and data root resolution."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Resolve the local data directory from `JSPACE_DATA_DIR` (default: `<repo>/data`)."""
    env_val = os.environ.get("JSPACE_DATA_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return REPO_ROOT / "data"


def runs_root() -> Path:
    """Resolve `<data_root>/runs`."""
    return data_root() / "runs"
