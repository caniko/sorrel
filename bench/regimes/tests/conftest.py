"""Shared pytest fixtures for isolated benchmark testing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.regimes.hygiene import HoldoutGuard, RegimeStore


@pytest.fixture
def isolated_store(tmp_path: Path) -> RegimeStore:
    """Return a clean isolated SQLite store inside pytest's tmp_path."""
    return RegimeStore(tmp_path / "regimes_results.sqlite")


@pytest.fixture
def isolated_guard(isolated_store: RegimeStore) -> HoldoutGuard:
    """Return a HoldoutGuard bound to an isolated tmp_path SQLite store."""
    return HoldoutGuard(isolated_store)
