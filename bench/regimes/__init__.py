"""Sorrel 3-Regime Curation Benchmark Suite.

Implements leakage-proof, provenance-pinned evaluation across three regimes:
  1. Regime 1 — Biophysical (MEArec) & Hybrid-Injected Neuropixels Ground Truth
  2. Regime 2 — Multi-Rater Neuropixels 1.0/2.0 with Human Inter-Rater Ceiling
  3. Regime 3 — Legacy Tetrode Geometric Ceiling & `rehome + rerun` Recovery

Preserves the 3-blind benchmark hygiene principles documented in `bench/README.md`:
  - Provenance-pinned scorer hash
  - Explicit dev vs. sealed holdout split with audited holdout query counter
  - Immutable SQLite run receipts & hash-chained holdout ledger
  - Strict isolation from historical `bench/results.sqlite` and `bench/variants/**`
"""

from __future__ import annotations

SCHEMA_VERSION = "sorrel.regime_eval_summary/v1"
SCORER_VERSION = "regimes-scorer-1.0.0"
DEFAULT_DB_RELPATH = "bench/regimes/regimes_results.sqlite"

__all__ = [
    "SCHEMA_VERSION",
    "SCORER_VERSION",
    "DEFAULT_DB_RELPATH",
]
