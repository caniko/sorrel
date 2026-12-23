"""Ensure the repository root is on sys.path so `pytest bench/coauthor_study/tests/`
works cleanly without requiring `PYTHONPATH=.` or modifying `bench/__init__.py`.
"""

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
