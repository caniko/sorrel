"""Self-contained empirical data-collection toolkit for the Sorrel co-author study.

All modules operate offline on a wet-lab workstation without transmitting raw
multi-GB `.dat`/NWB recordings. Core numerical and binary I/O routines run in
pure Python 3 (stdlib only) and transparently accelerate when `numpy`, `scipy`,
or `msgpack` are installed.
"""

__all__ = [
    "SCHEMA_VERSION",
    "TOOLKIT_VERSION",
    "IDLE_GAP_CAPS_S",
]

TOOLKIT_VERSION = "1.0.0"
SCHEMA_VERSION = "coauthor_summary.v1"
IDLE_GAP_CAPS_S = (60, 180, 300)
