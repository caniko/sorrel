#!/usr/bin/env bash
# Reproducible isolated `uv` venv setup for head-to-head competitors (`phy2`, `spikeinterface`,
# `h5py`, `zarr`, `pynwb`, `vispy`, `PyQt5`).
#
# Usage:
#   bash scripts/sysbench/setup_competitors_uv.sh [VENV_DIR]
#   python3 scripts/sysbench/run_head_to_head.py \
#     --competitor-python "${VENV_DIR}/bin/python" \
#     --out /tmp/sysbench_results.json
set -euo pipefail

VENV_DIR="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/sorrel-sysbench-competitors-venv}"
PYTHON_SPEC="${SORREL_SYSBENCH_PYTHON:-3.11}"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: 'uv' not found in PATH. Install uv (https://docs.astral.sh/uv/) or use scripts/sysbench/env_competitors.yml." >&2
  exit 1
fi

echo "[sysbench] Creating isolated competitor venv at: ${VENV_DIR} (python ${PYTHON_SPEC})"
uv venv --python "${PYTHON_SPEC}" "${VENV_DIR}"

echo "[sysbench] Installing numpy, scipy, pandas, h5py, zarr, pynwb, phy2, spikeinterface, vispy, PyQt5..."
uv pip install --python "${VENV_DIR}/bin/python" \
  "numpy>=1.26,<2.2" \
  "scipy>=1.11" \
  "pandas>=2.1" \
  "h5py>=3.10" \
  "zarr>=2.16,<3" \
  "numcodecs>=0.12" \
  "PyQt5>=5.15" \
  "vispy>=0.14" \
  "phylib>=2.4" \
  "phy>=2.0b6" \
  "spikeinterface[full]>=0.101" \
  "pynwb>=2.8" \
  "hdmf-zarr>=0.9"

echo "[sysbench] Verifying installed competitor versions:"
"${VENV_DIR}/bin/python" -c '
for mod in ["numpy", "h5py", "zarr", "phy", "phylib", "spikeinterface", "pynwb", "vispy"]:
    m = __import__(mod)
    ver = getattr(m, "__version__", "ok")
    print(f"  {mod}: {ver}")
'
echo "[sysbench] Done. Pass --competitor-python ${VENV_DIR}/bin/python to scripts/sysbench/run_head_to_head.py"
