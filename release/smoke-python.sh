#!/usr/bin/env bash
# Linux CI for sorrel-py: install the release wheel (downloaded to
# $SIMIT_TARGET_SMOKE_DIR) with its nwb and neuroconv extras into a fresh
# venv and run crates/sorrel-py/python/tests from the repo root.
#
# CI requires the CLI installed by the wheel. Set SORREL_NWB_BIN locally to
# enable CLI interop tests or in CI to override the bundled sorrel executable.
#
#   SIMIT_TARGET_SMOKE_DIR=<dir with the .whl> release/smoke-python.sh
set -euo pipefail
dir=${SIMIT_TARGET_SMOKE_DIR:?set SIMIT_TARGET_SMOKE_DIR to the directory holding the wheel}
wheels=("$dir"/sorrel_ephys-*-manylinux*_x86_64.whl)
[ -f "${wheels[0]}" ] || { echo "no sorrel_ephys manylinux wheel in $dir" >&2; exit 1; }
command -v uv >/dev/null || pipx install uv
export PATH="$HOME/.local/bin:$PATH"
venv=$(mktemp -d)/venv
uv venv --python 3.12 "$venv"
# hdmf-zarr<0.14: neuroconv 0.10.2 still uses the zarr 2 API.
uv pip install --python "$venv/bin/python" "${wheels[0]}[nwb,neuroconv]" \
  "neuroconv==0.10.2" "hdmf-zarr<0.14" nwbinspector spikeinterface scipy pytest
if [[ ! -v SORREL_NWB_BIN && ( ${CI:-} == true || ${CI:-} == 1 ) ]]; then
  SORREL_NWB_BIN="$venv/bin/sorrel"
fi
if [[ -v SORREL_NWB_BIN ]]; then
  if [[ ! -f "$SORREL_NWB_BIN" || ! -x "$SORREL_NWB_BIN" ]]; then
    echo "SORREL_NWB_BIN is not an executable file: $SORREL_NWB_BIN" >&2
    exit 1
  fi
  SORREL_NWB_BIN=$(realpath -- "$SORREL_NWB_BIN")
  export SORREL_NWB_BIN
fi
"$venv/bin/python" -m pytest crates/sorrel-py/python/tests -q -rA

# SpikeInterface floor: 0.104 is the first release whose apply_curation
# accepts sorrel's list form (SequentialCuration) for merges/splits. Pin it
# in its own venv — the suite above resolved the newest release.
minvenv=$(mktemp -d)/venv
uv venv --python 3.12 "$minvenv"
uv pip install --python "$minvenv/bin/python" "${wheels[0]}[spikeinterface,nwb]" \
  "spikeinterface==0.104.0" scipy pytest
"$minvenv/bin/python" -m pytest crates/sorrel-py/python/tests/test_si_curation.py -q -rA
