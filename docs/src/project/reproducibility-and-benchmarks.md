# Reviewer Quickstart & Reproducibility Guide

This guide gives peer reviewers and pipeline maintainers a concise,
end-to-end path to install Sorrel `0.6.0`, verify SpikeInterface and NWB
round-trips, audit headless QC / MCP / branching journal workflows, and
reproduce the benchmark and parity suites in this repository.

## 1. One-command installation (`0.6.0`)

Pick the route that matches your environment:

- **Prebuilt native binaries** (Linux x86_64/ARM64, macOS Apple silicon, Windows x64/ARM64):
  download from the [`0.6.0` GitHub Release](https://github.com/caniko/sorrel/releases/tag/0.6.0)
  (bundles HDF5, Zarr, DANDI streaming, and `phy-export`). Verify checksums
  with `SHA256SUMS.txt` / `SHA256SUMS.txt.minisig` and Sigstore bundles (see
  [Installation](../getting-started/installation.md#windows)).
- **Nix flake**:
  ```bash
  nix run github:caniko/sorrel -- --version
  # Or from a local checkout:
  nix build .#sorrel
  ```
- **Cargo** (requires a C compiler and CMake ≥ 3.26 for bundled HDF5; add
  `--no-default-features` to drop HDF5 and `phy-export`):
  ```bash
  cargo build --release -p sorrel
  ```
- **Python (`sorrel-py`, PyPI distribution `sorrel-ephys`)**:
  ```bash
  # Prebuilt wheel (includes the GUI binary on Linux x86_64/aarch64, macOS arm64, Windows x64)
  pip install "sorrel-ephys[spikeinterface,nwb]"
  # Optional NeuroConv data interface:
  pip install "sorrel-ephys[neuroconv]"
  ```
  To build `sorrel-py` editable from source inside an active virtual environment:
  ```bash
  cd crates/sorrel-py
  python -m pip install "maturin>=1.4,<2"
  maturin develop --release --locked
  ```

Check GPU compute parity on the host (optional; trace preprocessing falls back
to CPU automatically if no compute-capable adapter is present):

```bash
sorrel gpu-check
```

## 2. SpikeInterface `curation.json` and PyNWB / NeuroConv round-trips

### End-to-end Python workflow

```python
from datetime import datetime, timezone
import spikeinterface.core as si
import sorrel

# 1. Open a SpikeInterface SortingAnalyzer (object or binary_folder path)
analyzer = si.load_sorting_analyzer("path/to/sorting_analyzer")
session = sorrel.open_sorting_analyzer(analyzer)
session.set_label(0, "good")
session.merge([1], 2)
child = session.split(3, [0, 1, 2])

# 2. Export SpikeInterface Curation / SequentialCuration JSON (verifies representability)
curation_doc = sorrel.export_curation_json(session, out_path="curated_curation.json")
session.save()
analyzer_dir = session.path
del session  # release the single-writer journal lock

# 3. Apply the Sorrel journal back onto a SpikeInterface Sorting or SortingAnalyzer
curated = sorrel.apply_sorrel_journal_to_sorting(analyzer, analyzer_dir)

# 4. Write curated units + provenance + QC metrics into an NWBFile (requires pynwb)
from pynwb import NWBFile, NWBHDF5IO

nwbfile = NWBFile("session", "id-1", datetime(2026, 1, 1, tzinfo=timezone.utc))
units = sorrel.export_nwb_units(analyzer_dir, nwbfile, starting_time=0.0)
with NWBHDF5IO("curated.nwb", "w") as io:
    io.write(nwbfile)
```

For NeuroConv pipelines, `sorrel.neuroconv.SorrelSortingInterface(folder_path=...)`
drops directly into a `ConverterPipe` alongside a recording interface (see
[Integrations — NeuroConv](../usage/integrations.md#neuroconv)).

### Running the Python round-trip test suite

From the repository root (with `uv` or an active Python 3.12+ virtualenv):

```bash
# Minimal tests (no optional extras required: in-process Session, workflows, Janus bundles).
# Run with `sorrel-ephys` installed from a wheel or after `maturin develop --release --locked`
# in `crates/sorrel-py`:
python -m pytest \
  crates/sorrel-py/python/tests/test_session.py \
  crates/sorrel-py/python/tests/test_workflows.py \
  crates/sorrel-py/python/tests/test_bundle.py

# Full SpikeInterface + PyNWB + NeuroConv round-trip suite
uv venv --python-preference only-managed --python 3.12 .venv
uv pip install --python .venv/bin/python pip "maturin>=1.4,<2" pytest \
  pynwb "neuroconv==0.10.2" "hdmf-zarr<0.14" nwbinspector spikeinterface scipy
(cd crates/sorrel-py && VIRTUAL_ENV=$PWD/../../.venv PATH=$PWD/../../.venv/bin:$PATH \
  maturin develop --release --locked)
.venv/bin/python -m pytest crates/sorrel-py/python/tests
```

The test suite verifies lossless unit-ID preservation (dense, sparse integer,
and string-mapped SpikeInterface unit IDs such as `"unit_a"` and `"007"`),
multi-step merge/split lineage export, equal-frame split representability
guards, PyNWB `Units` validation (`nwbinspector`), and NeuroConv conversion.

## 3. Headless QC, MCP, and branching journal audits

Copy the synthetic phy fixture to a scratch directory so the repository copy
stays clean, then exercise the headless CLI pipeline:

```bash
cp -r release/fixtures/tiny-phy /tmp/sorrel-review-phy

# Dataset summary, QC export (cluster_qc.tsv + cluster_qc.json + provenance), suggestions, HTML report
sorrel describe /tmp/sorrel-review-phy --json
sorrel qc /tmp/sorrel-review-phy --out /tmp/sorrel-review-qc
sorrel suggest /tmp/sorrel-review-phy --json
sorrel report /tmp/sorrel-review-phy --out /tmp/sorrel-review-report.html

# Inspect MCP tool surface and run a one-shot compact brief headlessly
sorrel mcp tools
sorrel call /tmp/sorrel-review-phy brief '{"level": 1}'

# Audit and replay the branching v3 curation journal
sorrel journal dump /tmp/sorrel-review-phy/sorrel.journal --json
sorrel journal stats /tmp/sorrel-review-phy --format json
sorrel journal audit-card /tmp/sorrel-review-phy --out /tmp/curation_audit.json
sorrel journal replay /tmp/sorrel-review-phy --out /tmp/sorrel-replayed
```

To test live co-curation with an LLM agent without a window, run
`sorrel run --headless /tmp/sorrel-review-phy` in one terminal and attach an
MCP client with `sorrel mcp /tmp/sorrel-review-phy` (or inspect registration
snippets via `sorrel mcp config --client claude|codex|json`). In the desktop
GUI, switching the top agent strip to **Propose** (`AgentPolicy::ProposeOnly`)
routes agent edits to the **Proposals** pane and `.sorrel/proposals.jsonl` for
human sign-off.

To evaluate `0.6.0` fragment re-homing or bounded local sorter reruns on a
recording with raw traces:

```bash
sorrel rehome <DATA_DIR> --cluster <ID> --json          # dry run; add --apply to journal
sorrel rerun --list-sorters                             # check local SpikeInterface sorters
sorrel rerun <DATA_DIR> --cluster <ID> --preflight-only # verify crop and anchors first
```

## 4. Reproducing scientific parity & manuscript benchmarks

### Scientific metric parity (SpikeInterface / Bombcell / `diptest`)

Offline numeric parity against SpikeInterface 0.106, Bombcell 0.94, and
`diptest` 0.12 runs with Cargo (no Python needed at test time):

```bash
cargo test -p sorrel-compute --test si_metric_parity
```

To regenerate the golden fixtures under
`crates/sorrel-compute/tests/fixtures/si_golden/` from the pinned Python
references:

```bash
uv run scripts/parity/generate_si_golden.py
```

### Curation operations & content-addressed cache microbenchmarks

Measures session open, fsynced `DiskJournal` vs. `InMemoryJournal` commits,
ACG/CCG disk-cache hit vs. miss scaling, selective post-edit cache retention,
and `brief` L1–L3 encoding throughput:

```bash
cargo bench -p sorrel-data --bench curation_ops_scale -- --test --nocapture

# Scale up to 40M spikes (ensure sufficient RAM) and optionally record JSONL receipts:
SORREL_BENCH_SCALE=40m SORREL_BENCH_OUT_JSONL=/tmp/curation_ops_40m.jsonl \
  cargo bench -p sorrel-data --bench curation_ops_scale -- --test --nocapture
```

### GPU / UI frame-profile benchmark

Runs deterministic synthetic 4-channel and multi-channel probes through the
wgpu/egui render path:

```bash
cargo test -p sorrel-ui --test frame_profile_bench -- --nocapture

# Extended scaling sweep with JSON frame report:
SORREL_PROFILE_BENCH_SCRIPT=scaling:100 SORREL_PROFILE_FRAMES_JSON=/tmp/frame_profile.json \
  cargo test -p sorrel-ui --test frame_profile_bench -- --nocapture
```

### Head-to-head systems efficiency benchmark (`sorrel.sysbench/v1`)

Compares the release `sorrel` binary against `phy2`, SpikeInterface
`SortingAnalyzer`, pure-Python `.ntt` loading, and optional external MClust
receipts with cold vs. warm page-cache separation (`posix_fadvise` + Linux
`mincore`), `/proc/<pid>/smaps_rollup` memory separation (`Private_Dirty` vs.
reclaimable mmap pages), and explicit `fsync` durability parity:

```bash
python3 scripts/sysbench/run_head_to_head.py --help
```

### Double-blind curation bench (`--features dev`)

Derived non-identifying bench results live in `bench/results.sqlite` (Git LFS;
verify with `git lfs ls-files`). Build the dev-mode CLI to query the database
or run blinded `sorrel blind` / `sorrel diff --root` evaluations (see
[`bench/README.md`](https://github.com/caniko/sorrel/blob/trunk/bench/README.md)
and [CLI Reference — Blind bench](../getting-started/cli.md#blind-bench)):

```bash
cargo build --release -p sorrel --features dev
./target/release/sorrel dev db status
```
