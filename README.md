# Sorrel

<!-- simit:badges:start -->

[![CI](https://github.com/caniko/sorrel/actions/workflows/ci.yaml/badge.svg)](https://github.com/caniko/sorrel/actions/workflows/ci.yaml) [![Release](https://img.shields.io/github/v/release/caniko/sorrel)](https://github.com/caniko/sorrel/releases) [![PyPI](https://img.shields.io/pypi/v/sorrel-ephys)](https://pypi.org/project/sorrel-ephys/) [![crates.io](https://img.shields.io/crates/v/sorrel)](https://crates.io/crates/sorrel) [![Docs](https://img.shields.io/badge/docs-sorrel.beloda.co-6f42c1)](https://sorrel.beloda.co/docs/) [![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-2ea44f)](LICENSE-MIT)

<!-- simit:badges:end -->

<p align="center"><img src="assets/showcase/hero.webp" alt="Sorrel's curation workspace: cluster table, waveforms, CCGs, quality metrics, trace and raster, with the 3D feature space and probe map floating alongside" width="100%"></p>

Native, high-performance GUI for manual curation of spike-sorted electrophysiology data. More views in the [gallery](https://sorrel.beloda.co/#gallery).

## Released (`0.6.0`)

[Download `0.6.0`](https://github.com/caniko/sorrel/releases/tag/0.6.0) for
Linux (x86_64 and ARM64), macOS (Apple silicon), or Windows (x64 and ARM64).
Alongside Kilosort / phy2 and SpikeInterface `SortingAnalyzer` curation, `0.6.0` ships:

- **Donor-scoped fragment re-homing (`sorrel rehome`)**: scores split-out or suspect fragments against nearby units using live shank-referenced waveforms, cross-fitted time-local templates, and donor-specific cross-refractory / observation-opportunity checks; commits whole moves as `Merge` and coherent subsets as one atomic, undoable `Batch([Split, Merge])` via the CLI, MCP (`rehome_candidates`, `apply_rehome`), or **Re-home** pane.
- **Advisory bounded local sorter rerun (`sorrel rerun`)**: runs modern non-MATLAB SpikeInterface sorters (`lupin`, `kilosort4`, `dartsort`, `vanillasort`, `rtsort`, `spykingcircus2`, `tridesclous2`, `mountainsort5`, `simple`) on a verified padded crop with explicit GPU/CPU/MPS device routing, global one-to-one core correspondence, process-group / Windows Job Object cancellation, and core-only handoff back into `apply_rehome` (also exposed in the **Second opinion** UI).
- **Live `janus-bundle/v1` generative inspection & refits**: compare recorded signal, fitted model, and residual in spike-band or per-shank CMR view; preview alternative events; run non-blocking live refits in the GUI via `--refit-cmd` or `--refit-socket` (or synchronous Python refit callbacks via `BundleSession.set_refit_handler()`), recorded as undoable `ApplyRefitPatch` edits; save and replay edits in `curation_journal.jsonl`.
- **[Neuralynx `.ntt` tetrodes](docs/src/usage/backends.md#neuralynx-tetrode-files)**: run `sorrel open TT1.ntt` or drop the file onto Sorrel. Waveforms are calibrated to µV; select cluster `0`, lasso spikes in Features, and press `K` to cut units from the unsorted pool while keeping per-tetrode journals beside the untouched source.
- **NWB HDF5/Zarr + DANDI HTTPS streaming**: bundled HDF5 and local NWB-Zarr v2 readers preserve unit IDs, electrode mappings, signal scaling, and sample clocks; read-only HTTPS range streaming supports DANDI NWB and NWB-Zarr assets with local journals and layout-aware remote trace deferral. Curated NWB Units export works via `sorrel export-nwb`, PyNWB (`sorrel.export_nwb_units` / `sorrel.nwb.add_units_to_nwbfile`), or NeuroConv, alongside SpikeInterface `curation.json` round-trips.
- **Branching v3 provenance journals**: append-only tree journals (`FORMAT_VERSION = 3`) record parent, actor, timestamp, head moves, and save seals so editing after an undo opens a branch without discarding prior history; inspect and audit with `sorrel journal dump|stats|audit-card|replay`.
- **`ProposeOnly` MCP co-curation**: `sorrel mcp` attaches to the running GUI or `sorrel run --headless`; switching the GUI agent strip to **Propose** (`AgentPolicy::ProposeOnly`) queues agent edits in the **Proposals** pane and `.sorrel/proposals.jsonl` for human review while refusing bypass or destructive mutations.
- Askama-based HTML reports (`sorrel report`), matched-filter spike rescue (`sorrel rescue`), and a reader for legacy MATLAB v7.3 `rez.mat` files.

Default CLI builds bundle HDF5 and enable `hdf5`, `zarr`, `dandi`, and
`phy-export`. See the [integration guide](docs/src/usage/integrations.md) and the
[reviewer quickstart & reproducibility guide](docs/src/project/reproducibility-and-benchmarks.md).

Sorrel is built around **zero-cost abstractions**: the entire core is generic over a `DataProvider` trait, monomorphised at compile time, so hot paths (downsampling, vertex generation, journaling) cross no dynamic-dispatch boundary.

## Workspace

| Crate              | Role                                                                                                                                                                                                                                                                                                                                                |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sorrel-io`        | Concrete data backends (`DataProvider` trait: phy/Kilosort, SortingAnalyzer, NWB HDF5/Zarr, DANDI HTTPS streaming, Neuralynx `.ntt`, Janus `janus-bundle/v1`, legacy MATLAB `rez.mat`, SpikeGLX, Open Ephys, MDA, probeinterface).                                                                                                                  |
| `sorrel-cache`     | Rebuildable content-addressed derived-data cache (`rkyv`, bounded GC).                                                                                                                                                                                                                                                                              |
| `sorrel-compute`   | Generic CPU kernels (LTTB, histograms, ISI/CCG, CMR + display filter, GMM, drift, quality & isolation metrics, re-homing, rerun correspondence, rescue).                                                                                                                                                                                            |
| `sorrel-gpu`       | wgpu compute kernels for CMR, high-pass filtering, mean snippets, and matched-filter rescue.                                                                                                                                                                                                                                                        |
| `sorrel-data`      | Generic `Session<P>`, `CurationCommand`, branching v3 journal, QC export, SI `curation.json`, NWB Units export, rules, re-homing, rerun orchestration, Janus bundle session, HTML report, MCP server.                                                                                                                                               |
| `sorrel-render`    | Concrete vertex types and monomorphised buffer builders.                                                                                                                                                                                                                                                                                            |
| `sorrel-ui`        | egui widgets and views, generic over `P: DataProvider`.                                                                                                                                                                                                                                                                                             |
| `sorrel-remote`    | Peer-to-peer remote curation protocol (`piying`/`libp2p`) and `sorrel-relay` binary (`sorrel share` / `sorrel join`).                                                                                                                                                                                                                               |
| `sorrel-wasm-demo` | WebAssembly demo engine (`wasm-bindgen`, `publish = false`) powering the browser demo.                                                                                                                                                                                                                                                              |
| `sorrel`           | Binary (`sorrel`, plus console-free Windows launcher `sorrelw`); `sorrel open <DIR>` and `sorrel join <CODE>` open the GUI, while subcommands (`qc`, `suggest`, `rehome`, `rerun`, `rescue`, `apply`, `auto`, `report`, `mcp`, `call`, `diff`, `blind`, `journal`, `share`, `export-phy`, `export-nwb`, `clear-cache`, `gpu-check`) run headlessly. |
| `sorrel-py`        | PyO3 bindings (`crates/sorrel-py`, outside the workspace; `maturin develop`, published as `sorrel-ephys`): in-process `Session` / `BundleSession`, SpikeInterface/NWB/NeuroConv helpers, and GUI launcher.                                                                                                                                          |

## V1 (Kilosort / phy2)

```
sorrel open <KILOSORT_DIR> --dat recording.dat --sample-rate 30000 --channels 32
```

- Memory-maps `spike_times.npy`, `spike_clusters.npy`, and the raw `.dat`.
- Loads `cluster_group.tsv` into a `Vec<PhyLabel>` (1 byte per cluster).
- Curation operations are journaled synchronously to the journal **before** the in-memory state changes.

### Keyboard

Defaults on `trunk`; `Ctrl` is `Cmd` on macOS. Rebind in **Settings → Keyboard shortcuts**.

| Key                                   | Action                                                                                                              |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `G`                                   | Merge the selection into the first-selected cluster                                                                 |
| `K`                                   | Keep spikes inside the lasso in their original cluster (same ID and label); move the rest to a new unsorted cluster |
| `Alt+G` / `Alt+M` / `Alt+N` / `Alt+U` | Label the **best** clusters Good / MUA / Noise / Unsorted (`Ctrl+…` similar, `Ctrl+Alt+…` all selected)             |
| `↓` / `↑` / `Space` / `Shift+Space`   | Next / previous best cluster in table order; next / previous similar cluster                                        |
| `Alt+←` / `Alt+→`                     | Pan trace window (drag / wheel in the trace also pans; Ctrl-wheel zooms)                                            |
| `Ctrl+Z` / `Ctrl+Shift+Z`             | Undo / redo (`Ctrl+Y` also redoes)                                                                                  |
| `Ctrl+S`                              | Save `spike_clusters.npy` + `cluster_group.tsv`                                                                     |
| `H` / `?` / `F1`                      | Keyboard & mouse help overlay                                                                                       |

Views are dockable tiles: drag tabs to rearrange, `×` to close, the
**View** menu to reopen. The complete keymap, snippets and mouse gestures are in
[`docs/src/usage/keyboard-controls.md`](docs/src/usage/keyboard-controls.md);
[`docs/src/usage/views.md`](docs/src/usage/views.md) covers the panes.

## Build

```
cargo build --release -p sorrel
```

## Citing

See [Citing Sorrel](docs/src/project/citing.md) for BibTeX, authorship and
acknowledgments. The metadata lives in [`CITATION.cff`](CITATION.cff).
