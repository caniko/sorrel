# Sorrel

<!-- simit:badges:start -->

[![CI](https://img.shields.io/badge/CI-drift-2088ff)](.github/workflows/ci.yaml) [![Nix](https://img.shields.io/badge/Nix-managed-5277c3)](flake.nix) [![docs](https://img.shields.io/badge/docs-enabled-6f42c1)](docs) [![crates.io](https://img.shields.io/badge/crates.io-publishable-f46623)](https://crates.io/crates/sorrel) [![artifacts](https://img.shields.io/badge/artifacts-configured-2ea44f)](.github/workflows/release.yml) [![Chocolatey](https://img.shields.io/badge/Chocolatey-configured-7b3f99)](https://community.chocolatey.org/) [![winget](https://img.shields.io/badge/winget-configured-0078d4)](https://github.com/microsoft/winget-pkgs/tree/master/manifests/c/Caniko/Sorrel)

<!-- simit:badges:end -->

<p align="center"><img src="assets/showcase/hero.webp" alt="Sorrel's curation workspace: cluster table, waveforms, CCGs, quality metrics, trace and raster, with the 3D feature space and probe map floating alongside" width="100%"></p>

Native, high-performance GUI for manual curation of spike-sorted electrophysiology data. More views in the [gallery](https://sorrel.beloda.co/#gallery).

## Released (`0.6.0`)

[Download `0.6.0`](https://github.com/caniko/sorrel/releases/tag/0.6.0) for
Linux (x86_64 and ARM64), macOS (Apple silicon), or Windows (x64 and ARM64).
The release supports Kilosort / phy2 curation and includes:

- [Neuralynx `.ntt` tetrodes](docs/src/usage/backends.md#neuralynx-tetrode-files): run `sorrel open TT1.ntt` or drop the file onto Sorrel. Select cluster `0`, lasso spikes in Features and press `K` to cut a unit from the unsorted pool.
- Expanded NWB/HDF5 reader that preserves unit IDs, electrode mappings, signal scaling and the sample clock; also reads local NWB-Zarr v2 stores.
- Read-only HTTPS streaming for DANDI NWB and NWB-Zarr assets, with trace windows fetched on demand and curation journals stored locally.
- Curated NWB Units export through PyNWB or NeuroConv, plus round-trip tests for SpikeInterface `curation.json`.
- Askama-based HTML reports via `sorrel report`.
- A reader for legacy MATLAB v7.3 `rez.mat` files and MClust-inspired curation tools.

Default CLI builds bundle HDF5 and enable `hdf5`, `zarr`, `dandi` and
`phy-export`. See the [integration guide](docs/src/usage/integrations.md).

Sorrel is built around **zero-cost abstractions**: the entire core is generic over a `DataProvider` trait, monomorphised at compile time, so hot paths (downsampling, vertex generation, journaling) cross no dynamic-dispatch boundary.

## Workspace

| Crate            | Role                                                                                                                                              |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sorrel-io`      | Concrete data backends; `DataProvider` trait bound.                                                                                               |
| `sorrel-compute` | Generic kernels (LTTB, histograms).                                                                                                               |
| `sorrel-data`    | Generic `Session<P>`, `CurationCommand`, append-only journal, QC export, SI `curation.json`, rules, report, JSON-RPC server.                      |
| `sorrel-cache`   | Rebuildable derived-data cache (rkyv, GC).                                                                                                        |
| `sorrel-gpu`     | wgpu kernels for CMR, high-pass and mean snippets.                                                                                                |
| `sorrel-render`  | Concrete vertex types + monomorphised buffer builders.                                                                                            |
| `sorrel-ui`      | egui widgets, generic over `P: DataProvider`.                                                                                                     |
| `sorrel`         | Binary; `sorrel open <DIR>` opens the GUI, subcommands (`qc`, `suggest`, `apply`, `report`, `mcp`, `diff`, `journal`, `export-phy`) run headless. |
| `sorrel-py`      | PyO3 bindings: in-process `Session` plus the GUI launcher (outside the workspace; `maturin develop`).                                             |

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
