# Workspace Layout

Sorrel is a Cargo workspace with one role per crate:

| Crate              | Role                                                                                                                                                                                                                                                         |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sorrel-io`        | `DataProvider` trait and backends: Phy / Kilosort, SortingAnalyzer, NWB (HDF5 & Zarr v2), DANDI HTTPS streaming, Neuralynx `.ntt`, Janus `janus-bundle/v1`, legacy MATLAB `rez.mat`, and recording-only readers (SpikeGLX, Open Ephys, MDA, probeinterface). |
| `sorrel-cache`     | Rebuildable derived-artifact cache. Owns content-addressed keys, rkyv archive I/O, atomic writes, and mmap-backed bytechecked reads; deleting it never loses user data.                                                                                      |
| `sorrel-compute`   | CPU kernels: LTTB downsampling, histograms, ISI / CCG, CMR + display filter, mean snippet, GMM, drift, quality metrics, isolation distance, re-homing, rerun correspondence, and rescue.                                                                     |
| `sorrel-gpu`       | wgpu compute pipelines (CMR median, biquad HP filter, mean snippet, matched-filter rescue) sharing the device and queue with the renderer.                                                                                                                   |
| `sorrel-data`      | Generic `Session<P>`, `CurationCommand`, branching v3 `Journal`, save / replay, QC export, SI `curation.json`, NWB Units export, merge/split previews, re-homing, rerun orchestration, Janus bundle session, HTML report, and MCP server.                    |
| `sorrel-render`    | Concrete vertex types and monomorphised buffer builders for the trace and raster paths.                                                                                                                                                                      |
| `sorrel-ui`        | egui widgets and views, generic over `P: DataProvider`.                                                                                                                                                                                                      |
| `sorrel-remote`    | Peer-to-peer remote work protocol (`piying`/`libp2p`) and `sorrel-relay` binary powering `sorrel share` and `sorrel join`.                                                                                                                                   |
| `sorrel-wasm-demo` | WebAssembly demo engine (`wasm-bindgen`, `publish = false`) backing the browser demo.                                                                                                                                                                        |
| `sorrel`           | Binary (`sorrel`, plus Windows launcher `sorrelw`). Parses CLI, detects backend, instantiates `SorrelApp<P>`, and runs headless subcommands.                                                                                                                 |
| `sorrel-py`        | Optional Python bridge (`crates/sorrel-py`, outside the Cargo workspace; PyO3 / maturin, published as `sorrel-ephys`) exposing in-process `Session`/`BundleSession`, SpikeInterface/NWB/NeuroConv helpers, and GUI launch.                                   |

The split is functional, not layered: each crate owns its concerns end
to end, and the binary stitches one fully-monomorphised arm together
per backend it supports.
