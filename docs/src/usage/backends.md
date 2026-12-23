# Backends & Inputs

Sorrel reads several sorting and recording formats. The general rule:

- **Sorting backends** carry both a sorting and (optionally) the raw trace.
- **Recording-only formats** plug into a sorting via `--dat` /
  `--spikeglx-meta` / `--oebin`.

| Kind      | Format                                                   | Notes                                                                                                                                                                                                                                                     |
| --------- | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Sorting   | phy / Kilosort directory                                 | Reads Phy arrays as-is, including Kilosort 4's native `.npy` output.                                                                                                                                                                                      |
| Sorting   | SpikeInterface `SortingAnalyzer` (binary folder)         | Reads `recording.json` (binary, or a channel- and sample-preserving preprocessing chain over binary), the flat sorting under `sorting/`, optional `probe.json`, and `extensions/quality_metrics/metrics.csv`.                                             |
| Sorting   | NWB (local HDF5)                                         | HDF5 is bundled by default. Reads `/units`, with or without a trace. `--nwb-series` selects an acquisition or processed series; `--dat` pairs a separate raw NWB. See [NWB](integrations.md#nwb).                                                         |
| Sorting   | NWB-Zarr (local Zarr v2 directory)                       | Default `zarr` feature. Same units and lazy trace reader as HDF5 NWB; `--dat` can mix storage formats. See [NWB](integrations.md#nwb).                                                                                                                    |
| Sorting   | DANDI NWB / NWB-Zarr (remote)                            | On by default (`dandi`). Read-only range streaming with local journals and layout-aware remote HDF5 trace deferral. See [DANDI remote streaming performance](#dandi-remote-streaming-performance) and [DANDI streaming](integrations.md#dandi-streaming). |
| Sorting   | Janus generative bundle (`janus-bundle/v1`)              | Directory with `manifest.json` (`schema: "janus-bundle/v1"`). Inspects signal, fitted model, and residual; supports `curation_journal.jsonl` and live refits (`--refit-cmd` / `--refit-socket`).                                                          |
| Sorting   | Legacy MATLAB `rez.mat` / `rez2.mat`                     | MATLAB v7.3 (HDF5) files from Kilosort 2, 2.5, and 3. See [Legacy MATLAB `rez.mat`](integrations.md#legacy-matlab-rezmat).                                                                                                                                |
| Spikes    | Neuralynx tetrode `.ntt` file                            | Stored spike snippets on four channels, no continuous recording. See [Neuralynx tetrode files](#neuralynx-tetrode-files).                                                                                                                                 |
| Recording | SpikeGLX (`*.bin` + `*.meta`)                            | Use as `--dat`; pass `--spikeglx-meta` for sample rate / channels / dtype.                                                                                                                                                                                |
| Recording | Open Ephys binary (`continuous.dat` + `structure.oebin`) | Use as `--dat`; pass `--oebin` to inherit metadata.                                                                                                                                                                                                       |
| Recording | Mountainsort MDA (`*.mda`)                               | Use as `--dat`. Note: the CLI maps `--dat` as raw bytes without parsing MDA headers, so pass `--offset`, `--channels`, `--dtype`, and `--sample-rate` explicitly (or convert to raw binary).                                                              |

## Backend detection

When `--backend` is not specified, the detector (`sorrel-io::detect_backend`, preceded by remote URL checks) runs in this order:

1. Remote `dandi://` or `https://` locator → DANDI / remote NWB (requires `dandi` feature, on by default).
2. File path `*.ntt` (case-insensitive) → Neuralynx.
3. File path `*.nwb` (case-insensitive) → NWB (HDF5).
4. File path `rez.mat` / `rez2.mat` → legacy MATLAB reader (HDF5).
5. Directory containing `spike_times.npy` + `spike_clusters.npy` → phy / Kilosort.
6. Directory ending in `.nwb.zarr` or with `nwb_version` in root `.zattrs` → NWB (Zarr). (Other `.zgroup` / `zarr.json` directories fail with a message explaining how to convert a zarr `SortingAnalyzer` to `binary_folder`.)
7. Directory containing `recording.json` (or `binary.json`) and a `sorting/` folder → SortingAnalyzer.
8. Directory containing `manifest.json` with `"schema": "janus-bundle/v1"` → Janus bundle.

If none match (or a directory contains `.ntt` files rather than a single `.ntt` file path), Sorrel exits with a message listing what it looked for.

## DANDI remote streaming performance

Remote HTTPS range streaming (`dandi://` or direct HTTPS NWB URLs) performs very differently depending on how the upstream asset is laid out on disk:

- **Channel-chunked or wide-chunk multi-GB remote HDF5 assets** incur severe byte amplification and chunk fanout over HTTPS range GETs because reading even a 1-second trace window forces HDF5 to fetch and decode large storage blocks or hundreds of chunks across channels.
- **Large contiguous (unchunked ≥ 2 GiB) remote HDF5 assets** have zero chunks and 1× calculated byte amplification (Sorrel prefetches the requested contiguous byte range directly), but still trip an independent size guard (`large_contiguous`) so remote opens do not silently stream multi-GB raw files without opting in.

To keep remote sessions responsive without saturating the network, Sorrel inspects the HDF5 dataset layout on open (without walking the chunk index) and emits a `remote_hdf5_layout` diagnostic (`crates/sorrel-io/src/nwb/imp/remote_trace.rs`). When `--nwb-series` was not passed explicitly, Sorrel automatically **defers** the remote trace if any of these independent thresholds trip for a 1-second window:

| Warning code         | Trigger condition                                                                     |
| -------------------- | ------------------------------------------------------------------------------------- |
| `large_contiguous`   | Unchunked (`contiguous`) dataset with total size ≥ 2 GiB                              |
| `chunk_fanout`       | ≥ 128 chunks touched per 1-second window                                              |
| `large_window`       | > 64 MiB estimated decoded storage bytes per 1-second window                          |
| `byte_amplification` | ≥ 16× decoded-to-requested byte amplification and ≥ 1 MiB decoded per 1-second window |

When a remote trace is deferred, units, spike times, the verified sample clock, quality metrics, and local curation journals remain immediately usable. Reopen with `--nwb-series <series>` to opt in to streaming that trace anyway, or `--nwb-series none` to skip the trace explicitly. For heavy raw-trace inspection of monolithic or channel-chunked multi-GB HDF5 files, download the asset locally or prefer a time-chunked NWB-Zarr asset.

## Neuralynx tetrode files

Open **one tetrode file at a time** with `sorrel open TT1.ntt`,
`sorrel run TT1.ntt`, or by dropping the file onto the Sorrel window. All
spikes start in cluster `0`, labelled `unsorted`; Sorrel does not import the
file's `CellNumber` assignments. Select cluster `0`, draw a lasso in
Features and press `K`. The enclosed spikes stay in cluster `0` with its
original label. The rest move to a new `unsorted` cluster. Label the kept
unit in cluster `0`, then select the new cluster for the next cut.

Sorrel reads four channels and 32 samples per spike, in µV using
`ADBitVolts`. When `InputInverted` is true it negates the counts during
conversion. Sample zero on the waveform plot is the original alignment
point, usually 7 samples after the start of the snippet, with 24 after it.
Trace preprocessing settings do not change stored waveforms.

- The `.ntt` is not rewritten. The journal is `TT1.ntt.sorrel.journal`;
  `TT1.ntt.sorrel/` holds saved curation arrays, UI preferences, and
  `ntt_source.json`. Reopening replays the journal against the original file.
- Opening (including `sorrel describe`) creates the journal and artifact
  directory. The sidecar records the original header, calibration and
  alignment metadata, and the earliest hardware timestamp `t0_us`. That
  spike sits at session sample `pre`; the session origin is `t0_us` minus
  `pre / sample_rate` seconds (convert `t0_us` from µs first). Event times
  must be relative to that origin. Put `events.csv` in `TT1.ntt.sorrel/`
  or pass `--events`.
- Saved `spike_clusters.npy` rows follow time order. This is file order
  for a chronological file; for an out-of-order file, timestamps are
  sorted stably. If rounded sample indices collide, Sorrel shifts later
  indices forward to keep times unique. A run of collisions can shift a
  spike by more than one sample and affects ISIs and refractory estimates.
  The sidecar records `row_order`, `bumped_times` and `max_shift_samples`.
- There is no continuous trace or probe geometry; Similar has no
  templates to compare, and MCP `probe waveform` needs continuous data.
  Firing rates use the spike span with snippet padding, not the full
  acquisition duration. Features draws up to 2,500 points per cluster,
  but cuts test all projected spikes. With fewer than three spikes,
  there are no PCA points.
- A header-only file cannot be curated. A partial trailing record is
  ignored with a warning. `sorrel export-phy` writes assignment arrays
  with zero templates and no `recording.dat`; it does not convert the
  stored waveforms into phy templates. The `share`, `blind`, `auto`, and
  spike-rescue workflows are not supported for `.ntt`.

## Re-cluster unresolved spikes

Open **View → Re-cluster** to look for units among spikes already detected.
For a new `.ntt` file, start with **All Unsorted** and the stored tetrode
waveforms. After manual curation, choose **Unsorted + Noise** or limit the
pool to selected clusters. Good and MUA units cannot enter the pool. On
multi-shank recordings, choose one shank at a time so the features describe
nearby spikes.

Click **Fit Candidates**. Try ISO-SPLIT to estimate the number of groups,
or HDBSCAN to leave isolated spikes out of the groups. Click a candidate row
to highlight its spikes and inspect its ISI histogram. A possible match to
a Good unit is advisory and starts unchecked.

**Apply Selected (1 Undo)** makes each checked group an `unsorted` unit.
All other spikes in the pool, including spikes with missing features, go
into **one** residual cluster. Check its label before applying: it defaults
to `noise` if any source was labelled `noise`. Undo restores the original
clusters and labels. Fitting and previewing alone do not edit the session.

## Probe geometry

If a `probe.json` or `probegroup.json` ([probeinterface]) is present in
the directory, Sorrel uses it to lay out the WaveformView and ProbeView.
Phy's `channel_positions.npy` wins when both are present (it's
authoritative for the row order in the raw `.dat`).

## Quality metrics sidecars

Sorrel auto-loads cluster-level metrics at startup from any of:

- `quality_metrics.csv` (one row per cluster, header columns become
  metric names — SI's format).
- `cluster_<metric>.tsv` files (one file per metric — phy's format).
- `/units` columns marked as Sorrel QC metrics by the [Python NWB export](integrations.md#writing-curated-units-to-nwb).

NaNs mean the upstream tool didn't report a value for that cluster.

[probeinterface]: https://github.com/SpikeInterface/probeinterface
