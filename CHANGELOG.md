# Changelog

All notable changes to Sorrel are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Corrected the citation DOI for the GitHub release series. Zenodo archived [0.7.0](https://doi.org/10.5281/zenodo.25579400) separately from 0.6.0.

## [0.7.0] - 2026-12-23

### Added

- **Native re-clustering for `.ntt` waveforms and pooled Unsorted/Noise spikes ([#103](https://github.com/caniko/sorrel/pull/103)).** Adds native PCA, k-means, full-covariance GMM, IsoSplit, and HDBSCAN clustering in `sorrel-compute`, backed by `sorrel-data::recluster` and the GUI **Sort** pane for interactive tetrode cutting and pooled re-clustering.
- **Multimodal MCP visual probes and schema hardening ([#110](https://github.com/caniko/sorrel/pull/110)).** Opt-in `SORREL_MCP_PLOTS=1` PNG probes (`probe` `plot`, `plot-split`, `plot-merge`), strict schema/parameter validation, and proposal-only enforcement for automated curation loops.
- **Journal telemetry and FAIR curation audit cards ([#110](https://github.com/caniko/sorrel/pull/110)).** `sorrel journal stats` (JSON summary of edits, active-time caps, actors, and undo rates) plus `sorrel.curation_audit/v1` audit cards linking curation overlays to immutable source digests.
- **Direct PC-subspace rescue calibration and three-null CLI diagnostics ([#110](https://github.com/caniko/sorrel/pull/110), [#112](https://github.com/caniko/sorrel/pull/112)).** `sorrel rescue` projects rescued waveforms directly onto validated sorter PC bases (`pc_basis.npy` / `wPCA.npy`, with automatic ridge fallback), and `sorrel rescue --json` checks each unit's channel-shifted threshold against time-reversed templates and inverted score polarity without altering spike selection.
- **PC scatter and Mahalanobis histograms in HTML reports ([#112](https://github.com/caniko/sorrel/pull/112)).** `sorrel report` plots cluster and background PC scores and squared Mahalanobis distance distributions when usable PC features are available.
- **NWB-Zarr and DANDI streaming upgrades ([#110](https://github.com/caniko/sorrel/pull/110)).** Consolidated Zarr metadata handling, deterministic streaming audit showcase, and safer identity-pinned HTTP range caching.
- **UI frame profiler (`SORREL_PROFILE_FRAMES_JSON`, [#110](https://github.com/caniko/sorrel/pull/110)).** Structured per-stage frame-latency profiling (`schema_version = 1`) separating `wgpu` and `cpu_fallback` trace renderers across scaling scenarios.
- **PyPI package metadata and full release-wheel `METADATA` ([#112](https://github.com/caniko/sorrel/pull/112)).** Populates `README.md` long description, license, authors, keywords, Trove classifiers, and project URLs in `crates/sorrel-py/pyproject.toml` and Nix-assembled release wheels, plus mdBook `/docs/` sitemap indexing and Windows SmartScreen/minisign download notes.
- **JOSS paper, Zenodo archive metadata, and user support guidelines ([#111](https://github.com/caniko/sorrel/pull/111), [#113](https://github.com/caniko/sorrel/pull/113)).** Adds the Sorrel `0.6.0` JOSS manuscript (`paper/paper.md`), author ORCID and Zenodo concept DOI (`10.5281/zenodo.25547319`) in `CITATION.cff`, release-ready `.zenodo.json`, and support guidelines in `CONTRIBUTING.md`.

### Changed

- **Security advisory and dependency updates ([#112](https://github.com/caniko/sorrel/pull/112), [#113](https://github.com/caniko/sorrel/pull/113), [#116](https://github.com/caniko/sorrel/pull/116)).** Upgraded `hdf5-metno` to `0.15.5` and `hdf5-metno-sys` to `0.12.8` (`hdf5-metno-src 0.10.6` / bundled HDF5 2.3.0, closing `RUSTSEC-2026-0719`), upgraded `crates/sorrel-py` to `pyo3 0.29.3` (closing `RUSTSEC-2025-0020` and `RUSTSEC-2026-0177` while preserving `abi3-py38` compatibility), replaced direct `lru 0.16` usage in `sorrel-io` with a safe std-only `BlockLru` (clearing direct `RUSTSEC-2026-0253`), updated `hdf5-metno-derive` to `0.10.2` (dropping `proc-macro-error2` / `RUSTSEC-2026-0173`), and synchronized both lockfiles.
- Bumped isolation metrics cache `ALGO_VERSION` to `3` after fixing LDA d-prime and silhouette calculations ([#110](https://github.com/caniko/sorrel/pull/110)).

### Fixed

- Opening a legacy MATLAB `rez.mat` now reports a missing explicit recording path instead of silently disabling traces ([#112](https://github.com/caniko/sorrel/pull/112)).
- Fixed multi-unit SpikeInterface `curation.json` replay, rerun re-home ID allocation, chronological split-index resolution, recording-duration exposure derivation, and head-to-head cluster-switch parity in benchmark harnesses ([#110](https://github.com/caniko/sorrel/pull/110), [#112](https://github.com/caniko/sorrel/pull/112)).

## [0.6.0] - 2026-12-17

### Added

- **Janus bundle inspection.** Open a `janus-bundle/v1` directory to compare the recorded signal, fitted model and residual in spike-band or per-shank CMR view. Preview alternative events without editing the recording. `sorrel qc` and `sorrel report` show ambiguity and abstention rates, count truncated components and rank windows by unexplained energy.
- **Generative curation.** Save and replay bundle edits in `curation_journal.jsonl` without losing notes. Use `sorrel suggest` to find generative edits, work headlessly through the CLI or MCP, or call `sorrel.open_bundle()` in Python to get a `BundleSession`.
- **Live Janus refits.** Refit a window without blocking the GUI. Connect to a `janus-refit/v1` server with `--refit-cmd` or `--refit-socket`, or register a Python callback with `BundleSession.set_refit_handler()`. Sorrel records the result as an undoable `ApplyRefitPatch` edit.
- **Fragment re-homing (`sorrel rehome`, MCP, and **Re-home** pane).** Score split-out or suspect fragments against nearby units using live shank-referenced waveforms, cross-fitted time-local templates, and donor-specific cross-refractory / observation-opportunity checks. Commits whole moves as `Merge` and coherent subsets as one atomic, undoable `Batch([Split, Merge])` bound to dataset, donor, destination, and shortlist freshness.
- **Advisory bounded local sorter rerun (`sorrel rerun` and **Second opinion** UI).** Runs modern non-MATLAB SpikeInterface sorters (`lupin`, `kilosort4`, `dartsort`, `vanillasort`, `rtsort`, `spykingcircus2`, `tridesclous2`, `mountainsort5`, `simple`) on a verified padded crop with explicit GPU/CPU/MPS device routing, global one-to-one core correspondence, Unix process-group and Windows Job Object cancellation, and core-only handoff back into `apply_rehome`.
- **Multi-platform Harbor sorter environments.** `nix/sorters.nix` and `nix/hm-module.nix` expose Linux (`x86_64-linux`) and Apple Silicon (`aarch64-darwin`) sorter packages and dev shells (including `lupin-mps`, `sorters-*`, `kilosort4-*`, `vanillasort-*`, and CPU sorters) and optional Home Manager `programs.sorrel.sorterEnv` wiring.
- **Neuralynx tetrode cutting.** Open or drop a `.ntt` file to cut units from one `unsorted` pool using stored waveforms and computed PCs. Sorrel calibrates waveforms to µV and keeps per-tetrode journals and artifacts beside the untouched source. There is no continuous trace.

### Fixed

- The waveform preview keeps unit numbers and axis labels visible as the sweep crosses the plot.
- **SpikeInterface equal-frame split export guard.** Mark splits that separate equal-timestamp spikes originating from different units as unrepresentable in `curation.json` rather than silently exporting an order-dependent split.
- Chocolatey packaging uses a Simit revision that understands the release configuration's ARM64 Winget field.

## [0.5.1] - 2026-11-28

### Fixed

- **Apple Silicon release build ([#90](https://github.com/caniko/sorrel/pull/90)).** Pass osxcross's Mach-O linker explicitly for `aarch64-apple-darwin` so bundled static HDF5 builds for macOS archives and wheels. Sorrel 0.5.1 brings all release channels back together after the 0.5.0 crates went live on crates.io.

## [0.5.0] - 2026-11-28

### Breaking

- **`curation.json` with merges or splits is a list.** A session whose history merged or split units now writes SpikeInterface's list form (`SequentialCuration`): structural steps, then one labels-only step keyed by the final unit ids. `apply_curation` takes it as-is, and so does `sorrel.read_curation`. Code that loads the file as one `Curation` dict must accept a list. Labels-only sessions and sealed phy saves still write one dict. `sorrel apply --curation` refuses a list.

### Added

- **Moving from phy ([#85](https://github.com/caniko/sorrel/pull/85)).** A migration guide and updated parity reference explain how familiar phy tasks map to Sorrel. The repository adds contribution and security reporting policies, a governance note, and issue templates.
- **DANDI pre-outreach audit ([#88](https://github.com/caniko/sorrel/pull/88)).** The review kit checks findings against evidence from the cited asset in a pinned public snapshot, blocks unsupported claims, and holds human-data findings for privacy review.
- **MClust-style curation.** Combine limits across feature projections, switch between PC, energy, peak and valley features, and show density contours or same-shank neighbours. Inspect ISIs on a log scale, remove duplicate spikes in one undoable edit, and review pairwise feature separation before merging.
- **Waveform and report evidence.** Show waveform variability and the mean for spikes inside a time brush. HTML reports mark the configured refractory window on the log-ISI plot and show binned median amplitude with its interquartile range.
- **DANDI streaming.** Open HDF5 NWB and NWB-Zarr assets by `dandi://` or HTTPS. Sessions with remote inputs always open fresh, equivalent asset paths share one pinned store, and two distinct draft assets can't be combined (unversioned DANDI asset-ID URLs also count as draft). Sorrel verifies DANDI Zarr listings and pins storage objects before reusing cached ranges. Remote NWB GUI sessions show trial events, and waveform probes report failed reads. Journals stay local.
- **Offline DANDI review kit (Phase 1, [#80](https://github.com/caniko/sorrel/pull/80)).** A repository skill and Python helper pin public Dandisets, package review evidence for offline verification, and rebuild a local SQLite results table. Versioned schemas cover Dandisets, reviews and feedback. The kit does not send feedback or publish reviews.
- **Lupin and NWB in Nix ([#82](https://github.com/caniko/sorrel/pull/82)).** The `x86_64-linux` flake exposes SpikeInterface environments with Lupin and NWB extras for CPU, AMD/ROCm and NVIDIA/CUDA as packages and development shells.
- **NWB-Zarr reads without native compression libraries.** The reader decodes Blosc 1 chunks with LZ4, LZ4HC, Zstd, zlib, BloscLZ, or Snappy on the same release targets as Sorrel.
- **Stable epochs.** Amplitudes marks inferred rate or amplitude change points. QC exports, MCP metrics and rules expose epoch counts and level ratios; `probe epochs C` lists the intervals for review and optional time splits.
- **Refractory contamination evidence.** QC, MCP metrics and rules now expose the IBL sliding-RP result and a fixed-window contamination posterior with a 95% credible interval. Both are available in the ISI cluster tooltip.
- **Refractory-period settings.** CLI flags, GUI settings and the MCP `refractory` tool share one window configuration. The default fixed window is 1.5 ms and the contamination sweep tests 0.75–10 ms in 0.25 ms steps. Model feature extraction keeps its original windows.
- **New leaf icon.** The app, crate, favicon and design-file marks use the new sorrel leaf. `assets/icon/generate.cjs` regenerates the SVG copy, PNG sizes and ICO from `logo/logo-clean.svg` in one step.
- **Redesigned website.** The landing page leads with the native workspace and adds a linked-evidence showcase and gallery. The download page offers copyable install commands and hides Windows package options on other platforms.
- **Citation guide.** `CITATION.cff` and a "Citing Sorrel" docs page with BibTeX, authorship and the acknowledgment of the data used in development. The release steps now update its version and date.
- **Configurable keyboard shortcuts.** Settings provides searchable, scoped shortcut editing, key capture, alternatives, conflict checks and reset controls. One command registry drives dispatch, help and hints in tabs and pop-out windows. Global preferences, theme and recent datasets are stored in `~/.sorrel/settings.toml` (`SORREL_CONFIG_DIR` overrides the directory); per-recording workspace state stays local.
- **Live lasso tracking.** The Features toolbar has a `live tracking` toggle, off by default. While it is off, spike counts, highlights and linked views settle when a node drag ends instead of recomputing every frame, which keeps cutting a cluster smooth.
- **Curation bench loop.** The `curation-bench-loop` skill turns the double-blind improvement loop into steps with sealing rules, a cost guard and an acceptance rule. Both it and `export-curated-sort` gain an Agent tiers section (`flash`, `worker`, `lead`) that names the jobs a cheap agent can do; the invoker names its own agents.
- **`bench_curation.py`:** `add --dev` forces sessions whose truth was seen into dev, and `run --max-budget-usd` caps each `mcp-review` run.
- **`sorrel diff --split-share`:** a root counts as split when two or more kept (non-noise) units each hold that share of its kept spikes, so good cores cut out of a large noise remainder register as a split.
- **Core split (`probe split C by=core`).** The split suggestions now find a small clean refractory core inside a contaminated unit: a diagonal GMM on PC features, BIC-chosen k ≤ 8, with the core as the minor part. It is tried only on units failing RPV and cached with the other split suggestions.
- **Cleanup split.** The core proposer also tries the opposite reading of its mixture. When dropping the components that hold ISI violations leaves a clean majority (at least two thirds of the spikes, rpc ≤ 0.1), it proposes the dropped minority as the minor part, with method `cleanup`. `probe split C by=core` returns the better of the two readings, and the handle names which one it is.
- **Dev mode (`--features dev`, off by default).** `sorrel dev db|record-session|record-run|ledger|distill` and `sorrel diff --record` keep the double-blind bench's derived results in a git-lfs SQLite DB (`bench/results.sqlite`). A privacy guard keeps paths and sealed ids out, holdout data is aggregate-only, and `bench_curation.py` records into the DB with `--db`.
- **Bench state in the repo.** `bench/results.sqlite` (git-lfs) holds the derived round results, and `bench/variants/` holds the prompt variants with their rationale. `bench/README.md` bootstraps the bench on a new machine and explains why the sealed holdout is re-sealed there, not copied. The `curation-bench-loop` skill gains a "Pitfalls (learned the hard way)" checklist to run before collecting data.
- **Score provenance in the dev DB (schema v3).** A recorded score stays only while the truth files, session input and run state (including its actions) it was computed from are unchanged. `root_truths` omits roots under `min_spikes` instead of scaling the good cutoff to their size.
- **Dev DB scores name their TEST and options (schema v4).** `record-run` hashes the run's curated output (`data/spike_clusters.npy`, `cluster_group.tsv`), and `sorrel diff --record RID` refuses a TEST that is not that output (or a run recorded before v4: re-run `record-run`). The match, `min_spikes`, `split_share`, resolved binary mode and disputed set are stored with the score and part of its basis.
- **Dev DB scores also name their TRUTH and root.** `sorrel diff --record RID` refuses a TRUTH or `--root` other than the session's recorded truth and input (or a session recorded without a truth), and `lineage.md` keeps runs scored under different options in separate rows.
- **`sorrel diff --binary`:** when the truth only uses good and noise, the diff scores good against not-good (mua and unsorted count as noise) and reports `binary` in the JSON. `--no-binary` keeps the four labels.
- **NWB export of curated units (`sorrel-ephys[nwb]`).** `sorrel.nwb.add_units_to_nwbfile` writes a curated session as the NWB Units table. It writes spike times in seconds from the exact `params.py`/`recording.json` rate, with `resolution = 1/rate` and an optional `starting_time`. Each row carries the curation label, origin, `parent_unit_ids`, tags and the `cluster_qc.tsv` metrics. Curation provenance goes into the table description: Sorrel version, sorter, journal xxh3, and edits by actor and method. `was_generated_by` names `sorrel-ephys`. Multi-segment SortingAnalyzers are refused. Tested with `pynwb.validate` and NWB Inspector's DANDI config: no critical issues or best-practice violations.
- **NWB reader.** Reads local HDF5 trace windows on demand in µV from int8, uint8, int16, uint16, int32, uint32, int64, float32 or float64 data, including 1-D single-channel traces. Select one acquisition or processed trace with `--nwb-series`. When reading a trace, timestamps must strictly increase and stay within 0.001 samples of the inferred grid, plus a rounding allowance for large clock origins. Units-only files take their rate from a paired raw NWB (`--dat`), `spike_times.resolution`, or `--sample-rate`. Paired files must use the same timestamp reference time, and a declared Units rate must be within one part per million of the raw series rate. The reader restores Python-exported unit names, labels, tags, origin, parent IDs (including parents without rows) and QC metrics; it also recognizes conventional labels in `quality` and `KSLabel`. For remote reads, see DANDI streaming above. Stitching multiple series remains unsupported.
- **NWB-Zarr reader (default `zarr` feature).** Open a local `.nwb.zarr` directory like an HDF5 NWB, with lazy trace windows, units-only support, and mixed HDF5/Zarr raw pairing via `--dat`. Journal seals include the store metadata and chunk file stamps. Linked clocks and spike-mapping columns are refused.
- A running host or open tab refuses conflicting open options. `export-phy` refuses an NWB with no channels; pair a raw NWB with `--dat` first.
- **Native `sorrel export-nwb` (`--features hdf5`).** Write the same curated Units table without Python, either to a new NWB file (with electrodes when geometry is known) or into an existing NWB file that does not already have `/units`.
  Reopening a native export in Sorrel preserves spike samples, curation metadata and saved QC metrics for unchanged units, including exports from a Units-only source with no electrodes.
- **NeuroConv interface (`sorrel-ephys[neuroconv]`).** `sorrel.neuroconv.SorrelSortingInterface` puts Sorrel's curated units into a NeuroConv converter next to the recording interfaces, with `set_aligned_starting_time`. Tested in a `ConverterPipe` beside NeuroConv's mock recording interface and beside its WhiteMatter interface reading the session's own raw file.
- **`Session.unit_id`, `Session.unit_name`, `Session.tags` and `Session.provenance`** in the Python API.
- **Python tests in CI.** A `python` target smoke installs the Linux release wheel with the new extras and runs `crates/sorrel-py/python/tests`. That covers the NWB export, the NeuroConv interface and the SpikeInterface `apply_curation` round trip.
- **Native Windows on ARM release.** Each release now includes `sorrel-<VERSION>-aarch64-windows.zip` (plus standalone `.exe` and `-gui.exe` assets), built for `aarch64-pc-windows-gnullvm`, and winget serves it to ARM64 machines. Smoke-tested on a `windows-11-arm` runner (DX12; Vulkan on ARM64 is untested because the pinned lavapipe is x64-only) without the wheel step; Chocolatey and the Python wheel stay x64.

- **NWB and legacy MATLAB `rez.mat` support ships by default.** Release binaries (including the CLI in the Python wheel), Cargo installs, and the default Nix package bundle HDF5 with gzip/deflate and LZF. The separate `sorrelHdf5` package is no longer needed; on Linux it remains as an alias of `sorrel`.
- **Third-party notices for standalone Windows downloads.** The release page includes `sorrel-<version>-third-party-notices.zip`, so you don't need to download the full Windows archive for the bundled HDF5, LZF and zlib notices.

### Changed

- **Website ([#86](https://github.com/caniko/sorrel/pull/86), [#88](https://github.com/caniko/sorrel/pull/88)).** The canonical URL is now `https://sorrel.beloda.co/`. The homepage has a more descriptive title and links to the DANDI Review Ledger.
- **Website and installation docs ([#84](https://github.com/caniko/sorrel/pull/84)).** The download page leads with native builds for the visitor's OS and distinguishes Linux variants and mobile visitors. Installation docs distinguish published 0.4.0 binaries from `trunk` and improve dark-theme navigation, site links, and wide code blocks and tables. The site build checks release URL versions and expected asset names without requiring the site to target the unreleased workspace version.

### Fixed

- **NWB, remote reads, and review briefs ([#88](https://github.com/caniko/sorrel/pull/88)).** NWB provenance reports source timing, duplicate or out-of-trace spikes, and conflicting imported labels; malformed ragged indexes with unreferenced spikes are rejected. Interrupted HTTP range reads retry without relaxing object pins. Briefs distinguish uncorroborated merge or split screening from a verdict.
- **NWB compatibility for DANDI files ([#81](https://github.com/caniko/sorrel/pull/81)).** The HDF5 reader follows supported same-file soft links. An unselected processed series no longer silently supplies the Units clock. Gapped or backward trace timestamps are still rejected for trace reads; `--nwb-series none` opens Units without the trace when a Units clock is available or supplied, and records why the trace was skipped when detected.
- **Gapped NWB quality metrics and plots ([#81](https://github.com/caniko/sorrel/pull/81)).** Refractory estimates require recorded sample pairs at the tested lags, correlogram baselines use unit and pair exposure, and `:frb` sizes bins on elapsed time. Invalid HDF5 observation-index targets fall back to valid epoch or trial intervals. QC provenance lists per-unit recorded durations when they differ from the session span.
- **`sorrel auto` on Windows ARM64.** SpikeInterface 0.106 needs zarr 3 and numcodecs 0.16.6 or newer, which has no Windows ARM64 wheel and fails to build from source there. The sidecar now keeps SpikeInterface 0.105 on Windows ARM64 only.
- **Unsupported NWB links no longer silently change scale or timing.** The readers reject unsupported links instead of substituting defaults; Zarr still refuses linked clock and spike-mapping data. The Zarr reader rejects overlapping or duplicate Blosc blocks, and the published crate keeps the default Zarr backend free of `libz-sys`.
- **Native NWB export.** Uses the reader's selected series and exact sample rate and writes the same spike timestamps as the Python export, without storing a separate sample offset. `--into` accepts fixed-length HDF5 root metadata, records a modification date, and requires `--starting-time` when the source and destination reference times differ. It refuses read-only destinations and protects NWB files from aliased journal paths.
  Appends write spike times and resolution as float64 even for recordings with a float32 series rate. If the exported Units clock falls outside the reader's one-ppm gate for the destination series, append refuses rather than letting the reader silently ignore that clock.
- **SortingAnalyzer unit ids.** SpikeInterface 0.101+ binary folders keep the unit ids in `sorting/numpysorting_info.json`, often as strings. Sorrel used to number those units densely and write integers, so `apply_curation` refused the `curation.json` whenever the ids were not `0..n-1` integers. Sorrel now reads the real ids and writes them back verbatim, including strings that are not integers (`"007"`, `"unit_a"`). New ids skip every id that reads as a number, and the NWB Units table keeps non-integer ids in a `unit_name` column.
- **`curation.json` reproduces the session in SpikeInterface.** SpikeInterface gives both halves of a split new ids and asserts that `new_unit_ids` covers both. Sorrel listed only the split-off half, so any document with a split failed; the spikes left behind now get a fresh id. With the list form (see Breaking), a merged unit keeps Sorrel's label, a split child keeps its own, and a unit can be both merged and split or split twice. A merge into a unit an earlier merge emptied re-creates the target's id. A rescue (`AddSpikes`) has no SpikeInterface slot, so the document lists it under `sorrel_unrepresentable` and `sorrel.read_curation` raises.
- **Undo after reopening a SortingAnalyzer session.** A save rewrote `curation.json` with the current labels, and reopening replayed the journal onto them, so undoing a relabel kept the new label. The session now keeps the labels it started from beside its journal (`sorrel.journal.labels.json`). A journal from an earlier version has no such copy and its starting labels are lost; Sorrel logs a warning when it opens one.
- **SortingAnalyzers on a SpikeInterface binary folder open.** An analyzer whose recording came from `rec.save(folder=...)` (a `BinaryFolderRecording`) failed with "missing sampling_frequency". Sorrel now follows `folder_path` to that folder's `binary.json`, and through preprocessing chains that keep every channel and sample (filters, common reference, whitening, phase shift, scaling) to their binary source, without re-applying the chain. Slicing, resampling and other classes fail with an error that names the class; Zarr analyzers and recordings fail with the SpikeInterface call that converts them.
- **NWB export keeps a caller's `was_generated_by`** when it was passed as a tuple.
- **`saving.md` round-trip example** passed a path to `apply_curation`, which only takes a dict; it now uses `sorrel.read_curation`.
- **NWB spike timing, journals and live sessions.** When the Units rate is within one part per million of the series rate, Sorrel uses the series rate by default only if both map every spike to the same sample. If any sample differs, both single-file and paired opens require `--sample-rate` to choose the clock. The flag must match a declared clock exactly; the error lists the values to copy. Only Units files without a declared clock can supply their own rate. Single-file opens ignore more distant resolutions as timing precision, not a sample clock. Older journals still replay for the same acquisition when the spike mapping is unchanged from the stored rate. Other configurations seal the selected series, effective rate, and any paired raw file so edits cannot replay onto a different trace or shifted spikes. The printed MCP command includes the NWB file and its open options, but omits `--discard-journal`: stop the host or close the tab before using that flag. Paired NWB files can store their timestamp reference time as either fixed- or variable-length strings.
- **NWB reader keeps NWB's identities and units.** Tested against PyNWB-written fixtures in `release/fixtures/nwb/` (`checks.workspace-tests`, now that HDF5 is a default feature).
  - Unit ids come from `/units/id`; a table with ids `5, 7, 9` was reported to `curation.json` and MCP evidence as `0, 1, 2`.
  - Spike times are taken relative to the series' `starting_time`; they were offset by it.
  - With per-sample timestamps, the inferred grid must assign each spike to a nearest recorded sample. Clock and spike-mapping data must be stored in the respective opened files: external links, virtual datasets and external raw storage are not supported. Supported same-file soft links are resolved in HDF5.
  - Data columns map to electrodes through the series' `electrodes` region, giving channel ids and `rel_x`/`rel_y` positions. The first N table rows were paired with the N columns, and brain `x`/`y` stood in for probe geometry.
  - Samples are read in their stored dtype and scaled to µV with `conversion`, `channel_conversion` and `offset`. uint16 data was clipped at 32767, and the scale fields were ignored.
  - Only an `ElectricalSeries` (or a subtype declared in the file's cached spec) is read as the trace; previously any 2-D acquisition with a rate was accepted.
  - ElectricalSeries discovery checks cached parents by type name and refuses conflicting definitions that affect series selection rather than guessing the recording clock.
- **Kilosort 4 phy folders open.** Kilosort 4 writes `channel_shanks.npy` as float32. Id arrays now accept floats holding whole non-negative numbers and still refuse anything else.
- **`sorrel blind` drops partial sorter label files.** phy rewrites `cluster_KSLabel.tsv`, `cluster_ContamPct.tsv` and `cluster_Amplitude.tsv` on save with rows only for the clusters that exist then, so the rows left over marked the roots the human never edited. A file that doesn't cover every root no longer reaches the blind input.

## [0.4.0] - 2026-11-03

### Added

- **Features view v2.**
  - **Lasso, in every lasso view:** Ctrl-drag draws it freehand, simplified to at most 64 nodes. On a closed lasso you can drag a node, double-click an edge to insert one, or right-click a node to delete it.
  - **k-means collision:** the matrix and per-cell badges count the other parts' spikes and the other clusters' spikes inside a part's hull in all 16 projections.
  - **Layouts:** compact, regular and expansive, matched to the pane's size.
- **Features 3D.** A GPU view with an orbit camera.
  - **Axis triples:** the triples of the channel set's dimensions (time, PCs and spike depth) are ranked by silhouette, and the focused 2D plot's two axes can be pinned.
  - **Hulls:** each cluster gets a hull, styled by whether the sorter or Sorrel made it. Split children show their parent's hull from before the split, and the lasso shows as a prism.
  - **Pre-merge hulls:** a merged unit shows its sources as grey dashed hulls (legend "before merge (c1 + c2)") without hovering its History row.
- **Kilosort 4 spike positions.** `spike_positions.npy` is read when present (finite, one row per spike, else ignored with a warning). Its y is the best per-spike depth for the Drift map, and its x joins depth in the Features 3D triples.
- **Pane controls.** Any pane can be maximized (button, `Ctrl+Shift+M`, `:max`) or popped out into its own window (button, `:pop`). `F11` toggles full screen.
- **Waveforms ↔ Features.**
  - **Channels:** Shift-click a Waveforms box or a Probe site to edit the Features channel set; Ctrl-click and Ctrl-right-click set channels A and B. The grid's A and B follow the best-separating pair.
  - **Alternatives:** an alternatives strip ranks the other projections.
  - **Highlight:** Waveforms outlines the focused plot's channels and draws the lassoed spikes and the PC shapes.
- **Cross-talk between views.**
  - **Spike brush:** one set of spikes, picked by a lasso, a k-means part, an amplitude threshold or the ISI refractory band, is drawn in every spike view.
  - **Time range:** Shift-drag along a time axis.
  - **Hover:** the spike under the pointer is marked in the other views.
  - **Split preview:** a lasso shows the inside and outside parts in ISI, Waveforms and Quality before you split.
  - **Ghosts:** hovering a Similar, Suggest or History row previews the merge or the state before that edit.
  - **Colour:** Features can be coloured by time or depth.
- `sorrelw.exe`, a Windows launcher without a console window: it starts the
  sibling `sorrel.exe` with the same arguments and exits. It ships in the
  zip and as a standalone `sorrel-<VERSION>-x86_64-windows-gui.exe`; on Linux
  and macOS it just execs `sorrel`.
- `sorrel install-shortcut [--remove]` adds or deletes the Start-menu
  shortcut to `sorrelw.exe` (Windows only). The Chocolatey package makes its
  own, and winget lists both executables.
- The Windows executables embed the app icon, version information and a
  manifest (long paths, UTF-8 code page, per-monitor DPI). The window has the
  app icon on every platform, and the Linux packages install it with the
  menu entry.
- Windows documentation: Start menu, SmartScreen and download verification,
  uninstall and PowerShell completions.
- The Windows tests (including the save tests) run on a hosted
  `windows-2025` runner in CI.
- **Double-blind curation bench.**
  - **`sorrel blind`:** splits a curated session (or, with `--phy-curated`, a Kilosort sort curated in phy) into the sorter's own output and the human's final state plus `provenance.json`.
  - **`sorrel diff TRUTH TEST --root INPUT`:** a spike-level score of two curations of one sort: unit recovery, merges, splits, noise exclusion and ARI, keyed by root cluster.
  - **`scripts/bench_curation.py`:** runs `sorrel auto --llm` and the MCP review agent against the human curation, with a sealed holdout and blinded adjudication.
  - **Prompts:** `SORREL_RUBRIC` and `SORREL_REVIEW` override the rubric and review instructions (the MCP `review` prompt and `sorrel auto --llm` share one source), and `sorrel agent-guide --prompt review` prints the effective text.
  - **Skill:** `export-curated-sort` packages phy-curated sorts for the bench, one package per recording; recordings where the sorter found no units are excluded.

### Changed

- **Redesigned `sorrel report`.** The page is now an askama template compiled into the binary. It opens with an overview table linking every cluster, and each card shows eight headline metrics as tiles, the template on its four strongest channels with waveform landmarks, ISI on linear and log axes, a mirrored ACG, amplitude over time and the full metric list. It follows the system dark mode on screen and prints to A4 PDF without splitting cards.
- The landing page moves from Zola to Plinth's `plinth-project`: a
  full-width animated hero (a still for reduced motion, a Waveforms crop on
  phones), six focused gallery crops with a lightbox, a self-hosted Inter
  subset, social metadata, and leaf-green download buttons that point at the
  latest release. `.#site` still merges the mdBook docs under `/docs/`, and
  the README opens with the hero.

### Notes

- Window pop-outs are exercised on Linux (X11 and Wayland). Native Windows
  window-manager behavior is not covered by CI; the Windows smoke covers the
  rest of the UI.
- On Wayland a driver that offers only vsync (FIFO) can still stall when the
  main window is fully covered, for example by a full-screen pop-out. Mesa's
  RADV, ANV, radeonsi and lavapipe drivers offer mailbox and immediate, so
  they are not affected. Sorrel's next step, should such a driver appear, is
  to skip painting a covered main window.

### Fixed

- A popped-out pane's window was destroyed and recreated whenever the main
  window was hidden (minimized, or covered by a full-screen pop-out), so `F11`
  in a pop-out never stuck. Pop-outs now stay alive, and remember full screen.
- On Wayland the app froze while its main window was fully covered, for
  example by a full-screen pop-out: a vsync present waits for a frame callback
  a covered surface never gets. Sorrel now presents without waiting there.
- A cluster made by a split now shows up in `list_clusters`, can be relabelled
  and is written to `cluster_group.tsv`, live, after `save` and after a
  reopen. It had no label slot, so everything that reads labels skipped it.
- `sorrel share`/`join` work in the Windows binary: GNU ld dropped the piying
  handler registrations (`hello: unknown message 'sorrel/hello/1'`). The
  Windows build now links with `--no-gc-sections`.
- windows-gnu builds of the `sorrel` and `sorrelw` binaries keep the linkme
  registrations on every build path (plain cargo and `cargo install` too),
  not only the Nix release build: `--no-gc-sections` now comes from the build
  script.
- Saving a Kilosort/phy dataset no longer fails on Windows with "user-mapped
  section" (os error 1224): the provider kept `spike_times.npy` and
  `spike_clusters.npy` mapped after loading, and the save renames a new
  `spike_clusters.npy` over it. A cache entry that is still mapped is skipped
  by eviction and replacement, and retried by the next GC.
- `join` refuses a host path that is absolute, has a drive (`C:\x`), a
  backslash, a colon or a `..`, which could write outside the join directory
  on Windows.
- A save, export or journal write that Windows refuses because phy, Python or
  an Explorer preview holds the file now says to close that program and try
  again.
- The listener file and `sorrel status` no longer show
  `\\?\C:\...` paths.
- The "already open" message names the owning pid on Windows: it is kept in
  `<journal>.lock.pid`, since the locked `.lock` file cannot be read there.
- `sorrel auto --llm` on Windows: an npm `.cmd` shim no longer re-parses the
  system prompt (it goes in a file for `claude`, and opencode gets its prompt as
  an attached file), and the Anthropic credential check also looks in
  `~/.config/anthropic`.
- `share` no longer tries to send the host's journal lock file, which Windows
  will not let a second handle read.
- `sorrel-relay` warns on Windows that its key file is not ACL-restricted; the
  relay is documented as a Linux/macOS server.
- `sorrel auto --llm` no longer aborts the whole run, losing every paid
  verdict, when one case has no card or one call fails. That case stays in
  review. An existing `evidence.json` is renamed aside on every run.
- `sorrel auto` refuses `--llm` together with `--discard-journal` or
  `--reuse`, and `--llm=api` checks for credentials before the analysis.
  On Windows the CLI backends use UTF-8 pipes and resolve npm `.cmd` shims.
- `brief` relation lines, `eval` and `probe` report presence over the same
  50 bins as QC, and keep every active rule threshold when rounding.
- A rule op `||>` is rejected instead of never firing, and so is a NaN or
  infinite rule value.
- An agent edit validated before the human switched to propose-only is no
  longer applied.
- Sparse phy templates that name a channel twice keep both columns.

## [0.3.0] - 2026-10-31

### Breaking

- The MCP `render` and `features` tools are removed; agents read `brief`.
  `split_proposals` and `suggest` no longer list spike indices, and
  `list_clusters` returns a TSV. The `triage` prompt is now `review`
  (`triage` still works).

### Added

- A review brief for agents: the MCP `brief` tool encodes a sort as text, with
  a header sent once, a ledger of flagged units, one-row cards and merge/split
  relations. Numbers are rounded only as far as no flag or rule threshold
  changes. On a 110-unit sort it is 34 KB in full, against 1.5 MB for the old
  per-unit tools. See [Agents](docs/src/usage/agents.md).
- `eval` computes a merge or split without applying it. Candidates have
  handles (`s12.1`, `m3`) that `split`, `propose` and `decide` accept.
- `probe` answers `acg`, `ccg`, `compare`, `window`, `split C by=…` and `eval`
  queries.
- `rules_eval` and `rules_apply`: an agent writes threshold rules (now with
  `name`, `all` conditions and `|x|` ops), sees only the units near a
  threshold or at odds with Bombcell/UnitRefine, and applies them as one undo
  step. `decide` applies a batch of decisions as one undo step.
- `cluster_qc.tsv` gains waveform (trough-to-peak, half-width, extrema),
  footprint (centroid, decay length, 80% radius, propagation), refractory,
  burst, amplitude-dip and drift-slope columns, all usable in rules.
- `sorrel auto --llm` sends the brief: its header is cached with the rubric
  and each case is one card row or one counterfactual line. `evidence.json`
  stores the exact input with each verdict, and an older `evidence.json` is
  renamed aside, not deleted.
- GitHub releases include a standalone `sorrel-<VERSION>-x86_64-windows.exe`
  next to the zip, checksummed in `SHA256SUMS.txt` and signed like the other
  assets.
- `sorrel auto --llm` runs on the agent CLIs you are logged in to: bare
  `--llm` uses `claude`, `--llm=codex` and `--llm=opencode` the others, and
  `--llm=api` keeps the Anthropic API. Tools are disabled and each case runs
  in an empty directory. `evidence.json` records the backend in `model`.

### Changed

- Bare `--llm` now uses the `claude` CLI instead of the Anthropic API, and
  `--llm-model` has no default (each backend uses its own; `claude-opus-5`
  for `api`). `--llm` takes its backend as `--llm=NAME`.

### Fixed

- Sparse phy templates (`template_ind.npy`) are mapped onto their probe
  channels. They were read as if on channels 0 to n−1.

## [0.2.4] - 2026-10-29

### Breaking

- `sorrel <DATA_DIR>` is now `sorrel open <DATA_DIR>`. Bare `sorrel` starts
  the launcher.
- `sorrel --headless <DATA_DIR>` is now `sorrel run --headless <DATA_DIR>`.
- `sorrel --export-qc DIR` is now `sorrel qc <DATA_DIR> --out DIR`.
- `sorrel --clear-cache DIR` is now `sorrel clear-cache <DATA_DIR>`.
- `sorrel serve` is removed; use `sorrel mcp`.
- The MCP listener file moved from `<DATA_DIR>/.sorrel/mcp.json` to a per-user
  directory: `$XDG_RUNTIME_DIR/sorrel/mcp/<hash>.json` (fallback
  `~/.cache/sorrel/mcp/`; `%LOCALAPPDATA%\sorrel\mcp\` on Windows). Use
  `sorrel mcp` rather than reading it.

### Added

- Tabs and a launcher in the GUI. `sorrel open` adds a dataset as a tab to the
  running window. The launcher offers Open dataset…, drag-and-drop and recent
  datasets. Ctrl-O opens, Ctrl-W closes a tab, Ctrl-Tab and Ctrl-Shift-Tab
  switch tabs.
- `sorrel run` runs the GUI in the foreground; `--standalone` always starts a
  separate window.
- `sorrel status [--json]` lists the running GUI, its tabs and session hosts.
- `sorrel call` runs one MCP tool from a shell.
- `sorrel mcp tools` lists the MCP tools offline; `sorrel mcp config` prints how
  to register sorrel with an agent.
- `sorrel agent-guide` prints a primer for LLM agents.
- `sorrel completions` for bash, zsh, fish, elvish and PowerShell.
- `sorrel describe --json`.
- History that never discards: undo moves back, an edit after an undo starts
  a branch, and the whole tree survives saving and reopening. A **History**
  pane lists every edit with who made it and when, marks branches and saves,
  and goes back to any edit on click. See [History](docs/src/usage/history.md).
- One session host for the GUI, MCP agents and remote guests. Every edit is
  journaled with its actor (you, an agent's client name, an algorithm, a
  remote peer).
- `sorrel mcp <DATA_DIR>` connects an agent to the GUI or headless host on
  the directory, or serves the dataset itself. `sorrel run --headless <DATA_DIR>`
  runs the host without a window. See [Agents](docs/src/usage/agents.md).
- Agent edits in the GUI: a toast names the agent and the edit, the touched
  clusters are selected and tinted in the table, and the top bar lists the
  connected agents with an activity dot.
- **Direct | Propose** switch for agents. Under Propose, agent edits wait as
  cards in the new **Proposals** pane; Accept applies one as your decision
  (an accepted split keeps the agent as its method), Reject leaves the
  not-merge / not-split memory.
- Agents get `notifications/message` when someone else changes the session.
- The Windows smoke test on a real runner now runs `sorrel mcp` over stdio,
  `sorrel mcp` attached to a `run --headless` host through its
  `%LOCALAPPDATA%` listener file, and `sorrel auto` through `uv.exe`.

### Changed

- The curation journal is format v3, a tree of edits with their actor and
  time, head moves and save seals. v1 and v2 journals are upgraded on open,
  their undone commands kept as branches; sorrel 0.2.3 and earlier refuse a v3 journal
  ("not a sorrel journal (bad magic)") instead of truncating it. Remote protocol v3.
- Saving no longer clears the undo history. For phy directories, the first
  save that replaces a file keeps its original in `sorrel_original/` (listed
  in `sorrel_original/ROOT`), and reopening replays the journal onto those
  originals.
- Opening a phy directory whose `spike_clusters.npy` or `cluster_group.tsv`
  changed outside sorrel since its last save (e.g. curated in phy) fails
  instead of letting the next save overwrite that work.
  `--discard-journal` now renames the journal and `sorrel_original/` aside
  instead of deleting them.
- After a rescue save, undoing the rescue and saving again writes the
  original per-spike arrays back; the directory no longer needs a reopen.
- MCP agents can edit while the GUI is open; `propose`, `select` and `selection` work in the same
  server.
- Hovering the save status shows the save path or the full error. It no
  longer says whether the undo history was sealed, because saving keeps it.
- The winget and Chocolatey packages depend on uv (`astral-sh.uv`, `uv`),
  so `sorrel auto` works right after install.
- The Windows install docs say the packages install `uv`, and the agents
  page has a Windows MCP config example.

### Fixed

- `sorrel auto` on Windows finds `uv.exe` on `PATH` (it looked for `uv`) and
  falls back to `python`, not `python3`, when uv is missing.

## [0.2.3] - 2026-10-29

### Fixed

- The `sorrel-ui` crate no longer ships its kittest snapshot PNGs (~25 MB),
  which crates.io rejected as too large. This left `sorrel-ui` and `sorrel`
  unpublished at 0.2.2.

## [0.2.2] - 2026-10-28

### Added

- Unit origin: every unit is `Auto[<sorter>]` or `Sorrel[Manual]`,
  `Sorrel[Algo:<name>]` or `Sorrel[LLM:<name>]`, with direct parents and a
  free-text note (`:note`). Auto units edited in sorrel are tagged `tuned` or
  `split`; units phy already edited are tagged `external`. Saved in
  `cluster_sorrel_annotations.tsv` and as a curation.json `origin` label.
  `--sorter NAME` overrides the detected sorter name.
- `sorrel rescue`: FDR-controlled matched-filter spike rescue for existing
  units, with hybrid-injection recall checks.
- In-place `AddSpikes`: rescued spikes are journaled as one undoable batch.
- Home Manager module (`homeManagerModules.default`, `programs.sorrel`), and a
  `sorrel.desktop` menu entry in the Nix packages.
- `checks.workspace-tests`: every workspace test under nextest in the Nix
  sandbox, the UI snapshot states on pinned lavapipe (`SORREL_REQUIRE_GPU`
  fails instead of skipping). simit qualifies every x86_64-linux flake check
  as an exact installable (`nix-builds.yaml`).
  Save rewrites every per-spike array, with backups in `sorrel_original/`.

### Changed

- The curation journal is format v2 (`Split` records how the unit was made,
  plus `AddSpikes`). v1 journals are upgraded on open; sorrel 0.2.x refuses
  a v2 journal instead of truncating it. Remote protocol v2.
- Suggestions are memoised per cluster. Re-ranking after an edit takes
  137 ms instead of 807 ms on 1000 clusters and 2M spikes (about 5.7×).
- Merge suggestions include drift-fragment pairs: nearby peak channels with
  complementary firing over time.
- Split suggestions ignore amplitude bimodality that bursting explains
  (reason `burst_explained`).
- Per-cluster cache keys no longer include the journal head, so caches
  survive unrelated edits.

### Fixed

- The cluster table's "amp" column is mean spike amplitude × template
  peak-to-peak, as in phy. It used to show the template peak alone, which
  is the same for every cluster on unit-norm Kilosort templates.
- The `sorrel` crate is published again. Its embedded SpikeInterface
  sidecar (`sorrel_auto.py`) now lives inside the crate. 0.2.1's
  crates.io release stopped at `sorrel` because the packaged crate could
  not find the script; the other eight crates are on crates.io at 0.2.1.

### Changed (UI)

- **phy-parity views fit their panes.**
  - CCG, ISI, Waveforms and Scatter keep their main control on one row and
    put the rest in a ⚙ popover, so toolbars no longer wrap or overlap.
  - **Cluster table:**
    - The default columns (ID, ch, fr, n, qual, label) fit the panel, which
      opens at 22% of the window.
    - depth, sh, amp, isi, tags, origin and note are opt-in from the header
      menu.
    - Only the label cell is coloured, and descending sorts show ▼.
  - **Similar:** drops the repeated filter block.
  - **Features:**
    - Selected clusters are drawn over dimmed background spikes.
    - The grid adapts to the pane width, with square cells and readable
      labels.
    - Axes fit the spikes shown.
  - **Waveforms:** overlays the selected clusters by default, with a colour
    legend. "overlap" (`o`) switches to phy's side-by-side layout.
  - **CCG:** cells keep a 120 px minimum and scroll; axes sit on the outer
    edges; chips are readable.
  - **ISI:** overlays every selected cluster in one plot, with a shaded
    refractory band and per-cluster "<1 ms" chips.
  - **Scatter:** fills its pane, rings the selection, and labels axes with
    units.
  - The third selection colour is purple instead of red, so a selected
    cluster no longer looks like an error.
- **Roomier layout.**
  - Text is 14 px, captions are at least 11 px, and controls and table rows are 24 px.
  - The top bar is 36 px and tab bars are 30 px, with 6 px gaps between panes.
  - The cluster panel opens at 340 px.
- **Save state is always visible.** A chip next to the title reads
  "unsaved", "saved" or "save failed". Hovering it shows the save path,
  whether the undo history was sealed, or the full error.
  - A Save button joins Undo, Redo and Merge, and Merge names its target
    ("Merge 2 -> c1").
  - The save message no longer prints over the toolbar.
- **Cluster table.**
  - Numbers are right-aligned monospace.
  - A selected row keeps its red and orange scores readable and shows its
    selection colour in a bar at the left edge.
  - IDs no longer shift when a row is selected.
  - The tags column appears only when some cluster has tags.
  - Clicking a row's text now selects the cluster. It used to start a text
    selection, and the Similar table had the same problem.
- **New default layout.**
  - Three tab groups sit along the top: Shape, Compare and Assess.
  - Below them, a Time group (Raster, Drift, Contam·time, PSTH) sits beside the trace.
  - Saved per-dataset layouts are kept.
- **Plot axes sit outside the data.**
  - Tick labels live in their own margins and units are axis titles, so labels no longer
    collide with data or clip at pane edges.
  - Trace channel numbers have a gutter, and the trace has a time axis.
  - The trace is drawn in neutral grey, so selection markers stand out.
- **Clearer panes.**
  - **CCG:** y-axis, ±50 ms ticks, a visible refractory band and a sparse-data note.
  - **PSTH:** step bars and the per-event breakdown.
  - **Raster:** selected clusters in their selection colour and the rest in neutral grey.
  - **Stats:** marks where the selected cluster falls.
  - **Quality:** every sub-score coloured and the weakest bold.
  - **Drift:** "no measurable drift" instead of repeated ticks.
  - **Contam·time:** says when there is too little data.
  - **Waveforms:** use the cell height and show a scale bar.
  - **Probe:** drawn to scale with channel labels.
- **Dialogs.**
  - **Quit:** the destructive "Quit without saving" is red, and "Save & quit" is the focused default.
  - **Load error:** shows the full path.
  - **Loading:** larger, readable loading screen.
  - **Help:** scrolls instead of clipping.
- **Contrast.**
  - Secondary text, unchecked checkboxes, and plot grid and reference lines now meet
    WCAG AA in both themes (pinned by a unit test).
  - Light-theme window shadows are soft.

## [0.2.1] - 2026-10-28

### Fixed

- A GPU backend that rejects a compute kernel no longer kills Sorrel. Kernel
  creation now runs under wgpu error scopes, so a driver or shader-compiler
  failure (FXC on D3D12 was the case seen) leaves trace preprocessing on the
  CPU and logs one warning naming the adapter and backend, instead of
  panicking at startup. Uncaptured wgpu errors on Sorrel's own devices are
  logged rather than fatal.
- `sorrel gpu-check` reports "kernels unavailable" per adapter and carries
  on with the others instead of panicking. It exits non-zero on a CPU/GPU
  mismatch, or when no compute-capable adapter can run the kernels.

### Changed (release)

- First release on winget (`winget install Caniko.Sorrel`). The release
  workflow now submits the manifests through the GitHub API; 0.2.0's
  submission failed because `wingetcreate` needs .NET, which hosted
  runners lack under wine.
- The workspace crates publish to crates.io from CI in dependency order,
  through simit's trusted publisher, instead of by hand.
- Every change now runs the Windows build on a real `windows-2025` runner:
  `gpu-check` on DX12, headless `qc` and `report`, a GUI launch with a
  screenshot, and a Python wheel install.

## [0.2.0] - 2026-10-26

### Fixed (data integrity)

- Old SpikeInterface phy exports load. Their `amplitudes.npy` is int16 and
  their `channel_positions.npy` int64. Integer arrays read where floats are
  expected are now widened instead of rejected.
- `sorrel auto` changes:
  - **Geometry check.** On recordings whose channel positions look like
    indices (< 5 µm apart, e.g. tetrode sorts), it warns and tags every
    unit `review:geometry`. Bombcell's and UnitRefine's spatial metrics are
    meaningless there. On two labelled tetrode recordings it called 58 of 65
    human-kept units noise.
  - **Reruns are reproducible.** The random spike sample is seeded, and the
    analyzer cache is keyed on the extension parameters.
  - **No full recompute after a save.** The cache key is now the spike-train
    values rather than the file bytes.
  - **`bc:*` reason tags follow SpikeInterface's rules.** Bounds are
    inclusive and NaN metrics fail where Bombcell says they do. Previously
    the tags could name a rule the unit had passed. Labels were unaffected.

- Per-spike arrays stored as `(n, 1)` columns, as written by Kilosort 2 and
  SpikeInterface's `export_to_phy`, now load. They used to fail with
  "expected 1-D array".

- **Saving no longer corrupts the next session.** `Ctrl-S` on a phy /
  Kilosort directory now reseals the journal against the freshly written
  `spike_clusters.npy`, and the binary seals every journal against its
  data on open, so a reopen loads the saved state once instead of
  replaying every edit (and every split) a second time on top of it.
  Journals sealed against other data fail closed with a message naming
  `--discard-journal`. SortingAnalyzer, NWB and `rez.mat` sessions keep
  their journal as the source of truth and are never resealed.
- The journal file is `sorrel.journal` (it was never SQLite); a legacy
  `sorrel.sqlite` is still picked up with a warning.
- `quality_metrics.csv` accepts tab- and semicolon-separated files;
  `cluster_KSLabel.tsv` seeds labels when there is no `cluster_group.tsv`
  (and is no longer mistaken for a numeric metric); `--export-qc` works
  for every backend; the QC JSON key is `firing_rate` like the TSV.
- `spike_clusters.npy` is saved in `spike_times.npy` row order. It used to be
  written in time order, which misaligned it with `amplitudes.npy`,
  `pc_features.npy` and the other per-spike arrays whenever the source was
  unsorted or had simultaneous spikes in different clusters.

### Fixed (GPU)

- **No more crashes on the OpenGL fallback.** When wgpu picks a GL adapter
  (old Intel iGPUs, NVIDIA without a Vulkan driver, VMs, `WGPU_BACKEND=gl`),
  eframe gets no compute support; trace CMR and high-pass now stay on the
  CPU there instead of panicking on pipeline creation.
- **Long trace windows no longer crash on any GPU.** Windows longer than
  about 2 s at 30 kHz exceeded the 65,535-workgroup and 128 MiB
  storage-buffer limits; the kernels now check device limits and the trace
  falls back to the CPU.
- **OpenGL on NVIDIA no longer loses the device.** wgpu's indirect-call
  validation builds a compute pipeline on every device, which NVIDIA's GL 3.3
  EGL context cannot run. Sorrel issues no indirect calls, so it is off for
  every Sorrel wgpu instance (`WGPU_VALIDATION_INDIRECT_CALL=1` restores it).
- **The Linux tarballs and the AppImage use the host's GPU drivers.** They
  used to ship a Nix-built binary (glibc 2.44, `/nix/store` loader) that
  either did not start on Ubuntu or Fedora or found no GPU. They are now
  built with cargo-zigbuild against glibc 2.31 and load the host's
  Vulkan/GL libraries, and with them its Mesa or NVIDIA driver. The
  AppImage wraps that binary instead of a Nix closure.
- **The Windows release builds again.** `aws-lc-sys` (via libp2p-quic)
  needs winpthreads' `<sched.h>`, which the MinGW compiler did not see.

### Added (automatic curation)

- **`sorrel auto`**: Kilosort output in, curated session out. An embedded
  SpikeInterface (≥ 0.105) pipeline runs:
  - redundant-unit detection
  - the `similarity_correlograms` and `slay` merge presets
  - Bombcell and UnitRefine labels on the merged units
  - with `--llm`, a Claude verdict on the units the classifiers disagree on
    or are unsure about, and on merges only one preset found

  The structured numeric evidence and each verdict are kept in
  `evidence.json`. Everything is applied as one undoable batch.
  See [Automatic curation](docs/src/usage/auto-curation.md).

- **Cluster tags.** Every automatic decision records its source (`src:*`,
  `merged:*`, `bc:*`, `conf:*`), and uncertain ones get `review:*`.
  - Tags are journaled and undoable (`CurationCommand::Tag`).
  - They are saved to `cluster_sorrel_tags.tsv` (a phy column) and to a
    `tags` category in `curation.json`.
  - The cluster table has a tags column and a **review** filter, and its
    filter box matches tags.
  - A GUI edit clears the cluster's `review:*` tags and adds `src:human`.
- `sorrel apply --curation FILE` imports a SpikeInterface `curation.json`
  (labels, tags and merges) as one undoable batch. Importing the same
  document again changes nothing.
- `sorrel report --tag PREFIX` renders only matching clusters
  (`--tag review:` gives the review queue).
- `sorrel serve` adds `tag` and `evidence`, and `list_clusters` takes a tag
  filter.

### Added (CLI and interchange)

- **Python wheels on PyPI as `sorrel-ephys`** (`pip install sorrel-ephys`,
  then `import sorrel`; PyPI's `sorrel` is an unrelated project), also
  attached to every GitHub release: one `cp38-abi3` wheel per
  platform (manylinux_2_34 x86_64 / aarch64, win_amd64, macosx_11_0_arm64)
  with the `sorrel` Python API and the GUI binary, assembled by
  `nix/wheel.nix` from the release cross builds and uploaded by the release
  workflow with PyPI trusted publishing. `sorrel.launch` also finds
  the bundled binary when the kernel's PATH lacks the environment's
  scripts directory.
- **Windows packages on winget (`Caniko.Sorrel`) and Chocolatey
  (`sorrel`).** The release workflow submits both from the release's
  Windows zip on every stable tag. The repository now carries the
  `LICENSE-MIT` and `LICENSE-APACHE` texts its `MIT OR Apache-2.0` license
  names.
- `sorrel gpu-check` lists every GPU adapter wgpu can see (vendor, backend,
  driver) and checks CMR, high-pass and mean-snippet kernels against the CPU
  on each, exiting non-zero on a mismatch. Headless GPU contexts (tests,
  this command) honour `WGPU_BACKEND`, `WGPU_ADAPTER_NAME` and
  `WGPU_POWER_PREF`, like the GUI.
- `clap` command line with subcommands: `qc`, `suggest [--json]`,
  `apply --rules FILE [--dry-run] [--save]` (QC-threshold auto-labels as
  one undoable batch), `report` (self-contained HTML with per-cluster
  metrics, template, ISI and ACG as inline SVG), `serve` (JSON-RPC 2.0
  over stdio in MCP shape: metrics, suggestions, SVG plots, journaled
  relabel / merge / split / undo / save), `diff A.tsv B.tsv` (confusion
  table, Cohen's kappa, disagreements), `journal dump|replay`,
  `clear-cache`. `sorrel <DIR> [flags]` still opens the GUI.
- **Full phy export** (Cargo feature `phy-export`, on by default):
  `sorrel export-phy <DIR> --out OUT [--copy-raw]`, the `export_phy`
  serve tool, an **Export phy** button and `Session.export_phy(out)` in
  `sorrel-py` all write a complete phy template-gui directory from any
  backend. A phy source is copied with its curation applied. SortingAnalyzer,
  NWB and `rez.mat` sessions get mean templates computed from the raw trace.
  `params.py` points at the raw file; `--copy-raw` (or an NWB source, whose
  trace lives in memory) streams it into `recording.dat`.
- Every save also writes SpikeInterface's `curation.json`
  (`format_version` 2) next to the phy files; labels (and, for
  SortingAnalyzer folders, pending merges and splits) round-trip through
  `spikeinterface.curation.apply_curation`. The file is read back on open
  to seed labels. SortingAnalyzer unit ids are preserved.
- `sorrel-py`: in-process `sorrel.Session` (open, qc, suggest, labels,
  set_label, merge, split, undo, redo, save, curation) sharing the GUI's
  journal; `open_analyzer` keeps its directory by default so the
  curation survives, and `read_curation` loads it for SpikeInterface.
- Library: `Session::version()` (monotonic cache key),
  `Session::reseal`, `applied_commands`, `primary_template`;
  `Journal::replay_at`, `n_records`; `sorrel_data::open` and
  `sorrel_io::detect` shared by the binary and the bindings;
  `DataProvider::unit_id`.

### Added (library, for the science views)

- `sorrel_compute::psth` (peri-event histogram plus per-event relative
  spike times) and `sorrel_io::Events` (`events.csv` `time,label` in
  seconds, or `events.npy`), the data side of an event-aligned view.
- `sorrel_data::spike_depths`: per-spike depth from PC-weighted centre of
  mass with a template-peak fallback, the data side of a real drift map.
- `sorrel_compute::subtract_channel_median_grouped`: common-median
  referencing within each shank, threaded through sorrel-render as
  `build_trace_vertices_{cfg,gpu}_shanked` and a public
  `apply_preproc_cpu`.

### Changed (performance)

- `ClusterIndex::from_provider` merges the per-cluster spike buckets with a
  heap instead of an argmin scan: 1 M spikes at 1000 clusters 1.07 s →
  75 ms, at 100 clusters 116 ms → 23 ms (bench
  `seed_amplitudes_cache`, `SORREL_BENCH_CLUSTERS`).
- `.npy` files are memory-mapped and, when the on-disk type already
  matches, copied with one `memcpy` instead of decoded element by element;
  peak memory per array drops from 2× to 1×. `pc_features.npy` and
  `templates.npy` are shared (`Arc`) between the provider and the cluster
  index instead of copied.
- mtscomp `.cbin` + `.ch` recordings (the IBL archive format) open
  directly: point `params.py:dat_path` (or `--dat`) at the `.cbin` and
  windows are inflated on demand with a small chunk cache.

### Added (UI)

- **Export phy** button next to Export QC: writes the curated session as a
  phy directory beside the dataset (`<dataset>_phy`) on a worker thread.
- Dockable layout: every view is an `egui_tiles` tile that can be dragged,
  split, closed and reopened (`View` menu, `+` per tab bar, "Reset layout").
  The layout, table sort/filter, trace settings and last selection persist
  per dataset in `<dataset>/.sorrel/ui.json`.
- Merge the selection with `Ctrl/Cmd-G` or the **Merge N** button; multi-
  cluster relabels are journaled as one batch so one undo reverts them.
- Keyboard help overlay (`?` / `F1`), Undo/Redo buttons that name the
  command, status toasts for every curation step, dismissable errors,
  window title with dataset name and dirty marker, and a modal confirm
  dialog (Enter / Esc) including an unsaved-changes guard on quit.
- Trace pane: channel labels, time axis, spike ticks for the selection on
  each cluster's peak channel, drag/wheel pan and Ctrl-wheel zoom.
- Raster highlights the selected rows and outlines the trace window;
  Similar rows are clickable; plots carry axis ticks; probe rings always
  follow the selection.
- Loading screen while a recording is seeded on a worker thread; Suggest
  ranking and quality metrics run in the background with spinners.
- PSTH pane: event-aligned firing rate and per-trial raster from
  `events.csv` / `events.npy`, `--events FILE` or an NWB trials table
  (`start_time`, labelled by `trial_type`); the Drift pane plots spike depth over time
  when the backend can estimate it; the Trace pane offers per-shank CMR on
  multi-shank probes.

### Changed (UI)

- Waveforms and mean waveforms follow the Trace pane's HP/CMR toggles
  (per shank when enabled) instead of always showing the raw recording;
  each snippet is read with a filter-settling margin so the HP transient
  never reaches it.
- `J`/`K` and Shift-click follow the cluster table's visible order instead
  of raw ids; whole rows are clickable and the table scrolls to the
  keyboard selection.
- Clusters are coloured by their position in the selection, consistently
  across all views; plot colours follow the egui light/dark theme.
- `Ctrl/Cmd` + letter no longer triggers the plain-letter label keys.
- Correlograms, quality metrics and trace vertices are memoised per
  selection/curation version instead of being recomputed every frame; the
  raster vertex buffer is uploaded to the GPU once per change instead of
  every frame.

### Fixed (UI)

- **Trace view shows spikes.** Gain followed the dtype's full scale (32768
  for int16), so spikes of a few hundred counts drew as flat lines. The
  window's largest excursion now spans one channel row.
- **Views get more room.** The cluster panel no longer opens at ~40% of a
  1280 px window: table columns size to their content and the filter strip
  wraps. Only the active tab shows its close button, so most tab titles fit
  without the overflow arrows.
- Captions that were clipped now fit or wrap: Quality (its wide table
  scrolls sideways), Features axis pickers, CCG and Waveforms.
- **Contrast.** Weak text in dark mode, warnings in light mode and errors in
  both now meet WCAG AA. A unit test pins the colours.
- **Accessibility.** Screen readers are supported (eframe `accesskit`). Pane
  tabs and the cluster filter now have accessible names.
- The load-error screen names the dataset.

### Added (testing)

- `crates/sorrel-ui/tests/ui_states.rs` drives the real app headless with
  egui_kittest. It renders 26 states (startup, selection, help, quit
  confirmation, load error, a 40-unit dataset across eight panes; dark and
  light) through wgpu and compares them with committed snapshots. The dev
  shell pins Mesa's lavapipe (`SORREL_LAVAPIPE_ICD`), so GPU-less CI runners
  render the same pixels as a workstation. Accept intended changes with
  `UPDATE_SNAPSHOTS=1 cargo test -p sorrel-ui --test ui_states`.

## [0.1.0] - 2026-05-25

### Added

- Initial first-publish release for the Sorrel workspace.
- Native spike-sorting curation GUI and supporting crates for data loading,
  compute kernels, GPU helpers, rendering, and UI integration.
- Rebuildable derived-data cache for expensive local artifacts, including
  cache keys, rkyv archive storage, bounded garbage collection, and dataset
  cache clearing.
- Forgejo release workflows generated by simit for the publishable crates.

### Notes

- All workspace crates are first-publish candidates at `0.1.0`; none are
  expected to exist on crates.io before this release.
- Downstream dry-runs can fail until their local path dependencies have been
  published in order. See `RELEASE.md` for the publish sequence.

[Unreleased]: https://github.com/caniko/sorrel/compare/0.7.0...HEAD
[0.7.0]: https://github.com/caniko/sorrel/compare/0.6.0...0.7.0
[0.6.0]: https://github.com/caniko/sorrel/compare/0.5.1...0.6.0
[0.5.1]: https://github.com/caniko/sorrel/compare/0.5.0...0.5.1
[0.5.0]: https://github.com/caniko/sorrel/compare/0.4.0...0.5.0
[0.4.0]: https://github.com/caniko/sorrel/compare/0.3.0...0.4.0
[0.3.0]: https://github.com/caniko/sorrel/compare/0.2.4...0.3.0
[0.2.4]: https://github.com/caniko/sorrel/compare/0.2.3...0.2.4
[0.2.3]: https://github.com/caniko/sorrel/compare/0.2.2...0.2.3
[0.2.2]: https://github.com/caniko/sorrel/compare/0.2.1...0.2.2
[0.2.1]: https://github.com/caniko/sorrel/compare/0.2.0...0.2.1
