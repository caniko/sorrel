# CLI Reference

```text
sorrel
sorrel open <DATA_DIR> [OPTIONS]
sorrel run [<DATA_DIR>] [OPTIONS]
sorrel <SUBCOMMAND> ...
```

Use `sorrel` for the detached GUI launcher, `sorrel open` for a dataset tab,
or `sorrel run` for the foreground GUI (add `--headless` for agents).
Subcommands can process the same datasets without a window.

`<DATA_DIR>` can be a phy / Kilosort or SortingAnalyzer directory, or a
Neuralynx tetrode file (`*.ntt`). Builds with
[HDF5 support](installation.md#with-cargo) also accept `*.nwb` and `rez.mat`.

## Subcommands

| Subcommand                                                                                                                              | What it does                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `open <DATA_DIR> [OPTIONS]`                                                                                                             | Open the dataset as a new tab in the running GUI, or start the GUI detached if none is running. If the dataset is already open, its tab is focused. See [Opening a window](#opening-a-window).                                                                                                                                                                                         |
| `run [<DATA_DIR>] [OPTIONS]`                                                                                                            | The GUI in the foreground, with logs and Ctrl-C. Hands the dataset to a running window as a tab. `--standalone` always starts a separate window; `--headless` runs the session host with no window.                                                                                                                                                                                    |
| `status [<DATA_DIR>] [--json]`                                                                                                          | The running GUI (pid, tabs), every session host (dataset, kind, pid, port, alive) and the log file of a detached GUI. See [Status](#status).                                                                                                                                                                                                                                           |
| `call <DATA_DIR> [OPTIONS] <TOOL> [ARGS_JSON]`                                                                                          | Run one MCP tool from a shell. See [Call](#call).                                                                                                                                                                                                                                                                                                                                      |
| `agent-guide`                                                                                                                           | Print a primer for LLM agents, with the live command list, MCP tools and running hosts. See [Agent guide](#agent-guide).                                                                                                                                                                                                                                                               |
| `completions <SHELL>`                                                                                                                   | Print a completion script for `bash`, `zsh`, `fish`, `elvish` or `powershell`. See [Completions](#completions).                                                                                                                                                                                                                                                                        |
| `install-shortcut [--remove]`                                                                                                           | Windows only: create (or delete) the Start-menu shortcut `Sorrel.lnk`, which runs `sorrelw.exe` with the app icon. See [Windows](installation.md#windows).                                                                                                                                                                                                                             |
| `qc <DATA_DIR> --out DIR [OPTIONS]`                                                                                                     | Run every metric on the current curation and write `cluster_qc.tsv`, `cluster_qc.json`, and a provenance sidecar into `DIR`.                                                                                                                                                                                                                                                           |
| `suggest <DATA_DIR> [--json] [OPTIONS]`                                                                                                 | Rank generative evidence (Janus), or merge and split suggestions; a table by default, JSON with `--json`.                                                                                                                                                                                                                                                                              |
| `rehome <DATA_DIR> --cluster ID [--apply] [--save] [--json] [OPTIONS]`                                                                  | Score a donor cluster's spikes against nearby same-shank units and commit whole moves as `Merge` or coherent subsets as one undoable `Batch([Split, Merge])` (dry run unless `--apply`).                                                                                                                                                                                               |
| `rerun <DATA_DIR> --cluster ID [--sorter NAME] [--device DEV] [--channels COLS] [--json] [OPTIONS]`                                     | Run an advisory bounded local SpikeInterface sorter (`lupin`, `kilosort4`, `dartsort`, `vanillasort`, `rtsort`, `spykingcircus2`, `tridesclous2`, `mountainsort5`, `simple`) on a verified padded crop and compare core detections to curation. Note: `--channels` selects zero-based raw-file columns here; use `--raw-channels` and `--source-sorter` for the open-option overrides. |
| `apply <DATA_DIR> (--rules FILE \| --curation FILE) [--dry-run] [--save]`                                                               | Label clusters from QC-metric threshold rules or import a SpikeInterface `curation.json` as one undoable batch (see `docs/src/usage/rules-example.toml`), or dispatch each new record of a Janus v1 JSONL journal into the bundle history.                                                                                                                                             |
| `auto <DATA_DIR> [--llm[=BACKEND]] [--llm-model MODEL] [--gain-to-uv UV] [--no-merge] [--no-unitrefine] [--reuse] [--dry-run] [--save]` | Automatic curation with SpikeInterface (merge presets, Bombcell + UnitRefine, optional LLM tiebreak), applied as one undoable batch with provenance and `review:*` tags; see [Automatic curation](../usage/auto-curation.md).                                                                                                                                                          |
| `rescue <DATA_DIR> [--apply] [--save] [OPTIONS]`                                                                                        | Matched-filter rescue of spikes the sorter missed from existing units (FDR-controlled); a dry run unless `--apply`. See [Spike rescue](../usage/rescue.md).                                                                                                                                                                                                                            |
| `report <DATA_DIR> [--out FILE] [--clusters IDS] [--label L] [--tag PREFIX]`                                                            | Self-contained HTML: an overview table, then one card per cluster with headline metrics, tags, template on its strongest channels, ISI (linear and log), ACG, amplitude over time and every metric; prints cleanly to PDF. `--tag review:` renders the review queue.                                                                                                                   |
| `review <DATA_DIR> [--bind ADDR] [--open]`                                                                                              | Read-only web view of the final automatic curation: cluster metrics, plots, evidence and merged-unit groups. Binds to loopback by default; never writes. See [Review](#review).                                                                                                                                                                                                        |
| `share <DATA_DIR> [--port N \| --relay ADDR]`                                                                                           | Host this dataset for a remote curator (see [Remote curation](../usage/remote.md)).                                                                                                                                                                                                                                                                                                    |
| `join <CODE> [--direct ADDR \| --relay ADDR] [--into DIR]`                                                                              | Join a shared session as the remote curator.                                                                                                                                                                                                                                                                                                                                           |
| `mcp [<DATA_DIR>] [OPTIONS]`                                                                                                            | MCP over stdio for agents and notebooks: compact briefs, probes, suggestions, re-homing, journaled relabel / merge / split / undo / save, proposals, and Janus bundle tools. Without `<DATA_DIR>` it attaches to the GUI's active tab or the only running host; see [Agents](../usage/agents.md).                                                                                      |
| `mcp tools [<DATA_DIR>] [--json]`                                                                                                       | List this dataset's MCP tools, or the classical tools offline.                                                                                                                                                                                                                                                                                                                         |
| `mcp config [--client claude \| codex \| json] [<DATA_DIR>]`                                                                            | Print how to register sorrel with an agent. See [MCP tools and config](#mcp-tools-and-config).                                                                                                                                                                                                                                                                                         |
| `diff <A> <B> [--json] [--root DIR]`                                                                                                    | Compare two Janus bundles or v1 JSONL journals, two `cluster_group.tsv` files, or (with `--root`) two curated directories spike by spike ([Blind bench](#blind-bench)).                                                                                                                                                                                                                |
| `blind <DATA_DIR> --input <IN> --truth <TRUTH>`                                                                                         | Write a double-blind bench pair from a curated session ([Blind bench](#blind-bench)).                                                                                                                                                                                                                                                                                                  |
| `journal stats <PATH> [--idle-cap-secs N] [--format text\|json\|markdown\|latex] [--out FILE]`                                          | Summarize active curation and the full branching v3 journal history.                                                                                                                                                                                                                                                                                                                   |
| `journal audit-card <PATH> [--out FILE]`                                                                                                | Verify replay and spike assignments, and write a versioned JSON provenance card (`curation_audit.json` by default).                                                                                                                                                                                                                                                                    |
| `journal dump <JOURNAL> [--json]`                                                                                                       | Validate and print committed journal records, oldest first (Janus bundles also validate replay).                                                                                                                                                                                                                                                                                       |
| `journal replay <DATA_DIR> --out DIR`                                                                                                   | Replay the journal and write `spike_clusters.npy`, `cluster_group.tsv`, `curation.json` into `DIR`.                                                                                                                                                                                                                                                                                    |
| `export-phy <DATA_DIR> --out DIR [--copy-raw]`                                                                                          | Write the curated data as a complete phy directory into `DIR`, from any backend; see [Exporting a phy directory](../usage/saving.md#exporting-a-phy-directory).                                                                                                                                                                                                                        |
| `export-nwb <DATA_DIR> (--out FILE \| --into FILE) [OPTIONS]`                                                                           | Write curated units to a new or existing NWB file (enabled with default `hdf5` feature).                                                                                                                                                                                                                                                                                               |
| `gpu-check`                                                                                                                             | List every GPU adapter and check the compute kernels against the CPU on each; see [GPU drivers](installation.md#gpu-drivers).                                                                                                                                                                                                                                                          |

Every subcommand that takes `<DATA_DIR>` accepts the open options below (on
`rerun`, `--channels` and `--sorter` are renamed `--raw-channels` and
`--source-sorter`), opens the data through the same backend detection, and
replays the same curation journal as the GUI, so headless output always
reflects the current curation.

The old spellings are removed: `sorrel <DATA_DIR>` is `sorrel open`,
`--headless` is `sorrel run --headless`, `--export-qc DIR` is `sorrel qc
<DATA_DIR> --out DIR`, `--clear-cache` is `sorrel clear-cache`, and `serve`
is `mcp`.

## Opening a window

Bare `sorrel` starts the GUI detached from the terminal, showing a launcher
(Open dataset…, drag-and-drop, recent datasets). If a window is already
running, it is focused. The desktop entry runs this.

`sorrel open` adds a dataset as a tab to the running window, or starts one if
none is running. Each dataset is a tab; Ctrl-O opens another and Ctrl-W closes
the current one.

`sorrel run` is the same GUI in the foreground: the terminal stays attached,
logs go to it, and Ctrl-C stops it. If a window is already running, `run`
hands the dataset over as a tab and returns. `--standalone` always starts a
separate window. `sorrel run --headless <DATA_DIR>` runs the session host and
MCP listener with no window, until Ctrl-C.

For Neuralynx, pass the file itself (`sorrel open TT1.ntt`), not the
recording folder. Even `sorrel describe TT1.ntt` creates the per-file
artifact directory and journal. See [Neuralynx tetrode files](../usage/backends.md#neuralynx-tetrode-files)
for the manual cutting workflow, event times, and export limitations.

## Status

`sorrel status` lists the running GUI (pid, tabs with dataset, dirty and
active), every session host (dataset, kind `gui` or `headless`, pid, port,
alive), and the log file of a detached GUI. `--json` prints the same as JSON.

## Call

`sorrel call <DATA_DIR> [OPTIONS] <TOOL> [ARGS_JSON]` runs one MCP tool through
the running host, or in-process when none is running. It prints the result and
exits non-zero on error. `--raw` prints the JSON-RPC response instead.

```bash
sorrel call ks4/ metrics '{"cluster": 12}'
```

## Review

`sorrel review <DATA_DIR>` serves the final result of `sorrel auto` as a
read-only web page. It binds to loopback by default (`--bind` changes the
address; `--open` launches a browser) and replays the journal in memory without
writing to the dataset, journal or cache. Cluster pages show metrics, plots and
the auto-curation evidence for each unit; the groups view lists merged units.

## MCP tools and config

`sorrel mcp tools [--json]` lists the MCP tools without starting a host.

`sorrel mcp config [--client claude|codex|json] [<DATA_DIR>]` prints how to
register sorrel with an agent: a `claude mcp add sorrel -- sorrel mcp` line,
a Codex `[mcp_servers.sorrel]` TOML block, or an `mcpServers` JSON block.

## Agent guide

`sorrel agent-guide` prints a primer for LLM agents, including the live
command list, the MCP tools and the running hosts.
`sorrel agent-guide --prompt review` prints only the review prompt exactly as
the MCP `review` prompt serves it. Setting `SORREL_RUBRIC` or `SORREL_REVIEW`
(a file path, or the text itself) overrides the rubric or the review
instructions for `sorrel mcp`, `sorrel auto --llm` and this command.

## Blind bench

`sorrel blind <DATA_DIR> --input <IN> --truth <TRUTH>` splits a curated session
into a double-blind pair. `IN` is the sorter's own output, an allowlist of the
root files (`spike_*`, `templates`, `channel_*`, `pc_features` and the like, and
`params.py`) with the raw recording and its `.ch`/`.meta` inside it as regular
files under their own names (`params.py` is pointed at them), so nothing in `IN`
leads back to `DATA_DIR`. Files under 64 MiB are copied, larger ones hard-linked
(a copy where that fails). The sorter's `cluster_KSLabel/ContamPct/Amplitude.tsv`
are rewritten to the root cluster ids. There is no journal, other `cluster_*`
file, `curation.json`, `phy.log`, `sorrel_auto/`, `.phy/`, `mcp/`, `.sorrel/` or
`sorrel_original/`, and `spike_clusters.npy` is checked against the journal's
baseline hash. `TRUTH`
holds the journal head (`spike_clusters.npy`, `cluster_group.tsv`,
`curation.json`) and `provenance.json` (edits by actor and method, `pure_manual`,
`anchored`, journal hash, seal state). Both directories must be empty or absent.

With `--phy-curated` the session is a Kilosort sort curated in phy instead:
`spike_templates.npy` (which phy never rewrites) becomes `IN`'s
`spike_clusters.npy`, and `TRUTH` takes the top-level `spike_clusters.npy` and
`cluster_group.tsv`. `phy.log`, which lists the human's merges, is never copied.
phy keeps no actor history, so `provenance.json` assumes the curation is manual
unless `DATA_DIR` holds a sorrel journal, `sorrel_original/` or `sorrel_auto/`
(then `pure_manual` is false and `anchored` true). `curated` is false, with a
warning, when `spike_clusters.npy` equals `spike_templates.npy` and the labels are
the sorter's.
`DATA_DIR` is only read. If params.py names a `dat_path` that doesn't exist,
the copy points at the recording of the same name next to it.

`sorrel diff <TRUTH> <TEST> --root <IN> [--json] [--match 0.8] [--min-spikes 10] [--split-share 0.1]
[--binary | --no-binary] [--disputed FILE]` scores a curation of `IN` against the truth spike by spike:
unit recovery (Jaccard at least `--match` and the same label), root-cluster label
agreement, merge pairs, splits, noise exclusion and ARI. Misses are keyed by
root cluster id; `--disputed` lists root ids (one per line) to leave out. When the
truth only uses good and noise, mua and unsorted count as noise (`--binary`; `--no-binary`
keeps them apart) so a vocabulary gap is not scored as a miss.

## Dev mode (`--features dev`)

The double-blind bench keeps its results in one SQLite file, `bench/results.sqlite`
(git-lfs, derived data only: opaque ids and numbers, no paths or dataset names).
It is a cargo feature that is off by default, so release, nix and CI builds carry
no SQLite: `cargo build --release -p sorrel --features dev`.

The DB is `--db FILE`, else `$SORREL_DEV_DB`, else `bench/results.sqlite` found by
walking up from the cwd. Every text value is refused if it holds `/` or `\`, or a
string of the `--deny FILE` (else `$SORREL_DEV_DENY`) list of sealed ids and source
basenames. Prompt text in `variants.rubric` / `variants.review` is the one exception
to the separator rule. `scripts/bench_curation.py --db FILE` calls these for you.

- `sorrel dev db init|status|query SQL`: `query` is read-only and prints TSV.
- `sorrel dev record-session --sid S --split dev --input DIR --truth DIR`: the
  input's fingerprint (journal `baseline_hash` of `spike_clusters.npy`), its root
  cards (level-2 brief) and the human verdict per root (`truth_roots`: `noise`,
  `kept`, `cores`, `cleanup` or `other`, with the good share). `--split holdout`
  records an id and nothing else.
- `sorrel dev record-run --run-dir DIR [--variant-dir DIR]`: run.json, evidence.json,
  the claude usage and the actions of the run's journal. Dev runs only.
- `sorrel diff TRUTH TEST --root INPUT --record RID [--db FILE]`: also writes the
  score's numeric fields (dotted names such as `good_units.recall`) and misses.
  TEST must be the run's own output (`record-run` hashes it), TRUTH the session's recorded
  truth and `--root` its recorded input; the scoring options are stored with the score.
- `sorrel dev ledger --json FILE`: holdout aggregates (no sid, no run id), each row
  with a `query` id; the same id re-records in place, a new one appends.
- `sorrel dev distill --out DIR`: `exemplars.tsv`, `priors.toml`, `thresholds.toml`
  and `lineage.md` (one row per variant, arm, revisions and scoring options) from the dev sessions, each headed with the DB sha, the dev sids
  and a `learned_rev` hash of the content.

## Completions

`sorrel completions <bash|zsh|fish|elvish|powershell>` prints a completion
script for the shell. For bash:

```bash
sorrel completions bash > ~/.local/share/bash-completion/completions/sorrel
```

For PowerShell, put `sorrel completions powershell | Out-String | Invoke-Expression`
in `$PROFILE`.

## Install shortcut

`sorrel install-shortcut` creates `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Sorrel.lnk`
for the current user. It targets `sorrelw.exe` in the folder of the running
`sorrel.exe` and uses its icon, through PowerShell's `WScript.Shell`.
`--remove` deletes the shortcut. It is useful for manual ZIP installs; the
Chocolatey package creates its own entry. On other systems the command fails
with "Windows only". `sorrelw` is `sorrel` without a console window; see
[Windows](installation.md#windows).

## Open options

| Flag                | Description                                                                                                                                                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--backend NAME`    | `kilosort` \| `sorting-analyzer` \| `janus` \| `neuralynx` \| `nwb` \| `rez`. Auto-detected when omitted. `phy`, `spikeinterface`/`si`, `ntt`, and `ks4-rez` (legacy MATLAB `rez` alias, not Kilosort 4) are accepted aliases. |
| `--dat PATH`        | Raw recording. Overrides `params.py:dat_path`, or pairs NWB units with a raw NWB.                                                                                                                                              |
| `--sample-rate Hz`  | Overrides `params.py:sample_rate`.                                                                                                                                                                                             |
| `--channels N`      | Overrides `params.py:n_channels_dat` (spelled `--raw-channels` on `sorrel rerun`, where `--channels COLS` selects zero-based raw-file columns).                                                                                |
| `--dtype DTYPE`     | `int16` \| `uint16` \| `int32` \| `float32`. Overrides `params.py:dtype`.                                                                                                                                                      |
| `--offset BYTES`    | Header bytes to skip in the `.dat`.                                                                                                                                                                                            |
| `--journal PATH`    | Curation journal. Default: `<root>/sorrel.journal`.                                                                                                                                                                            |
| `--discard-journal` | Set the existing journal aside before opening: renamed to `<journal>.<unix seconds>`, not deleted. On a phy directory, `sorrel_original/` is set aside too (see [Saving](../usage/saving.md)).                                 |
| `--spikeglx-meta P` | Populate sample-rate / channels / dtype from a SpikeGLX `.meta`.                                                                                                                                                               |
| `--oebin PATH`      | Populate sample-rate / channels / dat path from an Open Ephys `structure.oebin`.                                                                                                                                               |
| `--events FILE`     | PSTH events: `events.csv`, `events.npy`, or an `.nwb` trials table (GUI only).                                                                                                                                                 |
| `--nwb-series NAME` | NWB `ElectricalSeries` name under `/acquisition` or absolute path; `none` opens units only (default `hdf5`/`zarr` builds).                                                                                                     |
| `--refractory-ms X` | Fixed refractory window in ms (plus `--rp-min-ms`, `--rp-max-ms`, `--rp-step-ms` for the refractory sweep).                                                                                                                    |
| `--refit-cmd CMD`   | (`open`/`run` on Janus bundles) Launch a `janus-refit/v1` refit server command.                                                                                                                                                |
| `--refit-socket P`  | (`open`/`run` on Janus bundles) Connect to a `janus-refit/v1` Unix socket (`PATH` or `unix://PATH`).                                                                                                                           |
| `-h`, `--help`      | Print usage.                                                                                                                                                                                                                   |

When `params.py` is present, sample-rate, channels, dtype, offset, and
dat-path all default from it. CLI flags override per-field.

## Examples

```bash
# Auto-detect, defaults from params.py
sorrel open my_run/phy

# Force a backend
sorrel open my_run --backend sorting-analyzer

# Override sample rate but inherit everything else from params.py
sorrel open my_run/phy --sample-rate 25000

# SpikeGLX run without a params.py
sorrel open my_run/phy --spikeglx-meta run.imec0.ap.meta

# Run all metrics headlessly and write QC artefacts
sorrel qc my_run/phy --out out/qc/

# Feed suggestions to a script
sorrel suggest my_run/phy --json | jq '.merges[] | select(.score > 0.7)'

# See what a colleague's journal would do before opening it
sorrel journal dump my_run/phy/sorrel.journal
```
