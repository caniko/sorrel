# sorrel-py

Python bindings for the [Sorrel](https://github.com/caniko/sorrel)
spike-sorting curation GUI.

## Install

Each GitHub release carries one wheel per platform (Linux x86_64 and
aarch64 with glibc 2.34 or newer, Windows x86_64, macOS arm64), for any
Python from 3.8 on:

```sh
pip install sorrel-ephys
```

The distribution is `sorrel-ephys` (PyPI's `sorrel` is an unrelated
project); the import is still `import sorrel`. The wheel holds the Rust
extension, the Python wrapper and the `sorrel` GUI binary, which pip puts on
the environment's PATH. Each GitHub release also attaches the wheels. There
is no Windows ARM64 wheel yet; on ARM64 Windows use the native release zip or
winget.

## Build from source

Use an active Python virtual environment with a Rust toolchain available.
From the repository root, for an editable install:

```sh
cd crates/sorrel-py
python -m pip install "maturin>=1.4,<2"
maturin develop --release --locked
```

`python -m pip install -e .` also works from `crates/sorrel-py`. Python
edits take effect on import; rebuild after changing Rust. To build and
install a standalone extension wheel instead, from the same directory:

```sh
maturin build --release --locked --out dist
python -m pip install --no-index --find-links dist --force-reinstall sorrel-ephys==0.5.1
```

Neither local build needs a GUI for in-process sessions. To use the launcher,
put `sorrel` on PATH (`cargo install --path ../sorrel` from here). Release
wheels built by `nix/wheel.nix` also include the GUI binary.

## Use

```python
import sorrel
import spikeinterface.extractors as se

recording = se.read_spikeglx("...")
sorting   = se.read_kilosort("...")

# Exports to a tempdir, launches the GUI, blocks until the user exits.
sorrel.open(recording, sorting)
```

To resume curation later:

```python
sorting_curated = se.read_phy("/path/to/the/exported/phy/dir")
```

## Janus v1 bundles

`sorrel.open_bundle(path) -> sorrel.BundleSession` accepts a bundle directory
as a string or path-like object. The native session opens the model and
replays `curation_journal.jsonl` in process. No GUI, Janus installation,
SpikeInterface or NumPy required. `sorrel.Session.open` remains the API for
Phy and SortingAnalyzer directories.

```python
import sorrel

b = sorrel.open_bundle("run/bundle")
print(b.suggest()["generative"][:5])
e = b.events()[0]
version = b.template_versions()[e["template_version_idx"]]
knots = b.templates()[version["template_version_idx"]]

b.apply_command("LabelUnit", unit_idx=e["unit_idx"], label="good")
b.apply_command("set_note", {"target_kind": "event", "target_id": e["event_id"],
                             "text": "Check overlap"}, author="Ari")
b.undo()
b.redo()
path = b.save_journal()
```

Reads return Python snapshots, not writable views of the mapped files:

| Method                       | Result                                                                                                                                                                                              |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `events()`                   | Active event dicts ordered by `(segment_id, sample_index, event_id)`. Ticks are segment-local; `component_id == -1` means isolated. Use signed integer `event_id`, not position or time, for edits. |
| `template_versions()`        | Version dicts with `template_version_idx`, fitted `unit_idx`, `unit_id`, `template_version` and `origin`.                                                                                           |
| `templates()`                | Nested float lists `[template_version_idx][knot][channel]` from `templates.npy`, not rendered waveforms. All versions are retained.                                                                 |
| `components()`               | Component dicts with segment-local bounds, status, current `selected_alternative_idx`, alternatives and rejected seeds.                                                                             |
| `alternatives(component_id)` | Alternative dicts with `alt_idx`, score, replayability and fitted events. `alt_idx` is not a list position.                                                                                         |
| `suggest()`                  | `{"generative": [...]}` ranked by descending score; each row has `kind`, `score`, `segment_id` and `evidence`.                                                                                      |
| `labels()`                   | `dict[int, str]` keyed by external `unit_idx`, including sparse split IDs.                                                                                                                          |
| `notes()`                    | Standalone and applied notes. A materialized note and its journal record share one entry by `seq`, with provenance in `journal`. Equal text at different sequences stays separate.                  |
| `journal()`                  | Applied v1 records, including the loaded history, in sequence order.                                                                                                                                |
| `pending_requests()`         | Physical records on that same path. Requests never synthesize, replace or delete fitted events.                                                                                                     |

`apply_command(kind, payload=None, *, author=None, **kwargs)` accepts a
payload dict, keyword fields or both without duplicate keys. `author`
defaults to `"curator"`. Use the names below or their snake_case forms
(`select_alternative`, etc.); `label`, `merge` and `split` also work.
Pass Python integers for IDs, including values outside the exact range of
double precision. Invalid commands raise `ValueError` without applying an edit.

| Kind                 | Payload fields                                                                                                                                                   |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LabelUnit`          | `unit_idx`, `label` (`good`, `mua`, `noise`, `unsorted`)                                                                                                         |
| `MergeUnits`         | `source_unit_idxs`, `target_unit_idx` (existing target retained)                                                                                                 |
| `SplitUnit`          | `source_unit_idx`, `event_ids` (distinct active members), `new_unit_idx` (unused nonnegative signed 32-bit ID)                                                   |
| `SelectAlternative`  | `component_id`, `alt_idx` (scored and replayable, including scored silence)                                                                                      |
| `ResolveDuplicate`   | `component_id`, `keep_event_ids`, `drop_event_ids`, `mode` (`single_unit` keeps one, `superposition` keeps at least two); partition the active component exactly |
| `SetNote`            | `target_kind` (`unit`, `component`, `event`), `target_id`, `text`                                                                                                |
| `PromoteAbstention`  | `component_id`, `rejected_seed_id`, `target_unit_idx`                                                                                                            |
| `RequestRescueSpike` | `segment_id`, local `sample_index`, `channel_hint` (integer or `None`), `target_unit_idx`                                                                        |
| `RequestDeleteEvent` | `event_id`                                                                                                                                                       |
| `ApplyRefitPatch`    | `refit_id`, `component_id` (integer or `None`), `replaced_event_ids`, `new_events`, `new_residual_l2`, `patch_sha256`                                            |

Each `new_events` entry needs integer `event_id`, `segment_id`, local
`sample_index`, `unit_idx` and `template_version_idx`, plus numeric
`fractional_offset` and `amplitude_rel`. `component_id` and `flags` are
optional on these entries.

The last four are physical requests. `apply_command`, `undo()` and `redo()`
return the integer version of the resulting state. Opening, editing and
closing do not write. `save_journal() -> str` returns the absolute path to
`curation_journal.jsonl` and appends only the unsaved applied records, also
mirroring new notes into `notes.jsonl`. Each JSONL record has `seq`
(strictly increasing unsigned 64-bit integer), `timestamp_utc` (UTC with
`T` and a zero offset or `Z`), `author`, `class` (`topological` or
`physical`), canonical `kind` and `payload`. Undo/redo are not records.
Saving cannot rewrite a saved prefix or overwrite concurrent sidecar edits.

Run the isolated tests after installing the extension, from `crates/sorrel-py`:

```sh
python -m pip install pytest
python -m pytest python/tests/test_bundle.py
```

## NWB and NeuroConv

```sh
pip install "sorrel-ephys[nwb]"        # sorrel.nwb.add_units_to_nwbfile
pip install "sorrel-ephys[neuroconv]"  # sorrel.neuroconv.SorrelSortingInterface
```

`add_units_to_nwbfile(path_or_session, nwbfile, starting_time=0.0)` writes
the curated units as the NWB Units table: spike times in seconds, labels,
origin, lineage, tags, QC metrics and curation provenance.
`SorrelSortingInterface(folder_path=...)` is the same thing as a NeuroConv
data interface. See the [NWB section of the integrations
guide](https://github.com/caniko/sorrel/blob/trunk/docs/src/usage/integrations.md#writing-curated-units-to-nwb)
for the columns and the timing contract.

## Tests

From the repo root, with a uv-managed Python (on NixOS prefix the `uv`
commands with `nix shell nixpkgs#uv -c`, and run `maturin develop` inside
`nix develop`):

```sh
uv venv --python-preference only-managed --python 3.12 .venv
uv pip install --python .venv/bin/python pip "maturin>=1.4,<2" pytest \
  pynwb "neuroconv==0.10.2" "hdmf-zarr<0.14" nwbinspector spikeinterface scipy
(cd crates/sorrel-py && VIRTUAL_ENV=$PWD/../../.venv PATH=$PWD/../../.venv/bin:$PATH maturin develop --release)
.venv/bin/python -m pytest crates/sorrel-py/python/tests
```

`hdmf-zarr<0.14` is needed because NeuroConv 0.10.2 still uses the zarr 2
API. CI runs the same suite on the release wheel
(`release/smoke-python.sh`, the `python` target smoke).

## Notes

- Requires `spikeinterface[exporters]` for the export pipeline.
- The launcher subprocesses the `sorrel` binary so the GUI runs in its own
  process — required for stable egui windowing from a Jupyter kernel.
- Direct numpy zero-copy bindings are tracked but not yet implemented.
