# Derived Cache

Sorrel stores rebuildable derived artifacts under:

```text
<dataset>/.sorrel/cache/
```

The cache is not user data. Deleting this directory must never delete curation
work, journal records, provider inputs, or exported phy files. It only removes
derived archives that Sorrel can recompute from the dataset and journal.

## Contents

The cache stores expensive derived data such as seeded amplitude buckets,
per-cluster PC subspaces, isolation metrics, and correlograms. It does not
store the curation journal, external JSON sidecars, raw traces, spike arrays,
or any file that is required to reopen the dataset.

Each cache entry is an rkyv archive at:

```text
<dataset>/.sorrel/cache/<kind>/<fingerprint>.rkyv
```

`INDEX` is an advisory append-only log with one entry per write:

```text
kind|fingerprint|len|mtime
```

The fingerprint is part of the filename and the index entry. The current file
format does not embed an additional header inside the archive.

## Cache Keys

Cache entries are **content-addressed**, not globally keyed on the moving
journal head. Every cache key includes:

- Provider identity bytes derived from input metadata and headers (for example, filenames, file sizes, modification times, and NPY headers for Kilosort rather than a full payload hash of every `.npy` file), not the dataset path.
- Artifact `algo_version`, bumped whenever the archive shape or computation changes.
- Artifact parameters such as dimensionality, channel index, bin size, window,
  `max_background`, or `k_nn`.
- Content fingerprints for the specific inputs the artifact depends on:

| Artifact (`kind`)                                    | `ALGO_VERSION` | Key inputs (in addition to `provider_identity` & `algo_version`)                                                                                                       | Invalidated when                                                                    |
| ---------------------------------------------------- | -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `amplitudes` (`cache/amplitudes.rs`, `session.rs`)   | `1`            | Immutable `journal.baseline()` root hash (passed via `FingerprintBuilder::add_journal_head`)                                                                           | Provider baseline changes; curation edits never invalidate or evict it.             |
| `correlogram_acg` (`cache/correlograms.rs`)          | `2`            | Per-cluster BLAKE3 spike-time fingerprint (`cluster_spike_fingerprint`), `bin_size_samples`, `window_samples`                                                          | That cluster's spike times change (not on unrelated edits or relabels).             |
| `correlogram_ccg` (`cache/correlograms.rs`)          | `2`            | Ordered pair of BLAKE3 spike-time fingerprints (`cluster_a_spike_fingerprint`, `cluster_b_spike_fingerprint`), `bin_size_samples`, `window_samples`                    | Either cluster's spike times change. Directional: `(a, b)` ≠ `(b, a)`.              |
| `pc_subspace` (`cache/pc_subspace.rs`, `session.rs`) | `2`            | `n_spikes_total`, `cluster_id`, `cluster_spike_count`, `cluster_spike_fingerprint` (BLAKE3 over sorted global spike indices), `d_pcs`, `channel_idx`, `max_background` | That cluster's spike membership changes, or `n_spikes_total` changes (`AddSpikes`). |
| `isolation` (`cache/isolation.rs`)                   | `2`            | Full `pc_subspace` key (`subspace_kind`, `subspace_algo_version`, `subspace_fingerprint`) and `k_nn`                                                                   | Its underlying `pc_subspace` key changes.                                           |

Neither correlograms nor PC subspaces / isolation metrics carry the moving
journal head in their cache keys, so reading an unchanged cluster's key does
not miss merely because the journal head advanced. Multi-segment recordings
bypass the continuous-train correlogram disk cache and compute per-segment
histograms directly so cross-segment pairs are never mixed.

## Lifecycle

On read, Sorrel builds the content-addressed key from the current provider
identity, artifact parameters, and per-cluster spike fingerprints (or the
immutable `journal.baseline()` for seeded amplitudes). A matching rkyv archive
is memory-mapped and bytechecked before use. Corrupt archives are treated as
misses and evicted.

On miss, the caller computes the artifact normally and writes the archive
atomically through a temporary file plus rename. The next open—or any later
state where a cluster has the same spike membership—can then reuse the archive
without recomputing.

When a `CurationCommand` changes the session version, `Session` records a
bounded in-memory invalidation log (`MAX_CACHE_INVALIDATIONS = 1024`) capturing
the previous and new head versions, the pre-edit `n_spikes`, and the pre-edit
`CacheClusterIdentity` (cluster ID, spike count, and global-index fingerprint)
of each cluster associated with the command (including the named cluster for
`Relabel` / `SetNote`, and every cluster for head moves such as `Undo` / `Redo`
or branch switches). While editing in the running session, untouched clusters
keep hitting their content-addressed keys on read. At GUI save and quit
boundaries, `Session::invalidate_caches` / `invalidate_dataset_caches` walks
this log and evicts the default `pc_subspace` and `isolation` archives for the
recorded clusters from disk (even when a command such as `Relabel` or `Undo`
left a cluster's spike membership unchanged); correlograms and seeded
amplitudes are not evicted by this pass.

## Garbage Collection

`CacheStore::open` runs a bounded GC pass over the cache root. GC removes:

- Orphan `.rkyv` files that are not referenced by `INDEX`.
- Entries older than `SORREL_CACHE_MAX_AGE_DAYS`, default `30`.
- Least-recently-modified entries when total cache bytes exceed `SORREL_CACHE_MAX_BYTES`, default `4294967296` bytes.

The open-time sweep scans at most 1000 cache files per call from the start of
directory enumeration without a persistent cursor, capping startup overhead.
Because enumeration restarts on each open, a directory whose first 1000 visited
entries are all retained can leave later orphaned entries unvisited until
earlier entries expire or `sorrel clear-cache` is run.

## User Operations

Users can clear the cache without losing data:

```bash
sorrel clear-cache <dataset>
```

This removes `<dataset>/.sorrel/cache/` and exits. Manual deletion of the same
directory is also safe. The command canonicalizes the target and refuses to
remove any path that is not a `.sorrel/cache` directory.

The cache is local rebuildable state. Sorrel does not guarantee cross-machine
cache portability, even if copying a dataset also copies `.sorrel/cache`.

## Boundaries

rkyv is a cache-only codec. It must not leak into:

- **Compute kernels** (`crates/sorrel-compute/`). The kernel crate stays
  dependency-free of rkyv; its types use plain Rust or serde.
- **JSON ingest** (`crates/sorrel-io/src/{probeinterface,sorting_analyzer,open_ephys}.rs`).
  External-format deserialisation continues to use `serde_json`.
- **The curation journal** (`crates/sorrel-data/src/journal.rs`, `command.rs`).
  The journal codec stays `rmp-serde` for schema evolution and forward
  compatibility.
