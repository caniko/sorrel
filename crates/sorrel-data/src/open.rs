//! Opening a dataset *with its journal correctly sealed*. Shared by the
//! binary and the Python bindings so both apply the same rules:
//!
//! - phy / Kilosort directories are sealed against the root's
//!   `spike_clusters.npy` (the sort as it was before sorrel's first save,
//!   see `sorrel_io::RootView`), and the files on disk must be the root or
//!   one of sorrel's saves (`Seal` records): anything else is an external
//!   edit that the next save would overwrite, so the open fails closed;
//! - Janus bundles are immutable: no Sorrel journal, lock, or disk cache;
//! - every other backend reloads its original sort on open, so the seal is
//!   the provider's identity.
//!
//! Sessions come back **unseeded**: run [`seed_phy`] / `replay_journal`
//! (or hand the closure to the GUI loader) before using them.

use crate::journal::{artifact_names, artifacts_hash, baseline_hash, lock_journal, Journal};
use crate::session::Session;
use anyhow::{bail, Context, Result};
use sorrel_io::kilosort::{KilosortOpenParams, KilosortProvider, ROOT_DIR, ROOT_MANIFEST};
use sorrel_io::{detect_sorter, Backend, DataProvider, RootView, SortingAnalyzerProvider};
use std::path::{Path, PathBuf};

const DEFAULT_JOURNAL_SOURCE: &str = "spike_clusters.npy";

/// Where the journal lives and whether to throw an existing one away.
#[derive(Debug, Clone, Default)]
pub struct JournalOpts {
    /// Explicit path; `None` = `<dir>/<stem>.journal`.
    pub path: Option<PathBuf>,
    /// Set the existing journal aside before opening (renamed to
    /// `<journal>.<unix seconds>`): the escape hatch for a journal sealed
    /// against data that has since changed.
    pub discard: bool,
}

/// Resolve the journal path: explicit, else `<dir>/<stem>.journal`, falling
/// back to the legacy `<stem>.sqlite` name when only that file exists (the
/// format was never SQLite; the name was historical).
pub fn journal_path(opts: &JournalOpts, dir: &Path, stem: impl AsRef<std::ffi::OsStr>) -> PathBuf {
    if let Some(p) = &opts.path {
        return p.clone();
    }
    let with_suffix = |suffix| {
        let mut name = stem.as_ref().to_os_string();
        name.push(suffix);
        dir.join(name)
    };
    let current = with_suffix(".journal");
    let legacy = with_suffix(".sqlite");
    if !current.exists() && legacy.exists() {
        log::warn!(
            "using legacy journal {}; rename it to {} at your convenience",
            legacy.display(),
            current.display()
        );
        return legacy;
    }
    current
}

/// Open the journal sealed against `baseline`, honouring `opts.discard`. A
/// baseline mismatch means the journal's edits would replay onto data they
/// were not recorded against, so this fails closed and names both ways out.
pub fn open_journal(
    opts: &JournalOpts,
    path: &Path,
    baseline: u64,
    n_clusters: u32,
) -> Result<Journal> {
    open_journal_with_source(opts, path, baseline, n_clusters, DEFAULT_JOURNAL_SOURCE)
}

/// Like [`open_journal`], with the source to name in recovery instructions.
pub fn open_journal_with_source(
    opts: &JournalOpts,
    path: &Path,
    baseline: u64,
    n_clusters: u32,
    source: &str,
) -> Result<Journal> {
    // Locked first, so a live writer's journal is never set aside under it.
    let lock = lock_journal(path)?;
    open_journal_locked(lock, opts, path, baseline, n_clusters, source)
}

fn open_journal_locked(
    lock: std::fs::File,
    opts: &JournalOpts,
    path: &Path,
    baseline: u64,
    n_clusters: u32,
    source: &str,
) -> Result<Journal> {
    discard_journal(opts, path, false)?;
    Journal::open_locked(lock, path, baseline, n_clusters).with_context(|| {
        format!(
            "journal {} was sealed against different data (or by an older sorrel without a \
             seal). If that curation is already saved, discard the journal (--discard-journal); to \
             keep unsaved edits, restore the {source} the journal was recorded against.",
            path.display()
        )
    })
}

/// Open a phy directory. Unseeded; see [`seed_phy`].
///
/// A root snapshot without its journal (discarded, deleted, or written by a
/// pre-v3 build without a manifest) is moved aside first, so the files as
/// they are become the new root.
pub fn open_phy(
    root: &Path,
    params: KilosortOpenParams,
    opts: &JournalOpts,
) -> Result<Session<KilosortProvider>> {
    open_phy_inner(root, params, opts, false)
}

/// Open the phy root and replayable history without touching either on disk.
pub fn open_phy_read_only(
    root: &Path,
    params: KilosortOpenParams,
    opts: &JournalOpts,
) -> Result<Session<KilosortProvider>> {
    open_phy_inner(root, params, opts, true)
}

fn open_phy_inner(
    root: &Path,
    params: KilosortOpenParams,
    opts: &JournalOpts,
    read_only: bool,
) -> Result<Session<KilosortProvider>> {
    anyhow::ensure!(!is_janus_bundle(root), "Janus bundles are read-only");
    let path = journal_path(opts, root, "sorrel");
    // Held from here (before anything is set aside) until the session drops.
    let lock = if read_only {
        anyhow::ensure!(!opts.discard, "review does not support --discard-journal");
        None
    } else {
        let lock = lock_journal(&path)?;
        discard_journal(opts, &path, false)?;
        Some(lock)
    };
    let snap = root.join(ROOT_DIR);
    if snap.exists() {
        // ponytail: the snapshot does not record its journal, so any alternate
        // path (existing or not) is refused while the default journal exists
        // and could own it; recording the owner in ROOT would lift that.
        let default = journal_path(&JournalOpts::default(), root, "sorrel");
        if opts.path.is_some()
            && default != path
            && default.exists()
            && snap.join(ROOT_MANIFEST).exists()
        {
            bail!(
                "{}: {ROOT_DIR}/ belongs to {}; an alternate journal would set it aside from \
                 under that journal or replay against its snapshot. Open without --journal, or \
                 set that journal aside first (--discard-journal without --journal).",
                root.display(),
                default.display()
            );
        }
        if !path.exists() || !snap.join(ROOT_MANIFEST).exists() {
            anyhow::ensure!(
                !read_only,
                "the phy snapshot has no usable journal or manifest; review will not retire it"
            );
            retire_snapshot(root)?;
        }
    }
    // Rolls an interrupted save forward, then reads the root.
    let provider = if read_only {
        KilosortProvider::open_read_only(root, params)?
    } else {
        KilosortProvider::open(root, params)?
    };
    let view = RootView::open(root)?;
    let clusters_path = view.path("spike_clusters.npy");
    let baseline = baseline_hash(
        &std::fs::read(&clusters_path)
            .with_context(|| format!("read {}", clusters_path.display()))?,
    );
    let journal = match lock {
        Some(lock) => open_journal_locked(
            lock,
            opts,
            &path,
            baseline,
            provider.n_clusters(),
            DEFAULT_JOURNAL_SOURCE,
        )?,
        None => Journal::open_read_only(&path, baseline, provider.n_clusters())?,
    };
    // Every cluster_*.tsv counts: a phy edit to a custom label file is as
    // real as one to cluster_group.tsv.
    let names = artifact_names(root, &view, &[])?;
    let top_view = RootView::top(root);
    let top = artifacts_hash(&names, |n| top_view.path(n))?;
    let at_root = artifacts_hash(&names, |n| view.path(n))?;
    if top != at_root && !journal.seals()?.iter().any(|s| s.1 == top) {
        bail!(
            "{}: spike_clusters.npy or a cluster_*.tsv changed outside sorrel since its last \
             save (phy?). The next sorrel save would overwrite that work, so this journal is \
             not opened. To curate from the files as they are now, reopen with \
             --discard-journal: the journal and {ROOT_DIR}/ are set aside, not deleted.",
            root.display()
        );
    }
    let mut session = Session::new(provider, journal);
    session.set_top_artifacts(top);
    session.fill_detected_sorter(detect_sorter(root, Backend::Kilosort));
    Ok(session)
}

/// Move `<root>/sorrel_original` to `sorrel_original.<unix seconds>` (never
/// deleted: it may hold the only copy of the pre-rescue arrays).
pub fn retire_snapshot(root: &Path) -> Result<()> {
    set_aside(&root.join(ROOT_DIR))
}

/// Rename `path` to `<path>.<unix seconds>` (plus `-<n>` if taken).
fn set_aside(path: &Path) -> Result<()> {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let named = |suffix: String| {
        let mut p = path.as_os_str().to_owned();
        p.push(suffix);
        PathBuf::from(p)
    };
    let to = (0..)
        .map(|i| match i {
            0 => named(format!(".{secs}")),
            i => named(format!(".{secs}-{i}")),
        })
        .find(|p| !p.exists())
        .expect("an unused name");
    sorrel_io::fsutil::replace_file(path, &to)
        .with_context(|| format!("move {} aside to {}", path.display(), to.display()))?;
    log::warn!("moved {} aside to {}", path.display(), to.display());
    Ok(())
}

/// `--discard-journal`: set the journal aside (it holds the whole action
/// tree, so it is renamed, not deleted). Only SortingAnalyzer owns a
/// `<journal>.labels.json` snapshot; `discard_labels` moves it aside only
/// for that backend and never touches a directory.
fn discard_journal(opts: &JournalOpts, path: &Path, discard_labels: bool) -> Result<()> {
    anyhow::ensure!(
        !path.is_dir(),
        "journal path {} is a directory",
        path.display()
    );
    if opts.discard && path.exists() {
        set_aside(path)?;
        if discard_labels {
            let labels = labels_snapshot_path(path);
            if labels.exists() && !labels.is_dir() {
                set_aside(&labels)?;
            }
        }
    }
    Ok(())
}

/// `<journal>.labels.json`: the label source a session started from.
fn labels_snapshot_path(journal: &Path) -> PathBuf {
    let mut p = journal.as_os_str().to_owned();
    p.push(".labels.json");
    p.into()
}

/// Copy the labels a journal starts from next to it, unless a copy exists.
/// `curation.json` when there is one, else an empty marker (both parse as
/// "no labels" in `read_curation_labels`). A save rewrites `curation.json`
/// with the head's labels; without this copy, reopening would seed the
/// journal's replay with them and an undo could not reach the pre-session
/// label.
fn snapshot_labels(journal: &Path, curation: &Path) -> Result<PathBuf> {
    let dst = labels_snapshot_path(journal);
    if dst.exists() {
        return Ok(dst);
    }
    let bytes = match std::fs::read(curation) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e).with_context(|| format!("read {}", curation.display())),
    };
    let mut tmp = dst.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
    sorrel_io::fsutil::replace_file(&tmp, &dst)
        .with_context(|| format!("write {}", dst.display()))?;
    Ok(dst)
}

/// Pull the optional per-spike arrays into the index and replay the journal.
pub fn seed_phy(session: &mut Session<KilosortProvider>) -> Result<()> {
    session.seed_amplitudes();
    session.seed_templates();
    session.seed_pc_features();
    session.seed_template_waveforms();
    session.replay_journal()
}

/// Probe for a bundle where a caller would otherwise treat any directory
/// as a phy root. Preserve the detector's precedence.
pub fn is_janus_bundle(root: &Path) -> bool {
    root.join("manifest.json").is_file()
        && matches!(sorrel_io::detect_backend(root), Ok(Backend::Janus))
}

/// Open the fitted baseline only. The producer's journal is not a Sorrel journal.
/// Run [`seed_janus`] on the loader thread before using the session.
pub fn open_janus(root: &Path) -> Result<Session<sorrel_io::JanusBundleProvider>> {
    let provider = sorrel_io::JanusBundleProvider::open(root)?;
    let journal = Journal::bundle(
        root,
        baseline_hash(&provider.identity_bytes()),
        provider.n_clusters(),
    )?;
    Ok(Session::new(provider, journal))
}

/// Seed in Sorrel spike order, not the bundle's wire order at ties.
pub fn seed_janus(session: &mut Session<sorrel_io::JanusBundleProvider>) -> Result<()> {
    session.seed_amplitudes();
    session.seed_templates();
    session.seed_janus_waveforms()
}

impl<P: DataProvider> Session<P> {
    /// Generative exports must leave the mapped bundle untouched, even via
    /// a symlink or when the output directory has not been created yet.
    pub fn ensure_export_path(&self, path: &Path) -> Result<()> {
        let Some(model) = self.provider.generative() else {
            return Ok(());
        };
        let root = self
            .journal()
            .bundle_root()
            .context("use open_janus to export from a Janus bundle")?;
        let absolute = std::path::absolute(path)?;
        for ancestor in absolute.ancestors() {
            match ancestor.canonicalize() {
                Ok(resolved) => {
                    anyhow::ensure!(
                        !resolved.starts_with(root),
                        "Janus bundles are read-only; export outside {}",
                        root.display()
                    );
                    // A segment can also reference an external voltage file.
                    if ancestor == absolute && resolved.is_file() {
                        for segment in model.segments() {
                            anyhow::ensure!(
                                root.join(&segment.path).canonicalize()? != resolved,
                                "Janus recordings are read-only"
                            );
                        }
                    }
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    anyhow::ensure!(
                        !ancestor.is_symlink() && ancestor.file_name().is_some(),
                        "unresolved output path {}",
                        ancestor.display()
                    );
                }
                Err(e) => return Err(e.into()),
            }
        }
        anyhow::ensure!(
            !path.is_symlink(),
            "refusing output link {}",
            path.display()
        );
        #[cfg(unix)]
        if let Ok(meta) = path.metadata() {
            use std::os::unix::fs::MetadataExt;
            anyhow::ensure!(
                !meta.is_file() || meta.nlink() == 1,
                "refusing linked output file {}",
                path.display()
            );
        }
        Ok(())
    }
}

/// Open a SortingAnalyzer `binary_folder`. Unseeded: call `replay_journal`.
///
/// `curation.json` seeds the initial labels. Sorrel's own save rewrites it
/// with the head's labels, so the file as it was when the journal was
/// created is kept next to the journal (`<journal>.labels.json`) and read
/// instead while it exists: replaying a journal onto its own saved labels
/// would make undo restore them.
pub fn open_sorting_analyzer(
    root: &Path,
    opts: &JournalOpts,
) -> Result<Session<SortingAnalyzerProvider>> {
    open_sorting_analyzer_inner(root, opts, false)
}

/// Open a SortingAnalyzer without creating a journal or labels snapshot.
pub fn open_sorting_analyzer_read_only(
    root: &Path,
    opts: &JournalOpts,
) -> Result<Session<SortingAnalyzerProvider>> {
    open_sorting_analyzer_inner(root, opts, true)
}

fn open_sorting_analyzer_inner(
    root: &Path,
    opts: &JournalOpts,
    read_only: bool,
) -> Result<Session<SortingAnalyzerProvider>> {
    anyhow::ensure!(!is_janus_bundle(root), "Janus bundles are read-only");
    let path = journal_path(opts, root, "sorrel");
    // Held from here (before the journal or its snapshot is touched) until
    // the session drops; `--discard-journal` sets both aside.
    let lock = if read_only {
        anyhow::ensure!(!opts.discard, "review does not support --discard-journal");
        None
    } else {
        let lock = lock_journal(&path)?;
        discard_journal(opts, &path, true)?;
        Some(lock)
    };
    let snapshot = labels_snapshot_path(&path);
    let has_journal = path.exists();
    if !read_only && !has_journal {
        // A snapshot whose journal is gone must not seed a new one.
        let _ = std::fs::remove_file(&snapshot);
    }
    let labels = (has_journal && snapshot.exists()).then_some(snapshot.as_path());
    // A journal from before snapshots existed: its starting labels were the
    // `curation.json` a save has since overwritten, and the journal records
    // only new labels, so they are gone.
    let unsnapshotted = has_journal && labels.is_none();
    let provider = SortingAnalyzerProvider::open_with_labels(root, labels)?;
    let baseline = baseline_hash(&provider.identity_bytes());
    let journal = match lock {
        Some(lock) => open_journal_locked(
            lock,
            opts,
            &path,
            baseline,
            provider.n_clusters(),
            DEFAULT_JOURNAL_SOURCE,
        )?,
        None => Journal::open_read_only(&path, baseline, provider.n_clusters())?,
    };
    if unsnapshotted && journal.n_records() > 0 {
        log::warn!(
            "{} predates label snapshots: it replays onto the labels last saved \
             to curation.json, so undoing a relabel back past this session's \
             start restores the saved label, not the original one",
            path.display()
        );
    }
    let mut session = Session::new(provider, journal);
    // A new journal starts from the labels on disk now. A journal from
    // before snapshots existed starts from them too: the best left.
    if !read_only {
        snapshot_labels(&path, &root.join("curation.json"))?;
    }
    session.fill_detected_sorter(detect_sorter(root, Backend::SortingAnalyzer));
    Ok(session)
}

/// Seal a non-phy provider's journal against its identity bytes. Shared by
/// SortingAnalyzer and the single-file (`.nwb`, `rez.mat`) backends.
pub fn open_identity_sealed<P: DataProvider>(
    provider: P,
    journal_path: &Path,
    opts: &JournalOpts,
) -> Result<Session<P>> {
    anyhow::ensure!(
        provider.generative().is_none(),
        "Janus bundles are read-only"
    );
    let baseline = baseline_hash(&provider.identity_bytes());
    let journal = open_journal(opts, journal_path, baseline, provider.n_clusters())?;
    Ok(Session::new(provider, journal))
}
