//! Export the live curation state into a phy-compatible directory.
//!
//! Save semantics: the `.sorrel` journal is the running source of truth.
//! `save_to_phy` is an *export* — it writes:
//! - `spike_clusters.npy` — `uint32` array of length `n_spikes`, the
//!   per-spike cluster assignment, in `spike_times.npy` row order.
//! - `cluster_group.tsv` — one row per cluster with a non-default label.
//!
//! Saving a phy directory onto itself ([`save_and_seal`]) keeps the whole
//! action tree: before a file is first replaced, its root version is
//! captured into `sorrel_original/` (see `sorrel_io::RootView`), the journal
//! gets a `Seal` record naming the staged files, and only then are they
//! published. Reopening replays the journal onto the root, so every node
//! stays reachable after a save.
//!
//! Each file is written atomically (write-then-rename). Opening a phy
//! directory finishes any interrupted sealed publish before reading the files.

use crate::cluster_index::ClusterIndex;
use crate::curation_json::write_curation_json;
use crate::journal::{artifact_names, artifacts_hash};
use crate::session::{ApplyPhyLabel, Session};
use anyhow::{ensure, Context, Result};
use sorrel_io::kilosort::{ROOT_DIR, ROOT_MANIFEST};
use sorrel_io::npy::{read_1d_u32, read_header, write_1d_u32_atomic, write_rows_tmp, NpyRows};
use sorrel_io::{DataProvider, RootView};
use std::borrow::Cow;
use std::path::Path;

/// Write `spike_clusters.npy`, `cluster_group.tsv` and `curation.json` into
/// `root`.
///
/// `label_str` maps each backend label to the string phy expects in the TSV
/// (`"good"`, `"mua"`, `"noise"`, `"unsorted"`). Unsorted entries are
/// elided so a phy directory that has never been curated round-trips with
/// no TSV at all.
///
/// Does **not** touch the journal. Saving a phy directory onto itself
/// goes through [`save_and_seal`] instead (see [`save_session`]).
pub fn save_to_phy<P, F>(session: &Session<P>, root: &Path, label_str: F) -> Result<()>
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    ensure!(
        session.provider.generative().is_none(),
        "Janus bundles are read-only"
    );
    ensure!(
        !has_added_spikes(session.cluster_index()),
        "this session added spikes: only a save of its own phy directory rewrites the \
         per-spike arrays they need"
    );
    write_curation(session, root, label_str)
}

/// Save like Ctrl-S: append Janus edits to the opened bundle, seal a phy
/// directory the provider reads back, or export other providers to phy.
pub fn save_session<P, F>(
    session: &mut Session<P>,
    dir: &Path,
    seal: bool,
    label_str: F,
) -> Result<()>
where
    P: DataProvider + ApplyPhyLabel,
    F: Fn(&P::Label) -> &'static str,
{
    if session.provider.generative().is_some() {
        return session.save_bundle_journal();
    }
    if seal {
        save_and_seal(session, dir, label_str)
    } else {
        save_to_phy(session, dir, label_str)?;
        session.mark_saved();
        Ok(())
    }
}

fn write_curation<P, F>(session: &Session<P>, root: &Path, label_str: F) -> Result<()>
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    write_phy_assignments(session, root, &label_str)?;
    write_curation_json(session, &root.join("curation.json"), label_str)
}

/// Write `spike_clusters.npy` and `cluster_group.tsv` into `root`: the two
/// files phy itself reads curation from.
pub(crate) fn write_phy_assignments<P, F>(
    session: &Session<P>,
    root: &Path,
    label_str: F,
) -> Result<()>
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    let path = root.join("spike_clusters.npy");
    write_1d_u32_atomic(&path, &clusters_in_row_order(session.cluster_index()))
        .with_context(|| format!("write {}", path.display()))?;
    stage_assignments(session, root, &label_str, &Sink::direct())
}

/// Where a save's small files go: written and renamed one by one
/// ([`Sink::direct`]), or left as fsynced `<name>.tmp` for one manifest
/// roll-forward ([`Sink::staging`]), which records their final names.
struct Sink(Option<std::cell::RefCell<Vec<String>>>);

impl Sink {
    fn direct() -> Self {
        Self(None)
    }
    fn staging() -> Self {
        Self(Some(Default::default()))
    }
    /// Remember `name` as staged (before writing it, so a failed write's
    /// partial tmp is cleaned up too).
    fn note(&self, name: &str) {
        if let Some(v) = &self.0 {
            v.borrow_mut().push(name.to_owned());
        }
    }
    fn names(&self) -> Vec<String> {
        self.0
            .as_ref()
            .map(|v| v.borrow().clone())
            .unwrap_or_default()
    }
    fn write(&self, path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
        use std::io::Write;
        if let Some(n) = path.file_name().and_then(|n| n.to_str()) {
            self.note(n);
        }
        let tmp = with_tmp_suffix(path);
        let mut f =
            std::fs::File::create(&tmp).with_context(|| format!("write {}", tmp.display()))?;
        f.write_all(bytes.as_ref())
            .and_then(|()| f.sync_all())
            .with_context(|| format!("write {}", tmp.display()))?;
        if self.0.is_some() {
            return Ok(());
        }
        sorrel_io::fsutil::replace_file(&tmp, path)
    }
}

/// Everything [`write_phy_assignments`] writes except `spike_clusters.npy`.
fn stage_assignments<P, F>(
    session: &Session<P>,
    root: &Path,
    label_str: &F,
    sink: &Sink,
) -> Result<()>
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    let tsv_path = root.join("cluster_group.tsv");
    let mut text = String::from("cluster_id\tgroup\n");
    for (i, lbl) in session.labels().iter().enumerate() {
        if session
            .spike_times(sorrel_io::ClusterId(i as u32))
            .is_empty()
        {
            continue;
        }
        let s = label_str(lbl);
        if !s.is_empty() && s != "unsorted" {
            text.push_str(&format!("{i}\t{s}\n"));
        }
    }
    sink.write(&tsv_path, &text)?;

    // Tags: written whenever a cluster has any, or to clear a stale sidecar.
    let tags_path = root.join(sorrel_io::kilosort::TAGS_TSV);
    let mut tags_text = String::from("cluster_id\tsorrel_tags\n");
    let mut any = false;
    for c in 0..session.n_clusters() {
        let cid = sorrel_io::ClusterId(c);
        if session.spike_times(cid).is_empty() {
            continue;
        }
        let tags = session.tags(cid);
        if !tags.is_empty() {
            any = true;
            tags_text.push_str(&format!("{c}\t{}\n", tags.join(",")));
        }
    }
    if any || tags_path.exists() {
        sink.write(&tags_path, &tags_text)?;
    }

    write_annotations_tsv(session, root, sink)?;

    // phy custom labels: one `cluster_<key>.tsv` per key, as phy writes them.
    let keys = session.custom_label_keys();
    for key in &keys {
        let mut text = format!("cluster_id\t{key}\n");
        for c in (0..session.n_clusters()).map(sorrel_io::ClusterId) {
            if session.spike_times(c).is_empty() {
                continue;
            }
            if let Some(v) = session.custom_label(c, key) {
                text.push_str(&format!("{c}\t{v}\n"));
            }
        }
        sink.write(&root.join(format!("cluster_{key}.tsv")), &text)?;
    }
    // A key whose last value was cleared is no longer listed, but its old
    // file would restore the value on reopen: blank it (header only) rather
    // than delete a file that is the user's.
    for key in sorrel_io::kilosort::phy_label_keys(root) {
        if !keys.contains(&key) {
            let text = format!("cluster_id\t{key}\n");
            sink.write(&root.join(format!("cluster_{key}.tsv")), &text)?;
        }
    }
    write_cluster_info(session, root, label_str, sink)
}

/// `cluster_sorrel_annotations.tsv`: origin, direct parents and note for every
/// non-empty unit, for phy and other readers of the saved directory. An
/// `Auto[<sorter>]` row also pins the sorter name for the next open.
fn write_annotations_tsv<P: DataProvider>(
    session: &Session<P>,
    root: &Path,
    sink: &Sink,
) -> Result<()> {
    let mut text = String::from("cluster_id\tsorrel_origin\tsorrel_parents\tsorrel_note\n");
    for c in (0..session.n_clusters()).map(sorrel_io::ClusterId) {
        if session.spike_times(c).is_empty() {
            continue;
        }
        let parents: Vec<String> = session.parents(c).iter().map(|p| p.to_string()).collect();
        // Origins carry untrusted names (MCP clientInfo, sorrel-py `by=`),
        // so they are escaped like notes.
        text.push_str(&format!(
            "{c}\t{}\t{}\t{}\n",
            sorrel_io::kilosort::escape_note(&session.origin_label(c)),
            parents.join(","),
            sorrel_io::kilosort::escape_note(session.note(c))
        ));
    }
    sink.write(&root.join(sorrel_io::kilosort::ANNOTATIONS_TSV), &text)
}

/// phy's `cluster_info.tsv`: one row per non-empty cluster with the columns
/// phy's cluster view shows (`cluster_id`, `ch`, `fr`, `amp`, `n_spikes`,
/// `group`, custom labels), rewritten on every save. `depth` needs probe
/// geometry, which the session does not hold, so it is left out.
fn write_cluster_info<P, F>(
    session: &Session<P>,
    root: &Path,
    label_str: &F,
    sink: &Sink,
) -> Result<()>
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    let keys = session.custom_label_keys();
    let rate = session.provider.sample_rate().max(1.0) as f64;
    let mut text = String::from("cluster_id\tch\tfr\tamp\tn_spikes\tgroup");
    for k in &keys {
        text.push('\t');
        text.push_str(k);
    }
    text.push('\n');
    for c in (0..session.n_clusters()).map(sorrel_io::ClusterId) {
        let n = session.spike_times(c).len();
        if n == 0 {
            continue;
        }
        // Peak channel of the primary template.
        let ch = session
            .primary_template(c)
            .and_then(|t| session.template_waveform(t))
            .map(|w| {
                let (_, ns, nc) = session.template_shape();
                let ptp = |ch: usize| {
                    let col = (0..ns).filter_map(|s| w.get(s * nc + ch));
                    let (lo, hi) =
                        col.fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
                    hi - lo
                };
                let peak = (0..nc)
                    .max_by(|&a, &b| ptp(a).total_cmp(&ptp(b)))
                    .unwrap_or(0);
                peak.to_string()
            })
            .unwrap_or_default();
        let amps = session.spike_amplitudes(c);
        let amp = if amps.is_empty() {
            String::new()
        } else {
            format!(
                "{:.3}",
                amps.iter().map(|&a| a as f64).sum::<f64>() / amps.len() as f64
            )
        };
        let group = session.label(c).map_or("", |l| label_str(&l));
        let span = session.unit_span(c);
        let duration = span.duration_samples() as f64 / rate;
        let fr = if duration > 0.0 {
            format!(
                "{:.3}",
                span.metric_spikes(session.spike_times(c)).len() as f64 / duration
            )
        } else {
            String::new()
        };
        text.push_str(&format!("{c}\t{ch}\t{fr}\t{amp}\t{n}\t{group}"));
        for k in &keys {
            text.push('\t');
            text.push_str(session.custom_label(c, k).unwrap_or(""));
        }
        text.push('\n');
    }
    sink.write(&root.join("cluster_info.tsv"), &text)
}

/// The per-spike cluster ids in the backend's original row order (the order
/// of `spike_times.npy`, `amplitudes.npy`, `pc_features.npy`, ...), so the
/// written file stays aligned with every other per-spike array. The index
/// itself is time-sorted with ties broken by cluster id, which differs from
/// the file order for unsorted inputs and for simultaneous spikes.
///
/// Falls back to time order when the row map is absent or not a
/// permutation; only phy sessions carry one, and only phy directories have
/// sibling arrays to stay aligned with.
fn clusters_in_row_order(index: &ClusterIndex) -> Vec<u32> {
    let clusters = index.spike_clusters();
    let rows = index.spike_pc_indices();
    let time_order = || clusters.iter().map(|c| c.0).collect::<Vec<u32>>();
    // After an AddSpikes rewrite every file is in global (time) order.
    if rows.len() != clusters.len() || has_added_spikes(index) {
        return time_order();
    }
    // Cluster ids never reach u32::MAX (split placeholders are resolved
    // before they land in the index), so it marks an unfilled row.
    let mut out = vec![u32::MAX; clusters.len()];
    for (c, r) in clusters.iter().zip(rows) {
        match r.get().and_then(|r| out.get_mut(r as usize)) {
            Some(slot) if *slot == u32::MAX => *slot = c.0,
            _ => return time_order(),
        }
    }
    out
}

/// Save the curation state into the phy directory `root` the session was
/// opened from, keeping the action tree. In order, each step durable before
/// the next:
/// 1. every output is staged as an fsynced `<name>.tmp`;
/// 2. the root version of each file about to be replaced is captured
///    ([`capture_root`]);
/// 3. a `Seal` naming the staged artifacts' hash is journaled;
/// 4. the tmps are published by one manifest roll-forward.
///
/// The next open finishes an interrupted step 4 before checking that the
/// top-level files match the root or a seal.
pub fn save_and_seal<P, F>(session: &mut Session<P>, root: &Path, label_str: F) -> Result<()>
where
    P: DataProvider + ApplyPhyLabel,
    F: Fn(&P::Label) -> &'static str,
{
    ensure!(!P::READ_ONLY, "Janus bundles are read-only");
    anyhow::ensure!(
        session.journal().disk_path().is_some(),
        "{}: cannot save and seal a session backed by an in-memory journal",
        root.display()
    );
    let view = RootView::open(root)?;
    // The files must still be what this session opened (or last saved): a
    // phy edit since would otherwise be captured as the root and overwritten.
    if let Some(seen) = session.top_artifacts() {
        if top_hash(root, &view)? != seen {
            anyhow::bail!(
                "{}: spike_clusters.npy or a cluster_*.tsv changed outside sorrel since this \
                 session opened or last saved (phy?). Nothing was saved; reopen to pick up \
                 those edits (--discard-journal keeps your history aside).",
                root.display()
            );
        }
    }
    let rewrite = needs_array_rewrite(session.cluster_index(), &view);
    let sink = Sink::staging();
    let mut arrays = Vec::new();
    let staged = (|| -> Result<u64> {
        if rewrite {
            // Also stages spike_clusters.npy (global order = the index order).
            arrays = write_spike_array_tmps(session, &view, root)?;
            arrays.iter().for_each(|n| sink.note(n));
        } else {
            let path = root.join("spike_clusters.npy");
            sink.note("spike_clusters.npy");
            let rows = clusters_in_row_order(session.cluster_index());
            write_rows_tmp(&path, "<u4", &[], rows.iter().map(|c| c.to_le_bytes()))
                .with_context(|| format!("write {}", path.display()))?;
        }
        stage_assignments(session, root, &label_str, &sink)?;
        // The artifacts carry every merge and split, so the interchange
        // document must not repeat them: labels only.
        let doc = crate::curation_json::curation_document_sealed(session, &label_str);
        sink.write(
            &root.join("curation.json"),
            serde_json::to_vec_pretty(&doc)?,
        )?;
        // What the files will be once published: staged names resolve to
        // their tmps, any other cluster_*.tsv to the file at the root.
        let staged = sink.names();
        let names = artifact_names(root, &view, &staged)?;
        artifacts_hash(&names, |n| match staged.iter().any(|s| s == n) {
            true => with_tmp_suffix(&root.join(n)),
            false => root.join(n),
        })
    })();
    let names = sink.names();
    let sealed = staged.and_then(|hash| {
        // Every cluster_*.tsv is captured, so a phy edit to one the save does
        // not rewrite is still caught by the next open.
        let mut capture = names.clone();
        capture.extend(artifact_names(root, &view, &names)?);
        capture.sort();
        capture.dedup();
        // Hard links only for arrays a rescue rewrites: phy rewrites
        // spike_clusters.npy in place, which would change a link too.
        let link: Vec<String> = arrays
            .iter()
            .filter(|n| *n != "spike_clusters.npy")
            .cloned()
            .collect();
        capture_root(root, &capture, &link)?;
        session.seal(hash)
    });
    if let Err(e) = sealed {
        discard_staged(root, &names);
        return Err(e);
    }
    publish_staged(root, !arrays.is_empty(), &names)?;
    session.mark_saved();
    if session.top_artifacts().is_some() {
        session.set_top_artifacts(top_hash(root, &RootView::open(root)?)?);
    }
    Ok(())
}

/// Hash of the top-level artifacts as `open_phy` computes it for the check.
fn top_hash(root: &Path, view: &RootView) -> Result<u64> {
    let names = artifact_names(root, view, &[])?;
    let top = RootView::top(root);
    artifacts_hash(&names, |n| top.path(n))
}

/// True when a save must rewrite every per-spike array, not just
/// `spike_clusters.npy`: the session added spikes, or an earlier save
/// already replaced the arrays (the files on disk no longer follow the
/// root's row order).
pub(crate) fn needs_array_rewrite(index: &ClusterIndex, view: &RootView) -> bool {
    has_added_spikes(index) || view.is_captured("spike_times.npy")
}

/// Capture the root version of every file in `names` that the snapshot does
/// not hold yet, before a save replaces it. Files are copied (phy rewrites
/// its files in place, which would change a hard link too) except the `link`
/// names (per-spike arrays, which only a rescue rewrites), hard-linked when
/// the filesystem allows. A file that does not exist yet is recorded
/// absent. The manifest is replaced last, so a crash leaves at worst
/// unlisted copies, which the next capture overwrites.
fn capture_root(root: &Path, names: &[String], link: &[String]) -> Result<()> {
    let view = RootView::open(root)?;
    let new: Vec<&String> = names.iter().filter(|n| !view.is_captured(n)).collect();
    if new.is_empty() {
        return Ok(());
    }
    let snap = root.join(ROOT_DIR);
    std::fs::create_dir_all(&snap).with_context(|| format!("create {}", snap.display()))?;
    sync_dir(root);
    let state = |present: bool| if present { "present" } else { "absent" };
    let mut text: String = view
        .captured()
        .map(|(n, p)| format!("{n}\t{}\n", state(p)))
        .collect();
    for n in new {
        let (from, to) = (root.join(n), snap.join(n));
        let present = from.exists();
        if present {
            let _ = std::fs::remove_file(&to);
            if !(link.contains(n) && std::fs::hard_link(&from, &to).is_ok()) {
                std::fs::copy(&from, &to)
                    // Write access: FlushFileBuffers refuses a read-only handle on Windows.
                    .and_then(|_| {
                        std::fs::OpenOptions::new()
                            .write(true)
                            .open(&to)?
                            .sync_all()
                    })
                    .with_context(|| format!("capture {n} into {}", snap.display()))?;
            }
        }
        text.push_str(&format!("{n}\t{}\n", state(present)));
    }
    sync_dir(&snap);
    Sink::direct().write(&snap.join(ROOT_MANIFEST), text)?;
    sync_dir(&snap);
    Ok(())
}

fn discard_staged(root: &Path, names: &[String]) {
    for n in names {
        let _ = std::fs::remove_file(with_tmp_suffix(&root.join(n)));
    }
}

fn with_tmp_suffix(path: &Path) -> std::path::PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".tmp");
    p.into()
}

/// Attribute marking spikes inserted by `AddSpikes` (u32 0/1).
const RESCUED: &str = "sorrel_rescued";

/// True when the session holds spikes no file has yet: feature rows past the
/// provider's (see `ClusterIndex::add_spikes`).
pub(crate) fn has_added_spikes(index: &ClusterIndex) -> bool {
    let n = index.n_orig_rows();
    index
        .spike_pc_indices()
        .iter()
        .any(|r| r.get().is_some_and(|r| r as usize >= n))
}

/// Publish staged `<name>.tmp` files crash-safely: when the per-spike
/// arrays are rewritten (`arrays`), phy's `.phy/` cache, now stale, goes to
/// `.phy.sorrel-stale`; a manifest naming the tmps is fsynced and renamed
/// into place; the renames are then rolled out by
/// [`sorrel_io::kilosort::roll_forward_pending`], the same routine
/// `KilosortProvider::open` runs after an interruption. A crash before the
/// manifest leaves the old state; after it, the next open finishes the
/// whole save.
fn publish_staged(root: &Path, arrays: bool, names: &[String]) -> Result<()> {
    use sorrel_io::kilosort::{roll_forward_pending, REWRITE_PENDING};
    use std::io::Write;
    let manifest = root.join(REWRITE_PENDING);
    let tmp = with_tmp_suffix(&manifest);
    let prepare = || -> Result<()> {
        if arrays {
            let phy = root.join(".phy");
            if phy.exists() {
                let stale = root.join(".phy.sorrel-stale");
                let _ = std::fs::remove_dir_all(&stale);
                std::fs::rename(&phy, &stale).context("move aside stale .phy cache")?;
            }
        }
        // The tmps' directory entries are durable before the manifest names them.
        sync_dir(root);
        // Manifest via tmp + rename so a torn one is never seen.
        let text: String = names.iter().map(|n| format!("{n}.tmp\t{n}\n")).collect();
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        drop(f);
        sorrel_io::fsutil::replace_file(&tmp, &manifest).context("publish rewrite manifest")?;
        sync_dir(root);
        Ok(())
    };
    if let Err(e) = prepare() {
        discard_staged(root, names);
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    roll_forward_pending(root)?;
    sync_dir(root);
    Ok(())
}

/// ponytail: best effort (a directory cannot be opened on Windows).
fn sync_dir(root: &Path) {
    let _ = std::fs::File::open(root).and_then(|d| d.sync_all());
}

/// Write every per-spike array of `session` as `<dst>/<name>.tmp` (fsynced,
/// not renamed), reading the originals from the root view `src`, and return
/// the names.
/// Rows follow the global order; original rows are copied byte for byte
/// through the row map, rows of added spikes are encoded in the file's dtype.
/// Refuses, writing nothing, when `src` holds a per-spike `.npy` this does not
/// know (it would fall out of alignment) or no longer matches the session.
pub(crate) fn write_spike_array_tmps<P: DataProvider>(
    session: &Session<P>,
    src: &RootView,
    dst: &Path,
) -> Result<Vec<String>> {
    let ci = session.cluster_index();
    let (n, n_orig) = (ci.n_spikes(), ci.n_orig_rows());
    let rows: Vec<u32> = ci
        .spike_pc_indices()
        .iter()
        .map_while(|r| r.get())
        .collect();
    ensure!(
        rows.len() == n,
        "the PC row map is incomplete; cannot rewrite the per-spike arrays"
    );
    let times_hdr = read_header(&src.path("spike_times.npy"))?;
    ensure!(
        times_hdr.shape.first() == Some(&n_orig),
        "spike_times.npy no longer has the {n_orig} rows this session opened with; reopen the \
         directory"
    );

    let (pc_w, tf) = (
        ci.pc_shape().0 * ci.pc_shape().1,
        ci.has_template_features(),
    );
    let attrs: Vec<String> = ci
        .spike_attribute_names()
        .into_iter()
        .map(|(a, _)| a.to_owned())
        .collect();
    let mut known = vec![
        "spike_times.npy".to_owned(),
        "spike_clusters.npy".to_owned(),
    ];
    let flags = [
        (
            !ci.spike_templates_global().is_empty(),
            "spike_templates.npy",
        ),
        (!ci.spike_amplitudes_global().is_empty(), "amplitudes.npy"),
        (pc_w > 0, "pc_features.npy"),
        (tf, "template_features.npy"),
        (ci.has_spike_reorder(), "spike_reorder.npy"),
    ];
    known.extend(flags.iter().filter(|f| f.0).map(|f| f.1.to_owned()));
    known.extend(attrs.iter().map(|a| format!("spike_{a}.npy")));
    if !attrs.iter().any(|a| a == RESCUED) {
        known.push(format!("spike_{RESCUED}.npy"));
    }
    let mut unknown: Vec<String> = src
        .files()
        .into_iter()
        .filter_map(|(name, path)| {
            let hdr = name.ends_with(".npy").then(|| read_header(&path).ok())??;
            (hdr.shape.first() == Some(&n_orig) && !known.contains(&name)).then_some(name)
        })
        .collect();
    unknown.sort();
    ensure!(
        unknown.is_empty(),
        "refusing to save: {unknown:?} hold one row per spike but sorrel does not know how to \
         insert the added spikes into them (or never loaded them); nothing was written"
    );

    let mut done: Vec<String> = Vec::new();
    let result = (|| -> Result<()> {
        let mut put = |name: &str| {
            done.push(name.to_owned());
            dst.join(name)
        };
        let u4 = "<u4";
        write_rows_tmp(
            &put("spike_times.npy"),
            "<u8",
            &[],
            ci.all_spike_times().iter().map(|t| t.0.to_le_bytes()),
        )?;
        write_rows_tmp(
            &put("spike_clusters.npy"),
            u4,
            &[],
            ci.spike_clusters().iter().map(|c| c.0.to_le_bytes()),
        )?;
        if flags[0].0 {
            let t = ci.spike_templates_global();
            write_rows_tmp(&put(flags[0].1), u4, &[], t.iter().map(|v| v.to_le_bytes()))?;
        }
        if flags[1].0 {
            let a = ci.spike_amplitudes_global();
            write_rows_tmp(
                &put(flags[1].1),
                "<f4",
                &[],
                a.iter().map(|v| v.to_le_bytes()),
            )?;
        }
        if pc_w > 0 {
            put("pc_features.npy");
            rewrite_rows(src, dst, "pc_features.npy", &rows, n_orig, |g| {
                ci.pc_feature_for(g as u32)
            })?;
        }
        if tf {
            put("template_features.npy");
            rewrite_rows(src, dst, "template_features.npy", &rows, n_orig, |g| {
                ci.template_feature_row(g as u32)
            })?;
        }
        const ONE: [f32; 1] = [1.0];
        for a in &attrs {
            let name = format!("spike_{a}.npy");
            put(&name);
            rewrite_rows(src, dst, &name, &rows, n_orig, |g| {
                if a == RESCUED {
                    Some(&ONE[..])
                } else {
                    ci.spike_attribute(a, g as u32)
                }
            })?;
        }
        if !attrs.iter().any(|a| a == RESCUED) {
            let marks = rows
                .iter()
                .map(|&r| u32::from(r as usize >= n_orig).to_le_bytes());
            write_rows_tmp(&put(&format!("spike_{RESCUED}.npy")), u4, &[], marks)?;
        }
        if ci.has_spike_reorder() {
            // Old value = old row whose time is shown; point at that spike's new index.
            let old = read_1d_u32(&src.path("spike_reorder.npy"))?;
            let mut new_of_row = vec![u32::MAX; n_orig];
            for (g, &r) in rows.iter().enumerate() {
                if let Some(slot) = new_of_row.get_mut(r as usize) {
                    *slot = g as u32;
                }
            }
            let reorder = rows.iter().enumerate().map(|(g, &r)| {
                let to = old
                    .get(r as usize)
                    .and_then(|&j| new_of_row.get(j as usize));
                to.copied()
                    .filter(|&v| v != u32::MAX)
                    .unwrap_or(g as u32)
                    .to_le_bytes()
            });
            write_rows_tmp(&put("spike_reorder.npy"), u4, &[], reorder)?;
        }
        Ok(())
    })();
    if let Err(e) = result {
        done.iter()
            .for_each(|n| drop(std::fs::remove_file(with_tmp_suffix(&dst.join(n)))));
        return Err(e);
    }
    Ok(done)
}

/// One row-addressed array: original rows are copied byte for byte from
/// the root version of `name`, rows of added spikes come from `added(g)`, encoded in the
/// file's dtype. Writes `<dst>/<name>.tmp`.
fn rewrite_rows<'a>(
    src: &RootView,
    dst: &Path,
    name: &str,
    rows: &[u32],
    n_orig: usize,
    added: impl Fn(usize) -> Option<&'a [f32]>,
) -> Result<()> {
    let f = NpyRows::open(&src.path(name))?;
    ensure!(
        f.n_rows == n_orig,
        "{name}: {} rows, expected {n_orig}",
        f.n_rows
    );
    // ponytail: rows are gathered first (a Cow per spike, ~32 B) because
    // encoding can fail; stream them if 100M-spike sessions need it.
    let out = rows
        .iter()
        .enumerate()
        .map(|(g, &r)| match (r as usize) < n_orig {
            true => Ok(Cow::Borrowed(f.row(r as usize))),
            false => added(g)
                .with_context(|| format!("{name}: no values for added spike {g}"))
                .and_then(|v| f.encode(v))
                .map(Cow::Owned),
        })
        .collect::<Result<Vec<_>>>()?;
    write_rows_tmp(&dst.join(name), &f.descr, &f.tail, out.into_iter()).map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::PhyLabelOp;
    use crate::session::ApplyPhyLabel;
    use crate::{CurationCommand, Journal, Session};
    use sorrel_io::npy::read_1d_u32;
    use sorrel_io::{ClusterId, DataProvider, SampleIndex, TraceSamples, TraceSlice};

    /// Tiny stand-in provider for the writer tests.
    struct MockProvider {
        spikes: Vec<Vec<SampleIndex>>,
        labels: Vec<MockLabel>,
    }

    #[repr(u8)]
    #[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
    enum MockLabel {
        #[default]
        Unsorted = 0,
        Good = 1,
        Mua = 2,
        Noise = 3,
    }

    impl DataProvider for MockProvider {
        type Label = MockLabel;
        fn sample_rate(&self) -> f32 {
            1000.0
        }
        fn n_channels(&self) -> u32 {
            0
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(0)
        }
        fn n_clusters(&self) -> u32 {
            self.spikes.len() as u32
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            self.spikes.get(c.idx()).map(Vec::as_slice).unwrap_or(&[])
        }
        fn trace(&self, _: SampleIndex, _: u32) -> TraceSlice<'_> {
            TraceSlice {
                start: SampleIndex(0),
                n_channels: 0,
                samples: TraceSamples::I16(&[]),
            }
        }
        fn initial_labels(&self) -> Vec<Self::Label> {
            self.labels.clone()
        }
    }

    impl ApplyPhyLabel for MockProvider {
        fn label_from_op(op: PhyLabelOp) -> Self::Label {
            match op {
                PhyLabelOp::SetUnsorted => MockLabel::Unsorted,
                PhyLabelOp::SetGood => MockLabel::Good,
                PhyLabelOp::SetMua => MockLabel::Mua,
                PhyLabelOp::SetNoise => MockLabel::Noise,
            }
        }
    }

    fn label_str(l: &MockLabel) -> &'static str {
        match l {
            MockLabel::Unsorted => "unsorted",
            MockLabel::Good => "good",
            MockLabel::Mua => "mua",
            MockLabel::Noise => "noise",
        }
    }

    fn fresh_session() -> (Session<MockProvider>, tempfile::TempDir) {
        let provider = MockProvider {
            spikes: vec![
                vec![SampleIndex(10), SampleIndex(30), SampleIndex(150)],
                vec![SampleIndex(20), SampleIndex(200)],
                vec![SampleIndex(100)],
            ],
            labels: vec![MockLabel::Unsorted; 3],
        };
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open(&dir.path().join("j.sqlite")).unwrap();
        (Session::new(provider, journal), dir)
    }

    #[test]
    fn save_writes_spikeinterface_curation_json_and_seal_drops_structure() {
        use serde_json::json;
        use sorrel_io::read_curation_labels;
        let (mut s, dir) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        // Split spike t=30 (local index 1) out of cluster 0 → new cluster 3.
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![1],
            new_cluster: ClusterId(u32::MAX),
            by: crate::command::Method::Manual,
        })
        .unwrap();

        save_to_phy(&s, dir.path(), label_str).unwrap();
        let path = dir.path().join("curation.json");
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();

        // A history with merges or splits is SpikeInterface's list form:
        // the merge and the split touch disjoint units, so they share one
        // structural step, and a labels-only step follows.
        let steps = doc.as_array().expect("list form");
        assert_eq!(steps.len(), 2);
        let structural = &steps[0];
        assert_eq!(structural["format_version"], "2");
        assert_eq!(structural["unit_ids"], json!([0, 1, 2]));
        assert_eq!(
            structural["label_definitions"]["quality"]["exclusive"],
            true
        );
        // Every unit carries its exclusive origin label.
        assert_eq!(structural["label_definitions"]["origin"]["exclusive"], true);
        assert_eq!(structural["manual_labels"], json!([]));
        assert_eq!(structural["merges"][0]["unit_ids"], json!([1, 2]));
        assert_eq!(structural["merges"][0]["new_unit_id"], 2);
        assert_eq!(structural["splits"][0]["unit_id"], 0);
        assert_eq!(structural["splits"][0]["indices"], json!([[1]]));
        // The journal placeholder (u32::MAX) was resolved to the allocated id;
        // the spikes left in unit 0 get a fresh id (SI never reuses 0).
        assert_eq!(structural["splits"][0]["new_unit_ids"], json!([3, 4]));
        assert_eq!(structural["removed"], json!([]));

        // The final step labels the units that remain, keyed by their final
        // ids: 0 is the split remainder (fresh id 4), 3 the split child.
        let unit = |id: u64| {
            steps[1]["manual_labels"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["unit_id"] == id)
                .unwrap_or_else(|| panic!("no label entry for {id}"))
                .clone()
        };
        assert_eq!(steps[1]["unit_ids"], json!([2, 3, 4]));
        assert_eq!(steps[1]["merges"], json!([]));
        assert_eq!(steps[1]["splits"], json!([]));
        assert_eq!(unit(4)["labels"]["quality"], json!(["good"]));
        assert_eq!(unit(2)["labels"]["origin"], json!(["Auto[unknown]"]));
        assert_eq!(unit(3)["labels"]["origin"], json!(["Sorrel[Manual]"]));
        assert_eq!(unit(3)["labels"]["quality"], serde_json::Value::Null);

        // The list form's final step seeds labels: untouched unit 2 keeps its
        // id, the split remainder's id 4 is past the dense mapping here.
        let labels = read_curation_labels(&path, 6, |u| u.parse().ok()).unwrap();
        assert_eq!(labels[2].as_str(), "unsorted");
        assert_eq!(labels[4].as_str(), "good");

        // Seal: the artifacts now carry the merge and split, so the JSON
        // becomes labels-only over the live clusters. Unit 1 merged into 2.
        save_and_seal(&mut s, dir.path(), label_str).unwrap();
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(doc["unit_ids"], json!([0, 2, 3]));
        assert_eq!(doc["merges"], json!([]));
        assert_eq!(doc["splits"], json!([]));
        assert!(!dir.path().join("curation.json.tmp").exists());
    }

    #[test]
    fn save_writes_tags_to_tsv_and_curation_json() {
        let (mut s, dir) = fresh_session();
        s.dispatch(CurationCommand::Tag {
            cluster: ClusterId(1),
            tags: vec!["src:unitrefine".into(), "review:low-conf".into()],
        })
        .unwrap();
        save_to_phy(&s, dir.path(), label_str).unwrap();

        let tsv = dir.path().join(sorrel_io::kilosort::TAGS_TSV);
        let read = sorrel_io::kilosort::read_tags_tsv(&tsv);
        assert_eq!(read[1], ["src:unitrefine", "review:low-conf"]);
        assert!(read[0].is_empty());

        let doc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("curation.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            doc["manual_labels"][1],
            serde_json::json!({ "unit_id": 1, "labels": {
                "origin": ["Auto[unknown]"],
                "tags": ["src:unitrefine", "review:low-conf"]
            } })
        );
        assert_eq!(doc["label_definitions"]["tags"]["exclusive"], false);
        let imported = sorrel_io::read_curation(&dir.path().join("curation.json")).unwrap();
        assert_eq!(imported.labels[1].2, ["src:unitrefine", "review:low-conf"]);

        // Clearing every tag rewrites the sidecar rather than leaving it stale.
        s.dispatch(CurationCommand::Tag {
            cluster: ClusterId(1),
            tags: vec![],
        })
        .unwrap();
        save_to_phy(&s, dir.path(), label_str).unwrap();
        assert!(sorrel_io::kilosort::read_tags_tsv(&tsv)
            .iter()
            .all(Vec::is_empty));
    }

    #[test]
    fn custom_labels_write_phy_tsvs_and_undo() {
        let (mut s, dir) = fresh_session();
        let cmd = s
            .set_label_command(ClusterId(1), "quality", "great")
            .unwrap();
        s.dispatch(cmd).unwrap();
        let cmd = s.set_label_command(ClusterId(1), "quality", "ok").unwrap();
        s.dispatch(cmd).unwrap();
        assert_eq!(
            s.custom_label(ClusterId(1), "quality"),
            Some("ok"),
            "one value per key"
        );
        assert!(s.set_label_command(ClusterId(1), "group", "x").is_err());
        assert!(s.set_label_command(ClusterId(1), "q", "a,b").is_err());
        save_to_phy(&s, dir.path(), label_str).unwrap();

        let tsv = std::fs::read_to_string(dir.path().join("cluster_quality.tsv")).unwrap();
        assert_eq!(tsv, "cluster_id\tquality\n1\tok\n");
        let info = std::fs::read_to_string(dir.path().join("cluster_info.tsv")).unwrap();
        let mut lines = info.lines();
        assert_eq!(
            lines.next(),
            Some("cluster_id\tch\tfr\tamp\tn_spikes\tgroup\tquality")
        );
        assert!(lines.any(|l| l.starts_with("1\t") && l.ends_with("\tok")));

        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.custom_label(ClusterId(1), "quality"), Some("great"));
    }

    #[test]
    fn import_is_a_delta_batch_that_one_undo_reverts() {
        use crate::curation_json::import_commands;
        use sorrel_io::kilosort::PhyLabel;
        use sorrel_io::CurationImport;
        let (mut s, _d) = fresh_session();
        let doc = CurationImport {
            labels: vec![
                ("0".into(), Some(PhyLabel::Good), vec!["agree".into()]),
                (
                    "1".into(),
                    Some(PhyLabel::Noise),
                    vec!["merged:consensus".into()],
                ),
                (
                    "2".into(),
                    Some(PhyLabel::Noise),
                    vec!["merged:consensus".into()],
                ),
            ],
            merges: vec![vec!["2".into(), "1".into()]],
        };
        let current = |c: ClusterId| label_str(&s.label(c).unwrap_or_default());
        let cmds = import_commands(&s, &doc, current).unwrap();
        assert_eq!(cmds.len(), 7, "3 relabels + 3 retags + 1 merge: {cmds:?}");
        assert!(matches!(
            cmds.last(),
            Some(CurationCommand::Merge { sources, target })
                if *target == ClusterId(1) && sources == &[ClusterId(2)]
        ));
        s.dispatch(CurationCommand::batch(cmds).unwrap()).unwrap();
        // The Auto merge target also gains the session's `tuned` marker.
        assert_eq!(s.tags(ClusterId(1)), ["merged:consensus", "tuned"]);
        assert!(s.spike_times(ClusterId(2)).is_empty());
        // Re-importing the same document is a no-op, merge included.
        let current = |c: ClusterId| label_str(&s.label(c).unwrap_or_default());
        let again = import_commands(&s, &doc, current).unwrap();
        assert!(again.is_empty(), "{again:?}");

        s.dispatch(CurationCommand::Undo).unwrap();
        assert!(s.tags(ClusterId(1)).is_empty());
        assert_eq!(s.spike_times(ClusterId(2)).len(), 1);

        let current = |_| "unsorted";
        let unknown = CurationImport {
            labels: vec![("9".into(), None, vec![])],
            merges: vec![],
        };
        assert!(import_commands(&s, &unknown, current).is_err());
        let bad_tag = CurationImport {
            labels: vec![("0".into(), None, vec!["a,b".into()])],
            merges: vec![],
        };
        assert!(import_commands(&s, &bad_tag, current).is_err());
        let twice = CurationImport {
            labels: vec![],
            merges: vec![vec!["0".into(), "1".into()], vec!["1".into(), "2".into()]],
        };
        assert!(import_commands(&s, &twice, current).is_err());
    }

    #[test]
    fn import_never_grants_session_markers() {
        use crate::curation_json::import_commands;
        use sorrel_io::CurationImport;
        let (mut s, _d) = fresh_session();
        let doc = CurationImport {
            labels: vec![
                (
                    "0".into(),
                    None,
                    vec!["agree".into(), "tuned".into(), "external".into()],
                ),
                ("1".into(), None, vec!["tuned".into()]),
            ],
            merges: vec![],
        };
        let current = |c: ClusterId| label_str(&s.label(c).unwrap_or_default());
        let cmds = import_commands(&s, &doc, current).unwrap();
        s.dispatch(CurationCommand::batch(cmds).unwrap()).unwrap();
        assert_eq!(s.tags(ClusterId(0)), ["agree"]);
        assert!(s.tags(ClusterId(1)).is_empty());
        // Re-importing the same document is a no-op.
        let current = |c: ClusterId| label_str(&s.label(c).unwrap_or_default());
        assert!(import_commands(&s, &doc, current).unwrap().is_empty());
    }

    #[test]
    fn save_writes_spike_clusters_matching_current_state() {
        let (mut s, dir) = fresh_session();
        // Merge cluster 0 into 2: every spike in the global arrays that was
        // in 0 should now read as 2 in the file we write.
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(2),
        })
        .unwrap();

        save_to_phy(&s, dir.path(), label_str).unwrap();

        let written = read_1d_u32(&dir.path().join("spike_clusters.npy")).unwrap();
        // Time order is [10(c0), 20(c1), 30(c0), 100(c2), 150(c0), 200(c1)].
        // After merging 0 into 2: [2, 1, 2, 2, 2, 1].
        assert_eq!(written, vec![2, 1, 2, 2, 2, 1]);
    }

    #[test]
    fn save_writes_cluster_group_tsv_excluding_unsorted_rows() {
        let (mut s, dir) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(2),
            op: PhyLabelOp::SetNoise,
        })
        .unwrap();

        save_to_phy(&s, dir.path(), label_str).unwrap();

        let tsv = std::fs::read_to_string(dir.path().join("cluster_group.tsv")).unwrap();
        assert_eq!(
            tsv, "cluster_id\tgroup\n0\tgood\n2\tnoise\n",
            "unsorted cluster 1 should be elided"
        );
    }

    #[test]
    fn save_is_atomic_no_tmp_files_left_behind() {
        let (s, dir) = fresh_session();
        save_to_phy(&s, dir.path(), label_str).unwrap();

        // Confirm only the expected files exist (no `.tmp` leftovers).
        let names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| Some(e.ok()?.file_name().to_string_lossy().into_owned()))
            .collect();
        assert!(names.iter().any(|n| n == "spike_clusters.npy"));
        assert!(names.iter().any(|n| n == "cluster_group.tsv"));
        assert!(
            !names.iter().any(|n| n.ends_with(".tmp")),
            "no tmp files should remain after a successful save (got {names:?})"
        );
    }

    #[test]
    fn publish_staged_discards_temps_if_manifest_cannot_be_published() -> Result<()> {
        use sorrel_io::kilosort::REWRITE_PENDING;
        use std::fs;

        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let final_path = root.join("spike_clusters.npy");
        let staged = with_tmp_suffix(&final_path);
        let manifest = root.join(REWRITE_PENDING);
        let names = ["spike_clusters.npy".to_owned()];
        let rows = || [2u32, 2].into_iter().map(u32::to_le_bytes);
        write_1d_u32_atomic(&final_path, &[0, 1])?;
        write_rows_tmp(&final_path, "<u4", &[], rows())?;
        fs::create_dir(&manifest)?;

        let err = publish_staged(root, false, &names).unwrap_err();
        assert_eq!(err.to_string(), "publish rewrite manifest");
        assert_eq!(read_1d_u32(&final_path)?, [0, 1]);
        assert!(manifest.is_dir());
        assert!(!staged.exists());
        assert!(!with_tmp_suffix(&manifest).exists());

        fs::remove_dir(&manifest)?;
        write_rows_tmp(&final_path, "<u4", &[], rows())?;
        publish_staged(root, false, &names)?;
        assert_eq!(read_1d_u32(&final_path)?, [2, 2]);
        assert!(!staged.exists());
        assert!(!manifest.exists());
        Ok(())
    }

    #[test]
    fn publish_staged_rolls_forward_after_a_partial_publish() -> Result<()> {
        use sorrel_io::kilosort::{roll_forward_pending, REWRITE_PENDING};
        use std::fs;

        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let names = [
            "spike_clusters.npy",
            "cluster_group.tsv",
            "cluster_info.tsv",
        ]
        .map(str::to_owned);
        let [clusters, group, info] = names.each_ref().map(|name| root.join(name));
        let manifest = root.join(REWRITE_PENDING);
        let old_group = b"cluster_id\tgroup\n1\tgood\n";
        let new_group = b"cluster_id\tgroup\n2\tgood\n";
        write_1d_u32_atomic(&clusters, &[0, 1])?;
        fs::write(&group, old_group)?;
        fs::write(&info, old_group)?;
        capture_root(root, &names, &[])?;
        write_rows_tmp(
            &clusters,
            "<u4",
            &[],
            [2u32, 2].into_iter().map(u32::to_le_bytes),
        )?;
        fs::write(with_tmp_suffix(&group), new_group)?;
        fs::write(with_tmp_suffix(&info), new_group)?;
        // A non-empty directory at the destination cannot be replaced by a
        // staged file on Unix or Windows.
        fs::remove_file(&group)?;
        fs::create_dir(&group)?;
        fs::write(group.join("blocker"), b"x")?;

        let err = publish_staged(root, false, &names).unwrap_err();
        assert_eq!(
            err.to_string(),
            "roll forward cluster_group.tsv.tmp -> cluster_group.tsv"
        );
        assert!(manifest.is_file());
        assert!(!with_tmp_suffix(&manifest).exists());
        assert_eq!(read_1d_u32(&clusters)?, [2, 2]);
        assert!(!with_tmp_suffix(&clusters).exists());
        assert!(group.is_dir());
        assert_eq!(fs::read(with_tmp_suffix(&group))?, new_group);
        assert_eq!(fs::read(&info)?, old_group);
        assert_eq!(fs::read(with_tmp_suffix(&info))?, new_group);

        let assert_root_intact = || -> Result<()> {
            let view = RootView::open(root)?;
            assert_eq!(read_1d_u32(&view.path(&names[0]))?, [0, 1]);
            assert_eq!(fs::read(view.path(&names[1]))?, old_group);
            assert_eq!(fs::read(view.path(&names[2]))?, old_group);
            Ok(())
        };
        assert_root_intact()?;
        fs::remove_dir_all(&group)?;
        fs::write(&group, old_group)?;
        roll_forward_pending(root)?;
        roll_forward_pending(root)?;
        assert_root_intact()?;
        assert_eq!(read_1d_u32(&clusters)?, [2, 2]);
        assert_eq!(fs::read(&group)?, new_group);
        assert_eq!(fs::read(&info)?, new_group);
        assert!(names
            .iter()
            .all(|n| !with_tmp_suffix(&root.join(n)).exists()));
        assert!(!manifest.exists());
        Ok(())
    }

    #[test]
    fn save_after_split_writes_new_cluster_assignments() {
        let (mut s, dir) = fresh_session();
        // Split spike at local index 1 of cluster 0 -> new cluster id.
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![1],
            new_cluster: ClusterId(0), // ignored: auto-allocated
            by: crate::command::Method::Manual,
        })
        .unwrap();

        save_to_phy(&s, dir.path(), label_str).unwrap();
        let written = read_1d_u32(&dir.path().join("spike_clusters.npy")).unwrap();

        // Time order: [10(c0), 20(c1), 30(c0), 100(c2), 150(c0), 200(c1)].
        // Cluster 0 had local indices [0, 1, 2] for times [10, 30, 150];
        // splitting local idx 1 means t=30 moves to the new cluster.
        // Initial n_clusters was 3, so new id is 3.
        assert_eq!(written, vec![0, 1, 3, 2, 0, 1]);
    }

    #[test]
    fn save_after_undo_writes_pre_change_state() {
        let (mut s, dir) = fresh_session();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0), ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();

        save_to_phy(&s, dir.path(), label_str).unwrap();
        let written = read_1d_u32(&dir.path().join("spike_clusters.npy")).unwrap();
        // Original time order: [10(c0), 20(c1), 30(c0), 100(c2), 150(c0), 200(c1)].
        assert_eq!(written, vec![0, 1, 0, 2, 0, 1]);
    }

    #[test]
    fn save_round_trip_after_many_relabels() {
        let (mut s, dir) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetMua,
        })
        .unwrap();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(2),
            op: PhyLabelOp::SetNoise,
        })
        .unwrap();

        save_to_phy(&s, dir.path(), label_str).unwrap();
        let tsv = std::fs::read_to_string(dir.path().join("cluster_group.tsv")).unwrap();
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines[0], "cluster_id\tgroup");
        // Three rows, in cluster id order.
        assert_eq!(lines[1], "0\tgood");
        assert_eq!(lines[2], "1\tmua");
        assert_eq!(lines[3], "2\tnoise");
        assert_eq!(lines.len(), 4);
    }

    #[test]
    fn save_writes_no_tsv_rows_when_no_curation_happened() {
        let (s, dir) = fresh_session();
        save_to_phy(&s, dir.path(), label_str).unwrap();
        let tsv = std::fs::read_to_string(dir.path().join("cluster_group.tsv")).unwrap();
        // Header only — every cluster is "unsorted" by default.
        assert_eq!(tsv, "cluster_id\tgroup\n");
    }

    #[test]
    fn double_save_is_idempotent() {
        let (mut s, dir) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        save_to_phy(&s, dir.path(), label_str).unwrap();
        let first = std::fs::read(dir.path().join("spike_clusters.npy")).unwrap();
        save_to_phy(&s, dir.path(), label_str).unwrap();
        let second = std::fs::read(dir.path().join("spike_clusters.npy")).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn save_and_seal_rejects_in_memory_journal() {
        let (seed, dir) = fresh_session();
        save_to_phy(&seed, dir.path(), label_str).unwrap();
        let before = std::fs::read(dir.path().join("spike_clusters.npy")).unwrap();
        let mut s = Session::in_memory(MockProvider {
            spikes: vec![
                vec![SampleIndex(10), SampleIndex(30), SampleIndex(150)],
                vec![SampleIndex(20), SampleIndex(200)],
                vec![SampleIndex(100)],
            ],
            labels: vec![MockLabel::Unsorted; 3],
        });
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(0),
        })
        .unwrap();
        let err = save_and_seal(&mut s, dir.path(), label_str).unwrap_err();
        assert!(err.to_string().contains("in-memory journal"));
        assert_eq!(
            std::fs::read(dir.path().join("spike_clusters.npy")).unwrap(),
            before
        );
        assert!(!dir.path().join("sorrel_original").exists());
    }

    #[test]
    fn save_after_merge_omits_emptied_sources_from_tsvs() {
        let (mut s, dir) = fresh_session();
        // Cut out a cluster, mark it noise (plus tag & custom label), then merge
        // it into another noise unit — like grouping cutout noise in phy.
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![1],
            new_cluster: ClusterId(u32::MAX),
            by: crate::command::Method::Manual,
        })
        .unwrap();
        let cutout = ClusterId(3);
        s.dispatch(CurationCommand::Relabel {
            cluster: cutout,
            op: PhyLabelOp::SetNoise,
        })
        .unwrap();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetNoise,
        })
        .unwrap();
        s.dispatch(CurationCommand::Tag {
            cluster: cutout,
            tags: vec!["cutout".into()],
        })
        .unwrap();
        let set_custom = s.set_label_command(cutout, "quality_note", "junk").unwrap();
        s.dispatch(set_custom).unwrap();
        s.dispatch(CurationCommand::Merge {
            sources: vec![cutout],
            target: ClusterId(1),
        })
        .unwrap();

        save_to_phy(&s, dir.path(), label_str).unwrap();

        let group_tsv = std::fs::read_to_string(dir.path().join("cluster_group.tsv")).unwrap();
        assert_eq!(group_tsv, "cluster_id\tgroup\n1\tnoise\n");

        let tags_tsv =
            std::fs::read_to_string(dir.path().join(sorrel_io::kilosort::TAGS_TSV)).unwrap();
        assert!(
            !tags_tsv.lines().skip(1).any(|l| l.starts_with("3\t")),
            "emptied cutout must not appear in tags TSV: {tags_tsv}"
        );

        let custom_tsv =
            std::fs::read_to_string(dir.path().join("cluster_quality_note.tsv")).unwrap();
        assert!(
            !custom_tsv.lines().skip(1).any(|l| l.starts_with("3\t")),
            "emptied cutout must not appear in custom label TSV: {custom_tsv}"
        );

        let info_tsv = std::fs::read_to_string(dir.path().join("cluster_info.tsv")).unwrap();
        assert!(
            !info_tsv.lines().skip(1).any(|l| l.starts_with("3\t")),
            "emptied cutout must not appear in cluster_info.tsv: {info_tsv}"
        );

        // Undoing the merge restores the cutout cluster and its noise label.
        s.dispatch(CurationCommand::Undo).unwrap();
        save_to_phy(&s, dir.path(), label_str).unwrap();
        let restored = std::fs::read_to_string(dir.path().join("cluster_group.tsv")).unwrap();
        assert_eq!(restored, "cluster_id\tgroup\n1\tnoise\n3\tnoise\n");
    }
}
