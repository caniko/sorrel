//! Writer for SpikeInterface's manual-curation JSON (`format_version` 2).
//!
//! The document describes the session relative to the sorter's output:
//! labels for every unit, plus the merges and splits on the path to the
//! head. A phy directory saved onto itself (`save_and_seal`) gets the
//! labels-only form instead, because its `spike_clusters.npy` already
//! carries the structure. For SortingAnalyzer folders the file is the
//! carrier, and `spikeinterface.curation.apply_curation(analyzer,
//! sorrel.read_curation(dir))` reproduces the session
//! (`crates/sorrel-py/python/tests/test_si_curation.py`).
//!
//! Field names follow `spikeinterface/curation/curation_model.py`:
//! `format_version`, `unit_ids`, `label_definitions`, `manual_labels`,
//! `merges`, `splits`, `removed`. Notes have no slot and are dropped; the
//! unit origin travels as an exclusive `origin` label.
//!
//! A labels-only history, and a sealed phy save, are one `Curation` dict.
//! A history with merges or splits is SpikeInterface's list form
//! (`SequentialCuration`): structural steps, then one labels-only step
//! keyed by the final unit ids. Each step's `unit_ids` are the ids it
//! starts from and every merge/split carries explicit new ids, which the
//! list form requires. That expresses what one pass cannot: a unit both
//! merged and split, a second split of a unit, and edits of units sorrel
//! created. Consecutive commands share a step while they touch disjoint
//! units, so a run of merges stays one step.
//!
//! Ids follow `apply_curation`: a merge keeps its target's id, a split's
//! child gets the id sorrel allocated for it (`uid(new_cluster)`) and the
//! spikes left behind get a fresh id, because SpikeInterface never reuses
//! a split unit's id (`next_free`, above every id the history allocates).
//! Sorrel's `Split.spike_idx` indexes its time-sorted cluster train. That is
//! also what `mode: "indices"` indexes, except that SpikeInterface preserves
//! input row order at equal frames while Sorrel breaks ties by original slot.
//!
//! A merge into a target an earlier merge emptied keeps the target's own
//! original id. With two or more live sources the merge's `new_unit_id` is
//! that id: SpikeInterface keeps it in place when a source already carries
//! it (after a re-key) and appends it otherwise; with one source
//! there is nothing to merge and no rename step, so no step is emitted and
//! the target simply takes over that unit's SpikeInterface id.
//!
//! A command the document cannot safely represent (such as `AddSpikes` or a
//! split that separates equal-frame rows from different original units) does
//! not fail the save. The document names it under `sorrel_unrepresentable`
//! and `sorrel.read_curation` raises. SpikeInterface ignores unknown fields.

use crate::command::{describe_command, CurationCommand, Method, UnitOrigin};
use crate::session::Session;
#[cfg(feature = "native")]
use crate::session::{TAG_SPLIT, TAG_TUNED};
#[cfg(feature = "native")]
use anyhow::{Context, Result};
use serde_json::{json, Value};
use sorrel_io::curation_json::{QUALITY_KEY, TAGS_KEY};
use sorrel_io::{ClusterId, DataProvider, SampleIndex};
use std::collections::{BTreeSet, HashMap};
#[cfg(feature = "native")]
use std::path::Path;

/// Exclusive label holding each unit's origin (`Auto[ks4]`, `Sorrel[Manual]`).
const ORIGIN_KEY: &str = "origin";

/// Field listing commands the document cannot express. SpikeInterface
/// ignores unknown keys; `sorrel.read_curation` refuses the document.
const UNREPRESENTABLE_KEY: &str = "sorrel_unrepresentable";

/// Write `curation.json` describing `session` to `path` (atomically).
#[cfg(feature = "native")]
pub fn write_curation_json<P, F>(session: &Session<P>, path: &Path, label_str: F) -> Result<()>
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    anyhow::ensure!(
        session.provider.generative().is_none(),
        "Janus bundles are read-only"
    );
    let doc = curation_document(session, label_str);
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&doc)?)
        .with_context(|| format!("write {}", tmp.display()))?;
    sorrel_io::fsutil::replace_file(&tmp, path)
}

/// The in-memory document; split out so tests and `serve` can inspect it.
pub fn curation_document<P, F>(session: &Session<P>, label_str: F) -> Value
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    build(session, label_str, &session.applied_commands(), false)
}

/// The document for a session whose artifacts were just rewritten (a sealed
/// save): labels only, with one unit per cluster that still has spikes.
pub fn curation_document_sealed<P, F>(session: &Session<P>, label_str: F) -> Value
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    build(session, label_str, &[], true)
}

fn build<P, F>(
    session: &Session<P>,
    label_str: F,
    history: &[CurationCommand],
    sealed: bool,
) -> Value
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    let p = &session.provider;
    let uid = |c: ClusterId| p.unit_id_json(c);
    let mut cmds = Vec::new();
    flatten(history, &mut cmds);
    let structural = cmds.iter().any(|c| {
        matches!(
            c,
            CurationCommand::Merge { .. } | CurationCommand::Split { .. }
        )
    });

    if !structural {
        // Labels only: either a sealed save (only live clusters) or a
        // history that never touched spike membership (the provider's units).
        let n_units = if sealed {
            session.n_clusters()
        } else {
            p.n_clusters()
        };
        let units = (0..n_units)
            .map(ClusterId)
            .filter(|&c| !sealed || !session.spike_times(c).is_empty())
            .map(|c| (uid(c), c));
        let (defs, labels) = labels_document(session, &label_str, units.clone());
        let mut doc = json!({
            "format_version": "2",
            "unit_ids": units.map(|(id, _)| id).collect::<Vec<_>>(),
            "label_definitions": defs,
            "manual_labels": labels,
            "merges": [],
            "splits": [],
            "removed": [],
        });
        let bad: Vec<String> = cmds.iter().copied().filter_map(unrepresentable).collect();
        if !bad.is_empty() {
            doc[UNREPRESENTABLE_KEY] = json!(bad);
        }
        return doc;
    }

    structural_document(session, &label_str, &cmds, &uid)
}

/// The list form: packed structural steps, then one labels-only step.
fn structural_document<P, F, U>(
    session: &Session<P>,
    label_str: &F,
    cmds: &[&CurationCommand],
    uid: &U,
) -> Value
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
    U: Fn(ClusterId) -> Value,
{
    let p = &session.provider;
    // Sorrel cluster -> the unit id SpikeInterface currently has for it.
    // Merged-away sources leave the map; a split parent is remapped to the
    // spikes left behind.
    let mut si_of: HashMap<ClusterId, Value> = (0..p.n_clusters())
        .map(|c| (ClusterId(c), uid(ClusterId(c))))
        .collect();
    // The live clusters in SpikeInterface's unit-id order: a merge keeps its
    // target's place, a split replaces the parent with its parts at the end
    // (`_get_ids_after_splitting`).
    let mut order: Vec<ClusterId> = (0..p.n_clusters()).map(ClusterId).collect();
    // Every id the history allocates, so a remainder never reuses an id.
    let mut next_free = session.n_clusters();
    let mut steps: Vec<Step> = Vec::new();
    let mut cur: Option<Step> = None;
    let mut bad: Vec<String> = split_tie_error(session, cmds).into_iter().collect();

    for &cmd in cmds {
        let op = match cmd {
            CurationCommand::Merge { sources, target } => {
                let mut live: Vec<ClusterId> = Vec::new();
                for &s in sources.iter().filter(|s| *s != target) {
                    if !live.contains(&s) && si_of.contains_key(&s) {
                        live.push(s);
                    }
                }
                if live.is_empty() {
                    // Every source is already empty: membership does not move.
                    continue;
                }
                match si_of.get(target).cloned() {
                    Some(target_si) => {
                        let group: Vec<Value> = live
                            .iter()
                            .map(|s| si_of[s].clone())
                            .chain([target_si.clone()])
                            .collect();
                        Op::Merge {
                            group,
                            new: target_si,
                            sources: live,
                            target: None,
                        }
                    }
                    // An earlier merge emptied the target. SpikeInterface
                    // accepts a merge into a new unit id (it appends the new
                    // unit); a single source has nothing to merge with, so the
                    // target just takes over that unit's id and no step is
                    // emitted.
                    None => {
                        if live.len() == 1 {
                            let from = live[0];
                            let id = si_of.remove(&from).expect("a live source");
                            si_of.insert(*target, id);
                            if let Some(i) = order.iter().position(|c| *c == from) {
                                order[i] = *target;
                            }
                            continue;
                        }
                        let new = uid(*target);
                        // A source may carry the id (after a re-key); SI then
                        // keeps it in place. Any other holder is a clash.
                        if si_of.iter().any(|(c, v)| *v == new && !live.contains(c)) {
                            bad.push(format!(
                                "{}: its target's unit id is still in use in SpikeInterface",
                                describe_command(cmd)
                            ));
                            continue;
                        }
                        Op::Merge {
                            group: live.iter().map(|s| si_of[s].clone()).collect(),
                            new,
                            sources: live,
                            target: Some(*target),
                        }
                    }
                }
            }
            CurationCommand::Split {
                cluster,
                spike_idx,
                new_cluster,
                ..
            } => {
                let Some(unit) = si_of.get(cluster).cloned() else {
                    bad.push(format!(
                        "{}: an earlier command removed the unit it splits",
                        describe_command(cmd)
                    ));
                    continue;
                };
                let child = uid(*new_cluster);
                let rest = uid(ClusterId(next_free));
                next_free += 1;
                let used = |id: &Value| si_of.values().any(|v| v == id);
                if used(&child) || used(&rest) {
                    bad.push(format!(
                        "{}: no free SpikeInterface unit id for the new unit",
                        describe_command(cmd)
                    ));
                    continue;
                }
                Op::Split {
                    unit,
                    indices: spike_idx.clone(),
                    new: vec![child.clone(), rest],
                    cluster: *cluster,
                    child: *new_cluster,
                }
            }
            CurationCommand::AddSpikes(_) => {
                bad.push(unrepresentable(cmd).expect("AddSpikes has no curation slot"));
                continue;
            }
            _ => continue,
        };

        // A step applies as one curation: its commands must touch disjoint
        // units, or `apply_curation` would merge/split a unit an earlier
        // command in the same step already consumed or created.
        let touches = op.touches();
        let conflict = cur.as_ref().is_some_and(|s| {
            touches
                .iter()
                .any(|t| s.sealed.iter().any(|done| done == t))
        });
        if cur.is_none() || conflict {
            steps.extend(cur.take());
            cur = Some(Step {
                unit_ids: order.iter().map(|c| si_of[c].clone()).collect(),
                ..Step::default()
            });
        }
        // The step's ids are captured above; record the command, then move
        // the state so later commands and steps see it.
        let step = cur.as_mut().expect("a step was started");
        match &op {
            Op::Merge { group, new, .. } => step
                .merges
                .push(json!({ "unit_ids": group, "new_unit_id": new })),
            Op::Split {
                unit, indices, new, ..
            } => step.splits.push(json!({
                "unit_id": unit,
                "mode": "indices",
                "indices": [indices],
                "new_unit_ids": new,
            })),
        }
        step.sealed.extend(op_seals(&op));
        op.apply(&mut si_of, &mut order);
    }
    steps.extend(cur.take());

    let (defs, labels) = labels_document(
        session,
        label_str,
        order.iter().map(|c| (si_of[c].clone(), *c)),
    );
    let mut docs: Vec<Value> = steps
        .into_iter()
        .map(|s| step_json(s.unit_ids, &s.merges, &s.splits, &defs, Vec::new()))
        .collect();
    let mut last = step_json(
        order.iter().map(|c| si_of[c].clone()).collect(),
        &[],
        &[],
        &defs,
        labels,
    );
    if !bad.is_empty() {
        last[UNREPRESENTABLE_KEY] = json!(bad);
    }
    docs.push(last);
    Value::Array(docs)
}

/// Detect the first split whose membership depends on the input vector's tie
/// order, which the provider's per-unit trains do not retain. Replay just
/// the touched trains, keeping each row's original slot as Sorrel's tie key.
fn split_tie_error<P: DataProvider>(
    session: &Session<P>,
    cmds: &[&CurationCommand],
) -> Option<String> {
    let last = cmds
        .iter()
        .rposition(|cmd| matches!(cmd, CurationCommand::Split { .. }))?;
    let cmds = &cmds[..=last];
    if !cmds
        .iter()
        .any(|cmd| matches!(cmd, CurationCommand::Merge { .. }))
        || cmds
            .iter()
            .any(|cmd| matches!(cmd, CurationCommand::AddSpikes(_)))
        || !session
            .cluster_index()
            .all_spike_times()
            .windows(2)
            .any(|w| w[0] == w[1])
    {
        return None;
    }

    let initial = |c| {
        session
            .provider
            .spike_times(c)
            .iter()
            .copied()
            .map(|t| (t, c))
            .collect()
    };
    let mut trains: HashMap<ClusterId, Vec<(SampleIndex, ClusterId)>> = HashMap::new();
    for (pos, &cmd) in cmds.iter().enumerate() {
        match cmd {
            CurationCommand::Merge { sources, target } => {
                let mut train = trains.remove(target).unwrap_or_else(|| initial(*target));
                for &source in sources.iter().filter(|s| *s != target) {
                    train.extend(
                        trains
                            .insert(source, Vec::new())
                            .unwrap_or_else(|| initial(source)),
                    );
                }
                train.sort_unstable();
                trains.insert(*target, train);
            }
            CurationCommand::Split {
                cluster,
                spike_idx,
                new_cluster,
                ..
            } => {
                let train = trains.entry(*cluster).or_insert_with(|| initial(*cluster));
                let mut selected = spike_idx.clone();
                selected.sort_unstable();
                selected.dedup();
                let mut offset = 0;
                let mut pending = selected.as_slice();
                for block in train.chunk_by(|a, b| a.0 == b.0) {
                    let end = offset + block.len();
                    let count = pending.iter().take_while(|&&i| (i as usize) < end).count();
                    // Same-origin rows retain their relative order in both
                    // systems; a whole selected block is also independent
                    // of how the original units were interleaved.
                    if count > 0 && count < block.len() && block.first() != block.last() {
                        let (SampleIndex(sample), _) = block[0];
                        return Some(format!(
                            "{}: equal-frame spikes from different original units at sample {sample} may have a different row order in SpikeInterface",
                            describe_command(cmd),
                        ));
                    }
                    offset = end;
                    pending = &pending[count..];
                    if pending.is_empty() {
                        break;
                    }
                }
                if pos == last {
                    break;
                }
                let mut i = 0;
                let mut selected = selected.into_iter().peekable();
                let child = train
                    .extract_if(.., |_| {
                        let moved = selected.next_if_eq(&i).is_some();
                        i += 1;
                        moved
                    })
                    .collect();
                trains.insert(*new_cluster, child);
            }
            _ => {}
        }
    }
    None
}

/// One packed structural step.
#[derive(Default)]
struct Step {
    unit_ids: Vec<Value>,
    merges: Vec<Value>,
    splits: Vec<Value>,
    /// Ids an earlier command in this step consumed or created.
    sealed: Vec<Value>,
}

/// One structural command, resolved against the ids before it applies.
enum Op {
    Merge {
        group: Vec<Value>,
        new: Value,
        sources: Vec<ClusterId>,
        /// The sorrel target when SpikeInterface no longer has it: the merge
        /// creates a new unit, appended at the end of the list.
        target: Option<ClusterId>,
    },
    Split {
        unit: Value,
        indices: Vec<u32>,
        new: Vec<Value>,
        cluster: ClusterId,
        child: ClusterId,
    },
}

impl Op {
    /// Every unit id the command names.
    fn touches(&self) -> Vec<Value> {
        match self {
            Self::Merge { group, new, .. } => {
                let mut ids = group.clone();
                if !ids.contains(new) {
                    ids.push(new.clone());
                }
                ids
            }
            Self::Split { unit, .. } => vec![unit.clone()],
        }
    }

    /// Move the mapped ids the way `apply_curation` moves the unit list.
    fn apply(self, si_of: &mut HashMap<ClusterId, Value>, order: &mut Vec<ClusterId>) {
        match self {
            Self::Merge {
                sources,
                new,
                target,
                ..
            } => {
                // SI keeps a new id a source already holds in that source's
                // place, and appends any other (`_get_ids_after_merging`).
                let kept = sources.iter().find(|s| si_of[*s] == new).copied();
                for s in &sources {
                    si_of.remove(s);
                }
                if let (Some(t), Some(k)) = (target, kept) {
                    let i = order.iter().position(|c| *c == k).expect("a live source");
                    order[i] = t;
                }
                order.retain(|c| !sources.contains(c));
                if let Some(t) = target {
                    si_of.insert(t, new);
                    if kept.is_none() {
                        order.push(t);
                    }
                }
            }
            Self::Split {
                cluster,
                child,
                new,
                ..
            } => {
                si_of.insert(child, new[0].clone());
                si_of.insert(cluster, new[1].clone());
                order.retain(|c| *c != cluster);
                order.push(child);
                order.push(cluster);
            }
        }
    }
}

/// The ids an op creates or consumes; later commands in the same step may not
/// touch them.
fn op_seals(op: &Op) -> Vec<Value> {
    match op {
        Op::Merge { group, new, .. } => std::iter::once(new.clone()).chain(group.clone()).collect(),
        Op::Split { unit, new, .. } => std::iter::once(unit.clone()).chain(new.clone()).collect(),
    }
}

fn step_json(
    unit_ids: Vec<Value>,
    merges: &[Value],
    splits: &[Value],
    defs: &Value,
    manual_labels: Vec<Value>,
) -> Value {
    json!({
        "format_version": "2",
        "unit_ids": unit_ids,
        "label_definitions": defs,
        "manual_labels": manual_labels,
        "merges": merges,
        "splits": splits,
        "removed": [],
    })
}

/// Commands with no SpikeInterface curation slot.
fn unrepresentable(cmd: &CurationCommand) -> Option<String> {
    match cmd {
        CurationCommand::AddSpikes(_) => Some(format!(
            "{}: SpikeInterface curation documents cannot add spikes",
            describe_command(cmd)
        )),
        _ => None,
    }
}

/// Flatten batches in apply order: the document replays them in the order
/// sorrel did.
fn flatten<'a>(history: &'a [CurationCommand], out: &mut Vec<&'a CurationCommand>) {
    for cmd in history {
        match cmd {
            CurationCommand::Batch { children } => flatten(children, out),
            other => out.push(other),
        }
    }
}

/// Label definitions plus one `manual_labels` entry per `(unit id, cluster)`.
fn labels_document<P, F>(
    session: &Session<P>,
    label_str: &F,
    units: impl Iterator<Item = (Value, ClusterId)>,
) -> (Value, Vec<Value>)
where
    P: DataProvider,
    F: Fn(&P::Label) -> &'static str,
{
    let mut tag_options = BTreeSet::new();
    // Every unit has exactly one origin; SpikeInterface needs each used value
    // listed and at least two options.
    let mut origin_options = BTreeSet::from([
        UnitOrigin::Auto.label(session.sorter()),
        UnitOrigin::Sorrel(Method::Manual).label(session.sorter()),
    ]);
    let manual_labels: Vec<Value> = units
        .filter_map(|(id, c)| {
            let mut sets = serde_json::Map::new();
            let origin = session.origin_label(c);
            origin_options.insert(origin.clone());
            sets.insert(ORIGIN_KEY.into(), json!([origin]));
            if let Some(s) = session.label(c).map(|l| label_str(&l)) {
                if !s.is_empty() && s != "unsorted" {
                    sets.insert(QUALITY_KEY.into(), json!([s]));
                }
            }
            let tags = session.tags(c);
            if !tags.is_empty() {
                tag_options.extend(tags.iter().cloned());
                sets.insert(TAGS_KEY.into(), json!(tags));
            }
            (!sets.is_empty()).then(|| json!({ "unit_id": id, "labels": sets }))
        })
        .collect();
    let mut label_definitions = json!({
        QUALITY_KEY: { "label_options": ["good", "mua", "noise"], "exclusive": true },
        ORIGIN_KEY: { "label_options": origin_options, "exclusive": true },
    });
    // SpikeInterface needs every used value listed and at least two options.
    if !tag_options.is_empty() {
        tag_options.insert("src:sorrel".into());
        tag_options.insert("src:human".into());
        label_definitions[TAGS_KEY] = json!({ "label_options": tag_options, "exclusive": false });
    }
    (label_definitions, manual_labels)
}

/// The commands that replay an imported curation document onto `session`:
/// relabels and retags first (deltas only, so re-importing is a no-op),
/// then one merge per group into its lowest cluster id. Labelling before
/// merging matches `apply_curation`, and the auto pipeline gives every
/// member of a merge group the same label and tags.
///
/// `current` maps a cluster to its present label string (`"good"`, ...).
/// Unknown unit ids, invalid tags and units in two merge groups are errors:
/// a partially applied import would be worse than none.
/// Exact-first resolver mapping curation unit IDs to provider cluster slots,
/// falling back to `provider.unit_id(c)` when exact display text does not match.
#[cfg(feature = "native")]
pub(crate) struct UnitIdResolver {
    by_text: std::collections::HashMap<String, sorrel_io::ClusterId>,
    by_num: std::collections::HashMap<u32, sorrel_io::ClusterId>,
}

#[cfg(feature = "native")]
impl UnitIdResolver {
    pub(crate) fn new<P: DataProvider>(provider: &P) -> Self {
        let clusters = (0..provider.n_clusters()).map(sorrel_io::ClusterId);
        let by_text = clusters
            .clone()
            .filter_map(|c| {
                Some((
                    sorrel_io::curation_json::unit_id_text(&provider.unit_id_json(c))?,
                    c,
                ))
            })
            .collect();
        let by_num = clusters.map(|c| (provider.unit_id(c), c)).collect();
        Self { by_text, by_num }
    }

    pub(crate) fn resolve(&self, uid: &str) -> Option<sorrel_io::ClusterId> {
        self.by_text
            .get(uid)
            .or_else(|| self.by_num.get(&uid.parse().ok()?))
            .copied()
    }
}

#[cfg(feature = "native")]
pub fn import_commands<P: DataProvider>(
    session: &Session<P>,
    doc: &sorrel_io::CurationImport,
    current: impl Fn(sorrel_io::ClusterId) -> &'static str,
) -> Result<Vec<CurationCommand>> {
    use crate::rules::label_op;
    use anyhow::bail;
    use sorrel_io::kilosort::valid_tag;
    use std::collections::HashSet;

    let p = &session.provider;
    let resolver = UnitIdResolver::new(p);
    let cluster = |uid: &str| {
        resolver
            .resolve(uid)
            .with_context(|| format!("unit id {uid} is not in this dataset"))
    };
    let mut merges = Vec::new();
    let mut seen = HashSet::new();
    let mut revived_targets = HashSet::new();
    let mut empty_merge_sources = HashSet::new();
    for group in &doc.merges {
        let mut members = group
            .iter()
            .map(|u| cluster(u))
            .collect::<Result<Vec<_>>>()?;
        members.sort_unstable();
        members.dedup();
        if let Some(dup) = members.iter().find(|c| !seen.insert(**c)) {
            bail!("cluster {} appears in more than one merge group", dup.0);
        }
        if let Some((&target, sources)) = members.split_first() {
            // Already merged sources have nothing left to move, including tags.
            let mut live_sources = Vec::new();
            for &s in sources {
                if session.spike_times(s).is_empty() {
                    empty_merge_sources.insert(s);
                } else {
                    live_sources.push(s);
                }
            }
            if !live_sources.is_empty() {
                if session.spike_times(target).is_empty() {
                    revived_targets.insert(target);
                }
                merges.push(CurationCommand::Merge {
                    sources: live_sources,
                    target,
                });
            }
        }
    }
    let mut out = Vec::new();
    for (uid, quality, tags) in &doc.labels {
        let c = cluster(uid)?;
        if let Some(bad) = tags.iter().find(|t| !valid_tag(t)) {
            bail!("unit {uid}: invalid tag {bad:?} (empty, or contains a comma/tab/newline)");
        }
        // Preserve metadata for provider-declared zero-spike units, not merged-away sources.
        if session.spike_times(c).is_empty()
            && !revived_targets.contains(&c)
            && (empty_merge_sources.contains(&c) || !p.spike_times(c).is_empty())
        {
            continue;
        }
        if let Some(q) = quality {
            let op = label_op(q.as_str())?;
            if label_op(current(c))? != op {
                out.push(CurationCommand::Relabel { cluster: c, op });
            }
        }
        // Session markers are not review state: ignore them when comparing
        // (re-import stays a no-op), never take them from the file, and keep
        // the unit's own on retag.
        let is_marker = |t: &String| {
            matches!(
                t.as_str(),
                TAG_TUNED | TAG_SPLIT | sorrel_io::kilosort::TAG_EXTERNAL
            )
        };
        let current: Vec<&String> = session.tags(c).iter().filter(|t| !is_marker(t)).collect();
        let wanted: Vec<&String> = tags.iter().filter(|t| !is_marker(t)).collect();
        if current != wanted {
            let mut merged: Vec<String> = wanted.into_iter().cloned().collect();
            merged.extend(session.tags(c).iter().filter(|t| is_marker(t)).cloned());
            out.push(CurationCommand::Tag {
                cluster: c,
                tags: merged,
            });
        }
    }
    out.extend(merges);
    Ok(out)
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;
    use crate::command::PhyLabelOp;
    use crate::journal::Journal;
    use crate::session::ApplyPhyLabel;
    use serde_json::json;
    use sorrel_io::{SampleIndex, TraceSamples, TraceSlice};

    /// Four clusters with enough spikes to split twice.
    struct Mock {
        spikes: Vec<Vec<SampleIndex>>,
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

    impl DataProvider for Mock {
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
            vec![MockLabel::Unsorted; self.spikes.len()]
        }
    }

    impl ApplyPhyLabel for Mock {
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

    fn fresh_session() -> (Session<Mock>, tempfile::TempDir) {
        let provider = Mock {
            spikes: vec![
                vec![
                    SampleIndex(10),
                    SampleIndex(30),
                    SampleIndex(150),
                    SampleIndex(200),
                ],
                vec![SampleIndex(20)],
                vec![SampleIndex(100)],
                vec![SampleIndex(40)],
            ],
        };
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open(&dir.path().join("s.journal")).unwrap();
        (Session::new(provider, journal), dir)
    }

    /// `n` clusters with one spike each, in time order.
    fn session_with(n: u32) -> (Session<Mock>, tempfile::TempDir) {
        let provider = Mock {
            spikes: (0..n)
                .map(|c| vec![SampleIndex(u64::from(c) * 10)])
                .collect(),
        };
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open(&dir.path().join("s.journal")).unwrap();
        (Session::new(provider, journal), dir)
    }

    fn merge(sources: &[u32], target: u32) -> CurationCommand {
        CurationCommand::Merge {
            sources: sources.iter().copied().map(ClusterId).collect(),
            target: ClusterId(target),
        }
    }

    fn split(cluster: u32, idx: u32) -> CurationCommand {
        CurationCommand::Split {
            cluster: ClusterId(cluster),
            spike_idx: vec![idx],
            new_cluster: ClusterId(u32::MAX),
            by: Method::Manual,
        }
    }

    fn steps(doc: &Value) -> &Vec<Value> {
        doc.as_array()
            .expect("a history with merges/splits is a list")
    }

    #[test]
    fn sealed_document_omits_emptied_clusters() {
        let (mut s, _d) = session_with(3);
        s.dispatch(merge(&[1], 0)).unwrap();

        let doc = curation_document_sealed(&s, label_str);
        assert_eq!(doc["unit_ids"], json!([0, 2]));
        let labeled_ids: Vec<_> = doc["manual_labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|unit| unit["unit_id"].clone())
            .collect();
        assert_eq!(labeled_ids, vec![json!(0), json!(2)]);
    }

    #[test]
    fn import_merge_does_not_copy_tags_from_already_empty_sources() {
        let (mut s, _d) = session_with(4);
        let empty = ClusterId(1);
        let target = ClusterId(0);
        s.dispatch(CurationCommand::Tag {
            cluster: empty,
            tags: vec!["review:split".into()],
        })
        .unwrap();
        s.dispatch(merge(&[1], 3)).unwrap();
        assert!(s.spike_times(empty).is_empty());
        assert!(s.tags(empty).iter().any(|t| t == "review:split"));
        let doc = sorrel_io::CurationImport {
            labels: vec![("1".into(), None, vec![])],
            merges: vec![vec!["0".into(), "1".into(), "2".into()]],
        };

        for command in import_commands(&s, &doc, |c| label_str(&s.label(c).unwrap())).unwrap() {
            s.dispatch(command).unwrap();
        }
        assert_eq!(s.spike_times(target), &[SampleIndex(0), SampleIndex(20)]);
        assert!(!s.tags(target).iter().any(|t| t == "review:split"));
    }

    #[test]
    fn import_labels_and_tags_an_empty_merge_target_before_reviving_it() {
        let (mut s, _d) = session_with(3);
        let target = ClusterId(1);
        s.dispatch(merge(&[1], 0)).unwrap();
        assert!(s.spike_times(target).is_empty());
        let doc = sorrel_io::CurationImport {
            labels: vec![(
                "1".into(),
                Some(sorrel_io::kilosort::PhyLabel::Good),
                vec!["review:merge".into()],
            )],
            merges: vec![vec!["1".into(), "2".into()]],
        };

        let commands = import_commands(&s, &doc, |c| label_str(&s.label(c).unwrap())).unwrap();
        assert!(matches!(
            commands.as_slice(),
            [
                CurationCommand::Relabel {
                    cluster: ClusterId(1),
                    op: PhyLabelOp::SetGood
                },
                CurationCommand::Tag {
                    cluster: ClusterId(1),
                    ..
                },
                CurationCommand::Merge {
                    target: ClusterId(1),
                    ..
                },
            ]
        ));
        for command in commands {
            s.dispatch(command).unwrap();
        }
        assert_eq!(s.spike_times(target), &[SampleIndex(20)]);
        assert_eq!(s.label(target), Some(MockLabel::Good));
        assert!(s.tags(target).iter().any(|t| t == "review:merge"));
    }

    #[test]
    fn labels_only_import_preserves_metadata_for_provider_empty_units() {
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open(&dir.path().join("s.journal")).unwrap();
        let provider = Mock {
            spikes: vec![vec![SampleIndex(10)], vec![], vec![SampleIndex(20)]],
        };
        let mut s = Session::new(provider, journal);
        s.dispatch(merge(&[2], 0)).unwrap();
        let mut doc = sorrel_io::CurationImport {
            labels: [1, 2]
                .map(|id| {
                    (
                        id.to_string(),
                        Some(sorrel_io::kilosort::PhyLabel::Good),
                        vec!["agree".into()],
                    )
                })
                .to_vec(),
            merges: vec![vec!["0".into(), "1".into(), "2".into()]],
        };
        let current = |c| label_str(&s.label(c).unwrap());
        assert!(import_commands(&s, &doc, current).unwrap().is_empty());
        doc.merges.clear();

        let commands = import_commands(&s, &doc, current).unwrap();
        assert_eq!(commands.len(), 2);
        for command in commands {
            s.dispatch(command).unwrap();
        }
        assert!(s.spike_times(ClusterId(1)).is_empty());
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Good));
        assert_eq!(s.tags(ClusterId(1)), ["agree"]);
    }

    #[test]
    fn merges_only_history_is_one_structural_step() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(1),
        })
        .unwrap();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(3)],
            target: ClusterId(2),
        })
        .unwrap();
        let doc = curation_document(&s, label_str);
        let steps = steps(&doc);
        assert_eq!(steps.len(), 2, "one merge step + one label step");
        assert_eq!(steps[0]["unit_ids"], json!([0, 1, 2, 3]));
        assert_eq!(steps[0]["merges"][0]["unit_ids"], json!([0, 1]));
        assert_eq!(steps[0]["merges"][0]["new_unit_id"], 1);
        assert_eq!(steps[0]["merges"][1]["unit_ids"], json!([3, 2]));
        assert_eq!(steps[0]["merges"][1]["new_unit_id"], 2);
        assert_eq!(steps[0]["splits"], json!([]));
        assert!(steps[0]["label_definitions"].is_object());
        assert_eq!(steps[0]["manual_labels"], json!([]));
        // Sources leave the unit list; targets keep their ids.
        assert_eq!(steps[1]["unit_ids"], json!([1, 2]));
        assert_eq!(steps[1]["manual_labels"][0]["unit_id"], 1);
    }

    #[test]
    fn merge_into_an_emptied_target_recreates_its_id_at_the_end() {
        let (mut s, _d) = session_with(4);
        s.dispatch(merge(&[1], 0)).unwrap();
        // Unit 1 is gone from SpikeInterface; the second merge recreates it.
        s.dispatch(merge(&[2, 3], 1)).unwrap();
        let doc = curation_document(&s, label_str);
        let steps = steps(&doc);
        assert_eq!(steps.len(), 3, "one step per merge + the label step");
        assert_eq!(steps[0]["unit_ids"], json!([0, 1, 2, 3]));
        assert_eq!(
            steps[0]["merges"],
            json!([{ "unit_ids": [1, 0], "new_unit_id": 0 }])
        );
        // The new unit id 1 is not in the step's unit list, so it is appended.
        assert_eq!(steps[1]["unit_ids"], json!([0, 2, 3]));
        assert_eq!(
            steps[1]["merges"],
            json!([{ "unit_ids": [2, 3], "new_unit_id": 1 }])
        );
        assert_eq!(steps[2]["unit_ids"], json!([0, 1]));
        assert!(steps[2].get(UNREPRESENTABLE_KEY).is_none());
    }

    #[test]
    fn merge_of_one_source_into_an_emptied_target_only_rekeys() {
        let (mut s, _d) = session_with(4);
        s.dispatch(merge(&[1], 0)).unwrap();
        // Nothing to merge with: cluster 2's unit keeps its id, renamed to 1.
        s.dispatch(merge(&[2], 1)).unwrap();
        let doc = curation_document(&s, label_str);
        let steps = steps(&doc);
        assert_eq!(steps.len(), 2, "a re-key emits no structural step");
        assert_eq!(
            steps[0]["merges"],
            json!([{ "unit_ids": [1, 0], "new_unit_id": 0 }])
        );
        assert_eq!(steps[1]["unit_ids"], json!([0, 2, 3]));
        assert!(steps[1].get(UNREPRESENTABLE_KEY).is_none());
    }

    #[test]
    fn rekeyed_ids_chain_and_merge_back_in_place() {
        // 1 -> 0, then 2 re-keys onto 1 (cluster 1 holds SI id 2), then
        // 3 re-keys onto 2: no SI step for either.
        let (mut s, _d) = session_with(5);
        s.dispatch(merge(&[1], 0)).unwrap();
        s.dispatch(merge(&[2], 1)).unwrap();
        s.dispatch(merge(&[3], 2)).unwrap();
        let doc = curation_document(&s, label_str);
        let chained = steps(&doc);
        assert_eq!(chained.len(), 2);
        assert_eq!(chained[1]["unit_ids"], json!([0, 2, 3, 4]));
        assert!(chained[1].get(UNREPRESENTABLE_KEY).is_none());

        // Merging into emptied 2 from cluster 1, which carries SI id 2: SI
        // takes the group's own id and keeps it in place.
        let (mut s, _d) = session_with(5);
        s.dispatch(merge(&[1], 0)).unwrap();
        s.dispatch(merge(&[2], 1)).unwrap();
        s.dispatch(merge(&[1, 3], 2)).unwrap();
        let doc = curation_document(&s, label_str);
        let merged = steps(&doc);
        // The re-key leaves SI untouched, so both merges share step 0.
        assert_eq!(merged.len(), 2);
        assert_eq!(
            merged[0]["merges"],
            json!([
                { "unit_ids": [1, 0], "new_unit_id": 0 },
                { "unit_ids": [2, 3], "new_unit_id": 2 }
            ])
        );
        assert_eq!(merged[1]["unit_ids"], json!([0, 2, 4]));
        assert!(merged[1].get(UNREPRESENTABLE_KEY).is_none());
    }

    #[test]
    fn two_splits_of_one_unit_are_separate_steps_with_fresh_ids() {
        let (mut s, _d) = fresh_session();
        s.dispatch(split(0, 0)).unwrap();
        // The child is 4; label it, so the final step must carry it.
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(4),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(split(0, 0)).unwrap();
        let doc = curation_document(&s, label_str);
        let steps = steps(&doc);
        assert_eq!(steps.len(), 3, "one step per split + the label step");
        // Split 1: child 4, remainder past every id the history allocates (6).
        assert_eq!(steps[0]["unit_ids"], json!([0, 1, 2, 3]));
        assert_eq!(steps[0]["splits"][0]["unit_id"], 0);
        assert_eq!(steps[0]["splits"][0]["indices"], json!([[0]]));
        assert_eq!(steps[0]["splits"][0]["new_unit_ids"], json!([4, 6]));
        // Split 2: the same sorrel cluster, now unit 6 in SpikeInterface.
        assert_eq!(steps[1]["unit_ids"], json!([1, 2, 3, 4, 6]));
        assert_eq!(steps[1]["splits"][0]["unit_id"], 6);
        assert_eq!(steps[1]["splits"][0]["new_unit_ids"], json!([5, 7]));
        // The label travels under the child's final id.
        let entry = steps[2]["manual_labels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["unit_id"] == 4)
            .expect("child labelled");
        assert_eq!(entry["labels"]["quality"], json!(["good"]));
        assert_eq!(entry["labels"]["origin"], json!(["Sorrel[Manual]"]));
        assert_eq!(steps[2]["unit_ids"], json!([1, 2, 3, 4, 5, 7]));
    }

    #[test]
    fn split_of_a_merge_target_opens_a_new_step() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(1),
        })
        .unwrap();
        s.dispatch(split(1, 0)).unwrap();
        let doc = curation_document(&s, label_str);
        let steps = steps(&doc);
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0]["merges"][0]["unit_ids"], json!([0, 1]));
        assert_eq!(steps[1]["unit_ids"], json!([1, 2, 3]));
        assert_eq!(steps[1]["splits"][0]["unit_id"], 1);
        assert_eq!(steps[1]["splits"][0]["new_unit_ids"], json!([4, 5]));
        assert_eq!(steps[2]["unit_ids"], json!([2, 3, 4, 5]));
    }

    #[test]
    fn split_export_rejects_separating_equal_frame_rows_from_different_units() {
        let provider = Mock {
            spikes: vec![
                vec![SampleIndex(100)],
                vec![SampleIndex(100), SampleIndex(200), SampleIndex(200)],
            ],
        };
        let mut s = Session::new(provider, Journal::in_memory(0, 2));
        s.dispatch(merge(&[0], 1)).unwrap();
        s.dispatch(split(1, 0)).unwrap();
        let doc = curation_document(&s, label_str);
        let reason = steps(&doc).last().unwrap()[UNREPRESENTABLE_KEY][0]
            .as_str()
            .unwrap();
        assert!(reason.contains("different original units at sample 100"));

        s.dispatch(CurationCommand::Undo).unwrap();
        s.dispatch(split(1, 2)).unwrap();
        let doc = curation_document(&s, label_str);
        assert!(steps(&doc)
            .last()
            .unwrap()
            .get(UNREPRESENTABLE_KEY)
            .is_none());
    }

    #[test]
    fn labels_only_history_stays_a_single_dict() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(2),
            op: PhyLabelOp::SetNoise,
        })
        .unwrap();
        s.dispatch(CurationCommand::Tag {
            cluster: ClusterId(2),
            tags: vec!["review:low-conf".into()],
        })
        .unwrap();
        let doc = curation_document(&s, label_str);
        assert!(doc.is_object(), "labels-only stays one Curation dict");
        assert_eq!(doc["unit_ids"], json!([0, 1, 2, 3]));
        assert_eq!(doc["merges"], json!([]));
        assert_eq!(doc["splits"], json!([]));
        assert_eq!(
            doc["manual_labels"][2]["labels"]["quality"],
            json!(["noise"])
        );
        assert_eq!(
            doc["manual_labels"][2]["labels"]["tags"],
            json!(["review:low-conf"])
        );
    }
}
