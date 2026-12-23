//! Read-only v3 history analysis. Node order is append order, not timestamp
//! order. Head moves and seals carry neither an actor nor a clock reading.

use crate::journal::{record_hash, HEADER_SIZE};
use crate::proposals::{self, Outcome, Source};
use crate::{Actor, CurationCommand as Cmd, Journal, Method, Record, Session};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sorrel_io::kilosort::{PhyLabel, ROOT_DIR, ROOT_MANIFEST};
use sorrel_io::{ClusterId, DataProvider};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const DEFAULT_IDLE_CAP_MS: u64 = 180_000;
pub const SENSITIVITY_CAPS_MS: [u64; 6] = [30_000, 60_000, 120_000, 180_000, 300_000, 600_000];

#[derive(Debug, Default, Serialize)]
pub struct Timing {
    pub node_count: usize,
    pub active_ms: u64,
    pub clock_skew_events: usize,
    /// Sum of nonnegative gaps, without an idle cap.
    pub uncapped_ms: u64,
    /// Idle cap (ms) -> active time (ms).
    pub sensitivity_ms: BTreeMap<u64, u64>,
    #[serde(skip)]
    previous: Option<u64>,
}

impl Timing {
    fn new() -> Self {
        Self {
            sensitivity_ms: SENSITIVITY_CAPS_MS.map(|cap| (cap, 0)).into(),
            ..Self::default()
        }
    }

    fn observe(&mut self, ts: u64, cap: u64) -> Result<u64> {
        self.node_count += 1;
        let Some(last) = self.previous.replace(ts) else {
            return Ok(0);
        };
        self.clock_skew_events += usize::from(ts < last);
        let gap = ts.saturating_sub(last);
        self.uncapped_ms = self
            .uncapped_ms
            .checked_add(gap)
            .context("journal duration overflow")?;
        self.active_ms += gap.min(cap);
        for (&limit, total) in &mut self.sensitivity_ms {
            *total += gap.min(limit);
        }
        Ok(gap.min(cap))
    }
}

#[derive(Debug, Default, Serialize)]
pub struct Work {
    pub edits: usize,
    /// A batch counts once as an edit. Its children count as operations too.
    pub commands: BTreeMap<&'static str, usize>,
    /// Attribute each gap to the actor completing the next edit.
    pub active_ms: u64,
}

fn steps(cmd: &Cmd) -> &[Cmd] {
    match cmd {
        Cmd::Batch { children } => children,
        _ => std::slice::from_ref(cmd),
    }
}

impl Work {
    fn record(&mut self, cmd: &Cmd, ms: u64) {
        self.edits += 1;
        self.active_ms += ms;
        if matches!(cmd, Cmd::Batch { .. }) {
            *self.commands.entry("Batch").or_default() += 1;
        }
        for step in steps(cmd) {
            let name = match step {
                Cmd::Relabel { .. } | Cmd::LabelUnit { .. } => "Label",
                Cmd::Merge { .. } | Cmd::MergeUnits { .. } => "Merge",
                Cmd::Split { .. } | Cmd::SplitUnit { .. } => "Split",
                Cmd::Note { .. } | Cmd::SetNote { .. } => "Note",
                Cmd::Tag { .. } => "Tag",
                Cmd::AddSpikes(_) => "AddSpikes",
                Cmd::ApplyRefitPatch { .. } => "ApplyRefitPatch",
                Cmd::SelectAlternative { .. } => "SelectAlternative",
                Cmd::ResolveDuplicate { .. } => "ResolveDuplicate",
                Cmd::PromoteAbstention { .. } => "PromoteAbstention",
                Cmd::RequestRescueSpike { .. } => "RequestRescueSpike",
                Cmd::RequestDeleteEvent { .. } => "RequestDeleteEvent",
                Cmd::Undo | Cmd::Redo | Cmd::Batch { .. } => unreachable!("validated tree"),
            };
            *self.commands.entry(name).or_default() += 1;
        }
    }
}

#[derive(Debug, Default, Serialize)]
pub struct ActorStats {
    pub full_dag: Work,
    pub active_path: Work,
    pub survival_rate: f64,
    pub curated_root_units: usize,
    pub active_seconds_per_curated_root: Option<f64>,
    #[serde(skip)]
    roots: HashSet<ClusterId>,
}

fn actor_name(actor: &Actor) -> String {
    match actor {
        Actor::Human => "Manual".into(),
        Actor::Algo { name } => format!("Algo:{name}"),
        Actor::Agent { client } => format!("LLM:{client}"),
        Actor::Remote { peer } => format!("Remote:{peer}"),
    }
}

#[derive(Debug, Default, Serialize)]
pub struct InteractionMatrix {
    pub accepted_proposals: usize,
    pub explicit_rejections: usize,
    pub superseded: usize,
    pub pending: usize,
    pub decision_source: &'static str,
    pub active_accepts: usize,
    pub branch_reverts: usize,
    pub negative_feedback_edits: usize,
    pub modified_after_accept_units: usize,
    pub modified_accepts: usize,
    /// Accepted / (accepted + rejected); pending and superseded are not decisions.
    pub acceptance_precision: Option<f64>,
    /// Modified or reverted / journal-observable accepted edits. A head move
    /// has no author; a branch revert is evidence, not proof of human intent.
    pub human_override_rate: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct JournalTelemetrySummary {
    pub idle_cap_ms: u64,
    pub active_path: Timing,
    pub full_dag: Timing,
    pub actors: BTreeMap<String, ActorStats>,
    pub propose_only: InteractionMatrix,
    /// All parent links, head moves and recomputed keys agree with replay.
    /// V3 has no independent stored node hashes; this is not authentication.
    pub chain_valid: bool,
    pub node_count: usize,
    /// Number of leaf tips, including abandoned tips (zero for an empty tree).
    pub branch_count: usize,
    pub head_moves: usize,
    pub head: Option<u64>,
    pub head_hash: String,
    pub journal_hash: String,
    pub sealed_original_present: bool,
}

/// Capture the original journal *before* seeding a read-only session: normal
/// replay can recover an inapplicable last node by appending a head move.
pub struct AuditTrail {
    keys: Vec<u64>,
    head: Option<u64>,
    head_moves: usize,
    records: u64,
    digest: String,
}

impl AuditTrail {
    /// `path` is the source file of a read-only in-memory copy, if any.
    pub fn read(journal: &Journal, path: Option<&Path>) -> Result<Self> {
        let records = journal.n_records();
        if let Some(path) = path.or(journal.disk_path()) {
            // Normal crash recovery ignores partial tails. An audit must not.
            if path.try_exists()? {
                let mut file = BufReader::new(std::fs::File::open(path)?);
                let len = file.get_ref().metadata()?.len();
                file.seek(SeekFrom::Start(HEADER_SIZE))?;
                for _ in 0..records {
                    let mut size = [0; 4];
                    file.read_exact(&mut size)?;
                    file.seek_relative(i64::from(u32::from_le_bytes(size)))?;
                }
                ensure!(
                    file.stream_position()? == len,
                    "incomplete or changed journal: {}",
                    path.display()
                );
            } else {
                ensure!(records == 0, "journal disappeared during audit");
            }
        }
        let mut keys = Vec::new();
        let mut head = None;
        let mut head_moves = 0;
        let mut limits = Vec::new();
        let mut limit = journal.n_clusters_at_baseline();
        let replay = journal.replay()?;
        ensure!(replay.len() as u64 == records, "incomplete journal replay");
        for record in replay {
            match record {
                Record::Node {
                    id,
                    parent,
                    ref cmd,
                    ..
                } => {
                    ensure!(
                        id == keys.len() as u64 && parent == head,
                        "broken journal chain at node {id}: parent {parent:?}, expected {head:?}"
                    );
                    for step in steps(cmd) {
                        ensure!(
                            step.is_forward() && !matches!(step, Cmd::Batch { .. }),
                            "invalid command in node {id}"
                        );
                        if !step.is_bundle_command() {
                            ensure!(
                                step.clusters().iter().all(|c| c.0 < limit),
                                "unknown cluster in node {id}"
                            );
                        }
                        if matches!(step, Cmd::Split { .. } | Cmd::SplitUnit { .. }) {
                            limit = limit.checked_add(1).context("too many units")?;
                        }
                    }
                    limits.push(limit);
                    let key = parent.map_or(journal.baseline(), |p| keys[p as usize]);
                    keys.push(record_hash(key, &record));
                    head = Some(id);
                }
                Record::Head { node } => {
                    ensure!(
                        node.is_none_or(|n| n < keys.len() as u64),
                        "unknown journal head {node:?}"
                    );
                    head_moves += 1;
                    head = node;
                    limit = node.map_or(journal.n_clusters_at_baseline(), |n| limits[n as usize]);
                }
                Record::Seal { node, .. } => {
                    ensure!(node == head, "seal does not match journal head")
                }
            }
        }
        Ok(Self {
            keys,
            head,
            head_moves,
            records,
            digest: journal.digest()?,
        })
    }

    fn valid<P: DataProvider>(&self, session: &Session<P>) -> bool {
        if self.head != session.head()
            || self.keys.len() != session.n_nodes()
            || self.records != session.journal().n_records()
        {
            return false;
        }
        if session.provider.generative().is_some() {
            // Janus hashes the original v1 envelopes, not synthesized v3 nodes.
            let mut records = session.bundle_records().iter();
            let mut key = session.journal().baseline();
            for id in 0..self.keys.len() as u64 {
                let Some((parent, _, _, cmd)) = session.node(id) else {
                    return false;
                };
                if parent != id.checked_sub(1) {
                    return false;
                }
                for _ in steps(cmd) {
                    let Some(record) = records.next() else {
                        return false;
                    };
                    key = record_hash(key, record);
                }
                if Some(key) != session.node_key(id) {
                    return false;
                }
            }
            return records.next().is_none() && key == session.version();
        }
        self.keys
            .iter()
            .enumerate()
            .all(|(i, &key)| session.node_key(i as u64) == Some(key))
            && self
                .head
                .map_or(session.journal().baseline(), |id| self.keys[id as usize])
                == session.version()
    }
}

#[derive(Default, Clone, Copy)]
struct Decision {
    accepted: bool,
    rejected: bool,
}

// Tags replace a complete set. Walk the tree with rollback so copied feedback
// is not counted again, and tags on one sibling cannot hide another decision.
fn decisions<P: DataProvider>(session: &Session<P>, children: &[Vec<usize>]) -> Vec<Decision> {
    let mut result = vec![Decision::default(); session.n_nodes()];
    let mut tags = session.provider.initial_tags();
    tags.resize_with(session.provider.n_clusters() as usize, Vec::new);
    let mut stack = vec![(0, false, 0, 0)];
    let mut undo = Vec::new();
    while let Some((slot, exit, start, size)) = stack.pop() {
        if exit {
            for (i, old) in undo.drain(start..).rev() {
                tags[i] = old;
            }
            tags.truncate(size);
            continue;
        }
        stack.push((slot, true, undo.len(), tags.len()));
        stack.extend(children[slot].iter().map(|&id| (id + 1, false, 0, 0)));
        if slot == 0 {
            continue;
        }
        let (_, actor, _, cmd) = session.node((slot - 1) as u64).unwrap();
        let decision = &mut result[slot - 1];
        let human = matches!(actor, Actor::Human | Actor::Remote { .. });
        for step in steps(cmd) {
            match step {
                Cmd::Tag {
                    cluster,
                    tags: next,
                } => {
                    let old = &mut tags[cluster.idx()];
                    if human {
                        let reviewed = next.iter().any(|t| t == "src:human");
                        for tag in next.iter().filter(|t| !old.contains(t)) {
                            decision.rejected |= tag == "notsplit"
                                || tag
                                    .strip_prefix("notmerge:")
                                    .is_some_and(|s| s.parse::<u32>().is_ok());
                            decision.accepted |= reviewed
                                && [
                                    Source::Agent,
                                    Source::MergeRank,
                                    Source::Kmeans,
                                    Source::Gmm,
                                    Source::Outlier,
                                ]
                                .iter()
                                .any(|s| tag == s.tag());
                        }
                    }
                    undo.push((cluster.idx(), std::mem::replace(old, next.clone())));
                }
                Cmd::Split { cluster, by, .. } => {
                    decision.accepted |= human && matches!(by, Method::Llm(_));
                    tags.push(tags[cluster.idx()].clone());
                }
                Cmd::Merge { sources, target } => {
                    let mut union = tags[target.idx()].clone();
                    for c in sources {
                        union.extend_from_slice(&tags[c.idx()]);
                    }
                    union.sort_unstable();
                    union.dedup();
                    undo.push((
                        target.idx(),
                        std::mem::replace(&mut tags[target.idx()], union),
                    ));
                }
                _ => {}
            }
        }
    }
    result
}

fn ratio(n: usize, d: usize) -> Option<f64> {
    (d > 0).then(|| n as f64 / d as f64)
}

impl InteractionMatrix {
    fn finish(&mut self, dir: Option<&Path>) {
        let logged = dir.map(proposals::read_log).unwrap_or_default();
        let observed = self.active_accepts + self.branch_reverts;
        if logged.is_empty() {
            self.decision_source = "journal_evidence";
            self.accepted_proposals = observed;
            self.explicit_rejections = self.negative_feedback_edits;
        } else {
            // Includes decisions (e.g. rejected labels) that produce no edit.
            // The log has no node IDs; never add these counts to tag evidence.
            self.decision_source = "proposals.jsonl";
            for proposal in logged {
                match proposal.outcome {
                    Outcome::Accepted => self.accepted_proposals += 1,
                    Outcome::Rejected => self.explicit_rejections += 1,
                    Outcome::Superseded => self.superseded += 1,
                    Outcome::Pending => self.pending += 1,
                }
            }
        }
        self.acceptance_precision = ratio(
            self.accepted_proposals,
            self.accepted_proposals + self.explicit_rejections,
        );
        self.human_override_rate = ratio(self.modified_accepts + self.branch_reverts, observed);
    }
}

/// Track unit versions in edit order. A split followed by a merge back into
/// the source makes a cycle in a graph keyed by bare cluster IDs, but not in
/// this graph: a parent always denotes the version *before* the operation.
struct Units {
    depth: Vec<usize>,
    roots: HashMap<ClusterId, Vec<ClusterId>>,
    accepted: HashMap<ClusterId, usize>,
    modified: HashSet<ClusterId>,
    overridden: HashSet<usize>,
    added: usize,
}

impl Units {
    fn new<P: DataProvider>(provider: &P) -> Result<Self> {
        let n = provider.n_clusters() as usize;
        let mut depth = vec![0; n];
        let annotations = provider.initial_annotations();
        if !annotations.is_empty() {
            // Topological order, including imported parents with higher IDs.
            let mut children = vec![Vec::new(); n];
            let mut remaining = vec![0; n];
            for (i, a) in annotations.iter().take(n).enumerate() {
                for parent in &a.parents {
                    if let Some(list) = children.get_mut(parent.idx()) {
                        list.push(i);
                        remaining[i] += 1;
                    }
                }
            }
            let mut ready: Vec<_> = (0..n).filter(|&i| remaining[i] == 0).collect();
            while let Some(p) = ready.pop() {
                for &c in &children[p] {
                    depth[c] = depth[c].max(depth[p] + 1);
                    remaining[c] -= 1;
                    if remaining[c] == 0 {
                        ready.push(c);
                    }
                }
            }
            ensure!(
                remaining.iter().all(|&r| r == 0),
                "cyclic imported unit lineage"
            );
        }
        Ok(Self {
            depth,
            roots: HashMap::new(),
            accepted: HashMap::new(),
            modified: HashSet::new(),
            overridden: HashSet::new(),
            added: 0,
        })
    }

    fn roots_of(&self, c: ClusterId) -> impl Iterator<Item = ClusterId> + '_ {
        self.roots
            .get(&c)
            .into_iter()
            .flatten()
            .copied()
            .chain((!self.roots.contains_key(&c)).then_some(c))
    }

    fn split(&mut self, source: ClusterId) -> ClusterId {
        // Split.new_cluster is only a request (often u32::MAX).
        let child = ClusterId(self.depth.len() as u32);
        self.depth.push(self.depth[source.idx()] + 1);
        self.roots.insert(child, self.roots_of(source).collect());
        child
    }

    fn merge(&mut self, target: ClusterId, sources: impl Iterator<Item = ClusterId>) {
        let mut roots = self.roots.remove(&target).unwrap_or_else(|| vec![target]);
        for source in sources.filter(|&c| c != target) {
            self.depth[target.idx()] = self.depth[target.idx()].max(self.depth[source.idx()] + 1);
            roots.extend(self.roots_of(source));
        }
        roots.sort_unstable();
        roots.dedup();
        self.roots.insert(target, roots);
    }

    fn edit<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        id: usize,
        stats: &mut ActorStats,
        decision: Decision,
    ) {
        let (_, actor, _, cmd) = session.node(id as u64).unwrap();
        let human = matches!(actor, Actor::Human | Actor::Remote { .. });
        for step in steps(cmd) {
            let mut touched = step.clusters();
            if step.is_bundle_command() {
                touched = touched
                    .into_iter()
                    .filter_map(|c| session.janus_cluster(c.0 as i32))
                    .collect();
                if touched.is_empty() {
                    touched.extend_from_slice(
                        session.bundle_node_clusters(id as u64).unwrap_or_default(),
                    );
                }
            }
            let substantive = !matches!(
                step,
                Cmd::Note { .. } | Cmd::SetNote { .. } | Cmd::Tag { .. }
            );
            for &c in &touched {
                stats.roots.extend(self.roots_of(c).filter(|root| {
                    root.0 < session.provider.n_clusters()
                        && !session.provider.spike_times(*root).is_empty()
                }));
                if human && substantive && !decision.accepted {
                    if let Some(proposal) = self.accepted.remove(&c) {
                        self.modified.insert(c);
                        self.overridden.insert(proposal);
                    }
                }
            }
            match step {
                Cmd::Split { cluster, .. } => touched.push(self.split(*cluster)),
                Cmd::SplitUnit {
                    source_unit_idx, ..
                } => {
                    if let Some(c) = session.janus_cluster(*source_unit_idx) {
                        self.split(c);
                    }
                }
                Cmd::Merge { target, sources } => {
                    self.merge(*target, sources.iter().copied());
                    touched.retain(|c| c == target);
                }
                Cmd::MergeUnits {
                    target_unit_idx,
                    source_unit_idxs,
                } => {
                    if let Some(c) = session.janus_cluster(*target_unit_idx) {
                        self.merge(
                            c,
                            source_unit_idxs
                                .iter()
                                .filter_map(|&i| session.janus_cluster(i)),
                        );
                    }
                }
                Cmd::AddSpikes(batch) => self.added += batch.times.len(),
                _ => {}
            }
            if decision.accepted {
                for c in touched {
                    self.accepted.insert(c, id);
                }
            }
        }
    }
}

fn analyze<P: DataProvider>(
    session: &Session<P>,
    trail: AuditTrail,
    idle_cap_ms: u64,
    dir: Option<&Path>,
) -> Result<(JournalTelemetrySummary, Units)> {
    let node_count = session.n_nodes();
    let mut children = vec![Vec::new(); node_count + 1];
    let mut active = vec![false; node_count];
    let mut cursor = session.head();
    for id in (0..node_count).rev() {
        let (parent, ..) = session.node(id as u64).unwrap();
        children[parent.map_or(0, |p| p as usize + 1)].push(id);
        if cursor == Some(id as u64) {
            active[id] = true;
            cursor = parent;
        }
    }
    let branch_count = children[1..].iter().filter(|list| list.is_empty()).count();
    let decisions = decisions(session, &children);
    let mut units = Units::new(&session.provider)?;
    let mut actors = BTreeMap::<String, ActorStats>::new();
    let mut full_dag = Timing::new();
    let mut active_path = Timing::new();
    let mut matrix = InteractionMatrix::default();
    for (id, decision) in decisions.into_iter().enumerate() {
        let (_, actor, ts, cmd) = session.node(id as u64).unwrap();
        let stats = actors.entry(actor_name(actor)).or_default();
        stats
            .full_dag
            .record(cmd, full_dag.observe(ts, idle_cap_ms)?);
        matrix.negative_feedback_edits += usize::from(decision.rejected);
        if active[id] {
            matrix.active_accepts += usize::from(decision.accepted);
            stats
                .active_path
                .record(cmd, active_path.observe(ts, idle_cap_ms)?);
            units.edit(session, id, stats, decision);
        } else {
            matrix.branch_reverts += usize::from(decision.accepted);
        }
    }
    for actor in actors.values_mut() {
        actor.survival_rate = actor.active_path.edits as f64 / actor.full_dag.edits as f64;
        actor.curated_root_units = actor.roots.len();
        actor.active_seconds_per_curated_root = (!actor.roots.is_empty())
            .then(|| actor.active_path.active_ms as f64 / 1000.0 / actor.curated_root_units as f64);
        actor.roots.clear();
    }
    matrix.modified_after_accept_units = units.modified.len();
    matrix.modified_accepts = units.overridden.len();
    matrix.finish(dir);
    let sealed_original_present = dir.is_some_and(|root| {
        let original = root.join(ROOT_DIR);
        original.join(ROOT_MANIFEST).is_file() && original.join("spike_clusters.npy").is_file()
    });
    Ok((
        JournalTelemetrySummary {
            idle_cap_ms,
            active_path,
            full_dag,
            actors,
            propose_only: matrix,
            chain_valid: trail.valid(session),
            node_count,
            branch_count,
            head_moves: trail.head_moves,
            head: session.head(),
            head_hash: format!("{:016x}", session.version()),
            journal_hash: trail.digest,
            sealed_original_present,
        },
        units,
    ))
}

#[derive(Debug, Serialize)]
pub struct Software {
    pub sorrel_version: &'static str,
    pub backend: &'static str,
    pub feature_flags: Vec<&'static str>,
}

#[derive(Debug, Default, Serialize)]
pub struct Labels {
    pub good: usize,
    pub mua: usize,
    pub noise: usize,
    pub unsorted: usize,
}

#[derive(Debug, Serialize)]
pub struct Dataset {
    pub baseline_hash: String,
    pub channel_count: u32,
    pub sample_rate_hz: f64,
    pub duration_samples: u64,
    pub duration_seconds: f64,
    pub duration_source: String,
    pub initial_root_units: usize,
    pub final_units: usize,
    pub final_units_by_label: Labels,
    pub initial_spikes: usize,
    pub expected_spikes: usize,
    pub final_spikes: usize,
    pub spike_conservation: bool,
}

#[derive(Debug, Serialize)]
pub struct Lineage {
    pub final_units_by_origin: BTreeMap<String, usize>,
    /// Nearest-rank percentiles over live units; roots have depth zero.
    pub parent_depth: BTreeMap<&'static str, Option<usize>>,
}

#[derive(Debug, Serialize)]
pub struct CurationAuditCard {
    pub schema: &'static str,
    pub software: Software,
    pub dataset: Dataset,
    pub lineage: Lineage,
    pub telemetry: JournalTelemetrySummary,
}

fn fingerprint<P: DataProvider<Label = PhyLabel>>(
    session: &Session<P>,
    units: Units,
) -> Result<(Dataset, Lineage)> {
    let provider = &session.provider;
    let mut initial_spikes = 0;
    let mut initial_root_units = 0;
    for c in (0..provider.n_clusters()).map(ClusterId) {
        let n = provider.spike_times(c).len();
        initial_root_units += usize::from(n > 0);
        initial_spikes += n;
    }
    // Physical edits (rescue or a Janus model replacement) change the
    // population. Splits and merges must partition that population exactly.
    let expected_spikes = provider
        .generative()
        .map_or(initial_spikes + units.added, |m| m.n_events());
    let index = session.cluster_index();
    let mut final_spikes = 0;
    let mut valid =
        index.n_spikes() == expected_spikes && index.spike_clusters().len() == expected_spikes;
    let mut labels = Labels::default();
    let mut origins = BTreeMap::new();
    let mut depths = Vec::new();
    for c in (0..session.n_clusters()).map(ClusterId) {
        let rows = index.global_indices(c);
        let times = index.spike_times(c);
        // Strict order rules out duplicates within one bucket. Matching the
        // global owner rules out cross-bucket duplicates. Equal cardinality
        // then proves coverage without allocating a spike-sized bitmap.
        valid &= rows.len() == times.len()
            && rows.windows(2).all(|pair| pair[0] < pair[1])
            && rows.iter().zip(times).all(|(&row, time)| {
                index.spike_clusters().get(row as usize) == Some(&c)
                    && index.all_spike_times().get(row as usize) == Some(time)
            });
        final_spikes += rows.len();
        if times.is_empty() {
            continue;
        }
        match session.label(c).unwrap_or_default() {
            PhyLabel::Good => labels.good += 1,
            PhyLabel::Mua => labels.mua += 1,
            PhyLabel::Noise => labels.noise += 1,
            PhyLabel::Unsorted => labels.unsorted += 1,
        }
        *origins.entry(session.origin_label(c)).or_default() += 1;
        depths.push(units.depth[c.idx()]);
    }
    depths.sort_unstable();
    let parent_depth = [
        ("p50", 50),
        ("p90", 90),
        ("p95", 95),
        ("p99", 99),
        ("max", 100),
    ]
    .map(|(name, p)| {
        (
            name,
            (!depths.is_empty()).then(|| depths[(p * depths.len()).div_ceil(100) - 1]),
        )
    })
    .into();
    let span = provider.session_span();
    let sample_rate_hz = provider.exact_sample_rate()?;
    ensure!(
        sample_rate_hz.is_finite() && sample_rate_hz > 0.0,
        "invalid sample rate"
    );
    let duration_samples = span.duration_samples();
    let dataset = Dataset {
        baseline_hash: format!("{:016x}", session.journal().baseline()),
        channel_count: provider.n_channels(),
        sample_rate_hz,
        duration_samples,
        duration_seconds: duration_samples as f64 / sample_rate_hz,
        duration_source: span.source.to_string(),
        initial_root_units,
        final_units: depths.len(),
        final_units_by_label: labels,
        initial_spikes,
        expected_spikes,
        final_spikes,
        spike_conservation: valid && final_spikes == expected_spikes,
    };
    Ok((
        dataset,
        Lineage {
            final_units_by_origin: origins,
            parent_depth,
        },
    ))
}

impl CurationAuditCard {
    /// Analyze an already replayed session. For read-only file snapshots use
    /// [`Self::from_trail`] to supply the original directory and pre-replay keys.
    pub fn from_session<P: DataProvider<Label = PhyLabel>>(
        session: &Session<P>,
        idle_cap_ms: u64,
    ) -> Result<Self> {
        let journal = session.journal();
        Self::from_trail(
            session,
            AuditTrail::read(journal, None)?,
            idle_cap_ms,
            journal.disk_path().and_then(Path::parent),
        )
    }

    pub fn from_trail<P: DataProvider<Label = PhyLabel>>(
        session: &Session<P>,
        trail: AuditTrail,
        idle_cap_ms: u64,
        save_dir: Option<&Path>,
    ) -> Result<Self> {
        let (telemetry, units) = analyze(session, trail, idle_cap_ms, save_dir)?;
        let (dataset, lineage) = fingerprint(session, units)?;
        let software = Software {
            sorrel_version: env!("CARGO_PKG_VERSION"),
            backend: std::any::type_name::<P>()
                .rsplit("::")
                .next()
                .unwrap_or_default(),
            feature_flags: vec![
                "native",
                #[cfg(feature = "phy-export")]
                "phy-export",
                #[cfg(feature = "hdf5")]
                "hdf5",
                #[cfg(feature = "zarr")]
                "zarr",
                #[cfg(feature = "dev")]
                "dev",
            ],
        };
        Ok(Self {
            schema: "sorrel.curation_audit/v1",
            software,
            dataset,
            lineage,
            telemetry,
        })
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.telemetry.chain_valid,
            "journal hash chain disagrees with replay"
        );
        ensure!(
            self.dataset.spike_conservation,
            "spike assignment conservation failed: {} expected, {} assigned",
            self.dataset.expected_spikes,
            self.dataset.final_spikes
        );
        Ok(())
    }

    pub fn pretty_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn markdown(&self) -> String {
        self.table(Table::Markdown)
    }

    pub fn latex(&self) -> String {
        self.table(Table::Latex)
    }

    pub fn text(&self) -> String {
        self.table(Table::Text)
    }

    fn table(&self, format: Table) -> String {
        let mut out = match format {
            Table::Text => String::new(),
            Table::Markdown => "| Curation measure | Value |\n| --- | ---: |\n".into(),
            Table::Latex => "\\begin{tabular}{lr}\nCuration measure & Value \\\\\n\\hline\n".into(),
        };
        let mut row = |key: &str, value: &str| {
            let key = format.escape(key);
            let value = format.escape(value);
            match format {
                Table::Text => writeln!(out, "{key}: {value}"),
                Table::Markdown => writeln!(out, "| {key} | {value} |"),
                Table::Latex => writeln!(out, r"{key} & {value} \\"),
            }
            .unwrap();
        };
        let d = &self.dataset;
        let t = &self.telemetry;
        let l = &d.final_units_by_label;
        let m = &t.propose_only;
        let percent = |value: Option<f64>| {
            value.map_or_else(|| "N/A".into(), |v| format!("{:.1}%", v * 100.0))
        };
        row("Sorrel version", self.software.sorrel_version);
        row("Backend", self.software.backend);
        row(
            "Recording",
            &format!("{} channels, {} Hz", d.channel_count, d.sample_rate_hz),
        );
        row(
            "Duration",
            &format!("{:.3} s ({})", d.duration_seconds, d.duration_source),
        );
        row(
            "Initial / final units",
            &format!("{} / {}", d.initial_root_units, d.final_units),
        );
        row(
            "Good / MUA / noise / unsorted",
            &format!("{} / {} / {} / {}", l.good, l.mua, l.noise, l.unsorted),
        );
        row(
            "Initial / final spikes",
            &format!("{} / {}", d.initial_spikes, d.final_spikes),
        );
        row(
            "Spike assignments conserved",
            &d.spike_conservation.to_string(),
        );
        for (origin, count) in &self.lineage.final_units_by_origin {
            row(origin, &count.to_string());
        }
        for (p, value) in &self.lineage.parent_depth {
            if let Some(depth) = value {
                row(&format!("Parent depth {p}"), &depth.to_string());
            }
        }
        row("Head hash (XXH3)", &t.head_hash);
        row("Replay chain valid", &t.chain_valid.to_string());
        row(
            "Active / all edits",
            &format!("{} / {}", t.active_path.node_count, t.node_count),
        );
        row(
            "Branch tips / head moves",
            &format!("{} / {}", t.branch_count, t.head_moves),
        );
        row("Idle cap", &format!("{} ms", t.idle_cap_ms));
        row(
            "Active time (head / all)",
            &format!(
                "{:.3} / {:.3} s",
                t.active_path.active_ms as f64 / 1000.,
                t.full_dag.active_ms as f64 / 1000.
            ),
        );
        row(
            "Clock reversals (head / all)",
            &format!(
                "{} / {}",
                t.active_path.clock_skew_events, t.full_dag.clock_skew_events
            ),
        );
        for (name, actor) in &t.actors {
            row(
                &format!("{name} edits retained"),
                &format!(
                    "{} / {} ({})",
                    actor.active_path.edits,
                    actor.full_dag.edits,
                    percent(Some(actor.survival_rate))
                ),
            );
            if let Some(seconds) = actor.active_seconds_per_curated_root {
                row(&format!("{name} time per root"), &format!("{seconds:.3} s"));
            }
        }
        row(
            "Proposals accepted / rejected",
            &format!("{} / {}", m.accepted_proposals, m.explicit_rejections),
        );
        row("Acceptance precision", &percent(m.acceptance_precision));
        row("Human override rate", &percent(m.human_override_rate));
        row(
            "Modified units / branch reverts",
            &format!("{} / {}", m.modified_after_accept_units, m.branch_reverts),
        );
        if matches!(format, Table::Latex) {
            out.push_str("\\end{tabular}\n");
        }
        out
    }
}

enum Table {
    Text,
    Markdown,
    Latex,
}

impl Table {
    fn escape(&self, s: &str) -> String {
        let mut out = String::new();
        for c in s.chars() {
            match (self, c) {
                (_, '\n' | '\r') => out.push(' '),
                (Self::Markdown, '|' | '\\' | '`' | '*' | '_' | '[' | ']' | '<' | '>')
                | (Self::Latex, '%' | '$' | '#' | '&' | '_' | '{' | '}') => {
                    out.push('\\');
                    out.push(c);
                }
                (Self::Latex, '\\') => out.push_str(r"\textbackslash{}"),
                (Self::Latex, '^') => out.push_str(r"\textasciicircum{}"),
                (Self::Latex, '~') => out.push_str(r"\textasciitilde{}"),
                _ => out.push(c),
            }
        }
        out
    }
}
