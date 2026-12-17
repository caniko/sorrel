#[cfg(feature = "native")]
use crate::cache::amplitudes::{
    CachedAmplitudes, ALGO_VERSION as AMPLITUDES_ALGO_VERSION, KIND as AMPLITUDES_KIND,
};
#[cfg(feature = "native")]
use crate::cache::{isolation, pc_subspace};
use crate::cluster_index::{AddRecord, ClusterIndex, MergeRecord, SplitRecord};
use crate::command::{Actor, CurationCommand, Method, PhyLabelOp, UnitOrigin};
#[cfg(feature = "native")]
use crate::feature_subspace::{DEFAULT_CHANNEL_IDX, DEFAULT_D, DEFAULT_MAX_BACKGROUND};
use crate::journal::{baseline_hash, record_hash, Journal, Record};
#[cfg(feature = "native")]
use crate::quality_ext::DEFAULT_K_NN;
#[cfg(all(test, feature = "native"))]
use anyhow::ensure;
use anyhow::{bail, Result};
#[cfg(feature = "native")]
use sorrel_cache::{CacheKey, CacheStore, Fingerprint};
use sorrel_compute::RefractoryParams;
use sorrel_io::{
    ClusterId, DataProvider, HasAmplitudes, HasPcFeatures, HasSpikeTemplates, HasTemplateWaveforms,
    SampleIndex, SessionSpan,
};
use std::collections::HashMap;
#[cfg(feature = "native")]
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;

#[cfg(feature = "native")]
const MAX_CACHE_INVALIDATIONS: usize = 1024;

#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(target_arch = "wasm32")]
fn now_ms() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Tags the session sets on an Auto unit that absorbed a merge / lost spikes
/// to a split. A split child does not inherit them.
pub(crate) const TAG_TUNED: &str = "tuned";
pub(crate) const TAG_SPLIT: &str = "split";

static AUTO: UnitOrigin = UnitOrigin::Auto;

fn split_inherited_tags(tags: &[String]) -> impl Iterator<Item = &String> {
    tags.iter()
        .filter(|t| !matches!(t.as_str(), TAG_TUNED | TAG_SPLIT))
}

fn human_review_tags(old: &[String]) -> Vec<String> {
    let mut tags: Vec<String> = old
        .iter()
        .filter(|t| !t.starts_with("review:"))
        .cloned()
        .collect();
    if !old.is_empty() && !tags.iter().any(|t| t == "src:human") {
        tags.push("src:human".into());
    }
    tags
}

/// Set `v[i]` (grown on demand with defaults), returning the previous value.
fn set_slot<T: Default>(v: &mut Vec<T>, c: ClusterId, val: T) -> T {
    if v.len() <= c.idx() {
        v.resize_with(c.idx() + 1, T::default);
    }
    std::mem::replace(&mut v[c.idx()], val)
}

/// `last_child` slot of a node (`None` = the root).
fn slot(node: Option<u64>) -> usize {
    node.map_or(0, |n| n as usize + 1)
}

/// Internal inverse-operation record. Lives only in memory, never journaled —
/// the journal stores only the user-visible `CurationCommand`. The inverse
/// captures the *prior* state of any cell that the forward op overwrote.
#[derive(Debug)]
enum InverseOp<L: Copy> {
    /// Deferred physical requests and annotations outside the cluster table.
    None,
    #[cfg(feature = "native")]
    Component {
        id: i64,
        events: Vec<sorrel_io::janus::Event>,
        selected: Option<u32>,
    },
    #[cfg(feature = "native")]
    Refit {
        added: Vec<i64>,
        events: Vec<sorrel_io::janus::Event>,
        selections: Vec<(i64, Option<Option<u32>>)>,
    },
    /// Janus moves assignments only, not the units' annotations.
    #[cfg(feature = "native")]
    JanusMerge(MergeRecord),
    Relabel {
        cluster: ClusterId,
        prev: L,
    },
    Merge {
        /// Pre-merge label for each source cluster, captured in source order.
        labels: Vec<(ClusterId, L)>,
        /// Target and its tag set before the sources' tags were unioned in.
        target_tags: (ClusterId, Vec<String>),
        /// The target's parents before the sources were appended.
        target_parents: Vec<ClusterId>,
        /// The target's note before the sources' notes were appended.
        target_note: String,
        target_span: Option<SessionSpan>,
        /// Reversible record of the spike-table rewrite.
        record: MergeRecord,
    },
    Split {
        record: SplitRecord,
        /// The split parent's tags before it gained `split`.
        parent_tags: Vec<String>,
    },
    Note {
        cluster: ClusterId,
        prev: String,
    },
    /// Inverse of a [`CurationCommand::Batch`] — stores per-child inverses
    /// in the order they were *applied*, so undo runs them in reverse and
    /// every step rolls back exactly the state it overwrote. Children may
    /// not themselves be `Batch` (enforced by [`CurationCommand::batch`]).
    Batch {
        inverses: Vec<InverseOp<L>>,
    },
    Tag {
        cluster: ClusterId,
        prev: Vec<String>,
    },
    AddSpikes {
        record: AddRecord,
        /// Tags of the Auto clusters that gained `tuned`, before the add.
        prev_tags: Vec<(ClusterId, Vec<String>)>,
    },
}

impl<L: Copy> InverseOp<L> {
    fn merge_record(&self) -> Option<&MergeRecord> {
        match self {
            Self::Merge { record, .. } => Some(record),
            #[cfg(feature = "native")]
            Self::JanusMerge(record) => Some(record),
            _ => None,
        }
    }
}

/// One edit in the action tree. Node ids are indices into `Session::nodes`.
#[derive(Debug)]
struct Node<L: Copy> {
    parent: Option<u64>,
    actor: Actor,
    ts_ms: u64,
    cmd: CurationCommand,
    /// Chain hash of the records on the path to this node: the session
    /// version while it is the head.
    key: u64,
    /// Set exactly while the node is on the path to the head (captured when
    /// it is applied, consumed when it is reverted).
    inverse: Option<InverseOp<L>>,
}

/// Running state of [`Session::check_ids`] over a batch: the next id a
/// split allocates, and cluster sizes as the earlier children left them.
struct IdCheck {
    limit: usize,
    sizes: HashMap<ClusterId, usize>,
}

#[cfg(feature = "native")]
#[derive(Clone, Debug)]
struct CacheClusterIdentity {
    cluster: ClusterId,
    spike_count: usize,
    cluster_spike_fingerprint: [u8; 32],
}

#[cfg(feature = "native")]
#[derive(Clone, Debug)]
struct CacheInvalidation {
    prev_head: u64,
    new_head: u64,
    /// Total spike count before the edit (part of the pc-subspace key).
    n_spikes: u64,
    clusters: Vec<CacheClusterIdentity>,
}

/// The core, generic curation session. `Session<P>` is monomorphised once per
/// backend type so calls into `provider` are inlined and devirtualised.
///
/// `provider` is the immutable raw-data layer; `cluster_index` is the mutable
/// curation surface (spike→cluster reassignment lives here, not in the
/// provider). All view code reads `Session::spike_times` / `spike_amplitudes`
/// / `spike_templates` so it sees the live, post-curation state.
/// Observer installed by [`Session::set_record_sink`].
pub type RecordSink = Box<dyn FnMut(&CurationCommand) + Send + Sync>;

pub struct Session<P: DataProvider> {
    pub provider: P,
    refractory: RefractoryParams,
    refractory_revision: u64,
    /// Indexed by `ClusterId`. `P::Label` is `Copy + 'static`, so this is a
    /// flat, cache-friendly buffer (1 byte per cluster for `PhyLabel`).
    labels: Vec<P::Label>,
    /// Provenance/review tags per cluster, indexed by `ClusterId`; grown on
    /// demand, so a missing slot means no tags.
    tags: Vec<Vec<String>>,
    /// Origin, direct parents and note per cluster, indexed like `tags`; a
    /// missing slot means `Auto`, no parents, no note.
    origins: Vec<UnitOrigin>,
    parents: Vec<Vec<ClusterId>>,
    missing_parent_unit_ids: HashMap<ClusterId, Vec<i64>>,
    notes: Vec<String>,
    /// Sorter name rendered in `Auto[<sorter>]`; `"unknown"` until set.
    sorter: String,
    cluster_index: ClusterIndex,
    /// Exposure overrides for curated units with distinct observation windows.
    unit_spans: HashMap<ClusterId, SessionSpan>,
    journal: Journal,
    #[cfg(feature = "native")]
    bundle: Option<Box<janus::BundleState>>,
    /// The action tree; state at a node = provider (the root) + the path.
    nodes: Vec<Node<P::Label>>,
    head: Option<u64>,
    /// Most recently visited child per node (slot 0 = the root, node `n` at
    /// `n + 1`): where redo goes. Along the head's path it is the next node.
    last_child: Vec<Option<u64>>,
    /// `(node, artifacts hash)` of every save, oldest first.
    seals: Vec<(Option<u64>, u64)>,
    /// Node whose state the saved files hold.
    saved: Option<u64>,
    /// Artifacts hash of the files on disk at open (phy directories), used
    /// by replay to find which seal they are; `None` = clean at open.
    top_artifacts: Option<u64>,
    #[cfg(feature = "native")]
    cache_invalidations: VecDeque<CacheInvalidation>,
    /// Observer called once per journaled record, right after the append is
    /// durable and before the in-memory state moves. Used to stream records
    /// to a remote host; `None` for ordinary local sessions.
    record_sink: Option<RecordSink>,
    /// Test-only clock: `SORREL_FIXED_CLOCK_MS`, read once by
    /// [`Session::new`], is the `ts_ms` of every node this session appends
    /// (instead of the wall clock), so History rows and UI snapshots are
    /// reproducible. `None` (the variable unset or not a number) = real time.
    fixed_clock_ms: Option<u64>,
    /// Test seam: make every forward apply fail.
    #[cfg(all(test, feature = "native"))]
    fail_apply: bool,
}

impl<P: DataProvider> Session<P> {
    /// Start an empty curation history for this provider, without opening files.
    pub fn in_memory(provider: P) -> Self {
        let journal = Journal::in_memory(
            baseline_hash(&provider.identity_bytes()),
            provider.n_clusters(),
        );
        Self::new(provider, journal)
    }

    pub fn new(provider: P, journal: Journal) -> Self {
        let labels = provider.initial_labels();
        let tags = provider.initial_tags();
        let mut origins = Vec::new();
        let mut parents = Vec::new();
        let mut missing_parent_unit_ids = HashMap::new();
        let mut notes = Vec::new();
        for (i, a) in provider.initial_annotations().into_iter().enumerate() {
            let c = ClusterId(i as u32);
            // An unparseable origin degrades to Auto rather than refusing to open.
            let (origin, _) = UnitOrigin::parse(&a.origin).unwrap_or((UnitOrigin::Auto, None));
            set_slot(&mut origins, c, origin);
            set_slot(&mut parents, c, a.parents);
            if !a.missing_parent_unit_ids.is_empty() {
                missing_parent_unit_ids.insert(c, a.missing_parent_unit_ids);
            }
            set_slot(&mut notes, c, a.note);
        }
        let sorter = provider.sorter().unwrap_or_else(|| "unknown".into());
        let cluster_index = ClusterIndex::from_provider(&provider);
        Self {
            provider,
            refractory: RefractoryParams::default(),
            refractory_revision: 0,
            labels,
            tags,
            origins,
            parents,
            missing_parent_unit_ids,
            notes,
            sorter,
            cluster_index,
            unit_spans: HashMap::new(),
            journal,
            #[cfg(feature = "native")]
            bundle: None,
            nodes: Vec::new(),
            head: None,
            last_child: vec![None],
            seals: Vec::new(),
            saved: None,
            top_artifacts: None,
            #[cfg(feature = "native")]
            cache_invalidations: VecDeque::new(),
            record_sink: None,
            #[cfg(not(target_arch = "wasm32"))]
            fixed_clock_ms: std::env::var("SORREL_FIXED_CLOCK_MS")
                .ok()
                .and_then(|v| v.parse().ok()),
            #[cfg(target_arch = "wasm32")]
            fixed_clock_ms: None,
            #[cfg(all(test, feature = "native"))]
            fail_apply: false,
        }
    }

    /// Install the per-record observer (see [`Session::dispatch`]). Replay does
    /// not call it: only records this process appends are forwarded.
    pub fn set_record_sink(&mut self, sink: impl FnMut(&CurationCommand) + Send + Sync + 'static) {
        self.record_sink = Some(Box::new(sink));
    }

    /// Pull per-spike amplitudes from the provider into the cluster index.
    /// Backends opt in via [`HasAmplitudes`].
    #[cfg(not(feature = "native"))]
    pub fn seed_amplitudes(&mut self)
    where
        P: HasAmplitudes,
    {
        self.cluster_index.seed_amplitudes(&self.provider);
    }

    /// Pull per-spike amplitudes into the cluster index, using a disk cache if available.
    #[cfg(feature = "native")]
    pub fn seed_amplitudes(&mut self)
    where
        P: HasAmplitudes,
    {
        if self.bundle.is_some() {
            return; // already seeded in active spike order
        }
        let Some(dataset_dir) = self.cache_dataset_dir() else {
            self.cluster_index.seed_amplitudes(&self.provider);
            return;
        };

        let key = self.amplitudes_cache_key();
        match CacheStore::open(dataset_dir) {
            Ok(store) => {
                match store.get::<CachedAmplitudes>(&key) {
                    Ok(Some(cached)) => {
                        log::debug!("cache hit {}/{}", AMPLITUDES_KIND, key.fingerprint.hex());
                        let buckets = cached
                            .per_cluster
                            .iter()
                            .map(|bucket| {
                                bucket
                                    .as_slice()
                                    .iter()
                                    .map(|amp| amp.to_native())
                                    .collect()
                            })
                            .collect();
                        self.cluster_index.seed_amplitudes_from_buckets(buckets);
                        return;
                    }
                    Ok(None) => {
                        log::debug!("cache miss {}/{}", AMPLITUDES_KIND, key.fingerprint.hex());
                    }
                    Err(err) => {
                        log::debug!(
                            "cache miss {}/{} after read error: {err}",
                            AMPLITUDES_KIND,
                            key.fingerprint.hex()
                        );
                    }
                }

                self.cluster_index.seed_amplitudes(&self.provider);
                let value = CachedAmplitudes {
                    per_cluster: (0..self.cluster_index.n_clusters())
                        .map(ClusterId)
                        .map(|cluster| self.cluster_index.spike_amplitudes(cluster).to_vec())
                        .collect(),
                    algo_version: AMPLITUDES_ALGO_VERSION,
                };
                if let Err(err) = store.put(&key, &value) {
                    log::debug!(
                        "failed to write cache {}/{}: {err}",
                        AMPLITUDES_KIND,
                        key.fingerprint.hex()
                    );
                }
            }
            Err(err) => {
                log::debug!(
                    "cache miss {}/{} after open error: {err}",
                    AMPLITUDES_KIND,
                    key.fingerprint.hex()
                );
                self.cluster_index.seed_amplitudes(&self.provider);
            }
        }
    }

    /// The buckets are the provider's (the root's), which no edit changes,
    /// so the key is the root and edits never evict it.
    #[cfg(feature = "native")]
    fn amplitudes_cache_key(&self) -> CacheKey {
        let fingerprint = Fingerprint::builder()
            .add_provider_identity(&self.provider.identity_bytes())
            .add_journal_head(self.journal.baseline())
            .add_algo_version(AMPLITUDES_ALGO_VERSION)
            .finish();
        CacheKey::new(AMPLITUDES_KIND, AMPLITUDES_ALGO_VERSION, fingerprint)
    }

    #[cfg(feature = "native")]
    pub(crate) fn cache_dataset_dir(&self) -> Option<&Path> {
        self.journal.disk_path().and_then(Path::parent)
    }

    /// Identity of the replay-visible curation state: the chain hash of the
    /// path to the head (the baseline at the root). Every edit and head move
    /// changes it, and returning to a node returns its version, so it keys
    /// anything derived from curation state, across reopens too.
    #[inline]
    pub fn version(&self) -> u64 {
        self.key(self.head)
    }

    pub fn refractory(&self) -> &RefractoryParams {
        &self.refractory
    }

    pub fn set_refractory(&mut self, params: RefractoryParams) -> std::result::Result<(), String> {
        params.validate()?;
        if self.refractory != params {
            self.refractory = params;
            self.refractory_revision = self.refractory_revision.wrapping_add(1);
        }
        Ok(())
    }

    /// Cache key for data that depends on the refractory settings as well as
    /// curation state. Settings never change the journal's identity.
    pub fn metrics_version(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        (self.version(), self.refractory_revision).hash(&mut hasher);
        hasher.finish()
    }

    fn key(&self, node: Option<u64>) -> u64 {
        node.map_or(self.journal.baseline(), |n| self.nodes[n as usize].key)
    }

    /// Where the curation journal lives on disk, or an empty path for memory.
    pub fn journal_path(&self) -> &Path {
        self.journal.path()
    }

    /// The sealed journal: baseline, record count, and path.
    pub fn journal(&self) -> &Journal {
        &self.journal
    }

    /// The checked-out node (`None` = the root).
    pub fn head(&self) -> Option<u64> {
        self.head
    }

    /// Number of nodes in the action tree.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// `(parent, actor, ts_ms, cmd)` of `node`; `None` for an unknown id.
    pub fn node(&self, node: u64) -> Option<(Option<u64>, &Actor, u64, &CurationCommand)> {
        let n = self.nodes.get(node as usize)?;
        Some((n.parent, &n.actor, n.ts_ms, &n.cmd))
    }

    /// Chain hash of `node`, matching [`Self::version`] while `node` is the head.
    pub fn node_key(&self, node: u64) -> Option<u64> {
        self.nodes.get(node as usize).map(|n| n.key)
    }

    /// Journal a save of the head whose files hash to `artifacts` (see
    /// `journal::artifacts_hash`). Appended *before* the files are published,
    /// so whatever an interrupted save leaves on disk matches a seal; call
    /// [`Self::mark_saved`] once they are.
    pub fn seal(&mut self, artifacts: u64) -> Result<()> {
        #[cfg(feature = "native")]
        anyhow::ensure!(
            self.provider.generative().is_none(),
            "Janus bundles are read-only"
        );
        self.journal.append(&Record::Seal {
            node: self.head,
            artifacts,
        })?;
        self.seals.push((self.head, artifacts));
        Ok(())
    }

    /// `(node, artifacts hash)` of every save, oldest first.
    pub fn seals(&self) -> &[(Option<u64>, u64)] {
        &self.seals
    }

    /// The saved files now hold the head's state.
    pub fn mark_saved(&mut self) {
        self.saved = self.head;
    }

    /// True when the saved files hold the head's state.
    pub fn is_saved(&self) -> bool {
        self.saved == self.head
    }

    /// Tell replay which files are on disk (their artifacts hash), so it
    /// can mark the matching seal as saved rather than the head.
    pub fn set_top_artifacts(&mut self, artifacts: u64) {
        self.top_artifacts = Some(artifacts);
    }

    /// The artifacts hash of the files as this session last saw them (at
    /// open, then after each of its own saves); `None` when not tracked.
    pub fn top_artifacts(&self) -> Option<u64> {
        self.top_artifacts
    }

    /// Evict cache entries known to have been derived from pre-edit journal
    /// heads. This is intentionally called at save/quit boundaries, not after
    /// each command, so a running session keeps its warm in-memory state.
    #[cfg(feature = "native")]
    pub fn invalidate_caches(
        &self,
        store: &CacheStore,
    ) -> std::result::Result<(), sorrel_cache::CacheError> {
        let provider_identity = self.provider.identity_bytes();
        for entry in &self.cache_invalidations {
            if entry.prev_head == entry.new_head {
                continue;
            }
            for cluster in &entry.clusters {
                if cluster.spike_count == 0 {
                    continue;
                }
                let subspace_key = pc_subspace::key(pc_subspace::KeyParts {
                    session_identity: &provider_identity,
                    n_spikes_total: entry.n_spikes,
                    cluster: cluster.cluster,
                    cluster_spike_count: cluster.spike_count,
                    cluster_spike_fingerprint: cluster.cluster_spike_fingerprint,
                    d_pcs: DEFAULT_D,
                    channel_idx: DEFAULT_CHANNEL_IDX,
                    max_background: DEFAULT_MAX_BACKGROUND,
                });
                store.evict(&subspace_key)?;
                store.evict(&isolation::key(&subspace_key, DEFAULT_K_NN))?;
            }
        }
        Ok(())
    }

    /// Open the dataset-local cache and apply pending invalidations. Missing
    /// cache directories are not errors: the cache is derivable.
    #[cfg(feature = "native")]
    pub fn invalidate_dataset_caches(&self) -> std::result::Result<(), sorrel_cache::CacheError> {
        let Some(dataset_dir) = self.cache_dataset_dir() else {
            return Ok(());
        };
        let store = CacheStore::open(dataset_dir)?;
        self.invalidate_caches(&store)
    }

    /// Pull per-spike template ids from the provider.
    pub fn seed_templates(&mut self)
    where
        P: HasSpikeTemplates,
    {
        #[cfg(feature = "native")]
        if self.bundle.is_some() {
            return; // the provider's buckets are the fitted baseline
        }
        self.cluster_index.seed_templates(&self.provider);
    }

    /// Pull PC features (and the per-spike NPY-row mapping) from the provider.
    pub fn seed_pc_features(&mut self)
    where
        P: HasPcFeatures,
    {
        self.cluster_index.seed_pc_features(&self.provider);
    }

    /// Pull template waveforms + similarity matrix from the provider.
    pub fn seed_template_waveforms(&mut self)
    where
        P: HasTemplateWaveforms,
    {
        self.cluster_index.seed_template_waveforms(&self.provider);
    }

    /// True when template waveforms have been seeded.
    #[inline]
    pub fn has_template_waveforms(&self) -> bool {
        self.cluster_index.template_shape() != (0, 0, 0)
    }

    /// Single template's waveform (`n_samples × n_channels` flat).
    pub fn template_waveform(&self, template_id: u32) -> Option<&[f32]> {
        self.cluster_index.template_waveform(template_id)
    }

    /// `(n_templates, n_samples, n_channels)` shape.
    pub fn template_shape(&self) -> (usize, usize, usize) {
        self.cluster_index.template_shape()
    }

    /// Pairwise template similarity matrix (`n_templates × n_templates`),
    /// flat row-major. Empty slice when not seeded.
    pub fn similar_templates(&self) -> &[f32] {
        self.cluster_index.similar_templates()
    }

    /// True when PC features have been seeded.
    #[inline]
    pub fn has_pc_features(&self) -> bool {
        self.cluster_index.pc_shape() != (0, 0)
    }

    /// Read-only access to the global per-spike cluster assignment. Useful
    /// for views that need to walk every spike (the FeatureView lasso).
    #[inline]
    pub fn spike_clusters_global(&self) -> &[ClusterId] {
        self.cluster_index.spike_clusters()
    }

    /// PC feature slice for the spike at `global_idx`.
    pub fn pc_feature_for(&self, global_idx: u32) -> Option<&[f32]> {
        self.cluster_index.pc_feature_for(global_idx)
    }

    /// `(n_pcs, n_channels_per_template)` shape of the PC feature buffer.
    pub fn pc_shape(&self) -> (usize, usize) {
        self.cluster_index.pc_shape()
    }

    /// PC `pc` of the spike at `global_idx` on real channel `channel`;
    /// `None` when the spike's template has no feature on that channel.
    pub fn pc_feature(&self, global_idx: u32, channel: u32, pc: usize) -> Option<f32> {
        self.cluster_index.pc_feature(global_idx, channel, pc)
    }

    /// FeatureView channels for `selection` (phy `FeatureView._get_channel_ids`):
    /// the first cluster's PC channels ranked by template amplitude, with the
    /// channels every other selected cluster also has moved to the front.
    pub fn best_channels(&self, selection: &[ClusterId]) -> Vec<u32> {
        let Some((&first, rest)) = selection.split_first() else {
            return Vec::new();
        };
        let ranked = |c: ClusterId| -> Vec<u32> {
            let Some(t) = self.primary_template(c) else {
                return Vec::new();
            };
            let mut chans = self.cluster_index.pc_channels(t).to_vec();
            if let Some(w) = self.template_waveform(t) {
                let (_, n_samples, n_chans) = self.template_shape();
                let ptp = |ch: u32| {
                    let col = (0..n_samples).filter_map(|s| w.get(s * n_chans + ch as usize));
                    let (lo, hi) =
                        col.fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
                    (hi - lo).max(0.0)
                };
                chans.sort_by(|&a, &b| ptp(b).total_cmp(&ptp(a)));
            }
            chans
        };
        let mut best = ranked(first);
        let others: Vec<Vec<u32>> = rest.iter().map(|&c| ranked(c)).collect();
        // Stable sort: shared channels first, amplitude order kept within each part.
        best.sort_by_key(|ch| !others.iter().all(|o| o.contains(ch)));
        best
    }

    /// phy's cluster similarity (SimilarityView and the `space` wizard):
    /// for every non-empty cluster other than `reference` and `exclude`, the
    /// max of `similar_templates` over all template pairs of the two
    /// clusters, highest first (ties by id). A merged cluster owns the union
    /// of its sources' templates. Without the matrix it falls back to the
    /// cosine of the flattened template waveforms under the same max rule,
    /// and is empty when neither is loaded.
    pub fn similar_clusters(
        &self,
        reference: ClusterId,
        exclude: &[ClusterId],
    ) -> Vec<(ClusterId, f32)> {
        #[cfg(feature = "native")]
        use rayon::prelude::*;
        let templates_of = |c: ClusterId| {
            let mut t = self.spike_templates(c).to_vec();
            t.sort_unstable();
            t.dedup();
            t
        };
        let mine = templates_of(reference);
        let (n_t, _, _) = self.template_shape();
        let sim = self.similar_templates();
        let cosine = |a: &[f32], b: &[f32]| {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (norm(a) * norm(b)).max(f32::MIN_POSITIVE)
        };
        let have_matrix = n_t > 0 && sim.len() == n_t * n_t;
        let pair = |a: u32, b: u32| -> Option<f32> {
            if have_matrix {
                let (a, b) = (a as usize, b as usize);
                (a < n_t && b < n_t).then(|| sim[a * n_t + b])
            } else {
                // ponytail: recomputes both norms per pair; cache per-template
                // norms if clusters ever span hundreds of templates.
                Some(cosine(
                    self.template_waveform(a)?,
                    self.template_waveform(b)?,
                ))
            }
        };
        let score = |c: ClusterId| -> Option<f32> {
            let theirs = templates_of(c);
            mine.iter()
                .flat_map(|&a| theirs.iter().map(move |&b| (a, b)))
                .filter_map(|(a, b)| pair(a, b))
                .reduce(f32::max)
        };
        #[cfg(feature = "native")]
        let clusters = (0..self.n_clusters()).into_par_iter();
        #[cfg(not(feature = "native"))]
        let clusters = 0..self.n_clusters();
        let mut out: Vec<(ClusterId, f32)> = clusters
            .map(ClusterId)
            .filter(|&c| c != reference && !exclude.contains(&c) && !self.spike_times(c).is_empty())
            .filter_map(|c| score(c).filter(|v| v.is_finite()).map(|v| (c, v)))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    #[inline]
    pub fn labels(&self) -> &[P::Label] {
        &self.labels
    }

    #[inline]
    pub fn label(&self, cluster: ClusterId) -> Option<P::Label> {
        self.labels.get(cluster.idx()).copied()
    }

    /// Provenance/review tags of `cluster` (empty when it has none).
    pub fn tags(&self, cluster: ClusterId) -> &[String] {
        self.tags.get(cluster.idx()).map_or(&[], Vec::as_slice)
    }

    /// Where `cluster` came from (`Auto` for anything the sorter produced).
    pub fn origin(&self, cluster: ClusterId) -> &UnitOrigin {
        self.origins.get(cluster.idx()).unwrap_or(&AUTO)
    }

    /// [`Session::origin`] as text: `Auto[<sorter>]` or `Sorrel[Algo:gmm]`.
    pub fn origin_label(&self, cluster: ClusterId) -> String {
        self.origin(cluster).label(&self.sorter)
    }

    /// Direct parents of `cluster` (the unit it was split from, or the units
    /// merged into it); walk transitively for the full lineage.
    pub fn parents(&self, cluster: ClusterId) -> &[ClusterId] {
        self.parents.get(cluster.idx()).map_or(&[], Vec::as_slice)
    }

    /// Direct parent unit IDs that were exported without a row in this dataset.
    pub fn missing_parent_unit_ids(&self, cluster: ClusterId) -> &[i64] {
        self.missing_parent_unit_ids
            .get(&cluster)
            .map_or(&[], Vec::as_slice)
    }

    /// Free-text note of `cluster` (empty when none).
    pub fn note(&self, cluster: ClusterId) -> &str {
        self.notes.get(cluster.idx()).map_or("", String::as_str)
    }

    /// The sorter named in `Auto[<sorter>]`; `"unknown"` if nothing set it.
    pub fn sorter(&self) -> &str {
        &self.sorter
    }

    /// Set the sorter name explicitly (`--sorter`); overrides a saved pin.
    pub fn set_sorter(&mut self, name: impl Into<String>) {
        self.sorter = name.into();
    }

    /// Fill in a detected sorter name (`unknown` when `None`), unless the
    /// saved annotations pinned one: detection never overrides a pin.
    pub fn fill_detected_sorter(&mut self, detected: Option<String>) {
        if self.provider.sorter().is_none() {
            self.sorter = detected.unwrap_or_else(|| "unknown".into());
        }
    }

    /// `tags` plus `tuned` when `cluster` is an Auto unit (it was edited but
    /// kept its identity), sorted and deduplicated. Callers that change an
    /// Auto unit's spikes in place use it for the new tag set.
    fn tune_tags(&self, cluster: ClusterId, mut tags: Vec<String>) -> Vec<String> {
        if *self.origin(cluster) == UnitOrigin::Auto {
            tags.push(TAG_TUNED.to_string());
        }
        tags.sort_unstable();
        tags.dedup();
        tags
    }

    /// phy `split_init` for one cluster: the `Split`s that give each of its
    /// original templates (beyond the most common one, which stays) a
    /// cluster of its own. Indices are local to the bucket as it shrinks,
    /// so the commands apply in order, e.g. as one batch.
    pub fn split_by_template_commands(&self, cluster: ClusterId) -> Vec<CurationCommand> {
        let mut rest = self.spike_templates(cluster).to_vec();
        let Some(keep) = self.primary_template(cluster) else {
            return Vec::new();
        };
        let mut others: Vec<u32> = rest.iter().copied().filter(|&t| t != keep).collect();
        others.sort_unstable();
        others.dedup();
        others
            .into_iter()
            .map(|t| {
                let spike_idx: Vec<u32> = (0..rest.len() as u32)
                    .filter(|&i| rest[i as usize] == t)
                    .collect();
                rest.retain(|&x| x != t);
                CurationCommand::Split {
                    cluster,
                    spike_idx,
                    new_cluster: ClusterId(0),
                    by: Method::Algo("split_init".into()),
                }
            })
            .collect()
    }

    /// phy custom label `key` of `cluster` (`:l key value`), stored as a
    /// `key=value` tag so it journals, undoes and follows merges and
    /// splits like any tag. After a merge the target's value wins.
    pub fn custom_label(&self, cluster: ClusterId, key: &str) -> Option<&str> {
        self.tags(cluster)
            .iter()
            .find_map(|t| t.strip_prefix(key)?.strip_prefix('='))
    }

    /// Every custom label key in use, sorted.
    pub fn custom_label_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .tags
            .iter()
            .flatten()
            .filter_map(|t| t.split_once('=').map(|(k, _)| k.to_string()))
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// The tag edit that sets custom label `key` to `value` on `cluster`
    /// (an empty value clears it). Keys are phy column names: letters,
    /// digits and `_`, and not one of phy's own label files.
    pub fn set_label_command(
        &self,
        cluster: ClusterId,
        key: &str,
        value: &str,
    ) -> Result<CurationCommand, String> {
        if key.is_empty()
            || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            || sorrel_io::kilosort::RESERVED_COLUMNS.contains(&key)
        {
            return Err(format!("{key:?} cannot be a label name"));
        }
        let prefix = format!("{key}=");
        let mut tags: Vec<String> = self
            .tags(cluster)
            .iter()
            .filter(|t| !t.starts_with(&prefix))
            .cloned()
            .collect();
        if !value.is_empty() {
            let tag = format!("{prefix}{value}");
            if !sorrel_io::kilosort::valid_tag(&tag) {
                return Err("label values cannot contain commas, tabs or newlines".into());
            }
            tags.push(tag);
        }
        Ok(CurationCommand::Tag { cluster, tags })
    }

    /// Split duplicates into a noise unit, retaining the tags the child
    /// inherits after the host applies the actor's provenance to the parent.
    pub fn dedup_split_commands(
        &self,
        cluster: ClusterId,
        spike_idx: Vec<u32>,
        new_cluster: ClusterId,
        actor: &Actor,
    ) -> [CurationCommand; 3] {
        let old = self.tags(cluster);
        let mut parent = match actor {
            Actor::Human => human_review_tags(old),
            _ => old.to_vec(),
        };
        if matches!(actor, Actor::Agent { .. }) && !parent.iter().any(|t| t == "src:agent") {
            parent.push("src:agent".into());
        }
        let mut tags = Vec::new();
        for tag in split_inherited_tags(&parent)
            .map(String::as_str)
            .chain(["duplicate"])
        {
            if !tags.iter().any(|t| t == tag) {
                tags.push(tag.to_owned());
            }
        }
        [
            CurationCommand::Split {
                cluster,
                spike_idx,
                new_cluster,
                by: Method::Algo("dedup".into()),
            },
            CurationCommand::Relabel {
                cluster: new_cluster,
                op: PhyLabelOp::SetNoise,
            },
            CurationCommand::Tag {
                cluster: new_cluster,
                tags,
            },
        ]
    }

    /// `cmd` as a human decision: preceded by retags that drop the touched
    /// clusters' `review:*` tags and add `src:human`, all in one undoable
    /// batch. Untagged clusters are left alone (sessions that never ran
    /// `sorrel auto` stay tag-free). Retags go first so a merge unions, and
    /// a split child inherits, the cleaned set.
    pub fn with_human_review(&self, cmd: CurationCommand) -> CurationCommand {
        #[cfg(feature = "native")]
        if self.bundle.is_some() {
            return cmd;
        }
        let children: &[CurationCommand] = match &cmd {
            CurationCommand::Batch { children } => children,
            CurationCommand::Undo | CurationCommand::Redo => return cmd,
            other => std::slice::from_ref(other),
        };
        let mut clusters = Vec::new();
        for c in children {
            match c {
                CurationCommand::Relabel { cluster, .. }
                | CurationCommand::Split { cluster, .. } => clusters.push(*cluster),
                CurationCommand::Merge { sources, target } => {
                    clusters.push(*target);
                    clusters.extend_from_slice(sources);
                }
                _ => {}
            }
        }
        clusters.sort_unstable();
        clusters.dedup();
        let mut out: Vec<CurationCommand> = clusters
            .into_iter()
            .filter_map(|c| {
                let old = self.tags(c);
                if old.is_empty() {
                    return None;
                }
                let tags = human_review_tags(old);
                (tags != old).then_some(CurationCommand::Tag { cluster: c, tags })
            })
            .collect();
        if out.is_empty() {
            return cmd;
        }
        match cmd {
            CurationCommand::Batch { children } => out.extend(children),
            other => out.push(other),
        }
        CurationCommand::Batch { children: out }
    }

    /// `cmd` (or each child of a `Batch`) as an agent edit: the touched
    /// clusters first gain `src:agent`, in the same undoable batch.
    pub fn with_agent_source(&self, cmd: CurationCommand) -> CurationCommand {
        #[cfg(feature = "native")]
        if self.bundle.is_some() {
            return cmd;
        }
        let kids: &[CurationCommand] = match &cmd {
            CurationCommand::Batch { children } => children,
            other => std::slice::from_ref(other),
        };
        let mut clusters = Vec::new();
        for c in kids {
            match c {
                CurationCommand::Relabel { cluster, .. }
                | CurationCommand::Split { cluster, .. } => clusters.push(*cluster),
                CurationCommand::Merge { sources, target } => {
                    clusters.push(*target);
                    clusters.extend_from_slice(sources);
                }
                _ => {}
            }
        }
        clusters.sort_unstable();
        clusters.dedup();
        let mut children: Vec<CurationCommand> = clusters
            .into_iter()
            .filter(|&c| c.0 < self.n_clusters())
            .filter(|&c| !self.tags(c).iter().any(|t| t == "src:agent"))
            .map(|cluster| {
                let mut tags = self.tags(cluster).to_vec();
                tags.push("src:agent".into());
                CurationCommand::Tag { cluster, tags }
            })
            .collect();
        if children.is_empty() {
            return cmd;
        }
        match cmd {
            CurationCommand::Batch { children: rest } => children.extend(rest),
            other => children.push(other),
        }
        CurationCommand::Batch { children }
    }

    /// Replace `cluster`'s tags, returning the previous set.
    fn swap_tags(&mut self, cluster: ClusterId, tags: Vec<String>) -> Vec<String> {
        if self.tags.len() <= cluster.idx() {
            if tags.is_empty() {
                return Vec::new();
            }
            self.tags.resize_with(cluster.idx() + 1, Vec::new);
        }
        std::mem::replace(&mut self.tags[cluster.idx()], tags)
    }

    /// Number of clusters currently addressable. Grows when a split allocates
    /// a fresh id; never shrinks (use [`Self::n_live_clusters`] or check
    /// `spike_times(c).is_empty()` to exclude emptied slots).
    #[inline]
    pub fn n_clusters(&self) -> u32 {
        self.cluster_index.n_clusters()
    }

    /// Number of clusters currently owning at least one spike.
    ///
    /// Matches phy's active cluster list (`np.unique(spike_clusters)`):
    /// emptied merge sources and sparse ID gaps keep their dense slot in
    /// `0..n_clusters()` for stable IDs and undo, but are not live units.
    pub fn n_live_clusters(&self) -> usize {
        (0..self.n_clusters())
            .filter(|&c| !self.spike_times(ClusterId(c)).is_empty())
            .count()
    }

    #[inline]
    pub fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
        self.cluster_index.spike_times(cluster)
    }

    pub fn unit_span(&self, cluster: ClusterId) -> SessionSpan {
        self.unit_spans
            .get(&cluster)
            .cloned()
            .unwrap_or_else(|| self.provider.unit_span(cluster))
    }

    pub(crate) fn combined_unit_span(
        &self,
        ids: impl IntoIterator<Item = ClusterId>,
    ) -> SessionSpan {
        let mut spans = ids.into_iter().map(|c| self.unit_span(c));
        let Some(first) = spans.next() else {
            return self.provider.session_span();
        };
        let others: Vec<_> = spans.filter(|s| s != &first).collect();
        first.union_with(&others)
    }

    #[inline]
    pub fn spike_amplitudes(&self, cluster: ClusterId) -> &[f32] {
        self.cluster_index.spike_amplitudes(cluster)
    }

    #[inline]
    pub fn spike_templates(&self, cluster: ClusterId) -> &[u32] {
        self.cluster_index.spike_templates(cluster)
    }

    /// The template most of this cluster's spikes were assigned to, or
    /// `None` when spike templates are not seeded. After merges a cluster
    /// spans several templates; the mode is what phy shows as "its"
    /// waveform.
    pub fn primary_template(&self, cluster: ClusterId) -> Option<u32> {
        let templates = self.spike_templates(cluster);
        if templates.is_empty() {
            return None;
        }
        let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for &t in templates {
            *counts.entry(t).or_insert(0) += 1;
        }
        // Ties resolve to the lowest id so the answer is deterministic.
        counts
            .into_iter()
            .max_by_key(|&(t, c)| (c, std::cmp::Reverse(t)))
            .map(|(t, _)| t)
    }

    /// Read-only access to the underlying `ClusterIndex` (used by the
    /// save-to-phy writer).
    #[inline]
    pub fn cluster_index(&self) -> &ClusterIndex {
        &self.cluster_index
    }

    /// Number of edits on the path to the head (the undo depth).
    #[inline]
    pub fn history_len(&self) -> usize {
        self.path(self.head).len()
    }

    /// Number of edits [`CurationCommand::Redo`] can walk down from the
    /// head (following the most recently visited child).
    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo_chain().len()
    }

    /// The commands on the path to the head, oldest first.
    pub fn history_commands(&self) -> impl Iterator<Item = &CurationCommand> {
        self.path(self.head)
            .into_iter()
            .map(|n| &self.nodes[n as usize].cmd)
    }

    /// The commands redo would apply, next-to-redo last.
    pub fn redo_commands(&self) -> impl Iterator<Item = &CurationCommand> {
        self.redo_chain()
            .into_iter()
            .rev()
            .map(|n| &self.nodes[n as usize].cmd)
    }

    /// The commands on the path to the head, oldest first, with every
    /// `Split.new_cluster` replaced by the id the index actually allocated
    /// (the journal stores a placeholder; see `apply_forward`). This is the
    /// list interchange writers need, since downstream tools must know
    /// which unit a split produced.
    pub fn applied_commands(&self) -> Vec<CurationCommand> {
        fn resolve<L: Copy>(cmd: &CurationCommand, inv: &InverseOp<L>) -> CurationCommand {
            match (cmd, inv) {
                (
                    CurationCommand::Split {
                        cluster,
                        spike_idx,
                        by,
                        ..
                    },
                    InverseOp::Split { record, .. },
                ) => CurationCommand::Split {
                    cluster: *cluster,
                    spike_idx: spike_idx.clone(),
                    new_cluster: record.new_cluster,
                    by: by.clone(),
                },
                (CurationCommand::Batch { children }, InverseOp::Batch { inverses }) => {
                    CurationCommand::Batch {
                        children: children
                            .iter()
                            .zip(inverses)
                            .map(|(c, i)| resolve(c, i))
                            .collect(),
                    }
                }
                _ => cmd.clone(),
            }
        }
        self.path(self.head)
            .into_iter()
            .map(|n| &self.nodes[n as usize])
            .map(|n| match &n.inverse {
                Some(inv) => resolve(&n.cmd, inv),
                None => n.cmd.clone(),
            })
            .collect()
    }

    // An event replacement can shift unrelated global indices. A snapshot
    // from before that change is meaningful again only after undoing it.
    fn current_inverse(&self, node: u64) -> Option<&InverseOp<P::Label>> {
        #[cfg(feature = "native")]
        if self
            .bundle
            .as_ref()
            .is_some_and(|b| node < b.rows_from(self.head))
        {
            return None;
        }
        self.nodes.get(node as usize)?.inverse.as_ref()
    }

    /// The clusters `node` changed, each with the global spike indices it held
    /// just before the node was applied: a merge's sources and target, a
    /// split's source, a batch's children (the first state seen per cluster).
    /// `None` for a node off the head path or one that moves no spikes.
    pub fn pre_edit_spikes(&self, node: u64) -> Option<Vec<(ClusterId, Vec<u32>)>> {
        // Children run in order, so the first snapshot of a cluster is its
        // entry state; a cluster a child split off did not exist at entry, and
        // a later child's snapshot of it holds spikes already listed under
        // their source.
        fn collect<L: Copy>(
            inv: &InverseOp<L>,
            out: &mut Vec<(ClusterId, Vec<u32>)>,
            born: &mut Vec<ClusterId>,
        ) {
            let mut push = |c: ClusterId, g: &[u32]| {
                if !born.contains(&c) && !out.iter().any(|(o, _)| *o == c) {
                    out.push((c, g.to_vec()));
                }
            };
            match inv {
                InverseOp::Split { record, .. } => {
                    let (c, g) = record.pre_source_membership();
                    push(c, g);
                    if !out.iter().any(|(o, _)| *o == record.new_cluster) {
                        born.push(record.new_cluster);
                    }
                }
                InverseOp::Batch { inverses } => {
                    inverses.iter().for_each(|k| collect(k, out, born));
                }
                _ => {
                    if let Some(record) = inv.merge_record() {
                        record.memberships().for_each(|(c, g)| push(c, g));
                    }
                }
            }
        }
        let inv = self.current_inverse(node)?;
        let mut out = Vec::new();
        collect(inv, &mut out, &mut Vec::new());
        (!out.is_empty()).then_some(out)
    }

    /// The latest node on the head's path that merged into `cluster` (as the
    /// target, alone or inside a batch): feed it to [`Self::pre_edit_spikes`]
    /// for the clusters as they were before the merge. `None` when no merge
    /// on the path targets it.
    pub fn last_merge_into(&self, cluster: ClusterId) -> Option<u64> {
        fn hits<L: Copy>(inv: &InverseOp<L>, c: ClusterId) -> bool {
            match inv {
                InverseOp::Batch { inverses } => inverses.iter().any(|k| hits(k, c)),
                _ => inv.merge_record().is_some_and(|record| {
                    let mut memberships = record.memberships();
                    memberships.next().is_some_and(|(target, _)| target == c)
                        && memberships.next().is_some()
                }),
            }
        }
        self.path(self.head).into_iter().rev().find(|&n| {
            self.current_inverse(n)
                .is_some_and(|inv| hits(inv, cluster))
        })
    }

    /// The clusters as they were just before the *last* merge into `cluster`
    /// inside `node` (a lone merge, or the final such child of a batch: an
    /// earlier child may already have merged into a source, and the pre-state
    /// of the whole batch would then split those spikes the wrong way).
    /// `None` when `node` is off the head's path or never merged into it.
    pub fn pre_merge_spikes(
        &self,
        node: u64,
        cluster: ClusterId,
    ) -> Option<Vec<(ClusterId, Vec<u32>)>> {
        fn last<L: Copy>(inv: &InverseOp<L>, c: ClusterId) -> Option<&MergeRecord> {
            match inv {
                InverseOp::Batch { inverses } => inverses.iter().rev().find_map(|k| last(k, c)),
                _ => {
                    // The record's first snapshot is the target's.
                    let record = inv.merge_record()?;
                    (record.memberships().next()?.0 == c).then_some(record)
                }
            }
        }
        let inv = self.current_inverse(node)?;
        let record = last(inv, cluster)?;
        Some(record.memberships().map(|(c, g)| (c, g.to_vec())).collect())
    }

    /// Whether [`Self::pre_edit_spikes`] has an answer for `node`, without
    /// copying any membership (the History hover asks every frame).
    pub fn has_pre_edit(&self, node: u64) -> bool {
        fn moves<L: Copy>(inv: &InverseOp<L>) -> bool {
            match inv {
                InverseOp::Split { .. } => true,
                InverseOp::Batch { inverses } => inverses.iter().any(moves),
                _ => inv.merge_record().is_some(),
            }
        }
        self.current_inverse(node).is_some_and(moves)
    }

    /// Node ids from the root down to `node` (empty for the root).
    fn path(&self, mut node: Option<u64>) -> Vec<u64> {
        let mut out = Vec::new();
        while let Some(n) = node {
            out.push(n);
            node = self.nodes[n as usize].parent;
        }
        out.reverse();
        out
    }

    fn redo_chain(&self) -> Vec<u64> {
        let mut out = Vec::new();
        let mut at = self.head;
        while let Some(c) = self.last_child[slot(at)] {
            out.push(c);
            at = Some(c);
        }
        out
    }

    /// Rebuild the action tree from the journal and check out its head:
    /// the records only build the tree, then the path from the root to the
    /// head is applied once. Bad records (a node whose parent is not an
    /// earlier node, a move to an unknown node) make replay fail.
    ///
    /// A node's `parent` is explicit, so a node that is not a child of the
    /// current head (its failed predecessor's head fixup never reached the
    /// journal) simply moves the head to its parent. If the final node
    /// cannot be applied either (a crash before that fixup), it is dropped
    /// from the redo path and the head fixup is journaled now.
    pub fn replay_journal(&mut self) -> Result<()>
    where
        P: ApplyPhyLabel,
    {
        anyhow::ensure!(
            !P::READ_ONLY || self.journal.n_records() == 0,
            "Janus bundles cannot replay Sorrel edits"
        );
        let mut target = self.head;
        // `(id, redo target of its parent before it)` while the last record is a node.
        let mut last_node = None;
        for rec in self.journal.replay()? {
            last_node = None;
            match rec {
                Record::Node { id, parent, .. } => {
                    if id != self.nodes.len() as u64 || parent.is_some_and(|p| p >= id) {
                        bail!("journal node {id} has parent {parent:?} outside the tree");
                    }
                    last_node = Some((id, self.last_child[slot(parent)]));
                    self.push_node(rec, None);
                    target = Some(id);
                }
                Record::Head { node } => {
                    if node.is_some_and(|n| n >= self.nodes.len() as u64) {
                        bail!("journal moves the head to unknown node {node:?}");
                    }
                    target = node;
                    self.visit(target);
                }
                Record::Seal { node, artifacts } => self.seals.push((node, artifacts)),
            }
        }
        if let Err(e) = self.move_to(target) {
            let Some((id, redo)) = last_node else {
                return Err(e);
            };
            log::warn!("journal node {id} does not apply ({e:#}); dropping it from the head");
            let parent = self.nodes[id as usize].parent;
            self.last_child[slot(parent)] = redo;
            self.move_to(parent)?;
            self.journal.append(&Record::Head { node: self.head })?;
        }
        // The saved state: the newest seal of the files on disk, else the
        // root; without that hash (non-phy backends) the session opens clean.
        self.saved = match self.top_artifacts {
            Some(top) => self
                .seals
                .iter()
                .rev()
                .find(|s| s.1 == top)
                .and_then(|s| s.0),
            None => self.head,
        };
        Ok(())
    }

    /// Add a node record to the tree (not applied) and make it its parent's
    /// most recent child.
    fn push_node(&mut self, rec: Record, bundle_key: Option<u64>) {
        let Record::Node { id, parent, .. } = rec else {
            unreachable!("push_node takes nodes")
        };
        let key = bundle_key.unwrap_or_else(|| record_hash(self.key(parent), &rec));
        let Record::Node {
            actor, ts_ms, cmd, ..
        } = rec
        else {
            unreachable!()
        };
        self.nodes.push(Node {
            parent,
            actor,
            ts_ms,
            cmd,
            key,
            inverse: None,
        });
        self.last_child.push(None);
        self.last_child[slot(parent)] = Some(id);
    }

    /// Make every node on the path to `node` its parent's most recent child.
    fn visit(&mut self, node: Option<u64>) {
        let path = self.path(node);
        let mut parent = None;
        for n in path {
            self.last_child[slot(parent)] = Some(n);
            parent = Some(n);
        }
    }

    /// Revert to the lowest common ancestor of the head and `target`, then
    /// apply forward down to `target`. Never touches the journal. On a
    /// failed apply the head stays at the last node applied.
    fn move_to(&mut self, target: Option<u64>) -> Result<()>
    where
        P: ApplyPhyLabel,
    {
        let from = self.path(self.head);
        let to = self.path(target);
        let common = from.iter().zip(&to).take_while(|(a, b)| a == b).count();
        for &n in from[common..].iter().rev() {
            let node = &mut self.nodes[n as usize];
            let inv = node
                .inverse
                .take()
                .expect("nodes on the head path hold inverses");
            self.head = node.parent;
            self.apply_inverse(inv);
            #[cfg(feature = "native")]
            if let Some(bundle) = &mut self.bundle {
                bundle.rewind(n, self.provider.janus_mut().unwrap());
            }
        }
        for &n in &to[common..] {
            // Taken out for the apply, so a large payload is never cloned.
            let cmd = std::mem::replace(&mut self.nodes[n as usize].cmd, CurationCommand::Undo);
            let applied = self.apply_forward(&cmd);
            let node = &mut self.nodes[n as usize];
            node.cmd = cmd;
            node.inverse = Some(applied?);
            #[cfg(feature = "native")]
            if let Some(bundle) = &mut self.bundle {
                bundle.restore(n, self.provider.janus_mut().unwrap());
            }
            self.head = Some(n);
        }
        self.visit(target);
        Ok(())
    }

    fn ensure_editable(&self) -> Result<()>
    where
        P: ApplyPhyLabel,
    {
        #[cfg(feature = "native")]
        if self.bundle.is_some() {
            return Ok(());
        }
        anyhow::ensure!(
            !P::READ_ONLY,
            "read-only session; open and seed the Janus bundle first"
        );
        Ok(())
    }

    /// Check out `target` (`None` = the root) as a journaled head move.
    /// Refused on a remote guest: only `Undo`/`Redo` are forwarded, so a jump
    /// would leave the host's tree behind.
    pub fn checkout(&mut self, target: Option<u64>) -> Result<()>
    where
        P: ApplyPhyLabel,
    {
        self.ensure_editable()?;
        if self.record_sink.is_some() {
            bail!("history jumps aren't available on a remote guest yet");
        }
        self.move_head(target, None)
    }

    /// [`Self::checkout`]; `forwarded` (the `Undo`/`Redo` that asked for the
    /// move) goes to the record sink.
    fn move_head(&mut self, target: Option<u64>, forwarded: Option<&CurationCommand>) -> Result<()>
    where
        P: ApplyPhyLabel,
    {
        if target.is_some_and(|n| n >= self.nodes.len() as u64) {
            bail!("no node {target:?} in the action tree");
        }
        if target == self.head {
            return Ok(());
        }
        #[cfg(feature = "native")]
        let cache_state = self.cache_dataset_dir().map(|_| {
            (
                self.version(),
                self.cluster_index.n_spikes() as u64,
                (0..self.n_clusters())
                    .map(|c| self.cache_identity(ClusterId(c)))
                    .collect(),
            )
        });
        self.journal.append(&Record::Head { node: target })?;
        if let (Some(sink), Some(cmd)) = (&mut self.record_sink, forwarded) {
            sink(cmd);
        }
        let moved = self.move_to(target);
        let moved = moved.map_err(|e| self.fix_journal_head(e));
        #[cfg(feature = "native")]
        if let Some((prev, n_before, affected)) = cache_state {
            self.record_cache_invalidation(prev, self.version(), n_before, affected);
        }
        moved
    }

    /// After a failed apply, journal where the head really is, so replay does
    /// not end on the failed node. Returns `e`; if the fixup cannot be written
    /// either, that is added to it (replay copes: see [`Self::replay_journal`]).
    fn fix_journal_head(&mut self, e: anyhow::Error) -> anyhow::Error {
        match self.journal.append(&Record::Head { node: self.head }) {
            Ok(()) => e,
            Err(j) => anyhow::anyhow!("{e:#}; and the journal head could not be corrected: {j:#}"),
        }
    }

    /// Durably journal then apply, as a human edit (see [`Self::dispatch_as`]).
    pub fn dispatch(&mut self, cmd: CurationCommand) -> Result<()>
    where
        P: ApplyPhyLabel,
    {
        self.dispatch_as(Actor::Human, cmd)
    }

    /// Durably journal then apply on disk-backed sessions. Janus edits are
    /// staged in memory and published only by an explicit bundle save.
    ///
    /// A forward command becomes a new child of the head (a new branch when
    /// the head already has children). `Undo` checks out the parent and
    /// `Redo` the most recently visited child; either is a no-op (nothing
    /// journaled) at the end of its walk.
    pub fn dispatch_as(&mut self, actor: Actor, cmd: CurationCommand) -> Result<()>
    where
        P: ApplyPhyLabel,
    {
        self.ensure_editable()?;
        match cmd {
            CurationCommand::Undo => {
                let Some(h) = self.head else { return Ok(()) };
                let parent = self.nodes[h as usize].parent;
                return self.move_head(parent, Some(&cmd));
            }
            CurationCommand::Redo => {
                let Some(c) = self.last_child[slot(self.head)] else {
                    return Ok(());
                };
                return self.move_head(Some(c), Some(&cmd));
            }
            _ => {}
        }
        #[cfg(feature = "native")]
        if self.bundle.is_some() {
            return self.dispatch_bundle(actor, cmd, None);
        }
        // Fail closed before anything reaches the journal.
        self.check_gate(&cmd)?;
        #[cfg(feature = "native")]
        let cache_state = self.cache_dataset_dir().map(|_| {
            (
                self.version(),
                self.cluster_index.n_spikes() as u64,
                self.cache_identities_for_command(&cmd),
            )
        });
        let id = self.nodes.len() as u64;
        let rec = Record::Node {
            id,
            parent: self.head,
            actor,
            ts_ms: self.fixed_clock_ms.unwrap_or_else(now_ms),
            cmd,
        };
        self.journal.append(&rec)?;
        if let (Some(sink), Record::Node { cmd, .. }) = (&mut self.record_sink, &rec) {
            sink(cmd);
        }
        let redo_target = self.last_child[slot(self.head)];
        self.push_node(rec, None);
        let cmd = std::mem::replace(&mut self.nodes[id as usize].cmd, CurationCommand::Undo);
        let applied = self.apply_forward(&cmd);
        self.nodes[id as usize].cmd = cmd;
        match applied {
            Ok(inv) => self.nodes[id as usize].inverse = Some(inv),
            Err(e) => {
                // The node stays in the tree, off the head's path, and is
                // never where Redo goes.
                self.last_child[slot(self.head)] = redo_target;
                return Err(self.fix_journal_head(e));
            }
        }
        self.head = Some(id);
        #[cfg(feature = "native")]
        if let Some((prev, n_before, affected)) = cache_state {
            self.record_cache_invalidation(prev, self.version(), n_before, affected);
        }
        Ok(())
    }

    /// Apply the forward op AND return its inverse. Capturing the inverse
    /// inline (rather than as a separate pass) means we read state once
    /// before the mutation and once after — which matters for merge/split
    /// where the cluster_index records the affected snapshots.
    fn apply_forward(&mut self, cmd: &CurationCommand) -> Result<InverseOp<P::Label>>
    where
        P: ApplyPhyLabel,
    {
        #[cfg(all(test, feature = "native"))]
        ensure!(!self.fail_apply, "injected apply failure");
        match cmd {
            CurationCommand::AddSpikes(batch) => {
                self.check_add_spikes_gate(cmd)?;
                let record = self.cluster_index.add_spikes(batch)?;
                // Auto units that gained spikes are tuned; undo restores their tags.
                let mut touched = batch.clusters.clone();
                touched.sort_unstable();
                touched.dedup();
                let mut prev_tags = Vec::new();
                for c in touched {
                    if *self.origin(c) == UnitOrigin::Auto {
                        let tuned = self.tune_tags(c, self.tags(c).to_vec());
                        prev_tags.push((c, self.swap_tags(c, tuned)));
                    }
                }
                Ok(InverseOp::AddSpikes { record, prev_tags })
            }
            CurationCommand::Batch { children } => {
                let mut inverses = Vec::with_capacity(children.len());
                for child in children {
                    debug_assert!(
                        !matches!(
                            child,
                            CurationCommand::Undo
                                | CurationCommand::Redo
                                | CurationCommand::Batch { .. }
                        ),
                        "Batch children must be forward, non-nested"
                    );
                    match self.apply_forward(child) {
                        Ok(inv) => inverses.push(inv),
                        Err(e) => {
                            // Roll back the children already applied.
                            for inv in inverses.into_iter().rev() {
                                self.apply_inverse(inv);
                            }
                            return Err(e);
                        }
                    }
                }
                Ok(InverseOp::Batch { inverses })
            }
            #[cfg(feature = "native")]
            other if other.is_bundle_command() => self.apply_bundle_step(other, None),
            other => Ok(self.apply_simple(other)),
        }
    }

    /// Fail closed before a live command reaches the journal: cluster ids and
    /// split indices must be valid ([`Self::check_ids`]) and AddSpikes must
    /// pass its provider gate.
    fn check_gate(&self, cmd: &CurationCommand) -> Result<()> {
        self.check_ids(cmd)?;
        self.check_add_spikes_gate(cmd)
    }

    /// AddSpikes is only valid on a phy-directory provider with no remote
    /// record sink (a sink would have to carry the payload).
    fn check_add_spikes_gate(&self, cmd: &CurationCommand) -> Result<()> {
        match cmd {
            CurationCommand::AddSpikes(batch) => {
                if self.provider.phy_dir().is_none() {
                    bail!("AddSpikes needs a phy/Kilosort directory provider");
                }
                if self.record_sink.is_some() {
                    bail!("AddSpikes is not supported on a session with a remote record sink");
                }
                self.cluster_index.check_add_spikes(batch)
            }
            CurationCommand::Batch { children } => children
                .iter()
                .try_for_each(|c| self.check_add_spikes_gate(c)),
            _ => Ok(()),
        }
    }

    /// Refuse cluster ids at or past `limit` and splits that are not a proper
    /// subset of their cluster's spikes, for every caller (GUI, MCP, guests,
    /// imports) before anything is journaled. Replay does not run this, so old
    /// journals with such no-op records still open.
    fn check_ids(&self, cmd: &CurationCommand) -> Result<()> {
        let mut st = IdCheck {
            limit: self.n_clusters() as usize,
            sizes: HashMap::new(),
        };
        self.check_ids_in(cmd, &mut st)
    }

    /// [`Self::check_ids`] walking a batch in order: `st` tracks the ids
    /// earlier splits allocated and every cluster's size after the earlier
    /// children, so a split of a batch-allocated child (or a second split of
    /// one cluster) is checked against its real membership.
    fn check_ids_in(&self, cmd: &CurationCommand, st: &mut IdCheck) -> Result<()> {
        let id = |c: &ClusterId, st: &IdCheck| {
            if c.idx() < st.limit {
                Ok(())
            } else {
                Err(anyhow::anyhow!("cluster {} does not exist", c.0))
            }
        };
        let size = |c: ClusterId, st: &IdCheck| {
            st.sizes.get(&c).copied().unwrap_or_else(|| {
                if c.0 < self.n_clusters() {
                    self.spike_times(c).len()
                } else {
                    0
                }
            })
        };
        match cmd {
            CurationCommand::Relabel { cluster, .. }
            | CurationCommand::Note { cluster, .. }
            | CurationCommand::Tag { cluster, .. } => id(cluster, st),
            CurationCommand::Merge { sources, target } => {
                sources.iter().chain([target]).try_for_each(|c| id(c, st))?;
                let moved: usize = sources
                    .iter()
                    .filter(|s| *s != target)
                    .map(|&s| size(s, st))
                    .sum();
                let grown = size(*target, st) + moved;
                for &s in sources.iter().filter(|s| *s != target) {
                    st.sizes.insert(s, 0);
                }
                st.sizes.insert(*target, grown);
                Ok(())
            }
            CurationCommand::Split {
                cluster, spike_idx, ..
            } => {
                id(cluster, st)?;
                let n = size(*cluster, st);
                let mut idx = spike_idx.clone();
                idx.sort_unstable();
                idx.dedup();
                if idx.is_empty() || idx.len() >= n || idx.last().is_some_and(|&i| i as usize >= n)
                {
                    bail!(
                        "a split must move some but not all of cluster {}'s {n} spikes",
                        cluster.0
                    );
                }
                // The index allocates the child at the tail.
                st.sizes.insert(*cluster, n - idx.len());
                st.sizes.insert(ClusterId(st.limit as u32), idx.len());
                st.limit += 1;
                Ok(())
            }
            CurationCommand::Batch { children } => {
                children.iter().try_for_each(|c| self.check_ids_in(c, st))
            }
            #[cfg(feature = "native")]
            cmd if cmd.is_bundle_command() => {
                bail!("Janus commands require a seeded bundle session")
            }
            _ => Ok(()),
        }
    }

    /// The infallible forward ops (everything but `Batch` and `AddSpikes`).
    fn apply_simple(&mut self, cmd: &CurationCommand) -> InverseOp<P::Label>
    where
        P: ApplyPhyLabel,
    {
        match cmd {
            CurationCommand::Relabel { cluster, op } => {
                let prev = self.label(*cluster).unwrap_or_default();
                if let Some(slot) = self.labels.get_mut(cluster.idx()) {
                    *slot = P::label_from_op(*op);
                }
                InverseOp::Relabel {
                    cluster: *cluster,
                    prev,
                }
            }
            CurationCommand::Merge { sources, target } => {
                // A target listed among its sources is not its own parent
                // (the index already skips the self-move).
                let sources: Vec<ClusterId> =
                    sources.iter().copied().filter(|s| s != target).collect();
                let sources = &sources[..];
                // Capture pre-merge labels so undo can restore them, then clear
                // the emptied sources so they do not keep stale labels (e.g.
                // `noise` or `good`) after being merged away.
                let labels: Vec<(ClusterId, P::Label)> = sources
                    .iter()
                    .map(|&s| (s, self.label(s).unwrap_or_default()))
                    .collect();
                for &s in sources {
                    if let Some(slot) = self.labels.get_mut(s.idx()) {
                        *slot = P::Label::default();
                    }
                }
                // The merged unit carries every source's provenance.
                let mut union = self.tags(*target).to_vec();
                for &s in sources {
                    union.extend_from_slice(self.tags(s));
                }
                union.sort_unstable();
                union.dedup();
                let union = self.tune_tags(*target, union);
                let target_tags = (*target, self.swap_tags(*target, union));
                // Direct lineage: the sources join the target's parents.
                let mut parents = self.parents(*target).to_vec();
                for s in sources {
                    if !parents.contains(s) {
                        parents.push(*s);
                    }
                }
                let target_parents = set_slot(&mut self.parents, *target, parents);
                // Source notes survive as `#<id>: <note>` lines on the target.
                // A line the target already has is skipped, so replay stays clean.
                let mut note = self.note(*target).to_string();
                for &s in sources {
                    let text = self.note(s);
                    if text.is_empty() {
                        continue;
                    }
                    let line = format!("#{}: {text}", s.0);
                    if !format!("\n{note}\n").contains(&format!("\n{line}\n")) {
                        if !note.is_empty() {
                            note.push('\n');
                        }
                        note.push_str(&line);
                    }
                }
                let target_note = set_slot(&mut self.notes, *target, note);
                let span = self
                    .combined_unit_span(std::iter::once(*target).chain(sources.iter().copied()));
                let target_span = if span != self.unit_span(*target) {
                    self.unit_spans.insert(*target, span)
                } else {
                    self.unit_spans.get(target).cloned()
                };
                let record = self.cluster_index.merge(sources, *target);
                InverseOp::Merge {
                    labels,
                    target_tags,
                    target_parents,
                    target_note,
                    target_span,
                    record,
                }
            }
            CurationCommand::Split {
                cluster,
                spike_idx,
                new_cluster: _,
                by,
            } => {
                // We auto-allocate a fresh cluster id rather than honouring
                // the requested `new_cluster` field — the on-disk schema
                // captures user intent ("split this cluster"), but the
                // physical id is determined by the index that performs the
                // mutation, which guarantees no collision after replay.
                let record = self.cluster_index.split(*cluster, spike_idx);
                // The child inherits the parent's provenance but not its
                // tuned/split markers; it is a sorrel unit with one parent.
                let parent_tags = self.tags(*cluster).to_vec();
                let inherited = split_inherited_tags(&parent_tags).cloned().collect();
                let child = record.new_cluster;
                let span = self.unit_span(*cluster);
                if span != self.provider.unit_span(child) {
                    self.unit_spans.insert(child, span);
                }
                self.swap_tags(child, inherited);
                set_slot(&mut self.origins, child, UnitOrigin::Sorrel(by.clone()));
                set_slot(&mut self.parents, child, vec![*cluster]);
                // A label slot for the child, unsorted until reviewed: without one
                // `label(child)` is `None`, so the unit is neither listed nor saved.
                set_slot(&mut self.labels, child, P::Label::default());
                set_slot(&mut self.notes, child, String::new());
                if *self.origin(*cluster) == UnitOrigin::Auto {
                    let mut marked = parent_tags.clone();
                    marked.push(TAG_SPLIT.to_string());
                    marked.sort_unstable();
                    marked.dedup();
                    self.swap_tags(*cluster, marked);
                }
                InverseOp::Split {
                    record,
                    parent_tags,
                }
            }
            CurationCommand::Note { cluster, text } => InverseOp::Note {
                cluster: *cluster,
                prev: set_slot(&mut self.notes, *cluster, text.clone()),
            },
            CurationCommand::Tag { cluster, tags } => InverseOp::Tag {
                cluster: *cluster,
                prev: self.swap_tags(*cluster, tags.clone()),
            },
            CurationCommand::Batch { .. } | CurationCommand::AddSpikes(_) => {
                unreachable!("handled by apply_forward")
            }
            CurationCommand::Undo | CurationCommand::Redo => {
                debug_assert!(false, "Undo/Redo handled by caller, not apply_forward");
                InverseOp::None
            }
            #[cfg(feature = "native")]
            _ => unreachable!("Janus commands handled by apply_forward"),
        }
    }

    fn apply_inverse(&mut self, inv: InverseOp<P::Label>) {
        match inv {
            InverseOp::None => {}
            #[cfg(feature = "native")]
            InverseOp::Component {
                id,
                events,
                selected,
            } => {
                self.replace_janus_component(id, &events, selected)
                    .expect("the preceding active component was valid");
            }
            #[cfg(feature = "native")]
            InverseOp::Refit {
                added,
                events,
                selections,
            } => {
                let model = self.provider.janus_mut().unwrap();
                model
                    .replace_events(None, &added, &events)
                    .expect("the preceding active fits were valid");
                for (id, value) in selections {
                    model.swap_selection(id, value);
                }
                self.rebuild_janus();
            }
            InverseOp::Relabel { cluster, prev } => {
                if let Some(slot) = self.labels.get_mut(cluster.idx()) {
                    *slot = prev;
                }
            }
            #[cfg(feature = "native")]
            InverseOp::JanusMerge(record) => {
                self.sync_merge(&record, None);
                self.cluster_index.unmerge(record);
            }
            InverseOp::Merge {
                labels,
                target_tags,
                target_parents,
                target_note,
                target_span,
                record,
            } => {
                self.swap_tags(target_tags.0, target_tags.1);
                set_slot(&mut self.parents, target_tags.0, target_parents);
                set_slot(&mut self.notes, target_tags.0, target_note);
                if let Some(span) = target_span {
                    self.unit_spans.insert(target_tags.0, span);
                } else {
                    self.unit_spans.remove(&target_tags.0);
                }
                self.cluster_index.unmerge(record);
                for (c, l) in labels {
                    if let Some(slot) = self.labels.get_mut(c.idx()) {
                        *slot = l;
                    }
                }
            }
            InverseOp::Split {
                record,
                parent_tags,
            } => {
                let child = record.new_cluster;
                #[cfg(feature = "native")]
                if self.bundle.is_some() {
                    self.undo_bundle_split(record.source, child);
                }
                self.unit_spans.remove(&child);
                self.swap_tags(child, Vec::new());
                set_slot(&mut self.origins, child, UnitOrigin::Auto);
                set_slot(&mut self.parents, child, Vec::new());
                self.labels.truncate(child.idx());
                set_slot(&mut self.notes, child, String::new());
                self.swap_tags(record.source, parent_tags);
                self.cluster_index.unsplit(record);
            }
            InverseOp::Note { cluster, prev } => {
                set_slot(&mut self.notes, cluster, prev);
            }
            InverseOp::Tag { cluster, prev } => {
                self.swap_tags(cluster, prev);
            }
            InverseOp::AddSpikes { record, prev_tags } => {
                for (c, tags) in prev_tags {
                    self.swap_tags(c, tags);
                }
                self.cluster_index.remove_added(record)
            }
            InverseOp::Batch { inverses } => {
                // Reverse order: undo the last-applied child first so each
                // step rolls back exactly the state it had overwritten.
                for inv in inverses.into_iter().rev() {
                    self.apply_inverse(inv);
                }
            }
        }
    }

    #[cfg(feature = "native")]
    fn record_cache_invalidation(
        &mut self,
        prev_head: u64,
        new_head: u64,
        n_spikes: u64,
        clusters: Vec<CacheClusterIdentity>,
    ) {
        if prev_head == new_head {
            return;
        }
        if self.cache_invalidations.len() == MAX_CACHE_INVALIDATIONS {
            self.cache_invalidations.pop_front();
        }
        self.cache_invalidations.push_back(CacheInvalidation {
            prev_head,
            new_head,
            n_spikes,
            clusters,
        });
    }

    #[cfg(feature = "native")]
    fn cache_identities_for_command(&self, cmd: &CurationCommand) -> Vec<CacheClusterIdentity> {
        let clusters = match cmd {
            c if touches_all(c) => (0..self.n_clusters()).map(ClusterId).collect(),
            forward => affected_clusters(forward),
        };
        clusters
            .into_iter()
            .filter(|cluster| cluster.0 < self.n_clusters())
            .map(|cluster| self.cache_identity(cluster))
            .collect()
    }

    #[cfg(feature = "native")]
    fn cache_identity(&self, cluster: ClusterId) -> CacheClusterIdentity {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"sorrel-pc-subspace-cluster-spikes-v1");
        // The cluster's own bucket of global indices, ascending.
        let indices = self.cluster_index.global_indices(cluster);
        for &global_idx in indices {
            hasher.update(&(global_idx as u64).to_le_bytes());
        }
        let count = indices.len();
        CacheClusterIdentity {
            cluster,
            spike_count: count,
            cluster_spike_fingerprint: *hasher.finalize().as_bytes(),
        }
    }
}

/// Review-queue ordering (see [`crate::proposers::attention_with`]).
#[cfg(feature = "native")]
impl<P: DataProvider> Session<P> {
    /// `(score, reasons)` of how much `cluster` needs a human. Ranks every
    /// merge/split to find this cluster's share, so use
    /// [`Self::attention_all`] (or `proposers::attention_all` with
    /// suggestions you already hold) when scoring more than one.
    pub fn attention(&self, cluster: ClusterId) -> (f32, Vec<&'static str>) {
        let (merges, splits) = self.all_suggestions();
        let globals = crate::proposers::cluster_globals(self, cluster);
        crate::proposers::attention_with(self, cluster, &globals, &merges, &splits)
    }

    /// Attention of every non-empty cluster, highest first; suggestions are
    /// computed once.
    pub fn attention_all(&self) -> Vec<(ClusterId, f32, Vec<&'static str>)> {
        let (merges, splits) = self.all_suggestions();
        crate::proposers::attention_all(self, &merges, &splits)
    }

    /// Untruncated merge and split suggestions (default thresholds).
    fn all_suggestions(
        &self,
    ) -> (
        Vec<crate::suggest::MergeCandidate>,
        Vec<crate::suggest::SplitCandidate>,
    ) {
        let cfg = crate::suggest::SuggestConfig {
            top_merges: usize::MAX,
            top_splits: usize::MAX,
            ..Default::default()
        };
        (
            crate::suggest::rank_merge_candidates(self, &cfg),
            crate::suggest::rank_split_candidates(self, &cfg),
        )
    }
}

/// Commands whose cache effect is not confined to named clusters.
#[cfg(feature = "native")]
fn touches_all(cmd: &CurationCommand) -> bool {
    match cmd {
        CurationCommand::Undo | CurationCommand::Redo | CurationCommand::AddSpikes(_) => true,
        CurationCommand::Batch { children } => children.iter().any(touches_all),
        _ => false,
    }
}

#[cfg(feature = "native")]
fn affected_clusters(cmd: &CurationCommand) -> Vec<ClusterId> {
    let mut out = Vec::new();
    collect_affected_clusters(cmd, &mut out);
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(feature = "native")]
fn collect_affected_clusters(cmd: &CurationCommand, out: &mut Vec<ClusterId>) {
    match cmd {
        CurationCommand::Relabel { cluster, .. } | CurationCommand::Note { cluster, .. } => {
            out.push(*cluster);
        }
        CurationCommand::Merge { sources, target } => {
            out.push(*target);
            out.extend(sources.iter().copied());
        }
        CurationCommand::Split { cluster, .. } => out.push(*cluster),
        CurationCommand::Batch { children } => {
            for child in children {
                collect_affected_clusters(child, out);
            }
        }
        // Tags never touch spikes. Bundle commands never use a disk cache.
        _ => {}
    }
}

/// Compile-time assertion: `Session<P>` is `Send + Sync` whenever the
/// underlying provider is. The rayon-parallel suggester / quality loops
/// borrow `&Session` across worker threads, so this needs to stay true.
/// Regressions (e.g. adding a non-Send field to Session) will surface as
/// a compile error here instead of a runtime failure in the UI.
#[cfg(feature = "native")]
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Session<sorrel_io::KilosortProvider>>();
};

#[cfg(feature = "native")]
mod janus {
    use super::*;
    use crate::bundle::{BundleJournal, BundleRecord};
    use crate::{DuplicateMode, NoteTarget};
    use anyhow::{ensure, Context};
    use sorrel_io::janus::{Alternative, Event, Note};
    use sorrel_io::{GenerativeProvider, JanusBundleProvider};
    use std::collections::{BTreeSet, HashSet};

    mod refit;

    #[derive(Default)]
    struct Applied {
        records: Vec<BundleRecord>,
        notes: Vec<Note>,
    }

    // A matched standalone note moves from its original slot to journal order.
    // Keep only the inactive version here (standalone on-path, merged off-path).
    struct PairedNote {
        index: usize,
        inactive: Note,
    }

    struct RefitEvidence {
        component_id: i64,
        alternatives: Option<Vec<Alternative>>,
        // Nonempty component patches already manage selection in InverseOp::Refit.
        evidence_only: bool,
        selection: Option<Option<u32>>,
    }

    // A tree node can represent several wire records. Keep exactly one copy
    // of their envelopes on the active path or parked at the undone node.
    struct BundleNode {
        record_start: usize,
        note_start: usize,
        paired: Option<Box<PairedNote>>,
        rows_from: u64,
        parked: Option<Box<Applied>>,
        touched: Vec<ClusterId>,
        evidence: Option<Box<RefitEvidence>>,
    }

    struct Staged<L: Copy> {
        record: Record,
        node: BundleNode,
        key: u64,
        undo: InverseOp<L>,
    }

    impl BundleNode {
        fn swap_evidence(&mut self, model: &mut JanusBundleProvider) {
            if let Some(evidence) = &mut self.evidence {
                let id = evidence.component_id;
                evidence.alternatives =
                    model.swap_refit_alternatives(id, evidence.alternatives.take());
                if evidence.evidence_only {
                    evidence.selection = model.swap_selection(id, evidence.selection);
                }
            }
        }

        fn apply_pair(&mut self, notes: &mut [Note]) {
            if let Some(pair) = &mut self.paired {
                std::mem::swap(&mut notes[pair.index], &mut pair.inactive);
                notes[pair.index..].rotate_left(1);
            }
        }
    }

    pub(super) struct BundleState {
        journal: BundleJournal,
        active: Applied,
        nodes: Vec<BundleNode>,
        // Reserved even when paired: undo and alternate branches must still skip them.
        standalone: BTreeSet<u64>,
        // Fitted units are dense. Only split units need a translation table.
        fitted: u32,
        split_units: Vec<i32>,
        split_clusters: HashMap<i32, ClusterId>,
        // A high-water mark, not a cursor: branching cannot recycle refit IDs.
        max_event_id: i64,
        max_trial_id: std::sync::OnceLock<i64>,
        refit_bounds: HashMap<i64, std::ops::Range<u64>>,
    }

    impl BundleState {
        fn remember_refit(&mut self, cmd: &CurationCommand) {
            match cmd {
                CurationCommand::Batch { children } => {
                    for child in children {
                        self.remember_refit(child);
                    }
                }
                CurationCommand::ApplyRefitPatch {
                    component_id,
                    new_events,
                    ..
                } => {
                    for e in new_events {
                        self.max_event_id = self.max_event_id.max(e.event_id);
                        if let Some(id) = e.component_id.or(*component_id).filter(|&id| id != -1) {
                            let tick = e.sample_index as u64;
                            let span = self.refit_bounds.entry(id).or_insert(tick..tick + 1);
                            span.start = span.start.min(tick);
                            span.end = span.end.max(tick + 1);
                        }
                    }
                }
                _ => {}
            }
        }

        fn cluster(&self, unit: i32) -> Option<ClusterId> {
            if (unit as u32) < self.fitted {
                Some(ClusterId(unit as u32))
            } else {
                self.split_clusters.get(&unit).copied()
            }
        }

        fn unit(&self, cluster: ClusterId) -> Option<i32> {
            if cluster.0 < self.fitted {
                Some(cluster.0 as i32)
            } else {
                self.split_units
                    .get((cluster.0 - self.fitted) as usize)
                    .copied()
            }
        }

        fn next_seq(&self) -> Result<u64> {
            self.active
                .records
                .last()
                .map_or(0, |r| r.seq)
                .max(self.standalone.last().copied().unwrap_or(0))
                .checked_add(1)
                .context("Janus journal sequence exhausted")
        }

        pub(super) fn rows_from(&self, head: Option<u64>) -> u64 {
            head.map_or(0, |id| self.nodes[id as usize].rows_from)
        }

        fn pair_note(
            &self,
            record: &BundleRecord,
            note: &mut Option<Note>,
        ) -> Result<Option<Box<PairedNote>>> {
            let seq = record.seq;
            if !self.standalone.contains(&seq) {
                return Ok(None);
            }
            let journal = note
                .take()
                .with_context(|| format!("note at seq {seq} conflicts with {}", record.kind))?;
            let (index, mirror) = self
                .active
                .notes
                .iter()
                .enumerate()
                .find(|(_, n)| n.seq == Some(seq))
                .expect("an increasing sequence cannot already be paired");
            let inactive = journal.with_mirror(mirror)?;
            Ok(Some(Box::new(PairedNote { index, inactive })))
        }

        pub(super) fn rewind(&mut self, id: u64, model: &mut JanusBundleProvider) {
            let node = &mut self.nodes[id as usize];
            node.swap_evidence(model);
            node.parked = Some(Box::new(Applied {
                records: self.active.records.split_off(node.record_start),
                notes: self.active.notes.split_off(node.note_start),
            }));
            if let Some(pair) = &mut node.paired {
                self.active.notes[pair.index..].rotate_right(1);
                std::mem::swap(&mut self.active.notes[pair.index], &mut pair.inactive);
            }
        }

        pub(super) fn restore(&mut self, id: u64, model: &mut JanusBundleProvider) {
            let node = &mut self.nodes[id as usize];
            node.swap_evidence(model);
            let parked = node.parked.take().expect("off-path node");
            node.apply_pair(&mut self.active.notes);
            self.active.records.extend(parked.records);
            self.active.notes.extend(parked.notes);
        }
    }

    impl Session<JanusBundleProvider> {
        pub(crate) fn seed_bundle(&mut self) -> Result<()> {
            ensure!(self.bundle.is_none(), "Janus session already seeded");
            let journal = self.journal.open_bundle_log()?;
            let count = journal.records().len();
            self.cluster_index.seed_janus_waveforms(&self.provider)?;
            let max_event_id = self.cluster_index.rebuild_janus(&self.provider, ClusterId);

            let mut active = Applied {
                records: Vec::with_capacity(count),
                notes: Vec::with_capacity(self.provider.notes().len()),
            };
            let mut standalone = BTreeSet::new();
            let mut mirrors = HashMap::new();
            for note in self.provider.notes() {
                if let Some(seq) = note.seq {
                    // Standalone notes can also carry a journal envelope.
                    // Only a matching entry in this sidecar makes a mirror.
                    if journal
                        .records()
                        .binary_search_by_key(&seq, |r| r.seq)
                        .is_ok()
                    {
                        mirrors.insert(seq, note.clone());
                        continue;
                    }
                    standalone.insert(seq);
                }
                active.notes.push(note.clone());
            }
            self.bundle = Some(Box::new(BundleState {
                journal,
                active,
                nodes: Vec::with_capacity(count),
                standalone,
                fitted: self.provider.n_clusters(),
                split_units: Vec::new(),
                split_clusters: HashMap::new(),
                max_event_id,
                max_trial_id: std::sync::OnceLock::new(),
                refit_bounds: HashMap::new(),
            }));
            let result = (|| {
                for i in 0..count {
                    let record = self.bundle.as_ref().unwrap().journal.records()[i].clone();
                    let seq = record.seq;
                    let note = if record.kind == "SetNote" {
                        Some(
                            mirrors
                                .remove(&seq)
                                .context("Janus notes changed during open")?,
                        )
                    } else {
                        None
                    };
                    self.import_bundle_record(record, note)
                        .with_context(|| format!("replaying Janus journal seq {seq}"))?;
                }
                ensure!(mirrors.is_empty(), "Janus journal changed during open");
                Ok(())
            })();
            if let Err(e) = result {
                // A failed load must not expose a writable partial history.
                self.move_to(None)?;
                self.nodes.clear();
                self.last_child = vec![None];
                self.bundle = None;
                self.journal = Journal::bundle(
                    self.journal.bundle_root().unwrap(),
                    self.journal.baseline(),
                    self.provider.n_clusters(),
                )?;
                return Err(e);
            }
            self.mark_saved();
            Ok(())
        }
    }

    impl<P: DataProvider> Session<P> {
        /// A live fit can move a center outside the original evidence. Bounds
        /// include inactive edits too; callers filter active rows by owner.
        pub fn janus_component_bounds(
            &self,
            component: &sorrel_io::janus::Component,
        ) -> std::ops::Range<u64> {
            let mut bounds = component.event_bounds();
            if let Some(span) = self
                .bundle
                .as_ref()
                .and_then(|b| b.refit_bounds.get(&component.component_id))
            {
                bounds.start = bounds.start.min(span.start);
                bounds.end = bounds.end.max(span.end);
            }
            bounds
        }

        /// Flattened v1 path, including the applied portion of the loaded journal.
        pub fn bundle_records(&self) -> &[BundleRecord] {
            self.bundle.as_ref().map_or(&[], |b| &b.active.records)
        }

        /// Standalone notes followed by applied SetNote records, without mirrors.
        pub fn bundle_notes(&self) -> &[Note] {
            self.bundle.as_ref().map_or(&[], |b| &b.active.notes)
        }

        pub fn janus_unit_idx(&self, cluster: ClusterId) -> Option<i32> {
            self.bundle.as_ref()?.unit(cluster)
        }

        pub fn janus_cluster(&self, unit_idx: i32) -> Option<ClusterId> {
            self.bundle.as_ref()?.cluster(unit_idx)
        }

        pub(crate) fn bundle_node_clusters(&self, node: u64) -> Option<&[ClusterId]> {
            Some(&self.bundle.as_ref()?.nodes.get(node as usize)?.touched)
        }

        pub fn save_bundle_journal(&mut self) -> Result<()> {
            let bundle = self.bundle.as_mut().context("not a seeded Janus session")?;
            bundle.journal.save(&bundle.active.records)?;
            self.mark_saved();
            Ok(())
        }

        fn model(&self) -> &dyn GenerativeProvider {
            self.provider.generative().expect("seeded Janus provider")
        }

        fn cluster_for_unit(&self, unit: i32) -> Result<ClusterId> {
            self.janus_cluster(unit)
                .with_context(|| format!("unknown Janus unit {unit}"))
        }

        fn active_event(&self, id: i64) -> Result<Event> {
            let model = self.model();
            (0..model.n_events())
                .filter_map(|row| model.event(row))
                .find(|e| e.event_id == id)
                .with_context(|| format!("no active Janus event {id}"))
        }

        // Merge and split never reorder spike rows. The inverse uses the same
        // membership snapshots, after any later replacements have been undone.
        pub(super) fn sync_merge(&mut self, record: &MergeRecord, target: Option<i32>) {
            let bundle = self.bundle.as_ref().unwrap();
            let model = self.provider.janus_mut().unwrap();
            for (source, rows) in record.memberships().skip(1) {
                let unit = target.unwrap_or_else(|| bundle.unit(source).unwrap());
                for &row in rows {
                    model.set_spike_unit(row as usize, unit as u32);
                }
            }
        }

        fn assign_split(&mut self, child: ClusterId, unit: i32) {
            let model = self.provider.janus_mut().unwrap();
            for &row in self.cluster_index.global_indices(child) {
                model.set_spike_unit(row as usize, unit as u32);
            }
        }

        pub(super) fn undo_bundle_split(&mut self, source: ClusterId, child: ClusterId) {
            let bundle = self.bundle.as_mut().unwrap();
            let unit = bundle.split_units.pop().unwrap();
            bundle.split_clusters.remove(&unit);
            self.assign_split(child, self.janus_unit_idx(source).unwrap());
        }

        pub(super) fn replace_janus_component(
            &mut self,
            id: i64,
            events: &[Event],
            selected: Option<u32>,
        ) -> Result<()> {
            let model = self.provider.janus_mut().unwrap();
            model.replace_component(id, events, selected)?;
            self.rebuild_janus();
            Ok(())
        }

        pub(super) fn rebuild_janus(&mut self) {
            let bundle = self.bundle.as_ref().unwrap();
            let model = self.provider.generative().unwrap();
            self.cluster_index
                .rebuild_janus(model, |unit| bundle.cluster(unit as i32).unwrap());
        }
    }

    impl<P: ApplyPhyLabel> Session<P> {
        /// Import without reissuing the author's sequence number or timestamp.
        pub fn apply_bundle_record(&mut self, record: BundleRecord) -> Result<()> {
            ensure!(self.bundle.is_some(), "not a seeded Janus session");
            self.import_bundle_record(record, None)
        }

        fn import_bundle_record(
            &mut self,
            mut record: BundleRecord,
            mirror: Option<Note>,
        ) -> Result<()> {
            let bundle = self.bundle.as_ref().unwrap();
            ensure!(
                bundle
                    .active
                    .records
                    .last()
                    .is_none_or(|r| r.seq < record.seq),
                "Janus seq {} must increase",
                record.seq
            );
            let note = if let Some(note) = mirror {
                ensure!(
                    record.payload["target_kind"] == note.target_kind
                        && record.payload["target_id"] == note.target_id
                        && record.payload["text"] == note.text,
                    "Janus note changed during open at seq {}",
                    record.seq
                );
                Some(note)
            } else {
                record.note()?
            };
            let cmd = if let Some(name) = record.payload["target_id"]
                .as_str()
                .filter(|_| record.kind == "SetNote" && record.payload["target_kind"] == "unit")
            {
                // Decode with the fitted index, but retain the producer's name
                // in the original record and materialized note.
                let version = self
                    .model()
                    .template_versions()
                    .iter()
                    .find(|v| v.unit_id == name)
                    .with_context(|| format!("unknown Janus unit_id {name:?}"))?;
                let original =
                    std::mem::replace(&mut record.payload["target_id"], version.unit_idx.into());
                let cmd = record.command()?;
                record.payload["target_id"] = original;
                cmd
            } else {
                record.command()?
            };
            let actor = if record.author == "curator" {
                Actor::Human
            } else {
                Actor::Remote {
                    peer: record.author.clone(),
                }
            };
            self.dispatch_bundle(actor, cmd, Some((record, note)))
        }

        // Resolve local indices immediately before each child, not against
        // the pre-batch buckets. A wire split, unlike a GUI split, may move all.
        fn normalize_bundle(&self, cmd: &mut CurationCommand) -> Result<()> {
            use CurationCommand::*;
            let unit = |c: ClusterId| {
                self.janus_unit_idx(c)
                    .with_context(|| format!("unknown cluster {}", c.0))
            };
            *cmd = match cmd {
                Relabel { cluster, op } => LabelUnit {
                    unit_idx: unit(*cluster)?,
                    label: *op,
                },
                Merge { sources, target } => MergeUnits {
                    source_unit_idxs: sources.iter().copied().map(unit).collect::<Result<_>>()?,
                    target_unit_idx: unit(*target)?,
                },
                Split {
                    cluster, spike_idx, ..
                } => {
                    let source_unit_idx = unit(*cluster)?;
                    let rows = self.cluster_index.global_indices(*cluster);
                    ensure!(
                        !spike_idx.is_empty() && spike_idx.len() < rows.len(),
                        "a GUI split must move some but not all spikes"
                    );
                    let model = self.model();
                    let mut event_ids = Vec::with_capacity(spike_idx.len());
                    for &idx in spike_idx.iter() {
                        let &row = rows
                            .get(idx as usize)
                            .context("split index outside cluster")?;
                        let event = model
                            .event_for_spike(row as usize)
                            .context("missing spike row")?;
                        ensure!(
                            event.unit_idx as i32 == source_unit_idx,
                            "misaligned Janus row"
                        );
                        event_ids.push(event.event_id);
                    }
                    let new_unit_idx = (self.provider.n_clusters() as i32..=i32::MAX)
                        .find(|&id| self.janus_cluster(id).is_none())
                        .context("no free Janus unit_idx")?;
                    SplitUnit {
                        source_unit_idx,
                        event_ids,
                        new_unit_idx,
                    }
                }
                Note { cluster, text } => SetNote {
                    target: NoteTarget::Unit(unit(*cluster)?),
                    text: std::mem::take(text),
                },
                other if other.is_bundle_command() => return Ok(()),
                _ => bail!("unsupported command in Janus journal"),
            };
            Ok(())
        }

        pub(super) fn dispatch_bundle(
            &mut self,
            actor: Actor,
            cmd: CurationCommand,
            incoming: Option<(BundleRecord, Option<Note>)>,
        ) -> Result<()> {
            let edit = self.stage_bundle(actor, cmd, incoming, None)?;
            if let Err(e) = self.journal.append(&edit.record) {
                self.rollback_bundle(edit);
                return Err(e);
            }
            self.publish_bundle(edit);
            Ok(())
        }

        fn rollback_bundle(&mut self, edit: Staged<P::Label>) {
            self.apply_inverse(edit.undo);
            let active = &mut self.bundle.as_mut().unwrap().active;
            active.records.truncate(edit.node.record_start);
            active.notes.truncate(edit.node.note_start);
        }

        // A live request and its response have separate undo points. Stage
        // them against one active path before changing either history tree.
        fn stage_bundle(
            &mut self,
            actor: Actor,
            mut cmd: CurationCommand,
            mut incoming: Option<(BundleRecord, Option<Note>)>,
            request: Option<&Staged<P::Label>>,
        ) -> Result<Staged<P::Label>> {
            let bundle = self.bundle.as_ref().unwrap();
            let mut node = BundleNode {
                record_start: bundle.active.records.len(),
                note_start: bundle.active.notes.len(),
                paired: None,
                rows_from: bundle.rows_from(self.head),
                parked: None,
                touched: Vec::new(),
                evidence: None,
            };
            let next = self.nodes.len() as u64;
            let id = next + u64::from(request.is_some());
            let parent = request.map(|_| next).or(self.head);
            let mut key = request.map_or_else(|| self.version(), |edit| edit.key);
            let ts_ms = match &incoming {
                Some((record, _)) => record
                    .timestamp_utc
                    .parse::<jiff::Timestamp>()?
                    .as_millisecond()
                    .max(0) as u64,
                None => self.fixed_clock_ms.unwrap_or_else(now_ms),
            };
            let mut undo = match &cmd {
                CurationCommand::Batch { children } => InverseOp::Batch {
                    inverses: Vec::with_capacity(children.len()),
                },
                _ => InverseOp::None,
            };
            let result: Result<Record> = (|| {
                let author = match &actor {
                    Actor::Human => "curator",
                    Actor::Agent { client } => client,
                    Actor::Algo { name } => name,
                    Actor::Remote { peer } => peer,
                };
                let steps = match &mut cmd {
                    CurationCommand::Batch { children } => children.as_mut_slice(),
                    other => std::slice::from_mut(other),
                };
                ensure!(!steps.is_empty(), "empty Janus batch");
                for step in steps {
                    self.normalize_bundle(step)?;
                    let bundle = self.bundle.as_ref().unwrap();
                    let (record, note) = match incoming.take() {
                        Some((record, mut note)) => {
                            node.paired = bundle.pair_note(&record, &mut note)?;
                            (record, note)
                        }
                        None => {
                            let record = BundleRecord::new(bundle.next_seq()?, author, step)?;
                            let mut note = record.note()?;
                            if let Some(note) = &mut note {
                                note.extra
                                    .insert("author".into(), record.author.clone().into());
                                note.extra.insert(
                                    "timestamp_utc".into(),
                                    record.timestamp_utc.clone().into(),
                                );
                            }
                            (record, note)
                        }
                    };
                    let inverse = self.apply_bundle_step(step, Some(&mut node.touched))?;
                    if matches!(
                        inverse,
                        InverseOp::Component { .. } | InverseOp::Refit { .. }
                    ) {
                        node.rows_from = id + 1;
                    }
                    if let InverseOp::Batch { inverses } = &mut undo {
                        inverses.push(inverse);
                    } else {
                        undo = inverse;
                    }
                    key = record_hash(key, &record);
                    let active = &mut self.bundle.as_mut().unwrap().active;
                    active.records.push(record);
                    active.notes.extend(note);
                }
                Ok(Record::Node {
                    id,
                    parent,
                    actor,
                    ts_ms,
                    cmd,
                })
            })();
            let rec = match result {
                Ok(rec) => rec,
                Err(e) => {
                    self.apply_inverse(undo);
                    let active = &mut self.bundle.as_mut().unwrap().active;
                    active.records.truncate(node.record_start);
                    active.notes.truncate(node.note_start);
                    return Err(e);
                }
            };
            node.touched.sort_unstable();
            node.touched.dedup();
            Ok(Staged {
                record: rec,
                node,
                key,
                undo,
            })
        }

        fn publish_bundle(&mut self, edit: Staged<P::Label>) {
            let Staged {
                record,
                mut node,
                key,
                undo,
            } = edit;
            let id = self.nodes.len() as u64;
            let bundle = self.bundle.as_mut().unwrap();
            if let Record::Node { cmd, .. } = &record {
                bundle.remember_refit(cmd);
            }
            node.apply_pair(&mut bundle.active.notes);
            bundle.nodes.push(node);
            self.push_node(record, Some(key));
            self.nodes[id as usize].inverse = Some(undo);
            self.head = Some(id);
        }

        fn check_tick(&self, segment: u32, sample: i64) -> Result<()> {
            let segment = self
                .model()
                .segments()
                .get(segment as usize)
                .with_context(|| format!("unknown Janus segment {segment}"))?;
            ensure!(
                sample >= 0 && (sample as u64) < segment.n_samples,
                "sample {sample} outside segment {}",
                segment.segment_id
            );
            Ok(())
        }

        pub(super) fn apply_bundle_step(
            &mut self,
            cmd: &CurationCommand,
            mut touched: Option<&mut Vec<ClusterId>>,
        ) -> Result<InverseOp<P::Label>> {
            use CurationCommand::*;
            ensure!(
                self.bundle.is_some(),
                "Janus commands require a seeded bundle session"
            );
            let mut touch = |c| {
                if let Some(ids) = &mut touched {
                    ids.push(c);
                }
            };
            match cmd {
                LabelUnit { unit_idx, label } => {
                    let cluster = self.cluster_for_unit(*unit_idx)?;
                    touch(cluster);
                    Ok(self.apply_simple(&Relabel {
                        cluster,
                        op: *label,
                    }))
                }
                MergeUnits {
                    source_unit_idxs,
                    target_unit_idx,
                } => {
                    let target = self.cluster_for_unit(*target_unit_idx)?;
                    let mut unique = HashSet::with_capacity(source_unit_idxs.len());
                    let mut sources = Vec::with_capacity(source_unit_idxs.len());
                    for &unit in source_unit_idxs {
                        ensure!(unique.insert(unit), "repeated merge source {unit}");
                        let source = self.cluster_for_unit(unit)?;
                        if source != target {
                            sources.push(source);
                            touch(source);
                        }
                    }
                    ensure!(
                        !sources.is_empty(),
                        "merge needs a source other than its target"
                    );
                    touch(target);
                    let record = self.cluster_index.merge(&sources, target);
                    self.sync_merge(&record, Some(*target_unit_idx));
                    Ok(InverseOp::JanusMerge(record))
                }
                SplitUnit {
                    source_unit_idx,
                    event_ids,
                    new_unit_idx,
                } => {
                    let cluster = self.cluster_for_unit(*source_unit_idx)?;
                    ensure!(
                        *new_unit_idx >= 0 && self.janus_cluster(*new_unit_idx).is_none(),
                        "new Janus unit {new_unit_idx} must be unused and nonnegative"
                    );
                    let mut pending: HashSet<_> = event_ids.iter().copied().collect();
                    ensure!(
                        !pending.is_empty() && pending.len() == event_ids.len(),
                        "split needs distinct event IDs"
                    );
                    let model = self.model();
                    let mut spike_idx = Vec::with_capacity(event_ids.len());
                    for (i, &row) in self
                        .cluster_index
                        .global_indices(cluster)
                        .iter()
                        .enumerate()
                    {
                        let event = model
                            .event_for_spike(row as usize)
                            .context("missing spike row")?;
                        ensure!(
                            event.unit_idx as i32 == *source_unit_idx,
                            "misaligned Janus row"
                        );
                        if pending.remove(&event.event_id) {
                            spike_idx.push(i as u32);
                            if pending.is_empty() {
                                break;
                            }
                        }
                    }
                    ensure!(
                        pending.is_empty(),
                        "split event not in active unit {source_unit_idx}"
                    );
                    let child = ClusterId(self.n_clusters());
                    touch(cluster);
                    touch(child);
                    let inverse = self.apply_simple(&Split {
                        cluster,
                        spike_idx,
                        new_cluster: child,
                        by: Method::Manual,
                    });
                    let bundle = self.bundle.as_mut().unwrap();
                    bundle.split_units.push(*new_unit_idx);
                    bundle.split_clusters.insert(*new_unit_idx, child);
                    self.assign_split(child, *new_unit_idx);
                    Ok(inverse)
                }
                SelectAlternative { component_id, .. } | ResolveDuplicate { component_id, .. } => {
                    let id = *component_id;
                    let model = self.model();
                    let component = model.component(id)?;
                    let selected = component.selected_alternative_idx;
                    // The active component, not the originally selected trial,
                    // includes any intervening splits, merges and resolutions.
                    let events: Vec<_> = (0..model.n_events())
                        .filter_map(|row| model.event(row))
                        .filter(|e| e.component_id == id)
                        .collect();
                    ensure!(
                        events.iter().all(|e| e.segment_id == component.segment_id),
                        "active component {id} spans multiple segments"
                    );
                    let (next, choice) = match cmd {
                        SelectAlternative { alt_idx, .. } => {
                            // SelectAlternative journals only an index. A transient
                            // trial would refer to different evidence on reopen.
                            ensure!(
                                self.provider
                                    .janus_mut()
                                    .unwrap()
                                    .refit_alternatives(id)
                                    .is_none(),
                                "session-only refit alternatives are preview-only"
                            );
                            let alt = component
                                .alternatives
                                .into_iter()
                                .find(|a| a.alt_idx as usize == *alt_idx)
                                .with_context(|| {
                                    format!("component {id} has no alternative {alt_idx}")
                                })?;
                            ensure!(alt.replayable && alt.score.is_some(),
                                "component {id} alternative {alt_idx} must be replayable and scored");
                            (alt.events, Some(alt.alt_idx))
                        }
                        ResolveDuplicate {
                            keep_event_ids,
                            drop_event_ids,
                            mode,
                            ..
                        } => {
                            let n = keep_event_ids.len();
                            ensure!(
                                match mode {
                                    DuplicateMode::SingleUnit => n == 1,
                                    DuplicateMode::Superposition => n >= 2,
                                },
                                "invalid number of kept events for {mode:?}"
                            );
                            let mut ids: HashSet<_> = events.iter().map(|e| e.event_id).collect();
                            ensure!(
                                keep_event_ids
                                    .iter()
                                    .chain(drop_event_ids)
                                    .all(|id| ids.remove(id))
                                    && ids.is_empty(),
                                "keep and drop must partition active component {id} exactly"
                            );
                            ids.extend(keep_event_ids.iter().copied());
                            let kept = events
                                .iter()
                                .filter(|e| ids.contains(&e.event_id))
                                .copied()
                                .collect();
                            (kept, None)
                        }
                        _ => unreachable!(),
                    };
                    for e in events.iter().chain(&next) {
                        touch(self.cluster_for_unit(e.unit_idx as i32)?);
                    }
                    self.replace_janus_component(id, &next, choice)?;
                    Ok(InverseOp::Component {
                        id,
                        events,
                        selected,
                    })
                }
                SetNote { target, text } => {
                    match *target {
                        NoteTarget::Unit(unit) => {
                            let cluster = self.cluster_for_unit(unit)?;
                            touch(cluster);
                            return Ok(InverseOp::Note {
                                cluster,
                                prev: set_slot(&mut self.notes, cluster, text.clone()),
                            });
                        }
                        NoteTarget::Component(id) => {
                            self.model().component(id)?;
                        }
                        NoteTarget::Event(id) => {
                            touch(self.cluster_for_unit(self.active_event(id)?.unit_idx as i32)?);
                        }
                    }
                    Ok(InverseOp::None)
                }
                // Requests alone are deferred. Only a patch mutates fitted events.
                PromoteAbstention {
                    component_id,
                    rejected_seed_id,
                    target_unit_idx,
                } => {
                    let component = self.model().component(*component_id)?;
                    ensure!(
                        component.rejected.iter().any(|r| {
                            r.seed_id == *rejected_seed_id && r.is_abstention(&component.status)
                        }),
                        "no abstention for seed {rejected_seed_id} in component {component_id}"
                    );
                    touch(self.cluster_for_unit(*target_unit_idx)?);
                    Ok(InverseOp::None)
                }
                RequestRescueSpike {
                    segment_id,
                    sample_index,
                    channel_hint,
                    target_unit_idx,
                } => {
                    self.check_tick(*segment_id, *sample_index)?;
                    ensure!(
                        channel_hint.is_none_or(|ch| ch < self.provider.n_channels()),
                        "channel hint outside recording"
                    );
                    touch(self.cluster_for_unit(*target_unit_idx)?);
                    Ok(InverseOp::None)
                }
                RequestDeleteEvent { event_id } => {
                    touch(self.cluster_for_unit(self.active_event(*event_id)?.unit_idx as i32)?);
                    Ok(InverseOp::None)
                }
                ApplyRefitPatch {
                    component_id,
                    replaced_event_ids,
                    new_events,
                    ..
                } => {
                    let mut next = Vec::with_capacity(new_events.len());
                    for e in new_events {
                        touch(self.cluster_for_unit(e.unit_idx)?);
                        next.push(Event {
                            event_id: e.event_id,
                            segment_id: e.segment_id,
                            sample_index: u64::try_from(e.sample_index)?,
                            fractional_offset: e.fractional_offset,
                            amplitude_rel: e.amplitude_rel,
                            unit_idx: e.unit_idx as u32,
                            template_version_idx: u32::try_from(e.template_version_idx)?,
                            component_id: e.component_id.or(*component_id).unwrap_or(-1),
                            flags: e.flags.unwrap_or_default(),
                        });
                    }
                    let model = self.provider.janus_mut().unwrap();
                    let events = model.replace_events(*component_id, replaced_event_ids, &next)?;
                    let bundle = self.bundle.as_ref().unwrap();
                    for event in &events {
                        touch(bundle.cluster(event.unit_idx as i32).unwrap());
                    }
                    let changed: BTreeSet<_> = events
                        .iter()
                        .chain(&next)
                        .map(|e| e.component_id)
                        .filter(|&id| id != -1)
                        .collect();
                    let selections = changed
                        .into_iter()
                        .map(|id| (id, model.swap_selection(id, Some(None))))
                        .collect();
                    self.rebuild_janus();
                    Ok(InverseOp::Refit {
                        added: next.iter().map(|e| e.event_id).collect(),
                        events,
                        selections,
                    })
                }
                _ => bail!("expected a Janus command"),
            }
        }
    }
}

/// Backends that map `PhyLabelOp` -> their associated `Label`.
pub trait ApplyPhyLabel: DataProvider {
    /// The source cannot be curated in place. Seeded Janus sessions edit
    /// an overlay, never the fitted data or a phy journal.
    const READ_ONLY: bool = false;

    fn label_from_op(op: PhyLabelOp) -> Self::Label;
}

#[cfg(feature = "native")]
impl ApplyPhyLabel for sorrel_io::KilosortProvider {
    #[inline]
    fn label_from_op(op: PhyLabelOp) -> Self::Label {
        use sorrel_io::kilosort::PhyLabel;
        match op {
            PhyLabelOp::SetUnsorted => PhyLabel::Unsorted,
            PhyLabelOp::SetGood => PhyLabel::Good,
            PhyLabelOp::SetMua => PhyLabel::Mua,
            PhyLabelOp::SetNoise => PhyLabel::Noise,
        }
    }
}

#[cfg(feature = "native")]
impl ApplyPhyLabel for sorrel_io::SortingAnalyzerProvider {
    #[inline]
    fn label_from_op(op: PhyLabelOp) -> Self::Label {
        use sorrel_io::kilosort::PhyLabel;
        match op {
            PhyLabelOp::SetUnsorted => PhyLabel::Unsorted,
            PhyLabelOp::SetGood => PhyLabel::Good,
            PhyLabelOp::SetMua => PhyLabel::Mua,
            PhyLabelOp::SetNoise => PhyLabel::Noise,
        }
    }
}

#[cfg(feature = "native")]
impl ApplyPhyLabel for sorrel_io::JanusBundleProvider {
    const READ_ONLY: bool = true;

    fn label_from_op(op: PhyLabelOp) -> Self::Label {
        sorrel_io::KilosortProvider::label_from_op(op)
    }
}

#[cfg(feature = "native")]
impl ApplyPhyLabel for sorrel_io::NttProvider {
    #[inline]
    fn label_from_op(op: PhyLabelOp) -> Self::Label {
        sorrel_io::KilosortProvider::label_from_op(op)
    }
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
impl ApplyPhyLabel for sorrel_io::NwbProvider {
    #[inline]
    fn label_from_op(op: PhyLabelOp) -> Self::Label {
        use sorrel_io::kilosort::PhyLabel;
        match op {
            PhyLabelOp::SetUnsorted => PhyLabel::Unsorted,
            PhyLabelOp::SetGood => PhyLabel::Good,
            PhyLabelOp::SetMua => PhyLabel::Mua,
            PhyLabelOp::SetNoise => PhyLabel::Noise,
        }
    }
}

#[cfg(feature = "hdf5")]
impl ApplyPhyLabel for sorrel_io::Ks4RezProvider {
    #[inline]
    fn label_from_op(op: PhyLabelOp) -> Self::Label {
        use sorrel_io::kilosort::PhyLabel;
        match op {
            PhyLabelOp::SetUnsorted => PhyLabel::Unsorted,
            PhyLabelOp::SetGood => PhyLabel::Good,
            PhyLabelOp::SetMua => PhyLabel::Mua,
            PhyLabelOp::SetNoise => PhyLabel::Noise,
        }
    }
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;
    use sorrel_io::{ClusterId, DataProvider, SampleIndex, TraceSamples, TraceSlice};

    /// Tiny in-memory provider for testing the generic session machinery.
    struct MockProvider {
        spikes: Vec<Vec<SampleIndex>>,
        labels: Vec<MockLabel>,
        trace: Vec<i16>,
        n_channels: u32,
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
            self.n_channels
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex((self.trace.len() / self.n_channels.max(1) as usize) as u64)
        }
        fn n_clusters(&self) -> u32 {
            self.spikes.len() as u32
        }
        fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
            self.spikes
                .get(cluster.idx())
                .map(Vec::as_slice)
                .unwrap_or(&[])
        }
        fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
            let nc = self.n_channels as usize;
            let s = (start.idx() * nc).min(self.trace.len());
            let e = (s + len as usize * nc).min(self.trace.len());
            TraceSlice {
                start,
                n_channels: self.n_channels,
                samples: TraceSamples::I16(&self.trace[s..e]),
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

    fn fresh_session() -> (Session<MockProvider>, tempfile::TempDir) {
        let provider = MockProvider {
            spikes: vec![
                vec![SampleIndex(10), SampleIndex(30), SampleIndex(150)],
                vec![SampleIndex(20), SampleIndex(200)],
                vec![SampleIndex(100)],
            ],
            labels: vec![MockLabel::Unsorted; 3],
            trace: vec![0i16; 4 * 16],
            n_channels: 4,
        };
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open(&dir.path().join("j.sqlite")).unwrap();
        let session = Session::new(provider, journal);
        (session, dir)
    }

    #[test]
    fn set_label_command_rejects_reserved_sidecar_names() {
        let (s, _d) = fresh_session();
        for k in ["sorrel_annotations", "sorrel_origin", "group", "id"] {
            assert!(s.set_label_command(ClusterId(0), k, "x").is_err(), "{k}");
        }
        assert!(s.set_label_command(ClusterId(0), "my_label", "x").is_ok());
    }

    #[test]
    fn new_session_seeds_labels_and_buckets_from_provider() {
        let (s, _d) = fresh_session();
        assert_eq!(s.labels().len(), 3);
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Unsorted));
        assert_eq!(s.label(ClusterId(99)), None);
        assert_eq!(s.history_len(), 0);
        assert_eq!(s.redo_len(), 0);
        // Bucketed access flows through the ClusterIndex now.
        assert_eq!(
            s.spike_times(ClusterId(0)),
            &[SampleIndex(10), SampleIndex(30), SampleIndex(150)]
        );
        assert_eq!(s.spike_times(ClusterId(2)), &[SampleIndex(100)]);
    }

    #[test]
    fn dispatch_relabel_updates_label_and_history() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Good));
        assert_eq!(s.history_len(), 1);
    }

    #[test]
    fn dispatch_merge_reassigns_spikes_to_target() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0), ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        assert!(s.spike_times(ClusterId(0)).is_empty());
        assert!(s.spike_times(ClusterId(1)).is_empty());
        assert_eq!(
            s.spike_times(ClusterId(2)),
            &[
                SampleIndex(10),
                SampleIndex(20),
                SampleIndex(30),
                SampleIndex(100),
                SampleIndex(150),
                SampleIndex(200)
            ]
        );
        assert_eq!(s.n_live_clusters(), 1);
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Unsorted));
    }

    #[test]
    fn undo_merge_restores_buckets_and_source_labels() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(2),
        })
        .unwrap();
        assert!(s.spike_times(ClusterId(0)).is_empty());
        assert_eq!(s.n_live_clusters(), 2);
        assert_eq!(
            s.label(ClusterId(0)),
            Some(MockLabel::Unsorted),
            "emptied merge source clears its stale label"
        );

        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(
            s.spike_times(ClusterId(0)),
            &[SampleIndex(10), SampleIndex(30), SampleIndex(150)]
        );
        assert_eq!(s.n_live_clusters(), 3);
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Good));

        s.dispatch(CurationCommand::Redo).unwrap();
        assert!(s.spike_times(ClusterId(0)).is_empty());
        assert_eq!(s.n_live_clusters(), 2);
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Unsorted));
    }

    #[test]
    fn batch_applies_children_in_order_and_undoes_atomically() {
        let (mut s, _d) = fresh_session();
        let batch = CurationCommand::batch(vec![
            CurationCommand::Relabel {
                cluster: ClusterId(2),
                op: PhyLabelOp::SetGood,
            },
            CurationCommand::Relabel {
                cluster: ClusterId(1),
                op: PhyLabelOp::SetMua,
            },
            CurationCommand::Merge {
                sources: vec![ClusterId(0)],
                target: ClusterId(1),
            },
        ])
        .unwrap();
        s.dispatch(batch).unwrap();
        // All three children took effect.
        assert_eq!(s.label(ClusterId(2)), Some(MockLabel::Good));
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Mua));
        assert!(s.spike_times(ClusterId(0)).is_empty());
        assert_eq!(s.n_live_clusters(), 2);
        assert_eq!(s.history_len(), 1, "batch counts as one history entry");

        // One undo reverts the entire batch.
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.label(ClusterId(2)), Some(MockLabel::Unsorted));
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Unsorted));
        assert_eq!(
            s.spike_times(ClusterId(0)),
            &[SampleIndex(10), SampleIndex(30), SampleIndex(150)]
        );
        assert_eq!(s.n_live_clusters(), 3);
        assert_eq!(s.history_len(), 0);
        assert_eq!(s.redo_len(), 1);

        // Redo re-applies the entire batch.
        s.dispatch(CurationCommand::Redo).unwrap();
        assert_eq!(s.label(ClusterId(2)), Some(MockLabel::Good));
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Mua));
        assert!(s.spike_times(ClusterId(0)).is_empty());
        assert_eq!(s.n_live_clusters(), 2);
    }

    #[test]
    fn empty_batch_is_a_noop_with_one_history_entry() {
        let (mut s, _d) = fresh_session();
        let batch = CurationCommand::batch(vec![]).unwrap();
        s.dispatch(batch).unwrap();
        assert_eq!(s.history_len(), 1);
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.history_len(), 0);
    }

    #[test]
    fn dispatch_split_moves_spikes_to_a_fresh_cluster() {
        let (mut s, _d) = fresh_session();
        let n_before = s.n_clusters();
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![1],
            new_cluster: ClusterId(99), // ignored: id auto-allocated
            by: Method::Manual,
        })
        .unwrap();
        assert_eq!(s.n_clusters(), n_before + 1);
        assert_eq!(
            s.spike_times(ClusterId(0)),
            &[SampleIndex(10), SampleIndex(150)]
        );
        assert_eq!(s.spike_times(ClusterId(n_before)), &[SampleIndex(30)]);
        // The child has a label slot, so it is listed and saved.
        assert_eq!(s.labels().len() as u32, s.n_clusters());
        assert_eq!(s.label(ClusterId(n_before)), Some(MockLabel::Unsorted));
    }

    #[test]
    fn undo_split_restores_state_and_frees_cluster_id() {
        let (mut s, _d) = fresh_session();
        let n_before = s.n_clusters();
        let pre = s.spike_times(ClusterId(0)).to_vec();
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![0, 2],
            new_cluster: ClusterId(0),
            by: Method::Manual,
        })
        .unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.n_clusters(), n_before);
        assert_eq!(s.labels().len() as u32, n_before);
        assert_eq!(s.spike_times(ClusterId(0)), &pre[..]);
    }

    #[test]
    fn dispatch_note_is_a_noop() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Note {
            cluster: ClusterId(0),
            text: "x".into(),
        })
        .unwrap();
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Unsorted));
        assert_eq!(s.history_len(), 1);
    }

    #[test]
    fn merge_appends_source_notes_and_undo_redo_restores_them() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Note {
            cluster: ClusterId(1),
            text: "one".into(),
        })
        .unwrap();
        s.dispatch(CurationCommand::Note {
            cluster: ClusterId(2),
            text: "two".into(),
        })
        .unwrap();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        assert_eq!(s.note(ClusterId(2)), "two\n#1: one");
        assert_eq!(s.note(ClusterId(1)), "one", "source keeps its own note");
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.note(ClusterId(2)), "two");
        s.dispatch(CurationCommand::Redo).unwrap();
        assert_eq!(s.note(ClusterId(2)), "two\n#1: one", "redo appends once");
    }

    #[test]
    fn merge_with_target_among_sources_is_not_its_own_parent() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(2), ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        assert_eq!(s.parents(ClusterId(2)), [ClusterId(1)]);
    }

    /// Bad ids and improper splits are refused before the journal for every
    /// caller; a batch may still address the id its own split allocates.
    #[test]
    fn dispatch_refuses_unknown_clusters_and_improper_splits() {
        let (mut s, _d) = fresh_session();
        let split = |c: u32, idx: Vec<u32>| CurationCommand::Split {
            cluster: ClusterId(c),
            spike_idx: idx,
            new_cluster: ClusterId(0),
            by: Method::Manual,
        };
        let relabel = |c: u32| CurationCommand::Relabel {
            cluster: ClusterId(c),
            op: PhyLabelOp::SetGood,
        };
        let before = s.version();
        for bad in [
            split(9, vec![0]),
            split(0, vec![]),
            split(0, vec![0, 1, 2]),
            split(0, vec![7]),
            relabel(9),
            CurationCommand::Merge {
                sources: vec![ClusterId(9)],
                target: ClusterId(0),
            },
            // Id 3 only exists after the split that comes later in the batch.
            CurationCommand::Batch {
                children: vec![relabel(3), split(0, vec![0])],
            },
            // The batch-allocated child 3 holds one spike: moving it all.
            CurationCommand::Batch {
                children: vec![split(0, vec![0]), split(3, vec![0])],
            },
            // Cluster 0 keeps two spikes after the first split: moving both.
            CurationCommand::Batch {
                children: vec![split(0, vec![0]), split(0, vec![0, 1])],
            },
        ] {
            assert!(s.dispatch(bad.clone()).is_err(), "{bad:?} was accepted");
        }
        assert_eq!(s.version(), before, "nothing reached the journal");
        // Cluster 3 is the id the batch's own split allocates.
        s.dispatch(CurationCommand::Batch {
            children: vec![split(0, vec![0]), relabel(3)],
        })
        .unwrap();
        assert_eq!(s.spike_times(ClusterId(3)).len(), 1);
        // A proper split of a batch-allocated child is fine: child 3 takes two
        // of cluster 0's three spikes, then gives one of them to child 4.
        let (mut s, _d2) = fresh_session();
        s.dispatch(CurationCommand::Batch {
            children: vec![split(0, vec![0, 1]), split(3, vec![0])],
        })
        .unwrap();
        assert_eq!(s.spike_times(ClusterId(3)).len(), 1);
        assert_eq!(s.spike_times(ClusterId(4)).len(), 1);
    }

    #[test]
    fn origin_parents_notes_and_markers_follow_undo_redo_and_replay() {
        let (mut s, d) = fresh_session();
        let tags = |s: &Session<MockProvider>, c: u32| s.tags(ClusterId(c)).to_vec();
        let state = |s: &Session<MockProvider>| {
            (0..5)
                .map(|c| {
                    let c = ClusterId(c);
                    (
                        s.origin_label(c),
                        s.parents(c).to_vec(),
                        s.note(c).to_string(),
                        s.tags(c).to_vec(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let pristine = state(&s);
        assert_eq!(s.sorter(), "unknown");
        assert_eq!(s.origin_label(ClusterId(0)), "Auto[unknown]");

        s.dispatch(CurationCommand::Note {
            cluster: ClusterId(0),
            text: "hello".into(),
        })
        .unwrap();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(2),
            spike_idx: vec![0],
            new_cluster: ClusterId(0),
            by: Method::Algo("gmm".into()),
        })
        .unwrap();
        let child = ClusterId(3);
        assert_eq!(s.note(ClusterId(0)), "hello");
        assert_eq!(s.parents(ClusterId(2)), [ClusterId(1)]);
        assert_eq!(s.origin(ClusterId(2)), &UnitOrigin::Auto);
        assert_eq!(tags(&s, 2), ["split", "tuned"]);
        assert_eq!(s.origin_label(child), "Sorrel[Algo:gmm]");
        assert_eq!(s.parents(child), [ClusterId(2)]);
        assert!(s.tags(child).is_empty(), "child drops tuned/split");
        let done = state(&s);

        for _ in 0..3 {
            s.dispatch(CurationCommand::Undo).unwrap();
        }
        assert_eq!(state(&s), pristine);
        for _ in 0..3 {
            s.dispatch(CurationCommand::Redo).unwrap();
        }
        assert_eq!(state(&s), done);

        // Replaying the journal on a fresh session reproduces the state.
        drop(s); // one writer per journal
        let provider = MockProvider {
            spikes: vec![
                vec![SampleIndex(10), SampleIndex(30), SampleIndex(150)],
                vec![SampleIndex(20), SampleIndex(200)],
                vec![SampleIndex(100)],
            ],
            labels: vec![MockLabel::Unsorted; 3],
            trace: vec![],
            n_channels: 1,
        };
        let mut r = Session::new(provider, Journal::open(&d.path().join("j.sqlite")).unwrap());
        r.replay_journal().unwrap();
        assert_eq!(state(&r), done);
    }

    #[test]
    fn tags_follow_merge_split_undo_and_replay() {
        let (mut s, d) = fresh_session();
        let tag = |c: u32, t: &[&str]| CurationCommand::Tag {
            cluster: ClusterId(c),
            tags: t.iter().map(|s| s.to_string()).collect(),
        };
        s.dispatch(tag(0, &["src:bombcell", "agree"])).unwrap();
        s.dispatch(tag(2, &["review:merge"])).unwrap();
        assert_eq!(s.tags(ClusterId(0)), ["src:bombcell", "agree"]);
        assert!(s.tags(ClusterId(1)).is_empty());

        // Merge unions source tags into the target; undo restores them.
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(2),
        })
        .unwrap();
        assert_eq!(
            s.tags(ClusterId(2)),
            ["agree", "review:merge", "src:bombcell", "tuned"]
        );
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.tags(ClusterId(2)), ["review:merge"]);

        // A split child inherits the parent's tags and loses them on undo.
        let child = ClusterId(s.n_clusters());
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![1],
            new_cluster: child,
            by: Method::Manual,
        })
        .unwrap();
        assert_eq!(s.tags(child), ["src:bombcell", "agree"]);
        s.dispatch(CurationCommand::Undo).unwrap();
        assert!(s.tags(child).is_empty());

        // A human decision clears review tags in the same undoable batch,
        // and leaves untagged clusters untagged.
        let human = s.with_human_review(CurationCommand::Relabel {
            cluster: ClusterId(2),
            op: PhyLabelOp::SetGood,
        });
        s.dispatch(human).unwrap();
        assert_eq!(s.tags(ClusterId(2)), ["src:human"]);
        let plain = s.with_human_review(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetGood,
        });
        assert!(matches!(plain, CurationCommand::Relabel { .. }));
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.tags(ClusterId(2)), ["review:merge"]);

        // Retag undo restores the previous set; the journal replays it.
        s.dispatch(tag(0, &["src:human"])).unwrap();
        s.dispatch(tag(0, &[])).unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.tags(ClusterId(0)), ["src:human"]);

        let path = s.journal_path().to_path_buf();
        let provider = MockProvider {
            spikes: (0..3)
                .map(|c| s.provider.spike_times(ClusterId(c)).to_vec())
                .collect(),
            labels: vec![MockLabel::Unsorted; 3],
            trace: vec![],
            n_channels: 1,
        };
        drop(s);
        let mut r = Session::new(provider, Journal::open(&path).unwrap());
        r.replay_journal().unwrap();
        assert_eq!(r.tags(ClusterId(0)), ["src:human"]);
        assert_eq!(r.tags(ClusterId(2)), ["review:merge"]);
        drop(d);
    }

    #[test]
    fn undo_restores_previous_label() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Good));

        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Unsorted));
        assert_eq!(s.history_len(), 0);
        assert_eq!(s.redo_len(), 1);
    }

    #[test]
    fn redo_reapplies_after_undo() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetMua,
        })
        .unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Unsorted));
        s.dispatch(CurationCommand::Redo).unwrap();
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Mua));
        assert_eq!(s.redo_len(), 0);
        assert_eq!(s.history_len(), 1);
    }

    #[test]
    fn redo_merge_reapplies_spike_reassignment() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0), ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(
            s.spike_times(ClusterId(0)),
            &[SampleIndex(10), SampleIndex(30), SampleIndex(150)]
        );

        s.dispatch(CurationCommand::Redo).unwrap();
        assert!(s.spike_times(ClusterId(0)).is_empty());
        assert_eq!(
            s.spike_times(ClusterId(2)),
            &[
                SampleIndex(10),
                SampleIndex(20),
                SampleIndex(30),
                SampleIndex(100),
                SampleIndex(150),
                SampleIndex(200)
            ]
        );
    }

    #[test]
    fn forward_op_after_undo_starts_a_leaf() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.redo_len(), 1);

        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetMua,
        })
        .unwrap();
        assert_eq!(s.redo_len(), 0, "the new node has no children");
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Mua));
    }

    #[test]
    fn undo_with_empty_history_is_a_noop() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.history_len(), 0);
        assert_eq!(s.redo_len(), 0);
    }

    #[test]
    fn redo_with_empty_redo_stack_is_a_noop() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(CurationCommand::Redo).unwrap();
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Good));
        assert_eq!(s.redo_len(), 0);
    }

    #[test]
    fn multi_step_undo_walks_the_stack_in_reverse() {
        let (mut s, _d) = fresh_session();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetMua,
        })
        .unwrap();
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetNoise,
        })
        .unwrap();
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Noise));

        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Mua));
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Good));
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Unsorted));
        assert_eq!(s.history_len(), 0);
    }

    fn three_unit_provider() -> MockProvider {
        MockProvider {
            spikes: vec![
                vec![SampleIndex(10), SampleIndex(30), SampleIndex(150)],
                vec![SampleIndex(20), SampleIndex(200)],
                vec![SampleIndex(100)],
            ],
            labels: vec![MockLabel::Unsorted; 3],
            trace: vec![],
            n_channels: 1,
        }
    }

    fn reopen(dir: &Path) -> Session<MockProvider> {
        let journal = Journal::open(&dir.join("j.sqlite")).unwrap();
        let mut s = Session::new(three_unit_provider(), journal);
        s.replay_journal().unwrap();
        s
    }

    fn relabel(c: u32, op: PhyLabelOp) -> CurationCommand {
        CurationCommand::Relabel {
            cluster: ClusterId(c),
            op,
        }
    }

    /// What a node's state looks like from outside: labels, bucket sizes.
    fn shape(s: &Session<MockProvider>) -> (Vec<MockLabel>, Vec<usize>) {
        let sizes = (0..s.n_clusters())
            .map(|c| s.spike_times(ClusterId(c)).len())
            .collect();
        (s.labels().to_vec(), sizes)
    }

    #[test]
    fn replay_journal_reconstructs_state_and_redo_stack() {
        let (mut s, dir) = fresh_session();
        s.dispatch(relabel(0, PhyLabelOp::SetMua)).unwrap();
        s.dispatch(relabel(1, PhyLabelOp::SetNoise)).unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        drop(s);

        let session = reopen(dir.path());
        assert_eq!(session.label(ClusterId(0)), Some(MockLabel::Mua));
        assert_eq!(session.label(ClusterId(1)), Some(MockLabel::Unsorted));
        assert_eq!(session.label(ClusterId(2)), Some(MockLabel::Unsorted));
        assert_eq!(session.history_len(), 1);
        assert_eq!(session.redo_len(), 1);
    }

    #[test]
    fn replay_journal_rejects_impossible_records() {
        for bad in [
            Record::Head { node: Some(5) },
            Record::Node {
                id: 0,
                parent: Some(3),
                actor: Actor::Human,
                ts_ms: 0,
                cmd: relabel(0, PhyLabelOp::SetGood),
            },
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("j.sqlite");
            Journal::open(&path).unwrap().append(&bad).unwrap();
            let journal = Journal::open(&path).unwrap();
            let mut session = Session::new(three_unit_provider(), journal);
            assert!(session.replay_journal().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn replay_journal_reconstructs_merged_buckets() {
        let dir = tempfile::tempdir().unwrap();
        Journal::open(&dir.path().join("j.sqlite"))
            .unwrap()
            .append(&Record::Node {
                id: 0,
                parent: None,
                actor: Actor::Human,
                ts_ms: 0,
                cmd: CurationCommand::Merge {
                    sources: vec![ClusterId(0), ClusterId(1)],
                    target: ClusterId(2),
                },
            })
            .unwrap();
        let session = reopen(dir.path());
        assert_eq!(
            session.spike_times(ClusterId(2)),
            &[
                SampleIndex(10),
                SampleIndex(20),
                SampleIndex(30),
                SampleIndex(100),
                SampleIndex(150),
                SampleIndex(200)
            ]
        );
        assert!(session.spike_times(ClusterId(0)).is_empty());
    }

    /// Undo never discards: an edit after an undo is a sibling branch, and
    /// checking out either branch rebuilds its state, including split ids
    /// allocated on both.
    #[test]
    fn edit_after_undo_branches_and_checkout_crosses_branches() {
        let (mut s, _d) = fresh_session();
        let root = shape(&s);
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(1),
        })
        .unwrap();
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(1),
            spike_idx: vec![0],
            new_cluster: ClusterId(u32::MAX),
            by: Method::Manual,
        })
        .unwrap();
        let (a, a_shape, a_version) = (s.head(), shape(&s), s.version());
        s.dispatch(CurationCommand::Undo).unwrap();
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(1),
            spike_idx: vec![0, 1],
            new_cluster: ClusterId(u32::MAX),
            by: Method::Manual,
        })
        .unwrap();
        let (b, b_shape) = (s.head(), shape(&s));
        assert_eq!(s.n_nodes(), 3, "the undone split was kept");
        let parent = |n: Option<u64>| s.node(n.unwrap()).unwrap().0;
        assert_eq!(parent(a), parent(b), "siblings");
        assert_ne!(a_shape, b_shape);
        assert_ne!(s.version(), a_version);

        s.checkout(a).unwrap();
        assert_eq!((shape(&s), s.version()), (a_shape.clone(), a_version));
        s.checkout(None).unwrap();
        assert_eq!(shape(&s), root);
        // Redo follows the most recently visited branch: a.
        s.dispatch(CurationCommand::Redo).unwrap();
        s.dispatch(CurationCommand::Redo).unwrap();
        assert_eq!(s.head(), a);
        s.checkout(b).unwrap();
        assert_eq!(shape(&s), b_shape);
        assert!(s.checkout(Some(9)).is_err());
    }

    /// A remote guest forwards only Undo/Redo, so a node-addressed jump is
    /// refused (it would diverge from the host) and changes nothing.
    #[test]
    fn checkout_is_refused_on_a_remote_guest() {
        let (mut s, _dir) = fresh_session();
        s.dispatch(relabel(0, PhyLabelOp::SetGood)).unwrap();
        s.set_record_sink(|_| {});
        let (head, n_records) = (s.head(), s.journal().n_records());
        let e = s.checkout(None).unwrap_err();
        assert!(e.to_string().contains("remote guest"), "{e}");
        assert_eq!((s.head(), s.journal().n_records()), (head, n_records));
        s.dispatch(CurationCommand::Undo).unwrap(); // still forwarded
        assert_eq!(s.head(), None);
    }

    /// The tree, the head and the redo branch come back on reopen, with the
    /// same state and version.
    #[test]
    fn tree_and_head_survive_reopen() {
        let (mut s, dir) = fresh_session();
        s.dispatch(relabel(0, PhyLabelOp::SetGood)).unwrap();
        s.dispatch(relabel(1, PhyLabelOp::SetMua)).unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        s.dispatch(relabel(2, PhyLabelOp::SetNoise)).unwrap();
        s.checkout(Some(1)).unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        let want = (
            shape(&s),
            s.head(),
            s.version(),
            s.history_len(),
            s.redo_commands().count(),
        );
        drop(s);
        let mut r = reopen(dir.path());
        let got = (
            shape(&r),
            r.head(),
            r.version(),
            r.history_len(),
            r.redo_commands().count(),
        );
        assert_eq!(got, want);
        assert_eq!(r.n_nodes(), 3);
        // Redo goes back down the branch visited last (node 1), not node 2.
        r.dispatch(CurationCommand::Redo).unwrap();
        assert_eq!(r.head(), Some(1));
        assert_eq!(r.label(ClusterId(1)), Some(MockLabel::Mua));
        assert_eq!(r.label(ClusterId(2)), Some(MockLabel::Unsorted));
    }

    #[test]
    fn version_changes_on_every_head_move() {
        let (mut s, _d) = fresh_session();
        let v0 = s.version();
        s.dispatch(relabel(0, PhyLabelOp::SetGood)).unwrap();
        let v1 = s.version();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.version(), v0, "back at the root");
        s.dispatch(relabel(0, PhyLabelOp::SetGood)).unwrap();
        let v2 = s.version();
        assert!(v1 != v0 && v2 != v1 && v2 != v0, "same edit, new node");
    }

    #[test]
    fn saved_tracks_the_head() {
        let (mut s, _d) = fresh_session();
        assert!(s.is_saved());
        s.dispatch(relabel(0, PhyLabelOp::SetGood)).unwrap();
        assert!(!s.is_saved());
        s.mark_saved();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert!(!s.is_saved(), "undo after a save is unsaved");
        s.dispatch(CurationCommand::Redo).unwrap();
        assert!(s.is_saved());
    }

    #[test]
    fn merge_then_cache_invalidation_evicts_pre_merge_cluster_archive() {
        let (mut s, dir) = fresh_session();
        let store = CacheStore::open(dir.path()).unwrap();
        let old_identity = s.cache_identity(ClusterId(0));
        let old_key = pc_subspace::key(pc_subspace::KeyParts {
            session_identity: &s.provider.identity_bytes(),
            n_spikes_total: s.cluster_index.n_spikes() as u64,
            cluster: old_identity.cluster,
            cluster_spike_count: old_identity.spike_count,
            cluster_spike_fingerprint: old_identity.cluster_spike_fingerprint,
            d_pcs: DEFAULT_D,
            channel_idx: DEFAULT_CHANNEL_IDX,
            max_background: DEFAULT_MAX_BACKGROUND,
        });
        store
            .put(
                &old_key,
                &pc_subspace::CachedPcSubspace {
                    features: vec![1.0, 2.0, 3.0],
                    is_in_cluster: vec![true],
                    d: DEFAULT_D as u32,
                    algo_version: pc_subspace::ALGO_VERSION,
                },
            )
            .unwrap();
        let old_path = store
            .root()
            .join(old_key.kind)
            .join(format!("{}.rkyv", old_key.fingerprint.hex()));
        assert!(old_path.exists());

        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(2),
        })
        .unwrap();
        s.invalidate_caches(&store).unwrap();
        drop(store);

        let reopened = CacheStore::open(dir.path()).unwrap();
        assert!(
            reopened
                .get::<pc_subspace::CachedPcSubspace>(&old_key)
                .unwrap()
                .is_none(),
            "pre-merge archive should not survive save/next-open invalidation"
        );
        assert!(!old_path.exists());
    }

    /// The bucket-based identity must hash exactly what the old full scan
    /// did, or existing cache entries would silently stop matching.
    #[test]
    fn cache_identity_matches_the_full_scan_after_merge_and_split() {
        let reference = |s: &Session<MockProvider>, cluster: ClusterId| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"sorrel-pc-subspace-cluster-spikes-v1");
            let mut count = 0usize;
            for (g, &c) in s.spike_clusters_global().iter().enumerate() {
                if c == cluster {
                    count += 1;
                    hasher.update(&(g as u64).to_le_bytes());
                }
            }
            (count, *hasher.finalize().as_bytes())
        };
        let (mut s, _d) = fresh_session();
        let check = |s: &Session<MockProvider>| {
            for c in (0..s.n_clusters()).map(ClusterId) {
                let id = s.cache_identity(c);
                assert_eq!(
                    (id.spike_count, id.cluster_spike_fingerprint),
                    reference(s, c)
                );
            }
        };
        check(&s);
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(2),
        })
        .unwrap();
        check(&s);
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(2),
            spike_idx: vec![1, 3],
            new_cluster: ClusterId(0),
            by: crate::command::Method::Manual,
        })
        .unwrap();
        check(&s);
        s.dispatch(CurationCommand::Undo).unwrap();
        check(&s);
    }

    /// A failed apply is never the redo target, and when the journal cannot
    /// take the head fixup either, the error says so and later edits still
    /// replay (the journal's tail names the failed node as head).
    #[test]
    fn failed_apply_is_not_a_redo_target_and_propagates_the_fixup_error() {
        let (mut s, dir) = fresh_session();
        s.dispatch(relabel(0, PhyLabelOp::SetMua)).unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.redo_len(), 1);
        s.dispatch(CurationCommand::Redo).unwrap();
        // Fails, and its fixup is journaled: Redo must not enter it.
        s.fail_apply = true;
        assert!(s.dispatch(relabel(1, PhyLabelOp::SetNoise)).is_err());
        s.fail_apply = false;
        assert_eq!((s.history_len(), s.redo_len()), (1, 0));
        s.dispatch(CurationCommand::Redo).unwrap();
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Unsorted));

        // Same failure with a journal that rejects the fixup append.
        s.fail_apply = true;
        s.journal.inject_write_failure(1);
        let err = s.dispatch(relabel(1, PhyLabelOp::SetNoise)).unwrap_err();
        assert!(format!("{err:#}").contains("journal head could not be corrected"));
        s.fail_apply = false;
        // The next edit's parent is the old head, not the failed node.
        s.dispatch(relabel(2, PhyLabelOp::SetGood)).unwrap();
        drop(s);
        let s = reopen(dir.path());
        assert_eq!(s.label(ClusterId(2)), Some(MockLabel::Good));
        assert_eq!(s.label(ClusterId(1)), Some(MockLabel::Unsorted));
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Mua));
    }

    /// A crash between a failed node and its head fixup leaves the failed
    /// node as the journal's head: reopening drops it (and journals the
    /// fixup) instead of failing, and Redo does not walk into it.
    #[test]
    fn reopen_after_a_crash_before_the_head_fixup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("j.sqlite");
        let node = |id, parent, cmd| Record::Node {
            id,
            parent,
            actor: Actor::Human,
            ts_ms: 0,
            cmd,
        };
        {
            let mut j = Journal::open(&path).unwrap();
            j.append(&node(0, None, relabel(0, PhyLabelOp::SetMua)))
                .unwrap();
            // AddSpikes cannot apply on a provider without a phy directory.
            let bad = CurationCommand::AddSpikes(Default::default());
            j.append(&node(1, Some(0), bad)).unwrap();
        }
        let mut s = reopen(dir.path());
        assert_eq!(s.label(ClusterId(0)), Some(MockLabel::Mua));
        assert_eq!((s.history_len(), s.redo_len()), (1, 0));
        s.dispatch(CurationCommand::Redo).unwrap(); // nothing to redo
                                                    // The fixup is durable: a second reopen needs no repair.
        drop(s);
        let j = Journal::open(&path).unwrap();
        assert!(matches!(
            j.replay().unwrap().last(),
            Some(Record::Head { node: Some(0) })
        ));
        drop(j);
        assert_eq!(reopen(dir.path()).history_len(), 1);
    }

    /// Every spike once, each cluster as it stood at batch entry.
    #[test]
    fn pre_edit_spikes_of_a_batch_are_its_entry_state_with_no_duplicates() {
        let (mut s, _d) = fresh_session();
        let entry: Vec<(ClusterId, Vec<u32>)> = [0, 1, 2]
            .map(|c| {
                (
                    ClusterId(c),
                    s.cluster_index().global_indices(ClusterId(c)).to_vec(),
                )
            })
            .to_vec();
        let check = |s: &Session<MockProvider>, node, touched: &[u32]| {
            let mut got = s.pre_edit_spikes(node).unwrap();
            got.sort_by_key(|(c, _)| *c);
            let want: Vec<_> = entry
                .iter()
                .filter(|(c, _)| touched.contains(&c.0))
                .cloned()
                .collect();
            assert_eq!(got, want);
            let mut all: Vec<u32> = got.iter().flat_map(|(_, g)| g.clone()).collect();
            all.sort_unstable();
            all.dedup();
            assert_eq!(all.len(), got.iter().map(|(_, g)| g.len()).sum::<usize>());
        };
        // merge 0 -> 1, then 1 -> 2: the second snapshot of 1 already holds 0.
        s.dispatch(CurationCommand::Batch {
            children: vec![
                CurationCommand::Merge {
                    sources: vec![ClusterId(0)],
                    target: ClusterId(1),
                },
                CurationCommand::Merge {
                    sources: vec![ClusterId(1)],
                    target: ClusterId(2),
                },
            ],
        })
        .unwrap();
        check(&s, s.head().unwrap(), &[0, 1, 2]);
        s.dispatch(CurationCommand::Undo).unwrap();
        // split 0 (the new cluster is 3), then merge the new cluster into 1:
        // 3 did not exist at entry, so it is not listed (its spikes are 0's).
        s.dispatch(CurationCommand::Batch {
            children: vec![
                CurationCommand::Split {
                    cluster: ClusterId(0),
                    spike_idx: vec![0, 2],
                    new_cluster: ClusterId(3),
                    by: Method::Manual,
                },
                CurationCommand::Merge {
                    sources: vec![ClusterId(3)],
                    target: ClusterId(1),
                },
            ],
        })
        .unwrap();
        check(&s, s.head().unwrap(), &[0, 1]);
    }

    #[test]
    fn pre_edit_spikes_match_the_memberships_before_each_edit() {
        let (mut s, _d) = fresh_session();
        let members = |s: &Session<MockProvider>, cs: &[u32]| -> Vec<(ClusterId, Vec<u32>)> {
            cs.iter()
                .map(|&c| {
                    let c = ClusterId(c);
                    (c, s.cluster_index().global_indices(c).to_vec())
                })
                .collect()
        };
        let sorted = |mut v: Vec<(ClusterId, Vec<u32>)>| {
            v.sort_by_key(|(c, _)| *c);
            v
        };
        let before_split = members(&s, &[0]);
        s.dispatch(CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![0, 2],
            new_cluster: ClusterId(0),
            by: Method::Manual,
        })
        .unwrap();
        let split = s.head().unwrap();
        assert_eq!(s.pre_edit_spikes(split), Some(before_split));

        let before_merge = members(&s, &[1, 2]);
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(2),
        })
        .unwrap();
        let merge = s.head().unwrap();
        assert_eq!(s.pre_edit_spikes(merge).map(sorted), Some(before_merge));
        // Earlier nodes on the head path keep their record.
        assert!(s.pre_edit_spikes(split).is_some());

        // A batch is the union of its children's first states.
        let before_batch = members(&s, &[0, 1, 2]);
        s.dispatch(CurationCommand::Batch {
            children: vec![
                CurationCommand::Merge {
                    sources: vec![ClusterId(0)],
                    target: ClusterId(2),
                },
                CurationCommand::Merge {
                    sources: vec![ClusterId(2)],
                    target: ClusterId(1),
                },
            ],
        })
        .unwrap();
        let batch = s.head().unwrap();
        assert_eq!(s.pre_edit_spikes(batch).map(sorted), Some(before_batch));

        // Nodes that move no spikes, unknown nodes and undone nodes: None.
        s.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })
        .unwrap();
        assert_eq!(s.pre_edit_spikes(s.head().unwrap()), None);
        assert_eq!(s.pre_edit_spikes(999), None);
        s.dispatch(CurationCommand::Undo).unwrap();
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.pre_edit_spikes(batch), None, "off the head path");
        assert!(s.pre_edit_spikes(merge).is_some());
        for n in [batch, merge, 999] {
            assert_eq!(s.has_pre_edit(n), s.pre_edit_spikes(n).is_some());
        }
    }

    #[test]
    fn last_merge_into_finds_the_latest_on_path_merge_targeting_the_cluster() {
        let (mut s, _d) = fresh_session();
        let (a, b, c) = (ClusterId(0), ClusterId(1), ClusterId(2));
        let merge = |sources, target| CurationCommand::Merge { sources, target };
        assert_eq!(s.last_merge_into(b), None);
        s.dispatch(merge(vec![a], b)).unwrap();
        let first = s.head().unwrap();
        assert_eq!(s.last_merge_into(b), Some(first));
        // A source or an untouched cluster was not merged into.
        assert_eq!((s.last_merge_into(a), s.last_merge_into(c)), (None, None));
        // The latest merge wins, also inside a batch.
        s.dispatch(CurationCommand::Batch {
            children: vec![
                CurationCommand::Relabel {
                    cluster: c,
                    op: PhyLabelOp::SetGood,
                },
                merge(vec![c], b),
            ],
        })
        .unwrap();
        let second = s.head().unwrap();
        assert_eq!(s.last_merge_into(b), Some(second));
        // Undone merges are off the path.
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.last_merge_into(b), Some(first));
        s.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(s.last_merge_into(b), None);
    }

    #[test]
    fn pre_merge_spikes_is_the_state_just_before_the_last_merge_into_it() {
        // A batch merges a into b, then b into c. Before the final merge b
        // already held a's spikes; the pre-state of the whole batch would
        // list them under a instead.
        let (mut s, _d) = fresh_session();
        let (a, b, c) = (ClusterId(0), ClusterId(1), ClusterId(2));
        let g = |s: &Session<MockProvider>, k| s.cluster_index().global_indices(k).to_vec();
        let (ga, gb, gc) = (g(&s, a), g(&s, b), g(&s, c));
        let merge = |sources, target| CurationCommand::Merge { sources, target };
        s.dispatch(CurationCommand::Batch {
            children: vec![merge(vec![a], b), merge(vec![b], c)],
        })
        .unwrap();
        let node = s.last_merge_into(c).unwrap();
        let mut b_before: Vec<u32> = ga.iter().chain(&gb).copied().collect();
        b_before.sort_unstable();
        let pre = s.pre_merge_spikes(node, c).unwrap();
        let of = |k| {
            let mut v = pre.iter().find(|(x, _)| *x == k).unwrap().1.clone();
            v.sort_unstable();
            v
        };
        assert_eq!(pre[0].0, c, "target first");
        assert_eq!(of(c), gc);
        assert_eq!(of(b), b_before, "b already holds a's spikes");
        assert!(
            pre.iter().all(|(k, _)| *k != a),
            "a is not a source of that merge"
        );
        // Each spike once.
        let mut all: Vec<u32> = pre.iter().flat_map(|(_, v)| v.clone()).collect();
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n);
        // Not a merge target here, or off the path: no answer.
        assert!(s.pre_merge_spikes(node, a).is_none());
        s.dispatch(CurationCommand::Undo).unwrap();
        assert!(s.pre_merge_spikes(node, c).is_none());
    }
}
