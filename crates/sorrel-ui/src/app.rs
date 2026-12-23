use crate::amplitude_view::AmplitudeViewState;
use crate::cluster_view::{
    cluster_table, ClusterRows, ClusterTableState, RowInputs, TableAction, TableCtx,
};
use crate::feature_view::FeatureViewState;
use crate::intent::{Intent, MoveTarget};
use crate::jobs::{read, write, Job, JobCtx, JobPoll};
use crate::layout::{self, Pane, TraceControls, ViewAction, ViewBehavior};
use crate::prefs::UiPrefs;
use crate::rehome_view::{clear_review_brush, review_brush, RehomeAction, RehomeState};
use crate::selection::SelectionSet;
use crate::shell::CloseState;
use crate::similarity_view::{SimilarityPane, SimilarityState};
use crate::views::{
    CcgCache, QualityCache, RasterCache, SuggestAction, SuggestCache, WaveformCache,
};
use crate::widgets::TraceCache;
use crate::{RerunExecutor, SorterProbeExecutor};
use eframe::egui;
use sorrel_compute::RefractoryParams;
use sorrel_data::rehome::{apply_rehome, RehomeCommitError, RehomeCommitPlan};
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::SpikeDepths;
use sorrel_data::{
    actor_name, describe_command, export_qc, save_session, Actor, AgentPolicy, CurationCommand,
    HostEvent, PhyLabelOp, Session, SessionHost,
};
use sorrel_gpu::GpuContext;
use sorrel_io::{ClusterId, DataProvider, Events, HasGeometry};
use sorrel_render::{GpuTracePreproc, TracePreproc};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, RwLock};
use std::time::Instant;

/// Render a `PathBuf` for the top bar: keep the last two segments so users
/// recognise it (`run42/ks4`) without overflowing the bar on deep paths.
/// Paths that already have ≤2 *named* components (root excluded) are shown
/// verbatim, so `/a/b` stays `/a/b` rather than becoming `…/a/b`.
fn short_path(p: &Path) -> String {
    let named: Vec<&std::ffi::OsStr> = p
        .iter()
        .filter(|s| *s != std::path::Component::RootDir.as_os_str())
        .collect();
    if named.len() <= 2 {
        return p.display().to_string();
    }
    let tail = &named[named.len() - 2..];
    format!(
        "…/{}",
        tail.iter()
            .map(|s| s.to_string_lossy())
            .collect::<Vec<_>>()
            .join("/")
    )
}

fn toast(msg: impl Into<String>) -> Option<(String, Instant)> {
    Some((msg.into(), Instant::now()))
}

/// The selection after an edit, computed from the edit's own event.
type Follow = Box<dyn FnOnce(&HostEvent) -> Vec<ClusterId>>;

/// The ids a split allocated: the tail of its event's clusters.
fn new_ids(ev: &HostEvent, k: usize) -> &[ClusterId] {
    &ev.clusters[ev.clusters.len().saturating_sub(k)..]
}

/// Why accepting `p` would no longer do what it proposed, if so: a cluster
/// it names has since been emptied, or a split index is out of range.
fn stale_reason<P: DataProvider>(
    p: &sorrel_data::proposals::Proposal,
    s: &Session<P>,
) -> Option<String> {
    use sorrel_data::proposals::Action;
    let named: Vec<ClusterId> = p.clusters();
    if let Some(c) = named.iter().find(|&&c| s.spike_times(c).is_empty()) {
        return Some(format!("cluster {} is empty now", c.0));
    }
    match &p.action {
        Action::Split { cluster, spike_idx } if p.is_rerun_rehome() => {
            let Some(dest) = p.rerun_destination() else {
                return Some("rerun proposal is missing its destination cluster".into());
            };
            let expected_basis = format!(
                "rehome:{}:{}",
                sorrel_data::proposals::spike_basis(s, *cluster),
                sorrel_data::proposals::spike_basis(s, dest),
            );
            if p.basis.as_ref().is_some_and(|b| *b != expected_basis) {
                return Some(format!(
                    "cluster {} or {} changed since the rerun proposal was queued",
                    cluster.0, dest.0
                ));
            }
            let n = s.spike_times(*cluster).len();
            spike_idx
                .iter()
                .any(|&i| i as usize >= n)
                .then(|| format!("cluster {} has only {n} spikes now", cluster.0))
        }
        Action::Split { cluster, spike_idx } => {
            // The indices are positions in the membership it was proposed on.
            if p.basis
                .as_ref()
                .is_some_and(|b| *b != sorrel_data::proposals::spike_basis(s, *cluster))
            {
                return Some(format!(
                    "cluster {} changed since it was proposed",
                    cluster.0
                ));
            }
            let n = s.spike_times(*cluster).len();
            spike_idx
                .iter()
                .any(|&i| i as usize >= n)
                .then(|| format!("cluster {} has only {n} spikes now", cluster.0))
        }
        _ => None,
    }
}

/// Select a split's source and the new half it made.
fn follow_split(cluster: ClusterId) -> Follow {
    Box::new(move |ev| [&[cluster][..], new_ids(ev, 1)].concat())
}

/// Local spike indices in `0..n_spikes` that are NOT in `keep` (sorted,
/// deduplicated). Used when a lasso / k-means cut keeps the selected spikes
/// in their original cluster (preserving its ID and label) and moves the
/// cut-away remainder to a new `unsorted` cluster.
///
/// Returns `Ok(Vec::new())` when every spike is in `keep` (nothing to cut)
/// and `Err` if any index in `keep` is out of range.
fn complement_spike_idx(n_spikes: usize, keep: &[u32]) -> anyhow::Result<Vec<u32>> {
    let mut kept = vec![false; n_spikes];
    let mut kept_count = 0usize;
    for &idx in keep {
        let Some(slot) = kept.get_mut(idx as usize) else {
            anyhow::bail!("spike index {idx} out of range for cluster of {n_spikes} spikes");
        };
        if !*slot {
            *slot = true;
            kept_count += 1;
        }
    }
    if kept_count == n_spikes {
        return Ok(Vec::new());
    }
    Ok((0..n_spikes as u32)
        .filter(|&i| !kept[i as usize])
        .collect())
}

/// Per-spike depth estimator a backend can plug in (see
/// [`SorrelApp::set_depth_source`]).
pub type DepthFn<P> = fn(&Session<P>) -> Option<SpikeDepths>;

/// Whole-dataset phy exporter the binary plugs in (see
/// [`SorrelApp::set_phy_export`]); returns the directory it wrote.
pub type PhyExportFn<P> = Arc<dyn Fn(&Session<P>) -> anyhow::Result<PathBuf> + Send + Sync>;

/// What the window keeps while it serves MCP clients: the listener, the
/// `select` requests and the selection it publishes.
struct McpLink {
    _listener: sorrel_data::ListenerHandle,
    select: Receiver<Vec<ClusterId>>,
    selection: sorrel_data::SharedSelection,
}

/// A waker that repaints the window once its context is known.
fn waker(ctx: &Arc<std::sync::OnceLock<egui::Context>>) -> impl Fn() + Send + Sync + 'static {
    let ctx = Arc::clone(ctx);
    move || {
        if let Some(c) = ctx.get() {
            c.request_repaint();
        }
    }
}

/// One line for a proposal: who, what, how sure.
pub(crate) fn describe_proposal(p: &sorrel_data::proposals::Proposal) -> String {
    use sorrel_data::proposals::Action;
    let ids = |c: &[ClusterId]| {
        c.iter()
            .map(|c| c.0.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let what = match &p.action {
        Action::Relabel { cluster, label } => format!("relabel {} as {label}", cluster.0),
        Action::Merge { clusters } => match clusters.split_first() {
            Some((t, rest)) => format!("merge {} into {}", ids(rest), t.0),
            None => "merge".into(),
        },
        Action::Split { cluster, spike_idx } if p.is_rerun_rehome() => {
            match p.rerun_destination() {
                Some(dest) => format!(
                    "rehome {} core spikes from {} into {}",
                    spike_idx.len(),
                    cluster.0,
                    dest.0
                ),
                None => format!("rehome {} core spikes from {}", spike_idx.len(), cluster.0),
            }
        }
        Action::Split { cluster, spike_idx } => {
            format!("split {} spikes off {}", spike_idx.len(), cluster.0)
        }
        Action::Accept { cluster } => format!("keep {} as it is", cluster.0),
    };
    let by = p
        .proposer
        .clone()
        .unwrap_or_else(|| p.source.tag().trim_start_matches("src:").to_owned());
    format!("{by}: {what} ({:.0}%)", p.confidence * 100.0)
}

/// How long the clusters another actor touched stay highlighted.
const HIGHLIGHT: std::time::Duration = std::time::Duration::from_secs(3);

/// Generic eframe app. The whole window is monomorphised against `P`.
///
/// The session is owned by a [`SessionHost`] and sits behind its
/// `Arc<RwLock<_>>`: the UI thread takes short read locks per frame,
/// curation commands go through [`SessionHost::apply`] (the write lock),
/// and background jobs (Suggest ranking, quality metrics, initial seeding)
/// hold a read or write lock on worker threads — see [`crate::jobs`].
pub struct SorrelApp<P: DataProvider + ApplyPhyLabel> {
    profile: Option<Box<crate::profile::Profile>>,
    script: Option<Box<crate::profile::Script>>,
    host: Arc<SessionHost<P>>,
    /// `host.session()`, kept for the per-frame reads.
    session: Arc<RwLock<Session<P>>>,
    /// `Some` while the initial seed/replay runs on a worker thread; the
    /// session must not be touched until it reports.
    loading: Option<Receiver<anyhow::Result<()>>>,
    load_error: Option<String>,
    label_str: fn(&P::Label) -> &'static str,
    selection: SelectionSet,
    window_start: u64,
    window_len: u32,
    target_points: usize,
    error: Option<String>,
    janus: bool,
    refit_config: sorrel_io::RefitConfig,
    /// Host state (prefs, screenshots) and classical save target. A Janus
    /// save publishes the bundle journal, not files under this directory.
    save_dir: Option<PathBuf>,
    stored_snippets: bool,
    session_key: Option<String>,
    mcp_registry_key: Option<String>,
    /// See [`SorrelApp::set_save_dir`].
    reseal_on_save: bool,
    /// Preferences read from the dataset, applied once loading completes.
    pending_prefs: Option<UiPrefs>,
    /// Last status message + the time it was set, so the top bar can fade
    /// it out after a few seconds rather than pinning it.
    status: Option<(String, Instant)>,
    /// Hover text of the "saved" status chip once a save succeeded.
    last_save: Option<String>,
    /// Optional pre-processing applied to the trace window before LTTB.
    trace_cfg: TracePreproc,
    /// Dockable view layout — every view is a tile the user can drag,
    /// split, close and reopen.
    tree: egui_tiles::Tree<Pane>,
    /// Maximized pane and pop-out windows (not persisted).
    detached: layout::Detached,
    /// Cross-view brushes (spike set, time range, hover, ghost).
    brushes: crate::brush::Brushes,
    /// Probe geometry — set by the binary when the backend exposes it.
    /// Empty means the WaveformView falls back to single-channel layout.
    channel_positions: Vec<[f32; 2]>,
    /// Waveform/CCG/ISI parameters and hidden table columns (phy state_attrs).
    pub view_params: crate::prefs::ViewParams,
    /// Shank id per raw channel; empty when the backend has one shank or
    /// no geometry. Enables the per-shank CMR toggle in the trace pane.
    channel_shanks: Vec<u32>,
    per_shank_cmr: bool,
    waveform_cache: WaveformCache,
    table_state: ClusterTableState,
    /// Table cells shared by the Clusters panel and the Similar pane.
    cluster_rows: ClusterRows,
    /// Per-cluster quality metrics (phy `cluster_*.tsv` / `quality_metrics.csv`).
    cluster_metrics: sorrel_io::QualityMetrics,
    similarity: SimilarityState,
    feature_state: FeatureViewState,
    amplitude_state: AmplitudeViewState,
    preview_split: Option<(u64, ClusterId, u64)>,
    cluster_scatter: crate::cluster_scatter::ClusterScatterState,
    template_features: crate::template_feature_view::TemplateFeatureState,
    /// Panes frozen on a selection (phy `toggle_auto_update`).
    frozen: std::collections::HashMap<Pane, Vec<ClusterId>>,
    screenshot_pane: Option<Pane>,
    template_grid: crate::template_grid::TemplateGridCache,
    trace_display: crate::widgets::TraceDisplay,
    /// phy `toggle_spike_reorder` (Ctrl+R): time axes use `spike_reorder.npy`.
    spike_reorder: bool,
    trace_image: crate::trace_image::TraceImageCache,
    spike_attrs: crate::spike_attr_view::SpikeAttrState,
    sort: crate::sort_view::SortView,
    recluster: Option<crate::sort_view::ReclusterBackend<P>>,
    /// phy v2.1 merge mode: the selection from before entry while the
    /// staged clusters (the best part) collect similar candidates.
    merge_mode: Option<SelectionSet>,
    /// phy colour field for unselected clusters, and its colours cached
    /// per `(version, scheme, depths known)` with a generation.
    scheme: crate::theme::ColourScheme,
    scheme_colours: Option<SchemeColours>,
    scheme_gen: u64,
    /// Pane rects waiting for a screenshot of their viewport.
    pending_screenshots: Vec<(Pane, egui::Rect, egui::ViewportId)>,
    raster_cache: RasterCache,
    suggest_cache: SuggestCache,
    rehome: RehomeState,
    ccg_cache: CcgCache,
    quality_cache: QualityCache,
    trace_cache: TraceCache,
    /// Dataset events (`events.csv` / `events.npy` next to the data) for
    /// the PSTH pane.
    events: Option<Arc<Events>>,
    psth_state: crate::views::PsthState,
    psth_cache: crate::views::PsthCache,
    /// Backend-specific spike-depth estimator (see [`Self::set_depth_source`]).
    depth_fn: Option<DepthFn<P>>,
    /// Depths memoised per curation version, computed on a worker.
    depth_memo: crate::jobs::Memo<u64, Arc<Option<SpikeDepths>>>,
    /// Phy exporter (see [`Self::set_phy_export`]); no button when unset.
    phy_export: Option<PhyExportFn<P>>,
    /// The running export. Not cancelled by curation: a command waits for
    /// its read lock instead, so a long copy is never silently dropped.
    phy_export_job: Option<Job<(), anyhow::Result<PathBuf>>>,
    /// GPU compute pipelines for trace CMR + HP filtering. `None` until the
    /// app is installed onto an eframe wgpu render state.
    gpu_preproc: Option<GpuTracePreproc>,
    /// A destructive action awaiting user confirmation. Staging it here
    /// lets the user back out before anything hits the journal.
    pending_confirm: Option<PendingConfirm>,
    /// Where this tab is in closing; the [`Shell`](crate::shell::Shell) reads it.
    close_state: CloseState,
    show_help: bool,
    /// phy snippet bar text while open (`:` or `l`).
    snippet: Option<String>,
    /// MCP clients' link to this window (see [`Self::serve_mcp`]).
    mcp: Option<McpLink>,
    /// `serve_mcp` asked while the loader still owned the session: started
    /// once loading succeeds, never if it fails.
    mcp_after_load: Option<fn(&mut Self) -> anyhow::Result<()>>,
    /// The host's events (subscribed at build) and the context their waker
    /// repaints, known from the first frame.
    host_events: Receiver<HostEvent>,
    repaint: Arc<std::sync::OnceLock<egui::Context>>,
    /// Clusters the last edit by another actor touched, and when: tinted
    /// for `highlight_for` ([`HIGHLIGHT`] unless a test pins it).
    highlight: Option<(Vec<ClusterId>, Instant)>,
    highlight_for: std::time::Duration,
    /// How long the status toast stays (5 s unless a test pins it).
    toast_for: std::time::Duration,
    /// AA-contrast visuals go in on the first frame (no ctx before then).
    visuals_installed: bool,
}

/// Scheme colours keyed by `(version, scheme, depths known)`, with the
/// generation the raster re-colours on.
type SchemeColours = (
    (u64, crate::theme::ColourScheme, bool),
    u64,
    Vec<Option<egui::Color32>>,
);

/// A staged action that needs explicit user approval before it runs.
#[derive(Debug)]
struct PendingConfirm {
    /// Short headline shown in the dialog title.
    title: String,
    /// Human prose explaining what will happen. Multi-line.
    body: String,
    action: ConfirmAction,
    /// Status message to show on success — typically explains how to undo.
    on_success: String,
}

#[derive(Debug)]
enum ConfirmAction {
    /// Dispatch this curation command (bulk merges from the Suggest tab).
    Dispatch(CurationCommand),
    Rehome(Box<RehomeCommitPlan>),
    Rerun {
        plan_id: String,
        candidate: ClusterId,
        rerun_unit: u32,
        apply_digest: String,
    },
    /// Close this tab; the dialog offers "Save & quit" as well.
    Quit,
}

impl<P: DataProvider + ApplyPhyLabel> SorrelApp<P> {
    /// Trusted launch override for this Janus tab. An empty config follows Settings.
    pub fn set_refit_config(&mut self, config: sorrel_io::RefitConfig) {
        self.refit_config = config;
    }

    /// App over an already seeded and replayed session.
    pub fn new(session: Session<P>, label_str: fn(&P::Label) -> &'static str) -> Self {
        let mut app = Self::build(session, label_str);
        app.finish_loading();
        app
    }

    /// App over a bare session; `loader` (seeding, journal replay) runs
    /// on a worker thread holding the write lock while the window shows a
    /// loading screen, so a large recording opens without a frozen UI.
    pub fn with_loader(
        session: Session<P>,
        label_str: fn(&P::Label) -> &'static str,
        loader: impl FnOnce(&mut Session<P>) -> anyhow::Result<()> + Send + 'static,
    ) -> Self {
        let mut app = Self::build(session, label_str);
        let (tx, rx) = std::sync::mpsc::channel();
        let shared = Arc::clone(&app.session);
        std::thread::Builder::new()
            .name("sorrel-load".into())
            .spawn(move || {
                let result = loader(&mut write(&shared));
                let _ = tx.send(result);
            })
            .expect("spawn sorrel loader thread");
        app.loading = Some(rx);
        app
    }

    fn build(session: Session<P>, label_str: fn(&P::Label) -> &'static str) -> Self {
        log::info!(
            "Sorrel {} polygon-input-v3 · executable {}",
            env!("CARGO_PKG_VERSION"),
            std::env::current_exe().map_or_else(|_| "unknown".into(), |p| p.display().to_string())
        );
        let window_len = (session.provider.sample_rate() as u32).max(1) / 10; // 100 ms
        let stored_snippets = session.provider.stored_snippet_window().is_some();
        let janus = session.provider.generative().is_some();
        let host = Arc::new(SessionHost::new(session));
        let repaint = Arc::new(std::sync::OnceLock::<egui::Context>::new());
        let host_events = host.subscribe(waker(&repaint));
        Self {
            profile: crate::profile::Profile::from_env(),
            script: crate::profile::Script::from_env(),
            session: Arc::clone(host.session()),
            host,
            loading: None,
            load_error: None,
            last_save: None,
            label_str,
            selection: SelectionSet::new(),
            window_start: 0,
            window_len,
            target_points: 1024,
            error: None,
            save_dir: None,
            janus,
            refit_config: Default::default(),
            stored_snippets,
            session_key: None,
            mcp_registry_key: None,
            reseal_on_save: false,
            pending_prefs: None,
            status: None,
            trace_cfg: TracePreproc::Off,
            tree: layout::default_tree(),
            detached: Default::default(),
            brushes: Default::default(),
            channel_positions: Vec::new(),
            view_params: Default::default(),
            channel_shanks: Vec::new(),
            per_shank_cmr: true,
            waveform_cache: WaveformCache::new(),
            table_state: ClusterTableState::default(),
            cluster_rows: ClusterRows::default(),
            cluster_metrics: Default::default(),
            similarity: SimilarityState::default(),
            feature_state: FeatureViewState::default(),
            amplitude_state: AmplitudeViewState::default(),
            preview_split: None,
            cluster_scatter: Default::default(),
            template_features: Default::default(),
            frozen: Default::default(),
            screenshot_pane: None,
            template_grid: Default::default(),
            trace_display: Default::default(),
            spike_reorder: false,
            trace_image: Default::default(),
            spike_attrs: Default::default(),
            sort: Default::default(),
            recluster: None,
            merge_mode: None,
            scheme: Default::default(),
            scheme_colours: None,
            scheme_gen: 0,
            pending_screenshots: Vec::new(),
            raster_cache: RasterCache::new(),
            suggest_cache: SuggestCache::new(),
            rehome: RehomeState::default(),
            ccg_cache: CcgCache::new(),
            quality_cache: QualityCache::new(),
            trace_cache: TraceCache::default(),
            events: None,
            psth_state: Default::default(),
            psth_cache: Default::default(),
            depth_fn: None,
            depth_memo: Default::default(),
            phy_export: None,
            phy_export_job: None,
            gpu_preproc: None,
            pending_confirm: None,
            close_state: CloseState::Open,
            show_help: false,
            snippet: None,
            mcp: None,
            mcp_after_load: None,
            host_events,
            repaint,
            highlight: None,
            highlight_for: HIGHLIGHT,
            toast_for: std::time::Duration::from_secs(5),
            visuals_installed: false,
        }
    }

    /// Called once the session is seeded: initial selection, clean-state
    /// snapshot, and the per-dataset prefs.
    fn finish_loading(&mut self) {
        let (n_clusters, sr, first_live) = {
            let s = read(&self.session);
            let n = s.n_clusters();
            let first = (0..n)
                .map(ClusterId)
                .find(|&c| !s.spike_times(c).is_empty());
            (n, s.provider.sample_rate(), first)
        };
        if self.selection.is_empty() {
            if let Some(c) = first_live {
                self.selection = SelectionSet::single(c);
            }
        }
        if let Some(prefs) = self.pending_prefs.take() {
            self.apply_prefs(prefs, n_clusters, sr);
        }
    }

    fn apply_prefs(&mut self, prefs: UiPrefs, n_clusters: u32, sr: f32) {
        if let Some(tree) = prefs.tree.filter(|t| !t.is_empty()) {
            self.tree = tree;
        }
        if let Some(col) = prefs.sort_by {
            self.table_state.sort_by = col;
            self.table_state.sort_descending = prefs.sort_descending;
        }
        self.table_state.hide_noise = prefs.hide_noise;
        self.view_params = prefs.views;
        if let Some(ms) = prefs.window_ms {
            self.window_len = ((ms / 1000.0) * sr.max(1.0)).round().max(1.0) as u32;
        }
        // A Janus spike band is already filtered. Never inherit a classical HP setting.
        let hp = (prefs.hp && !self.janus).then_some(TracePreproc::HP_DEFAULT_HZ);
        self.trace_cfg = TracePreproc::from_flags(hp, prefs.cmr);
        let anchor = prefs.anchor.filter(|&a| {
            a < n_clusters && !read(&self.session).spike_times(ClusterId(a)).is_empty()
        });
        if let Some(anchor) = anchor {
            self.selection = SelectionSet::single(ClusterId(anchor));
        }
    }

    fn save_prefs(&self) {
        let Some(dir) = self.save_dir.as_deref() else {
            return;
        };
        let sr = if self.loading.is_none() {
            read(&self.session).provider.sample_rate().max(1.0)
        } else {
            return;
        };
        let prefs = UiPrefs {
            tree: Some(self.tree.clone()),
            sort_by: Some(self.table_state.sort_by.clone()),
            sort_descending: self.table_state.sort_descending,
            hide_noise: self.table_state.hide_noise,
            window_ms: Some(self.window_len as f32 * 1000.0 / sr),
            hp: self.trace_cfg.hp().is_some(),
            cmr: self.trace_cfg.has_cmr(),
            anchor: self.selection.anchor().map(|c| c.0),
            views: self.view_params.clone(),
        };
        if let Err(e) = prefs.save(dir) {
            log::warn!("could not write UI prefs: {e}");
        }
    }

    /// The shared session (tests and embedders inspect curation state).
    pub fn session(&self) -> &Arc<RwLock<Session<P>>> {
        &self.session
    }

    /// Cross-view brush state, for tests that assert what one view wrote.
    #[doc(hidden)]
    pub fn brushes(&self) -> &crate::brush::Brushes {
        &self.brushes
    }

    #[doc(hidden)]
    pub fn feature_interaction_summary(&self) -> crate::feature_view::FeatureInteractionSummary {
        self.feature_state.interaction_summary()
    }

    /// Ordered selection, for embedders and keyboard regression tests.
    pub fn selected_clusters(&self) -> &[ClusterId] {
        self.selection.as_slice()
    }

    /// Progress and exact valid/total counts for the all-spike waveform view.
    pub fn waveform_all_summary(&self) -> crate::waveform_view::WaveformAllSummary {
        self.waveform_cache.all_spikes_summary()
    }

    /// The host that owns the session; other frontends (MCP, remote) edit
    /// through it.
    pub fn host(&self) -> &Arc<SessionHost<P>> {
        &self.host
    }

    pub fn set_session_key(&mut self, key: String) {
        if self.session_key.as_ref().is_some_and(|old| old != &key) {
            // Do not carry outstanding replies or manifest consent across datasets.
            self.trace_cache.janus = None;
        }
        self.session_key = Some(key);
    }

    pub fn set_mcp_registry_key(&mut self, key: String) {
        self.mcp_registry_key = Some(key);
    }

    /// Serve this window's session to MCP clients (`sorrel mcp` with matching open arguments
    /// attaches): a loopback listener next to the save directory, whose
    /// `select` moves this selection. Needs `set_save_dir` first.
    pub fn serve_mcp(&mut self) -> anyhow::Result<()>
    where
        P: HasGeometry + 'static,
        Session<P>: Send + Sync,
    {
        let dir = self
            .save_dir
            .clone()
            .ok_or_else(|| anyhow::anyhow!("MCP needs a save directory"))?;
        // A client must never edit a bare or half-replayed session.
        if self.loading.is_some() {
            self.mcp_after_load = Some(Self::serve_mcp);
            return Ok(());
        }
        let (tx, select) = std::sync::mpsc::channel();
        let selection = sorrel_data::SharedSelection::default();
        let ui = sorrel_data::Ui {
            selection: Arc::clone(&selection),
            select: tx,
            wake: Arc::new(waker(&self.repaint)),
        };
        let listener = sorrel_data::serve::spawn_listener_for_session(
            Arc::clone(&self.host),
            &dir,
            self.reseal_on_save,
            self.label_str,
            Some(Arc::new(ui)),
            self.session_key.as_deref(),
            self.mcp_registry_key.as_deref(),
        )?;
        self.mcp = Some(McpLink {
            _listener: listener,
            select,
            selection,
        });
        Ok(())
    }

    /// Show what other actors did since the last frame and apply what MCP
    /// clients asked for: an edit by an agent (or a remote guest) is named
    /// in the toast ("codex: merge …"), its clusters are highlighted and
    /// selected, as a human edit selects its result; `select` replaces the
    /// selection; the selection is published back for `selection`.
    fn poll_host(&mut self) {
        let theirs: Vec<HostEvent> = self
            .host_events
            .try_iter()
            .filter(|event| {
                let local_refit = self
                    .trace_cache
                    .janus
                    .as_mut()
                    .is_some_and(|state| state.refit.observe_event(event));
                !local_refit && event.actor != Actor::Human
            })
            .collect();
        if let Some(ev) = theirs.last() {
            self.status = toast(format!("{}: {}", actor_name(&ev.actor), ev.desc));
            let live: Vec<ClusterId> = {
                let s = read(&self.session);
                theirs
                    .iter()
                    .flat_map(|e| e.clusters.iter().copied())
                    .filter(|&c| !s.spike_times(c).is_empty())
                    .collect()
            };
            if let Some((&first, rest)) = live.split_first() {
                self.selection.replace(first);
                rest.iter().for_each(|&c| self.selection.toggle(c));
            }
            self.drop_missing_clusters();
            self.highlight = Some((live, Instant::now()));
        }
        let Some(link) = &self.mcp else { return };
        for ids in link.select.try_iter() {
            let live: Vec<ClusterId> = {
                let s = read(&self.session);
                ids.into_iter()
                    .filter(|&c| c.0 < s.n_clusters() && !s.spike_times(c).is_empty())
                    .collect()
            };
            if let Some((&first, rest)) = live.split_first() {
                self.selection.replace(first);
                rest.iter().for_each(|&c| self.selection.toggle(c));
            }
        }
        *link.selection.lock().unwrap_or_else(|p| p.into_inner()) =
            self.selection.as_slice().to_vec();
    }

    /// Top-bar agent strip: an activity dot (lit while the last agent edit
    /// is highlighted), the connected MCP clients, the pending proposals,
    /// and the Direct | Propose policy toggle.
    fn agent_indicator(&mut self, ui: &mut egui::Ui) {
        let theme = crate::theme::Theme::from_ui(ui);
        let active = self.highlighted().is_some();
        let agents = self.host.agents();
        let (r, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
        let dot = if active { theme.good } else { theme.caption };
        ui.painter().circle_filled(r.center(), 3.5, dot);
        let who = if agents.is_empty() {
            "no agent".to_string()
        } else {
            agents.join(", ")
        };
        ui.label(who).on_hover_text(if active {
            "An agent just edited; the touched clusters are highlighted"
        } else {
            "Connect with `sorrel mcp` and the same dataset path and open options"
        });
        let pending = self.host.proposals().len();
        if pending > 0
            && ui
                .button(egui::RichText::new(format!("{pending} to review")).color(theme.warn))
                .on_hover_text("Open the Proposals pane")
                .clicked()
        {
            layout::add_pane(&mut self.tree, Pane::Proposals, None);
        }
        let policy = self.host.policy();
        for (p, name, tip) in [
            (
                AgentPolicy::Direct,
                "Direct",
                "MCP agents edit directly; every edit is undoable",
            ),
            (
                AgentPolicy::ProposeOnly,
                "Propose",
                "MCP agents only propose; you accept or reject each one",
            ),
        ] {
            if ui
                .selectable_label(policy == p, name)
                .on_hover_text(tip)
                .clicked()
            {
                self.host.set_policy(p);
            }
        }
    }

    /// Accept (through the host, as a human decision that keeps the
    /// proposer as the method) or reject proposal `id`, and audit it.
    fn decide_proposal(&mut self, id: u64, accept: bool) {
        use sorrel_data::proposals::Action;
        let Some(p) = self.host.take_proposal(id) else {
            return;
        };
        let what = describe_proposal(&p);
        if p.is_rerun_rehome() && accept {
            self.cancel_jobs();
            let applied = match sorrel_data::rerun::apply_rerun_proposal(&self.host, &p) {
                Ok(_ev) => {
                    self.rehome.refresh();
                    self.rehome.follow_selection();
                    clear_review_brush(&mut self.brushes);
                    if let Some(dest) = p.rerun_destination() {
                        self.selection.replace(dest);
                    }
                    self.drop_missing_clusters();
                    true
                }
                Err(e) => {
                    log::warn!("rerun proposal accept failed: {what}: {e}");
                    self.error = Some(format!("{what} failed: {e}"));
                    false
                }
            };
            let outcome = if applied {
                sorrel_data::proposals::Outcome::Accepted
            } else {
                sorrel_data::proposals::Outcome::Superseded
            };
            if let Some(dir) = &self.save_dir {
                if let Err(e) = sorrel_data::proposals::record_outcome(dir, id, outcome) {
                    log::warn!("proposal audit log: {e}");
                }
            }
            if applied {
                self.status = toast(format!("accepted: {what}"));
            }
            return;
        }
        // Select the result the way the same edit made by hand would.
        let follow: Follow = match &p.action {
            _ if !accept => Box::new(|_| Vec::new()),
            Action::Merge { clusters } => {
                let target: Vec<_> = clusters.first().copied().into_iter().collect();
                Box::new(move |_| target)
            }
            Action::Split { cluster, .. } => follow_split(*cluster),
            _ => Box::new(|_| Vec::new()),
        };
        // Accept and relabel-reject can leave nothing to journal. A proposal
        // that no longer fits the clusters (or whose edit fails) is audited
        // as superseded and its card dropped; the error says why.
        // The staleness check and the commands (whose `Tag` edits replace a
        // cluster's whole tag list) are built under the write lock of the
        // apply itself, so no MCP tag edit can land in between and be lost.
        let build = |s: &Session<P>| {
            if accept {
                if let Some(why) = stale_reason(&p, s) {
                    anyhow::bail!("proposal no longer applies ({why})");
                }
            }
            let cmds = match accept {
                true => p.to_commands(s),
                false => p.reject_commands(s),
            };
            Ok(CurationCommand::batch(cmds).filter(|b| !b.clusters().is_empty()))
        };
        let applied = self.commit_built(&what, build, follow);
        let outcome = match (applied, accept) {
            (false, _) => sorrel_data::proposals::Outcome::Superseded,
            (true, true) => sorrel_data::proposals::Outcome::Accepted,
            (true, false) => sorrel_data::proposals::Outcome::Rejected,
        };
        if let Some(dir) = &self.save_dir {
            if let Err(e) = sorrel_data::proposals::record_outcome(dir, id, outcome) {
                log::warn!("proposal audit log: {e}");
            }
        }
        if !applied {
            return;
        }
        let verb = if accept { "accepted" } else { "rejected" };
        self.status = toast(format!("{verb}: {what}"));
    }

    /// How long the status toast and another actor's highlight stay up.
    /// Snapshot tests pin it long so a slow renderer cannot outlast them.
    pub fn set_feedback_duration(&mut self, d: std::time::Duration) {
        self.highlight_for = d;
        self.toast_for = d;
    }

    /// The highlighted clusters while the highlight lasts.
    fn highlighted(&self) -> Option<&[ClusterId]> {
        self.highlight
            .as_ref()
            .filter(|(_, at)| at.elapsed() < self.highlight_for)
            .map(|(c, _)| c.as_slice())
    }

    /// Hand the app the wgpu device/queue from `eframe`'s render state so
    /// trace CMR + HP filter can run on the GPU. Without this the app
    /// transparently falls back to the CPU implementation.
    pub fn install_gpu_compute(
        &mut self,
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        adapter: &wgpu::AdapterInfo,
    ) {
        // egui's pipelines exist by now (their failure stays fatal); from here a
        // stray wgpu error is logged instead of killing the session.
        sorrel_gpu::log_uncaptured_errors(&device);
        if !sorrel_gpu::supports_compute(&device) {
            log::info!("GPU adapter has no compute support; trace preprocessing stays on the CPU");
            return;
        }
        let ctx = GpuContext::from_existing(device, queue);
        match GpuTracePreproc::new(&ctx) {
            Ok(p) => self.gpu_preproc = Some(p),
            Err(e) => log::warn!(
                "GPU kernels unavailable on {} ({:?}); trace preprocessing stays on the CPU: {e}",
                adapter.name,
                adapter.backend
            ),
        }
    }

    /// Configure the host directory and load its per-dataset UI prefs.
    /// This is also the save target except for Janus, whose journal belongs
    /// to the recording rather than the external host directory.
    ///
    /// `reseal` must be `true` only when `dir` is the phy/Kilosort directory
    /// the session was opened from: the save then captures the root and
    /// seals the journal (`sorrel_data::save_and_seal`). Other targets get a
    /// plain export.
    pub fn set_save_dir(&mut self, dir: PathBuf, reseal: bool) {
        let prefs = UiPrefs::load(&dir);
        match Events::detect(&dir) {
            Ok(events) => self.events = events.map(Arc::new),
            Err(e) => log::warn!("ignoring events file in {}: {e}", dir.display()),
        }
        self.host.restore_proposals(&dir);
        self.save_dir = Some(dir);
        self.reseal_on_save = reseal;
        if self.loading.is_some() {
            self.pending_prefs = Some(prefs);
        } else {
            let (n, sr) = {
                let s = read(&self.session);
                (s.n_clusters(), s.provider.sample_rate())
            };
            self.apply_prefs(prefs, n, sr);
        }
    }

    /// Apply only the fields a Settings save changed, so values set by launch
    /// flags or MCP for the other fields stay in force.
    fn update_refractory(
        &mut self,
        old: RefractoryParams,
        new: RefractoryParams,
    ) -> Result<(), String> {
        self.suggest_cache.cancel();
        self.rehome.cancel();
        let mut session = write(&self.session);
        let mut params = *session.refractory();
        for (o, n, field) in [
            (old.fixed_ms, new.fixed_ms, &mut params.fixed_ms),
            (old.sweep_min_ms, new.sweep_min_ms, &mut params.sweep_min_ms),
            (old.sweep_max_ms, new.sweep_max_ms, &mut params.sweep_max_ms),
            (
                old.sweep_step_ms,
                new.sweep_step_ms,
                &mut params.sweep_step_ms,
            ),
        ] {
            if o != n {
                *field = n;
            }
        }
        session.set_refractory(params)
    }

    /// Publish the live curation; only classical saves export phy artifacts.
    fn publish_curation(&mut self) -> anyhow::Result<()> {
        self.cancel_jobs();
        let mut session = write(&self.session);
        if let Some(dir) = &self.save_dir {
            save_session(&mut session, dir, self.reseal_on_save, self.label_str)?;
        } else {
            // Embedded Janus sessions need no host directory to publish.
            return session.save_bundle_journal();
        }
        if let Err(err) = session.invalidate_dataset_caches() {
            log::warn!("cache invalidation after save failed: {err}");
        }
        Ok(())
    }

    /// Supply the backend's per-spike depth estimator (for example
    /// `sorrel_data::spike_depths` on Kilosort data) so the Drift pane
    /// plots depth over time instead of amplitude. It runs on a worker
    /// thread once per curation version.
    pub fn set_depth_source(&mut self, f: DepthFn<P>) {
        self.depth_fn = Some(f);
        self.depth_memo.invalidate();
    }

    /// Events for the PSTH pane, replacing any `events.csv|npy` that
    /// [`Self::set_save_dir`] detected; call it after that.
    pub fn set_events(&mut self, events: Events) {
        self.events = Some(Arc::new(events));
    }

    /// Enable the "Export phy" button; `f` runs on a worker thread.
    pub fn set_phy_export(&mut self, f: PhyExportFn<P>) {
        self.phy_export = Some(f);
    }

    pub fn with_recluster(mut self) -> Self
    where
        P: DataProvider<Label = sorrel_io::PhyLabel> + sorrel_io::HasGeometry,
    {
        self.recluster = Some(crate::sort_view::ReclusterBackend::new());
        self
    }

    /// Enable advisory local sorter runs in the Re-home panel.
    pub fn with_rerun_executor(mut self, executor: RerunExecutor) -> Self {
        self.rehome.rerun.set_executor(executor);
        self
    }

    /// Enable live sorter and device discovery in the Re-home panel.
    pub fn with_sorter_probe_executor(mut self, executor: SorterProbeExecutor) -> Self {
        self.rehome.rerun.set_probe_executor(executor);
        self
    }

    /// Supply probe geometry so the WaveformView can render in probe layout
    /// (top-N channels by amplitude positioned at their `(x, y)` coords).
    /// Length must equal `provider.n_channels()`; mismatched lengths are
    /// ignored and the view falls back to single-channel display.
    /// Supply the shank id of every raw channel (`channel_shanks.npy` on
    /// Kilosort data) so the trace pane can offer per-shank common-median
    /// referencing. Length must equal `provider.n_channels()`.
    pub fn set_channel_shanks(&mut self, shanks: Vec<u32>) {
        self.channel_shanks = shanks;
        self.trace_cache = TraceCache::default();
    }

    /// Supply the dataset's per-cluster quality metrics (KS `cluster_*.tsv`,
    /// SpikeInterface `quality_metrics.csv`); each becomes a table column.
    pub fn set_cluster_metrics(&mut self, metrics: sorrel_io::QualityMetrics) {
        self.cluster_metrics = metrics;
    }

    pub fn set_channel_positions(&mut self, positions: Vec<[f32; 2]>) {
        self.suggest_cache.positions = positions.clone();
        self.channel_positions = positions;
    }

    /// The title bar shows a "•" dirty marker while the head is not the
    /// saved node.
    fn dirty(&self) -> bool {
        // The loader holds the write lock; never block the UI on it.
        self.loading.is_none() && !read(&self.session).is_saved()
    }

    /// Ask to close this tab. Clean (or already approved): `Closed` at once.
    /// Unsaved curation raises the "Quit with unsaved curation?" dialog and
    /// sets `Asking`; the dialog's answer ends in `Closed` or back to `Open`.
    pub fn request_close(&mut self) {
        if self.close_state != CloseState::Open {
            return;
        }
        if self.load_error.is_some() || !self.dirty() {
            self.close_state = CloseState::Closed;
            return;
        }
        self.close_state = CloseState::Asking;
        self.pending_confirm = Some(PendingConfirm {
            title: "Quit with unsaved curation?".into(),
            body: if self.janus {
                "The Janus bundle's journal and notes have unsaved changes. \
                 Quitting without saving discards unpublished changes."
                    .into()
            } else {
                format!(
                    "Edits are journaled, but spike_clusters.npy and cluster_group.tsv in {} \
                     have not been written since the last save.",
                    self.save_dir
                        .as_deref()
                        .map_or_else(|| "the save directory".to_string(), short_path)
                )
            },
            action: ConfirmAction::Quit,
            on_success: String::new(),
        });
    }

    fn dataset_name(&self) -> Option<String> {
        let name = self.save_dir.as_deref()?.file_name()?.to_string_lossy();
        // Keep the source filename, not its artifact-directory suffix.
        if let Some(source) = name.strip_suffix(".sorrel").filter(|source| {
            self.stored_snippets && sorrel_io::detect::is_ntt_path(Path::new(source))
        }) {
            return Some(source.to_owned());
        }
        Some(name.into_owned())
    }

    /// OS window title: dataset name + dirty marker.
    pub fn window_title(&self) -> String {
        let dataset = self.dataset_name().unwrap_or_default();
        match (dataset.is_empty(), self.dirty()) {
            (true, false) => "Sorrel".to_string(),
            (true, true) => "Sorrel •".to_string(),
            (false, false) => format!("{dataset} — Sorrel"),
            (false, true) => format!("{dataset} • — Sorrel"),
        }
    }

    /// Stop background jobs so the write lock is free at once.
    fn cancel_jobs(&mut self) {
        if let Some(janus) = &mut self.trace_cache.janus {
            janus.cancel();
        }
        self.waveform_cache.cancel();
        self.ccg_cache.cancel();
        self.suggest_cache.cancel();
        self.rehome.cancel();
        self.quality_cache.cancel();
        self.depth_memo.cancel();
        self.feature_state.cancel();
        self.amplitude_state.cancel();
        self.template_features.cancel();
        self.spike_attrs.cancel();
        self.sort.cancel_native_jobs();
    }

    /// The similar list the Space wizard steps through: the Similar
    /// table's rows in display order (clusters most similar to the last
    /// best one), with noise and MUA skipped (phy v2.1
    /// `skip_noise_and_mua`, on by default).
    fn similar_order(&mut self) -> Vec<ClusterId> {
        let s = read(&self.session);
        self.similarity.ensure(&s, self.selection.best());
        let labels = s.labels();
        self.similarity
            .order()
            .into_iter()
            .filter(|c| {
                labels
                    .get(c.idx())
                    .is_none_or(|l| !matches!((self.label_str)(l), "noise" | "mua"))
            })
            .collect()
    }

    /// Write `image` to `<data>/.sorrel/screenshots/<pane>-<unix secs>.png`
    /// (phy keeps them in `~/.phy/screenshots`).
    fn save_screenshot(&self, pane: Pane, image: &egui::ColorImage) -> anyhow::Result<PathBuf> {
        let dir = self
            .save_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("no dataset directory"))?
            .join(".sorrel/screenshots");
        std::fs::create_dir_all(&dir)?;
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let name = pane.title().to_lowercase().replace([' ', '·'], "_");
        let path = dir.join(format!("{name}-{secs}.png"));
        let [w, h] = image.size;
        let rgba: Vec<u8> = image
            .pixels
            .iter()
            .flat_map(|c| c.to_srgba_unmultiplied())
            .collect();
        image::RgbaImage::from_raw(w as u32, h as u32, rgba)
            .ok_or_else(|| anyhow::anyhow!("bad image size"))?
            .save(&path)?;
        Ok(path)
    }

    /// phy snippet mode: Enter runs the command, Esc closes the bar.
    fn snippet_bar(&mut self, ui: &mut egui::Ui) {
        let Some(text) = self.snippet.as_mut() else {
            return;
        };
        let resp = ui
            .horizontal(|ui| {
                ui.label(egui::RichText::new("snippet").weak());
                let resp = ui.add(
                    egui::TextEdit::singleline(text)
                        .desired_width(f32::INFINITY)
                        .font(egui::TextStyle::Monospace)
                        .hint_text(":c 3 7 · :g · :l group good · :note text · :tg 12.5"),
                );
                resp.request_focus();
                resp
            })
            .inner;
        if (resp.has_focus() || resp.lost_focus())
            && crate::settings::pressed(ui.ctx(), "app.submit")
        {
            let text = self.snippet.take().unwrap_or_default();
            match crate::snippets::parse(&text) {
                Ok(snippet) => self.run_snippet(snippet),
                Err(e) => self.status = toast(e),
            }
        }
    }

    fn run_snippet(&mut self, snippet: crate::snippets::Snippet) {
        use crate::snippets::Snippet;
        let n = read(&self.session).n_clusters();
        match snippet {
            Snippet::Merge => self.dispatch_intent(Intent::MergeSelection),
            Snippet::Split => self.dispatch_intent(Intent::Split),
            Snippet::Select(ids) => {
                let s = read(&self.session);
                let ids: Vec<ClusterId> = ids
                    .into_iter()
                    .filter(|&c| c.0 < n && !s.spike_times(c).is_empty())
                    .collect();
                drop(s);
                let Some((&first, rest)) = ids.split_first() else {
                    self.status = toast("no such cluster");
                    return;
                };
                self.selection.replace(first);
                for &c in rest {
                    self.selection.toggle(c);
                }
            }
            Snippet::Label { name, value } if name == "group" => {
                let op = match value.as_str() {
                    "good" => PhyLabelOp::SetGood,
                    "mua" => PhyLabelOp::SetMua,
                    "noise" => PhyLabelOp::SetNoise,
                    "unsorted" => PhyLabelOp::SetUnsorted,
                    other => {
                        self.status = toast(format!("unknown group {other}"));
                        return;
                    }
                };
                self.dispatch_intent(Intent::Move(MoveTarget::All, op));
            }
            Snippet::Label { name, value } => {
                // phy custom label on every selected cluster, one undo step.
                let cmds: Result<Vec<CurationCommand>, String> = {
                    let s = read(&self.session);
                    self.selection
                        .iter()
                        .map(|&c| s.set_label_command(c, &name, &value))
                        .collect()
                };
                let cmd = match cmds {
                    Ok(mut cmds) if cmds.len() == 1 => cmds.remove(0),
                    Ok(cmds) => match CurationCommand::batch(cmds) {
                        Some(b) => b,
                        None => return,
                    },
                    Err(e) => {
                        self.status = toast(e);
                        return;
                    }
                };
                self.commit(cmd);
            }
            Snippet::Note(text) => {
                // One note on every selected cluster, one undo step.
                let mut cmds: Vec<CurationCommand> = self
                    .selection
                    .iter()
                    .map(|&cluster| CurationCommand::Note {
                        cluster,
                        text: text.clone(),
                    })
                    .collect();
                match cmds.len() {
                    0 => {}
                    1 => {
                        self.commit(cmds.remove(0));
                    }
                    _ => {
                        if let Some(b) = CurationCommand::batch(cmds) {
                            self.commit(b);
                        }
                    }
                }
            }
            Snippet::Filter(expr) => self.table_state.set_filter(&expr),
            Snippet::Sort(col) => {
                if !self.table_state.sort_by(&col, None) {
                    self.status = toast(format!("unknown column {col}"));
                }
            }
            Snippet::TraceGoto(t) => {
                let s = read(&self.session);
                let sample = (t * s.provider.sample_rate()) as u64;
                let max = s
                    .provider
                    .n_samples()
                    .0
                    .saturating_sub(self.window_len as u64);
                self.window_start = sample.min(max);
            }
            Snippet::KMeans(k) => self.feature_state.request_kmeans(k),
            Snippet::Maximize => self.detached.toggle_maximize_target(&self.tree),
            Snippet::PopOut => self.detached.pop_out_target(&self.tree),
            Snippet::Dedup(tol) => self.apply_remove_duplicates(tol.unwrap_or(0.2)),
            Snippet::RateBins(n) => self.view_params.rate.n_bins = n,
            Snippet::RateBinSize(secs) => {
                let s = read(&self.session);
                let sr = s.provider.sample_rate().max(1.0);
                let span = s.provider.session_span();
                let (lo, hi) = self.view_params.rate.visible_x_range(
                    span.start.as_f64() / f64::from(sr),
                    span.extent_samples() as f32 / sr,
                );
                self.view_params.rate.n_bins =
                    (((hi - lo) / secs.max(1e-3)).round() as usize).clamp(2, 5000);
            }
            Snippet::RateXMin(t) => {
                self.view_params.rate.x_min = t;
                self.view_params.rate.pz = Default::default();
            }
            Snippet::RateXMax(t) => {
                self.view_params.rate.x_max = t;
                self.view_params.rate.pz = Default::default();
            }
            Snippet::ColourField(name) => match crate::theme::ColourScheme::parse(&name) {
                Some(s) => self.scheme = s,
                None => {
                    self.status = toast(format!(
                        "unknown colour field {name} (none, cluster, group, depth, fr)"
                    ))
                }
            },
            // ponytail: one sequential colormap (viridis); phy also offers
            // diverging and rainbow. Add them if curators ask.
            Snippet::Colormap(name) => {
                self.status = toast(format!("colormap {name}: only viridis is available"));
            }
            Snippet::ScatterAxis(axis, col) => match crate::cluster_scatter::Column::parse(&col) {
                Some(c) => self.cluster_scatter.axes[axis] = c,
                None => {
                    self.status = toast(format!(
                        "unknown column {col} (amp, depth, fr, n_spikes, ch)"
                    ))
                }
            },
            Snippet::TraceWindow(len) => {
                let s = read(&self.session);
                let samples = (len * s.provider.sample_rate()) as u64;
                self.window_len = samples.clamp(64, s.provider.n_samples().0.max(64)) as u32;
            }
        }
    }

    fn pending_job_groups(&self) -> impl Iterator<Item = &'static str> {
        [
            ("features", self.feature_state.pending()),
            ("quality", self.quality_cache.pending()),
            ("amplitudes", self.amplitude_state.pending()),
            ("template features", self.template_features.pending()),
            ("spike attributes", self.spike_attrs.pending()),
            ("spike depths", self.depth_memo.pending()),
            ("merge suggestions", self.suggest_cache.pending()),
            ("fragment re-homing", self.rehome.pending()),
            ("local sorter", self.rehome.rerun.pending()),
            ("sorter probe", self.rehome.rerun.probe_pending()),
            ("correlograms", self.ccg_cache.pending()),
            (
                "phy export",
                self.phy_export_job.as_ref().is_some_and(Job::is_running),
            ),
        ]
        .into_iter()
        .filter_map(|(group, running)| running.then_some(group))
    }

    /// Dispatch a curation command and do the bookkeeping every mutation
    /// needs: status toast and moving the selection to the result (merge
    /// target / both halves of a split) so the next view shows what just
    /// changed. Returns `true` on success.
    fn commit(&mut self, cmd: CurationCommand) -> bool {
        let follow: Follow = match &cmd {
            CurationCommand::Merge { target, .. } => {
                let target = vec![*target];
                Box::new(move |_| target)
            }
            CurationCommand::Split { cluster, .. } => follow_split(*cluster),
            _ => Box::new(|_| Vec::new()),
        };
        self.commit_with_follow(cmd, follow)
    }

    /// Every view cache is keyed on `Session::version()`, so nothing needs
    /// invalidating by hand here: the next frame rebuilds what changed.
    fn commit_with_follow(&mut self, cmd: CurationCommand, follow: Follow) -> bool {
        self.commit_with_follow_if(cmd, follow, |_| Ok(()))
    }

    /// [`Self::commit_with_follow`], but `check` runs under the host's write
    /// lock, so no MCP edit can land between the check and the apply.
    fn commit_with_follow_if(
        &mut self,
        cmd: CurationCommand,
        follow: Follow,
        check: impl FnOnce(&Session<P>) -> anyhow::Result<()>,
    ) -> bool {
        let desc = describe_command(&cmd);
        self.commit_built(
            &desc,
            |s| {
                check(s)?;
                Ok(Some(cmd))
            },
            follow,
        )
    }

    /// Commit the command `build` makes from the session under the host's
    /// write lock (`None` = nothing to journal, which counts as done).
    /// `what` names the edit in the error.
    fn commit_built(
        &mut self,
        what: &str,
        build: impl FnOnce(&Session<P>) -> anyhow::Result<Option<CurationCommand>>,
        follow: Follow,
    ) -> bool {
        self.cancel_jobs();
        let started = std::time::Instant::now();
        // Every GUI edit is a human decision: the host clears the touched
        // clusters' `review:*` tags (from `sorrel auto`), so the review
        // queue drains.
        let ev = match self.host.apply_built(Actor::Human, build) {
            Ok(Some(ev)) => ev,
            Ok(None) => return true,
            Err(e) => {
                log::warn!(
                    "curation commit failed after {:?}: {what}: {e}",
                    started.elapsed()
                );
                self.error = Some(format!("{what} failed: {e}"));
                return false;
            }
        };
        // The ids come from our own event, not from a cluster count read
        // before the apply: an MCP edit may have landed in between.
        if let Some((&first, rest)) = follow(&ev).split_first() {
            self.selection.replace(first);
            for &c in rest {
                self.selection.toggle(c);
            }
        }
        self.drop_missing_clusters();
        self.status = toast(ev.desc);
        log::info!(
            "curation commit complete in {:?} · version {}",
            started.elapsed(),
            ev.version
        );
        true
    }

    /// A merge can empty a selected cluster, and undo can free a split's new id.
    fn drop_missing_clusters(&mut self) {
        let s = read(&self.session);
        let is_live = |c| !s.spike_times(c).is_empty();
        self.table_state.visible.retain(|&c| is_live(c));
        if self.selection.is_empty() {
            return;
        }
        self.selection.retain(is_live);
        if self.selection.is_empty() {
            if let Some(c) = (0..s.n_clusters()).map(ClusterId).find(|&c| is_live(c)) {
                self.selection.replace(c);
            }
        }
    }

    fn bump_cluster(&mut self, step: i32) {
        let s = read(&self.session);
        self.table_state
            .visible
            .retain(|&c| !s.spike_times(c).is_empty());
        self.selection.bump(step, &self.table_state.visible);
    }

    /// Undo or redo; the toast names what moved ("undid: relabel cluster 12
    /// as MUA"), and nothing is said at the end of the walk.
    fn move_head(&mut self, cmd: CurationCommand) {
        self.cancel_jobs();
        let before = read(&self.session).version();
        match self.host.apply(Actor::Human, cmd) {
            Err(e) => self.error = Some(format!("journal write failed: {e}")),
            Ok(ev) if ev.version != before => {
                self.drop_missing_clusters();
                self.cancel_feature_interaction();
                self.status = toast(ev.desc);
            }
            Ok(_) => {}
        }
    }

    /// Abandon only Features' spike-selection operation. Clearing its brush
    /// here also updates linked panes when Features is hidden. This is not
    /// a journal Undo: an unrelated edit must never be reverted by Cancel.
    fn cancel_feature_interaction(&mut self) -> bool {
        let was_cutting = self.feature_state.cancel_operation();
        if self.brushes.spikes.as_ref().is_some_and(|b| {
            matches!(
                b.source,
                crate::brush::BrushSource::FeatureLasso | crate::brush::BrushSource::KMeansPart
            )
        }) {
            self.brushes.spikes = None;
        }
        was_cutting
    }

    /// Split duplicate spikes (within `tol_ms`) from every selected cluster
    /// into noise clusters tagged `"duplicate"`, as one undoable atomic batch.
    fn apply_remove_duplicates(&mut self, tol_ms: f32) {
        let selected = self.selection.as_slice().to_vec();
        if selected.is_empty() {
            self.status = toast("no cluster selected");
            return;
        }
        let mut total_dups = 0usize;
        let mut affected = 0usize;
        let ok = self.commit_built(
            "remove duplicates",
            |s| {
                let tol_samples = (tol_ms as f64 * 1e-3 * s.provider.sample_rate() as f64)
                    .round()
                    .max(0.0) as u64;
                let mut next_id = s.n_clusters();
                let mut children = Vec::new();
                for &c in &selected {
                    let times = s.spike_times(c);
                    let dup_idx = sorrel_compute::duplicate_spike_indices(
                        times,
                        s.spike_amplitudes(c),
                        tol_samples,
                    );
                    if dup_idx.is_empty() || dup_idx.len() >= times.len() {
                        continue;
                    }
                    total_dups += dup_idx.len();
                    affected += 1;
                    let new_cluster = ClusterId(next_id);
                    next_id += 1;
                    children.extend(s.dedup_split_commands(c, dup_idx, new_cluster, &Actor::Human));
                }
                if children.is_empty() {
                    return Ok(None);
                }
                Ok(CurationCommand::batch(children))
            },
            Box::new(|_| Vec::new()),
        );
        if !ok {
            return;
        }
        if total_dups == 0 {
            self.status = toast(format!(
                "no duplicate spikes (≤{tol_ms:.2} ms) in selection"
            ));
            return;
        }
        if self
            .brushes
            .spikes
            .as_ref()
            .is_some_and(|b| b.source == crate::brush::BrushSource::Duplicates)
        {
            self.brushes.spikes = None;
        }
        self.status = toast(format!(
            "removed {total_dups} duplicate spike{} from {affected} cluster{} (≤{tol_ms:.2} ms)",
            if total_dups == 1 { "" } else { "s" },
            if affected == 1 { "" } else { "s" },
        ));
    }

    fn apply_splits(
        &mut self,
        expected_version: u64,
        splits: Vec<(ClusterId, Vec<u32>)>,
        keep_selected: bool,
    ) -> bool {
        let sources = std::rc::Rc::new(std::cell::RefCell::new(Vec::<ClusterId>::new()));
        let build_sources = std::rc::Rc::clone(&sources);
        let mut no_split = None;
        let ok = self.commit_built(
            if keep_selected {
                "lasso split"
            } else {
                "split"
            },
            |session| {
                if session.version() != expected_version {
                    anyhow::bail!("session changed before split could apply; retry the split");
                }
                let mut all_inside = false;
                let mut cmds = Vec::new();
                let mut sources = build_sources.borrow_mut();
                for (cluster, idx) in splits.into_iter().filter(|(_, idx)| !idx.is_empty()) {
                    if cluster.0 >= session.n_clusters() {
                        anyhow::bail!("cluster {} does not exist", cluster.0);
                    }
                    let n = session.spike_times(cluster).len();
                    let cut_idx = if keep_selected {
                        let cut_idx = complement_spike_idx(n, &idx)?;
                        if cut_idx.is_empty() {
                            all_inside = true;
                            continue;
                        }
                        cut_idx
                    } else {
                        if let Some(&i) = idx.iter().find(|&&i| i as usize >= n) {
                            anyhow::bail!("spike index {i} out of range for cluster of {n} spikes");
                        }
                        idx
                    };
                    sources.push(cluster);
                    cmds.push(CurationCommand::Split {
                        cluster,
                        spike_idx: cut_idx,
                        new_cluster: ClusterId(0), // schema field; ClusterIndex auto-allocates
                        by: sorrel_data::command::Method::Manual,
                    });
                }
                if cmds.is_empty() {
                    no_split = Some(if all_inside {
                        "all spikes are inside the lasso; nothing to cut"
                    } else if keep_selected {
                        "no spikes inside the lasso; no split made"
                    } else {
                        "no spikes below the threshold; no split made"
                    });
                    return Ok(None);
                }
                let cmd = match cmds.len() {
                    1 => cmds.remove(0),
                    _ => CurationCommand::batch(cmds)
                        .ok_or_else(|| anyhow::anyhow!("failed to build split batch"))?,
                };
                Ok(Some(cmd))
            },
            // The new halves are the tail of the event, in command order.
            Box::new(move |ev| {
                let sources = sources.borrow();
                let new = new_ids(ev, sources.len());
                sources
                    .iter()
                    .zip(new)
                    .flat_map(|(&c, &n)| [c, n])
                    .collect()
            }),
        );
        if let (true, Some(message)) = (ok, no_split) {
            self.status = toast(message);
        }
        ok
    }

    /// Return whether the active CCG brush handled Split, including rejections.
    fn apply_ccg_bin_split(&mut self) -> bool {
        let Some(brush) = self
            .brushes
            .spikes
            .as_ref()
            .filter(|b| b.source == crate::brush::BrushSource::CcgBin)
        else {
            return false;
        };
        let version = brush.version;
        let stale = "CCG bin is stale — click a current CCG bar to cut";
        let mut splits = Vec::new();
        let mut whole = None;
        {
            let s = read(&self.session);
            if version != s.version() {
                self.status = toast(stale);
                return true;
            }
            let exact;
            let brush = if let Some(spec) = self
                .ccg_cache
                .active_bin_spec(&self.brushes)
                .filter(|spec| spec.coverage < 1.0)
            {
                exact = spec.extract_live(&s);
                let Some(brush) = exact.as_ref() else {
                    self.status = toast("CCG bin contains no spikes — nothing to split");
                    return true;
                };
                brush
            } else {
                brush
            };
            for (cluster, locals) in &brush.spikes {
                let total = s.spike_times(*cluster).len();
                let Some(&last) = locals.last() else { continue };
                if last as usize >= total || !locals.is_sorted_by(|a, b| a < b) {
                    self.status =
                        toast(format!("CCG bin has invalid spike indices for c{cluster}"));
                    return true;
                }
                if locals.len() == total {
                    whole = Some(*cluster);
                } else {
                    splits.push((*cluster, locals.to_vec()));
                }
            }
        }
        if splits.is_empty() {
            self.status = toast(whole.map_or_else(
                || "CCG bin contains no spikes — nothing to split".into(),
                |cluster| format!("CCG bin contains all spikes of c{cluster} — nothing to split"),
            ));
        } else if self.apply_splits(version, splits, false) {
            self.brushes.spikes = None;
            if let (Some(cluster), Some((message, _))) = (whole, &mut self.status) {
                message.push_str(&format!(
                    " · skipped c{cluster} (bin contains all its spikes)"
                ));
            }
        }
        true
    }

    fn save(&mut self) {
        if !self.janus && self.save_dir.is_none() {
            self.error = Some("save target not configured (no kilosort directory)".into());
            return;
        }
        match self.publish_curation() {
            Ok(()) => {
                // The chip carries the save state; clear any stale edit toast.
                self.status = None;
                self.last_save = Some(if self.janus {
                    "Saved the Janus bundle journal (curation_journal.jsonl) and notes".into()
                } else {
                    format!("Saved to {}", self.save_dir.as_ref().unwrap().display())
                });
                self.error = None;
                self.save_prefs();
            }
            Err(e) => self.error = Some(format!("save failed: {e}")),
        }
    }

    /// Render the confirmation dialog if an action is staged. The modal
    /// blocks pointer input behind it; Enter confirms, Esc cancels.
    fn show_confirm_dialog(&mut self, ctx: &egui::Context) {
        let Some(pending) = self.pending_confirm.as_ref() else {
            return;
        };
        #[derive(Clone, Copy, PartialEq)]
        enum Decision {
            Cancel,
            Confirm,
            SaveThenConfirm,
        }
        let title = pending.title.clone();
        let body = pending.body.clone();
        let is_quit = matches!(pending.action, ConfirmAction::Quit);
        let submit = crate::settings::pressed(ctx, "app.submit");
        // egui's modal and focused buttons otherwise retain hidden Escape /
        // Enter / Space bindings after the user remaps our dialog commands.
        // Native text editing elsewhere is deliberately unaffected.
        ctx.input_mut(|i| {
            i.events.retain(|e| {
                !matches!(
                    e,
                    egui::Event::Key {
                        key: egui::Key::Enter | egui::Key::Space,
                        ..
                    }
                )
            })
        });
        let accent = egui::Color32::from_rgb(80, 130, 60);
        let danger = ctx.global_style().visuals.error_fg_color;
        let btn = egui::vec2(110.0, 30.0);
        let mut decision: Option<Decision> = None;
        let frame = egui::Frame::popup(&ctx.global_style())
            .inner_margin(20.0)
            .corner_radius(8.0);
        let resp = egui::Modal::new(egui::Id::new("sorrel-confirm"))
            .frame(frame)
            .show(ctx, |ui| {
                ui.set_width(460.0);
                ui.heading(&title);
                ui.add_space(4.0);
                ui.label(&body);
                ui.add_space(14.0);
                // Right-aligned; the primary action is added first (rightmost).
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    let primary = egui::Button::new(
                        egui::RichText::new(if is_quit { "Save & quit" } else { "Confirm" })
                            .color(egui::Color32::WHITE),
                    )
                    .fill(accent)
                    .min_size(btn);
                    let resp = ui
                        .add(primary)
                        .on_hover_text(crate::settings::hint(ui.ctx(), "app.submit"));
                    if ui.memory(|m| m.focused().is_none()) {
                        resp.request_focus();
                    }
                    if resp.clicked() {
                        decision = Some(if is_quit {
                            Decision::SaveThenConfirm
                        } else {
                            Decision::Confirm
                        });
                    }
                    if is_quit
                        && ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("Quit without saving").color(danger),
                                )
                                .stroke(egui::Stroke::new(1.0_f32, danger))
                                .min_size(btn),
                            )
                            .clicked()
                    {
                        decision = Some(Decision::Confirm);
                    }
                    if ui
                        .add(egui::Button::new("Cancel").min_size(btn))
                        .on_hover_text(crate::settings::hint(ui.ctx(), "app.cancel"))
                        .clicked()
                    {
                        decision = Some(Decision::Cancel);
                    }
                });
                if submit {
                    decision = Some(if is_quit {
                        Decision::SaveThenConfirm
                    } else {
                        Decision::Confirm
                    });
                }
            });
        if decision.is_none() && (resp.backdrop_response.clicked() || resp.response.should_close())
        {
            decision = Some(Decision::Cancel);
        }
        let Some(decision) = decision else {
            return;
        };
        let pending = self.pending_confirm.take().expect("checked above");
        match (decision, pending.action) {
            (Decision::Cancel, _) => {}
            (Decision::SaveThenConfirm, ConfirmAction::Quit) => {
                self.save();
                if self.error.is_none() {
                    self.close_state = CloseState::Closed;
                }
            }
            (Decision::Confirm, ConfirmAction::Quit) => self.close_state = CloseState::Closed,
            (_, ConfirmAction::Dispatch(cmd)) => {
                if self.commit(cmd) {
                    self.status = toast(pending.on_success);
                }
            }
            (_, ConfirmAction::Rehome(plan)) => {
                self.commit_rehome(&plan);
                ctx.request_repaint();
            }
            (
                _,
                ConfirmAction::Rerun {
                    plan_id,
                    candidate,
                    rerun_unit,
                    apply_digest,
                },
            ) => {
                let plan = {
                    let session = self.host.read();
                    let focus = self.rehome_focus(&session);
                    self.rehome.sync_rerun_basis(&session, focus);
                    self.rehome.rerun.commit_plan(
                        &session,
                        &plan_id,
                        candidate,
                        rerun_unit,
                        &apply_digest,
                    )
                };
                match plan {
                    Ok(plan) => self.commit_rehome(&plan),
                    Err(error) => {
                        clear_review_brush(&mut self.brushes);
                        self.status = toast(format!("Core move not applied: {error}"));
                    }
                }
                ctx.request_repaint();
            }
        }
    }

    fn show_help_window(&mut self, ctx: &egui::Context) {
        if !self.show_help {
            return;
        }
        // Keyboard rows come from the keymap itself, so they cannot drift.
        use crate::shortcuts::{Scope, COMMANDS};
        let map = crate::settings::shared(ctx).lock().unwrap().keymap.clone();
        let section = |scope: Scope| -> Vec<(String, &'static str)> {
            COMMANDS
                .iter()
                .filter(|c| c.scope == scope)
                .map(|c| (map.hint(c.id), c.description))
                .collect()
        };
        let mouse: Vec<(String, &'static str)> = [
            ("click", "select one cluster"),
            ("Ctrl-click", "add or remove a cluster"),
            ("Shift-click", "select the range of visible rows"),
            (
                "Ctrl-click in Features",
                "add a lasso point (Ctrl-right-click clears)",
            ),
            (
                "wheel · Ctrl-wheel · Alt-wheel in Features",
                "zoom · scale · marker size",
            ),
            ("click in Raster", "seek the trace to that time"),
            (
                "click in Similar",
                "compare with that cluster (Ctrl adds it)",
            ),
            (
                "drag / wheel in Trace",
                "pan · Ctrl-wheel zooms around the pointer",
            ),
            (
                "drag a tab",
                "rearrange views · × closes · View menu reopens",
            ),
            (
                "tab-bar maximize · pop-out buttons",
                "fill the window with one view · move it to its own window",
            ),
        ]
        .map(|(k, v)| (k.to_string(), v))
        .to_vec();
        let mut groups = vec![
            ("Recording", section(Scope::Recording)),
            ("Application", section(Scope::Application)),
            ("Window", section(Scope::Window)),
            ("Waveforms (hovered)", section(Scope::Waveforms)),
            ("CCG (hovered)", section(Scope::Ccg)),
            ("Dialogs and text commands", section(Scope::Submit)),
            ("Mouse", mouse),
        ];
        if self.janus {
            groups.push((Scope::Janus.name(), section(Scope::Janus)));
        }
        egui::Window::new("Keyboard & mouse")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .open(&mut self.show_help)
            .show(ctx, |ui| {
                ui.set_min_width(640.0);
                // The key list is taller than a small window: scroll it.
                egui::ScrollArea::vertical()
                    // Fit inside the centred window, which egui clamps to the screen.
                    .max_height(ctx.content_rect().height() * 0.6)
                    // A hidden bar made the clipped list look complete.
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
                    .show(ui, |ui| {
                        egui::Grid::new("sorrel-help")
                            .num_columns(2)
                            .spacing([24.0, 2.0])
                            .striped(true)
                            .show(ui, |ui| {
                                for (heading, rows) in &groups {
                                    ui.label(egui::RichText::new(*heading).strong());
                                    ui.end_row();
                                    for (key, what) in rows {
                                        ui.label(egui::RichText::new(key).monospace().strong());
                                        ui.label(*what);
                                        ui.end_row();
                                    }
                                }
                            });
                    });
            });
    }

    fn dispatch_intent(&mut self, intent: Intent) {
        let is_live = |c: ClusterId| {
            let s = read(&self.session);
            c.0 < s.n_clusters() && !s.spike_times(c).is_empty()
        };
        // phy merge mode: picks become merge candidates and labels wait.
        if self.merge_mode.is_some() {
            match intent {
                Intent::SelectCluster(c) | Intent::ToggleCluster(c) | Intent::ExtendCluster(c) => {
                    if is_live(c) && !self.selection.best().contains(&c) {
                        self.selection.toggle_similar(c);
                    }
                    return;
                }
                Intent::Move(..) | Intent::Snippet(":l ") => {
                    self.status =
                        toast("labels are unavailable in merge mode; leave merge mode first");
                    return;
                }
                _ => {}
            }
        }
        match intent {
            Intent::SelectCluster(c) => {
                if is_live(c) {
                    self.selection.replace(c);
                }
            }
            Intent::ToggleCluster(c) => {
                if is_live(c) {
                    self.selection.toggle(c);
                }
            }
            Intent::ExtendCluster(c) => {
                let s = read(&self.session);
                if !s.spike_times(c).is_empty() {
                    self.table_state
                        .visible
                        .retain(|&c| !s.spike_times(c).is_empty());
                    self.selection.extend_to(c, &self.table_state.visible);
                }
            }
            Intent::Move(target, op) => {
                let clusters = match &target {
                    MoveTarget::Best => self.selection.best(),
                    MoveTarget::Similar => self.selection.similar(),
                    MoveTarget::All => self.selection.as_slice(),
                    MoveTarget::Cluster(c) if is_live(*c) => std::slice::from_ref(c),
                    MoveTarget::Cluster(_) => return,
                }
                .to_vec();
                if clusters.is_empty() {
                    self.status = toast("no similar cluster selected");
                    return;
                }
                // One journal entry, so a single Undo reverts the whole move.
                let mut cmds: Vec<CurationCommand> = clusters
                    .iter()
                    .map(|&c| CurationCommand::Relabel { cluster: c, op })
                    .collect();
                let cmd = match cmds.len() {
                    1 => cmds.remove(0),
                    _ => match CurationCommand::batch(cmds) {
                        Some(b) => b,
                        None => return,
                    },
                };
                if !self.commit(cmd) {
                    return;
                }
                // phy `_after_move`: a moved similar cluster advances the
                // similar list; moving the best advances the cluster table.
                if target == MoveTarget::Similar {
                    let order = self.similar_order();
                    self.selection.step_similar(1, &order);
                } else {
                    self.bump_cluster(1);
                }
            }
            Intent::FirstCluster | Intent::ResetWizard => self.bump_cluster(i32::MIN),
            Intent::LastCluster => self.bump_cluster(i32::MAX),
            Intent::NextSimilar | Intent::PrevSimilar => {
                let order = self.similar_order();
                let delta = if intent == Intent::NextSimilar { 1 } else { -1 };
                self.selection.step_similar(delta, &order);
            }
            Intent::SelectFirstSimilar => {
                let order = self.similar_order();
                self.selection.set_similar(&order[..order.len().min(15)]);
            }
            Intent::UnselectSimilar => self.selection.set_similar(&[]),
            Intent::TraceStart => self.window_start = 0,
            Intent::TraceEnd => {
                self.window_start = read(&self.session)
                    .provider
                    .n_samples()
                    .0
                    .saturating_sub(self.window_len as u64);
            }
            Intent::TraceNarrow => self.window_len = (self.window_len / 2).max(64),
            Intent::TraceWiden => {
                let n = read(&self.session).provider.n_samples().0;
                self.window_len = (self.window_len.saturating_mul(2) as u64).min(n.max(64)) as u32;
            }
            Intent::ToggleSpikeReorder => {
                if !read(&self.session).cluster_index().has_spike_reorder() {
                    self.status = toast("no spike_reorder.npy in this dataset");
                } else {
                    self.spike_reorder = !self.spike_reorder;
                    self.status = toast(if self.spike_reorder {
                        "time axes: reordered (spike_reorder.npy)"
                    } else {
                        "time axes: recorded spike times"
                    });
                }
            }
            Intent::TraceOrigin => self.trace_display.flip = !self.trace_display.flip,
            Intent::TraceAllSpikes => {
                self.trace_display.all_spikes = !self.trace_display.all_spikes;
            }
            Intent::TraceLabels => self.trace_display.labels = !self.trace_display.labels,
            Intent::TraceGain(d) => {
                let g = self.trace_display.gain * 1.25f32.powi(d);
                self.trace_display.gain = g.clamp(0.05, 50.0);
            }
            Intent::NextSpike | Intent::PrevSpike => {
                // The selection's spike nearest after (before) the window
                // centre, centred in the window.
                let s = read(&self.session);
                let centre = self.window_start + self.window_len as u64 / 2;
                let next = intent == Intent::NextSpike;
                let pick = self
                    .selection
                    .iter()
                    .filter_map(|&c| {
                        let t = s.spike_times(c);
                        let i = t.partition_point(|x| x.0 <= centre);
                        if next {
                            t.get(i).map(|x| x.0)
                        } else {
                            let j = t.partition_point(|x| x.0 < centre);
                            j.checked_sub(1).map(|j| t[j].0)
                        }
                    })
                    .reduce(|a, b| if next { a.min(b) } else { a.max(b) });
                if let Some(t) = pick {
                    let max = s
                        .provider
                        .n_samples()
                        .0
                        .saturating_sub(self.window_len as u64);
                    self.window_start = t.saturating_sub(self.window_len as u64 / 2).min(max);
                }
            }
            Intent::Snippet(prefill) => self.snippet = Some(prefill.to_string()),
            Intent::Quit => self.request_close(),
            Intent::ToggleMergeMode => match self.merge_mode.take() {
                // Cancel: back to the selection from before entry.
                Some(before) => {
                    self.selection = before;
                    self.drop_missing_clusters();
                }
                None if self.selection.is_empty() => {
                    self.status = toast("select a cluster to stage first");
                }
                None => {
                    // Stage the whole selection, reference (blue) first; the
                    // Similar pane then adds candidates.
                    self.merge_mode = Some(self.selection.clone());
                    let staged = self.selection.as_slice().to_vec();
                    self.selection.replace(staged[0]);
                    for &c in &staged[1..] {
                        self.selection.toggle(c);
                    }
                }
            },
            Intent::MergeSelection => {
                let sel = self.selection.as_slice();
                if sel.len() < 2 {
                    self.status = toast("select two or more clusters to merge");
                    return;
                }
                let target = sel[0];
                let mut sources = sel[1..].to_vec();
                let mut skipped = None;
                if self.commit_built(
                    "merge",
                    |s| {
                        if s.spike_times(target).is_empty() {
                            skipped = Some("merge target is empty");
                            return Ok(None);
                        }
                        sources.retain(|&c| !s.spike_times(c).is_empty());
                        if sources.is_empty() {
                            skipped = Some("select two or more clusters to merge");
                            return Ok(None);
                        }
                        Ok(Some(CurationCommand::Merge { sources, target }))
                    },
                    Box::new(move |_| vec![target]),
                ) {
                    if let Some(reason) = skipped {
                        self.drop_missing_clusters();
                        self.status = toast(reason);
                    } else {
                        self.merge_mode = None;
                    }
                }
            }
            Intent::Undo => self.move_head(CurationCommand::Undo),
            Intent::Redo => self.move_head(CurationCommand::Redo),
            Intent::Save => self.save(),
            Intent::NextCluster => self.bump_cluster(1),
            Intent::PrevCluster => self.bump_cluster(-1),
            Intent::PageBack => {
                self.window_start = self.window_start.saturating_sub(self.window_len as u64);
            }
            Intent::PageForward => {
                let max = read(&self.session)
                    .provider
                    .n_samples()
                    .0
                    .saturating_sub(self.window_len as u64);
                self.window_start = (self.window_start + self.window_len as u64).min(max);
            }
            Intent::Cancel => {
                if self.pending_confirm.take().is_some() {
                    // Dialog dismissed.
                } else if self.snippet.take().is_some() {
                    // Snippet bar closed.
                } else if self.show_help {
                    self.show_help = false;
                } else if self.spike_attrs.cancel_lasso() {
                    // Spike-data lasso cleared.
                } else if self.template_features.cancel_lasso() {
                    // Template-feature lasso cleared.
                } else if self.cluster_scatter.cancel_lasso() {
                    // Cluster-scatter lasso cleared.
                } else if self.amplitude_state.cancel_split() {
                    self.status = toast("amplitude split cancelled");
                } else if self.feature_state.lasso_active() {
                    let was_cutting = self.cancel_feature_interaction();
                    self.status = toast(if was_cutting {
                        "cut cancelled — cluster unchanged"
                    } else {
                        "lasso cancelled"
                    });
                } else if self.preview_split.is_some() {
                    self.clear_split_preview();
                } else if self.brushes.cancel() {
                    self.status = toast("brush cleared");
                } else if self.detached.maximized.take().is_some() {
                    // Lowest priority: a dialog or lasso consumes Esc first.
                }
            }
            Intent::ToggleHelp => self.show_help = !self.show_help,
            Intent::ToggleMaximize => self.detached.toggle_maximize_target(&self.tree),
            Intent::SplitInit => {
                let cmds: Vec<CurationCommand> = {
                    let s = read(&self.session);
                    self.selection
                        .iter()
                        .flat_map(|&c| s.split_by_template_commands(c))
                        .collect()
                };
                let nothing = cmds.is_empty();
                match CurationCommand::batch(cmds).filter(|_| !nothing) {
                    Some(cmd) => {
                        self.commit(cmd);
                    }
                    None => self.status = toast("every selected cluster has a single template"),
                }
            }
            Intent::Split => {
                if self.preview_split.is_some() {
                    self.status =
                        toast("Read-only preview: decide in Proposals or press Esc to dismiss");
                    return;
                }
                if self.apply_ccg_bin_split() {
                    return;
                }
                // phy asks every view for its lasso; the first armed one splits.
                if self.feature_state.can_split() {
                    self.feature_state.request_split();
                    self.status = toast("K accepted · selecting all enclosed spikes…");
                } else if self.amplitude_state.can_split() {
                    self.amplitude_state.request_split();
                } else if self.template_features.lasso_closed() {
                    self.template_features.request_split();
                } else if self.spike_attrs.lasso_closed() {
                    self.spike_attrs.request_split();
                } else {
                    self.status =
                        toast("draw a lasso in Features/Amplitudes or click a CCG bar first");
                }
            }
            Intent::RemoveDuplicates => self.apply_remove_duplicates(0.2),
            Intent::CycleAmplitudes(delta) => {
                let kind = self.amplitude_state.cycle(delta);
                self.status = toast(format!("amplitudes: {kind:?}").to_lowercase());
            }
            Intent::ToggleFeatureChannels => {
                self.status = toast(if self.feature_state.toggle_channels() {
                    "feature channels fixed"
                } else {
                    "feature channels follow the selection"
                });
            }
        }
    }

    fn reconcile_brushes(&mut self, version: u64) -> bool {
        self.brushes.sync(version);
        self.ccg_cache.reconcile_external(
            layout::pane_selection(&self.frozen, Pane::Ccg, self.selection.as_slice()),
            version,
            &self.view_params.ccg,
            &mut self.brushes,
        )
    }

    fn top_bar(&mut self, ui: &mut egui::Ui, dirty: bool) -> Option<ViewAction> {
        // Everything the bar shows is read up front so no lock is held
        // while buttons dispatch commands.
        let (info, undo, redo) = {
            let s = read(&self.session);
            (
                format!(
                    "{} clusters · {} channels · {:.1} kHz",
                    s.n_live_clusters(),
                    s.provider.n_channels(),
                    s.provider.sample_rate() / 1000.0
                ),
                s.history_commands().last().map(describe_command),
                s.redo_commands().last().map(describe_command),
            )
        };
        let mut cut = None;
        ui.horizontal(|ui| {
            ui.heading(egui::RichText::new("Sorrel").strong())
                .on_hover_text(format!(
                    "Sorrel {} · polygon-input-v3\n{}",
                    env!("CARGO_PKG_VERSION"),
                    std::env::current_exe()
                        .map_or_else(|_| "unknown executable".into(), |p| p.display().to_string())
                ));
            // Save-state chip: unsaved / saved / failed, with the detail on hover.
            let theme = crate::theme::Theme::from_ui(ui);
            let failed = self
                .error
                .as_deref()
                .filter(|e| e.starts_with("save failed"));
            // Icon kinds are painted: egui's bundled fonts lack ● and ✓.
            #[derive(PartialEq)]
            enum Icon {
                None,
                Dot,
                Check,
                Cross,
            }
            let (icon, text, colour, tip) = if let Some(e) = failed {
                (Icon::Cross, "save failed", theme.danger, e.to_string())
            } else if dirty {
                (
                    Icon::Dot,
                    "unsaved",
                    theme.warn,
                    format!(
                        "Unsaved curation — {} writes {}.",
                        crate::settings::hint(ui.ctx(), "curation.save"),
                        if self.janus {
                            "the Janus bundle journal and notes"
                        } else {
                            "phy artefacts"
                        }
                    ),
                )
            } else if let Some(tip) = &self.last_save {
                (Icon::Check, "saved", theme.good, tip.clone())
            } else {
                (
                    Icon::None,
                    "no changes",
                    theme.caption,
                    "All curation saved.".to_string(),
                )
            };
            egui::Frame::new()
                .fill(colour.gamma_multiply(0.18))
                .corner_radius(10)
                .inner_margin(egui::Margin::symmetric(8, 1))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.horizontal(|ui| {
                        if icon != Icon::None {
                            let (r, _) =
                                ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                            let (p, s) = (ui.painter(), egui::Stroke::new(1.6_f32, colour));
                            let c = r.center();
                            match icon {
                                Icon::Dot => {
                                    p.circle_filled(c, 3.5, colour);
                                }
                                Icon::Check => {
                                    p.add(egui::Shape::line(
                                        vec![
                                            egui::pos2(c.x - 4.0, c.y),
                                            egui::pos2(c.x - 1.5, c.y + 3.0),
                                            egui::pos2(c.x + 4.0, c.y - 3.0),
                                        ],
                                        s,
                                    ));
                                }
                                _ => {
                                    p.line_segment(
                                        [c - egui::vec2(3.5, 3.5), c + egui::vec2(3.5, 3.5)],
                                        s,
                                    );
                                    p.line_segment(
                                        [c + egui::vec2(-3.5, 3.5), c + egui::vec2(3.5, -3.5)],
                                        s,
                                    );
                                }
                            }
                        }
                        ui.label(egui::RichText::new(text).color(colour));
                    });
                })
                .response
                .on_hover_text(tip);
            ui.separator();
            ui.label(info);
            ui.separator();
            ui.label(format!("{} selected", self.selection.len()));
            ui.separator();
            let pinned = self.ccg_cache.is_pinned_brush(&self.brushes);
            if crate::brush::chips(ui, &mut self.brushes, pinned) {
                cut = self
                    .brushes
                    .spikes
                    .as_ref()
                    .map(|brush| ViewAction::CutCcgBin(brush.key()));
            }

            let undo_tip = undo
                .as_ref()
                .map(|d| {
                    format!(
                        "Undo {d} ({})",
                        crate::settings::hint(ui.ctx(), "curation.undo")
                    )
                })
                .unwrap_or_else(|| "Nothing to undo".into());
            if ui
                .add_enabled(undo.is_some(), egui::Button::new("Undo"))
                .on_hover_text(undo_tip)
                .on_disabled_hover_text("Nothing to undo")
                .clicked()
            {
                self.dispatch_intent(Intent::Undo);
            }
            let redo_tip = redo
                .as_ref()
                .map(|d| {
                    format!(
                        "Redo {d} ({})",
                        crate::settings::hint(ui.ctx(), "curation.redo")
                    )
                })
                .unwrap_or_else(|| "Nothing to redo".into());
            if ui
                .add_enabled(redo.is_some(), egui::Button::new("Redo"))
                .on_hover_text(redo_tip)
                .on_disabled_hover_text("Nothing to redo")
                .clicked()
            {
                self.dispatch_intent(Intent::Redo);
            }
            if self.mcp.is_some() {
                ui.separator();
                self.agent_indicator(ui);
            }
            let n_sel = self.selection.len();
            let target = self
                .selection
                .as_slice()
                .first()
                .map(|c| c.0.to_string())
                .unwrap_or_default();
            let merge_label = if n_sel >= 2 {
                format!("Merge {n_sel} -> c{target}")
            } else {
                "Merge".to_string()
            };
            if ui
                .add_enabled(n_sel >= 2, egui::Button::new(merge_label))
                .on_hover_text(format!(
                    "Merge the selection into cluster {target} ({})",
                    crate::settings::hint(ui.ctx(), "curation.merge")
                ))
                .on_disabled_hover_text("Select two or more clusters to merge")
                .clicked()
            {
                self.dispatch_intent(Intent::MergeSelection);
            }

            if let Some(job) = &self.phy_export_job {
                match job.poll_result() {
                    JobPoll::Pending => {}
                    JobPoll::Ready(done) => {
                        self.phy_export_job = None;
                        match done {
                            Ok(dir) => {
                                self.status = toast(format!("exported phy to {}", dir.display()));
                                self.error = None;
                            }
                            Err(e) => self.error = Some(format!("phy export failed: {e:#}")),
                        }
                    }
                    JobPoll::Disconnected => {
                        self.phy_export_job = None;
                        self.error = Some("phy export failed: worker stopped".into());
                    }
                }
            }
            let save_tip = match self.save_dir.as_deref() {
                _ if self.janus => format!(
                    "Write curation_journal.jsonl and notes in the Janus bundle ({})",
                    crate::settings::hint(ui.ctx(), "curation.save")
                ),
                Some(dir) => format!(
                    "Write spike_clusters.npy + cluster_group.tsv to {} ({})",
                    dir.display(),
                    crate::settings::hint(ui.ctx(), "curation.save")
                ),
                None => "Open sorrel with a kilosort directory to enable saving.".to_string(),
            };
            let can_save = self.janus || self.save_dir.is_some();
            if ui
                .add_enabled(dirty && can_save, egui::Button::new("Save"))
                .on_hover_text(&save_tip)
                .on_disabled_hover_text(if can_save {
                    "Nothing to save".to_string()
                } else {
                    save_tip.clone()
                })
                .clicked()
            {
                self.dispatch_intent(Intent::Save);
            }

            // Stable ids for the right-hand widgets: the left side's widget
            // count varies (spinner, error, status), which would otherwise
            // reshuffle auto ids between passes.
            let right = egui::Layout::right_to_left(egui::Align::Center);
            ui.with_layout(right, |ui| {
                ui.push_id("topbar-right", |ui| {
                    if ui
                        .button("Help")
                        .on_hover_text(format!(
                            "Keyboard & mouse help ({})",
                            crate::settings::hint(ui.ctx(), "app.help")
                        ))
                        .clicked()
                    {
                        self.show_help = !self.show_help;
                    }
                    if !crate::settings::shared(ui.ctx())
                        .lock()
                        .unwrap()
                        .shell_owned
                        && ui.button("Settings").clicked()
                    {
                        crate::settings::open(ui.ctx());
                    }
                    ui.menu_button("View", |ui| {
                        let closed = self.closed_curation_panes();
                        if closed.is_empty() {
                            ui.weak("all views are open");
                        }
                        for pane in closed {
                            if ui.button(pane.title()).clicked() {
                                layout::add_pane(&mut self.tree, pane, None);
                                ui.close();
                            }
                        }
                        ui.separator();
                        if ui
                            .button("Reset layout")
                            .on_hover_text("Restore the default three-group layout")
                            .clicked()
                        {
                            self.tree = layout::default_tree();
                            ui.close();
                        }
                    })
                    .response
                    .on_hover_text("Drag tabs to rearrange; close with ×; reopen here");
                    if ui
                        .button("Export QC")
                        .on_hover_text(
                            "Write cluster_qc.tsv + cluster_qc.json into the save directory \
                         (SpikeInterface-compatible).",
                        )
                        .clicked()
                    {
                        match self.save_dir.as_deref() {
                            Some(dir) => match export_qc(&read(&self.session), dir, None) {
                                Ok(n) => {
                                    self.status = toast(format!(
                                        "exported QC for {n} clusters to {}",
                                        dir.display()
                                    ));
                                    self.error = None;
                                }
                                Err(e) => {
                                    self.error = Some(format!("QC export failed: {e}"));
                                }
                            },
                            None => {
                                self.error = Some(
                                    "save target not configured (no kilosort directory)".into(),
                                );
                            }
                        }
                    }
                    if let Some(export) = self.phy_export.clone() {
                        if ui
                            .add_enabled(
                                self.phy_export_job.is_none(),
                                egui::Button::new("Export phy"),
                            )
                            .on_hover_text(
                                "Write the curated data as a complete phy directory next to \
                                 the dataset (<dataset>_phy); params.py points at the raw file.",
                            )
                            .on_disabled_hover_text("Export running…")
                            .clicked()
                        {
                            let ctx = ui.ctx().clone();
                            self.phy_export_job = Some(Job::spawn(
                                (),
                                Arc::clone(&self.session),
                                move || ctx.request_repaint(),
                                move |s: &Session<P>, _| export(s),
                            ));
                        }
                    }
                    // Whatever room is left between the two groups goes to
                    // the transient message, truncated with the full text
                    // on hover.
                    let groups: Vec<_> = self.pending_job_groups().collect();
                    if !groups.is_empty() {
                        ui.weak("working…").on_hover_text(format!(
                            "Background work in progress ({}); curation stays responsive.",
                            groups.join(", ")
                        ));
                        ui.spinner();
                    }
                    if let Some(err) = self.error.clone() {
                        if ui.button("×").on_hover_text("dismiss").clicked() {
                            self.error = None;
                        }
                        let text = egui::RichText::new(&err).color(ui.visuals().error_fg_color);
                        ui.add(egui::Label::new(text).truncate())
                            .on_hover_text(&err);
                    } else if let Some((status, _)) = self.status.clone() {
                        let text = egui::RichText::new(&status).weak();
                        ui.add(egui::Label::new(text).truncate())
                            .on_hover_text(&status);
                    }
                })
            });
        });
        cut
    }

    fn clear_split_preview(&mut self) {
        self.preview_split = None;
        self.feature_state.clear_proposal();
        self.amplitude_state.set_split_preview(None);
    }

    fn apply_view_action(&mut self, action: ViewAction) {
        match action {
            // A pop-out's keys, with the same modal rule as the main window.
            ViewAction::Intent(it) => {
                if self.pending_confirm.is_none() || matches!(it, Intent::Cancel) {
                    self.dispatch_intent(it);
                }
            }
            ViewAction::Janus {
                expected_version,
                command,
            } => {
                let check = |s: &Session<P>| {
                    anyhow::ensure!(
                        s.version() == expected_version,
                        "Janus session changed; review the current evidence and retry"
                    );
                    Ok(())
                };
                if matches!(
                    command,
                    CurationCommand::PromoteAbstention { .. }
                        | CurationCommand::RequestRescueSpike { .. }
                        | CurationCommand::RequestDeleteEvent { .. }
                ) && self
                    .trace_cache
                    .janus
                    .as_ref()
                    .is_some_and(|s| s.refit.ready())
                {
                    // Record first. A failed prepare, RPC or patch leaves the
                    // human request undoable and available for a later refit.
                    self.cancel_jobs();
                    match self.host.apply_if(Actor::Human, command.clone(), check) {
                        Ok(event) => {
                            self.status = toast(event.desc);
                            let state = self.trace_cache.janus.as_mut().unwrap();
                            state.refit.physical(event.version, event.seq, command);
                        }
                        Err(err) => self.error = Some(format!("Janus edit failed: {err:#}")),
                    }
                } else {
                    self.commit_with_follow_if(command, Box::new(|_| Vec::new()), check);
                }
            }
            ViewAction::Seek(sample) => {
                let max = read(&self.session)
                    .provider
                    .n_samples()
                    .0
                    .saturating_sub(self.window_len as u64);
                self.window_start = sample.min(max);
            }
            ViewAction::Split {
                expected_version,
                splits,
                keep_selected,
            } => {
                self.apply_splits(expected_version, splits, keep_selected);
            }
            ViewAction::CutCcgBin(expected_key) => {
                if self.pending_confirm.is_none()
                    && self
                        .brushes
                        .spikes
                        .as_ref()
                        .map(crate::brush::SpikeBrush::key)
                        == Some(expected_key)
                {
                    let version = read(&self.session).version();
                    self.reconcile_brushes(version);
                    if self.ccg_cache.is_pinned_brush(&self.brushes) {
                        self.apply_ccg_bin_split();
                    }
                }
            }
            ViewAction::Suggest(act) => self.apply_suggest_action(act),
            ViewAction::Rehome(act) => self.apply_rehome_action(act),
            ViewAction::SelectSimilar { cluster, add } => {
                if add {
                    self.selection.toggle_similar(cluster);
                } else {
                    self.selection.set_similar(&[cluster]);
                }
            }
            ViewAction::Channel(edit) => self.feature_state.edit_channels(edit),
            ViewAction::AddPane(pane, into) => layout::add_pane(&mut self.tree, pane, Some(into)),
            ViewAction::ToggleMaximize(tile) => self.detached.toggle_maximize(&self.tree, tile),
            ViewAction::PopOut(pane) => self.detached.pop_out(&self.tree, pane),
            ViewAction::BringBack(pane) => self.detached.bring_back(pane),
            ViewAction::Screenshot(pane, rect, viewport) => {
                self.pending_screenshots.push((pane, rect, viewport))
            }
            ViewAction::SaveScreenshot(pane, image) => self.finish_screenshot(pane, &image),
            ViewAction::PreviewSplit(id) => {
                let Some(p) = self.host.proposals().into_iter().find(|p| p.id == id) else {
                    return;
                };
                let session = read(&self.session);
                if let Some(reason) = stale_reason(&p, &session) {
                    self.status = toast(reason);
                    return;
                }
                if let sorrel_data::proposals::Action::Split { cluster, spike_idx } = p.action {
                    self.selection.replace(cluster);
                    self.feature_state.sync_membership(
                        &[cluster],
                        session.version(),
                        &mut self.brushes,
                    );
                    self.feature_state.clear_all_limits();
                    self.amplitude_state.cancel_split();
                    self.feature_state
                        .set_split_preview(Some((cluster, spike_idx.clone())));
                    self.amplitude_state
                        .set_split_preview(Some((cluster, spike_idx)));
                    self.preview_split = Some((id, cluster, session.version()));
                }
            }
            ViewAction::Decide { id, accept } => {
                if self.preview_split.is_some_and(|(active, ..)| active == id) {
                    self.clear_split_preview();
                }
                self.decide_proposal(id, accept);
            }
            ViewAction::Checkout(node) => {
                self.cancel_jobs();
                match self.host.checkout(Actor::Human, node) {
                    Ok(ev) => {
                        self.drop_missing_clusters();
                        self.status = toast(ev.desc);
                    }
                    Err(e) => self.error = Some(format!("checkout failed: {e}")),
                }
            }
            ViewAction::PreviewRecluster {
                brush,
                select_sources,
            } => {
                if read(&self.session).version() == brush.version {
                    if select_sources {
                        let clusters = brush.spikes.iter().map(|(cluster, _)| *cluster).collect();
                        self.apply_suggest_action(SuggestAction::Select(clusters));
                    }
                    self.brushes.spikes = Some(brush);
                }
            }
            ViewAction::ApplyRecluster if self.pending_confirm.is_none() => self.apply_recluster(),
            ViewAction::ApplyRecluster => {}
        }
    }

    fn closed_curation_panes(&self) -> Vec<Pane> {
        let mut closed = layout::missing_panes(&self.tree);
        if self.recluster.is_none() {
            closed.retain(|pane| *pane != Pane::Sort);
        }
        closed
    }

    fn apply_recluster(&mut self) {
        let Some(commit) = self.recluster.as_ref().map(|backend| backend.commit) else {
            return;
        };
        self.cancel_jobs();
        let Some((plan, choice)) = self.sort.choice(self.selection.as_slice()) else {
            return;
        };
        match commit(&self.host, Actor::Human, plan, &choice) {
            Ok(summary) => {
                let clusters = summary
                    .new_clusters
                    .iter()
                    .map(|&(_, cluster)| cluster)
                    .collect();
                self.apply_suggest_action(SuggestAction::Select(clusters));
                self.drop_missing_clusters();
                self.brushes.sync(read(&self.session).version());
                if self.brushes.spikes.as_ref().is_some_and(|brush| {
                    brush.source == crate::brush::BrushSource::ReclusterCandidate
                }) {
                    self.brushes.spikes = None;
                }
                let status = format!(
                    "Applied: {} new units · {} residual spikes",
                    summary.new_clusters.len(),
                    summary.residual_spikes,
                );
                self.status = toast(status.clone());
                self.sort.committed(status);
            }
            Err(error) => self.sort.commit_error(error),
        }
    }

    fn rehome_focus(&self, session: &Session<P>) -> Option<ClusterId> {
        self.frozen.get(&Pane::Rehome).map_or_else(
            || {
                self.selection
                    .anchor()
                    .or_else(|| self.selection.as_slice().first().copied())
            },
            |ids| {
                ids.iter()
                    .copied()
                    .find(|&id| !session.spike_times(id).is_empty())
            },
        )
    }

    fn apply_rehome_action(&mut self, action: RehomeAction) {
        if self.pending_confirm.is_some() {
            return;
        }
        match action {
            RehomeAction::Review {
                donor,
                candidate,
                metrics_version,
                global_rows,
            } => {
                let session = self.host.read();
                if session.metrics_version() != metrics_version
                    || session.spike_times(donor).is_empty()
                    || session.spike_times(candidate).is_empty()
                {
                    return;
                }
                self.selection.replace(donor);
                self.selection.set_similar(&[candidate]);
                clear_review_brush(&mut self.brushes);
                if let Some(brush) = review_brush(&session, donor, &global_rows) {
                    self.brushes.spikes = Some(brush);
                }
            }
            RehomeAction::Confirm { title, body, plan } => {
                self.pending_confirm = Some(PendingConfirm {
                    title,
                    body,
                    action: ConfirmAction::Rehome(plan),
                    on_success: String::new(),
                });
            }
            RehomeAction::ConfirmCoreMove {
                title,
                body,
                plan_id,
                candidate,
                rerun_unit,
                apply_digest,
            } => {
                self.pending_confirm = Some(PendingConfirm {
                    title,
                    body,
                    action: ConfirmAction::Rerun {
                        plan_id,
                        candidate,
                        rerun_unit,
                        apply_digest,
                    },
                    on_success: String::new(),
                });
            }
        }
    }

    fn commit_rehome(&mut self, plan: &RehomeCommitPlan) {
        self.cancel_jobs();
        match apply_rehome(&self.host, Actor::Human, plan) {
            Ok(outcome) => {
                self.rehome.refresh();
                self.rehome.follow_selection();
                clear_review_brush(&mut self.brushes);
                self.selection.replace(outcome.destination);
                self.drop_missing_clusters();
                // `sorrel join` uses this mirror and forwards edits via a
                // record sink; the local host event is not a network ack.
                let guest = self
                    .host
                    .read()
                    .provider
                    .raw_file()
                    .is_some_and(|raw| raw.path.ends_with(".sorrel/remote/recording.dat"));
                let suffix = if guest {
                    " · applied locally; host acknowledgement not confirmed"
                } else {
                    " · Undo to revert"
                };
                self.status = toast(format!(
                    "Moved {} spikes to #{} ({left} left in donor){suffix}",
                    outcome.moved_count,
                    outcome.destination,
                    left = outcome.remainder_count,
                ));
            }
            Err(RehomeCommitError::StaleBasis(reason)) => {
                self.rehome
                    .basis_changed(plan.basis.donor, self.selection.anchor(), reason);
                clear_review_brush(&mut self.brushes);
            }
            Err(error) => self.error = Some(format!("Re-home failed: {error}")),
        }
    }

    fn apply_suggest_action(&mut self, act: SuggestAction) {
        match act {
            SuggestAction::Select(clusters) => {
                let s = read(&self.session);
                let mut live = clusters
                    .into_iter()
                    .filter(|&c| !s.spike_times(c).is_empty());
                if let Some(first) = live.next() {
                    self.selection.replace(first);
                    live.for_each(|c| self.selection.toggle(c));
                }
            }
            SuggestAction::ApplyMerge { sources, target } => {
                self.commit(CurationCommand::Merge { sources, target });
            }
            SuggestAction::ApplyGmmSplit { cluster, spike_idx } => {
                self.commit(CurationCommand::Split {
                    cluster,
                    spike_idx,
                    new_cluster: ClusterId(0),
                    by: sorrel_data::command::Method::Algo("gmm".into()),
                });
            }
            SuggestAction::ApplyHighConfidenceMerges { threshold } => {
                // Bulk merges can collapse dozens of clusters in one click —
                // gate the action behind a confirm dialog.
                let children: Vec<CurationCommand> = self
                    .suggest_cache
                    .high_confidence_merges(threshold)
                    .into_iter()
                    .map(|(a, b)| CurationCommand::Merge {
                        sources: vec![a],
                        target: b,
                    })
                    .collect();
                if children.is_empty() {
                    self.status = toast("no merges met the threshold");
                    return;
                }
                let n = children.len();
                let Some(batch) = CurationCommand::batch(children) else {
                    self.error = Some("internal error: batch contained nested commands".into());
                    return;
                };
                self.pending_confirm = Some(PendingConfirm {
                    title: format!("Apply {n} merges?"),
                    body: format!(
                        "{n} cluster pair(s) at or above similarity threshold {threshold:.2} \
                         will be merged as a single batch. One Undo reverts the whole batch."
                    ),
                    action: ConfirmAction::Dispatch(batch),
                    on_success: format!("applied {n} merges (one Undo reverts all)"),
                });
            }
        }
    }

    /// Loading / load-error screens. Returns `true` when the normal UI
    /// must not run this frame (the loader still owns the session).
    fn show_loading(&mut self, ctx: &egui::Context, root_ui: &mut egui::Ui) -> bool {
        let name = self
            .save_dir
            .as_deref()
            .and_then(Path::file_name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "the recording".into());
        if let Some(rx) = &self.loading {
            match rx.try_recv() {
                Ok(Ok(())) => {
                    self.loading = None;
                    self.finish_loading();
                    if let Some(start) = self.mcp_after_load.take() {
                        if let Err(e) = start(self) {
                            log::warn!("MCP listener not started: {e:#}");
                        }
                    }
                    return false;
                }
                Ok(Err(e)) => {
                    self.loading = None;
                    self.mcp_after_load = None;
                    self.load_error = Some(e.to_string());
                }
                Err(TryRecvError::Disconnected) => {
                    self.loading = None;
                    self.mcp_after_load = None;
                    self.load_error = Some("loader thread exited without a result".into());
                }
                Err(TryRecvError::Empty) => {
                    egui::CentralPanel::default().show_inside(root_ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space(ui.available_height() * 0.35);
                            ui.add(egui::Spinner::new().size(28.0));
                            ui.add_space(8.0);
                            ui.label(egui::RichText::new("Sorrel").strong());
                            ui.heading(format!("Loading {name}…"));
                            ui.label(
                                "seeding amplitudes, features and templates; replaying the journal",
                            );
                        });
                    });
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                    return true;
                }
            }
        }
        if let Some(err) = self.load_error.clone() {
            let path = self.save_dir.as_deref().map(|p| p.display().to_string());
            egui::CentralPanel::default().show_inside(root_ui, |ui| {
                ui.vertical_centered(|ui| {
                    let danger = ui.visuals().error_fg_color;
                    ui.add_space(ui.available_height() * 0.35);
                    ui.heading(
                        egui::RichText::new(format!("Could not open {name}"))
                            .strong()
                            .color(danger),
                    );
                    ui.add_space(4.0);
                    if let Some(path) = path {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.set_width(480.0);
                            ui.add(egui::Label::new(egui::RichText::new(path).monospace()).wrap());
                        });
                    }
                    ui.scope(|ui| {
                        ui.set_max_width(480.0);
                        ui.add(egui::Label::new(egui::RichText::new(err).color(danger)).wrap());
                    });
                    ui.add_space(8.0);
                    if ui
                        .add(egui::Button::new("Quit").min_size(egui::vec2(160.0, 30.0)))
                        .clicked()
                    {
                        self.close_state = CloseState::Closed;
                    }
                });
            });
            return true;
        }
        false
    }
}

impl<P: DataProvider + ApplyPhyLabel> SorrelApp<P> {
    /// The tile tree (when `ui` is given) and the pop-out windows, with the
    /// view actions they queued applied. `ui` is `None` for an inactive
    /// dataset tab, which keeps only its pop-outs alive.
    fn tiles_and_popouts(&mut self, ctx: &egui::Context, mut ui: Option<&mut egui::Ui>)
    where
        P: HasGeometry,
        P::Label: PartialEq,
    {
        if self.janus {
            let state = self.trace_cache.janus.get_or_insert_with(Default::default);
            state
                .refit
                .configure(ctx, &self.refit_config, &self.session);
            if let Some(fit) = state.refit.poll() {
                self.cancel_jobs();
                let state = self.trace_cache.janus.as_mut().unwrap();
                let applied = state.refit.apply(&self.host, fit);
                if applied {
                    self.drop_missing_clusters();
                    ctx.request_repaint_of(egui::ViewportId::ROOT);
                }
            }
        }
        // Every view is a tile; views only read the session and queue
        // side effects as actions, applied once the read lock is gone.
        let selected: Vec<ClusterId> = self.selection.iter().copied().collect();
        let proposals = self.host.proposals();
        let jobs = JobCtx {
            session: Arc::clone(&self.session),
            egui: ctx.clone(),
        };
        let actions = {
            let session = read(&jobs.session);
            if ui.is_some() && crate::profile::enabled() {
                crate::profile::selection(&session, &selected);
            }
            if self.preview_split.is_some_and(|(id, cluster, version)| {
                session.version() != version
                    || selected != [cluster]
                    || !proposals.iter().any(|p| p.id == id)
            }) {
                self.clear_split_preview();
            }
            let rehome_focus = self.rehome_focus(&session);
            self.rehome.sync_rerun_basis(&session, rehome_focus);
            self.table_state
                .visible
                .retain(|&c| !session.spike_times(c).is_empty());
            if self.reconcile_brushes(session.version()) {
                ctx.request_repaint_of(egui::ViewportId::ROOT);
            }
            let mut shanks = self.channel_shanks.as_slice();
            if self.janus {
                self.per_shank_cmr = true;
                if shanks.is_empty() {
                    shanks = session.provider.channel_shanks();
                }
                let state = self.trace_cache.janus.get_or_insert_with(Default::default);
                state.sync(&session);
                state.refit.frame_seq = self.host.publication_seq();
                if let Some(ui) = ui.as_deref_mut() {
                    if let Some(window) = state.side_panel(
                        ui,
                        &session,
                        &jobs,
                        (self.window_start, self.window_len),
                        self.selection.anchor(),
                        &mut self.trace_cfg,
                    ) {
                        (self.window_start, self.window_len) = window;
                        if !self.detached.popped.contains(&Pane::Trace) {
                            layout::add_pane(&mut self.tree, Pane::Trace, None);
                            if self.detached.maximized != self.tree.tiles.find_pane(&Pane::Trace) {
                                self.detached.maximized = None;
                            }
                        }
                    }
                }
            }
            let closed = self.closed_curation_panes();
            let active_tabs = layout::active_tabs(&self.tree);
            // Depths are backend-specific and walk every spike, so they
            // come from a worker and are memoised per curation version.
            let depths_arc = self.depth_fn.and_then(|f| {
                self.depth_memo
                    .ensure(
                        session.version(),
                        &self.session,
                        jobs.repaint(),
                        move |s, _| Arc::new(f(s)),
                    )
                    .cloned()
            });
            let depths: Option<&SpikeDepths> = depths_arc.as_deref().and_then(|d| d.as_ref());
            // Continuous waveforms follow the trace pane's HP/CMR toggles.
            self.waveform_cache.set_preproc(
                &session.provider,
                self.trace_cfg,
                if self.per_shank_cmr { shanks } else { &[] },
            );
            // Colour-scheme colours for unselected clusters, per curation
            // version and scheme.
            let scheme_key = (session.version(), self.scheme, depths.is_some());
            if self
                .scheme_colours
                .as_ref()
                .is_none_or(|(k, ..)| *k != scheme_key)
            {
                let n = session.n_clusters();
                let rate = session.provider.sample_rate();
                let ids = (0..n).map(ClusterId);
                let groups: Vec<&str> = ids
                    .clone()
                    .map(|c| session.label(c).map_or("", |l| (self.label_str)(&l)))
                    .collect();
                let fr: Vec<f32> = ids
                    .clone()
                    .map(|c| {
                        let times = session.spike_times(c);
                        if times.is_empty() {
                            return f32::NAN;
                        }
                        let span = session.unit_span(c);
                        span.metric_spikes(times).len() as f32 / span.duration_seconds(rate)
                    })
                    .collect();
                let depth: Vec<f32> = ids
                    .map(|c| depths.and_then(|d| d.cluster_mean(c)).unwrap_or(f32::NAN))
                    .collect();
                let colours = crate::theme::scheme_colours(self.scheme, &groups, &depth, &fr);
                self.scheme_gen += 1;
                self.scheme_colours = Some((scheme_key, self.scheme_gen, colours));
            }
            let (_, colours_gen, colours) = self.scheme_colours.as_ref().expect("just built");
            let spike_brush_before = self
                .brushes
                .spikes
                .as_ref()
                .map(crate::brush::SpikeBrush::key);
            let feature_link = self.feature_state.link_for(&selected, session.version());
            let mut behavior = ViewBehavior {
                session: &session,
                selection: &selected,
                proposals: &proposals,
                label_str: self.label_str,
                channel_positions: &self.channel_positions,
                waveform_cache: &mut self.waveform_cache,
                feature_state: &mut self.feature_state,
                feature_link: &feature_link,
                amplitude_state: &mut self.amplitude_state,
                cluster_scatter: &mut self.cluster_scatter,
                template_features: &mut self.template_features,
                frozen: &mut self.frozen,
                screenshot: &mut self.screenshot_pane,
                table_order: &self.table_state.visible,
                template_grid: &mut self.template_grid,
                trace_image: &mut self.trace_image,
                spike_attrs: &mut self.spike_attrs,
                sort: &mut self.sort,
                recluster: self.recluster.as_ref(),
                colours,
                colours_gen: *colours_gen,
                scheme_delta: 0,
                spike_reorder: self.spike_reorder,
                raster_cache: &mut self.raster_cache,
                suggest_cache: &mut self.suggest_cache,
                rehome: &mut self.rehome,
                host: &self.host,
                focused_cluster: self.selection.anchor(),
                ccg_cache: &mut self.ccg_cache,
                view_params: &mut self.view_params,
                similar: SimilarityPane {
                    state: &mut self.similarity,
                    rows: &self.cluster_rows,
                    best: self.selection.best(),
                },
                quality_cache: &mut self.quality_cache,
                jobs: &jobs,
                events: self.events.as_deref(),
                depths,
                psth_state: &mut self.psth_state,
                psth_cache: &mut self.psth_cache,
                trace: TraceControls {
                    window_start: &mut self.window_start,
                    window_len: &mut self.window_len,
                    target_points: self.target_points,
                    cfg: &mut self.trace_cfg,
                    gpu: self.gpu_preproc.as_ref(),
                    cache: &mut self.trace_cache,
                    shanks,
                    per_shank: &mut self.per_shank_cmr,
                    display: self.trace_display,
                },
                closed,
                active_tabs,
                detached: &mut self.detached,
                brushes: &mut self.brushes,
                in_popout: false,
                actions: Vec::new(),
            };
            if let Some(ui) = ui {
                layout::show_tiles(&mut self.tree, &mut behavior, ui);
            }
            let dataset = self.save_dir.as_deref().map(|p| p.display().to_string());
            layout::show_popouts(
                ctx,
                &self.tree,
                dataset.as_deref().unwrap_or_default(),
                &mut behavior,
            );
            if let Some(command) = behavior
                .trace
                .cache
                .janus
                .as_mut()
                .and_then(|state| state.take_command(&session))
            {
                behavior.actions.push(ViewAction::Janus {
                    expected_version: session.version(),
                    command,
                });
            }
            if behavior
                .brushes
                .spikes
                .as_ref()
                .map(crate::brush::SpikeBrush::key)
                != spike_brush_before
            {
                ctx.request_repaint_of(egui::ViewportId::ROOT);
            }
            (behavior.actions, behavior.scheme_delta)
        };
        let (actions, scheme_delta) = actions;
        if scheme_delta != 0 {
            self.scheme = self.scheme.step(scheme_delta);
            self.status = toast(format!("colour scheme: {}", self.scheme.name()));
        }
        if !actions.is_empty() {
            // View actions run after painting. In particular a pop-out's K
            // arms a cut for its next frame, and a completed cut changes the
            // selection/status after those panes have already been drawn.
            ctx.request_repaint();
        }
        for action in actions {
            self.apply_view_action(action);
        }
        self.detached.prune(&self.tree);
        if self.brushes.end_frame() {
            ctx.request_repaint();
        }
    }

    /// An inactive dataset tab: egui closes a viewport that is not shown
    /// every frame, so the shell calls this to keep the tab's pop-outs open.
    pub fn show_popouts_only(&mut self, ctx: &egui::Context)
    where
        P: HasGeometry,
        P::Label: PartialEq,
    {
        if self.loading.is_some() || self.detached.popped.is_empty() {
            return;
        }
        self.poll_host();
        self.send_screenshot_requests(ctx);
        self.tiles_and_popouts(ctx, None);
    }

    /// phy `screenshot`: ask the pane's own viewport for its frame; the
    /// image comes back as an event in that viewport.
    fn send_screenshot_requests(&mut self, ctx: &egui::Context) {
        for (pane, rect, viewport) in self.pending_screenshots.drain(..) {
            ctx.send_viewport_cmd_to(
                viewport,
                egui::ViewportCommand::Screenshot(egui::UserData::new((pane, rect))),
            );
        }
    }

    fn finish_screenshot(&mut self, pane: Pane, image: &egui::ColorImage) {
        self.status = toast(match self.save_screenshot(pane, image) {
            Ok(path) => format!("screenshot saved to {}", path.display()),
            Err(e) => format!("screenshot failed: {e}"),
        });
    }
}

impl<P> eframe::App for SorrelApp<P>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    fn ui(&mut self, root_ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if let Some(p) = &mut self.profile {
            p.begin(frame.wgpu_render_state());
        }
        let ctx = root_ui.ctx().clone();
        crate::settings::recover_packet_keys(&ctx);
        crate::settings::capture_input(&ctx);
        crate::settings::shared(&ctx).lock().unwrap().modal = self.pending_confirm.is_some();
        if !crate::settings::shared(&ctx).lock().unwrap().shell_owned {
            layout::window_shortcuts(&ctx);
        }
        if !self.visuals_installed {
            crate::theme::install_visuals(&ctx);
            crate::theme::install_style(&ctx);
            self.visuals_installed = true;
        }
        if self.show_loading(&ctx, root_ui) {
            if let Some(p) = &mut self.profile {
                p.end(root_ui);
            }
            return;
        }
        if let Some(script) = &mut self.script {
            if script.run(root_ui, &self.session, self.gpu_preproc.as_ref()) {
                if let Some(p) = &mut self.profile {
                    p.end(root_ui);
                }
                return;
            }
            self.script = None;
        }
        let _ = self.repaint.set(ctx.clone());
        self.poll_host();
        if let Some((_, at)) = &self.highlight {
            match self.highlight_for.checked_sub(at.elapsed()) {
                Some(left) => ctx.request_repaint_after(left),
                None => self.highlight = None,
            }
        }

        // Input. Suppress single-letter intents while a text widget has focus
        // so typing in a filter box doesn't relabel selected clusters; global
        // shortcuts (Cmd/Ctrl-S/Z/Shift-Z) still fire. While a confirm
        // dialog is open only Esc gets through — the modal owns the keys.
        // phy `screenshot`: ask for the frame, then crop and save the pane.
        self.send_screenshot_requests(&ctx);
        for (pane, image) in layout::screenshot_events(&ctx) {
            self.finish_screenshot(pane, &image);
        }

        let input_intents = layout::configured_key_intents(&ctx);
        let cancelled = input_intents.iter().any(|it| matches!(it, Intent::Cancel));
        let dialog_open = self.pending_confirm.is_some();
        // Preserve the key event until pointer/focus processing has finished;
        // do not discard it based on the preceding frame's text focus.
        let split_key_seen = crate::settings::pressed(&ctx, "curation.split");
        let split_was_text = crate::settings::text_input_active(&ctx);
        let pointer_focus_change = ctx.input(|i| i.pointer.any_released());
        if split_key_seen {
            log::info!(
                "lasso K: received · text_focus={} dialog={} blocked={}",
                crate::settings::text_input_active(&ctx),
                dialog_open,
                crate::settings::blocked(&ctx)
            );
            if !dialog_open
                && !crate::settings::blocked(&ctx)
                && (!split_was_text || pointer_focus_change)
            {
                self.feature_state.prepare_keyboard_split();
            }
        }
        let mut split_after_panes = false;
        for it in input_intents {
            if dialog_open && !matches!(it, Intent::Cancel) {
                continue;
            }
            // Pointer release closes a freehand lasso (and finishes node
            // edits) inside the pane below. Native input may deliver that
            // release and K in one frame: asking can_split now loses K, or
            // lasso_edited clears the request afterwards. Escape still wins.
            if matches!(it, Intent::Split) {
                split_after_panes = !cancelled;
                continue;
            }
            self.dispatch_intent(it);
        }

        let dirty = self.dirty();

        self.show_confirm_dialog(&ctx);
        // The dialog was dismissed (Cancel/Esc): the tab stays open.
        if self.close_state == CloseState::Asking && self.pending_confirm.is_none() {
            self.close_state = CloseState::Open;
        }
        self.show_help_window(&ctx);

        // Status auto-fades (after 5 s) so the top bar doesn't pin a stale
        // "saved" pill from twenty minutes ago.
        if let Some((_, when)) = &self.status {
            match self.toast_for.checked_sub(when.elapsed()) {
                // Wake the UI when the toast should fade so users on idle
                // input still see it disappear.
                Some(left) => ctx.request_repaint_after(left),
                None => self.status = None,
            }
        }

        // 24 px controls + 6 px margins = a 36 px bar.
        let bar_frame = egui::Frame::side_top_panel(root_ui.style())
            .inner_margin(egui::Margin::symmetric(8, 6));
        let version = read(&self.session).version();
        self.reconcile_brushes(version);
        let top_bar_action = egui::Panel::top("top")
            .frame(bar_frame)
            .show_inside(root_ui, |ui| self.top_bar(ui, dirty))
            .inner;
        if self.merge_mode.is_some() {
            let (staged, similar) = (self.selection.best().len(), self.selection.similar().len());
            egui::Panel::bottom("merge-mode")
                .frame(bar_frame)
                .show_inside(root_ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Merge mode");
                        ui.label(format!(
                            "{staged} staged + {similar} similar · {} merges {} · {} cancels",
                            crate::settings::hint(ui.ctx(), "curation.merge"),
                            staged + similar,
                            crate::settings::hint(ui.ctx(), "curation.merge_mode")
                        ));
                        if ui.button("Cancel merge mode").clicked() {
                            self.dispatch_intent(Intent::ToggleMergeMode);
                        }
                    });
                });
        }
        if self.snippet.is_some() {
            egui::Panel::bottom("snippet")
                .frame(bar_frame)
                .show_inside(root_ui, |ui| self.snippet_bar(ui));
        }

        // No side margin: the table runs edge to edge, and the heading and
        // filter strip pad themselves.
        let side_frame = egui::Frame::side_top_panel(root_ui.style()).inner_margin(egui::Margin {
            left: 0,
            right: 0,
            top: 12,
            bottom: 0,
        });
        let table_action = egui::Panel::left("clusters")
            .frame(side_frame)
            .resizable(true)
            .default_size((root_ui.available_width() * 0.22).max(300.0))
            .size_range(300.0..=640.0)
            .show_inside(root_ui, |ui| {
                let session = read(&self.session);
                ui.horizontal(|ui| {
                    ui.add_space(12.0);
                    ui.heading("Clusters");
                    // `visible` is last frame's list; one frame of lag is invisible.
                    let live = session.n_live_clusters();
                    ui.weak(format!(
                        "{} / {}",
                        self.table_state.visible.len().min(live),
                        live
                    ))
                    .on_hover_text("visible / total clusters");
                });
                self.cluster_rows.ensure(
                    &session,
                    RowInputs {
                        positions: &self.channel_positions,
                        shanks: &self.channel_shanks,
                        metrics: &self.cluster_metrics,
                    },
                    self.label_str,
                );
                let selected: Vec<ClusterId> = self.selection.iter().copied().collect();
                let highlight = self.highlighted().unwrap_or_default().to_vec();
                cluster_table(
                    ui,
                    &session,
                    &mut self.table_state,
                    TableCtx {
                        selected: &selected,
                        anchor: self.selection.anchor(),
                        rows: &self.cluster_rows,
                        hidden: &mut self.view_params.hidden_cols,
                        similar: None,
                        highlight: &highlight,
                    },
                )
            })
            .inner;
        match table_action {
            Some(TableAction::Select(click)) => {
                click.apply(&mut self.selection, &self.table_state.visible);
            }
            Some(TableAction::Relabel(cluster, op)) => {
                self.dispatch_intent(Intent::Move(MoveTarget::Cluster(cluster), op));
            }
            Some(TableAction::Rehome(donor)) => {
                self.selection.replace(donor);
                self.rehome.follow_selection();
                self.frozen.remove(&Pane::Rehome);
                self.detached.maximized = None;
                layout::add_pane(&mut self.tree, Pane::Rehome, None);
            }
            None => {}
        }

        egui::CentralPanel::default()
            .show_inside(root_ui, |ui| self.tiles_and_popouts(&ctx, Some(ui)));
        if let Some(action) = top_bar_action {
            self.apply_view_action(action);
            ctx.request_repaint();
        }
        if let Some(notice) = self.feature_state.take_notice() {
            log::warn!("{notice}");
            self.status = toast(notice);
            ctx.request_repaint();
        }
        if (split_after_panes || split_key_seen)
            && (!split_was_text || pointer_focus_change)
            && !dialog_open
            && !cancelled
            && !crate::settings::blocked(&ctx)
            && !crate::settings::text_input_active(&ctx)
        {
            self.dispatch_intent(Intent::Split);
            // Panes consume their pending cut on the next frame, even when
            // no further keyboard/pointer event wakes the native window.
            ctx.request_repaint();
        } else if split_key_seen {
            log::info!(
                "lasso K: not dispatched · text_focus={} dialog={} cancelled={} blocked={}",
                crate::settings::text_input_active(&ctx),
                dialog_open,
                cancelled,
                crate::settings::blocked(&ctx)
            );
        }
        let shell_owned = {
            let shared = crate::settings::shared(&ctx);
            let mut rt = shared.lock().unwrap();
            rt.modal = self.pending_confirm.is_some();
            rt.janus = self.janus;
            rt.shell_owned
        };
        if !shell_owned {
            if let Some((old, new)) = crate::settings::show(&ctx) {
                if let Err(err) = self.update_refractory(old, new) {
                    log::warn!("refractory settings not applied: {err}");
                }
            }
        }
        if crate::profile::enabled() {
            crate::profile::after_actions(&read(&self.session), self.selection.as_slice());
        }
        if let Some(p) = &mut self.profile {
            p.end(root_ui);
        }
    }

    fn on_exit(&mut self) {
        if let Some(p) = &mut self.profile {
            p.finish();
        }
        self.cancel_jobs();
        if let Some(state) = &mut self.trace_cache.janus {
            state.refit = Default::default();
        }
        self.rehome.shutdown();
        self.save_prefs();
        if self.loading.is_none() {
            if let Err(err) = read(&self.session).invalidate_dataset_caches() {
                log::warn!("cache invalidation on exit failed: {err}");
            }
        }
    }
}

impl<P> crate::shell::Tab for SorrelApp<P>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    fn update_refractory(
        &mut self,
        old: RefractoryParams,
        new: RefractoryParams,
    ) -> Result<(), String> {
        SorrelApp::update_refractory(self, old, new)
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        // The shell owns the ring across all its tabs.
        self.profile = None;
        eframe::App::ui(self, ui, frame);
    }
    fn label(&self) -> String {
        self.dataset_name().unwrap_or_else(|| "Sorrel".into())
    }
    fn dataset(&self) -> &Path {
        self.save_dir.as_deref().unwrap_or(Path::new(""))
    }
    fn session_key(&self) -> Option<&str> {
        self.session_key.as_deref()
    }
    fn mcp_registry_key(&self) -> Option<&str> {
        self.mcp_registry_key.as_deref()
    }
    fn dirty(&self) -> bool {
        Self::dirty(self)
    }
    fn window_title(&self) -> String {
        Self::window_title(self)
    }
    fn request_close(&mut self) {
        Self::request_close(self);
    }
    fn close_state(&self) -> CloseState {
        self.close_state
    }
    fn on_exit(&mut self) {
        // An unopened tab must not overwrite the shell's report.
        self.profile = None;
        eframe::App::on_exit(self);
    }
    fn popouts(&mut self, ctx: &egui::Context) {
        self.show_popouts_only(ctx);
    }
}

#[cfg(test)]
#[path = "janus_tests.rs"]
mod janus_tests;

#[cfg(test)]
#[path = "rehome_tests.rs"]
mod rehome_tests;

#[cfg(test)]
mod tests {
    //! Headless tests for the input → state path of `SorrelApp`. These don't
    //! render anything (we don't have a wgpu device in CI) but exercise
    //! `dispatch_intent`, save/dirty bookkeeping, and the toast-message
    //! plumbing — i.e. all the behaviour a user observes that isn't pixels.
    use super::*;
    use crate::brush::{BrushSource, SpikeBrush};
    use sorrel_data::session::ApplyPhyLabel;
    use sorrel_data::{Journal, PhyLabelOp, Session};
    use sorrel_io::{ClusterId, DataProvider, SampleIndex, TraceSamples, TraceSlice};
    use std::time::Duration;

    #[test]
    fn remapping_dialog_submit_does_not_leave_native_enter_bound() {
        let (mut app, _dir) = make_app();
        app.pending_confirm = Some(PendingConfirm {
            title: "Confirm test".into(),
            body: "Test".into(),
            action: ConfirmAction::Dispatch(CurationCommand::Relabel {
                cluster: ClusterId(0),
                op: PhyLabelOp::SetGood,
            }),
            on_success: "done".into(),
        });
        let ctx = egui::Context::default();
        {
            let shared = crate::settings::shared(&ctx);
            let mut rt = shared.lock().unwrap();
            rt.settings
                .keybindings
                .insert("app.submit".into(), vec!["F8".into()]);
            rt.keymap = rt.settings.validate().unwrap();
        }
        for (key, remains) in [
            (egui::Key::Enter, true),
            (egui::Key::Escape, true),
            (egui::Key::F8, false),
        ] {
            let input = egui::RawInput {
                events: vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
                ..Default::default()
            };
            let _ = ctx.run_ui(input, |ui| app.show_confirm_dialog(ui.ctx()));
            assert_eq!(app.pending_confirm.is_some(), remains);
        }
    }

    /// Minimal in-memory `DataProvider` — just enough metadata for the app's
    /// state machine. Trace, waveform, and template paths are exercised by
    /// `sorrel-data`/`sorrel-render` tests; here we only care about the
    /// session/intent loop.
    struct StubProvider {
        spikes: Vec<Vec<SampleIndex>>,
        span: Option<sorrel_io::SessionSpan>,
    }

    impl DataProvider for StubProvider {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            30_000.0
        }
        fn n_channels(&self) -> u32 {
            1
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(1_000_000)
        }
        fn session_span(&self) -> sorrel_io::SessionSpan {
            self.span
                .clone()
                .unwrap_or_else(|| self.n_samples().0.into())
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
        fn initial_labels(&self) -> Vec<u8> {
            vec![0u8; self.spikes.len()]
        }
    }

    impl ApplyPhyLabel for StubProvider {
        fn label_from_op(op: PhyLabelOp) -> Self::Label {
            match op {
                PhyLabelOp::SetUnsorted => 0,
                PhyLabelOp::SetGood => 1,
                PhyLabelOp::SetMua => 2,
                PhyLabelOp::SetNoise => 3,
            }
        }
    }

    impl sorrel_io::HasAmplitudes for StubProvider {
        fn spike_amplitudes(&self, cluster: ClusterId) -> &[f32] {
            &[1.0, 2.0][..self.spike_times(cluster).len()]
        }
    }

    fn label_str(l: &u8) -> &'static str {
        match l {
            0 => "unsorted",
            1 => "good",
            2 => "mua",
            _ => "noise",
        }
    }

    fn stub_session(dir: &Path) -> Session<StubProvider> {
        let provider = StubProvider {
            spikes: vec![
                vec![SampleIndex(10), SampleIndex(30)],
                vec![SampleIndex(40), SampleIndex(60)],
                vec![SampleIndex(80)],
            ],
            span: None,
        };
        let journal = Journal::open_or_create(&dir.join("j.sqlite"), 0xCAFE, 3).unwrap();
        Session::new(provider, journal)
    }

    #[test]
    fn rate_bin_size_uses_elapsed_extent_across_gaps() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = stub_session(dir.path());
        session.provider.span = Some(sorrel_io::SessionSpan::from_intervals(
            vec![
                (0.into(), 30_000.into()),
                (3_000_000.into(), 3_030_000.into()),
            ],
            sorrel_io::SpanSource::Declared("/intervals/epochs"),
        ));
        let mut app = SorrelApp::new(session, label_str);
        app.run_snippet(crate::snippets::parse(":frb 1").unwrap());
        assert_eq!(app.view_params.rate.n_bins, 101);
    }

    #[test]
    fn rate_bin_size_uses_visible_zoom() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = stub_session(dir.path());
        session.provider.span = Some(sorrel_io::SessionSpan::contiguous(
            0.into(),
            3_000_000.into(),
            sorrel_io::SpanSource::Trace,
        ));
        let mut app = SorrelApp::new(session, label_str);
        app.view_params.rate.pz = crate::panzoom::PanZoom::centered_zoom(2.0);
        app.run_snippet(crate::snippets::parse(":frb 1").unwrap());
        assert_eq!(app.view_params.rate.n_bins, 50);
    }

    impl HasGeometry for StubProvider {
        fn channel_positions(&self) -> &[[f32; 2]] {
            &[]
        }
    }

    /// With MCP served, an agent's edit (through the host, as a listener
    /// client would) shows up in the toast, a `select` moves the selection,
    /// and the selection is published back for `selection`.
    #[test]
    fn mcp_edits_and_selects_reach_the_window() {
        let (mut app, dir) = make_app();
        app.set_save_dir(dir.path().to_path_buf(), false);
        app.serve_mcp().unwrap();
        assert!(sorrel_data::serve::read_mcp_json(dir.path()).is_some());
        let agent = Actor::Agent {
            client: "codex".into(),
        };
        app.host
            .apply(
                agent,
                CurationCommand::Relabel {
                    cluster: ClusterId(2),
                    op: PhyLabelOp::SetNoise,
                },
            )
            .unwrap();
        let (port, token) = sorrel_data::serve::read_mcp_json(dir.path()).unwrap();
        let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        use std::io::{BufRead, Write};
        writeln!(c, "{{\"token\":\"{token}\"}}").unwrap();
        writeln!(
            c,
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"select","arguments":{{"clusters":[1]}}}}}}"#
        )
        .unwrap();
        let mut r = std::io::BufReader::new(c);
        let mut line = String::new();
        r.read_line(&mut line).unwrap(); // ack
        r.read_line(&mut line).unwrap(); // select reply
        app.poll_host();
        assert_eq!(
            app.status.as_ref().map(|s| s.0.as_str()),
            Some("codex: relabel cluster 2 as Noise")
        );
        assert_eq!(app.highlighted(), Some(&[ClusterId(2)][..]));
        // The agent's edit selected its cluster; the later `select` won.
        assert_eq!(app.selection.as_slice(), &[ClusterId(1)]);
        let published = app.mcp.as_ref().unwrap().selection.lock().unwrap().clone();
        assert_eq!(published, [ClusterId(1)]);
    }

    /// Accepting a proposal applies it as a human decision whose split is
    /// made by the proposing agent, and audits it; rejecting a merge leaves
    /// the not-merge memory.
    #[test]
    fn proposal_cards_accept_and_reject_through_the_host() {
        use sorrel_data::proposals::{self, Action, Outcome, Proposal, Source};
        let (mut app, dir) = make_app();
        app.set_save_dir(dir.path().to_path_buf(), false);
        let queue = |action, app: &SorrelApp<StubProvider>| {
            let mut p = Proposal::new(
                Source::Agent,
                action,
                0.8,
                vec!["x".into()],
                Default::default(),
            );
            p.proposer = Some("codex".into());
            proposals::append(dir.path(), &p).unwrap();
            app.host.propose(p.clone());
            p.id
        };
        let split = queue(
            Action::Split {
                cluster: ClusterId(0),
                spike_idx: vec![1],
            },
            &app,
        );
        let merge = queue(
            Action::Merge {
                clusters: vec![ClusterId(1), ClusterId(2)],
            },
            &app,
        );
        app.apply_view_action(ViewAction::PreviewSplit(split));
        assert_eq!(app.selected_clusters(), &[ClusterId(0)]);
        assert_eq!(read(&app.session).history_len(), 0);
        assert!(!app.feature_state.can_split());
        app.feature_state.set_test_lasso();
        app.dispatch_intent(Intent::Split);
        assert!(!app.feature_state.interaction_summary().split_pending);
        assert_eq!(read(&app.session).history_len(), 0);
        assert_eq!(app.host.proposals().len(), 2);
        app.apply_view_action(ViewAction::Decide {
            id: split,
            accept: true,
        });
        assert!(app.preview_split.is_none());
        app.apply_view_action(ViewAction::Decide {
            id: merge,
            accept: false,
        });
        assert!(app.host.proposals().is_empty());
        let s = read(&app.session);
        assert_eq!(s.n_clusters(), 4);
        assert_eq!(s.origin_label(ClusterId(3)), "Sorrel[LLM:codex]");
        assert!(s.tags(ClusterId(1)).iter().any(|t| t == "notmerge:2"));
        assert_eq!(app.selection.as_slice(), &[ClusterId(0), ClusterId(3)]);
        drop(s);
        let log = proposals::read_log(dir.path());
        let outcome = |id| log.iter().find(|p| p.id == id).unwrap().outcome;
        assert_eq!(
            (outcome(split), outcome(merge)),
            (Outcome::Accepted, Outcome::Rejected)
        );
    }

    /// The selection after a split comes from the applied event (the ids
    /// the apply allocated), also when several splits go in one batch.
    #[test]
    fn split_follow_uses_the_ids_the_apply_allocated() {
        let (mut app, _d) = make_app();
        split_current(&mut app, vec![(ClusterId(0), vec![0])], true);
        assert_eq!(app.selection.as_slice(), &[ClusterId(0), ClusterId(3)]);
        // Cluster 1 still has both spikes (a split must leave one behind).
        assert!(app.commit(CurationCommand::Split {
            cluster: ClusterId(1),
            spike_idx: vec![0],
            new_cluster: ClusterId(u32::MAX),
            by: sorrel_data::command::Method::Manual,
        }));
        assert_eq!(app.selection.as_slice(), &[ClusterId(1), ClusterId(4)]);
    }

    /// A proposal that no longer applies leaves an audit line and no card.
    #[test]
    fn stale_proposal_is_audited_when_it_fails() {
        use sorrel_data::proposals::{self, Action, Outcome, Proposal, Source};
        let (mut app, dir) = make_app();
        app.set_save_dir(dir.path().to_path_buf(), false);
        let p = Proposal::new(
            Source::Agent,
            // Cluster 2 is merged away before the human gets to it.
            Action::Split {
                cluster: ClusterId(2),
                spike_idx: vec![0],
            },
            0.8,
            vec![],
            Default::default(),
        );
        let id = p.id;
        app.commit(CurationCommand::Merge {
            sources: vec![ClusterId(2)],
            target: ClusterId(0),
        });
        proposals::append(dir.path(), &p).unwrap();
        app.host.propose(p);
        app.apply_view_action(ViewAction::Decide { id, accept: true });
        assert!(app.error.is_some(), "the failure is shown");
        assert!(app.host.proposals().is_empty());
        let log = proposals::read_log(dir.path());
        assert_eq!(log[0].outcome, Outcome::Superseded);
        assert_eq!(read(&app.session).n_clusters(), 3, "nothing applied");
    }

    /// A split's indices refer to the membership it was proposed on: after a
    /// merge into that cluster (indices still in range) accepting is refused.
    #[test]
    fn split_proposal_is_refused_after_membership_changes() {
        use sorrel_data::proposals::{self, Action, Outcome, Proposal, Source};
        let (mut app, dir) = make_app();
        app.set_save_dir(dir.path().to_path_buf(), false);
        let p = Proposal::new(
            Source::Agent,
            Action::Split {
                cluster: ClusterId(0),
                spike_idx: vec![0],
            },
            0.8,
            vec![],
            Default::default(),
        );
        let id = p.id;
        proposals::append(dir.path(), &p).unwrap();
        app.host.propose(p);
        assert!(app.commit(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(0),
        }));
        let n = read(&app.session).n_clusters();
        let version = read(&app.session).version();
        app.apply_view_action(ViewAction::PreviewSplit(id));
        assert!(app.preview_split.is_none());
        app.apply_view_action(ViewAction::Decide { id, accept: true });
        assert!(app.error.is_some(), "the refusal is shown");
        assert_eq!(read(&app.session).version(), version, "nothing applied");
        assert_eq!(read(&app.session).n_clusters(), n);
        let log = proposals::read_log(dir.path());
        assert_eq!(log[0].outcome, Outcome::Superseded);
    }

    /// Accepting checks the proposal's basis under the write lock of the
    /// apply (no MCP edit can land in between), and a refusal there audits
    /// the proposal as superseded.
    #[test]
    fn proposal_accept_checks_under_the_write_lock() {
        use sorrel_data::proposals::{self, Action, Outcome, Proposal, Source};
        let (mut app, dir) = make_app();
        app.set_save_dir(dir.path().to_path_buf(), false);
        let host = Arc::clone(&app.host);
        let ran = std::cell::Cell::new(false);
        let cmd = CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetGood,
        };
        assert!(
            app.commit_with_follow_if(cmd, Box::new(|_| Vec::new()), |_| {
                ran.set(true);
                assert!(host.session().try_read().is_err(), "write lock is held");
                Ok(())
            })
        );
        assert!(ran.get());
        let p = Proposal::new(
            Source::Agent,
            Action::Split {
                cluster: ClusterId(0),
                spike_idx: vec![0],
            },
            0.8,
            vec![],
            Default::default(),
        );
        let id = p.id;
        proposals::append(dir.path(), &p).unwrap();
        app.host.propose(p);
        // The basis stamped at queue time no longer matches by accept time.
        assert!(app.commit(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(0),
        }));
        app.apply_view_action(ViewAction::Decide { id, accept: true });
        assert!(app.error.is_some());
        let log = proposals::read_log(dir.path());
        assert_eq!(log[0].outcome, Outcome::Superseded);
    }

    /// `serve_mcp` while the loader owns the session binds nothing; the
    /// listener starts when loading succeeds and never when it fails.
    #[test]
    fn mcp_listener_waits_for_a_successful_load() {
        for ok in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let (go, wait) = std::sync::mpsc::channel::<()>();
            let mut app = SorrelApp::with_loader(stub_session(dir.path()), label_str, move |_| {
                wait.recv().ok();
                anyhow::ensure!(ok, "load failed");
                Ok(())
            });
            app.set_save_dir(dir.path().to_path_buf(), false);
            app.serve_mcp().unwrap();
            assert!(app.mcp.is_none());
            assert!(sorrel_data::serve::read_mcp_json(dir.path()).is_none());
            go.send(()).unwrap();
            let ctx = egui::Context::default();
            while app.loading.is_some() {
                let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                    app.show_loading(&ctx, ui);
                });
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert_eq!(app.mcp.is_some(), ok);
            assert_eq!(sorrel_data::serve::read_mcp_json(dir.path()).is_some(), ok);
        }
    }

    /// A proposal still pending in the audit log is a card again when the
    /// window opens the dataset; a decided one is not.
    #[test]
    fn pending_proposals_come_back_when_the_dataset_opens() {
        use sorrel_data::proposals::{self, Action, Outcome, Proposal, Source};
        let (app, dir) = make_app();
        let new = |c| {
            let p = Proposal::new(
                Source::Agent,
                Action::Accept {
                    cluster: ClusterId(c),
                },
                0.8,
                vec![],
                Default::default(),
            );
            proposals::append(dir.path(), &p).unwrap();
            p.id
        };
        let (pending, decided) = (new(0), new(1));
        proposals::record_outcome(dir.path(), decided, Outcome::Accepted).unwrap();
        drop(app);
        let (mut app, _d) = make_app();
        app.set_save_dir(dir.path().to_path_buf(), false);
        let ids: Vec<u64> = app.host.proposals().iter().map(|p| p.id).collect();
        assert_eq!(ids, [pending]);
    }

    /// A History click checks out another branch through the host and
    /// names the node it went back to.
    #[test]
    fn history_checkout_crosses_branches() {
        let (mut app, _d) = make_app();
        let relabel = |c, op| CurationCommand::Relabel {
            cluster: ClusterId(c),
            op,
        };
        app.commit(relabel(1, PhyLabelOp::SetGood));
        app.dispatch_intent(Intent::Undo);
        app.commit(relabel(1, PhyLabelOp::SetNoise));
        assert_eq!(label(&app, 1), Some(3));
        app.apply_view_action(ViewAction::Checkout(Some(0)));
        assert_eq!(label(&app, 1), Some(1), "the other branch");
        assert_eq!(
            app.status.as_ref().map(|s| s.0.as_str()),
            Some("back to: relabel cluster 1 as Good")
        );
        app.apply_view_action(ViewAction::Checkout(Some(9)));
        assert!(app.error.is_some());
    }

    fn make_app() -> (SorrelApp<StubProvider>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let mut app = SorrelApp::new(stub_session(dir.path()), label_str);
        // The table normally fills this every frame; headless tests use
        // the identity order.
        app.table_state.visible = (0..3).map(ClusterId).collect();
        (app, dir)
    }

    fn label(app: &SorrelApp<StubProvider>, c: u32) -> Option<u8> {
        read(&app.session).label(ClusterId(c))
    }

    fn history_len(app: &SorrelApp<StubProvider>) -> usize {
        read(&app.session).history_len()
    }

    fn split_current(
        app: &mut SorrelApp<StubProvider>,
        splits: Vec<(ClusterId, Vec<u32>)>,
        keep_selected: bool,
    ) {
        let expected_version = read(&app.session).version();
        app.apply_view_action(ViewAction::Split {
            expected_version,
            splits,
            keep_selected,
        });
    }

    fn agent_merges_one_into_zero(app: &SorrelApp<StubProvider>) {
        app.host
            .apply(
                Actor::Agent {
                    client: "test".into(),
                },
                CurationCommand::Merge {
                    sources: vec![ClusterId(1)],
                    target: ClusterId(0),
                },
            )
            .unwrap();
    }

    #[test]
    fn merge_mode_stages_candidates_and_cancel_restores() {
        let (mut app, _d) = make_app();
        app.selection.replace(ClusterId(0));
        app.dispatch_intent(Intent::ToggleMergeMode);
        // Picks become candidates; labels wait.
        app.dispatch_intent(Intent::SelectCluster(ClusterId(2)));
        assert_eq!(app.selection.as_slice(), &[ClusterId(0), ClusterId(2)]);
        app.dispatch_intent(Intent::Move(MoveTarget::All, PhyLabelOp::SetGood));
        assert_eq!(history_len(&app), 0, "no relabel in merge mode");
        // V again cancels back to the pre-entry selection.
        app.dispatch_intent(Intent::ToggleMergeMode);
        assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
        // G merges staged + candidates and leaves merge mode.
        app.dispatch_intent(Intent::ToggleMergeMode);
        app.dispatch_intent(Intent::ToggleCluster(ClusterId(1)));
        app.dispatch_intent(Intent::MergeSelection);
        assert_eq!(history_len(&app), 1);
        assert!(app.merge_mode.is_none());
    }

    #[test]
    fn cancelling_merge_mode_prunes_the_restored_selection() {
        let (mut app, _d) = make_app();
        app.selection.replace(ClusterId(1));
        app.selection.toggle(ClusterId(2));
        app.dispatch_intent(Intent::ToggleMergeMode);
        agent_merges_one_into_zero(&app);
        app.poll_host();

        app.dispatch_intent(Intent::ToggleMergeMode);
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);
    }

    #[test]
    fn merge_selection_does_not_retarget_an_emptied_first_cluster() {
        let (mut app, _d) = make_app();
        app.selection.replace(ClusterId(1));
        app.selection.toggle(ClusterId(0));
        app.selection.toggle(ClusterId(2));
        app.dispatch_intent(Intent::ToggleMergeMode);
        agent_merges_one_into_zero(&app);
        let before = history_len(&app);

        app.dispatch_intent(Intent::MergeSelection);

        assert_eq!(history_len(&app), before);
        let s = read(&app.session);
        assert!(s.spike_times(ClusterId(1)).is_empty());
        assert!(!s.spike_times(ClusterId(0)).is_empty());
        assert!(!s.spike_times(ClusterId(2)).is_empty());
        assert_eq!(app.selection.as_slice(), &[ClusterId(0), ClusterId(2)]);
        assert!(app.merge_mode.is_some());
        assert_eq!(app.status.as_ref().unwrap().0, "merge target is empty");
    }

    #[test]
    fn inactive_popouts_poll_host_and_prune_emptied_selection() {
        let (mut app, _d) = make_app();
        app.detached.popped.push(Pane::Summary);
        app.selection.replace(ClusterId(1));
        agent_merges_one_into_zero(&app);
        assert_eq!(app.selection.as_slice(), &[ClusterId(1)]);

        let ctx = egui::Context::default();
        let _ = ctx.run_ui(egui::RawInput::default(), |_| {
            app.show_popouts_only(&ctx);
        });

        assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
    }

    #[test]
    fn suggest_selection_skips_emptied_clusters_and_keeps_selection_if_none_remain() {
        let (mut app, _d) = make_app();
        agent_merges_one_into_zero(&app);
        app.apply_suggest_action(SuggestAction::Select(vec![ClusterId(1), ClusterId(2)]));
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);
        app.apply_suggest_action(SuggestAction::Select(vec![ClusterId(1)]));
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);
    }

    #[test]
    fn frozen_summary_does_not_show_an_emptied_cluster() {
        let (mut app, _d) = make_app();
        let mut tiles = egui_tiles::Tiles::default();
        let root = tiles.insert_pane(Pane::Summary);
        app.tree = egui_tiles::Tree::new("frozen-summary-test", root, tiles);
        app.frozen.insert(Pane::Summary, vec![ClusterId(1)]);
        let ctx = egui::Context::default();
        let shows = |app: &mut SorrelApp<StubProvider>, expected: &str| {
            ctx.run_ui(egui::RawInput::default(), |ui| {
                app.tiles_and_popouts(&ctx, Some(ui));
            })
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text() == expected))
        };
        assert!(shows(&mut app, "Cluster 1"));
        agent_merges_one_into_zero(&app);
        assert!(shows(&mut app, "No selection"));
    }

    #[test]
    fn alt_pgdn_centres_the_trace_on_the_selections_next_spike() {
        let (mut app, _d) = make_app();
        app.selection.replace(ClusterId(0));
        app.selection.toggle(ClusterId(1));
        (app.window_start, app.window_len) = (0, 10);
        app.dispatch_intent(Intent::NextSpike);
        assert_eq!(app.window_start, 5, "spike 10 centred");
        app.dispatch_intent(Intent::NextSpike);
        assert_eq!(app.window_start, 25, "spike 30, across both clusters");
        app.dispatch_intent(Intent::NextSpike);
        assert_eq!(app.window_start, 35, "spike 40 of cluster 1");
        app.dispatch_intent(Intent::PrevSpike);
        assert_eq!(app.window_start, 25);
    }

    #[test]
    fn relabel_intent_mutates_session_and_marks_dirty() {
        let (mut app, _d) = make_app();
        assert!(!app.dirty(), "fresh session should be clean");

        app.dispatch_intent(Intent::Move(MoveTarget::All, PhyLabelOp::SetGood));

        assert_eq!(label(&app, 0), Some(1));
        assert!(
            app.dirty(),
            "post-relabel state should diverge from saved snapshot"
        );
        assert!(app.status.is_some(), "relabel should toast");
    }

    #[test]
    fn multi_relabel_is_one_undo_step() {
        let (mut app, _d) = make_app();
        app.selection.toggle(ClusterId(1));
        app.selection.toggle(ClusterId(2));
        app.dispatch_intent(Intent::Move(MoveTarget::All, PhyLabelOp::SetMua));
        assert_eq!(history_len(&app), 1, "batched into one entry");
        assert!(app
            .status
            .as_ref()
            .unwrap()
            .0
            .starts_with("relabel 3 clusters"));
        app.dispatch_intent(Intent::Undo);
        assert_eq!(label(&app, 2), Some(0));
    }

    #[test]
    fn merge_selection_merges_into_first_and_selects_target() {
        let (mut app, _d) = make_app();
        app.dispatch_intent(Intent::MergeSelection);
        assert_eq!(history_len(&app), 0, "single selection: no-op");
        app.selection.replace(ClusterId(2));
        app.selection.toggle(ClusterId(0));
        app.dispatch_intent(Intent::MergeSelection);
        assert_eq!(history_len(&app), 1);
        let s = read(&app.session);
        assert_eq!(s.spike_times(ClusterId(2)).len(), 3);
        assert!(s.spike_times(ClusterId(0)).is_empty());
        drop(s);
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);
    }

    #[test]
    fn save_without_save_dir_records_an_error() {
        let (mut app, _d) = make_app();
        app.dispatch_intent(Intent::Save);
        assert!(app.error.is_some(), "save without save_dir should error");
        assert!(app.status.is_none());
    }

    #[test]
    fn save_with_save_dir_clears_dirty_sets_status_and_writes_prefs() {
        let (mut app, dir) = make_app();
        app.set_save_dir(dir.path().to_path_buf(), false);
        app.dispatch_intent(Intent::Move(MoveTarget::All, PhyLabelOp::SetMua));
        assert!(app.dirty());

        app.dispatch_intent(Intent::Save);

        assert!(app.error.is_none(), "save should succeed: {:?}", app.error);
        assert!(
            app.status.is_none(),
            "save clears the toast; the chip says it"
        );
        assert!(app.last_save.is_some(), "save should feed the saved chip");
        assert!(
            !app.dirty(),
            "the head is the saved node after a successful save"
        );
        let prefs = UiPrefs::load(dir.path());
        assert!(prefs.tree.is_some(), "prefs written next to the dataset");
        // The move advanced the wizard to the next row (phy `_after_move`).
        assert_eq!(prefs.anchor, Some(1));
    }

    #[test]
    fn prefs_are_applied_when_the_save_dir_is_set() {
        let dir = tempfile::tempdir().unwrap();
        UiPrefs {
            anchor: Some(2),
            hide_noise: true,
            window_ms: Some(50.0),
            ..Default::default()
        }
        .save(dir.path())
        .unwrap();
        let mut app = SorrelApp::new(stub_session(dir.path()), label_str);
        app.set_save_dir(dir.path().to_path_buf(), false);
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);
        assert!(app.table_state.hide_noise);
        assert_eq!(app.window_len, 1500, "50 ms at 30 kHz");
    }

    #[test]
    fn loader_runs_off_thread_and_then_unlocks_the_session() {
        let dir = tempfile::tempdir().unwrap();
        let mut earlier = stub_session(dir.path());
        earlier
            .dispatch(CurationCommand::Relabel {
                cluster: ClusterId(1),
                op: PhyLabelOp::SetGood,
            })
            .unwrap();
        drop(earlier);
        let mut app =
            SorrelApp::with_loader(stub_session(dir.path()), label_str, |s| s.replay_journal());
        assert!(app.loading.is_some());
        let rx = app.loading.take().unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("loader reports")
            .expect("loader succeeds");
        app.finish_loading();
        assert_eq!(label(&app, 1), Some(1));
        assert!(!app.dirty(), "replayed state counts as the saved baseline");
        assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
    }

    #[test]
    fn undo_status_describes_the_reverted_command() {
        let (mut app, _d) = make_app();
        app.dispatch_intent(Intent::Move(MoveTarget::All, PhyLabelOp::SetNoise));
        app.dispatch_intent(Intent::Undo);
        let (msg, _) = app.status.as_ref().expect("undo should produce a status");
        assert!(
            msg.starts_with("undid: relabel cluster 0"),
            "expected descriptive undo, got {msg:?}"
        );
        assert!(msg.contains("Noise"));
    }

    #[test]
    fn navigation_intents_walk_the_table_order() {
        let (mut app, _d) = make_app();
        // Table sorted descending by id, say.
        app.table_state.visible = vec![ClusterId(2), ClusterId(1), ClusterId(0)];
        assert!(app.selection.iter().any(|c| c.0 == 0));
        app.dispatch_intent(Intent::NextCluster);
        // Already on the last visible row: clamps.
        assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
        app.dispatch_intent(Intent::PrevCluster);
        assert_eq!(app.selection.as_slice(), &[ClusterId(1)]);
        app.dispatch_intent(Intent::PrevCluster);
        app.dispatch_intent(Intent::PrevCluster);
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);
    }

    #[test]
    fn next_cluster_skips_an_emptied_row_before_polling_host() {
        let (mut app, _d) = make_app();
        agent_merges_one_into_zero(&app);
        assert!(app.table_state.visible.contains(&ClusterId(1)));

        app.dispatch_intent(Intent::NextCluster);
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);
    }

    #[test]
    fn polling_host_prunes_visible_rows_even_with_a_live_target() {
        let (mut app, _d) = make_app();
        agent_merges_one_into_zero(&app);
        app.poll_host();

        assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
        assert_eq!(app.table_state.visible, [ClusterId(0), ClusterId(2)]);
    }

    #[test]
    fn pan_intents_advance_window_start_and_clamp_at_end() {
        let (mut app, _d) = make_app();
        let len = app.window_len as u64;
        app.dispatch_intent(Intent::PageForward);
        assert_eq!(app.window_start, len);
        app.dispatch_intent(Intent::PageBack);
        assert_eq!(app.window_start, 0);
        // PageBack at zero should saturate, not underflow.
        app.dispatch_intent(Intent::PageBack);
        assert_eq!(app.window_start, 0);
    }

    #[test]
    fn pending_confirm_does_not_mutate_until_accepted_and_cancel_drops_it() {
        // Stage a batch merge directly (bypassing the Suggest tab UI which
        // requires a real frame). The session must stay clean while the
        // confirm is pending; Esc drops it; accepting dispatches.
        let (mut app, _d) = make_app();
        let baseline = history_len(&app);
        let stage = |app: &mut SorrelApp<StubProvider>| {
            let batch = CurationCommand::batch(vec![CurationCommand::Merge {
                sources: vec![ClusterId(0)],
                target: ClusterId(2),
            }])
            .unwrap();
            app.pending_confirm = Some(PendingConfirm {
                title: "Apply 1 merges?".into(),
                body: "test".into(),
                action: ConfirmAction::Dispatch(batch),
                on_success: "applied 1 merges".into(),
            });
        };
        stage(&mut app);
        assert_eq!(
            history_len(&app),
            baseline,
            "session must not change while a confirm is pending"
        );
        app.dispatch_intent(Intent::Cancel);
        assert!(app.pending_confirm.is_none());
        assert_eq!(history_len(&app), baseline);

        // Simulate the "Confirm" branch of show_confirm_dialog. We can't
        // drive egui without a real Context here, so dispatch the staged
        // command directly the same way the dialog handler does.
        stage(&mut app);
        let pending = app.pending_confirm.take().unwrap();
        let ConfirmAction::Dispatch(cmd) = pending.action else {
            panic!("expected a dispatch action");
        };
        assert!(app.commit(cmd));
        assert!(history_len(&app) > baseline);
    }

    #[test]
    fn cancelling_a_pending_feature_cut_discards_selection_without_undoing_an_edit() {
        use crate::brush::{BrushSource, SpikeBrush, TimeBrush};
        let (mut app, _dir) = make_app();
        assert!(app.commit(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        }));
        app.selection.replace(ClusterId(0));
        let before = {
            let session = read(&app.session);
            (
                session.version(),
                session.history_len(),
                session.n_clusters(),
                session.spike_clusters_global().to_vec(),
                session.labels().to_vec(),
            )
        };
        let time = TimeBrush::new(0.1, 0.5);
        app.brushes.time = time;
        app.brushes.spikes = SpikeBrush::new(
            BrushSource::FeatureLasso,
            before.0,
            [(ClusterId(0), vec![0])],
        );
        app.feature_state.set_test_lasso();
        app.feature_state.request_split();
        app.feature_state.km.auto_run = true;

        app.dispatch_intent(Intent::Cancel);
        assert!(!app.feature_state.lasso_active());
        assert!(!app.feature_state.can_split());
        assert!(app.brushes.spikes.is_none());
        assert_eq!(app.brushes.time, time);
        assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
        assert!(
            !app.feature_state.km.auto_run,
            "Cancel must not re-arm the lasso"
        );
        // Pressing Split again cannot reuse the abandoned spike subset.
        app.dispatch_intent(Intent::Split);
        let session = read(&app.session);
        assert_eq!(session.version(), before.0);
        assert_eq!(session.history_len(), before.1);
        assert_eq!(session.n_clusters(), before.2);
        assert_eq!(session.spike_clusters_global(), before.3);
        assert_eq!(session.labels(), before.4);
    }

    #[test]
    fn pending_amplitude_lasso_does_not_cut_a_replacement_selection() {
        let (mut app, _dir) = make_app();
        write(&app.session).seed_amplitudes();
        let mut tiles = egui_tiles::Tiles::default();
        let root = tiles.insert_pane(Pane::Amplitudes);
        app.tree = egui_tiles::Tree::new("pending-amplitude-cut", root, tiles);
        let ctx = egui::Context::default();
        let frame = |app: &mut SorrelApp<StubProvider>| {
            let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                app.tiles_and_popouts(&ctx, Some(ui));
            });
        };
        let baseline = history_len(&app);
        let render_until_hits = |app: &mut SorrelApp<StubProvider>, cluster| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                frame(app);
                if history_len(app) != baseline
                    || app
                        .brushes
                        .spikes
                        .as_ref()
                        .is_some_and(|brush| brush.of(cluster) == [0])
                {
                    break;
                }
                assert!(Instant::now() < deadline, "amplitude hits not ready");
                std::thread::yield_now();
            }
        };

        let (a, b) = (ClusterId(0), ClusterId(1));
        app.selection.replace(a);
        app.amplitude_state.set_test_lasso();
        render_until_hits(&mut app, a);
        let version = read(&app.session).version();
        app.dispatch_intent(Intent::Split);
        app.selection.replace(b);
        assert_eq!(read(&app.session).version(), version);
        render_until_hits(&mut app, b);

        assert_eq!(history_len(&app), baseline);
        assert_eq!(
            read(&app.session).spike_times(b),
            &[SampleIndex(40), SampleIndex(60)]
        );
        // The same polygon can split B, but only after a fresh K.
        app.dispatch_intent(Intent::Split);
        frame(&mut app);
        assert_eq!(history_len(&app), baseline + 1);
        assert_eq!(read(&app.session).spike_times(b), &[SampleIndex(40)]);
    }

    #[test]
    fn an_empty_lasso_reports_why_k_did_not_make_a_split() {
        let (mut app, _dir) = make_app();
        let before = read(&app.session).spike_clusters_global().to_vec();
        split_current(&mut app, vec![(ClusterId(0), Vec::new())], true);
        assert_eq!(history_len(&app), 0);
        assert_eq!(read(&app.session).spike_clusters_global(), before);
        assert!(app.status.as_ref().unwrap().0.contains("no spikes inside"));
    }

    #[test]
    fn a_panicking_phy_export_stops_showing_as_busy_and_releases_its_job_slot() {
        use std::sync::mpsc::channel;
        use std::time::Duration;

        let (mut app, _dir) = make_app();
        let (finish_tx, finish_rx) = channel();
        let (repaint_tx, repaint_rx) = channel();
        app.phy_export_job = Some(Job::spawn_owned(
            (),
            move || repaint_tx.send(()).unwrap(),
            move |_| {
                finish_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                panic!("test export worker panic");
            },
        ));
        assert!(app.pending_job_groups().any(|group| group == "phy export"));
        finish_tx.send(()).unwrap();
        repaint_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(app.pending_job_groups().all(|group| group != "phy export"));
        assert!(app.phy_export_job.is_some());

        let ctx = egui::Context::default();
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            assert!(app.top_bar(ui, false).is_none());
        });
        assert!(app.phy_export_job.is_none());
        assert_eq!(
            app.error.as_deref(),
            Some("phy export failed: worker stopped")
        );
    }

    #[test]
    fn split_cuts_the_acg_brush_before_an_older_lasso_and_undo_restores_membership() {
        let dir = tempfile::tempdir().unwrap();
        let source = ClusterId(0);
        let child = ClusterId(1);
        let times = vec![SampleIndex(10), SampleIndex(30), SampleIndex(800)];
        let provider = StubProvider {
            spikes: vec![times.clone()],
            span: None,
        };
        let journal = Journal::open_or_create(&dir.path().join("j.sqlite"), 0xCAFE, 1).unwrap();
        let session = Session::new(provider, journal);
        let version = session.version();
        let mut app = SorrelApp::new(session, label_str);
        app.selection.replace(source);
        app.feature_state.set_test_lasso();
        assert!(app.feature_state.can_split());
        app.brushes.spikes = SpikeBrush::new(BrushSource::CcgBin, version, [(source, vec![1, 0])]);

        app.dispatch_intent(Intent::Split);
        assert!(!app.feature_state.interaction_summary().split_pending);
        assert!(app.brushes.spikes.is_none());
        assert_eq!(app.selection.as_slice(), &[source, child]);
        {
            let s = read(&app.session);
            assert_eq!(s.spike_times(source), &times[2..]);
            assert_eq!(s.spike_times(child), &times[..2]);
            assert_ne!(s.version(), version);
            assert_eq!(s.history_len(), 1);
            assert!(matches!(
                s.history_commands().last(),
                Some(CurationCommand::Split { cluster, spike_idx, by: sorrel_data::command::Method::Manual, .. })
                    if *cluster == source && spike_idx == &[0, 1]
            ));
        }
        app.dispatch_intent(Intent::Undo);
        let s = read(&app.session);
        assert_eq!(s.n_clusters(), 1);
        assert_eq!(s.spike_times(source), times);
        assert_eq!(s.history_len(), 0);
        assert_eq!(app.selection.as_slice(), &[source]);
    }

    #[test]
    fn split_cuts_both_ccg_clusters_in_one_undo_step() {
        let (mut app, _dir) = make_app();
        let version = read(&app.session).version();
        let before = read(&app.session).spike_clusters_global().to_vec();
        app.brushes.spikes = SpikeBrush::new(
            BrushSource::CcgBin,
            version,
            [(ClusterId(0), vec![1]), (ClusterId(1), vec![0])],
        );

        app.apply_view_action(ViewAction::Intent(Intent::Split));
        assert!(app.brushes.spikes.is_none());
        assert_eq!(
            app.selection.as_slice(),
            &[ClusterId(0), ClusterId(3), ClusterId(1), ClusterId(4)]
        );
        {
            let s = read(&app.session);
            assert_eq!(s.spike_times(ClusterId(0)), &[SampleIndex(10)]);
            assert_eq!(s.spike_times(ClusterId(3)), &[SampleIndex(30)]);
            assert_eq!(s.spike_times(ClusterId(1)), &[SampleIndex(60)]);
            assert_eq!(s.spike_times(ClusterId(4)), &[SampleIndex(40)]);
            assert_eq!(s.history_len(), 1);
            assert!(matches!(
                s.history_commands().last(),
                Some(CurationCommand::Batch { children }) if children.len() == 2
            ));
        }
        app.dispatch_intent(Intent::Undo);
        let s = read(&app.session);
        assert_eq!(s.history_len(), 0);
        assert_eq!(s.spike_clusters_global(), before);
    }

    #[test]
    fn subsampled_ccg_cut_extracts_all_bin_spikes_from_the_live_train() {
        let dir = tempfile::tempdir().unwrap();
        let source = ClusterId(0);
        let child = ClusterId(1);
        let paired: Vec<_> = (0..60_000)
            .flat_map(|i| [SampleIndex(i * 10), SampleIndex(i * 10 + 1)])
            .collect();
        let remainder = [SampleIndex(900_000)];
        let provider = StubProvider {
            spikes: vec![[paired.as_slice(), &remainder].concat()],
            span: None,
        };
        let journal = Journal::open_or_create(&dir.path().join("j.sqlite"), 0xCAFE, 1).unwrap();
        let mut app = SorrelApp::new(Session::new(provider, journal), label_str);
        app.selection.replace(source);
        app.view_params.ccg.bin_ms = 0.1; // Three samples: no pairs between groups.
        app.ccg_cache.pin_test_bin(
            app.selection.as_slice(),
            &app.view_params.ccg,
            &JobCtx {
                session: Arc::clone(&app.session),
                egui: egui::Context::default(),
            },
            &mut app.brushes,
        );
        let preview = app.brushes.spikes.as_ref().unwrap();
        assert!(preview.len() <= 100_000);
        assert!(
            app.ccg_cache
                .active_bin_spec(&app.brushes)
                .unwrap()
                .coverage
                < 1.0
        );
        let key = preview.key();

        // A cut queued for a different brush must leave even another valid pin alone.
        let wrong_key = SpikeBrush::new(BrushSource::CcgBin, preview.version, [(source, vec![0])])
            .unwrap()
            .key();
        app.apply_view_action(ViewAction::CutCcgBin(wrong_key));
        assert_eq!(history_len(&app), 0);

        app.apply_view_action(ViewAction::CutCcgBin(key));
        let s = read(&app.session);
        assert_eq!(s.history_len(), 1);
        assert_eq!(s.spike_times(source), &remainder);
        assert_eq!(s.spike_times(child), paired);
    }

    #[test]
    fn split_view_action_rejects_stale_local_indices() {
        let (mut app, _dir) = make_app();
        let version = read(&app.session).version();
        app.apply_view_action(ViewAction::Split {
            expected_version: version,
            splits: vec![(ClusterId(1), vec![0])],
            keep_selected: true,
        });
        assert_eq!(history_len(&app), 1);
        let before = read(&app.session).spike_clusters_global().to_vec();

        app.apply_view_action(ViewAction::Split {
            expected_version: version,
            splits: vec![(ClusterId(0), vec![0])],
            keep_selected: true,
        });
        assert!(app.error.as_deref().unwrap().contains("session changed"));
        assert_eq!(history_len(&app), 1);
        assert_eq!(read(&app.session).spike_clusters_global(), before);
    }

    #[test]
    fn split_rejects_a_full_ccg_bin_but_cuts_partial_clusters_in_a_mixed_bin() {
        let (mut app, _dir) = make_app();
        let version = read(&app.session).version();
        let before = read(&app.session).spike_clusters_global().to_vec();
        app.brushes.spikes =
            SpikeBrush::new(BrushSource::CcgBin, version, [(ClusterId(0), vec![0, 1])]);

        app.dispatch_intent(Intent::Split);
        assert!(app.status.as_ref().unwrap().0.contains("all spikes of c0"));
        assert_eq!(history_len(&app), 0);
        assert_eq!(read(&app.session).version(), version);
        assert_eq!(read(&app.session).spike_clusters_global(), before);
        assert!(app.brushes.spikes.is_some());

        app.brushes.spikes = SpikeBrush::new(
            BrushSource::CcgBin,
            version,
            [(ClusterId(0), vec![0, 1]), (ClusterId(1), vec![0])],
        );
        app.dispatch_intent(Intent::Split);
        assert!(app.status.as_ref().unwrap().0.contains("skipped c0"));
        let s = read(&app.session);
        assert_eq!(
            s.spike_times(ClusterId(0)),
            &[SampleIndex(10), SampleIndex(30)]
        );
        assert_eq!(s.spike_times(ClusterId(1)), &[SampleIndex(60)]);
        assert_eq!(s.spike_times(ClusterId(3)), &[SampleIndex(40)]);
        assert_eq!(s.n_clusters(), 4);
    }

    #[test]
    fn split_rejects_stale_and_invalid_ccg_brushes_without_falling_through_to_a_lasso() {
        let (mut app, _dir) = make_app();
        let source = ClusterId(0);
        let version = read(&app.session).version();
        let before = read(&app.session).spike_clusters_global().to_vec();
        app.feature_state.set_test_lasso();

        for (version, locals, reason) in [
            (version.wrapping_add(1), vec![0], "CCG bin is stale"),
            (version, vec![0, 2], "invalid spike indices"),
        ] {
            app.brushes.spikes = SpikeBrush::new(BrushSource::CcgBin, version, [(source, locals)]);
            app.dispatch_intent(Intent::Split);
            assert!(app.status.as_ref().unwrap().0.contains(reason));
            assert!(!app.feature_state.interaction_summary().split_pending);
            assert_eq!(history_len(&app), 0);
            assert_eq!(read(&app.session).spike_clusters_global(), before);
        }

        app.brushes.spikes =
            SpikeBrush::new(BrushSource::FeatureLasso, version, [(source, vec![0])]);
        app.dispatch_intent(Intent::Split);
        assert!(app.feature_state.interaction_summary().split_pending);
        assert_eq!(
            history_len(&app),
            0,
            "Features commits when its hits are ready"
        );
    }

    #[test]
    fn undoing_a_split_drops_the_freed_half_from_the_selection() {
        let (mut app, _dir) = make_app();
        app.selection.replace(ClusterId(0));
        split_current(&mut app, vec![(ClusterId(0), vec![0])], true);
        assert_eq!(read(&app.session).n_clusters(), 4);
        assert_eq!(
            app.selection.as_slice(),
            &[ClusterId(0), ClusterId(3)],
            "a split selects both halves"
        );
        app.dispatch_intent(Intent::Undo);
        assert_eq!(read(&app.session).n_clusters(), 3);
        assert_eq!(
            app.selection.as_slice(),
            &[ClusterId(0)],
            "Undo freed cluster 3; the selection must not keep naming it"
        );
        assert_eq!(app.selection.anchor(), Some(ClusterId(0)));
    }

    #[test]
    fn undoing_a_completed_lasso_batch_restores_membership_and_clears_its_selection() {
        use crate::brush::{BrushSource, SpikeBrush};
        let (mut app, _dir) = make_app();
        let before = read(&app.session).spike_clusters_global().to_vec();
        split_current(
            &mut app,
            vec![(ClusterId(0), vec![0]), (ClusterId(1), vec![0])],
            true,
        );
        assert_eq!(history_len(&app), 1, "a multi-cluster cut is one Undo step");
        assert_eq!(read(&app.session).n_clusters(), 5);
        app.feature_state.set_test_lasso();
        app.brushes.spikes = SpikeBrush::new(
            BrushSource::FeatureLasso,
            read(&app.session).version(),
            [(ClusterId(0), vec![0])],
        );
        app.dispatch_intent(Intent::Undo);
        let session = read(&app.session);
        assert_eq!(session.n_clusters(), 3);
        assert_eq!(session.spike_clusters_global(), before);
        assert!(!app.feature_state.lasso_active());
        assert!(app.brushes.spikes.is_none());
    }

    #[test]
    fn esc_cancelling_a_features_lasso_clears_its_brush_only() {
        use crate::brush::{BrushSource, SpikeBrush};
        let (mut app, _d) = make_app();
        let brush = |source| SpikeBrush::new(source, 0, [(ClusterId(0), vec![1, 2])]);
        app.feature_state.set_test_lasso();
        app.brushes.spikes = brush(BrushSource::KMeansPart);
        app.dispatch_intent(Intent::Cancel);
        assert!(!app.feature_state.lasso_active() && app.brushes.spikes.is_none());
        // Another view's brush is not the lasso's to drop.
        app.feature_state.set_test_lasso();
        app.brushes.spikes = brush(BrushSource::IsiViolators);
        app.dispatch_intent(Intent::Cancel);
        assert!(!app.feature_state.lasso_active() && app.brushes.spikes.is_some());
    }

    #[test]
    fn dedup_snippet_on_a_clean_selection_does_not_create_history() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = SorrelApp::new(stub_session(dir.path()), label_str);
        app.selection.replace(ClusterId(0));
        let before = read(&app.session).spike_clusters_global().to_vec();
        let version = read(&app.session).version();

        for (snippet, message) in [
            (":dedup", "no duplicate spikes (≤0.20 ms) in selection"),
            (":dedup 0.5", "no duplicate spikes (≤0.50 ms) in selection"),
        ] {
            app.run_snippet(crate::snippets::parse(snippet).unwrap());
            assert_eq!(app.status.as_ref().unwrap().0, message);
            assert_eq!(history_len(&app), 0);
            assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
            let session = read(&app.session);
            assert_eq!(session.version(), version);
            assert_eq!(session.spike_clusters_global(), before);
            assert_eq!(session.n_clusters(), 3);
        }
    }

    #[test]
    fn remove_duplicates_commits_one_undoable_batch_with_noise_and_tag() {
        use crate::brush::{BrushSource, SpikeBrush};
        use sorrel_data::command::Method;
        use sorrel_data::UnitOrigin;

        let dir = tempfile::tempdir().unwrap();
        // Sample rate is 30_000 Hz, so 0.2 ms = 6 samples.
        // Cluster 0 has spikes at 100, 102 (dup of 100), 1000, 1005 (dup of 1000), 2000.
        // Cluster 1 has no duplicates (500, 1500).
        let provider = StubProvider {
            span: None,
            spikes: vec![
                vec![
                    SampleIndex(100),
                    SampleIndex(102),
                    SampleIndex(1000),
                    SampleIndex(1005),
                    SampleIndex(2000),
                ],
                vec![SampleIndex(500), SampleIndex(1500)],
            ],
        };
        let journal = Journal::open_or_create(&dir.path().join("j.sqlite"), 0xCAFE, 2).unwrap();
        let mut session = Session::new(provider, journal);
        session
            .dispatch(CurationCommand::Tag {
                cluster: ClusterId(0),
                tags: [
                    "src:sorter",
                    "src:agent",
                    "duplicate",
                    "src:agent",
                    "review:split",
                ]
                .map(String::from)
                .into(),
            })
            .unwrap();
        let mut app = SorrelApp::new(session, label_str);
        app.selection.replace(ClusterId(0));
        app.selection.toggle(ClusterId(1));

        let before_clusters = read(&app.session).spike_clusters_global().to_vec();
        app.brushes.spikes = SpikeBrush::new(
            BrushSource::Duplicates,
            read(&app.session).version(),
            [(ClusterId(0), vec![1, 3])],
        );

        app.apply_remove_duplicates(0.2);

        assert_eq!(history_len(&app), 2, "dedup must be one undoable batch");
        assert!(
            app.brushes.spikes.is_none(),
            "Duplicates brush is cleared after dedup"
        );
        {
            let s = read(&app.session);
            assert_eq!(s.n_clusters(), 3);
            assert_eq!(s.spike_times(ClusterId(0)).len(), 3);
            assert_eq!(s.spike_times(ClusterId(1)).len(), 2);
            assert_eq!(s.spike_times(ClusterId(2)).len(), 2);
            assert_eq!(
                *s.origin(ClusterId(2)),
                UnitOrigin::Sorrel(Method::Algo("dedup".into()))
            );
            assert_eq!(s.label(ClusterId(2)), Some(3), "SetNoise on StubProvider");
            assert_eq!(
                s.tags(ClusterId(2)),
                &["src:sorter", "src:agent", "duplicate", "src:human"]
            );
        }

        // The Noise child is still live and can be selected.
        app.dispatch_intent(Intent::SelectCluster(ClusterId(2)));
        assert_eq!(app.selection.as_slice(), &[ClusterId(2)]);

        // Single undo restores everything cleanly.
        app.dispatch_intent(Intent::Undo);
        {
            let s = read(&app.session);
            assert_eq!(s.n_clusters(), 2);
            assert_eq!(s.spike_clusters_global(), before_clusters);
            assert_eq!(s.spike_times(ClusterId(0)).len(), 5);
        }
    }

    #[test]
    fn short_path_keeps_recognisable_tail() {
        use std::path::PathBuf;
        let p = PathBuf::from("/very/long/nested/recordings/run42/ks4");
        let s = short_path(&p);
        assert!(s.contains("run42"));
        assert!(s.contains("ks4"));
        // Short paths are returned as-is.
        let s2 = short_path(&PathBuf::from("/a/b"));
        assert_eq!(s2, "/a/b");
    }

    #[test]
    fn bulk_merge_without_follow_prunes_selected_source() {
        let (mut app, _d) = make_app();
        app.selection.replace(ClusterId(1));
        app.selection.toggle(ClusterId(0));
        let batch = CurationCommand::batch(vec![CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(2),
        }])
        .unwrap();

        assert!(app.commit(batch));
        assert!(read(&app.session).spike_times(ClusterId(0)).is_empty());
        assert_eq!(app.selection.as_slice(), &[ClusterId(1)]);
    }

    #[test]
    fn merged_empty_clusters_cannot_be_selected_and_undo_restores_them() {
        let (mut app, _d) = make_app();
        app.selection.replace(ClusterId(1));
        app.selection.toggle(ClusterId(0));
        app.dispatch_intent(Intent::MergeSelection);
        assert_eq!(app.selection.as_slice(), &[ClusterId(1)]);
        assert_eq!(read(&app.session).n_live_clusters(), 2);

        // Attempting to select the emptied source is ignored.
        app.dispatch_intent(Intent::SelectCluster(ClusterId(0)));
        assert_eq!(app.selection.as_slice(), &[ClusterId(1)]);
        app.run_snippet(crate::snippets::Snippet::Select(vec![ClusterId(0)]));
        assert_eq!(app.selection.as_slice(), &[ClusterId(1)]);

        // Undoing restores cluster 0 so it can be selected again.
        app.dispatch_intent(Intent::Undo);
        assert_eq!(read(&app.session).n_live_clusters(), 3);
        app.dispatch_intent(Intent::SelectCluster(ClusterId(0)));
        assert_eq!(app.selection.as_slice(), &[ClusterId(0)]);
    }

    #[test]
    fn lasso_split_keeps_selected_spikes_and_original_label_and_marks_cut_unsorted() {
        for (op, expected_label) in [
            (PhyLabelOp::SetGood, 1u8),
            (PhyLabelOp::SetMua, 2u8),
            (PhyLabelOp::SetNoise, 3u8),
            (PhyLabelOp::SetUnsorted, 0u8),
        ] {
            let (mut app, _dir) = make_app();
            assert!(app.commit(CurationCommand::Relabel {
                cluster: ClusterId(0),
                op,
            }));
            // Cluster 0 has spikes at SampleIndex(10) (local 0) and SampleIndex(30) (local 1).
            // Selecting local 0 keeps SampleIndex(10) in cluster 0 with its original label
            // and moves the cut-away SampleIndex(30) into new cluster 3 as unsorted (0).
            split_current(&mut app, vec![(ClusterId(0), vec![0])], true);
            {
                let s = read(&app.session);
                assert_eq!(s.spike_times(ClusterId(0)), &[SampleIndex(10)]);
                assert_eq!(s.label(ClusterId(0)), Some(expected_label));
                assert_eq!(s.spike_times(ClusterId(3)), &[SampleIndex(30)]);
                assert_eq!(s.label(ClusterId(3)), Some(0));
            }
            assert_eq!(app.selection.as_slice(), &[ClusterId(0), ClusterId(3)]);

            // Undo restores all spikes to cluster 0 with its original label.
            app.dispatch_intent(Intent::Undo);
            {
                let s = read(&app.session);
                assert_eq!(s.n_clusters(), 3);
                assert_eq!(
                    s.spike_times(ClusterId(0)),
                    &[SampleIndex(10), SampleIndex(30)]
                );
                assert_eq!(s.label(ClusterId(0)), Some(expected_label));
            }

            // Redo re-applies the split with the same spike ownership and labels.
            app.dispatch_intent(Intent::Redo);
            {
                let s = read(&app.session);
                assert_eq!(s.spike_times(ClusterId(0)), &[SampleIndex(10)]);
                assert_eq!(s.label(ClusterId(0)), Some(expected_label));
                assert_eq!(s.spike_times(ClusterId(3)), &[SampleIndex(30)]);
                assert_eq!(s.label(ClusterId(3)), Some(0));
            }
        }
    }

    #[test]
    fn lasso_split_all_spikes_inside_is_a_noop_and_skips_fully_enclosed_clusters_in_batch() {
        let (mut app, _dir) = make_app();
        assert!(app.commit(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        }));
        assert!(app.commit(CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetNoise,
        }));
        let hist_before = history_len(&app);

        // Selecting every spike of cluster 0 leaves nothing to cut away.
        split_current(&mut app, vec![(ClusterId(0), vec![0, 1])], true);
        assert_eq!(history_len(&app), hist_before);
        assert!(app.error.is_none());
        assert!(app
            .status
            .as_ref()
            .unwrap()
            .0
            .contains("all spikes are inside"));

        // In a multi-cluster lasso, a fully enclosed cluster stays untouched
        // while the partially enclosed cluster keeps its selected spikes and label.
        split_current(
            &mut app,
            vec![(ClusterId(0), vec![0, 1]), (ClusterId(1), vec![1])],
            true,
        );
        assert_eq!(history_len(&app), hist_before + 1);
        let s = read(&app.session);
        assert_eq!(s.n_clusters(), 4);
        assert_eq!(
            s.spike_times(ClusterId(0)),
            &[SampleIndex(10), SampleIndex(30)]
        );
        assert_eq!(s.label(ClusterId(0)), Some(1));
        assert_eq!(s.spike_times(ClusterId(1)), &[SampleIndex(60)]);
        assert_eq!(s.label(ClusterId(1)), Some(3));
        assert_eq!(s.spike_times(ClusterId(3)), &[SampleIndex(40)]);
        assert_eq!(s.label(ClusterId(3)), Some(0));
        assert_eq!(app.selection.as_slice(), &[ClusterId(1), ClusterId(3)]);
    }

    #[test]
    fn threshold_split_moves_below_line_spikes_out_as_unsorted_and_keeps_original_label() {
        let (mut app, _dir) = make_app();
        assert!(app.commit(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        }));
        // Threshold split lists spikes below the line (local 0 -> SampleIndex(10))
        // to cut away as unsorted, leaving above-line spikes in cluster 0 as good.
        split_current(&mut app, vec![(ClusterId(0), vec![0])], false);
        let s = read(&app.session);
        assert_eq!(s.spike_times(ClusterId(0)), &[SampleIndex(30)]);
        assert_eq!(s.label(ClusterId(0)), Some(1));
        assert_eq!(s.spike_times(ClusterId(3)), &[SampleIndex(10)]);
        assert_eq!(s.label(ClusterId(3)), Some(0));
    }

    #[test]
    fn lasso_split_handles_duplicate_indices_and_rejects_out_of_range() {
        let (mut app, _dir) = make_app();
        assert!(app.commit(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        }));
        split_current(&mut app, vec![(ClusterId(0), vec![0, 0])], true);
        assert!(app.error.is_none());
        {
            let s = read(&app.session);
            assert_eq!(s.spike_times(ClusterId(0)), &[SampleIndex(10)]);
            assert_eq!(s.label(ClusterId(0)), Some(1));
            assert_eq!(s.spike_times(ClusterId(3)), &[SampleIndex(30)]);
            assert_eq!(s.label(ClusterId(3)), Some(0));
        }

        let hist_before = history_len(&app);
        split_current(&mut app, vec![(ClusterId(1), vec![99])], true);
        assert_eq!(history_len(&app), hist_before);
        assert!(app.error.is_some());
    }

    #[test]
    fn queued_splits_reject_stale_indices_after_a_host_merge() {
        let (mut app, _dir) = make_app();
        let cluster = ClusterId(1);
        let (expected_version, hits) = {
            let session = read(&app.session);
            assert_eq!(session.spike_times(cluster)[0], SampleIndex(40));
            (session.version(), vec![(cluster, vec![0])])
        };
        app.host
            .apply(
                Actor::Human,
                CurationCommand::Merge {
                    sources: vec![ClusterId(0)],
                    target: cluster,
                },
            )
            .unwrap();
        assert_eq!(read(&app.session).spike_times(cluster)[0], SampleIndex(10));
        let after_merge = history_len(&app);

        for keep_selected in [true, false] {
            app.error = None;
            app.apply_view_action(ViewAction::Split {
                expected_version,
                splits: hits.clone(),
                keep_selected,
            });
            assert_eq!(history_len(&app), after_merge);
            assert!(app.error.as_deref().unwrap().contains("retry the split"));
        }
    }
}
