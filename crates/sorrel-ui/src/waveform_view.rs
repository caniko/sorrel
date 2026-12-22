//! phy WaveformView: spikes, means or templates per channel at probe positions.
//!
//! One shared channel set follows the primary cluster's peak, four channels
//! in all by default, on the same shank. Modes, overlap and the
//! scaling keys follow phy v2.1's `WaveformView`. Parameters live in
//! [`WaveformParams`] so they persist with the other prefs.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, Pos2, Rect, Sense, Stroke, Ui};
use sorrel_compute::cmr::GroupedCmr;
use sorrel_data::{ClusterIndex, Session};
use sorrel_io::{ClusterId, DataProvider, GenerativeProvider, SampleIndex, TraceSamples};
use sorrel_render::{
    apply_preproc_cpu, extract_snippet, prefetch_snippets, snippet_in_bounds, snippet_window,
    spike_window, TracePreproc,
};

use crate::brush::{BrushSource, SpikeBrush, TimeBrush};
use crate::feature_view::{ChannelEdit, FeatureLink};
use crate::jobs::{Job, JobCtx, JobPoll, Memo, TraceRetries};
use crate::layout::ViewAction;
use crate::prefs::{WaveformMode, WaveformParams, WaveformSource};
use crate::theme::{plot_colour, Theme};
use crate::views::{alloc_plot, grid_colour, pad_range, TICK_PX};
use crate::widgets::time_key;

#[path = "waveform_all.rs"]
mod waveform_all;

use waveform_all::{AllCache, AllKey, AllResult, ProgressSnapshot};

/// Templates drawn per cluster in `Templates` mode (a heavily merged cluster
/// can span hundreds); the rest are dropped, smallest share first.
// ponytail: fixed cap, make it a param if someone needs the long tail.
const MAX_TEMPLATES: usize = 16;
/// phy `_overlap_transform` ratio of waveform width to the gap between slots.
const SLOT_K: f32 = 8.0;
/// Density textures uploaded per UI frame (see `prepare_textures`).
const MAX_TEXTURE_UPLOADS_PER_FRAME: usize = 2;
/// Maximum in-time-range spikes extracted per cluster for the time-brush mean overlay.
const MAX_TIME_BRUSH_SPIKES: usize = 800;
const BRUSHED_LRU_CAP: usize = 16;

// ---- Waveform extraction & cache ---------------------------------------

/// Window-around-spike used by `WaveformCache`. Picks ±1 ms by default.
pub(crate) fn waveform_window_samples(sr: f32) -> u32 {
    (sr.max(1.0) * 0.001).round() as u32
}

/// Shared by the Waveforms, Trace and Probe callers of `WaveformCache::ensure`.
pub(crate) fn waveform_window<P: DataProvider>(provider: &P) -> (u32, u32) {
    if let Some(model) = provider.generative() {
        // Janus ends at +post (exclusive); Sorrel includes the last tick.
        let w = model.template_window();
        let pre = w.pre_samples as u32;
        let post = w.post_samples.saturating_sub(1) as u32;
        return (pre, post.max(2u32.saturating_sub(pre)));
    }
    spike_window(provider, waveform_window_samples(provider.sample_rate()))
}

/// phy v2.1 baseline: subtract each channel's median over the snippet
/// (`snip` is `[sample * nc + channel]`).
pub(crate) fn subtract_median_baseline(snip: &mut [f32], nc: usize) {
    let n = snip.len().checked_div(nc).unwrap_or(0);
    if n == 0 {
        return;
    }
    let mut col = vec![0.0f32; n];
    for ch in 0..nc {
        for (t, c) in col.iter_mut().enumerate() {
            *c = snip[t * nc + ch];
        }
        let (_, med, _) = col.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b));
        let med = *med;
        for t in 0..n {
            snip[t * nc + ch] -= med;
        }
    }
}

/// Cached snippet extraction keyed on `(selection, pre, post, preproc)`.
/// Snippets go through the trace pane's HP/CMR setting (see
/// [`WaveformCache::set_preproc`]) so waveforms match the trace. Spike
/// extraction walks the trace mmap N times per spike, which is fast in the
/// steady state thanks to the page cache, but recomputing it every paint
/// stalls the egui thread on cluster switches.
///
/// This legacy path is the <= `n_spikes` sample used by Probe/Trace for peak
/// fallback and by small linked/ghost overlays. The Waveforms pane's default
/// all-spike mean/traces live in [`waveform_all`] and are computed on a
/// background job; `ensure` here never cancels or restarts that job.
pub struct WaveformCache {
    key: Option<WaveformKey>,
    cfg: TracePreproc,
    /// Spikes sampled per cluster (phy `n_spikes_waveforms`). Only the
    /// explicit `Sampled` source uses this for the main pane.
    n_spikes: usize,
    /// Shank id per channel for per-shank CMR (empty = global).
    shanks: Vec<u32>,
    /// `[cluster][spike][sample_in_snippet * n_channels + channel]`
    snippets: Vec<Vec<Vec<f32>>>,
    /// `[cluster][channel][sample_in_snippet]`
    means: Vec<Vec<Vec<f32>>>,
    /// `[cluster]` -> `(template id, share of the cluster's spikes)`, biggest
    /// share first; empty when spike templates are not seeded.
    templates: Vec<Vec<(u32, f32)>>,
    /// Janus fits follow the measured reference but not the raw sampling
    /// or classical template share cap.
    versions: Option<Box<VersionCache>>,
    overlay_versions: bool,
    /// y range frozen on first draw (phy v2.1 `data_bounds or ...`):
    /// `(mode, n_channels, all_generation, lo, hi)`. Resets on mode change,
    /// a new complete all-spike result, and `R`.
    frozen: Option<(WaveformMode, usize, u64, f32, f32)>,
    /// Snippets of the lassoed / k-means spikes the Features pane links in.
    linked: Option<LinkedSnippets>,
    /// Snippets of the current spike brush, in displayed channel order.
    brushed: Option<Arc<BrushedSnippets>>,
    brushed_memo: Memo<BrushedKey, Arc<BrushedSnippets>>,
    brushed_lru: Vec<(BrushedKey, Arc<BrushedSnippets>)>,
    brushed_retries: TraceRetries<BrushedKey, Arc<BrushedSnippets>>,
    /// Snippet of the spike hovered in another view, drawn bold.
    hovered: Option<LinkedSnippets>,
    /// The split what-if: `(cluster slot, inside means, outside means)`,
    /// `[channel][sample]`, with the key they were computed for.
    whatif: Option<(WhatIfKey, usize, WhatIfMeans, Arc<BrushedSnippets>)>,
    /// Merge ghost: its mean through the same extraction path, as a
    /// one-cluster cache of its own (the main key stays the selection's).
    ghost: Option<Box<WaveformCache>>,
    /// Whether the ghost is drawn this frame.
    ghost_on: bool,
    /// All-spike extraction keyed independently of the legacy sample above.
    all: AllCache,
    /// Uploaded density images, keyed `(cluster slot, channel)` and tagged
    /// with the all-result generation they came from.
    textures: std::collections::HashMap<(usize, usize), (u64, egui::TextureHandle)>,
    texture_generation: u64,
    /// Background in-time-range mean waveforms for `brushes.time`.
    time_brush: Memo<TimeBrushKey, TimeBrushResult>,
    /// True when `time_brush` holds a current result for this frame's key.
    time_brush_ready: bool,
}

impl std::fmt::Debug for WaveformCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaveformCache")
            .field("key", &self.key)
            .field("n_spikes", &self.n_spikes)
            .field("all_ready", &self.all.current().is_some())
            .field("all_loading", &self.all.is_loading())
            .finish()
    }
}

/// Read-only, allocation-light summary of the all-spike worker for UI tests
/// and status tooling. Counts are exactly what the pane reports; `clusters`
/// follows the current selection slots when a result is ready.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveformSpikeCounts {
    pub total: usize,
    pub valid: usize,
    pub invalid: usize,
    pub out_of_range: usize,
    pub missing: usize,
    pub drawn: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaveformAllSummary {
    pub ready: bool,
    pub loading: bool,
    pub incomplete: bool,
    pub generation: u64,
    pub total: usize,
    pub valid: usize,
    pub invalid: usize,
    pub out_of_range: usize,
    pub missing: usize,
    pub drawn: usize,
    pub raster_failed: usize,
    pub clusters: Vec<WaveformSpikeCounts>,
}

/// `[inside, outside]`, each `[channel][sample]`.
type WhatIfMeans = [Vec<Vec<f32>>; 2];

/// Cache key for the background time-brush mean overlay.
#[derive(Clone, Debug, PartialEq)]
struct TimeBrushKey {
    time: Option<(u32, u32, bool)>,
    clusters: Vec<ClusterId>,
    channels: Vec<usize>,
    pre: u32,
    post: u32,
    cfg: TracePreproc,
    shanks: Vec<u32>,
    sample_rate_bits: u32,
    version: u64,
}

/// Per-cluster `(mean: [channel][sample], in_range_count)` for `brushes.time`.
type TimeBrushResult = Vec<(Vec<Vec<f32>>, usize)>;

type WhatIfKey = (Option<WaveformKey>, BrushedKey, ClusterId);

#[derive(Clone, Debug, PartialEq)]
struct BrushedKey {
    brush_key: (BrushSource, u64, usize, usize),
    clusters: Vec<ClusterId>,
    only: Option<ClusterId>,
    chans: Vec<usize>,
    pre: u32,
    post: u32,
    cfg: TracePreproc,
    shanks: Vec<u32>,
}

#[derive(Default)]
struct BrushedSnippets {
    chans: Vec<usize>,
    snips: Vec<BrushedSnippet>,
    incomplete: bool,
}

#[derive(Clone)]
struct BrushedSnippet {
    slot: usize,
    local: u32,
    /// Interleaved in display channel order, not probe channel order.
    values: Vec<f32>,
}

fn compute_brushed<P: DataProvider>(
    session: &Session<P>,
    key: &BrushedKey,
    brush: &SpikeBrush,
    partial: Option<&BrushedSnippets>,
    cancel: &AtomicBool,
) -> Option<BrushedSnippets> {
    if key.brush_key.1 != session.version()
        || brush.key() != key.brush_key
        || cancel.load(Ordering::Relaxed)
    {
        return None;
    }
    let provider = &session.provider;
    let nc = provider.n_channels() as usize;
    if key.chans.is_empty() || key.chans.iter().any(|&ch| ch >= nc) {
        return Some(BrushedSnippets::default());
    }
    let spikes: Vec<_> = key
        .clusters
        .iter()
        .enumerate()
        .flat_map(|(slot, &c)| {
            let times = session.spike_times(c);
            let locals = if key.only.is_none_or(|only| only == c) {
                brush.of(c)
            } else {
                &[]
            };
            spread(locals, MAX_LINKED_PER_CLUSTER)
                .filter_map(move |i| times.get(i as usize).copied().map(|t| (slot, i, t)))
        })
        .collect();
    let valid: Vec<_> = spikes
        .into_iter()
        .filter(|&(_, _, t)| snippet_in_bounds(provider, t, (key.pre, key.post)))
        .collect();
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let prior = |slot, local| {
        partial.and_then(|p| {
            let i = p
                .snips
                .binary_search_by_key(&(slot, local), |s| (s.slot, s.local))
                .ok()?;
            p.snips.get(i)
        })
    };
    prefetch_snippets(
        provider,
        valid
            .iter()
            .filter_map(|&(slot, local, t)| prior(slot, local).is_none().then_some(t)),
        (key.pre, key.post),
        key.cfg,
    );
    let mut snips = Vec::new();
    let mut incomplete = false;
    for (i, (slot, local, t)) in valid.into_iter().enumerate() {
        if i % 8 == 0 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        if let Some(prior) = prior(slot, local) {
            snips.push(prior.clone());
        } else if let Some(mut values) = extract_display_snippet(
            provider,
            t,
            (key.pre, key.post),
            key.cfg,
            &key.shanks,
            &key.chans,
        ) {
            subtract_median_baseline(&mut values, key.chans.len());
            snips.push(BrushedSnippet {
                slot,
                local,
                values,
            });
        } else {
            incomplete = true;
        }
    }
    Some(BrushedSnippets {
        chans: key.chans.clone(),
        snips,
        incomplete,
    })
}

/// Read only the requested channels into the snippet buffer. CMR is the
/// exception: its median needs the full probe (or shank) before projection.
pub(crate) fn extract_display_snippet<P: DataProvider>(
    provider: &P,
    t: SampleIndex,
    (pre, post): (u32, u32),
    cfg: TracePreproc,
    shanks: &[u32],
    chans: &[usize],
) -> Option<Vec<f32>> {
    fn select<T: Copy>(data: &[T], nc: usize, chans: &[usize], f: impl Fn(T) -> f32) -> Vec<f32> {
        data.chunks_exact(nc)
            .flat_map(|row| chans.iter().map(|&ch| f(row[ch])))
            .collect()
    }
    let nc = provider.n_channels() as usize;
    if chans.is_empty() || chans.iter().any(|&ch| ch >= nc) {
        return None;
    }
    if cfg.has_cmr()
        || provider.stored_snippet_window().is_some()
        || provider.generative().is_some()
    {
        let full = extract_snippet(provider, t, pre, post, cfg, shanks)?;
        return Some(select(&full, nc, chans, |x| x));
    }
    let sr = provider.sample_rate();
    let (start, len, margin) = snippet_window(sr, t, pre, post, cfg);
    let trace = provider.trace(start, len);
    if trace.samples.len() != len as usize * nc {
        return None;
    }
    let mut values = match trace.samples.borrow() {
        TraceSamples::I16(s) => select(s, nc, chans, f32::from),
        TraceSamples::U16(s) => select(s, nc, chans, |v| f32::from(v) - f32::from(i16::MAX)),
        TraceSamples::I32(s) => select(s, nc, chans, |v| v as f32),
        TraceSamples::F32(s) => select(s, nc, chans, |v| v),
        _ => unreachable!("borrowed trace samples"),
    };
    apply_preproc_cpu(&mut values, chans.len(), cfg, sr, &[]);
    values.drain(..margin as usize * chans.len());
    Some(values)
}

/// Snippets for `FeatureLink::spikes`, extracted once per link identity.
#[derive(Debug)]
struct LinkedSnippets {
    spikes: Vec<(ClusterId, std::sync::Arc<[u32]>)>,
    pre: u32,
    post: u32,
    cfg: TracePreproc,
    version: u64,
    /// `[spike][sample_in_snippet * n_channels + channel]`
    snips: Vec<Vec<f32>>,
}

/// Linked spikes extracted per cluster.
// ponytail: the Features pane already caps its list at 100; this repeats the
// guard so a stray huge list cannot stall a paint. Extraction is synchronous
// like the main cache (same cost: <= 100 snippets per cluster, once per link);
// move it onto a crate::jobs worker if lists ever grow.
const MAX_LINKED_PER_CLUSTER: usize = 100;

/// The link's spikes, unless made against an older curation version
/// (Features not redrawn since): the indices now name other spikes.
fn link_spikes(link: &FeatureLink, version: u64) -> &[(ClusterId, std::sync::Arc<[u32]>)] {
    if link.version == version {
        &link.spikes
    } else {
        &[]
    }
}

/// At most `cap` of `idx`, spread over the whole list (a stride would keep
/// only the first `cap` of 101..=2*cap entries).
fn spread(idx: &[u32], cap: usize) -> impl Iterator<Item = u32> + '_ {
    let take = idx.len().min(cap);
    (0..take).map(move |i| idx[i * idx.len() / take])
}

/// Version indices are global, often far apart for two fits of one unit.
/// Keep colours stable across selection changes and the Amplitudes pane.
pub(crate) fn version_colour(idx: u32) -> Color32 {
    let hue = idx.wrapping_mul(0x9e37_79b9) as f32 / u32::MAX as f32;
    egui::ecolor::Hsva::new(hue, 0.72, 0.86, 1.0).into()
}

struct VersionCurve {
    slot: usize,
    idx: u32,
    count: usize,
    visible: bool,
    peak: Option<usize>,
    samples: anyhow::Result<Vec<f32>>,
}

fn version_curves(
    model: &dyn GenerativeProvider,
    index: &ClusterIndex,
    selection: &[ClusterId],
    mut cmr: Option<GroupedCmr>,
    cancel: &AtomicBool,
) -> Vec<VersionCurve> {
    let mut curves = Vec::new();
    let nc = model.manifest().n_channels as usize;
    for (slot, &cluster) in selection.iter().enumerate() {
        let mut counts = std::collections::BTreeMap::<u32, usize>::new();
        // An original unit may also have versions with no assigned events.
        for v in model.template_versions() {
            if v.unit_idx == cluster.0 {
                counts.insert(v.template_version_idx, 0);
            }
        }
        // Merges/splits move global rows, not their fitted unit or version.
        for &row in index.global_indices(cluster) {
            if cancel.load(Ordering::Relaxed) {
                return Vec::new();
            }
            if let Some(event) = model.event_for_spike(row as usize) {
                *counts.entry(event.template_version_idx).or_default() += 1;
            }
        }
        for (idx, count) in counts {
            if cancel.load(Ordering::Relaxed) {
                return Vec::new();
            }
            // These are individual display curves, not additive model terms.
            // Reference the full probe before choosing the peak or visible channels.
            let samples = model.render_template(idx).map(|values| {
                let mut samples: Vec<_> = values.into_iter().map(|x| x as f32).collect();
                if let Some(cmr) = &mut cmr {
                    cmr.subtract(&mut samples);
                }
                samples
            });
            let peak = samples.as_ref().ok().and_then(|v| template_peak(v, nc));
            curves.push(VersionCurve {
                slot,
                idx,
                count,
                visible: count > 0 && samples.is_ok(),
                peak,
                samples,
            });
        }
    }
    curves
}

struct VersionCache {
    selection: Vec<ClusterId>,
    version: u64,
    job: Option<Job<(), Vec<VersionCurve>>>,
    curves: Vec<VersionCurve>,
}

impl VersionCache {
    fn new<P: DataProvider>(
        session: &Session<P>,
        selection: &[ClusterId],
        cmr: Option<GroupedCmr>,
        jobs: Option<&JobCtx<Session<P>>>,
    ) -> Self {
        let clusters = selection.to_vec();
        let build = move |s: &Session<P>, cancel: &AtomicBool| {
            let model = s.provider.generative().expect("generative selection");
            version_curves(model, s.cluster_index(), &clusters, cmr, cancel)
        };
        let (job, curves) = if let Some(jobs) = jobs {
            let job = Job::spawn((), Arc::clone(&jobs.session), jobs.repaint(), build);
            (Some(job), Vec::new())
        } else {
            (None, build(session, &AtomicBool::new(false)))
        };
        Self {
            selection: selection.to_vec(),
            version: session.version(),
            job,
            curves,
        }
    }

    fn controls(&mut self, ui: &mut Ui, model: &dyn GenerativeProvider) -> bool {
        let mut changed = false;
        if let Some(job) = &self.job {
            match job.poll_result() {
                JobPoll::Pending => {
                    ui.spinner();
                    return false;
                }
                JobPoll::Disconnected => {
                    ui.colored_label(ui.visuals().warn_fg_color, "Sub-template load failed");
                    return false;
                }
                JobPoll::Ready(curves) => {
                    self.curves = curves;
                    self.job = None;
                    changed = true;
                }
            }
        }
        egui::ScrollArea::vertical()
            .id_salt("waveform-versions")
            .max_height(76.0)
            .show(ui, |ui| {
                for curve in &mut self.curves {
                    let v = &model.template_versions()[curve.idx as usize];
                    let label = format!(
                        "c{} · v{} {} / {} · {} · {} events",
                        self.selection[curve.slot],
                        curve.idx,
                        v.unit_id,
                        v.template_version,
                        v.origin,
                        curve.count
                    );
                    if let Err(e) = &curve.samples {
                        ui.colored_label(ui.visuals().warn_fg_color, format!("{label}: {e}"));
                    } else {
                        ui.horizontal(|ui| {
                            let (r, _) =
                                ui.allocate_exact_size(egui::vec2(10., 10.), Sense::hover());
                            ui.painter().rect_filled(r, 2., version_colour(curve.idx));
                            changed |= ui.checkbox(&mut curve.visible, label).changed();
                        });
                    }
                }
            });
        changed
    }
}

impl Default for WaveformCache {
    fn default() -> Self {
        Self {
            key: None,
            cfg: TracePreproc::default(),
            n_spikes: 100,
            shanks: Vec::new(),
            snippets: Vec::new(),
            means: Vec::new(),
            templates: Vec::new(),
            versions: None,
            overlay_versions: false,
            frozen: None,
            linked: None,
            brushed: None,
            brushed_memo: Memo::default(),
            brushed_lru: Vec::new(),
            brushed_retries: TraceRetries::default(),
            hovered: None,
            whatif: None,
            ghost: None,
            ghost_on: false,
            all: AllCache::default(),
            textures: std::collections::HashMap::new(),
            texture_generation: 0,
            time_brush: Memo::default(),
            time_brush_ready: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WaveformKey {
    clusters: Vec<ClusterId>,
    pre: u32,
    post: u32,
    cfg: TracePreproc,
    n_channels: u32,
    n_spikes: usize,
    /// Curation version: merges/splits/undo change which spikes a cluster
    /// owns, so the snippets must be re-extracted.
    version: u64,
}

impl WaveformCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Preprocess snippets like the trace pane; re-extracts on change.
    pub(crate) fn set_preproc<P: DataProvider>(
        &mut self,
        provider: &P,
        cfg: TracePreproc,
        shanks: &[u32],
    ) {
        let (cfg, shanks) = if provider.stored_snippet_window().is_some() {
            (TracePreproc::Off, &[][..])
        } else {
            (cfg, shanks)
        };
        let shanks_changed = self.shanks != shanks;
        if shanks_changed || self.cfg != cfg {
            if provider.generative().is_some() {
                // Drop pending jobs as well as ready curves before the next paint.
                if shanks_changed || self.cfg.has_cmr() != cfg.has_cmr() {
                    self.versions = None;
                }
                self.frozen = None;
            }
            if shanks_changed {
                shanks.clone_into(&mut self.shanks);
            }
            self.key = None;
            self.linked = None;
            self.brushed = None;
            self.brushed_memo.invalidate();
            self.brushed_lru.clear();
            self.brushed_retries = TraceRetries::default();
            self.whatif = None;
            self.hovered = None;
            // The old all-spike result was extracted with other filters or
            // channel mapping; it must not be shown as if it were current.
            self.all.invalidate();
            self.textures.clear();
            self.texture_generation = 0;
            self.time_brush.invalidate();
            self.time_brush_ready = false;
        }
        self.cfg = cfg;
    }

    /// Spikes per cluster for the legacy sample used by Probe/Trace and the
    /// explicit `Sampled` preview; a change invalidates only that key.
    pub(crate) fn set_n_spikes(&mut self, n: usize) {
        self.n_spikes = n.max(1);
    }

    /// Stop any in-flight all-spike worker immediately. Call this before a
    /// curation write so the writer does not wait on the worker's read lock.
    /// The last complete result is kept but stays key-checked, so it can
    /// never be rendered for a newer selection.
    pub fn cancel(&mut self) {
        self.all.cancel();
        if self.versions.as_ref().is_some_and(|v| v.job.is_some()) {
            self.versions = None;
        }
        self.brushed_memo.cancel();
        self.time_brush.cancel();
        self.time_brush_ready = false;
    }

    fn all_progress(&self) -> Option<ProgressSnapshot> {
        self.all.progress()
    }

    /// Read-only snapshot of the all-spike worker: exact drawn/valid counts and
    /// per-selection-slot validity. Cheap enough for tests and status text.
    pub fn all_spikes_summary(&self) -> WaveformAllSummary {
        let loading = self.all.is_loading();
        if let Some(result) = self.all.current() {
            let uploading = self.texture_uploads_pending(result, &result.render_channels);
            return WaveformAllSummary {
                ready: result.raster_complete
                    && !result.incomplete
                    && result.raster_failed == 0
                    && result.drawn >= result.valid
                    && !uploading,
                loading: loading || uploading,
                incomplete: result.incomplete,
                generation: result.generation,
                total: result.total,
                valid: result.valid,
                invalid: result.invalid,
                out_of_range: result.out_of_range,
                missing: result.missing,
                drawn: result.drawn,
                raster_failed: result.raster_failed,
                clusters: result
                    .clusters
                    .iter()
                    .map(|cluster| WaveformSpikeCounts {
                        total: cluster.total,
                        valid: cluster.valid,
                        invalid: cluster.invalid,
                        out_of_range: cluster.out_of_range,
                        missing: cluster.missing,
                        drawn: cluster.drawn,
                    })
                    .collect(),
            };
        }
        if let Some(progress) = self.all.progress() {
            return WaveformAllSummary {
                ready: false,
                loading: true,
                generation: 0,
                total: progress.total,
                valid: progress.valid,
                invalid: progress.invalid,
                out_of_range: progress.out_of_range,
                missing: progress.missing,
                drawn: progress.drawn,
                clusters: Vec::new(),
                ..Default::default()
            };
        }
        WaveformAllSummary {
            loading,
            ..Default::default()
        }
    }

    /// The current all-spike result, if the matching request is complete.
    fn all_current(&self) -> Option<&AllResult> {
        self.all.current()
    }

    /// Start or reuse the off-thread all-spike extraction for `chans`.
    #[allow(clippy::too_many_arguments)]
    fn ensure_all<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        jobs: &JobCtx<Session<P>>,
        selection: &[ClusterId],
        pre: u32,
        post: u32,
        chans: &[usize],
    ) {
        let key = AllKey {
            clusters: selection.to_vec(),
            pre,
            post,
            cfg: self.cfg,
            shanks: self.shanks.clone(),
            render_channels: chans.to_vec(),
            n_channels: session.provider.n_channels(),
            n_samples: session.provider.n_samples().0,
            sample_rate: session.provider.sample_rate(),
            version: session.version(),
        };
        if self.all.requested() != Some(&key) {
            // Do not leave textures from another selection/key around.
            self.textures.clear();
            self.texture_generation = 0;
        }
        let total = selection
            .iter()
            .map(|&cluster| session.spike_times(cluster).len())
            .sum();
        self.all.ensure(&key, jobs, total);
    }

    /// Stop the all-spike worker and forget its result/textures. Does not
    /// touch `time_brush` because `clear_all` is also called every frame in
    /// `Sampled` mode (where `self.all.requested()` is `None`).
    fn clear_all(&mut self) {
        self.all.invalidate();
        self.textures.clear();
        self.texture_generation = 0;
    }

    /// Start or reuse the off-thread in-time-range mean computation.
    #[allow(clippy::too_many_arguments)]
    fn ensure_time_brush<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        jobs: &JobCtx<Session<P>>,
        selection: &[ClusterId],
        chans: &[usize],
        pre: u32,
        post: u32,
        tb: TimeBrush,
    ) {
        let key = TimeBrushKey {
            time: time_key(Some(tb)),
            clusters: selection.to_vec(),
            channels: chans.to_vec(),
            pre,
            post,
            cfg: self.cfg,
            shanks: self.shanks.clone(),
            sample_rate_bits: session.provider.sample_rate().to_bits(),
            version: session.version(),
        };
        let clusters = selection.to_vec();
        let cfg = self.cfg;
        let shanks = self.shanks.clone();
        self.time_brush_ready = self
            .time_brush
            .ensure(key, &jobs.session, jobs.repaint(), move |s, cancel| {
                compute_time_brush_means(
                    s,
                    &clusters,
                    pre,
                    post,
                    cfg,
                    &shanks,
                    tb,
                    MAX_TIME_BRUSH_SPIKES,
                    cancel,
                )
            })
            .is_some();
    }

    /// The current time-brush mean result when ready for this frame.
    fn time_brush_current(&self) -> Option<&TimeBrushResult> {
        self.time_brush_ready
            .then(|| self.time_brush.last())
            .flatten()
    }

    fn all_scope_matches(&self, selection: &[ClusterId], version: u64) -> bool {
        self.all
            .requested()
            .is_some_and(|key| key.clusters == selection && key.version == version)
    }

    /// Upload the worker's density images once per all-result generation.
    /// Painting then reuses a handful of textures instead of rebuilding
    /// per-spike egui polylines every frame.
    ///
    /// A frame uploads at most [`MAX_TEXTURE_UPLOADS_PER_FRAME`] images: one
    /// 512×256 texture costs a full RGBA conversion plus a GPU copy, and a
    /// selection with many clusters would otherwise stall the first frame
    /// after the worker lands. Returns true while more uploads are pending.
    fn prepare_textures(&mut self, ctx: &egui::Context, chans: &[usize]) -> bool {
        let mut pending = Vec::new();
        let Some(result) = self.all.current() else {
            self.textures.clear();
            self.texture_generation = 0;
            return false;
        };
        if result.generation != self.texture_generation {
            self.textures.clear();
            self.texture_generation = result.generation;
        }
        if !result.raster_complete {
            // Provisional exact mean: no density images exist yet.
            return false;
        }
        for (slot, cluster) in result.clusters.iter().enumerate() {
            if cluster.valid == 0 {
                continue;
            }
            for (raster_index, &ch) in result.render_channels.iter().enumerate() {
                if !chans.contains(&ch) || self.textures.contains_key(&(slot, ch)) {
                    continue;
                }
                let Some(alpha) = cluster.raster.get(raster_index) else {
                    continue;
                };
                if alpha.len() != waveform_all::RASTER_SIZE[0] * waveform_all::RASTER_SIZE[1] {
                    continue;
                }
                let image = coverage_image(alpha);
                let name = format!("waveform-all-{}-{slot}-{ch}", result.generation);
                pending.push((
                    slot,
                    ch,
                    result.generation,
                    ctx.load_texture(name, image, egui::TextureOptions::LINEAR),
                ));
                if pending.len() >= MAX_TEXTURE_UPLOADS_PER_FRAME {
                    break;
                }
            }
            if pending.len() >= MAX_TEXTURE_UPLOADS_PER_FRAME {
                break;
            }
        }
        for (slot, ch, generation, handle) in pending {
            self.textures.insert((slot, ch), (generation, handle));
        }
        // More images remain when any current slot/channel has no texture yet.
        self.texture_uploads_pending(result, chans)
    }

    fn texture_uploads_pending(&self, result: &AllResult, chans: &[usize]) -> bool {
        result.raster_complete
            && result.clusters.iter().enumerate().any(|(slot, cluster)| {
                if cluster.valid == 0 {
                    return false;
                }
                result
                    .render_channels
                    .iter()
                    .filter(|ch| chans.contains(ch))
                    .any(|&ch| !self.textures.contains_key(&(slot, ch)))
            })
    }

    fn texture_id(&self, slot: usize, ch: usize) -> Option<egui::TextureId> {
        self.textures
            .get(&(slot, ch))
            .map(|(_, handle)| handle.id())
    }

    fn whatif_on(&self) -> bool {
        self.whatif.is_some()
    }

    /// The ghost cluster's `[channel][sample]` mean while it is drawn.
    fn ghost_mean(&self) -> Option<&[Vec<f32>]> {
        self.ghost
            .as_ref()
            .filter(|_| self.ghost_on)
            .and_then(|g| g.means.first())
            .map(Vec::as_slice)
    }

    /// Peak channel (argmax of |mean|) of the cluster at `slot` in the
    /// selection the cache was built for. `None` until built.
    pub fn peak_channel(&self, slot: usize) -> Option<usize> {
        let means = self.means.get(slot)?;
        let mut best: Option<(usize, f32)> = None;
        for (ch, mean) in means.iter().enumerate() {
            let peak = mean.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            match best {
                Some((_, b)) if peak <= b => {}
                _ => best = Some((ch, peak)),
            }
        }
        best.filter(|&(_, p)| p > 0.0).map(|(ch, _)| ch)
    }

    /// Extract snippets for `selection` if the key changed. Public to the
    /// crate so the trace and probe panes can share one extraction.
    pub(crate) fn ensure<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        selection: &[ClusterId],
        pre: u32,
        post: u32,
    ) {
        let key = WaveformKey {
            clusters: selection.to_vec(),
            pre,
            post,
            cfg: self.cfg,
            n_channels: session.provider.n_channels(),
            n_spikes: self.n_spikes,
            version: session.version(),
        };
        if self.key.as_ref() == Some(&key) {
            return;
        }
        let snippet_len = (pre + post + 1) as usize;
        let nc = key.n_channels as usize;
        let max_spikes = self.n_spikes.max(1);

        // Pick the snippet windows first and prefetch them in one call, so
        // a remote provider needs one round trip instead of one per spike
        // (a no-op for local, memory-mapped backends).
        let spikes: Vec<Vec<SampleIndex>> = selection
            .iter()
            .map(|&c| {
                let times = session.spike_times(c);
                if times.is_empty() || nc == 0 || snippet_len < 3 {
                    return Vec::new();
                }
                let stride = (times.len() / max_spikes).max(1);
                times
                    .iter()
                    .step_by(stride)
                    .take(max_spikes)
                    .copied()
                    .collect()
            })
            .collect();
        prefetch_snippets(
            &session.provider,
            spikes.iter().flatten().copied(),
            (pre, post),
            key.cfg,
        );

        let mut snippets: Vec<Vec<Vec<f32>>> = Vec::with_capacity(selection.len());
        for cluster_spikes in &spikes {
            let bucket = cluster_spikes
                .iter()
                .filter_map(|&t| {
                    let mut s =
                        extract_snippet(&session.provider, t, pre, post, key.cfg, &self.shanks)?;
                    subtract_median_baseline(&mut s, nc);
                    Some(s)
                })
                .collect();
            snippets.push(bucket);
        }
        // Bytes still in flight (remote guest): show what we have but keep
        // the key stale so the extraction reruns once they land.
        let incomplete = session.provider.pending_fetches() > 0;

        // Per-cluster mean waveform per channel.
        let mut means: Vec<Vec<Vec<f32>>> = Vec::with_capacity(selection.len());
        for cluster_snips in &snippets {
            means.push(mean_of(cluster_snips.iter(), nc, snippet_len));
        }

        // Templates each cluster uses, by share of its spikes.
        if session.provider.generative().is_none() {
            self.templates = selection
                .iter()
                .map(|&c| {
                    let ts = session.spike_templates(c);
                    let mut counts: std::collections::HashMap<u32, usize> = Default::default();
                    for &t in ts {
                        *counts.entry(t).or_insert(0) += 1;
                    }
                    let mut v: Vec<(u32, usize)> = counts.into_iter().collect();
                    v.sort_by_key(|&(t, n)| (std::cmp::Reverse(n), t));
                    v.truncate(MAX_TEMPLATES);
                    v.into_iter()
                        .map(|(t, n)| (t, n as f32 / ts.len() as f32))
                        .collect()
                })
                .collect();
        }

        if !incomplete {
            self.key = Some(key);
        }
        self.snippets = snippets;
        self.means = means;
    }

    /// Extract the linked spikes' snippets when the link (compared by `Arc`
    /// identity), window, preprocessing or curation version changed. Local
    /// indices address the cluster's time-sorted bucket, as in
    /// `CurationCommand::Split`.
    fn update_linked<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        link: &FeatureLink,
        pre: u32,
        post: u32,
        is_highlight_brush: bool,
    ) {
        if is_highlight_brush {
            self.linked = None;
            return;
        }
        Self::ensure_snips(
            &mut self.linked,
            self.cfg,
            &self.shanks,
            session,
            link_spikes(link, session.version()),
            pre,
            post,
        );
    }

    /// Key-checked display-only snippets for diagnostics or the split what-if.
    fn ensure_brushed<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        jobs: Option<&JobCtx<Session<P>>>,
        target: Option<(&SpikeBrush, Option<ClusterId>)>,
        selection: &[ClusterId],
        chans: &[usize],
        (pre, post): (u32, u32),
    ) -> Option<BrushedKey> {
        self.brushed = None;
        let Some((brush, only)) = target.filter(|(b, _)| b.version == session.version()) else {
            self.brushed_memo.cancel();
            return None;
        };
        let key = BrushedKey {
            brush_key: brush.key(),
            clusters: selection.to_vec(),
            only,
            chans: chans.to_vec(),
            pre,
            post,
            cfg: self.cfg,
            shanks: self.shanks.clone(),
        };
        if let Some(i) = self.brushed_lru.iter().position(|(k, _)| *k == key) {
            self.brushed_memo.cancel();
            let entry = self.brushed_lru.remove(i);
            self.brushed = Some(Arc::clone(&entry.1));
            self.brushed_lru.push(entry);
            return Some(key);
        }
        let now = Instant::now();
        if !self.brushed_retries.ready(&key, now, jobs.map(|j| &j.egui)) {
            self.brushed_memo.cancel();
            self.brushed = self.brushed_retries.partial(&key).cloned();
            return self.brushed.as_ref().map(|_| key);
        }
        let brush = brush.clone();
        let partial = self.brushed_retries.partial(&key).cloned();
        let built = if let Some(jobs) = jobs {
            let request = key.clone();
            self.brushed_memo
                .ensure_classified(
                    key.clone(),
                    &jobs.session,
                    jobs.repaint(),
                    move |s, cancel| {
                        compute_brushed(s, &request, &brush, partial.as_deref(), cancel)
                            .map(Arc::new)
                    },
                    |r| !r.incomplete,
                )
                .map(|r| match r {
                    Ok(cached) => Arc::clone(cached),
                    Err(partial) => partial,
                })
        } else {
            self.brushed_memo.cancel();
            compute_brushed(
                session,
                &key,
                &brush,
                partial.as_deref(),
                &AtomicBool::new(false),
            )
            .map(Arc::new)
        };
        let Some(built) = built else {
            self.brushed = self.brushed_retries.partial(&key).cloned();
            return self.brushed.as_ref().map(|_| key);
        };
        if built.incomplete {
            let now = Instant::now();
            let fetching = session.provider.pending_fetches() > 0;
            self.brushed_retries
                .missed(key.clone(), now, fetching, built, |r| r.snips.len());
            self.brushed_retries.ready(&key, now, jobs.map(|j| &j.egui));
            self.brushed = self.brushed_retries.partial(&key).cloned();
            return Some(key);
        }
        self.brushed_retries.clear(&key);
        if self.brushed_lru.len() == BRUSHED_LRU_CAP {
            self.brushed_lru.remove(0);
        }
        self.brushed = Some(Arc::clone(&built));
        self.brushed_lru.push((key.clone(), built));
        Some(key)
    }

    /// The hovered spike (a one-spike list, or none) through the same path.
    fn ensure_hovered<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        spike: Option<(ClusterId, u32)>,
        pre: u32,
        post: u32,
    ) {
        // `ensure_snips` compares the lists by `Arc` identity: keep the one
        // already held while the same spike stays hovered.
        let held = self.hovered.as_ref().map(|l| l.spikes.clone());
        let spikes: Vec<_> = match (spike, held) {
            (Some((c, l)), Some(h)) if h.iter().any(|(hc, hi)| *hc == c && **hi == [l]) => h,
            (Some((c, l)), _) => vec![(c, std::sync::Arc::from([l]))],
            (None, _) => Vec::new(),
        };
        Self::ensure_snips(
            &mut self.hovered,
            self.cfg,
            &self.shanks,
            session,
            &spikes,
            pre,
            post,
        );
    }

    fn ensure_snips<P: DataProvider>(
        slot: &mut Option<LinkedSnippets>,
        cfg: TracePreproc,
        shanks: &[u32],
        session: &Session<P>,
        spikes: &[(ClusterId, std::sync::Arc<[u32]>)],
        pre: u32,
        post: u32,
    ) {
        let version = session.version();
        if let Some(l) = &*slot {
            let same = l.spikes.len() == spikes.len()
                && l.spikes
                    .iter()
                    .zip(spikes)
                    .all(|(a, b)| a.0 == b.0 && std::sync::Arc::ptr_eq(&a.1, &b.1));
            if same && l.pre == pre && l.post == post && l.cfg == cfg && l.version == version {
                return;
            }
        }
        let nc = session.provider.n_channels() as usize;
        let times: Vec<SampleIndex> = spikes
            .iter()
            .flat_map(|(c, idx)| {
                let bucket = session.spike_times(*c);
                // Evenly thinned: a brush can hold thousands.
                spread(idx, MAX_LINKED_PER_CLUSTER)
                    .filter_map(move |i| bucket.get(i as usize).copied())
            })
            .collect();
        prefetch_snippets(&session.provider, times.iter().copied(), (pre, post), cfg);
        let snips = times
            .iter()
            .filter_map(|&t| {
                let mut s = extract_snippet(&session.provider, t, pre, post, cfg, shanks)?;
                subtract_median_baseline(&mut s, nc);
                Some(s)
            })
            .collect();
        // Bytes still in flight (remote guest): keep what we have but leave
        // the link identity empty so the extraction reruns once they land.
        let incomplete = session.provider.pending_fetches() > 0;
        *slot = Some(LinkedSnippets {
            spikes: if incomplete {
                Vec::new()
            } else {
                spikes.to_vec()
            },
            pre,
            post,
            cfg,
            version,
            snips,
        });
    }

    /// The split what-if's inside / outside means for `cluster` (selection
    /// `slot`), from the brushed snippets and the main cache's sample.
    /// Outside = the cluster's sampled spikes that are not brushed; the
    /// sample is `step_by(stride)` of the bucket, so snippet `j` is local
    /// `j * stride` (ponytail: a snippet whose extraction failed shifts the
    /// rest by one; harmless for a mean over <= 100 spikes).
    fn ensure_whatif<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        brush: &crate::brush::SpikeBrush,
        cluster: ClusterId,
        slot: usize,
        nc: usize,
        brushed_key: BrushedKey,
    ) {
        let snippet_len = (brushed_key.pre + brushed_key.post + 1) as usize;
        let key = (self.key.clone(), brushed_key, cluster);
        let Some(brushed) = &self.brushed else { return };
        if self
            .whatif
            .as_ref()
            .is_some_and(|w| w.0 == key && Arc::ptr_eq(&w.3, brushed))
        {
            return;
        }
        let inside = brushed
            .snips
            .iter()
            .filter(|s| s.slot == slot)
            .map(|s| &s.values);
        let stride = (session.spike_times(cluster).len() / self.n_spikes.max(1)).max(1);
        let outside = self
            .snippets
            .get(slot)
            .into_iter()
            .flatten()
            .enumerate()
            .filter(|(j, _)| !brush.contains(cluster, (j * stride) as u32));
        let means = [
            mean_of(inside, key.1.chans.len(), snippet_len),
            mean_of(outside.map(|(_, s)| s), nc, snippet_len),
        ];
        self.whatif = Some((key, slot, means, Arc::clone(brushed)));
    }

    /// The merge ghost's `[channel][sample]` mean, extracted once per
    /// (cluster, window, curation version) like any selected cluster.
    fn ensure_ghost<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        c: Option<ClusterId>,
        pre: u32,
        post: u32,
    ) {
        self.ghost_on = c.is_some();
        let Some(c) = c else { return };
        let g = self.ghost.get_or_insert_with(Default::default);
        (g.cfg, g.n_spikes) = (self.cfg, self.n_spikes);
        if g.shanks != self.shanks {
            g.shanks = self.shanks.clone();
            g.key = None;
        }
        g.ensure(session, &[c], pre, post);
    }

    /// Frozen y range for `mode`, computing it with `f` the first time (and
    /// after a mode change, a new all-spike generation, or reset).
    fn frozen_range(
        &mut self,
        mode: WaveformMode,
        nc: usize,
        generation: u64,
        f: impl FnOnce(&Self) -> (f32, f32),
    ) -> (f32, f32) {
        match self.frozen {
            Some((m, n, g, lo, hi)) if m == mode && n == nc && g == generation => (lo, hi),
            _ => {
                let (lo, hi) = f(self);
                self.frozen = Some((mode, nc, generation, lo, hi));
                (lo, hi)
            }
        }
    }
}

/// Per-channel peak amplitude across all clusters' means. Used to rank
/// channels for the multi-channel layout.
pub(crate) fn channel_peak_abs(means: &[Vec<Vec<f32>>], n_channels: usize) -> Vec<f32> {
    let mut peaks = vec![0.0f32; n_channels];
    for cluster_means in means {
        for (ch, mean) in cluster_means.iter().enumerate() {
            if ch >= peaks.len() {
                continue;
            }
            for &v in mean {
                let a = v.abs();
                if a > peaks[ch] {
                    peaks[ch] = a;
                }
            }
        }
    }
    peaks
}

/// Same channel ranking over the all-spike means.
fn all_channel_peak_abs(all: &AllResult, n_channels: usize) -> Vec<f32> {
    let mut peaks = vec![0.0f32; n_channels];
    for cluster in &all.clusters {
        for (ch, mean) in cluster.mean.iter().enumerate() {
            if ch >= peaks.len() {
                continue;
            }
            for &v in mean {
                let a = v.abs();
                if a > peaks[ch] {
                    peaks[ch] = a;
                }
            }
        }
    }
    peaks
}

// ---- Pure layout helpers -------------------------------------------------

/// phylib `get_closest_channels(.., n)`: the `n` channels nearest `peak`,
/// `peak` itself included (distance 0), on its shank (an empty or
/// mismatched `shanks` means one shank), sorted.
pub(crate) fn nearest_channels(
    peak: usize,
    geometry: &[[f32; 2]],
    shanks: &[u32],
    n: usize,
) -> Vec<usize> {
    let one_shank = shanks.len() != geometry.len();
    let d = |c: usize| {
        let (a, b) = (geometry[c], geometry[peak]);
        (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
    };
    let mut others: Vec<usize> = (0..geometry.len())
        .filter(|&c| c != peak && (one_shank || shanks[c] == shanks[peak]))
        .collect();
    others.sort_by(|&a, &b| d(a).total_cmp(&d(b))); // stable: ties by index
    others.truncate(n.saturating_sub(1));
    others.push(peak);
    others.sort_unstable();
    others
}

/// One channel set for the whole selection. Adding a comparison cluster must
/// not add another cluster's neighbours and silently expand a tetrode view.
fn display_channels(
    n_channels: usize,
    peak: usize,
    geometry: &[[f32; 2]],
    shanks: &[u32],
    limit: usize,
) -> Vec<usize> {
    if n_channels == 0 {
        return Vec::new();
    }
    let peak = peak.min(n_channels - 1);
    let limit = limit.clamp(1, n_channels);
    if geometry.len() == n_channels {
        return nearest_channels(peak, geometry, shanks, limit);
    }
    // Without positions there is no physical-neighbour inference to make.
    // Keep the primary peak, then channels in acquisition order, respecting
    // an explicit channel group if one was supplied.
    let mut channels = vec![peak];
    channels
        .extend((0..n_channels).filter(|&ch| {
            ch != peak && (shanks.len() != n_channels || shanks[ch] == shanks[peak])
        }));
    channels.truncate(limit);
    channels.sort_unstable();
    channels
}

/// Peak channel of a template (`n_samples × n_channels`, flat): argmax |v|.
fn template_peak(flat: &[f32], n_ch: usize) -> Option<usize> {
    let (ch, v) = flat
        .iter()
        .enumerate()
        .map(|(i, v)| (i % n_ch.max(1), v.abs()))
        .fold((0, 0.0f32), |b, c| if c.1 > b.1 { c } else { b });
    (v > 0.0).then_some(ch)
}

/// phy `_overlap_transform`: the `[start, end]` fraction of a box's width for
/// slot `slot` of `n` side-by-side clusters, with a gap of `width / SLOT_K`.
pub(crate) fn overlap_slot(slot: usize, n: usize) -> (f32, f32) {
    if n <= 1 {
        return (0.0, 1.0);
    }
    let w = 1.0 / (n as f32 + (n - 1) as f32 / SLOT_K);
    let a = slot as f32 * w * (1.0 + 1.0 / SLOT_K);
    (a, a + w)
}

/// `w` / `shift+w`: next mode, skipping `Templates` without templates.
pub(crate) fn next_mode(mode: WaveformMode, dir: i32, has_templates: bool) -> WaveformMode {
    use WaveformMode::*;
    const ORDER: [WaveformMode; 3] = [Waveforms, Mean, Templates];
    let mut i = ORDER.iter().position(|&m| m == mode).unwrap_or(0) as i32;
    loop {
        i = (i + dir).rem_euclid(3);
        if has_templates || ORDER[i as usize] != Templates {
            return ORDER[i as usize];
        }
    }
}

/// Consume one exact `key` press (ctrl = command), so nothing downstream
/// (the global keymap) sees it.
/// Pane-local keys (only called while the pane is hovered). Returns true
/// when `R` asked for a reset of the scaling.
///
/// `waveforms.mean` is deliberately handled separately (see
/// [`consume_mean_presses`]): the pane hover gate must not depend on which
/// widget happens to hold egui focus, only on real text input.
fn handle_keys(ctx: &egui::Context, p: &mut WaveformParams, has_templates: bool) -> bool {
    use crate::shortcuts::{Action, Scope, WaveformAction as W};
    const STEP: f32 = 1.1;
    let mut reset = false;
    let actions = crate::settings::consume(ctx, Scope::Waveforms);
    let has = |a| actions.contains(&Action::Waveform(a));
    if has(W::Previous) {
        p.mode = next_mode(p.mode, -1, has_templates);
    }
    if has(W::Next) {
        p.mode = next_mode(p.mode, 1, has_templates);
    }
    if has(W::Overlap) {
        p.overlap = !p.overlap;
    }
    if has(W::Labels) {
        p.show_labels = !p.show_labels;
    }
    let scale =
        |v: &mut f32, up: bool| *v = (*v * if up { STEP } else { 1.0 / STEP }).clamp(0.05, 50.0);
    for (amplitude, spread, up) in [
        (W::AmplitudeUp, W::SpreadUp, true),
        (W::AmplitudeDown, W::SpreadDown, false),
    ] {
        if has(amplitude) {
            scale(&mut p.amp_scale, up);
        }
        if has(spread) {
            scale(&mut p.probe_scale[1], up);
        }
    }
    for (box_width, spread, up) in [
        (W::BoxWider, W::SpreadWider, true),
        (W::BoxNarrower, W::SpreadNarrower, false),
    ] {
        if has(box_width) {
            scale(&mut p.box_scale[0], up);
        }
        if has(spread) {
            scale(&mut p.probe_scale[0], up);
        }
    }
    if has(W::Reset) {
        p.box_scale = [1.0; 2];
        p.probe_scale = [1.0; 2];
        p.amp_scale = 1.0;
        reset = true;
    }
    reset
}

/// phy `toggle_mean_waveforms`: mean-only <-> spikes with the mean on top.
/// `M` is all-spike semantics, so it always leaves the explicit sampled
/// preview and restores [`WaveformSource::AllSpikes`].
fn toggle_mean(p: &mut WaveformParams) {
    p.source = WaveformSource::AllSpikes;
    p.mode = if p.mode == WaveformMode::Mean {
        WaveformMode::Waveforms
    } else {
        WaveformMode::Mean
    };
}

/// True when pane-local keys may run: pointer over this pane (egui's layer
/// check protects panes behind windows), no modal/settings dialog/popup, and
/// no actual text editor focused. A focused button or table must *not* block
/// the hovered keys (phy's behaviour, and the reason the old broad
/// `egui_wants_keyboard_input` gate was wrong).
fn waveform_keys_allowed(
    hovered: bool,
    text_input: bool,
    dialog_or_modal: bool,
    popup_open: bool,
) -> bool {
    hovered && !text_input && !dialog_or_modal && !popup_open
}

/// Consume every plain (non-auto-repeat) press of the configured
/// `waveforms.mean` chord. Returns how many presses to apply this frame.
/// Using the keymap (rather than a hard-coded `M`) keeps remapping working.
fn consume_mean_presses(ctx: &egui::Context) -> usize {
    let map = crate::settings::shared(ctx).lock().unwrap().keymap.clone();
    let mut presses = 0usize;
    ctx.input_mut(|input| {
        input.events.retain(|event| {
            let egui::Event::Key {
                key,
                pressed: true,
                repeat: false,
                modifiers,
                ..
            } = event
            else {
                return true;
            };
            if map.matches("waveforms.mean", *key, *modifiers) {
                presses += 1;
                false
            } else {
                true
            }
        });
    });
    presses
}

/// How the Features link marks one channel box.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoxMark {
    /// `A` / `B` badge: the first / second channel of the link's set.
    pub badge: Option<char>,
    /// Member of the channel set (outlined).
    pub in_set: bool,
    /// One of the focused feature plot's channels (strong outline).
    pub highlighted: bool,
    /// Some channels are highlighted and this is not one of them.
    pub dimmed: bool,
}

pub(crate) fn box_mark(link: &FeatureLink, ch: u32) -> BoxMark {
    let highlighted = link.highlight.contains(&ch);
    BoxMark {
        badge: match link.set.iter().position(|&c| c == ch) {
            Some(0) => Some('A'),
            Some(1) => Some('B'),
            _ => None,
        },
        in_set: link.set.contains(&ch),
        highlighted,
        dimmed: !link.highlight.is_empty() && !highlighted,
    }
}

/// Toolbar hint: the channel set and the gestures that edit it.
/// What the Features overlays on the highlighted channels mean.
fn link_legend(link: &FeatureLink, pc_shapes: bool) -> String {
    let mut parts = vec!["outlined: the focused feature plot's channels (others dimmed)"];
    if !link.spikes.is_empty() {
        parts.push("thin white / black: the lassoed or k-means spikes");
    }
    if pc_shapes && !link.basis.is_empty() {
        parts.push("dashed: PC1 shape · dotted: PC2 shape");
    }
    parts.join("\n")
}

pub(crate) fn link_hint(set: &[u32]) -> String {
    let gestures = "Shift+click toggles · Ctrl+click A · Ctrl+right-click B";
    if set.is_empty() {
        return gestures.into();
    }
    let chans: Vec<String> = set.iter().map(u32::to_string).collect();
    format!("set ch {} · {gestures}", chans.join(" · "))
}

/// Per-channel mean of `snips` (`[sample * nc + channel]` each); zeros when
/// there are none.
fn mean_of<'a>(
    snips: impl Iterator<Item = &'a Vec<f32>>,
    nc: usize,
    snippet_len: usize,
) -> Vec<Vec<f32>> {
    let mut sum = vec![vec![0.0f64; snippet_len]; nc];
    let mut count = 0usize;
    for snip in snips {
        count += 1;
        for (t, channel_values) in snip.chunks_exact(nc.max(1)).enumerate().take(snippet_len) {
            for (ch, channel_sum) in sum.iter_mut().enumerate() {
                channel_sum[t] += channel_values[ch] as f64;
            }
        }
    }
    let count = count.max(1) as f64;
    sum.into_iter()
        .map(|row| row.into_iter().map(|v| (v / count) as f32).collect())
        .collect()
}

/// Per-sample standard deviation on channel `ch` across `snips`
/// (`[sample * nc + channel]` each). Returns zeros when fewer than 2 snippets
/// are present.
fn std_for_channel(
    snips: &[Vec<f32>],
    mean: &[f32],
    ch: usize,
    nc: usize,
    snippet_len: usize,
) -> Vec<f32> {
    let n = snips.len();
    if n < 2 || nc == 0 || ch >= nc {
        return vec![0.0; snippet_len];
    }
    let mut sum_sq = vec![0.0f64; snippet_len];
    for snip in snips {
        for (t, cv) in snip.chunks_exact(nc).enumerate().take(snippet_len) {
            let m = mean.get(t).copied().unwrap_or(0.0) as f64;
            let d = cv[ch] as f64 - m;
            sum_sq[t] += d * d;
        }
    }
    let denom = (n - 1) as f64;
    sum_sq
        .into_iter()
        .map(|v| (v / denom).sqrt() as f32)
        .collect()
}

/// Build a triangulated strip mesh for the `[mean - sd, mean + sd]` ribbon so
/// concave curves never self-intersect. Returns `None` when fewer than two
/// finite samples exist or all SDs are non-positive.
fn sd_ribbon_mesh(
    mean: &[f32],
    sd: &[f32],
    color: Color32,
    mut map: impl FnMut(usize, f32) -> Pos2,
) -> Option<egui::Mesh> {
    let n = mean.len().min(sd.len());
    if n < 2 {
        return None;
    }
    let mut mesh = egui::Mesh::default();
    let mut prev: Option<(u32, u32)> = None;
    let mut has_positive_sd = false;
    for t in 0..n {
        let m = mean[t];
        let s = sd[t];
        if !m.is_finite() || !s.is_finite() {
            prev = None;
            continue;
        }
        let s = s.max(0.0);
        if s > 0.0 {
            has_positive_sd = true;
        }
        let hi = map(t, m + s);
        let lo = map(t, m - s);
        if !hi.x.is_finite() || !hi.y.is_finite() || !lo.x.is_finite() || !lo.y.is_finite() {
            prev = None;
            continue;
        }
        let idx_hi = mesh.vertices.len() as u32;
        mesh.vertices.push(egui::epaint::Vertex {
            pos: hi,
            uv: egui::epaint::WHITE_UV,
            color,
        });
        let idx_lo = mesh.vertices.len() as u32;
        mesh.vertices.push(egui::epaint::Vertex {
            pos: lo,
            uv: egui::epaint::WHITE_UV,
            color,
        });
        if let Some((p_hi, p_lo)) = prev {
            mesh.indices
                .extend_from_slice(&[p_hi, p_lo, idx_hi, p_lo, idx_lo, idx_hi]);
        }
        prev = Some((idx_hi, idx_lo));
    }
    (has_positive_sd && !mesh.indices.is_empty()).then_some(mesh)
}

/// Compute per-cluster `(mean, in_range_count)` for spikes whose recording
/// time `spike.0 as f32 / sr` satisfies `tb.contains(t)`.
/// Strides evenly up to `max_spikes` per cluster, batch-prefetches windows,
/// and polls `cancel` periodically.
#[allow(clippy::too_many_arguments)]
fn compute_time_brush_means<P: DataProvider>(
    session: &Session<P>,
    clusters: &[ClusterId],
    pre: u32,
    post: u32,
    cfg: TracePreproc,
    shanks: &[u32],
    tb: TimeBrush,
    max_spikes: usize,
    cancel: &std::sync::atomic::AtomicBool,
) -> TimeBrushResult {
    use std::sync::atomic::Ordering;

    let sr = session.provider.sample_rate().max(1.0);
    let nc = session.provider.n_channels() as usize;
    let snippet_len = (pre + post + 1) as usize;
    let cap = max_spikes.max(1);
    let mut out = Vec::with_capacity(clusters.len());

    for &c in clusters {
        if cancel.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let times = session.spike_times(c);
        let in_range: Vec<SampleIndex> = times
            .iter()
            .copied()
            .filter(|t| tb.contains(t.0 as f32 / sr))
            .collect();
        let total_in_range = in_range.len();
        if total_in_range == 0 || nc == 0 || snippet_len < 3 {
            out.push((Vec::new(), 0));
            continue;
        }
        let take = total_in_range.min(cap);
        let chosen: Vec<SampleIndex> = (0..take)
            .map(|i| in_range[i * total_in_range / take])
            .collect();
        prefetch_snippets(&session.provider, chosen.iter().copied(), (pre, post), cfg);

        let mut sum = vec![vec![0.0f64; snippet_len]; nc];
        let mut extracted = 0usize;
        for (i, &t) in chosen.iter().enumerate() {
            if i % 64 == 0 && cancel.load(Ordering::Relaxed) {
                return Vec::new();
            }
            if let Some(mut s) = extract_snippet(&session.provider, t, pre, post, cfg, shanks) {
                subtract_median_baseline(&mut s, nc);
                extracted += 1;
                for (ti, cv) in s.chunks_exact(nc).enumerate().take(snippet_len) {
                    for (ch, ch_sum) in sum.iter_mut().enumerate() {
                        ch_sum[ti] += cv[ch] as f64;
                    }
                }
            }
        }
        if extracted == 0 {
            out.push((Vec::new(), 0));
        } else {
            let denom = extracted as f64;
            let mean = sum
                .into_iter()
                .map(|row| row.into_iter().map(|v| (v / denom) as f32).collect())
                .collect();
            out.push((mean, total_in_range));
        }
    }
    out
}

/// Density coverage (one byte per texel) as a white-alpha image. The pane
/// tints it with the slot colour, so one upload serves both themes and the
/// dim/fade overlays.
fn coverage_image(alpha: &[u8]) -> egui::ColorImage {
    let pixels = alpha
        .iter()
        .map(|&a| Color32::from_white_alpha(a))
        .collect();
    egui::ColorImage::new(waveform_all::RASTER_SIZE, pixels)
}

// ---- Drawing -----------------------------------------------------------

/// Multi-cluster waveform view. Shows all selected clusters on one shared
/// channel set (four channels by default), at their probe positions or in a
/// simple grid when no geometry is available. Caches the extracted
/// snippets so cluster-switching stalls happen at most once per change.
/// Clicks on a channel box queue a [`ViewAction::Channel`]: Shift+click
/// toggles it in the Features channel set, Ctrl+click / Ctrl+right-click set
/// channel A / B. `link` is the Features pane's cross-talk state (see
/// [`FeatureLink`]): it marks the set, dims all but the focused plot's
/// channels, and adds the linked spikes and PC shapes.
///
/// This compatibility entry point has no background-job context, so the
/// pane can only show the sampled preview. App/layout integration should
/// call [`waveform_view_with_jobs`].
#[allow(clippy::too_many_arguments)]
pub fn waveform_view<P: DataProvider>(
    ui: &mut Ui,
    session: &Session<P>,
    selection: &[ClusterId],
    geometry: &[[f32; 2]],
    shanks: &[u32],
    cache: &mut WaveformCache,
    params: &mut WaveformParams,
    link: &FeatureLink,
    brushes: &crate::brush::Brushes,
    actions: &mut Vec<ViewAction>,
) {
    waveform_view_impl(
        ui, session, selection, geometry, shanks, cache, params, link, brushes, None, actions,
    );
}

/// Waveform pane with the app's shared job context. All-spike extraction
/// runs on a cancellable worker and never touches the UI thread.
#[allow(clippy::too_many_arguments)]
pub fn waveform_view_with_jobs<P: DataProvider>(
    ui: &mut Ui,
    session: &Session<P>,
    selection: &[ClusterId],
    geometry: &[[f32; 2]],
    shanks: &[u32],
    cache: &mut WaveformCache,
    params: &mut WaveformParams,
    link: &FeatureLink,
    brushes: &crate::brush::Brushes,
    jobs: &JobCtx<Session<P>>,
    actions: &mut Vec<ViewAction>,
) {
    waveform_view_impl(
        ui,
        session,
        selection,
        geometry,
        shanks,
        cache,
        params,
        link,
        brushes,
        Some(jobs),
        actions,
    );
}

#[allow(clippy::too_many_arguments)]
fn waveform_view_impl<P: DataProvider>(
    ui: &mut Ui,
    session: &Session<P>,
    selection: &[ClusterId],
    geometry: &[[f32; 2]],
    shanks: &[u32],
    cache: &mut WaveformCache,
    params: &mut WaveformParams,
    link: &FeatureLink,
    brushes: &crate::brush::Brushes,
    jobs: Option<&JobCtx<Session<P>>>,
    actions: &mut Vec<ViewAction>,
) {
    if selection.is_empty() {
        cache.clear_all();
        cache.versions = None;
        cache.brushed = None;
        cache.brushed_memo.cancel();
        cache.time_brush.cancel();
        cache.time_brush_ready = false;
        ui.label("no selection");
        return;
    }

    let sr = session.provider.sample_rate().max(1.0);
    let (pre, post) = waveform_window(&session.provider);
    let stored = session.provider.stored_snippet_window().is_some();
    let snippet_len = (pre + post + 1) as usize;
    let nc = session.provider.n_channels() as usize;
    if nc == 0 || snippet_len < 3 {
        cache.clear_all();
        cache.brushed = None;
        cache.brushed_memo.cancel();
        cache.time_brush.cancel();
        cache.time_brush_ready = false;
        ui.label("no channels");
        return;
    }

    // A result for another unit (or an older curation version) must not keep
    // claiming readiness, even while the explicit sampled preview is active.
    if !cache.all_scope_matches(selection, session.version()) {
        cache.clear_all();
    }

    // Pane-local keys are consumed before anything downstream can see them.
    // Only a real text editor, a modal/settings dialog, an open popup or
    // another pane owning the pointer suppresses them; a focused button or
    // table must not (the old `egui_wants_keyboard_input` gate did).
    let model = session.provider.generative();
    let has_templates = model.is_some() || session.has_template_waveforms();
    let hovered = ui.rect_contains_pointer(ui.max_rect());
    let keys_allowed = waveform_keys_allowed(
        hovered,
        crate::settings::text_input_active(ui.ctx()),
        crate::settings::blocked(ui.ctx()),
        egui::Popup::is_any_open(ui.ctx()),
    );
    if hovered && !crate::settings::blocked(ui.ctx()) {
        let pinch = ui.input(|i| i.zoom_delta());
        if pinch != 1.0 {
            // egui reports Ctrl+wheel as a zoom gesture.
            params.box_scale[1] = (params.box_scale[1] * pinch).clamp(0.05, 50.0);
        }
    }
    if keys_allowed {
        // `M` is consumed via the configured chord, once per plain press,
        // even while an unrelated button/table has focus. Then the remaining
        // pane keys go through the normal settings consumer.
        let presses = consume_mean_presses(ui.ctx());
        for _ in 0..presses {
            toggle_mean(params);
            cache.frozen = None;
        }
        if handle_keys(ui.ctx(), params, has_templates) {
            cache.frozen = None;
        }
    }
    if let Some(model) = model {
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut params.mode, WaveformMode::Waveforms, "spikes + mean");
            ui.selectable_value(&mut params.mode, WaveformMode::Mean, "mean");
            ui.selectable_value(
                &mut params.mode,
                WaveformMode::Templates,
                "Sub-templates (µV)",
            );
            if params.mode != WaveformMode::Templates {
                ui.checkbox(&mut cache.overlay_versions, "Overlay sub-templates")
                    .on_hover_text("Unit-amplitude, zero-shift model waveforms in µV");
            }
        });
        if params.mode == WaveformMode::Templates || cache.overlay_versions {
            if cache
                .versions
                .as_ref()
                .is_none_or(|v| v.selection != selection || v.version != session.version())
            {
                let cmr = cache
                    .cfg
                    .has_cmr()
                    .then(|| GroupedCmr::new(nc, &cache.shanks));
                cache.versions = Some(Box::new(VersionCache::new(session, selection, cmr, jobs)));
                cache.frozen = None;
            }
            if let Some(v) = &mut cache.versions {
                if v.controls(ui, model) {
                    cache.frozen = None;
                }
            }
        } else if cache.versions.take().is_some() {
            cache.frozen = None;
        }
    }
    let mode = if params.mode == WaveformMode::Templates && !has_templates {
        WaveformMode::Waveforms
    } else {
        params.mode
    };

    cache.set_n_spikes(params.n_spikes);
    cache.ensure(session, selection, pre, post);
    let geometry_available = geometry.len() == nc;
    params.max_channels = params.max_channels.clamp(1, nc);
    let fit_peak = cache
        .versions
        .iter()
        .flat_map(|v| &v.curves)
        .filter(|v| v.visible)
        .min_by_key(|v| (v.slot, std::cmp::Reverse(v.count)))
        .and_then(|v| v.peak);
    let peak = cache
        .templates
        .first()
        .and_then(|t| t.first())
        .and_then(|&(tid, _)| session.template_waveform(tid))
        .and_then(|w| template_peak(w, session.template_shape().2))
        .filter(|&ch| ch < nc)
        .or(fit_peak)
        .or_else(|| cache.peak_channel(0))
        .unwrap_or(0);
    let chans = display_channels(nc, peak, geometry, shanks, params.max_channels);
    // Spike brush: the split what-if's inside part, or diagnostic spikes
    // of every selected cluster drawn as ink.
    // Only a brush of this curation version: its indices are bucket
    // positions (`Brushes::sync` drops older ones at the start of a frame).
    let current = brushes.synced.is_none_or(|v| v == session.version());
    let brush = brushes
        .spikes
        .as_ref()
        .filter(|b| b.version == session.version());
    let is_highlight_brush = brush.is_some_and(|b| b.source.is_diagnostic());
    cache.update_linked(session, link, pre, post, is_highlight_brush);
    let whatif = if is_highlight_brush {
        None
    } else {
        crate::isi_view::split_target(brushes, selection, |c| session.spike_times(c).len())
            .filter(|_| brush.is_some())
    };
    let target = brush
        .filter(|_| mode != WaveformMode::Templates && (is_highlight_brush || whatif.is_some()))
        .map(|b| (b, whatif.as_ref().map(|(c, _)| *c)));
    let brushed_key = cache.ensure_brushed(session, jobs, target, selection, &chans, (pre, post));
    if let (None, Some(key)) = (jobs, &brushed_key) {
        cache
            .brushed_retries
            .ready(key, Instant::now(), Some(ui.ctx()));
    }
    // The spike hovered in Features / Amplitudes / ..., when it is one of
    // the selected clusters' (bold accent).
    let hovered = brushes
        .hover
        .filter(|h| current && selection.contains(&h.cluster))
        .map(|h| (h.cluster, h.local));
    cache.ensure_hovered(session, hovered, pre, post);
    match (brush, &whatif, brushed_key) {
        (Some(b), Some((c, _)), Some(key)) => {
            let slot = selection.iter().position(|x| x == c).unwrap_or(0);
            cache.ensure_whatif(session, b, *c, slot, nc, key);
        }
        _ => cache.whatif = None,
    }
    let ghost = match brushes.ghost {
        Some(crate::brush::Ghost::Merge(g)) if !selection.contains(&g) => Some(g),
        _ => None,
    };
    cache.ensure_ghost(session, ghost, pre, post);

    // All-spike extraction starts only once the shared channel set is known,
    // so comparisons keep one four-channel layout. The worker is keyed
    // independently of the legacy sample cache used by Probe/Trace.
    let fits_only = model.is_some() && mode == WaveformMode::Templates;
    let all_source = !fits_only && params.source == WaveformSource::AllSpikes;
    if all_source {
        if let Some(jobs) = jobs {
            cache.ensure_all(session, jobs, selection, pre, post, &chans);
            if cache.prepare_textures(ui.ctx(), &chans) {
                // Spread the remaining density uploads over later frames
                // instead of blocking this one.
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(16));
            }
            if cache.all.is_loading() {
                // Progress is atomic; wake the pane even if the worker is
                // between repaint throttles.
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(100));
            }
        } else {
            cache.all.cancel();
        }
    } else {
        cache.all.cancel();
    }
    if mode != WaveformMode::Templates {
        if let (Some(tb), Some(jobs)) = (brushes.time, jobs) {
            cache.ensure_time_brush(session, jobs, selection, &chans, pre, post, tb);
        } else {
            cache.time_brush.cancel();
            cache.time_brush_ready = false;
        }
    } else {
        cache.time_brush.cancel();
        cache.time_brush_ready = false;
    }

    let theme = Theme::from_ui(ui);
    let hp = if cache.cfg.hp().is_some() {
        "filtered"
    } else {
        "raw"
    };
    let ms = pre as f32 / sr * 1000.0;
    let window = if stored || model.is_some() {
        let after = post as f32 / sr * 1000.0;
        format!("−{ms:.2}/+{after:.2} ms")
    } else {
        format!("±{ms:.1} ms")
    };
    let head = format!(
        "{} ch · {window}{}",
        chans.len(),
        if geometry_available {
            ""
        } else {
            " · no probe geometry"
        }
    );
    // V1: one-row bar. `overlap` (phy `o`) checked (default) superimposes
    // every cluster in the cell; unchecked is phy's side-by-side slots.
    let compact = ui.available_width() < 300.0;
    let (mut overlap, mut pc_shapes) = (params.overlap, params.pc_shapes);
    let reset_frozen = std::cell::Cell::new(false);
    crate::views::param_bar(
        ui,
        &head,
        |ui| {
            let mut sampled = params.source == WaveformSource::Sampled;
            if ui
                .checkbox(&mut sampled, "sample")
                .on_hover_text(
                    "Fast preview from n_spikes per cluster. Off (default) uses every \
                     spike; M always restores all spikes.",
                )
                .changed()
            {
                params.source = if sampled {
                    WaveformSource::Sampled
                } else {
                    WaveformSource::AllSpikes
                };
                reset_frozen.set(true);
            }
            if sampled {
                ui.add(
                    egui::DragValue::new(&mut params.n_spikes)
                        .range(1..=2000)
                        .speed(1.0)
                        .suffix(" spikes"),
                )
                .on_hover_text(
                    "sampled preview only (phy n_spikes_waveforms); the all-spike mean is unaffected",
                );
            }
            if !compact {
                ui.checkbox(&mut params.overlap, "overlap")
                    .on_hover_text(format!(
                        "{}: superimpose the selected clusters (off = side-by-side slots)",
                        crate::settings::hint(ui.ctx(), "waveforms.overlap")
                    ));
                ui.checkbox(&mut params.pc_shapes, "PC shapes")
                    .on_hover_text(
                        "dashed PC1 / dotted PC2 temporal shape of the focused Features plot's channels",
                    );
            }
        },
        |ui| {
            if stored {
                ui.weak("source: stored snippets");
            } else {
                ui.weak(format!("source: {hp} (follows the trace pane)"));
            }
            if compact {
                ui.checkbox(&mut overlap, "overlap");
                ui.checkbox(&mut pc_shapes, "PC shapes");
            }
            if ui
                .add(
                    egui::DragValue::new(&mut params.max_channels)
                        .range(1..=nc)
                        .suffix(" channels"),
                )
                .on_hover_text("Total channels for all selected clusters; default 4 for a tetrode")
                .changed()
            {
                reset_frozen.set(true);
            }
            ui.selectable_value(&mut params.mode, WaveformMode::Waveforms, "spikes + mean");
            ui.selectable_value(&mut params.mode, WaveformMode::Mean, "mean");
            if has_templates {
                ui.selectable_value(&mut params.mode, WaveformMode::Templates, "templates");
            }
            ui.checkbox(&mut params.show_labels, "channel labels")
                .on_hover_text(crate::settings::hint(ui.ctx(), "waveforms.labels"));
            ui.checkbox(&mut params.show_sd, "± SD").on_hover_text(
                "In Mean mode, draw a translucent ±1 SD ribbon behind each cluster's mean",
            );
        },
    );
    if compact {
        params.overlap = overlap;
        params.pc_shapes = pc_shapes;
    }
    if reset_frozen.get() {
        cache.frozen = None;
    }
    if fits_only {
        ui.weak("Unit-amplitude fits · zero shift · counts include segment-edge events");
    } else if all_source {
        let all = cache.all_current();
        let progress = cache.all_progress();
        let elapsed = cache
            .all
            .started()
            .map_or(0.0, |start| start.elapsed().as_secs_f32());
        if let Some(all) = all.filter(|all| !all.raster_complete) {
            if mode == WaveformMode::Waveforms {
                crate::profile::view_pending();
            }
            // Pass 1 landed: show the exact full-set mean while pass 2 paints
            // the density images. This is progress, not a sampled fallback.
            let mut line = match mode {
                WaveformMode::Mean => format!(
                    "mean of all {}/{} valid spikes · rasterizing every spike {}/{}",
                    all.valid,
                    all.total,
                    progress.map_or(all.valid, |p| p.raster_done),
                    progress.map_or(all.total, |p| p.raster_total),
                ),
                _ => format!(
                    "all-spike mean ready ({}/{} valid) · rasterizing every spike {}/{}",
                    all.valid,
                    all.total,
                    progress.map_or(all.valid, |p| p.raster_done),
                    progress.map_or(all.total, |p| p.raster_total),
                ),
            };
            if all.invalid > 0 {
                line.push_str(&format!(" · {} missing/edge", all.invalid));
            }
            line.push_str(&format!(" · {elapsed:.1}s"));
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak(line);
            });
        } else if let Some(all) = all {
            let mut line = match mode {
                WaveformMode::Mean => {
                    format!("mean of all {}/{} valid spikes", all.valid, all.total)
                }
                WaveformMode::Waveforms => format!("all spikes: {}/{} valid", all.valid, all.total),
                WaveformMode::Templates => {
                    format!("templates · {}/{} valid raw spikes", all.valid, all.total)
                }
            };
            if all.invalid > 0 {
                line.push_str(&format!(
                    " · {} missing/edge ({} edge, {} unavailable/invalid)",
                    all.invalid, all.out_of_range, all.missing
                ));
            }
            if all.raster_failed > 0 {
                line.push_str(&format!(
                    " · ERROR: {} valid spikes could not be rasterized (no sample substituted)",
                    all.raster_failed
                ));
            } else if mode == WaveformMode::Waveforms {
                if cache.texture_uploads_pending(all, &chans) {
                    crate::profile::view_pending();
                    line.push_str(" · uploading all-spike images");
                } else {
                    line.push_str(&format!(" · drawing all {}", all.drawn));
                }
            }
            if all.incomplete {
                if all.unavailable > 0 {
                    line.push_str(&format!(
                        " · retrying {} spikes whose trace was still fetching",
                        all.unavailable
                    ));
                } else {
                    line.push_str(" · retrying missing trace bytes");
                }
            }
            let status = if all.raster_failed > 0 {
                ui.colored_label(ui.visuals().warn_fg_color, line)
            } else {
                ui.weak(line)
            };
            status.on_hover_text(format!(
                "Full-set extraction and rendering: {:.1}s",
                all.elapsed_ms as f32 / 1000.0
            ));
        } else if let Some(progress) = progress {
            crate::profile::view_pending();
            ui.horizontal(|ui| {
                ui.spinner();
                if progress.stage == waveform_all::STAGE_RASTER {
                    ui.weak(format!(
                        "rasterizing every spike {}/{} · {} valid · sampled preview · {elapsed:.1}s",
                        progress.raster_done, progress.raster_total, progress.valid,
                    ));
                } else {
                    ui.weak(format!(
                        "loading all spikes {}/{} · {} valid · {} missing/edge · preview ≤{} sampled · {elapsed:.1}s",
                        progress.done,
                        progress.total,
                        progress.valid,
                        progress.invalid,
                        params.n_spikes,
                    ));
                }
            });
        } else if jobs.is_none() {
            ui.weak("all-spike extraction needs a background job context");
        }
    } else {
        ui.weak(format!(
            "sampled preview: ≤{} spikes per cluster · {} uses all spikes",
            params.n_spikes,
            crate::settings::hint(ui.ctx(), "waveforms.mean")
        ));
    }
    ui.add(egui::Label::new(egui::RichText::new(link_hint(&link.set)).small().weak()).truncate())
        .on_hover_text(link_legend(link, params.pc_shapes));
    if mode == WaveformMode::Templates && is_highlight_brush {
        ui.weak("Switch to spikes + mean or mean to see brushed spikes.");
    }
    if mode != WaveformMode::Templates {
        if let Some(tb) = brushes.time {
            if let Some(res) = cache.time_brush_current() {
                let total: usize = res.iter().map(|(_, n)| *n).sum();
                ui.weak(format!(
                    "dashed = {:.1}–{:.1} s ({total} spikes)",
                    tb.start, tb.end
                ));
            } else if cache.time_brush.pending() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.weak(format!(
                        "dashed = {:.1}–{:.1} s (loading…)",
                        tb.start, tb.end
                    ));
                });
            } else {
                ui.weak(format!("dashed = {:.1}–{:.1} s", tb.start, tb.end));
            }
        }
    }
    // V6.2 legend: swatch, cluster id and honest spike counts per slot.
    ui.horizontal_wrapped(|ui| {
        for (slot, c) in selection.iter().enumerate() {
            let (r, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), Sense::hover());
            ui.painter()
                .rect_filled(r, 2.0, plot_colour(slot, theme.dark));
            let all_now = all_source.then(|| cache.all_current()).flatten();
            let raster_complete = all_now.is_some_and(|all| all.raster_complete);
            let counts = all_now.and_then(|all| all.cluster(slot));
            let (text, detail) = match counts {
                Some(counts) if raster_complete && counts.drawn < counts.valid => (
                    format!(
                        "c{c} {}/{} · drawn {}",
                        counts.valid, counts.total, counts.drawn
                    ),
                    format!(
                        "total {} · valid {} · edge {} · missing {} · drawn {}",
                        counts.total,
                        counts.valid,
                        counts.out_of_range,
                        counts.missing,
                        counts.drawn
                    ),
                ),
                Some(counts) => (
                    format!("c{c} {}/{} spk", counts.valid, counts.total),
                    format!(
                        "total {} · valid {} · edge {} · missing {} · drawn {}",
                        counts.total,
                        counts.valid,
                        counts.out_of_range,
                        counts.missing,
                        counts.drawn
                    ),
                ),
                None => (format!("c{c}"), String::new()),
            };
            let label = ui.label(egui::RichText::new(text).size(TICK_PX));
            if !detail.is_empty() {
                label.on_hover_text(detail);
            }
        }
    });

    let mut ctx = Ctx {
        session,
        selection,
        cache,
        theme: &theme,
        params,
        link,
        accent: ui.visuals().hyperlink_color,
        mode,
        nc,
        pre,
        // Classical templates need not have the raw snippet's sample count.
        snippet_len: if mode == WaveformMode::Templates && session.provider.generative().is_none() {
            session.template_shape().1
        } else {
            snippet_len
        },
        sr,
    };
    let fallback;
    let positions = if geometry_available {
        geometry
    } else {
        let mut positions = vec![[0.0, 0.0]; nc];
        for (slot, &ch) in chans.iter().enumerate() {
            positions[ch] = [(slot % 2) as f32 * 32.0, (slot / 2) as f32 * 20.0];
        }
        fallback = positions;
        &fallback
    };
    if let Some(edit) = ctx.probe_layout(ui, positions, &chans) {
        actions.push(ViewAction::Channel(edit));
    }
}

/// Everything the drawing helpers read.
struct Ctx<'a, P: DataProvider> {
    session: &'a Session<P>,
    selection: &'a [ClusterId],
    cache: &'a mut WaveformCache,
    theme: &'a Theme,
    params: &'a WaveformParams,
    link: &'a FeatureLink,
    /// PC shape colour (`hyperlink_color`).
    accent: Color32,
    mode: WaveformMode,
    nc: usize,
    pre: u32,
    snippet_len: usize,
    sr: f32,
}

impl<P: DataProvider> Ctx<'_, P> {
    /// Signed `(lo, hi)` range for the mode, frozen on first use.
    fn range(&mut self, chans: &[usize]) -> (f32, f32) {
        let (mode, nc, snippet_len, session) = (self.mode, self.nc, self.snippet_len, self.session);
        let all_source = self.params.source == WaveformSource::AllSpikes;
        let generation = if all_source {
            self.cache
                .all_current()
                .map_or(0, |result| result.generation)
        } else {
            0
        };
        self.cache.frozen_range(mode, nc, generation, |cache| {
            let mut range = if mode == WaveformMode::Templates {
                (0.0, 0.0)
            } else {
                let snips = mode == WaveformMode::Waveforms;
                match cache.all_current().filter(|_| all_source) {
                    Some(all) => all_signed_range(all, chans, snips),
                    None => signed_range(cache, chans, nc, snippet_len, snips),
                }
            };
            if let Some(versions) = &cache.versions {
                let (mut lo, mut hi) = (0.0f32, 0.0f32);
                for curve in versions.curves.iter().filter(|v| v.visible) {
                    if let Ok(samples) = &curve.samples {
                        for row in samples.chunks_exact(nc) {
                            for &ch in chans {
                                lo = lo.min(row[ch]);
                                hi = hi.max(row[ch]);
                            }
                        }
                    }
                }
                let fit = pad_range(lo, hi, 0.08);
                range = (range.0.min(fit.0), range.1.max(fit.1));
            } else if mode == WaveformMode::Templates {
                let (_, ns, nch) = session.template_shape();
                let (mut lo, mut hi) = (0.0f32, 0.0f32);
                for &(tid, _) in cache.templates.iter().flatten() {
                    let w = session.template_waveform(tid).unwrap_or(&[]);
                    for row in w.chunks_exact(nch.max(1)).take(ns) {
                        for &ch in chans {
                            let v = row.get(ch).copied().unwrap_or(0.0);
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                    }
                }
                range = pad_range(lo, hi, 0.08);
            }
            range
        })
    }

    /// Returns the channel edit a click on a box asks for.
    fn probe_layout(
        &mut self,
        ui: &mut Ui,
        geometry: &[[f32; 2]],
        chans: &[usize],
    ) -> Option<ChannelEdit> {
        let theme = self.theme;
        let peaks = if self.params.source == WaveformSource::AllSpikes {
            self.cache
                .all_current()
                .map(|all| all_channel_peak_abs(all, self.nc))
                .unwrap_or_else(|| channel_peak_abs(&self.cache.means, self.nc))
        } else {
            channel_peak_abs(&self.cache.means, self.nc)
        };
        if self.cache.versions.is_none()
            && self.mode != WaveformMode::Templates
            && chans.iter().all(|&c| peaks[c] <= 0.0)
        {
            ui.label("no waveforms in range — try expanding the selection");
            return None;
        }
        let p = self.params;

        // Bounding box of the selected channel positions.
        let (mut x_min, mut x_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut y_min, mut y_max) = (f32::INFINITY, f32::NEG_INFINITY);
        for &ch in chans {
            let g = geometry[ch];
            x_min = x_min.min(g[0]);
            x_max = x_max.max(g[0]);
            y_min = y_min.min(g[1]);
            y_max = y_max.max(g[1]);
        }
        let x_span = (x_max - x_min).max(1.0);
        let y_span = (y_max - y_min).max(1.0);

        // Signed amplitude range over the picked channels, so spikes use the
        // whole cell instead of a symmetric ±max.
        let (lo, hi) = self.range(chans);

        let (rect, resp) = alloc_plot(ui, egui::vec2(120.0, 220.0), Sense::click());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme.plot_bg);

        // Per-subplot box size: divide the panel into a grid sized to the
        // probe's aspect ratio while keeping each subplot at least 60×40px.
        // 8 px margins; a 30 px strip at the bottom holds the scale bar.
        let panel_w = rect.width() - 16.0;
        let panel_h = rect.height() - 38.0;
        // Sub-rect width/height proportional to the spacing between picked
        // channels — roughly half the smallest x-gap and y-gap.
        let (mut min_dx, mut min_dy) = (x_span, y_span);
        for (i, &a) in chans.iter().enumerate() {
            for &b in &chans[i + 1..] {
                let dx = (geometry[a][0] - geometry[b][0]).abs();
                let dy = (geometry[a][1] - geometry[b][1]).abs();
                if dx > 0.5 && dx < min_dx {
                    min_dx = dx;
                }
                if dy > 0.5 && dy < min_dy {
                    min_dy = dy;
                }
            }
        }
        let sub_w = ((min_dx / x_span) * panel_w).max(60.0).min(panel_w * 0.45) * p.box_scale[0];
        let sub_h = ((min_dy / y_span) * panel_h).clamp(40.0, panel_h * 0.45) * p.box_scale[1];

        let scale_x = (panel_w - sub_w).max(1.0) / x_span * p.probe_scale[0];
        let scale_y = (panel_h - sub_h).max(1.0) / y_span * p.probe_scale[1];
        let centre = Pos2::new(rect.center().x, rect.top() + 8.0 + panel_h * 0.5);
        let (x_mid, y_mid) = ((x_min + x_max) * 0.5, (y_min + y_max) * 0.5);

        let mut boxes: Vec<(usize, egui::Rect)> = Vec::with_capacity(chans.len());
        let present: Vec<usize> = (0..self.selection.len()).collect();
        let full = painter;
        let mut tiles = rect;
        tiles.max.y -= 30.0;
        let painter = full.with_clip_rect(tiles);
        for &ch in chans {
            let g = geometry[ch];
            // y is flipped (probes have y increasing upward; egui downward).
            let c = Pos2::new(
                centre.x + (g[0] - x_mid) * scale_x,
                centre.y - (g[1] - y_mid) * scale_y,
            );
            let sub = egui::Rect::from_center_size(c, egui::vec2(sub_w, sub_h));
            boxes.push((ch, sub.intersect(tiles)));
            ui.interact(
                sub.intersect(tiles),
                ui.id().with(("waveform-channel", ch)),
                Sense::hover(),
            )
            .widget_info(|| {
                egui::WidgetInfo::labeled(
                    egui::WidgetType::Other,
                    true,
                    format!("waveform channel {ch}"),
                )
            });
            painter.rect_filled(sub, 0.0, theme.panel);
            painter.rect_stroke(
                sub,
                0.0,
                Stroke::new(0.5_f32, grid_colour(theme)),
                egui::StrokeKind::Inside,
            );
            let mark = box_mark(self.link, ch as u32);
            self.draw_box(&painter, sub, ch, &present, p.overlap, (lo, hi), 1.5, mark);
            if p.show_labels {
                // Corner chip over a translucent backing, clear of the traces;
                // weak when another channel is focused.
                let col = if mark.dimmed {
                    theme.caption.gamma_multiply(0.5)
                } else {
                    theme.caption
                };
                let g = painter.layout_no_wrap(
                    format!("ch{ch}"),
                    egui::FontId::proportional(TICK_PX),
                    col,
                );
                let chip =
                    egui::Rect::from_min_size(sub.left_top(), g.size() + egui::vec2(6.0, 2.0));
                let reserve = if mark.badge.is_some() { 18.0 } else { 0.0 };
                if chip.right() + reserve <= sub.right()
                    && sub.contains_rect(chip)
                    && painter.clip_rect().contains_rect(chip)
                {
                    painter.rect_filled(chip, 2.0, theme.panel.gamma_multiply(0.85));
                    painter.galley(chip.min + egui::vec2(3.0, 1.0), g, col);
                }
            }
            self.draw_link_frame(&painter, sub, mark, ui.visuals().selection);
        }

        // One shared scale bar for every tile (same x and y scale).
        let tile_y_scale = sub_h / (hi - lo) * p.amp_scale;
        let slot_w = if p.overlap {
            1.0
        } else {
            overlap_slot(0, present.len()).1
        };
        let span_ms = (self.snippet_len as f32 - 1.0).max(1.0) * 1000.0 / self.sr;
        scale_bar(
            &full,
            rect.left_bottom() + egui::vec2(8.0, -6.0),
            sub_w * slot_w / span_ms,
            tile_y_scale,
            self.session.provider.generative().is_some(),
            theme,
        );

        // Shift+click toggles a box in the Features channel set; Ctrl+click /
        // Ctrl+right-click set its first / second channel (phy `select_channel`).
        let (left, right) = (
            resp.clicked_by(egui::PointerButton::Primary),
            resp.clicked_by(egui::PointerButton::Secondary),
        );
        let m = ui.input(|i| i.modifiers);
        let edit: fn(u32) -> ChannelEdit = if m.command && right {
            ChannelEdit::SetB
        } else if m.command && left {
            ChannelEdit::SetA
        } else if m.shift && left {
            ChannelEdit::Toggle
        } else {
            return None;
        };
        let pos = resp.interact_pointer_pos()?;
        let (ch, _) = boxes.iter().find(|(_, r)| r.contains(pos))?;
        Some(edit(*ch as u32))
    }

    /// Outlines and A/B badge for a box's role in the Features link.
    fn draw_link_frame(
        &self,
        painter: &egui::Painter,
        sub: egui::Rect,
        mark: BoxMark,
        sel: egui::style::Selection,
    ) {
        use egui::StrokeKind::Inside;
        if mark.in_set {
            painter.rect_stroke(sub, 0.0, Stroke::new(1.5_f32, sel.bg_fill), Inside);
        }
        if mark.highlighted {
            painter.rect_stroke(sub, 0.0, Stroke::new(2.0_f32, self.theme.text), Inside);
        }
        if let Some(letter) = mark
            .badge
            .filter(|_| sub.width() >= 18.0 && sub.height() >= 18.0)
        {
            let badge = egui::Rect::from_min_size(
                sub.right_top() + egui::vec2(-15.0, 3.0),
                egui::vec2(12.0, 12.0),
            );
            if !painter.clip_rect().contains_rect(badge) {
                return;
            }
            painter.rect_filled(badge, 2.0, sel.bg_fill);
            painter.text(
                badge.center(),
                egui::Align2::CENTER_CENTER,
                letter,
                egui::FontId::proportional(TICK_PX),
                sel.stroke.color,
            );
        }
    }

    /// One channel box: baseline, 1 ms ticks, then the clusters in `present`
    /// (selection slots) — superimposed if `overlap`, else side by side. Spike clouds come
    /// first, means on top.
    #[allow(clippy::too_many_arguments)]
    fn draw_box(
        &self,
        painter: &egui::Painter,
        sub: egui::Rect,
        ch: usize,
        present: &[usize],
        overlap: bool,
        (lo, hi): (f32, f32),
        mean_width: f32,
        mark: BoxMark,
    ) {
        let theme = self.theme;
        // Cluster curves fade when another channel is the focused plot's.
        let fade = if mark.dimmed { 0.4 } else { 1.0 };
        let painter = painter.with_clip_rect(sub);
        let y_unit = sub.height() / (hi - lo);
        let base = sub.bottom() + lo * y_unit;
        let y_scale = y_unit * self.params.amp_scale;
        painter.line_segment(
            [Pos2::new(sub.left(), base), Pos2::new(sub.right(), base)],
            Stroke::new(0.5_f32, grid_colour(theme)),
        );
        let n = present.len();
        let span = |k: usize| {
            if overlap {
                (0.0, 1.0)
            } else {
                overlap_slot(k, n)
            }
        };
        let map = |k: usize, frac: f32, v: f32| {
            let (a, b) = span(k);
            let w = sub.width();
            Pos2::new(sub.left() + w * (a + (b - a) * frac), base - v * y_scale)
        };

        // 1 ms ticks along the baseline of every slot.
        let pre = self.pre;
        let per_ms = self.sr * 0.001;
        let last = (self.snippet_len as f32 - 1.0).max(1.0);
        for k in 0..n.max(1) {
            let mut ms = -((pre as f32 / per_ms).floor());
            while pre as f32 + ms * per_ms <= last {
                let x = map(k, (pre as f32 + ms * per_ms) / last, 0.0).x;
                painter.line_segment(
                    [Pos2::new(x, sub.bottom()), Pos2::new(x, sub.bottom() - 3.0)],
                    Stroke::new(0.75_f32, grid_colour(theme)),
                );
                ms += 1.0;
            }
        }

        let alpha = if theme.dark { 55 } else { 45 };
        let cache = &*self.cache;
        let all = (self.params.source == WaveformSource::AllSpikes)
            .then(|| cache.all_current())
            .flatten();
        // Once the full-set mean exists, show that exact mean while the
        // complete cloud is rasterized/uploaded, never a capped substitute.
        let all_raster = all.filter(|all| all.raster_complete);
        let draw_versions = || {
            let Some(versions) = &cache.versions else {
                return;
            };
            for curve in versions.curves.iter().filter(|v| v.visible) {
                let Ok(samples) = &curve.samples else {
                    continue;
                };
                let pts = samples
                    .chunks_exact(self.nc)
                    .enumerate()
                    .map(|(t, row)| map(curve.slot, t as f32 / last, row[ch]))
                    .collect();
                let colour = version_colour(curve.idx).gamma_multiply(fade);
                painter.add(egui::Shape::line(pts, Stroke::new(mean_width, colour)));
            }
        };
        if self.mode == WaveformMode::Templates {
            if cache.versions.is_some() {
                draw_versions();
                return;
            }
            let (_, ns, nch) = self.session.template_shape();
            for (k, &ci) in present.iter().enumerate() {
                let c = plot_colour(ci, theme.dark);
                // Smallest share first so the dominant template ends on top.
                for &(tid, share) in cache.templates.get(ci).into_iter().flatten().rev() {
                    let Some(w) = self.session.template_waveform(tid) else {
                        continue;
                    };
                    let a = (255.0 * (0.2 + 0.8 * share) * fade) as u8;
                    let pts: Vec<Pos2> = (0..ns)
                        .map(|s| map(k, s as f32 / (ns as f32 - 1.0).max(1.0), w[s * nch + ch]))
                        .collect();
                    painter.add(egui::Shape::line(
                        pts,
                        Stroke::new(
                            mean_width,
                            Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a),
                        ),
                    ));
                }
            }
            return;
        }
        if self.mode == WaveformMode::Waveforms {
            let draw_preview = |k: usize, ci: usize| {
                let c = plot_colour(ci, theme.dark);
                let faint = Stroke::new(
                    0.75_f32,
                    Color32::from_rgba_unmultiplied(
                        c.r(),
                        c.g(),
                        c.b(),
                        (alpha as f32 * fade) as u8,
                    ),
                );
                for snip in cache.snippets.get(ci).into_iter().flatten() {
                    let pts: Vec<Pos2> = (0..self.snippet_len)
                        .map(|t| map(k, t as f32 / last, snip[t * self.nc + ch]))
                        .collect();
                    painter.add(egui::Shape::line(pts, faint));
                }
            };
            if let Some(all) = all_raster {
                // One cached density image per cluster/channel: every drawn
                // trace is already composited off the paint path, so even
                // thousands of raw waveforms cost one textured quad each.
                let (raster_lo, raster_hi) = (all.raster_lo, all.raster_hi);
                for (k, &ci) in present.iter().enumerate() {
                    let Some(texture) = cache.texture_id(ci, ch) else {
                        // Upload budget still has this complete image queued.
                        // The exact mean below is already available; do not
                        // claim "all" while substituting a sampled cloud.
                        continue;
                    };
                    let (a, b) = span(k);
                    let rect =
                        density_image_rect(sub, (a, b), base, y_scale, (raster_lo, raster_hi));
                    if rect.is_positive() {
                        painter.image(
                            texture,
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            plot_colour(ci, theme.dark).gamma_multiply(fade),
                        );
                    }
                }
            } else if self.params.source == WaveformSource::Sampled || all.is_none() {
                // Sampled preview (explicit `Sampled`, or before the worker
                // delivers its first result). Bounded by n_spikes, and the
                // pane labels it as a preview.
                for (k, &ci) in present.iter().enumerate() {
                    draw_preview(k, ci);
                }
            }
        }
        // Lassoed / k-means spikes from the Features pane, under the means;
        // only on the focused plot's channels when there is one.
        if !mark.dimmed {
            let ink = if theme.dark {
                Color32::from_white_alpha(140)
            } else {
                Color32::from_black_alpha(140)
            };
            let thin = Stroke::new(0.8_f32, ink);
            for snip in self.cache.linked.iter().flat_map(|l| &l.snips) {
                let pts: Vec<Pos2> = (0..self.snippet_len)
                    .map(|t| {
                        let x = sub.left() + sub.width() * t as f32 / last;
                        Pos2::new(x, base - snip[t * self.nc + ch] * y_scale)
                    })
                    .collect();
                painter.add(egui::Shape::line(pts, thin));
            }
        }
        // Diagnostic spikes (the split's inside part draws as
        // the dashed mean below), thin ink under the means.
        if let Some((brushed, ch_idx)) = cache
            .brushed
            .as_ref()
            .filter(|_| !cache.whatif_on())
            .and_then(|b| b.chans.iter().position(|&c| c == ch).map(|i| (b, i)))
        {
            let (width, alpha): (f32, u8) = if brushed.snips.len() <= 16 {
                (1.15, 230)
            } else {
                (0.85, 200)
            };
            let ink = if theme.dark {
                Color32::from_white_alpha(alpha)
            } else {
                Color32::from_black_alpha(alpha)
            };
            for snip in &brushed.snips {
                let pts: Vec<Pos2> = snip
                    .values
                    .chunks_exact(brushed.chans.len())
                    .enumerate()
                    .map(|(t, row)| map(snip.slot, t as f32 / last, row[ch_idx]))
                    .collect();
                painter.add(egui::Shape::line(pts, Stroke::new(width, ink)));
            }
        }
        // The spike hovered in another view: one bold accent waveform.
        for snip in self.cache.hovered.iter().flat_map(|l| &l.snips) {
            let pts: Vec<Pos2> = (0..self.snippet_len)
                .map(|t| {
                    let x = sub.left() + sub.width() * t as f32 / last;
                    Pos2::new(x, base - snip[t * self.nc + ch] * y_scale)
                })
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(2.0_f32, self.accent)));
        }
        for (k, &ci) in present.iter().enumerate() {
            let all_cluster = all.and_then(|all| all.cluster(k));
            let mean = all_cluster
                .and_then(|cluster| cluster.mean.get(ch))
                .or_else(|| cache.means.get(ci).and_then(|m| m.get(ch)));
            let Some(mean) = mean else {
                continue;
            };
            if self.mode == WaveformMode::Mean && self.params.show_sd {
                let sampled_sd;
                let sd: Option<&[f32]> = if let Some(cluster) = all_cluster {
                    cluster.std.get(ch).map(Vec::as_slice)
                } else if let Some(snips) = cache.snippets.get(ci) {
                    sampled_sd = std_for_channel(snips, mean, ch, self.nc, self.snippet_len);
                    Some(&sampled_sd)
                } else {
                    None
                };
                if let Some(sd) = sd {
                    let col = plot_colour(ci, theme.dark);
                    let ribbon_alpha = ((if theme.dark { 52.0 } else { 46.0 }) * fade) as u8;
                    let ribbon_col =
                        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), ribbon_alpha);
                    if let Some(mesh) =
                        sd_ribbon_mesh(mean, sd, ribbon_col, |t, v| map(k, t as f32 / last, v))
                    {
                        painter.add(egui::Shape::mesh(mesh));
                    }
                }
            }
            let pts: Vec<Pos2> = mean
                .iter()
                .enumerate()
                .map(|(t, &v)| map(k, t as f32 / last, v))
                .collect();
            painter.add(egui::Shape::line(
                pts,
                Stroke::new(
                    mean_width,
                    crate::theme::plot_colour(ci, theme.dark).gamma_multiply(fade),
                ),
            ));
            // Time-brush overlay: dashed mean of in-time-range spikes over the
            // full-recording mean.
            if let Some((tb_mean, _)) = cache
                .time_brush_current()
                .and_then(|res| res.get(k))
                .filter(|(_, count)| *count > 0)
            {
                if let Some(m) = tb_mean.get(ch) {
                    let col = plot_colour(ci, theme.dark).gamma_multiply(fade);
                    let pts: Vec<Pos2> = m
                        .iter()
                        .enumerate()
                        .map(|(t, &v)| map(k, t as f32 / last, v))
                        .collect();
                    painter.extend(egui::Shape::dashed_line(
                        &pts,
                        Stroke::new(mean_width, col),
                        5.0,
                        3.0,
                    ));
                }
            }
            // Split what-if: inside dashed, outside dotted, same colour.
            if let Some((key, slot, [inside, outside], _)) = &cache.whatif {
                if *slot == ci {
                    let col = crate::theme::candidate(theme.dark).gamma_multiply(fade);
                    let line = |m: Option<&Vec<f32>>| -> Vec<Pos2> {
                        m.map(|m| {
                            m.iter()
                                .enumerate()
                                .map(|(t, &v)| map(k, t as f32 / last, v))
                                .collect()
                        })
                        .unwrap_or_default()
                    };
                    painter.extend(egui::Shape::dashed_line(
                        &line(
                            key.1
                                .chans
                                .iter()
                                .position(|&c| c == ch)
                                .and_then(|i| inside.get(i)),
                        ),
                        Stroke::new(mean_width, col),
                        5.0,
                        3.0,
                    ));
                    painter.extend(egui::Shape::dotted_line(
                        &line(outside.get(ch)),
                        col,
                        3.0,
                        mean_width * 0.5,
                    ));
                }
            }
            // Merge ghost: longer dashes than the proposed cut.
            if let Some(gm) = cache.ghost_mean().and_then(|m| m.get(ch)) {
                let pts: Vec<Pos2> = gm
                    .iter()
                    .enumerate()
                    .map(|(t, &v)| map(k, t as f32 / last, v))
                    .collect();
                painter.extend(egui::Shape::dashed_line(
                    &pts,
                    Stroke::new(mean_width, crate::theme::candidate(theme.dark)),
                    9.0,
                    4.0,
                ));
            }
        }
        draw_versions();
        // Hundreds of overlapping spikes saturate even at `fade`, so a veil
        // of the plot background is what makes a dimmed box read as dimmed.
        if mark.dimmed {
            painter.rect_filled(sub, 0.0, theme.plot_bg.gamma_multiply(0.6));
        }
        // The focused feature plot's PC1 (dashed) / PC2 (dotted) shapes on
        // its own channels, scaled so the larger peak fills ~0.6 of the box.
        if mark.highlighted && self.params.pc_shapes {
            let basis = self.link.basis.iter().find(|(c, _)| *c as usize == ch);
            let Some((_, pcs)) = basis else { return };
            let peak = pcs
                .iter()
                .flatten()
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(f32::MIN_POSITIVE);
            let colour = self.accent;
            for (pc, (dash, gap)) in pcs.iter().zip([(4.0, 3.0), (1.0, 3.0)]) {
                // Stretched over the box whatever the basis length.
                let n = pc.len();
                let pts: Vec<Pos2> = pc
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let frac = i as f32 / (n as f32 - 1.0).max(1.0);
                        Pos2::new(
                            sub.left() + sub.width() * frac,
                            base - v / peak * 0.3 * sub.height(),
                        )
                    })
                    .collect();
                painter.extend(egui::Shape::dashed_line(
                    &pts,
                    Stroke::new(1.2_f32, colour),
                    dash,
                    gap,
                ));
            }
        }
    }
}

/// Keep the full texture geometry and let the painter clip it. Intersecting
/// this rectangle with the channel box would stretch all UVs into the clipped
/// area and make the spike cloud disagree with the mean at higher gain.
fn density_image_rect(
    sub: Rect,
    span: (f32, f32),
    base: f32,
    y_scale: f32,
    range: (f32, f32),
) -> Rect {
    Rect::from_min_max(
        Pos2::new(sub.left() + sub.width() * span.0, base - range.1 * y_scale),
        Pos2::new(sub.left() + sub.width() * span.1, base - range.0 * y_scale),
    )
}

/// Fit a 1/2/5 scale to the reserved strip. Change the labelled value,
/// never shorten the bar independently of the data transform.
pub(crate) fn scale_bar(
    painter: &egui::Painter,
    origin: Pos2,
    points_per_ms: f32,
    points_per_unit: f32,
    calibrated: bool,
    theme: &Theme,
) {
    let nice = |max: f32| {
        let decade = 10f32.powf(max.log10().floor());
        let n = max / decade;
        decade
            * if n >= 5.0 {
                5.0
            } else if n >= 2.0 {
                2.0
            } else {
                1.0
            }
    };
    use egui::emath::GuiRounding;
    let origin = origin.round_to_pixels(painter.pixels_per_point());
    let width = painter.clip_rect().right() - origin.x - 4.0;
    if width < 60.0 || !(points_per_ms > 0.0 && points_per_unit > 0.0) {
        return;
    }
    let ms = nice((width * 0.25).min(60.0) / points_per_ms);
    let amp = nice(18.0 / points_per_unit);
    let w = ms * points_per_ms;
    let h = amp * points_per_unit;
    let number = |x: f32| {
        if (0.001..10000.0).contains(&x) {
            crate::views::tick_label(x, x)
        } else {
            format!("{x:.0e}")
        }
    };
    let unit = if calibrated { "µV" } else { "a.u." };
    let label = format!("{} ms / {} {unit}", number(ms), number(amp));
    let text = painter.layout_no_wrap(label, egui::FontId::proportional(TICK_PX), theme.text);
    if w + 6.0 + text.size().x > width
        || !h.is_finite()
        || !w.is_finite()
        || !painter
            .clip_rect()
            .contains(origin - egui::vec2(0.0, h.max(text.size().y)))
        || !painter.clip_rect().contains(origin)
    {
        return;
    }
    painter.add(egui::Shape::line(
        vec![
            origin - egui::vec2(0.0, h),
            origin,
            origin + egui::vec2(w, 0.0),
        ],
        Stroke::new(1.5_f32, theme.text),
    ));
    painter.galley(
        origin + egui::vec2(w + 6.0, -text.size().y),
        text,
        theme.text,
    );
}

/// Signed `(lo, hi)` amplitude range (always spanning 0, 8% padded) over
/// the means (and snippets when `snips`) of `chans`, so spikes use the whole
/// cell.
pub(crate) fn signed_range(
    cache: &WaveformCache,
    chans: &[usize],
    nc: usize,
    snippet_len: usize,
    snips: bool,
) -> (f32, f32) {
    let (mut lo, mut hi) = (0.0f32, 0.0f32);
    for cluster_means in &cache.means {
        for &ch in chans {
            for &v in cluster_means.get(ch).map_or(&[][..], Vec::as_slice) {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if snips {
        for cluster_snips in &cache.snippets {
            for snip in cluster_snips {
                for cv in snip.chunks_exact(nc).take(snippet_len) {
                    for &ch in chans {
                        lo = lo.min(cv[ch]);
                        hi = hi.max(cv[ch]);
                    }
                }
            }
        }
    }
    pad_range(lo, hi, 0.08)
}

/// Signed range over an all-spike result: actual min/max of every valid
/// snippet for `Waveforms`, means only for `Mean`.
fn all_signed_range(all: &AllResult, chans: &[usize], snips: bool) -> (f32, f32) {
    let (mut lo, mut hi) = (0.0f32, 0.0f32);
    for cluster in &all.clusters {
        if snips {
            for &ch in chans {
                if let (Some(&a), Some(&b)) = (cluster.min.get(ch), cluster.max.get(ch)) {
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
        } else {
            for &ch in chans {
                for &v in cluster.mean.get(ch).map_or(&[][..], Vec::as_slice) {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
    }
    pad_range(lo, hi, 0.08)
}

#[cfg(test)]
#[path = "../../sorrel-io/tests/support/janus.rs"]
pub(crate) mod janus_fixture;

#[cfg(test)]
pub(crate) fn janus_session() -> (tempfile::TempDir, Session<sorrel_io::JanusBundleProvider>) {
    let dir = tempfile::tempdir().unwrap();
    janus_fixture::write_bundle(dir.path());
    let provider = sorrel_io::JanusBundleProvider::open(dir.path()).unwrap();
    (dir, Session::in_memory(provider))
}

#[cfg(test)]
pub(crate) mod stored_test {
    use super::*;
    use sorrel_data::Journal;
    use sorrel_io::TraceSlice;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(crate) struct Stored {
        pub(crate) trace_samples: u64,
        times: Vec<SampleIndex>,
        reads: AtomicUsize,
    }

    impl Stored {
        pub(crate) fn read_count(&self) -> usize {
            self.reads.load(Ordering::Relaxed)
        }
    }

    impl DataProvider for Stored {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            32_000.
        }
        fn n_channels(&self) -> u32 {
            2
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(self.trace_samples)
        }
        fn n_clusters(&self) -> u32 {
            1
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            if c.0 == 0 {
                &self.times
            } else {
                &[]
            }
        }
        fn trace(&self, _: SampleIndex, _: u32) -> TraceSlice<'_> {
            panic!("stored spikes must not read a trace")
        }
        fn prefetch(&self, _: &[(SampleIndex, u32)]) {
            panic!("stored spikes must not prefetch a trace")
        }
        fn initial_labels(&self) -> Vec<u8> {
            vec![0]
        }
        fn stored_snippet_window(&self) -> Option<(u32, u32)> {
            Some((7, 24))
        }
        fn stored_snippet(&self, t: SampleIndex, out: &mut [f32]) -> bool {
            assert_eq!(out.len(), 64);
            let Ok(i) = self.times.binary_search(&t) else {
                return false;
            };
            self.reads.fetch_add(1, Ordering::Relaxed);
            out.fill(0.0);
            out[14] = -(i as f32 + 1.0);
            out[16] = (i % 4) as f32;
            true
        }
    }

    pub(crate) fn session(n: usize) -> (Session<Stored>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open_or_create(&dir.path().join("journal"), 0, 1).unwrap();
        let provider = Stored {
            trace_samples: (40 * n as u64).saturating_sub(8),
            times: (0..n as u64).map(|i| SampleIndex(7 + 40 * i)).collect(),
            reads: AtomicUsize::new(0),
        };
        (Session::new(provider, journal), dir)
    }

    #[test]
    fn shared_waveform_cache_keeps_its_key_across_panes_and_trace_filters() {
        let (session, _dir) = session(10);
        let p = &session.provider;
        let selection = [ClusterId(0)];
        let mut cache = WaveformCache::new();
        // Waveforms and Trace use this same window selector; Probe below
        // drives its actual pane entry point, even with no geometry.
        for cfg in [TracePreproc::Off, TracePreproc::HpAndCmr(300.0)] {
            cache.set_preproc(p, cfg, &[0, 1]);
            let (pre, post) = waveform_window(p);
            assert_eq!((pre, post), (7, 24));
            cache.ensure(&session, &selection, pre, post);
        }
        let ctx = egui::Context::default();
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            crate::views::probe_view(
                ui,
                &session,
                &selection,
                &[],
                &mut cache,
                &FeatureLink::default(),
            );
        });
        assert_eq!(p.reads.load(Ordering::Relaxed), 10);
        assert!(cache.cfg.is_off() && cache.shanks.is_empty());
    }

    #[test]
    fn ccg_brush_reads_stored_waveforms_without_a_trace() {
        let (session, _dir) = session(4);
        let cluster = ClusterId(0);
        let brush =
            SpikeBrush::new(BrushSource::CcgBin, session.version(), [(cluster, vec![1])]).unwrap();
        let mut cache = WaveformCache::new();
        cache
            .ensure_brushed(
                &session,
                None,
                Some((&brush, None)),
                &[cluster],
                &[0],
                waveform_window(&session.provider),
            )
            .unwrap();
        let snippets = cache.brushed.as_ref().unwrap();
        assert_eq!(session.provider.read_count(), 1);
        assert_eq!(snippets.snips.len(), 1);
        assert_eq!(snippets.snips[0].local, 1);
        assert_eq!(snippets.snips[0].values[7], -2.0);
    }
}

#[cfg(test)]
pub(crate) mod test_trace {
    use super::*;
    use sorrel_data::{session::ApplyPhyLabel, CurationCommand, Journal, PhyLabelOp};
    use sorrel_io::TraceSlice;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    pub struct TestTrace {
        values: [f32; 256],
        pub unavailable: AtomicU64,
        pub pending: AtomicUsize,
        pub reads: AtomicUsize,
    }

    pub fn trace_session(path: &std::path::Path) -> Session<TestTrace> {
        let provider = TestTrace {
            values: std::array::from_fn(|i| ((i * i + i * 11) % 53) as f32),
            unavailable: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
        };
        Session::new(provider, Journal::open_or_create(path, 0, 2).unwrap())
    }

    pub fn edit(s: &mut Session<TestTrace>) {
        s.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(0),
        })
        .unwrap();
    }

    impl DataProvider for TestTrace {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            1000.0
        }
        fn n_channels(&self) -> u32 {
            4
        }
        fn n_samples(&self) -> SampleIndex {
            64.into()
        }
        fn n_clusters(&self) -> u32 {
            2
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            if c.0 == 0 {
                &[
                    SampleIndex(0),
                    SampleIndex(10),
                    SampleIndex(20),
                    SampleIndex(30),
                    SampleIndex(63),
                ]
            } else {
                &[SampleIndex(40), SampleIndex(50)]
            }
        }
        fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let samples =
                if start.0 < 64 && self.unavailable.load(Ordering::Relaxed) & (1 << start.0) == 0 {
                    let s = start.0 as usize * 4;
                    &self.values[s..(s + len as usize * 4).min(self.values.len())]
                } else {
                    &[][..]
                };
            TraceSlice {
                start,
                n_channels: 4,
                samples: TraceSamples::F32(samples),
            }
        }
        fn pending_fetches(&self) -> usize {
            self.pending.load(Ordering::Relaxed)
        }
        fn initial_labels(&self) -> Vec<Self::Label> {
            vec![0; 2]
        }
    }

    impl ApplyPhyLabel for TestTrace {
        fn label_from_op(_: PhyLabelOp) -> Self::Label {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn janus_version_overlay_tracks_reference_shanks_peak_and_scale() {
        use sorrel_io::HasGeometry;

        let (_dir, session) = janus_session();
        let p = &session.provider;
        let original = p.render_template(1).unwrap();
        let ctx = egui::Context::default();
        let mut cache = WaveformCache {
            overlay_versions: true,
            ..Default::default()
        };
        let mut params = WaveformParams {
            mode: WaveformMode::Mean,
            source: WaveformSource::Sampled,
            max_channels: 1,
            ..Default::default()
        };
        let mut draw = |cfg, shanks: &[u32]| {
            cache.set_preproc(p, cfg, shanks);
            let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                waveform_view(
                    ui,
                    &session,
                    &[ClusterId(1)],
                    p.channel_positions(),
                    shanks,
                    &mut cache,
                    &mut params,
                    &FeatureLink::default(),
                    &crate::brush::Brushes::default(),
                    &mut Vec::new(),
                );
            });
            let curve = &cache.versions.as_ref().unwrap().curves[0];
            let samples = curve.samples.as_ref().unwrap();
            if cfg.has_cmr() && shanks == p.channel_shanks() {
                assert!(samples.as_chunks::<3>().0.iter().all(|row| row[2] == 0.0));
                assert!(cache.means[0][2].iter().all(|&x| x == 0.0));
            }
            (
                [samples[6], samples[7], samples[8]],
                curve.peak,
                cache.frozen.unwrap().3,
            )
        };
        let raw = draw(TracePreproc::Off, p.channel_shanks());
        assert_eq!((raw.0[2], raw.1), (-59.0, Some(2)));
        assert!(raw.2 < -59.0);
        let referenced = draw(TracePreproc::Cmr, p.channel_shanks());
        assert_eq!(referenced.0, [5.5, -5.5, 0.0]);
        assert!(matches!(referenced.1, Some(0 | 1)));
        assert!(referenced.2 > -59.0);
        let regrouped = draw(TracePreproc::Cmr, &[0, 1, 1]);
        assert_eq!(regrouped.0, [0.0, 22.0, -22.0]);
        assert_eq!(draw(TracePreproc::Off, &[0, 1, 1]), raw);
        assert_eq!(p.render_template(1).unwrap(), original);
    }

    #[test]
    fn ccg_brush_paints_individual_spikes_in_both_waveform_modes() {
        let dir = tempfile::tempdir().unwrap();
        let session = test_trace::trace_session(&dir.path().join("journal"));
        let selection = [ClusterId(0)];
        let brushes = crate::brush::Brushes {
            spikes: SpikeBrush::new(
                BrushSource::CcgBin,
                session.version(),
                [(selection[0], vec![1, 2])],
            ),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let mut cache = WaveformCache::default();
        let mut actions = Vec::new();
        for mode in [WaveformMode::Waveforms, WaveformMode::Mean] {
            let mut params = WaveformParams {
                mode,
                source: WaveformSource::Sampled,
                max_channels: 1,
                ..Default::default()
            };
            let frame = ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::CentralPanel::default().show_inside(ui, |ui| {
                    waveform_view(
                        ui,
                        &session,
                        &selection,
                        &[],
                        &[],
                        &mut cache,
                        &mut params,
                        &FeatureLink::default(),
                        &brushes,
                        &mut actions,
                    );
                });
            });
            assert!(cache.whatif.is_none(), "{mode:?}");
            // The diagnostic waveform ink is a 1.15 px path per spike.
            let ink = frame
                .shapes
                .iter()
                .filter(
                    |s| matches!(&s.shape, egui::Shape::Path(path) if path.stroke.width == 1.15),
                )
                .count();
            assert_eq!(ink, 2, "{mode:?}");
        }
    }

    #[test]
    fn synchronous_waveform_view_schedules_a_delayed_repaint_for_missing_brush_ink() {
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let session = test_trace::trace_session(&dir.path().join("journal"));
        let selection = [ClusterId(0)];
        session
            .provider
            .unavailable
            .store(1 << 19, Ordering::Relaxed);
        let brushes = crate::brush::Brushes {
            spikes: SpikeBrush::new(
                BrushSource::CcgBin,
                session.version(),
                [(selection[0], vec![1, 2])],
            ),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let mut cache = WaveformCache::default();
        let mut params = WaveformParams {
            source: WaveformSource::Sampled,
            mode: WaveformMode::Waveforms,
            ..Default::default()
        };
        let link = FeatureLink::default();
        let mut actions = Vec::new();
        let mut frame = || {
            ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::CentralPanel::default().show_inside(ui, |ui| {
                    waveform_view(
                        ui,
                        &session,
                        &selection,
                        &[],
                        &[],
                        &mut cache,
                        &mut params,
                        &link,
                        &brushes,
                        &mut actions,
                    );
                });
            })
            .viewport_output[&egui::ViewportId::ROOT]
                .repaint_delay
        };
        // Let initialization repaints settle before checking the idle delay.
        assert!((0..5).any(|_| {
            let delay = frame();
            delay > Duration::ZERO && delay <= Duration::from_millis(100)
        }));
        assert!(cache.brushed.as_ref().unwrap().incomplete);
    }

    #[test]
    fn brushed_waveforms_keep_valid_windows_retry_misses_and_stop_at_the_cap() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        let s = test_trace::trace_session(&dir.path().join("journal"));
        let selection = [ClusterId(0)];
        let brush = SpikeBrush::new(
            BrushSource::CcgBin,
            s.version(),
            [(selection[0], vec![0, 1, 2, 4, 999])],
        )
        .unwrap();
        let mut cache = WaveformCache::default();
        let target = Some((&brush, None));
        s.provider.unavailable.store(1 << 19, Ordering::Relaxed);
        let key = cache
            .ensure_brushed(&s, None, target, &selection, &[2, 0], (1, 1))
            .unwrap();
        let partial = Arc::clone(cache.brushed.as_ref().unwrap());
        assert!(partial.incomplete);
        assert_eq!(
            partial.snips.iter().map(|w| w.local).collect::<Vec<_>>(),
            [1]
        );
        assert_eq!(s.provider.reads.load(Ordering::Relaxed), 2);
        assert!(cache.brushed_lru.is_empty() && cache.brushed_memo.last().is_none());

        // The missing window becomes available while a different window is
        // no longer resident. A prior successful snippet need not be reread.
        s.provider.unavailable.store(1 << 9, Ordering::Relaxed);
        s.provider.pending.store(1, Ordering::Relaxed); // unrelated fetch
        let deadline = Instant::now() + Duration::from_secs(5);
        while cache.brushed_lru.is_empty() {
            assert!(Instant::now() < deadline);
            cache.ensure_brushed(&s, None, target, &selection, &[2, 0], (1, 1));
            std::thread::yield_now();
        }
        assert_eq!(cache.brushed_lru[0].0, key);
        assert_eq!(
            cache
                .brushed
                .as_ref()
                .unwrap()
                .snips
                .iter()
                .map(|w| w.local)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(s.provider.reads.load(Ordering::Relaxed), 3);

        // A new display key can fail persistently without repainting or
        // reading that window every frame after its budget is exhausted.
        s.provider.pending.store(0, Ordering::Relaxed);
        s.provider.unavailable.store(1 << 19, Ordering::Relaxed);
        let k = cache
            .ensure_brushed(&s, None, target, &selection, &[3], (1, 1))
            .unwrap();
        let partial = cache.brushed.as_ref().unwrap().clone();
        let mut time = Instant::now() - Duration::from_secs(100);
        while !cache.brushed_retries.exhausted(&k) {
            cache
                .brushed_retries
                .missed(k.clone(), time, false, partial.clone(), |r| r.snips.len());
            time += Duration::from_secs(5);
        }
        let reads = s.provider.reads.load(Ordering::Relaxed);
        for _ in 0..8 {
            cache.ensure_brushed(&s, None, target, &selection, &[3], (1, 1));
            assert!(Arc::ptr_eq(cache.brushed.as_ref().unwrap(), &partial));
        }
        assert_eq!(s.provider.reads.load(Ordering::Relaxed), reads);
        assert_eq!(cache.brushed_lru.len(), 1);
    }

    #[test]
    fn brushed_waveform_worker_cannot_cache_a_new_version_under_the_undo_key() {
        use sorrel_data::CurationCommand;
        use std::sync::RwLock;
        let dir = tempfile::tempdir().unwrap();
        let snapshot = test_trace::trace_session(&dir.path().join("snapshot"));
        let mut edited = test_trace::trace_session(&dir.path().join("edited"));
        test_trace::edit(&mut edited);
        assert_ne!(snapshot.version(), edited.version());
        let jobs = JobCtx {
            session: Arc::new(RwLock::new(edited)),
            egui: egui::Context::default(),
        };
        let selection = [ClusterId(0)];
        let brush = SpikeBrush::new(
            BrushSource::CcgBin,
            snapshot.version(),
            [(selection[0], vec![1])],
        )
        .unwrap();
        let mut cache = WaveformCache::default();
        let ensure = |cache: &mut WaveformCache| {
            cache.ensure_brushed(
                &snapshot,
                Some(&jobs),
                Some((&brush, None)),
                &selection,
                &[2],
                (1, 1),
            )
        };
        assert!(ensure(&mut cache).is_none());
        cache.brushed_memo.settle_test_job();
        assert!(cache.brushed_memo.last().is_none() && cache.brushed_lru.is_empty());
        crate::jobs::write(&jobs.session)
            .dispatch(CurationCommand::Undo)
            .unwrap();
        assert!(ensure(&mut cache).is_none());
        cache.brushed_memo.settle_test_job();
        assert!(ensure(&mut cache).is_some());
        assert_eq!(cache.brushed.as_ref().unwrap().snips.len(), 1);
    }

    #[test]
    fn split_whatif_means_use_display_order_only_for_inside_snippets() {
        let dir = tempfile::tempdir().unwrap();
        let s = test_trace::trace_session(&dir.path().join("journal"));
        let cluster = ClusterId(0);
        let brush =
            SpikeBrush::new(BrushSource::FeatureLasso, s.version(), [(cluster, vec![0])]).unwrap();
        let key = BrushedKey {
            brush_key: brush.key(),
            clusters: vec![cluster],
            only: Some(cluster),
            chans: vec![3, 1],
            pre: 1,
            post: 1,
            cfg: TracePreproc::Off,
            shanks: Vec::new(),
        };
        let mut cache = WaveformCache {
            snippets: vec![vec![vec![900.0; 12], (0..12).map(|i| i as f32).collect()]],
            brushed: Some(Arc::new(BrushedSnippets {
                chans: vec![3, 1],
                incomplete: false,
                snips: vec![BrushedSnippet {
                    slot: 0,
                    local: 0,
                    values: vec![30., 10., 31., 11., 32., 12.],
                }],
            })),
            ..Default::default()
        };
        cache.ensure_whatif(&s, &brush, cluster, 0, 4, key);
        let (_, slot, [inside, outside], _) = cache.whatif.unwrap();
        assert_eq!(slot, 0);
        assert_eq!(inside, [vec![30., 31., 32.], vec![10., 11., 12.]]);
        assert_eq!(outside[3], [3., 7., 11.]);
        assert_eq!(outside[1], [1., 5., 9.]);
    }

    #[test]
    fn texture_upload_progress_waits_for_all_channels_but_not_empty_clusters() {
        let ctx = egui::Context::default();
        let mut cache = WaveformCache::default();
        let mut result = AllResult {
            clusters: vec![waveform_all::AllCluster {
                total: 0,
                valid: 0,
                invalid: 0,
                out_of_range: 0,
                missing: 0,
                drawn: 0,
                mean: vec![],
                std: vec![],
                min: vec![],
                max: vec![],
                raster: vec![],
            }],
            render_channels: vec![0, 1, 2, 3],
            raster_lo: -1.0,
            raster_hi: 1.0,
            total: 0,
            valid: 0,
            invalid: 0,
            out_of_range: 0,
            missing: 0,
            drawn: 0,
            raster_failed: 0,
            unavailable: 0,
            raster_complete: true,
            incomplete: false,
            cancelled: false,
            elapsed_ms: 0,
            generation: 1,
        };
        assert!(!cache.texture_uploads_pending(&result, &result.render_channels));
        result.clusters[0].valid = 1;
        assert!(cache.texture_uploads_pending(&result, &result.render_channels));
        for &ch in &result.render_channels {
            let texture = ctx.load_texture(
                format!("test-all-channel-{ch}"),
                egui::ColorImage::filled([1, 1], Color32::TRANSPARENT),
                egui::TextureOptions::LINEAR,
            );
            cache.textures.insert((0, ch), (1, texture));
            assert_eq!(
                cache.texture_uploads_pending(&result, &result.render_channels),
                ch != 3,
                "not ready until every displayed channel has its complete image"
            );
        }
    }

    #[test]
    fn density_gain_keeps_full_uv_geometry_for_clipping_like_the_mean() {
        let sub = Rect::from_min_max(Pos2::ZERO, Pos2::new(100.0, 100.0));
        let rect = density_image_rect(sub, (0.25, 0.75), 50.0, 100.0, (-1.0, 1.0));
        assert_eq!(rect.min, Pos2::new(25.0, -50.0));
        assert_eq!(rect.max, Pos2::new(75.0, 150.0));
        assert_eq!(rect.center().y, 50.0);
        assert!(
            rect.height() > sub.height(),
            "gain crops via painter clip, not by stretching the whole texture"
        );
    }

    #[test]
    fn spread_covers_the_whole_list() {
        let idx: Vec<u32> = (0..150).collect();
        let got: Vec<u32> = spread(&idx, 100).collect();
        assert_eq!(got.len(), 100);
        assert!(got.windows(2).all(|w| w[0] < w[1]), "ordered, distinct");
        assert!(
            got[0] == 0 && got[99] >= 145,
            "reaches the tail: {}",
            got[99]
        );
        let short: Vec<u32> = spread(&idx[..7], 100).collect();
        assert_eq!(short, idx[..7]);
        assert_eq!(spread(&[], 100).count(), 0);
    }

    #[test]
    fn a_link_from_an_older_version_yields_no_spikes() {
        let link = FeatureLink {
            spikes: vec![(ClusterId(1), std::sync::Arc::from([4u32, 5]))],
            version: 3,
            ..Default::default()
        };
        assert_eq!(link_spikes(&link, 3).len(), 1);
        assert!(link_spikes(&link, 4).is_empty(), "after a curation edit");
    }

    #[test]
    fn nearest_channels_stay_on_the_shank() {
        // Two shanks of 20 channels; same y, shank 1 shifted in x so its
        // channels are closer to some of shank 0's than shank 0's own.
        let geometry: Vec<[f32; 2]> = (0..40)
            .map(|c| [if c < 20 { 0.0 } else { 1.0 }, (c % 20) as f32 * 20.0])
            .collect();
        let shanks: Vec<u32> = (0..40).map(|c| (c >= 20) as u32).collect();
        let got = nearest_channels(10, &geometry, &shanks, 12);
        assert_eq!(got.len(), 12, "phylib counts the peak among the n");
        assert!(got.contains(&10) && got.iter().all(|&c| c < 20));
        // Channel 10 plus 11 neighbours on a line; ch4 beats ch16 on the
        // 120-away tie by index.
        assert_eq!(got, (4..=15).collect::<Vec<_>>());
        // Without shank info the other shank's ch30 (1 away) is nearest, then
        // ch9 wins the 20-away tie by index.
        let flat = nearest_channels(10, &geometry, &[], 3);
        assert_eq!(flat, vec![9, 10, 30]);
        // Edge of the shank: fewer neighbours than asked.
        assert_eq!(nearest_channels(0, &geometry[..3], &[], 12), vec![0, 1, 2]);
    }

    #[test]
    fn link_marks_badges_outlines_and_dimming() {
        let none = FeatureLink::default();
        assert_eq!(box_mark(&none, 3), BoxMark::default());
        let link = FeatureLink {
            set: vec![3, 5, 7],
            highlight: vec![3, 5],
            ..Default::default()
        };
        let (a, b, c, other) = (
            box_mark(&link, 3),
            box_mark(&link, 5),
            box_mark(&link, 7),
            box_mark(&link, 1),
        );
        assert_eq!((a.badge, b.badge, c.badge), (Some('A'), Some('B'), None));
        assert!(a.highlighted && b.highlighted && !c.highlighted);
        assert!(c.in_set && c.dimmed && !a.dimmed);
        assert!(!other.in_set && other.dimmed && other.badge.is_none());
        // Without a focused plot nothing is dimmed.
        let unfocused = FeatureLink {
            highlight: vec![],
            ..link
        };
        assert!(!box_mark(&unfocused, 1).dimmed);
    }

    #[test]
    fn hint_lists_the_set_then_the_gestures() {
        assert_eq!(
            link_hint(&[3, 5, 7, 11]),
            "set ch 3 · 5 · 7 · 11 · Shift+click toggles · Ctrl+click A · Ctrl+right-click B"
        );
        assert!(link_hint(&[]).starts_with("Shift+click"));
    }

    #[test]
    fn a_tetrode_shows_all_four_channels_with_or_without_geometry() {
        let geometry = [[0.0, 0.0], [32.0, 0.0], [0.0, 20.0], [32.0, 20.0]];
        let limit = WaveformParams::default().max_channels;
        assert_eq!(limit, 4);
        for peak in 0..4 {
            assert_eq!(
                display_channels(4, peak, &geometry, &[], limit),
                [0, 1, 2, 3]
            );
            assert_eq!(display_channels(4, peak, &[], &[], limit), [0, 1, 2, 3]);
        }
        assert_eq!(display_channels(2, 1, &[], &[], limit), [0, 1]);
        assert!(display_channels(0, 0, &[], &[], limit).is_empty());
    }

    #[test]
    fn the_shared_channel_set_keeps_real_ids_and_the_primary_channel_group() {
        let geometry: Vec<[f32; 2]> = (0..16).map(|ch| [0.0, ch as f32 * 20.0]).collect();
        let groups: Vec<u32> = (0..16).map(|ch| ch / 4).collect();
        let limit = WaveformParams::default().max_channels;
        let channels = display_channels(16, 10, &geometry, &groups, limit);
        assert_eq!(
            channels,
            [8, 9, 10, 11],
            "never replace tetrode IDs with 0..3"
        );
        assert_eq!(display_channels(16, 10, &[], &groups, limit), channels);
    }

    #[test]
    fn larger_channel_views_are_explicit_and_still_respect_group_membership() {
        let geometry: Vec<[f32; 2]> = (0..16).map(|ch| [0.0, ch as f32 * 20.0]).collect();
        assert_eq!(display_channels(16, 8, &geometry, &[], 4).len(), 4);
        assert_eq!(display_channels(16, 8, &geometry, &[], 12).len(), 12);
        assert_eq!(display_channels(16, 8, &geometry, &[], 100).len(), 16);
        assert_eq!(display_channels(16, 8, &geometry, &[], 0), [8]);
        assert_eq!(display_channels(4, 100, &[], &[], 4), [0, 1, 2, 3]);
    }

    #[test]
    fn overlap_slots_tile_the_box_with_gaps() {
        assert_eq!(overlap_slot(0, 1), (0.0, 1.0));
        for n in 2..6 {
            let slots: Vec<_> = (0..n).map(|k| overlap_slot(k, n)).collect();
            assert_eq!(slots[0].0, 0.0);
            assert!((slots[n - 1].1 - 1.0).abs() < 1e-5);
            for w in slots.windows(2) {
                let gap = w[1].0 - w[0].1;
                // gap = slot width / k
                assert!((gap - (w[0].1 - w[0].0) / SLOT_K).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn modes_cycle_and_skip_templates() {
        use WaveformMode::*;
        assert_eq!(next_mode(Waveforms, 1, true), Mean);
        assert_eq!(next_mode(Mean, 1, true), Templates);
        assert_eq!(next_mode(Templates, 1, true), Waveforms);
        assert_eq!(next_mode(Mean, 1, false), Waveforms);
        assert_eq!(next_mode(Waveforms, -1, false), Mean);
    }

    #[test]
    fn median_baseline_zeroes_a_constant_offset() {
        // 2 channels, 5 samples: ch0 offset 3 with one spike, ch1 offset -2.
        let mut s = vec![3.0, -2.0, 3.0, -2.0, -1.0, -2.0, 3.0, -2.0, 3.0, -2.0];
        subtract_median_baseline(&mut s, 2);
        assert_eq!(s, vec![0.0, 0.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn template_peak_is_argmax_abs_channel() {
        // 2 samples x 3 channels
        assert_eq!(template_peak(&[0.0, 1.0, -0.5, 0.2, -3.0, 0.1], 3), Some(1));
        assert_eq!(template_peak(&[0.0; 6], 3), None);
    }

    #[test]
    fn mean_toggle_is_mean_only_versus_all_spike_waveforms() {
        let mut p = WaveformParams {
            mode: WaveformMode::Waveforms,
            source: WaveformSource::Sampled,
            n_spikes: 100,
            ..Default::default()
        };
        toggle_mean(&mut p);
        assert_eq!(p.mode, WaveformMode::Mean);
        assert_eq!(
            p.source,
            WaveformSource::AllSpikes,
            "M must not keep a stored 100-spike cap"
        );
        toggle_mean(&mut p);
        assert_eq!(p.mode, WaveformMode::Waveforms);
        assert_eq!(p.source, WaveformSource::AllSpikes);
        // From Templates, the first press is mean-only (phy's toggle).
        p.mode = WaveformMode::Templates;
        toggle_mean(&mut p);
        assert_eq!(p.mode, WaveformMode::Mean);
        toggle_mean(&mut p);
        assert_eq!(p.mode, WaveformMode::Waveforms);
        assert_eq!(p.source, WaveformSource::AllSpikes);
    }

    #[test]
    fn pane_hover_gate_ignores_focused_buttons_but_not_text_or_dialogs() {
        assert!(waveform_keys_allowed(true, false, false, false));
        assert!(
            !waveform_keys_allowed(false, false, false, false),
            "an unrelated pane owns the pointer"
        );
        assert!(
            !waveform_keys_allowed(true, true, false, false),
            "typing in a text editor is protected"
        );
        assert!(
            !waveform_keys_allowed(true, false, true, false),
            "settings/modal dialogs own the keys"
        );
        assert!(
            !waveform_keys_allowed(true, false, false, true),
            "an open popup owns the keys"
        );
        // A focused button/table is neither text input nor a modal: allowed.
        assert!(waveform_keys_allowed(true, false, false, false));
    }

    #[test]
    fn configured_mean_chord_fires_once_per_plain_press_and_ignores_auto_repeat() {
        let ctx = egui::Context::default();
        let key = |repeat| egui::Event::Key {
            key: egui::Key::M,
            physical_key: None,
            pressed: true,
            repeat,
            modifiers: egui::Modifiers::NONE,
        };
        let release = egui::Event::Key {
            key: egui::Key::M,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        // egui rewrites `repeat` from keys-down state, so a real second press
        // must have a release between it and the first; the middle event
        // exercises auto-repeat suppression.
        let input = egui::RawInput {
            events: vec![key(false), key(false), release, key(false)],
            ..Default::default()
        };
        let mut presses = 0;
        let mut left = 0;
        let _ = ctx.run_ui(input, |ui| {
            presses = consume_mean_presses(ui.ctx());
            left = ui.ctx().input(|i| {
                i.events
                    .iter()
                    .filter(|e| matches!(e, egui::Event::Key { pressed: true, .. }))
                    .count()
            });
        });
        assert_eq!(
            presses, 2,
            "every physical press toggles; auto-repeat does not"
        );
        assert_eq!(
            left, 1,
            "only the repeat event is left for downstream widgets"
        );
    }

    #[test]
    fn sd_ribbon_mesh_builds_symmetric_finite_bounds_and_skips_zero_sd() {
        let col = Color32::from_rgba_unmultiplied(100, 150, 200, 50);
        let map = |t: usize, v: f32| Pos2::new(t as f32 * 10.0, 100.0 - v * 2.0);

        // Zero SD everywhere produces no mesh.
        assert!(sd_ribbon_mesh(&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0], col, map).is_none());
        // Too few samples produces no mesh.
        assert!(sd_ribbon_mesh(&[1.0], &[0.5], col, map).is_none());

        let mean = [0.0, 10.0, -5.0, 2.0];
        let sd = [2.0, 4.0, 0.0, 1.0];
        let mesh = sd_ribbon_mesh(&mean, &sd, col, map).expect("ribbon mesh");
        assert_eq!(mesh.vertices.len(), mean.len() * 2);
        assert_eq!(mesh.indices.len(), (mean.len() - 1) * 6);
        assert!(mesh
            .vertices
            .iter()
            .all(|v| v.pos.x.is_finite() && v.pos.y.is_finite() && v.color == col));
        for t in 0..mean.len() {
            let hi = mesh.vertices[t * 2].pos;
            let lo = mesh.vertices[t * 2 + 1].pos;
            let mid = map(t, mean[t]);
            assert_eq!(hi.x, mid.x);
            assert_eq!(lo.x, mid.x);
            assert!(((hi.y + lo.y) * 0.5 - mid.y).abs() < 1e-5);
            assert!(((lo.y - hi.y) - 4.0 * sd[t]).abs() < 1e-5);
        }

        // Non-finite sample splits the strip without emitting NaN vertices.
        let mesh_nan = sd_ribbon_mesh(
            &[0.0, 1.0, f32::NAN, 2.0, 3.0],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            col,
            map,
        )
        .expect("ribbon with NaN gap");
        assert_eq!(mesh_nan.vertices.len(), 8);
        assert_eq!(mesh_nan.indices.len(), 12);
        assert!(mesh_nan
            .vertices
            .iter()
            .all(|v| v.pos.x.is_finite() && v.pos.y.is_finite()));
    }

    #[test]
    fn sampled_std_for_channel_matches_sample_sd() {
        // 3 snippets, 2 channels, 3 samples: ch 0 at t=1 has values [10, 20, 30] -> mean 20, sample SD = 10.
        let snips = vec![
            vec![0.0, 0.0, 10.0, 5.0, 0.0, 0.0],
            vec![0.0, 0.0, 20.0, 5.0, 0.0, 0.0],
            vec![0.0, 0.0, 30.0, 5.0, 0.0, 0.0],
        ];
        let sd0 = std_for_channel(&snips, &[0.0, 20.0, 0.0], 0, 2, 3);
        let sd1 = std_for_channel(&snips, &[0.0, 5.0, 0.0], 1, 2, 3);
        assert!((sd0[0]).abs() < 1e-5);
        assert!((sd0[1] - 10.0).abs() < 1e-5);
        assert!((sd0[2]).abs() < 1e-5);
        assert_eq!(sd1, vec![0.0, 0.0, 0.0]);
        assert_eq!(
            std_for_channel(&snips[..1], &[0.0, 10.0, 0.0], 0, 2, 3),
            vec![0.0; 3]
        );
    }

    #[test]
    fn stored_time_brush_averages_only_in_range_without_a_trace() {
        let (session, _dir) = stored_test::session(4);
        let (pre, post) = waveform_window(&session.provider);
        let (mean, count) = compute_time_brush_means(
            &session,
            &[ClusterId(0)],
            pre,
            post,
            TracePreproc::HpAndCmr(300.0),
            &[0, 1],
            TimeBrush::new(47.0 / 32_000.0, 87.0 / 32_000.0).unwrap(),
            100,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .pop()
        .unwrap();
        assert_eq!(count, 2);
        assert_eq!(session.provider.read_count(), 2);
        assert_eq!(mean[0].len(), 32);
        assert_eq!(mean[0][7], -2.5);
        assert_eq!(mean[0][8], 1.5);
        assert!(mean[1].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn diagnostic_snippets_are_async_slot_aware_and_reused_by_display_key() {
        use std::sync::{atomic::AtomicUsize, RwLock};
        use std::time::{Duration, Instant};

        struct Provider {
            samples: [f32; 384],
            reads: AtomicUsize,
            prefetched: AtomicUsize,
        }
        impl DataProvider for Provider {
            type Label = u8;
            fn sample_rate(&self) -> f32 {
                1000.0
            }
            fn n_channels(&self) -> u32 {
                6
            }
            fn n_samples(&self) -> SampleIndex {
                64.into()
            }
            fn n_clusters(&self) -> u32 {
                2
            }
            fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
                match c.0 {
                    0 => &[SampleIndex(10), SampleIndex(18)],
                    _ => &[SampleIndex(30), SampleIndex(48)],
                }
            }
            fn trace(&self, start: SampleIndex, len: u32) -> sorrel_io::TraceSlice<'_> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                let offset = start.0 as usize * 6;
                sorrel_io::TraceSlice {
                    start,
                    n_channels: 6,
                    samples: TraceSamples::F32(&self.samples[offset..offset + len as usize * 6]),
                }
            }
            fn prefetch(&self, windows: &[(SampleIndex, u32)]) {
                self.prefetched.store(windows.len(), Ordering::Relaxed);
            }
            fn initial_labels(&self) -> Vec<u8> {
                vec![0; 2]
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let journal = sorrel_data::Journal::open(&dir.path().join("journal")).unwrap();
        let provider = Provider {
            samples: std::array::from_fn(|i| ((i * i + 9 * i) % 47) as f32),
            reads: AtomicUsize::new(0),
            prefetched: AtomicUsize::new(0),
        };
        let session = Session::new(provider, journal);
        let chans = [4, 1];
        let shanks = [0, 0, 0, 1, 1, 1];
        for cfg in [
            TracePreproc::Off,
            TracePreproc::Hp(120.0),
            TracePreproc::Cmr,
            TracePreproc::HpAndCmr(120.0),
        ] {
            let full = extract_snippet(&session.provider, 30.into(), 1, 1, cfg, &shanks).unwrap();
            let selected =
                extract_display_snippet(&session.provider, 30.into(), (1, 1), cfg, &shanks, &chans)
                    .unwrap();
            let expected: Vec<_> = full
                .as_chunks::<6>()
                .0
                .iter()
                .flat_map(|row| [row[4], row[1]])
                .collect();
            assert_eq!(selected, expected, "{cfg:?}");
        }
        let first_reads = session.provider.reads.load(Ordering::Relaxed);
        let jobs = JobCtx {
            session: Arc::new(RwLock::new(session)),
            egui: egui::Context::default(),
        };
        let session = crate::jobs::read(&jobs.session);
        let selection = [ClusterId(1), ClusterId(0)];
        let brush = SpikeBrush::new(
            BrushSource::CcgBin,
            session.version(),
            [(selection[0], vec![1]), (selection[1], vec![0, 1])],
        )
        .unwrap();
        let mut cache = WaveformCache::default();
        let target = Some((&brush, None));
        assert!(cache
            .ensure_brushed(&session, Some(&jobs), target, &selection, &chans, (1, 1))
            .is_none());
        assert!(cache.brushed.is_none());
        let deadline = Instant::now() + Duration::from_secs(5);
        while cache
            .ensure_brushed(&session, Some(&jobs), target, &selection, &chans, (1, 1))
            .is_none()
        {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let snippets = Arc::clone(cache.brushed.as_ref().unwrap());
        assert_eq!(snippets.chans, chans);
        assert_eq!(
            snippets.snips.iter().map(|s| s.slot).collect::<Vec<_>>(),
            [0, 1, 1]
        );
        assert!(snippets
            .snips
            .iter()
            .all(|s| s.values.len() == 3 * chans.len()));
        assert_eq!(session.provider.prefetched.load(Ordering::Relaxed), 3);
        assert_eq!(
            session.provider.reads.load(Ordering::Relaxed),
            first_reads + 3
        );
        cache.ensure_brushed(&session, None, None, &selection, &chans, (1, 1));
        cache.ensure_brushed(&session, None, target, &selection, &chans, (1, 1));
        assert!(Arc::ptr_eq(cache.brushed.as_ref().unwrap(), &snippets));
        assert_eq!(
            session.provider.reads.load(Ordering::Relaxed),
            first_reads + 3
        );

        let link = FeatureLink {
            version: session.version(),
            spikes: brush.spikes.clone(),
            ..Default::default()
        };
        let before = session.provider.reads.load(Ordering::Relaxed);
        cache.update_linked(&session, &link, 1, 1, brush.source.is_diagnostic());
        assert!(cache.linked.is_none());
        assert_eq!(session.provider.reads.load(Ordering::Relaxed), before);

        assert!(cache
            .ensure_brushed(&session, Some(&jobs), target, &selection, &[0], (1, 1))
            .is_none());
        assert!(
            cache.brushed.is_none(),
            "don't draw old channels while the new key loads"
        );
        cache.cancel();
        assert!(!cache.brushed_memo.pending());
        cache.set_preproc(&session.provider, TracePreproc::Cmr, &shanks);
        assert!(cache.brushed_memo.last().is_none() && cache.brushed_lru.is_empty());
        // A cold synchronous request still works without an app job context.
        assert!(cache
            .ensure_brushed(&session, None, target, &selection, &[3], (1, 1))
            .is_some());
        let got = cache.brushed.as_ref().unwrap();
        assert_eq!(got.chans, [3]);
        assert!(got.snips.iter().all(|s| s.values.len() == 3));
    }

    #[test]
    fn compute_time_brush_means_filters_strictly_by_range_and_computes_accurate_mean() {
        use sorrel_data::Journal;
        use sorrel_io::{TraceSamples, TraceSlice};

        struct StubProvider {
            trace: Vec<f32>,
            spikes: Vec<Vec<SampleIndex>>,
            n_samples: u64,
            sr: f32,
        }
        impl DataProvider for StubProvider {
            type Label = u8;
            fn sample_rate(&self) -> f32 {
                self.sr
            }
            fn n_channels(&self) -> u32 {
                2
            }
            fn n_samples(&self) -> SampleIndex {
                SampleIndex(self.n_samples)
            }
            fn n_clusters(&self) -> u32 {
                self.spikes.len() as u32
            }
            fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
                self.spikes
                    .get(cluster.0 as usize)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
            }
            fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
                let begin = start.0 as usize * 2;
                let end = begin.saturating_add(len as usize * 2);
                let samples = self.trace.get(begin..end).map_or(&[][..], |s| s);
                TraceSlice {
                    start,
                    n_channels: 2,
                    samples: TraceSamples::F32(samples),
                }
            }
            fn initial_labels(&self) -> Vec<Self::Label> {
                vec![0; self.spikes.len()]
            }
        }

        // sr = 1000 Hz => 1 sample = 1 ms; pre = post = 1 => snippet_len = 3.
        // Place 3 spikes at t = 1.0 s (sample 1000), 2.0 s (sample 2000), 3.0 s (sample 3000)
        // with distinct center-sample peaks on ch 0: 10, 20, 40 (and ch 1: -10, -20, -40).
        let n_samples = 4_000usize;
        let mut trace = vec![0.0f32; n_samples * 2];
        for (sample, amp) in [(1000usize, 10.0f32), (2000, 20.0), (3000, 40.0)] {
            trace[sample * 2] = amp;
            trace[sample * 2 + 1] = -amp;
        }
        let provider = StubProvider {
            trace,
            spikes: vec![vec![
                SampleIndex(1000),
                SampleIndex(2000),
                SampleIndex(3000),
            ]],
            n_samples: n_samples as u64,
            sr: 1_000.0,
        };
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open(&dir.path().join("j.jsonl")).unwrap();
        let session = Session::new(provider, journal);
        let cancel = std::sync::atomic::AtomicBool::new(false);

        // Range [1.5, 3.0] includes spikes at 2.0 s (amp 20) and 3.0 s (amp 40) -> mean 30.
        let tb = TimeBrush::new(1.5, 3.0).unwrap();
        let res = compute_time_brush_means(
            &session,
            &[ClusterId(0)],
            1,
            1,
            TracePreproc::default(),
            &[],
            tb,
            100,
            &cancel,
        );
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].1, 2);
        assert!((res[0].0[0][1] - 30.0).abs() < 1e-5);
        assert!((res[0].0[1][1] + 30.0).abs() < 1e-5);

        // Empty range [3.5, 3.9] yields count 0 and empty mean.
        let tb_empty = TimeBrush::new(3.5, 3.9).unwrap();
        let res_empty = compute_time_brush_means(
            &session,
            &[ClusterId(0)],
            1,
            1,
            TracePreproc::default(),
            &[],
            tb_empty,
            100,
            &cancel,
        );
        assert_eq!(res_empty.len(), 1);
        assert_eq!(res_empty[0].1, 0);
        assert!(res_empty[0].0.is_empty());
    }

    #[test]
    fn clear_all_preserves_time_brush_and_sampled_mode_settles_cleanly() {
        use sorrel_data::Journal;
        use sorrel_io::{TraceSamples, TraceSlice};
        use std::sync::{Arc, RwLock};
        use std::time::{Duration, Instant};

        struct StubProvider {
            trace: Vec<f32>,
            spikes: Vec<Vec<SampleIndex>>,
            n_samples: u64,
            sr: f32,
        }
        impl DataProvider for StubProvider {
            type Label = u8;
            fn sample_rate(&self) -> f32 {
                self.sr
            }
            fn n_channels(&self) -> u32 {
                2
            }
            fn n_samples(&self) -> SampleIndex {
                SampleIndex(self.n_samples)
            }
            fn n_clusters(&self) -> u32 {
                self.spikes.len() as u32
            }
            fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
                self.spikes
                    .get(cluster.0 as usize)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
            }
            fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
                let begin = start.0 as usize * 2;
                let end = begin.saturating_add(len as usize * 2);
                let samples = self.trace.get(begin..end).map_or(&[][..], |s| s);
                TraceSlice {
                    start,
                    n_channels: 2,
                    samples: TraceSamples::F32(samples),
                }
            }
            fn initial_labels(&self) -> Vec<Self::Label> {
                vec![0; self.spikes.len()]
            }
        }

        let n_samples = 4_000usize;
        let mut trace = vec![0.0f32; n_samples * 2];
        for (sample, amp) in [(1000usize, 10.0f32), (2000, 20.0), (3000, 40.0)] {
            trace[sample * 2] = amp;
            trace[sample * 2 + 1] = -amp;
        }
        let provider = StubProvider {
            trace,
            spikes: vec![vec![
                SampleIndex(1000),
                SampleIndex(2000),
                SampleIndex(3000),
            ]],
            n_samples: n_samples as u64,
            sr: 1_000.0,
        };
        let dir = tempfile::tempdir().unwrap();
        let journal = Journal::open(&dir.path().join("j.jsonl")).unwrap();
        let session = Arc::new(RwLock::new(Session::new(provider, journal)));
        let ctx = egui::Context::default();
        let jobs = JobCtx {
            session: Arc::clone(&session),
            egui: ctx.clone(),
        };

        let mut cache = WaveformCache::default();
        let mut params = WaveformParams {
            source: WaveformSource::Sampled,
            ..Default::default()
        };
        let link = FeatureLink::default();
        let mut brushes = crate::brush::Brushes {
            time: TimeBrush::new(1.5, 3.0),
            ..Default::default()
        };
        let geometry = [[0.0, 0.0], [0.0, 20.0]];
        let mut actions = Vec::new();

        // Repeated frames in Sampled mode call `cache.clear_all()` every frame
        // because `all_scope_matches` is false; `time_brush` must still settle.
        let deadline = Instant::now() + Duration::from_secs(5);
        while cache.time_brush_current().is_none() && Instant::now() < deadline {
            let guard = session.read().unwrap();
            let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::CentralPanel::default().show_inside(ui, |ui| {
                    waveform_view_with_jobs(
                        ui,
                        &guard,
                        &[ClusterId(0)],
                        &geometry,
                        &[],
                        &mut cache,
                        &mut params,
                        &link,
                        &brushes,
                        &jobs,
                        &mut actions,
                    );
                });
            });
            drop(guard);
            if cache.time_brush_current().is_none() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        let res = cache
            .time_brush_current()
            .expect("Sampled + TimeBrush must settle despite per-frame clear_all()");
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].1, 2);

        // Calling `clear_all()` directly must not discard a settled time_brush result.
        cache.clear_all();
        assert!(cache.time_brush_current().is_some());

        // Clearing `brushes.time` cancels `time_brush` on the next frame.
        brushes.time = None;
        {
            let guard = session.read().unwrap();
            let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::CentralPanel::default().show_inside(ui, |ui| {
                    waveform_view_with_jobs(
                        ui,
                        &guard,
                        &[ClusterId(0)],
                        &geometry,
                        &[],
                        &mut cache,
                        &mut params,
                        &link,
                        &brushes,
                        &jobs,
                        &mut actions,
                    );
                });
            });
        }
        assert!(cache.time_brush_current().is_none());
    }
}
