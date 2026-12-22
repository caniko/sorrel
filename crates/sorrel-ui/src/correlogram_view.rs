//! phy CorrelogramView: auto/cross-correlogram grid with phylib binning.
//!
//! Counts come from `sorrel_compute::correlograms` (phylib-exact: odd bin
//! count centred on lag 0, self-pairs excluded, lag-0 symmetrized) on a
//! worker thread, keyed on selection, curation version and parameters.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use egui::{Color32, Sense, Stroke, Ui};
use sorrel_compute::metrics::correlograms_segmented;
use sorrel_compute::{ccg_baseline, positive_lag_exposure};
use sorrel_data::Session;
use sorrel_io::{ClusterId, DataProvider, SampleIndex, SessionSpan, SpanSource};

use crate::brush::{ccg_cut_button, BrushSource, Brushes, SpikeBrush, SpikeBrushKey};
use crate::jobs::{JobCtx, Memo};
use crate::layout::ViewAction;
use crate::prefs::{CcgBinInspectMode, CcgParams};
use crate::theme::{contrast_text, Theme};
use crate::views::{
    axes, blend, fill_height, grid_colour, int_ticks, param_bar_with_trailing, AxisOpts, TICK_PX,
    X_STRIP, Y_GUTTER,
};

/// phy draws at most this many clusters in the grid.
const MAX_CLUSTERS: usize = 20;
/// phylib `n_spikes_correlograms`: spikes fed to the correlogram, in total.
const MAX_SPIKES: usize = 100_000;
/// Time chunks kept when the selection is over [`MAX_SPIKES`] (phy keeps 20).
const N_CHUNKS: u64 = 20;
/// A kept chunk spans at least this many correlogram windows, so pairs lost
/// at chunk edges stay a small fraction of every lag bin, unless the spike
/// budget allows less time than one such chunk.
const MIN_CHUNK_WINDOWS: u64 = 20;
const HOVER_DEBOUNCE: Duration = Duration::from_millis(60);
const BIN_CACHE_CAP: usize = 16;
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IndexedTrain {
    pub times: Vec<SampleIndex>,
    pub locals: Vec<u32>,
}

struct BorrowedTrain<'a> {
    times: &'a [SampleIndex],
    ranges: Vec<Range<usize>>,
    locals: Option<&'a [u32]>,
}

impl<'a> BorrowedTrain<'a> {
    fn in_span(times: &'a [SampleIndex], span: &SessionSpan) -> Self {
        let ranges = if span.source == SpanSource::Trace {
            std::iter::once(0..times.len()).collect()
        } else {
            span.intervals()
                .map(|(lo, hi)| {
                    times.partition_point(|&t| t < lo)..times.partition_point(|&t| t < hi)
                })
                .filter(|range| !range.is_empty())
                .collect()
        };
        Self {
            times,
            ranges,
            locals: None,
        }
    }

    fn kept_ranges<'b>(
        &'b self,
        chunks: Option<&'b [(u64, u64)]>,
    ) -> impl Iterator<Item = Range<usize>> + 'b {
        self.ranges.iter().flat_map(move |range| {
            let samples = &self.times[range.clone()];
            let full = chunks.is_none().then(|| range.clone());
            full.into_iter()
                .chain(chunks.into_iter().flatten().filter_map(move |&(a, b)| {
                    let lo = samples.partition_point(|t| t.0 < a);
                    let hi = samples.partition_point(|t| t.0 < b);
                    (lo < hi).then_some(range.start + lo..range.start + hi)
                }))
        })
    }

    fn local(&self, i: usize) -> u32 {
        self.locals.map_or(i as u32, |locals| locals[i])
    }

    fn len(&self) -> usize {
        self.ranges.iter().map(Range::len).sum()
    }
}

/// One finished computation; carries the parameters it was computed for so
/// a stale grid (shown while a new one computes) still draws consistently.
pub struct CcgData {
    generation: u64,
    version: u64,
    clusters: Vec<ClusterId>,
    bin_ms: f32,
    window_ms: f32,
    sample_rate: f64,
    bin_samples: u64,
    half: usize,
    trains: Vec<IndexedTrain>,
    segment_starts: Vec<u64>,
    /// `counts[i][j][k]`: spikes of `j` after a spike of `i` at lag bin `k`.
    counts: Vec<Vec<Vec<u32>>>,
    /// Spikes actually used per cluster (after subsampling).
    n_used: Vec<usize>,
    /// Fraction of the recording the kept chunks cover (1 = every spike).
    coverage: f64,
    /// Seconds the used spikes come from: the baseline's duration.
    duration_s: f64,
    /// Shared-window baselines, absent per cell when exposure is insufficient.
    /// Traces use `duration_s` instead of this matrix.
    baselines: Option<Vec<Vec<Option<f64>>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CcgBin {
    pub row: ClusterId,
    pub col: ClusterId,
    pub bin: usize,
}

pub(crate) fn canonical_bin(row: ClusterId, col: ClusterId, bin: usize, half: usize) -> CcgBin {
    if row == col {
        CcgBin {
            row,
            col,
            bin: half + bin.abs_diff(half),
        }
    } else if row > col {
        CcgBin {
            row: col,
            col: row,
            bin: 2 * half - bin,
        }
    } else {
        CcgBin { row, col, bin }
    }
}

pub(crate) struct CcgBinExtract {
    pub pair_count: u64,
    pub unique_spikes: usize,
    pub brush: Option<SpikeBrush>,
}

#[derive(Clone, Copy)]
pub(crate) struct CcgBinSpec {
    bin: CcgBin,
    bin_samples: u64,
    half: usize,
    version: u64,
    pub(crate) coverage: f64,
}

impl CcgBinSpec {
    pub(crate) fn extract_live<P: DataProvider>(self, session: &Session<P>) -> Option<SpikeBrush> {
        let full_train = |cluster| {
            let span = session.unit_span(cluster);
            let borrowed = BorrowedTrain::in_span(session.spike_times(cluster), &span);
            let (times, locals) = borrowed
                .kept_ranges(None)
                .flatten()
                .map(|i| (borrowed.times[i], borrowed.local(i)))
                .unzip();
            IndexedTrain { times, locals }
        };
        let row = full_train(self.bin.row);
        let col = (self.bin.row != self.bin.col).then(|| full_train(self.bin.col));
        extract_bin_spikes_from_trains(
            self,
            &row,
            col.as_ref().unwrap_or(&row),
            &segment_starts(&session.provider),
        )
        .brush
    }
}

pub(crate) fn extract_bin_spikes(
    data: &CcgData,
    ri: usize,
    ci: usize,
    bin: usize,
) -> CcgBinExtract {
    let spec = data.bin_spec(CcgBin {
        row: data.clusters[ri],
        col: data.clusters[ci],
        bin,
    });
    extract_bin_spikes_from_trains(
        spec,
        &data.trains[ri],
        &data.trains[ci],
        &data.segment_starts,
    )
}

/// For each A, find its contiguous range of B partners. All three cursors
/// only move forward, so even a bin with billions of pairs takes linear time.
fn extract_bin_spikes_from_trains(
    spec: CcgBinSpec,
    row_train: &IndexedTrain,
    col_train: &IndexedTrain,
    mut starts: &[u64],
) -> CcgBinExtract {
    let CcgBin { row, col, bin } = spec.bin;
    let diag = row == col;
    let (a_id, a, b_id, b) = if bin < spec.half && !diag {
        (col, col_train, row, row_train)
    } else {
        (row, row_train, col, col_train)
    };
    let width = u128::from(spec.bin_samples);
    let lower = bin.abs_diff(spec.half) as u128 * width;
    let upper = lower + width;
    let symmetric = !diag && bin == spec.half;
    let mut a_marked = vec![false; a.times.len()];
    let mut b_marked = vec![false; b.times.len()];
    let (mut lo, mut hi, mut mark_cursor) = (0, 0, 0);
    let mut pair_count = 0u64;
    let mut segment_start = 0;
    for (i, &t) in a.times.iter().enumerate() {
        while let Some((&start, rest)) = starts.split_first() {
            if start > t.0 {
                break;
            }
            segment_start = start;
            starts = rest;
        }
        let end = starts.first().map_or(u128::MAX, |&s| u128::from(s));
        let t = u128::from(t.0);
        if diag {
            lo = lo.max(i + 1);
        }
        while lo < b.times.len() {
            let bt = u128::from(b.times[lo].0);
            let too_early = if symmetric {
                bt + width <= t
            } else {
                bt < t + lower
            };
            if !too_early && bt >= u128::from(segment_start) {
                break;
            }
            lo += 1;
        }
        hi = hi.max(lo);
        while hi < b.times.len() && u128::from(b.times[hi].0) < end.min(t + upper) {
            hi += 1;
        }
        if lo < hi {
            pair_count = pair_count.saturating_add((hi - lo) as u64);
            a_marked[i] = true;
            mark_cursor = mark_cursor.max(lo);
            b_marked[mark_cursor..hi].fill(true);
            mark_cursor = hi;
        }
    }
    if diag {
        for (a, &b) in a_marked.iter_mut().zip(&b_marked) {
            *a |= b;
        }
    }
    let mut buckets = vec![(a_id, marked_locals(a, a_marked))];
    if !diag {
        buckets.push((b_id, marked_locals(b, b_marked)));
    }
    let brush = SpikeBrush::new(BrushSource::CcgBin, spec.version, buckets);
    let unique_spikes = brush.as_ref().map_or(0, SpikeBrush::len);
    CcgBinExtract {
        pair_count,
        unique_spikes,
        brush,
    }
}

fn marked_locals(train: &IndexedTrain, marks: Vec<bool>) -> Vec<u32> {
    train
        .locals
        .iter()
        .copied()
        .zip(marks)
        .filter_map(|(local, marked)| marked.then_some(local))
        .collect()
}

type CcgKey = (Vec<ClusterId>, u64, f32, f32);

#[derive(Clone, Copy)]
struct CcgActiveBrush {
    spec: CcgBinSpec,
    brush_key: SpikeBrushKey,
}

fn owns(active: CcgActiveBrush, brushes: &Brushes) -> bool {
    brushes
        .spikes
        .as_ref()
        .is_some_and(|b| b.key() == active.brush_key)
}

#[derive(Clone, Copy)]
struct BinHit {
    ri: usize,
    ci: usize,
    bin: usize,
    canonical: CcgBin,
}

impl CcgData {
    fn bin_spec(&self, bin: CcgBin) -> CcgBinSpec {
        CcgBinSpec {
            bin,
            bin_samples: self.bin_samples,
            half: self.half,
            version: self.version,
            coverage: self.coverage,
        }
    }

    fn matches_request(&self, version: u64, p: &CcgParams) -> bool {
        (self.version, self.bin_ms, self.window_ms) == (version, p.bin_ms, p.window_ms)
    }

    fn bin_hit(
        &self,
        version: u64,
        n_real: usize,
        ri: usize,
        ci: usize,
        bin: usize,
    ) -> Option<BinHit> {
        (self.version == version && ri < n_real && ci < n_real && self.counts[ri][ci][bin] != 0)
            .then(|| BinHit {
                ri,
                ci,
                bin,
                canonical: canonical_bin(self.clusters[ri], self.clusters[ci], bin, self.half),
            })
    }
}

/// Job-backed correlogram memo (selection, curation version, bin, window).
#[derive(Default)]
pub struct CcgCache {
    memo: Memo<CcgKey, Arc<CcgData>>,
    generation: Option<u64>,
    real_key: Option<CcgKey>,
    pinned: Option<CcgActiveBrush>,
    hover_preview: Option<CcgActiveBrush>,
    hover_pending: Option<(u64, CcgBin, Instant)>,
    suppressed_hover: Option<CcgBin>,
    bin_cache: Vec<((u64, CcgBin), CcgBinExtract)>,
}

impl CcgCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&mut self) {
        self.memo.cancel();
        self.hover_pending = None;
    }

    pub(crate) fn is_pinned_brush(&self, brushes: &Brushes) -> bool {
        self.pinned.is_some_and(|pin| owns(pin, brushes))
    }

    pub(crate) fn active_bin_spec(&self, brushes: &Brushes) -> Option<CcgBinSpec> {
        self.pinned
            .or(self.hover_preview)
            .filter(|&active| owns(active, brushes))
            .map(|active| active.spec)
    }

    /// Reconcile even when the pane is hidden. A ghost changes the grid, not
    /// the real selection or the identity of a pinned diagnostic brush.
    pub(crate) fn reconcile_external(
        &mut self,
        real_selection: &[ClusterId],
        version: u64,
        p: &CcgParams,
        brushes: &mut Brushes,
    ) -> bool {
        let mut cleared = false;
        if self.real_key.as_ref().is_none_or(|(sel, v, bin, window)| {
            sel != real_selection || (*v, *bin, *window) != (version, p.bin_ms, p.window_ms)
        }) {
            cleared |= clear_active(&mut self.pinned, brushes);
            cleared |= clear_active(&mut self.hover_preview, brushes);
            self.hover_pending = None;
            self.suppressed_hover = None;
            self.real_key = Some((real_selection.to_vec(), version, p.bin_ms, p.window_ms));
        }
        let shown = effective_real_clusters(real_selection);
        if self.pinned.is_some_and(|pin| {
            !shown.contains(&pin.spec.bin.row) || !shown.contains(&pin.spec.bin.col)
        }) {
            cleared |= clear_active(&mut self.pinned, brushes);
        }
        cleared | self.reconcile(self.generation, p.bin_inspect, brushes)
    }

    /// Return true if an owned brush was cleared, so panes drawn earlier repaint.
    fn reconcile(
        &mut self,
        generation: Option<u64>,
        mode: CcgBinInspectMode,
        brushes: &mut Brushes,
    ) -> bool {
        let mut cleared = false;
        for active in [&mut self.pinned, &mut self.hover_preview] {
            if let Some(prev) = active.filter(|&a| !owns(a, brushes)) {
                self.suppressed_hover = Some(prev.spec.bin);
                self.hover_pending = None;
                *active = None;
            }
        }
        if self.generation != generation {
            cleared |= clear_active(&mut self.hover_preview, brushes);
            self.hover_pending = None;
            self.bin_cache.retain(|((g, _), _)| Some(*g) == generation);
            self.generation = generation;
        }
        if mode == CcgBinInspectMode::Click {
            cleared |= clear_active(&mut self.hover_preview, brushes);
            self.hover_pending = None;
            self.suppressed_hover = None;
        }
        cleared
    }

    fn cached(&self, generation: u64, bin: CcgBin) -> Option<&CcgBinExtract> {
        self.bin_cache
            .iter()
            .find(|(key, _)| *key == (generation, bin))
            .map(|(_, entry)| entry)
    }

    fn activate(
        &mut self,
        data: &CcgData,
        hit: BinHit,
        brushes: &mut Brushes,
    ) -> Option<CcgActiveBrush> {
        let key = (data.generation, hit.canonical);
        let entry = if let Some(i) = self.bin_cache.iter().position(|(k, _)| *k == key) {
            self.bin_cache.remove(i)
        } else {
            if self.bin_cache.len() == BIN_CACHE_CAP {
                self.bin_cache.remove(0);
            }
            (key, extract_bin_spikes(data, hit.ri, hit.ci, hit.bin))
        };
        let active = entry.1.brush.as_ref().map(|brush| {
            brushes.spikes = Some(brush.clone());
            CcgActiveBrush {
                spec: data.bin_spec(hit.canonical),
                brush_key: brush.key(),
            }
        });
        self.bin_cache.push(entry);
        active
    }

    fn interact(
        &mut self,
        data: &CcgData,
        brushes: &mut Brushes,
        mode: CcgBinInspectMode,
        (hit, clicked): (Option<BinHit>, bool),
        now: Instant,
        ctx: &egui::Context,
    ) {
        if clicked {
            match hit {
                Some(hit) if self.pinned.is_some_and(|a| a.spec.bin == hit.canonical) => {
                    clear_active(&mut self.pinned, brushes);
                    self.suppressed_hover = Some(hit.canonical);
                }
                Some(hit) => {
                    self.pinned = self.activate(data, hit, brushes);
                    self.hover_preview = None;
                    self.hover_pending = None;
                    self.suppressed_hover = None;
                }
                None => {
                    clear_active(&mut self.pinned, brushes);
                    clear_active(&mut self.hover_preview, brushes);
                    self.hover_pending = None;
                    self.suppressed_hover = None;
                }
            }
            ctx.request_repaint();
            return;
        }
        if mode != CcgBinInspectMode::Hover || self.pinned.is_some() {
            return;
        }
        let bin = hit.map(|h| h.canonical);
        if self.suppressed_hover != bin {
            self.suppressed_hover = None;
        }
        if self
            .hover_preview
            .is_some_and(|active| Some(active.spec.bin) != bin)
        {
            clear_active(&mut self.hover_preview, brushes);
            ctx.request_repaint();
        }
        let Some(hit) = hit.filter(|h| {
            Some(h.canonical) != self.suppressed_hover
                && !brushes
                    .spikes
                    .as_ref()
                    .is_some_and(|b| b.source != BrushSource::CcgBin)
        }) else {
            self.hover_pending = None;
            return;
        };
        if self.hover_preview.is_some() {
            return;
        }
        let started = match self.hover_pending {
            Some((g, bin, started)) if (g, bin) == (data.generation, hit.canonical) => started,
            _ => {
                self.hover_pending = Some((data.generation, hit.canonical, now));
                now
            }
        };
        let remaining = HOVER_DEBOUNCE.saturating_sub(now.saturating_duration_since(started));
        if remaining.is_zero() {
            self.hover_pending = None;
            self.hover_preview = self.activate(data, hit, brushes);
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(remaining);
        }
    }

    /// The grid for `key` if ready, else the previous one for the same
    /// clusters (stale but consistent) plus whether a job is running.
    fn ensure<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        clusters: &[ClusterId],
        p: &CcgParams,
        jobs: &JobCtx<Session<P>>,
    ) -> Option<Arc<CcgData>> {
        let req_version = session.version();
        let key = (clusters.to_vec(), req_version, p.bin_ms, p.window_ms);
        let (cl, bin_ms, window_ms) = (clusters.to_vec(), p.bin_ms, p.window_ms);
        let shared = Arc::clone(&jobs.session);
        let cur = self
            .memo
            .ensure_owned_optional(key, jobs.repaint(), move |cancel| {
                let CcgInput {
                    sr,
                    span,
                    unit_spans,
                    chunks,
                    trains,
                    segment_starts,
                    n_full,
                } = ccg_input(&shared, &cl, req_version, window_ms, cancel)?;
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let n_samples = span.duration_samples();
                let refs: Vec<&[SampleIndex]> = trains.iter().map(|t| t.times.as_slice()).collect();
                let bin_s = f64::from(bin_ms) / 1e3;
                let window_s = f64::from(window_ms) / 1e3;
                let (bin_samples, half) = bin_geometry(f64::from(sr), bin_s, window_s);
                let covered = chunks.as_ref().map_or(n_samples, |ch| {
                    ch.iter()
                        .flat_map(|&(a, b)| {
                            span.intervals()
                                .map(move |(lo, hi)| b.min(hi.0).saturating_sub(a.max(lo.0)))
                        })
                        .sum()
                });
                let n_used: Vec<_> = refs.iter().map(|t| t.len()).collect();
                let coverage = if n_samples == 0 {
                    1.0
                } else {
                    covered as f64 / n_samples.max(1) as f64
                };
                // The cap can thin a burst even when chunks cover every sample.
                let coverage = if n_used.iter().sum::<usize>() < n_full {
                    coverage.min(1.0_f64.next_down())
                } else {
                    coverage
                };
                let baselines = (span.source != SpanSource::Trace).then(|| {
                    let unit_spans = if let Some(chunks) = &chunks {
                        let kept = SessionSpan::from_intervals(
                            chunks.iter().map(|&(a, b)| (a.into(), b.into())).collect(),
                            span.source,
                        );
                        unit_spans.iter().map(|s| s.intersect(&kept)).collect()
                    } else {
                        unit_spans
                    };
                    interval_baselines(&unit_spans, &refs, bin_s, window_s, f64::from(sr))
                });
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let counts = correlograms_segmented(&refs, sr, bin_s, window_s, &segment_starts);
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                Some(Arc::new(CcgData {
                    generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
                    version: req_version,
                    counts,
                    n_used,
                    clusters: cl,
                    bin_ms,
                    window_ms,
                    sample_rate: f64::from(sr),
                    bin_samples,
                    half,
                    trains,
                    segment_starts,
                    coverage,
                    duration_s: covered as f64 / sr as f64,
                    baselines,
                }))
            })
            .cloned();
        cur.or_else(|| self.memo.last().filter(|d| d.clusters == clusters).cloned())
    }

    pub fn pending(&self) -> bool {
        self.memo.pending()
    }

    #[cfg(test)]
    pub(crate) fn pin_test_bin<P: DataProvider>(
        &mut self,
        selection: &[ClusterId],
        params: &CcgParams,
        jobs: &JobCtx<Session<P>>,
        brushes: &mut Brushes,
    ) {
        let version = {
            let session = crate::jobs::read(&jobs.session);
            let version = session.version();
            self.reconcile_external(selection, version, params, brushes);
            self.ensure(&session, selection, params, jobs);
            version
        };
        self.memo.settle_test_job();
        let data = Arc::clone(self.memo.last().unwrap());
        let hit = data
            .bin_hit(version, selection.len(), 0, 0, data.half)
            .unwrap();
        self.pinned = self.activate(&data, hit, brushes);
    }
}

struct CcgInput {
    sr: f32,
    span: SessionSpan,
    unit_spans: Vec<SessionSpan>,
    chunks: Option<Chunks>,
    trains: Vec<IndexedTrain>,
    segment_starts: Vec<u64>,
    n_full: usize,
}

fn segment_starts(provider: &impl DataProvider) -> Vec<u64> {
    provider
        .generative()
        .map(|m| {
            m.segments()
                .iter()
                .skip(1)
                .map(|s| s.start_sample)
                .collect()
        })
        .unwrap_or_default()
}

/// The only work done under the read lock. No owned train ever contains
/// more than its share of MAX_SPIKES, even when a one-sample burst is thinned.
fn ccg_input<P: DataProvider>(
    shared: &RwLock<Session<P>>,
    clusters: &[ClusterId],
    req_version: u64,
    window_ms: f32,
    cancel: &AtomicBool,
) -> Option<CcgInput> {
    let s = crate::jobs::read(shared);
    if s.version() != req_version || cancel.load(Ordering::Relaxed) {
        return None;
    }
    let sr = s.provider.sample_rate().max(1.0);
    let span = s.provider.session_span();
    let window = (f64::from(window_ms) / 1e3 * f64::from(sr)).ceil() as u64;
    let unit_spans: Vec<_> = clusters.iter().map(|&c| s.unit_span(c)).collect();
    let borrowed: Vec<_> = clusters
        .iter()
        .zip(&unit_spans)
        .map(|(&c, span)| BorrowedTrain::in_span(s.spike_times(c), span))
        .collect();
    let n_full = borrowed.iter().map(BorrowedTrain::len).sum();
    let (chunks, trains) = sample_trains(&borrowed, &span, MAX_SPIKES, window, cancel)?;
    let segment_starts = segment_starts(&s.provider);
    drop(s);
    Some(CcgInput {
        sr,
        span,
        unit_spans,
        chunks,
        trains,
        segment_starts,
        n_full,
    })
}

fn clear_active(active: &mut Option<CcgActiveBrush>, brushes: &mut Brushes) -> bool {
    let owned = active.take().is_some_and(|a| owns(a, brushes));
    if owned {
        brushes.spikes = None;
    }
    owned
}

/// `[start, end)` sample ranges to keep when `total` spikes exceed `max`, or
/// `None` to keep every spike.
///
/// Like phy's spike selector for correlograms, this keeps *every* spike inside
/// a few evenly spaced time chunks rather than every n-th spike. Thinning a
/// train by a stride removes short intervals (consecutive kept spikes are n
/// intervals apart), which empties the bins around lag 0 and makes a
/// contaminated or noise cluster look refractory. Chunks keep all short-lag
/// pairs inside them. The chunks are shared by every cluster in the grid, so
/// cross-correlograms compare the same stretches of time.
pub(crate) fn time_chunks(
    n_samples: u64,
    total: usize,
    max: usize,
    window_samples: u64,
) -> Option<Vec<(u64, u64)>> {
    if total <= max || n_samples == 0 {
        return None;
    }
    let keep = (n_samples as f64 * max as f64 / total as f64) as u64;
    let min_len = window_samples.max(1).saturating_mul(MIN_CHUNK_WINDOWS);
    // Fewer, longer chunks when the kept time is short, never below one.
    let k = N_CHUNKS.min(keep / min_len.max(1)).max(1);
    let len = (keep / k).clamp(1, n_samples);
    let stride = n_samples / k;
    Some(
        (0..k)
            .map(|i| {
                // Centre each chunk in its share of the recording.
                let start = (i * stride + stride.saturating_sub(len) / 2).min(n_samples - len);
                (start, start + len)
            })
            .collect(),
    )
}

/// `[start, end)` sample ranges, ascending.
type Chunks = Vec<(u64, u64)>;

/// `trains` restricted to shared [`time_chunks`] holding at most `max` spikes
/// in total. Chunks are sized from the average rate, so when bursts put more
/// than `max` spikes inside them the kept time shrinks by the overshoot.
fn sample_trains(
    trains: &[BorrowedTrain<'_>],
    span: &SessionSpan,
    max: usize,
    window_samples: u64,
    cancel: &AtomicBool,
) -> Option<(Option<Chunks>, Vec<IndexedTrain>)> {
    let total: usize = trains.iter().map(BorrowedTrain::len).sum();
    let mut budget = max;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let chunks = time_chunks(span.duration_samples(), total, budget, window_samples).map(
            |mut chunks| {
                for (start, end) in &mut chunks {
                    *start = span.sample_at_offset(*start).0;
                    *end = span.sample_at_offset(*end - 1).0.saturating_add(1);
                }
                chunks
            },
        );
        // Count by binary search; copy only the accepted chunks.
        let n: usize = match chunks.as_deref() {
            None => total,
            Some(ch) => trains
                .iter()
                .flat_map(|t| t.kept_ranges(Some(ch)))
                .map(|r| r.len())
                .sum(),
        };
        if n <= max || budget <= 1 {
            let mut state = ((n as u64) << 32) ^ max as u64;
            let (mut left, mut need) = (n, n.min(max));
            let mut kept = Vec::with_capacity(trains.len());
            for t in trains {
                let mut out = IndexedTrain {
                    times: Vec::new(),
                    locals: Vec::new(),
                };
                for i in t.kept_ranges(chunks.as_deref()).flatten() {
                    if left.is_multiple_of(4096) && cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    // Uniform cap draw over the flattened surviving ranges.
                    if need == left
                        || (need > 0 && next_u64(&mut state) % (left as u64) < need as u64)
                    {
                        out.times.push(t.times[i]);
                        out.locals.push(t.local(i));
                        need -= 1;
                    }
                    left -= 1;
                }
                kept.push(out);
            }
            return Some((chunks, kept));
        }
        budget = next_budget(budget, max, n);
    }
}

/// The cap is a hard bound: a burst denser than `max` inside a chunk the
/// budget cannot shrink any further (down to one sample) still holds more
/// spikes than advertised. Keep a uniformly random `max` of the survivors,
/// spread across the trains, so spikes sharing a sample survive together as
/// often as any other pair; a stride would drop every zero-lag partner.
/// Seeded from the counts, so the same selection is drawn frame after frame.
#[cfg(test)]
fn thin_to_cap(kept: Vec<IndexedTrain>, max: usize) -> Vec<IndexedTrain> {
    let total: usize = kept.iter().map(|t| t.times.len()).sum();
    if total <= max {
        return kept;
    }
    // Selection sampling over the flattened trains: each survivor is taken
    // with probability `need / left`, so every `max`-subset of `total` is
    // equally likely and the trains come back in ascending order.
    let mut state = ((total as u64) << 32) ^ max as u64;
    let (mut left, mut need) = (total, max);
    kept.into_iter()
        .map(|train| {
            let (times, locals) = train
                .times
                .into_iter()
                .zip(train.locals)
                .filter(|_| {
                    let pick = need > 0 && next_u64(&mut state) % (left as u64) < need as u64;
                    left -= 1;
                    need -= usize::from(pick);
                    pick
                })
                .unzip();
            IndexedTrain { times, locals }
        })
        .collect()
}

/// SplitMix64 step: tiny, good enough for the cap draw.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The budget after a pass kept `n > max` spikes: shrunk by the overshoot and
/// by at least a tenth, so a near-cap burst takes a few dozen passes, not one
/// per spike.
fn next_budget(budget: usize, max: usize, n: usize) -> usize {
    ((budget as f64 * max as f64 / n as f64) as usize).min(budget * 9 / 10)
}

/// Spikes of an ascending train in `[a, b)`.
fn count_in(times: &[SampleIndex], a: u64, b: u64) -> usize {
    times.partition_point(|t| t.0 < b) - times.partition_point(|t| t.0 < a)
}

/// Maximum sample lag counted by [`sorrel_compute::correlograms`].
fn bin_geometry(sr: f64, bin_s: f64, window_s: f64) -> (u64, usize) {
    let (bin_s, window_s) = (bin_s.clamp(1e-5, 1e5), window_s.clamp(1e-5, 1e5));
    let bin = ((sr * bin_s) as u64).max(1);
    let half = (0.5 * window_s / bin_s) as usize;
    (bin, half)
}

fn interval_baselines(
    spans: &[SessionSpan],
    trains: &[&[SampleIndex]],
    bin_s: f64,
    window_s: f64,
    sr: f64,
) -> Vec<Vec<Option<f64>>> {
    let (bin, half) = bin_geometry(sr, bin_s, window_s);
    let max_lag = (half as u64 + 1).saturating_mul(bin).saturating_sub(1);
    // A single line is useful only if the mean overlap across the counted
    // lag window is close to the zero-lag (recorded) exposure.
    let flat_duration = |span: &SessionSpan| {
        let samples = span.recorded_samples() as f64;
        (samples > 0.0
            && (max_lag == 0
                || positive_lag_exposure(span, max_lag) as f64 >= 0.9 * samples * max_lag as f64))
            .then_some(samples / sr)
    };
    let mut baselines = vec![vec![None; spans.len()]; spans.len()];
    for (i, span) in spans.iter().enumerate() {
        baselines[i][i] = flat_duration(span)
            .map(|duration| ccg_baseline(trains[i].len(), trains[i].len(), bin_s, duration));
        for j in i + 1..spans.len() {
            // A flat near-zero-lag reference is only meaningful where both
            // units were observed. Spikes outside the shared window cannot
            // estimate either rate within it.
            let shared = span.intersect(&spans[j]);
            let Some(duration) = flat_duration(&shared) else {
                continue;
            };
            let n = |k: usize| {
                shared
                    .intervals()
                    .map(|(a, b)| count_in(trains[k], a.0, b.0))
                    .sum()
            };
            let baseline = Some(ccg_baseline(n(i), n(j), bin_s, duration));
            baselines[i][j] = baseline;
            baselines[j][i] = baseline;
        }
    }
    baselines
}

/// The spikes of an ascending train that fall inside `chunks` (all of them
/// when `chunks` is `None`).
#[cfg(test)]
fn in_chunks(train: &IndexedTrain, chunks: Option<&[(u64, u64)]>) -> IndexedTrain {
    let Some(chunks) = chunks else {
        return train.clone();
    };
    let mut times = Vec::new();
    let mut locals = Vec::new();
    for &(a, b) in chunks {
        let lo = train.times.partition_point(|t| t.0 < a);
        let hi = train.times.partition_point(|t| t.0 < b);
        times.extend_from_slice(&train.times[lo..hi]);
        locals.extend_from_slice(&train.locals[lo..hi]);
    }
    IndexedTrain { times, locals }
}

/// phy status text: `f'{window:.1f} ms ({bin:.1f} ms)'`.
pub(crate) fn ccg_caption(window_ms: f32, bin_ms: f32) -> String {
    format!("{window_ms:.1} ms ({bin_ms:.1} ms)")
}

/// Keep parameters in a range the compute and the plot can take.
pub(crate) fn clamp_params(p: &mut CcgParams) {
    let fin = |x: f32, lo: f32, hi: f32, d: f32| if x.is_finite() { x.clamp(lo, hi) } else { d };
    p.bin_ms = fin(p.bin_ms, 0.1, 1000.0, 1.0);
    p.window_ms = fin(p.window_ms, 1.0, 5000.0, 50.0).max(p.bin_ms);
}

/// Top of the y axis: the cell's own max (per-cell) or the grid's (uniform),
/// never below the baseline, with 15% headroom.
pub(crate) fn y_top(cell_max: u32, global_max: u32, baseline: f64, uniform: bool) -> f32 {
    let m = if uniform { global_max } else { cell_max };
    (m as f32).max(baseline as f32).max(1.0) * 1.15
}

/// Product of ×1.1 steps (wheel up) / ÷1.1 steps (wheel down) from wheel
/// events while the pane is hovered with Ctrl (`ctrl`) or Alt held. 1.0
/// when idle. Read from raw events: egui turns Ctrl+wheel into zoom.
pub(crate) fn wheel_scale(ui: &Ui, ctrl: bool) -> f32 {
    if !ui.rect_contains_pointer(ui.clip_rect()) {
        return 1.0;
    }
    ui.input(|i| {
        i.events
            .iter()
            .filter_map(|e| match e {
                egui::Event::MouseWheel {
                    delta, modifiers, ..
                } if if ctrl {
                    modifiers.command && !modifiers.alt
                } else {
                    modifiers.alt && !modifiers.command
                } =>
                {
                    let d = if delta.y != 0.0 { delta.y } else { delta.x };
                    Some(if d > 0.0 {
                        1.1
                    } else if d < 0.0 {
                        1.0 / 1.1
                    } else {
                        1.0
                    })
                }
                _ => None,
            })
            .product()
    })
}

/// Cells are never smaller than this; past it the grid scrolls.
const MIN_CELL: f32 = 120.0;

/// Refractory band: stronger on the light background.
pub(crate) fn band_fill(theme: &Theme) -> Color32 {
    theme
        .danger
        .gamma_multiply(if theme.dark { 0.30 } else { 0.35 })
}

/// Independent-firing baseline: stronger than the gridlines in both themes.
fn baseline_colour(theme: &Theme) -> Color32 {
    blend(
        theme.plot_bg,
        theme.text,
        if theme.dark { 0.75 } else { 0.9 },
    )
}

/// Rounded label chip with its top-left at `pos`; text contrasts the fill.
fn chip(painter: &egui::Painter, pos: egui::Pos2, text: &str, bg: Color32) -> egui::Rect {
    let fg = contrast_text(bg);
    let g = painter.layout_no_wrap(text.to_owned(), egui::FontId::proportional(TICK_PX), fg);
    let r = egui::Rect::from_min_size(pos, g.size() + egui::vec2(10.0, 4.0));
    painter.rect_filled(r, 3.0, bg);
    painter.galley(r.min + egui::vec2(5.0, 2.0), g, fg);
    r
}

/// One row: window inline, the rest behind the gear.
fn header(ui: &mut Ui, p: &mut CcgParams, pinned: Option<&SpikeBrush>) -> Option<SpikeBrushKey> {
    let caption = format!("ACG/CCG · {}", ccg_caption(p.window_ms, p.bin_ms));
    let (window, bin, uniform, inspect) = (
        &mut p.window_ms,
        &mut p.bin_ms,
        &mut p.uniform,
        &mut p.bin_inspect,
    );
    let mut cut = None;
    param_bar_with_trailing(
        ui,
        &caption,
        |ui| {
            ui.label("window");
            ui.add(
                egui::DragValue::new(window)
                    .speed(1.0)
                    .range(1.0..=5000.0)
                    .suffix(" ms"),
            );
        },
        |ui| {
            egui::Grid::new("ccg_params").show(ui, |ui| {
                ui.label("bin");
                ui.add(
                    egui::DragValue::new(bin)
                        .speed(0.1)
                        .range(0.1..=1000.0)
                        .suffix(" ms"),
                );
                ui.end_row();
            });
            ui.checkbox(uniform, "uniform").on_hover_text(format!(
                "One y scale for every cell instead of per-cell ({})",
                crate::settings::hint(ui.ctx(), "ccg.normalize")
            ));
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("bin spikes");
                ui.selectable_value(inspect, CcgBinInspectMode::Click, "Click")
                    .on_hover_text("Click a bar to highlight its spikes in other views.");
                ui.selectable_value(inspect, CcgBinInspectMode::Hover, "Hover")
                    .on_hover_text(
                        "Pause over a bar to preview its spikes. Click to keep the highlight.",
                    );
            });
        },
        |ui| {
            cut = pinned
                .filter(|brush| ccg_cut_button(ui, brush.spikes.len()))
                .map(SpikeBrush::key);
        },
    );
    cut
}

/// Pairwise correlogram grid for the selected clusters.
///
/// The diagonal renders auto-correlograms (one per cluster); off-diagonal
/// cells render cross-correlograms between row-cluster and column-cluster.
/// Counts follow phylib (see module docs), so they reflect the live
/// (post-curation) bucket assignments.
#[allow(clippy::too_many_arguments)]
pub fn correlogram_grid_view<P: DataProvider>(
    ui: &mut Ui,
    session: &Session<P>,
    selection: &[ClusterId],
    cache: &mut CcgCache,
    jobs: &JobCtx<Session<P>>,
    p: &mut CcgParams,
    brushes: &mut Brushes,
    out: &mut Vec<ViewAction>,
) {
    let theme = Theme::from_ui(ui);
    if selection.is_empty() {
        if cache.reconcile_external(selection, session.version(), p, brushes) {
            ui.ctx().request_repaint();
        }
        ui.label("no selection");
        return;
    }

    // Pane-local keys. Plain `N` is unbound in the global keymap (only
    // Ctrl+N is), so no conflict, but skip it while a text field has focus.
    if ui.rect_contains_pointer(ui.clip_rect()) && !ui.ctx().egui_wants_keyboard_input() {
        let n = crate::settings::consume(ui.ctx(), crate::shortcuts::Scope::Ccg)
            .contains(&crate::shortcuts::Action::CcgNormalize);
        p.uniform ^= n;
    }
    p.window_ms *= wheel_scale(ui, true);
    p.bin_ms *= wheel_scale(ui, false);
    let pinned = brushes
        .spikes
        .as_ref()
        .filter(|_| cache.is_pinned_brush(brushes));
    let cut = header(ui, p, pinned);
    clamp_params(p);
    if cache.reconcile_external(selection, session.version(), p, brushes) {
        ui.ctx().request_repaint();
    }
    if let Some(key) = cut.filter(|_| cache.is_pinned_brush(brushes)) {
        out.push(ViewAction::CutCcgBin(key));
    }

    let shown = effective_real_clusters(selection);
    if selection.len() > shown.len() {
        ui.weak(format!(
            "showing the first {MAX_CLUSTERS} of {} selected clusters",
            selection.len()
        ));
    }
    // A merge candidate hovered in Similar / Suggest joins as a grey ghost
    // row and column (last, so it is part of the cache key's cluster list).
    let n_real = shown.len();
    let ghost = match brushes.ghost {
        Some(crate::brush::Ghost::Merge(g)) if n_real < MAX_CLUSTERS && !shown.contains(&g) => {
            Some(g)
        }
        _ => None,
    };
    let with_ghost: Vec<ClusterId> = shown.iter().copied().chain(ghost).collect();
    let shown = &with_ghost[..];
    let data = cache.ensure(session, shown, p, jobs);
    let generation = data
        .as_ref()
        .filter(|d| d.matches_request(session.version(), p))
        .map(|d| d.generation);
    if cache.reconcile(generation, p.bin_inspect, brushes) {
        ui.ctx().request_repaint();
    }
    let Some(data) = data else {
        crate::profile::view_pending();
        ui.horizontal(|ui| {
            ui.spinner();
            ui.weak("computing correlograms in the background…");
        });
        return;
    };
    if cache.pending() {
        crate::profile::view_pending();
        ui.spinner();
    }
    let n = shown.len();
    let nb = data.counts[0][0].len();
    let half = data.half;
    let bin_ms = data.bin_ms;
    // Bins are centred on 0, so the axis runs half a bin past the last lag.
    let ext = nb as f32 * bin_ms / 2.0;
    let tick_ms = half as f32 * bin_ms;
    let global_max = data
        .counts
        .iter()
        .flatten()
        .flatten()
        .copied()
        .max()
        .unwrap_or(0);
    let bin_s = bin_ms as f64 / 1e3;

    // Every cell's *data area* is dw x dh; the left column adds the y
    // gutter and the bottom row the x strip, so axes labels cost the other
    // cells nothing. Cells are at least MIN_CELL; past that the grid scrolls.
    let gap = 6.0;
    let gaps = gap * (n as f32 - 1.0);
    let header_h = 22.0;
    let pane_w = ui.available_width().max(MIN_CELL);
    let pane_h = fill_height(ui);
    let header_width = shown
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let suffix = if i >= n_real { " (ghost)" } else { "" };
            let name = format!("c{c}{suffix}");
            ui.painter()
                .layout_no_wrap(
                    format!("{name}×{name}"),
                    egui::FontId::proportional(TICK_PX),
                    theme.text,
                )
                .size()
                .x
                + 18.0
        })
        .fold(MIN_CELL, f32::max);
    let dw = ((pane_w - gaps - Y_GUTTER) / n as f32).max(header_width);
    let dh = ((pane_h - gaps - X_STRIP) / n as f32 - header_h).max(MIN_CELL - header_h);
    let total = egui::vec2(
        dw * n as f32 + Y_GUTTER + gaps,
        (header_h + dh) * n as f32 + X_STRIP + gaps,
    );

    egui::ScrollArea::both()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            grid(
                ui,
                &theme,
                &data,
                shown,
                session,
                p,
                total,
                (dw, dh),
                (gap, header_h),
                ext,
                tick_ms,
                global_max,
                bin_s,
                half,
                n_real,
                cache,
                brushes,
            );
        });
}

fn effective_real_clusters(selection: &[ClusterId]) -> &[ClusterId] {
    &selection[..selection.len().min(MAX_CLUSTERS)]
}

/// Paint the grid into a `total`-sized allocation (see the sizing above).
#[allow(clippy::too_many_arguments)]
fn grid<P: DataProvider>(
    ui: &mut Ui,
    theme: &Theme,
    data: &CcgData,
    shown: &[ClusterId],
    session: &Session<P>,
    p: &CcgParams,
    total: egui::Vec2,
    (dw, dh): (f32, f32),
    (gap, header_h): (f32, f32),
    ext: f32,
    tick_ms: f32,
    global_max: u32,
    bin_s: f64,
    half: usize,
    n_real: usize,
    cache: &mut CcgCache,
    brushes: &mut Brushes,
) {
    let refractory_ms = session.refractory().fixed_ms;
    let n = shown.len();
    let nb = data.counts[0][0].len();
    let (rect, resp) = ui.allocate_exact_size(total, Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme.plot_bg);

    let xt = [-tick_ms, 0.0, tick_ms];
    let cell_rects = |ri: usize, ci: usize| {
        let gutter = if ci == 0 { Y_GUTTER } else { 0.0 };
        let left = if ci == 0 {
            rect.left()
        } else {
            rect.left() + Y_GUTTER + ci as f32 * (dw + gap)
        };
        let top = rect.top() + ri as f32 * (header_h + dh + gap);
        (
            egui::Rect::from_min_size(
                egui::pos2(left, top),
                egui::vec2(
                    dw + gutter,
                    header_h + dh + if ri == n - 1 { X_STRIP } else { 0.0 },
                ),
            ),
            egui::Rect::from_min_size(
                egui::pos2(left + gutter, top + header_h),
                egui::vec2(dw, dh),
            ),
        )
    };
    let locate = |pos: egui::Pos2| {
        (0..n).find_map(|ri| {
            (0..n).find_map(|ci| {
                let (cell, data_rect) = cell_rects(ri, ci);
                cell.contains(pos).then(|| {
                    let bin = data_rect.contains(pos).then(|| {
                        (((pos.x - data_rect.left()) / (dw / nb as f32)) as usize).min(nb - 1)
                    });
                    (ri, ci, bin)
                })
            })
        })
    };
    let version = session.version();
    let clicked = resp.clicked() && !ui.input(|i| i.modifiers.any());
    let hovered = resp
        .hover_pos()
        .and_then(locate)
        .and_then(|(ri, ci, bin)| Some((ri, ci, bin?)));
    let current = data.matches_request(version, p);
    let hit = |(ri, ci, bin)| {
        current
            .then(|| data.bin_hit(version, n_real, ri, ci, bin))
            .flatten()
    };
    let hover_hit = hovered.and_then(hit);
    if current {
        let clicked_cell = resp.interact_pointer_pos().and_then(locate);
        // Ghosts are view-only, including on click. The grid margins can unpin.
        if !clicked || !clicked_cell.is_some_and(|(ri, ci, _)| ri >= n_real || ci >= n_real) {
            let target = if clicked {
                clicked_cell.and_then(|(ri, ci, bin)| hit((ri, ci, bin?)))
            } else {
                hover_hit
            };
            cache.interact(
                data,
                brushes,
                p.bin_inspect,
                (target, clicked),
                Instant::now(),
                ui.ctx(),
            );
        }
    }
    if hover_hit.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let active = cache.pinned.or(cache.hover_preview);
    let mut tip = None;
    let candidate = crate::theme::candidate(theme.dark);
    let name = |c: ClusterId, i: usize| {
        if i >= n_real {
            format!("c{c} (ghost)")
        } else {
            format!("c{c}")
        }
    };
    for (ri, &c_row) in shown.iter().enumerate() {
        for (ci, &c_col) in shown.iter().enumerate() {
            let (left_col, bottom_row) = (ci == 0, ri == n - 1);
            let (cell, data_rect) = cell_rects(ri, ci);
            painter.rect_filled(cell, 0.0, theme.panel);

            let h = &data.counts[ri][ci];
            let max_count = h.iter().copied().max().unwrap_or(0);
            let baseline = data.baselines.as_ref().map_or_else(
                || ccg_baseline(data.n_used[ri], data.n_used[ci], bin_s, data.duration_s),
                |baselines| baselines[ri][ci].unwrap_or(0.0),
            );
            let y_top = y_top(max_count, global_max, baseline, p.uniform);
            let colour = if ri >= n_real || ci >= n_real {
                candidate
            } else {
                crate::theme::plot_colour(ri, theme.dark)
            };

            // Header strip: label chip, plus a sparse note when it fits.
            let chip = chip(
                &painter,
                cell.left_top() + egui::vec2(4.0, 3.0),
                &format!("{}×{}", name(c_row, ri), name(c_col, ci)),
                colour,
            );
            if max_count < 5 {
                let note = if ri == ci {
                    format!(
                        "n={} · max {max_count}/bin · sparse",
                        session.spike_times(c_row).len()
                    )
                } else {
                    format!("max {max_count}/bin · sparse")
                };
                let g = painter.layout_no_wrap(
                    note,
                    egui::FontId::proportional(TICK_PX),
                    theme.caption,
                );
                if chip.right() + 8.0 + g.size().x <= cell.right() - 4.0 {
                    painter.galley(
                        egui::pos2(cell.right() - 4.0 - g.size().x, cell.top() + 5.0),
                        g,
                        theme.caption,
                    );
                }
            }

            // `axes` places its gutters around the data area it is given.
            let axes_rect = egui::Rect::from_min_max(
                egui::pos2(
                    data_rect.left() - if left_col { Y_GUTTER } else { 0.0 },
                    data_rect.top(),
                ),
                egui::pos2(data_rect.right(), data_rect.bottom() + X_STRIP),
            );
            let yt = int_ticks(y_top / 1.15, 2);
            // Labels only on the left column (y) and bottom row (lag); an
            // empty y range drops the y axis, so the gridlines are ours.
            axes(
                &painter,
                axes_rect,
                (-ext, ext),
                if left_col { (0.0, y_top) } else { (0.0, 0.0) },
                "lag (ms)",
                "count",
                theme,
                AxisOpts {
                    grid: true,
                    hide_x: !bottom_row,
                    x_ticks: Some(&xt),
                    y_ticks: Some(&yt),
                    ..AxisOpts::default()
                },
            );
            if !left_col {
                for &v in &yt {
                    let y = data_rect.bottom() - v / y_top * data_rect.height();
                    painter.line_segment(
                        [
                            egui::pos2(data_rect.left(), y),
                            egui::pos2(data_rect.right(), y),
                        ],
                        Stroke::new(0.5_f32, grid_colour(theme)),
                    );
                }
            }
            let dp = painter.with_clip_rect(data_rect);
            let x_of = |ms: f32| data_rect.left() + (ms + ext) / (2.0 * ext) * data_rect.width();
            // Refractory band and the zero-lag line.
            dp.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(x_of(-refractory_ms.min(data.window_ms)), data_rect.top()),
                    egui::pos2(x_of(refractory_ms.min(data.window_ms)), data_rect.bottom()),
                ),
                0.0,
                band_fill(theme),
            );
            dp.line_segment(
                [
                    egui::pos2(x_of(0.0), data_rect.top()),
                    egui::pos2(x_of(0.0), data_rect.bottom()),
                ],
                Stroke::new(0.5_f32, grid_colour(theme)),
            );

            let bw = data_rect.width() / nb as f32;
            for (b_idx, &count) in h.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let bx0 = data_rect.left() + bw * b_idx as f32;
                let by0 = data_rect.bottom() - count as f32 / y_top * data_rect.height();
                let hovered_bin = hover_hit.is_some_and(|h| (h.ri, h.ci, h.bin) == (ri, ci, b_idx));
                let active_bin =
                    active.is_some_and(|a| a.spec.bin == canonical_bin(c_row, c_col, b_idx, half));
                if active_bin || hovered_bin {
                    dp.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(bx0, data_rect.top()),
                            egui::pos2(bx0 + bw.max(1.0), data_rect.bottom()),
                        ),
                        0.0,
                        theme
                            .text
                            .gamma_multiply(if active_bin { 0.14 } else { 0.10 }),
                    );
                }
                dp.rect_filled(
                    egui::Rect::from_min_max(
                        egui::pos2(bx0, by0),
                        egui::pos2(bx0 + bw * 0.85, data_rect.bottom()),
                    ),
                    0.0,
                    colour,
                );
                if active_bin || hovered_bin {
                    dp.rect_stroke(
                        egui::Rect::from_min_max(
                            egui::pos2(bx0, by0.min(data_rect.bottom() - 4.0)),
                            egui::pos2(bx0 + (bw * 0.85).max(1.0), data_rect.bottom()),
                        ),
                        0.0,
                        Stroke::new(
                            if active_bin { 2.0_f32 } else { 1.0 },
                            theme
                                .text
                                .gamma_multiply(if active_bin { 1.0 } else { 0.6 }),
                        ),
                        egui::StrokeKind::Middle,
                    );
                    if active_bin && cache.pinned.is_some() {
                        dp.rect_filled(
                            egui::Rect::from_min_max(
                                egui::pos2(bx0, data_rect.bottom() - 2.5),
                                egui::pos2(bx0 + bw.max(1.0), data_rect.bottom()),
                            ),
                            0.0,
                            theme.text,
                        );
                    }
                }
            }
            // Expected count if the trains were independent.
            if baseline > 0.0 {
                let y = data_rect.bottom() - baseline as f32 / y_top * data_rect.height();
                dp.line_segment(
                    [
                        egui::pos2(data_rect.left(), y),
                        egui::pos2(data_rect.right(), y),
                    ],
                    Stroke::new(1.5_f32, baseline_colour(theme)),
                );
            }
            if let Some((_, _, k)) = hovered.filter(|&(r, c, _)| (ri, ci) == (r, c)) {
                let mut text = format!(
                    "{}×{} · {}\n{} displayed",
                    name(c_row, ri),
                    name(c_col, ci),
                    lag_interval(data, ri == ci, k),
                    h[k]
                );
                if let Some(hit) = hover_hit {
                    if let Some(entry) = cache.cached(data.generation, hit.canonical) {
                        text.push_str(&format!(
                            " · {} pairs · {} unique spikes",
                            entry.pair_count, entry.unique_spikes
                        ));
                    }
                    let shortcut = crate::settings::hint(ui.ctx(), "curation.split");
                    let hint = if cache.pinned.is_some_and(|a| a.spec.bin == hit.canonical) {
                        format!("click to unpin · {shortcut} to cut")
                    } else if p.bin_inspect == CcgBinInspectMode::Click {
                        format!("click to pin, then {shortcut} to cut")
                    } else if brushes
                        .spikes
                        .as_ref()
                        .is_some_and(|b| b.source != BrushSource::CcgBin)
                    {
                        format!(
                            "another brush active · click to replace & pin, then {shortcut} to cut"
                        )
                    } else if cache
                        .hover_preview
                        .is_some_and(|a| a.spec.bin == hit.canonical)
                    {
                        format!("click to pin · {shortcut} to cut")
                    } else if cache.pinned.is_some()
                        || cache.suppressed_hover == Some(hit.canonical)
                    {
                        format!("click to pin, then {shortcut} to cut")
                    } else {
                        "hover to preview · click to pin".to_owned()
                    };
                    text.push('\n');
                    text.push_str(&hint);
                } else if !current {
                    text.push_str("\nUpdating correlograms…");
                }
                tip = Some(text);
            }
        }
    }
    let note = if data.coverage < 1.0 {
        format!(
            "\nSampled {} of recording time in chunks (100k spike cap).",
            coverage_percent(data.coverage)
        )
    } else {
        String::new()
    };
    let mut tooltip = tip.unwrap_or_else(|| {
        format!(
            "Diagonal: autocorrelograms. Off-diagonal: cross-correlograms. \
             The shaded band is the ±{:.1} ms refractory period; the dark line is the \
             count expected from independent firing.",
            refractory_ms
        )
    });
    tooltip.push_str(&note);
    resp.on_hover_text(tooltip);
}

fn coverage_percent(coverage: f64) -> String {
    if coverage > 0.0 && coverage < 0.005 {
        "<1%".into()
    } else if (0.995..1.0).contains(&coverage) {
        ">99%".into()
    } else if (0.0..1.0).contains(&coverage) && coverage > 0.0 {
        format!("{:.0}%", (coverage * 100.0).clamp(1.0, 99.0))
    } else {
        format!("{:.0}%", coverage * 100.0)
    }
}

fn lag_interval(data: &CcgData, diagonal: bool, bin: usize) -> String {
    let ms = |x| {
        format!("{x:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    };
    let width = data.bin_samples as f64 * 1e3 / data.sample_rate;
    let d = bin.abs_diff(data.half) as f64;
    let (lo, hi) = (ms(d * width), ms((d + 1.0) * width));
    if bin == data.half {
        format!("|Δt| < {} ms", ms(width))
    } else if diagonal {
        format!("±[{lo}, {hi}) ms")
    } else if bin > data.half {
        format!("+[{lo}, {hi}) ms")
    } else {
        format!("(-{hi}, -{lo}] ms")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sorrel_compute::correlograms;

    fn sample_trains(
        trains: &[IndexedTrain],
        span: impl Into<SessionSpan>,
        max: usize,
        window: u64,
    ) -> (Option<Chunks>, Vec<IndexedTrain>) {
        let borrowed: Vec<_> = trains
            .iter()
            .map(|t| BorrowedTrain {
                times: &t.times,
                locals: Some(&t.locals),
                ranges: std::iter::once(0..t.times.len()).collect(),
            })
            .collect();
        super::sample_trains(
            &borrowed,
            &span.into(),
            max,
            window,
            &AtomicBool::new(false),
        )
        .unwrap()
    }

    fn train(n: u64, step: u64) -> Vec<SampleIndex> {
        (0..n).map(|i| SampleIndex(i * step)).collect()
    }

    fn indexed(times: Vec<SampleIndex>) -> IndexedTrain {
        IndexedTrain {
            locals: (0..times.len() as u32).collect(),
            times,
        }
    }

    fn bin_fixture(trains: Vec<IndexedTrain>) -> CcgData {
        let (sr, bin_s, window_s) = (1000.0, 0.003, 0.018);
        let (bin_samples, half) = bin_geometry(sr, bin_s, window_s);
        let refs: Vec<_> = trains.iter().map(|t| t.times.as_slice()).collect();
        CcgData {
            generation: 4,
            version: 19,
            clusters: (0..trains.len() as u32).rev().map(ClusterId).collect(),
            bin_ms: (bin_s * 1e3) as f32,
            window_ms: (window_s * 1e3) as f32,
            sample_rate: sr,
            bin_samples,
            half,
            counts: correlograms(&refs, sr as f32, bin_s, window_s),
            n_used: refs.iter().map(|t| t.len()).collect(),
            trains,
            segment_starts: Vec::new(),
            coverage: 1.0,
            duration_s: 1.0,
            baselines: None,
        }
    }

    fn inspection_fixture() -> CcgData {
        let a = [0, 0, 2, 3, 4, 9, 13, 80];
        let b = [0, 1, 2, 2, 6, 12, 18];
        bin_fixture(vec![
            indexed(a.map(SampleIndex).to_vec()),
            indexed(b.map(SampleIndex).to_vec()),
        ])
    }

    #[test]
    fn lag_intervals_use_actual_samples_and_correct_half_open_ends() {
        let mut data = inspection_fixture();
        data.sample_rate = 6000.0; // 3 samples = 0.5 ms
        assert_eq!(lag_interval(&data, false, data.half), "|Δt| < 0.5 ms");
        assert_eq!(lag_interval(&data, true, data.half - 1), "±[0.5, 1) ms");
        assert_eq!(lag_interval(&data, false, data.half + 1), "+[0.5, 1) ms");
        assert_eq!(lag_interval(&data, false, data.half - 1), "(-1, -0.5] ms");
        data.sample_rate = 7000.0;
        assert_eq!(lag_interval(&data, false, data.half), "|Δt| < 0.4286 ms");
    }

    #[test]
    fn partial_coverage_never_rounds_to_zero_or_one_hundred() {
        for (coverage, caption) in [
            (0.0, "0%"),
            (0.0001, "<1%"),
            (0.00499, "<1%"),
            (0.005, "1%"),
            (0.394, "39%"),
            (0.9949, "99%"),
            (0.995, ">99%"),
            (0.9999, ">99%"),
            (1.0, "100%"),
        ] {
            assert_eq!(coverage_percent(coverage), caption);
        }
    }

    #[test]
    fn ghost_grid_changes_keep_a_pin_but_real_deselection_clears_it_even_offscreen() {
        let data = inspection_fixture();
        let params = CcgParams {
            bin_ms: data.bin_ms,
            window_ms: data.window_ms,
            ..Default::default()
        };
        let mut cache = CcgCache::new();
        let mut brushes = Brushes::default();
        let ctx = egui::Context::default();
        let real = data.clusters.as_slice();
        let hit = data.bin_hit(data.version, 2, 0, 1, data.half);
        assert!(hit.is_some());
        cache.reconcile_external(real, data.version, &params, &mut brushes);
        cache.reconcile(Some(data.generation), params.bin_inspect, &mut brushes);
        cache.interact(
            &data,
            &mut brushes,
            params.bin_inspect,
            (hit, true),
            Instant::now(),
            &ctx,
        );
        let pinned = brushes.spikes.as_ref().unwrap().key();
        brushes.ghost = Some(crate::brush::Ghost::Merge(ClusterId(99)));
        assert!(!cache.reconcile_external(real, data.version, &params, &mut brushes));
        cache.reconcile(None, params.bin_inspect, &mut brushes); // new ghost grid pending
        cache.reconcile(Some(data.generation + 1), params.bin_inspect, &mut brushes);
        assert_eq!(brushes.spikes.as_ref().unwrap().key(), pinned);
        assert!(cache.pinned.is_some());
        brushes.ghost = Some(crate::brush::Ghost::Merge(real[1]));
        // No pane draw here: this is what the app calls with CCG hidden.
        assert!(cache.reconcile_external(&real[..1], data.version, &params, &mut brushes));
        assert!(cache.pinned.is_none() && brushes.spikes.is_none());

        cache.reconcile_external(real, data.version, &params, &mut brushes);
        cache.interact(
            &data,
            &mut brushes,
            params.bin_inspect,
            (hit, true),
            Instant::now(),
            &ctx,
        );
        let foreign = SpikeBrush::new(
            BrushSource::FeatureLasso,
            data.version,
            [(real[0], vec![0])],
        )
        .unwrap();
        let key = foreign.key();
        brushes.spikes = Some(foreign);
        assert!(!cache.reconcile_external(&[], data.version, &params, &mut brushes));
        assert!(cache.pinned.is_none());
        assert_eq!(brushes.spikes.as_ref().unwrap().key(), key);
    }

    #[test]
    fn frozen_pane_keeps_hover_and_pins_when_global_selection_changes() {
        use crate::layout::{pane_selection, Pane};

        let data = inspection_fixture();
        let params = CcgParams {
            bin_inspect: CcgBinInspectMode::Hover,
            ..Default::default()
        };
        let mut frozen = std::collections::HashMap::from([(Pane::Ccg, data.clusters.clone())]);
        let mut cache = CcgCache::new();
        let mut brushes = Brushes::default();
        let ctx = egui::Context::default();
        let hit = data.bin_hit(data.version, 2, 0, 1, data.half).unwrap();
        let now = Instant::now();
        for (tick, global) in [&data.clusters[..], &data.clusters[..1], &[][..]]
            .into_iter()
            .enumerate()
        {
            let effective = pane_selection(&frozen, Pane::Ccg, global);
            assert_eq!(effective, data.clusters);
            assert!(!cache.reconcile_external(effective, data.version, &params, &mut brushes));
            cache.reconcile(Some(data.generation), params.bin_inspect, &mut brushes);
            cache.interact(
                &data,
                &mut brushes,
                params.bin_inspect,
                (Some(hit), tick == 2),
                now + tick as u32 * HOVER_DEBOUNCE,
                &ctx,
            );
            if tick == 1 {
                assert!(cache.hover_preview.is_some(), "hover finishes debouncing");
            }
        }
        let pinned = brushes.spikes.as_ref().unwrap().key();
        assert!(cache.pinned.is_some());
        let global = &data.clusters[..1];
        let effective = pane_selection(&frozen, Pane::Ccg, global);
        assert!(!cache.reconcile_external(effective, data.version, &params, &mut brushes));
        assert_eq!(brushes.spikes.as_ref().unwrap().key(), pinned);

        frozen.remove(&Pane::Ccg);
        let effective = pane_selection(&frozen, Pane::Ccg, global);
        assert!(cache.reconcile_external(effective, data.version, &params, &mut brushes));
        assert!(cache.pinned.is_none() && brushes.spikes.is_none());
    }

    #[test]
    fn external_clear_suppresses_hover_until_the_pointer_leaves_the_bin() {
        let data = inspection_fixture();
        let params = CcgParams {
            bin_inspect: CcgBinInspectMode::Hover,
            ..Default::default()
        };
        let mut cache = CcgCache::new();
        let mut brushes = Brushes::default();
        let ctx = egui::Context::default();
        let hit = data.bin_hit(data.version, 2, 0, 0, data.half).unwrap();
        cache.reconcile_external(&data.clusters, data.version, &params, &mut brushes);
        cache.reconcile(Some(data.generation), params.bin_inspect, &mut brushes);
        let now = Instant::now();
        let step = |cache: &mut CcgCache, brushes: &mut Brushes, hit, tick| {
            cache.interact(
                &data,
                brushes,
                params.bin_inspect,
                (hit, false),
                now + tick * HOVER_DEBOUNCE,
                &ctx,
            );
        };
        step(&mut cache, &mut brushes, Some(hit), 0);
        step(&mut cache, &mut brushes, Some(hit), 1);
        assert!(cache.hover_preview.is_some() && brushes.cancel());
        cache.reconcile_external(&data.clusters, data.version, &params, &mut brushes);
        assert_eq!(cache.suppressed_hover, Some(hit.canonical));
        step(&mut cache, &mut brushes, Some(hit), 2);
        step(&mut cache, &mut brushes, Some(hit), 3);
        assert!(brushes.spikes.is_none());
        step(&mut cache, &mut brushes, None, 4);
        step(&mut cache, &mut brushes, Some(hit), 5);
        step(&mut cache, &mut brushes, Some(hit), 6);
        assert!(brushes.spikes.is_some());
    }

    #[test]
    fn ccg_worker_rejects_version_mismatch_and_prepare_releases_the_session_lock() {
        use crate::waveform_view::test_trace::{edit, trace_session};
        use sorrel_data::CurationCommand;
        let dir = tempfile::tempdir().unwrap();
        let snapshot = trace_session(&dir.path().join("snapshot"));
        let mut edited = trace_session(&dir.path().join("edited"));
        edit(&mut edited);
        let req = snapshot.version();
        assert_ne!(req, edited.version());
        let jobs = JobCtx {
            session: Arc::new(RwLock::new(edited)),
            egui: egui::Context::default(),
        };
        let clusters = [ClusterId(0), ClusterId(1)];
        let mut cache = CcgCache::new();
        let p = CcgParams::default();
        assert!(cache.ensure(&snapshot, &clusters, &p, &jobs).is_none());
        cache.memo.settle_test_job();
        assert!(cache.memo.last().is_none());
        crate::jobs::write(&jobs.session)
            .dispatch(CurationCommand::Undo)
            .unwrap();
        let input = ccg_input(
            &jobs.session,
            &clusters,
            req,
            p.window_ms,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(
            jobs.session.try_write().is_ok(),
            "prepared trains must not keep the read lock"
        );
        assert_eq!(input.trains[0].times, snapshot.spike_times(clusters[0]));
        assert_eq!(input.trains[0].locals, [0, 1, 2, 3, 4]);
        assert!(cache.ensure(&snapshot, &clusters, &p, &jobs).is_none());
        cache.memo.settle_test_job();
        let data = cache.ensure(&snapshot, &clusters, &p, &jobs).unwrap();
        assert_eq!(data.version, req);
        assert_eq!(data.n_used, [5, 2]);
    }

    #[test]
    fn recording_join_is_not_a_lag_or_a_brush_partner() {
        let a = [SampleIndex(8189), SampleIndex(8192), SampleIndex(8195)];
        let b = [SampleIndex(8191)];
        let mut data = bin_fixture(vec![indexed(a.to_vec()), indexed(b.to_vec())]);
        data.segment_starts = vec![8192];
        data.counts = correlograms_segmented(&[&a, &b], 1000., 0.003, 0.018, &data.segment_starts);
        let half = data.half;
        // Only 8192 -> 8195 and 8189 -> 8191 are within recordings.
        assert_eq!(data.counts[0][0][half + 1], 1);
        assert_eq!(extract_bin_spikes(&data, 0, 0, half + 1).unique_spikes, 2);
        assert_eq!(data.counts[0][1][half], 1);
        assert_eq!(extract_bin_spikes(&data, 0, 1, half).pair_count, 1);
        assert_eq!(data.counts[1][0][half + 1], 0);
        assert!(extract_bin_spikes(&data, 1, 0, half + 1).brush.is_none());
    }

    #[test]
    fn extraction_matches_phylib_bins_and_brute_force_locals() {
        let data = inspection_fixture();
        let half = data.half;
        let width = data.bin_samples as i128;
        for ri in 0..2 {
            for ci in 0..2 {
                let (a, b) = (&data.trains[ri], &data.trains[ci]);
                for bin in 0..=2 * half {
                    let d = bin.abs_diff(half) as i128;
                    let (mut pairs, mut forward, mut backward) = (0, 0, 0);
                    let mut locals = [Vec::new(), Vec::new()];
                    for (i, &x) in a.times.iter().enumerate() {
                        for (j, &y) in b.times.iter().enumerate() {
                            let dt = y.0 as i128 - x.0 as i128;
                            let lag = if ri == ci || bin == half {
                                dt.abs()
                            } else if bin < half {
                                -dt
                            } else {
                                dt
                            };
                            if (ri == ci && i >= j) || lag < d * width || lag >= (d + 1) * width {
                                continue;
                            }
                            pairs += 1;
                            if dt > 0 || (dt == 0 && ri < ci) {
                                forward += 1;
                            } else {
                                backward += 1;
                            }
                            locals[0].push(a.locals[i]);
                            locals[usize::from(ri != ci)].push(b.locals[j]);
                        }
                    }
                    let expected_displayed = if ri != ci && bin == half {
                        forward.max(backward)
                    } else {
                        pairs
                    };
                    assert_eq!(u64::from(data.counts[ri][ci][bin]), expected_displayed);
                    if ri != ci && bin == half {
                        assert!(pairs > expected_displayed && pairs == forward + backward);
                    }
                    for locals in &mut locals {
                        locals.sort_unstable();
                        locals.dedup();
                    }
                    let got = extract_bin_spikes(&data, ri, ci, bin);
                    let twin = extract_bin_spikes(&data, ci, ri, 2 * half - bin);
                    assert_eq!(got.pair_count, pairs);
                    assert_eq!(got.unique_spikes, locals[0].len() + locals[1].len());
                    assert_eq!(
                        (got.pair_count, got.unique_spikes),
                        (twin.pair_count, twin.unique_spikes)
                    );
                    if let Some(brush) = got.brush {
                        assert_eq!(brush.source, BrushSource::CcgBin);
                        assert_eq!(brush.version, data.version);
                        let twin = twin.brush.unwrap();
                        assert_eq!(brush.of(data.clusters[ri]), locals[0]);
                        assert_eq!(twin.of(data.clusters[ri]), locals[0]);
                        if ri != ci {
                            assert_eq!(brush.of(data.clusters[ci]), locals[1]);
                            assert_eq!(twin.of(data.clusters[ci]), locals[1]);
                        }
                    } else {
                        assert_eq!(pairs, 0);
                        assert!(twin.brush.is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn extraction_does_not_wrap_at_u64_sample_limits() {
        let a = indexed(vec![0.into(), (u64::MAX - 2).into(), u64::MAX.into()]);
        let b = indexed(vec![1.into(), (u64::MAX - 1).into()]);
        let data = bin_fixture(vec![a, b]);
        let got = extract_bin_spikes(&data, 0, 1, data.half);
        assert_eq!((got.pair_count, got.unique_spikes), (3, 5));
        let acg = extract_bin_spikes(&data, 0, 0, data.half);
        assert_eq!((acg.pair_count, acg.unique_spikes), (1, 2));
    }

    #[test]
    fn gapped_spans_chunks_and_cap_keep_bucket_indices() {
        let raw = [0, 2, 2, 3, 4, 6, 17, 20, 20, 21, 23, 24].map(SampleIndex);
        let span = SessionSpan::from_intervals(
            vec![(2.into(), 6.into()), (20.into(), 24.into())],
            SpanSource::Declared("/units/obs_intervals"),
        );
        let in_span = |span| {
            let train = BorrowedTrain::in_span(&raw, span);
            let (_, mut trains) =
                super::sample_trains(&[train], span, MAX_SPIKES, 100, &AtomicBool::new(false))
                    .unwrap();
            trains.pop().unwrap()
        };
        let t = in_span(&span);
        assert_eq!(&t.times, span.metric_spikes(&raw).as_ref());
        assert_eq!(t.locals, [1, 2, 3, 4, 7, 8, 9, 10]);
        let trace = SessionSpan::contiguous(1.into(), 2.into(), SpanSource::Trace);
        assert_eq!(in_span(&trace), indexed(raw.to_vec()));
        let t = in_chunks(&t, Some(&[(2, 4), (20, 22)]));
        assert_eq!(t.locals, [1, 2, 3, 7, 8, 9]);
        let capped = thin_to_cap(vec![t], 4);
        let t = &capped[0];
        assert_eq!(t.locals.len(), 4);
        assert!(t.locals.is_sorted());
        for (&sample, &local) in t.times.iter().zip(&t.locals) {
            assert_eq!(sample, raw[local as usize]);
            assert!(span.metric_spikes(&raw).contains(&sample));
        }
        let data = bin_fixture(capped);
        let got = extract_bin_spikes(&data, 0, 0, data.half);
        let brush = got.brush.unwrap();
        assert!(brush
            .of(data.clusters[0])
            .iter()
            .all(|i| data.trains[0].locals.contains(i)));
    }

    #[test]
    fn dense_bin_at_the_spike_cap_does_not_enumerate_pairs() {
        // Don't ask the slow histogram oracle to walk this pathological bin.
        let mut data = inspection_fixture();
        data.trains = vec![indexed(vec![30.into(); 50_000]); 2];
        let started = Instant::now();
        let got = extract_bin_spikes(&data, 0, 1, data.half);
        assert_eq!(
            (got.pair_count, got.unique_spikes),
            (2_500_000_000, 100_000)
        );
        data.trains = vec![indexed(vec![30.into(); 100_000])];
        let got = extract_bin_spikes(&data, 0, 0, data.half);
        assert_eq!(
            (got.pair_count, got.unique_spikes),
            (4_999_950_000, 100_000)
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn click_pins_switches_and_twin_toggles_without_hover_extraction() {
        let data = inspection_fixture();
        let (mut cache, mut brushes, ctx) = (
            CcgCache::new(),
            Brushes::default(),
            egui::Context::default(),
        );
        let now = Instant::now();
        let mode = CcgBinInspectMode::Click;
        cache.reconcile(Some(data.generation), mode, &mut brushes);
        let hit = |ri, ci, bin| data.bin_hit(data.version, 2, ri, ci, bin);
        let plus = hit(0, 0, data.half + 1);
        let minus = hit(0, 0, data.half - 1);
        let cross = hit(0, 1, data.half);
        let transposed = hit(1, 0, data.half);
        assert_eq!(plus.unwrap().canonical, minus.unwrap().canonical);
        assert_eq!(cross.unwrap().canonical, transposed.unwrap().canonical);
        cache.interact(&data, &mut brushes, mode, (plus, false), now, &ctx);
        cache.interact(
            &data,
            &mut brushes,
            mode,
            (plus, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        assert!(cache.bin_cache.is_empty() && brushes.spikes.is_none());
        cache.interact(&data, &mut brushes, mode, (plus, true), now, &ctx);
        let key = brushes.spikes.as_ref().unwrap().key();
        assert_eq!(cache.pinned.unwrap().spec.bin, plus.unwrap().canonical);
        cache.interact(&data, &mut brushes, mode, (minus, true), now, &ctx);
        assert!(brushes.spikes.is_none() && cache.pinned.is_none());
        cache.interact(&data, &mut brushes, mode, (minus, true), now, &ctx);
        assert_eq!(
            brushes.spikes.as_ref().unwrap().key(),
            key,
            "reuse the twin's cached brush"
        );
        cache.interact(&data, &mut brushes, mode, (cross, true), now, &ctx);
        assert_ne!(brushes.spikes.as_ref().unwrap().key(), key);
        cache.interact(&data, &mut brushes, mode, (transposed, true), now, &ctx);
        assert!(brushes.spikes.is_none());
        cache.interact(&data, &mut brushes, mode, (cross, true), now, &ctx);
        cache.interact(&data, &mut brushes, mode, (None, true), now, &ctx);
        assert!(brushes.spikes.is_none() && cache.pinned.is_none());
        assert!(data.bin_hit(data.version + 1, 2, 0, 0, data.half).is_none());
        assert!(data.bin_hit(data.version, 1, 0, 1, data.half).is_none());
    }

    #[test]
    fn bin_cache_is_bounded_and_refreshes_reused_entries() {
        let data = bin_fixture(vec![indexed(train(18, 1)); 4]);
        let mut cache = CcgCache::new();
        let mut brushes = Brushes::default();
        let mut hits = Vec::new();
        for ri in 0..4 {
            for ci in ri..4 {
                for bin in data.half..=2 * data.half {
                    if let Some(hit) = data.bin_hit(data.version, 4, ri, ci, bin) {
                        hits.push(hit);
                    }
                }
            }
        }
        for &hit in &hits[..BIN_CACHE_CAP] {
            assert!(cache.activate(&data, hit, &mut brushes).is_some());
        }
        let first = cache.activate(&data, hits[0], &mut brushes).unwrap();
        assert!(cache
            .activate(&data, hits[BIN_CACHE_CAP], &mut brushes)
            .is_some());
        assert_eq!(cache.bin_cache.len(), BIN_CACHE_CAP);
        assert!(cache.cached(data.generation, hits[1].canonical).is_none());
        assert_eq!(
            cache
                .cached(data.generation, hits[0].canonical)
                .unwrap()
                .brush
                .as_ref()
                .unwrap()
                .key(),
            first.brush_key,
        );
    }

    #[test]
    fn hover_debounces_leaves_and_suppresses_a_just_unpinned_bin() {
        let data = inspection_fixture();
        let (mut cache, mut brushes, ctx) = (
            CcgCache::new(),
            Brushes::default(),
            egui::Context::default(),
        );
        let hover = CcgBinInspectMode::Hover;
        let click = CcgBinInspectMode::Click;
        let hit = data.bin_hit(data.version, 2, 0, 0, data.half);
        let now = Instant::now();
        cache.reconcile(Some(data.generation), hover, &mut brushes);
        cache.interact(&data, &mut brushes, hover, (hit, false), now, &ctx);
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (hit, false),
            now + Duration::from_millis(59),
            &ctx,
        );
        assert!(brushes.spikes.is_none() && cache.bin_cache.is_empty());
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (hit, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        let key = brushes.spikes.as_ref().unwrap().key();
        assert!(cache.hover_preview.is_some());
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (None, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        assert!(brushes.spikes.is_none() && cache.hover_preview.is_none());
        let now = now + HOVER_DEBOUNCE * 2;
        cache.interact(&data, &mut brushes, hover, (hit, false), now, &ctx);
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (hit, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (hit, true),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        assert!(cache.pinned.is_some() && cache.hover_preview.is_none());
        assert_eq!(brushes.spikes.as_ref().unwrap().key(), key);
        cache.reconcile(Some(data.generation), click, &mut brushes);
        assert!(cache.pinned.is_some());
        let now = now + HOVER_DEBOUNCE * 2;
        cache.interact(&data, &mut brushes, hover, (hit, true), now, &ctx);
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (hit, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        assert!(
            brushes.spikes.is_none()
                && cache.hover_pending.is_none()
                && cache.suppressed_hover.is_some()
        );
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (None, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        assert!(cache.suppressed_hover.is_none());
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (hit, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        cache.interact(
            &data,
            &mut brushes,
            hover,
            (hit, false),
            now + HOVER_DEBOUNCE * 2,
            &ctx,
        );
        assert!(brushes.spikes.is_some());
        cache.reconcile(Some(data.generation), click, &mut brushes);
        assert!(brushes.spikes.is_none() && cache.hover_preview.is_none());
    }

    #[test]
    fn external_takeover_and_generation_change_only_clear_owned_brushes() {
        let data = inspection_fixture();
        let (mut cache, mut brushes, ctx) = (
            CcgCache::new(),
            Brushes::default(),
            egui::Context::default(),
        );
        let mode = CcgBinInspectMode::Hover;
        let hit = data.bin_hit(data.version, 2, 0, 0, data.half);
        let now = Instant::now();
        let external = SpikeBrush::new(
            BrushSource::FeatureLasso,
            data.version,
            [(data.clusters[0], vec![0])],
        )
        .unwrap();
        cache.reconcile(Some(data.generation), mode, &mut brushes);
        brushes.spikes = Some(external.clone());
        cache.interact(&data, &mut brushes, mode, (hit, false), now, &ctx);
        cache.interact(
            &data,
            &mut brushes,
            mode,
            (hit, false),
            now + HOVER_DEBOUNCE,
            &ctx,
        );
        assert!(cache.bin_cache.is_empty() && cache.hover_pending.is_none());
        assert_eq!(brushes.spikes.as_ref().unwrap().key(), external.key());
        cache.interact(&data, &mut brushes, mode, (hit, true), now, &ctx);
        assert!(cache.pinned.is_some());
        brushes.spikes = Some(external.clone());
        cache.reconcile(Some(data.generation), mode, &mut brushes);
        assert!(cache.pinned.is_none());
        cache.interact(&data, &mut brushes, mode, (None, true), now, &ctx);
        cache.reconcile(Some(data.generation + 1), mode, &mut brushes);
        assert_eq!(brushes.spikes.as_ref().unwrap().key(), external.key());
        assert!(cache.bin_cache.is_empty());
        cache.reconcile(Some(data.generation), mode, &mut brushes);
        cache.interact(&data, &mut brushes, mode, (hit, true), now, &ctx);
        cache.reconcile_external(&[], data.version, &CcgParams::default(), &mut brushes);
        assert!(brushes.spikes.is_none() && cache.pinned.is_none());
    }

    #[test]
    fn interval_baselines_use_unit_and_shared_exposure() {
        let source = sorrel_io::SpanSource::Declared("/units/obs_intervals");
        let spans = [
            sorrel_io::SessionSpan::contiguous(0.into(), 1000.into(), source),
            sorrel_io::SessionSpan::contiguous(9000.into(), 10_000.into(), source),
            sorrel_io::SessionSpan::contiguous(500.into(), 1500.into(), source),
        ];
        let trains: [Vec<SampleIndex>; 3] = [
            train(100, 10),
            (9000..10_000).step_by(10).map(SampleIndex).collect(),
            (500..1500).step_by(10).map(SampleIndex).collect(),
        ];
        let baselines = interval_baselines(
            &spans,
            &trains.each_ref().map(Vec::as_slice),
            0.001,
            0.050,
            1000.0,
        );
        assert_eq!(baselines[0][0], Some(10.0));
        assert_eq!(baselines[0][1], None);
        assert_eq!(
            baselines[0][2],
            Some(5.0),
            "only spikes in the shared 0.5 s"
        );
        assert_eq!(baselines[2][0], baselines[0][2]);
    }

    #[test]
    fn acg_baseline_requires_nearly_flat_lag_exposure() {
        let source = SpanSource::Declared("/units/obs_intervals");
        let isolated = train(3000, 100);
        let fragmented = SessionSpan::from_intervals(
            isolated.iter().map(|&t| (t, (t.0 + 1).into())).collect(),
            source,
        );
        let gapped = SessionSpan::from_intervals(
            vec![(0.into(), 10_000.into()), (15_000.into(), 25_000.into())],
            source,
        );
        let long_train = vec![100.into(), 15_100.into()];
        let short = SessionSpan::contiguous(0.into(), 100.into(), source);
        // Two well-separated 250-sample segments retain >=90% exposure across
        // every plotted lag (1..=25 samples for 1 ms bins in a 50 ms window).
        let boundary = SessionSpan::from_intervals(
            vec![(0.into(), 250.into()), (1_000.into(), 1_250.into())],
            source,
        );
        let boundary_train = vec![10.into(), 1_010.into()];
        let baselines = interval_baselines(
            &[fragmented, gapped, short, boundary],
            &[&isolated, &long_train, &train(10, 10), &boundary_train],
            0.001,
            0.050,
            1000.0,
        );
        assert_eq!(baselines[0][0], None);
        assert_eq!(baselines[0][1], None, "fragmented shared exposure");
        assert!(baselines[1][1].is_some_and(|baseline| baseline > 0.0));
        assert_eq!(baselines[2][2], None, "short contiguous exposure");
        assert!(
            baselines[3][3].is_some_and(|baseline| baseline > 0.0),
            "250-sample segments retain >=90% exposure across the plotted 1..=25 lags"
        );
    }

    #[test]
    fn small_selections_keep_every_spike() {
        assert_eq!(time_chunks(1_000_000, 100_000, MAX_SPIKES, 1600), None);
        let t = indexed(train(10, 7));
        assert_eq!(in_chunks(&t, None), t);
    }

    #[test]
    fn chunks_cap_a_uniform_train_near_max() {
        // 1M spikes, one every 300 samples, 50 ms window at 32 kHz.
        let t = indexed(train(1_000_000, 300));
        let n = 300 * 1_000_000;
        let ch = time_chunks(n, t.times.len(), MAX_SPIKES, 1600).unwrap();
        assert_eq!(ch.len() as u64, N_CHUNKS);
        assert!(ch.windows(2).all(|w| w[0].1 <= w[1].0), "chunks overlap");
        let kept = in_chunks(&t, Some(&ch)).times.len();
        assert!((90_000..=110_000).contains(&kept), "kept {kept}");
    }

    #[test]
    fn short_recordings_use_fewer_longer_chunks() {
        // 100k kept samples fit only 3 chunks of 20 windows (32k samples).
        let ch = time_chunks(1_000_000, 1_000_000, MAX_SPIKES, 1600).unwrap();
        assert_eq!(ch.len(), 3);
        assert!(ch.iter().all(|c| c.1 - c.0 >= 1600 * MIN_CHUNK_WINDOWS));
        assert!(ch.windows(2).all(|w| w[0].1 <= w[1].0) && ch[2].1 <= 1_000_000);
        // Kept time under one minimum chunk: one chunk of just the kept time.
        let ch = time_chunks(20_000, 1_000_000, MAX_SPIKES, 1600).unwrap();
        assert_eq!(ch, vec![(9_000, 11_000)]);
    }

    #[test]
    fn long_windows_on_short_recordings_stay_under_the_cap() {
        // 1M spikes in 2M samples (about a minute) with a 5 s window.
        let t = indexed(train(1_000_000, 2));
        let (ch, kept) = sample_trains(&[t], 2_000_000, MAX_SPIKES, 150_000);
        assert!(ch.is_some());
        assert!(
            kept[0].times.len() <= MAX_SPIKES,
            "kept {}",
            kept[0].times.len()
        );
    }

    #[test]
    fn bursts_inside_the_chunks_stay_under_the_cap() {
        // A uniform background plus a 200k-spike burst inside the first chunk.
        let mut t = train(1_000_000, 20);
        t.extend((0..200_000u64).map(|i| SampleIndex(500_000 + i % 1000)));
        t.sort_unstable();
        let t = indexed(t);
        let n = 20_000_000;
        let naive = time_chunks(n, t.times.len(), MAX_SPIKES, 1600);
        assert!(in_chunks(&t, naive.as_deref()).times.len() > MAX_SPIKES);
        let (_, kept) = sample_trains(&[t], n, MAX_SPIKES, 1600);
        assert!(
            kept[0].times.len() <= MAX_SPIKES,
            "kept {}",
            kept[0].times.len()
        );
    }

    #[test]
    fn a_burst_denser_than_the_cap_is_still_capped() {
        // 250k coincident detections at one sample: no chunk set can thin
        // them, so the budget bottoms out at one sample and the cap must
        // still hold.
        let n_samples = 1_000_000;
        let t = indexed(vec![SampleIndex(500_000); 250_000]);
        let (_, kept) = sample_trains(&[t], n_samples, MAX_SPIKES, 150_000);
        assert!(
            kept[0].times.len() <= MAX_SPIKES,
            "kept {} over the hard cap",
            kept[0].times.len()
        );
    }

    /// The cap's own thinning must stay unbiased: a stride over the sorted
    /// train keeps one of every two duplicates, so it erases every zero-lag
    /// pair it was meant to preserve. Uniform selection keeps a pair with
    /// probability `p²`.
    #[test]
    fn an_over_cap_burst_keeps_zero_lag_pairs_at_the_uniform_rate() {
        // 1000 timestamps, each detected twice, packed into the one-sample
        // chunk the budget bottoms out at. The cap is scaled down from
        // MAX_SPIKES so the burst fits that chunk.
        let t: Vec<SampleIndex> = (0..1_000u64)
            .flat_map(|i| [SampleIndex(4_997_500 + i), SampleIndex(4_997_500 + i)])
            .collect();
        let t = indexed(t);
        let (_, kept) = sample_trains(std::slice::from_ref(&t), 10_000_000, 1_000, 150_000);
        let kept = &kept[0];
        assert_eq!(kept.times.len(), 1_000, "the cap must hold exactly");
        let pairs = kept.times.windows(2).filter(|w| w[0] == w[1]).count();
        // p = 1000/2000, so a pair survives with p² = 1/4: about 250 of 1000.
        assert!(pairs > 1_000 / 8, "kept {pairs} of 1000 zero-lag pairs");
        let (_, again) = sample_trains(&[t], 10_000_000, 1_000, 150_000);
        assert_eq!(again[0], *kept, "the draw must be reproducible");
    }

    #[test]
    fn a_near_cap_burst_shrinks_the_budget_geometrically() {
        // One spike over the cap must not cost one pass per spike.
        assert!(next_budget(MAX_SPIKES, MAX_SPIKES, MAX_SPIKES + 1) <= MAX_SPIKES * 9 / 10);
        assert_eq!(next_budget(2, MAX_SPIKES, MAX_SPIKES + 1), 1);
        // 20 trains stacked on one burst, 100,001 spikes in total.
        let trains: Vec<_> = (0..20)
            .map(|i| {
                let n = if i == 0 { 5_001 } else { 5_000 };
                indexed((0..n).map(|j| SampleIndex(52_000_000 + 200 * j)).collect())
            })
            .collect();
        let (_, kept) = sample_trains(&trains, 100_000_000, MAX_SPIKES, 150_000);
        let n: usize = kept.iter().map(|t| t.times.len()).sum();
        assert!(n <= MAX_SPIKES, "kept {n}");
    }

    /// The regression: a cluster with many near-coincident (duplicate)
    /// detections must keep its lag-0 peak after subsampling. Thinning by a
    /// stride erased it and drew a fake refractory dip.
    #[test]
    fn chunked_acg_keeps_the_zero_lag_peak() {
        // Pairs of spikes 3 samples apart every 400 samples: 1M spikes.
        let t: Vec<SampleIndex> = (0..500_000u64)
            .flat_map(|i| [SampleIndex(i * 400), SampleIndex(i * 400 + 3)])
            .collect();
        let n = 400 * 500_000;
        let (sr, window) = (32_000.0, 0.05);
        let ch = time_chunks(n, t.len(), MAX_SPIKES, (window * sr as f64) as u64);
        let kept = in_chunks(&indexed(t), ch.as_deref()).times;
        assert!(kept.len() <= 2 * MAX_SPIKES);
        let acg = &correlograms(&[&kept], sr, 0.001, window)[0][0];
        let half = acg.len() / 2;
        let flank = acg[half + 5] as f64;
        assert!(
            acg[half] as f64 > 5.0 * flank.max(1.0),
            "lag-0 {} vs {flank}",
            acg[half]
        );
    }

    #[test]
    fn caption_matches_phy_status() {
        assert_eq!(ccg_caption(50.0, 1.0), "50.0 ms (1.0 ms)");
        assert_eq!(ccg_caption(100.04, 0.25), "100.0 ms (0.2 ms)");
    }

    #[test]
    fn normalisation_per_cell_or_uniform() {
        // Per-cell follows the cell; uniform follows the grid max.
        assert_eq!(y_top(10, 40, 0.0, false), 10.0 * 1.15);
        assert_eq!(y_top(10, 40, 0.0, true), 40.0 * 1.15);
        // Empty cells and baselines above the counts still get a scale.
        assert_eq!(y_top(0, 0, 0.0, false), 1.15);
        assert_eq!(y_top(2, 2, 8.0, false), 8.0 * 1.15);
    }

    #[test]
    fn clamp_keeps_params_sane() {
        let mut p = CcgParams {
            bin_ms: f32::NAN,
            window_ms: 0.0,
            uniform: false,
            ..Default::default()
        };
        clamp_params(&mut p);
        assert_eq!((p.bin_ms, p.window_ms), (1.0, 1.0));
        p.bin_ms = 20.0;
        p.window_ms = 5.0;
        clamp_params(&mut p);
        assert_eq!(p.window_ms, 20.0, "window never below one bin");
    }
}
