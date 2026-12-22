//! Per-cluster quality metrics — phylib parity for the basic ones.
//!
//! All metrics here are *per-cluster scalars*: the inputs are a cluster's
//! spike times (and optionally amplitudes), the outputs are a single number
//! the cluster table can show or a quality scorer can rank by.

use sorrel_io::SampleIndex;

use crate::refractory::SpikeSegments;
use crate::RefractoryExposure;

/// Cross-correlogram between two spike trains: for every spike in `a`, count
/// spikes in `b` whose Δt falls within ±`max_lag_samples`, binned uniformly.
///
/// Both inputs must be sorted ascending. The algorithm is two-pointer over
/// the sorted `b` train so total cost is `O(|a| + sum_of_window_counts)`,
/// which is what phy uses internally.
pub fn cross_correlogram(
    a: &[SampleIndex],
    b: &[SampleIndex],
    max_lag_samples: u64,
    bins: usize,
) -> Vec<u32> {
    let mut h = vec![0u32; bins];
    if max_lag_samples == 0 || bins == 0 || a.is_empty() || b.is_empty() {
        return h;
    }
    let span = 2.0_f64 * max_lag_samples as f64;
    let inv_bin = bins as f64 / span;
    let max_lag = max_lag_samples;

    let mut lo = 0usize;
    let mut hi = 0usize;
    for &ta in a {
        // Advance the window's lower edge past spikes that are more than
        // `max_lag` *before* `ta`. We rephrase to avoid u64 underflow.
        while lo < b.len() && b[lo].0 < ta.0.saturating_sub(max_lag) {
            lo += 1;
        }
        if hi < lo {
            hi = lo;
        }
        while hi < b.len() && b[hi].0 <= ta.0.saturating_add(max_lag) {
            hi += 1;
        }
        for &tb in &b[lo..hi] {
            let dt = i128::from(tb.0) - i128::from(ta.0);
            let centred = dt as f64 + max_lag as f64;
            let mut idx = (centred * inv_bin) as usize;
            if idx >= bins {
                idx = bins - 1;
            }
            h[idx] = h[idx].saturating_add(1);
        }
    }
    h
}

/// Auto-correlogram: like `cross_correlogram(times, times, ...)` but
/// excludes the diagonal (a spike compared with itself).
pub fn auto_correlogram(times: &[SampleIndex], max_lag_samples: u64, bins: usize) -> Vec<u32> {
    let mut h = vec![0u32; bins];
    if max_lag_samples == 0 || bins == 0 || times.is_empty() {
        return h;
    }
    let span = 2.0_f64 * max_lag_samples as f64;
    let inv_bin = bins as f64 / span;
    let max_lag = max_lag_samples;

    let mut lo = 0usize;
    let mut hi = 0usize;
    for (i, &ta) in times.iter().enumerate() {
        while lo < times.len() && times[lo].0 < ta.0.saturating_sub(max_lag) {
            lo += 1;
        }
        if hi < lo {
            hi = lo;
        }
        while hi < times.len() && times[hi].0 <= ta.0.saturating_add(max_lag) {
            hi += 1;
        }
        for (j, &tb) in times[lo..hi].iter().enumerate() {
            if lo + j == i {
                continue; // exclude self
            }
            let dt = i128::from(tb.0) - i128::from(ta.0);
            let centred = dt as f64 + max_lag as f64;
            let mut idx = (centred * inv_bin) as usize;
            if idx >= bins {
                idx = bins - 1;
            }
            h[idx] = h[idx].saturating_add(1);
        }
    }
    h
}

/// All pairwise correlograms with phylib's exact binning
/// (`phylib.stats.ccg.correlograms`, symmetrized).
///
/// Lags are counted in whole bins of `int(sample_rate * bin_s)` samples
/// (`floor(Δsamples / bin)`), over `2 * int(0.5 * window_s / bin_s) + 1`
/// bins centred on lag 0 (51 for 1 ms / 50 ms). `out[i][j][k]` counts
/// spikes of `j` that follow a spike of `i` at lag `k - half` bins. A spike
/// is never paired with itself. Lag-0 counts between two clusters depend on
/// the order of near-simultaneous spikes, so like phylib they are symmetrized
/// with `max(c[i][j], c[j][i])`; ties in sample index order by cluster.
///
/// Each train must be sorted ascending. Cost is `O(n_spikes * spikes per
/// window)`; the `n × n × bins` output is dense.
pub fn correlograms(
    trains: &[&[SampleIndex]],
    sample_rate: f32,
    bin_s: f64,
    window_s: f64,
) -> Vec<Vec<Vec<u32>>> {
    correlograms_segmented(trains, sample_rate, bin_s, window_s, &[])
}

/// As [`correlograms`], but never pair spikes across the sorted global
/// start samples of subsequent independent recordings.
pub fn correlograms_segmented(
    trains: &[&[SampleIndex]],
    sample_rate: f32,
    bin_s: f64,
    window_s: f64,
    starts: &[u64],
) -> Vec<Vec<Vec<u32>>> {
    let (bin_s, window_s) = (bin_s.clamp(1e-5, 1e5), window_s.clamp(1e-5, 1e5));
    let bin = ((sample_rate as f64 * bin_s) as u64).max(1);
    let half = (0.5 * window_s / bin_s) as usize;
    let n = trains.len();
    // One-sided counts c[i][j][d], d = 0..=half, exactly phylib's raw array.
    let mut c = vec![vec![vec![0u32; half + 1]; n]; n];
    let mut events: Vec<(u64, usize)> = trains
        .iter()
        .enumerate()
        .flat_map(|(i, t)| t.iter().map(move |s| (s.0, i)))
        .collect();
    events.sort_unstable();
    let mut remaining = events.as_slice();
    for &start in starts {
        let split = remaining.partition_point(|&(sample, _)| sample < start);
        count_correlogram_pairs(&remaining[..split], bin, half, &mut c);
        remaining = &remaining[split..];
    }
    count_correlogram_pairs(remaining, bin, half, &mut c);
    let mut out = vec![vec![vec![0u32; 2 * half + 1]; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j][half] = c[i][j][0].max(c[j][i][0]);
            for d in 1..=half {
                out[i][j][half + d] = c[i][j][d];
                out[i][j][half - d] = c[j][i][d];
            }
        }
    }
    out
}

fn count_correlogram_pairs(
    events: &[(u64, usize)],
    bin: u64,
    half: usize,
    counts: &mut [Vec<Vec<u32>>],
) {
    for (a, &(sa, ca)) in events.iter().enumerate() {
        for &(sb, cb) in &events[a + 1..] {
            let d = (sb - sa) / bin;
            if d > half as u64 {
                break;
            }
            let count = &mut counts[ca][cb][d as usize];
            *count = count.saturating_add(1);
        }
    }
}

/// Expected count per bin of a correlogram between trains of `n_i` and `n_j`
/// spikes if they were independent (phylib `firing_rate`): `n_i * n_j * bin / duration`.
pub fn ccg_baseline(n_i: usize, n_j: usize, bin_s: f64, duration_s: f64) -> f64 {
    // phylib uses `duration or 1.`, so a zero duration is not a division by zero.
    let duration_s = if duration_s == 0.0 { 1.0 } else { duration_s };
    n_i as f64 * n_j as f64 * bin_s / duration_s
}

/// Number of inter-spike intervals shorter than `refractory_samples`.
///
/// Both inputs are in *samples*, not seconds, so the caller doesn't need to
/// thread a sample rate through. `spike_times` must be sorted ascending.
///
/// # Examples
///
/// ```
/// use sorrel_compute::isi_violations;
/// use sorrel_io::SampleIndex;
///
/// // Spikes at samples 0, 5, 30, 35, 100 with refractory window 10:
/// //   intervals 5, 25, 5, 65 → two intervals are < 10.
/// let times = [0, 5, 30, 35, 100].map(SampleIndex);
/// assert_eq!(isi_violations(&times, 10), 2);
/// ```
pub fn isi_violations(spike_times: &[SampleIndex], refractory_samples: u64) -> usize {
    if spike_times.len() < 2 || refractory_samples == 0 {
        return 0;
    }
    spike_times
        .windows(2)
        .filter(|w| w[1].0.saturating_sub(w[0].0) < refractory_samples)
        .count()
}

impl SpikeSegments<'_> {
    pub(crate) fn isi_violations(self, times: &[SampleIndex], refractory_samples: u64) -> usize {
        if self.0.is_empty() {
            return isi_violations(times, refractory_samples);
        }
        self.trains(times)
            .map(|train| isi_violations(train, refractory_samples))
            .sum()
    }
}

/// Return sorted local indices to discard from runs of consecutive spikes
/// at most `tol_samples` apart. Keep the earliest spike with the highest
/// finite amplitude, or the first spike if amplitudes are missing or unusable.
pub fn duplicate_spike_indices(times: &[SampleIndex], amps: &[f32], tol_samples: u64) -> Vec<u32> {
    let mut duplicates = Vec::new();
    let mut start = 0;
    for run in times.chunk_by(|prev, next| next.0.saturating_sub(prev.0) <= tol_samples) {
        let end = start + run.len();
        if run.len() > 1 {
            let mut keep = start;
            if amps.len() >= times.len() {
                let mut best = f32::NEG_INFINITY;
                for (i, &amp) in amps[start..end].iter().enumerate() {
                    if amp.is_finite() && amp > best {
                        keep = start + i;
                        best = amp;
                    }
                }
            }
            duplicates.extend((start..end).filter(|&i| i != keep).map(|i| i as u32));
        }
        start = end;
    }
    duplicates
}

/// ISI violations per second, useful as a noise indicator (legitimate
/// neurons fire well below this rate after the refractory period).
/// `NaN` without a usable spike-train span or refractory window.
pub fn isi_violation_rate(
    spike_times: &[SampleIndex],
    refractory_samples: u64,
    sample_rate: f32,
) -> f32 {
    isi_violation_rate_from_count(spike_times, refractory_samples, sample_rate, || {
        isi_violations(spike_times, refractory_samples)
    })
}

/// As [`isi_violation_rate`], reusing the count from the quality breakdown.
/// Segment boundaries affect the numerator, not the first-to-last spike span.
pub fn isi_violation_rate_from_count(
    spike_times: &[SampleIndex],
    refractory_samples: u64,
    sample_rate: f32,
    count: impl FnOnce() -> usize,
) -> f32 {
    if spike_times.len() < 2
        || refractory_samples == 0
        || !sample_rate.is_finite()
        || sample_rate <= 0.0
    {
        return f32::NAN;
    }
    // QC exports round the first-to-last duration to f32 before dividing.
    let duration_s = (spike_times[spike_times.len() - 1]
        .0
        .saturating_sub(spike_times[0].0)) as f32
        / sample_rate;
    if duration_s <= 0.0 {
        return f32::NAN;
    }
    count() as f32 / duration_s
}

/// Hill et al. (2011) estimate of the refractory-period contamination
/// fraction `f_p` — the fraction of spikes in the cluster that are false
/// positives (from other units), inferred from how many spike pairs fall
/// inside the refractory window. `0.0` means no detectable contamination;
/// values approach (and are clamped at) `1.0` for heavily contaminated units.
/// Returns `NaN` when too few spikes to estimate or exposure is unavailable.
///
/// The estimator inverts the expected-violation relation
/// `N_viol = 2·t_ref·N²·f_p·(1−f_p) / T` (Hill et al. 2011, J. Neurosci.
/// 31:8699). We use the small-contamination linearisation
/// `f_p ≈ N_viol·T / (2·t_ref·N²)` and clamp the result to `[0, 1]`;
/// we do not solve the full quadratic or apply a separate saturation cutoff.
///
/// Note the `N²` denominator: `N_viol` grows with the number of spike *pairs*,
/// so the contamination *fraction* normalises by `N²`, not `N`. Accumulate
/// in `f64` for precision. For nonzero dead time use [`crate::refractory::hill_estimate`].
///
/// `refractory_samples` is the length of the refractory window in samples;
/// `exposure` is a trace sample count or the observation span. Interval
/// exposure counts only positive observable lags. When that exposure is
/// nonzero, duplicate timestamps still count as adjacent-ISI violations.
pub fn refractory_contamination<'a>(
    spike_times: &[SampleIndex],
    refractory_samples: u64,
    exposure: impl Into<RefractoryExposure<'a>>,
    sample_rate: f32,
) -> f32 {
    let exposure = exposure.into();
    contamination_from_count(
        spike_times.len(),
        || {
            exposure
                .segments
                .isi_violations(spike_times, refractory_samples)
        },
        refractory_samples,
        exposure,
        sample_rate,
    )
}

pub(crate) fn contamination_from_count(
    n_spikes: usize,
    violations: impl FnOnce() -> usize,
    refractory_samples: u64,
    exposure: RefractoryExposure<'_>,
    sample_rate: f32,
) -> f32 {
    let total_duration_samples = exposure.samples;
    if n_spikes < 2 || refractory_samples == 0 || total_duration_samples == 0 {
        return f32::NAN;
    }
    let n = n_spikes as f64;
    if let Some(span) = exposure.recorded {
        let ratio = exposure.recorded_ratio(span, refractory_samples);
        if ratio == 0.0 || !sample_rate.is_finite() || sample_rate <= 0.0 {
            return f32::NAN;
        }
        return ((violations() as f64 / (2.0 * ratio * n * n)) as f32).clamp(0.0, 1.0);
    }
    let total_s = total_duration_samples as f64 / sample_rate as f64;
    let rp_s = refractory_samples as f64 / sample_rate as f64;
    if !total_s.is_finite() || total_s <= 0.0 || rp_s <= 0.0 {
        return f32::NAN;
    }
    // Hill 2011 linearised false-positive fraction: N_viol·T / (2·t_ref·N²).
    let f_p = violations() as f64 * total_s / (2.0 * rp_s * n * n);
    (f_p as f32).clamp(0.0, 1.0)
}

/// Refractory-period windows in milliseconds. The default fixed window comes
/// from SpikeInterface's `compute_isi_violations` (1.5 ms). The default sweep
/// follows SpikeInterface's `compute_sliding_rp_violations` (0.25 ms steps,
/// excluding windows <= 0.5 ms, up to 10 ms), consistent with IBL/Steinmetz
/// slidingRP (Roth et al., 2026 preprint). Bombcell's `qualityParamValues.m`
/// uses a stricter 1 ms first window; set the exclusive minimum to 0.75 ms
/// with a 0.25 ms step to match that grid. These are defaults only, not an
/// implementation of the upstream statistical tests.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub struct RefractoryParams {
    pub fixed_ms: f32,
    /// Exclusive lower bound; the first window is `sweep_min_ms + sweep_step_ms`.
    pub sweep_min_ms: f32,
    /// Inclusive upper bound; only tested if it falls on the grid.
    pub sweep_max_ms: f32,
    pub sweep_step_ms: f32,
}

impl Default for RefractoryParams {
    fn default() -> Self {
        Self {
            fixed_ms: 1.5,
            sweep_min_ms: 0.5,
            sweep_max_ms: 10.0,
            sweep_step_ms: 0.25,
        }
    }
}

impl RefractoryParams {
    pub fn fixed_samples(&self, sr: f32) -> u64 {
        (f64::from(self.fixed_ms) * f64::from(sr) / 1000.0).round() as u64
    }

    pub fn validate(&self) -> Result<(), String> {
        if let Some((name, _)) = [
            ("fixed_ms", self.fixed_ms),
            ("sweep_min_ms", self.sweep_min_ms),
            ("sweep_max_ms", self.sweep_max_ms),
            ("sweep_step_ms", self.sweep_step_ms),
        ]
        .into_iter()
        .find(|(_, value)| !value.is_finite() || *value <= 0.0)
        {
            return Err(format!("{name} must be finite and greater than zero"));
        }
        if self.sweep_min_ms >= self.sweep_max_ms {
            return Err("sweep_min_ms must be less than sweep_max_ms".into());
        }
        if !(1..=1000).contains(&self.window_count()) {
            return Err("refractory sweep must contain between 1 and 1000 windows".into());
        }
        Ok(())
    }

    fn window_count(&self) -> usize {
        let n = (f64::from(self.sweep_max_ms) - f64::from(self.sweep_min_ms))
            / f64::from(self.sweep_step_ms);
        // Snap within 1e-3 of a step so decimal f32 inputs (0.1 .. 0.9 by 0.1)
        // keep an on-grid maximum; `windows` clamps the last one to the max.
        (n + 1e-3).floor() as usize
    }

    fn window_ms(&self, k: usize) -> f64 {
        f64::from(self.sweep_min_ms) + k as f64 * f64::from(self.sweep_step_ms)
    }

    pub(crate) fn windows(&self, sr: f32) -> impl Iterator<Item = u64> + '_ {
        (1..=self.window_count()).map(move |k| {
            let ms = self.window_ms(k).min(f64::from(self.sweep_max_ms));
            (ms * f64::from(sr) / 1000.0).round() as u64
        })
    }

    /// Minimise the linearised Hill estimate over the configured grid, rounded
    /// to samples. Ties prefer the longest window. Returns `(0.0, 0)` for an
    /// invalid grid or insufficient data.
    pub fn sweep<'a>(
        &self,
        times: &[SampleIndex],
        exposure: impl Into<RefractoryExposure<'a>>,
        sr: f32,
    ) -> (f32, u64) {
        if !sr.is_finite() || sr <= 0.0 || self.validate().is_err() {
            return (0.0, 0);
        }
        refractory_argmin(
            times,
            self.windows(sr).filter(|&rp| rp > 0),
            exposure.into(),
            sr,
        )
    }
}

/// Minimum of the linearised Hill estimate over a grid of refractory windows.
///
/// The true biological refractory period of a unit is unknown and varies, so
/// estimating contamination at a single fixed window is fragile. This sweeps
/// a range of candidate refractory periods `[min, max]` in `n_steps` and
/// returns the **smallest** Hill false-positive fraction across them. This
/// heuristic is biased low because short windows without violations win.
/// It is neither the Llobet et al. (2022) estimator nor the IBL sliding-RP test.
///
/// Returns 0 when there are too few spikes or the window range is degenerate.
/// The result is the same `[0, 1]` fraction as [`refractory_contamination`].
pub fn min_contamination_sliding_refractory(
    spike_times: &[SampleIndex],
    min_refractory_samples: u64,
    max_refractory_samples: u64,
    n_steps: usize,
    total_duration_samples: u64,
    sample_rate: f32,
) -> f32 {
    sliding_refractory_argmin(
        spike_times,
        min_refractory_samples,
        max_refractory_samples,
        n_steps,
        total_duration_samples,
        sample_rate,
    )
    .0
}

/// [`min_contamination_sliding_refractory`] plus the window (samples) that
/// attains it. Ties resolve to the **longest** such window. This is a grid
/// minimum of the linearised Hill estimate, not a sliding-RP statistical test
/// or an unbiased estimate of the true refractory period. `(0.0, 0)` in
/// degenerate cases.
pub fn sliding_refractory_argmin(
    spike_times: &[SampleIndex],
    min_refractory_samples: u64,
    max_refractory_samples: u64,
    n_steps: usize,
    total_duration_samples: u64,
    sample_rate: f32,
) -> (f32, u64) {
    sliding_refractory_argmin_with_exposure(
        spike_times,
        min_refractory_samples,
        max_refractory_samples,
        n_steps,
        total_duration_samples.into(),
        sample_rate,
    )
}

/// The legacy inclusive grid, with the same pair boundaries as the session sweep.
pub fn sliding_refractory_argmin_with_exposure(
    spike_times: &[SampleIndex],
    min_refractory_samples: u64,
    max_refractory_samples: u64,
    n_steps: usize,
    exposure: RefractoryExposure<'_>,
    sample_rate: f32,
) -> (f32, u64) {
    if max_refractory_samples < min_refractory_samples || max_refractory_samples == 0 {
        return (0.0, 0);
    }
    let lo = min_refractory_samples.max(1);
    let hi = max_refractory_samples.max(lo);
    let windows = (0..n_steps).map(|step| {
        // Linearly spaced refractory windows from lo to hi (inclusive).
        if n_steps == 1 {
            hi
        } else {
            lo + (u128::from(hi - lo) * step as u128 / (n_steps - 1) as u128) as u64
        }
    });
    refractory_argmin(spike_times, windows, exposure, sample_rate)
}

fn refractory_argmin(
    spike_times: &[SampleIndex],
    windows: impl Iterator<Item = u64>,
    exposure: RefractoryExposure<'_>,
    sample_rate: f32,
) -> (f32, u64) {
    if spike_times.len() < 2 || exposure.samples == 0 {
        return (0.0, 0);
    }
    let (mut min_contam, mut best_rp) = (f32::INFINITY, 0);
    for rp in windows {
        let c = refractory_contamination(spike_times, rp, exposure, sample_rate);
        if c <= min_contam {
            (min_contam, best_rp) = (c, rp);
        }
    }
    if min_contam.is_finite() {
        (min_contam, best_rp)
    } else {
        (0.0, 0)
    }
}

/// Fraction of up to `n_bins` evenly-sized time bins that contain at least one
/// spike. Closer to 1.0 indicates a unit that fires across the whole
/// recording (good); closer to 0.0 indicates a unit only present in part of
/// the recording (often drift / electrode contact loss). `NaN` without bins.
pub fn presence_ratio(
    spike_times: &[SampleIndex],
    span: impl Into<sorrel_io::SessionSpan>,
    n_bins: usize,
) -> f32 {
    let span = span.into();
    let total_duration_samples = span.duration_samples();
    let trace = span.source == sorrel_io::SpanSource::Trace;
    let n_bins = if trace {
        n_bins
    } else {
        n_bins.min(usize::try_from(total_duration_samples).unwrap_or(usize::MAX))
    };
    if n_bins == 0 || total_duration_samples == 0 {
        return f32::NAN;
    }
    if spike_times.is_empty() {
        return 0.0;
    }
    let mut filled = vec![false; n_bins];
    for offset in recorded_offsets(&span, spike_times) {
        filled[presence_bin(offset, total_duration_samples, n_bins)] = true;
    }
    let count = filled.iter().filter(|&&b| b).count();
    count as f32 / n_bins as f32
}

// Trace-backed offsets in sorrel-io assume one zero-based, contiguous
// recording. Use the actual intervals here even for gapped trace spans.
pub(crate) fn recorded_offsets<'a>(
    span: &'a sorrel_io::SessionSpan,
    times: &'a [SampleIndex],
) -> impl Iterator<Item = u64> + 'a {
    let mut base = 0;
    span.intervals().flat_map(move |(start, end)| {
        let offset = base;
        base += end.0 - start.0;
        let lo = times.partition_point(|&t| t < start);
        let trace_end = span.source == sorrel_io::SpanSource::Trace && end == span.end;
        let hi = times.partition_point(|&t| t < end || (trace_end && t == end));
        times[lo..hi].iter().map(move |t| offset + (t.0 - start.0))
    })
}

pub(crate) fn presence_bin(offset: u64, duration: u64, bins: usize) -> usize {
    let idx = u128::from(offset) * bins as u128 / u128::from(duration.max(bins as u64));
    (idx as usize).min(bins - 1)
}

/// 95th minus 5th percentile firing rate in Hz over `bins` equal bins
/// of recorded time. Linear rank interpolation (SI `compute_firing_ranges`).
/// Unavailable for empty trains or bins shorter than one sample.
pub fn firing_rate_range(
    times: &[SampleIndex],
    span: impl Into<sorrel_io::SessionSpan>,
    bins: usize,
    sr: f32,
) -> f32 {
    let span = span.into();
    let duration = span.recorded_samples();
    if bins == 0 || duration < bins as u64 || times.is_empty() || sr <= 0.0 || !sr.is_finite() {
        return f32::NAN;
    }
    let mut counts = vec![0usize; bins];
    for offset in recorded_offsets(&span, times) {
        counts[presence_bin(offset, duration, bins)] += 1;
    }
    counts.sort_unstable();
    if counts[bins - 1] == 0 {
        return f32::NAN;
    }
    let percentile = |p: f64| {
        let rank = (bins - 1) as f64 * p;
        let low = counts[rank.floor() as usize] as f64;
        low + rank.fract() * (counts[rank.ceil() as usize] as f64 - low)
    };
    ((percentile(0.95) - percentile(0.05)) * bins as f64 * f64::from(sr) / duration as f64) as f32
}

/// Local ISI variation (Holt et al., 1996): mean `2 |a-b| / (a+b)`
/// over consecutive intervals within each segment. Skip zero-denominator
/// triples; return NaN if none remain.
pub fn cv2(times: &[SampleIndex], segments: SpikeSegments<'_>) -> f32 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for train in segments.trains(times) {
        for w in train.windows(3) {
            let (Some(a), Some(b)) = (w[1].0.checked_sub(w[0].0), w[2].0.checked_sub(w[1].0))
            else {
                return f32::NAN;
            };
            if a + b > 0 {
                sum += 2.0 * a.abs_diff(b) as f64 / (a + b) as f64;
                count += 1;
            }
        }
    }
    if count == 0 {
        f32::NAN
    } else {
        (sum / count as f64) as f32
    }
}

/// Mean amplitude across the cluster's spikes. Returns `NaN` for an empty input.
pub fn mean_amplitude(amps: &[f32]) -> f32 {
    if amps.is_empty() {
        return f32::NAN;
    }
    crate::mean_f64(amps) as f32
}

/// Sample standard deviation of amplitudes (Bessel-corrected). Returns `NaN`
/// for fewer than 2 samples.
pub fn std_amplitude(amps: &[f32]) -> f32 {
    if amps.len() < 2 {
        return f32::NAN;
    }
    crate::distribution::Moments::from_f32(amps).sample_std() as f32
}

/// Crude amplitude SNR: |mean| / std. Returns `NaN` for fewer than 2 samples
/// and 0 for measured constant amplitudes. This is *not* phylib's formal
/// isolation SNR — that one needs full waveform extraction.
pub fn amplitude_snr(amps: &[f32]) -> f32 {
    if amps.len() < 2 {
        return f32::NAN;
    }
    let m = crate::distribution::Moments::from_f32(amps);
    let s = m.sample_std();
    if s <= 0.0 {
        return 0.0;
    }
    (m.mean.abs() / s) as f32
}

/// Fraction of amplitudes below `threshold`. phylib's amplitude-cutoff
/// metric estimates the fraction of *missed* spikes by looking at the
/// shape of the amplitude distribution; this is a much cheaper proxy that's
/// useful as a column in the cluster table. `NaN` without amplitudes.
pub fn fraction_below(amps: &[f32], threshold: f32) -> f32 {
    if amps.is_empty() {
        return f32::NAN;
    }
    let n = amps.iter().filter(|&&a| a < threshold).count();
    n as f32 / amps.len() as f32
}

#[cfg(test)]
mod tests {
    #[test]
    fn custom_refractory_sweep_matches_brute_force_hill_minimum() {
        let params = RefractoryParams {
            fixed_ms: 2.25,
            sweep_min_ms: 0.75,
            sweep_max_ms: 4.2,
            sweep_step_ms: 1.0,
        };
        // At 2 kHz the candidate widths are 4, 6, 8 samples. The
        // final 4.2 ms endpoint is not a grid point.
        for train in [[0, 2, 6, 40, 54], [0, 8, 16, 40, 54], [0, 0, 5, 9, 54]] {
            let mut candidates = [4, 6, 8].map(|width| {
                let violations = train.windows(2).filter(|p| p[1] - p[0] < width).count();
                let hill = (violations as f32 * 60.0 / (2 * width * 25) as f32).min(1.0);
                (hill, width)
            });
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
            assert_eq!(params.sweep(&si(train), 60, 2_000.0), candidates[0]);
        }
        assert_eq!(params.fixed_samples(2_000.0), 5);
        let times = si([0, 2, 7, 20]);
        assert_eq!(isi_violations(&times, 2), 0);
        assert_eq!(isi_violations(&times, 5), 1);
        assert_eq!(isi_violations(&times, 6), 2);
        assert_eq!(isi_violation_rate(&times, 5, 2_000.0), 100.0);
        assert_eq!(refractory_contamination(&times, 5, 40, 2_000.0), 0.25);
    }

    #[test]
    fn grid_size_limits_and_coarse_sample_rounding() {
        let mut params = RefractoryParams {
            sweep_min_ms: 1.0,
            sweep_max_ms: 1001.0,
            sweep_step_ms: 1.0,
            ..Default::default()
        };
        assert!(params.validate().is_ok());
        assert_eq!(params.windows(1_000.0).last(), Some(1001));
        for invalid_max in [1.5, 1002.0] {
            params.sweep_max_ms = invalid_max;
            assert!(params.validate().unwrap_err().contains("1 and 1000"));
        }
        params.sweep_max_ms = 6.9;
        assert_eq!(params.windows(200.0).collect::<Vec<_>>(), [0, 1, 1, 1, 1]);
        assert_eq!(params.sweep(&si([0, 1]), 10, 200.0), (0.0, 1));
        assert_eq!(params.sweep(&si([0, 1]), 10, 50.0), (0.0, 0));
    }

    #[test]
    fn default_refractory_grid_at_multiple_sample_rates() {
        let params = RefractoryParams::default();
        for (rate, fixed, final_width) in [
            (1_000.0, 2, 10),
            (12_500.0, 19, 125),
            (20_000.0, 30, 200),
            (44_100.0, 66, 441),
        ] {
            assert_eq!(params.fixed_samples(rate), fixed);
            // Exact boundary never counts as an ISI violation. Every candidate
            // is clean, so the last (longest) window must win.
            let times = si([0, final_width, 2 * final_width]);
            assert_eq!(
                params.sweep(&times, 4 * final_width, rate),
                (0.0, final_width)
            );
            assert_eq!(params.sweep(&times[..1], 4 * final_width, rate), (0.0, 0));
        }
    }

    #[test]
    fn duplicate_indices_use_inclusive_consecutive_gaps() {
        let times = si([0, 2, 4, 7, 9, 11]);
        assert!(duplicate_spike_indices(&[], &[], 2).is_empty());
        assert!(duplicate_spike_indices(&times[..1], &[], 2).is_empty());
        assert!(duplicate_spike_indices(&times, &[], 1).is_empty());
        assert_eq!(
            duplicate_spike_indices(&times, &[1.0, 3.0, 2.0, 1.0, 2.0, 3.0], 2),
            [0, 2, 3, 4]
        );
    }

    #[test]
    fn duplicate_indices_keep_earliest_ties_and_ignore_nonfinite_amplitudes() {
        let times = si([10, 10, 10, 10]);
        for amps in [&[][..], &[1.0, 5.0][..], &[f32::NAN; 4][..]] {
            assert_eq!(duplicate_spike_indices(&times, amps, 0), [1, 2, 3]);
        }
        assert_eq!(
            duplicate_spike_indices(&times, &[f32::NAN, -2.0, -2.0, f32::INFINITY], 0),
            [0, 2, 3]
        );
    }

    #[test]
    fn default_refractory_grid_at_30_khz() {
        let params = RefractoryParams::default();
        assert_eq!(params.fixed_samples(30_000.0), 45);
        assert_eq!(params.validate(), Ok(()));
        let expected: Vec<_> = (3_u64..=40)
            .map(|quarter_ms| (15 * quarter_ms).div_ceil(2))
            .collect();
        assert_eq!(expected.len(), 38);
        assert_eq!(params.windows(30_000.0).collect::<Vec<_>>(), expected);
        assert_eq!(params.sweep(&si([0, 300, 600]), 900, 30_000.0), (0.0, 300));
        assert_eq!(params.sweep(&[], 900, 30_000.0), (0.0, 0));
    }

    #[test]
    fn rejects_invalid_refractory_params() {
        let d = RefractoryParams::default();
        for p in [
            RefractoryParams {
                sweep_min_ms: d.sweep_max_ms,
                ..d
            },
            RefractoryParams {
                sweep_min_ms: d.sweep_max_ms + 1.0,
                ..d
            },
            RefractoryParams {
                sweep_step_ms: 0.0,
                ..d
            },
            RefractoryParams {
                sweep_step_ms: -1.0,
                ..d
            },
            RefractoryParams {
                fixed_ms: f32::NAN,
                ..d
            },
            RefractoryParams {
                sweep_step_ms: 0.001,
                ..d
            },
            RefractoryParams {
                sweep_step_ms: 20.0,
                ..d
            },
        ] {
            assert!(p.validate().is_err(), "{p:?}");
        }
    }

    #[test]
    fn decimal_refractory_step_includes_rounded_endpoint() {
        let params = RefractoryParams {
            sweep_step_ms: 0.1,
            ..Default::default()
        };
        assert_eq!(params.windows(30_000.0).count(), 95);
        assert_eq!(params.windows(30_000.0).last(), Some(300));
        let short = RefractoryParams {
            sweep_min_ms: 0.1,
            sweep_step_ms: 0.1,
            sweep_max_ms: 0.9,
            ..Default::default()
        };
        assert_eq!(short.windows(30_000.0).count(), 8);
        assert_eq!(short.windows(30_000.0).last(), Some(27));
        let off_grid = RefractoryParams {
            sweep_max_ms: 0.95,
            ..short
        };
        assert_eq!(off_grid.windows(30_000.0).last(), Some(27));
    }
    use super::*;

    fn si<const N: usize>(xs: [u64; N]) -> [SampleIndex; N] {
        xs.map(SampleIndex)
    }

    fn siv(xs: impl IntoIterator<Item = u64>) -> Vec<SampleIndex> {
        xs.into_iter().map(SampleIndex).collect()
    }

    /// Expected counts generated by phylib `stats.ccg.correlograms`
    /// (`spike_times = (samples + 0.5) / 30000`, clusters [0, 1, 2],
    /// sample_rate 30000, bin_size 0.001, window_size 0.01, symmetrize=True)
    /// on these trains, which include a cross-cluster tie at sample 600.
    #[test]
    fn correlograms_match_phylib() {
        let t0 = siv([
            175, 211, 345, 366, 502, 535, 537, 554, 600, 730, 919, 1209, 1220, 1372, 1422,
        ]);
        let t1 = siv([
            250, 391, 823, 904, 940, 1030, 1068, 1092, 1099, 1191, 1456, 1468,
        ]);
        let t2 = siv([183, 201, 290, 312, 600, 763, 949, 1136, 1176, 1213, 1349]);
        #[rustfmt::skip]
        let expected: [[[u32; 11]; 3]; 3] = [
            [
                [8, 3, 1, 2, 6, 5, 6, 2, 1, 3, 8],
                [3, 5, 6, 0, 0, 3, 4, 2, 3, 1, 2],
                [4, 2, 0, 4, 5, 4, 3, 3, 3, 3, 1],
            ],
            [
                [2, 1, 3, 2, 4, 3, 0, 0, 6, 5, 3],
                [4, 4, 4, 3, 3, 3, 3, 3, 4, 4, 4],
                [2, 2, 4, 4, 2, 2, 4, 4, 3, 4, 1],
            ],
            [
                [1, 3, 3, 3, 3, 4, 5, 4, 0, 2, 4],
                [1, 4, 3, 4, 4, 2, 2, 4, 4, 2, 2],
                [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
            ],
        ];
        let got = correlograms(&[&t0, &t1, &t2], 30000.0, 0.001, 0.01);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(got[i][j], expected[i][j], "ccg[{i}][{j}]");
            }
        }
        // 1 ms / 50 ms gives phylib's 51 bins.
        assert_eq!(correlograms(&[&t0], 30000.0, 0.001, 0.05)[0][0].len(), 51);
    }

    #[test]
    fn ccg_baseline_is_phylib_firing_rate() {
        assert_eq!(ccg_baseline(10, 20, 0.001, 100.0), 0.002);
        assert_eq!(ccg_baseline(10, 20, 0.001, 0.0), 0.2);
    }

    #[test]
    fn isi_violations_counts_short_intervals_only() {
        // Spikes at t = 0, 5, 30, 35, 100. Refractory = 10.
        // Intervals: 5 (viol), 25 (ok), 5 (viol), 65 (ok). -> 2.
        let times = si([0, 5, 30, 35, 100]);
        assert_eq!(isi_violations(&times, 10), 2);
    }

    #[test]
    fn isi_violations_handles_short_inputs() {
        assert_eq!(isi_violations(&[], 10), 0);
        assert_eq!(isi_violations(&si([5]), 10), 0);
    }

    #[test]
    fn isi_violations_zero_window_is_zero() {
        assert_eq!(isi_violations(&si([0, 5, 10]), 0), 0);
    }

    #[test]
    fn isi_violation_rate_is_missing_without_spike_span() {
        assert!(isi_violation_rate(&[], 10, 1000.0).is_nan());
        assert!(isi_violation_rate(&si([5]), 10, 1000.0).is_nan());
        assert!(isi_violation_rate(&si([0, 5]), 10, 0.0).is_nan());
        assert!(isi_violation_rate(&si([5, 5]), 10, 1000.0).is_nan());
    }

    #[test]
    fn isi_violation_rate_normalises_by_recording_duration() {
        // Spike train spanning 1 second at 1000 Hz, with 1 violation.
        // Times in samples: [0, 50, 1000]. RP = 100 samples.
        // viol = 1 (the 0→50 gap). duration = 1 s. rate = 1.0 /s.
        let times = si([0u64, 50, 1000]);
        assert!((isi_violation_rate(&times, 100, 1000.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn hill_counts_duplicate_timestamps_in_a_declared_span() {
        let times = siv((0..10_000).step_by(100).flat_map(|t| [t, t]));
        let span = sorrel_io::SessionSpan::contiguous(
            0.into(),
            10_000.into(),
            sorrel_io::SpanSource::Declared("/intervals/epochs"),
        );
        assert_eq!(isi_violations(&times, 2), 100);
        assert_eq!(refractory_contamination(&times, 2, &span, 1000.0), 1.0);
    }

    #[test]
    fn presence_ratio_empty_returns_zero() {
        assert_eq!(presence_ratio(&[], 1000, 10), 0.0);
        assert!(presence_ratio(&si([1, 2, 3]), 0, 10).is_nan());
        assert!(presence_ratio(&si([1, 2, 3]), 100, 0).is_nan());
    }

    #[test]
    fn presence_ratio_full_coverage_is_one() {
        // 10 bins of width 100. Place a spike in each bin.
        let times = siv((0..10).map(|i| i as u64 * 100 + 50));
        assert_eq!(presence_ratio(&times, 1000, 10), 1.0);
    }

    #[test]
    fn presence_ratio_half_coverage_is_half() {
        // 4 bins of width 100. Put spikes only in the first 2.
        let times = si([10u64, 50, 110, 150]);
        assert!((presence_ratio(&times, 400, 4) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn presence_ratio_uses_half_open_offset_span() {
        let span = sorrel_io::SessionSpan::contiguous(
            SampleIndex(1_000),
            SampleIndex(1_100),
            sorrel_io::SpanSource::Declared("/intervals/epochs"),
        );
        assert_eq!(
            presence_ratio(&si([999, 1_000, 1_024, 1_100]), span, 4),
            0.25
        );
    }

    #[test]
    fn short_trace_presence_preserves_requested_bins() {
        assert_eq!(presence_ratio(&[SampleIndex(1)], 10, 50), 0.02);
    }

    #[test]
    fn presence_ratio_uses_only_bins_with_exposure() {
        let span = sorrel_io::SessionSpan::contiguous(
            SampleIndex(100),
            SampleIndex(110),
            sorrel_io::SpanSource::Declared("/intervals/epochs"),
        );
        assert_eq!(presence_ratio(&si([101]), span.clone(), 50), 0.10);
        assert_eq!(presence_ratio(&siv(100..110), span, 50), 1.0);
    }

    #[test]
    fn mean_amplitude_handles_empty() {
        assert!(mean_amplitude(&[]).is_nan());
    }

    #[test]
    fn std_amplitude_is_missing_for_short_inputs() {
        assert!(std_amplitude(&[]).is_nan());
        assert!(std_amplitude(&[5.0]).is_nan());
    }

    #[test]
    fn std_amplitude_matches_known_value() {
        // Variance of [1, 2, 3, 4] (Bessel) = sum((x-2.5)^2)/3 = (2.25+0.25+0.25+2.25)/3 = 5/3
        let s = std_amplitude(&[1.0, 2.0, 3.0, 4.0]);
        assert!((s - (5.0_f32 / 3.0).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn amplitude_snr_zero_when_std_is_zero() {
        assert!(amplitude_snr(&[]).is_nan());
        assert!(amplitude_snr(&[5.0]).is_nan());
        assert_eq!(amplitude_snr(&[5.0, 5.0, 5.0]), 0.0);
    }

    #[test]
    fn fraction_below_counts_strict_less_than() {
        assert!(fraction_below(&[], 1.0).is_nan());
        assert_eq!(fraction_below(&[0.5, 1.0, 2.0, 3.0], 1.0), 0.25);
        assert_eq!(fraction_below(&[0.5, 0.5, 0.5], 1.0), 1.0);
        assert_eq!(fraction_below(&[2.0, 3.0], 1.0), 0.0);
    }

    #[test]
    fn refractory_contamination_zero_for_clean_train() {
        // Spikes spread out beyond the refractory window — contamination = 0.
        let times = si([0u64, 10_000, 20_000, 30_000]);
        let rp = 100;
        let total = 30_000;
        assert_eq!(refractory_contamination(&times, rp, total, 1000.0), 0.0);
    }

    #[test]
    fn refractory_contamination_positive_when_violations_present() {
        // Two close-together spikes inside RP window.
        let times = si([0u64, 5, 1_000, 5_000]);
        let rp = 100;
        let total = 5_000;
        let c = refractory_contamination(&times, rp, total, 1000.0);
        assert!(c > 0.0);
    }

    /// Golden test for the Hill (2011) estimator: build a large train with a
    /// *known* number of refractory violations and confirm the recovered
    /// false-positive fraction matches the analytic value
    /// `f_p = N_viol·T / (2·t_ref·N²)`.
    ///
    /// This is the regression guard for the `N²` denominator. The previous
    /// implementation divided by `N` instead of `N²`, which for `N = 10_000`
    /// inflated the result by ~10_000× (the value saturated far above 1.0,
    /// killing the contamination score). With the fix the recovered fraction
    /// lands near the injected ~4.7% and stays well inside `[0, 1]`.
    #[test]
    fn refractory_contamination_recovers_known_fraction() {
        let n: u64 = 10_000;
        let k: u64 = 19; // injected consecutive violations
        let t_ref: u64 = 60; // 2 ms at 30 kHz
        let normal_gap: u64 = 3_000; // well outside the refractory window

        // First `k` inter-spike gaps are inside the refractory window; the
        // rest are not → exactly `k` ISI violations.
        let mut times = Vec::with_capacity(n as usize);
        let mut cursor = 0u64;
        for j in 0..n {
            times.push(SampleIndex(cursor));
            cursor += if j < k { 10 } else { normal_gap };
        }
        let total = cursor; // recording length = last spike position
        assert_eq!(isi_violations(&times, t_ref) as u64, k);

        let recovered = refractory_contamination(&times, t_ref, total, 30_000.0);
        let expected =
            (k as f64 * total as f64 / (2.0 * t_ref as f64 * n as f64 * n as f64)) as f32;
        assert!(
            (recovered - expected).abs() < 1e-3,
            "recovered {recovered} != analytic {expected}",
        );
        // The old (÷N instead of ÷N²) formula returned ~N× this, far above 1.
        assert!(
            recovered < 0.2,
            "recovered fraction {recovered} implausibly large — N² denominator regressed?",
        );
    }

    #[test]
    fn sliding_refractory_min_is_clean_for_spread_train() {
        // Well-spread train: no violations at any swept refractory period.
        let times = siv((0..200).map(|i| (i as u64 + 1) * 10_000));
        let total = 2_000_000;
        let c = min_contamination_sliding_refractory(&times, 30, 300, 8, total, 30_000.0);
        assert_eq!(c, 0.0);
    }

    #[test]
    fn sliding_refractory_min_never_exceeds_single_window() {
        // Some close pairs → nonzero contamination. The swept minimum must be
        // ≤ the estimate at any single refractory window in the swept range.
        let mut v = vec![0u64];
        for i in 0..500u64 {
            // Mostly spaced, but every 25th spike sits inside the refractory
            // window of its predecessor.
            let gap = if i % 25 == 0 { 20 } else { 5_000 };
            v.push(v.last().unwrap() + gap);
        }
        let times = siv(v);
        let total = *times.last().unwrap();
        let min_c = min_contamination_sliding_refractory(&times, 30, 300, 10, total.0, 30_000.0);
        let at_max = refractory_contamination(&times, 300, total.0, 30_000.0);
        assert!((0.0..=1.0).contains(&min_c));
        assert!(
            min_c <= at_max + 1e-6,
            "swept min {min_c} should not exceed single-window {at_max}",
        );
    }

    #[test]
    fn correlogram_lags_do_not_depend_on_clock_origin() {
        let expected = [0, 1, 0, 1, 0];
        for end in [u64::MAX, 1 << 63] {
            let times = si([end - 2, end]);
            assert_eq!(auto_correlogram(&times, 5, 5), expected);
            assert_eq!(cross_correlogram(&times, &times, 5, 5), [0, 1, 2, 1, 0]);
        }
    }

    #[test]
    fn cross_correlogram_total_count_matches_pair_count_within_window() {
        // Two trains with all pairs within ±max_lag: expect total = |a|*|b|.
        let a = si([0u64, 5, 10]);
        let b = si([1u64, 4, 9]);
        let h = cross_correlogram(&a, &b, 100, 20);
        assert_eq!(h.iter().copied().sum::<u32>(), 9);
    }

    #[test]
    fn cross_correlogram_outside_window_is_dropped() {
        let a = si([0u64]);
        let b = si([50u64, 200]);
        let h = cross_correlogram(&a, &b, 60, 12);
        // Only the first b is within ±60.
        assert_eq!(h.iter().copied().sum::<u32>(), 1);
    }

    #[test]
    fn auto_correlogram_excludes_zero_lag_diagonal() {
        // Single spike — nothing to correlate with itself.
        let times = si([42u64]);
        let h = auto_correlogram(&times, 50, 10);
        assert_eq!(h.iter().copied().sum::<u32>(), 0);
    }

    #[test]
    fn correlogram_pair_counter_saturates() {
        let mut counts = vec![vec![vec![u32::MAX - 1, 0]]];
        count_correlogram_pairs(&[(5, 0), (5, 0), (5, 0), (6, 0)], 1, 1, &mut counts);
        assert_eq!(counts, [vec![vec![u32::MAX, 3]]]);
    }

    #[test]
    fn auto_correlogram_counts_each_off_diagonal_pair_twice() {
        // Two spikes 5 samples apart -> contributes a (+5) and a (-5).
        let times = si([10u64, 15]);
        let h = auto_correlogram(&times, 50, 10);
        assert_eq!(h.iter().copied().sum::<u32>(), 2);
    }

    #[test]
    fn empty_inputs_return_zero_histograms() {
        let h = cross_correlogram(&[], &si([1, 2]), 10, 5);
        assert_eq!(h, vec![0; 5]);
        let h = auto_correlogram(&[], 10, 5);
        assert_eq!(h, vec![0; 5]);
    }

    /// CCG(a,b) and CCG(b,a) count exactly the same set of pairs, just
    /// mirrored around the zero-lag bin. The strongest invariant we can
    /// state without arguing about half-open bin boundaries is that the
    /// two have equal totals.
    #[test]
    fn cross_correlogram_total_count_is_symmetric_under_swap() {
        let a = siv([10, 50, 90, 130]);
        let b = siv([20, 60, 100]);
        let bins = 20usize;
        let max_lag = 100u64;

        let ab = cross_correlogram(&a, &b, max_lag, bins);
        let ba = cross_correlogram(&b, &a, max_lag, bins);
        let total_ab: u32 = ab.iter().sum();
        let total_ba: u32 = ba.iter().sum();
        assert_eq!(total_ab, total_ba, "CCG totals must match under swap");
    }

    /// ACG is symmetric around its centre (every off-diagonal pair is
    /// counted twice — once for each direction).
    #[test]
    fn auto_correlogram_is_symmetric_around_centre() {
        let times = siv((0..20).map(|i| (i * 37) as u64 + 5));
        let bins = 30usize;
        let h = auto_correlogram(&times, 1000, bins);
        for i in 0..bins / 2 {
            let mirror = bins - 1 - i;
            // Allow ±1 slop from rounding when 2*max_lag/bins isn't integer.
            let diff = (h[i] as i32 - h[mirror] as i32).abs();
            assert!(
                diff <= 1,
                "ACG asymmetry at bin {i}↔{mirror}: {} vs {} (diff {diff})",
                h[i],
                h[mirror],
            );
        }
    }

    /// ISI violations + presence ratio combined: a perfectly clean,
    /// well-distributed train spanning the full recording has 0 violations
    /// and full presence.
    #[test]
    fn well_distributed_clean_train_has_perfect_metrics() {
        let times = siv((0..100).map(|i| (i as u64 + 1) * 1000));
        // Total = max spike time, so every bin has at least one spike.
        let total = 100_000u64;
        assert_eq!(isi_violations(&times, 100), 0);
        assert!(
            (presence_ratio(&times, total, 10) - 1.0).abs() < 1e-6,
            "presence ratio not 1.0: got {}",
            presence_ratio(&times, total, 10)
        );
    }

    /// SNR scales correctly: doubling all amplitudes leaves SNR unchanged.
    #[test]
    fn amplitude_snr_is_scale_invariant() {
        let amps = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let scaled: Vec<f32> = amps.iter().map(|v| v * 7.0).collect();
        let s1 = amplitude_snr(&amps);
        let s2 = amplitude_snr(&scaled);
        assert!(
            (s1 - s2).abs() < 1e-5,
            "snr changed under uniform scaling: {s1} vs {s2}",
        );
    }
}
