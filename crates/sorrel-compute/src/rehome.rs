//! Waveform and temporal evidence for moving a fragment to another unit.
//!
//! Waveforms are interleaved by sample on one common, ordered channel basis.
//! Use identical preprocessing, noise scales and lag bounds for every unit in
//! a shortlist. Temporal evidence is diagnostic; it cannot nominate a target.

use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::{cmp::Ordering, ops::Range};

use sorrel_io::ClusterId;

use crate::{Biquad, BiquadState};

const MAD_TO_SIGMA: f64 = 1.4826;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighPassPhase {
    /// A single forward pass, matching the trace display.
    Causal,
    /// Forward and backward passes; supply settling margin at both ends.
    ZeroPhase,
}

#[derive(Clone, Copy, Debug)]
pub struct HighPass {
    pub cutoff_hz: f32,
    pub sample_rate: f32,
    pub phase: HighPassPhase,
}

/// Reference each sample to the median of the full verified shank channel pool,
/// then filter and retain only `snippet` (a half-open frame range) in the
/// requested channel order. The caller supplies real settling frames before the
/// snippet for a causal pass and on both sides for zero phase. Filter state is
/// independent per channel, so channels not retained need no filter pass.
/// `already_highpassed` skips HP, not CMR. Returns `None` for invalid geometry,
/// nonfinite data in the processed range or an invalid active filter.
pub fn preprocess_shank_window_and_slice(
    raw: &[f32],
    n_shank_channels: usize,
    comparison_channel_positions: &[usize],
    snippet: Range<usize>,
    high_pass: Option<HighPass>,
    already_highpassed: bool,
) -> Option<Vec<f32>> {
    if n_shank_channels == 0
        || !raw.len().is_multiple_of(n_shank_channels)
        || snippet.is_empty()
        || snippet.end > raw.len() / n_shank_channels
        || comparison_channel_positions.is_empty()
        || comparison_channel_positions
            .iter()
            .enumerate()
            .any(|(i, ch)| {
                *ch >= n_shank_channels || comparison_channel_positions[..i].contains(ch)
            })
    {
        return None;
    }
    let (filter, backwards) = match high_pass.filter(|_| !already_highpassed) {
        Some(hp)
            if hp.sample_rate.is_finite()
                && hp.cutoff_hz.is_finite()
                && hp.cutoff_hz > 0.0
                && hp.cutoff_hz < hp.sample_rate * 0.5 =>
        {
            (
                Some(Biquad::butterworth_hp(hp.cutoff_hz, hp.sample_rate)),
                hp.phase == HighPassPhase::ZeroPhase,
            )
        }
        Some(_) => return None,
        None => (None, false),
    };
    let frames = raw.len() / n_shank_channels;
    let n_comp = comparison_channel_positions.len();
    let mut scratch = vec![0.0; n_shank_channels];
    let mut states = vec![BiquadState::default(); n_comp * usize::from(filter.is_some())];
    let mut output = Vec::with_capacity(n_comp * if backwards { frames } else { snippet.len() });
    let processed = if backwards {
        0..frames
    } else if filter.is_some() {
        0..snippet.end
    } else {
        snippet.clone()
    };
    for t in processed {
        let row = &raw[t * n_shank_channels..(t + 1) * n_shank_channels];
        if !copy_finite(row, &mut scratch) {
            return None;
        }
        let reference = median_in_place(&mut scratch)?;
        for (i, &ch) in comparison_channel_positions.iter().enumerate() {
            let centered = (f64::from(row[ch]) - reference) as f32;
            let value = match filter {
                Some(f) => f.step(centered, &mut states[i]),
                None => centered,
            };
            if !value.is_finite() {
                return None;
            }
            if backwards || t >= snippet.start {
                output.push(value);
            }
        }
    }
    if let Some(f) = filter.filter(|_| backwards) {
        states.fill(BiquadState::default());
        for row in output.chunks_exact_mut(n_comp).rev() {
            for (value, state) in row.iter_mut().zip(&mut states) {
                *value = f.step(*value, state);
                if !value.is_finite() {
                    return None;
                }
            }
        }
        output.copy_within(snippet.start * n_comp..snippet.end * n_comp, 0);
        output.truncate(snippet.len() * n_comp);
    }
    Some(output)
}

fn copy_finite(src: &[f32], dst: &mut [f64]) -> bool {
    src.iter().zip(dst).all(|(&x, y)| {
        *y = f64::from(x);
        x.is_finite()
    })
}

fn median_in_place(xs: &mut [f64]) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    let n = xs.len();
    let (lower, upper, _) = xs.select_nth_unstable_by(n / 2, f64::total_cmp);
    Some(if n.is_multiple_of(2) {
        (lower.iter().copied().fold(f64::NEG_INFINITY, f64::max) + *upper) * 0.5
    } else {
        *upper
    })
}

/// Gaussian-consistent MAD on interleaved baseline samples in comparison-channel
/// order. `floor` must be positive (in input amplitude units), including for
/// flat or quantized channels. Returns `None` for empty or invalid input.
pub fn estimate_channel_noise_mad(
    baseline: &[f32],
    n_comp_channels: usize,
    floor: f32,
) -> Option<Vec<f32>> {
    if baseline.is_empty()
        || n_comp_channels == 0
        || !baseline.len().is_multiple_of(n_comp_channels)
        || !floor.is_finite()
        || floor <= 0.0
        || !baseline.iter().all(|x| x.is_finite())
    {
        return None;
    }
    let mut scratch = Vec::with_capacity(baseline.len() / n_comp_channels);
    (0..n_comp_channels)
        .map(|ch| {
            scratch.clear();
            scratch.extend(
                baseline[ch..]
                    .iter()
                    .step_by(n_comp_channels)
                    .map(|&x| f64::from(x)),
            );
            let center = median_in_place(&mut scratch)?;
            for x in &mut scratch {
                *x = (*x - center).abs();
            }
            let sigma = MAD_TO_SIGMA * median_in_place(&mut scratch)?;
            Some(sigma.clamp(f64::from(floor), f64::from(f32::MAX)) as f32)
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct TemplateParams {
    /// Width of non-overlapping bins on the recording clock, in samples.
    pub bin_width_samples: u64,
    /// The farthest usable waveform reference in samples, for both LOO and scoring.
    pub max_drift_gap_samples: u64,
    /// Lag in frames. At least one frame must remain after trimming both edges.
    pub max_lag: usize,
}

/// Summary of the per-spike leave-one-out observations. MAD is unscaled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitDistribution {
    pub median: f64,
    pub mad: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
}

impl FitDistribution {
    fn from_sorted(values: &[f64]) -> Option<Self> {
        let p = |q| percentile_sorted(values, q);
        let median = p(0.5)?;
        let mut deviations: Vec<_> = values.iter().map(|x| (x - median).abs()).collect();
        Some(Self {
            median,
            mad: median_in_place(&mut deviations)?,
            p90: p(0.9)?,
            p95: p(0.95)?,
            p99: p(0.99)?,
        })
    }
}

fn percentile_sorted(values: &[f64], q: f64) -> Option<f64> {
    let x = values.len().checked_sub(1)? as f64 * q;
    let lo = x.floor() as usize;
    let start = *values.get(lo)?;
    let end = values.get(lo.saturating_add(1)).copied().unwrap_or(start);
    Some(start + x.fract() * (end - start))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossFittedCalibration {
    pub n_spikes: usize,
    pub residual: FitDistribution,
    pub amplitude_ratio: FitDistribution,
}

#[derive(Debug)]
struct TemplateBin {
    index: u64,
    /// Sums during cross-fitting, then means. Both are in noise units.
    waveform: Vec<f64>,
    count: usize,
}

/// Local means of whitened waveforms and their leave-one-out calibration.
/// The full spike train, not just the extracted references, is used for collisions.
#[derive(Debug)]
pub struct CandidateWaveformModel<'a> {
    target: ClusterId,
    spike_samples: &'a [u64],
    sigma: &'a [f32],
    params: TemplateParams,
    bins: Vec<TemplateBin>,
    references: Vec<(u64, usize)>,
    residuals: Vec<f64>,
    calibration: Option<CrossFittedCalibration>,
}

impl<'a> CandidateWaveformModel<'a> {
    /// Inputs must be ascending by time; snippets must be a nonempty subset of
    /// the candidate spike train, with one full comparison waveform per entry.
    /// Only the first snippet per sample frame contributes to the template
    /// and calibration; all candidate spikes remain in the collision train.
    /// A valid model can lack LOO calibration (e.g. isolated references). Its
    /// distances can still block a competing candidate from winning.
    pub fn fit(
        target: ClusterId,
        spike_samples: &'a [u64],
        snippets: &[(u64, &[f32])],
        sigma: &'a [f32],
        params: TemplateParams,
    ) -> Option<Self> {
        let width = snippets.first()?.1.len();
        let nc = sigma.len();
        if nc == 0
            || !sigma.iter().all(|s| s.is_finite() && *s > 0.0)
            || params.bin_width_samples == 0
            || !width.is_multiple_of(nc)
            || params.max_lag > isize::MAX as usize
            || params.max_lag.checked_mul(2)? >= width / nc
            || !spike_samples.is_sorted()
        {
            return None;
        }
        let inverse_sigma: Vec<_> = sigma.iter().map(|&s| f64::from(s).recip()).collect();
        let mut bins: Vec<TemplateBin> = Vec::new();
        let mut references = Vec::with_capacity(snippets.len());
        let mut spike_iter = spike_samples.iter().copied();
        for &(time, snippet) in snippets {
            if snippet.len() != width
                || references.last().is_some_and(|&(prev, _)| time < prev)
                || spike_iter.find(|&sample| sample >= time) != Some(time)
            {
                return None;
            }
            if references.last().is_some_and(|&(prev, _)| time == prev) {
                if !snippet.iter().all(|x| x.is_finite()) {
                    return None;
                }
                continue;
            }
            let index = time / params.bin_width_samples;
            if bins.last().is_none_or(|bin| bin.index != index) {
                bins.push(TemplateBin {
                    index,
                    waveform: vec![0.0; width],
                    count: 0,
                });
            }
            references.push((time, bins.len() - 1));
            let bin = bins.last_mut()?;
            for (sum, (&x, scale)) in bin
                .waveform
                .iter_mut()
                .zip(snippet.iter().zip(inverse_sigma.iter().cycle()))
            {
                if !x.is_finite() {
                    return None;
                }
                *sum += f64::from(x) * scale;
            }
            bin.count += 1;
        }
        let mut residuals = Vec::with_capacity(references.len());
        let mut amplitudes = Vec::with_capacity(references.len());
        let mut whitened = Vec::with_capacity(width);
        let mut loo = vec![0.0; width];
        let unique_snippets = snippets.chunk_by(|a, b| a.0 == b.0).map(|group| group[0]);
        for (j, (time, snippet)) in unique_snippets.enumerate() {
            let neighbor = nearest_reference(
                time,
                j.checked_sub(1).and_then(|i| references.get(i)),
                references.get(j + 1),
            );
            let Some(&(near_time, near_bin)) = neighbor else {
                continue;
            };
            if time.abs_diff(near_time) > params.max_drift_gap_samples {
                continue;
            }
            whiten(snippet, &inverse_sigma, &mut whitened);
            let bin = &bins[near_bin];
            let same_bin = near_bin == references[j].1;
            let scale = ((bin.count - usize::from(same_bin)) as f64).recip();
            for ((x, &sum), &self_value) in loo.iter_mut().zip(&bin.waveform).zip(&whitened) {
                *x = (if same_bin { sum - self_value } else { sum }) * scale;
            }
            if let Some(fit) = best_fit(&whitened, &loo, nc, params.max_lag) {
                residuals.push(fit.distance);
                amplitudes.push(fit.amplitude_ratio);
            }
        }
        residuals.sort_unstable_by(f64::total_cmp);
        amplitudes.sort_unstable_by(f64::total_cmp);
        let calibration = FitDistribution::from_sorted(&residuals)
            .zip(FitDistribution::from_sorted(&amplitudes))
            .map(|(residual, amplitude_ratio)| CrossFittedCalibration {
                n_spikes: residuals.len(),
                residual,
                amplitude_ratio,
            });
        for bin in &mut bins {
            let scale = (bin.count as f64).recip();
            for x in &mut bin.waveform {
                *x *= scale;
            }
        }
        Some(Self {
            target,
            spike_samples,
            sigma,
            params,
            bins,
            references,
            residuals,
            calibration,
        })
    }

    pub fn calibration(&self) -> Option<&CrossFittedCalibration> {
        self.calibration.as_ref()
    }

    fn width(&self) -> usize {
        self.bins[0].waveform.len() // construction requires at least one waveform
    }

    fn collides(&self, sample: u64, pre: u64, post: u64) -> bool {
        let first = self
            .spike_samples
            .partition_point(|&s| s < sample.saturating_sub(pre));
        self.spike_samples
            .get(first)
            .is_some_and(|&s| s <= sample.saturating_add(post))
    }

    fn score(
        &self,
        sample: u64,
        whitened: &[f64],
        params: RehomeScoreParams,
        shortlist_size: usize,
    ) -> CandidateFit {
        let i = self.references.partition_point(|&(t, _)| t < sample);
        let reference = nearest_reference(
            sample,
            i.checked_sub(1).and_then(|i| self.references.get(i)),
            self.references.get(i),
        );
        let fit = reference.and_then(|&(_, bin)| {
            best_fit(
                whitened,
                &self.bins[bin].waveform,
                self.sigma.len(),
                self.params.max_lag,
            )
        });
        let drift_extrapolation =
            reference.is_none_or(|&(t, _)| sample.abs_diff(t) > self.params.max_drift_gap_samples);
        let calibration = self
            .calibration
            .as_ref()
            .filter(|c| c.n_spikes >= params.min_calibration_spikes);
        let stay_unknown_distance = calibration.map(|c| {
            let spread = c.residual.p95 - c.residual.median;
            c.residual.median
                + spread
                    .max(2.5 * MAD_TO_SIGMA * c.residual.mad)
                    .max(params.min_null_slack)
                    / (shortlist_size as f64).sqrt()
        });
        CandidateFit {
            target: self.target,
            waveform: fit,
            residual_quantile: fit.and_then(|fit| {
                self.calibration.as_ref()?;
                // Midrank ECDF: an exact tie with every reference has quantile 0.5.
                let lo = self.residuals.partition_point(|&r| r < fit.distance);
                let hi = self.residuals.partition_point(|&r| r <= fit.distance);
                Some((lo as f64 + hi as f64) / (2.0 * self.residuals.len() as f64))
            }),
            stay_unknown_distance,
            drift_extrapolation,
            collision_with_candidate: self.collides(sample, params.window_pre, params.window_post),
        }
    }
}

fn nearest_reference<'a>(
    time: u64,
    left: Option<&'a (u64, usize)>,
    right: Option<&'a (u64, usize)>,
) -> Option<&'a (u64, usize)> {
    match (left, right) {
        (Some(a), Some(b)) if time.abs_diff(a.0) <= time.abs_diff(b.0) => Some(a),
        _ => right.or(left),
    }
}

fn whiten(raw: &[f32], inverse_sigma: &[f64], output: &mut Vec<f64>) {
    output.clear();
    output.extend(
        raw.iter()
            .zip(inverse_sigma.iter().cycle())
            .map(|(&x, scale)| f64::from(x) * scale),
    );
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveformFit {
    /// Root mean square of the residual in channel-noise units.
    pub distance: f64,
    /// Donor delay in samples relative to the template (positive is later).
    pub lag: isize,
    /// Noise-weighted projection on the template, not used to rescale the fit.
    pub amplitude_ratio: f64,
}

fn best_fit(donor: &[f64], template: &[f64], nc: usize, max_lag: usize) -> Option<WaveformFit> {
    // All lags score the same central template frames and number of elements.
    let trim = max_lag * nc;
    let reference = &template[trim..template.len() - trim];
    let energy: f64 = reference.iter().map(|x| x * x).sum();
    if energy == 0.0 {
        return None;
    }
    let mut best: Option<(f64, isize)> = None;
    for shift in 0..=2 * max_lag {
        let start = shift * nc;
        let lag = shift as isize - max_lag as isize;
        let error = reference
            .iter()
            .zip(&donor[start..start + reference.len()])
            .map(|(&y, &x)| (x - y).powi(2))
            .sum::<f64>();
        if best
            .is_none_or(|(e, l)| error < e || (error == e && lag.unsigned_abs() < l.unsigned_abs()))
        {
            best = Some((error, lag));
        }
    }
    let (error, lag) = best?;
    let start = (max_lag as isize + lag) as usize * nc;
    let dot = reference
        .iter()
        .zip(&donor[start..start + reference.len()])
        .map(|(y, x)| x * y)
        .sum::<f64>();
    Some(WaveformFit {
        distance: (error / reference.len() as f64).sqrt(),
        lag,
        amplitude_ratio: dot / energy,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct DonorRow<'a> {
    pub global_row: u32,
    pub sample: u64,
    pub snippet: Option<&'a [f32]>,
    /// Equal-frame disambiguation only. These features are not independent
    /// evidence of membership in any unit.
    pub distinct_event_features: Option<&'a [f32]>,
}

#[derive(Clone, Copy, Debug)]
pub struct RehomeScoreParams {
    /// Inclusive extraction window relative to each donor timestamp.
    pub window_pre: u64,
    pub window_post: u64,
    pub min_calibration_spikes: usize,
    pub min_clean_support: usize,
    /// Smallest allowed excess over the reference median before shortlist tightening.
    pub min_null_slack: f64,
    /// Required distance advantage over Stay/Unknown and runner-up, respectively.
    pub min_null_margin: f64,
    pub min_runner_up_margin: f64,
}

impl Default for RehomeScoreParams {
    fn default() -> Self {
        Self {
            window_pre: 0,
            window_post: 0,
            min_calibration_spikes: 3,
            min_clean_support: 2,
            min_null_slack: 1.0,
            min_null_margin: 0.15,
            min_runner_up_margin: 0.25,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateFit {
    pub target: ClusterId,
    /// `None` means the local template has no energy on the scoring interval.
    pub waveform: Option<WaveformFit>,
    pub residual_quantile: Option<f64>,
    pub stay_unknown_distance: Option<f64>,
    pub drift_extrapolation: bool,
    pub collision_with_candidate: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowAssignment {
    /// Waveform assignment only; check the winning fit for collisions before moving.
    Assigned(ClusterId),
    UnresolvedTied,
    StayUnknown,
    RunnerUpTooClose,
    DriftExtrapolation,
    Uncalibrated,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RowEvidence {
    Unavailable {
        global_row: u32,
    },
    Assessed {
        global_row: u32,
        assignment: RowAssignment,
        /// Target-ID order, not ranking order.
        fits: Vec<CandidateFit>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RehomeVerdict {
    WholeMatch {
        target: ClusterId,
    },
    PartialMatch {
        target: ClusterId,
        selected_global_rows: Vec<u32>,
        collision_excluded_rows: Vec<u32>,
    },
    Ambiguous,
    NoConfidentMatch,
    InsufficientEvidence,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RehomeEvidence {
    pub verdict: RehomeVerdict,
    pub n_available_waveforms: usize,
    /// Ascending `global_row`, including missing and malformed waveforms.
    pub rows: Vec<RowEvidence>,
}

/// Score all donor rows without shifting IDs when any waveform is missing.
/// `None` denotes invalid settings, repeated IDs, or inconsistent candidate
/// basis (dimensions, noise scales or lag bound). An empty shortlist is valid.
/// `window_pre + window_post + 1` must equal the snippet's frame count, not the
/// lag-search crop. The caller owns verifying physical channel identity.
///
/// Stay/Unknown uses the candidate's median plus a robust reference spread,
/// tightened by `1/sqrt(K)` for shortlist size `K` (a heuristic, not a p-value).
/// Tied rows always abstain. A whole move requires every row to support it
/// cleanly; a partial move requires minimum clean support and no clean votes
/// for another target. Collision-flagged assignments never vote for a move.
pub fn score_donor_spikes(
    donors: &[DonorRow<'_>],
    candidates: &[CandidateWaveformModel<'_>],
    params: RehomeScoreParams,
) -> Option<RehomeEvidence> {
    score_donor_spikes_cancellable(donors, candidates, params, &AtomicBool::new(false))
}

/// Score donor rows, returning `None` if cancelled or the inputs are invalid.
pub fn score_donor_spikes_cancellable(
    donors: &[DonorRow<'_>],
    candidates: &[CandidateWaveformModel<'_>],
    params: RehomeScoreParams,
    cancel: &AtomicBool,
) -> Option<RehomeEvidence> {
    if cancel.load(AtomicOrdering::Relaxed) {
        return None;
    }
    if params.min_clean_support == 0
        || params.min_calibration_spikes < 2
        || ![
            params.min_null_slack,
            params.min_null_margin,
            params.min_runner_up_margin,
        ]
        .into_iter()
        .all(|x| x.is_finite() && x > 0.0)
    {
        return None;
    }
    let mut candidates: Vec<_> = candidates.iter().collect();
    candidates.sort_unstable_by_key(|c| c.target);
    if candidates.windows(2).any(|cs| cs[0].target == cs[1].target) {
        return None;
    }
    let basis = candidates.first();
    if let Some(first) = basis {
        let frames = params
            .window_pre
            .checked_add(params.window_post)?
            .checked_add(1)?;
        if usize::try_from(frames).ok()? != first.width() / first.sigma.len() {
            return None;
        }
        if candidates.iter().skip(1).any(|c| {
            c.width() != first.width()
                || c.sigma != first.sigma
                || c.params.max_lag != first.params.max_lag
        }) {
            return None;
        }
    }
    let inverse_sigma: Vec<_> = basis
        .iter()
        .flat_map(|m| m.sigma.iter().map(|&s| f64::from(s).recip()))
        .collect();
    let mut order: Vec<_> = (0..donors.len()).collect();
    order.sort_unstable_by_key(|&i| donors[i].global_row);
    if order
        .windows(2)
        .any(|i| donors[i[0]].global_row == donors[i[1]].global_row)
    {
        return None;
    }
    let tied = tied_rows(donors);
    let mut rows = Vec::with_capacity(donors.len());
    let mut whitened = Vec::new();
    let mut n_available_waveforms = 0;
    let mut selected = Vec::new();
    let mut target = None;
    let mut competing_clean_targets = false;
    let mut ambiguous = false;
    let mut assessed_fit = false;
    for &i in &order {
        if cancel.load(AtomicOrdering::Relaxed) {
            return None;
        }
        let DonorRow {
            global_row,
            sample,
            snippet,
            ..
        } = donors[i];
        let Some(snippet) = snippet.filter(|s| {
            !s.is_empty()
                && basis.is_none_or(|c| s.len() == c.width())
                && s.iter().all(|x| x.is_finite())
        }) else {
            rows.push(RowEvidence::Unavailable { global_row });
            continue;
        };
        n_available_waveforms += 1;
        whiten(snippet, &inverse_sigma, &mut whitened);
        let mut fits = Vec::with_capacity(candidates.len());
        for c in &candidates {
            if cancel.load(AtomicOrdering::Relaxed) {
                return None;
            }
            fits.push(c.score(sample, &whitened, params, candidates.len()));
        }
        let (assignment, best) = if tied[i] {
            (RowAssignment::UnresolvedTied, None)
        } else {
            decide_row(&fits, params)
        };
        assessed_fit |= best.is_some_and(|fit| fit.stay_unknown_distance.is_some());
        ambiguous |= matches!(
            assignment,
            RowAssignment::RunnerUpTooClose | RowAssignment::UnresolvedTied
        );
        if let RowAssignment::Assigned(id) = assignment {
            if best.is_some_and(|fit| !fit.collision_with_candidate) {
                competing_clean_targets |= target.is_some_and(|previous| previous != id);
                target = Some(id);
                selected.push(global_row);
            }
        }
        rows.push(RowEvidence::Assessed {
            global_row,
            assignment,
            fits,
        });
    }
    let verdict = if n_available_waveforms == 0 {
        RehomeVerdict::InsufficientEvidence
    } else if competing_clean_targets {
        RehomeVerdict::Ambiguous
    } else if let Some(target) = target.filter(|_| selected.len() >= params.min_clean_support) {
        if selected.len() == donors.len() {
            RehomeVerdict::WholeMatch { target }
        } else {
            let candidate = candidates
                .binary_search_by_key(&target, |c| c.target)
                .ok()
                .and_then(|i| candidates.get(i))?;
            let collision_excluded_rows = order
                .iter()
                .filter_map(|&i| {
                    let row = &donors[i];
                    candidate
                        .collides(row.sample, params.window_pre, params.window_post)
                        .then_some(row.global_row)
                })
                .collect();
            RehomeVerdict::PartialMatch {
                target,
                selected_global_rows: selected,
                collision_excluded_rows,
            }
        }
    } else if ambiguous {
        RehomeVerdict::Ambiguous
    } else if !assessed_fit && !candidates.is_empty() {
        RehomeVerdict::InsufficientEvidence
    } else {
        RehomeVerdict::NoConfidentMatch
    };
    (!cancel.load(AtomicOrdering::Relaxed)).then_some(RehomeEvidence {
        verdict,
        n_available_waveforms,
        rows,
    })
}

fn decide_row(
    fits: &[CandidateFit],
    params: RehomeScoreParams,
) -> (RowAssignment, Option<&CandidateFit>) {
    let mut best: Option<(&CandidateFit, WaveformFit)> = None;
    let mut runner_up = f64::INFINITY;
    for fit in fits {
        let Some(waveform) = fit.waveform else {
            continue;
        };
        if best.is_none_or(|(_, b)| waveform.distance < b.distance) {
            if let Some((_, b)) = best {
                runner_up = b.distance;
            }
            best = Some((fit, waveform));
        } else {
            runner_up = runner_up.min(waveform.distance);
        }
    }
    let Some((fit, waveform)) = best else {
        return (RowAssignment::Uncalibrated, None);
    };
    let assignment = if fit.drift_extrapolation {
        RowAssignment::DriftExtrapolation
    } else if let Some(null) = fit.stay_unknown_distance {
        if null - waveform.distance < params.min_null_margin || waveform.amplitude_ratio <= 0.0 {
            RowAssignment::StayUnknown
        } else if runner_up - waveform.distance < params.min_runner_up_margin {
            RowAssignment::RunnerUpTooClose
        } else {
            RowAssignment::Assigned(fit.target)
        }
    } else {
        RowAssignment::Uncalibrated
    };
    (assignment, Some(fit))
}

fn tied_rows(donors: &[DonorRow<'_>]) -> Vec<bool> {
    let features = |i: usize| {
        donors[i]
            .distinct_event_features
            .filter(|f| !f.is_empty() && f.iter().all(|x| x.is_finite()))
    };
    let cmp = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.partial_cmp(y).unwrap_or(Ordering::Equal))
            .find(|&o| o != Ordering::Equal)
            .unwrap_or_else(|| a.len().cmp(&b.len()))
    };
    let mut order: Vec<_> = (0..donors.len()).collect();
    order.sort_unstable_by_key(|&i| donors[i].sample);
    let mut tied = vec![false; donors.len()];
    for group in order.chunk_by_mut(|&a, &b| donors[a].sample == donors[b].sample) {
        if group.len() < 2 {
            continue;
        }
        // If any row lacks identifying features, it cannot be distinguished
        // from the others at that frame. Do not select any of the frame group.
        if group.iter().any(|&i| features(i).is_none()) {
            for &i in group.iter() {
                tied[i] = true;
            }
        } else {
            group.sort_unstable_by(|&a, &b| {
                cmp(
                    features(a).unwrap_or_default(),
                    features(b).unwrap_or_default(),
                )
            });
            for pair in group.windows(2) {
                if features(pair[0]) == features(pair[1]) {
                    tied[pair[0]] = true;
                    tied[pair[1]] = true;
                }
            }
        }
    }
    tied
}

#[derive(Clone, Copy, Debug)]
pub struct RehomeTemporalParams {
    pub refractory_ms: f64,
    pub duplicate_ms: f64,
    pub min_expected_coincidences: f64,
    /// Hard upper bound on the fraction of moved spikes with a cross-violation.
    pub max_donor_violation_fraction: f64,
}

impl Default for RehomeTemporalParams {
    fn default() -> Self {
        Self {
            refractory_ms: 2.0,
            duplicate_ms: 0.2,
            min_expected_coincidences: 1.0,
            max_donor_violation_fraction: 0.05,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TemporalStatus {
    Uninformative { expected_coincidences: f64 },
    Contradicts,
    Consistent,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RehomeTemporalEvidence {
    pub new_cross_refractory_pairs: u128,
    pub donor_spikes_violating: usize,
    pub donor_violation_fraction: f64,
    pub near_zero_coincidences: usize,
    pub donor_spikes_in_exposure: usize,
    pub expected_coincidences: f64,
    pub status: TemporalStatus,
}

/// Cross-train diagnostics on ascending spike trains. Counts use inclusive
/// sample lags; duplicate coincidences count moved spikes, not pairs.
/// Observation opportunity uses the candidate rate in each sorted, disjoint
/// half-open epoch and clips the continuous symmetric refractory window to
/// that epoch. Do not infer consistency for donor spikes outside exposure.
/// An observed hard donor-fraction violation contradicts even at low exposure.
/// With sufficient opportunity, a donor count above `expected + 3 sqrt(expected)`
/// also contradicts; this is an excess-count heuristic, not a significance test.
/// Low opportunity is uninformative only in the absence of a hard violation.
///
/// Returns `None` for invalid settings, trains, or exposure intervals.
pub fn eval_rehome_temporal(
    moved: &[u64],
    candidate: &[u64],
    sample_rate: f64,
    overlap: &[Range<u64>],
    params: RehomeTemporalParams,
) -> Option<RehomeTemporalEvidence> {
    let refractory = params.refractory_ms * (sample_rate / 1000.0);
    let duplicate = params.duplicate_ms * (sample_rate / 1000.0);
    if !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !refractory.is_finite()
        || refractory <= 0.0
        || !duplicate.is_finite()
        || duplicate < 0.0
        || duplicate > refractory
        || !params.min_expected_coincidences.is_finite()
        || params.min_expected_coincidences <= 0.0
        || !(0.0..=1.0).contains(&params.max_donor_violation_fraction)
        || !moved.is_sorted()
        || !candidate.is_sorted()
        || overlap.iter().any(Range::is_empty)
        || overlap.windows(2).any(|e| e[0].end > e[1].start)
    {
        return None;
    }
    let mut new_cross_refractory_pairs = 0;
    let mut donor_spikes_violating = 0;
    let mut near_zero_coincidences = 0;
    for &sample in moved {
        let partners = spikes_within(candidate, sample, refractory as u64);
        new_cross_refractory_pairs += partners.len() as u128;
        donor_spikes_violating += usize::from(!partners.is_empty());
        let first = partners.partition_point(|&s| s < sample.saturating_sub(duplicate as u64));
        near_zero_coincidences += usize::from(
            partners
                .get(first)
                .is_some_and(|&s| s <= sample.saturating_add(duplicate as u64)),
        );
    }
    let mut donor_spikes_in_exposure = 0;
    let mut expected_coincidences = 0.0;
    let mut next = 0;
    for epoch in overlap {
        let start = next + moved[next..].partition_point(|&s| s < epoch.start);
        next = start + moved[start..].partition_point(|&s| s < epoch.end);
        if start == next {
            continue;
        }
        donor_spikes_in_exposure += next - start;
        let c0 = candidate.partition_point(|&s| s < epoch.start);
        let c1 = c0 + candidate[c0..].partition_point(|&s| s < epoch.end);
        let rate_per_sample = (c1 - c0) as f64 / (epoch.end - epoch.start) as f64;
        for &s in &moved[start..next] {
            let left = refractory.min((s - epoch.start) as f64);
            let right = refractory.min((epoch.end - s) as f64);
            expected_coincidences += (left + right) * rate_per_sample;
        }
    }
    let donor_violation_fraction = donor_spikes_violating as f64 / moved.len().max(1) as f64;
    let enough_opportunity = expected_coincidences >= params.min_expected_coincidences;
    let status = if donor_violation_fraction > params.max_donor_violation_fraction
        || (enough_opportunity
            && donor_spikes_violating as f64
                > expected_coincidences + 3.0 * expected_coincidences.sqrt())
    {
        TemporalStatus::Contradicts
    } else if !enough_opportunity || donor_spikes_in_exposure != moved.len() {
        TemporalStatus::Uninformative {
            expected_coincidences,
        }
    } else {
        TemporalStatus::Consistent
    };
    Some(RehomeTemporalEvidence {
        new_cross_refractory_pairs,
        donor_spikes_violating,
        donor_violation_fraction,
        near_zero_coincidences,
        donor_spikes_in_exposure,
        expected_coincidences,
        status,
    })
}

fn spikes_within(sorted: &[u64], sample: u64, radius: u64) -> &[u64] {
    let start = sorted.partition_point(|&s| s < sample.saturating_sub(radius));
    let end = start + sorted[start..].partition_point(|&s| s <= sample.saturating_add(radius));
    &sorted[start..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMES: [u64; 4] = [100, 110, 120, 130];
    const SIGMA: [f32; 2] = [1.0, 1.0];
    const A: [f32; 6] = [0.0, 0.0, -8.0, -2.0, 0.0, 0.0];
    const B: [f32; 6] = [0.0, 0.0, -2.0, -8.0, 0.0, 0.0];
    const LOOKALIKE: [f32; 6] = [0.0, 0.0, -7.9, -2.0, 0.0, 0.0];
    const TEMPLATE: TemplateParams = TemplateParams {
        bin_width_samples: 100,
        max_drift_gap_samples: 50,
        max_lag: 0,
    };
    const SCORE: RehomeScoreParams = RehomeScoreParams {
        window_pre: 1,
        window_post: 1,
        min_calibration_spikes: 3,
        min_clean_support: 2,
        min_null_slack: 1.0,
        min_null_margin: 0.15,
        min_runner_up_margin: 0.25,
    };

    fn model(id: u32, waveform: &[f32]) -> CandidateWaveformModel<'static> {
        let snippets = TIMES.map(|sample| (sample, waveform));
        CandidateWaveformModel::fit(ClusterId(id), &TIMES, &snippets, &SIGMA, TEMPLATE).unwrap()
    }

    fn row(global_row: u32, sample: u64, snippet: Option<&[f32]>) -> DonorRow<'_> {
        DonorRow {
            global_row,
            sample,
            snippet,
            distinct_event_features: None,
        }
    }

    fn score(donors: &[DonorRow<'_>], candidates: &[CandidateWaveformModel<'_>]) -> RehomeEvidence {
        score_donor_spikes(donors, candidates, SCORE).unwrap()
    }

    #[test]
    fn shank_reference_preserves_footprints_that_local_cmr_collapses() {
        let raw = [6.0, 4.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0];
        let shank = preprocess_shank_window_and_slice(&raw, 5, &[1, 0], 0..2, None, false);
        assert_eq!(shank.as_deref(), Some([4.0, 6.0, 1.0, 3.0].as_slice()));
        let local =
            preprocess_shank_window_and_slice(&[6.0, 4.0, 3.0, 1.0], 2, &[1, 0], 0..2, None, false);
        assert_eq!(local.as_deref(), Some([-1.0, 1.0, -1.0, 1.0].as_slice()));
    }

    #[test]
    fn high_pass_uses_shank_reference_and_full_settling_margin() {
        let raw = [4.0, 2.0, 1.0, 9.0, 4.0, 3.0, 1.0, 2.0, 8.0, 5.0, 0.0, 1.0];
        let hp = HighPass {
            cutoff_hz: 300.0,
            sample_rate: 30_000.0,
            phase: HighPassPhase::Causal,
        };
        let biquad = Biquad::butterworth_hp(hp.cutoff_hz, hp.sample_rate);
        let mut forward = Vec::new();
        biquad.apply(&[2.0_f32, 5.0, -1.0, 4.0], &mut forward);
        let filtered =
            preprocess_shank_window_and_slice(&raw, 3, &[0], 1..3, Some(hp), false).unwrap();
        assert_eq!(filtered, forward[1..3]);
        let skipped =
            preprocess_shank_window_and_slice(&raw, 3, &[0], 1..3, Some(hp), true).unwrap();
        assert_eq!(skipped, [5.0, -1.0]);
        forward.reverse();
        let mut backward = Vec::new();
        biquad.apply(&forward, &mut backward);
        backward.reverse();
        let zero_phase = HighPass {
            phase: HighPassPhase::ZeroPhase,
            ..hp
        };
        let filtered =
            preprocess_shank_window_and_slice(&raw, 3, &[0], 1..3, Some(zero_phase), false)
                .unwrap();
        assert_eq!(filtered, backward[1..3]);
    }

    #[test]
    fn channel_mad_handles_outliers_and_flat_channels() {
        let noise = estimate_channel_noise_mad(
            &[0.0, 9.0, 1.0, 9.0, 2.0, 9.0, 3.0, 9.0, 99.0, 9.0],
            2,
            0.25,
        )
        .unwrap();
        assert!((noise[0] - 1.4826).abs() < 1e-6);
        assert_eq!(noise[1], 0.25);
        assert!(estimate_channel_noise_mad(&[f32::NAN], 1, 0.25).is_none());
    }

    #[test]
    fn cross_fitted_calibration_excludes_each_spike_from_its_template() {
        let times = [100, 110, 120];
        let snippets = [
            (100, [2.0].as_slice()),
            (110, [4.0].as_slice()),
            (120, [6.0].as_slice()),
        ];
        let model =
            CandidateWaveformModel::fit(ClusterId(1), &times, &snippets, &[1.0], TEMPLATE).unwrap();
        let calibration = model.calibration().unwrap();
        // Held-out residuals against means [5, 4, 3] are [3, 0, 3], not [2, 0, 2].
        assert_eq!(calibration.n_spikes, 3);
        assert_eq!(calibration.residual.median, 3.0);
        assert_eq!(calibration.residual.p99, 3.0);
        assert_eq!(calibration.amplitude_ratio.median, 1.0);
        assert!(calibration.amplitude_ratio.p95 > 1.8);
    }

    #[test]
    fn calibration_counts_unique_sample_frames() {
        for times in [[100, 100, 100], [100, 110, 120]] {
            let snippets = times.map(|t| (t, A.as_slice()));
            let model =
                CandidateWaveformModel::fit(ClusterId(1), &times, &snippets, &SIGMA, TEMPLATE)
                    .unwrap();
            if times[0] == times[1] {
                assert!(model.calibration().is_none());
            } else {
                assert_eq!(
                    model.calibration().unwrap().n_spikes,
                    SCORE.min_calibration_spikes
                );
            }
        }

        let times = [100, 100, 100];
        let invalid = [f32::NAN; A.len()];
        let snippets = [(100, A.as_slice()), (100, &invalid), (100, &A)];
        assert!(
            CandidateWaveformModel::fit(ClusterId(1), &times, &snippets, &SIGMA, TEMPLATE)
                .is_none()
        );
    }

    #[test]
    fn cancelled_scoring_returns_no_partial_evidence() {
        let rows = [row(1, 105, Some(&A)), row(2, 115, Some(&A))];
        let candidates = [model(1, &A)];
        assert!(
            score_donor_spikes_cancellable(&rows, &candidates, SCORE, &AtomicBool::new(true))
                .is_none()
        );
    }

    #[test]
    fn drift_uses_nearby_waveforms_and_abstains_outside_support() {
        let times = [100, 110, 120, 130, 500, 510, 520, 530];
        let snippets = times.map(|t| (t, if t < 500 { A.as_slice() } else { B.as_slice() }));
        let candidate =
            CandidateWaveformModel::fit(ClusterId(1), &times, &snippets, &SIGMA, TEMPLATE).unwrap();
        let got = score(
            &[
                row(1, 505, Some(&B)),
                row(2, 515, Some(&B)),
                row(3, 900, Some(&B)),
            ],
            &[candidate],
        );
        assert_eq!(
            got.verdict,
            RehomeVerdict::PartialMatch {
                target: ClusterId(1),
                selected_global_rows: vec![1, 2],
                collision_excluded_rows: vec![],
            }
        );
        let RowEvidence::Assessed {
            assignment, fits, ..
        } = &got.rows[2]
        else {
            panic!("missing evidence")
        };
        assert_eq!(*assignment, RowAssignment::DriftExtrapolation);
        assert!(fits[0].drift_extrapolation);
        assert_eq!(fits[0].waveform.unwrap().distance, 0.0);
    }

    #[test]
    fn lag_scoring_uses_a_fixed_common_basis_for_references_and_donors() {
        let reference = [0.0, 0.0, -8.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let delayed = [0.0, 0.0, 0.0, 0.0, -8.0, -2.0, 0.0, 0.0, 0.0, 0.0];
        let snippets = TIMES.map(|sample| (sample, reference.as_slice()));
        let params = TemplateParams {
            max_lag: 1,
            ..TEMPLATE
        };
        let candidate =
            CandidateWaveformModel::fit(ClusterId(1), &TIMES, &snippets, &SIGMA, params).unwrap();
        let rows = [row(3, 105, Some(&delayed)), row(8, 115, Some(&delayed))];
        let got = score_donor_spikes(
            &rows,
            &[candidate],
            RehomeScoreParams {
                window_pre: 2,
                window_post: 2,
                ..SCORE
            },
        )
        .unwrap();
        let RowEvidence::Assessed { fits, .. } = &got.rows[0] else {
            panic!("missing evidence")
        };
        assert_eq!(
            got.verdict,
            RehomeVerdict::WholeMatch {
                target: ClusterId(1)
            }
        );
        assert_eq!(
            fits[0].waveform,
            Some(WaveformFit {
                distance: 0.0,
                lag: 1,
                amplitude_ratio: 1.0
            })
        );
        assert_eq!(fits[0].residual_quantile, Some(0.5));
    }

    #[test]
    fn equal_frame_ties_and_unavailable_rows_are_order_independent() {
        for features in [None, Some([4.0].as_slice())] {
            let mut rows = [
                row(43, 105, Some(&A)),
                row(3, 105, Some(&B)),
                row(17, 107, None),
                row(61, 115, Some(&A)),
                row(22, 125, Some(&A)),
            ];
            rows[0].distinct_event_features = features;
            rows[1].distinct_event_features = features;
            let candidates = [model(1, &A), model(2, &B)];
            let first = score(&rows, &candidates);
            rows.reverse();
            assert_eq!(score(&rows, &candidates), first);
            assert_eq!(
                first.verdict,
                RehomeVerdict::PartialMatch {
                    target: ClusterId(1),
                    selected_global_rows: vec![22, 61],
                    collision_excluded_rows: vec![],
                }
            );
            for (i, id, expected_target) in [(0, 3, 2), (3, 43, 1)] {
                let RowEvidence::Assessed {
                    global_row,
                    assignment,
                    fits,
                } = &first.rows[i]
                else {
                    panic!("missing evidence")
                };
                assert_eq!(
                    (*global_row, *assignment),
                    (id, RowAssignment::UnresolvedTied)
                );
                assert_eq!(fits[expected_target - 1].waveform.unwrap().distance, 0.0);
            }
            assert_eq!(first.rows[1], RowEvidence::Unavailable { global_row: 17 });
            assert_eq!(first.n_available_waveforms, 4);
        }
    }

    #[test]
    fn distinct_equal_frame_features_allow_independent_assignment() {
        let mut rows = [row(41, 105, Some(&A)), row(21, 105, Some(&A))];
        rows[0].distinct_event_features = Some(&[1.0]);
        rows[1].distinct_event_features = Some(&[2.0]);
        assert_eq!(
            score(&rows, &[model(1, &A)]).verdict,
            RehomeVerdict::WholeMatch {
                target: ClusterId(1)
            }
        );
    }

    #[test]
    fn window_collisions_do_not_supply_clean_votes() {
        let full_train = [100, 110, 116, 120, 130];
        let snippets = TIMES.map(|t| (t, A.as_slice()));
        let model =
            CandidateWaveformModel::fit(ClusterId(1), &full_train, &snippets, &SIGMA, TEMPLATE)
                .unwrap();
        let mut rows = vec![
            row(10, 101, Some(&A)),
            row(20, 115, Some(&A)),
            row(30, 123, Some(&B)),
        ];
        let candidates = [model];
        let collision_only = score(&rows, &candidates);
        assert_eq!(collision_only.verdict, RehomeVerdict::NoConfidentMatch);
        for evidence in &collision_only.rows[..2] {
            let RowEvidence::Assessed {
                assignment, fits, ..
            } = evidence
            else {
                panic!("missing evidence")
            };
            assert_eq!(*assignment, RowAssignment::Assigned(ClusterId(1)));
            assert!(fits[0].collision_with_candidate);
        }
        rows.extend([row(40, 105, Some(&A)), row(50, 125, Some(&A))]);
        assert_eq!(
            score(&rows, &candidates).verdict,
            RehomeVerdict::PartialMatch {
                target: ClusterId(1),
                selected_global_rows: vec![40, 50],
                collision_excluded_rows: vec![10, 20],
            }
        );
    }

    #[test]
    fn whole_partial_and_absent_destination() {
        let mut rows = vec![row(7, 105, Some(&A)), row(4, 115, Some(&A))];
        let candidates = [model(1, &A)];
        assert_eq!(
            score(&rows, &candidates).verdict,
            RehomeVerdict::WholeMatch {
                target: ClusterId(1)
            }
        );
        rows.push(row(9, 125, Some(&B)));
        assert_eq!(
            score(&rows, &candidates).verdict,
            RehomeVerdict::PartialMatch {
                target: ClusterId(1),
                selected_global_rows: vec![4, 7],
                collision_excluded_rows: vec![],
            }
        );
        for candidates in [&[][..], &[model(2, &B)][..]] {
            assert_eq!(
                score(&rows[..2], candidates).verdict,
                RehomeVerdict::NoConfidentMatch
            );
        }
        assert_eq!(
            score(&rows, &[model(1, &A), model(2, &B)]).verdict,
            RehomeVerdict::Ambiguous
        );
    }

    #[test]
    fn nearby_runner_up_blocks_a_good_absolute_fit() {
        let rows = [row(7, 105, Some(&A)), row(4, 115, Some(&A))];
        let one = score(&rows, &[model(1, &A)]);
        let two = score(&rows, &[model(2, &LOOKALIKE), model(1, &A)]);
        let RowEvidence::Assessed { fits: one_fit, .. } = &one.rows[0] else {
            panic!("missing evidence")
        };
        let RowEvidence::Assessed {
            assignment, fits, ..
        } = &two.rows[0]
        else {
            panic!("missing evidence")
        };
        assert_eq!(two.verdict, RehomeVerdict::Ambiguous);
        assert_eq!(*assignment, RowAssignment::RunnerUpTooClose);
        assert!(fits[0].stay_unknown_distance.unwrap() < one_fit[0].stay_unknown_distance.unwrap());
    }

    #[test]
    fn donor_refractory_fraction_resists_pooled_dilution() {
        let candidate: Vec<_> = (0..10_000).map(|i| i * 5).collect();
        let moved = [102, 202, 302];
        let got = eval_rehome_temporal(
            &moved,
            &candidate,
            1_000.0,
            std::slice::from_ref(&(0..50_000)),
            RehomeTemporalParams::default(),
        )
        .unwrap();
        assert_eq!(got.new_cross_refractory_pairs, 3);
        assert_eq!(got.donor_spikes_violating, 3);
        assert_eq!(got.donor_violation_fraction, 1.0);
        assert!(
            got.new_cross_refractory_pairs as f64 / ((candidate.len() + moved.len()) as f64)
                < 0.0003
        );
        assert_eq!(got.status, TemporalStatus::Contradicts);
    }

    #[test]
    fn observed_refractory_violations_contradict_at_low_opportunity() {
        let moved = [15_000, 45_000, 75_000, 105_000];
        let candidate = moved.map(|t| t + 40);
        let got = eval_rehome_temporal(
            &moved,
            &candidate,
            30_000.0,
            std::slice::from_ref(&(0..120_000)),
            RehomeTemporalParams::default(),
        )
        .unwrap();
        assert!((got.expected_coincidences - 0.016).abs() < 1e-12);
        assert_eq!(got.donor_violation_fraction, 1.0);
        assert_eq!(got.status, TemporalStatus::Contradicts);
    }

    #[test]
    fn low_temporal_opportunity_and_no_waveforms_cannot_promote() {
        let candidate: Vec<_> = (0..50).map(|i| i * 200).collect();
        let moved = [100, 500, 900];
        let got = eval_rehome_temporal(
            &moved,
            &candidate,
            1_000.0,
            std::slice::from_ref(&(0..10_000)),
            RehomeTemporalParams::default(),
        )
        .unwrap();
        assert!((got.expected_coincidences - 0.06).abs() < 1e-12);
        assert_eq!(got.new_cross_refractory_pairs, 0);
        assert_eq!(
            got.status,
            TemporalStatus::Uninformative {
                expected_coincidences: got.expected_coincidences
            }
        );
        let absent = score(
            &moved.map(|sample| row(sample as u32, sample, None)),
            &[model(1, &A)],
        );
        assert_eq!(absent.n_available_waveforms, 0);
        assert_eq!(absent.verdict, RehomeVerdict::InsufficientEvidence);
    }

    #[test]
    fn temporal_exposure_and_coincidences_distinguish_pairs_from_spikes() {
        let moved = [100, 500, 900];
        let candidate = [99, 100, 101, 501, 950];
        let params = RehomeTemporalParams {
            refractory_ms: 2.0,
            duplicate_ms: 0.2,
            ..Default::default()
        };
        let got = eval_rehome_temporal(&moved, &candidate, 10_000.0, &[100..200, 400..601], params)
            .unwrap();
        assert_eq!(got.new_cross_refractory_pairs, 4);
        assert_eq!(got.donor_spikes_violating, 2);
        assert_eq!(got.near_zero_coincidences, 2);
        assert_eq!(got.donor_spikes_in_exposure, 2);
        assert!((got.expected_coincidences - (20.0 * 2.0 / 100.0 + 40.0 / 201.0)).abs() < 1e-12);
        let zero = eval_rehome_temporal(&moved, &candidate, 10_000.0, &[], params).unwrap();
        assert_eq!(zero.status, TemporalStatus::Contradicts);
        let candidate: Vec<_> = (0..200).map(|i| i * 100).collect();
        let moved: Vec<_> = (0..200).map(|i| i * 100 + 50).collect();
        let consistent = eval_rehome_temporal(
            &moved,
            &candidate,
            10_000.0,
            std::slice::from_ref(&(0..20_000)),
            params,
        )
        .unwrap();
        assert_eq!(consistent.status, TemporalStatus::Consistent);
    }
}
