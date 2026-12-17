//! Direct rescue features in a supplied sorter basis. The basis, whitening
//! matrix and template must come from the same preprocessing and channel order;
//! these cannot be recovered from a table of previously saved PC scores.

use crate::{ks_two_sample, rescue::fdr_threshold};

/// Row-major arrays. `whitening` is the spatial transform W, **not** WᵀW
/// (the precision matrix used by the matched filter).
#[derive(Clone, Copy, Debug)]
pub struct ChannelPcBasis<'a> {
    pub channels: usize,
    pub samples: usize,
    pub components: usize,
    /// Per-channel orthonormal rows `[channel, component, sample]`.
    pub pcs: &'a [f32],
    /// `[output_channel, input_channel]`.
    pub whitening: &'a [f32],
    /// Demeaned, whitened template `[channel, sample]`.
    pub template: &'a [f32],
}

#[derive(Debug)]
pub struct RescueProjection {
    /// `[spike, channel, component]`, with no regression or scale clipping.
    pub coordinates: Vec<f64>,
    /// `<x, template>` for each transformed snippet x.
    pub template_dot: Vec<f64>,
    /// Least-squares scale `<x, template> / ||template||²`.
    pub amplitude: Vec<f64>,
    /// `1 - ||P x||² / ||x||²`, or 1 for a zero-energy snippet (reject).
    pub residual_fraction: Vec<f64>,
}

/// Project aligned `[spike, channel, sample]` snippets. `raw_samples` is
/// the length of each raw channel, including optional alignment margins.
/// `starts` is empty for already aligned windows of `basis.samples` samples,
/// otherwise one crop start per spike. Crop without wrapping, subtract each
/// channel's temporal mean, then apply W at every sample before projection.
/// Returns `None` for invalid dimensions, nonfinite data, zero template,
/// out-of-bounds crops or nonorthonormal PCs (Gram error above 1e-5).
pub fn project_rescued_waveforms_to_pc_basis(
    raw: &[f32],
    raw_samples: usize,
    starts: &[usize],
    basis: ChannelPcBasis<'_>,
) -> Option<RescueProjection> {
    let ChannelPcBasis {
        channels: c,
        samples: t,
        components: k,
        pcs,
        whitening,
        template,
    } = basis;
    let stride = c.checked_mul(raw_samples)?;
    let width = c.checked_mul(t)?;
    if c == 0
        || t == 0
        || k == 0
        || k > t
        || raw_samples < t
        || !raw.len().is_multiple_of(stride)
        || template.len() != width
        || pcs.len() != width.checked_mul(k)?
        || whitening.len() != c.checked_mul(c)?
        || raw
            .iter()
            .chain(pcs)
            .chain(whitening)
            .chain(template)
            .any(|x| !x.is_finite())
    {
        return None;
    }
    let n = raw.len() / stride;
    if (starts.is_empty() && raw_samples != t)
        || (!starts.is_empty() && starts.len() != n)
        || starts.iter().any(|&start| start > raw_samples - t)
    {
        return None;
    }
    for block in pcs.chunks_exact(k * t) {
        for (i, a) in block.chunks_exact(t).enumerate() {
            for (j, b) in block.chunks_exact(t).take(i + 1).enumerate() {
                let gram = a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum::<f64>();
                if (gram - f64::from(i == j)).abs() > 1e-5 {
                    return None;
                }
            }
        }
    }
    let norm = template.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    if norm == 0.0 {
        return None;
    }
    let mut result = RescueProjection {
        coordinates: Vec::with_capacity(n * c * k),
        template_dot: Vec::with_capacity(n),
        amplitude: Vec::with_capacity(n),
        residual_fraction: Vec::with_capacity(n),
    };
    let mut centered = vec![0.0; width];
    let mut x = vec![0.0; t];
    for (i, spike) in raw.chunks_exact(stride).enumerate() {
        let start = starts.get(i).copied().unwrap_or(0);
        for (dst, src) in centered
            .chunks_exact_mut(t)
            .zip(spike.chunks_exact(raw_samples))
        {
            let crop = &src[start..start + t];
            let mean = crate::mean_f64(crop);
            for (v, &s) in dst.iter_mut().zip(crop) {
                *v = f64::from(s) - mean;
            }
        }
        let mut energy = 0.0;
        let mut projected = 0.0;
        let mut dot = 0.0;
        for (ch, weights) in whitening.chunks_exact(c).enumerate() {
            x.fill(0.0);
            for (&w, input) in weights.iter().zip(centered.chunks_exact(t)) {
                for (v, &s) in x.iter_mut().zip(input) {
                    *v += f64::from(w) * s;
                }
            }
            let inner = |v: &[f32]| x.iter().zip(v).map(|(a, &b)| a * f64::from(b)).sum::<f64>();
            energy += x.iter().map(|v| v * v).sum::<f64>();
            dot += inner(&template[ch * t..(ch + 1) * t]);
            for pc in pcs[ch * k * t..(ch + 1) * k * t].chunks_exact(t) {
                let score = inner(pc);
                result.coordinates.push(score);
                projected += score * score;
            }
        }
        result.template_dot.push(dot);
        result.amplitude.push(dot / norm);
        result.residual_fraction.push(if energy > 0.0 {
            (1.0 - projected / energy).clamp(0.0, 1.0)
        } else {
            1.0
        });
    }
    Some(result)
}

/// Pooled peak scores from null passes, each covering the real recording's exposure.
#[derive(Clone, Copy)]
pub struct NullScores<'a> {
    pub scores: &'a [f32],
    pub replicates: usize,
}

#[derive(Debug)]
pub struct NullDiagnostic {
    pub threshold: f32,
    /// Two-sample KS distances, shifted vs reversed and shifted vs sign-flipped.
    pub ks: [f32; 2],
    /// Expected false positives / real acceptances at the **same** threshold,
    /// ordered shifted, reversed, sign-flipped. Unclipped; may exceed one.
    pub fdr: [f64; 3],
    /// At least one alternative null exceeds the requested FDR budget.
    pub calibration_failed: bool,
}

/// Select θ on channel shifts only, then challenge it with time reversal and
/// polarity inversion. KS measures shape, while the tails also detect changes
/// in peak density. No iid p-value is implied for correlated LFP or artifacts.
/// `None` if any null is unavailable or no shifted-null threshold qualifies.
pub fn diagnose_rescue_nulls(
    real: &[f32],
    shifted: NullScores<'_>,
    reversed: NullScores<'_>,
    flipped: NullScores<'_>,
    q: f32,
) -> Option<NullDiagnostic> {
    let nulls = [shifted, reversed, flipped];
    if !(0.0..=1.0).contains(&q)
        || real.iter().any(|v| !v.is_finite())
        || nulls.iter().any(|n| {
            n.replicates == 0 || n.scores.is_empty() || n.scores.iter().any(|v| !v.is_finite())
        })
    {
        return None;
    }
    let fit = fdr_threshold(real, shifted.scores, shifted.replicates, q)?;
    let fdr = nulls.map(|n| {
        let hits = n.scores.iter().filter(|&&s| s >= fit.theta).count();
        hits as f64 / n.replicates as f64 / fit.n_accepted as f64
    });
    Some(NullDiagnostic {
        threshold: fit.theta,
        ks: [reversed, flipped].map(|n| ks_two_sample(shifted.scores, n.scores)),
        fdr,
        calibration_failed: fdr[1..].iter().any(|&r| r > f64::from(q)),
    })
}
