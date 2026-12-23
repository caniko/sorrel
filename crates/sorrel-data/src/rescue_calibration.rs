//! Spike-rescue PC-feature calibration: direct PC-subspace projection with
//! automatic ridge-regression fallback.
//!
//! When aligned raw snippets and the sorter's orthonormal per-channel PC basis
//! plus spatial whitening transform (`ChannelPcBasis`) are available, rescued
//! spikes are projected directly through
//! [`sorrel_compute::rescue_features::project_rescued_waveforms_to_pc_basis`]
//! with zero regression and transposed into phy's `[spike, component, channel]`
//! `pc_features.npy` layout. Only when raw traces, PC templates, or a valid
//! orthonormal basis are unavailable (or fail coordinate-frame parity against
//! stored `pc_features`) does calibration fall back to per-unit ridge
//! regression (`ridge_fit` / `ridge_predict`).

use sorrel_compute::rescue::{ridge_fit, ridge_predict, ridge_r2, RidgeModel};
use sorrel_compute::rescue_features::{
    project_rescued_waveforms_to_pc_basis, ChannelPcBasis, RescueProjection,
};
#[cfg(feature = "native")]
use std::path::Path;

/// Feature-calibration backend selected for a target unit's PC features.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CalibrationMode {
    /// Direct projection onto an orthonormal per-channel PC basis via
    /// `sorrel_compute::rescue_features::project_rescued_waveforms_to_pc_basis`.
    DirectPcProjection,
    /// Per-unit ridge regression over matched-filter scale and global PCs.
    RidgeFallback,
}

impl CalibrationMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectPcProjection => "direct_pc_projection",
            Self::RidgeFallback => "ridge_fallback",
        }
    }
}

/// Owned, validated sorter PC basis on one unit's `pc_feature_ind` channels.
#[derive(Clone, Debug)]
pub struct DirectPcBasisOwned {
    /// Recording channel indices in `pc_feature_ind[template]` order.
    pub channels: Vec<u32>,
    /// Samples per aligned waveform window (`T`).
    pub samples: usize,
    /// Principal components per channel (`K`).
    pub components: usize,
    /// Per-channel orthonormal rows `[channel, component, sample]`.
    pub pcs: Vec<f32>,
    /// Spatial whitening transform `W` (`[output_channel, input_channel]`).
    pub whitening: Vec<f32>,
    /// Demeaned, whitened template `[channel, sample]`.
    pub template: Vec<f32>,
}

impl DirectPcBasisOwned {
    /// Build a validated basis from an unwhitened `[channel, sample]` template
    /// on `channels` by applying the exact per-channel demean + `W` transform
    /// used by [`project_rescued_waveforms_to_pc_basis`].
    ///
    /// Returns `None` if dimensions mismatch, values are non-finite, PCs are
    /// not orthonormal within `1e-5`, or the whitened template has zero norm.
    pub fn from_unwhitened_template(
        channels: Vec<u32>,
        samples: usize,
        components: usize,
        pcs: Vec<f32>,
        whitening: Vec<f32>,
        raw_template: &[f32],
    ) -> Option<Self> {
        let c = channels.len();
        let width = c.checked_mul(samples)?;
        if c == 0
            || samples == 0
            || components == 0
            || components > samples
            || raw_template.len() != width
            || whitening.len() != c.checked_mul(c)?
            || pcs.len() != width.checked_mul(components)?
            || raw_template
                .iter()
                .chain(&whitening)
                .chain(&pcs)
                .any(|v| !v.is_finite())
        {
            return None;
        }
        let mut centered = vec![0.0f64; width];
        for (dst, src) in centered
            .chunks_exact_mut(samples)
            .zip(raw_template.chunks_exact(samples))
        {
            let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / samples as f64;
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = f64::from(s) - mean;
            }
        }
        let mut template = vec![0.0f32; width];
        for (out_ch, weights) in whitening.chunks_exact(c).enumerate() {
            let dst = &mut template[out_ch * samples..(out_ch + 1) * samples];
            for k in 0..samples {
                let mut acc = 0.0f64;
                for (in_ch, &w) in weights.iter().enumerate() {
                    acc += f64::from(w) * centered[in_ch * samples + k];
                }
                dst[k] = acc as f32;
            }
        }
        let basis = Self {
            channels,
            samples,
            components,
            pcs,
            whitening,
            template,
        };
        // Delegate full validation (orthonormality <= 1e-5, finite, non-zero norm)
        // to the canonical compute kernel on an empty spike batch.
        project_rescued_waveforms_to_pc_basis(&[], samples, &[], basis.as_borrowed())?;
        Some(basis)
    }

    pub fn as_borrowed(&self) -> ChannelPcBasis<'_> {
        ChannelPcBasis {
            channels: self.channels.len(),
            samples: self.samples,
            components: self.components,
            pcs: &self.pcs,
            whitening: &self.whitening,
            template: &self.template,
        }
    }

    /// Attempt to load a Kilosort/phy sorter PC basis from `phy_dir`.
    ///
    /// Recognizes:
    /// - `pc_basis.npy`: `(total_channels, n_pcs, n_samples)` or
    ///   `(pc_channels.len(), n_pcs, n_samples)`
    /// - `wPCA.npy`: `(n_pcs, n_samples)` or `(n_samples, n_pcs)` (shared
    ///   temporal basis replicated across `pc_channels`)
    /// - optional `whitening_mat.npy`: `(total_channels, total_channels)`
    ///   sliced to `pc_channels × pc_channels` (defaults to identity if absent).
    ///
    /// Returns `None` whenever required basis files are absent, malformed, or
    /// fail `project_rescued_waveforms_to_pc_basis` validation.
    #[cfg(feature = "native")]
    pub fn from_kilosort_dir(
        phy_dir: &Path,
        pc_channels: &[u32],
        raw_template: &[f32],
        total_channels: usize,
        n_samples: usize,
        n_pcs: usize,
    ) -> Option<Self> {
        let c = pc_channels.len();
        if c == 0
            || n_samples == 0
            || n_pcs == 0
            || total_channels == 0
            || pc_channels
                .iter()
                .any(|&ch| (ch as usize) >= total_channels)
        {
            return None;
        }
        let pcs = load_pc_basis_file(phy_dir, pc_channels, total_channels, n_samples, n_pcs)?;
        let whitening = load_whitening_submatrix(phy_dir, pc_channels, total_channels)?;
        Self::from_unwhitened_template(
            pc_channels.to_vec(),
            n_samples,
            n_pcs,
            pcs,
            whitening,
            raw_template,
        )
    }
}

/// Output of [`RescuePcCalibrator::predict`].
#[derive(Clone, Debug)]
pub struct PcPrediction {
    pub mode: CalibrationMode,
    /// Predicted `pc_features` in phy row-major order `[spike, component, channel]`.
    pub pc_features_phy: Vec<f32>,
    /// Least-squares template amplitudes when projected directly.
    pub amplitudes: Option<Vec<f64>>,
    /// Unexplained orthogonal energy fractions `1 - ||P x||² / ||x||²` when projected directly.
    pub residual_fractions: Option<Vec<f64>>,
}

/// Per-unit PC-feature calibrator preferring direct PC-subspace projection over
/// ridge regression.
#[derive(Debug)]
pub struct RescuePcCalibrator {
    mode: CalibrationMode,
    direct: Option<DirectPcBasisOwned>,
    ridge: Option<RidgeModel>,
    r2: f32,
    mean_residual_fraction: Option<f64>,
    n_pcs: usize,
    n_pc_ch: usize,
}

impl RescuePcCalibrator {
    /// Fit a calibrator for one unit's `pc_features` (`[n_rows, n_pcs, n_pc_ch]`).
    ///
    /// Attempts direct PC-subspace projection first whenever both `direct_basis`
    /// and `raw_train_snippets` (`[n_rows, n_pc_ch, raw_samples]`) are supplied.
    /// When `require_parity_r2` is `Some(min_r2)` and training `y_pc_phy` labels
    /// are provided, direct projection is kept only if its training `R²` is
    /// finite, `>= min_r2`, and at least as accurate as the ridge fallback
    /// (guarding against mismatched preprocessing or partial-probe whitening).
    /// Otherwise falls back cleanly to ridge regression on `summary_x`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        direct_basis: Option<DirectPcBasisOwned>,
        raw_train_snippets: Option<&[f32]>,
        raw_samples: usize,
        train_starts: &[usize],
        summary_x: &[f32],
        y_pc_phy: &[f32],
        n_rows: usize,
        p_summary: usize,
        n_pcs: usize,
        n_pc_ch: usize,
        require_parity_r2: Option<f32>,
    ) -> Option<Self> {
        let width = n_pcs.checked_mul(n_pc_ch)?;
        if width == 0 || n_rows == 0 {
            return None;
        }
        let ridge_fit_pair = if !summary_x.is_empty()
            && y_pc_phy.len() == n_rows.checked_mul(width)?
            && n_rows >= p_summary + 3
        {
            ridge_fit(summary_x, y_pc_phy, n_rows, p_summary, width, 1e-4).map(|model| {
                let r2s = ridge_r2(&model, summary_x, y_pc_phy);
                let r2 = mean_f32(&r2s);
                (model, r2)
            })
        } else {
            None
        };

        if let (Some(basis), Some(raw_train)) = (direct_basis, raw_train_snippets) {
            if basis.channels.len() == n_pc_ch && basis.components == n_pcs {
                if let Some(proj) = project_rescued_waveforms_to_pc_basis(
                    raw_train,
                    raw_samples,
                    train_starts,
                    basis.as_borrowed(),
                ) {
                    let pred_phy = transpose_projection_to_phy(&proj, n_pc_ch, n_pcs);
                    let mean_res = mean_f64(&proj.residual_fraction);
                    let direct_r2 = if y_pc_phy.len() == n_rows * width {
                        compute_r2_phy(&pred_phy, y_pc_phy, n_rows, width)
                    } else {
                        (1.0 - mean_res).clamp(0.0, 1.0) as f32
                    };
                    let parity_ok = match require_parity_r2 {
                        Some(min_r2) if y_pc_phy.len() == n_rows * width => {
                            let ridge_r2_val =
                                ridge_fit_pair.as_ref().map_or(f32::NEG_INFINITY, |p| p.1);
                            direct_r2.is_finite()
                                && direct_r2 >= min_r2
                                && direct_r2 + 1e-3 >= ridge_r2_val
                        }
                        _ => direct_r2.is_finite(),
                    };
                    if parity_ok {
                        return Some(Self {
                            mode: CalibrationMode::DirectPcProjection,
                            direct: Some(basis),
                            ridge: ridge_fit_pair.map(|(m, _)| m),
                            r2: direct_r2,
                            mean_residual_fraction: Some(mean_res),
                            n_pcs,
                            n_pc_ch,
                        });
                    }
                }
            }
        }

        let (model, r2) = ridge_fit_pair?;
        Some(Self {
            mode: CalibrationMode::RidgeFallback,
            direct: None,
            ridge: Some(model),
            r2,
            mean_residual_fraction: None,
            n_pcs,
            n_pc_ch,
        })
    }

    pub fn mode(&self) -> CalibrationMode {
        self.mode
    }

    pub fn r2(&self) -> f32 {
        self.r2
    }

    pub fn mean_residual_fraction(&self) -> Option<f64> {
        self.mean_residual_fraction
    }

    pub fn pc_channels(&self) -> Option<&[u32]> {
        self.direct.as_ref().map(|b| b.channels.as_slice())
    }

    /// Predict phy-ordered `pc_features` (`[spike, component, channel]`) for
    /// rescued spikes. Uses direct PC-subspace projection when configured and
    /// `raw_snippets` is provided; falls back to ridge regression otherwise.
    pub fn predict(
        &self,
        raw_snippets: Option<&[f32]>,
        raw_samples: usize,
        starts: &[usize],
        summary_x: &[f32],
    ) -> Option<PcPrediction> {
        if self.mode == CalibrationMode::DirectPcProjection {
            if let (Some(basis), Some(raw)) = (&self.direct, raw_snippets) {
                if let Some(proj) = project_rescued_waveforms_to_pc_basis(
                    raw,
                    raw_samples,
                    starts,
                    basis.as_borrowed(),
                ) {
                    let pc_features_phy =
                        transpose_projection_to_phy(&proj, self.n_pc_ch, self.n_pcs);
                    return Some(PcPrediction {
                        mode: CalibrationMode::DirectPcProjection,
                        pc_features_phy,
                        amplitudes: Some(proj.amplitude),
                        residual_fractions: Some(proj.residual_fraction),
                    });
                }
            }
        }
        let ridge = self.ridge.as_ref()?;
        let pc_features_phy = ridge_predict(ridge, summary_x);
        Some(PcPrediction {
            mode: CalibrationMode::RidgeFallback,
            pc_features_phy,
            amplitudes: None,
            residual_fractions: None,
        })
    }
}

/// Transpose `RescueProjection::coordinates` from `[spike, channel, component]`
/// into phy's `pc_features.npy` layout `[spike, component, channel]`.
pub fn transpose_projection_to_phy(
    proj: &RescueProjection,
    n_channels: usize,
    n_components: usize,
) -> Vec<f32> {
    let stride = n_channels * n_components;
    if stride == 0 {
        return Vec::new();
    }
    let n_spikes = proj.coordinates.len() / stride;
    let mut out = vec![0.0f32; n_spikes * stride];
    for s in 0..n_spikes {
        let src = &proj.coordinates[s * stride..(s + 1) * stride];
        let dst = &mut out[s * stride..(s + 1) * stride];
        for ch in 0..n_channels {
            for k in 0..n_components {
                dst[k * n_channels + ch] = src[ch * n_components + k] as f32;
            }
        }
    }
    out
}

fn compute_r2_phy(pred: &[f32], truth: &[f32], n_rows: usize, width: usize) -> f32 {
    if n_rows == 0 || width == 0 || pred.len() != n_rows * width || truth.len() != n_rows * width {
        return f32::NAN;
    }
    let mut sum_r2 = 0.0f64;
    for col in 0..width {
        let mean = (0..n_rows)
            .map(|r| f64::from(truth[r * width + col]))
            .sum::<f64>()
            / n_rows as f64;
        let mut ss_res = 0.0f64;
        let mut ss_tot = 0.0f64;
        for r in 0..n_rows {
            let y = f64::from(truth[r * width + col]);
            let yh = f64::from(pred[r * width + col]);
            ss_res += (y - yh).powi(2);
            ss_tot += (y - mean).powi(2);
        }
        let col_r2 = if ss_tot > 1e-12 {
            1.0 - ss_res / ss_tot
        } else if ss_res <= 1e-12 {
            1.0
        } else {
            0.0
        };
        sum_r2 += col_r2;
    }
    (sum_r2 / width as f64) as f32
}

fn mean_f32(v: &[f32]) -> f32 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f32>() / v.len() as f32
    }
}

fn mean_f64(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

#[cfg(feature = "native")]
fn read_npy_row_major_f32(path: &Path) -> Option<(Vec<f32>, Vec<usize>)> {
    sorrel_io::npy::read_npy_f32_row_major(path).ok()
}

#[cfg(feature = "native")]
fn load_pc_basis_file(
    phy_dir: &Path,
    pc_channels: &[u32],
    total_channels: usize,
    n_samples: usize,
    n_pcs: usize,
) -> Option<Vec<f32>> {
    let c = pc_channels.len();
    let per_ch_path = phy_dir.join("pc_basis.npy");
    if per_ch_path.is_file() {
        let (data, shape) = read_npy_row_major_f32(&per_ch_path)?;
        if shape.len() == 3 && shape[1] == n_pcs && shape[2] == n_samples {
            if shape[0] == total_channels {
                let stride = n_pcs * n_samples;
                let mut out = Vec::with_capacity(c * stride);
                for &ch in pc_channels {
                    let start = ch as usize * stride;
                    out.extend_from_slice(data.get(start..start + stride)?);
                }
                return Some(out);
            }
            if shape[0] == c {
                return Some(data);
            }
        }
    }
    for name in ["wPCA.npy", "wpca.npy"] {
        let p = phy_dir.join(name);
        if !p.is_file() {
            continue;
        }
        let (data, shape) = read_npy_row_major_f32(&p)?;
        if shape.len() != 2 {
            continue;
        }
        let shared: Option<Vec<f32>> = if shape[0] == n_pcs && shape[1] == n_samples {
            Some(data)
        } else if shape[0] == n_samples && shape[1] == n_pcs {
            let mut t = vec![0.0f32; n_pcs * n_samples];
            for s in 0..n_samples {
                for k in 0..n_pcs {
                    t[k * n_samples + s] = data[s * n_pcs + k];
                }
            }
            Some(t)
        } else {
            None
        };
        if let Some(shared_pcs) = shared {
            let mut out = Vec::with_capacity(c * n_pcs * n_samples);
            for _ in 0..c {
                out.extend_from_slice(&shared_pcs);
            }
            return Some(out);
        }
    }
    None
}

#[cfg(feature = "native")]
fn load_whitening_submatrix(
    phy_dir: &Path,
    pc_channels: &[u32],
    total_channels: usize,
) -> Option<Vec<f32>> {
    let c = pc_channels.len();
    let w_path = phy_dir.join("whitening_mat.npy");
    if w_path.is_file() {
        let (data, shape) = read_npy_row_major_f32(&w_path)?;
        if shape == [total_channels, total_channels] {
            let mut sub = Vec::with_capacity(c * c);
            for &out_ch in pc_channels {
                for &in_ch in pc_channels {
                    sub.push(data[out_ch as usize * total_channels + in_ch as usize]);
                }
            }
            return Some(sub);
        }
        if shape == [c, c] {
            return Some(data);
        }
        return None;
    }
    // Unwhitened / pre-whitened fallback: identity W (parity check guards frame match).
    let mut eye = vec![0.0f32; c * c];
    for i in 0..c {
        eye[i * c + i] = 1.0;
    }
    Some(eye)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: [f32; 4] = [0.5, 0.5, -0.5, -0.5];
    const B: [f32; 4] = [0.5, -0.5, 0.5, -0.5];

    fn synthetic_factorial_dataset() -> (DirectPcBasisOwned, Vec<f32>, Vec<f32>, Vec<f32>) {
        // 2 channels, 4 samples, 2 PCs, non-trivial whitening W.
        let pcs = vec![
            0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5, -0.5, // ch 0: A, B
            0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, // ch 1: B, A
        ];
        let whitening = vec![1.0, -0.5, 0.0, 2.0];
        // Raw template that whitens to [A, 0]
        let raw_template = vec![0.5, 0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0];
        let basis = DirectPcBasisOwned::from_unwhitened_template(
            vec![0, 1],
            4,
            2,
            pcs,
            whitening,
            &raw_template,
        )
        .unwrap();

        let mut raw = Vec::new();
        let mut summary = Vec::new();
        let mut y_phy = Vec::new();
        for scale in [1.0f32, 2.0, 3.0, 4.0] {
            for b in [-4.0f32, 4.0] {
                for c in [-3.0f32, 3.0] {
                    for d in [-2.0f32, 2.0] {
                        // Phy order: [comp=0 ch=0, comp=0 ch=1, comp=1 ch=0, comp=1 ch=1]
                        // ch0 has (scale, b); ch1 has (c, d)
                        y_phy.extend([scale, c, b, d]);
                        summary.extend([scale / 2.0, d]);
                        let mut spike = [0.0f32; 8];
                        for j in 0..4 {
                            let ch1 = (c * B[j] + d * A[j]) / 2.0;
                            spike[j] = 8.0 + scale * A[j] + b * B[j] + ch1 / 2.0;
                            spike[4 + j] = -7.0 + ch1;
                        }
                        raw.extend(spike);
                    }
                }
            }
        }
        (basis, raw, summary, y_phy)
    }

    #[test]
    fn prefers_direct_pc_projection_and_recovers_phy_layout_without_regression() {
        let (basis, raw, summary, y_phy) = synthetic_factorial_dataset();
        let n_train = 16;
        let cal = RescuePcCalibrator::fit(
            Some(basis),
            Some(&raw[..n_train * 8]),
            4,
            &[],
            &summary[..n_train * 2],
            &y_phy[..n_train * 4],
            n_train,
            2,
            2,
            2,
            Some(0.5),
        )
        .unwrap();
        assert_eq!(cal.mode(), CalibrationMode::DirectPcProjection);
        assert!(cal.r2() > 0.999, "expected near-1 R2, got {}", cal.r2());
        assert!(cal.mean_residual_fraction().unwrap() < 1e-10);

        let pred = cal
            .predict(Some(&raw[n_train * 8..]), 4, &[], &summary[n_train * 2..])
            .unwrap();
        assert_eq!(pred.mode, CalibrationMode::DirectPcProjection);
        let test_r2 = compute_r2_phy(&pred.pc_features_phy, &y_phy[n_train * 4..], 16, 4);
        assert!(test_r2 > 0.999, "held-out direct R2 {test_r2}");
    }

    #[test]
    fn falls_back_to_ridge_when_basis_or_raw_traces_unavailable() {
        let (_, _, summary, y_phy) = synthetic_factorial_dataset();
        let cal = RescuePcCalibrator::fit(
            None,
            None,
            4,
            &[],
            &summary[..32],
            &y_phy[..64],
            16,
            2,
            2,
            2,
            Some(0.5),
        )
        .unwrap();
        assert_eq!(cal.mode(), CalibrationMode::RidgeFallback);
        assert!(cal.mean_residual_fraction().is_none());
        let pred = cal.predict(None, 4, &[], &summary[32..]).unwrap();
        assert_eq!(pred.mode, CalibrationMode::RidgeFallback);
        assert_eq!(pred.pc_features_phy.len(), 64);
    }

    #[test]
    fn falls_back_to_ridge_when_basis_frame_mismatches_stored_pcs() {
        let (basis, raw, summary, mut y_phy) = synthetic_factorial_dataset();
        // Invert stored PCs to simulate a mismatched preprocessing/sign basis.
        for v in &mut y_phy {
            *v = -*v;
        }
        let cal = RescuePcCalibrator::fit(
            Some(basis),
            Some(&raw[..16 * 8]),
            4,
            &[],
            &summary[..32],
            &y_phy[..64],
            16,
            2,
            2,
            2,
            Some(0.5),
        )
        .unwrap();
        assert_eq!(cal.mode(), CalibrationMode::RidgeFallback);
    }

    #[cfg(feature = "native")]
    #[test]
    fn loads_kilosort_wpca_and_whitening_submatrix() {
        let dir = tempfile::tempdir().unwrap();
        // Write wPCA.npy in (n_samples, n_pcs) shape: 4 x 2
        let wpca_t = [
            0.5f32, 0.5, // sample 0: A[0], B[0]
            0.5, -0.5, // sample 1: A[1], B[1]
            -0.5, 0.5, // sample 2: A[2], B[2]
            -0.5, -0.5, // sample 3: A[3], B[3]
        ];
        sorrel_io::npy::write_f32_atomic(&dir.path().join("wPCA.npy"), &[4, 2], &wpca_t).unwrap();
        // 3x3 whitening matrix; we select channels [0, 2]
        let w = [
            1.0f32, 0.0, -0.5, //
            0.0, 9.0, 0.0, //
            0.0, 0.0, 2.0,
        ];
        sorrel_io::npy::write_f32_atomic(&dir.path().join("whitening_mat.npy"), &[3, 3], &w)
            .unwrap();
        let raw_template = [0.5f32, 0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0];
        let basis =
            DirectPcBasisOwned::from_kilosort_dir(dir.path(), &[0, 2], &raw_template, 3, 4, 2)
                .unwrap();
        assert_eq!(basis.whitening, vec![1.0, -0.5, 0.0, 2.0]);
        assert_eq!(basis.components, 2);
        assert_eq!(basis.samples, 4);
    }

    #[cfg(feature = "native")]
    #[test]
    fn loads_fortran_order_basis_and_permutes_full_probe_pc_basis() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let write_fortran = |path: &Path, shape_str: &str, vals: &[f32]| {
            let dict = format!("{{'descr': '<f4', 'fortran_order': True, 'shape': {shape_str}, }}");
            let mut header = dict.into_bytes();
            while (10 + header.len() + 1) % 64 != 0 {
                header.push(b' ');
            }
            header.push(b'\n');
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(b"\x93NUMPY\x01\x00").unwrap();
            f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
            f.write_all(&header).unwrap();
            for v in vals {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        };

        // Two distinct orthonormal bases for recording channel 0 vs recording channel 1:
        // ch0: [A, B], ch1: [B, A]
        let mut row_major_pc = Vec::new();
        row_major_pc.extend_from_slice(&A);
        row_major_pc.extend_from_slice(&B);
        row_major_pc.extend_from_slice(&B);
        row_major_pc.extend_from_slice(&A);
        // Convert (2, 2, 4) to Fortran order
        let mut f_pc = vec![0.0f32; 16];
        for ch in 0..2 {
            for comp in 0..2 {
                for s in 0..4 {
                    f_pc[(s * 2 + comp) * 2 + ch] = row_major_pc[(ch * 2 + comp) * 4 + s];
                }
            }
        }
        write_fortran(&dir.path().join("pc_basis.npy"), "(2, 2, 4)", &f_pc);

        // Asymmetric 2x2 whitening [[1.0, 0.25], [0.0, 2.0]] in Fortran order: [1.0, 0.0, 0.25, 2.0]
        write_fortran(
            &dir.path().join("whitening_mat.npy"),
            "(2, 2)",
            &[1.0, 0.0, 0.25, 2.0],
        );

        // Select all channels in PERMUTED order [1, 0] (c == total_channels == 2).
        let raw_template = [0.5f32, 0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0];
        let basis =
            DirectPcBasisOwned::from_kilosort_dir(dir.path(), &[1, 0], &raw_template, 2, 4, 2)
                .unwrap();
        // Channel 0 of selected basis must be recording ch 1 ([B, A]),
        // and channel 1 of selected basis must be recording ch 0 ([A, B]).
        let mut expected_pc = Vec::new();
        expected_pc.extend_from_slice(&B);
        expected_pc.extend_from_slice(&A);
        expected_pc.extend_from_slice(&A);
        expected_pc.extend_from_slice(&B);
        assert_eq!(basis.pcs, expected_pc);
        // Whitening submatrix for [1, 0]: [[W[1,1], W[1,0]], [W[0,1], W[0,0]]] = [2.0, 0.0, 0.25, 1.0]
        assert_eq!(basis.whitening, vec![2.0, 0.0, 0.25, 1.0]);
    }
}
