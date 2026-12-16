//! Regularized full-covariance Gaussian mixtures with BIC model selection.

use crate::clustering::{finite_rows, fit_indices, row, zscore_standardize, ClusterResult};
use crate::kmeans::kmeans_seeded;
use crate::linalg::{Cholesky, Sym};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Fit and model-selection parameters for [`gmm_nd`].
#[derive(Clone, Debug)]
pub struct GmmNdConfig {
    pub k_min: usize,
    pub k_max: usize,
    /// Initial and minimum weight of the uniform background. Zero disables it.
    pub noise_weight: f32,
    pub min_cluster_size: usize,
    pub max_iter: usize,
    /// Diagonal covariance regularization, in standardized units.
    pub reg_covar: f32,
    pub max_fit_points: usize,
    pub seed: u64,
}

impl Default for GmmNdConfig {
    fn default() -> Self {
        Self {
            k_min: 1,
            k_max: 8,
            noise_weight: 0.05,
            min_cluster_size: 20,
            max_iter: 60,
            reg_covar: 1e-4,
            max_fit_points: 8000,
            seed: 42,
        }
    }
}

impl GmmNdConfig {
    fn regularization(&self) -> f64 {
        if self.reg_covar.is_finite() {
            (self.reg_covar as f64).max(1e-9)
        } else {
            1e-4
        }
    }
}

/// Standardize complete finite rows, select a mixture by BIC, and assign
/// every row to its highest-posterior component. Non-finite rows, background
/// assignments, and undersized clusters are labeled noise. A sole Gaussian
/// with the background disabled is kept even below `min_cluster_size`.
pub fn gmm_nd(data: &[f32], d: usize, cfg: &GmmNdConfig) -> ClusterResult {
    gmm_nd_cancellable(data, d, cfg, || false).expect("never cancelled")
}

/// Return `None` if the caller cancels during model selection or EM.
pub fn gmm_nd_cancellable(
    data: &[f32],
    d: usize,
    cfg: &GmmNdConfig,
    cancelled: impl Fn() -> bool,
) -> Option<ClusterResult> {
    if cancelled() {
        return None;
    }
    let rows = finite_rows(data, d);
    let mut labels = vec![-1; data.len().checked_div(d).unwrap_or(0)];
    if rows.is_empty() {
        return Some(ClusterResult::from_labels(labels, 0, 1));
    }
    let finite: Vec<_> = rows
        .iter()
        .flat_map(|&i| row(data, d, i))
        .copied()
        .collect();
    let standardized = zscore_standardize(&finite, d);
    drop(finite);
    let sample = fit_indices(rows.len(), cfg.max_fit_points, cfg.seed);
    let subset;
    let fit = if sample.len() == rows.len() {
        &standardized
    } else {
        subset = sample
            .iter()
            .flat_map(|&i| row(&standardized, d, i))
            .copied()
            .collect();
        &subset
    };

    let background = (cfg.noise_weight > 0.0).then(|| Background {
        min_weight: (cfg.noise_weight as f64).min(1.0 - 1e-6),
        log_density: uniform_log_density(&standardized, d, cfg.regularization()),
    });
    let k_min = cfg.k_min.clamp(1, sample.len());
    let k_max = cfg.k_max.clamp(k_min, sample.len());
    let all_fit_rows: Vec<_> = (0..sample.len()).collect();
    let mut init_rows = background.map_or_else(Vec::new, |_| central_rows(fit, d));
    if init_rows.len() == sample.len() {
        init_rows.clear();
    }
    let central: Vec<_> = init_rows
        .iter()
        .flat_map(|&i| row(fit, d, i))
        .copied()
        .collect();
    let mut best = None;
    for k in k_min..=k_max {
        let fit_from =
            |data, rows| fit_mixture(fit, (data, rows), d, k, cfg, background, &cancelled);
        // The IQR filter can discard a real minority cluster, leaving enough
        // rows but too few distinct points to initialize k components.
        let filtered = if k <= init_rows.len() {
            fit_from(&central, &init_rows)
        } else {
            None
        };
        let model = filtered.or_else(|| fit_from(fit, &all_fit_rows));
        if cancelled() {
            return None;
        }
        let params = k as f64 * (d as f64 + d as f64 * (d as f64 + 1.0) / 2.0 + 1.0);
        if let Some((model, log_likelihood)) = model {
            let bic = -2.0 * log_likelihood + params * (sample.len() as f64).ln();
            if best.as_ref().is_none_or(|(score, _)| bic < *score) {
                best = Some((bic, model));
            }
        }
    }
    let Some((_, model)) = best else {
        return Some(ClusterResult::from_labels(labels, 0, 1));
    };
    let k = model.components.len();
    #[cfg(feature = "parallel")]
    let predicted: Vec<_> = standardized
        .par_chunks_exact(d)
        .with_min_len(256)
        .map_init(|| vec![0.0; d], |scratch, row| model.predict(row, scratch))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let predicted: Vec<_> = {
        let mut scratch = vec![0.0; d];
        standardized
            .chunks_exact(d)
            .map(|p| model.predict(p, &mut scratch))
            .collect()
    };
    for (i, label) in rows.into_iter().zip(predicted) {
        labels[i] = label;
    }
    let min_size = if background.is_some() || k > 1 {
        cfg.min_cluster_size
    } else {
        1
    };
    Some(ClusterResult::from_labels(labels, k, min_size))
}

#[derive(Clone, Copy)]
struct Background {
    min_weight: f64,
    log_density: f64,
}

fn uniform_log_density(data: &[f32], d: usize, regularization: f64) -> f64 {
    let mut bounds = vec![(f32::INFINITY, f32::NEG_INFINITY); d];
    for p in data.chunks_exact(d) {
        for (&x, (low, high)) in p.iter().zip(&mut bounds) {
            *low = low.min(x);
            *high = high.max(x);
        }
    }
    // A constant axis contributes equally to the background and a Gaussian
    // with regularized variance, so it does not change posterior odds.
    let min_width = (std::f64::consts::TAU * regularization).sqrt();
    -bounds
        .into_iter()
        .map(|(low, high)| (high as f64 - low as f64).max(min_width).ln())
        .sum::<f64>()
}

/// Keep extreme outliers from dominating k-means initialization. The first
/// E-step (and all subsequent ones) still uses the entire fitting sample.
fn central_rows(data: &[f32], d: usize) -> Vec<usize> {
    let n = data.len() / d;
    let mut bounds = Vec::with_capacity(d);
    let mut column = Vec::with_capacity(n);
    for j in 0..d {
        column.clear();
        column.extend(data.chunks_exact(d).map(|p| p[j]));
        column.sort_unstable_by(f32::total_cmp);
        let median = column[n / 2];
        let iqr = column[n * 3 / 4] - column[n / 4];
        let tolerance = 2.6 * iqr;
        bounds.push((median - tolerance, median + tolerance));
    }
    data.chunks_exact(d)
        .enumerate()
        .filter_map(|(i, p)| {
            p.iter()
                .zip(&bounds)
                .all(|(&x, &(low, high))| x >= low && x <= high)
                .then_some(i)
        })
        .collect()
}

struct Gaussian {
    mean: Vec<f64>,
    factor: Cholesky,
    log_norm: f64,
}

impl Gaussian {
    fn log_joint(&self, x: &[f32], scratch: &mut [f64]) -> f64 {
        for ((value, &x), mean) in scratch.iter_mut().zip(x).zip(&self.mean) {
            *value = x as f64 - mean;
        }
        self.factor.whiten(scratch);
        self.log_norm - 0.5 * scratch.iter().map(|z| z * z).sum::<f64>()
    }
}

struct Mixture {
    components: Vec<Gaussian>,
    log_background: f64,
}

impl Mixture {
    fn predict(&self, x: &[f32], scratch: &mut [f64]) -> i32 {
        let (mut label, mut best) = (-1, self.log_background);
        for (i, component) in self.components.iter().enumerate() {
            let likelihood = component.log_joint(x, scratch);
            if likelihood > best {
                best = likelihood;
                label = i as i32;
            }
        }
        label
    }
}

struct Moments {
    mass: f64,
    sums: Vec<f64>,
    products: Sym,
}

impl Moments {
    fn new(d: usize) -> Self {
        Self {
            mass: 0.0,
            sums: vec![0.0; d],
            products: Sym::zeros(d),
        }
    }

    fn reset(&mut self) {
        self.mass = 0.0;
        self.sums.fill(0.0);
        self.products.data.fill(0.0);
    }

    fn add(&mut self, x: &[f32], weight: f64) {
        self.mass += weight;
        let d = x.len();
        for (i, (&value, sum)) in x.iter().zip(&mut self.sums).enumerate() {
            let weighted = weight * value as f64;
            *sum += weighted;
            for (p, &xj) in self.products.data[i * d..i * d + i + 1].iter_mut().zip(x) {
                *p += weighted * xj as f64;
            }
        }
    }

    fn gaussian(
        &self,
        gaussian_mass: f64,
        noise_weight: f64,
        regularization: f64,
    ) -> Option<Gaussian> {
        if self.mass < 1e-6 {
            return None;
        }
        let d = self.sums.len();
        let mean: Vec<_> = self.sums.iter().map(|&x| x / self.mass).collect();
        let mut cov = Sym::zeros(d);
        for i in 0..d {
            for j in 0..=i {
                let value = self.products.get(i, j) / self.mass - mean[i] * mean[j];
                cov.set(i, j, value);
                cov.set(j, i, value);
            }
        }
        cov.ridge(regularization);
        let factor = Cholesky::factor(&cov)?;
        let weight = (1.0 - noise_weight) * (self.mass / gaussian_mass);
        let log_norm = weight.ln() - 0.5 * (d as f64 * std::f64::consts::TAU.ln() + factor.log_det);
        Some(Gaussian {
            mean,
            factor,
            log_norm,
        })
    }
}

fn fit_mixture(
    fit: &[f32],
    init: (&[f32], &[usize]),
    d: usize,
    k: usize,
    cfg: &GmmNdConfig,
    background: Option<Background>,
    cancelled: &impl Fn() -> bool,
) -> Option<(Mixture, f64)> {
    if cancelled() {
        return None;
    }
    let regularization = cfg.regularization();
    let n = fit.len() / d;
    let mut stats: Vec<_> = (0..k).map(|_| Moments::new(d)).collect();
    let km = kmeans_seeded(init.0, d, k, 20, cfg.seed);
    for (&i, l) in init.1.iter().zip(km.labels) {
        stats[l as usize].add(row(fit, d, i), 1.0);
    }
    let mut noise_weight = background.map_or(0.0, |b| b.min_weight);
    let mut likelihoods = vec![0.0; k + 1];
    let mut scratch = vec![0.0; d];
    let mut previous = f64::NEG_INFINITY;
    for iteration in 0..=cfg.max_iter {
        if cancelled() {
            return None;
        }
        let mass = stats.iter().map(|s| s.mass).sum();
        let components = stats
            .iter()
            .map(|s| s.gaussian(mass, noise_weight, regularization))
            .collect::<Option<_>>()?;
        let log_background =
            background.map_or(f64::NEG_INFINITY, |b| noise_weight.ln() + b.log_density);
        let model = Mixture {
            components,
            log_background,
        };
        stats.iter_mut().for_each(Moments::reset);
        let mut ll = 0.0;
        let mut noise_mass = 0.0;
        for x in fit.chunks_exact(d) {
            for (l, component) in likelihoods.iter_mut().zip(&model.components) {
                *l = component.log_joint(x, &mut scratch);
            }
            likelihoods[k] = model.log_background;
            let max = likelihoods
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            likelihoods.iter_mut().for_each(|l| *l = (*l - max).exp());
            let total: f64 = likelihoods.iter().sum();
            ll += max + total.ln();
            if iteration < cfg.max_iter {
                let inv_total = 1.0 / total;
                for (s, &p) in stats.iter_mut().zip(&likelihoods) {
                    s.add(x, p * inv_total);
                }
                noise_mass += likelihoods[k] * inv_total;
            }
        }
        if !ll.is_finite() {
            return None;
        }
        if iteration == cfg.max_iter || (ll - previous).abs() <= 1e-6 * n as f64 {
            return Some((model, ll));
        }
        previous = ll;
        if let Some(b) = background {
            noise_weight = (noise_mass / n as f64).clamp(b.min_weight, 1.0 - 1e-6);
        }
    }
    unreachable!("the final EM iteration returns the evaluated model")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_during_em_discards_the_model() {
        let checks = std::cell::Cell::new(0);
        let cfg = GmmNdConfig {
            k_max: 1,
            noise_weight: 0.0,
            ..Default::default()
        };
        let result = gmm_nd_cancellable(&[0., 1., 2., 3.], 1, &cfg, || {
            checks.set(checks.get() + 1);
            checks.get() >= 4
        });
        assert!(result.is_none());
    }
    use crate::clustering::tests::{normal_pair, uniform};

    #[test]
    fn retries_full_sample_when_iqr_filter_removes_a_distinct_cluster() {
        let mut data = vec![0.0; 80];
        data.extend([5.0; 20]);
        let result = gmm_nd(
            &data,
            1,
            &GmmNdConfig {
                k_min: 2,
                k_max: 2,
                noise_weight: 0.05,
                ..GmmNdConfig::default()
            },
        );
        assert_eq!(result.n_clusters, 2);
        assert_eq!(result.n_noise, 0);
        assert_eq!(result.labels[..80], [0; 80]);
        assert_eq!(result.labels[80..], [1; 20]);
    }

    #[test]
    fn bic_recovers_overlapping_ellipses_in_uniform_background() {
        let mut seed = 498;
        let mut data = Vec::new();
        for (center, sign, n) in [(-1.4, 1.0, 600), (1.4, -1.0, 530)] {
            for _ in 0..n {
                let (x, y) = normal_pair(&mut seed);
                data.extend([center + x, sign * 1.4 * x + 0.24 * y]);
            }
        }
        for _ in 0..200 {
            data.extend([
                16.0 * uniform(&mut seed) - 8.0,
                16.0 * uniform(&mut seed) - 8.0,
            ]);
        }
        data.extend([0.0, f32::NAN]);
        for max_fit_points in [8000, 650] {
            let cfg = GmmNdConfig {
                max_fit_points,
                // In the full fit, retain even singleton components so
                // minimum-size filtering cannot hide a BIC over-split.
                min_cluster_size: if max_fit_points == 8000 { 1 } else { 20 },
                ..Default::default()
            };
            let result = gmm_nd(&data, 2, &cfg);
            assert_eq!(result.n_clusters, 2, "{max_fit_points} fit points");
            assert!(result.labels[..600].iter().filter(|&&id| id == 0).count() > 560);
            assert!(
                result.labels[600..1130]
                    .iter()
                    .filter(|&&id| id == 1)
                    .count()
                    > 490
            );
            assert!(
                result.labels[1130..1330]
                    .iter()
                    .filter(|&&id| id == -1)
                    .count()
                    > 170
            );
            assert_eq!(result.labels[1330], -1);
            assert_eq!(result, gmm_nd(&data, 2, &cfg));
        }
    }

    #[test]
    fn handles_constant_small_and_invalid_inputs() {
        let cfg = GmmNdConfig::default();
        assert_eq!(gmm_nd(&[], 3, &cfg), ClusterResult::default());
        assert_eq!(gmm_nd(&[1.0], 0, &cfg), ClusterResult::default());
        assert_eq!(gmm_nd(&[3.0, 4.0], 2, &cfg).labels, [-1]);
        let no_noise = GmmNdConfig {
            noise_weight: 0.0,
            ..cfg.clone()
        };
        assert_eq!(gmm_nd(&[3.0, 4.0], 2, &no_noise).labels, [0]);
        let mut constant = vec![7.0; 128];
        constant.extend([1.0, f32::INFINITY]);
        let result = gmm_nd(&constant, 2, &cfg);
        assert_eq!(result.labels[..64], [0; 64]);
        assert_eq!(result.labels[64], -1);
        assert_eq!((result.n_clusters, result.n_noise), (1, 1));
    }

    #[test]
    fn undersized_components_are_noise_even_without_a_background() {
        let data = [vec![0.0; 60], vec![5.0; 6]].concat();
        let cfg = GmmNdConfig {
            noise_weight: 0.0,
            k_min: 2,
            k_max: 2,
            ..Default::default()
        };
        let result = gmm_nd(&data, 1, &cfg);
        assert_eq!(result.labels, [vec![0; 60], vec![-1; 6]].concat());
        assert_eq!((result.n_clusters, result.n_noise), (1, 6));
    }
}
