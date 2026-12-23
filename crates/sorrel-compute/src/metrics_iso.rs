//! PC-feature-based cluster-isolation metrics.
//!
//! These quantify *how separable* a cluster is from everything else in
//! feature space — the dimension manual curators usually rely on most when
//! they're staring at the FeatureView lasso. The classics:
//!
//! * **Isolation distance** (Schmitzer-Torbert et al. 2005): the
//!   Mahalanobis distance from the cluster centroid to the `N`-th closest
//!   non-cluster point, where `N = |cluster|`. Bigger = better-isolated.
//! * **L-ratio**: chi-squared survival sum over the same non-cluster
//!   points' Mahalanobis distances, normalised by N. Smaller = better.
//! * **Nearest-neighbour isolation** (Chung 2017 style): for a sample of
//!   cluster points, the fraction of their k nearest neighbours (in
//!   Euclidean PC-space) that *do* belong to the same cluster. Robust to
//!   non-Gaussian shapes.
//!
//! All three operate on a dense `(n_spikes, d)` PC feature buffer plus a
//! per-spike cluster id. They share a small linear-algebra layer in
//! [`crate::linalg`] so we don't drag in a matrix crate.
//!
//! Caller responsibilities:
//! - Sub-select a `d`-dim subspace (e.g. 3 PCs on the peak channel) before
//!   calling. d > ~6 makes the covariance ill-conditioned and the metrics
//!   pointless on typical cluster sizes.
//! - Skip clusters with fewer than [`MIN_CLUSTER_SPIKES`] spikes — the
//!   metrics return `f32::NAN` rather than misleading values.

use crate::linalg::{
    chi2_sf, cholesky, covariance, invert, log_det, mahalanobis_sq, row_mean, Sym,
};

/// Sorrel's sample-size gate for the isolation bundle, not a requirement
/// of the SpikeInterface low-level PC functions.
pub const MIN_CLUSTER_SPIKES: usize = 50;

/// Scale-relative ridge for deficient PC covariances and pairwise overlaps.
const RIDGE_FRAC: f64 = 1e-4;

// Preserve the unregularised Schmitzer-Torbert metric on full-rank data.
// Small pivots (including N <= D) need regularisation, not a matrix inverse.
fn covariance_factor(mut cov: Sym, allow_ridge: bool) -> Option<Sym> {
    let scale = (0..cov.d).map(|i| cov.get(i, i)).sum::<f64>() / cov.d as f64;
    if scale <= 0.0 {
        return None;
    }
    cholesky(&cov, scale * 1e-8).or_else(|| {
        if !allow_ridge {
            return None;
        }
        cov.ridge(scale * RIDGE_FRAC);
        cholesky(&cov, 0.0)
    })
}

/// Bundle of PC-feature isolation metrics for one cluster vs. its
/// background. Any field is `NaN` if the inputs were degenerate (too few
/// spikes, all-zero features, singular covariance even after ridging).
#[derive(Clone, Copy, Debug, Default)]
pub struct IsolationMetrics {
    /// Mahalanobis distance² to the N-th closest non-cluster point.
    /// Stored as the squared distance — that's the chi-squared scale and
    /// it avoids a sqrt the caller usually doesn't need. NaN if not enough
    /// non-cluster points to find an N-th neighbour.
    pub isolation_distance_sq: f32,
    /// L-ratio. Lower = better. Bounded only above 0; for a perfectly
    /// isolated cluster it asymptotes near 0.
    pub l_ratio: f32,
    /// Nearest-neighbour isolation in `[0, 1]`. 1.0 means every neighbour
    /// of every cluster spike is also in the cluster.
    pub nn_isolation: f32,
    /// LDA d-prime: standardized mean separation between cluster and
    /// background along the Fisher discriminant axis. Larger = more
    /// discriminable; `≳ 4` is "well isolated". NaN if degenerate.
    pub d_prime: f32,
    /// Simplified silhouette in `[-1, 1]`: cluster tightness vs. distance to
    /// the background centroid. Near 1 = well separated. NaN if degenerate.
    pub silhouette: f32,
    /// Number of cluster spikes used in the calculation (after any
    /// sub-sampling).
    pub n_in: u32,
    /// Number of non-cluster spikes considered in the background.
    pub n_out: u32,
}

impl IsolationMetrics {
    /// True if any field carries usable evidence (i.e. not NaN).
    pub fn has_evidence(&self) -> bool {
        !(self.isolation_distance_sq.is_nan()
            && self.l_ratio.is_nan()
            && self.nn_isolation.is_nan()
            && self.d_prime.is_nan()
            && self.silhouette.is_nan())
    }

    /// Convert to a single `[0, 1]` isolation score for use in a weighted
    /// quality composite. Uses a saturating transform on isolation_distance
    /// (a typical "well isolated" Mahalanobis² is ≥ 20) and a complement
    /// transform on L-ratio (well isolated ≪ 1).
    pub fn score(&self) -> f32 {
        let mut parts: Vec<f32> = Vec::new();
        if self.isolation_distance_sq.is_finite() {
            // Mahalanobis² of 20 ≈ 99.9% chi² for d=3 → "well isolated".
            // Map [0, 30] → [0, 1] via x/(x+10) → x=20 gives 0.67, x=30 gives 0.75.
            let v = self.isolation_distance_sq;
            parts.push((v / (v + 10.0)).clamp(0.0, 1.0));
        }
        if self.l_ratio.is_finite() {
            // L-ratio of 0.1 is the rule-of-thumb good threshold.
            // Map via 1 / (1 + L/0.1) — L=0 → 1.0, L=0.1 → 0.5, L=1 → 0.09.
            parts.push((1.0 / (1.0 + self.l_ratio * 10.0)).clamp(0.0, 1.0));
        }
        if self.nn_isolation.is_finite() {
            parts.push(self.nn_isolation.clamp(0.0, 1.0));
        }
        if self.d_prime.is_finite() {
            // d' of 4 is the rule-of-thumb "well isolated" threshold.
            // Map via d'/(d'+2): d'=2 → 0.5, d'=4 → 0.67, d'=8 → 0.8.
            let v = self.d_prime.max(0.0);
            parts.push((v / (v + 2.0)).clamp(0.0, 1.0));
        }
        if self.silhouette.is_finite() {
            // Silhouette ∈ [-1, 1] → [0, 1]; s=0 → 0.5, s=1 → 1.0.
            parts.push(((self.silhouette + 1.0) * 0.5).clamp(0.0, 1.0));
        }
        if parts.is_empty() {
            return f32::NAN;
        }
        parts.iter().copied().sum::<f32>() / parts.len() as f32
    }
}

/// Compute the full isolation bundle for one cluster. `features` is a
/// row-major `(n_spikes, d)` buffer of *all* spikes' PC features (cluster +
/// background combined); `is_in_cluster[i]` is true iff row `i` belongs to
/// the cluster under test.
///
/// `k_nn` is the number of nearest neighbours to consider for the NN
/// metric (8 is the standard).
pub fn isolation_metrics(
    features: &[f32],
    is_in_cluster: &[bool],
    d: usize,
    k_nn: usize,
) -> IsolationMetrics {
    let mut out = IsolationMetrics {
        isolation_distance_sq: f32::NAN,
        l_ratio: f32::NAN,
        nn_isolation: f32::NAN,
        d_prime: f32::NAN,
        silhouette: f32::NAN,
        n_in: 0,
        n_out: 0,
    };
    if d == 0 || features.is_empty() || is_in_cluster.is_empty() {
        return out;
    }
    if is_in_cluster.len().checked_mul(d) != Some(features.len()) {
        return out;
    }
    let (in_rows, out_rows) = partition_rows(features, is_in_cluster, d);
    let n_in = in_rows.len() / d;
    let n_out = out_rows.len() / d;
    out.n_in = n_in as u32;
    out.n_out = n_out as u32;

    if n_in < MIN_CLUSTER_SPIKES || n_out < 2 {
        return out;
    }

    out.nn_isolation = nn_isolation_metric(features, is_in_cluster, d, k_nn);
    out.d_prime = lda_d_prime(features, is_in_cluster, d);
    out.silhouette = simplified_silhouette(features, is_in_cluster, d);

    (out.isolation_distance_sq, out.l_ratio) = mahalanobis_rows(&in_rows, &out_rows, d);
    out
}

/// `(isolation_distance_sq, l_ratio)` without the 50-spike QC gate.
/// Intended for comparisons, not automatic acceptance of small clusters.
/// Both classes need two finite rows. A zero covariance has no scale;
/// a deficient but nonzero covariance gets a relative ridge.
pub fn mahalanobis_metrics(features: &[f32], labels: &[bool], d: usize) -> (f32, f32) {
    if d == 0 || labels.len().checked_mul(d) != Some(features.len()) {
        return (f32::NAN, f32::NAN);
    }
    let (a, b) = partition_rows(features, labels, d);
    mahalanobis_rows(&a, &b, d)
}

/// Squared distances to the cluster centroid, in input order within each
/// class (cluster first, then background). Skip non-finite rows. Unlike the
/// scalar QC metrics, omit the plot data for a singular cluster covariance.
pub fn mahalanobis_sq_distributions(
    features: &[f32],
    labels: &[bool],
    d: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if d == 0 || labels.len().checked_mul(d) != Some(features.len()) {
        return None;
    }
    let (a, b) = partition_rows(features, labels, d);
    let n = a.len() / d;
    if n <= d || b.len() / d < 2 {
        return None;
    }
    let l = covariance_factor(covariance(&a, n, d), false)?;
    let mu = row_mean(&a, n, d);
    Some((
        mahalanobis_d2_vec(&a, &mu, &l),
        mahalanobis_d2_vec(&b, &mu, &l),
    ))
}

// ||L^-1 (x - mu)||², without forming the precision matrix.
fn mahalanobis_d2_vec(rows: &[f64], mu: &[f64], l: &Sym) -> Vec<f64> {
    let d = mu.len();
    let mut delta = vec![0.0; d];
    let mut d2 = Vec::with_capacity(rows.len() / d);
    for row in rows.chunks_exact(d) {
        for j in 0..d {
            delta[j] = row[j] - mu[j];
        }
        l.forward(&mut delta);
        d2.push(delta.iter().map(|x| x * x).sum::<f64>());
    }
    d2
}

fn mahalanobis_rows(in_rows: &[f64], out_rows: &[f64], d: usize) -> (f32, f32) {
    let (n_in, n_out) = (in_rows.len() / d, out_rows.len() / d);
    if n_in < 2 || n_out < 2 {
        return (f32::NAN, f32::NAN);
    }
    let Some(l) = covariance_factor(covariance(in_rows, n_in, d), true) else {
        return (f32::NAN, f32::NAN);
    };
    let mu = row_mean(in_rows, n_in, d);
    let mut d2 = mahalanobis_d2_vec(out_rows, &mu, &l);

    // Isolation distance: Mahalanobis² of the n_in-th closest non-cluster
    // point. If there are fewer than n_in non-cluster points, the metric is
    // undefined (per Schmitzer-Torbert).
    let distance = if n_out >= n_in {
        *d2.select_nth_unstable_by(n_in - 1, f64::total_cmp).1 as f32
    } else {
        f32::NAN
    };
    // L-ratio: Σ_i χ²-survival(d²_i, df=d) / n_in.
    let l_sum: f64 = d2.iter().map(|&v| chi2_sf(v, d as f64)).sum();
    (distance, (l_sum / n_in as f64) as f32)
}

/// Separation metrics and finite row counts for two clusters.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PairwiseSeparation {
    pub d_prime: f32,
    pub bhattacharyya: f32,
    /// Bhattacharyya coefficient for the fitted Gaussians (`exp(-distance)`).
    pub overlap_est: f32,
    /// The larger of the two directional L-ratios.
    pub l_ratio_ab: f32,
    pub n_a: u32,
    pub n_b: u32,
}

/// Compare two row-major feature clouds of dimension `d`. Only complete,
/// finite rows are used. Fewer than two rows in either cloud yields NaN metrics.
pub fn pairwise_separation(feats_a: &[f32], feats_b: &[f32], d: usize) -> PairwiseSeparation {
    let mut out = PairwiseSeparation {
        d_prime: f32::NAN,
        bhattacharyya: f32::NAN,
        overlap_est: f32::NAN,
        l_ratio_ab: f32::NAN,
        n_a: 0,
        n_b: 0,
    };
    if d == 0 {
        return out;
    }
    let finite_rows = |feats: &[f32], dest: &mut Vec<f32>| {
        dest.extend(
            feats
                .chunks_exact(d)
                .filter(|row| row.iter().all(|v| v.is_finite()))
                .flatten()
                .copied(),
        );
    };
    let mut feats = Vec::new();
    finite_rows(feats_a, &mut feats);
    let split = feats.len();
    finite_rows(feats_b, &mut feats);
    let (n_a, n_b) = (split / d, (feats.len() - split) / d);
    out.n_a = n_a as u32;
    out.n_b = n_b as u32;
    if n_a < 2 || n_b < 2 {
        return out;
    }

    let rows: Vec<f64> = feats.iter().copied().map(f64::from).collect();
    let (a, b) = rows.split_at(split);
    let (mu_a, mu_b) = (row_mean(a, n_a, d), row_mean(b, n_b, d));
    let (mut cov_a, mut cov_b) = (covariance(a, n_a, d), covariance(b, n_b, d));
    let mean_diag = |cov: &Sym| (0..d).map(|i| cov.get(i, i)).sum::<f64>() / d as f64;
    let (mean_diag_a, mean_diag_b) = (mean_diag(&cov_a), mean_diag(&cov_b));
    // Equal centroids give a zero Fisher axis. Report zero separation when
    // there is variance but no mean difference, rather than dividing by zero.
    out.d_prime = if mu_a == mu_b && (mean_diag_a > 0.0 || mean_diag_b > 0.0) {
        0.0
    } else {
        let mut is_a = vec![true; n_a];
        is_a.resize(n_a + n_b, false);
        lda_d_prime(&feats, &is_a, d)
    };
    cov_a.ridge((mean_diag_a * RIDGE_FRAC).max(1e-9));
    cov_b.ridge((mean_diag_b * RIDGE_FRAC).max(1e-9));

    let mut sigma = Sym {
        d,
        data: cov_a
            .data
            .iter()
            .zip(&cov_b.data)
            .map(|(x, y)| 0.5 * (x + y))
            .collect(),
    };
    let log_sigma = log_det(&sigma).filter(|_| invert(&mut sigma, 1e-12).is_some());
    if let (Some(log_a), Some(log_b), Some(log_sigma)) =
        (log_det(&cov_a), log_det(&cov_b), log_sigma)
    {
        let distance = (0.125 * mahalanobis_sq(&mu_a, &mu_b, &sigma)
            + 0.5 * (log_sigma - 0.5 * (log_a + log_b)))
            .max(0.0);
        out.bhattacharyya = distance as f32;
        out.overlap_est = (-distance).exp().clamp(0.0, 1.0) as f32;
    }

    if invert(&mut cov_a, 1e-12).is_some() && invert(&mut cov_b, 1e-12).is_some() {
        let tail_sum = |rows: &[f64], mu: &[f64], inv: &Sym| {
            rows.chunks_exact(d)
                .map(|row| chi2_sf(mahalanobis_sq(row, mu, inv), d as f64))
                .sum::<f64>()
        };
        let l_ab = tail_sum(b, &mu_a, &cov_a) / n_a as f64;
        let l_ba = tail_sum(a, &mu_b, &cov_b) / n_b as f64;
        out.l_ratio_ab = l_ab.max(l_ba) as f32;
    }
    out
}

/// Fraction of target neighbours among target queries; see [`nn_hit_miss_rates`].
pub fn nn_isolation_metric(features: &[f32], is_in_cluster: &[bool], d: usize, k: usize) -> f32 {
    nn_hit_miss_rates(features, is_in_cluster, d, k).0
}

/// `(nn_hit_rate, nn_miss_rate)`: fraction of neighbours labelled target
/// for target and background queries respectively. Unlike SI's global
/// `max_spikes` cap, evenly thin only the larger finite class to the size
/// of the smaller. Query every retained row, excluding self. Neighbours
/// tied at rank k share the remaining votes equally, independent of input
/// label order. Both rates are NaN without two rows per class.
pub fn nn_hit_miss_rates(features: &[f32], labels: &[bool], d: usize, k: usize) -> (f32, f32) {
    if d == 0 || k == 0 || labels.len().checked_mul(d) != Some(features.len()) {
        return (f32::NAN, f32::NAN);
    }
    let mut classes = [Vec::new(), Vec::new()];
    for (i, row) in features.chunks_exact(d).enumerate() {
        if row.iter().all(|x| x.is_finite()) {
            classes[usize::from(labels[i])].push(i);
        }
    }
    let n = classes[0].len().min(classes[1].len());
    if n < 2 {
        return (f32::NAN, f32::NAN);
    }
    let mut pool = Vec::with_capacity(2 * n);
    for class in classes {
        pool.extend((0..n).map(|i| class[(i as u128 * class.len() as u128 / n as u128) as usize]));
    }
    // Visit each side of the query in first-PC order. Once the first
    // coordinate alone exceeds the kth distance the remaining side is pruned.
    pool.sort_unstable_by(|&a, &b| features[a * d].total_cmp(&features[b * d]));
    let k = k.min(pool.len() - 1);
    let mut votes = [0.0; 2];
    let mut best: Vec<(f64, bool)> = Vec::with_capacity(k + 1);
    for (pos, &i) in pool.iter().enumerate() {
        best.clear();
        let x = &features[i * d..][..d];
        // Extra neighbours tied with the last retained distance.
        let (mut tied, mut tied_in) = (0usize, 0usize);
        let mut visit = |&j: &usize| {
            let y = &features[j * d..][..d];
            let mut dist = (f64::from(x[0]) - f64::from(y[0])).powi(2);
            if best.len() == k && dist > best[k - 1].0 {
                return false;
            }
            for r in 1..d {
                dist += (f64::from(x[r]) - f64::from(y[r])).powi(2);
            }
            if best.len() < k || dist < best[k - 1].0 {
                let at = best.partition_point(|v| v.0 < dist);
                best.insert(at, (dist, labels[j]));
                if best.len() > k {
                    let (removed, inside) = best[k];
                    best.truncate(k);
                    if removed == best[k - 1].0 {
                        tied += 1;
                        tied_in += usize::from(inside);
                    } else {
                        (tied, tied_in) = (0, 0);
                    }
                }
            } else if dist == best[k - 1].0 {
                tied += 1;
                tied_in += usize::from(labels[j]);
            }
            true
        };
        pool[..pos].iter().rev().all(&mut visit);
        pool[pos + 1..].iter().all(visit);
        let strict = if tied == 0 {
            k
        } else {
            best.partition_point(|v| v.0 < best[k - 1].0)
        };
        let hits = |rows: &[(f64, bool)]| rows.iter().filter(|v| v.1).count();
        let mut own = hits(&best[..strict]) as f64;
        if tied > 0 {
            own += (k - strict) as f64 * (tied_in + hits(&best[strict..])) as f64
                / (tied + k - strict) as f64;
        }
        votes[usize::from(labels[i])] += own;
    }
    let total = n as f64 * k as f64;
    ((votes[1] / total) as f32, (votes[0] / total) as f32)
}

/// Partition a row-major `(n, d)` feature buffer into in-cluster and
/// background rows as `f64` (rows with any non-finite value are dropped).
fn partition_rows(features: &[f32], is_in_cluster: &[bool], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut in_rows = Vec::new();
    let mut out_rows = Vec::new();
    for (i, &is_in) in is_in_cluster.iter().enumerate() {
        let row = &features[i * d..(i + 1) * d];
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        if is_in {
            in_rows.extend(row.iter().map(|&v| v as f64));
        } else {
            out_rows.extend(row.iter().map(|&v| v as f64));
        }
    }
    (in_rows, out_rows)
}

/// Linear-discriminant-analysis d-prime between the cluster and its
/// background (SpikeInterface `lda_metric` style, after Hill et al. 2011).
///
/// Projects every spike onto the Fisher LDA axis `w = Σ_w⁻¹ (μ_in − μ_out)`
/// (with `Σ_w` the pooled within-class covariance) — the 1-D direction that
/// best separates in- from out-of-cluster points — then reports the
/// standardized mean separation along that axis:
/// `d' = |μ_in − μ_out| / sqrt((σ²_in + σ²_out) / 2)`. Larger = more
/// discriminable; `d' ≳ 4` is the rule-of-thumb "well isolated" threshold.
///
/// Returns `NaN` when either class has fewer than 2 finite rows or the pooled
/// covariance is singular even after ridging.
pub fn lda_d_prime(features: &[f32], is_in_cluster: &[bool], d: usize) -> f32 {
    let n = is_in_cluster.len();
    if d == 0 || n == 0 || n.checked_mul(d) != Some(features.len()) {
        return f32::NAN;
    }
    let (in_rows, out_rows) = partition_rows(features, is_in_cluster, d);
    let n_in = in_rows.len() / d;
    let n_out = out_rows.len() / d;
    if n_in < 2 || n_out < 2 {
        return f32::NAN;
    }
    let mu_in = row_mean(&in_rows, n_in, d);
    let mu_out = row_mean(&out_rows, n_out, d);
    let cov_in = covariance(&in_rows, n_in, d);
    let cov_out = covariance(&out_rows, n_out, d);

    // Pooled within-class covariance: ((n_in-1)·Σ_in + (n_out-1)·Σ_out) / df.
    let df = (n_in + n_out - 2) as f64;
    let mut sw = Sym::zeros(d);
    for r in 0..d {
        for c in 0..d {
            let v = ((n_in - 1) as f64 * cov_in.get(r, c) + (n_out - 1) as f64 * cov_out.get(r, c))
                / df;
            sw.set(r, c, v);
        }
    }
    let Some(l) = covariance_factor(sw, true) else {
        return f32::NAN;
    };
    if mu_in == mu_out {
        return 0.0;
    }
    let mut w: Vec<f64> = (0..d).map(|j| mu_in[j] - mu_out[j]).collect();
    l.forward(&mut w);
    l.solve_transpose(&mut w);

    // Population variance of projected, centred rows (SI uses ddof=0).
    let variance = |rows: &[f64], mu: &[f64]| {
        rows.chunks_exact(d)
            .map(|row| (0..d).map(|j| w[j] * (row[j] - mu[j])).sum::<f64>().powi(2))
            .sum::<f64>()
            / (rows.len() / d) as f64
    };
    let pooled = 0.5 * (variance(&in_rows, &mu_in) + variance(&out_rows, &mu_out));
    if pooled <= 0.0 {
        return f32::NAN;
    }
    let separation = (0..d).map(|j| w[j] * (mu_in[j] - mu_out[j])).sum::<f64>();
    (separation.abs() / pooled.sqrt()) as f32
}

/// Simplified silhouette (Hruschka et al. 2004) of the cluster against its
/// pooled background. For each cluster spike, `a` is its Euclidean distance
/// to the cluster centroid and `b` its distance to the background centroid;
/// the score is the mean of `(b − a) / max(a, b)` over cluster spikes.
///
/// Ranges `[-1, 1]`: near 1 means a tight, well-separated cluster; near 0
/// means it overlaps the background; negative means cluster spikes sit closer
/// to the background centroid than their own. This is the binary (cluster vs
/// pooled background) form — it treats all non-cluster spikes as one group
/// rather than scoring against each neighbouring unit separately.
///
/// Returns `NaN` when either side is empty.
pub fn simplified_silhouette(features: &[f32], is_in_cluster: &[bool], d: usize) -> f32 {
    let n = is_in_cluster.len();
    if d == 0 || n == 0 || n.checked_mul(d) != Some(features.len()) {
        return f32::NAN;
    }
    let (in_rows, out_rows) = partition_rows(features, is_in_cluster, d);
    let n_in = in_rows.len() / d;
    let n_out = out_rows.len() / d;
    if n_in == 0 || n_out == 0 {
        return f32::NAN;
    }
    let mu_in = row_mean(&in_rows, n_in, d);
    let mu_out = row_mean(&out_rows, n_out, d);
    let dist_to = |row: &[f64], centroid: &[f64]| -> f64 {
        (0..d)
            .map(|j| (row[j] - centroid[j]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut acc = 0.0_f64;
    for i in 0..n_in {
        let row = &in_rows[i * d..(i + 1) * d];
        let a = dist_to(row, &mu_in);
        let b = dist_to(row, &mu_out);
        let m = a.max(b);
        if m > 0.0 {
            acc += (b - a) / m;
        }
    }
    (acc / n_in as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_distributions_share_the_cluster_scale_and_skip_invalid_rows() {
        let labels = [true, false, true, true, false, false];
        let x = [-1., 3., 0., 1., f32::NAN, 2.];
        let (a, b) = mahalanobis_sq_distributions(&x, &labels, 1).unwrap();
        assert_eq!(a, [1., 0., 1.]);
        assert_eq!(b, [9., 4.]);
        assert!(mahalanobis_sq_distributions(&[], &[], 0).is_none());
        assert!(mahalanobis_sq_distributions(&x, &labels, 2).is_none());
        assert!(mahalanobis_sq_distributions(&x[..5], &labels[..5], 1).is_none());
        assert!(mahalanobis_sq_distributions(&[1., 2., 3.], &[true, false, false], 1).is_none());
        let singular = [0., 0., 3., 3., 1., 1., 2., 2., 4., 4., 5., 5.];
        assert!(mahalanobis_sq_distributions(&singular, &labels, 2).is_none());
        assert!(mahalanobis_metrics(&singular, &labels, 2).0.is_finite());
    }

    /// Generate a 2-D Gaussian cloud at `mu` with isotropic spread `sigma`.
    fn cloud(n: usize, mu: [f32; 2], sigma: f32, seed: u32) -> Vec<f32> {
        let mut v = Vec::with_capacity(n * 2);
        let mut s = seed | 1;
        for _ in 0..n {
            // Box–Muller from xorshift32.
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let u1 = (s as f64 / u32::MAX as f64).clamp(1e-9, 1.0);
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let u2 = (s as f64 / u32::MAX as f64).clamp(1e-9, 1.0);
            let r = (-2.0 * u1.ln()).sqrt();
            let g1 = (r * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
            let g2 = (r * (2.0 * std::f64::consts::PI * u2).sin()) as f32;
            v.push(mu[0] + g1 * sigma);
            v.push(mu[1] + g2 * sigma);
        }
        v
    }

    #[test]
    fn pairwise_separation_distinguishes_separated_and_identical_clouds() {
        let a = cloud(100, [0.0, 0.0], 1.0, 11);
        let b = cloud(150, [10.0, 10.0], 1.0, 13);
        let far = pairwise_separation(&a, &b, 2);
        assert!(far.d_prime > 8.0 && far.bhattacharyya > 10.0, "{far:?}");
        assert!(far.overlap_est < 1e-6 && far.l_ratio_ab < 1e-6, "{far:?}");

        let same = pairwise_separation(&a, &a, 2);
        assert_eq!(same.d_prime, 0.0);
        assert_eq!(same.bhattacharyya, 0.0);
        assert_eq!(same.overlap_est, 1.0);
    }

    #[test]
    fn pairwise_separation_matches_isotropic_formula() {
        // Squares centered at (0, 0) and (3, 4) give exact sample
        // covariances 4/3 I and 16/3 I before the ridge.
        let a = [-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
        let b = [1.0, 2.0, 1.0, 6.0, 5.0, 2.0, 5.0, 6.0];
        let average_var = (10.0 / 3.0) * 1.0001;
        let expected = 25.0 / (8.0 * average_var) + 1.25_f64.ln();
        let m = pairwise_separation(&a, &b, 2);
        assert!((f64::from(m.bhattacharyya) - expected).abs() < 1e-7);
        assert!((f64::from(m.overlap_est) - (-expected).exp()).abs() < 1e-7);
    }

    #[test]
    fn pairwise_separation_is_symmetric_except_for_counts() {
        let a = cloud(40, [0.0, 0.0], 1.0, 11);
        let b = cloud(60, [1.0, 2.0], 2.0, 13);
        let ab = pairwise_separation(&a, &b, 2);
        let mut ba = pairwise_separation(&b, &a, 2);
        assert_eq!((ab.n_a, ab.n_b), (40, 60));
        assert_eq!((ba.n_a, ba.n_b), (60, 40));
        std::mem::swap(&mut ba.n_a, &mut ba.n_b);
        assert_eq!(ab, ba);
    }

    #[test]
    fn pairwise_separation_filters_invalid_rows_and_reports_small_samples() {
        let a = [0.0, 0.0, 1.0, 1.0];
        let b = [1.0, 2.0, 2.0, 3.0];
        let noisy = [0.0, 0.0, f32::NAN, 4.0, 1.0, 1.0, 2.0, f32::INFINITY, 2.0];
        assert_eq!(
            pairwise_separation(&noisy, &b, 2),
            pairwise_separation(&a, &b, 2)
        );
        for (m, counts) in [
            (pairwise_separation(&a, &b, 0), (0, 0)),
            (pairwise_separation(&noisy[..4], &b, 2), (1, 2)),
            (pairwise_separation(&a, &[], 2), (2, 0)),
        ] {
            assert_eq!((m.n_a, m.n_b), counts);
            assert!([m.d_prime, m.bhattacharyya, m.overlap_est, m.l_ratio_ab]
                .into_iter()
                .all(f32::is_nan));
        }
    }

    #[test]
    fn pairwise_separation_ridges_zero_variance_and_uses_max_directional_l_ratio() {
        let m = pairwise_separation(&[0.0; 4], &[0.0; 6], 2);
        assert_eq!(m.bhattacharyya, 0.0);
        assert_eq!(m.overlap_est, 1.0);
        assert_eq!(m.l_ratio_ab, 1.5);
    }

    #[test]
    fn well_separated_clusters_yield_high_isolation() {
        let n_in = 200;
        let n_out = 1000;
        let mut feats = cloud(n_in, [0.0, 0.0], 1.0, 0xCAFEBABE);
        feats.extend(cloud(n_out, [10.0, 10.0], 1.0, 0xDEADBEEF));
        let mut is_in = vec![true; n_in];
        is_in.extend(vec![false; n_out]);
        let m = isolation_metrics(&feats, &is_in, 2, 5);
        assert!(
            m.isolation_distance_sq > 20.0,
            "expected large isolation, got {}",
            m.isolation_distance_sq
        );
        assert!(m.l_ratio < 0.01, "expected tiny L-ratio, got {}", m.l_ratio);
        assert!(
            m.nn_isolation > 0.95,
            "expected high NN, got {}",
            m.nn_isolation
        );
        assert!(m.score() > 0.7);
    }

    #[test]
    fn overlapping_clusters_yield_low_isolation() {
        let n_in = 200;
        let n_out = 200;
        // Same centroid → no isolation possible.
        let mut feats = cloud(n_in, [0.0, 0.0], 1.0, 0x12345678);
        feats.extend(cloud(n_out, [0.0, 0.0], 1.0, 0x87654321));
        let mut is_in = vec![true; n_in];
        is_in.extend(vec![false; n_out]);
        let m = isolation_metrics(&feats, &is_in, 2, 5);
        // For overlapping unit-variance 2-D Gaussians the n_in-th non-cluster
        // Mahalanobis² is roughly χ² at percentile n_in/n_out — order-10 in
        // 2-D when n_in ≈ n_out. We just want the contrast against the
        // well-separated case (which scores >20).
        assert!(
            m.isolation_distance_sq < 15.0,
            "expected small isolation, got {}",
            m.isolation_distance_sq
        );
        assert!(m.l_ratio > 0.1, "expected high L-ratio, got {}", m.l_ratio);
        assert!(
            m.nn_isolation < 0.7,
            "expected low NN, got {}",
            m.nn_isolation
        );
    }

    #[test]
    fn small_cluster_returns_nan() {
        let n_in = 10;
        let n_out = 100;
        let mut feats = cloud(n_in, [0.0, 0.0], 1.0, 1);
        feats.extend(cloud(n_out, [5.0, 5.0], 1.0, 2));
        let mut is_in = vec![true; n_in];
        is_in.extend(vec![false; n_out]);
        let m = isolation_metrics(&feats, &is_in, 2, 5);
        assert!(m.isolation_distance_sq.is_nan());
        assert!(m.l_ratio.is_nan());
    }

    #[test]
    fn singular_cov_falls_back_to_nn_only() {
        // All cluster spikes share identical features → cov is zero.
        let n_in = MIN_CLUSTER_SPIKES + 10;
        let mut feats: Vec<f32> = Vec::new();
        for _ in 0..n_in {
            feats.push(1.0);
            feats.push(1.0);
        }
        // Background spread out.
        feats.extend(cloud(200, [5.0, 5.0], 1.0, 7));
        let mut is_in = vec![true; n_in];
        is_in.extend(vec![false; 200]);
        let m = isolation_metrics(&feats, &is_in, 2, 5);
        // A zero covariance provides no scale for a relative ridge.
        assert!(m.isolation_distance_sq.is_nan() && m.l_ratio.is_nan());
        assert!(m.nn_isolation.is_finite());
        assert!(m.nn_isolation > 0.95);
    }

    #[test]
    fn identical_pcs_cannot_manufacture_perfect_isolation() {
        let labels: Vec<_> = (0..98).map(|i| i < 49).collect();
        let x = [1.0; 98];
        assert!(mahalanobis_metrics(&x, &labels, 1).0.is_nan());
        assert_eq!(
            nn_hit_miss_rates(&x, &labels, 1, 5),
            (48.0 / 97.0, 49.0 / 97.0)
        );
    }

    #[test]
    fn empty_inputs_safe() {
        let m = isolation_metrics(&[], &[], 2, 5);
        assert_eq!(m.n_in, 0);
        assert_eq!(m.n_out, 0);
        assert!(m.isolation_distance_sq.is_nan());
    }

    #[test]
    fn nn_isolation_only_works_without_cov() {
        let n_in = 5;
        let mut feats = cloud(n_in, [0.0, 0.0], 1.0, 11);
        feats.extend(cloud(50, [10.0, 10.0], 1.0, 13));
        let mut is_in = vec![true; n_in];
        is_in.extend(vec![false; 50]);
        // n_in < MIN_CLUSTER_SPIKES — full metrics return NaN, but the
        // standalone NN function still works.
        let nn = nn_isolation_metric(&feats, &is_in, 2, 4);
        assert!(nn.is_finite());
    }

    /// The balancing property: a moderately-separated cluster's NN isolation
    /// must stay roughly stable as the background population grows. Without
    /// the in/out balancing, a 10×-larger background pulls more out-cluster
    /// spikes into every neighbour list and the score collapses; with
    /// balancing the background is sub-sampled to the cluster size first, so
    /// the score reflects separation, not the population ratio.
    fn nn_with_background(n_out: usize) -> f32 {
        let n_in = 200;
        // Partial overlap (centroids ~3σ apart) so the metric is sensitive
        // to neighbour composition rather than saturating at 1.0.
        let mut feats = cloud(n_in, [0.0, 0.0], 1.0, 0xA11CE);
        feats.extend(cloud(n_out, [3.0, 0.0], 1.0, 0xB0B));
        let mut is_in = vec![true; n_in];
        is_in.extend(vec![false; n_out]);
        nn_isolation_metric(&feats, &is_in, 2, 5)
    }

    #[test]
    fn nn_isolation_is_stable_under_background_growth() {
        let small_bg = nn_with_background(200);
        let large_bg = nn_with_background(2000);
        assert!(small_bg.is_finite() && large_bg.is_finite());
        // A 10× background change should barely move the balanced metric.
        assert!(
            (small_bg - large_bg).abs() < 0.1,
            "balanced NN isolation drifted with background size: {small_bg} vs {large_bg}",
        );
    }

    #[test]
    fn d_prime_larger_for_better_separated() {
        let n = 300;
        let mut is_in = vec![true; n];
        is_in.extend(vec![false; n]);
        // Far-apart clusters → large d'.
        let mut far = cloud(n, [0.0, 0.0], 1.0, 0x1111);
        far.extend(cloud(n, [8.0, 0.0], 1.0, 0x2222));
        // Near clusters → small d'.
        let mut near = cloud(n, [0.0, 0.0], 1.0, 0x3333);
        near.extend(cloud(n, [1.0, 0.0], 1.0, 0x4444));
        let d_far = lda_d_prime(&far, &is_in, 2);
        let d_near = lda_d_prime(&near, &is_in, 2);
        assert!(d_far.is_finite() && d_near.is_finite());
        assert!(
            d_far > d_near,
            "d' should grow with separation: far {d_far} vs near {d_near}",
        );
        // 8σ separation is very well isolated — comfortably past the d'≈4 rule.
        assert!(d_far > 4.0, "well-separated d' {d_far} unexpectedly small");
    }

    #[test]
    fn silhouette_high_when_separated_low_when_overlapping() {
        let n = 300;
        let mut is_in = vec![true; n];
        is_in.extend(vec![false; n]);
        let mut sep = cloud(n, [0.0, 0.0], 1.0, 0x5555);
        sep.extend(cloud(n, [12.0, 0.0], 1.0, 0x6666));
        let mut overlap = cloud(n, [0.0, 0.0], 1.0, 0x7777);
        overlap.extend(cloud(n, [0.0, 0.0], 1.0, 0x8888));
        let s_sep = simplified_silhouette(&sep, &is_in, 2);
        let s_overlap = simplified_silhouette(&overlap, &is_in, 2);
        assert!((-1.0..=1.0).contains(&s_sep) && (-1.0..=1.0).contains(&s_overlap));
        assert!(s_sep > 0.5, "separated silhouette {s_sep} should be high",);
        assert!(
            s_overlap < s_sep,
            "overlapping silhouette {s_overlap} should be below separated {s_sep}",
        );
    }

    #[test]
    fn d_prime_and_silhouette_nan_on_degenerate_inputs() {
        // No background.
        let feats = cloud(60, [0.0, 0.0], 1.0, 9);
        let is_in = vec![true; 60];
        assert!(lda_d_prime(&feats, &is_in, 2).is_nan());
        assert!(simplified_silhouette(&feats, &is_in, 2).is_nan());
    }
}
