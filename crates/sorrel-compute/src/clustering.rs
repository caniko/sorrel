//! Shared types and preprocessing for row-major clustering kernels.

/// One label per input row. `-1` denotes noise or an invalid row.
///
/// Cluster IDs are contiguous from zero, ordered by descending size. Ties
/// are resolved by the first input row belonging to each cluster.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClusterResult {
    pub labels: Vec<i32>,
    pub n_clusters: usize,
    pub n_noise: usize,
}

impl ClusterResult {
    pub(crate) fn from_labels(mut labels: Vec<i32>, k: usize, min_size: usize) -> Self {
        let mut counts = vec![0; k];
        let mut first = vec![usize::MAX; k];
        for (i, &label) in labels.iter().enumerate().filter(|(_, l)| **l >= 0) {
            let j = label as usize;
            counts[j] += 1;
            first[j] = first[j].min(i);
        }
        let mut order: Vec<_> = (0..k).filter(|&j| counts[j] >= min_size.max(1)).collect();
        order.sort_unstable_by_key(|&j| (std::cmp::Reverse(counts[j]), first[j]));
        let mut remap = vec![-1; k];
        for (id, &j) in order.iter().enumerate() {
            remap[j] = id as i32;
        }
        let mut n_noise = 0;
        for label in &mut labels {
            if *label >= 0 {
                *label = remap[*label as usize];
            }
            n_noise += usize::from(*label == -1);
        }
        Self {
            labels,
            n_clusters: order.len(),
            n_noise,
        }
    }
}

/// Standardize each column to zero mean and unit population variance.
///
/// Non-finite entries are ignored in the fit and emitted as zero. Constant
/// and entirely missing columns are zero. Only complete rows are processed;
/// `d == 0` returns an empty vector.
pub fn zscore_standardize(data: &[f32], d: usize) -> Vec<f32> {
    if d == 0 || data.len() < d {
        return Vec::new();
    }
    // Welford's update avoids cancellation in nearly constant columns.
    let mut stats = vec![(0usize, 0.0_f64, 0.0_f64); d];
    for row in data.chunks_exact(d) {
        for (&value, (n, mean, m2)) in row.iter().zip(&mut stats) {
            if value.is_finite() {
                *n += 1;
                let delta = value as f64 - *mean;
                *mean += delta / *n as f64;
                *m2 += delta * (value as f64 - *mean);
            }
        }
    }
    let scales: Vec<_> = stats
        .iter()
        .map(|&(n, _, m2)| {
            if m2 > 0.0 {
                (n as f64 / m2).sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let mut standardized = Vec::with_capacity(data.len() / d * d);
    for row in data.chunks_exact(d) {
        standardized.extend(row.iter().zip(&stats).zip(&scales).map(
            |((&value, &(_, mean, _)), &scale)| {
                if value.is_finite() {
                    ((value as f64 - mean) * scale) as f32
                } else {
                    0.0
                }
            },
        ));
    }
    standardized
}

pub(crate) fn finite_rows(data: &[f32], d: usize) -> Vec<usize> {
    if d == 0 {
        return Vec::new();
    }
    data.chunks_exact(d)
        .enumerate()
        .filter_map(|(i, row)| row.iter().all(|v| v.is_finite()).then_some(i))
        .collect()
}

pub(crate) fn row<T>(data: &[T], d: usize, i: usize) -> &[T] {
    &data[i * d..(i + 1) * d]
}

pub(crate) fn squared_distance(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum()
}

/// A splitmix64 step for reproducible initialization and sampling.
pub(crate) fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One seeded draw from each contiguous stratum, in input order.
pub(crate) fn fit_indices(n: usize, max_points: usize, mut seed: u64) -> Vec<usize> {
    let m = n.min(max_points.max(1));
    if m == n {
        return (0..n).collect();
    }
    let mut start = 0;
    (0..m)
        .map(|i| {
            let len = n / m + usize::from(i < n % m);
            let picked = start + (next_u64(&mut seed) % len as u64) as usize;
            start += len;
            picked
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn uniform(seed: &mut u64) -> f32 {
        ((next_u64(seed) >> 40) as f64 / (1 << 24) as f64) as f32
    }

    pub(crate) fn normal_pair(seed: &mut u64) -> (f32, f32) {
        let r = (-2.0 * uniform(seed).max(1e-8).ln()).sqrt();
        let (s, c) = (std::f32::consts::TAU * uniform(seed)).sin_cos();
        (r * c, r * s)
    }

    #[test]
    fn labels_are_contiguous_size_ordered_and_stable_on_ties() {
        let r = ClusterResult::from_labels(vec![3, 0, 2, 0, 3, 3, 1, 2, -1], 5, 2);
        assert_eq!(r.labels, [0, 1, 2, 1, 0, 0, -1, 2, -1]);
        assert_eq!((r.n_clusters, r.n_noise), (3, 2));
    }

    #[test]
    fn standardization_ignores_non_finite_values_and_constant_columns() {
        assert_eq!(
            zscore_standardize(&[2.0, 7.0, f32::NAN, 7.0, 6.0, 7.0, f32::INFINITY], 2),
            [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        assert!(zscore_standardize(&[1.0], 0).is_empty());
        assert_eq!(zscore_standardize(&[f32::INFINITY], 1), [0.0]);
    }

    #[test]
    fn fitting_sample_is_deterministic_and_spans_the_input() {
        let picked = fit_indices(100, 10, 4);
        assert_eq!(picked, fit_indices(100, 10, 4));
        assert_ne!(picked, fit_indices(100, 10, 5));
        for (i, j) in picked.into_iter().enumerate() {
            assert!((10 * i..10 * (i + 1)).contains(&j));
        }
    }
}
