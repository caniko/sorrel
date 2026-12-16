//! Iterative clustering by testing the unimodality of pairwise projections.
//!
//! The one-dimensional test follows the adaptive-spacing approach of
//! Magland and Barnett, "Unimodal clustering using isotonic regression" (2016).

use crate::clustering::{finite_rows, row, ClusterResult};
use crate::kmeans::kmeans_seeded;
use crate::linalg::{covariance_with_mean, row_mean, Cholesky, Sym};

/// Initialization and convergence parameters for [`isosplit`].
#[derive(Clone, Debug)]
pub struct IsoSplitConfig {
    pub k_init: usize,
    pub min_cluster_size: usize,
    pub isocut_threshold: f32,
    /// Maximum number of pair comparisons.
    pub max_iterations: usize,
    pub seed: u64,
}

impl Default for IsoSplitConfig {
    fn default() -> Self {
        Self {
            k_init: 20,
            min_cluster_size: 20,
            isocut_threshold: 1.5,
            max_iterations: 500,
            seed: 42,
        }
    }
}

struct Parcel {
    members: Vec<usize>,
    center: Vec<f64>,
    covariance: Sym,
}

impl Parcel {
    fn new(members: Vec<usize>, data: &[f64], d: usize) -> Self {
        let values: Vec<_> = members
            .iter()
            .flat_map(|&i| row(data, d, i))
            .copied()
            .collect();
        let center = row_mean(&values, members.len(), d);
        let covariance = covariance_with_mean(&values, members.len(), &center);
        Self {
            members,
            center,
            covariance,
        }
    }
}

/// Parcel complete finite rows with seeded k-means, then repeatedly merge or
/// refine nearby parcels. Non-finite rows and undersized final parcels are
/// noise. If there are too few finite rows for even one full cluster, keep
/// those finite rows together.
pub fn isosplit(data: &[f32], d: usize, cfg: &IsoSplitConfig) -> ClusterResult {
    let rows = finite_rows(data, d);
    let mut labels = vec![-1; data.len().checked_div(d).unwrap_or(0)];
    let min_size = cfg.min_cluster_size.max(1);
    let k = cfg.k_init.min(rows.len() / min_size.max(5));
    if k <= 1 {
        for i in rows {
            labels[i] = 0;
        }
        return ClusterResult::from_labels(labels, 1, 1);
    }

    // A uniform change of origin and scale preserves geometry and keeps
    // k-means' f32 squared distances safe even for extreme finite inputs.
    let origin = row(data, d, rows[0]);
    let mut values: Vec<_> = rows
        .iter()
        .flat_map(|&i| {
            row(data, d, i)
                .iter()
                .zip(origin)
                .map(|(&x, &o)| x as f64 - o as f64)
        })
        .collect();
    let scale = values.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        for i in rows {
            labels[i] = 0;
        }
        return ClusterResult::from_labels(labels, 1, 1);
    }
    values.iter_mut().for_each(|x| *x /= scale);
    let feature_rows = whiten_for_parcels(&values, d);
    let km = kmeans_seeded(&feature_rows, d, k, 30, cfg.seed);
    let mut members = vec![Vec::new(); k];
    for (i, label) in km.labels.into_iter().enumerate() {
        members[label as usize].push(i);
    }
    let mut parcels: Vec<Option<Parcel>> = members
        .into_iter()
        .map(|m| (!m.is_empty()).then(|| Parcel::new(m, &values, d)))
        .collect();
    let mut tested = vec![vec![false; k]; k];
    for _ in 0..cfg.max_iterations {
        let Some((a, b)) = closest_untested(&parcels, &tested) else {
            break;
        };
        let first = parcels[a].as_ref().unwrap();
        let second = parcels[b].as_ref().unwrap();
        let projected = project_pair(first, second, &values, d);
        let mut sorted = projected.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let (score, cut) = isocut_sorted(&sorted);
        let merge = score < cfg.isocut_threshold as f64;
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for (&i, x) in first.members.iter().chain(&second.members).zip(projected) {
            if merge || x < cut {
                left.push(i);
            } else {
                right.push(i);
            }
        }

        if merge {
            parcels[a] = Some(Parcel::new(left, &values, d));
            parcels[b] = None;
            invalidate(&mut tested, a);
        } else if left.len() >= min_size
            && right.len() >= min_size
            && (left != first.members || right != second.members)
        {
            parcels[a] = Some(Parcel::new(left, &values, d));
            parcels[b] = Some(Parcel::new(right, &values, d));
            invalidate(&mut tested, a);
            invalidate(&mut tested, b);
        }
        // A retained cut stays tested until another comparison changes one
        // of its parcels. This also prevents repeated two-parcel recutting.
        tested[a][b] = true;
    }
    for (j, parcel) in parcels.into_iter().enumerate() {
        if let Some(parcel) = parcel {
            for i in parcel.members {
                labels[rows[i]] = j as i32;
            }
        }
    }
    ClusterResult::from_labels(labels, k, min_size)
}

fn whiten_for_parcels(values: &[f64], d: usize) -> Vec<f32> {
    let n = values.len() / d;
    let mean = row_mean(values, n, d);
    let mut covariance = covariance_with_mean(values, n, &mean);
    let trace: f64 = (0..d).map(|i| covariance.get(i, i)).sum();
    covariance.ridge(1e-4 * trace / d as f64);
    let Some(factor) = Cholesky::factor(&covariance) else {
        return values.iter().map(|&x| x as f32).collect();
    };
    // Whiten only the initial k-means metric so elongated modes can seed
    // distinct parcels. Pair distances and LDA still use the input geometry.
    let mut result = Vec::with_capacity(values.len());
    let mut scratch = vec![0.0; d];
    for row in values.chunks_exact(d) {
        for ((value, x), mu) in scratch.iter_mut().zip(row).zip(&mean) {
            *value = x - mu;
        }
        factor.whiten(&mut scratch);
        result.extend(scratch.iter().map(|&x| x as f32));
    }
    result
}

fn closest_untested(parcels: &[Option<Parcel>], tested: &[Vec<bool>]) -> Option<(usize, usize)> {
    let mut closest = None;
    let mut best = f64::INFINITY;
    for (i, a) in parcels
        .iter()
        .enumerate()
        .filter_map(|(i, a)| Some((i, a.as_ref()?)))
    {
        for (j, b) in parcels.iter().enumerate().skip(i + 1) {
            if tested[i][j] {
                continue;
            }
            if let Some(b) = b {
                let distance: f64 = a
                    .center
                    .iter()
                    .zip(&b.center)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum();
                if distance < best {
                    best = distance;
                    closest = Some((i, j));
                }
            }
        }
    }
    closest
}

fn invalidate(tested: &mut [Vec<bool>], i: usize) {
    tested[i].fill(false);
    for row in &mut tested[..i] {
        row[i] = false;
    }
}

fn project_pair(a: &Parcel, b: &Parcel, data: &[f64], d: usize) -> Vec<f64> {
    let mut direction: Vec<_> = a.center.iter().zip(&b.center).map(|(x, y)| y - x).collect();
    let mut covariance = a.covariance.clone();
    covariance
        .data
        .iter_mut()
        .zip(&b.covariance.data)
        .for_each(|(x, y)| *x += y);
    let trace: f64 = (0..d).map(|i| covariance.get(i, i)).sum();
    covariance.ridge((1e-6 * trace / d as f64).max(1e-12));
    if let Some(factor) = Cholesky::factor(&covariance) {
        factor.solve(&mut direction);
    }
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        direction.iter_mut().for_each(|x| *x /= norm);
    }
    a.members
        .iter()
        .chain(&b.members)
        .map(|&i| {
            row(data, d, i)
                .iter()
                .zip(&direction)
                .map(|(x, v)| x * v)
                .sum()
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Block {
    len: usize,
    weight: f64,
    mean: f64,
}

/// Pool adjacent violators, returning the increase in weighted squared
/// residual from the merges. The input values are in increasing-fit order.
fn pool(blocks: &mut Vec<Block>, value: f64, weight: f64) -> f64 {
    let mut block = Block {
        len: 1,
        weight,
        mean: value,
    };
    let mut loss = 0.0;
    while let Some(left) = blocks.last().copied().filter(|l| l.mean > block.mean) {
        blocks.pop();
        let delta = block.mean - left.mean;
        let total = block.weight + left.weight;
        loss += delta * delta * left.weight * block.weight / total;
        block = Block {
            len: left.len + block.len,
            weight: total,
            mean: left.mean + delta * block.weight / total,
        };
    }
    blocks.push(block);
    loss
}

fn unimodal_fit(values: &[f64], weights: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut blocks = Vec::new();
    let mut prefix = vec![0.0; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + pool(&mut blocks, values[i], weights[i]);
    }
    blocks.clear();
    let (mut best, mut cut) = (prefix[n], n);
    let mut suffix = 0.0;
    for i in (0..n).rev() {
        suffix += pool(&mut blocks, values[i], weights[i]);
        if prefix[i] + suffix < best {
            best = prefix[i] + suffix;
            cut = i;
        }
    }
    // The independently increasing and decreasing pieces meet at the
    // mode: the higher of their two boundary values.
    let mut fit = vec![0.0; n];
    for (start, end, reverse) in [(0, cut, false), (cut, n, true)] {
        blocks.clear();
        for j in start..end {
            let i = if reverse { start + end - 1 - j } else { j };
            pool(&mut blocks, values[i], weights[i]);
        }
        let mut offset = start;
        for j in 0..blocks.len() {
            let block = blocks[if reverse { blocks.len() - 1 - j } else { j }];
            fit[offset..offset + block.len].fill(block.mean);
            offset += block.len;
        }
    }
    fit
}

/// Return the scaled dip score and candidate cut for sorted 1-D samples.
/// Empty or invalid input yields `(0, 0)`.
pub fn isocut(sorted_samples: &[f32]) -> (f32, f32) {
    if sorted_samples.iter().any(|x| !x.is_finite())
        || sorted_samples.windows(2).any(|p| p[0] > p[1])
    {
        return (0.0, 0.0);
    }
    let values: Vec<_> = sorted_samples.iter().map(|&x| x as f64).collect();
    let (score, cut) = isocut_sorted(&values);
    (score as f32, cut as f32)
}

fn isocut_sorted(samples: &[f64]) -> (f64, f64) {
    let Some((&last, _)) = samples.split_last() else {
        return (0.0, 0.0);
    };
    let range = last - samples[0];
    if range == 0.0 || samples.len() < 3 {
        return (0.0, (samples[0] + last) / 2.0);
    }

    // Smaller quantile spacings in the tails, larger ones in the center.
    let n = samples.len() - 1;
    let bins = (samples.len() as f64 / 2.0).sqrt().ceil() as usize;
    let increments: Vec<_> = (1..=bins).map(|i| i.min(bins + 1 - i)).collect();
    let total: usize = increments.iter().sum();
    let mut ranks = vec![0];
    let mut running = 0;
    for step in increments {
        running += step;
        ranks.push(((running as u128 * n as u128) / total as u128) as usize);
    }
    let counts: Vec<_> = ranks.windows(2).map(|r| (r[1] - r[0]) as f64).collect();
    let widths: Vec<_> = ranks
        .windows(2)
        .map(|r| ((samples[r[1]] - samples[r[0]]) / range).max(1e-9))
        .collect();
    let densities: Vec<_> = counts.iter().zip(&widths).map(|(n, w)| n / w).collect();
    let fitted = unimodal_fit(&densities, &counts);
    let fitted_counts: Vec<_> = fitted.iter().zip(&widths).map(|(f, w)| f * w).collect();
    let peak = fitted
        .iter()
        .enumerate()
        .rev()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let (left_score, left_len) = tail_dip(&counts[..=peak], &fitted_counts[..=peak], false);
    let (right_score, right_len) = tail_dip(&counts[peak..], &fitted_counts[peak..], true);
    let (score, start, end) = if left_score > right_score {
        (left_score, 0, left_len)
    } else {
        (right_score, bins - right_len, bins)
    };

    // Fit a valley to the density residual on the side where unimodality
    // fit worst. Negating the residual turns the valley into a mode.
    let negative_residual: Vec<_> = (start..end).map(|i| fitted[i] - densities[i]).collect();
    let valley = unimodal_fit(&negative_residual, &widths[start..end]);
    let max = valley.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut cut, mut gap) = ((samples[0] + last) / 2.0, -1.0);
    for (i, _) in valley.iter().enumerate().filter(|(_, x)| **x == max) {
        let interval = &samples[ranks[start + i]..=ranks[start + i + 1]];
        for pair in interval.windows(2) {
            let width = pair[1] - pair[0];
            if width > gap {
                gap = width;
                cut = pair[0] + width / 2.0;
            }
        }
    }
    (score, cut)
}

fn tail_dip(observed: &[f64], fitted: &[f64], reverse: bool) -> (f64, usize) {
    let mut len = observed.len();
    let mut best = (0.0, len);
    loop {
        let start = if reverse { observed.len() - len } else { 0 };
        let observed = &observed[start..start + len];
        let fitted = &fitted[start..start + len];
        let total: f64 = observed.iter().sum();
        let fitted_total: f64 = fitted.iter().sum();
        let mut delta = 0.0;
        let mut ks = 0.0_f64;
        for (&x, &y) in observed.iter().zip(fitted) {
            delta += x / total - y / fitted_total;
            ks = ks.max(delta.abs());
        }
        let score = ks * ((total + fitted_total) / 2.0).sqrt();
        if score > best.0 {
            best = (score, len);
        }
        len /= 2;
        if len < 4 {
            return best;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustering::tests::normal_pair;

    #[test]
    fn merges_parcels_of_a_unimodal_gaussian() {
        for mut seed in [42, 91, 1994] {
            let data: Vec<_> = (0..1200)
                .flat_map(|_| {
                    let (x, y) = normal_pair(&mut seed);
                    [x + 0.2 * y, 0.4 * y]
                })
                .collect();
            let result = isosplit(&data, 2, &IsoSplitConfig::default());
            assert_eq!(result.n_clusters, 1);
            assert_eq!(result.n_noise, 0);
        }
    }

    #[test]
    fn recovers_three_separated_blobs() {
        let mut seed = 25;
        let mut data = Vec::new();
        for (i, center) in [[-6.0, 0.0], [1.0, 6.0], [4.0, -5.0]]
            .into_iter()
            .enumerate()
        {
            for _ in 0..(200 + i * 40) {
                let (x, y) = normal_pair(&mut seed);
                data.extend([center[0] + 0.5 * x, center[1] + 0.5 * y]);
            }
        }
        let cfg = IsoSplitConfig::default();
        let result = isosplit(&data, 2, &cfg);
        assert_eq!((result.n_clusters, result.n_noise), (3, 0));
        assert_eq!(
            result.labels,
            [vec![2; 200], vec![1; 240], vec![0; 280]].concat()
        );
        assert_eq!(result, isosplit(&data, 2, &cfg));
    }

    #[test]
    fn separates_parallel_elongated_clusters() {
        let mut seed = 981;
        let mut data = Vec::new();
        for offset in [-1.0, 1.0] {
            for _ in 0..450 {
                let (x, y) = normal_pair(&mut seed);
                let long = 3.0 * x;
                let short = 0.13 * y + offset;
                data.extend([long + short, long - short]);
            }
        }
        let result = isosplit(&data, 2, &IsoSplitConfig::default());
        assert_eq!((result.n_clusters, result.n_noise), (2, 0));
        assert_eq!(result.labels, [vec![0; 450], vec![1; 450]].concat());
    }

    #[test]
    fn isocut_finds_the_gap_between_modes_with_ties() {
        let data = [vec![-3.0; 100], vec![4.0; 100]].concat();
        let (dip, cut) = isocut(&data);
        assert!(dip > 1.5, "{dip}");
        assert!(cut > -3.0 && cut < 4.0, "{cut}");
        assert_eq!(isocut(&[2.0; 3]), (0.0, 2.0));
    }

    #[test]
    fn handles_small_constant_and_nonfinite_data() {
        let cfg = IsoSplitConfig::default();
        assert_eq!(isosplit(&[], 2, &cfg), ClusterResult::default());
        assert_eq!(isosplit(&[1.0], 0, &cfg), ClusterResult::default());
        assert_eq!(isosplit(&[1.0, 2.0], 2, &cfg).labels, [0]);
        assert_eq!(isosplit(&[8.0; 100], 1, &cfg).labels, [0; 100]);
        assert_eq!(
            isosplit(&[0.0, f32::NAN, 1.0, f32::INFINITY], 1, &cfg).labels,
            [0, -1, 0, -1]
        );
    }

    #[test]
    fn undersized_parcels_are_noise_when_a_full_cluster_exists() {
        let data = [vec![0.0; 60], vec![5.0; 12]].concat();
        let result = isosplit(&data, 1, &IsoSplitConfig::default());
        assert_eq!(result.labels, [vec![0; 60], vec![-1; 12]].concat());
        assert_eq!((result.n_clusters, result.n_noise), (1, 12));
    }
}
