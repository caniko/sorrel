//! HDBSCAN with excess-of-mass selection on Euclidean features.

use crate::clustering::{finite_rows, fit_indices, row, squared_distance, ClusterResult};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

// EOM alone can select shallow branches in uniform background. Require
// members to gain at least this much inverse reachability, on average,
// relative to the branch's birth density.
const MIN_RELATIVE_STABILITY: f64 = 0.2;

/// Density and fitting parameters for [`hdbscan`].
#[derive(Clone, Debug)]
pub struct HdbscanConfig {
    pub min_cluster_size: usize,
    /// Neighbor rank, excluding the point itself.
    pub min_samples: usize,
    pub max_fit_points: usize,
    pub seed: u64,
}

impl Default for HdbscanConfig {
    fn default() -> Self {
        Self {
            min_cluster_size: 25,
            min_samples: 10,
            max_fit_points: 4000,
            seed: 42,
        }
    }
}

/// Cluster complete finite rows. Non-finite rows and points outside selected
/// clusters are noise. The fit uses a scaled minimum cluster size, at least
/// two points. The full minimum applies after assigning the remaining rows.
///
/// The hierarchy is fitted to at most `max_fit_points` rows. The remaining
/// points can join a cluster via a fitted member within that cluster's
/// maximum core distance. Excess-of-mass selection excludes the root and
/// shallow branches that gain less than 20% mean inverse reachability
/// relative to birth. A sufficiently large identical cloud is one cluster.
pub fn hdbscan(data: &[f32], d: usize, cfg: &HdbscanConfig) -> ClusterResult {
    let rows = finite_rows(data, d);
    let mut labels = vec![-1; data.len().checked_div(d).unwrap_or(0)];
    let min_size = cfg.min_cluster_size.max(2);
    if rows.len() < min_size {
        return ClusterResult::from_labels(labels, 0, 1);
    }
    let first = row(data, d, rows[0]);
    if rows.iter().all(|&i| row(data, d, i) == first) {
        for i in rows {
            labels[i] = 0;
        }
        return ClusterResult::from_labels(labels, 1, 1);
    }

    let sample = fit_indices(rows.len(), cfg.max_fit_points, cfg.seed);
    let fit_n = sample.len();
    if fit_n < 2 {
        return ClusterResult::from_labels(labels, 0, 1);
    }
    let fit_min_size = (min_size as f64 * (fit_n as f64 / rows.len() as f64))
        .round()
        .clamp(2.0, fit_n as f64) as usize;
    let fit: Vec<_> = sample.iter().map(|&i| row(data, d, rows[i])).collect();
    let core = core_distances(&fit, cfg.min_samples.clamp(1, fit_n - 1));
    let mst = mutual_reachability_mst(&fit, &core);
    let hierarchy = hierarchy(fit.len(), mst);
    let clusters = condense(&hierarchy, fit_min_size);
    let selected = select_eom(&clusters, &hierarchy);
    let fitted_labels = label_selected(&hierarchy, &clusters, &selected, fit.len());

    for (&i, &label) in sample.iter().zip(&fitted_labels) {
        labels[rows[i]] = label;
    }
    if sample.len() < rows.len() && !selected.is_empty() {
        let mut radii = vec![0.0_f64; selected.len()];
        let mut points = Vec::new();
        for (i, &label) in fitted_labels.iter().enumerate().filter(|(_, l)| **l >= 0) {
            radii[label as usize] = radii[label as usize].max(core[i]);
            points.push(i);
        }
        let tree = CoreTree::new(&fit, &fitted_labels, &radii, &mut points);
        let mut next_fit = sample.into_iter().peekable();
        let query = rows.into_iter().enumerate().filter_map(|(i, original)| {
            if next_fit.peek() == Some(&i) {
                next_fit.next();
                None
            } else {
                Some(original)
            }
        });
        // Keep sampled noise labels as fitted. Only predict for unseen rows.
        let query: Vec<_> = query.collect();
        #[cfg(feature = "parallel")]
        let indices = query.par_iter().with_min_len(256);
        #[cfg(not(feature = "parallel"))]
        let indices = query.iter();
        let predicted: Vec<_> = indices.map(|&i| tree.predict(row(data, d, i))).collect();
        for (i, label) in query.into_iter().zip(predicted) {
            labels[i] = label;
        }
    }
    ClusterResult::from_labels(labels, selected.len(), min_size)
}

/// Distances are squared until conversion to lambda. Each worker reuses one
/// scratch row, so no dense distance matrix is needed.
fn core_distances(points: &[&[f32]], k: usize) -> Vec<f64> {
    let core = |i, scratch: &mut Vec<f64>| {
        scratch.clear();
        scratch.extend(
            points
                .iter()
                .enumerate()
                .filter(|&(j, _)| i != j)
                .map(|(_, p)| squared_distance(points[i], p)),
        );
        *scratch.select_nth_unstable_by(k - 1, f64::total_cmp).1
    };
    #[cfg(feature = "parallel")]
    {
        (0..points.len())
            .into_par_iter()
            .with_min_len(16)
            .map_init(
                || Vec::with_capacity(points.len() - 1),
                |scratch, i| core(i, scratch),
            )
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = Vec::with_capacity(points.len() - 1);
        (0..points.len()).map(|i| core(i, &mut scratch)).collect()
    }
}

struct Edge {
    a: usize,
    b: usize,
    distance_sq: f64,
}

/// Dense Prim, relaxing each complete-graph edge on demand. O(m²) time,
/// O(m) auxiliary storage.
fn mutual_reachability_mst(points: &[&[f32]], core: &[f64]) -> Vec<Edge> {
    let m = points.len();
    let mut mst = Vec::with_capacity(m - 1);
    let mut nearest = vec![f64::INFINITY; m];
    let mut parent = vec![0; m];
    let mut current = 0;
    nearest[current] = -1.0; // visited
    for _ in 1..m {
        let mut next = 0;
        let mut best = f64::INFINITY;
        for (j, bound) in nearest.iter_mut().enumerate() {
            if *bound < 0.0 {
                continue;
            }
            let distance = squared_distance(points[current], points[j])
                .max(core[current])
                .max(core[j]);
            if distance < *bound {
                *bound = distance;
                parent[j] = current;
            }
            if *bound < best {
                best = *bound;
                next = j;
            }
        }
        mst.push(Edge {
            a: parent[next],
            b: next,
            distance_sq: best,
        });
        nearest[next] = -1.0;
        current = next;
    }
    mst
}

struct Node {
    size: usize,
    distance_sq: f64,
    children: Option<[usize; 2]>,
}

fn hierarchy(m: usize, mut mst: Vec<Edge>) -> Vec<Node> {
    fn find(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }

    mst.sort_by(|a, b| a.distance_sq.total_cmp(&b.distance_sq));
    let mut parents: Vec<_> = (0..2 * m - 1).collect();
    let mut nodes: Vec<_> = (0..m)
        .map(|_| Node {
            size: 1,
            distance_sq: 0.0,
            children: None,
        })
        .collect();
    for edge in mst {
        let a = find(&mut parents, edge.a);
        let b = find(&mut parents, edge.b);
        let i = nodes.len();
        parents[a] = i;
        parents[b] = i;
        nodes.push(Node {
            size: nodes[a].size + nodes[b].size,
            distance_sq: edge.distance_sq,
            children: Some([a, b]),
        });
    }
    nodes
}

struct CondensedCluster {
    node: usize,
    parent: Option<usize>,
    birth: f64,
    stability: f64,
}

fn condense(nodes: &[Node], min_size: usize) -> Vec<CondensedCluster> {
    let root = nodes.len() - 1;
    let mut clusters = vec![CondensedCluster {
        node: root,
        parent: None,
        birth: 0.0,
        stability: 0.0,
    }];
    let mut pending = vec![(root, 0)];
    let mut plateau = Vec::new();
    let mut large = Vec::new();
    while let Some((i, cluster)) = pending.pop() {
        let node = &nodes[i];
        let distance = node.distance_sq;
        let lambda = 1.0 / distance.sqrt();
        plateau.extend(
            node.children
                .expect("only non-leaf nodes reach condensation"),
        );
        large.clear();
        // Equal-distance merges are simultaneous. Walk through the whole
        // plateau before deciding which branches meet the size threshold.
        while let Some(j) = plateau.pop() {
            let child = &nodes[j];
            if let Some(children) = child.children.filter(|_| child.distance_sq == distance) {
                plateau.extend(children);
            } else if child.size >= min_size {
                large.push(j);
            }
        }
        let exits = if let [j] = large[..] {
            pending.push((j, cluster));
            node.size - nodes[j].size
        } else {
            for &j in &large {
                let id = clusters.len();
                clusters.push(CondensedCluster {
                    node: j,
                    parent: Some(cluster),
                    birth: lambda,
                    stability: 0.0,
                });
                pending.push((j, id));
            }
            node.size
        };
        if exits > 0 {
            clusters[cluster].stability += exits as f64 * (lambda - clusters[cluster].birth);
        }
    }
    clusters
}

fn select_eom(clusters: &[CondensedCluster], nodes: &[Node]) -> Vec<usize> {
    let mut descendants = vec![0.0; clusters.len()];
    let mut chosen = vec![false; clusters.len()];
    for i in (1..clusters.len()).rev() {
        let cluster = &clusters[i];
        let min_stability =
            MIN_RELATIVE_STABILITY * cluster.birth * nodes[cluster.node].size as f64;
        chosen[i] = cluster.stability >= min_stability && cluster.stability >= descendants[i];
        let retained = if chosen[i] {
            cluster.stability
        } else {
            descendants[i]
        };
        descendants[cluster.parent.unwrap()] += retained;
    }
    let mut covered = vec![false; clusters.len()];
    let mut selected = Vec::new();
    for i in 1..clusters.len() {
        let ancestor_selected = covered[clusters[i].parent.unwrap()];
        if chosen[i] && !ancestor_selected {
            selected.push(i);
        }
        covered[i] = chosen[i] || ancestor_selected;
    }
    selected
}

fn label_selected(
    nodes: &[Node],
    clusters: &[CondensedCluster],
    selected: &[usize],
    n: usize,
) -> Vec<i32> {
    let mut labels = vec![-1; n];
    let mut pending = Vec::new();
    for (label, &i) in selected.iter().enumerate() {
        pending.push(clusters[i].node);
        while let Some(j) = pending.pop() {
            if let Some(children) = nodes[j].children {
                pending.extend(children);
            } else {
                labels[j] = label as i32;
            }
        }
    }
    labels
}

struct CoreTree<'a> {
    points: &'a [&'a [f32]],
    labels: &'a [i32],
    radii: &'a [f64],
    max_radius: f64,
    order: &'a [usize],
    axes: Vec<usize>,
}

impl<'a> CoreTree<'a> {
    fn new(
        points: &'a [&'a [f32]],
        labels: &'a [i32],
        radii: &'a [f64],
        order: &'a mut [usize],
    ) -> Self {
        let mut axes = vec![0; order.len()];
        Self::partition(points, order, &mut axes);
        let max_radius = radii.iter().copied().fold(0.0_f64, f64::max);
        Self {
            points,
            labels,
            radii,
            max_radius,
            order,
            axes,
        }
    }

    fn partition(points: &[&[f32]], order: &mut [usize], axes: &mut [usize]) {
        if order.len() <= 1 {
            return;
        }
        // Split along the largest extent so constant columns and thin clouds
        // don't cause unnecessary visits to both halves.
        let axis = (0..points[0].len())
            .map(|d| {
                let (low, high) =
                    order
                        .iter()
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &i| {
                            let x = points[i][d];
                            (low.min(x), high.max(x))
                        });
                (d, high as f64 - low as f64)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        let mid = order.len() / 2;
        let (left, _, right) = order.select_nth_unstable_by(mid, |&i, &j| {
            points[i][axis].total_cmp(&points[j][axis]).then(i.cmp(&j))
        });
        axes[mid] = axis;
        Self::partition(points, left, &mut axes[..mid]);
        Self::partition(points, right, &mut axes[mid + 1..]);
    }

    fn predict(&self, point: &[f32]) -> i32 {
        let mut best = (self.max_radius, usize::MAX);
        self.nearest(point, 0, self.order.len(), &mut best);
        self.labels.get(best.1).copied().unwrap_or(-1)
    }

    fn nearest(&self, point: &[f32], start: usize, end: usize, best: &mut (f64, usize)) {
        if start == end {
            return;
        }
        let mid = start + (end - start) / 2;
        let i = self.order[mid];
        let label = self.labels[i] as usize;
        let distance = squared_distance(point, self.points[i]);
        if distance <= self.radii[label] && (distance, i) < *best {
            *best = (distance, i);
        }
        let axis = self.axes[mid];
        let delta = point[axis] as f64 - self.points[i][axis] as f64;
        let (near, far) = if delta < 0.0 {
            ((start, mid), (mid + 1, end))
        } else {
            ((mid + 1, end), (start, mid))
        };
        self.nearest(point, near.0, near.1, best);
        if delta * delta <= best.0 {
            self.nearest(point, far.0, far.1, best);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_large_minimum_to_the_fit_sample() {
        let mut data = vec![0.0; 450];
        data.extend([10.0; 450]);
        data.extend((0..100).map(|i| 2.0 + i as f32 * 0.06));
        let result = hdbscan(
            &data,
            1,
            &HdbscanConfig {
                max_fit_points: 200,
                min_cluster_size: 250,
                ..HdbscanConfig::default()
            },
        );
        assert_eq!(result.n_clusters, 2);
        let left = result.labels[0];
        let right = result.labels[450];
        assert!(left >= 0 && right >= 0 && left != right);
        assert_eq!(result.labels[..450], [left; 450]);
        assert_eq!(result.labels[450..900], [right; 450]);
    }

    #[test]
    fn applies_the_full_minimum_after_prediction() {
        let cfg = HdbscanConfig {
            max_fit_points: 200,
            min_cluster_size: 250,
            ..HdbscanConfig::default()
        };
        let mut data = vec![0.0; 1000];
        // This small cluster is overrepresented in the fit: 80 of 200 rows.
        for i in fit_indices(data.len(), cfg.max_fit_points, cfg.seed)
            .into_iter()
            .take(80)
        {
            data[i] = 10.0;
        }
        let result = hdbscan(&data, 1, &cfg);
        assert_eq!(result.n_clusters, 1);
        assert_eq!(result.n_noise, 80);
    }
    use crate::clustering::tests::{normal_pair, uniform};

    #[test]
    fn recovers_clusters_in_seventy_five_percent_background() {
        let mut seed = 120;
        let mut data = Vec::new();
        for center in [-3.0, 3.0] {
            for _ in 0..180 {
                let (x, y) = normal_pair(&mut seed);
                data.extend([center + 0.12 * x, 0.12 * y]);
            }
        }
        for _ in 0..1080 {
            data.extend([
                16.0 * uniform(&mut seed) - 8.0,
                16.0 * uniform(&mut seed) - 8.0,
            ]);
        }
        data.extend([f32::INFINITY, 0.0]);
        for max_fit_points in [4000, 720] {
            let cfg = HdbscanConfig {
                max_fit_points,
                ..Default::default()
            };
            let result = hdbscan(&data, 2, &cfg);
            assert_eq!(result.n_clusters, 2, "{max_fit_points} fit points");
            let a = result.labels[0];
            let b = result.labels[180];
            assert!(a >= 0 && b >= 0 && a != b);
            assert!(result.labels[..180].iter().filter(|&&id| id == a).count() >= 170);
            assert!(
                result.labels[180..360]
                    .iter()
                    .filter(|&&id| id == b)
                    .count()
                    >= 170
            );
            assert!(
                result.labels[360..1440]
                    .iter()
                    .filter(|&&id| id == -1)
                    .count()
                    > 900
            );
            assert_eq!(result.labels[1440], -1);
            assert_eq!(result, hdbscan(&data, 2, &cfg));
        }
    }

    #[test]
    fn handles_small_and_duplicate_clouds() {
        let cfg = HdbscanConfig {
            min_cluster_size: 3,
            min_samples: 2,
            ..Default::default()
        };
        assert_eq!(hdbscan(&[], 2, &cfg), ClusterResult::default());
        assert_eq!(hdbscan(&[1.0], 0, &cfg), ClusterResult::default());
        assert_eq!(hdbscan(&[7.0, 0.0], 2, &cfg).labels, [-1]);
        assert_eq!(hdbscan(&[1.0; 8], 2, &cfg).labels, [0; 4]);
        let points = [0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, -100.0, f32::NAN];
        let result = hdbscan(&points, 1, &cfg);
        assert_eq!(result.labels, [0, 0, 0, 0, 1, 1, 1, -1, -1]);
    }

    #[test]
    fn prediction_respects_the_radius_of_each_fitted_cluster() {
        let points: [&[f32]; 3] = [&[0.0], &[3.0], &[5.0]];
        let labels = [0, 1, 2];
        let mut order = [0, 1, 2];
        let tree = CoreTree::new(&points, &labels, &[0.25, 4.0, 4.0], &mut order);
        assert_eq!(tree.predict(&[0.5]), 0);
        assert_eq!(tree.predict(&[1.0]), 1);
        assert_eq!(tree.predict(&[4.0]), 1); // Equal distance: earlier fit point.
        assert_eq!(tree.predict(&[7.01]), -1);
    }

    #[test]
    fn predicts_on_a_large_pool_with_the_default_fit_cap() {
        let mut seed = 164;
        let mut data = Vec::with_capacity(400_000);
        for i in 0..100_000 {
            if i % 8 < 2 {
                let center = if i % 8 == 0 { -2.0 } else { 2.0 };
                let (x, y) = normal_pair(&mut seed);
                let (z, w) = normal_pair(&mut seed);
                data.extend([center + 0.1 * x, 0.1 * y, 0.1 * z, 0.1 * w]);
            } else {
                data.extend((0..4).map(|_| 14.0 * uniform(&mut seed) - 7.0));
            }
        }
        let result = hdbscan(&data, 4, &HdbscanConfig::default());
        assert_eq!(result.n_clusters, 2);
        assert_eq!(result.labels.len(), 100_000);
        let (a, b) = (result.labels[0], result.labels[1]);
        assert!(a >= 0 && b >= 0 && a != b);
        let hits = |offset, label| {
            result
                .labels
                .iter()
                .skip(offset)
                .step_by(8)
                .filter(|&&id| id == label)
                .count()
        };
        assert!(hits(0, a) > 12_000 && hits(1, b) > 12_000);
        assert!(result.n_noise > 70_000);
    }
}
