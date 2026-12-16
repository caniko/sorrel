//! Segment-local time indexing and numerical kernels. No recording-wide render buffer.

use std::ops::Range;

pub(super) struct Timeline<'a> {
    pub segments: &'a [u32],
    pub samples: &'a [i64],
}

impl Timeline<'_> {
    /// A time cut never divides a tie, so this range also indexes global spike rows.
    pub fn rows(&self, segment: u32, ticks: Range<u64>) -> Range<usize> {
        let lo = self.segments.partition_point(|&s| s < segment);
        let n = self.segments[lo..].partition_point(|&s| s == segment);
        let times = &self.samples[lo..lo + n];
        let bound = |tick| lo + times.partition_point(|&t| (t as u64) < tick);
        bound(ticks.start)..bound(ticks.end)
    }

    /// ClusterIndex merges by (global tick, cluster, local order), not event ID.
    /// Most bundles need no permutation; only sort runs with a unit inversion.
    pub fn spike_order(&self, units: &[i32]) -> Vec<u32> {
        let mut order = Vec::new();
        let mut start = 0;
        for end in 1..=units.len() {
            if end < units.len()
                && self.samples[start] == self.samples[end]
                && self.segments[start] == self.segments[end]
            {
                continue;
            }
            if end - start > 1 && !units[start..end].is_sorted() {
                if order.is_empty() {
                    order.extend(0..units.len() as u32);
                }
                order[start..end].sort_unstable_by_key(|&i| (units[i as usize], i));
            }
            start = end;
        }
        order
    }
}

#[derive(Clone, Copy)]
pub(super) struct Spline {
    pub pre: usize,
    pub post: usize,
    pub channels: usize,
}

impl Spline {
    /// Knot support [center - pre - 2, center + post + 2) must overlap [start, stop).
    pub fn centers(self, start: u64, stop: u64) -> Range<u64> {
        start.saturating_sub(self.post as u64 + 1)..stop + self.pre as u64 + 2
    }

    pub fn support(self, center: u64) -> Range<u64> {
        center.saturating_sub(self.pre as u64 + 2)..center + self.post as u64 + 2
    }

    /// Coefficients and output are time-major. Promote before multiply and accumulate
    /// in knot order. Only five weights depend on the fit, not on knot or channel.
    pub fn add(
        self,
        out: &mut [f64],
        start: u64,
        coefficients: &[f32],
        center: u64,
        offset: f64,
        amplitude: f64,
    ) {
        let weights = [-2., -1., 0., 1., 2.].map(|j| amplitude * cubic(j - offset));
        let first = center as i64 - start as i64 - self.pre as i64 - 2;
        let n = out.len() / self.channels;
        for (k, knot) in coefficients.chunks_exact(self.channels).enumerate() {
            for (j, weight) in weights.iter().copied().enumerate() {
                let t = (first + k as i64 + j as i64) as usize;
                if t >= n || weight == 0.0 {
                    continue;
                }
                let row = &mut out[t * self.channels..(t + 1) * self.channels];
                for (value, &coefficient) in row.iter_mut().zip(knot) {
                    *value += f64::from(coefficient) * weight;
                }
            }
        }
    }
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        (4.0 + x * x * (3.0 * x - 6.0)) / 6.0
    } else {
        (2.0 - x).max(0.0).powi(3) / 6.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_rows_keep_local_order_and_do_not_mix_segments() {
        let times = Timeline {
            segments: &[0, 0, 0, 0, 1, 1, 1],
            samples: &[4, 4, 4, 5, 5, 5, 6],
        };
        assert_eq!(times.rows(0, 4..5), 0..3);
        assert_eq!(times.rows(1, 4..6), 4..6);
        assert_eq!(times.rows(1, 5..5), 4..4);
        assert_eq!(times.rows(2, 0..10), 7..7);
        assert_eq!(
            times.spike_order(&[2, 1, 1, 3, 1, 0, 2]),
            [1, 2, 0, 3, 5, 4, 6]
        );
        assert!(times.spike_order(&[1, 1, 2, 3, 0, 1, 2]).is_empty());
    }

    #[test]
    fn fractional_halo_at_both_ends_of_asymmetric_template() {
        let spline = Spline {
            pre: 1,
            post: 3,
            channels: 2,
        };
        let knots = [6., -12., 0., 0., 0., 0., 12., -6.];
        assert_eq!(spline.support(3), 0..8);
        assert_eq!(spline.centers(7, 8), 3..11);
        let mut first = [0.; 2];
        let mut last = [0.; 2];
        spline.add(&mut first, 0, &knots, 3, -0.5, 2.0);
        spline.add(&mut last, 7, &knots, 3, 0.5, 2.0);
        assert_eq!(first, [0.25, -0.5]);
        assert_eq!(last, [0.5, -0.25]);
    }

    #[test]
    fn zero_shift_is_not_nodal_and_overlaps_accumulate_at_the_edge() {
        let spline = Spline {
            pre: 1,
            post: 2,
            channels: 1,
        };
        let mut out = [0.; 3];
        spline.add(&mut out, 0, &[0., 6., 0.], 1, 0., 1.);
        assert_eq!(out, [1., 4., 1.]);
        spline.add(&mut out, 0, &[0., 6., 0.], 0, 0., 2.);
        assert_eq!(out, [9., 6., 1.]);
        spline.add(&mut out, 0, &[0., 6., 0.], 2, 0., 0.5);
        assert_eq!(out, [9., 6.5, 3.]);
    }
}
