//! Common median referencing.
//!
//! At each time step, subtract the median across the supplied channels from
//! every channel. For multi-shank probes, use [`GroupedCmr`] to reuse the
//! channel lists and median scratch across tiles or event footprints.

/// Subtract the per-time-step median from each sample. `samples` is laid out
/// time-major: `[t0_ch0, t0_ch1, ..., t0_chN-1, t1_ch0, ...]`.
///
/// # Examples
///
/// ```
/// use sorrel_compute::subtract_channel_median;
///
/// // 3 channels × 2 time steps. Median of [1,5,3] = 3, of [10,100,50] = 50.
/// let mut s = vec![1.0_f32, 5.0, 3.0, 10.0, 100.0, 50.0];
/// subtract_channel_median(&mut s, 3);
/// assert_eq!(s, vec![-2.0, 2.0, 0.0, -40.0, 50.0, 0.0]);
/// ```
pub fn subtract_channel_median(samples: &mut [f32], n_channels: usize) {
    subtract_channel_median_grouped(samples, n_channels, &[]);
}

/// Per-shank CMR: `groups[ch]` names the shank of channel `ch` and the median
/// is taken within each shank, so one shank's common-mode noise is never
/// pushed onto another. An empty `groups` (single-shank probe, or geometry
/// without shank ids) is the plain [`subtract_channel_median`].
///
/// Channels whose shank id is missing from `groups` (shorter slice) form
/// one extra group.
pub fn subtract_channel_median_grouped(samples: &mut [f32], n_channels: usize, groups: &[u32]) {
    if n_channels != 0 && !samples.is_empty() {
        GroupedCmr::new(n_channels, groups).subtract(samples);
    }
}

/// Reusable channel partition for referencing time-major tiles on CPU or GPU.
pub struct GroupedCmr {
    n_channels: usize,
    members: Vec<Vec<usize>>,
    row: Vec<f32>,
}

impl GroupedCmr {
    /// Group labels need not be dense or adjacent. Missing labels form one group.
    pub fn new<T: Eq>(n_channels: usize, groups: &[T]) -> Self {
        let mut members: Vec<Vec<usize>> = Vec::new();
        if !groups.is_empty() {
            for ch in 0..n_channels {
                let id = groups.get(ch);
                match members.iter_mut().find(|m| groups.get(m[0]) == id) {
                    Some(group) => group.push(ch),
                    None => members.push(vec![ch]),
                }
            }
        }
        Self {
            n_channels,
            members,
            row: Vec::new(),
        }
    }

    pub fn n_channels(&self) -> usize {
        self.n_channels
    }

    /// Channel indices per shank. An empty list means a single global median.
    pub fn members(&self) -> &[Vec<usize>] {
        &self.members
    }

    pub fn subtract(&mut self, samples: &mut [f32]) {
        let nc = self.n_channels;
        if nc == 0 || samples.is_empty() {
            return;
        }
        debug_assert_eq!(samples.len() % nc, 0);
        if self.members.len() <= 1 {
            self.row.resize(nc, 0.0);
            for chunk in samples.chunks_exact_mut(nc) {
                self.row.copy_from_slice(chunk);
                let median = median_in_place(&mut self.row);
                for v in chunk {
                    *v -= median;
                }
            }
            return;
        }
        for chunk in samples.chunks_exact_mut(nc) {
            for group in &self.members {
                self.row.clear();
                self.row.extend(group.iter().map(|&ch| chunk[ch]));
                let median = median_in_place(&mut self.row);
                for &ch in group {
                    chunk[ch] -= median;
                }
            }
        }
    }
}

/// Sum squared differences at full resolution, optionally appending the residual
/// to a display tile. Inputs must be in the same view: for CMR, reference the
/// signal and the *summed* model independently before subtraction.
pub fn trace_residual<M: Copy + Into<f64>>(
    signal: &[f32],
    model: &[M],
    mut output: Option<&mut Vec<f32>>,
) -> f64 {
    assert_eq!(signal.len(), model.len());
    let mut energy = 0.0;
    for (&y, &fit) in signal.iter().zip(model) {
        let r = f64::from(y) - fit.into();
        energy += r * r;
        if let Some(out) = &mut output {
            out.push(r as f32);
        }
    }
    energy
}

/// Exact median of a small slice via partial sort. We accept that the input
/// gets shuffled — callers pass a scratch buffer.
fn median_in_place(buf: &mut [f32]) -> f32 {
    debug_assert!(!buf.is_empty());
    let n = buf.len();
    // `select_nth_unstable_by(k)` lands the kth smallest at index k and
    // splits the slice into `(left = strictly_less, m, right = strictly_greater_or_equal)`.
    // For even n we average the two middle values: lower = max of the left
    // partition (after picking the upper middle at k = n/2).
    let mid = n / 2;
    let (left, m, _right) = buf.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
    if n % 2 == 1 {
        *m
    } else {
        let lower = left.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lower + *m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_shanks_reference_signal_and_total_before_subtraction() {
        let mut cmr = GroupedCmr::new(5, &[17, 3, 17, 3, 17]);
        let mut y = [1., 10., 5., 15., 9.];
        let mut fit = [0., 4., 8., 10., 7.];
        let mut difference = [1., 6., -3., 5., 2.];
        cmr.subtract(&mut y);
        cmr.subtract(&mut fit);
        cmr.subtract(&mut difference);
        assert_eq!(y, [-4., -2.5, 0., 2.5, 4.]);
        assert_eq!(fit, [-7., -3., 1., 3., 0.]);
        assert_eq!(difference, [0., 0.5, -4., -0.5, 1.]);

        let mut residual = Vec::new();
        let energy = trace_residual(&y, &fit, Some(&mut residual));
        assert_eq!(residual, [3., 0.5, -1., -0.5, 4.]);
        assert_eq!(energy, 26.5);
        assert_eq!(trace_residual(&y, &fit, None), energy);
    }

    #[test]
    fn grouped_cmr_zeroes_each_groups_row_median_and_empty_groups_is_ungrouped() {
        // 2 groups × 3 channels, one time step: group A = [1,5,3] (median 3),
        // group B = [10,100,50] (median 50). Interleaved so grouping matters.
        let groups = [0u32, 1, 0, 1, 0, 1];
        let mut s = vec![1.0_f32, 10.0, 5.0, 100.0, 3.0, 50.0];
        subtract_channel_median_grouped(&mut s, 6, &groups);
        assert_eq!(s, vec![-2.0, -40.0, 2.0, 50.0, 0.0, 0.0]);

        let mut a = vec![1.0_f32, 5.0, 3.0, 10.0, 100.0, 50.0];
        let mut b = a.clone();
        subtract_channel_median(&mut a, 3);
        subtract_channel_median_grouped(&mut b, 3, &[]);
        assert_eq!(a, b);
    }

    #[test]
    fn empty_input_is_a_noop() {
        let mut s: Vec<f32> = vec![];
        subtract_channel_median(&mut s, 4);
        assert!(s.is_empty());
    }

    #[test]
    fn zero_channels_is_a_noop() {
        let mut s = vec![1.0_f32, 2.0, 3.0];
        subtract_channel_median(&mut s, 0);
        assert_eq!(s, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn single_time_step_subtracts_median_from_each_channel() {
        let mut s = vec![1.0_f32, 5.0, 3.0]; // median = 3.0
        subtract_channel_median(&mut s, 3);
        assert_eq!(s, vec![-2.0, 2.0, 0.0]);
    }

    #[test]
    fn even_channel_count_uses_average_of_two_middles() {
        // [1, 2, 3, 4] -> median = 2.5
        let mut s = vec![1.0_f32, 2.0, 3.0, 4.0];
        subtract_channel_median(&mut s, 4);
        assert_eq!(s, vec![-1.5, -0.5, 0.5, 1.5]);
    }

    #[test]
    fn multi_time_step_works_per_row_independently() {
        // Two time steps, 3 channels:
        //   t=0: [1, 5, 3] -> median 3 -> [-2, 2, 0]
        //   t=1: [10, 100, 50] -> median 50 -> [-40, 50, 0]
        let mut s = vec![1.0_f32, 5.0, 3.0, 10.0, 100.0, 50.0];
        subtract_channel_median(&mut s, 3);
        assert_eq!(s, vec![-2.0, 2.0, 0.0, -40.0, 50.0, 0.0]);
    }

    #[test]
    fn constant_dc_signal_is_zeroed_per_channel() {
        // If every channel reads the same value at each time step, CMR
        // should fully zero them.
        let mut s = vec![7.0_f32; 3 * 16];
        subtract_channel_median(&mut s, 3);
        for v in s {
            assert_eq!(v, 0.0);
        }
    }

    /// Property: after CMR, each row's median is 0 (within rounding).
    #[test]
    fn after_cmr_each_row_has_zero_median() {
        let n_channels = 7;
        let n_samples = 100;
        let mut s: Vec<f32> = (0..n_channels * n_samples)
            .map(|i| ((i * 17) % 213) as f32 - 100.0)
            .collect();
        subtract_channel_median(&mut s, n_channels);
        for chunk in s.chunks_exact(n_channels) {
            let mut row = chunk.to_vec();
            row.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = row[row.len() / 2];
            // Odd n_channels -> exact zero. Use small epsilon for rounding.
            assert!(m.abs() < 1e-5, "row median = {m} after CMR, expected ~0",);
        }
    }

    /// Verify against an oracle that uses full sort.
    #[test]
    fn matches_oracle_via_full_sort() {
        let n_channels = 5;
        let _n_samples = 4;
        let mut s = vec![
            3.0_f32, 1.0, 4.0, 1.0, 5.0, // row 0; sorted: 1,1,3,4,5; median 3
            9.0, 2.0, 6.0, 5.0, 3.0, // row 1; sorted: 2,3,5,6,9; median 5
            5.0, 8.0, 9.0, 7.0, 9.0, // row 2; sorted: 5,7,8,9,9; median 8
            3.0, 2.0, 3.0, 8.0, 4.0,
        ]; // row 3; sorted: 2,3,3,4,8; median 3
        let expected = [
            0.0, -2.0, 1.0, -2.0, 2.0, 4.0, -3.0, 1.0, 0.0, -2.0, -3.0, 0.0, 1.0, -1.0, 1.0, 0.0,
            -1.0, 0.0, 5.0, 1.0,
        ];
        subtract_channel_median(&mut s, n_channels);
        for (i, (got, want)) in s.iter().zip(expected.iter()).enumerate() {
            assert!((got - want).abs() < 1e-6, "i={i}: got {got}, want {want}",);
        }
    }

    /// CMR doesn't reorder samples within a row (median is centring only).
    #[test]
    fn preserves_row_signature_under_constant_offset() {
        let n_channels = 4;
        let mut s = vec![1.0_f32, 2.0, 3.0, 4.0]; // baseline
        let mut s2 = vec![101.0_f32, 102.0, 103.0, 104.0]; // shift by 100
        subtract_channel_median(&mut s, n_channels);
        subtract_channel_median(&mut s2, n_channels);
        for (a, b) in s.iter().zip(s2.iter()) {
            assert!((a - b).abs() < 1e-6, "row signature changed under DC shift");
        }
    }
}
