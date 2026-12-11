//! Global spike-event correspondence for a half-open local rerun core.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RerunDetection {
    pub rerun_unit: u32,
    pub session_frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CuratedSpikeEvent {
    pub global_row: u32,
    pub cluster: u32,
    pub session_frame: u64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RerunMatchConfig {
    pub tolerance_samples: u64,
    pub contested_tie_margin_samples: u64,
    pub estimate_constant_lag: bool,
    /// A small search bound, capped at 128 samples in either direction.
    pub max_global_lag_samples: u32,
    pub chance_shift_trials: usize,
    /// Minimum circular distance from the unshifted train, in either direction.
    pub min_shift_samples: u64,
}

impl Default for RerunMatchConfig {
    fn default() -> Self {
        // Sample-based defaults correspond to 0.4 ms and 50 ms at 30 kHz.
        Self {
            tolerance_samples: 12,
            contested_tie_margin_samples: 1,
            estimate_constant_lag: false,
            max_global_lag_samples: 12,
            chance_shift_trials: 64,
            min_shift_samples: 1500,
        }
    }
}

impl RerunMatchConfig {
    /// Scale the 30 kHz timing defaults to a positive, finite recording sample rate.
    pub fn for_sample_rate(sample_rate_hz: f64) -> Self {
        let defaults = Self::default();
        let scale = sample_rate_hz / 30_000.0;
        let samples = |at_30_khz| (at_30_khz as f64 * scale).round() as u64;
        Self {
            tolerance_samples: samples(defaults.tolerance_samples).max(1),
            contested_tie_margin_samples: samples(defaults.contested_tie_margin_samples),
            min_shift_samples: samples(defaults.min_shift_samples),
            ..defaults
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RerunCoreWindow {
    pub core_start: u64,
    pub core_end: u64,
}

impl RerunCoreWindow {
    pub fn contains(self, frame: u64) -> bool {
        (self.core_start..self.core_end).contains(&frame)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CellCorrespondence {
    pub rerun_unit: u32,
    pub curated_cluster: u32,
    pub matched_count: usize,
    pub rerun_fraction: f64,
    pub curated_fraction: f64,
    pub expected_chance_matches: f64,
    pub chance_p95_matches: f64,
    pub matched_global_rows: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ContestedEvent {
    pub rerun_unit: u32,
    /// Original session frame, before any global lag correction.
    pub rerun_frame: u64,
    /// (global row, cluster, session frame)
    pub competing_curated: Vec<(u32, u32, u64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RerunUnitSummary {
    pub rerun_unit: u32,
    pub total_core_detections: usize,
    pub matched_detections: usize,
    pub contested_detections: usize,
    pub unmatched_detections: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CuratedUnitSummary {
    pub curated_cluster: u32,
    pub total_core_spikes: usize,
    pub matched_spikes: usize,
    pub contested_spikes: usize,
    pub unmatched_spikes: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RerunCorrespondenceMatrix {
    pub cells: Vec<CellCorrespondence>,
    pub rerun_units: Vec<RerunUnitSummary>,
    pub curated_units: Vec<CuratedUnitSummary>,
    pub contested: Vec<ContestedEvent>,
    /// Samples added to each rerun timestamp before matching.
    pub applied_global_lag: i64,
    pub core: RerunCoreWindow,
    /// Zero when disabled or when no eligible shift exists. In that case the
    /// numerical chance fields are zero, not evidence of a zero chance rate.
    pub chance_shift_trials: usize,
}

#[derive(Clone, Copy)]
struct Point {
    frame: i128,
    index: usize,
}

#[derive(Default)]
struct Assignment {
    pairs: Vec<(usize, usize, u64)>,
    contested_rerun: Vec<bool>,
    contested_curated: Vec<bool>,
    competitions: Vec<(usize, usize)>,
}

fn near(points: &[Point], frame: i128, radius: u64) -> &[Point] {
    let radius = i128::from(radius);
    let lo = points.partition_point(|p| p.frame < frame - radius);
    let hi = lo + points[lo..].partition_point(|p| p.frame <= frame + radius);
    &points[lo..hi]
}

/// The nearest event is one of the two neighbors at the insertion point.
fn near_ties<'a>(points: &'a [Point], frame: i128, config: &RerunMatchConfig) -> &'a [Point] {
    let i = points.partition_point(|p| p.frame < frame);
    let Some(distance) = points
        .get(i)
        .into_iter()
        .chain(i.checked_sub(1).and_then(|j| points.get(j)))
        .map(|p| p.frame.abs_diff(frame))
        .min()
    else {
        return &[];
    };
    if distance > u128::from(config.tolerance_samples) {
        return &[];
    }
    let radius = (distance + u128::from(config.contested_tie_margin_samples))
        .min(u128::from(config.tolerance_samples)) as u64;
    near(points, frame, radius)
}

fn assign(
    rerun: &[Point],
    curated: &[Point],
    core: RerunCoreWindow,
    config: &RerunMatchConfig,
    lag: i64,
    report_competitions: bool,
    cancel: &AtomicBool,
) -> Option<Assignment> {
    let cancelled = |i: usize| i & 1023 == 0 && cancel.load(Ordering::Relaxed);
    if cancelled(0) {
        return None;
    }
    let n_rerun = rerun.len();
    let lag = i128::from(lag);
    let lo = rerun.partition_point(|p| p.frame + lag < i128::from(core.core_start));
    let hi = rerun.partition_point(|p| p.frame + lag < i128::from(core.core_end));
    let rerun = &rerun[lo..hi];
    let mut out = Assignment {
        contested_rerun: vec![false; n_rerun],
        contested_curated: vec![false; curated.len()],
        ..Assignment::default()
    };
    let mut contest = |r: usize, c: usize| {
        out.contested_rerun[r] = true;
        out.contested_curated[c] = true;
        if report_competitions {
            out.competitions.push((r, c));
        }
    };
    for (i, r) in rerun.iter().enumerate() {
        if cancelled(i) {
            return None;
        }
        let ties = near_ties(curated, r.frame + lag, config);
        if ties.len() > 1 {
            for (j, c) in ties.iter().enumerate() {
                if cancelled(j) {
                    return None;
                }
                contest(r.index, c.index);
            }
        }
    }
    for (i, c) in curated.iter().enumerate() {
        if cancelled(i) {
            return None;
        }
        let ties = near_ties(rerun, c.frame - lag, config);
        if ties.len() > 1 {
            for (j, r) in ties.iter().enumerate() {
                if cancelled(j) {
                    return None;
                }
                contest(r.index, c.index);
            }
        }
    }

    // One edge queue across all units. Earliest canonical indices break ties
    // between disjoint edges; a near tie sharing an endpoint already abstained.
    let mut clean_curated = Vec::new();
    for (i, c) in curated.iter().enumerate() {
        if cancelled(i) {
            return None;
        }
        if !out.contested_curated[c.index] {
            clean_curated.push(*c);
        }
    }
    let mut edges = Vec::new();
    for (i, r) in rerun.iter().enumerate() {
        if cancelled(i) {
            return None;
        }
        if out.contested_rerun[r.index] {
            continue;
        }
        let frame = r.frame + lag;
        for (j, c) in near(&clean_curated, frame, config.tolerance_samples)
            .iter()
            .enumerate()
        {
            if cancelled(j) {
                return None;
            }
            edges.push((c.frame.abs_diff(frame) as u64, r.index, c.index));
        }
    }
    edges.sort_unstable();
    if cancelled(0) {
        return None;
    }
    let mut used_rerun = vec![false; n_rerun];
    let mut used_curated = vec![false; curated.len()];
    for (i, (distance, r, c)) in edges.into_iter().enumerate() {
        if cancelled(i) {
            return None;
        }
        if !used_rerun[r] && !used_curated[c] {
            used_rerun[r] = true;
            used_curated[c] = true;
            out.pairs.push((r, c, distance));
        }
    }
    Some(out)
}

/// Score exclusive matches using a single global ascending-distance greedy pass
/// after removing symmetric near ties. Cells are sparse: only nonzero observed
/// cells are returned. Both denominators include contested and unmatched events.
/// Duplicate curated global rows are counted once. Output is independent of
/// input order. The chance null shifts all rerun trains together to preserve
/// individual rates, interspike intervals, and dependencies between rerun units.
pub fn match_rerun_to_curated(
    detections: &[RerunDetection],
    curated: &[CuratedSpikeEvent],
    core: RerunCoreWindow,
    config: &RerunMatchConfig,
) -> RerunCorrespondenceMatrix {
    match_rerun_to_curated_cancellable(detections, curated, core, config, &AtomicBool::new(false))
        .expect("cancellation is disabled")
}

/// Compute correspondence, returning `None` if cancelled.
pub fn match_rerun_to_curated_cancellable(
    detections: &[RerunDetection],
    curated: &[CuratedSpikeEvent],
    core: RerunCoreWindow,
    config: &RerunMatchConfig,
    cancel: &AtomicBool,
) -> Option<RerunCorrespondenceMatrix> {
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let mut detections: Vec<_> = detections
        .iter()
        .filter(|d| core.contains(d.session_frame))
        .collect();
    detections.sort_unstable_by_key(|d| (d.session_frame, d.rerun_unit));
    let mut curated: Vec<_> = curated
        .iter()
        .filter(|c| core.contains(c.session_frame))
        .collect();
    curated.sort_unstable_by_key(|c| (c.session_frame, c.cluster, c.global_row));
    let mut seen = BTreeSet::new();
    curated.retain(|c| seen.insert(c.global_row));
    let rerun_points: Vec<_> = detections
        .iter()
        .enumerate()
        .map(|(index, d)| Point {
            frame: d.session_frame.into(),
            index,
        })
        .collect();
    let curated_points: Vec<_> = curated
        .iter()
        .enumerate()
        .map(|(index, c)| Point {
            frame: c.session_frame.into(),
            index,
        })
        .collect();
    let run = |shifted: &[Point], lag, details| {
        assign(shifted, &curated_points, core, config, lag, details, cancel)
    };
    let mut lag = 0;
    if config.estimate_constant_lag && !rerun_points.is_empty() && !curated_points.is_empty() {
        let quality = |result: &Assignment| {
            (
                result.pairs.len(),
                std::cmp::Reverse(result.pairs.iter().map(|p| u128::from(p.2)).sum::<u128>()),
            )
        };
        let mut best = quality(&run(&rerun_points, 0, false)?);
        let bound = i64::from(config.max_global_lag_samples.min(128));
        let mut tied = false;
        for trial in (-bound..=bound).filter(|&n| n != 0) {
            let score = quality(&run(&rerun_points, trial, false)?);
            if score > best {
                best = score;
                lag = trial;
                tied = false;
            } else if score == best {
                tied = true;
            }
        }
        if tied {
            lag = 0;
        }
    }
    let mut assignment = run(&rerun_points, lag, true)?;

    let mut rerun_units = BTreeMap::<_, RerunUnitSummary>::new();
    for (d, &contested) in detections.iter().zip(&assignment.contested_rerun) {
        let unit = rerun_units.entry(d.rerun_unit).or_default();
        unit.rerun_unit = d.rerun_unit;
        unit.total_core_detections += 1;
        unit.contested_detections += usize::from(contested);
    }
    let mut curated_units = BTreeMap::<_, CuratedUnitSummary>::new();
    for (c, &contested) in curated.iter().zip(&assignment.contested_curated) {
        let unit = curated_units.entry(c.cluster).or_default();
        unit.curated_cluster = c.cluster;
        unit.total_core_spikes += 1;
        unit.contested_spikes += usize::from(contested);
    }
    let key = |r: usize, c: usize| (detections[r].rerun_unit, curated[c].cluster);
    let mut cells = BTreeMap::<_, Vec<_>>::new();
    for (r, c, _) in assignment.pairs {
        let pair = key(r, c);
        cells.entry(pair).or_default().push(curated[c].global_row);
        if let Some(unit) = rerun_units.get_mut(&pair.0) {
            unit.matched_detections += 1;
        }
        if let Some(unit) = curated_units.get_mut(&pair.1) {
            unit.matched_spikes += 1;
        }
    }
    for unit in rerun_units.values_mut() {
        unit.unmatched_detections =
            unit.total_core_detections - unit.matched_detections - unit.contested_detections;
    }
    for unit in curated_units.values_mut() {
        unit.unmatched_spikes =
            unit.total_core_spikes - unit.matched_spikes - unit.contested_spikes;
    }
    assignment.competitions.sort_unstable();
    assignment.competitions.dedup();
    let contested = assignment
        .competitions
        .chunk_by(|a, b| a.0 == b.0)
        .map(|edges| {
            let d = detections[edges[0].0];
            ContestedEvent {
                rerun_unit: d.rerun_unit,
                rerun_frame: d.session_frame,
                competing_curated: edges
                    .iter()
                    .map(|&(_, c)| {
                        let c = curated[c];
                        (c.global_row, c.cluster, c.session_frame)
                    })
                    .collect(),
            }
        })
        .collect();

    let duration = core.core_end.saturating_sub(core.core_start);
    let min_shift = config.min_shift_samples.max(1);
    let max_shift = duration.saturating_sub(min_shift);
    let trials = if cells.is_empty() || max_shift < min_shift {
        0
    } else {
        config.chance_shift_trials
    };
    let mut chance: BTreeMap<_, Vec<usize>> = cells.keys().map(|&p| (p, Vec::new())).collect();
    if trials > 0 {
        let mut rng = 0x243f_6a88_85a3_08d3_u64;
        let mut shifted = Vec::with_capacity(rerun_points.len());
        let mut counts = BTreeMap::new();
        for _ in 0..trials {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let offset = min_shift + rng % (max_shift - min_shift + 1);
            let wrap = i128::from(core.core_end - offset);
            let split = rerun_points.partition_point(|p| p.frame < wrap);
            shifted.clear();
            shifted.extend(
                rerun_points[split..]
                    .iter()
                    .chain(&rerun_points[..split])
                    .map(|p| {
                        let delta = if p.frame >= wrap {
                            -i128::from(duration - offset)
                        } else {
                            i128::from(offset)
                        };
                        Point {
                            frame: p.frame + delta,
                            ..*p
                        }
                    }),
            );
            counts.clear();
            // Shift the original in-core trains, not the lag-clipped trains.
            // A constant offset is absorbed by the circular null offsets.
            for (r, c, _) in run(&shifted, 0, false)?.pairs {
                *counts.entry(key(r, c)).or_insert(0) += 1;
            }
            for (pair, samples) in &mut chance {
                samples.push(counts.get(pair).copied().unwrap_or(0));
            }
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let cells = cells
        .into_iter()
        .map(|((r, c), mut rows)| {
            rows.sort_unstable();
            let matched = rows.len();
            let samples = chance.get_mut(&(r, c));
            let (mean, p95) = samples
                .filter(|xs| !xs.is_empty())
                .map_or((0.0, 0.0), |xs| {
                    xs.sort_unstable();
                    // Nearest rank: ceil(0.95 * n) - 1, without multiplying n.
                    let p95 = xs[xs.len() - xs.len() / 20 - 1];
                    (
                        xs.iter().map(|&v| v as f64).sum::<f64>() / xs.len() as f64,
                        p95 as f64,
                    )
                });
            CellCorrespondence {
                rerun_unit: r,
                curated_cluster: c,
                matched_count: matched,
                rerun_fraction: matched as f64 / rerun_units[&r].total_core_detections as f64,
                curated_fraction: matched as f64 / curated_units[&c].total_core_spikes as f64,
                expected_chance_matches: mean,
                chance_p95_matches: p95,
                matched_global_rows: rows,
            }
        })
        .collect();
    Some(RerunCorrespondenceMatrix {
        cells,
        rerun_units: rerun_units.into_values().collect(),
        curated_units: curated_units.into_values().collect(),
        contested,
        applied_global_lag: lag,
        core,
        chance_shift_trials: trials,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_defaults_preserve_physical_time_across_sample_rates() {
        for (rate, expected_tie_samples) in [(10_000.0, 0), (30_000.0, 1)] {
            let config = RerunMatchConfig::for_sample_rate(rate);
            assert!((config.tolerance_samples as f64 / rate - 0.0004).abs() < 1e-12);
            assert!((config.min_shift_samples as f64 / rate - 0.05).abs() < 1e-12);
            assert_eq!(config.contested_tie_margin_samples, expected_tie_samples);
        }
    }

    fn r(rerun_unit: u32, session_frame: u64) -> RerunDetection {
        RerunDetection {
            rerun_unit,
            session_frame,
        }
    }

    fn c(global_row: u32, cluster: u32, session_frame: u64) -> CuratedSpikeEvent {
        CuratedSpikeEvent {
            global_row,
            cluster,
            session_frame,
        }
    }

    fn matched(
        detections: &[RerunDetection],
        curated: &[CuratedSpikeEvent],
    ) -> RerunCorrespondenceMatrix {
        match_rerun_to_curated(
            detections,
            curated,
            RerunCoreWindow {
                core_start: 100,
                core_end: 200,
            },
            &RerunMatchConfig {
                tolerance_samples: 4,
                ..RerunMatchConfig::default()
            },
        )
    }

    #[test]
    fn half_open_core_is_enforced_on_both_trains() {
        let result = matched(
            &[r(0, 99), r(0, 100), r(0, 199), r(0, 200)],
            &[c(0, 0, 99), c(1, 0, 100), c(2, 0, 199), c(3, 0, 200)],
        );
        assert_eq!(result.cells[0].matched_global_rows, [1, 2]);
        assert_eq!(result.rerun_units[0].total_core_detections, 2);
        assert_eq!(result.curated_units[0].total_core_spikes, 2);
    }

    #[test]
    fn ties_in_either_direction_abstain() {
        let result = matched(&[r(0, 101)], &[c(5, 1, 100), c(7, 2, 102)]);
        assert!(result.cells.is_empty());
        assert_eq!(
            result.contested[0].competing_curated,
            [(5, 1, 100), (7, 2, 102)]
        );
        assert_eq!(result.contested.len(), 1);
        let reverse = matched(&[r(3, 100), r(4, 102)], &[c(7, 2, 101)]);
        assert!(reverse.cells.is_empty());
        assert_eq!(reverse.contested.len(), 2);
        assert_eq!(reverse.curated_units[0].contested_spikes, 1);
    }

    #[test]
    fn split_and_fused_units_keep_all_cells_and_both_denominators() {
        let detections = [r(6, 155), r(5, 125), r(5, 105), r(5, 185)];
        let curated = [c(9, 1, 155), c(8, 2, 125), c(3, 1, 105), c(4, 2, 160)];
        let result = matched(&detections, &curated);
        let cells: Vec<_> = result
            .cells
            .iter()
            .map(|c| {
                (
                    c.rerun_unit,
                    c.curated_cluster,
                    c.matched_count,
                    c.rerun_fraction,
                    c.curated_fraction,
                )
            })
            .collect();
        assert_eq!(
            cells,
            [
                (5, 1, 1, 1.0 / 3.0, 0.5),
                (5, 2, 1, 1.0 / 3.0, 0.5),
                (6, 1, 1, 1.0, 0.5)
            ]
        );
        assert_eq!(
            result,
            matched(&detections.into_iter().rev().collect::<Vec<_>>(), &curated)
        );
    }

    #[test]
    fn exclusive_awards_never_double_count_a_detection_or_row() {
        let events = [c(4, 2, 122), c(2, 1, 120)];
        let result = matched(&[r(5, 120)], &events);
        assert_eq!(result.cells.len(), 1);
        assert_eq!(result.cells[0].matched_global_rows, [2]);
        let result = matched(&[r(5, 120), r(6, 122)], &events[..1]);
        assert_eq!(result.cells.len(), 1);
        assert_eq!(result.cells[0].rerun_unit, 6);
    }

    #[test]
    fn cancelled_correspondence_returns_no_chance_report() {
        let detections = [r(2, 100)];
        let events = [c(0, 1, 100)];
        let core = RerunCoreWindow {
            core_start: 0,
            core_end: 1000,
        };
        let config = RerunMatchConfig {
            estimate_constant_lag: true,
            min_shift_samples: 50,
            chance_shift_trials: 256,
            ..RerunMatchConfig::default()
        };
        let cancel = AtomicBool::new(true);
        assert!(
            match_rerun_to_curated_cancellable(&detections, &events, core, &config, &cancel)
                .is_none()
        );
        cancel.store(false, Ordering::Relaxed);
        let report =
            match_rerun_to_curated_cancellable(&detections, &events, core, &config, &cancel)
                .unwrap();
        assert_eq!(report.chance_shift_trials, 256);
        assert_eq!(report.cells[0].matched_global_rows, [0]);
    }

    #[test]
    fn circular_null_distinguishes_signal_from_high_rate_coincidence() {
        let core = RerunCoreWindow {
            core_start: 0,
            core_end: 32_000,
        };
        let cfg = RerunMatchConfig {
            tolerance_samples: 3,
            min_shift_samples: 150,
            ..RerunMatchConfig::default()
        };
        let events: Vec<_> = (0..1000).map(|i| c(i, 1, u64::from(i) * 32)).collect();
        let correlated: Vec<_> = events.iter().map(|c| r(5, c.session_frame)).collect();
        let mut seed = 90761_u32;
        let independent: Vec<_> = (0..1000)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                r(5, i * 32 + u64::from(seed >> 27))
            })
            .collect();
        let signal = match_rerun_to_curated(&correlated, &events, core, &cfg);
        let null = match_rerun_to_curated(&independent, &events, core, &cfg);
        let cell = &null.cells[0];
        assert_eq!(signal.cells[0].matched_count, 1000);
        assert!(
            signal.cells[0].matched_count as f64 > signal.cells[0].expected_chance_matches * 3.0
        );
        assert!(cell.expected_chance_matches > 150.0);
        assert!(cell.matched_count as f64 <= cell.chance_p95_matches);
        assert_eq!(
            null,
            match_rerun_to_curated(&independent, &events, core, &cfg)
        );
    }

    #[test]
    fn lag_can_align_but_cannot_resurrect_outside_detections() {
        let result = match_rerun_to_curated(
            &[r(1, 98), r(1, 108), r(1, 128)],
            &[c(1, 1, 100), c(2, 1, 110), c(3, 1, 130)],
            RerunCoreWindow {
                core_start: 100,
                core_end: u64::MAX,
            },
            &RerunMatchConfig {
                tolerance_samples: 0,
                estimate_constant_lag: true,
                max_global_lag_samples: 3,
                chance_shift_trials: 0,
                ..RerunMatchConfig::default()
            },
        );
        assert_eq!(result.applied_global_lag, 2);
        assert_eq!(result.cells[0].matched_global_rows, [2, 3]);
    }
}
