//! Donor-scoped fragment re-homing from live spike membership and raw traces.

use crate::command::{Actor, CurationCommand, Method, PhyLabelOp};
use crate::evaluate::{eval_trains_with, unit_stats_with, MergeEval, UnitStats};
use crate::host::{AgentPolicy, HostEvent, SessionHost};
use crate::proposals::basis_of;
use crate::raw_waveform::{input_high_passed, snippet_requests};
use crate::refractory::RefractoryWindows;
use crate::session::{ApplyPhyLabel, Session};
use serde::{Deserialize, Serialize};
use sorrel_compute::rehome::{
    estimate_channel_noise_mad, eval_rehome_temporal, preprocess_shank_window_and_slice,
    score_donor_spikes_cancellable, CandidateWaveformModel, DonorRow, HighPass, HighPassPhase,
    RehomeTemporalEvidence, RehomeVerdict as WaveformVerdict, RowAssignment, RowEvidence,
    TemplateParams, TemporalStatus,
};
use sorrel_compute::RefractoryParams;
use sorrel_io::{ClusterId, DataProvider, HasGeometry, SampleIndex, SessionSpan};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub use sorrel_compute::rehome::{
    RehomeScoreParams as RehomeScoreConfig, RehomeTemporalParams as TemporalCheckConfig,
};

const ANCHORS: usize = 5;
const TOP_CHANNELS: usize = 4;
const SNAPSHOT_ELEMENTS: usize = 64 * 1024 * 1024;
const MAX_RAW_WINDOW_ELEMENTS: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RehomeConfig {
    pub shortlist_radius_um: f32,
    pub drift_radius_um: f32,
    /// Target shortlist size. Direct parents take precedence and may exceed it.
    pub max_candidates: usize,
    pub include_noise: bool,
    pub allow_notmerge_override: bool,
    pub pre_ms: f64,
    pub post_ms: f64,
    pub settling_ms: f64,
    pub high_pass_hz: f32,
    pub max_lag_ms: f64,
    pub template_bin_s: f64,
    pub max_drift_gap_s: f64,
    pub max_reference_spikes: usize,
    pub noise_floor: f32,
    #[serde(with = "score_config")]
    pub score: RehomeScoreConfig,
    #[serde(with = "temporal_config")]
    pub temporal: TemporalCheckConfig,
}

// Keep the kernel's parameters as the Rust API. Extraction, not the client,
// supplies the two sample-window fields on RehomeScoreParams.
mod score_config {
    use super::*;

    #[derive(Serialize, Deserialize)]
    #[serde(default, deny_unknown_fields, remote = "RehomeScoreConfig")]
    struct Wire {
        #[serde(skip)]
        window_pre: u64,
        #[serde(skip)]
        window_post: u64,
        min_calibration_spikes: usize,
        min_clean_support: usize,
        min_null_slack: f64,
        min_null_margin: f64,
        min_runner_up_margin: f64,
    }

    impl Default for Wire {
        fn default() -> Self {
            let d = RehomeScoreConfig::default();
            Self {
                window_pre: d.window_pre,
                window_post: d.window_post,
                min_calibration_spikes: d.min_calibration_spikes,
                min_clean_support: d.min_clean_support,
                min_null_slack: d.min_null_slack,
                min_null_margin: d.min_null_margin,
                min_runner_up_margin: d.min_runner_up_margin,
            }
        }
    }

    pub(super) fn serialize<S: serde::Serializer>(
        value: &RehomeScoreConfig,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Wire::serialize(value, serializer)
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<RehomeScoreConfig, D::Error> {
        Wire::deserialize(deserializer)
    }
}

mod temporal_config {
    use super::*;

    #[derive(Serialize, Deserialize)]
    #[serde(default, deny_unknown_fields, remote = "TemporalCheckConfig")]
    struct Wire {
        refractory_ms: f64,
        duplicate_ms: f64,
        min_expected_coincidences: f64,
        max_donor_violation_fraction: f64,
    }

    impl Default for Wire {
        fn default() -> Self {
            let d = TemporalCheckConfig::default();
            Self {
                refractory_ms: d.refractory_ms,
                duplicate_ms: d.duplicate_ms,
                min_expected_coincidences: d.min_expected_coincidences,
                max_donor_violation_fraction: d.max_donor_violation_fraction,
            }
        }
    }

    pub(super) fn serialize<S: serde::Serializer>(
        value: &TemporalCheckConfig,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Wire::serialize(value, serializer)
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<TemporalCheckConfig, D::Error> {
        Wire::deserialize(deserializer)
    }
}

impl Default for RehomeConfig {
    fn default() -> Self {
        Self {
            shortlist_radius_um: 100.0,
            drift_radius_um: 150.0,
            max_candidates: 12,
            include_noise: false,
            allow_notmerge_override: false,
            pre_ms: 0.6,
            post_ms: 1.0,
            settling_ms: 8.0,
            high_pass_hz: 300.0,
            max_lag_ms: 0.1,
            template_bin_s: 30.0,
            max_drift_gap_s: 30.0,
            max_reference_spikes: 64,
            noise_floor: 0.1,
            score: RehomeScoreConfig::default(),
            temporal: TemporalCheckConfig::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveformStatus {
    Usable,
    PendingRemote,
    Unavailable(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RehomeWarning {
    DriftExtrapolation,
    UninformativeTemporalOverlap,
    PotentialDuplicates,
    WaveformUnavailable,
    PendingRemoteTrace,
    NotMergeVeto,
    CollisionFlaggedRowsExcluded,
    TiedRowsUnresolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RehomeVerdict {
    WholeMatch,
    PartialMatch,
    Ambiguous,
    NoConfidentMatch,
    InsufficientEvidence,
    ContradictedByTemporal,
    NotMergeVeto,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RehomeBasis {
    pub dataset_identity: Vec<u8>,
    pub donor: ClusterId,
    pub donor_basis: String,
    pub destination: ClusterId,
    pub dest_basis: String,
    pub selection_basis: String,
    pub shortlist_digest: String,
    pub allow_notmerge_override: bool,
    /// Sorted shortlist membership and config fingerprint needed to verify the digest.
    shortlist: Vec<ClusterId>,
    config_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RehomeCommitPlan {
    pub basis: RehomeBasis,
    pub selected_global_rows: Vec<u32>,
    pub method: Method,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RehomeCommitKind {
    WholeMerge,
    PartialSplitMerge { temp_child: ClusterId },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RehomeCommitOutcome {
    pub kind: RehomeCommitKind,
    pub moved_count: usize,
    pub remainder_count: usize,
    pub destination: ClusterId,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RehomeCommitError {
    #[error("stale re-home basis: {0}; analyze the donor again")]
    StaleBasis(&'static str),
    #[error("re-home selection must match the bound rows and be non-empty, strictly sorted and contained in the donor")]
    InvalidSelection,
    #[error("notmerge veto between donor {donor} and destination {destination}")]
    NotMergeVeto {
        donor: ClusterId,
        destination: ClusterId,
    },
    #[error("the human set agents to propose-only: re-home requires a direct or human edit")]
    ProposeOnly,
    #[error("apply re-home command: {0:#}")]
    Apply(#[source] anyhow::Error),
}

#[derive(Clone, Debug, Serialize)]
pub struct ShortlistedCandidate {
    pub cluster: ClusterId,
    pub n_spikes: usize,
    pub is_direct_parent: bool,
    pub distance_um: Option<f32>,
    pub complementary_drift: bool,
    pub shares_live_channels: bool,
    pub vetoed_notmerge: bool,
    pub comparable_shank: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct RehomeCandidateReport {
    pub cluster: ClusterId,
    pub mean_waveform_distance: Option<f64>,
    pub n_calibration_spikes: usize,
    pub waveform_votes: usize,
    pub evaluated_rows: usize,
    #[serde(serialize_with = "serialize_temporal")]
    pub temporal: Option<RehomeTemporalEvidence>,
    pub merged: Option<MergeEval>,
    pub donor_remainder: Option<UnitStats>,
    pub merged_exposure_samples: Option<u64>,
    pub overlap_exposure_samples: Option<u64>,
}

fn serialize_temporal<S: serde::Serializer>(
    evidence: &Option<RehomeTemporalEvidence>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    evidence
        .map(|e| {
            serde_json::json!({
                "status": match e.status {
                    TemporalStatus::Uninformative { .. } => "uninformative",
                    TemporalStatus::Contradicts => "contradicts",
                    TemporalStatus::Consistent => "consistent",
                },
                "new_cross_refractory_pairs": e.new_cross_refractory_pairs,
                "donor_spikes_violating": e.donor_spikes_violating,
                "donor_violation_fraction": e.donor_violation_fraction,
                "near_zero_coincidences": e.near_zero_coincidences,
                "donor_spikes_in_exposure": e.donor_spikes_in_exposure,
                "expected_coincidences": e.expected_coincidences,
            })
        })
        .serialize(serializer)
}

#[derive(Clone, Debug)]
pub struct RehomeReport {
    pub donor: ClusterId,
    pub donor_spikes: usize,
    pub provenance: serde_json::Value,
    pub shortlist: Vec<ShortlistedCandidate>,
    pub waveform_status: WaveformStatus,
    pub available_waveforms: usize,
    pub comparison_raw_channels: Vec<u32>,
    pub reference_raw_channels: Vec<u32>,
    pub verdict: RehomeVerdict,
    pub best: Option<ClusterId>,
    pub runner_up: Option<ClusterId>,
    pub candidates: Vec<RehomeCandidateReport>,
    pub warnings: Vec<RehomeWarning>,
    pub rows: Vec<RowEvidence>,
    /// Present only for a recommendation that passed waveform, temporal and tag guards.
    pub basis: Option<RehomeBasis>,
    pub selected_global_rows: Vec<u32>,
}

impl RehomeReport {
    pub fn commit_plan(&self, method: Method) -> Option<RehomeCommitPlan> {
        Some(RehomeCommitPlan {
            basis: self.basis.clone()?,
            selected_global_rows: self.selected_global_rows.clone(),
            method,
        })
    }
}

struct Train {
    times: Vec<SampleIndex>,
    amps: Vec<f32>,
    span: SessionSpan,
}

impl Train {
    fn capture<P: DataProvider>(session: &Session<P>, id: ClusterId) -> Self {
        Self {
            times: session.spike_times(id).to_vec(),
            amps: session.spike_amplitudes(id).to_vec(),
            span: session.unit_span(id),
        }
    }
}

struct Candidate {
    info: ShortlistedCandidate,
    train: Train,
    references: IndexedSnippets,
}

/// Owned input to scoring; contains no provider or session guard.
pub struct RehomeSnapshot {
    config: RehomeConfig,
    rate: f32,
    trace_provenance: serde_json::Value,
    refractory: RefractoryParams,
    donor: ClusterId,
    global_rows: Vec<u32>,
    donor_train: Train,
    candidates: Vec<Candidate>,
    basis_set: RehomeBasisSet,
    waveforms: WaveformEvidence,
}

struct WaveformEvidence {
    status: WaveformStatus,
    pool: Vec<u32>,
    comparison: Vec<usize>,
    donors: Vec<Option<Snippet>>,
    noise_mad: Option<Vec<f32>>,
    window: Window,
    highpassed: bool,
}

#[derive(Clone, Copy)]
struct Window {
    pre: usize,
    post: usize,
    margin: usize,
}

impl Window {
    fn snippet(self) -> Range<usize> {
        self.margin..self.margin + self.pre + self.post + 1
    }

    fn frames(self) -> usize {
        self.snippet().end + self.margin
    }

    fn requests(
        self,
        p: &impl DataProvider,
    ) -> impl Fn(SampleIndex) -> Option<(SampleIndex, u32)> + '_ {
        snippet_requests(p, self.pre + self.margin, self.frames() as u32)
    }
}

impl RehomeConfig {
    fn window(&self, rate: f32, highpassed: bool) -> Result<Window, String> {
        let valid = |x: f64, lo, hi| (lo..=hi).contains(&x);
        let score = self.score;
        let temporal = self.temporal;
        if !(1000.0..=1_000_000.0).contains(&rate)
            || !valid(self.shortlist_radius_um.into(), 0.0, 10000.0)
            || !valid(
                self.drift_radius_um.into(),
                self.shortlist_radius_um.into(),
                10000.0,
            )
            || !(1..=64).contains(&self.max_candidates)
            || !(2..=512).contains(&self.max_reference_spikes)
            || !valid(self.pre_ms, 0.1, 10.0)
            || !valid(self.post_ms, 0.1, 10.0)
            || !valid(self.settling_ms, 0.0, 50.0)
            || !valid(self.max_lag_ms, 0.0, self.pre_ms.min(self.post_ms))
            || !valid(self.template_bin_s, 0.01, 86400.0)
            || !valid(self.max_drift_gap_s, 0.0, 86400.0)
            || !(self.noise_floor.is_finite() && self.noise_floor > 0.0)
            || (!highpassed && !(self.high_pass_hz > 0.0 && self.high_pass_hz < rate * 0.5))
            || score.min_clean_support == 0
            || score.min_calibration_spikes < 2
            || ![
                score.min_null_slack,
                score.min_null_margin,
                score.min_runner_up_margin,
            ]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.0)
            || !valid(temporal.refractory_ms, f64::MIN_POSITIVE, 100.0)
            || !valid(temporal.duplicate_ms, 0.0, temporal.refractory_ms)
            || !(temporal.min_expected_coincidences.is_finite()
                && temporal.min_expected_coincidences > 0.0)
            || !valid(temporal.max_donor_violation_fraction, 0.0, 1.0)
        {
            return Err("invalid re-home configuration or sample rate".into());
        }
        let frames = |ms| samples(rate, ms);
        Ok(Window {
            pre: frames(self.pre_ms),
            post: frames(self.post_ms),
            margin: if highpassed {
                0
            } else {
                frames(self.settling_ms)
            },
        })
    }
}

fn samples(rate: f32, ms: f64) -> usize {
    (f64::from(rate) * ms / 1000.0).round() as usize
}

#[derive(Clone, Copy)]
pub(crate) struct Contact {
    pub(crate) raw: u32,
    pub(crate) xy: Option<[f32; 2]>,
    pub(crate) shank: Option<u32>,
}

fn probe_path<P: DataProvider>(session: &Session<P>) -> Option<std::path::PathBuf> {
    [session.provider.phy_dir(), session.cache_dataset_dir()]
        .into_iter()
        .flatten()
        .flat_map(|root| {
            ["probegroup.json", "probe.json", "extensions/probe.json"].map(|f| root.join(f))
        })
        .find(|path| path.is_file())
}

#[derive(Deserialize)]
struct ProbeGroup {
    probes: Vec<Probe>,
}

#[derive(Deserialize)]
struct Probe {
    si_units: Option<String>,
    contact_positions: Vec<Vec<f32>>,
    device_channel_indices: Option<Vec<i64>>,
    shank_ids: Option<Vec<serde_json::Value>>,
}

impl Probe {
    fn connected_channel(&self, i: usize) -> Option<i64> {
        let raw = match &self.device_channel_indices {
            Some(cols) => *cols.get(i)?,
            None => i as i64,
        };
        (raw != -1 && raw != i64::from(u32::MAX)).then_some(raw)
    }

    fn connected_shank_ids(&self) -> impl Iterator<Item = &serde_json::Value> {
        self.shank_ids
            .iter()
            .flatten()
            .enumerate()
            .filter_map(|(i, id)| self.connected_channel(i).map(|_| id))
    }
}

fn canonical_numeric_id(id: &serde_json::Value) -> Option<u32> {
    if let Some(n) = id.as_u64() {
        u32::try_from(n).ok().filter(|&n| n != u32::MAX)
    } else {
        let s = id.as_str()?;
        s.parse::<u32>()
            .ok()
            .filter(|&n| n != u32::MAX && n.to_string() == s)
    }
}

fn probe_contacts(
    path: &Path,
    n_channels: usize,
    assume_single_shank: bool,
) -> Result<Vec<Contact>, String> {
    let error = |message: &str| format!("{}: {message}", path.display());
    let bytes = std::fs::read(path).map_err(|e| error(&e.to_string()))?;
    let group: ProbeGroup = serde_json::from_slice(&bytes).map_err(|e| error(&e.to_string()))?;
    let mut out = Vec::new();
    let single_probe = group.probes.len() == 1;
    if group.probes.is_empty() {
        return Err(error("no probes"));
    }
    // Keep numeric IDs unless two probes reuse one. Reserve all original IDs
    // before allocating replacements so an earlier probe can't steal one.
    let reserved: BTreeSet<u32> = group
        .probes
        .iter()
        .flat_map(Probe::connected_shank_ids)
        .filter_map(canonical_numeric_id)
        .collect();
    let mut used_numeric = BTreeSet::new();
    let mut available_ids = (0..u32::MAX).filter(|id| !reserved.contains(id));
    for probe in group.probes {
        let n = probe.contact_positions.len();
        if n == 0
            || n > 4096
            || probe.si_units.as_deref().is_some_and(|u| u != "um")
            || probe
                .device_channel_indices
                .as_ref()
                .map_or(!single_probe || n != n_channels, |v| v.len() != n)
            || probe.shank_ids.as_ref().is_some_and(|v| v.len() != n)
        {
            return Err(error(
                "inconsistent contact positions, device map, shank ids, or position units",
            ));
        }
        let all_empty_shanks = probe
            .connected_shank_ids()
            .all(|id| id.as_str() == Some(""));
        let shank_ids = probe.shank_ids.as_ref().filter(|_| !all_empty_shanks);
        let mut assigned = BTreeMap::new();
        for (i, position) in probe.contact_positions.iter().enumerate() {
            let Some(raw) = probe.connected_channel(i) else {
                continue;
            };
            let raw = u32::try_from(raw).map_err(|_| error("invalid device channel index"))?;
            let shank = match shank_ids.map(|ids| &ids[i]) {
                None if single_probe && assume_single_shank => Some(0),
                None => None,
                Some(id) if id.as_str() == Some("") => None,
                Some(id) => {
                    let key = if let Some(name) = id.as_str() {
                        Cow::Borrowed(name)
                    } else {
                        Cow::Owned(
                            id.as_u64()
                                .ok_or_else(|| error("invalid shank id"))?
                                .to_string(),
                        )
                    };
                    Some(*assigned.entry(key).or_insert_with(|| {
                        canonical_numeric_id(id)
                            .filter(|&n| used_numeric.insert(n))
                            .unwrap_or_else(|| {
                                available_ids.next().expect("shank IDs are not exhausted")
                            })
                    }))
                }
            };
            let [x, y, ..] = position.as_slice() else {
                return Err(error("missing contact coordinates"));
            };
            if !x.is_finite() || !y.is_finite() {
                return Err(error("non-finite contact coordinates"));
            }
            out.push(Contact {
                raw,
                xy: Some([*x, *y]),
                shank,
            });
        }
    }
    Ok(out)
}

pub(crate) fn contacts<P: DataProvider + HasGeometry>(
    session: &Session<P>,
    assume_single_shank: bool,
) -> Result<Vec<Contact>, String> {
    let p = &session.provider;
    let nc = p.n_channels() as usize;
    let out = if let Some(path) = probe_path(session) {
        probe_contacts(&path, nc, assume_single_shank)?
    } else {
        let (map, shanks, xy) = (p.channel_map(), p.channel_shanks(), p.channel_positions());
        let n = if map.is_empty() { nc } else { map.len() };
        if n > 4096
            || (!xy.is_empty() && xy.len() != n)
            || (!shanks.is_empty() && shanks.len() != n)
        {
            return Err("inconsistent provider contact, shank, or channel map lengths".into());
        }
        (0..n)
            .filter_map(|i| {
                let raw = map.get(i).map_or(i as u32, |id| id.0);
                (raw != u32::MAX).then(|| Contact {
                    raw,
                    xy: xy
                        .get(i)
                        .copied()
                        .filter(|pos| pos.iter().all(|v| v.is_finite())),
                    shank: shanks
                        .get(i)
                        .copied()
                        .or_else(|| (assume_single_shank && !xy.is_empty()).then_some(0))
                        .filter(|&s| s != u32::MAX),
                })
            })
            .collect()
    };
    let mut used = BTreeSet::new();
    if nc > 4096
        || out
            .iter()
            .any(|c| c.raw as usize >= nc || !used.insert(c.raw))
    {
        return Err("probe mapping has an out-of-bounds or duplicate raw column".into());
    }
    Ok(out)
}

fn strata(n: usize, cap: usize) -> impl ExactSizeIterator<Item = usize> {
    let m = n.min(cap);
    (0..m).map(move |i| {
        let lo = i * n / m;
        lo + ((i + 1) * n / m - lo) / 2
    })
}

fn check_raw_window_budget(
    frames: usize,
    raw_channels: usize,
    extra_channels: usize,
) -> Result<(), String> {
    if raw_channels
        .checked_add(extra_channels)
        .and_then(|channels| frames.checked_mul(channels))
        .is_some_and(|elements| elements <= MAX_RAW_WINDOW_ELEMENTS)
    {
        Ok(())
    } else {
        Err("re-home raw trace window exceeds the allocation budget".into())
    }
}

/// Read an in-bounds request. Remote mirrors use an empty payload until it
/// is resident. A nonempty short/malformed window is a read error, not noise.
fn read_window<P: DataProvider>(
    p: &P,
    start: SampleIndex,
    len: u32,
) -> Result<Option<Vec<f32>>, String> {
    let n_channels = p.n_channels();
    check_raw_window_budget(len as usize, n_channels as usize, 0)?;
    let trace = p
        .read_trace(start, len)
        .map_err(|e| format!("trace at {start}: {e:#}"))?;
    if trace.samples.is_empty() {
        return Ok(None);
    }
    if trace.start != start
        || trace.n_channels != n_channels
        || trace.samples.len() != len as usize * n_channels as usize
    {
        return Err(format!("incomplete trace window at {start} ({len} frames)"));
    }
    Ok(Some(trace.samples.to_f32_centred()))
}

// Brief live spatial anchor only, not a waveform model. The raw excursion
// around each anchor's event is used to locate the unit on the probe.
fn live_channels<P: DataProvider>(
    p: &P,
    times: &[SampleIndex],
    contacts: &[Contact],
    window: Window,
    pending: &mut bool,
    cancel: &AtomicBool,
) -> Result<Option<Vec<usize>>, String> {
    let nc = p.n_channels() as usize;
    check_raw_window_budget(window.frames(), nc, 0)?;
    let request = window.requests(p);
    let requests: Vec<_> = strata(times.len(), ANCHORS)
        .filter_map(|i| request(times[i]))
        .collect();
    p.prefetch(&requests);
    let mut energy = vec![0.0_f64; contacts.len()];
    for (start, len) in requests {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(raw) = read_window(p, start, len)? else {
            *pending = true;
            continue;
        };
        for (sum, contact) in energy.iter_mut().zip(contacts) {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for row in raw.chunks_exact(nc) {
                let value = row[contact.raw as usize];
                lo = lo.min(value);
                hi = hi.max(value);
            }
            if lo.is_finite() && hi.is_finite() {
                *sum += f64::from(hi) - f64::from(lo);
            }
        }
    }
    let mut ranked: Vec<_> = (0..energy.len()).filter(|&i| energy[i] > 0.0).collect();
    ranked.sort_unstable_by(|&a, &b| energy[b].total_cmp(&energy[a]).then(a.cmp(&b)));
    ranked.truncate(TOP_CHANNELS);
    Ok(Some(ranked))
}

fn complementary(a: &[SampleIndex], b: &[SampleIndex]) -> bool {
    a.last() < b.first() || b.last() < a.first()
}

fn veto<P: DataProvider>(session: &Session<P>, a: ClusterId, b: ClusterId) -> bool {
    [(a, b), (b, a)].into_iter().any(|(x, y)| {
        session
            .tags(x)
            .iter()
            .any(|tag| tag.strip_prefix("notmerge:").and_then(|id| id.parse().ok()) == Some(y.0))
    })
}

fn digest<'a>(
    metrics_version: u64,
    config_hash: &str,
    allow_override: bool,
    candidates: impl IntoIterator<Item = (ClusterId, &'a str, bool)>,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"sorrel-rehome-shortlist-v1");
    h.update(&metrics_version.to_le_bytes());
    h.update(config_hash.as_bytes());
    h.update(&[u8::from(allow_override)]);
    for (id, basis, vetoed) in candidates {
        h.update(&id.0.to_le_bytes());
        h.update(&(basis.len() as u64).to_le_bytes());
        h.update(basis.as_bytes());
        h.update(&[u8::from(vetoed)]);
    }
    h.finalize().to_hex().to_string()
}

pub(crate) struct RehomeBasisSet {
    pub(crate) dataset_identity: Vec<u8>,
    donor: ClusterId,
    pub(crate) donor_basis: String,
    pub(crate) shortlist_digest: String,
    allow_notmerge_override: bool,
    config_hash: String,
    candidates: Vec<(ClusterId, String, bool)>,
}

impl RehomeBasisSet {
    pub(crate) fn capture<P: DataProvider>(
        session: &Session<P>,
        donor: ClusterId,
        config: &RehomeConfig,
        shortlist: impl Iterator<Item = ClusterId>,
    ) -> Result<Self, String> {
        let index = session.cluster_index();
        let candidates: Vec<_> = shortlist
            .map(|id| {
                (
                    id,
                    basis_of(index.global_indices(id)),
                    veto(session, donor, id),
                )
            })
            .collect();
        let config_json = serde_json::to_vec(config).map_err(|e| format!("re-home config: {e}"))?;
        let config_hash = blake3::hash(&config_json).to_hex().to_string();
        let allow_notmerge_override = config.allow_notmerge_override;
        let shortlist_digest = digest(
            session.metrics_version(),
            &config_hash,
            allow_notmerge_override,
            candidates
                .iter()
                .map(|(id, basis, vetoed)| (*id, basis.as_str(), *vetoed)),
        );
        Ok(Self {
            dataset_identity: session.provider.identity_bytes(),
            donor,
            donor_basis: basis_of(index.global_indices(donor)),
            shortlist_digest,
            allow_notmerge_override,
            config_hash,
            candidates,
        })
    }

    pub(crate) fn basis_for(
        &self,
        destination: ClusterId,
        selected_global_rows: &[u32],
    ) -> Option<RehomeBasis> {
        let (_, dest_basis, _) = self
            .candidates
            .iter()
            .find(|(id, _, _)| *id == destination)?;
        Some(RehomeBasis {
            dataset_identity: self.dataset_identity.clone(),
            donor: self.donor,
            donor_basis: self.donor_basis.clone(),
            destination,
            dest_basis: dest_basis.clone(),
            selection_basis: basis_of(selected_global_rows),
            shortlist_digest: self.shortlist_digest.clone(),
            allow_notmerge_override: self.allow_notmerge_override,
            shortlist: self.candidates.iter().map(|(id, _, _)| *id).collect(),
            config_hash: self.config_hash.clone(),
        })
    }
}

pub(crate) struct RehomeShortlist {
    pub(crate) candidates: Vec<(ShortlistedCandidate, Vec<usize>)>,
    /// Contact indices ranked by donor signal, strongest first.
    pub(crate) donor_channels: Vec<usize>,
    pub(crate) pending: bool,
}

pub(crate) fn rehome_shortlist_cancellable<P: DataProvider + ApplyPhyLabel>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RehomeConfig,
    geometry: &[Contact],
    cancel: &AtomicBool,
) -> Result<Option<RehomeShortlist>, String>
where
    P::Label: PartialEq,
{
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let noise = P::label_from_op(PhyLabelOp::SetNoise);
    let p = &session.provider;
    let window = config.window(p.sample_rate(), input_high_passed(p).unwrap_or(false))?;
    scan_shortlist(session, donor, config, geometry, window, cancel, |label| {
        *label == noise
    })
}

fn scan_shortlist<P: DataProvider>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RehomeConfig,
    geometry: &[Contact],
    window: Window,
    cancel: &AtomicBool,
    is_noise: impl Fn(&P::Label) -> bool,
) -> Result<Option<RehomeShortlist>, String> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let p = &session.provider;
    let times = session.spike_times(donor);
    let mut pending = false;
    let anchor = Window {
        margin: 0,
        ..window
    };
    let donor_channels = if geometry.is_empty() {
        Vec::new()
    } else {
        let Some(channels) = live_channels(p, times, geometry, anchor, &mut pending, cancel)?
        else {
            return Ok(None);
        };
        channels
    };
    let peak = donor_channels.first().map(|&i| geometry[i]);
    let shank = peak.and_then(|contact| contact.shank);
    let mut shortlist = Vec::new();
    let parents = session.parents(donor);
    for id in (0..session.n_clusters()).map(ClusterId) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let candidate_times = session.spike_times(id);
        if id == donor
            || candidate_times.is_empty()
            || (!config.include_noise && session.label(id).as_ref().is_some_and(&is_noise))
        {
            continue;
        }
        // Direct lookup only: malformed cyclic lineage cannot recurse.
        let parent = parents.contains(&id);
        let channels = if donor_channels.is_empty() {
            Vec::new()
        } else {
            let Some(channels) =
                live_channels(p, candidate_times, geometry, anchor, &mut pending, cancel)?
            else {
                return Ok(None);
            };
            channels
        };
        let other_peak = channels.first().map(|&i| geometry[i]);
        let comparable_shank = shank.is_some() && other_peak.and_then(|c| c.shank) == shank;
        let distance_um = (|| {
            if !comparable_shank {
                return None;
            }
            let [x, y] = peak?.xy?;
            let [a, b] = other_peak?.xy?;
            Some((x - a).hypot(y - b))
        })();
        let drift = distance_um.is_some_and(|d| d <= config.drift_radius_um)
            && complementary(times, candidate_times);
        // Do not use shared channels to bypass a known different shank.
        let shared = (shank.is_none() || comparable_shank)
            && channels.iter().any(|i| donor_channels.contains(i));
        if parent
            || distance_um.is_some_and(|d| d <= config.shortlist_radius_um)
            || drift
            || (distance_um.is_none() && shared)
        {
            shortlist.push((
                ShortlistedCandidate {
                    cluster: id,
                    n_spikes: candidate_times.len(),
                    is_direct_parent: parent,
                    distance_um,
                    complementary_drift: drift,
                    shares_live_channels: shared,
                    vetoed_notmerge: veto(session, donor, id),
                    comparable_shank,
                },
                channels,
            ));
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    shortlist.sort_unstable_by(|(a, _), (b, _)| {
        b.is_direct_parent
            .cmp(&a.is_direct_parent)
            .then(
                a.distance_um
                    .unwrap_or(f32::INFINITY)
                    .total_cmp(&b.distance_um.unwrap_or(f32::INFINITY)),
            )
            .then(a.cluster.cmp(&b.cluster))
    });
    let parents = shortlist
        .iter()
        .take_while(|(c, _)| c.is_direct_parent)
        .count();
    shortlist.truncate(config.max_candidates.max(parents));
    shortlist.sort_unstable_by_key(|(c, _)| c.cluster);
    Ok(Some(RehomeShortlist {
        candidates: shortlist,
        donor_channels,
        pending,
    }))
}

/// Capture live rows and preprocessed comparison snippets while the session is
/// stable. Template fitting, calibration, row scoring and temporal checks run
/// in [`analyze_rehome`] after release.
pub fn capture_rehome_snapshot<P>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RehomeConfig,
) -> Result<RehomeSnapshot, String>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    let noise = P::label_from_op(PhyLabelOp::SetNoise);
    capture_with_labels(session, donor, config, |label| *label == noise)
}

/// Capture a coherent snapshot, stopping between candidates and trace reads on cancellation.
pub fn capture_rehome_snapshot_cancellable<P>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RehomeConfig,
    cancel: &AtomicBool,
) -> Result<Option<RehomeSnapshot>, String>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    let noise = P::label_from_op(PhyLabelOp::SetNoise);
    capture_with_labels_cancellable(session, donor, config, cancel, |label| *label == noise)
}

pub(crate) fn capture_with_labels<P: DataProvider + HasGeometry>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RehomeConfig,
    is_noise: impl Fn(&P::Label) -> bool,
) -> Result<RehomeSnapshot, String> {
    capture_with_labels_cancellable(session, donor, config, &AtomicBool::new(false), is_noise)
        .map(|snapshot| snapshot.expect("cancellation is disabled"))
}

/// Capture a coherent snapshot with a caller-provided noise-label predicate.
/// Returns `Ok(None)` when cancelled.
pub fn capture_with_labels_cancellable<P: DataProvider + HasGeometry>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RehomeConfig,
    cancel: &AtomicBool,
    is_noise: impl Fn(&P::Label) -> bool,
) -> Result<Option<RehomeSnapshot>, String> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let global_rows = session.cluster_index().global_indices(donor);
    if global_rows.is_empty() {
        return Err(format!("donor cluster {donor} is empty or out of range"));
    }
    let p = &session.provider;
    let rate = p.sample_rate();
    let highpassed = input_high_passed(p).unwrap_or(false);
    let window = config.window(rate, highpassed)?;
    let mut waveforms = WaveformEvidence {
        status: WaveformStatus::Unavailable(
            if p.stored_snippet_window().is_some() {
                "stored snippets lack a verified common channel, gain, reference, filter and alignment contract"
            } else {
                "no continuous trace or verified stored snippets"
            }
            .into(),
        ),
        pool: Vec::new(),
        comparison: Vec::new(),
        donors: Vec::new(),
        noise_mad: None,
        window,
        highpassed,
    };
    let times = session.spike_times(donor);
    let geometry = if p.has_trace() {
        contacts(session, true)?
    } else {
        Vec::new()
    };
    let Some(RehomeShortlist {
        candidates: shortlist,
        donor_channels,
        pending,
    }) = scan_shortlist(session, donor, config, &geometry, window, cancel, is_noise)?
    else {
        return Ok(None);
    };
    let shank = donor_channels.first().and_then(|&i| geometry[i].shank);

    if let Some(shank) = shank {
        let mut wanted = donor_channels;
        wanted.extend(
            shortlist
                .iter()
                .filter(|(c, _)| c.comparable_shank)
                .flat_map(|(_, ch)| ch),
        );
        for (i, contact) in geometry
            .iter()
            .enumerate()
            .filter(|(_, c)| c.shank == Some(shank))
        {
            if wanted.contains(&i) {
                waveforms.comparison.push(waveforms.pool.len());
            }
            waveforms.pool.push(contact.raw);
        }
    }
    let comparable = waveforms.pool.len() >= 2 && !waveforms.comparison.is_empty();
    let anchors_pending = pending;
    if p.has_trace() {
        waveforms.status = if comparable {
            WaveformStatus::Usable
        } else {
            WaveformStatus::Unavailable("no verified common shank reference pool".into())
        };
    }
    let high_pass = HighPass {
        sample_rate: rate,
        cutoff_hz: config.high_pass_hz,
        phase: HighPassPhase::ZeroPhase,
    };
    let mut capture = SnippetCapture {
        remaining: SNAPSHOT_ELEMENTS,
        pending,
        cancel,
    };
    let mut candidates = Vec::with_capacity(shortlist.len());
    for (info, _) in shortlist {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let id = info.cluster;
        let train = Train::capture(session, id);
        let references = if comparable && info.comparable_shank && !anchors_pending {
            // Spend the reference budget on distinct frames, not coincident spikes.
            let mut unique =
                (0..train.times.len()).filter(|&i| i == 0 || train.times[i] != train.times[i - 1]);
            let unique_count = unique.clone().count();
            let mut next = 0;
            let indices = strata(unique_count, config.max_reference_spikes).map(|rank| {
                let index = unique
                    .nth(rank - next)
                    .expect("stratum is within the distinct frames");
                next = rank + 1;
                index
            });
            let Some(references) = capture_snippets(
                p,
                indices,
                &train.times,
                &waveforms,
                high_pass,
                &mut capture,
            )?
            else {
                return Ok(None);
            };
            references
        } else {
            Vec::new()
        };
        candidates.push(Candidate {
            info,
            train,
            references,
        });
    }
    if comparable && !anchors_pending {
        let Some(donors) = capture_snippets(
            p,
            0..times.len(),
            times,
            &waveforms,
            high_pass,
            &mut capture,
        )?
        else {
            return Ok(None);
        };
        waveforms.donors = donors.into_iter().map(|(_, snippet)| snippet).collect();
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    if capture.pending {
        waveforms.status = WaveformStatus::PendingRemote;
        waveforms.donors.clear();
        for candidate in &mut candidates {
            candidate.references.clear();
        }
    } else if waveforms.status == WaveformStatus::Usable {
        waveforms.noise_mad = estimate_snapshot_noise(&waveforms, &candidates, config.noise_floor);
        if waveforms.noise_mad.is_none() {
            waveforms.status = WaveformStatus::Unavailable("no usable waveform baseline".into());
        }
    }
    let basis_set = RehomeBasisSet::capture(
        session,
        donor,
        config,
        candidates.iter().map(|c| c.info.cluster),
    )?;
    let snapshot = RehomeSnapshot {
        config: config.clone(),
        rate,
        trace_provenance: p.trace_provenance(),
        refractory: *session.refractory(),
        donor,
        global_rows: global_rows.to_vec(),
        donor_train: Train::capture(session, donor),
        candidates,
        basis_set,
        waveforms,
    };
    Ok((!cancel.load(Ordering::Relaxed)).then_some(snapshot))
}

type Snippet = Box<[f32]>;
type IndexedSnippets = Vec<(usize, Option<Snippet>)>;

struct SnippetCapture<'a> {
    remaining: usize,
    pending: bool,
    cancel: &'a AtomicBool,
}

fn capture_snippets<P: DataProvider>(
    p: &P,
    mut indices: impl ExactSizeIterator<Item = usize>,
    times: &[SampleIndex],
    waveforms: &WaveformEvidence,
    high_pass: HighPass,
    capture: &mut SnippetCapture<'_>,
) -> Result<Option<IndexedSnippets>, String> {
    const BATCH_SIZE: usize = 256;
    let snippet = waveforms.window.snippet();
    let per_snippet = snippet.len() * waveforms.comparison.len();
    let n_channels = p.n_channels();
    let request = waveforms.window.requests(p);
    let full_shank = waveforms.pool.iter().copied().eq(0..n_channels);
    let capacity = indices.len().min(BATCH_SIZE);
    if capacity != 0 {
        let extra_channels = if full_shank { 0 } else { waveforms.pool.len() };
        check_raw_window_budget(
            waveforms.window.frames(),
            n_channels as usize,
            extra_channels,
        )?;
    }
    let mut batch = Vec::with_capacity(capacity);
    let mut windows = Vec::with_capacity(capacity);
    let mut out = Vec::new();
    loop {
        if capture.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        batch.clear();
        batch.extend(
            indices
                .by_ref()
                .take(BATCH_SIZE)
                .map(|i| (i, request(times[i]))),
        );
        if batch.is_empty() {
            break;
        }
        windows.clear();
        windows.extend(batch.iter().filter_map(|&(_, w)| w));
        capture.remaining = windows
            .len()
            .checked_mul(per_snippet)
            .and_then(|elements| capture.remaining.checked_sub(elements))
            .ok_or("re-home comparison snippets exceed the snapshot budget")?;
        p.prefetch(&windows);
        for &(i, request) in &batch {
            let samples = if let Some((start, len)) = request {
                if capture.cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let Some(values) = read_window(p, start, len)? else {
                    capture.pending = true;
                    // Finish prefetched batches so a mirror can warm the whole capture in one call.
                    out.push((i, None));
                    continue;
                };
                let shank = if full_shank {
                    values
                } else {
                    values
                        .chunks_exact(n_channels as usize)
                        .flat_map(|frame| waveforms.pool.iter().map(|&ch| frame[ch as usize]))
                        .collect()
                };
                preprocess_shank_window_and_slice(
                    &shank,
                    waveforms.pool.len(),
                    &waveforms.comparison,
                    snippet.clone(),
                    Some(high_pass),
                    waveforms.highpassed,
                )
                .map(Vec::into_boxed_slice)
            } else {
                None
            };
            out.push((i, samples));
        }
    }
    Ok(Some(out))
}

fn estimate_snapshot_noise(
    waveforms: &WaveformEvidence,
    candidates: &[Candidate],
    noise_floor: f32,
) -> Option<Vec<f32>> {
    // Use the outer pre-event baseline, not the waveform trough or settling frames.
    let nc = waveforms.comparison.len();
    let baseline_width = (waveforms.window.pre / 2).max(1) * nc;
    let baseline: Vec<_> = candidates
        .iter()
        .flat_map(|c| c.references.iter().filter_map(|(_, v)| v.as_deref()))
        .chain(
            waveforms
                .donors
                .iter()
                .flatten()
                .take(64)
                .map(|v| v.as_ref()),
        )
        .flat_map(|v| v[..baseline_width].iter().copied())
        .collect();
    estimate_channel_noise_mad(&baseline, nc, noise_floor)
}

/// Capture then analyze without a host. Call capture and analyze separately
/// when the session is behind a lock.
pub fn rehome_cluster<P>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RehomeConfig,
) -> Result<RehomeReport, String>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    capture_rehome_snapshot(session, donor, config).map(|snapshot| analyze_rehome(&snapshot))
}

impl RehomeSnapshot {
    fn basis(&self, candidate: &Candidate, selected_global_rows: &[u32]) -> Option<RehomeBasis> {
        self.basis_set
            .basis_for(candidate.info.cluster, selected_global_rows)
    }
}

/// Build and apply a single checked edit under the host's write guard.
pub fn apply_rehome<P: DataProvider + ApplyPhyLabel>(
    host: &SessionHost<P>,
    actor: Actor,
    plan: &RehomeCommitPlan,
) -> Result<RehomeCommitOutcome, RehomeCommitError> {
    apply_rehome_with_event(host, actor, plan).map(|(outcome, _)| outcome)
}

pub(crate) fn apply_rehome_with_event<P: DataProvider + ApplyPhyLabel>(
    host: &SessionHost<P>,
    actor: Actor,
    plan: &RehomeCommitPlan,
) -> Result<(RehomeCommitOutcome, HostEvent), RehomeCommitError> {
    let agent = matches!(actor, Actor::Agent { .. });
    let mut outcome = None;
    let mut refusal = None;
    let event = host
        .apply_built(actor, |s| {
            let built = if agent && host.policy() == AgentPolicy::ProposeOnly {
                Err(RehomeCommitError::ProposeOnly)
            } else {
                build_rehome(s, plan)
            };
            match built {
                Ok((cmd, applied)) => {
                    outcome = Some(applied);
                    Ok(Some(cmd))
                }
                Err(e) => {
                    refusal = Some(e);
                    Ok(None)
                }
            }
        })
        .map_err(RehomeCommitError::Apply)?;
    match (event, outcome, refusal) {
        (Some(ev), Some(outcome), _) => Ok((outcome, ev)),
        (_, _, Some(e)) => Err(e),
        _ => unreachable!("build either supplies one command or records its refusal"),
    }
}

pub(crate) fn validate_rehome_basis<'a, P: DataProvider>(
    session: &'a Session<P>,
    basis: &RehomeBasis,
) -> Result<&'a [u32], RehomeCommitError> {
    use RehomeCommitError::StaleBasis;
    let (donor, destination) = (basis.donor, basis.destination);
    let index = session.cluster_index();
    let live = index.global_indices(donor);
    if session.provider.identity_bytes() != basis.dataset_identity {
        return Err(StaleBasis("dataset identity changed"));
    }
    if live.is_empty() || basis_of(live) != basis.donor_basis {
        return Err(StaleBasis("donor membership changed"));
    }
    let dest_rows = index.global_indices(destination);
    if donor == destination || dest_rows.is_empty() || basis_of(dest_rows) != basis.dest_basis {
        return Err(StaleBasis("destination membership changed"));
    }
    if !basis.shortlist.windows(2).all(|w| w[0] < w[1])
        || basis.shortlist.contains(&donor)
        || basis.shortlist.binary_search(&destination).is_err()
    {
        return Err(StaleBasis("invalid shortlist"));
    }
    let live_basis: Vec<_> = basis
        .shortlist
        .iter()
        .map(|&id| {
            (
                id,
                basis_of(index.global_indices(id)),
                veto(session, donor, id),
            )
        })
        .collect();
    let live_digest = digest(
        session.metrics_version(),
        &basis.config_hash,
        basis.allow_notmerge_override,
        live_basis
            .iter()
            .map(|(id, b, vetoed)| (*id, b.as_str(), *vetoed)),
    );
    if live_digest != basis.shortlist_digest {
        return Err(StaleBasis("shortlist, tags or metrics changed"));
    }
    if veto(session, donor, destination) && !basis.allow_notmerge_override {
        return Err(RehomeCommitError::NotMergeVeto { donor, destination });
    }
    Ok(live)
}

fn build_rehome<P: DataProvider>(
    session: &Session<P>,
    plan: &RehomeCommitPlan,
) -> Result<(CurationCommand, RehomeCommitOutcome), RehomeCommitError> {
    use RehomeCommitError::InvalidSelection;
    let live = validate_rehome_basis(session, &plan.basis)?;
    let (donor, destination) = (plan.basis.donor, plan.basis.destination);
    let selected = &plan.selected_global_rows;
    if selected.is_empty()
        || selected.len() > live.len()
        || !selected.windows(2).all(|w| w[0] < w[1])
        || basis_of(selected) != plan.basis.selection_basis
    {
        return Err(InvalidSelection);
    }
    let (cmd, kind) = if selected == live {
        (
            CurationCommand::Merge {
                sources: vec![donor],
                target: destination,
            },
            RehomeCommitKind::WholeMerge,
        )
    } else {
        let mut spike_idx = Vec::with_capacity(selected.len());
        let mut next = 0;
        for global in selected {
            next += live[next..].partition_point(|r| r < global);
            if live.get(next) != Some(global) {
                return Err(InvalidSelection);
            }
            spike_idx.push(next as u32);
            next += 1;
        }
        let child = ClusterId(session.n_clusters());
        let cmd = CurationCommand::Batch {
            children: vec![
                CurationCommand::Split {
                    cluster: donor,
                    spike_idx,
                    new_cluster: child,
                    by: plan.method.clone(),
                },
                CurationCommand::Merge {
                    sources: vec![child],
                    target: destination,
                },
            ],
        };
        (
            cmd,
            RehomeCommitKind::PartialSplitMerge { temp_child: child },
        )
    };
    Ok((
        cmd,
        RehomeCommitOutcome {
            kind,
            moved_count: selected.len(),
            remainder_count: live.len() - selected.len(),
            destination,
        },
    ))
}

/// Score a coherent snapshot without accessing the provider or taking a session lock.
pub fn analyze_rehome(snapshot: &RehomeSnapshot) -> RehomeReport {
    analyze_rehome_cancellable(snapshot, &AtomicBool::new(false)).expect("cancellation is disabled")
}

/// Score a coherent snapshot, returning `None` when cancelled.
pub fn analyze_rehome_cancellable(
    snapshot: &RehomeSnapshot,
    cancel: &AtomicBool,
) -> Option<RehomeReport> {
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let waveforms = &snapshot.waveforms;
    let config = &snapshot.config;
    let mut report = RehomeReport {
        donor: snapshot.donor,
        donor_spikes: snapshot.global_rows.len(),
        provenance: serde_json::json!({
            "trace": snapshot.trace_provenance,
            "sample_rate_hz": snapshot.rate,
            "input_highpassed": waveforms.highpassed,
            "reference": "shank_median",
            "applied_high_pass_hz": (!waveforms.highpassed).then_some(config.high_pass_hz),
            "window_pre_samples": waveforms.window.pre,
            "window_post_samples": waveforms.window.post,
            "filter_settling_samples": waveforms.window.margin,
            "config": config,
        }),
        shortlist: snapshot.candidates.iter().map(|c| c.info.clone()).collect(),
        waveform_status: waveforms.status.clone(),
        available_waveforms: 0,
        comparison_raw_channels: waveforms
            .comparison
            .iter()
            .map(|&i| waveforms.pool[i])
            .collect(),
        reference_raw_channels: waveforms.pool.clone(),
        verdict: RehomeVerdict::InsufficientEvidence,
        best: None,
        runner_up: None,
        candidates: snapshot
            .candidates
            .iter()
            .map(|c| RehomeCandidateReport {
                cluster: c.info.cluster,
                mean_waveform_distance: None,
                n_calibration_spikes: 0,
                evaluated_rows: 0,
                waveform_votes: 0,
                temporal: None,
                merged: None,
                donor_remainder: None,
                merged_exposure_samples: None,
                overlap_exposure_samples: None,
            })
            .collect(),
        warnings: Vec::new(),
        rows: Vec::new(),
        basis: None,
        selected_global_rows: Vec::new(),
    };
    if let Some(sigma) = &waveforms.noise_mad {
        analyze_trace(snapshot, sigma, &mut report, cancel)?;
    }
    if report.rows.is_empty() {
        report.rows = snapshot
            .global_rows
            .iter()
            .map(|&global_row| RowEvidence::Unavailable { global_row })
            .collect();
    }
    match report.waveform_status {
        WaveformStatus::Usable => {}
        WaveformStatus::PendingRemote => report.warnings.push(RehomeWarning::PendingRemoteTrace),
        WaveformStatus::Unavailable(_) => report.warnings.push(RehomeWarning::WaveformUnavailable),
    }
    if report.shortlist.iter().any(|c| c.vetoed_notmerge) {
        report.warnings.push(RehomeWarning::NotMergeVeto);
    }
    (!cancel.load(Ordering::Relaxed)).then_some(report)
}

fn analyze_trace(
    snapshot: &RehomeSnapshot,
    sigma: &[f32],
    report: &mut RehomeReport,
    cancel: &AtomicBool,
) -> Option<()> {
    let waveforms = &snapshot.waveforms;
    let config = &snapshot.config;
    let mut trains = Vec::with_capacity(snapshot.candidates.len());
    for candidate in &snapshot.candidates {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        trains.push(
            candidate
                .train
                .times
                .iter()
                .map(|t| t.0)
                .collect::<Vec<_>>(),
        );
    }
    let seconds_to_samples = |s: f64| (s * f64::from(snapshot.rate)).round() as u64;
    let template = TemplateParams {
        bin_width_samples: seconds_to_samples(config.template_bin_s),
        max_drift_gap_samples: seconds_to_samples(config.max_drift_gap_s),
        max_lag: samples(snapshot.rate, config.max_lag_ms),
    };
    let mut models = Vec::new();
    for (i, candidate) in snapshot.candidates.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let snippets: Vec<_> = candidate
            .references
            .iter()
            .filter_map(|(j, v)| Some((trains[i][*j], v.as_deref()?)))
            .collect();
        if let Some(model) = CandidateWaveformModel::fit(
            candidate.info.cluster,
            &trains[i],
            &snippets,
            sigma,
            template,
        ) {
            report.candidates[i].n_calibration_spikes =
                model.calibration().map_or(0, |c| c.n_spikes);
            models.push(model);
        }
    }
    let donors: Vec<_> = snapshot
        .global_rows
        .iter()
        .zip(&snapshot.donor_train.times)
        .zip(&waveforms.donors)
        .map(|((&global_row, &sample), snippet)| DonorRow {
            global_row,
            sample: sample.0,
            snippet: snippet.as_deref(),
            distinct_event_features: None,
        })
        .collect();
    let score = RehomeScoreConfig {
        window_pre: waveforms.window.pre as u64,
        window_post: waveforms.window.post as u64,
        ..config.score
    };
    let Some(evidence) = score_donor_spikes_cancellable(&donors, &models, score, cancel) else {
        return (!cancel.load(Ordering::Relaxed)).then_some(());
    };
    report.available_waveforms = evidence.n_available_waveforms;
    report.rows = evidence.rows;
    let (mut verdict, selected) = match evidence.verdict {
        WaveformVerdict::WholeMatch { target } => (
            RehomeVerdict::WholeMatch,
            Some((target, snapshot.global_rows.clone())),
        ),
        WaveformVerdict::PartialMatch {
            target,
            selected_global_rows,
            collision_excluded_rows,
        } => {
            if !collision_excluded_rows.is_empty() {
                report
                    .warnings
                    .push(RehomeWarning::CollisionFlaggedRowsExcluded);
            }
            (
                RehomeVerdict::PartialMatch,
                Some((target, selected_global_rows)),
            )
        }
        WaveformVerdict::Ambiguous => (RehomeVerdict::Ambiguous, None),
        WaveformVerdict::NoConfidentMatch
            if models.is_empty() && !snapshot.candidates.is_empty() =>
        {
            (RehomeVerdict::InsufficientEvidence, None)
        }
        WaveformVerdict::NoConfidentMatch => (RehomeVerdict::NoConfidentMatch, None),
        WaveformVerdict::InsufficientEvidence => (RehomeVerdict::InsufficientEvidence, None),
    };
    let mut assigned = vec![Vec::new(); snapshot.candidates.len()];
    let mut drift = false;
    let mut tied = false;
    let mut collisions = false;
    for row in &report.rows {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        if let RowEvidence::Assessed {
            global_row,
            assignment,
            fits,
        } = row
        {
            drift |= *assignment == RowAssignment::DriftExtrapolation;
            tied |= *assignment == RowAssignment::UnresolvedTied;
            for fit in fits {
                let i = snapshot
                    .candidates
                    .binary_search_by_key(&fit.target, |c| c.info.cluster)
                    .expect("models come from the shortlist");
                let entry = &mut report.candidates[i];
                if let Some(w) = fit.waveform {
                    *entry.mean_waveform_distance.get_or_insert(0.0) += w.distance;
                    entry.evaluated_rows += 1;
                }
                if *assignment == RowAssignment::Assigned(fit.target) {
                    entry.waveform_votes += usize::from(!fit.collision_with_candidate);
                    assigned[i].push(*global_row);
                    collisions |= fit.collision_with_candidate;
                }
            }
        }
    }
    for (flag, warning) in [
        (drift, RehomeWarning::DriftExtrapolation),
        (tied, RehomeWarning::TiedRowsUnresolved),
        (collisions, RehomeWarning::CollisionFlaggedRowsExcluded),
    ] {
        if flag && !report.warnings.contains(&warning) {
            report.warnings.push(warning);
        }
    }
    let mut ranked = Vec::new();
    for (i, entry) in report.candidates.iter_mut().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        if let Some(mean) = &mut entry.mean_waveform_distance {
            *mean /= entry.evaluated_rows as f64;
            ranked.push(i);
        }
        let rows = selected
            .as_ref()
            .filter(|(id, _)| *id == entry.cluster)
            .map_or(assigned[i].as_slice(), |(_, rows)| rows.as_slice());
        if !rows.is_empty() {
            evaluate_selection(snapshot, &snapshot.candidates[i], &trains[i], rows, entry);
        }
    }
    ranked.sort_unstable_by(|&a, &b| {
        let [a, b] = [a, b].map(|i| &report.candidates[i]);
        let proposed =
            |c: &RehomeCandidateReport| selected.as_ref().is_some_and(|(id, _)| *id == c.cluster);
        proposed(b)
            .cmp(&proposed(a))
            .then(b.waveform_votes.cmp(&a.waveform_votes))
            .then(
                a.mean_waveform_distance
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b.mean_waveform_distance.unwrap_or(f64::INFINITY)),
            )
            .then(a.cluster.cmp(&b.cluster))
    });
    if let Some(&i) = ranked.first() {
        let best = &report.candidates[i];
        report.best = Some(best.cluster);
        report.runner_up = ranked.get(1).map(|&j| report.candidates[j].cluster);
        if let Some(temporal) = best.temporal {
            if temporal.near_zero_coincidences > 0 {
                report.warnings.push(RehomeWarning::PotentialDuplicates);
            }
            match temporal.status {
                TemporalStatus::Contradicts => verdict = RehomeVerdict::ContradictedByTemporal,
                TemporalStatus::Uninformative { .. } => report
                    .warnings
                    .push(RehomeWarning::UninformativeTemporalOverlap),
                TemporalStatus::Consistent => {}
            }
        }
        let candidate = &snapshot.candidates[i];
        if let Some((target, rows)) = selected {
            if target == candidate.info.cluster {
                if candidate.info.vetoed_notmerge && !config.allow_notmerge_override {
                    verdict = RehomeVerdict::NotMergeVeto;
                }
                if matches!(
                    verdict,
                    RehomeVerdict::WholeMatch | RehomeVerdict::PartialMatch
                ) {
                    report.basis = snapshot.basis(candidate, &rows);
                    report.selected_global_rows = rows;
                }
            }
        }
    }
    report.verdict = verdict;
    Some(())
}

fn evaluate_selection(
    snapshot: &RehomeSnapshot,
    candidate: &Candidate,
    candidate_samples: &[u64],
    selected: &[u32],
    entry: &mut RehomeCandidateReport,
) {
    let donor = &snapshot.donor_train;
    let mut selected = selected.iter().copied().peekable();
    let mut moved = (Vec::new(), Vec::new());
    let mut remainder = (Vec::new(), Vec::new());
    for (i, (&row, &time)) in snapshot.global_rows.iter().zip(&donor.times).enumerate() {
        let (times, amps) = if selected.next_if_eq(&row).is_some() {
            &mut moved
        } else {
            &mut remainder
        };
        times.push(time);
        if let Some(&amp) = donor.amps.get(i) {
            amps.push(amp);
        }
    }
    let dest = &candidate.train;
    let overlap = donor.span.intersect(&dest.span);
    let union = donor.span.union_with([&dest.span]);
    let epochs: Vec<_> = overlap.intervals().map(|(lo, hi)| lo.0..hi.0).collect();
    let moved_samples: Vec<_> = moved.0.iter().map(|t| t.0).collect();
    entry.temporal = eval_rehome_temporal(
        &moved_samples,
        candidate_samples,
        f64::from(snapshot.rate),
        &epochs,
        snapshot.config.temporal,
    );
    let windows = RefractoryWindows::Session(&snapshot.refractory);
    let mut merged = eval_trains_with(
        &[(&moved.0, &moved.1), (&dest.times, &dest.amps)],
        snapshot.rate,
        union.clone(),
        windows,
    );
    merged.ids = vec![snapshot.donor.0, candidate.info.cluster.0];
    entry.merged = Some(merged);
    entry.donor_remainder = Some(unit_stats_with(
        &remainder.0,
        &remainder.1,
        snapshot.rate,
        donor.span.clone(),
        windows,
    ));
    entry.merged_exposure_samples = Some(union.recorded_samples());
    entry.overlap_exposure_samples = Some(overlap.recorded_samples());
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use sorrel_io::{
        ChannelId, RawFile, SpanSource, TraceDtype, TraceSamples, TraceSlice, UnitAnnotation,
    };
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    const DONOR: ClusterId = ClusterId(0);
    const DEST: ClusterId = ClusterId(1);
    const RUNNER: ClusterId = ClusterId(2);
    const OTHER: ClusterId = ClusterId(3);
    const N_CHANNELS: usize = 9;
    const END: usize = 12_000;

    #[derive(Clone, Copy)]
    enum Shape {
        Main(f32),
        Shifted,
        Other,
        Far,
    }

    type Event = (usize, Shape);

    pub(crate) struct Fixture {
        times: Vec<Vec<SampleIndex>>,
        trace: Vec<f32>,
        labels: Vec<u8>,
        annotations: Vec<UnitAnnotation>,
        tags: Vec<Vec<String>>,
        spans: Vec<SessionSpan>,
        path: Option<PathBuf>,
        id: u8,
        missing: bool,
        pending: bool,
        stored: bool,
        highpassed: bool,
        reads: AtomicUsize,
        cancel_after_reads: Option<(usize, Arc<AtomicBool>)>,
    }

    impl DataProvider for Fixture {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            10_000.0
        }
        fn n_channels(&self) -> u32 {
            N_CHANNELS as u32
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(END as u64)
        }
        fn n_clusters(&self) -> u32 {
            self.times.len() as u32
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            self.times.get(c.idx()).map_or(&[], Vec::as_slice)
        }
        fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
            let count = self.reads.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some((limit, cancel)) = &self.cancel_after_reads {
                if count == *limit {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            let lo = start.0 as usize * N_CHANNELS;
            TraceSlice {
                start,
                n_channels: self.n_channels(),
                samples: TraceSamples::F32(if self.pending || self.missing {
                    &[]
                } else {
                    &self.trace[lo..lo + len as usize * N_CHANNELS]
                }),
            }
        }
        fn has_trace(&self) -> bool {
            !self.missing
        }
        fn raw_file(&self) -> Option<RawFile> {
            (!self.missing).then(|| RawFile {
                path: PathBuf::new(),
                dtype: TraceDtype::F32,
                offset: 0,
                hp_filtered: self.highpassed,
            })
        }
        fn phy_dir(&self) -> Option<&Path> {
            self.path.as_deref()
        }
        fn stored_snippet_window(&self) -> Option<(u32, u32)> {
            self.stored.then_some((6, 10))
        }
        fn initial_labels(&self) -> Vec<u8> {
            self.labels.clone()
        }
        fn initial_annotations(&self) -> Vec<UnitAnnotation> {
            self.annotations.clone()
        }
        fn initial_tags(&self) -> Vec<Vec<String>> {
            self.tags.clone()
        }
        fn unit_span(&self, c: ClusterId) -> SessionSpan {
            self.spans
                .get(c.idx())
                .cloned()
                .unwrap_or_else(|| self.session_span())
        }
        fn identity_bytes(&self) -> Vec<u8> {
            vec![self.id]
        }
    }

    impl HasGeometry for Fixture {
        fn channel_positions(&self) -> &[[f32; 2]] {
            &[
                [0., 0.],
                [0., 30.],
                [0., 60.],
                [0., 90.],
                [0., 120.],
                [0., 150.],
                [0., 180.],
                [0., 0.],
                [0., 30.],
                [0., 60.],
            ]
        }
        fn channel_shanks(&self) -> &[u32] {
            &[0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
        }
        fn channel_map(&self) -> &[ChannelId] {
            &[
                ChannelId(5),
                ChannelId(1),
                ChannelId(3),
                ChannelId(0),
                ChannelId(2),
                ChannelId(4),
                ChannelId(6),
                ChannelId(7),
                ChannelId(8),
                ChannelId(u32::MAX),
            ]
        }
    }

    impl ApplyPhyLabel for Fixture {
        fn label_from_op(op: PhyLabelOp) -> u8 {
            op as u8
        }
    }

    fn unit(start: usize, n: usize, step: usize, shape: Shape) -> Vec<Event> {
        (0..n).map(|i| (start + i * step, shape)).collect()
    }

    fn fixture(mut events: Vec<Vec<Event>>) -> Fixture {
        let mut rng = 9343583_u32;
        let mut noise = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((rng >> 24) as f32 - 127.5) * 0.0007
        };
        let mut trace: Vec<_> = (0..END)
            .flat_map(|t| {
                let common = ((t % 11) as f32 - 5.0) * 0.2;
                [(); N_CHANNELS].map(|_| common + noise())
            })
            .collect();
        let n = events.len();
        let times = events
            .iter_mut()
            .map(|cluster| {
                cluster.sort_unstable_by_key(|&(t, _)| t);
                cluster
                    .iter()
                    .map(|&(t, shape)| {
                        let (ch, second, amplitude, wave) = match shape {
                            Shape::Main(a) => (5, 1, a, [0.0, -0.5, -1.0, 0.35, 0.2]),
                            Shape::Shifted => (1, 3, 5.0, [0.0, -0.5, -1.0, 0.35, 0.2]),
                            Shape::Other => (5, 3, 5.0, [0.0, 0.5, 0.1, -1.0, 0.4]),
                            Shape::Far => (7, 8, 6.0, [0.0, -0.5, -1.0, 0.35, 0.2]),
                        };
                        for (i, w) in wave.into_iter().enumerate() {
                            let frame = (t + i - 2) * N_CHANNELS;
                            trace[frame + ch] += amplitude * w;
                            trace[frame + second] += amplitude * w * 0.45;
                        }
                        SampleIndex(t as u64)
                    })
                    .collect()
            })
            .collect();
        Fixture {
            times,
            trace,
            labels: vec![0; n],
            annotations: vec![UnitAnnotation::default(); n],
            tags: vec![Vec::new(); n],
            spans: Vec::new(),
            path: None,
            id: 1,
            missing: false,
            pending: false,
            stored: false,
            highpassed: true,
            reads: AtomicUsize::new(0),
            cancel_after_reads: None,
        }
    }

    pub(crate) fn sparse_fixture() -> Fixture {
        // The three same-shank trains use distinct phases of the 75-sample
        // period. At equal timestamps, their waveforms would add in the trace.
        fixture(vec![
            unit(1_031, 12, 150, Shape::Main(5.0)),
            unit(1_081, 32, 75, Shape::Main(5.0)),
            unit(1_056, 32, 75, Shape::Other),
            unit(1_118, 32, 75, Shape::Far),
        ])
    }

    pub(crate) fn mixed_fixture() -> Session<Fixture> {
        let mut donor = unit(1_031, 12, 150, Shape::Main(5.0));
        donor.extend(unit(1_065, 12, 150, Shape::Other));
        // Nearest matching donor/destination spikes are 25 samples apart,
        // beyond the 20-sample refractory window.
        Session::in_memory(fixture(vec![donor, unit(1_081, 32, 75, Shape::Main(5.0))]))
    }

    #[test]
    fn janus_segment_edges_are_not_live_anchors_or_pending_reads() {
        let (_dir, session) = crate::raw_waveform::janus_session();
        let p = &session.provider;
        let geometry = contacts(&session, true).unwrap();
        let window = RehomeConfig::default()
            .window(p.sample_rate(), true)
            .unwrap();
        let mut pending = false;
        let channels = live_channels(
            p,
            &[SampleIndex(8189), SampleIndex(8192)],
            &geometry,
            window,
            &mut pending,
            &AtomicBool::new(false),
        )
        .unwrap()
        .unwrap();
        assert!(channels.is_empty());
        assert!(!pending);
    }

    #[test]
    fn janus_shortlist_ignores_the_inactive_high_pass_cutoff() {
        let (_dir, session) = crate::raw_waveform::janus_session();
        let geometry = contacts(&session, true).unwrap();
        let config = RehomeConfig {
            high_pass_hz: 0.0,
            ..RehomeConfig::default()
        };
        let cancel = AtomicBool::new(false);
        let shortlist = rehome_shortlist_cancellable(&session, DONOR, &config, &geometry, &cancel)
            .unwrap()
            .unwrap();
        assert_eq!(shortlist.donor_channels.first(), Some(&0));
        assert!(!shortlist.pending);
    }

    #[test]
    fn janus_rehome_uses_complete_snippets_without_a_second_high_pass() {
        let (_dir, session) = crate::raw_waveform::janus_session();
        let snapshot = capture_rehome_snapshot(&session, DONOR, &RehomeConfig::default()).unwrap();
        let report = analyze_rehome(&snapshot);
        assert_eq!(report.waveform_status, WaveformStatus::Usable);
        assert_eq!((report.available_waveforms, report.donor_spikes), (3, 5));
        assert_eq!(report.provenance["input_highpassed"], true);
        assert_eq!(
            report.provenance.get("applied_high_pass_hz"),
            Some(&serde_json::Value::Null)
        );
        assert_eq!(report.provenance["filter_settling_samples"], 0);

        // At tick 1024 the left shank is [-58.625, -33.375] µV before CMR.
        let first = snapshot.waveforms.donors[0].as_deref().unwrap();
        let center = snapshot.waveforms.window.pre * 2;
        assert_eq!(&first[center..center + 2], &[-12.625, 12.625]);
    }

    #[test]
    fn rehome_cancellation_stops_trace_reads_mid_batch() {
        let mut session = mixed_fixture();
        let config = RehomeConfig::default();
        let cancel = Arc::new(AtomicBool::new(true));
        assert!(
            capture_rehome_snapshot_cancellable(&session, DONOR, &config, &cancel)
                .unwrap()
                .is_none()
        );
        assert_eq!(session.provider.reads.load(Ordering::Relaxed), 0);

        // Read both sets of anchors, then cancel from the first reference window.
        let limit = 2 * ANCHORS + 1;
        cancel.store(false, Ordering::Relaxed);
        session.provider.cancel_after_reads = Some((limit, Arc::clone(&cancel)));
        assert!(
            capture_rehome_snapshot_cancellable(&session, DONOR, &config, &cancel)
                .unwrap()
                .is_none()
        );
        assert_eq!(session.provider.reads.load(Ordering::Relaxed), limit);

        let snapshot = capture_rehome_snapshot(&session, DONOR, &config).unwrap();
        assert!(analyze_rehome_cancellable(&snapshot, &cancel).is_none());
    }

    fn inspect(s: &Session<Fixture>, config: &RehomeConfig) -> RehomeReport {
        let snapshot = capture_rehome_snapshot(s, DONOR, config).unwrap();
        fn require_send<T: Send>(_: &T) {}
        require_send(&snapshot);
        let report = analyze_rehome(&snapshot);
        let ids: Vec<_> = report
            .rows
            .iter()
            .map(|row| match row {
                RowEvidence::Assessed { global_row, .. }
                | RowEvidence::Unavailable { global_row } => *global_row,
            })
            .collect();
        assert_eq!(ids, s.cluster_index().global_indices(DONOR));
        report
    }

    fn truth_rows(s: &Session<Fixture>, keep: impl Fn(u64) -> bool) -> Vec<u32> {
        s.cluster_index()
            .global_indices(DONOR)
            .iter()
            .copied()
            .zip(s.spike_times(DONOR))
            .filter_map(|(row, t)| keep(t.0).then_some(row))
            .collect()
    }

    fn assert_verdict(name: &str, report: &RehomeReport, expected: RehomeVerdict, rows: &[u32]) {
        eprintln!(
            "{name}: {:?}, donor={}, usable={}, selected={}, best={:?}, runner-up={:?}",
            report.verdict,
            report.donor_spikes,
            report.available_waveforms,
            report.selected_global_rows.len(),
            report.best,
            report.runner_up
        );
        assert_eq!(report.verdict, expected, "{name}: {:?}", report.candidates);
        assert_eq!(report.selected_global_rows, rows, "{name}");
        assert_eq!(report.basis.is_some(), !rows.is_empty(), "{name}");
    }

    struct PulseFixture {
        dir: tempfile::TempDir,
        times: [Vec<SampleIndex>; 2],
        channels: u32,
        frames: u64,
        highpassed: bool,
        forbid_io: bool,
    }

    impl DataProvider for PulseFixture {
        type Label = u8;

        fn sample_rate(&self) -> f32 {
            30_000.0
        }
        fn n_channels(&self) -> u32 {
            self.channels
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(self.frames)
        }
        fn n_clusters(&self) -> u32 {
            2
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            &self.times[c.idx()]
        }
        fn prefetch(&self, _windows: &[(SampleIndex, u32)]) {
            assert!(!self.forbid_io, "oversized window was prefetched");
        }
        fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
            assert!(!self.forbid_io, "oversized window was read");
            let mut values = vec![0.0; len as usize * self.channels as usize];
            let end = SampleIndex(start.0 + u64::from(len));
            for times in &self.times {
                let first = times.partition_point(|&t| t < start);
                for t in times[first..].iter().take_while(|&&t| t < end) {
                    values[(t.0 - start.0) as usize * self.channels as usize] = -1000.0;
                }
            }
            TraceSlice {
                start,
                n_channels: self.channels,
                samples: TraceSamples::OwnedF32(values),
            }
        }
        fn initial_labels(&self) -> Vec<Self::Label> {
            vec![0; self.times.len()]
        }
        fn raw_file(&self) -> Option<RawFile> {
            Some(RawFile {
                path: PathBuf::new(),
                dtype: TraceDtype::F32,
                offset: 0,
                hp_filtered: self.highpassed,
            })
        }
        fn phy_dir(&self) -> Option<&Path> {
            Some(self.dir.path())
        }
    }

    impl HasGeometry for PulseFixture {
        fn channel_positions(&self) -> &[[f32; 2]] {
            &[]
        }
    }

    impl ApplyPhyLabel for PulseFixture {
        fn label_from_op(op: PhyLabelOp) -> u8 {
            op as u8
        }
    }

    fn pulse_fixture(
        donor: impl IntoIterator<Item = u64>,
        offset: u64,
        channels: u32,
        frames: u64,
        highpassed: bool,
        shank_ids: serde_json::Value,
    ) -> PulseFixture {
        let dir = tempfile::tempdir().unwrap();
        let probe = serde_json::json!({"probes": [{
            "contact_positions": (0..channels).map(|i| [0, i * 20]).collect::<Vec<_>>(),
            "device_channel_indices": (0..channels).collect::<Vec<_>>(),
            "shank_ids": shank_ids,
        }]});
        std::fs::write(dir.path().join("probe.json"), probe.to_string()).unwrap();
        let donor: Vec<_> = donor.into_iter().map(SampleIndex).collect();
        let recipient = donor.iter().map(|t| SampleIndex(t.0 + offset)).collect();
        PulseFixture {
            dir,
            times: [donor, recipient],
            channels,
            frames,
            highpassed,
            forbid_io: false,
        }
    }

    #[test]
    fn sparse_refractory_lookalike_is_not_a_whole_match() {
        let fixture = pulse_fixture(
            [15_000, 45_000, 75_000, 105_000],
            40,
            4,
            120_000,
            true,
            serde_json::json!([0, 0, 0, 0]),
        );
        let report = rehome_cluster(
            &Session::in_memory(fixture),
            DONOR,
            &RehomeConfig::default(),
        )
        .unwrap();
        assert_verdict(
            "sparse refractory lookalike",
            &report,
            RehomeVerdict::ContradictedByTemporal,
            &[],
        );
        let temporal = report.candidates[0].temporal.unwrap();
        assert_eq!(temporal.donor_spikes_violating, 4);
        assert!((temporal.expected_coincidences - 0.016).abs() < 1e-12);
        assert_eq!(temporal.status, TemporalStatus::Contradicts);
    }

    #[test]
    fn coincident_candidate_spikes_do_not_use_up_the_reference_budget() {
        let mut fixture = pulse_fixture(
            [2000, 3000, 4000],
            300,
            4,
            5000,
            true,
            serde_json::json!([0, 0, 0, 0]),
        );
        fixture.times[DEST.idx()] = [1000, 1000, 1100, 1200].map(SampleIndex).to_vec();
        let config = RehomeConfig {
            max_reference_spikes: 3,
            ..RehomeConfig::default()
        };
        let snapshot =
            capture_rehome_snapshot(&Session::in_memory(fixture), DONOR, &config).unwrap();
        let candidate = &snapshot.candidates[0];
        assert_eq!(candidate.info.cluster, DEST);
        assert_eq!(
            candidate.train.times,
            [1000, 1000, 1100, 1200].map(SampleIndex)
        );
        let captured: Vec<_> = candidate
            .references
            .iter()
            .filter_map(|(i, trace)| trace.as_ref().map(|_| candidate.train.times[*i]))
            .collect();
        assert_eq!(captured, [1000, 1100, 1200].map(SampleIndex));
        assert_eq!(
            analyze_rehome(&snapshot).candidates[0].n_calibration_spikes,
            3
        );
    }

    #[test]
    fn named_shanks_keep_the_donor_reference_on_its_own_shank() {
        for (ids, expected) in [
            (
                serde_json::json!(["left", "left", "right", "right"]),
                [0, 0, 1, 1],
            ),
            (serde_json::json!([9, "9", "right", "right"]), [9, 9, 0, 0]),
            (serde_json::json!(["01", "01", "1", "1"]), [0, 0, 1, 1]),
            (serde_json::json!(["0", "0", "1", "1"]), [0, 0, 1, 1]),
            (serde_json::json!([9, "9", 11, "11"]), [9, 9, 11, 11]),
        ] {
            let fixture = pulse_fixture([15_000, 45_000, 75_000], 3000, 4, 120_000, true, ids);
            let session = Session::in_memory(fixture);
            let report = rehome_cluster(&session, DONOR, &RehomeConfig::default()).unwrap();
            assert_eq!(report.reference_raw_channels, [0, 1]);
            let parsed = contacts(&session, false).unwrap();
            assert!(parsed.iter().map(|c| c.shank).eq(expected.map(Some)));
        }
    }

    #[test]
    fn numeric_shanks_keep_their_ids_unless_probes_reuse_them() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.json");
        for (first, second, expected) in [
            (
                serde_json::json!(["0", "1"]),
                serde_json::json!(["0", "1"]),
                [0, 1, 2, 3],
            ),
            (
                serde_json::json!([9, 9]),
                serde_json::json!(["9", 0]),
                [9, 9, 1, 0],
            ),
        ] {
            let probe = serde_json::json!({"probes": [
                {"contact_positions": [[0, 0], [0, 20]], "device_channel_indices": [0, 1], "shank_ids": first},
                {"contact_positions": [[0, 0], [0, 20]], "device_channel_indices": [2, 3], "shank_ids": second},
            ]});
            std::fs::write(&path, probe.to_string()).unwrap();
            let contacts = probe_contacts(&path, 4, false).unwrap();
            assert!(contacts.iter().map(|c| c.shank).eq(expected.map(Some)));
        }
    }

    #[test]
    fn shank_ids_reject_values_that_are_neither_strings_nor_unsigned_integers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.json");
        for id in serde_json::json!([null, true, -1, 1.0, [], {}])
            .as_array()
            .unwrap()
        {
            let probe = serde_json::json!({"probes": [{
                "contact_positions": [[0, 0]], "shank_ids": [id]
            }]});
            std::fs::write(&path, probe.to_string()).unwrap();
            assert!(matches!(
                probe_contacts(&path, 1, false),
                Err(error) if error.ends_with(": invalid shank id")
            ));
        }
    }

    #[test]
    fn disconnected_contacts_do_not_affect_shank_assignment() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.json");
        for id in ["", "left"] {
            let probe = serde_json::json!({"probes": [{
                "contact_positions": [[0, 0], [0, 20], [0, 40]],
                "device_channel_indices": [0, -1, u32::MAX],
                "shank_ids": [id, null, 0]
            }]});
            std::fs::write(&path, probe.to_string()).unwrap();
            let contacts = probe_contacts(&path, 1, true).unwrap();
            assert!(contacts.iter().map(|c| (c.raw, c.shank)).eq([(0, Some(0))]));
        }
    }

    #[test]
    fn empty_shank_ids_only_imply_one_shank_when_all_are_empty() {
        let fixture = pulse_fixture(
            [15_000, 45_000, 75_000],
            3000,
            2,
            120_000,
            true,
            serde_json::json!(["", ""]),
        );
        let path = fixture.dir.path().join("probe.json");
        let session = Session::in_memory(fixture);
        let report = rehome_cluster(&session, DONOR, &RehomeConfig::default()).unwrap();
        assert_eq!(report.waveform_status, WaveformStatus::Usable);
        assert_eq!(report.reference_raw_channels, [0, 1]);
        let assumed = probe_contacts(&path, 2, true).unwrap();
        assert!(assumed.iter().map(|c| c.shank).eq([Some(0), Some(0)]));

        let probe = serde_json::json!({"probes": [{
            "contact_positions": [[0, 0], [0, 20]], "shank_ids": ["0", ""]
        }]});
        std::fs::write(&path, probe.to_string()).unwrap();
        let mixed = probe_contacts(&path, 2, true).unwrap();
        assert!(mixed.iter().map(|c| c.shank).eq([Some(0), None]));
    }

    #[test]
    fn oversized_raw_windows_fail_before_prefetch_or_read() {
        let mut p = pulse_fixture(
            [100_000],
            10_000,
            4096,
            200_000,
            false,
            serde_json::Value::Null,
        );
        p.forbid_io = true;
        let config = RehomeConfig {
            settling_ms: 50.0,
            ..RehomeConfig::default()
        };
        let window = config.window(1_000_000.0, false).unwrap();
        let times = &p.times[0];
        let error = "re-home raw trace window exceeds the allocation budget";
        assert_eq!(
            read_window(&p, times[0], window.frames() as u32).unwrap_err(),
            error
        );
        assert_eq!(
            live_channels(&p, times, &[], window, &mut false, &AtomicBool::new(false)).unwrap_err(),
            error
        );

        // The narrow window fits before extraction, but not with both buffers.
        let waveforms = WaveformEvidence {
            window: Window {
                margin: 1000,
                ..window
            },
            pool: (0..1024).collect(),
            comparison: vec![0],
            status: WaveformStatus::Usable,
            donors: Vec::new(),
            noise_mad: None,
            highpassed: false,
        };
        assert!(check_raw_window_budget(waveforms.window.frames(), 4096, 0).is_ok());
        let standard = RehomeConfig {
            settling_ms: 5.0,
            ..RehomeConfig::default()
        };
        let frames = standard.window(30_000.0, false).unwrap().frames();
        assert!(check_raw_window_budget(frames, 4096, 4096).is_ok());
        let mut capture = SnippetCapture {
            remaining: SNAPSHOT_ELEMENTS,
            pending: false,
            cancel: &AtomicBool::new(false),
        };
        assert_eq!(
            capture_snippets(
                &p,
                0..1,
                times,
                &waveforms,
                HighPass {
                    sample_rate: 1_000_000.0,
                    cutoff_hz: config.high_pass_hz,
                    phase: HighPassPhase::ZeroPhase,
                },
                &mut capture,
            )
            .unwrap_err(),
            error
        );
    }

    #[test]
    fn wide_shank_snapshot_scores_all_300_donor_spikes() {
        let fixture = pulse_fixture(
            (0..300).map(|i| 1500 + i * 1200),
            600,
            384,
            380_000,
            false,
            serde_json::json!(vec![0; 384]),
        );
        let report = rehome_cluster(
            &Session::in_memory(fixture),
            DONOR,
            &RehomeConfig::default(),
        )
        .unwrap();
        assert_eq!(report.waveform_status, WaveformStatus::Usable);
        assert_eq!(report.reference_raw_channels.len(), 384);
        assert_eq!(report.available_waveforms, 300);
        assert_eq!(report.shortlist[0].n_spikes, 300);
    }

    #[test]
    fn sparse_whole_fragment_with_verified_probe_mapping_and_high_pass() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("probe.json"), serde_json::json!({"probes": [{
            "contact_positions": [[0,0],[0,30],[0,60],[0,90],[0,120],[0,150],[0,180],[0,0],[0,30],[0,60]],
            "device_channel_indices": [5,1,3,0,2,4,6,7,8,-1],
            "shank_ids": [0,0,0,0,0,0,0,1,1,1]
        }]}).to_string()).unwrap();
        let mut p = sparse_fixture();
        p.path = Some(dir.path().to_owned());
        p.highpassed = false;
        let s = Session::in_memory(p);
        let report = inspect(&s, &RehomeConfig::default());
        assert_verdict(
            "sparse whole",
            &report,
            RehomeVerdict::WholeMatch,
            &truth_rows(&s, |_| true),
        );
        assert_eq!(report.reference_raw_channels, [5, 1, 3, 0, 2, 4, 6]);
        assert_eq!(report.best, Some(DEST));
        assert_eq!(report.runner_up, Some(RUNNER));
        assert_eq!(report.provenance["applied_high_pass_hz"], 300.0);
        assert!(!report.shortlist.iter().any(|c| c.cluster == OTHER));
    }

    #[test]
    fn amplitude_tail_moves_without_moving_donor_core() {
        let mut donor = unit(1_031, 12, 150, Shape::Main(3.0));
        donor.extend(unit(1_065, 12, 150, Shape::Main(9.0)));
        let s = Session::in_memory(fixture(vec![donor, unit(1_081, 32, 75, Shape::Main(3.0))]));
        let report = inspect(&s, &RehomeConfig::default());
        assert_verdict(
            "amplitude tail",
            &report,
            RehomeVerdict::PartialMatch,
            &truth_rows(&s, |t| (t - 1031).is_multiple_of(150)),
        );
        assert_eq!(report.candidates[0].donor_remainder.unwrap().n, 12);
        assert_eq!(report.candidates[0].merged.as_ref().unwrap().merged.n, 44);
        let temporal = report.candidates[0].temporal.unwrap();
        assert_eq!(temporal.new_cross_refractory_pairs, 0);
        assert_eq!(temporal.status, TemporalStatus::Consistent);
    }

    #[test]
    fn drift_epoch_uses_latest_local_template_and_exact_exposure() {
        let mut reference = unit(1_081, 21, 75, Shape::Main(5.0));
        reference.extend(unit(4_081, 18, 75, Shape::Shifted));
        let mut p = fixture(vec![unit(6_031, 12, 150, Shape::Shifted), reference]);
        let span = |e: &[(u64, u64)]| {
            SessionSpan::from_intervals(
                e.iter()
                    .map(|&(lo, hi)| (SampleIndex(lo), SampleIndex(hi)))
                    .collect(),
                SpanSource::Trace,
            )
        };
        p.spans = vec![
            span(&[(6000, 8000), (8500, 9000)]),
            span(&[(1000, 3000), (4000, 6500)]),
        ];
        let s = Session::in_memory(p);
        let config = RehomeConfig {
            shortlist_radius_um: 0.0,
            drift_radius_um: 50.0,
            template_bin_s: 0.3,
            ..RehomeConfig::default()
        };
        // The donor's live peak moved from the first destination epoch. Most
        // destination references are early and would dominate a pooled template.
        let report = inspect(&s, &config);
        assert_verdict(
            "drift epoch",
            &report,
            RehomeVerdict::WholeMatch,
            &truth_rows(&s, |_| true),
        );
        assert!(report.shortlist[0].complementary_drift);
        let candidate = &report.candidates[0];
        assert_eq!(candidate.overlap_exposure_samples, Some(500));
        assert_eq!(candidate.merged_exposure_samples, Some(6500));
        assert_eq!(candidate.temporal.unwrap().donor_spikes_in_exposure, 4);
    }

    #[test]
    fn mixed_fragment_moves_only_rows_of_the_matching_unit() {
        let s = mixed_fixture();
        let report = inspect(&s, &RehomeConfig::default());
        assert_verdict(
            "mixed fragment",
            &report,
            RehomeVerdict::PartialMatch,
            &truth_rows(&s, |t| (t - 1031).is_multiple_of(150)),
        );
        assert!(report.provenance["applied_high_pass_hz"].is_null());
    }

    #[test]
    fn correct_split_with_absent_destination_abstains() {
        let s = Session::in_memory(fixture(vec![
            unit(1_031, 12, 150, Shape::Main(5.0)),
            unit(1_081, 32, 75, Shape::Other),
        ]));
        assert_verdict(
            "absent destination",
            &inspect(&s, &RehomeConfig::default()),
            RehomeVerdict::NoConfidentMatch,
            &[],
        );
    }

    #[test]
    fn nearby_lookalike_forces_runner_up_abstention() {
        let s = Session::in_memory(fixture(vec![
            unit(1_031, 12, 150, Shape::Main(5.0)),
            unit(1_081, 32, 75, Shape::Main(5.0)),
            unit(1_056, 32, 75, Shape::Main(5.02)),
        ]));
        let report = inspect(&s, &RehomeConfig::default());
        assert_verdict("nearby lookalike", &report, RehomeVerdict::Ambiguous, &[]);
        assert!(report.runner_up.is_some());
        assert!(report.rows.iter().all(|row| matches!(
            row,
            RowEvidence::Assessed {
                assignment: RowAssignment::RunnerUpTooClose,
                ..
            }
        )));
    }

    #[test]
    fn refractory_violating_lookalike_is_contradicted() {
        let s = Session::in_memory(fixture(vec![
            unit(1_031, 12, 150, Shape::Main(5.0)),
            unit(1_048, 32, 75, Shape::Main(5.0)),
        ]));
        let report = inspect(&s, &RehomeConfig::default());
        assert_verdict(
            "refractory lookalike",
            &report,
            RehomeVerdict::ContradictedByTemporal,
            &[],
        );
        let temporal = report.candidates[0].temporal.unwrap();
        assert_eq!(temporal.donor_spikes_violating, 12);
        assert_eq!(temporal.status, TemporalStatus::Contradicts);
    }

    #[test]
    fn missing_pending_and_unverified_stored_trace_cannot_nominate() {
        for (missing, pending, stored) in [
            (true, false, false),
            (false, true, false),
            (true, false, true),
        ] {
            let mut p = sparse_fixture();
            p.missing = missing;
            p.pending = pending;
            p.stored = stored;
            p.annotations[0].parents = vec![DEST];
            let s = Session::in_memory(p);
            let report = inspect(&s, &RehomeConfig::default());
            assert_verdict(
                "missing/pending/unverified trace",
                &report,
                RehomeVerdict::InsufficientEvidence,
                &[],
            );
            assert!(report.shortlist[0].is_direct_parent);
            if pending {
                assert_eq!(report.waveform_status, WaveformStatus::PendingRemote);
            } else {
                let WaveformStatus::Unavailable(reason) = report.waveform_status else {
                    panic!("expected unavailable");
                };
                if stored {
                    assert!(reason.contains("verified common"));
                }
            }
        }
    }

    #[test]
    fn direct_parent_lookup_ignores_cycles_empty_self_and_grandparents() {
        let mut p = sparse_fixture();
        p.times.push(Vec::new());
        p.missing = true;
        p.annotations[0].parents = vec![DONOR, DEST, ClusterId(4)];
        p.annotations[1].parents = vec![DONOR, RUNNER];
        let s = Session::in_memory(p);
        let report = inspect(&s, &RehomeConfig::default());
        assert_eq!(report.shortlist.len(), 1);
        assert_eq!(report.shortlist[0].cluster, DEST);
        assert!(report.shortlist[0].is_direct_parent);
    }

    #[test]
    fn noise_is_excluded_and_notmerge_needs_explicit_override() {
        let mut p = sparse_fixture();
        p.labels[RUNNER.idx()] = PhyLabelOp::SetNoise as u8;
        p.tags[DEST.idx()] = vec!["notmerge:0".into()];
        let h = SessionHost::new(Session::in_memory(p));
        let config = RehomeConfig::default();
        let report = inspect(&h.read(), &config);
        assert_verdict("notmerge veto", &report, RehomeVerdict::NotMergeVeto, &[]);
        assert_eq!(report.shortlist.len(), 1);
        assert!(report.shortlist[0].vetoed_notmerge);
        let snapshot = capture_rehome_snapshot(&h.read(), DONOR, &config).unwrap();
        let unchecked = RehomeCommitPlan {
            basis: snapshot
                .basis(&snapshot.candidates[0], &snapshot.global_rows)
                .unwrap(),
            selected_global_rows: snapshot.global_rows.clone(),
            method: Method::Manual,
        };
        assert!(matches!(
            apply_rehome(&h, Actor::Human, &unchecked),
            Err(RehomeCommitError::NotMergeVeto { .. })
        ));
        let report = inspect(
            &h.read(),
            &RehomeConfig {
                allow_notmerge_override: true,
                include_noise: true,
                ..config
            },
        );
        assert_eq!(report.shortlist.len(), 2);
        assert!(report.shortlist[0].vetoed_notmerge);
        apply_rehome(
            &h,
            Actor::Human,
            &report.commit_plan(Method::Manual).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn whole_and_partial_commits_conserve_rows_in_one_undo_redo_step() {
        for (s, whole) in [
            (Session::in_memory(sparse_fixture()), true),
            (mixed_fixture(), false),
        ] {
            let h = SessionHost::new(s);
            let report = inspect(&h.read(), &RehomeConfig::default());
            let plan = report.commit_plan(Method::Manual).unwrap();
            let (before, child) = {
                let s = h.read();
                (
                    s.spike_clusters_global().to_vec(),
                    ClusterId(s.n_clusters()),
                )
            };
            let outcome = apply_rehome(&h, Actor::Human, &plan).unwrap();
            assert_eq!(
                outcome.kind,
                if whole {
                    RehomeCommitKind::WholeMerge
                } else {
                    RehomeCommitKind::PartialSplitMerge { temp_child: child }
                }
            );
            let mut expected = before.clone();
            for &row in &plan.selected_global_rows {
                expected[row as usize] = DEST;
            }
            {
                let s = h.read();
                let history: Vec<_> = s.history_commands().collect();
                assert_eq!(history.len(), 1);
                match history[0] {
                    CurationCommand::Merge { sources, target } if whole => {
                        assert_eq!(sources, &[DONOR]);
                        assert_eq!(*target, DEST);
                    }
                    CurationCommand::Batch { children } if !whole => assert!(matches!(
                        children.as_slice(), [CurationCommand::Split { new_cluster, .. },
                            CurationCommand::Merge { sources, target }] if *new_cluster == child
                                && sources == &[child] && *target == DEST
                    )),
                    cmd => panic!("unexpected command: {cmd:?}"),
                }
                assert_eq!(s.spike_clusters_global(), expected);
                assert!(s.cluster_index().global_indices(child).is_empty());
            }
            h.apply(Actor::Human, CurationCommand::Undo).unwrap();
            assert_eq!(h.read().spike_clusters_global(), before);
            assert_eq!(h.read().n_clusters(), child.0);
            h.apply(Actor::Human, CurationCommand::Redo).unwrap();
            assert_eq!(h.read().spike_clusters_global(), expected);
        }
    }

    #[test]
    fn changed_donor_destination_or_runner_up_refuses_atomically() {
        for (cluster, reason) in [
            (DONOR, "donor membership changed"),
            (DEST, "destination membership changed"),
            (RUNNER, "shortlist, tags or metrics changed"),
        ] {
            let h = SessionHost::new(Session::in_memory(sparse_fixture()));
            let report = inspect(&h.read(), &RehomeConfig::default());
            assert_eq!(report.runner_up, Some(RUNNER));
            let plan = report.commit_plan(Method::Manual).unwrap();
            let original_version = h.read().metrics_version();
            let new_cluster = ClusterId(h.read().n_clusters());
            h.apply(
                Actor::Human,
                CurationCommand::Split {
                    cluster,
                    new_cluster,
                    spike_idx: vec![0],
                    by: Method::Manual,
                },
            )
            .unwrap();
            let before = h.read().spike_clusters_global().to_vec();
            if cluster == RUNNER {
                let s = h.read();
                assert_eq!(
                    basis_of(s.cluster_index().global_indices(DONOR)),
                    plan.basis.donor_basis
                );
                assert_eq!(
                    basis_of(s.cluster_index().global_indices(DEST)),
                    plan.basis.dest_basis
                );
                // Isolate membership from the coarser metrics version check.
                let snapshot =
                    capture_rehome_snapshot(&s, DONOR, &RehomeConfig::default()).unwrap();
                let changed = digest(
                    original_version,
                    &plan.basis.config_hash,
                    false,
                    snapshot
                        .basis_set
                        .candidates
                        .iter()
                        .map(|(id, b, vetoed)| (*id, b.as_str(), *vetoed)),
                );
                assert_ne!(changed, plan.basis.shortlist_digest);
            }
            assert!(matches!(apply_rehome(&h, Actor::Human, &plan),
                Err(RehomeCommitError::StaleBasis(actual)) if actual == reason));
            assert_eq!(h.read().spike_clusters_global(), before);
            assert_eq!(h.read().history_commands().count(), 1);
        }
    }

    #[test]
    fn bound_partial_selection_cannot_be_applied_as_a_whole_merge() {
        let session = mixed_fixture();
        let mut plan = inspect(&session, &RehomeConfig::default())
            .commit_plan(Method::Manual)
            .unwrap();
        plan.selected_global_rows = session.cluster_index().global_indices(DONOR).to_vec();
        let host = SessionHost::new(session);
        assert!(matches!(
            apply_rehome(&host, Actor::Human, &plan),
            Err(RehomeCommitError::InvalidSelection)
        ));
        assert_eq!(host.read().history_commands().count(), 0);
    }

    #[test]
    fn different_dataset_invalid_rows_tags_and_metrics_refuse() {
        let s = Session::in_memory(sparse_fixture());
        let plan = inspect(&s, &RehomeConfig::default())
            .commit_plan(Method::Manual)
            .unwrap();
        let mut other = sparse_fixture();
        other.id += 1;
        assert!(matches!(
            apply_rehome(
                &SessionHost::new(Session::in_memory(other)),
                Actor::Human,
                &plan
            ),
            Err(RehomeCommitError::StaleBasis("dataset identity changed"))
        ));
        let h = SessionHost::new(s);
        let before = h.read().version();
        for bad_rows in [vec![], vec![0, 0], vec![u32::MAX], vec![2, 1]] {
            let mut bad = plan.clone();
            bad.selected_global_rows = bad_rows;
            assert!(matches!(
                apply_rehome(&h, Actor::Human, &bad),
                Err(RehomeCommitError::InvalidSelection)
            ));
        }
        assert_eq!(h.read().version(), before);
        let mut params = *h.read().refractory();
        params.fixed_ms += 0.5;
        h.write().set_refractory(params).unwrap();
        assert!(matches!(
            apply_rehome(&h, Actor::Human, &plan),
            Err(RehomeCommitError::StaleBasis(_))
        ));
        let plan = inspect(&h.read(), &RehomeConfig::default())
            .commit_plan(Method::Manual)
            .unwrap();
        h.apply(
            Actor::Human,
            CurationCommand::Tag {
                cluster: DONOR,
                tags: vec!["notmerge:1".into()],
            },
        )
        .unwrap();
        assert!(matches!(
            apply_rehome(&h, Actor::Human, &plan),
            Err(RehomeCommitError::StaleBasis(_))
        ));
        assert_eq!(h.read().spike_times(DONOR).len(), 12);
    }
}
