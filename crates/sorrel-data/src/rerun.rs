//! Plan and evaluate an advisory local sorter rerun without loading an analyzer.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use crate::host::SessionHost;
use anyhow::{ensure, Context};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
pub use sorrel_compute::rerun::RerunMatchConfig;
use sorrel_compute::rerun::{
    match_rerun_to_curated_cancellable, CellCorrespondence, CuratedSpikeEvent, RerunCoreWindow,
    RerunCorrespondenceMatrix, RerunDetection,
};
use sorrel_io::{ClusterId, DataProvider, HasGeometry, RawFile, SampleIndex};

use crate::command::Method;
use crate::rehome::{
    contacts, rehome_shortlist_cancellable, validate_rehome_basis, Contact, RehomeBasisSet,
    RehomeCommitPlan, RehomeConfig,
};
use crate::session::{ApplyPhyLabel, Session};
use crate::sorters::{ComputeDevice, PreprocessingOwner, SorterId, SorterSpec};

const MAX_PAD_SEC: f64 = 60.0;
const MAX_PADDED_SEC: f64 = 240.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RerunPlanConfig {
    pub window_core: Option<(u64, u64)>,
    pub pad_sec: f64,
    pub min_effective_pad_sec: f64,
    /// Ordered raw-file columns. Explicit columns do not require shank metadata.
    pub explicit_channels: Option<Vec<usize>>,
    pub max_channels: usize,
    pub min_channels: usize,
    pub min_core_sec: f64,
    pub max_core_sec: f64,
    pub sorter: SorterId,
    pub device: ComputeDevice,
    pub preprocessing_owner: PreprocessingOwner,
    pub sorter_params_json: Value,
    pub rehome_config: RehomeConfig,
}

impl Default for RerunPlanConfig {
    fn default() -> Self {
        Self {
            window_core: None,
            pad_sec: 15.0,
            min_effective_pad_sec: 5.0,
            explicit_channels: None,
            max_channels: 16,
            min_channels: 4,
            min_core_sec: 10.0,
            max_core_sec: 180.0,
            sorter: SorterId::Lupin,
            device: ComputeDevice::Auto,
            preprocessing_owner: PreprocessingOwner::Sorter,
            sorter_params_json: Value::Object(Default::default()),
            rehome_config: RehomeConfig::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerunChannelSpec {
    pub raw_col: usize,
    pub device_id: u32,
    /// `u32::MAX` means unknown and is only emitted for an explicit raw column.
    pub shank: u32,
    pub pos_um: [f32; 2],
    /// If false, `pos_um` is not a physical position.
    pub position_verified: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorStatus {
    Assessable,
    UnassessableNoAnchors,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CandidateAnchorReport {
    pub cluster: ClusterId,
    pub core_anchor_count: usize,
    pub status: AnchorStatus,
    /// A viable alternative scored core with both donor and candidate anchors.
    pub suggested_anchor_window: Option<(u64, u64)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerunProvenance {
    pub dataset_identity: Vec<u8>,
    pub raw_path: PathBuf,
    pub sample_rate_hz: f64,
    pub n_raw_channels: u32,
    pub raw_dtype: String,
    pub raw_offset_bytes: u64,
    pub channels: Vec<RerunChannelSpec>,
    pub segment_index: u32,
    pub pad_start: u64,
    pub core_start: u64,
    pub core_end: u64,
    pub pad_end: u64,
    pub already_highpassed: bool,
    pub sorter: SorterId,
    pub requested_device: ComputeDevice,
    pub preprocessing_owner: PreprocessingOwner,
    pub sorter_params_json: Value,
    /// Crop-specific parameters before resolving an `Auto` device.
    pub effective_sorter_params_json: Value,
}

impl RerunProvenance {
    pub fn core(&self) -> RerunCoreWindow {
        RerunCoreWindow {
            core_start: self.core_start,
            core_end: self.core_end,
        }
    }
}

/// The scored core and live curation basis captured before starting the sorter.
#[derive(Serialize)]
pub struct RerunPlan {
    pub donor: ClusterId,
    pub provenance: RerunProvenance,
    pub donor_basis: String,
    pub shortlist_digest: String,
    pub metrics_version: u64,
    pub donor_core_anchor_count: usize,
    pub candidate_anchors: Vec<CandidateAnchorReport>,
    pub actual_pad_left_samples: u64,
    pub actual_pad_right_samples: u64,
    pub boundary_trimmed: bool,
    plan_id: String,
    #[serde(skip)]
    basis_set: RehomeBasisSet,
    #[serde(skip)]
    curated: Vec<CuratedSpikeEvent>,
    #[serde(skip)]
    file_stamp: FileStamp,
}

impl RerunPlan {
    pub fn plan_id(&self) -> &str {
        &self.plan_id
    }

    fn hash(&self) -> Result<String, serde_json::Error> {
        let bytes = serde_json::to_vec(&(
            "sorrel-bounded-rerun-v2",
            self.donor,
            &self.provenance,
            &self.donor_basis,
            &self.shortlist_digest,
            self.metrics_version,
            &self.file_stamp,
        ))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }

    fn validate_id(&self) -> Result<(), String> {
        if self.hash().map_err(|e| e.to_string())? != self.plan_id {
            return Err("rerun plan provenance or curation basis changed".into());
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RerunPreflightError {
    #[error("rerun needs readable continuous trace samples")]
    MissingTrace,
    #[error("rerun needs a local raw recording file accessible to the sorter")]
    MissingRawFile,
    #[error("raw recording {}: {source}", path.display())]
    RawFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("rerun needs a single zero-based continuous raw segment: {0}")]
    UnsupportedLayout(String),
    #[error("trace at session frame {start} is missing, incomplete, or not yet resident")]
    IncompleteTrace { start: u64 },
    #[error("trace at session frame {start}: {source:#}")]
    TraceRead {
        start: u64,
        #[source]
        source: anyhow::Error,
    },
    #[error("unsupported sorter configuration: {0}")]
    UnsupportedSorterConfig(String),
    #[error("{sorter} requires verified positions for every selected contact")]
    UnverifiedLocations { sorter: SorterId },
    #[error("rerun configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("rerun channel geometry: {0}")]
    InvalidGeometry(String),
    #[error("rerun requires verified shank metadata or explicit raw columns")]
    UnverifiedShank,
    #[error(
        "the donor shank could not be located from its trace anchors; supply explicit raw columns"
    )]
    UnlocatedDonorShank,
    #[error("rerun needs at least {required} channels; found {actual}")]
    InsufficientChannels { required: usize, actual: usize },
    #[error("rerun scoring core [{start}, {end}) does not meet the recording or duration bounds")]
    InvalidCore { start: u64, end: u64 },
    #[error("donor {donor} has no spikes in the scored rerun core")]
    NoDonorSpikesInCore { donor: ClusterId },
    #[error("rerun shortlist: {0}")]
    Shortlist(String),
    #[error("rerun shortlist trace anchors are not yet resident")]
    ShortlistPending,
    #[error("cannot serialize rerun plan provenance: {0}")]
    Provenance(#[from] serde_json::Error),
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
struct FileStamp {
    len: u64,
    modified: SystemTime,
    #[cfg(unix)]
    device_and_inode: (u64, u64),
}

impl FileStamp {
    fn read(path: &Path) -> Result<Self, RerunPreflightError> {
        let err = |source| RerunPreflightError::RawFile {
            path: path.into(),
            source,
        };
        if !fs::metadata(path).map_err(err)?.is_file() {
            return Err(RerunPreflightError::UnsupportedLayout(format!(
                "{} is not a regular file",
                path.display()
            )));
        }
        let metadata = File::open(path).and_then(|f| f.metadata()).map_err(err)?;
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified().map_err(err)?,
            #[cfg(unix)]
            device_and_inode: (metadata.dev(), metadata.ino()),
        })
    }
}

struct TraceInput {
    raw: RawFile,
    n_frames: u64,
    n_channels: u32,
    rate: f64,
    stamp: FileStamp,
}

fn trace_input(p: &impl DataProvider) -> Result<TraceInput, RerunPreflightError> {
    use RerunPreflightError::{MissingRawFile, MissingTrace, UnsupportedLayout};
    let (n_frames, n_channels) = (p.n_samples().0, p.n_channels());
    if !p.has_trace() || n_frames == 0 || n_channels == 0 {
        return Err(MissingTrace);
    }
    let mut raw = p
        .raw_file()
        .filter(|raw| !raw.path.as_os_str().is_empty())
        .ok_or(MissingRawFile)?;
    // SortingAnalyzerProvider also validates its segment metadata here.
    let rate = p
        .exact_sample_rate()
        .map_err(|e| UnsupportedLayout(format!("{e:#}")))?;
    let span = p.session_span();
    if p.trace_provenance()
        .get("num_segments")
        .is_some_and(|n| n.as_u64() != Some(1))
        || span.n_intervals() > 1
        || span.start.0 != 0
        || !rate.is_finite()
        || !(1_000.0..=1_000_000.0).contains(&rate)
        || n_channels > 4096
    {
        return Err(UnsupportedLayout(
            "invalid segment, channel count, or sample rate".into(),
        ));
    }
    if raw
        .path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cbin"))
    {
        return Err(UnsupportedLayout(
            "compressed raw files are not binary sidecar inputs".into(),
        ));
    }
    raw.path = raw
        .path
        .canonicalize()
        .map_err(|source| RerunPreflightError::RawFile {
            path: raw.path.clone(),
            source,
        })?;
    let stamp = FileStamp::read(&raw.path)?;
    let frame_bytes = u64::from(n_channels) * raw.dtype.size_bytes() as u64;
    if n_frames
        .checked_mul(frame_bytes)
        .and_then(|n| n.checked_add(raw.offset))
        .is_none_or(|required| stamp.len < required)
    {
        return Err(UnsupportedLayout(
            "raw file is too short for the declared frames or has an invalid offset".into(),
        ));
    }
    Ok(TraceInput {
        raw,
        n_frames,
        n_channels,
        rate,
        stamp,
    })
}

fn probe_trace(p: &impl DataProvider, start: u64, frames: u32) -> Result<(), RerunPreflightError> {
    let trace = p
        .read_trace(SampleIndex(start), frames)
        .map_err(|source| RerunPreflightError::TraceRead { start, source })?;
    if trace.start.0 != start
        || trace.n_channels != p.n_channels()
        || trace.samples.is_empty()
        || trace.samples.len() != frames as usize * trace.n_channels as usize
    {
        return Err(RerunPreflightError::IncompleteTrace { start });
    }
    Ok(())
}

fn verify_crop(
    p: &impl DataProvider,
    crop: Range<u64>,
    cancel: &AtomicBool,
) -> Result<bool, RerunPreflightError> {
    // Raw mirrors can be sparse even when their logical file length is right.
    // Check both crop boundaries and every interior block before exposing the
    // raw path; examining only the boundary samples would miss interior holes.
    let end = crop.end - 1;
    for boundary in [crop.start, end] {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        probe_trace(p, boundary, 1)?;
    }
    let block = u64::from((1024 * 1024 / p.n_channels()).max(1));
    let mut start = crop.start + 1;
    while start < end {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let len = (end - start).min(block);
        probe_trace(p, start, len as u32)?;
        start += len;
    }
    Ok(true)
}

fn geometry<P: DataProvider + HasGeometry>(
    session: &Session<P>,
    explicit: bool,
) -> Result<Vec<Contact>, RerunPreflightError> {
    let out = contacts(session, false).map_err(RerunPreflightError::InvalidGeometry)?;
    if !explicit && (out.is_empty() || out.iter().any(|c| c.shank.is_none())) {
        return Err(RerunPreflightError::UnverifiedShank);
    }
    if !explicit && out.iter().any(|c| c.xy.is_none()) {
        return Err(RerunPreflightError::InvalidGeometry(
            "verified contact positions are required for automatic channel selection".into(),
        ));
    }
    Ok(out)
}

fn channel_spec(raw: u32, contact: Option<&Contact>) -> RerunChannelSpec {
    let xy = contact.and_then(|c| c.xy);
    RerunChannelSpec {
        raw_col: raw as usize,
        device_id: raw,
        shank: contact.and_then(|c| c.shank).unwrap_or(u32::MAX),
        pos_um: xy.unwrap_or_default(),
        position_verified: xy.is_some(),
    }
}

fn explicit_specs(
    columns: &[usize],
    n_channels: u32,
    contacts: &[Contact],
    config: &RerunPlanConfig,
) -> Result<Vec<RerunChannelSpec>, RerunPreflightError> {
    let mut unique = BTreeSet::new();
    if columns.len() > config.max_channels
        || columns
            .iter()
            .any(|&col| col >= n_channels as usize || !unique.insert(col))
    {
        return Err(RerunPreflightError::InvalidConfig(
            "explicit channels exceed max_channels, repeat, or are outside the raw file",
        ));
    }
    require_channels(columns.len(), config.min_channels)?;
    Ok(columns
        .iter()
        .map(|&col| channel_spec(col as u32, contacts.iter().find(|c| c.raw as usize == col)))
        .collect())
}

fn require_channels(actual: usize, required: usize) -> Result<(), RerunPreflightError> {
    if actual < required {
        return Err(RerunPreflightError::InsufficientChannels { required, actual });
    }
    Ok(())
}

fn validate_sorter_contacts(
    spec: SorterSpec,
    channels: &[RerunChannelSpec],
) -> Result<(), RerunPreflightError> {
    if spec.requires_locations && channels.iter().any(|c| !c.position_verified) {
        return Err(RerunPreflightError::UnverifiedLocations { sorter: spec.id });
    }
    let required = spec.min_contacts_per_shank;
    if required > 1 {
        let mut counts = BTreeMap::new();
        for channel in channels {
            if channel.shank == u32::MAX {
                return Err(RerunPreflightError::UnsupportedSorterConfig(format!(
                    "{} needs verified shanks to check its minimum of {required} contacts per shank",
                    spec.id
                )));
            }
            *counts.entry(channel.shank).or_insert(0usize) += 1;
        }
        if let Some((shank, actual)) = counts.into_iter().find(|&(_, count)| count < required) {
            return Err(RerunPreflightError::UnsupportedSorterConfig(format!(
                "{} needs at least {required} contacts per shank; shank {shank} has {actual}",
                spec.id
            )));
        }
    }
    Ok(())
}

fn automatic_specs(
    geometry: &[Contact],
    peak: Option<usize>,
    config: &RerunPlanConfig,
) -> Result<Vec<RerunChannelSpec>, RerunPreflightError> {
    let peak = peak
        .and_then(|i| geometry.get(i))
        .ok_or(RerunPreflightError::UnlocatedDonorShank)?;
    let mut contacts: Vec<_> = geometry.iter().filter(|c| c.shank == peak.shank).collect();
    require_channels(contacts.len(), config.min_channels)?;
    let distance = |contact: &Contact| {
        let [x, y] = contact.xy.unwrap_or_default();
        let [px, py] = peak.xy.unwrap_or_default();
        (f64::from(x) - f64::from(px)).hypot(f64::from(y) - f64::from(py))
    };
    contacts.sort_unstable_by(|a, b| distance(a).total_cmp(&distance(b)).then(a.raw.cmp(&b.raw)));
    contacts.truncate(config.max_channels);
    Ok(contacts
        .into_iter()
        .map(|c| channel_spec(c.raw, Some(c)))
        .collect())
}

struct WindowLimits {
    pad: u64,
    min_pad: u64,
    min_core: u64,
    max_core: u64,
    max_padded: u64,
}

fn window_limits(config: &RerunPlanConfig, rate: f64) -> Result<WindowLimits, RerunPreflightError> {
    let frames = |sec: f64, round: fn(f64) -> f64| {
        let frames = round(sec * rate);
        (frames.is_finite() && (0.0..u64::MAX as f64).contains(&frames) && sec >= 0.0)
            .then_some(frames as u64)
    };
    let (Some(pad), Some(min_pad), Some(min_core), Some(max_core), Some(max_padded)) = (
        frames(config.pad_sec, f64::round),
        frames(config.min_effective_pad_sec, f64::round),
        frames(config.min_core_sec, f64::round),
        frames(config.max_core_sec, f64::round),
        frames(MAX_PADDED_SEC, f64::floor),
    ) else {
        return Err(RerunPreflightError::InvalidConfig(
            "duration must be finite, nonnegative, and fit in sample coordinates",
        ));
    };
    if config.pad_sec > MAX_PAD_SEC {
        return Err(RerunPreflightError::InvalidConfig(
            "requested padding exceeds 60 seconds per side",
        ));
    }
    if min_core == 0
        || min_core > max_core
        || min_pad > pad
        || config.min_channels == 0
        || !(config.min_channels..=4096).contains(&config.max_channels)
        || !config.sorter_params_json.is_object()
    {
        return Err(RerunPreflightError::InvalidConfig(
            "invalid duration or channel bounds or sorter parameter object",
        ));
    }
    Ok(WindowLimits {
        pad,
        min_pad,
        min_core,
        max_core,
        max_padded,
    })
}

fn anchor_range(times: &[SampleIndex], window: &Range<u64>) -> Range<usize> {
    let lo = times.partition_point(|t| t.0 < window.start);
    let hi = lo + times[lo..].partition_point(|t| t.0 < window.end);
    lo..hi
}

fn centered(lo: u64, hi: u64, width: u64, domain: Range<u64>) -> Range<u64> {
    let start = lo
        .saturating_sub((width - (hi - lo)) / 2)
        .clamp(domain.start, domain.end - width);
    start..start + width
}

fn padded_window(core: &Range<u64>, pad: u64, n_frames: u64) -> Range<u64> {
    core.start.saturating_sub(pad)..core.end.saturating_add(pad).min(n_frames)
}

fn fit_valid_core(
    lo: u64,
    hi: u64,
    width: u64,
    safe: &Range<u64>,
    n_frames: u64,
    limits: &WindowLimits,
) -> Option<Range<u64>> {
    if !(limits.min_core..=limits.max_core).contains(&width)
        || hi <= lo
        || hi - lo > width
        || lo < safe.start
        || hi > safe.end
        || width > safe.end.saturating_sub(safe.start)
    {
        return None;
    }
    let s_min = hi.saturating_sub(width).max(safe.start);
    let s_max = lo.min(safe.end - width);
    if s_min > s_max {
        return None;
    }
    let fits = |core: &Range<u64>| {
        let padded = padded_window(core, limits.pad, n_frames);
        padded.end - padded.start <= limits.max_padded
    };
    let mid = centered(lo, hi, width, safe.clone());
    if fits(&mid) {
        return Some(mid);
    }
    // Padded length is concave in the core start, so an endpoint must fit
    // if any start fits. Prefer the one closest to the centered crop.
    [s_min..s_min + width, s_max..s_max + width]
        .into_iter()
        .filter(fits)
        .min_by_key(|core| core.start.abs_diff(mid.start))
}

fn auto_core(
    times: &[SampleIndex],
    donor: ClusterId,
    domain: Range<u64>,
    n_frames: u64,
    limits: &WindowLimits,
    cancel: &AtomicBool,
) -> Result<Option<Range<u64>>, RerunPreflightError> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let times = &times[anchor_range(times, &domain)];
    let Some((first, rest)) = times.split_first() else {
        return Err(RerunPreflightError::NoDonorSpikesInCore { donor });
    };
    let domain_width = domain.end - domain.start;
    if domain_width < limits.min_core {
        // Let preflight report the undersized core with its actual bounds.
        return Ok(Some(domain));
    }
    let fit = |lo, hi, width| fit_valid_core(lo, hi, width, &domain, n_frames, limits);
    let min_width = |lo: u64, hi: u64| (hi - lo).max(limits.min_core);
    let (lo, hi) = (first.0, rest.last().unwrap_or(first).0 + 1);
    if let Some(window) = fit(lo, hi, min_width(lo, hi)) {
        return Ok(Some(window));
    }

    let mut end = 0;
    let mut best = 0..0;
    for (start, t) in times.iter().enumerate() {
        if start & 1023 == 0 && cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        end = end.max(start);
        while times.get(end).is_some_and(|last| {
            let hi = last.0 + 1;
            fit(t.0, hi, min_width(t.0, hi)).is_some()
        }) {
            if end & 1023 == 0 && cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            end += 1;
        }
        if end - start > best.len() {
            best = start..end;
        }
    }
    if best.is_empty() {
        return Err(RerunPreflightError::InvalidConfig(
            "padded sorter input exceeds 240 seconds",
        ));
    }

    let (lo, hi) = (times[best.start].0, times[best.end - 1].0 + 1);
    let mut min = min_width(lo, hi);
    let mut max = limits.max_core.min(domain_width);
    // A fitted core can always shrink around the same anchors without
    // increasing its padded length, so feasibility is monotone in width.
    while min < max {
        let width = min + (max - min).div_ceil(2);
        if fit(lo, hi, width).is_some() {
            min = width;
        } else {
            max = width - 1;
        }
    }
    Ok(Some(fit(lo, hi, min).expect("winning donor epoch fits")))
}

fn alternative_core(
    donor: &[SampleIndex],
    candidate: &[SampleIndex],
    safe: Range<u64>,
    n_frames: u64,
    limits: &WindowLimits,
    cancel: &AtomicBool,
) -> Option<Option<(u64, u64)>> {
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    if safe.end.saturating_sub(safe.start) < limits.min_core {
        return Some(None);
    }
    let donor = &donor[anchor_range(donor, &safe)];
    let candidate = &candidate[anchor_range(candidate, &safe)];
    let mut best = None;
    let mut i = 0;
    for (j, &SampleIndex(frame)) in candidate.iter().enumerate() {
        if j & 1023 == 0 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        while donor.get(i).is_some_and(|t| t.0 < frame) {
            if i & 1023 == 0 && cancel.load(Ordering::Relaxed) {
                return None;
            }
            i += 1;
        }
        for t in donor
            .get(i)
            .into_iter()
            .chain(i.checked_sub(1).and_then(|j| donor.get(j)))
        {
            let (lo, hi) = (t.0.min(frame), t.0.max(frame) + 1);
            let width = (hi - lo).max(limits.min_core);
            if let Some(window) = fit_valid_core(lo, hi, width, &safe, n_frames, limits) {
                let next = (hi - lo - 1, lo, hi, (window.start, window.end));
                best = Some(best.map_or(next, |old| std::cmp::min(old, next)));
            }
        }
    }
    Some(best.map(|(_, _, _, window)| window))
}

fn extend_core_events<P: DataProvider>(
    events: &mut Vec<CuratedSpikeEvent>,
    session: &Session<P>,
    cluster: ClusterId,
    range: Range<usize>,
) {
    let times = session.spike_times(cluster);
    let rows = session.cluster_index().global_indices(cluster);
    events.extend(rows[range.clone()].iter().zip(&times[range]).map(
        |(&global_row, &SampleIndex(session_frame))| CuratedSpikeEvent {
            global_row,
            cluster: cluster.0,
            session_frame,
        },
    ));
}

/// Capture a viable crop, ordered channel map, and donor-scoped core anchors.
/// This does not start a sorter or perform Feature A's waveform scoring.
pub fn plan_bounded_rerun<P>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RerunPlanConfig,
) -> Result<RerunPlan, RerunPreflightError>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    plan_bounded_rerun_cancellable(session, donor, config, &AtomicBool::new(false))
        .map(|plan| plan.expect("cancellation is disabled"))
}

/// Plan a rerun, returning `Ok(None)` when cancelled.
pub fn plan_bounded_rerun_cancellable<P>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RerunPlanConfig,
    cancel: &AtomicBool,
) -> Result<Option<RerunPlan>, RerunPreflightError>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    plan_with(session, donor, config, cancel, |contacts, _| {
        let Some(list) =
            rehome_shortlist_cancellable(session, donor, &config.rehome_config, contacts, cancel)
                .map_err(RerunPreflightError::Shortlist)?
        else {
            return Ok(None);
        };
        if list.pending {
            return Err(RerunPreflightError::ShortlistPending);
        }
        Ok(Some(Anchors {
            peak: list.donor_channels.first().copied(),
            candidates: list
                .candidates
                .into_iter()
                .map(|(info, _)| info.cluster)
                .collect(),
        }))
    })
}

struct Anchors {
    peak: Option<usize>,
    candidates: Vec<ClusterId>,
}

fn plan_with<P: DataProvider + HasGeometry>(
    session: &Session<P>,
    donor: ClusterId,
    config: &RerunPlanConfig,
    cancel: &AtomicBool,
    anchors: impl FnOnce(&[Contact], &Range<u64>) -> Result<Option<Anchors>, RerunPreflightError>,
) -> Result<Option<RerunPlan>, RerunPreflightError> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let spec = config.sorter.spec();
    spec.validate_device(config.device)
        .map_err(RerunPreflightError::UnsupportedSorterConfig)?;
    let p = &session.provider;
    let trace = trace_input(p)?;
    if let Some(min_hz) = spec.min_sample_rate_hz.filter(|&min| trace.rate <= min) {
        return Err(RerunPreflightError::UnsupportedSorterConfig(format!(
            "{} needs a sample rate above {min_hz} Hz; got {} Hz",
            spec.id, trace.rate
        )));
    }
    let limits = window_limits(config, trace.rate)?;
    let safe = limits.min_pad..trace.n_frames.saturating_sub(limits.min_pad);
    let donor_times = session.spike_times(donor);
    let requested = match config.window_core {
        Some((start, end)) => start..end,
        None => {
            let Some(window) = auto_core(
                donor_times,
                donor,
                safe.clone(),
                trace.n_frames,
                &limits,
                cancel,
            )?
            else {
                return Ok(None);
            };
            window
        }
    };
    let invalid = |window: &Range<u64>| RerunPreflightError::InvalidCore {
        start: window.start,
        end: window.end,
    };
    if requested.start >= requested.end
        || requested.end > trace.n_frames
        || requested.end - requested.start > limits.max_core
    {
        return Err(invalid(&requested));
    }
    let Range {
        start: pad_start,
        end: pad_end,
    } = padded_window(&requested, limits.pad, trace.n_frames);
    if pad_end - pad_start > limits.max_padded {
        return Err(RerunPreflightError::InvalidConfig(
            "padded sorter input exceeds 240 seconds",
        ));
    }
    let core = requested
        .start
        .max(pad_start.saturating_add(limits.min_pad))
        ..requested.end.min(pad_end.saturating_sub(limits.min_pad));
    let donor_range = anchor_range(donor_times, &core);
    if donor_range.is_empty() {
        return Err(RerunPreflightError::NoDonorSpikesInCore { donor });
    }
    if core.end - core.start < limits.min_core {
        return Err(invalid(&core));
    }
    let contacts = geometry(session, config.explicit_channels.is_some())?;
    let explicit = config
        .explicit_channels
        .as_ref()
        .map(|cols| explicit_specs(cols, trace.n_channels, &contacts, config))
        .transpose()?;
    if let Some(channels) = &explicit {
        validate_sorter_contacts(spec, channels)?;
    } else {
        require_channels(contacts.len(), config.min_channels)?;
    }
    if !verify_crop(p, pad_start..pad_end, cancel)? {
        return Ok(None);
    }
    let Some(shortlist) = anchors(&contacts, &core)? else {
        return Ok(None);
    };
    if p.pending_fetches() != 0 {
        return Err(RerunPreflightError::ShortlistPending);
    }
    let channels = match explicit {
        Some(specs) => specs,
        None => {
            let channels = automatic_specs(&contacts, shortlist.peak, config)?;
            validate_sorter_contacts(spec, &channels)?;
            channels
        }
    };
    let effective_sorter_params_json = spec
        .build_effective_params(
            config.device,
            config.preprocessing_owner,
            trace.raw.hp_filtered,
            channels.len(),
            (pad_end - pad_start) as f64 / trace.rate,
            &config.sorter_params_json,
        )
        .map_err(RerunPreflightError::UnsupportedSorterConfig)?;
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let mut curated = Vec::with_capacity(donor_range.len());
    let donor_core_anchor_count = donor_range.len();
    extend_core_events(&mut curated, session, donor, donor_range);
    let mut candidate_anchors = Vec::with_capacity(shortlist.candidates.len());
    for &cluster in &shortlist.candidates {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let times = session.spike_times(cluster);
        let range = anchor_range(times, &core);
        let core_anchor_count = range.len();
        let (status, suggested_anchor_window) = if range.is_empty() {
            let Some(window) = alternative_core(
                donor_times,
                times,
                safe.clone(),
                trace.n_frames,
                &limits,
                cancel,
            ) else {
                return Ok(None);
            };
            (AnchorStatus::UnassessableNoAnchors, window)
        } else {
            extend_core_events(&mut curated, session, cluster, range);
            (AnchorStatus::Assessable, None)
        };
        candidate_anchors.push(CandidateAnchorReport {
            cluster,
            core_anchor_count,
            status,
            suggested_anchor_window,
        });
    }
    let basis_set = RehomeBasisSet::capture(
        session,
        donor,
        &config.rehome_config,
        shortlist.candidates.into_iter(),
    )
    .map_err(RerunPreflightError::Shortlist)?;
    let mut plan = RerunPlan {
        donor,
        provenance: RerunProvenance {
            dataset_identity: basis_set.dataset_identity.clone(),
            raw_path: trace.raw.path,
            sample_rate_hz: trace.rate,
            n_raw_channels: trace.n_channels,
            raw_dtype: trace.raw.dtype.phy_name().into(),
            raw_offset_bytes: trace.raw.offset,
            channels,
            segment_index: 0,
            pad_start,
            core_start: core.start,
            core_end: core.end,
            pad_end,
            already_highpassed: trace.raw.hp_filtered,
            sorter: config.sorter,
            requested_device: config.device,
            preprocessing_owner: config.preprocessing_owner,
            sorter_params_json: config.sorter_params_json.clone(),
            effective_sorter_params_json,
        },
        donor_basis: basis_set.donor_basis.clone(),
        shortlist_digest: basis_set.shortlist_digest.clone(),
        metrics_version: session.metrics_version(),
        donor_core_anchor_count,
        candidate_anchors,
        actual_pad_left_samples: core.start - pad_start,
        actual_pad_right_samples: pad_end - core.end,
        boundary_trimmed: core != requested,
        plan_id: String::new(),
        basis_set,
        curated,
        file_stamp: trace.stamp,
    };
    plan.plan_id = plan.hash()?;
    Ok((!cancel.load(Ordering::Relaxed)).then_some(plan))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerunOutputProvenance {
    pub plan_id: String,
    pub dataset_identity: Vec<u8>,
    pub raw_path: PathBuf,
    pub sample_rate_hz: f64,
    pub channel_raw_cols: Vec<usize>,
    pub segment_index: u32,
    pub pad_start: u64,
    pub pad_end: u64,
    pub sorter: SorterId,
    pub requested_device: ComputeDevice,
    pub resolved_device: ComputeDevice,
    pub preprocessing_owner: PreprocessingOwner,
    pub sorter_version: String,
    /// Parameters passed to the sorter after device resolution.
    pub effective_params_json: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerunOutputUnit {
    pub unit_id: u32,
    pub crop_frames: Vec<u64>,
    pub peak_raw_col: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerunOutputPayload {
    pub provenance: RerunOutputProvenance,
    pub units: Vec<RerunOutputUnit>,
}

impl RerunOutputProvenance {
    fn validate(&self, plan: &RerunPlan) -> Result<(), String> {
        let p = &plan.provenance;
        let checks = [
            ("plan_id", self.plan_id == plan.plan_id()),
            (
                "dataset_identity",
                self.dataset_identity == p.dataset_identity,
            ),
            ("raw_path", self.raw_path == p.raw_path),
            ("sample_rate_hz", self.sample_rate_hz == p.sample_rate_hz),
            (
                "channel_raw_cols",
                self.channel_raw_cols
                    .iter()
                    .copied()
                    .eq(p.channels.iter().map(|c| c.raw_col)),
            ),
            ("segment_index", self.segment_index == p.segment_index),
            ("pad_start", self.pad_start == p.pad_start),
            ("pad_end", self.pad_end == p.pad_end),
            ("sorter", self.sorter == p.sorter),
            (
                "requested_device",
                self.requested_device == p.requested_device,
            ),
            (
                "preprocessing_owner",
                self.preprocessing_owner == p.preprocessing_owner,
            ),
            ("sorter_version", !self.sorter_version.trim().is_empty()),
        ];
        if let Some((field, _)) = checks.into_iter().find(|&(_, matches)| !matches) {
            return Err(format!("rerun output provenance mismatch: {field}"));
        }
        if self.requested_device != ComputeDevice::Auto
            && self.resolved_device != self.requested_device
        {
            return Err(format!(
                "rerun output resolved_device {} does not match explicit request {}",
                self.resolved_device, self.requested_device
            ));
        }
        if self.resolved_device == ComputeDevice::Auto {
            return Err("rerun output resolved_device must be concrete".into());
        }
        let spec = self.sorter.spec();
        spec.validate_device(self.resolved_device)
            .map_err(|error| format!("rerun output resolved_device: {error}"))?;

        const PARAMS_MISMATCH: &str = "rerun output provenance mismatch: effective_params_json";
        let mut expected = spec
            .build_effective_params(
                self.resolved_device,
                p.preprocessing_owner,
                p.already_highpassed,
                p.channels.len(),
                (p.pad_end - p.pad_start) as f64 / p.sample_rate_hz,
                &p.sorter_params_json,
            )
            .map_err(|_| PARAMS_MISMATCH)?;
        // Account for Lupin's legacy adapter translation in sorrel_rerun.py.
        if self.sorter == SorterId::Lupin
            && expected["template_matching_kwargs"] != serde_json::json!({"torch_device": "cpu"})
            && p.sorter_params_json
                .get("template_matching_engine")
                .is_none_or(|engine| engine == "wobble")
            && expected.get("job_kwargs").is_none_or(|job| {
                job.as_object()
                    .is_some_and(|map| map.get("n_jobs").is_none_or(|n| n == 1))
            })
            && self.effective_params_json["template_matching_engine"] == "sorrel-wobble"
        {
            expected["template_matching_engine"] = Value::from("sorrel-wobble");
        }
        if self.effective_params_json != expected {
            return Err(PARAMS_MISMATCH.into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RerunCellEvidence {
    pub matched_count: usize,
    pub rerun_fraction: f64,
    pub curated_fraction: f64,
    pub expected_chance_matches: f64,
    pub chance_p95_matches: f64,
}

impl From<&CellCorrespondence> for RerunCellEvidence {
    fn from(cell: &CellCorrespondence) -> Self {
        Self {
            matched_count: cell.matched_count,
            rerun_fraction: cell.rerun_fraction,
            curated_fraction: cell.curated_fraction,
            expected_chance_matches: cell.expected_chance_matches,
            chance_p95_matches: cell.chance_p95_matches,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RerunCoClusterEvidence {
    pub rerun_unit: u32,
    pub donor: RerunCellEvidence,
    pub candidate: RerunCellEvidence,
    /// All contested detections in this rerun unit, excluded from its awards.
    pub contested_count: usize,
    pub core_only_donor_global_rows: Vec<u32>,
    /// Binds confirmation to this plan, destination, rerun unit, and exact rows.
    pub apply_digest: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RerunCandidateSuggestion {
    pub cluster: ClusterId,
    pub rerun_units: Vec<RerunCoClusterEvidence>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RerunEvidenceReport {
    pub provenance: RerunOutputProvenance,
    pub matrix: RerunCorrespondenceMatrix,
    pub candidates: Vec<RerunCandidateSuggestion>,
    #[serde(skip)]
    plan_id: String,
}

fn apply_digest(plan_id: &str, dest: ClusterId, rerun_unit: u32, rows: &[u32]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"sorrel-rerun-apply-v1");
    hasher.update(plan_id.as_bytes());
    hasher.update(&dest.0.to_le_bytes());
    hasher.update(&rerun_unit.to_le_bytes());
    hasher.update(&(rows.len() as u64).to_le_bytes());
    for row in rows {
        hasher.update(&row.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

/// Interpret a sidecar's crop-frame detections as advisory evidence. All
/// pad-only detections are excluded before the global correspondence pass.
pub fn evaluate_rerun_output(
    plan: &RerunPlan,
    payload: &RerunOutputPayload,
    match_config: &RerunMatchConfig,
) -> Result<RerunEvidenceReport, String> {
    evaluate_rerun_output_cancellable(plan, payload, match_config, &AtomicBool::new(false))
        .map(|report| report.expect("cancellation is disabled"))
}

/// Evaluate rerun evidence, returning `Ok(None)` when cancelled.
pub fn evaluate_rerun_output_cancellable(
    plan: &RerunPlan,
    payload: &RerunOutputPayload,
    config: &RerunMatchConfig,
    cancel: &AtomicBool,
) -> Result<Option<RerunEvidenceReport>, String> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    plan.validate_id()?;
    payload.provenance.validate(plan)?;
    if FileStamp::read(&plan.provenance.raw_path).map_err(|e| e.to_string())? != plan.file_stamp {
        return Err("rerun raw recording changed after planning".into());
    }
    let p = &plan.provenance;
    let core = p.core();
    let crop_len = p.pad_end - p.pad_start;
    let mut units = BTreeSet::new();
    let mut detections = Vec::new();
    for unit in &payload.units {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if !units.insert(unit.unit_id) {
            return Err(format!("rerun output repeats unit {}", unit.unit_id));
        }
        if unit
            .peak_raw_col
            .is_some_and(|peak| !p.channels.iter().any(|c| c.raw_col == peak))
        {
            return Err(format!(
                "rerun output unit {} has a peak outside the channel map",
                unit.unit_id
            ));
        }
        for &frame in &unit.crop_frames {
            if frame >= crop_len {
                return Err(format!(
                    "rerun output frame {frame} is outside crop [0, {crop_len})"
                ));
            }
            let session_frame = p.pad_start + frame;
            if core.contains(session_frame) {
                detections.push(RerunDetection {
                    rerun_unit: unit.unit_id,
                    session_frame,
                });
            }
        }
    }
    let Some(matrix) =
        match_rerun_to_curated_cancellable(&detections, &plan.curated, core, config, cancel)
    else {
        return Ok(None);
    };
    let mut candidates: BTreeMap<_, Vec<_>> = matrix
        .curated_units
        .iter()
        .map(|unit| ClusterId(unit.curated_cluster))
        .filter(|&id| id != plan.donor)
        .map(|id| (id, Vec::new()))
        .collect();
    for cells in matrix.cells.chunk_by(|a, b| a.rerun_unit == b.rerun_unit) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(donor) = cells.iter().find(|c| c.curated_cluster == plan.donor.0) else {
            continue;
        };
        let contested_count = matrix
            .rerun_units
            .binary_search_by_key(&donor.rerun_unit, |u| u.rerun_unit)
            .ok()
            .map_or(0, |i| matrix.rerun_units[i].contested_detections);
        for cell in cells.iter().filter(|c| c.curated_cluster != plan.donor.0) {
            let dest = ClusterId(cell.curated_cluster);
            if let Some(entries) = candidates.get_mut(&dest) {
                entries.push(RerunCoClusterEvidence {
                    rerun_unit: donor.rerun_unit,
                    donor: donor.into(),
                    candidate: cell.into(),
                    contested_count,
                    core_only_donor_global_rows: donor.matched_global_rows.clone(),
                    apply_digest: apply_digest(
                        plan.plan_id(),
                        dest,
                        donor.rerun_unit,
                        &donor.matched_global_rows,
                    ),
                });
            }
        }
    }
    Ok(
        (!cancel.load(Ordering::Relaxed)).then(|| RerunEvidenceReport {
            provenance: payload.provenance.clone(),
            matrix,
            candidates: candidates
                .into_iter()
                .map(|(cluster, rerun_units)| RerunCandidateSuggestion {
                    cluster,
                    rerun_units,
                })
                .collect(),
            plan_id: plan.plan_id.clone(),
        }),
    )
}

impl RerunEvidenceReport {
    fn unit_for_candidate(
        &self,
        dest: ClusterId,
        rerun_unit: u32,
    ) -> Option<&RerunCoClusterEvidence> {
        self.candidates
            .iter()
            .find(|c| c.cluster == dest)?
            .rerun_units
            .iter()
            .find(|u| u.rerun_unit == rerun_unit)
    }

    /// Confirmation digest for this candidate and rerun unit, if reported.
    pub fn apply_digest_for(&self, dest: ClusterId, rerun_unit: u32) -> Option<&str> {
        self.unit_for_candidate(dest, rerun_unit)
            .map(|unit| unit.apply_digest.as_str())
    }

    /// Both curated units must exceed their own 95th-percentile chance counts.
    pub fn exceeds_chance(&self, unit: &RerunCoClusterEvidence) -> bool {
        self.matrix.chance_shift_trials > 0
            && (unit.donor.matched_count as f64) > unit.donor.chance_p95_matches
            && (unit.candidate.matched_count as f64) > unit.candidate.chance_p95_matches
    }

    /// Verify the live Feature A basis, then package exactly the matched donor
    /// rows. The caller must pass the result to `apply_rehome`, which repeats
    /// the curation checks atomically with the edit.
    pub fn commit_plan_for_candidate<P: DataProvider>(
        &self,
        plan: &RerunPlan,
        session: &Session<P>,
        dest: ClusterId,
        rerun_unit: u32,
        method: Method,
    ) -> Result<RehomeCommitPlan, String> {
        plan.validate_id()?;
        if self.plan_id != plan.plan_id || session.metrics_version() != plan.metrics_version {
            return Err("stale rerun plan or curation metrics; rerun the analysis".into());
        }
        validate_recording(&session.provider, &plan.provenance, &plan.file_stamp)?;
        let unit = self
            .unit_for_candidate(dest, rerun_unit)
            .ok_or("no donor/candidate co-clustering for this rerun unit")?;
        if self.matrix.chance_shift_trials == 0 {
            return Err(
                "cannot apply rerun core move without a chance baseline (0 shift trials)".into(),
            );
        }
        if !self.exceeds_chance(unit) {
            return Err(
                "rerun co-clustering does not exceed the 95th-percentile chance baseline".into(),
            );
        }
        let rows = &unit.core_only_donor_global_rows;
        let index = session.cluster_index();
        let live = index.global_indices(plan.donor);
        let times = index.all_spike_times();
        let core = plan.provenance.core();
        if rows.is_empty()
            || !rows.windows(2).all(|p| p[0] < p[1])
            || rows.iter().any(|&row| {
                live.binary_search(&row).is_err()
                    || !times.get(row as usize).is_some_and(|t| core.contains(t.0))
            })
        {
            return Err(
                "rerun selection must contain only sorted live donor rows from the scored core"
                    .into(),
            );
        }
        let basis = plan
            .basis_set
            .basis_for(dest, rows)
            .ok_or("destination was not shortlisted")?;
        validate_rehome_basis(session, &basis).map_err(|e| e.to_string())?;
        Ok(RehomeCommitPlan {
            basis,
            selected_global_rows: rows.clone(),
            method,
        })
    }
}

pub(crate) const MAX_SECONDS: u32 = 60;
pub(crate) const MAX_CHANNELS: usize = 16;
pub(crate) const MAX_RADIUS_UM: u32 = 200;
pub(crate) const MAX_TIMEOUT_MS: u64 = 120_000;

// No client-selected paths, device overrides, arbitrary parameters or
// notmerge escape hatch. The server alone chooses the interpreter.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Crop {
    donor: ClusterId,
    sorter: SorterId,
    start_s: Option<f64>,
    duration_s: Option<u32>,
    max_channels: Option<usize>,
    radius_um: Option<u32>,
    timeout_ms: Option<u64>,
}

fn validate_recording(
    p: &impl DataProvider,
    crop: &RerunProvenance,
    stamp: &FileStamp,
) -> Result<(), String> {
    let trace = trace_input(p).map_err(|e| e.to_string())?;
    if &trace.stamp != stamp
        || trace.raw.path != crop.raw_path
        || trace.rate != crop.sample_rate_hz
        || trace.n_channels != crop.n_raw_channels
        || trace.n_frames < crop.pad_end
        || trace.raw.dtype.phy_name() != crop.raw_dtype
        || trace.raw.offset != crop.raw_offset_bytes
        || trace.raw.hp_filtered != crop.already_highpassed
    {
        return Err("rerun raw recording changed after planning".into());
    }
    Ok(())
}

// All connections share the host's session Arc. The call borrows the host
// throughout, so its address cannot be recycled before returning the permit.
static ACTIVE: std::sync::Mutex<BTreeSet<usize>> = std::sync::Mutex::new(BTreeSet::new());
struct Permit(usize);
impl Drop for Permit {
    fn drop(&mut self) {
        ACTIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.0);
    }
}

// Core-local anchors avoid using a drifting unit's whole-recording peak.
fn crop_anchors<P: DataProvider>(
    s: &Session<P>,
    donor: ClusterId,
    contacts: &[Contact],
    core: &Range<u64>,
    radius: f64,
    is_noise: impl Fn(&P::Label) -> bool,
    cancel: &AtomicBool,
) -> Result<Option<Anchors>, RerunPreflightError> {
    let p = &s.provider;
    let nc = p.n_channels() as usize;
    let pre = (0.001 * p.sample_rate()).round() as usize;
    let len = 2 * pre + 1;
    if len * nc > 1_000_000 {
        return Err(RerunPreflightError::InvalidConfig("anchor trace too large"));
    }
    let mut energy = vec![0f64; contacts.len()];
    let mut peak = |id| -> Result<Option<usize>, RerunPreflightError> {
        let train = s.spike_times(id);
        let spikes = &train[anchor_range(train, core)];
        let n = spikes.len().min(5);
        if n == 0 {
            return Ok(None);
        }
        energy.fill(0.);
        for i in 0..n {
            let t = spikes[(2 * i + 1) * spikes.len() / (2 * n)];
            let start = t.0 - pre as u64;
            let trace = p
                .read_trace(SampleIndex(start), len as u32)
                .map_err(|source| RerunPreflightError::TraceRead { start, source })?;
            if trace.start.0 != start
                || trace.samples.len() != len * nc
                || trace.n_channels != p.n_channels()
            {
                return Err(RerunPreflightError::IncompleteTrace { start });
            }
            let samples = trace.samples.to_f32_centred();
            for (e, ch) in energy.iter_mut().zip(contacts) {
                let (lo, hi) = samples
                    .chunks_exact(nc)
                    .map(|row| row[ch.raw as usize])
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(v), hi.max(v))
                    });
                if lo.is_finite() && hi.is_finite() {
                    *e += f64::from(hi) - f64::from(lo);
                }
            }
        }
        Ok((0..energy.len())
            .filter(|&i| energy[i] > 0.)
            .max_by(|&a, &b| energy[a].total_cmp(&energy[b]).then(b.cmp(&a))))
    };
    let at = peak(donor)?.ok_or(RerunPreflightError::UnlocatedDonorShank)?;
    let donor_contact = &contacts[at];
    let [x, y] = donor_contact
        .xy
        .ok_or(RerunPreflightError::UnverifiedShank)?;
    let mut ranked = Vec::new();
    for c in (0..s.n_clusters()).map(ClusterId) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if c == donor || s.spike_times(c).is_empty() || s.label(c).as_ref().is_some_and(&is_noise) {
            continue;
        }
        let Some(i) = peak(c)? else { continue };
        let other = &contacts[i];
        let [u, v] = other.xy.ok_or(RerunPreflightError::UnverifiedShank)?;
        let distance = f64::from(x - u).hypot(f64::from(y - v));
        if other.shank == donor_contact.shank && distance <= radius {
            ranked.push((distance, c));
        }
    }
    ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    Ok(Some(Anchors {
        peak: Some(at),
        candidates: ranked.into_iter().take(12).map(|(_, c)| c).collect(),
    }))
}

/// Python sidecar script executed inside an isolated crop directory for local sorter reruns.
pub const RERUN_SCRIPT: &str = include_str!("sorrel_rerun.py");

#[cfg(windows)]
#[doc(hidden)]
pub mod windows_job;

// Keep the group leader unreaped until its workers have been signalled.
// try_wait reaps the pid, making a subsequent killpg unsafe.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn supervise(
    command: &mut std::process::Command,
    deadline: Instant,
) -> anyhow::Result<std::process::ExitStatus> {
    use std::os::unix::process::CommandExt;
    unsafe extern "C" {
        fn killpg(group: i32, signal: i32) -> i32;
        fn waitid(kind: i32, pid: u32, info: *mut std::ffi::c_void, options: i32) -> i32;
    }
    // P_PID, WEXITED | WNOHANG | WNOWAIT on these two ABIs.
    #[cfg(target_os = "linux")]
    const FLAGS: i32 = 4 | 1 | 0x01000000;
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 4 | 1 | 0x20;
    let mut child = command
        .process_group(0)
        .spawn()
        .context("spawn local sorter Python")?;
    let outcome = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break Err(anyhow::anyhow!("rerun_crop timed out"));
        }
        // SAFETY: Linux and Darwin siginfo_t fit in 256 bytes with <=8-byte
        // alignment. Only si_signo, the leading int on both ABIs, is inspected.
        let mut info = [0u64; 32];
        let ptr = info.as_mut_ptr();
        if unsafe { waitid(1, child.id(), ptr.cast(), FLAGS) } != 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::Interrupted {
                break Err(e.into());
            }
        } else if unsafe { *ptr.cast::<i32>() } != 0 {
            break Ok(());
        }
        std::thread::sleep(remaining.min(Duration::from_millis(10)));
    };
    // SAFETY: process_group(0) reserved this positive group id. No wait
    // above reaped the leader, even on a failed or successful exit.
    if unsafe { killpg(child.id() as i32, 9) } != 0 {
        let _ = child.kill();
    }
    let status = child.wait().context("reap sorter")?;
    outcome?;
    Ok(status)
}

#[cfg(windows)]
fn supervise(
    command: &mut std::process::Command,
    deadline: Instant,
) -> anyhow::Result<std::process::ExitStatus> {
    let (mut child, job) = windows_job::Job::spawn(command)?;
    let result = loop {
        if Instant::now() >= deadline {
            break Err(anyhow::anyhow!("rerun_crop timed out"));
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => break Err(e.into()),
        }
    };
    drop(job);
    child.wait()?;
    result
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn supervise(
    _: &mut std::process::Command,
    _: Instant,
) -> anyhow::Result<std::process::ExitStatus> {
    anyhow::bail!("no safe sorter process-tree supervision on this platform")
}

struct CropTempDir {
    path: PathBuf,
    removed: bool,
}

impl CropTempDir {
    fn new(prefix: &str) -> std::io::Result<Self> {
        use std::sync::atomic::AtomicU64;
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        let base = std::env::temp_dir();
        let pid = std::process::id();
        let nonce = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        #[cfg(not(windows))]
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        for attempt in 0..128u32 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("{prefix}{pid}-{nonce}-{seq}-{attempt}"));
            #[cfg(windows)]
            let created = windows_job::create_private_dir(&path);
            #[cfg(not(windows))]
            let created = builder.create(&path);
            match created {
                Ok(()) => {
                    return Ok(Self {
                        path,
                        removed: false,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not reserve a sorter crop directory",
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn close(mut self) -> std::io::Result<()> {
        self.removed = true;
        fs::remove_dir_all(&self.path)
    }
}

impl Drop for CropTempDir {
    fn drop(&mut self) {
        if !self.removed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn run_local(
    plan: &RerunPlan,
    python: Option<&Path>,
    deadline: Instant,
) -> anyhow::Result<RerunOutputPayload> {
    use std::process::{Command, Stdio};
    let key = format!(
        "SORREL_SORTER_PYTHON_{}",
        plan.provenance.sorter.as_str().to_ascii_uppercase()
    );
    let python = python
        .map(Path::to_path_buf)
        .or_else(|| {
            [&key[..], "SORREL_SORTER_PYTHON", "SORREL_PYTHON"]
                .iter()
                .find_map(|k| std::env::var_os(k).map(PathBuf::from))
        })
        .with_context(|| {
            format!("set {key} to an absolute local Python with the sorter installed")
        })?;
    ensure!(
        python.is_absolute() && python.is_file(),
        "sorter interpreter must be an absolute local file"
    );
    let tmp = CropTempDir::new("sorrel-crop-")?;
    let root = tmp.path().canonicalize()?;
    let script = root.join("sorrel_rerun.py");
    fs::write(&script, RERUN_SCRIPT)?;
    let input = root.join("plan.json");
    let output = root.join("output.json");
    fs::write(&input, serde_json::to_vec(plan)?)?;
    let mut cmd = Command::new(python);
    cmd.current_dir(&root)
        .arg("-I")
        .arg(script)
        .arg("--plan")
        .arg(input)
        .arg("--out")
        .arg(&output)
        .arg("--work-dir")
        .arg(root.join("sorter"))
        .env("TMPDIR", &root)
        .env("TEMP", &root)
        .env("TMP", &root)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    ensure!(
        Instant::now() < deadline,
        "rerun_crop timed out before sorter launch"
    );
    let status = supervise(&mut cmd, deadline)?;
    ensure!(
        status.success(),
        "local sorter {} failed ({status}); check {key} with the sorter probe",
        plan.provenance.sorter
    );
    let meta = output
        .symlink_metadata()
        .context("sorter produced no output.json")?;
    ensure!(
        meta.is_file() && meta.len() <= 8 * 1024 * 1024,
        "expected regular sorter output up to 8 MiB"
    );
    let payload: RerunOutputPayload =
        serde_json::from_slice(&fs::read(output)?).context("invalid sorter output")?;
    ensure!(
        payload.units.len() <= 256
            && payload
                .units
                .iter()
                .map(|u| u.crop_frames.len())
                .sum::<usize>()
                <= 100_000,
        "sorter exceeded 256 units or 100000 detections; reduce duration_s"
    );
    tmp.close().context("remove sorter work directory")?;
    Ok(payload)
}

pub(crate) struct Advisory {
    plan: RerunPlan,
    report: RerunEvidenceReport,
    seq: u64,
    records: u64,
    head: Option<u64>,
    handles: BTreeMap<String, (ClusterId, u32)>,
}

impl Advisory {
    fn check<P: DataProvider>(&self, s: &Session<P>, seq: u64) -> anyhow::Result<()> {
        ensure!(
            self.seq == seq
                && self.head == s.head()
                && self.records == s.journal().n_records()
                && self.plan.metrics_version == s.metrics_version(),
            "stale rerun handle; rerun_crop on the current head"
        );
        Ok(())
    }

    pub fn resolve<P: DataProvider>(
        &self,
        s: &Session<P>,
        seq: u64,
        id: &str,
    ) -> anyhow::Result<(RehomeCommitPlan, Value)> {
        self.check(s, seq)?;
        let &(dest, unit) = self
            .handles
            .get(id)
            .context("stale rerun handle; request rerun_crop again")?;
        let plan = self
            .report
            .commit_plan_for_candidate(
                &self.plan,
                s,
                dest,
                unit,
                Method::Algo("rerun+rehome".into()),
            )
            .map_err(anyhow::Error::msg)?;
        feedback(s, &plan.basis, plan.selected_global_rows.len())?;
        let matched = self
            .report
            .unit_for_candidate(dest, unit)
            .context("missing rerun unit")?;
        let provenance = json!({"handle":id,"sorter":self.report.provenance,"unit":unit,"crop":self.plan.provenance,
            "match":{"donor":matched.donor,"destination":matched.candidate,"contested":matched.contested_count},
            "stamp":self.plan.file_stamp,"apply_digest":matched.apply_digest,
            "records":self.records,"head":self.head,"seq":seq,"metrics_version":self.plan.metrics_version});
        Ok((plan, provenance))
    }

    fn summary<P: DataProvider>(
        &mut self,
        s: &Session<P>,
        seq: u64,
        deadline: Instant,
    ) -> anyhow::Result<Value> {
        self.check(s, seq)?;
        let p = &self.plan.provenance;
        let m = &self.report.matrix;
        let mut candidates = Vec::new();
        let mut pairs = Vec::new();
        let mut split_units = BTreeMap::<u32, Vec<u32>>::new();
        for cell in &m.cells {
            if cell.matched_count == 0 {
                continue;
            }
            pairs.push(json!({"rerun_unit":cell.rerun_unit,"cluster":cell.curated_cluster,"evidence":RerunCellEvidence::from(cell)}));
            if m.chance_shift_trials > 0 && cell.matched_count as f64 > cell.chance_p95_matches {
                split_units
                    .entry(cell.curated_cluster)
                    .or_default()
                    .push(cell.rerun_unit);
            }
        }
        split_units.retain(|_, v| v.len() > 1);
        for dest in &self.report.candidates {
            for unit in &dest.rerun_units {
                ensure!(
                    Instant::now() < deadline,
                    "rerun_crop timed out computing core metrics"
                );
                if !self.report.exceeds_chance(unit) {
                    continue;
                }
                let rows = &unit.core_only_donor_global_rows;
                let Some(basis) = self.plan.basis_set.basis_for(dest.cluster, rows) else {
                    continue;
                };
                if feedback(s, &basis, rows.len()).is_err() {
                    continue;
                }
                let id = format!("r{}.{}", self.plan.donor.0, crate::serve::random_token());
                self.handles
                    .insert(id.clone(), (dest.cluster, unit.rerun_unit));
                candidates.push(json!({"candidate":id,"destination":dest.cluster,"rerun_unit":unit.rerun_unit,
                    "rescued_core_spikes":rows.len(),"delta":core_delta(s,dest.cluster,rows,p.core())}));
            }
        }
        // A reciprocal majority is unique on both sides, unlike co-clustering.
        let one_to_one:Vec<_>=m.cells.iter().filter(|c|c.rerun_fraction>0.5 && c.curated_fraction>0.5)
            .map(|c|json!({"rerun_unit":c.rerun_unit,"cluster":c.curated_cluster,"matched":c.matched_count})).collect();
        Ok(
            json!({"advisory":true,"applied":false,"sorter":p.sorter,"sorter_version":self.report.provenance.sorter_version,
            "core":p.core(),"sample_rate_hz":p.sample_rate_hz,"channels":self.report.provenance.channel_raw_cols,
            "one_to_one_matches":one_to_one,"overlap":pairs,"split_subclusters":split_units,"rerun_units":m.rerun_units,
            "curated_units":m.curated_units,"contested":m.contested.len(),"candidates":candidates}),
        )
    }
}

pub(crate) fn feedback<P: DataProvider>(
    s: &Session<P>,
    basis: &crate::rehome::RehomeBasis,
    count: usize,
) -> anyhow::Result<()> {
    let (donor, dest) = (basis.donor, basis.destination);
    ensure!(
        !basis.allow_notmerge_override,
        "notmerge overrides are human-only"
    );
    ensure!(
        count == s.spike_times(donor).len() || !s.tags(donor).iter().any(|t| t == "notsplit"),
        "notsplit veto on donor {donor}"
    );
    for (a, b) in [(donor, dest), (dest, donor)] {
        ensure!(
            !s.tags(a).iter().any(|tag| tag
                .strip_prefix("notmerge:")
                .and_then(|v| v.parse::<u32>().ok())
                == Some(b.0)),
            "notmerge:{b} veto on {a}"
        );
    }
    Ok(())
}

fn core_delta<P: DataProvider>(
    s: &Session<P>,
    dest: ClusterId,
    rows: &[u32],
    core: RerunCoreWindow,
) -> Value {
    let index = s.cluster_index();
    let times = index.all_spike_times();
    let amps = index.spike_amplitudes_global();
    let dest_rows = index.global_indices(dest);
    let lo = dest_rows.partition_point(|&r| times[r as usize].0 < core.core_start);
    let hi = dest_rows.partition_point(|&r| times[r as usize].0 < core.core_end);
    let mut merged = Vec::with_capacity(hi - lo + rows.len());
    merged.extend_from_slice(&dest_rows[lo..hi]);
    let stats = |ids: &[u32]| {
        let train: Vec<_> = ids.iter().map(|&r| times[r as usize]).collect();
        let values: Vec<_> = ids
            .iter()
            .filter_map(|&r| amps.get(r as usize).copied())
            .collect();
        let n = sorrel_compute::isi_violations(
            &train,
            s.refractory().fixed_samples(s.provider.sample_rate()),
        );
        (
            n as i64,
            (values.len() == ids.len()).then(|| sorrel_compute::amplitude_snr(&values)),
        )
    };
    let before = stats(&merged);
    merged.extend_from_slice(rows);
    merged.sort_unstable_by_key(|&r| times[r as usize].0);
    let after = stats(&merged);
    json!({"destination_isi_violations":after.0-before.0,"destination_amplitude_snr":after.1.zip(before.1).map(|(a,b)|a-b)})
}

pub(crate) fn rerun_crop<P: DataProvider + HasGeometry + ApplyPhyLabel>(
    host: &SessionHost<P>,
    args: Crop,
    python: Option<&Path>,
    is_noise: impl Fn(&P::Label) -> bool,
) -> anyhow::Result<(Advisory, Value)> {
    let seconds = args.duration_s.unwrap_or(30);
    let channels = args.max_channels.unwrap_or(MAX_CHANNELS);
    let radius = args.radius_um.unwrap_or(MAX_RADIUS_UM);
    let timeout = args.timeout_ms.unwrap_or(MAX_TIMEOUT_MS);
    ensure!(
        (10..=MAX_SECONDS).contains(&seconds),
        "duration_s must be 10..={MAX_SECONDS}"
    );
    ensure!(
        (4..=MAX_CHANNELS).contains(&channels),
        "max_channels must be 4..={MAX_CHANNELS}"
    );
    ensure!(
        (1..=MAX_RADIUS_UM).contains(&radius),
        "radius_um must be 1..={MAX_RADIUS_UM}"
    );
    ensure!(
        (1..=MAX_TIMEOUT_MS).contains(&timeout),
        "timeout_ms must be 1..={MAX_TIMEOUT_MS}"
    );
    let key = std::sync::Arc::as_ptr(host.session()) as usize;
    ensure!(
        ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).insert(key),
        "rerun_crop already active on this host"
    );
    let _permit = Permit(key);
    let deadline = Instant::now() + Duration::from_millis(timeout);
    let read = || {
        host.session()
            .try_read()
            .map_err(|_| anyhow::anyhow!("session busy; retry rerun_crop after the edit"))
    };
    let cancel = AtomicBool::new(false);
    let (stop, rx) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let flag = &cancel;
        scope.spawn(move || {
            if rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                == Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            {
                flag.store(true, Ordering::Relaxed);
            }
        });
        let _stop = stop;
        let (plan, seq, records, head) = {
            let s = read()?;
            ensure!(
                s.provider.generative().is_none(),
                "rerun_crop requires a classical local recording"
            );
            ensure!(
                args.donor.0 < s.n_clusters() && !s.spike_times(args.donor).is_empty(),
                "donor must be a live cluster"
            );
            let sr = s.provider.exact_sample_rate()?;
            ensure!(
                (1000.0..=200000.0).contains(&sr),
                "rerun_crop requires 1–200 kHz"
            );
            let window_core = if let Some(start) = args.start_s {
                ensure!(
                    start.is_finite()
                        && start >= 0.
                        && (start + f64::from(seconds)) * sr <= s.provider.n_samples().0 as f64,
                    "start_s and duration_s must fit the recording"
                );
                let start = (start * sr).round() as u64;
                Some((
                    start,
                    start.saturating_add((f64::from(seconds) * sr).round() as u64),
                ))
            } else {
                None
            };
            let config = RerunPlanConfig {
                sorter: args.sorter,
                window_core,
                pad_sec: 5.,
                max_channels: channels,
                max_core_sec: seconds.into(),
                ..Default::default()
            };
            let plan = plan_with(&s, args.donor, &config, &cancel, |contacts, core| {
                crop_anchors(
                    &s,
                    args.donor,
                    contacts,
                    core,
                    radius.into(),
                    is_noise,
                    &cancel,
                )
            })?
            .context("rerun_crop timed out during preflight")?;
            (
                plan,
                host.publication_seq(),
                s.journal().n_records(),
                s.head(),
            )
        };
        let p = &plan.provenance;
        let [x, y] = p.channels[0].pos_um;
        ensure!(
            p.channels.iter().all(|c| c.shank == p.channels[0].shank
                && f64::from(c.pos_um[0] - x).hypot(f64::from(c.pos_um[1] - y))
                    <= f64::from(radius)),
            "channel crop exceeds radius_um; reduce max_channels"
        );
        ensure!(
            (p.pad_end - p.pad_start) * p.channels.len() as u64 <= 64_000_000
                && plan.curated.len() <= 100_000,
            "crop exceeds sample or anchor budget; reduce duration_s or max_channels"
        );
        let payload = run_local(&plan, python, deadline)?;
        let cfg = RerunMatchConfig::for_sample_rate(p.sample_rate_hz);
        let report = evaluate_rerun_output_cancellable(&plan, &payload, &cfg, &cancel)
            .map_err(anyhow::Error::msg)?
            .context("rerun_crop timed out during matching")?;
        let mut advisory = Advisory {
            plan,
            report,
            seq,
            records,
            head,
            handles: BTreeMap::new(),
        };
        let s = read()?;
        let summary = advisory.summary(&s, host.publication_seq(), deadline)?;
        ensure!(Instant::now() < deadline, "rerun_crop timed out");
        Ok((advisory, summary))
    })
}

/// Validate and atomically commit an already-taken `propose_rerun` proposal
/// as a human edit. Used by both [`accept_rerun`] and the GUI's proposal
/// acceptance path so neither can downgrade a two-unit move into a raw split.
pub fn apply_rerun_proposal<P: DataProvider + ApplyPhyLabel>(
    host: &SessionHost<P>,
    p: &crate::proposals::Proposal,
) -> anyhow::Result<crate::host::HostEvent> {
    use crate::command::{Actor, CurationCommand};
    use crate::proposals::{self, Outcome};
    let result = host.apply_built(Actor::Human, |s| {
        let a = &p.args;
        ensure!(
            a["action"] == "rerun_rehome" && p.outcome == Outcome::Pending,
            "not a pending rerun proposal"
        );
        let plan: RehomeCommitPlan = serde_json::from_value(a["plan"].clone())?;
        let evidence = &a["evidence"];
        ensure!(
            evidence["seq"] == host.publication_seq()
                && evidence["records"] == s.journal().n_records()
                && evidence["head"] == json!(s.head())
                && evidence["metrics_version"] == s.metrics_version(),
            "stale rerun proposal; rerun_crop again"
        );
        let source: RerunOutputProvenance = serde_json::from_value(evidence["sorter"].clone())?;
        let crop: RerunProvenance = serde_json::from_value(evidence["crop"].clone())?;
        let stamp = serde_json::from_value(evidence["stamp"].clone())?;
        validate_recording(&s.provider, &crop, &stamp).map_err(anyhow::Error::msg)?;
        let live = validate_rehome_basis(s, &plan.basis)?;
        let times = s.cluster_index().all_spike_times();
        let core = crop.core();
        ensure!(
            plan.selected_global_rows
                .iter()
                .all(|&row| times.get(row as usize).is_some_and(|t| core.contains(t.0))),
            "rerun selection outside the scored core"
        );
        let donor = plan.basis.donor;
        let target = plan.basis.destination;
        let rows = &plan.selected_global_rows;
        feedback(s, &plan.basis, rows.len())?;
        let unit: u32 = serde_json::from_value(evidence["unit"].clone())?;
        ensure!(
            !rows.is_empty()
                && rows.windows(2).all(|p| p[0] < p[1])
                && proposals::basis_of(rows) == plan.basis.selection_basis
                && evidence["apply_digest"] == apply_digest(&source.plan_id, target, unit, rows),
            "invalid rerun selection"
        );
        let mut children = Vec::new();
        // The standard proposal acceptance path labels human-reviewed
        // agent edits before the split, so the child inherits the source.
        for cluster in [donor, target] {
            let mut tags = s.tags(cluster).to_vec();
            tags.retain(|t| !t.starts_with("review:"));
            for tag in [p.source.tag(), "src:human"] {
                if !tags.iter().any(|t| t == tag) {
                    tags.push(tag.into());
                }
            }
            if tags != s.tags(cluster) {
                children.push(CurationCommand::Tag { cluster, tags });
            }
        }
        let moved = if rows == live {
            donor
        } else {
            let child = ClusterId(s.n_clusters());
            let spike_idx = local_indices(live, rows)?;
            children.push(CurationCommand::Split {
                cluster: donor,
                spike_idx,
                new_cluster: child,
                by: Method::Algo("rerun+rehome".into()),
            });
            child
        };
        children.push(CurationCommand::Merge {
            sources: vec![moved],
            target,
        });
        Ok(Some(CurationCommand::Batch { children }))
    });
    result?.context("no rerun edit")
}

/// Accept a `propose_rerun` review as one checked, undoable edit. This is a
/// human-side API, deliberately not an MCP command. A generic split acceptor
/// cannot validate the destination or implement the second half of a move.
pub fn accept_rerun<P: DataProvider + ApplyPhyLabel>(
    host: &SessionHost<P>,
    save_dir: &Path,
    id: u64,
) -> anyhow::Result<crate::host::HostEvent> {
    use crate::proposals::{self, Outcome};
    let p = host
        .take_proposal(id)
        .context("no pending proposal with this id")?;
    match apply_rerun_proposal(host, &p) {
        Ok(ev) => {
            proposals::record_outcome(save_dir, id, Outcome::Accepted)
                .context("rerun applied, but could not log acceptance")?;
            Ok(ev)
        }
        Err(err) => {
            host.propose(p);
            Err(err)
        }
    }
}

pub(crate) fn local_indices(live: &[u32], rows: &[u32]) -> anyhow::Result<Vec<u32>> {
    rows.iter()
        .map(|r| {
            live.binary_search(r)
                .ok()
                .map(|i| i as u32)
                .context("stale donor spike")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rehome::apply_rehome, Actor, CurationCommand, PhyLabelOp, SessionHost};
    use sorrel_io::{ChannelId, SessionSpan, SpanSource, TraceDtype, TraceSamples, TraceSlice};
    use std::sync::Arc;

    const DONOR: ClusterId = ClusterId(0);
    const DEST: ClusterId = ClusterId(1);
    const NO_ANCHORS: ClusterId = ClusterId(2);
    const FRAMES: u64 = 50_000;
    const CHANNELS: usize = 6;

    struct Fixture {
        dir: tempfile::TempDir,
        path: PathBuf,
        spikes: Vec<Vec<SampleIndex>>,
        trace: Vec<f32>,
        n_frames: u64,
        has_trace: bool,
        has_positions: bool,
        rate: f32,
        has_file: bool,
        has_shanks: bool,
        gapped: bool,
        missing_frame: Option<u64>,
        highpassed: bool,
        cancel_after_read_at: Option<(u64, Arc<AtomicBool>)>,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("recording.dat");
            let spikes: Vec<Vec<_>> = [
                &[
                    10, 1000, 1999, 2000, 3000, 3500, 4000, 6000, 8000, 16_000, 22_000, 45_000,
                ][..],
                &[2200, 3200, 3502, 4200, 16_050],
                &[18_000, 23_000],
            ]
            .map(|times| times.iter().copied().map(SampleIndex).collect())
            .into();
            let mut trace = vec![0.0_f32; FRAMES as usize * CHANNELS];
            for time in spikes.iter().flatten() {
                trace[time.0 as usize * CHANNELS] = -10.0;
            }
            fs::write(
                &path,
                trace
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            Self {
                dir,
                path,
                spikes,
                trace,
                n_frames: FRAMES,
                has_trace: true,
                has_file: true,
                has_positions: true,
                rate: 1000.0,
                has_shanks: true,
                gapped: false,
                missing_frame: None,
                highpassed: true,
                cancel_after_read_at: None,
            }
        }

        fn long_recording(spikes: [&[u64]; 3]) -> Self {
            let mut fixture = Self::new();
            fixture.n_frames = 500_000;
            fixture
                .trace
                .resize(fixture.n_frames as usize * CHANNELS, 0.0);
            fixture.spikes = spikes
                .map(|times| times.iter().copied().map(SampleIndex).collect())
                .into();
            for spike in fixture.spikes.iter().flatten() {
                fixture.trace[spike.0 as usize * CHANNELS] = -10.0;
            }
            File::options()
                .write(true)
                .open(&fixture.path)
                .unwrap()
                .set_len(fixture.n_frames * CHANNELS as u64 * 4)
                .unwrap();
            fixture
        }
    }

    impl DataProvider for Fixture {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            self.rate
        }
        fn n_channels(&self) -> u32 {
            CHANNELS as u32
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(self.n_frames)
        }
        fn n_clusters(&self) -> u32 {
            self.spikes.len() as u32
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            &self.spikes[c.idx()]
        }
        fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
            let end = start.0 + u64::from(len);
            let data = if self
                .missing_frame
                .is_some_and(|t| (start.0..end).contains(&t))
            {
                &[]
            } else {
                &self.trace[start.0 as usize * CHANNELS..end as usize * CHANNELS]
            };
            if let Some((frame, cancel)) = &self.cancel_after_read_at {
                if *frame == start.0 {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            TraceSlice {
                start,
                n_channels: self.n_channels(),
                samples: TraceSamples::F32(data),
            }
        }
        fn initial_labels(&self) -> Vec<Self::Label> {
            vec![0; self.spikes.len()]
        }
        fn has_trace(&self) -> bool {
            self.has_trace
        }
        fn raw_file(&self) -> Option<RawFile> {
            self.has_file.then(|| RawFile {
                path: self.path.clone(),
                dtype: TraceDtype::F32,
                offset: 0,
                hp_filtered: self.highpassed,
            })
        }
        fn phy_dir(&self) -> Option<&Path> {
            Some(self.dir.path())
        }
        fn session_span(&self) -> SessionSpan {
            if self.gapped {
                SessionSpan::from_intervals(
                    vec![
                        (SampleIndex(0), SampleIndex(500)),
                        (SampleIndex(600), SampleIndex(FRAMES)),
                    ],
                    SpanSource::Trace,
                )
            } else {
                self.n_frames.into()
            }
        }
    }

    impl HasGeometry for Fixture {
        fn channel_positions(&self) -> &[[f32; 2]] {
            if !self.has_positions {
                return &[];
            }
            &[
                [0., 0.],
                [0., 20.],
                [0., 40.],
                [0., 60.],
                [200., 20.],
                [200., 40.],
                [0., 80.],
            ]
        }
        fn channel_shanks(&self) -> &[u32] {
            if self.has_shanks {
                &[9, 9, 9, 9, 11, 11, 9]
            } else {
                &[]
            }
        }
        fn channel_map(&self) -> &[ChannelId] {
            &[
                ChannelId(0),
                ChannelId(2),
                ChannelId(1),
                ChannelId(3),
                ChannelId(4),
                ChannelId(5),
                ChannelId(u32::MAX),
            ]
        }
    }

    impl ApplyPhyLabel for Fixture {
        fn label_from_op(op: PhyLabelOp) -> u8 {
            op as u8
        }
    }

    fn config() -> RerunPlanConfig {
        RerunPlanConfig {
            window_core: Some((2000, 6000)),
            pad_sec: 1.0,
            min_effective_pad_sec: 0.5,
            min_core_sec: 1.0,
            max_core_sec: 7.0,
            ..RerunPlanConfig::default()
        }
    }

    fn payload(plan: &RerunPlan) -> RerunOutputPayload {
        let p = &plan.provenance;
        let resolved_device = match (p.requested_device, p.sorter) {
            (ComputeDevice::Auto, SorterId::RtSort) => ComputeDevice::Cuda(None),
            (ComputeDevice::Auto, _) => ComputeDevice::Cpu,
            (explicit, _) => explicit,
        };
        let unit = |unit_id, frames: &[u64]| RerunOutputUnit {
            unit_id,
            crop_frames: frames.iter().map(|t| t - p.pad_start).collect(),
            peak_raw_col: Some(0),
        };
        RerunOutputPayload {
            provenance: RerunOutputProvenance {
                plan_id: plan.plan_id().into(),
                dataset_identity: p.dataset_identity.clone(),
                raw_path: p.raw_path.clone(),
                sample_rate_hz: p.sample_rate_hz,
                channel_raw_cols: p.channels.iter().map(|c| c.raw_col).collect(),
                segment_index: 0,
                pad_start: p.pad_start,
                pad_end: p.pad_end,
                sorter: p.sorter,
                requested_device: p.requested_device,
                resolved_device,
                preprocessing_owner: p.preprocessing_owner,
                sorter_version: "test-version".into(),
                effective_params_json: p
                    .sorter
                    .spec()
                    .build_effective_params(
                        resolved_device,
                        p.preprocessing_owner,
                        p.already_highpassed,
                        p.channels.len(),
                        (p.pad_end - p.pad_start) as f64 / p.sample_rate_hz,
                        &p.sorter_params_json,
                    )
                    .unwrap(),
            },
            units: vec![
                unit(7, &[1000, 1999, 2000, 2200, 3501, 4000, 4200, 6000]),
                unit(8, &[3000, 3200]),
            ],
        }
    }

    fn match_config() -> RerunMatchConfig {
        RerunMatchConfig {
            tolerance_samples: 1,
            min_shift_samples: 50,
            ..RerunMatchConfig::default()
        }
    }

    #[test]
    fn padded_frame_cap_floors_fractional_rates() {
        let limits = window_limits(&config(), 1000.003).unwrap();
        assert_eq!(limits.max_padded, 240_000);
    }

    #[test]
    fn preflight_rejects_oversized_padding_before_reading_the_crop() {
        let mut fixture = Fixture::new();
        fixture.n_frames = 300_000;
        fixture.spikes[0] = vec![SampleIndex(80_000), SampleIndex(84_000)];
        fixture.missing_frame = Some(0);
        File::options()
            .write(true)
            .open(&fixture.path)
            .unwrap()
            .set_len(fixture.n_frames * CHANNELS as u64 * 4)
            .unwrap();
        let session = Session::in_memory(fixture);
        for (window, pad_sec, error) in [
            (
                (80_000, 100_000),
                120.0,
                "requested padding exceeds 60 seconds per side",
            ),
            (
                (60_000, 241_000),
                60.0,
                "padded sorter input exceeds 240 seconds",
            ),
        ] {
            let config = RerunPlanConfig {
                window_core: Some(window),
                pad_sec,
                max_core_sec: 190.0,
                ..RerunPlanConfig::default()
            };
            assert!(matches!(
                plan_bounded_rerun(&session, DONOR, &config),
                Err(RerunPreflightError::InvalidConfig(reason)) if reason == error
            ));
        }
    }

    #[test]
    fn automatic_and_alternative_cores_respect_padded_duration() {
        let session = Session::in_memory(Fixture::long_recording([
            &[140_000, 290_000],
            &[265_000],
            &[430_000],
        ]));
        let config = RerunPlanConfig {
            pad_sec: 60.0,
            ..RerunPlanConfig::default()
        };
        let limits = window_limits(&config, 1000.0).unwrap();
        let plan = plan_bounded_rerun(&session, DONOR, &config).unwrap();
        let p = &plan.provenance;
        assert_eq!(plan.donor_core_anchor_count, 1);
        assert!(p.pad_end - p.pad_start <= limits.max_padded);
        assert_eq!(p.core_end - p.core_start, 175_000);
        let suggestion = |cluster| {
            plan.candidate_anchors
                .iter()
                .find(|report| report.cluster == cluster)
                .unwrap()
                .suggested_anchor_window
        };
        let alternative = RerunPlanConfig {
            window_core: Some(suggestion(DEST).unwrap()),
            ..config.clone()
        };
        let plan = plan_bounded_rerun(&session, DONOR, &alternative).unwrap();
        assert!(plan
            .candidate_anchors
            .iter()
            .any(|report| report.cluster == DEST && report.status == AnchorStatus::Assessable));
        assert_eq!(suggestion(NO_ANCHORS), None);
    }

    #[test]
    fn automatic_core_fits_a_minimum_width_only_near_the_edge() {
        let config = RerunPlanConfig {
            pad_sec: 60.0,
            min_core_sec: 121.0,
            ..RerunPlanConfig::default()
        };
        let limits = window_limits(&config, 1000.0).unwrap();
        let session = Session::in_memory(Fixture::long_recording([
            &[140_000],
            &[265_000],
            &[430_000],
        ]));
        let plan = plan_bounded_rerun(&session, DONOR, &config).unwrap();
        let p = &plan.provenance;
        assert_eq!(p.pad_start, 0);
        assert!(p.pad_end - p.pad_start <= limits.max_padded);
        assert!(p.core_end - p.core_start >= 121_000);

        let session = Session::in_memory(Fixture::long_recording([
            &[250_000],
            &[265_000],
            &[430_000],
        ]));
        assert!(matches!(
            plan_bounded_rerun(&session, DONOR, &config),
            Err(RerunPreflightError::InvalidConfig(
                "padded sorter input exceeds 240 seconds"
            ))
        ));
    }

    #[test]
    fn alternative_core_fits_widely_separated_anchors_near_the_edge() {
        let session =
            Session::in_memory(Fixture::long_recording([&[10_000], &[150_000], &[430_000]]));
        let mut config = RerunPlanConfig {
            pad_sec: 60.0,
            min_core_sec: 121.0,
            ..RerunPlanConfig::default()
        };
        let plan = plan_bounded_rerun(&session, DONOR, &config).unwrap();
        let report = plan
            .candidate_anchors
            .iter()
            .find(|r| r.cluster == DEST)
            .unwrap();
        assert_eq!(report.status, AnchorStatus::UnassessableNoAnchors);
        config.window_core = Some(report.suggested_anchor_window.unwrap());
        let plan = plan_bounded_rerun(&session, DONOR, &config).unwrap();
        let p = &plan.provenance;
        assert_eq!(p.pad_start, 0);
        assert_eq!(Some((p.core_start, p.core_end)), config.window_core);
        assert!(p.pad_end - p.pad_start <= 240_000);
        assert!(plan
            .candidate_anchors
            .iter()
            .any(|report| report.cluster == DEST && report.status == AnchorStatus::Assessable));
    }

    #[test]
    fn automatic_core_reports_invalid_core_when_the_safe_domain_is_too_short() {
        let session = Session::in_memory(Fixture::new());
        let config = RerunPlanConfig {
            min_core_sec: 45.0,
            ..RerunPlanConfig::default()
        };
        assert!(matches!(
            plan_bounded_rerun(&session, DONOR, &config),
            Err(RerunPreflightError::InvalidCore {
                start: 5_000,
                end: 45_000
            })
        ));
    }

    #[test]
    fn preflight_rejects_missing_raw_or_unresident_trace_and_gapped_recording() {
        let mut fixture = Fixture::new();
        fixture.has_trace = false;
        assert!(matches!(
            plan_bounded_rerun(&Session::in_memory(fixture), DONOR, &config()),
            Err(RerunPreflightError::MissingTrace)
        ));
        let mut fixture = Fixture::new();
        fixture.has_file = false;
        assert!(matches!(
            plan_bounded_rerun(&Session::in_memory(fixture), DONOR, &config()),
            Err(RerunPreflightError::MissingRawFile)
        ));
        let mut fixture = Fixture::new();
        fixture.gapped = true;
        assert!(matches!(
            plan_bounded_rerun(&Session::in_memory(fixture), DONOR, &config()),
            Err(RerunPreflightError::UnsupportedLayout(_))
        ));
        for frame in [1000, 3600, 6999] {
            let mut fixture = Fixture::new();
            fixture.missing_frame = Some(frame);
            assert!(matches!(
                plan_bounded_rerun(&Session::in_memory(fixture), DONOR, &config()),
                Err(RerunPreflightError::IncompleteTrace { .. })
            ));
        }
    }

    #[test]
    fn cancellation_during_crop_skips_remaining_probes() {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut fixture = Fixture::new();
        fixture.cancel_after_read_at = Some((6999, Arc::clone(&cancel)));
        // This interior hole must not be probed after the boundary read cancels.
        fixture.missing_frame = Some(3600);
        let session = Session::in_memory(fixture);
        assert!(
            plan_bounded_rerun_cancellable(&session, DONOR, &config(), &cancel)
                .unwrap()
                .is_none()
        );
        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn location_required_sorters_reject_unverified_explicit_contacts() {
        let mut fixture = Fixture::new();
        fixture.has_positions = false;
        fixture.rate = 12_001.0;
        let session = Session::in_memory(fixture);
        for sorter in [SorterId::Kilosort4, SorterId::VanillaSort] {
            let cfg = RerunPlanConfig {
                sorter,
                explicit_channels: Some(vec![0, 1, 2, 3]),
                pad_sec: 0.1,
                min_effective_pad_sec: 0.05,
                min_core_sec: 0.1,
                ..config()
            };
            assert!(matches!(
                plan_bounded_rerun(&session, DONOR, &cfg),
                Err(RerunPreflightError::UnverifiedLocations { sorter: rejected })
                    if rejected == sorter
            ));
        }
    }

    #[test]
    fn vanilla_requires_more_than_12_khz_and_four_contacts_on_each_shank() {
        let cfg = RerunPlanConfig {
            sorter: SorterId::VanillaSort,
            explicit_channels: Some(vec![0, 1, 4, 5]),
            pad_sec: 0.1,
            min_effective_pad_sec: 0.05,
            min_core_sec: 0.1,
            ..config()
        };
        for (rate, expected) in [
            (11_999.0, "sample rate above 12000 Hz"),
            (12_000.0, "sample rate above 12000 Hz"),
            (12_001.0, "shank 9 has 2"),
        ] {
            let mut fixture = Fixture::new();
            fixture.rate = rate;
            let result = plan_bounded_rerun(&Session::in_memory(fixture), DONOR, &cfg);
            assert!(matches!(
                result,
                Err(RerunPreflightError::UnsupportedSorterConfig(reason)) if reason.contains(expected)
            ));
        }
        let mut fixture = Fixture::new();
        fixture.rate = 12_001.0;
        fixture.highpassed = false;
        let cfg = RerunPlanConfig {
            explicit_channels: Some(vec![0, 1, 2, 3]),
            ..cfg
        };
        assert!(plan_bounded_rerun(&Session::in_memory(fixture), DONOR, &cfg).is_ok());
    }

    #[test]
    fn vanilla_preflight_rejects_bypassing_its_internal_filter() {
        for (owner, highpassed) in [
            (PreprocessingOwner::Sorrel, false),
            (PreprocessingOwner::Sorter, true),
        ] {
            let mut fixture = Fixture::new();
            fixture.rate = 12_001.0;
            fixture.highpassed = highpassed;
            let cfg = RerunPlanConfig {
                sorter: SorterId::VanillaSort,
                preprocessing_owner: owner,
                explicit_channels: Some(vec![0, 1, 2, 3]),
                pad_sec: 0.1,
                min_effective_pad_sec: 0.05,
                min_core_sec: 0.1,
                ..config()
            };
            assert!(matches!(
                plan_bounded_rerun(&Session::in_memory(fixture), DONOR, &cfg),
                Err(RerunPreflightError::UnsupportedSorterConfig(reason))
                    if reason.contains("VanillaSort cannot disable its internal filter")
            ));
        }
    }

    #[test]
    fn plan_identity_binds_device_owner_and_overrides() {
        let session = Session::in_memory(Fixture::new());
        let baseline = plan_bounded_rerun(&session, DONOR, &config()).unwrap();
        for cfg in [
            RerunPlanConfig {
                device: ComputeDevice::Cpu,
                ..config()
            },
            RerunPlanConfig {
                preprocessing_owner: PreprocessingOwner::Sorrel,
                ..config()
            },
            RerunPlanConfig {
                sorter_params_json: serde_json::json!({"apply_motion_correction": false}),
                ..config()
            },
        ] {
            let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
            assert_ne!(plan.plan_id(), baseline.plan_id());
        }
        assert_eq!(
            baseline.provenance.effective_sorter_params_json,
            serde_json::json!({"apply_preprocessing": false, "apply_motion_correction": false})
        );
    }

    #[test]
    fn explicit_raw_columns_can_bypass_absent_but_not_invented_shanks() {
        let mut fixture = Fixture::new();
        fixture.has_shanks = false;
        let session = Session::in_memory(fixture);
        assert!(matches!(
            plan_bounded_rerun(&session, DONOR, &config()),
            Err(RerunPreflightError::UnverifiedShank)
        ));
        let cfg = RerunPlanConfig {
            explicit_channels: Some(vec![2, 0, 3, 1]),
            ..config()
        };
        let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
        let columns: Vec<_> = plan
            .provenance
            .channels
            .iter()
            .map(|c| (c.raw_col, c.shank))
            .collect();
        assert_eq!(
            columns,
            [(2, u32::MAX), (0, u32::MAX), (3, u32::MAX), (1, u32::MAX)]
        );
        for columns in [vec![2, 0, 3, 6], vec![2, 0, 3, 3]] {
            let cfg = RerunPlanConfig {
                explicit_channels: Some(columns),
                ..config()
            };
            assert!(matches!(
                plan_bounded_rerun(&session, DONOR, &cfg),
                Err(RerunPreflightError::InvalidConfig(_))
            ));
        }

        fs::write(
            session.provider.dir.path().join("probe.json"),
            serde_json::json!({"probes": [{
                "contact_positions": [[0, 0], [0,20], [0,40], [0,60], [200,0], [200,20], [0,80]],
                "device_channel_indices": [0,2,1,3,4,5,-1],
                "shank_ids": ["", "", "", "", "", "", ""],
            }]})
            .to_string(),
        )
        .unwrap();
        assert!(matches!(
            plan_bounded_rerun(&session, DONOR, &config()),
            Err(RerunPreflightError::UnverifiedShank)
        ));
        assert!(plan_bounded_rerun(&session, DONOR, &cfg).is_ok());
    }

    #[test]
    fn automatic_selection_and_sorter_minimum_keep_exact_shank_labels() {
        let mut fixture = Fixture::new();
        fixture.rate = 12_001.0;
        fs::write(
            fixture.dir.path().join("probe.json"),
            serde_json::json!({"probes": [{
                "contact_positions": [[0,0], [0,20], [0,40], [0,60], [0,80], [0,100]],
                "shank_ids": ["01", "01", "1", "1", "1", "1"],
            }]})
            .to_string(),
        )
        .unwrap();
        let session = Session::in_memory(fixture);
        let cfg = RerunPlanConfig {
            min_channels: 2,
            pad_sec: 0.1,
            min_effective_pad_sec: 0.05,
            min_core_sec: 0.1,
            ..config()
        };
        let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
        let channels = plan
            .provenance
            .channels
            .iter()
            .map(|c| (c.raw_col, c.shank));
        assert!(channels.eq([(0, 0), (1, 0)]));

        let vanilla = RerunPlanConfig {
            sorter: SorterId::VanillaSort,
            ..cfg
        };
        assert!(matches!(
            plan_bounded_rerun(&session, DONOR, &vanilla),
            Err(RerunPreflightError::UnsupportedSorterConfig(reason)) if reason.contains("shank 0 has 2")
        ));
    }

    #[test]
    fn zero_donor_anchors_fail_and_zero_candidate_anchors_get_an_alternative() {
        let session = Session::in_memory(Fixture::new());
        let cfg = RerunPlanConfig {
            window_core: Some((9000, 11_000)),
            ..config()
        };
        assert!(matches!(
            plan_bounded_rerun(&session, DONOR, &cfg),
            Err(RerunPreflightError::NoDonorSpikesInCore { donor: DONOR })
        ));
        let plan = plan_bounded_rerun(&session, DONOR, &config()).unwrap();
        assert_eq!(plan.donor_core_anchor_count, 4);
        let candidate = plan
            .candidate_anchors
            .iter()
            .find(|c| c.cluster == NO_ANCHORS)
            .unwrap();
        assert_eq!(candidate.status, AnchorStatus::UnassessableNoAnchors);
        assert_eq!(candidate.core_anchor_count, 0);
        let (start, end) = candidate.suggested_anchor_window.unwrap();
        assert!(end - start <= 7000);
        for cluster in [DONOR, NO_ANCHORS] {
            assert!(session
                .spike_times(cluster)
                .iter()
                .any(|t| (start..end).contains(&t.0)));
        }
    }

    #[test]
    fn recording_edges_trim_the_scored_core_and_keep_effective_padding() {
        let mut fixture = Fixture::new();
        fixture.spikes[0].extend([SampleIndex(48_000), SampleIndex(49_990)]);
        let session = Session::in_memory(fixture);
        for ((start, end), expected, excluded) in [
            ((0, 3000), (500, 3000), 10),
            ((47_000, FRAMES), (47_000, 49_500), 49_990),
        ] {
            let cfg = RerunPlanConfig {
                window_core: Some((start, end)),
                explicit_channels: Some(vec![0, 1, 2, 3]),
                ..config()
            };
            let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
            assert!(plan.boundary_trimmed);
            assert_eq!(
                (plan.provenance.core_start, plan.provenance.core_end),
                expected
            );
            assert!(plan.actual_pad_left_samples >= 500 && plan.actual_pad_right_samples >= 500);
            assert!(plan.curated.iter().all(|c| c.session_frame != excluded));
        }
    }

    #[test]
    fn automatic_window_uses_densest_donor_epoch_and_verified_shank_order() {
        let session = Session::in_memory(Fixture::new());
        let plan = plan_bounded_rerun(
            &session,
            DONOR,
            &RerunPlanConfig {
                window_core: None,
                ..config()
            },
        )
        .unwrap();
        let p = &plan.provenance;
        assert_eq!(p.core_end - p.core_start, 7000);
        assert_eq!(plan.donor_core_anchor_count, 7);
        assert_eq!(
            p.channels
                .iter()
                .map(|c| (c.raw_col, c.shank))
                .collect::<Vec<_>>(),
            [(0, 9), (2, 9), (1, 9), (3, 9)]
        );
    }

    #[test]
    fn sidecar_provenance_and_crop_bounds_fail_closed() {
        let session = Session::in_memory(Fixture::new());
        let plan = plan_bounded_rerun(&session, DONOR, &config()).unwrap();
        let valid = payload(&plan);
        for (field, value) in [
            ("pad_start", Value::from(1001)),
            ("channel_raw_cols", serde_json::json!([2, 0, 1, 3])),
            ("sorter", Value::from("simple")),
            ("requested_device", Value::from("cpu")),
            ("preprocessing_owner", Value::from("sorrel")),
            ("plan_id", Value::from("different-curation-basis")),
            ("sample_rate_hz", Value::from(1000.1)),
            ("effective_params_json", serde_json::json!([])),
            ("segment_index", Value::from(1)),
        ] {
            let mut wire = serde_json::to_value(&valid).unwrap();
            wire["provenance"][field] = value;
            let mismatch = serde_json::from_value(wire).unwrap();
            assert_eq!(
                evaluate_rerun_output(&plan, &mismatch, &match_config()).unwrap_err(),
                format!("rerun output provenance mismatch: {field}")
            );
        }
        let mut invalid = valid;
        invalid.units[0].crop_frames.push(6000);
        assert!(evaluate_rerun_output(&plan, &invalid, &match_config())
            .unwrap_err()
            .contains("outside crop"));
    }

    #[test]
    fn cancelled_evaluation_returns_no_evidence() {
        let session = Session::in_memory(Fixture::new());
        let plan = plan_bounded_rerun(&session, DONOR, &config()).unwrap();
        let mut output = payload(&plan);
        assert!(
            evaluate_rerun_output(&plan, &output, &match_config())
                .unwrap()
                .matrix
                .chance_shift_trials
                > 0
        );
        // A pre-cancelled evaluation must not reach crop frame validation.
        output.units[0].crop_frames.push(6000);
        assert!(evaluate_rerun_output_cancellable(
            &plan,
            &output,
            &match_config(),
            &AtomicBool::new(true),
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn sidecar_rejects_tampered_effective_params_before_correspondence() {
        use serde_json::json;

        let session = Session::in_memory(Fixture::new());
        for (sorter, overrides, changes) in [
            (
                SorterId::Kilosort4,
                json!({}),
                vec![("torch_device", json!("cpu"))],
            ),
            (
                SorterId::Lupin,
                json!({"template_matching_kwargs": {"torch_batch_size": 16}}),
                vec![
                    ("apply_preprocessing", json!(true)),
                    ("apply_motion_correction", Value::Null),
                    (
                        "template_matching_kwargs",
                        json!({"engine": "torch", "torch_device": "cuda:0", "torch_batch_size": 8}),
                    ),
                    ("job_kwargs", json!({"n_jobs": 2})),
                    ("unexpected", json!(true)),
                ],
            ),
        ] {
            let cfg = RerunPlanConfig {
                sorter,
                device: ComputeDevice::Cuda(Some(0)),
                sorter_params_json: overrides,
                ..config()
            };
            let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
            let valid = payload(&plan);
            assert!(evaluate_rerun_output(&plan, &valid, &match_config()).is_ok());
            for (key, value) in changes {
                let mut output = valid.clone();
                let params = output
                    .provenance
                    .effective_params_json
                    .as_object_mut()
                    .unwrap();
                if value.is_null() {
                    params.remove(key);
                } else {
                    params.insert(key.into(), value);
                }
                output.units[0].crop_frames.push(6000);
                assert_eq!(
                    evaluate_rerun_output(&plan, &output, &match_config()).unwrap_err(),
                    "rerun output provenance mismatch: effective_params_json",
                    "{sorter}: {key}",
                );
            }
        }
    }

    #[test]
    fn unfiltered_kilosort4_requires_explicit_preprocessing_flag() {
        let mut fixture = Fixture::new();
        fixture.highpassed = false;
        let session = Session::in_memory(fixture);
        let cfg = RerunPlanConfig {
            sorter: SorterId::Kilosort4,
            device: ComputeDevice::Cuda(Some(0)),
            ..config()
        };
        let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
        let mut output = payload(&plan);
        assert_eq!(
            output.provenance.effective_params_json["skip_kilosort_preprocessing"],
            false
        );
        assert!(evaluate_rerun_output(&plan, &output, &match_config()).is_ok());
        output
            .provenance
            .effective_params_json
            .as_object_mut()
            .unwrap()
            .remove("skip_kilosort_preprocessing");
        assert_eq!(
            evaluate_rerun_output(&plan, &output, &match_config()).unwrap_err(),
            "rerun output provenance mismatch: effective_params_json"
        );
    }

    #[test]
    fn lupin_wobble_adapter_requires_one_worker() {
        let session = Session::in_memory(Fixture::new());
        for n_jobs in [None, Some(1), Some(2)] {
            let mut overrides = serde_json::json!({
                "template_matching_kwargs": {"torch_batch_size": 16},
            });
            if let Some(n_jobs) = n_jobs {
                overrides["job_kwargs"] = serde_json::json!({"n_jobs": n_jobs});
            }
            let cfg = RerunPlanConfig {
                sorter: SorterId::Lupin,
                device: ComputeDevice::Cpu,
                sorter_params_json: overrides,
                ..config()
            };
            let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
            let mut output = payload(&plan);
            output.provenance.effective_params_json["template_matching_engine"] =
                Value::from("sorrel-wobble");
            let evidence = evaluate_rerun_output(&plan, &output, &match_config());
            if n_jobs != Some(2) {
                assert!(evidence.is_ok());
            } else {
                assert_eq!(
                    evidence.unwrap_err(),
                    "rerun output provenance mismatch: effective_params_json"
                );
            }
        }
    }

    #[test]
    fn sidecar_device_must_match_explicit_request_or_be_a_supported_auto_resolution() {
        let session = Session::in_memory(Fixture::new());
        let cfg = RerunPlanConfig {
            device: ComputeDevice::Cuda(Some(1)),
            ..config()
        };
        let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
        let mut output = payload(&plan);
        assert!(evaluate_rerun_output(&plan, &output, &match_config()).is_ok());
        for resolved in [
            ComputeDevice::Cpu,
            ComputeDevice::Cuda(Some(0)),
            ComputeDevice::Rocm(Some(1)),
        ] {
            output.provenance.resolved_device = resolved;
            assert!(evaluate_rerun_output(&plan, &output, &match_config())
                .unwrap_err()
                .contains("does not match explicit request cuda:1"));
        }
        let cfg = RerunPlanConfig {
            sorter: SorterId::Simple,
            ..config()
        };
        let plan = plan_bounded_rerun(&session, DONOR, &cfg).unwrap();
        let mut output = payload(&plan);
        assert!(evaluate_rerun_output(&plan, &output, &match_config()).is_ok());
        for resolved in [ComputeDevice::Auto, ComputeDevice::Cuda(None)] {
            output.provenance.resolved_device = resolved;
            assert!(evaluate_rerun_output(&plan, &output, &match_config())
                .unwrap_err()
                .contains("resolved_device"));
        }
        let cfg = RerunPlanConfig {
            sorter: SorterId::RtSort,
            device: ComputeDevice::Cpu,
            ..config()
        };
        assert!(matches!(
            plan_bounded_rerun(&session, DONOR, &cfg),
            Err(RerunPreflightError::UnsupportedSorterConfig(_))
        ));
        let plan = plan_bounded_rerun(
            &session,
            DONOR,
            &RerunPlanConfig {
                device: ComputeDevice::Auto,
                ..cfg
            },
        )
        .unwrap();
        let mut output = payload(&plan);
        assert!(evaluate_rerun_output(&plan, &output, &match_config()).is_ok());
        output.provenance.resolved_device = ComputeDevice::Cpu;
        assert!(evaluate_rerun_output(&plan, &output, &match_config())
            .unwrap_err()
            .contains("rtsort does not support compute device cpu"));
    }

    #[test]
    fn core_move_rejects_matches_at_chance_and_missing_chance_trials() {
        let session = Session::in_memory(Fixture::new());
        let plan = plan_bounded_rerun(&session, DONOR, &config()).unwrap();
        let mut output = payload(&plan);
        output.units.truncate(1);
        // Both trains reproduce these matches when circularly shifted by half the core.
        output.units[0].crop_frames = vec![1000, 1200, 3000, 3200];
        for (chance_shift_trials, error) in [
            (
                1,
                "rerun co-clustering does not exceed the 95th-percentile chance baseline",
            ),
            (
                0,
                "cannot apply rerun core move without a chance baseline (0 shift trials)",
            ),
        ] {
            let cfg = RerunMatchConfig {
                min_shift_samples: 2000,
                chance_shift_trials,
                ..match_config()
            };
            let report = evaluate_rerun_output(&plan, &output, &cfg).unwrap();
            let unit = report.unit_for_candidate(DEST, 7).unwrap();
            if chance_shift_trials > 0 {
                assert_eq!(
                    unit.donor.chance_p95_matches,
                    unit.donor.matched_count as f64
                );
                assert_eq!(
                    unit.candidate.chance_p95_matches,
                    unit.candidate.matched_count as f64
                );
            }
            assert!(!report.exceeds_chance(unit));
            assert_eq!(
                report
                    .commit_plan_for_candidate(&plan, &session, DEST, 7, Method::Manual)
                    .unwrap_err(),
                error
            );
        }
    }

    #[test]
    fn apply_digest_binds_plan_destination_unit_and_ordered_rows() {
        let rows = [2, 8];
        let baseline = apply_digest("plan", DEST, 7, &rows);
        for changed in [
            apply_digest("other-plan", DEST, 7, &rows),
            apply_digest("plan", NO_ANCHORS, 7, &rows),
            apply_digest("plan", DEST, 8, &rows),
            apply_digest("plan", DEST, 7, &[2, 9]),
            apply_digest("plan", DEST, 7, &[8, 2]),
            apply_digest("plan", DEST, 7, &[2]),
        ] {
            assert_ne!(baseline, changed);
        }
    }

    #[test]
    fn core_only_advisory_handoff_is_atomic_and_refuses_stale_curation() {
        let host = SessionHost::new(Session::in_memory(Fixture::new()));
        let plan = plan_bounded_rerun(&host.read(), DONOR, &config()).unwrap();
        let wire = serde_json::to_vec(&payload(&plan)).unwrap();
        let report = evaluate_rerun_output(
            &plan,
            &serde_json::from_slice(&wire).unwrap(),
            &match_config(),
        )
        .unwrap();
        assert_eq!(plan.provenance.pad_start, 1000);
        assert_eq!(report.matrix.contested.len(), 1);
        assert_eq!(report.matrix.contested[0].rerun_frame, 3501);
        assert_eq!(report.candidates.len(), 1);
        let suggestions = &report.candidates[0].rerun_units;
        assert_eq!(
            suggestions.iter().map(|s| s.rerun_unit).collect::<Vec<_>>(),
            [7, 8]
        );
        assert_eq!(suggestions[0].contested_count, 1);
        assert_eq!(suggestions[0].donor.curated_fraction, 0.5);
        assert_eq!(suggestions[0].candidate.rerun_fraction, 0.4);
        assert!(report.exceeds_chance(&suggestions[0]));
        let digest = report.apply_digest_for(DEST, 7).unwrap();
        assert_eq!(
            digest,
            apply_digest(
                plan.plan_id(),
                DEST,
                7,
                &suggestions[0].core_only_donor_global_rows
            )
        );
        let wire_report = serde_json::to_value(&report).unwrap();
        assert_eq!(
            wire_report["candidates"][0]["rerun_units"][0]["apply_digest"],
            digest
        );
        assert_eq!(report.apply_digest_for(DEST, 999), None);
        let commit = report
            .commit_plan_for_candidate(&plan, &host.read(), DEST, 7, Method::Manual)
            .unwrap();
        let moved: Vec<_> = commit
            .selected_global_rows
            .iter()
            .map(|&r| host.read().cluster_index().all_spike_times()[r as usize].0)
            .collect();
        assert_eq!(moved, [2000, 4000]);
        let outcome = apply_rehome(&host, Actor::Human, &commit).unwrap();
        assert_eq!(outcome.moved_count, 2);
        let session = host.read();
        assert_eq!(
            session
                .spike_times(DONOR)
                .iter()
                .map(|t| t.0)
                .collect::<Vec<_>>(),
            [10, 1000, 1999, 3000, 3500, 6000, 8000, 16_000, 22_000, 45_000]
        );
        assert!(matches!(
            session.history_commands().next(),
            Some(CurationCommand::Batch { .. })
        ));
        assert!(report
            .commit_plan_for_candidate(&plan, &session, DEST, 8, Method::Manual)
            .unwrap_err()
            .contains("stale"));
        drop(session);
        assert!(apply_rehome(&host, Actor::Human, &commit).is_err());
    }

    #[test]
    fn crop_temp_dir_creates_private_dir_and_cleans_up() {
        let first = CropTempDir::new("sorrel-crop-test-").unwrap();
        let second = CropTempDir::new("sorrel-crop-test-").unwrap();
        assert_ne!(first.path(), second.path());
        assert!(first.path().is_dir());
        assert!(second.path().is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(first.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
        }
        let first_path = first.path().to_path_buf();
        fs::write(first_path.join("plan.json"), b"{}").unwrap();
        first.close().unwrap();
        assert!(!first_path.exists());

        let second_path = second.path().to_path_buf();
        fs::write(second_path.join("plan.json"), b"{}").unwrap();
        drop(second);
        assert!(!second_path.exists());
    }
}
