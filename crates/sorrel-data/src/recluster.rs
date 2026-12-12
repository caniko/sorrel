//! Pool unresolved spikes, partition them in a shared feature basis, and
//! compile the reviewed partition into a single journaled curation edit.

use crate::command::{CurationCommand, Method, PhyLabelOp};
#[cfg(feature = "native")]
use crate::host::{HostEvent, SessionHost};
use crate::refractory::RefractoryWindows;
use crate::Session;
#[cfg(feature = "native")]
use crate::{session::ApplyPhyLabel, Actor};
use sorrel_compute::{
    analyse_refractory_dip, cross_correlogram, gmm_nd::gmm_nd_cancellable, hdbscan, isosplit,
    kmeans, peak_channel, refractory_contamination, zscore_standardize, GmmNdConfig, HdbscanConfig,
    IsoSplitConfig, PcaMoments,
};
use sorrel_io::{
    ClusterId, DataProvider, HasGeometry, PhyLabel, SampleIndex, SessionSpan, TraceSamples,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

const STALE: &str = "Session changed since clustering started; please re-run";
const WAVEFORM_CHANNELS: usize = 8;
const FEATURE_READ_BATCH: usize = 256;
const MAX_PCA_SAMPLES: usize = 65;
const GOOD_CORRELATION: f32 = 0.85;
const NEARBY_CHANNEL_UM: f32 = 60.0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclusterScope {
    /// Limit selection to these ids, still excluding Good and MUA units.
    Selected(Vec<ClusterId>),
    AllUnsorted,
    AllNoise,
    UnsortedAndNoise,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureBasisChoice {
    LocalWaveformPca { n_pcs_per_channel: usize },
    TetrodeWaveformFeatures,
    SeededPcs { max_pcs: usize },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReclusterMethod {
    IsoSplit {
        isocut_threshold: f32,
    },
    Hdbscan {
        min_samples: usize,
    },
    GmmNd {
        k_min: usize,
        k_max: usize,
        noise_weight: f32,
    },
    KMeans {
        k: Option<usize>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReclusterConfig {
    pub scope: ReclusterScope,
    pub shank_filter: Option<u32>,
    pub basis: FeatureBasisChoice,
    pub method: ReclusterMethod,
    pub min_cluster_size: usize,
    pub max_contamination_for_unit: f64,
    pub match_good_units: bool,
    pub seed: u64,
}

impl Default for ReclusterConfig {
    fn default() -> Self {
        let iso = IsoSplitConfig::default();
        Self {
            scope: ReclusterScope::AllUnsorted,
            shank_filter: None,
            basis: FeatureBasisChoice::LocalWaveformPca {
                n_pcs_per_channel: 2,
            },
            method: ReclusterMethod::IsoSplit {
                isocut_threshold: iso.isocut_threshold,
            },
            min_cluster_size: iso.min_cluster_size,
            max_contamination_for_unit: 0.1,
            match_good_units: true,
            seed: iso.seed,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PoolSnapshot {
    /// Eligible rows of each source, in its original cluster-local order.
    pub source_clusters: Vec<(ClusterId, PhyLabel, Vec<u32>)>,
    /// In ascending session-global row order, parallel to `spike_times`.
    pub global_rows: Vec<u32>,
    pub spike_times: Vec<SampleIndex>,
    pub session_version: u64,
    /// Includes the refractory settings used when scoring the candidates.
    pub metrics_version: u64,
}

#[derive(Clone, Debug)]
pub struct PoolFeatures {
    /// Row-major; omits the rows listed in `missing_feature_rows`.
    pub features: Vec<f32>,
    pub d: usize,
    pub channels: Vec<u32>,
    /// Offsets into the pool snapshot, in ascending order.
    pub missing_feature_rows: Vec<usize>,
    pub summary: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CandidateKind {
    MatchesGood {
        target: ClusterId,
        waveform_corr: f32,
        combined_isi_violation: f64,
    },
    NewUnit,
    ResidualNoise,
}

#[derive(Clone, Debug)]
pub struct MeanWaveform {
    /// Physical channels, strongest first; samples are interleaved by channel.
    pub channels: Vec<u32>,
    pub samples: Vec<f32>,
    pub pre_samples: usize,
    pub n_spikes_used: usize,
}

#[derive(Clone, Debug)]
pub struct ReclusterCandidate {
    pub cluster_label: i32,
    pub kind: CandidateKind,
    pub global_rows: Vec<u32>,
    pub spike_times: Vec<SampleIndex>,
    pub n_spikes: usize,
    pub firing_rate_hz: Option<f64>,
    pub isi_contamination: f64,
    pub mean_waveform: Option<MeanWaveform>,
    /// Peak-to-peak on the strongest channel, in the provider's sample units.
    pub peak_to_peak: Option<f32>,
    /// Available when the provider exposes calibrated samples (Neuralynx snippets).
    pub peak_to_peak_uv: Option<f32>,
    pub snr: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct ReclusterPlan {
    pub snapshot: PoolSnapshot,
    /// Frozen pool scope, feature and clustering settings, and quality limits.
    pub config: ReclusterConfig,
    /// In ascending backend-label order. Commit choices use indices into this list.
    pub candidates: Vec<ReclusterCandidate>,
    /// Missing features, backend noise, and candidates triaged as residual.
    pub residual_global_rows: Vec<u32>,
    pub missing_feature_count: usize,
    pub feature_summary: String,
}

#[derive(Clone, Debug)]
pub struct ReclusterCommitChoice {
    pub accept_as_new: Vec<usize>,
    pub residual_label: PhyLabel,
}

impl ReclusterCommitChoice {
    /// Start with no candidates accepted and preserve a noise pool's label
    /// for the residual, including mixed Unsorted/Noise pools.
    pub fn for_pool(snapshot: &PoolSnapshot) -> Self {
        Self {
            accept_as_new: Vec::new(),
            residual_label: if snapshot
                .source_clusters
                .iter()
                .any(|(_, label, _)| *label == PhyLabel::Noise)
            {
                PhyLabel::Noise
            } else {
                PhyLabel::Unsorted
            },
        }
    }
}

#[cfg(feature = "native")]
#[derive(Clone, Debug, Default)]
pub struct ReclusterCommitSummary {
    pub event: Option<HostEvent>,
    pub new_clusters: Vec<(usize, ClusterId)>,
    pub residual_cluster: Option<ClusterId>,
    pub residual_spikes: usize,
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Re-clustering cancelled".into());
    }
    Ok(())
}

fn channel_shank<P: HasGeometry>(p: &P, channel: u32) -> Option<u32> {
    if p.channel_shanks().is_empty() {
        p.channel_positions().get(channel as usize).map(|_| 0)
    } else {
        p.channel_shanks().get(channel as usize).copied()
    }
}

fn shank_filter<P: HasGeometry>(p: &P, cfg: &ReclusterConfig) -> Option<u32> {
    cfg.shank_filter
        .filter(|_| !p.channel_shanks().is_empty() || !p.channel_positions().is_empty())
}

// Geometry, templates and sorter PCs use probe indices. Only trace reads
// use raw recording columns, which can be permuted or include extra inputs.
fn probe_channels(p: &impl HasGeometry) -> Vec<u32> {
    if p.channel_map().is_empty() {
        return (0..p.n_channels()).collect();
    }
    p.channel_map()
        .iter()
        .enumerate()
        .filter_map(|(i, raw)| (raw.0 < p.n_channels()).then_some(i as u32))
        .collect()
}

pub fn select_pool_clusters<P>(
    session: &Session<P>,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<PoolSnapshot, String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    let mut snapshot = PoolSnapshot {
        source_clusters: Vec::new(),
        global_rows: Vec::new(),
        spike_times: Vec::new(),
        session_version: session.version(),
        metrics_version: session.metrics_version(),
    };
    visit_pool_clusters(session, cfg, cancel, |cluster, label, rows| {
        snapshot.global_rows.extend_from_slice(rows);
        snapshot
            .source_clusters
            .push((cluster, label, rows.to_vec()));
    })?;
    snapshot.global_rows.sort_unstable();
    snapshot.spike_times = snapshot
        .global_rows
        .iter()
        .map(|&row| session.cluster_index().all_spike_times()[row as usize])
        .collect();
    check_cancel(cancel)?;
    Ok(snapshot)
}

/// Count the exact pool without materializing the full snapshot.
pub fn summarize_pool<P>(
    session: &Session<P>,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<(usize, usize), String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    let (mut clusters, mut spikes) = (0, 0);
    visit_pool_clusters(session, cfg, cancel, |_, _, rows| {
        clusters += 1;
        spikes += rows.len();
    })?;
    Ok((clusters, spikes))
}

fn visit_pool_clusters<P>(
    session: &Session<P>,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
    mut visit: impl FnMut(ClusterId, PhyLabel, &[u32]),
) -> Result<(), String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    check_cancel(cancel)?;
    let provider = &session.provider;
    let selected = match &cfg.scope {
        ReclusterScope::Selected(ids) => Some(ids.iter().copied().collect::<BTreeSet<_>>()),
        _ => None,
    };
    let shank = shank_filter(provider, cfg);
    let probe_channels = if shank.is_some() {
        probe_channels(provider)
    } else {
        Vec::new()
    };
    let only_shank = probe_channels
        .first()
        .and_then(|&ch| channel_shank(provider, ch))
        .filter(|&first| {
            probe_channels
                .iter()
                .all(|&ch| channel_shank(provider, ch) == Some(first))
        });
    if only_shank.is_some() && only_shank != shank {
        return Ok(());
    }
    let mut reader = shank.and_then(|_| WaveformReader::new(provider));
    let mut peaks = BTreeMap::new();
    let mut filtered = Vec::new();
    let mut wave = Vec::new();
    for (index, &label) in session.labels().iter().enumerate() {
        check_cancel(cancel)?;
        let cluster = ClusterId(index as u32);
        let include = match (&cfg.scope, label) {
            (ReclusterScope::Selected(_), PhyLabel::Unsorted | PhyLabel::Noise) => {
                selected.as_ref().is_some_and(|ids| ids.contains(&cluster))
            }
            (ReclusterScope::AllUnsorted, PhyLabel::Unsorted)
            | (ReclusterScope::AllNoise, PhyLabel::Noise)
            | (ReclusterScope::UnsortedAndNoise, PhyLabel::Unsorted | PhyLabel::Noise) => true,
            _ => false,
        };
        let rows = session.cluster_index().global_indices(cluster);
        if !include || rows.is_empty() {
            continue;
        }
        if let Some(shank) = shank.filter(|_| only_shank.is_none()) {
            filtered.clear();
            let index = session.cluster_index();
            for &row in rows {
                check_cancel(cancel)?;
                let template = index.spike_templates_global().get(row as usize);
                let peak = template
                    .and_then(|&id| {
                        *peaks
                            .entry(id)
                            .or_insert_with(|| template_peak(session, id))
                    })
                    .or_else(|| {
                        let Some(reader) = reader.as_mut() else {
                            return index.pc_channels(*template?).first().copied();
                        };
                        let time = index.all_spike_times()[row as usize];
                        if !reader.read(time, &probe_channels, &mut wave) {
                            return None;
                        }
                        probe_channels
                            .iter()
                            .copied()
                            .zip(wave.chunks_exact(reader.len))
                            .filter_map(|(channel, trace)| {
                                let (low, high) = extrema(trace)?;
                                (high > low).then_some((channel, high - low))
                            })
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(channel, _)| channel)
                    });
                if peak.and_then(|ch| channel_shank(provider, ch)) == Some(shank) {
                    filtered.push(row);
                }
            }
            if !filtered.is_empty() {
                visit(cluster, label, &filtered);
            }
        } else {
            visit(cluster, label, rows);
        }
    }
    check_cancel(cancel)
}

fn template_peak<P: DataProvider>(session: &Session<P>, id: u32) -> Option<u32> {
    let template = session.template_waveform(id)?;
    let (_, samples, channels) = session.template_shape();
    Some(peak_channel(template, samples, channels)? as u32)
}

struct WaveformReader<'a, P> {
    provider: &'a P,
    pre: usize,
    len: usize,
    nc: usize,
    stored: bool,
    snippet: Vec<f32>,
    columns: Vec<u32>,
}

impl<'a, P: HasGeometry> WaveformReader<'a, P> {
    fn new(provider: &'a P) -> Option<Self> {
        let window = provider.stored_snippet_window();
        if window.is_none() && !provider.has_trace() {
            return None;
        }
        let half = (provider.sample_rate() * 0.0005).round().clamp(4.0, 32.0) as u32;
        let (pre, post) = window.unwrap_or((half, half));
        let len = pre.checked_add(post)?.checked_add(1)? as usize;
        let nc = provider.n_channels() as usize;
        let elements = len.checked_mul(nc)?;
        if len < 2 || !(1..=1_000_000).contains(&elements) {
            return None;
        }
        Some(Self {
            provider,
            pre: pre as usize,
            len,
            nc,
            stored: window.is_some(),
            snippet: Vec::new(),
            columns: Vec::new(),
        })
    }

    fn window(&self, time: SampleIndex) -> Option<(SampleIndex, u32)> {
        let start = time.0.checked_sub(self.pre as u64)?;
        (start.checked_add(self.len as u64)? <= self.provider.n_samples().0)
            .then_some((SampleIndex(start), self.len as u32))
    }

    fn prefetch(&self, times: &[SampleIndex]) {
        if !self.stored {
            let windows: Vec<_> = times.iter().filter_map(|&t| self.window(t)).collect();
            self.provider.prefetch(&windows);
        }
    }

    /// Selected waveforms in channel-major order. Incomplete windows don't
    /// enter the feature matrix. A nonfinite channel is handled by the caller.
    fn read(&mut self, time: SampleIndex, channels: &[u32], out: &mut Vec<f32>) -> bool {
        out.clear();
        if self.stored {
            self.snippet.resize(self.len * self.nc, 0.0);
            if !self.provider.stored_snippet(time, &mut self.snippet) {
                return false;
            }
            gather(&self.snippet, self.nc, channels, out, |v| v);
        } else {
            let Some((start, len)) = self.window(time) else {
                return false;
            };
            let trace = self.provider.trace(start, len);
            if trace.start != start
                || trace.n_channels as usize != self.nc
                || trace.samples.len() != self.len * self.nc
            {
                return false;
            }
            let map = self.provider.channel_map();
            let channels = if map.is_empty() {
                channels
            } else {
                self.columns.clear();
                self.columns
                    .extend(channels.iter().map(|&ch| map[ch as usize].0));
                &self.columns
            };
            match trace.samples.borrow() {
                TraceSamples::I16(s) => gather(s, self.nc, channels, out, f32::from),
                TraceSamples::U16(s) => gather(s, self.nc, channels, out, |v| {
                    f32::from(v) - f32::from(i16::MAX)
                }),
                TraceSamples::I32(s) => gather(s, self.nc, channels, out, |v| v as f32),
                TraceSamples::F32(s) => gather(s, self.nc, channels, out, |v| v),
                TraceSamples::OwnedI16(s) => gather(&s, self.nc, channels, out, f32::from),
                TraceSamples::OwnedF32(s) => gather(&s, self.nc, channels, out, |v| v),
            }
        }
        true
    }

    fn active_channels(
        &mut self,
        times: &[SampleIndex],
        channels: &[u32],
        cancel: &AtomicBool,
    ) -> Result<Vec<u32>, String> {
        let times = sample_times(times, 32);
        self.prefetch(&times);
        let mut scores = vec![0.0_f64; channels.len()];
        let mut wave = Vec::new();
        for t in times {
            check_cancel(cancel)?;
            if self.read(t, channels, &mut wave) {
                for (score, trace) in scores.iter_mut().zip(wave.chunks_exact(self.len)) {
                    if let Some((low, high)) = extrema(trace) {
                        *score += f64::from(high) - f64::from(low);
                    }
                }
            }
        }
        let mut active: Vec<_> = channels
            .iter()
            .copied()
            .zip(scores)
            .filter(|&(_, score)| score > 0.0)
            .collect();
        active.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(active.into_iter().map(|(ch, _)| ch).collect())
    }
}

fn gather<T: Copy>(
    samples: &[T],
    stride: usize,
    channels: &[u32],
    out: &mut Vec<f32>,
    convert: impl Fn(T) -> f32,
) {
    for &ch in channels {
        out.extend(
            samples
                .iter()
                .skip(ch as usize)
                .step_by(stride)
                .copied()
                .map(&convert),
        );
    }
}

fn sample_times(times: &[SampleIndex], cap: usize) -> Vec<SampleIndex> {
    let n = times.len().min(cap);
    (0..n)
        .map(|i| times[(i as u64 * times.len() as u64 / n as u64) as usize])
        .collect()
}

fn extrema(values: &[f32]) -> Option<(f32, f32)> {
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return None;
        }
        low = low.min(v);
        high = high.max(v);
    }
    Some((low, high))
}

pub fn extract_pool_features<P>(
    session: &Session<P>,
    snapshot: &PoolSnapshot,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<PoolFeatures, String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    check_cancel(cancel)?;
    validate_snapshot(session, snapshot)?;
    if let FeatureBasisChoice::SeededPcs { max_pcs } = cfg.basis {
        if max_pcs == 0 {
            return Err("The number of PCs must be greater than zero".into());
        }
        return seeded_features(session, snapshot, cfg, max_pcs, cancel);
    }
    extract_waveform_features(
        WaveformSource::Direct(&session.provider),
        snapshot,
        cfg,
        cancel,
    )
}

enum WaveformSource<'a, P: DataProvider> {
    Direct(&'a P),
    #[cfg(feature = "native")]
    Shared {
        session: &'a std::sync::RwLock<Session<P>>,
        metrics_version: u64,
    },
}

impl<P: DataProvider> WaveformSource<'_, P> {
    fn with_provider<R>(&self, f: impl FnOnce(&P) -> Result<R, String>) -> Result<R, String> {
        match self {
            Self::Direct(provider) => f(provider),
            #[cfg(feature = "native")]
            Self::Shared {
                session,
                metrics_version,
            } => {
                let session = session.read().unwrap_or_else(|p| p.into_inner());
                if session.metrics_version() != *metrics_version {
                    return Err(STALE.into());
                }
                f(&session.provider)
            }
        }
    }
}

struct FeatureWaveforms<'a, P: DataProvider> {
    source: WaveformSource<'a, P>,
    times: &'a [SampleIndex],
    channels: Vec<u32>,
    len: usize,
}

impl<P: HasGeometry> FeatureWaveforms<'_, P> {
    /// Read and compress a bounded batch under the session lock, then hand
    /// each row to the caller outside the lock. Empty rows mark missing data.
    fn visit(
        &self,
        cancel: &AtomicBool,
        skip_rows: &[usize],
        pack: impl Fn(&[f32], &mut Vec<f32>),
        mut visit_row: impl FnMut(usize, &[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut skip_rows = skip_rows.iter().copied().peekable();
        let mut wave = Vec::new();
        let mut snippet = Vec::new();
        let mut packed = Vec::new();
        let mut ends = Vec::with_capacity(FEATURE_READ_BATCH);
        for (batch, times) in self.times.chunks(FEATURE_READ_BATCH).enumerate() {
            check_cancel(cancel)?;
            packed.clear();
            ends.clear();
            let offset = batch * FEATURE_READ_BATCH;
            self.source.with_provider(|provider| {
                let mut reader =
                    WaveformReader::new(provider).ok_or("Waveform data unavailable")?;
                reader.snippet = std::mem::take(&mut snippet);
                reader.prefetch(times);
                for (i, &t) in times.iter().enumerate() {
                    check_cancel(cancel)?;
                    if skip_rows.next_if_eq(&(offset + i)).is_none()
                        && !self.channels.is_empty()
                        && reader.read(t, &self.channels, &mut wave)
                        && wave.iter().all(|v| v.is_finite())
                    {
                        pack(&wave, &mut packed);
                    }
                    ends.push(packed.len());
                }
                snippet = reader.snippet;
                Ok(())
            })?;
            check_cancel(cancel)?;
            let mut start = 0;
            for (i, &end) in ends.iter().enumerate() {
                visit_row(offset + i, &packed[start..end])?;
                start = end;
            }
        }
        check_cancel(cancel)
    }
}

fn extract_waveform_features<P: DataProvider + HasGeometry>(
    source: WaveformSource<'_, P>,
    snapshot: &PoolSnapshot,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<PoolFeatures, String> {
    check_cancel(cancel)?;
    if matches!(
        cfg.basis,
        FeatureBasisChoice::LocalWaveformPca {
            n_pcs_per_channel: 0
        }
    ) {
        return Err("The number of PCs must be greater than zero".into());
    }
    let mut out = PoolFeatures {
        features: Vec::new(),
        d: 0,
        channels: Vec::new(),
        missing_feature_rows: Vec::new(),
        summary: String::new(),
    };
    let cap = match cfg.basis {
        FeatureBasisChoice::TetrodeWaveformFeatures => 4,
        _ => WAVEFORM_CHANNELS,
    };
    let setup = source.with_provider(|provider| {
        let Some(mut reader) = WaveformReader::new(provider) else {
            return Ok(None);
        };
        let shank = shank_filter(provider, cfg);
        let mut channels: Vec<_> = probe_channels(provider)
            .into_iter()
            .filter(|&ch| shank.is_none() || channel_shank(provider, ch) == shank)
            .collect();
        if channels.len() > cap {
            let mut active = reader.active_channels(&snapshot.spike_times, &channels, cancel)?;
            active.truncate(cap);
            // Fill remaining slots deterministically even while remote
            // waveform reads are still in flight.
            for ch in channels {
                if active.len() == cap {
                    break;
                }
                if !active.contains(&ch) {
                    active.push(ch);
                }
            }
            channels = active;
        }
        Ok(Some((reader.len, channels)))
    })?;
    let Some((len, channels)) = setup else {
        out.missing_feature_rows
            .extend(0..snapshot.global_rows.len());
        out.summary = "No waveform data available".into();
        return Ok(out);
    };
    let waveforms = FeatureWaveforms {
        source,
        times: &snapshot.spike_times,
        channels,
        len,
    };
    let name = match cfg.basis {
        FeatureBasisChoice::LocalWaveformPca { n_pcs_per_channel } => {
            project_waveform_channels(&waveforms, n_pcs_per_channel, &mut out, cancel)?;
            "Local waveform PCA"
        }
        FeatureBasisChoice::TetrodeWaveformFeatures => {
            waveforms.visit(
                cancel,
                &[],
                |wave, packed| {
                    let start = packed.len();
                    for trace in wave.chunks_exact(len) {
                        let (valley, peak) = extrema(trace).expect("finite waveform");
                        let rms = (trace.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()
                            / len as f64)
                            .sqrt() as f32;
                        packed.extend([peak, valley, rms, peak - valley]);
                    }
                    if packed[start..].iter().any(|v| !v.is_finite()) {
                        packed.truncate(start);
                    }
                },
                |row, features| {
                    if features.is_empty() {
                        out.missing_feature_rows.push(row);
                    } else {
                        out.features.extend_from_slice(features);
                    }
                    Ok(())
                },
            )?;
            out.d = waveforms.channels.len() * 4;
            "Waveform peak, valley, RMS and peak-to-peak"
        }
        FeatureBasisChoice::SeededPcs { .. } => unreachable!(),
    };
    out.channels = waveforms.channels;
    out.summary = format!(
        "{name}: {} features on {} channels",
        out.d,
        out.channels.len()
    );
    Ok(out)
}

fn seeded_features<P>(
    session: &Session<P>,
    snapshot: &PoolSnapshot,
    cfg: &ReclusterConfig,
    max_pcs: usize,
    cancel: &AtomicBool,
) -> Result<PoolFeatures, String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    let pcs = max_pcs.min(session.pc_shape().0);
    let shank = shank_filter(&session.provider, cfg);
    let templates = session.cluster_index().spike_templates_global();
    let finite =
        |row, ch| (0..pcs).all(|pc| session.pc_feature(row, ch, pc).is_some_and(f32::is_finite));
    let mut common: Option<BTreeMap<u32, usize>> = None;
    if pcs > 0 {
        for (_, _, rows) in &snapshot.source_clusters {
            let mut coverage = BTreeMap::new();
            for &row in rows {
                check_cancel(cancel)?;
                let Some(&template) = templates.get(row as usize) else {
                    continue;
                };
                for &ch in session.cluster_index().pc_channels(template) {
                    if ch < session.provider.n_channels()
                        && (shank.is_none() || channel_shank(&session.provider, ch) == shank)
                        && finite(row, ch)
                    {
                        *coverage.entry(ch).or_insert(0) += 1;
                    }
                }
            }
            // A source with no usable PCs remains entirely residual; it
            // doesn't invalidate other sources' common physical channels.
            if coverage.is_empty() {
                continue;
            }
            match &mut common {
                None => common = Some(coverage),
                Some(common) => common.retain(|ch, count| {
                    if let Some(other) = coverage.get(ch) {
                        *count += other;
                        true
                    } else {
                        false
                    }
                }),
            }
        }
    }
    let mut ranked: Vec<_> = common.into_iter().flatten().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut channels = Vec::new();
    if let Some(&(first, _)) = ranked.first() {
        channels.push(first);
        // Add columns only when they are defined on every row already
        // covered by the best channel.
        for &(ch, _) in ranked.iter().skip(1) {
            if channels.len() == WAVEFORM_CHANNELS {
                break;
            }
            let mut complete = true;
            for &row in &snapshot.global_rows {
                check_cancel(cancel)?;
                if finite(row, first) && !finite(row, ch) {
                    complete = false;
                    break;
                }
            }
            if complete {
                channels.push(ch);
            }
        }
    }
    let d = channels.len() * pcs;
    let mut features = Vec::new();
    let mut missing_feature_rows = Vec::new();
    for (i, &row) in snapshot.global_rows.iter().enumerate() {
        check_cancel(cancel)?;
        let start = features.len();
        features.extend(channels.iter().flat_map(|&ch| {
            (0..pcs).filter_map(move |pc| session.pc_feature(row, ch, pc).filter(|v| v.is_finite()))
        }));
        if d == 0 || features.len() - start != d {
            features.truncate(start);
            missing_feature_rows.push(i);
        }
    }
    let summary = if channels.is_empty() {
        "No shared channels with usable sorter PCs. Try Local Waveform PCA or select nearby clusters.".into()
    } else {
        format!(
            "Seeded PCs: {pcs} per channel on {} common physical channels",
            channels.len()
        )
    };
    Ok(PoolFeatures {
        features,
        d,
        channels,
        missing_feature_rows,
        summary,
    })
}

/// Fit one basis per channel, then re-read and project the same pool.
fn project_waveform_channels<P: HasGeometry>(
    waveforms: &FeatureWaveforms<'_, P>,
    n_pcs_per_channel: usize,
    out: &mut PoolFeatures,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let stride = waveforms.len.div_ceil(MAX_PCA_SAMPLES);
    let len = waveforms.len.div_ceil(stride);
    let pcs = n_pcs_per_channel.min(len);
    out.d = waveforms.channels.len() * pcs;
    let downsample = |wave: &[f32], packed: &mut Vec<f32>| {
        for trace in wave.chunks_exact(waveforms.len) {
            packed.extend(trace.iter().step_by(stride));
        }
    };
    let mut moments: Vec<_> = waveforms
        .channels
        .iter()
        .map(|_| PcaMoments::new(len))
        .collect();
    waveforms.visit(cancel, &[], downsample, |row, wave| {
        if wave.is_empty() {
            out.missing_feature_rows.push(row);
        } else {
            for (moments, trace) in moments.iter_mut().zip(wave.chunks_exact(len)) {
                moments.add(trace);
            }
        }
        Ok(())
    })?;
    let n = waveforms.times.len() - out.missing_feature_rows.len();
    if n == 0 {
        return Ok(());
    }
    let mut bases = Vec::with_capacity(moments.len());
    for channel in moments {
        check_cancel(cancel)?;
        bases.push(
            channel
                .finish(pcs)
                .ok_or("Could not fit PCs to pooled waveforms")?,
        );
    }
    let score_count = n.checked_mul(out.d).ok_or("Too many pooled PCA scores")?;
    out.features
        .try_reserve_exact(score_count)
        .map_err(|_| "Could not allocate pooled PCA scores")?;
    // A window that arrived after fitting started was not used for the
    // covariance. Keep it residual even if it is readable on this pass.
    let missing_at_fit = std::mem::take(&mut out.missing_feature_rows);
    waveforms.visit(cancel, &missing_at_fit, downsample, |row, wave| {
        if wave.is_empty() {
            out.missing_feature_rows.push(row);
        } else {
            let start = out.features.len();
            for (basis, trace) in bases.iter().zip(wave.chunks_exact(len)) {
                basis.project(trace, &mut out.features);
            }
            if out.features[start..].iter().any(|v| !v.is_finite()) {
                return Err("Could not project pooled waveforms onto PCs".into());
            }
        }
        Ok(())
    })
}

/// Backend labels correspond to the dense matrix's rows; `-1` means noise.
/// A backend can use the configured method, seed and cancellation flag.
pub fn run_recluster_with_fn<P, F>(
    session: &Session<P>,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
    cluster_fn: F,
) -> Result<ReclusterPlan, String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
    F: FnOnce(&PoolFeatures, &ReclusterConfig, &AtomicBool) -> Result<Vec<i32>, String>,
{
    let snapshot = select_pool_clusters(session, cfg, cancel)?;
    let features = extract_pool_features(session, &snapshot, cfg, cancel)?;
    let labels = if features.features.is_empty() {
        Vec::new()
    } else {
        cluster_fn(&features, cfg, cancel)?
    };
    evaluate_candidates(session, snapshot, &features, &labels, cfg, cancel)
}

pub fn run_recluster<P>(
    session: &Session<P>,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<ReclusterPlan, String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    run_recluster_with_fn(session, cfg, cancel, dispatch_clusterer)
}

/// Fit on a worker, releasing the read lock between waveform batches and
/// during PCA and clustering. Evaluate only against the state that supplied
/// the pool.
#[cfg(feature = "native")]
pub fn run_recluster_shared<P>(
    shared: &std::sync::RwLock<Session<P>>,
    expected_metrics_version: u64,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<ReclusterPlan, String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    let read = || shared.read().unwrap_or_else(|poison| poison.into_inner());
    let check_version = |session: &Session<P>| {
        (session.metrics_version() == expected_metrics_version)
            .then_some(())
            .ok_or_else(|| STALE.to_owned())
    };
    let (snapshot, seeded) = {
        let session = read();
        check_version(&session)?;
        let snapshot = select_pool_clusters(&session, cfg, cancel)?;
        let seeded = match cfg.basis {
            FeatureBasisChoice::SeededPcs { .. } => {
                Some(extract_pool_features(&session, &snapshot, cfg, cancel)?)
            }
            _ => None,
        };
        (snapshot, seeded)
    };
    let features = match seeded {
        Some(features) => features,
        None => extract_waveform_features(
            WaveformSource::Shared {
                session: shared,
                metrics_version: expected_metrics_version,
            },
            &snapshot,
            cfg,
            cancel,
        )?,
    };
    let labels = if features.features.is_empty() {
        Vec::new()
    } else {
        dispatch_clusterer(&features, cfg, cancel)?
    };
    let session = read();
    check_version(&session)?;
    evaluate_candidates(&session, snapshot, &features, &labels, cfg, cancel)
}

fn dispatch_clusterer(
    features: &PoolFeatures,
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<Vec<i32>, String> {
    check_cancel(cancel)?;
    let data = &features.features;
    let d = features.d;
    let min_cluster_size = cfg.min_cluster_size;
    let seed = cfg.seed;
    let result = match cfg.method {
        ReclusterMethod::IsoSplit { isocut_threshold } => isosplit(
            &zscore_standardize(data, d),
            d,
            &IsoSplitConfig {
                isocut_threshold,
                min_cluster_size,
                seed,
                ..IsoSplitConfig::default()
            },
        ),
        ReclusterMethod::Hdbscan { min_samples } => hdbscan(
            &zscore_standardize(data, d),
            d,
            &HdbscanConfig {
                min_samples,
                min_cluster_size,
                seed,
                ..HdbscanConfig::default()
            },
        ),
        // GMM standardizes its input internally with the same helper.
        ReclusterMethod::GmmNd {
            k_min,
            k_max,
            noise_weight,
        } => gmm_nd_cancellable(
            data,
            d,
            &GmmNdConfig {
                k_min,
                k_max,
                noise_weight,
                min_cluster_size,
                seed,
                ..GmmNdConfig::default()
            },
            || cancel.load(Ordering::Relaxed),
        )
        .ok_or("Re-clustering cancelled")?,
        ReclusterMethod::KMeans { k } => return cluster_kmeans(data, d, k, seed, cancel),
    };
    check_cancel(cancel)?;
    Ok(result.labels)
}

fn cluster_kmeans(
    data: &[f32],
    d: usize,
    k: Option<usize>,
    seed: u64,
    cancel: &AtomicBool,
) -> Result<Vec<i32>, String> {
    let n = data.len() / d;
    // Compute k-means has fixed initialization. Rotate its input by the
    // caller's seed and restore the original row order after clustering.
    let rotation = (seed % n as u64) as usize;
    let mut data = data.to_vec();
    data.rotate_left(rotation * d);
    check_cancel(cancel)?;
    let labels = if let Some(k) = k {
        if k == 0 || k.min(n) > i32::MAX as usize {
            return Err("Invalid k-means cluster count".into());
        }
        kmeans(&data, d, k, 50).labels
    } else {
        let mut best = None;
        for k in 2..=6.min(n) {
            check_cancel(cancel)?;
            let result = kmeans(&data, d, k, 50);
            let mut used = [false; 6];
            for &label in &result.labels {
                used[label as usize] = true;
            }
            if !used[..k].iter().all(|&nonempty| nonempty) {
                continue;
            }
            let score = result.silhouette(&data, d);
            if score.is_finite() && best.as_ref().is_none_or(|(prev, _)| score > *prev) {
                best = Some((score, result.labels));
            }
        }
        best.map_or_else(|| vec![0; n], |(_, labels)| labels)
    };
    check_cancel(cancel)?;
    let mut labels: Vec<_> = labels.into_iter().map(|label| label as i32).collect();
    labels.rotate_right(rotation);
    Ok(labels)
}

struct WaveformEvidence {
    mean: MeanWaveform,
    peak_to_peak: f32,
    snr: Option<f32>,
}

fn measure_waveform<P: HasGeometry>(
    reader: &mut WaveformReader<'_, P>,
    times: &[SampleIndex],
    cancel: &AtomicBool,
) -> Result<Option<WaveformEvidence>, String> {
    let times = sample_times(times, 128);
    reader.prefetch(&times);
    let len = reader.len;
    let baseline_len = (reader.pre / 2).max(1);
    let channels = probe_channels(reader.provider);
    let mut sums = vec![0.0_f64; channels.len() * len];
    let mut counts = vec![0; channels.len()];
    let mut noise = vec![0.0_f64; channels.len()];
    let mut wave = Vec::new();
    for t in times {
        check_cancel(cancel)?;
        if !reader.read(t, &channels, &mut wave) {
            continue;
        }
        for (ch, trace) in wave.chunks_exact(len).enumerate() {
            if trace.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let baseline = trace[..baseline_len]
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / baseline_len as f64;
            noise[ch] += trace[..baseline_len]
                .iter()
                .map(|&v| (f64::from(v) - baseline).powi(2))
                .sum::<f64>();
            counts[ch] += 1;
            for (s, &v) in sums[ch * len..(ch + 1) * len].iter_mut().zip(trace) {
                *s += f64::from(v) - baseline;
            }
        }
    }
    let mut means = vec![0.0; sums.len()];
    let mut ranked = Vec::new();
    for (ch, out) in means.chunks_exact_mut(len).enumerate() {
        if counts[ch] == 0 {
            continue;
        }
        for (v, &s) in out.iter_mut().zip(&sums[ch * len..(ch + 1) * len]) {
            *v = (s / counts[ch] as f64) as f32;
        }
        if let Some((low, high)) = extrema(out) {
            let ptp = high - low;
            if ptp.is_finite() {
                ranked.push((ch, ptp));
            }
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let Some(&(peak, peak_to_peak)) = ranked.first() else {
        return Ok(None);
    };
    ranked.truncate(WAVEFORM_CHANNELS);
    let sigma = (noise[peak] / (counts[peak] * baseline_len) as f64).sqrt();
    let snr = (sigma > 0.0)
        .then(|| (f64::from(peak_to_peak) / sigma) as f32)
        .filter(|v| v.is_finite());
    let samples = (0..len)
        .flat_map(|i| {
            ranked.iter().map({
                let means = &means;
                move |&(ch, _)| means[ch * len + i]
            })
        })
        .collect();
    Ok(Some(WaveformEvidence {
        mean: MeanWaveform {
            channels: ranked.into_iter().map(|(ch, _)| channels[ch]).collect(),
            samples,
            pre_samples: reader.pre,
            n_spikes_used: counts[peak],
        },
        peak_to_peak,
        snr,
    }))
}

fn waveform_sim(a: &MeanWaveform, b: &MeanWaveform) -> Option<f32> {
    let common: Vec<_> = a
        .channels
        .iter()
        .enumerate()
        .filter_map(|(i, ch)| {
            b.channels
                .iter()
                .position(|other| other == ch)
                .map(|j| (i, j))
        })
        .collect();
    // Correlation on weak channels alone can hide a mismatched peak.
    if !common.iter().any(|&(i, _)| i == 0) || !common.iter().any(|&(_, j)| j == 0) {
        return None;
    }
    let len = a.samples.len() / a.channels.len();
    let (mut aa, mut bb, mut ab) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (i, j) in common {
        let a = a
            .samples
            .iter()
            .skip(i)
            .step_by(a.channels.len())
            .copied()
            .map(f64::from);
        let b = b
            .samples
            .iter()
            .skip(j)
            .step_by(b.channels.len())
            .copied()
            .map(f64::from);
        let (ma, mb) = (
            a.clone().sum::<f64>() / len as f64,
            b.clone().sum::<f64>() / len as f64,
        );
        for (x, y) in a.zip(b) {
            let (x, y) = (x - ma, y - mb);
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
    }
    (aa > 0.0 && bb > 0.0).then(|| (ab / (aa * bb).sqrt()).clamp(-1.0, 1.0) as f32)
}

fn nearby_peaks<P: HasGeometry>(p: &P, a: u32, b: u32) -> bool {
    if a == b {
        return true;
    }
    if let (Some(a), Some(b)) = (channel_shank(p, a), channel_shank(p, b)) {
        if a != b {
            return false;
        }
    }
    let pos = p.channel_positions();
    match (pos.get(a as usize), pos.get(b as usize)) {
        (Some(&[ax, ay]), Some(&[bx, by])) if [ax, ay, bx, by].into_iter().all(f32::is_finite) => {
            (ax - bx).hypot(ay - by) <= NEARBY_CHANNEL_UM
        }
        _ => true,
    }
}

fn ccg_refractory_ok(
    candidate: &[SampleIndex],
    good: &[SampleIndex],
    span: &SessionSpan,
    refractory_samples: u64,
    sr: f32,
    max_contamination: f64,
) -> Option<f64> {
    let candidate = span.metric_spikes(candidate);
    let good = span.metric_spikes(good);
    if refractory_samples == 0 || candidate.is_empty() || good.is_empty() {
        return None;
    }
    // At a bin width of (refractory_samples - 0.5), the two central bins
    // count |lag| < refractory_samples symmetrically on the sample grid.
    let max_lag = refractory_samples.checked_mul(4)? - 2;
    let hist = cross_correlogram(&candidate, &good, max_lag, 8);
    let dip = analyse_refractory_dip(&hist, 1, 3);
    if dip.center_count != 0 && dip.z < 1.0 {
        return None;
    }
    let mut combined = candidate.into_owned();
    combined.extend_from_slice(&good);
    combined.sort_unstable();
    let estimate = f64::from(refractory_contamination(
        &combined,
        refractory_samples,
        span,
        sr,
    ));
    (estimate <= max_contamination).then_some(estimate)
}

/// Score labels in feature-row order. Missing rows and backend label `-1`
/// bypass metrics and remain in the residual.
pub fn evaluate_candidates<P>(
    session: &Session<P>,
    snapshot: PoolSnapshot,
    features: &PoolFeatures,
    labels: &[i32],
    cfg: &ReclusterConfig,
    cancel: &AtomicBool,
) -> Result<ReclusterPlan, String>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    check_cancel(cancel)?;
    validate_snapshot(session, &snapshot)?;
    if !(0.0..=1.0).contains(&cfg.max_contamination_for_unit) {
        return Err("Maximum contamination must be a fraction between zero and one".into());
    }
    let n = snapshot.global_rows.len();
    let missing = &features.missing_feature_rows;
    if missing.last().is_some_and(|&i| i >= n)
        || missing.windows(2).any(|w| w[0] >= w[1])
        || labels.len() != n - missing.len()
        || labels.iter().any(|&label| label < -1)
    {
        return Err("Clustering backend did not return valid labels for the feature rows".into());
    }
    let mut missing = missing.iter().copied().peekable();
    let mut labels = labels.iter().copied();
    let mut groups = BTreeMap::<i32, Vec<u32>>::new();
    let mut residual = Vec::new();
    for (i, &row) in snapshot.global_rows.iter().enumerate() {
        check_cancel(cancel)?;
        let label = if missing.next_if_eq(&i).is_some() {
            -1
        } else {
            labels.next().expect("validated labels")
        };
        if label == -1 {
            residual.push(row);
        } else {
            groups.entry(label).or_default().push(row);
        }
    }
    let sr = session.provider.sample_rate();
    let refractory = RefractoryWindows::Session(session.refractory()).fixed_samples(sr);
    let mut reader = WaveformReader::new(&session.provider);
    let mut good_waveforms = BTreeMap::new();
    let mut candidates = Vec::with_capacity(groups.len());
    for (cluster_label, global_rows) in groups {
        check_cancel(cancel)?;
        let index = session.cluster_index();
        let spike_times: Vec<_> = global_rows
            .iter()
            .map(|&row| index.all_spike_times()[row as usize])
            .collect();
        let sources: BTreeSet<_> = global_rows
            .iter()
            .map(|&row| index.spike_clusters()[row as usize])
            .collect();
        let span = session.combined_unit_span(sources.iter().copied());
        let metric_times = span.metric_spikes(&spike_times);
        let n_spikes = spike_times.len();
        let elapsed = span.duration_seconds(sr);
        let firing_rate_hz =
            (elapsed > 0.0).then(|| metric_times.len() as f64 / f64::from(elapsed));
        let isi_contamination = f64::from(refractory_contamination(
            &metric_times,
            refractory,
            &span,
            sr,
        ));
        let evidence = reader
            .as_mut()
            .map(|r| measure_waveform(r, &spike_times, cancel))
            .transpose()?
            .flatten();
        let peak_to_peak = evidence.as_ref().map(|w| w.peak_to_peak);
        let snr = evidence.as_ref().and_then(|w| w.snr);
        let mean_waveform = evidence.map(|w| w.mean);
        let mut kind = CandidateKind::ResidualNoise;
        if n_spikes >= cfg.min_cluster_size && peak_to_peak != Some(0.0) {
            // A clean waveform can substitute for unavailable exposure;
            // it cannot erase measured high contamination.
            if isi_contamination <= cfg.max_contamination_for_unit
                || (isi_contamination.is_nan() && snr.is_some_and(|snr| snr >= 5.0))
            {
                kind = CandidateKind::NewUnit;
            }
            if let (true, Some(wave), Some(reader)) =
                (cfg.match_good_units, &mean_waveform, &mut reader)
            {
                let mut best = GOOD_CORRELATION;
                for (id, &label) in session.labels().iter().enumerate() {
                    check_cancel(cancel)?;
                    let target = ClusterId(id as u32);
                    let good = session.spike_times(target);
                    if label != PhyLabel::Good || good.is_empty() {
                        continue;
                    }
                    if session
                        .primary_template(target)
                        .and_then(|id| template_peak(session, id))
                        .is_some_and(|peak| {
                            !nearby_peaks(&session.provider, wave.channels[0], peak)
                        })
                    {
                        continue;
                    }
                    let other = match good_waveforms.entry(target) {
                        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::btree_map::Entry::Vacant(e) => {
                            e.insert(measure_waveform(reader, good, cancel)?)
                        }
                    };
                    let Some(other) = other.as_ref() else {
                        continue;
                    };
                    if !nearby_peaks(&session.provider, wave.channels[0], other.mean.channels[0]) {
                        continue;
                    }
                    let Some(corr) = waveform_sim(wave, &other.mean) else {
                        continue;
                    };
                    if corr < best
                        || (corr == best && matches!(kind, CandidateKind::MatchesGood { .. }))
                    {
                        continue;
                    }
                    let joint_span =
                        session.combined_unit_span(sources.iter().copied().chain([target]));
                    if let Some(combined_isi_violation) = ccg_refractory_ok(
                        &spike_times,
                        good,
                        &joint_span,
                        refractory,
                        sr,
                        cfg.max_contamination_for_unit,
                    ) {
                        best = corr;
                        kind = CandidateKind::MatchesGood {
                            target,
                            waveform_corr: corr,
                            combined_isi_violation,
                        };
                    }
                }
            }
        }
        if kind == CandidateKind::ResidualNoise {
            residual.extend_from_slice(&global_rows);
        }
        candidates.push(ReclusterCandidate {
            cluster_label,
            kind,
            global_rows,
            spike_times,
            n_spikes,
            firing_rate_hz,
            isi_contamination,
            mean_waveform,
            peak_to_peak,
            peak_to_peak_uv: reader.as_ref().filter(|r| r.stored).and(peak_to_peak),
            snr,
        });
    }
    residual.sort_unstable();
    check_cancel(cancel)?;
    Ok(ReclusterPlan {
        snapshot,
        config: cfg.clone(),
        candidates,
        residual_global_rows: residual,
        missing_feature_count: features.missing_feature_rows.len(),
        feature_summary: features.summary.clone(),
    })
}

fn validate_snapshot<P: DataProvider<Label = PhyLabel>>(
    session: &Session<P>,
    snapshot: &PoolSnapshot,
) -> Result<(), String> {
    if session.version() != snapshot.session_version
        || session.metrics_version() != snapshot.metrics_version
    {
        return Err(STALE.into());
    }
    let index = session.cluster_index();
    let mut sources = BTreeSet::new();
    let mut count = 0;
    for (cluster, label, rows) in &snapshot.source_clusters {
        if rows.is_empty()
            || !sources.insert(*cluster)
            || !matches!(label, PhyLabel::Unsorted | PhyLabel::Noise)
            || session.label(*cluster) != Some(*label)
            || rows.windows(2).any(|w| w[0] >= w[1])
            || rows.iter().any(|&row| {
                index.spike_clusters().get(row as usize) != Some(cluster)
                    || snapshot.global_rows.binary_search(&row).is_err()
            })
        {
            return Err(STALE.into());
        }
        count += rows.len();
    }
    if snapshot.global_rows.len() != count
        || snapshot.spike_times.len() != count
        || snapshot.global_rows.windows(2).any(|w| w[0] >= w[1])
        || snapshot
            .global_rows
            .iter()
            .zip(&snapshot.spike_times)
            .any(|(&row, time)| index.all_spike_times().get(row as usize) != Some(time))
    {
        return Err(STALE.into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Destination {
    Residual,
    New(usize),
}

#[derive(Default)]
struct Repartition {
    children: Vec<CurationCommand>,
    new_clusters: Vec<(usize, ClusterId)>,
    residual_cluster: Option<ClusterId>,
    residual_spikes: usize,
}

fn compile_repartition<P: DataProvider<Label = PhyLabel>>(
    session: &Session<P>,
    plan: &ReclusterPlan,
    choice: &ReclusterCommitChoice,
) -> Result<Repartition, String> {
    validate_snapshot(session, &plan.snapshot)?;
    let mut partition = Repartition::default();
    if choice.accept_as_new.is_empty() {
        return Ok(partition);
    }
    let residual_op = match choice.residual_label {
        PhyLabel::Noise => PhyLabelOp::SetNoise,
        PhyLabel::Unsorted => PhyLabelOp::SetUnsorted,
        _ => return Err("Re-clustering residual must be labeled Noise or Unsorted".into()),
    };
    let rows = &plan.snapshot.global_rows;
    let mut destinations = vec![Destination::Residual; rows.len()];
    for &i in &choice.accept_as_new {
        let candidate = plan
            .candidates
            .get(i)
            .filter(|c| !c.global_rows.is_empty())
            .ok_or_else(|| format!("Candidate {i} does not exist or is empty"))?;
        for row in &candidate.global_rows {
            let offset = rows
                .binary_search(row)
                .map_err(|_| format!("Candidate {i} contains a spike outside the pool"))?;
            if destinations[offset] != Destination::Residual {
                return Err(format!(
                    "Pooled row {row} has more than one commit destination"
                ));
            }
            destinations[offset] = Destination::New(i);
        }
    }
    let mut fragments = BTreeMap::<Destination, Vec<ClusterId>>::new();
    let mut next = session.n_clusters();
    for (source, _, source_rows) in &plan.snapshot.source_clusters {
        let all_rows = session.cluster_index().global_indices(*source);
        let mut remaining: Vec<_> = all_rows
            .iter()
            .map(|row| rows.binary_search(row).ok().map(|i| destinations[i]))
            .collect();
        let mut groups = BTreeMap::<Destination, usize>::new();
        for &dest in remaining.iter().flatten() {
            *groups.entry(dest).or_default() += 1;
        }
        partition.residual_spikes += groups.get(&Destination::Residual).copied().unwrap_or(0);
        // A partial source keeps its excluded spikes and original label.
        // Only a fully pooled source may serve as a destination.
        if source_rows.len() == all_rows.len() {
            let keep = if groups.contains_key(&Destination::Residual) {
                Destination::Residual
            } else {
                *groups
                    .iter()
                    .max_by_key(|(_, n)| *n)
                    .expect("nonempty source")
                    .0
            };
            groups.remove(&keep);
            fragments.entry(keep).or_default().push(*source);
        }
        for dest in groups.into_keys() {
            let mut spike_idx = Vec::new();
            let mut local = 0;
            remaining.retain(|&current| {
                let keep = current != Some(dest);
                if !keep {
                    spike_idx.push(local);
                }
                local += 1;
                keep
            });
            let child = ClusterId(next);
            next = next
                .checked_add(1)
                .ok_or("Too many clusters to repartition")?;
            partition.children.push(CurationCommand::Split {
                cluster: *source,
                spike_idx,
                new_cluster: child,
                by: Method::Algo("recluster".into()),
            });
            fragments.entry(dest).or_default().push(child);
        }
    }
    // All fragments now exist and belong to exactly one destination. Merge
    // only after every split so no incoming spike can shift a local index.
    for (dest, mut pieces) in fragments {
        let target = match dest {
            Destination::New(_) => {
                let anchor = pieces
                    .iter()
                    .position(|c| c.0 >= session.n_clusters())
                    .unwrap_or(0);
                pieces.remove(anchor)
            }
            Destination::Residual => pieces.remove(0),
        };
        if !pieces.is_empty() {
            partition.children.push(CurationCommand::Merge {
                sources: pieces,
                target,
            });
        }
        match dest {
            Destination::New(i) => {
                partition.children.push(CurationCommand::Relabel {
                    cluster: target,
                    op: PhyLabelOp::SetUnsorted,
                });
                partition.new_clusters.push((i, target));
            }
            Destination::Residual => {
                partition.children.push(CurationCommand::Relabel {
                    cluster: target,
                    op: residual_op,
                });
                partition.residual_cluster = Some(target);
            }
        }
    }
    Ok(partition)
}

/// Compile the reviewed partition. Use `apply_recluster_plan` on native
/// hosts to keep compilation and dispatch under the same lock.
pub fn build_repartition_batch<P: DataProvider<Label = PhyLabel>>(
    session: &Session<P>,
    plan: &ReclusterPlan,
    choice: &ReclusterCommitChoice,
) -> Result<Option<CurationCommand>, String> {
    let partition = compile_repartition(session, plan, choice)?;
    Ok(
        (!partition.children.is_empty()).then_some(CurationCommand::Batch {
            children: partition.children,
        }),
    )
}

#[cfg(feature = "native")]
pub fn apply_recluster_plan<P: DataProvider<Label = PhyLabel> + ApplyPhyLabel>(
    host: &SessionHost<P>,
    actor: Actor,
    plan: &ReclusterPlan,
    choice: &ReclusterCommitChoice,
) -> Result<ReclusterCommitSummary, String> {
    let mut summary = ReclusterCommitSummary::default();
    summary.event = host
        .apply_built(actor, |session| {
            let partition =
                compile_repartition(session, plan, choice).map_err(anyhow::Error::msg)?;
            if partition.children.is_empty() {
                return Ok(None);
            }
            summary.new_clusters = partition.new_clusters;
            summary.residual_cluster = partition.residual_cluster;
            summary.residual_spikes = partition.residual_spikes;
            Ok(Some(CurationCommand::Batch {
                children: partition.children,
            }))
        })
        .map_err(|e| e.to_string())?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sorrel_io::TraceSlice;
    use std::sync::atomic::AtomicUsize;

    #[derive(Default)]
    struct Snippets {
        reads: AtomicUsize,
        cancel_at: usize,
        cancel: AtomicBool,
    }

    fn snippet(t: SampleIndex) -> [f32; 6] {
        let x = (t.0 % 17) as f32 - 8.0;
        let y = (t.0 % 13) as f32 - 6.0;
        [
            1000.0 + 4.0 * x + y,
            -300.0 + 2.0 * y,
            2000.0 + 2.0 * x - y,
            -120.0 + x + 3.0 * y,
            3000.0 + x,
            -90.0 + 2.0 * x - y,
        ]
    }

    impl DataProvider for Snippets {
        type Label = PhyLabel;

        fn sample_rate(&self) -> f32 {
            10_000.0
        }
        fn n_channels(&self) -> u32 {
            2
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(0)
        }
        fn n_clusters(&self) -> u32 {
            0
        }
        fn spike_times(&self, _: ClusterId) -> &[SampleIndex] {
            &[]
        }
        fn trace(&self, _: SampleIndex, _: u32) -> TraceSlice<'_> {
            unreachable!("PCA reads stored waveforms for this provider")
        }
        fn initial_labels(&self) -> Vec<Self::Label> {
            Vec::new()
        }
        fn stored_snippet_window(&self) -> Option<(u32, u32)> {
            Some((1, 1))
        }
        fn stored_snippet(&self, t: SampleIndex, out: &mut [f32]) -> bool {
            let reads = self.reads.fetch_add(1, Ordering::Relaxed) + 1;
            if reads == self.cancel_at {
                self.cancel.store(true, Ordering::Relaxed);
            }
            out.copy_from_slice(&snippet(t));
            true
        }
    }

    impl HasGeometry for Snippets {
        fn channel_positions(&self) -> &[[f32; 2]] {
            &[]
        }
    }

    fn waveform_pca(provider: &Snippets, times: &[SampleIndex]) -> Result<PoolFeatures, String> {
        let waveforms = FeatureWaveforms {
            source: WaveformSource::Direct(provider),
            times,
            channels: vec![0, 1],
            len: 3,
        };
        let mut out = PoolFeatures {
            features: Vec::new(),
            d: 0,
            channels: Vec::new(),
            missing_feature_rows: Vec::new(),
            summary: String::new(),
        };
        project_waveform_channels(&waveforms, 2, &mut out, &provider.cancel)?;
        Ok(out)
    }

    #[test]
    fn streaming_waveform_pca_preserves_rank_two_distances_across_batches() {
        let times: Vec<_> = (0..(2 * FEATURE_READ_BATCH + 1) as u64)
            .map(SampleIndex)
            .collect();
        let provider = Snippets::default();
        let out = waveform_pca(&provider, &times).unwrap();
        assert_eq!(out.d, 4);
        assert_eq!(out.features.len(), times.len() * out.d);
        assert_eq!(provider.reads.load(Ordering::Relaxed), 2 * times.len());
        for ch in 0..2 {
            let first = snippet(times[0]);
            for (row, &time) in out.features.chunks_exact(out.d).zip(&times) {
                let wave = snippet(time);
                let expected = [ch, ch + 2, ch + 4]
                    .iter()
                    .map(|&i| (wave[i] - first[i]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                let i = 2 * ch;
                let actual = (row[i] - out.features[i]).hypot(row[i + 1] - out.features[i + 1]);
                assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn streaming_waveform_pca_cancels_in_either_pass() {
        let times: Vec<_> = (0..(2 * FEATURE_READ_BATCH + 1) as u64)
            .map(SampleIndex)
            .collect();
        for cancel_at in [FEATURE_READ_BATCH + 1, times.len() + FEATURE_READ_BATCH + 1] {
            let provider = Snippets {
                cancel_at,
                ..Snippets::default()
            };
            assert_eq!(
                waveform_pca(&provider, &times).unwrap_err(),
                "Re-clustering cancelled",
            );
            assert_eq!(provider.reads.load(Ordering::Relaxed), cancel_at);
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn shared_waveform_batches_release_the_lock_before_processing() {
        let session = Session::in_memory(Snippets::default());
        let metrics_version = session.metrics_version();
        let session = std::sync::RwLock::new(session);
        let times = vec![SampleIndex(5); FEATURE_READ_BATCH + 1];
        let waveforms = FeatureWaveforms {
            source: WaveformSource::Shared {
                session: &session,
                metrics_version,
            },
            times: &times,
            channels: vec![0, 1],
            len: 3,
        };
        let result = waveforms.visit(
            &AtomicBool::new(false),
            &[],
            |wave, packed| packed.extend_from_slice(wave),
            |row, _| {
                if row == 0 {
                    let mut session = session.try_write().expect("batch lock was released");
                    let mut params = *session.refractory();
                    params.fixed_ms += 1.0;
                    session.set_refractory(params).unwrap();
                }
                Ok(())
            },
        );
        assert_eq!(result.unwrap_err(), STALE);
        assert_eq!(
            session
                .read()
                .unwrap()
                .provider
                .reads
                .load(Ordering::Relaxed),
            FEATURE_READ_BATCH
        );
    }
}
