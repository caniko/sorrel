//! `Session`-level quality computation that adds PC-feature isolation
//! metrics on top of the [`sorrel_compute::quality_breakdown`] baseline.
//! Lives here (not in `sorrel-compute`) because pulling the per-spike PC
//! subspace requires the live `Session` state.

#[cfg(feature = "native")]
use crate::cache::{
    isolation::{self, archived_to_metrics, CachedIsolationMetrics, KIND as ISOLATION_KIND},
    pc_subspace,
};
use crate::feature_subspace::{
    collect_pc_subspace_with_cache, DEFAULT_CHANNEL_IDX, DEFAULT_D, DEFAULT_MAX_BACKGROUND,
};
use crate::session::Session;
#[cfg(feature = "native")]
use sorrel_cache::{CacheKey, CacheStore};
use sorrel_compute::quality::quality_breakdown_segmented;
use sorrel_compute::refractory::SpikeSegments;
use sorrel_compute::{isolation_metrics, IsolationMetrics, QualityBreakdown};
use sorrel_io::{ClusterId, DataProvider, SampleIndex};

pub const DEFAULT_K_NN: usize = 8;

/// Janus concatenates independent recordings on the display clock. Split at
/// the first spike on or after each start, skipping unoccupied segments.
#[inline]
pub(crate) fn segment_breaks(provider: &impl DataProvider, times: &[SampleIndex]) -> Vec<usize> {
    #[cfg(feature = "native")]
    if let Some(model) = provider.generative() {
        if times.len() < 2 {
            return Vec::new();
        }
        let mut breaks = Vec::new();
        let mut start = 0;
        for segment in model.segments().iter().skip(1) {
            let end = start + times[start..].partition_point(|t| t.0 < segment.start_sample);
            if end == times.len() {
                break;
            }
            if end > start {
                breaks.push(end);
                start = end;
            }
        }
        return breaks;
    }
    #[cfg(not(feature = "native"))]
    let _ = (provider, times);
    Vec::new()
}

#[cfg(feature = "native")]
pub(crate) fn pair_histogram(
    times: &[SampleIndex],
    segments: SpikeSegments<'_>,
    histogram: impl Fn(&[SampleIndex]) -> Vec<u32>,
) -> Vec<u32> {
    if segments.0.is_empty() {
        return histogram(times);
    }
    let mut trains = segments.trains(times);
    let mut bins = histogram(trains.next().unwrap());
    for train in trains.filter(|t| t.len() > 1) {
        for (total, count) in bins.iter_mut().zip(histogram(train)) {
            *total += count;
        }
    }
    bins
}

/// Build a full per-cluster quality breakdown including PC-feature
/// isolation when the session has features seeded. Cheap O(n_spikes) plus
/// a brute-force k-NN bounded by [`DEFAULT_MAX_BACKGROUND`].
pub fn cluster_quality<P: DataProvider>(
    session: &Session<P>,
    cluster: ClusterId,
) -> QualityBreakdown {
    let sr = session.provider.sample_rate().max(1.0);
    let breaks = segment_breaks(&session.provider, session.spike_times(cluster));
    cluster_quality_with(
        session,
        cluster,
        session.refractory().fixed_samples(sr),
        true,
        SpikeSegments(&breaks),
    )
}

pub(crate) fn cluster_quality_with<P: DataProvider>(
    session: &Session<P>,
    cluster: ClusterId,
    refractory_samples: u64,
    use_cache: bool,
    segments: SpikeSegments<'_>,
) -> QualityBreakdown {
    let sr = session.provider.sample_rate().max(1.0);
    let mut q = quality_breakdown_segmented(
        session.spike_times(cluster),
        session.spike_amplitudes(cluster),
        refractory_samples,
        session.unit_span(cluster),
        sr,
        50,
        segments,
    );
    q.isolation = if use_cache {
        compute_isolation(session, cluster)
    } else {
        compute_isolation_from_features(session, cluster, false)
    };
    q
}

/// Compute the PC-feature isolation metrics for one cluster, if the
/// session has features seeded. Returns `None` otherwise.
pub fn compute_isolation<P: DataProvider>(
    session: &Session<P>,
    cluster: ClusterId,
) -> Option<IsolationMetrics> {
    #[cfg(feature = "native")]
    if let Some((dataset_dir, cache_key)) = session.cache_dataset_dir().and_then(|dir| {
        isolation_cache_key(
            session,
            cluster,
            DEFAULT_D,
            DEFAULT_CHANNEL_IDX,
            DEFAULT_MAX_BACKGROUND,
            DEFAULT_K_NN,
        )
        .map(|key| (dir, key))
    }) {
        match CacheStore::open(dataset_dir) {
            Ok(store) => {
                match store.get::<CachedIsolationMetrics>(&cache_key) {
                    Ok(Some(cached)) => {
                        if let Some(metrics) = archived_to_metrics(&cached) {
                            log::debug!(
                                "cache hit {}/{}",
                                ISOLATION_KIND,
                                cache_key.fingerprint.hex()
                            );
                            return Some(metrics);
                        }
                        log::debug!(
                            "cache miss {}/{} after algo version mismatch",
                            ISOLATION_KIND,
                            cache_key.fingerprint.hex()
                        );
                    }
                    Ok(None) => {
                        log::debug!(
                            "cache miss {}/{}",
                            ISOLATION_KIND,
                            cache_key.fingerprint.hex()
                        );
                    }
                    Err(err) => {
                        log::debug!(
                            "cache miss {}/{} after read error: {err}",
                            ISOLATION_KIND,
                            cache_key.fingerprint.hex()
                        );
                    }
                }

                let metrics = compute_isolation_from_features(session, cluster, true)?;
                let value = CachedIsolationMetrics::from_metrics(metrics);
                if let Err(err) = store.put(&cache_key, &value) {
                    log::debug!(
                        "failed to write cache {}/{}: {err}",
                        ISOLATION_KIND,
                        cache_key.fingerprint.hex()
                    );
                }
                return Some(metrics);
            }
            Err(err) => {
                log::debug!(
                    "cache miss {}/{} after open error: {err}",
                    ISOLATION_KIND,
                    cache_key.fingerprint.hex()
                );
            }
        }
    }

    compute_isolation_from_features(session, cluster, true)
}

fn compute_isolation_from_features<P: DataProvider>(
    session: &Session<P>,
    cluster: ClusterId,
    use_cache: bool,
) -> Option<IsolationMetrics> {
    let sub = collect_pc_subspace_with_cache(
        session,
        cluster,
        DEFAULT_D,
        DEFAULT_CHANNEL_IDX,
        DEFAULT_MAX_BACKGROUND,
        use_cache,
    )?;
    let m = isolation_metrics(&sub.features, &sub.is_in_cluster, sub.d, DEFAULT_K_NN);
    Some(m)
}

#[cfg(feature = "native")]
fn isolation_cache_key<P: DataProvider>(
    session: &Session<P>,
    cluster: ClusterId,
    d_pcs: usize,
    channel_idx: usize,
    max_background: usize,
    k_nn: usize,
) -> Option<CacheKey> {
    let (n_pcs, n_chans) = session.pc_shape();
    if n_pcs == 0 || n_chans == 0 || d_pcs == 0 || d_pcs > n_pcs || channel_idx >= n_chans {
        return None;
    }
    let (cluster_spike_count, cluster_spike_fingerprint) =
        cluster_spike_fingerprint(session, cluster);
    let subspace_key = pc_subspace::key(pc_subspace::KeyParts {
        session_identity: &session.provider.identity_bytes(),
        n_spikes_total: session.spike_clusters_global().len() as u64,
        cluster,
        cluster_spike_count,
        cluster_spike_fingerprint,
        d_pcs,
        channel_idx,
        max_background,
    });

    Some(isolation::key(&subspace_key, k_nn))
}

#[cfg(feature = "native")]
fn cluster_spike_fingerprint<P: DataProvider>(
    session: &Session<P>,
    cluster: ClusterId,
) -> (usize, [u8; 32]) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"sorrel-pc-subspace-cluster-spikes-v1");
    let mut count = 0usize;
    for (global_idx, &assigned) in session.spike_clusters_global().iter().enumerate() {
        if assigned == cluster {
            count += 1;
            hasher.update(&(global_idx as u64).to_le_bytes());
        }
    }
    (count, *hasher.finalize().as_bytes())
}
