//! sorrel-compute: generic, vectorisable kernels.
//!
//! Functions are parameterised over numeric types so the compiler can emit
//! SIMD-friendly inner loops per call site.

pub mod binning;
pub mod ccg_analysis;
pub mod clustering;
pub mod cmr;
pub mod contaminated_gaussian;
pub mod distribution;
pub mod drift;
pub mod epochs;
pub mod filter;
pub mod gmm;
pub mod gmm_diag;
pub mod gmm_nd;
pub mod hdbscan;
pub mod hull3d;
pub mod isosplit;
pub mod kmeans;
pub mod linalg;
pub mod lttb;
pub mod metrics;
pub mod metrics_iso;
pub mod pca;
pub mod quality;
pub mod refractory;
pub mod rehome;
pub mod rerun;
pub mod rescue;
pub mod rescue_features;
pub mod shape;
pub mod snippets;

pub use binning::{histogram_u64, isi_histogram, isi_histogram_log, isi_histogram_range, psth};
pub use ccg_analysis::{analyse_refractory_dip, refractory_dip_score, CcgRefractoryAnalysis};
pub use clustering::{zscore_standardize, ClusterResult};
pub use cmr::{subtract_channel_median, subtract_channel_median_grouped};
pub use distribution::{
    amplitude_cutoff, bimodality_coefficient, excess_kurtosis, hartigan_dip, ks_pvalue,
    ks_two_sample, mean_f64, mean_std, percentile, skewness, Moments,
};
pub use drift::{
    amplitude_drift_correlation, amplitude_drift_slope, longest_silent_gap_frac, presence_cv,
    sliding_refractory_contamination,
};
pub use filter::{Biquad, BiquadState};
pub use gmm::{gmm_split_proposal, GmmSplitProposal};
pub use gmm_diag::{fit_diag_gmm, DiagGmm};
pub use gmm_nd::{gmm_nd, GmmNdConfig};
pub use hdbscan::{hdbscan, HdbscanConfig};
pub use hull3d::convex_hull_3d;
pub use isosplit::{isocut, isosplit, IsoSplitConfig};
pub use kmeans::{assign as kmeans_assign, kmeans, KMeans};
pub use lttb::lttb_downsample;
pub use metrics::{
    amplitude_snr, auto_correlogram, ccg_baseline, correlograms, cross_correlogram,
    duplicate_spike_indices, fraction_below, isi_violation_rate, isi_violations, mean_amplitude,
    min_contamination_sliding_refractory, presence_ratio, refractory_contamination,
    sliding_refractory_argmin, std_amplitude, RefractoryParams,
};
pub use metrics_iso::{
    isolation_metrics, lda_d_prime, mahalanobis_sq_distributions, nn_isolation_metric,
    pairwise_separation, simplified_silhouette, IsolationMetrics, PairwiseSeparation,
    MIN_CLUSTER_SPIKES,
};
pub use pca::{PcaBasis, PcaMoments};
pub use quality::{quality_breakdown, QualityBreakdown};
pub use refractory::{
    contamination_posterior, positive_lag_exposure, refractory_evidence, sliding_rp,
    ContaminationPosterior, RefractoryExposure, SlidingRp,
};
pub use shape::{
    burst_index, footprint, log_bins, peak_channel, sax, waveform_landmarks, Footprint,
    WaveformLandmarks,
};
pub use snippets::{extract_snippets_single_channel, mean_snippet, template_snr};
