#![cfg(feature = "native")]

use sorrel_data::recluster::{
    apply_recluster_plan, build_repartition_batch, extract_pool_features, run_recluster,
    run_recluster_shared, run_recluster_with_fn, select_pool_clusters, CandidateKind,
    FeatureBasisChoice, ReclusterCommitChoice, ReclusterConfig, ReclusterMethod, ReclusterPlan,
    ReclusterScope,
};
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::{
    baseline_hash, open_journal, Actor, CurationCommand, JournalOpts, Method, PhyLabelOp, Session,
    SessionHost,
};
use sorrel_io::neuralynx::{write_ntt, NttFixture};
use sorrel_io::{
    ClusterId, DataProvider, HasGeometry, HasPcFeatures, HasSpikeTemplates, NttProvider, PhyLabel,
    SampleIndex, TraceSamples, TraceSlice,
};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

fn config() -> ReclusterConfig {
    ReclusterConfig {
        scope: ReclusterScope::UnsortedAndNoise,
        shank_filter: None,
        basis: FeatureBasisChoice::TetrodeWaveformFeatures,
        method: ReclusterMethod::KMeans { k: None },
        min_cluster_size: 3,
        max_contamination_for_unit: 0.1,
        match_good_units: true,
        seed: 11,
    }
}

fn rows<P: DataProvider>(session: &Session<P>, c: ClusterId) -> &[u32] {
    session.cluster_index().global_indices(c)
}

fn open_ntt(path: &Path, journal: &Path) -> Session<NttProvider> {
    let provider = NttProvider::open(path).unwrap();
    let seal = baseline_hash(&provider.identity_bytes());
    let journal = open_journal(
        &JournalOpts::default(),
        journal,
        seal,
        provider.n_clusters(),
    )
    .unwrap();
    let mut session = Session::new(provider, journal);
    session.replay_journal().unwrap();
    session
}

fn tetrode_host(
    dir: &Path,
    amplitudes: impl IntoIterator<Item = [i16; 4]>,
) -> SessionHost<NttProvider> {
    let path = dir.join("TT1.ntt");
    let fixture = NttFixture {
        spikes: amplitudes
            .into_iter()
            .enumerate()
            .map(|(row, amplitudes)| {
                let mut wave = [[0; 4]; 32];
                wave[8] = amplitudes;
                (1000 + row as u64 * 4000, wave)
            })
            .collect(),
        ..Default::default()
    };
    write_ntt(&path, &fixture).unwrap();
    SessionHost::new(open_ntt(&path, &dir.join("TT1.journal")))
}

fn commit_units_and_undo(host: &SessionHost<NttProvider>, plan: &ReclusterPlan) {
    let original = host.read().spike_clusters_global().to_vec();
    let original_labels = host.read().labels().to_vec();
    let choice = ReclusterCommitChoice {
        accept_as_new: (0..plan.candidates.len()).collect(),
        ..ReclusterCommitChoice::for_pool(&plan.snapshot)
    };
    let result = apply_recluster_plan(host, Actor::Human, plan, &choice).unwrap();
    let session = host.read();
    assert_eq!(session.history_len(), 1);
    assert!(matches!(
        session.history_commands().last(),
        Some(CurationCommand::Batch { .. })
    ));
    assert_eq!(result.new_clusters.len(), plan.candidates.len());
    for (candidate, cluster) in result.new_clusters {
        assert_eq!(
            rows(&session, cluster),
            plan.candidates[candidate].global_rows
        );
    }
    assert_eq!(result.residual_spikes, plan.residual_global_rows.len());
    if let Some(residual) = result.residual_cluster {
        assert_eq!(rows(&session, residual), plan.residual_global_rows);
    } else {
        assert!(plan.residual_global_rows.is_empty());
    }
    drop(session);
    host.apply(Actor::Human, CurationCommand::Undo).unwrap();
    assert_eq!(host.read().spike_clusters_global(), original);
    assert_eq!(host.read().labels(), original_labels);
}

#[test]
fn isosplit_recovers_three_stored_tetrode_units_and_undoes_in_one_step() {
    let dir = tempfile::tempdir().unwrap();
    let host = tetrode_host(
        dir.path(),
        (0..120).map(|row| {
            let mut amplitudes = [20; 4];
            amplitudes[row % 3] = 220 + (row / 3 % 9) as i16;
            amplitudes
        }),
    );
    let cfg = ReclusterConfig::default();
    assert!(matches!(cfg.method, ReclusterMethod::IsoSplit { .. }));
    let version = host.read().metrics_version();
    let cancel = AtomicBool::new(false);
    let plan = run_recluster_shared(host.session(), version, &cfg, &cancel).unwrap();
    assert_eq!(plan.candidates.len(), 3);
    assert!(plan.residual_global_rows.is_empty());
    for unit in 0..3 {
        let expected: Vec<_> = (unit..120).step_by(3).collect();
        assert!(plan.candidates.iter().any(|candidate| {
            candidate.kind == CandidateKind::NewUnit && candidate.global_rows == expected
        }));
    }
    commit_units_and_undo(&host, &plan);
}

// Fixed-seed generator keeps fixture membership reproducible.
fn uniform(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*seed >> 32) as f64 + 0.5) / 4294967296.0
}

fn assert_recovered_units(
    plan: &ReclusterPlan,
    kind: impl Fn(u32) -> usize,
    min_recovered: usize,
    max_other: usize,
) {
    let counts: Vec<_> = plan
        .candidates
        .iter()
        .map(|candidate| {
            let mut counts = [0; 3];
            for &row in &candidate.global_rows {
                counts[kind(row)] += 1;
            }
            (&candidate.kind, counts)
        })
        .collect();
    assert_eq!(counts.len(), 2, "{counts:?}");
    for unit in 0..2 {
        assert!(
            counts.iter().any(|&(candidate_kind, counts)| {
                let recovered = counts[unit];
                *candidate_kind == CandidateKind::NewUnit
                    && recovered >= min_recovered
                    && counts.iter().sum::<usize>() - recovered <= max_other
            }),
            "unit {unit}: {counts:?}"
        );
    }
}

#[test]
fn hdbscan_recovers_units_from_a_dirty_unsorted_and_noise_pool() {
    let dir = tempfile::tempdir().unwrap();
    let mut seed = 1404;
    let n = 400;
    let kind = |row: u32| match row % 20 {
        0..=2 => 0,
        3..=5 => 1,
        _ => 2,
    };
    let host = tetrode_host(
        dir.path(),
        (0..n).map(|row| match kind(row) {
            0 => [180, 640, 250, 560].map(|amp| amp + (uniform(&mut seed) * 16.0) as i16),
            1 => [620, 230, 650, 310].map(|amp| amp + (uniform(&mut seed) * 16.0) as i16),
            _ => [(); 4].map(|()| 20 + (uniform(&mut seed) * 800.0) as i16),
        }),
    );
    host.apply(
        Actor::Human,
        CurationCommand::Batch {
            children: vec![
                CurationCommand::Split {
                    cluster: ClusterId(0),
                    spike_idx: (0..n).step_by(2).collect(),
                    new_cluster: ClusterId(1),
                    by: Method::Manual,
                },
                CurationCommand::Relabel {
                    cluster: ClusterId(1),
                    op: PhyLabelOp::SetNoise,
                },
            ],
        },
    )
    .unwrap();
    let cfg = ReclusterConfig {
        method: ReclusterMethod::Hdbscan { min_samples: 10 },
        min_cluster_size: 30,
        ..config()
    };
    let plan = run_recluster(&host.read(), &cfg, &AtomicBool::new(false)).unwrap();
    assert_eq!(plan.snapshot.source_clusters.len(), 2);
    assert_eq!(plan.snapshot.source_clusters[0].1, PhyLabel::Unsorted);
    assert_eq!(plan.snapshot.source_clusters[1].1, PhyLabel::Noise);
    assert_eq!(plan.snapshot.global_rows.len(), n as usize);
    assert_eq!(plan.missing_feature_count, 0);
    assert_recovered_units(&plan, kind, 57, 26);
    let background = (0..n).filter(|&row| kind(row) == 2).count();
    assert_eq!(background, 280);
    let rejected = plan
        .residual_global_rows
        .iter()
        .filter(|&&row| kind(row) == 2)
        .count();
    assert!(rejected >= 4 * background / 5);
}

#[test]
fn gmm_recovers_elliptical_tetrode_units_with_outliers_and_undoes_in_one_step() {
    let dir = tempfile::tempdir().unwrap();
    let mut seed = 498;
    let kind = |row: u32| match row % 11 {
        0..=4 => 0,
        5..=9 => 1,
        _ => 2,
    };
    let host = tetrode_host(
        dir.path(),
        (0..330).map(|row| {
            let (x, y) = match kind(row) {
                2 => (
                    800.0 * uniform(&mut seed) - 400.0,
                    800.0 * uniform(&mut seed) - 400.0,
                ),
                unit => {
                    // Box–Muller gives the two units correlated, elongated
                    // amplitude distributions with opposite orientations.
                    let radius = (-2.0 * uniform(&mut seed).ln()).sqrt();
                    let angle = std::f64::consts::TAU * uniform(&mut seed);
                    let (sin, cos) = angle.sin_cos();
                    let sign = if unit == 0 { -1.0 } else { 1.0 };
                    let major = 35.0 * radius * cos;
                    let minor = 7.0 * radius * sin;
                    (sign * 85.0 + major, sign * major + minor)
                }
            };
            [500 + x.round() as i16, 500 + y.round() as i16, 40, 60]
        }),
    );
    let cfg = ReclusterConfig {
        basis: FeatureBasisChoice::LocalWaveformPca {
            n_pcs_per_channel: 1,
        },
        method: ReclusterMethod::GmmNd {
            k_min: 1,
            k_max: 3,
            noise_weight: 0.05,
        },
        min_cluster_size: 20,
        ..config()
    };
    let plan = run_recluster(&host.read(), &cfg, &AtomicBool::new(false)).unwrap();
    assert_eq!(plan.missing_feature_count, 0);
    assert_recovered_units(&plan, kind, 143, 5);
    let rejected = plan
        .residual_global_rows
        .iter()
        .filter(|&&row| kind(row) == 2)
        .count();
    assert!(rejected >= 27);
    commit_units_and_undo(&host, &plan);
}

#[test]
fn stored_tetrode_waveforms_are_reclustered_and_round_trip_through_the_journal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("TT1.ntt");
    let journal = dir.path().join("TT1.journal");
    // Three interleaved classes and two isolated, flat noise records.
    let records = || (0..62).filter(|i| i % 4 < 3 || *i < 8);
    let fixture = NttFixture {
        spikes: records()
            .map(|i| {
                let mut wave = [[0_i16; 4]; 32];
                let kind = i % 4;
                if kind < 3 {
                    let amp = (kind as i16 + 2) * 20;
                    let start = 7 + kind;
                    wave[0][kind] = 1;
                    wave[1][kind] = -1;
                    wave[start][kind] = amp;
                    wave[start + 1][kind] = -amp / 3;
                    wave[start + 2][kind] = -amp / 5;
                }
                (1000 + i as u64 * 4000, wave)
            })
            .collect(),
        ..Default::default()
    };
    write_ntt(&path, &fixture).unwrap();
    let host = SessionHost::new(open_ntt(&path, &journal));
    let cancel = AtomicBool::new(false);
    let mut cfg = config();
    let expected: Vec<Vec<u32>> = (0..3)
        .map(|kind| {
            records()
                .enumerate()
                .filter_map(|(row, original)| (original % 4 == kind).then_some(row as u32))
                .collect()
        })
        .collect();
    let original = host.read().spike_clusters_global().to_vec();
    let mut choice_and_plan = None;
    for (basis, d) in [
        (FeatureBasisChoice::TetrodeWaveformFeatures, 16),
        (
            FeatureBasisChoice::LocalWaveformPca {
                n_pcs_per_channel: 2,
            },
            8,
        ),
    ] {
        cfg.basis = basis;
        let session = host.read();
        assert!(!session.provider.has_trace());
        let snapshot = select_pool_clusters(&session, &cfg, &cancel).unwrap();
        let features = extract_pool_features(&session, &snapshot, &cfg, &cancel).unwrap();
        assert_eq!(features.channels, [0, 1, 2, 3]);
        assert_eq!(features.d, d);
        assert_eq!(features.features.len(), original.len() * d);
        assert!(features.features.iter().all(|v| v.is_finite()));
        assert!(features.missing_feature_rows.is_empty());
        if matches!(basis, FeatureBasisChoice::TetrodeWaveformFeatures) {
            assert_eq!(features.features[0], 13.0); // Neuralynx fixture inverts the input.
            assert_eq!(features.features[1], -40.0);
            assert_eq!(features.features[3], 53.0);
        } else {
            for pc in 0..d {
                let mean: f32 = features
                    .features
                    .chunks_exact(d)
                    .map(|r| r[pc])
                    .sum::<f32>()
                    / original.len() as f32;
                assert!(mean.abs() < 1e-4);
            }
        }
        let plan = run_recluster(&session, &cfg, &cancel).unwrap();
        assert_eq!(plan.candidates.len(), 4);
        assert_eq!(plan.residual_global_rows, [3, 7]);
        let mut choice = ReclusterCommitChoice::for_pool(&plan.snapshot);
        assert_eq!(choice.residual_label, PhyLabel::Unsorted);
        for expected_rows in &expected {
            let (i, candidate) = plan
                .candidates
                .iter()
                .enumerate()
                .find(|(_, c)| c.global_rows == *expected_rows)
                .unwrap();
            assert_eq!(candidate.kind, CandidateKind::NewUnit);
            assert_eq!(candidate.n_spikes, expected_rows.len());
            assert_eq!(candidate.isi_contamination, 0.0);
            assert!(candidate.firing_rate_hz.unwrap() > 0.0);
            assert!(candidate.peak_to_peak_uv.unwrap() > 50.0);
            assert!(candidate.snr.unwrap() > 20.0);
            choice.accept_as_new.push(i);
        }
        choice_and_plan = Some((choice, plan));
    }
    let (choice, plan) = choice_and_plan.unwrap();
    let result = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap();
    let session = host.read();
    assert_eq!(session.history_len(), 1);
    assert!(matches!(
        session.history_commands().last(),
        Some(CurationCommand::Batch { .. })
    ));
    assert_eq!(result.new_clusters.len(), 3);
    assert_eq!(result.residual_spikes, 2);
    assert_eq!(rows(&session, result.residual_cluster.unwrap()), [3, 7]);
    for (candidate, cluster) in result.new_clusters {
        assert_eq!(session.label(cluster), Some(PhyLabel::Unsorted));
        assert_eq!(
            rows(&session, cluster),
            plan.candidates[candidate].global_rows
        );
    }
    let committed = session.spike_clusters_global().to_vec();
    drop(session);
    host.apply(Actor::Human, CurationCommand::Undo).unwrap();
    assert_eq!(host.read().spike_clusters_global(), original);
    assert_eq!(host.read().n_clusters(), 1);
    assert_eq!(host.read().label(ClusterId(0)), Some(PhyLabel::Unsorted));
    host.apply(Actor::Human, CurationCommand::Redo).unwrap();
    drop(host);
    assert_eq!(open_ntt(&path, &journal).spike_clusters_global(), committed);
}

struct Fixture {
    spikes: Vec<Vec<SampleIndex>>,
    labels: Vec<PhyLabel>,
    trace: Vec<f32>,
    positions: Vec<[f32; 2]>,
    shanks: Vec<u32>,
    map: Vec<sorrel_io::ChannelId>,
    templates: Vec<Vec<u32>>,
    pc_rows: Vec<Vec<u32>>,
    pcs: Vec<f32>,
    pc_ind: Vec<u32>,
}

const NC: usize = 12;

impl Fixture {
    fn new(units: &[(PhyLabel, &[(u64, i32)])]) -> Self {
        let mut fixture = Self {
            spikes: Vec::new(),
            labels: Vec::new(),
            trace: vec![0.0; 4000 * NC],
            positions: (0..NC)
                .map(|ch| [(ch / 6) as f32 * 250.0, (ch % 6) as f32 * 20.0])
                .collect(),
            shanks: (0..NC).map(|ch| (ch / 6) as u32).collect(),
            map: Vec::new(),
            templates: Vec::new(),
            pc_rows: Vec::new(),
            pcs: Vec::new(),
            pc_ind: Vec::new(),
        };
        for &(label, spikes) in units {
            fixture.labels.push(label);
            fixture
                .spikes
                .push(spikes.iter().map(|&(t, _)| SampleIndex(t)).collect());
            for &(t, shape) in spikes {
                let (ch, pulse) = match shape {
                    0 => (
                        10,
                        [1.0, -1.0, 0.0, 0.0, -10.0, -25.0, -7.0, 6.0, 3.0, 0.0, 0.0],
                    ),
                    1 => (
                        8,
                        [1.0, -1.0, 0.0, 0.0, -12.0, -40.0, 7.0, 4.0, 0.0, 0.0, 0.0],
                    ),
                    2 => (
                        9,
                        [1.0, -1.0, 0.0, 0.0, 10.0, 50.0, 20.0, -6.0, -3.0, 0.0, 0.0],
                    ),
                    3 => (
                        0,
                        [1.0, -1.0, 0.0, 0.0, -10.0, -25.0, -7.0, 6.0, 3.0, 0.0, 0.0],
                    ),
                    _ => continue,
                };
                for (i, v) in pulse.into_iter().enumerate() {
                    fixture.trace[(t as usize - 5 + i) * NC + ch] += v;
                }
            }
        }
        fixture
    }
}

impl DataProvider for Fixture {
    type Label = PhyLabel;

    fn sample_rate(&self) -> f32 {
        10_000.0
    }
    fn n_channels(&self) -> u32 {
        NC as u32
    }
    fn n_samples(&self) -> SampleIndex {
        SampleIndex((self.trace.len() / NC) as u64)
    }
    fn n_clusters(&self) -> u32 {
        self.spikes.len() as u32
    }
    fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
        self.spikes.get(cluster.idx()).map_or(&[], Vec::as_slice)
    }
    fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
        let from = start.0 as usize * NC;
        TraceSlice {
            start,
            n_channels: NC as u32,
            samples: TraceSamples::F32(&self.trace[from..from + len as usize * NC]),
        }
    }
    fn initial_labels(&self) -> Vec<PhyLabel> {
        self.labels.clone()
    }
}

impl HasGeometry for Fixture {
    fn channel_positions(&self) -> &[[f32; 2]] {
        &self.positions
    }
    fn channel_shanks(&self) -> &[u32] {
        &self.shanks
    }
    fn channel_map(&self) -> &[sorrel_io::ChannelId] {
        &self.map
    }
}

#[test]
fn shank_filter_and_waveforms_follow_permuted_raw_columns() {
    let mut fixture = Fixture::new(&[
        (PhyLabel::Unsorted, &[(100, 0), (1100, 0), (2100, 0)]),
        (PhyLabel::Noise, &[(300, 3), (1300, 3), (2300, 3)]),
    ]);
    fixture.map = (0..NC as u32).rev().map(sorrel_io::ChannelId).collect();
    let session = Session::in_memory(fixture);
    let mut cfg = config();
    cfg.shank_filter = Some(0);
    let plan = run_recluster_with_fn(&session, &cfg, &AtomicBool::new(false), |f, _, _| {
        assert_eq!(f.channels[0], 1); // raw column 10
        assert_eq!(f.features[1], -25.0);
        Ok(vec![0; 3])
    })
    .unwrap();
    assert_eq!(plan.snapshot.source_clusters[0].0, ClusterId(0));
    assert_eq!(
        plan.candidates[0].mean_waveform.as_ref().unwrap().channels[0],
        1
    );
}

impl ApplyPhyLabel for Fixture {
    fn label_from_op(op: PhyLabelOp) -> PhyLabel {
        match op {
            PhyLabelOp::SetUnsorted => PhyLabel::Unsorted,
            PhyLabelOp::SetGood => PhyLabel::Good,
            PhyLabelOp::SetMua => PhyLabel::Mua,
            PhyLabelOp::SetNoise => PhyLabel::Noise,
        }
    }
}

impl HasSpikeTemplates for Fixture {
    fn spike_templates(&self, c: ClusterId) -> &[u32] {
        &self.templates[c.idx()]
    }
}

impl HasPcFeatures for Fixture {
    fn pc_features(&self) -> &[f32] {
        &self.pcs
    }
    fn pc_shape(&self) -> (usize, usize) {
        (2, 2)
    }
    fn pc_feature_ind(&self) -> &[u32] {
        &self.pc_ind
    }
    fn spike_pc_indices(&self, c: ClusterId) -> &[u32] {
        &self.pc_rows[c.idx()]
    }
}

#[test]
fn mixed_shank_noise_keeps_excluded_spikes_in_the_original_bucket() {
    let host = SessionHost::new(Session::in_memory(Fixture::new(&[(
        PhyLabel::Noise,
        &[(100, 3), (200, 0), (300, 3), (400, 0), (500, 0)],
    )])));
    let mut cfg = config();
    cfg.shank_filter = Some(1);
    let cancel = AtomicBool::new(false);
    let plan =
        run_recluster_with_fn(&host.read(), &cfg, &cancel, |_, _, _| Ok(vec![0, -1, 0])).unwrap();
    assert_eq!(plan.snapshot.global_rows, [1, 3, 4]);
    cfg.shank_filter = Some(0);
    assert_eq!(
        select_pool_clusters(&host.read(), &cfg, &cancel)
            .unwrap()
            .global_rows,
        [0, 2]
    );
    let choice = ReclusterCommitChoice {
        accept_as_new: vec![0],
        residual_label: PhyLabel::Unsorted,
    };
    let result = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap();
    let session = host.read();
    assert_eq!(rows(&session, ClusterId(0)), [0, 2]);
    assert_eq!(session.label(ClusterId(0)), Some(PhyLabel::Noise));
    assert_eq!(rows(&session, result.new_clusters[0].1), [1, 4]);
    assert_eq!(rows(&session, result.residual_cluster.unwrap()), [3]);
    drop(session);
    host.apply(Actor::Human, CurationCommand::Undo).unwrap();
    assert_eq!(host.read().spike_clusters_global(), [ClusterId(0); 5]);
}

#[test]
fn repartitions_multiple_sources_without_changing_matching_good_units() {
    use PhyLabel::{Good, Mua, Noise, Unsorted};
    let host = SessionHost::new(Session::in_memory(Fixture::new(&[
        (Good, &[(100, 0), (1100, 0), (2100, 0), (3100, 0)]),
        (Good, &[(200, 3), (1200, 3), (2200, 3), (3200, 3)]),
        (Unsorted, &[(300, 0), (400, 1), (500, 2), (600, -1)]),
        (Unsorted, &[(1300, 0), (1400, 2), (1500, 1)]),
        (Noise, &[(2300, 0), (2400, 1), (2500, -1)]),
        (Noise, &[(3300, 2), (3400, 1), (3500, 0), (3600, 1)]),
        (Noise, &[(3700, 2), (3800, 2)]),
        (Noise, &[]),
        (Mua, &[(3900, 3)]),
    ])));
    let cancel = AtomicBool::new(false);
    let mut cfg = config();
    cfg.shank_filter = Some(1);
    let session = host.read();
    let snapshot = select_pool_clusters(&session, &cfg, &cancel).unwrap();
    assert_eq!(
        snapshot
            .source_clusters
            .iter()
            .map(|&(id, ..)| id.0)
            .collect::<Vec<_>>(),
        [2, 3, 4, 5, 6]
    );
    let features = extract_pool_features(&session, &snapshot, &cfg, &cancel).unwrap();
    assert_eq!(features.d, 16);
    assert!(features.channels.contains(&10));
    assert!(features.channels.iter().all(|&ch| ch >= 6));
    cfg.shank_filter = Some(0);
    assert!(select_pool_clusters(&session, &cfg, &cancel)
        .unwrap()
        .global_rows
        .is_empty());
    cfg.shank_filter = None;
    cfg.scope =
        ReclusterScope::Selected(vec![ClusterId(6), ClusterId(6), ClusterId(0), ClusterId(8)]);
    let selected = select_pool_clusters(&session, &cfg, &cancel).unwrap();
    assert_eq!(selected.global_rows, rows(&session, ClusterId(6)));
    cfg.scope = ReclusterScope::AllNoise;
    assert_eq!(
        select_pool_clusters(&session, &cfg, &cancel)
            .unwrap()
            .source_clusters
            .len(),
        3
    );
    cfg.scope = ReclusterScope::AllUnsorted;
    assert_eq!(
        select_pool_clusters(&session, &cfg, &cancel)
            .unwrap()
            .source_clusters
            .len(),
        2
    );
    cfg.scope = ReclusterScope::UnsortedAndNoise;
    cfg.method = ReclusterMethod::Hdbscan { min_samples: 3 };
    let labels = [0, 1, 2, -1, 0, 2, 1, 0, 1, -1, 2, 1, 0, 3, 2, 2];
    let plan = run_recluster_with_fn(&session, &cfg, &cancel, |f, _, _| {
        assert_eq!(f.features.len() / f.d, labels.len());
        Ok(labels.to_vec())
    })
    .unwrap();
    let CandidateKind::MatchesGood {
        target,
        waveform_corr,
        combined_isi_violation,
    } = plan.candidates[0].kind
    else {
        panic!("wanted a Good match, got {:?}", plan.candidates[0].kind);
    };
    assert_eq!(target, ClusterId(0));
    assert!(waveform_corr > 0.99);
    assert_eq!(combined_isi_violation, 0.0);
    assert_eq!(plan.candidates[1].kind, CandidateKind::NewUnit);
    assert_eq!(plan.candidates[2].kind, CandidateKind::NewUnit);
    assert_eq!(plan.candidates[3].kind, CandidateKind::ResidualNoise);
    let mut choice = ReclusterCommitChoice::for_pool(&plan.snapshot);
    assert_eq!(choice.residual_label, Noise);
    assert!(build_repartition_batch(&session, &plan, &choice)
        .unwrap()
        .is_none());
    choice.accept_as_new = vec![0, 1, 2];
    let CurationCommand::Batch { children } = build_repartition_batch(&session, &plan, &choice)
        .unwrap()
        .unwrap()
    else {
        panic!("expected a Batch");
    };
    assert!(children.iter().all(|cmd| matches!(
        cmd,
        CurationCommand::Split { .. }
            | CurationCommand::Merge { .. }
            | CurationCommand::Relabel { .. }
    )));
    assert!(!children.iter().any(|cmd| matches!(
        cmd,
        CurationCommand::Split {
            cluster: ClusterId(6),
            ..
        }
    )));
    let original = session.spike_clusters_global().to_vec();
    let original_labels = session.labels().to_vec();
    drop(session);

    let result = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap();
    let session = host.read();
    assert_eq!(session.history_len(), 1);
    assert_eq!(result.new_clusters.len(), 3);
    assert_eq!(session.spike_times(target).len(), 4);
    assert_eq!(session.label(target), Some(Good));
    let residual = result.residual_cluster.unwrap();
    assert_eq!(result.residual_spikes, 3);
    assert_eq!(session.label(residual), Some(Noise));
    assert_eq!(rows(&session, residual), plan.residual_global_rows);
    let mut expected = original.clone();
    for &(i, cluster) in &result.new_clusters {
        assert_eq!(session.label(cluster), Some(Unsorted));
        for &row in &plan.candidates[i].global_rows {
            expected[row as usize] = cluster;
        }
    }
    for &row in &plan.residual_global_rows {
        expected[row as usize] = residual;
    }
    assert_eq!(session.spike_clusters_global(), expected);
    let labels_after = session.labels().to_vec();
    drop(session);
    host.apply(Actor::Human, CurationCommand::Undo).unwrap();
    assert_eq!(host.read().spike_clusters_global(), original);
    assert_eq!(host.read().labels(), original_labels);
    host.apply(Actor::Human, CurationCommand::Redo).unwrap();
    assert_eq!(host.read().spike_clusters_global(), expected);
    assert_eq!(host.read().labels(), labels_after);
}

#[test]
fn whole_source_moves_without_splitting_and_stale_or_invalid_choices_are_atomic() {
    use PhyLabel::{Good, Noise};
    let host = SessionHost::new(Session::in_memory(Fixture::new(&[
        (Good, &[(100, 0), (1100, 0), (2100, 0)]),
        (Noise, &[(300, 0), (1300, 0), (2300, 0)]),
    ])));
    let cfg = config();
    let cancel = AtomicBool::new(false);
    let plan =
        run_recluster_with_fn(&host.read(), &cfg, &cancel, |_, _, _| Ok(vec![0; 3])).unwrap();
    let mut choice = ReclusterCommitChoice::for_pool(&plan.snapshot);
    assert!(apply_recluster_plan(&host, Actor::Human, &plan, &choice)
        .unwrap()
        .event
        .is_none());
    choice.accept_as_new.push(0);
    choice.accept_as_new.push(0);
    let err = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap_err();
    assert!(err.contains("more than one commit destination"));
    assert_eq!(host.read().history_len(), 0);
    choice.accept_as_new.pop();
    let result = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap();
    assert!(result.residual_cluster.is_none());
    assert_eq!(result.residual_spikes, 0);
    assert_eq!(host.read().n_clusters(), 2);
    assert_eq!(host.read().spike_times(ClusterId(0)).len(), 3);
    assert_eq!(host.read().label(ClusterId(1)), Some(PhyLabel::Unsorted));
    host.apply(Actor::Human, CurationCommand::Undo).unwrap();
    host.apply(
        Actor::Human,
        CurationCommand::Tag {
            cluster: ClusterId(0),
            tags: vec!["unrelated_edit".into()],
        },
    )
    .unwrap();
    let unchanged = host.read().spike_clusters_global().to_vec();
    let err = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap_err();
    assert_eq!(
        err,
        "Session changed since clustering started; please re-run"
    );
    assert_eq!(host.read().spike_clusters_global(), unchanged);
    assert_eq!(host.read().history_len(), 1);
}

#[test]
fn coincident_candidates_stay_distinct_even_if_they_match_the_same_good_unit() {
    let target = ClusterId(0);
    let coincident = &[(300, 0), (1300, 0), (2300, 0), (3300, 0)];
    let host = SessionHost::new(Session::in_memory(Fixture::new(&[
        (PhyLabel::Good, &[(100, 0), (1100, 0), (2100, 0), (3100, 0)]),
        (PhyLabel::Unsorted, coincident),
        (PhyLabel::Noise, coincident),
    ])));
    let session = host.read();
    let cfg = config();
    let cancel = AtomicBool::new(false);
    let snapshot = select_pool_clusters(&session, &cfg, &cancel).unwrap();
    let labels: Vec<_> = snapshot
        .global_rows
        .iter()
        .map(|&row| session.spike_clusters_global()[row as usize].0 as i32 - 1)
        .collect();
    let plan = run_recluster_with_fn(&session, &cfg, &cancel, |_, _, _| Ok(labels)).unwrap();
    assert_eq!(plan.candidates.len(), 2);
    let mut choice = ReclusterCommitChoice::for_pool(&plan.snapshot);
    for (i, candidate) in plan.candidates.iter().enumerate() {
        assert!(matches!(
            candidate.kind,
            CandidateKind::MatchesGood { target: id, combined_isi_violation: 0.0, .. }
                if id == target
        ));
        choice.accept_as_new.push(i);
    }
    let original = session.spike_clusters_global().to_vec();
    drop(session);

    let result = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap();
    assert_eq!(result.new_clusters.len(), 2);
    assert_eq!(host.read().spike_clusters_global(), original);
    assert_eq!(host.read().history_len(), 1);
}

#[test]
fn refractory_settings_change_rejects_preview_under_the_apply_lock() {
    let host = SessionHost::new(Session::in_memory(Fixture::new(&[(
        PhyLabel::Unsorted,
        &[(300, 0), (1300, 0), (2300, 0)],
    )])));
    let cfg = ReclusterConfig {
        method: ReclusterMethod::KMeans { k: Some(1) },
        ..config()
    };
    let plan = run_recluster(&host.read(), &cfg, &AtomicBool::new(false)).unwrap();
    assert_eq!(plan.candidates.len(), 1);
    let mut choice = ReclusterCommitChoice::for_pool(&plan.snapshot);
    choice.accept_as_new.push(0);
    {
        let mut session = host.write();
        let mut params = *session.refractory();
        params.fixed_ms = 2.0;
        session.set_refractory(params).unwrap();
        assert_eq!(session.version(), plan.snapshot.session_version);
        assert_ne!(session.metrics_version(), plan.snapshot.metrics_version);
    }
    let err = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap_err();
    assert_eq!(
        err,
        "Session changed since clustering started; please re-run"
    );
    assert_eq!(host.read().history_len(), 0);
    assert_eq!(host.read().label(ClusterId(0)), Some(PhyLabel::Unsorted));
}

#[test]
fn high_waveform_correlation_does_not_override_refractory_conflicts() {
    let session = Session::in_memory(Fixture::new(&[
        (PhyLabel::Good, &[(100, 0), (1100, 0), (2100, 0)]),
        (PhyLabel::Unsorted, &[(112, 0), (1112, 0), (2112, 0)]),
    ]));
    let mut cfg = config();
    // Even a permissive combined contamination threshold won't waive a
    // systematic near-coincidence in the cross-correlogram.
    cfg.max_contamination_for_unit = 1.0;
    let cancel = AtomicBool::new(false);
    let plan = run_recluster_with_fn(&session, &cfg, &cancel, |_, _, _| Ok(vec![0; 3])).unwrap();
    assert_eq!(plan.candidates[0].kind, CandidateKind::NewUnit);
}

#[test]
fn continuous_pca_caps_channels_and_keeps_boundary_spikes_in_residual() {
    let host = SessionHost::new(Session::in_memory(Fixture::new(&[(
        PhyLabel::Unsorted,
        &[(1, -1), (100, 0), (200, 0), (300, 0), (3999, -1)],
    )])));
    let mut cfg = config();
    cfg.basis = FeatureBasisChoice::LocalWaveformPca {
        n_pcs_per_channel: 2,
    };
    cfg.method = ReclusterMethod::KMeans { k: Some(1) };
    let cancel = AtomicBool::new(false);
    let session = host.read();
    let snapshot = select_pool_clusters(&session, &cfg, &cancel).unwrap();
    let features = extract_pool_features(&session, &snapshot, &cfg, &cancel).unwrap();
    assert_eq!(features.channels.len(), 8);
    assert_eq!(features.channels[0], 10);
    assert_eq!(features.missing_feature_rows, [0, 4]);
    assert_eq!(features.features.len(), 3 * 16);
    assert!(features.features.iter().all(|v| v.is_finite()));
    let plan = run_recluster(&session, &cfg, &cancel).unwrap();
    assert_eq!(plan.candidates[0].kind, CandidateKind::NewUnit);
    assert_eq!(plan.candidates[0].peak_to_peak, Some(31.0));
    assert_eq!(plan.candidates[0].peak_to_peak_uv, None);
    assert_eq!(plan.residual_global_rows, [0, 4]);
    assert_eq!(plan.missing_feature_count, 2);
    drop(session);
    let choice = ReclusterCommitChoice {
        accept_as_new: vec![0],
        residual_label: PhyLabel::Noise,
    };
    let result = apply_recluster_plan(&host, Actor::Human, &plan, &choice).unwrap();
    let session = host.read();
    assert_eq!(rows(&session, result.new_clusters[0].1), [1, 2, 3]);
    let residual = result.residual_cluster.unwrap();
    assert_eq!(session.label(residual), Some(PhyLabel::Noise));
    assert_eq!(rows(&session, residual), [0, 4]);
}

#[test]
fn seeded_pcs_align_physical_channels_and_keep_missing_rows_residual() {
    let mut provider = Fixture::new(&[
        (PhyLabel::Unsorted, &[(100, 0), (300, 0), (500, 0)]),
        (PhyLabel::Noise, &[(200, 0), (400, 0), (600, 0)]),
    ]);
    provider.templates = vec![vec![0; 3], vec![1; 3]];
    provider.pc_rows = vec![vec![0, 2, 4], vec![1, 3, 5]];
    provider.pc_ind = vec![8, 10, 10, 9];
    provider.pcs = vec![
        90.,
        1.,
        90.,
        11.,
        2.,
        90.,
        12.,
        90.,
        90.,
        f32::NAN,
        90.,
        13.,
        4.,
        90.,
        14.,
        90.,
        90.,
        5.,
        90.,
        15.,
        6.,
        90.,
        16.,
        90.,
    ];
    let mut session = Session::in_memory(provider);
    session.seed_templates();
    session.seed_pc_features();
    let mut cfg = config();
    cfg.basis = FeatureBasisChoice::SeededPcs { max_pcs: 2 };
    cfg.method = ReclusterMethod::IsoSplit {
        isocut_threshold: 1.0,
    };
    let cancel = AtomicBool::new(false);
    let plan = run_recluster_with_fn(&session, &cfg, &cancel, |features, _, _| {
        assert_eq!(features.channels, [10]);
        assert_eq!(features.d, 2);
        assert_eq!(
            features.features,
            [1., 11., 2., 12., 4., 14., 5., 15., 6., 16.]
        );
        assert_eq!(features.missing_feature_rows, [2]);
        Ok(vec![9, -1, 9, 9, 9])
    })
    .unwrap();
    assert_eq!(plan.missing_feature_count, 1);
    assert_eq!(plan.residual_global_rows, [1, 2]);
    assert_eq!(plan.candidates[0].global_rows, [0, 3, 4, 5]);
    let plan = run_recluster(&session, &cfg, &cancel).unwrap();
    assert_eq!(plan.residual_global_rows, [2]);
    assert_eq!(plan.candidates[0].global_rows, [0, 1, 3, 4, 5]);
    let err = run_recluster_with_fn(&session, &cfg, &cancel, |_, _, _| Ok(vec![0])).unwrap_err();
    assert!(err.contains("valid labels"));
    let err = run_recluster_with_fn(&session, &cfg, &cancel, |_, _, cancel| {
        cancel.store(true, Ordering::Relaxed);
        Ok(vec![0; 5])
    })
    .unwrap_err();
    assert_eq!(err, "Re-clustering cancelled");
}
