use std::path::PathBuf;

use clap::{error::ErrorKind, Parser};
use serde_json::Value;
use sorrel_data::PhyLabelOp;
use sorrel_io::{
    ChannelId, RawFile, SampleIndex, TraceDtype, TraceSamples, TraceSlice, UnitAnnotation,
};

use super::*;
use crate::{Cli, Cmd};

const DONOR: ClusterId = ClusterId(0);
const DEST: ClusterId = ClusterId(1);
const N_CHANNELS: usize = 9;
const N_FRAMES: usize = 12_000;

fn parse(flags: &[&str]) -> Result<Cli, clap::Error> {
    Cli::try_parse_from(
        ["sorrel", "rehome", "DATA_DIR"]
            .into_iter()
            .chain(flags.iter().copied()),
    )
}

fn args(flags: &[&str]) -> RehomeArgs {
    let cli = parse(&[&["--cluster", "0"][..], flags].concat()).unwrap();
    let Some(Cmd::Rehome { open, args }) = cli.cmd else {
        panic!("expected rehome");
    };
    assert_eq!(open.root(), Path::new("DATA_DIR"));
    args
}

#[test]
fn parses_overrides_and_requires_the_donor_and_apply_for_save() {
    let dry = args(&[]);
    assert!(dry.read_only());
    assert_eq!(dry.cluster, DONOR);
    assert_eq!(
        dry.config().shortlist_radius_um,
        RehomeConfig::default().shortlist_radius_um
    );
    let configured = args(&[
        "--radius-um",
        "80",
        "--drift-radius-um",
        "200",
        "--max-candidates",
        "6",
        "--include-noise",
        "--override-notmerge",
        "--json",
        "--apply",
        "--save",
    ]);
    assert!(!configured.read_only());
    assert!(configured.json && configured.apply && configured.save);
    let config = configured.config();
    assert_eq!(config.shortlist_radius_um, 80.0);
    assert_eq!(config.drift_radius_um, 200.0);
    assert_eq!(config.max_candidates, 6);
    assert!(config.include_noise && config.allow_notmerge_override);
    assert_eq!(
        parse(&[]).unwrap_err().kind(),
        ErrorKind::MissingRequiredArgument
    );
    assert_eq!(
        parse(&["--cluster", "0", "--save"]).unwrap_err().kind(),
        ErrorKind::MissingRequiredArgument
    );
    assert_eq!(
        parse(&["--cluster", "bad"]).unwrap_err().kind(),
        ErrorKind::ValueValidation
    );
}

#[test]
fn partial_rehome_dry_run_and_apply_keep_only_the_nonmatching_spikes() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path().into());
    let host = fixture(true, false, true);
    let mut out = Vec::new();
    args(&[]).run(&host, &ctx, &mut out).unwrap();
    let text = std::str::from_utf8(&out).unwrap();
    assert!(text.contains("Donor 0: 24 spikes (dry run)"));
    assert!(text.contains("Direct parents (provenance only): 1"));
    assert!(text.contains("Verdict: PartialMatch"));
    assert!(text.contains("\t1\tdirect parent\t-\t12/24\t"));
    assert!(text.contains("\t0/12\t0\t"));
    assert_eq!(host.read().spike_times(DONOR).len(), 24);
    assert_eq!(host.read().spike_times(DEST).len(), 32);
    assert!(!dir.path().join("spike_clusters.npy").exists());

    out.clear();
    args(&["--apply"]).run(&host, &ctx, &mut out).unwrap();
    assert!(std::str::from_utf8(&out).unwrap().contains(
        "Applied PartialSplitMerge (temporary child 2): moved 12 to cluster 1; 12 remain in donor"
    ));
    let session = host.read();
    assert!(session
        .spike_times(DONOR)
        .iter()
        .copied()
        .eq(times(1_065, 150, 12)));
    assert_eq!(session.spike_times(DEST).len(), 44);
    assert!(!dir.path().join("spike_clusters.npy").exists());
}

#[test]
fn veto_refuses_apply_and_override_can_save_a_whole_merge_as_json() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path().into());
    let host = fixture(false, true, true);
    let mut out = Vec::new();
    args(&["--json"]).run(&host, &ctx, &mut out).unwrap();
    let doc: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(doc["verdict"], "not_merge_veto");
    assert!(doc["error"].is_null());

    out.clear();
    let err = args(&["--apply", "--save", "--json"])
        .run(&host, &ctx, &mut out)
        .unwrap_err();
    assert!(err.to_string().contains("NotMergeVeto"));
    let doc: Value = serde_json::from_slice(&out).unwrap();
    assert!(doc["commit"].is_null());
    assert!(doc["error"].as_str().unwrap().contains("NotMergeVeto"));
    assert_eq!(host.read().spike_times(DONOR).len(), 12);
    assert!(!dir.path().join("spike_clusters.npy").exists());

    out.clear();
    args(&["--apply", "--save", "--json", "--override-notmerge"])
        .run(&host, &ctx, &mut out)
        .unwrap();
    let doc: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(doc["verdict"], "whole_match");
    assert_eq!(
        doc["commit"],
        serde_json::json!({
            "kind": "whole_merge", "destination": 1, "moved_count": 12, "remainder_count": 0,
        })
    );
    assert_eq!(doc["rows"].as_array().unwrap().len(), 12);
    assert_eq!(doc["rows"][0]["assignment"]["assigned"], DEST.0);
    assert!(doc["rows"][0]["fits"][0]["waveform"]["distance"].is_number());
    assert!(host.read().spike_times(DONOR).is_empty());
    let assignments = sorrel_io::npy::read_1d_u32(&dir.path().join("spike_clusters.npy")).unwrap();
    assert_eq!(assignments, vec![DEST.0; 44]);
}

#[test]
fn waveform_unavailability_is_a_successful_dry_run_but_refuses_apply() {
    let ctx = context(PathBuf::new());
    let host = fixture(false, false, false);
    let mut out = Vec::new();
    args(&[]).run(&host, &ctx, &mut out).unwrap();
    let text = std::str::from_utf8(&out).unwrap();
    assert!(text.contains("Waveform evidence: Unavailable (no continuous trace"));
    assert!(text.contains("Verdict: InsufficientEvidence"));
    assert!(text.contains("Warnings:\n  WaveformUnavailable"));
    let err = args(&["--apply"])
        .run(&host, &ctx, std::io::sink())
        .unwrap_err();
    assert!(err.to_string().contains("InsufficientEvidence"));
    assert_eq!(host.read().spike_times(DONOR).len(), 12);
}

fn context(save_dir: PathBuf) -> OpenCtx<Fixture> {
    OpenCtx {
        save_dir,
        remote: false,
        reseal_on_save: false,
        positions: Vec::new(),
        shanks: Vec::new(),
        metrics: Default::default(),
        nwb_start_time: 0.0,
        depth_source: None,
    }
}

fn times(start: u64, step: u64, count: u64) -> impl Iterator<Item = SampleIndex> {
    (0..count).map(move |i| SampleIndex(start + i * step))
}

fn fixture(partial: bool, veto: bool, has_trace: bool) -> SessionHost<Fixture> {
    let matching = || times(1_031, 150, 12);
    let nonmatching = || times(1_065, 150, if partial { 12 } else { 0 });
    let destination = || times(1_081, 75, 32);
    let mut donor: Vec<_> = matching().chain(nonmatching()).collect();
    donor.sort_unstable();
    let mut trace = Vec::new();
    if has_trace {
        let mut rng = 9343583_u32;
        trace = (0..N_FRAMES)
            .flat_map(|t| {
                let common = ((t % 11) as f32 - 5.0) * 0.2;
                [(); N_CHANNELS].map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    common + ((rng >> 24) as f32 - 127.5) * 0.0007
                })
            })
            .collect();
        for (train, shape, second) in [
            (
                matching().chain(destination()).collect::<Vec<_>>(),
                [0.0, -0.5, -1.0, 0.35, 0.2],
                1,
            ),
            (nonmatching().collect(), [0.0, 0.5, 0.1, -1.0, 0.4], 3),
        ] {
            for t in train {
                for (i, sample) in shape.into_iter().enumerate() {
                    let frame = (t.idx() + i - 2) * N_CHANNELS;
                    trace[frame + 5] += 5.0 * sample;
                    trace[frame + second] += 5.0 * sample * 0.45;
                }
            }
        }
    }
    SessionHost::new(Session::in_memory(Fixture {
        times: [donor, destination().collect()],
        trace,
        veto,
    }))
}

struct Fixture {
    times: [Vec<SampleIndex>; 2],
    trace: Vec<f32>,
    veto: bool,
}

impl DataProvider for Fixture {
    type Label = PhyLabel;

    fn sample_rate(&self) -> f32 {
        10_000.0
    }

    fn n_channels(&self) -> u32 {
        N_CHANNELS as u32
    }

    fn n_samples(&self) -> SampleIndex {
        SampleIndex((self.trace.len() / N_CHANNELS) as u64)
    }

    fn n_clusters(&self) -> u32 {
        2
    }

    fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
        self.times.get(cluster.idx()).map_or(&[], Vec::as_slice)
    }
    fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
        let offset = start.idx() * N_CHANNELS;
        TraceSlice {
            start,
            n_channels: self.n_channels(),
            samples: TraceSamples::F32(&self.trace[offset..offset + len as usize * N_CHANNELS]),
        }
    }
    fn raw_file(&self) -> Option<RawFile> {
        self.has_trace().then(|| RawFile {
            path: PathBuf::new(),
            dtype: TraceDtype::F32,
            offset: 0,
            hp_filtered: true,
        })
    }

    fn initial_labels(&self) -> Vec<PhyLabel> {
        vec![PhyLabel::Good; 2]
    }

    fn initial_tags(&self) -> Vec<Vec<String>> {
        if self.veto {
            vec![vec![], vec!["notmerge:0".into()]]
        } else {
            Vec::new()
        }
    }
    fn initial_annotations(&self) -> Vec<UnitAnnotation> {
        vec![UnitAnnotation {
            parents: vec![DEST],
            ..UnitAnnotation::default()
        }]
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
        ]
    }

    fn channel_shanks(&self) -> &[u32] {
        &[0, 0, 0, 0, 0, 0, 0, 1, 1]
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
        ]
    }
}

impl ApplyPhyLabel for Fixture {
    fn label_from_op(op: PhyLabelOp) -> PhyLabel {
        sorrel_io::KilosortProvider::label_from_op(op)
    }
}
