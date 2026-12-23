//! Synthetic phy directory: 4 channels, 2 good units, 10 s at 30 kHz of
//! Gaussian noise plus known templates; 25 of unit 0's 100 spikes are left
//! out of `spike_times.npy` but present in the `.dat`.

use super::*;
use clap::Parser;
use sorrel_data::Journal;
use sorrel_io::kilosort::{KilosortOpenParams, KilosortProvider};
use sorrel_io::npy;
use std::path::Path;

const N: usize = 300_000;
const NC: usize = 4;
const SIGMA: f32 = 10.0;

struct Xs(u64);
impl Xs {
    fn u(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn gauss(&mut self) -> f32 {
        (-2.0 * self.u().ln()).sqrt() * (std::f32::consts::TAU * self.u()).cos()
    }
}

fn shape(k: usize) -> f32 {
    let x = (k as f32 - PRE as f32) / 3.0;
    -(-x * x / 2.0).exp() + 0.35 * (-(x - 2.5).powi(2) / 2.0).exp()
}

fn write_u32_2d(path: &Path, rows: usize, cols: usize, data: &[u32]) {
    let dict = format!("{{'descr': '<u4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let mut header = dict.into_bytes();
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(b' ');
    }
    header.push(b'\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header);
    out.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(path, out).unwrap();
}

/// Returns the omitted unit-0 spike times.
fn write_fixture(root: &Path) -> Vec<u64> {
    write_fixture_ext(root, false, false)
}

/// `merged`: a third `mua` cluster 2 of 30 unit-0-shaped spikes spread over
/// three templates (no template reaches `MIN_SPIKES`, so it cannot be
/// trained). `empty0`: unit 0 is relabelled cluster 2, leaving cluster 0
/// empty, and template features are written.
fn write_fixture_ext(root: &Path, merged: bool, empty0: bool) -> Vec<u64> {
    write_fixture_all(root, merged, empty0, true)
}

/// `omit`: every fourth unit-0 spike is left out of the phy files.
fn write_fixture_all(root: &Path, merged: bool, empty0: bool, omit: bool) -> Vec<u64> {
    let mut r = Xs(0x1234_5678_9abc_def1);
    // Unit weights per channel and peak amplitude. Both units span every
    // channel (the channel-shift null only breaks spikes that need several
    // channels to line up) with sign patterns whose median is ~0, so the
    // 4-channel median reference leaves the waveform alone.
    let w: [[f32; NC]; 3] = [
        [1.0, 0.7, -0.7, -1.0],
        [1.0, -1.0, 0.7, -0.7],
        [1.0, 0.7, -0.7, -1.0],
    ];
    let amp = [40.0f32, 25.0, 40.0];
    let mut raw: Vec<f32> = (0..N * NC).map(|_| SIGMA * r.gauss()).collect();
    // (time, unit, scale), >= 150 samples apart.
    let mut spikes: Vec<(u64, usize, f32)> = vec![];
    let counts = [(0usize, 100usize), (1, 80), (2, 30)];
    for (u, n) in counts.into_iter().take(if merged { 3 } else { 2 }) {
        while spikes.iter().filter(|s| s.1 == u).count() < n {
            let t = 200 + (r.u() * (N - 400) as f32) as u64;
            if spikes.iter().all(|s| s.0.abs_diff(t) > 150) {
                spikes.push((t, u, 0.8 + 0.4 * r.u()));
            }
        }
    }
    spikes.sort_by_key(|s| s.0);
    for &(t, u, sc) in &spikes {
        for k in 0..NT {
            for ch in 0..NC {
                raw[(t as usize - PRE + k) * NC + ch] += sc * amp[u] * w[u][ch] * shape(k);
            }
        }
    }
    let bytes: Vec<u8> = raw
        .iter()
        .flat_map(|v| (v.round() as i16).to_le_bytes())
        .collect();
    std::fs::write(root.join("recording.dat"), bytes).unwrap();

    let mut omitted = vec![];
    let mut seen0 = 0;
    let kept: Vec<(u64, usize, f32)> = spikes
        .into_iter()
        .filter(|&(t, u, _)| {
            if u == 0 {
                seen0 += 1;
                if omit && seen0 % 4 == 0 {
                    omitted.push(t);
                    return false;
                }
            }
            true
        })
        .collect();
    let n = kept.len();
    let times: Vec<u64> = kept.iter().map(|s| s.0).collect();
    let tpl: Vec<u32> = kept
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if s.1 == 2 {
                2 + (i % 3) as u32
            } else {
                s.1 as u32
            }
        })
        .collect();
    let cl: Vec<u32> = kept
        .iter()
        .map(|s| if empty0 && s.1 == 0 { 2 } else { s.1 as u32 })
        .collect();
    npy::write_1d_u64_atomic(&root.join("spike_times.npy"), &times).unwrap();
    npy::write_1d_u32_atomic(&root.join("spike_clusters.npy"), &cl).unwrap();
    npy::write_1d_u32_atomic(&root.join("spike_templates.npy"), &tpl).unwrap();
    if empty0 {
        let tf: Vec<f32> = (0..n * 2).map(|i| i as f32).collect();
        npy::write_f32_atomic(&root.join("template_features.npy"), &[n, 2], &tf).unwrap();
        write_u32_2d(
            &root.join("template_feature_ind.npy"),
            3,
            2,
            &[0, 1, 1, 0, 0, 1],
        );
    }
    let amps: Vec<f32> = kept.iter().map(|s| s.2 * amp[s.1]).collect();
    npy::write_f32_atomic(&root.join("amplitudes.npy"), &[n], &amps).unwrap();
    // 2 PCs x 4 channels, linear in the spike scale plus a little noise.
    let pcs: Vec<f32> = kept
        .iter()
        .flat_map(|&(_, u, sc)| {
            let mut v = vec![];
            for p in 0..2 {
                for wc in w[u] {
                    v.push(sc * wc * (10.0 - 4.0 * p as f32) + 0.02 * r.gauss());
                }
            }
            v
        })
        .collect();
    npy::write_f32_atomic(&root.join("pc_features.npy"), &[n, 2, NC], &pcs).unwrap();
    let n_t = if merged { 5 } else { 2 };
    let ind: Vec<u32> = (0..n_t).flat_map(|_| 0..NC as u32).collect();
    write_u32_2d(&root.join("pc_feature_ind.npy"), n_t, NC, &ind);
    std::fs::write(
        root.join("params.py"),
        format!(
            "dat_path = 'recording.dat'\nn_channels_dat = {NC}\ndtype = 'int16'\n\
             offset = 0\nsample_rate = 30000.0\nhp_filtered = False\n"
        ),
    )
    .unwrap();
    std::fs::write(
        root.join("cluster_group.tsv"),
        if merged {
            "cluster_id\tgroup\n0\tgood\n1\tgood\n2\tmua\n"
        } else {
            "cluster_id\tgroup\n0\tgood\n1\tgood\n"
        },
    )
    .unwrap();
    omitted
}

fn open(root: &Path) -> Session<KilosortProvider> {
    let provider = KilosortProvider::open(root, KilosortOpenParams::default()).unwrap();
    let journal =
        Journal::open_or_create(&root.join("sorrel.journal"), 0, provider.n_clusters()).unwrap();
    let mut s = Session::new(provider, journal);
    s.seed_amplitudes();
    s.seed_templates();
    s.seed_pc_features();
    s.seed_template_waveforms();
    s.replay_journal().unwrap();
    s
}

fn args(extra: &[&str]) -> RescueArgs {
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: RescueArgs,
    }
    W::parse_from(std::iter::once("t").chain(extra.iter().copied())).a
}

fn found(out: &Outcome, unit: u32, t: u64) -> bool {
    out.added_times
        .iter()
        .any(|(u, ts)| *u == unit && ts.iter().any(|x| x.abs_diff(t) <= 15))
}

#[test]
fn dry_run_recovers_omitted_spikes_within_the_fdr() {
    let dir = tempfile::tempdir().unwrap();
    let omitted = write_fixture(dir.path());
    let s = open(dir.path());
    let t0 = std::time::Instant::now();
    let out = run(&s, &args(&["--cpu"]), &[]).unwrap();
    eprintln!("cpu rescue: {:?}", t0.elapsed());
    for u in &out.units {
        eprintln!(
            "unit {} added {} theta {:?} fp {} isi {}->{} r2 {} {}",
            u.id, u.added, u.theta, u.false_positives, u.isi_before, u.isi_after, u.min_r2, u.note
        );
    }
    let hit = omitted.iter().filter(|&&t| found(&out, 0, t)).count();
    assert!(
        hit * 5 >= omitted.len() * 4,
        "recovered {hit}/{}",
        omitted.len()
    );
    let fp: f32 = out.units.iter().map(|u| u.false_positives).sum();
    assert!(
        fp <= 0.05 * out.added as f32 + 2.0,
        "fp {fp} of {}",
        out.added
    );
    assert!(out.cmd.is_none());
    // The scale feature is noisy for the low-SNR unit 1; only unit 0 must predict well.
    let r2 = out.units.iter().find(|u| u.id == 0).unwrap().min_r2;
    assert!(r2 > 0.5, "unit 0 min R2 {r2}");
    // The GPU path (CPU reference when no adapter exists) agrees.
    let t0 = std::time::Instant::now();
    let gpu = run(&s, &args(&[]), &[]).unwrap();
    eprintln!("gpu rescue: {:?}", t0.elapsed());
    assert!(
        gpu.added.abs_diff(out.added) <= 2,
        "{} vs {}",
        gpu.added,
        out.added
    );
}

#[test]
fn json_challenges_the_shifted_threshold_with_both_alternative_nulls() {
    let dir = tempfile::tempdir().unwrap();
    let omitted = write_fixture(dir.path());
    // Include strong inverted events in the uninjected residual. They should
    // challenge the shifted budget, not become accepted real spikes.
    let path = dir.path().join("recording.dat");
    let mut raw = std::fs::read(&path).unwrap();
    for &t in &omitted[..5] {
        let start = (t as usize - PRE) * NC * 2;
        for bytes in raw[start..start + NT * NC * 2].as_chunks_mut::<2>().0 {
            let v = i16::from_le_bytes(*bytes);
            *bytes = (-v * 3 / 2).to_le_bytes();
        }
    }
    std::fs::write(path, raw).unwrap();
    let s = open(dir.path());
    let a = args(&["--cpu", "--json", "--units", "0", "--block-seconds", "5"]);
    let out = run(&s, &a, &[]).unwrap();
    let mut bytes = vec![];
    a.write_report(&out, &mut bytes).unwrap();
    let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let unit = &doc["units"][0];
    let d = &unit["null_diagnostic"];
    assert!(d.is_object(), "{doc}");
    assert_eq!(d["threshold"], unit["theta"]);
    for key in [
        "threshold",
        "ks_shifted_vs_reversed",
        "ks_shifted_vs_flipped",
        "fdr_shifted",
        "fdr_reversed",
        "fdr_flipped",
    ] {
        assert!(d[key].as_f64().is_some_and(f64::is_finite), "{key}: {d}");
    }
    assert!(d["fdr_shifted"].as_f64().unwrap() <= f64::from(a.q));
    assert!(d["fdr_flipped"].as_f64().unwrap() > f64::from(a.q));
    assert_eq!(d["calibration_failed"], true);
    assert!(out.added > 0);
}

#[test]
fn hybrid_injection_reports_high_recall() {
    let dir = tempfile::tempdir().unwrap();
    write_fixture(dir.path());
    let s = open(dir.path());
    let out = run(
        &s,
        &args(&["--cpu", "--hybrid-frac", "0.1", "--apply"]),
        &[],
    )
    .unwrap();
    assert!(out.cmd.is_none(), "hybrid runs are dry");
    let (rec, n) = out
        .units
        .iter()
        .find(|u| u.id == 0)
        .unwrap()
        .recall
        .unwrap();
    assert!(n >= 5);
    assert!(rec[0] >= 0.9, "recall {rec:?}");
}

#[test]
fn apply_journals_one_batch_and_adds_the_spikes() {
    let dir = tempfile::tempdir().unwrap();
    write_fixture(dir.path());
    let mut s = open(dir.path());
    let before = s.cluster_index().n_spikes();
    let out = run(&s, &args(&["--cpu", "--apply"]), &[]).unwrap();
    assert!(out.added > 0);
    s.dispatch(out.cmd.unwrap()).unwrap();
    assert_eq!(s.history_len(), 1);
    assert_eq!(s.cluster_index().n_spikes(), before + out.added);
    assert!(s
        .tags(ClusterId::new(0))
        .iter()
        .any(|t| t == "review:rescue"));
    // A second pass finds (almost) nothing new: the additions are accepted spikes now.
    let again = run(&s, &args(&["--cpu"]), &[]).unwrap();
    assert!(again.added <= 3, "{} new spikes on rerun", again.added);
}

fn try_args(extra: &[&str]) -> Result<RescueArgs, clap::Error> {
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: RescueArgs,
    }
    W::try_parse_from(std::iter::once("t").chain(extra.iter().copied())).map(|w| w.a)
}

#[test]
fn q_must_be_a_proper_fdr() {
    for bad in ["0", "1", "1.5", "-0.1", "nan", "inf"] {
        assert!(try_args(&["--q", bad]).is_err(), "--q {bad} accepted");
    }
    assert_eq!(try_args(&["--q", "0.1"]).unwrap().q, 0.1);
}

#[test]
fn untrainable_competitor_is_reported_and_its_spikes_are_not_added() {
    let dir = tempfile::tempdir().unwrap();
    write_fixture_ext(dir.path(), true, false);
    let s = open(dir.path());
    let out = run(&s, &args(&["--cpu"]), &[]).unwrap();
    assert_eq!(out.unmodelled, vec![2]);
    // Cluster 2's spikes look like unit 0's; none may be added to anyone.
    let refr = s.refractory().fixed_samples(s.provider.sample_rate());
    for t2 in s.spike_times(ClusterId::new(2)) {
        for (u, ts) in &out.added_times {
            assert!(
                ts.iter().all(|t| t.abs_diff(t2.0) >= refr),
                "unit {u} gained a spike at cluster 2's {}",
                t2.0
            );
        }
    }
}

#[test]
fn template_feature_width_does_not_depend_on_cluster_0() {
    let dir = tempfile::tempdir().unwrap();
    write_fixture_ext(dir.path(), false, true);
    let s = open(dir.path());
    assert!(s.cluster_index().has_template_features());
    assert!(s.spike_times(ClusterId::new(0)).is_empty());
    assert!(groups_of(&s)
        .iter()
        .any(|(k, w)| matches!(k, Kind::Tf) && *w == 2));
}

#[test]
fn injections_avoid_all_existing_spikes_and_each_other() {
    let gap = 60;
    // A spike every 200 samples leaves [t+gap, t+200-gap) = 80-sample slots.
    // (At a 100-sample period nothing fits, which is what the first draft hit.)
    let existing: Vec<u64> = (0..500).map(|i| 1000 + 200 * i).collect();
    let mut chosen = vec![];
    let mut rng = Rng::new(7);
    let a = place_injections(200, (1000, 100_000), gap, &existing, &mut chosen, &mut rng);
    let b = place_injections(200, (1000, 100_000), gap, &existing, &mut chosen, &mut rng);
    assert!(!a.is_empty() && !b.is_empty());
    let mut ws: Vec<u64> = a.iter().chain(&b).copied().collect();
    for &w in &ws {
        let t = w + PRE as u64;
        assert!(
            existing.iter().all(|&e| e.abs_diff(t) >= gap),
            "{w} near a spike"
        );
    }
    ws.sort_unstable();
    assert!(
        ws.windows(2).all(|p| p[1] - p[0] >= gap),
        "injections overlap"
    );
}

#[test]
fn hybrid_injections_stay_out_of_the_null_passes() {
    let dir = tempfile::tempdir().unwrap();
    // Nothing unlisted either, so only the injections could reach the null.
    write_fixture_all(dir.path(), false, false, false);
    let s = open(dir.path());
    // One channel per unit: the channel shift cannot break an injected waveform,
    // so injections left in the null buffer would be counted as false positives.
    let out = run(
        &s,
        &args(&[
            "--cpu",
            "--hybrid-frac",
            "0.2",
            "--margin",
            "0",
            "--channels-per-unit",
            "1",
        ]),
        &[],
    )
    .unwrap();
    let r = out.units.iter().find(|u| u.id == 0).unwrap();
    let (rec, n) = r.recall.unwrap();
    assert!(n >= 5);
    // Without the fix no threshold meets q and nothing is recovered; the
    // weakest injections stay below detection on a single channel.
    assert!(
        r.note.is_empty() && rec[0] >= 0.4 && rec[3] >= 0.9,
        "recall {rec:?}, note {:?}",
        r.note
    );
}

#[test]
fn only_primary_template_spikes_are_modelled() {
    let dir = tempfile::tempdir().unwrap();
    write_fixture(dir.path());
    // Give every fifth spike of cluster 0 the other template.
    let p = dir.path().join("spike_templates.npy");
    let cl = npy::read_1d_u32(&dir.path().join("spike_clusters.npy")).unwrap();
    let mut tpl = npy::read_1d_u32(&p).unwrap();
    let mut k = 0;
    for (t, &c) in tpl.iter_mut().zip(&cl) {
        if c == 0 {
            k += 1;
            if k % 5 == 0 {
                *t = 1;
            }
        }
    }
    npy::write_1d_u32_atomic(&p, &tpl).unwrap();
    let s = open(dir.path());
    let cfg = TracePreproc::HpAndCmr(TracePreproc::HP_DEFAULT_HZ);
    let cx = build_ctx(&s, cfg, &[], NC, 100_000, &mut Rng::new(3)).unwrap();
    let u = train(&s, &cx, ClusterId::new(0), true, &groups_of(&s)).unwrap();
    assert_eq!(u.primary, 0);
    let other = u.fit.iter().filter(|f| !**f).count();
    assert_eq!(u.fit.len(), u.times.len());
    assert!(other >= 10, "{other} spikes on the secondary template");
    let swapped = tpl.iter().zip(&cl).filter(|&(&t, &c)| c == 0 && t == 1);
    assert_eq!(other, swapped.count());
}

#[test]
fn noise_windows_only_need_to_be_clean_on_the_units_channels() {
    // Template 0 reaches channels 0-1, template 1 reaches channel 3.
    let foot = vec![
        vec![true, true, false, false],
        vec![false, false, false, true],
    ];
    assert!(!window_hits(&foot, &[1, 1, 1], &[0, 1]));
    assert!(window_hits(&foot, &[1, 0], &[0, 1]));
    assert!(window_hits(&foot, &[1], &[2, 3]));
    assert!(!window_hits(&foot, &[], &[0]));
    // Unknown footprints stay conservative.
    assert!(window_hits(&[], &[0], &[0]));
    assert!(window_hits(&[vec![]], &[0], &[0]));
}

#[test]
fn direct_pc_projection_activates_with_wpca_and_falls_back_to_ridge_without() {
    // Without wPCA.npy / pc_basis.npy, rescue falls back cleanly to ridge regression.
    let dir_ridge = tempfile::tempdir().unwrap();
    write_fixture(dir_ridge.path());
    let s_ridge = open(dir_ridge.path());
    let out_ridge = run(&s_ridge, &args(&["--cpu"]), &[]).unwrap();
    let u0_ridge = out_ridge.units.iter().find(|u| u.id == 0).unwrap();
    assert_eq!(u0_ridge.pc_calibration, "ridge_fallback");
    assert!(u0_ridge.mean_pc_residual_fraction.is_none());

    // With wPCA.npy + whitening_mat.npy matching the preprocessed snippets,
    // direct PC-subspace projection activates and writes exact projected PCs.
    let dir = tempfile::tempdir().unwrap();
    write_fixture(dir.path());
    // Construct 2 orthonormal temporal PCs of length NT = 61: normalized shape and derivative.
    let mut pc0: Vec<f32> = (0..NT).map(shape).collect();
    let m0 = pc0.iter().sum::<f32>() / NT as f32;
    pc0.iter_mut().for_each(|v| *v -= m0);
    let n0 = dot(&pc0, &pc0).sqrt();
    pc0.iter_mut().for_each(|v| *v /= n0);
    let mut pc1: Vec<f32> = (0..NT)
        .map(|k| {
            if k + 1 < NT {
                shape(k + 1) - shape(k)
            } else {
                0.0
            }
        })
        .collect();
    let m1 = pc1.iter().sum::<f32>() / NT as f32;
    pc1.iter_mut().for_each(|v| *v -= m1);
    let proj01 = dot(&pc0, &pc1);
    for (a, b) in pc1.iter_mut().zip(&pc0) {
        *a -= proj01 * *b;
    }
    let n1 = dot(&pc1, &pc1).sqrt();
    pc1.iter_mut().for_each(|v| *v /= n1);

    let mut wpca = Vec::with_capacity(2 * NT);
    wpca.extend_from_slice(&pc0);
    wpca.extend_from_slice(&pc1);
    npy::write_f32_atomic(&dir.path().join("wPCA.npy"), &[2, NT], &wpca).unwrap();
    let mut eye = vec![0.0f32; NC * NC];
    for i in 0..NC {
        eye[i * NC + i] = 1.0;
    }
    npy::write_f32_atomic(&dir.path().join("whitening_mat.npy"), &[NC, NC], &eye).unwrap();

    // Overwrite pc_features.npy with exact projected scores of the preprocessed spikes
    // in this orthonormal basis so the sorter's stored PC frame matches wPCA.npy.
    let s_pre = open(dir.path());
    let cfg = TracePreproc::HpAndCmr(TracePreproc::HP_DEFAULT_HZ);
    let times: Vec<u64> = s_pre
        .cluster_index()
        .all_spike_times()
        .iter()
        .map(|t| t.0)
        .collect();
    let mut pcs_exact = Vec::with_capacity(times.len() * 2 * NC);
    for &t in &times {
        let snip = extract_snippet(
            &s_pre.provider,
            SampleIndex(t),
            PRE as u32,
            (NT - PRE - 1) as u32,
            cfg,
            &[],
        )
        .unwrap();
        let mut by_ch_pc = [[0.0f32; 2]; NC];
        for (ch, slot) in by_ch_pc.iter_mut().enumerate() {
            let mut chan_w: Vec<f32> = (0..NT).map(|k| snip[k * NC + ch]).collect();
            let mean = chan_w.iter().sum::<f32>() / NT as f32;
            chan_w.iter_mut().for_each(|v| *v -= mean);
            slot[0] = dot(&chan_w, &pc0);
            slot[1] = dot(&chan_w, &pc1);
        }
        for k in 0..2 {
            for slot in &by_ch_pc {
                pcs_exact.push(slot[k]);
            }
        }
    }
    npy::write_f32_atomic(
        &dir.path().join("pc_features.npy"),
        &[times.len(), 2, NC],
        &pcs_exact,
    )
    .unwrap();
    drop(s_pre);

    let mut s = open(dir.path());
    let out = run(&s, &args(&["--cpu", "--apply"]), &[]).unwrap();
    let u0 = out.units.iter().find(|u| u.id == 0).unwrap();
    assert_eq!(u0.pc_calibration, "direct_pc_projection");
    assert!(
        u0.pc_r2.is_some_and(|r| r > 0.999),
        "expected near-1 direct PC R2, got {:?}",
        u0.pc_r2
    );
    assert!(
        u0.min_r2 > 0.5,
        "expected unit 0 min R2 > 0.5, got {}",
        u0.min_r2
    );
    assert!(
        u0.mean_pc_residual_fraction
            .is_some_and(|r| (0.0..=1.0).contains(&r)),
        "expected finite residual fraction, got {:?}",
        u0.mean_pc_residual_fraction
    );
    assert!(out.added > 0);
    s.dispatch(out.cmd.unwrap()).unwrap();
    assert_eq!(s.history_len(), 1);
}
