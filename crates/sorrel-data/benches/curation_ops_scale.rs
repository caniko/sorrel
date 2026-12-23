//! Meso- and micro-benchmarks for Sorrel curation session scaling.
//!
//! Covers:
//! 1. `Session` open (`ClusterIndex::from_provider`, `Journal::open_or_create`,
//!    `Session::new`, and `seed_amplitudes` cold vs warm cache).
//! 2. `Split` / `Merge` / `Undo` journal commits on both `DiskJournal` (including
//!    real `write_all` + `File::sync_all` fsync durability) and `InMemoryJournal`
//!    (isolating pure `ClusterIndex` mutation from storage durability).
//! 3. Incremental ACG (`acg_or_compute`) and CCG (`ccg_or_compute`) disk-cache
//!    miss vs. hit scaling (configurable up to 40M spikes via
//!    `SORREL_BENCH_SCALE=40m` or `SORREL_BENCH_SPIKES`), plus post-edit
//!    selective cache retention.
//! 4. `brief` L1–L3 encoding throughput (`units/sec`) and compression ratio
//!    against uncompressed JSON QC + candidate payloads.
//!
//! Run with (`-- --test` instructs the stable libtest harness to execute the
//! auto-discovered `#[test]` benchmark entrypoints without modifying `Cargo.toml`):
//! ```sh
//! cargo bench -p sorrel-data --bench curation_ops_scale -- --test --nocapture
//! SORREL_BENCH_SCALE=40m cargo bench -p sorrel-data --bench curation_ops_scale -- --test --nocapture
//! ```
//!
//! Optional JSONL receipt output: set `SORREL_BENCH_OUT_JSONL=/path/to/out.jsonl`.

#![cfg(feature = "native")]

use serde_json::{json, Value};
use sorrel_data::brief::{render_brief, BriefOpts};
use sorrel_data::cache::correlograms::{acg_or_compute, ccg_or_compute};
use sorrel_data::evaluate::Handles;
use sorrel_data::qc_export::collect_qc_rows;
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::suggest::{rank_merge_candidates, rank_split_candidates, SuggestConfig};
use sorrel_data::{ClusterIndex, CurationCommand, Journal, Method, PhyLabelOp, Session};
use sorrel_io::{ClusterId, DataProvider, HasAmplitudes, SampleIndex, TraceSamples, TraceSlice};
use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::Write;
use std::time::{Duration, Instant};

const SAMPLE_RATE_HZ: f32 = 30_000.0;
const BIN_SIZE_SAMPLES: u32 = 30; // 1 ms at 30 kHz
const WINDOW_SAMPLES: u32 = 1_500; // 50 ms half-window at 30 kHz

#[derive(Clone, Copy, Debug)]
struct ScaleSpec {
    name: &'static str,
    n_clusters: usize,
    total_spikes: usize,
    trials: usize,
}

fn scale_spec() -> ScaleSpec {
    let preset = std::env::var("SORREL_BENCH_SCALE")
        .unwrap_or_else(|_| "quick".to_string())
        .to_ascii_lowercase();
    let mut spec = match preset.as_str() {
        "t" | "tetrode" => ScaleSpec {
            name: "T",
            n_clusters: 12,
            total_spikes: 750_000,
            trials: 7,
        },
        "np1" | "10m" => ScaleSpec {
            name: "NP1",
            n_clusters: 500,
            total_spikes: 10_000_000,
            trials: 7,
        },
        "np2" | "40m" => ScaleSpec {
            name: "NP2",
            n_clusters: 1_500,
            total_spikes: 40_000_000,
            trials: 7,
        },
        _ => ScaleSpec {
            name: "quick",
            n_clusters: 64,
            total_spikes: 160_000,
            trials: 7,
        },
    };
    if let Ok(v) = std::env::var("SORREL_BENCH_CLUSTERS") {
        if let Ok(parsed) = v.parse::<usize>() {
            spec.n_clusters = parsed.max(4);
        }
    }
    if let Ok(v) = std::env::var("SORREL_BENCH_SPIKES") {
        if let Ok(parsed) = v.parse::<usize>() {
            spec.total_spikes = parsed.max(spec.n_clusters * 100);
        }
    }
    if let Ok(v) = std::env::var("SORREL_BENCH_TRIALS") {
        if let Ok(parsed) = v.parse::<usize>() {
            spec.trials = parsed.max(3);
        }
    }
    spec
}

#[derive(Clone)]
struct SyntheticProvider {
    spikes: Vec<Vec<SampleIndex>>,
    amps: Vec<Vec<f32>>,
    n_samples: u64,
}

impl SyntheticProvider {
    /// Deterministic synthetic spike trains with realistic refractory spacing
    /// and mild bimodal amplitude clusters so merge/split/QC/brief paths do
    /// non-trivial work.
    fn build(n_clusters: usize, total_spikes: usize) -> Self {
        let k = n_clusters.max(4);
        let per_cluster = (total_spikes / k).max(64);
        let mut spikes = Vec::with_capacity(k);
        let mut amps = Vec::with_capacity(k);
        let mut max_sample: u64 = 30_000;

        for c in 0..k {
            let mut ts = Vec::with_capacity(per_cluster);
            let mut am = Vec::with_capacity(per_cluster);
            // Deterministic LCG per cluster so trains stay strictly sorted and reproducible.
            let mut state: u64 = 0x9E37_79B9_7F4A_7C15u64
                .wrapping_mul((c as u64).wrapping_add(1))
                .wrapping_add(0xD1B5_4A32_D192_ED03u64);
            let mut t: u64 = ((c * 17) % 1000) as u64 + 60;
            let bimodal = c % 5 == 0;
            let base_amp = 10.0 + (c % 20) as f32 * 0.5;
            for i in 0..per_cluster {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // Inter-spike interval between 1.5 ms (45 samples) and ~65 ms (1950 samples)
                let jitter = (state >> 48) % 1_905;
                t = t.saturating_add(45 + jitter);
                ts.push(SampleIndex::new(t));

                let amp_noise = (((state >> 32) & 0xFF) as f32 / 255.0 - 0.5) * 1.2;
                let mode_shift = if bimodal && (i & 1) == 1 { 4.5 } else { 0.0 };
                am.push(base_amp + mode_shift + amp_noise);
            }
            if let Some(last) = ts.last() {
                max_sample = max_sample.max(last.0 + 30_000);
            }
            spikes.push(ts);
            amps.push(am);
        }

        Self {
            spikes,
            amps,
            n_samples: max_sample,
        }
    }

    fn total_spikes(&self) -> usize {
        self.spikes.iter().map(Vec::len).sum()
    }
}

impl DataProvider for SyntheticProvider {
    type Label = u8;

    fn sample_rate(&self) -> f32 {
        SAMPLE_RATE_HZ
    }

    fn n_channels(&self) -> u32 {
        384
    }

    fn n_samples(&self) -> SampleIndex {
        SampleIndex::new(self.n_samples)
    }

    fn n_clusters(&self) -> u32 {
        self.spikes.len() as u32
    }

    fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
        self.spikes.get(cluster.idx()).map_or(&[], Vec::as_slice)
    }

    fn trace(&self, start: SampleIndex, _len: u32) -> TraceSlice<'_> {
        TraceSlice {
            samples: TraceSamples::I16(&[]),
            n_channels: 384,
            start,
        }
    }

    fn initial_labels(&self) -> Vec<Self::Label> {
        vec![0; self.spikes.len()]
    }
}

impl HasAmplitudes for SyntheticProvider {
    fn spike_amplitudes(&self, cluster: ClusterId) -> &[f32] {
        self.amps.get(cluster.idx()).map_or(&[], Vec::as_slice)
    }
}

impl ApplyPhyLabel for SyntheticProvider {
    fn label_from_op(op: PhyLabelOp) -> u8 {
        op as u8
    }
}

#[derive(Debug, Clone)]
struct SummaryStats {
    n: usize,
    min_ms: f64,
    p25_ms: f64,
    median_ms: f64,
    p75_ms: f64,
    iqr_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    mean_ms: f64,
}

fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize_ms(samples: &[Duration]) -> SummaryStats {
    let mut ms: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1_000.0).collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let n = ms.len();
    let mean_ms = if n == 0 {
        0.0
    } else {
        ms.iter().sum::<f64>() / n as f64
    };
    let p25 = percentile_linear(&ms, 0.25);
    let p75 = percentile_linear(&ms, 0.75);
    SummaryStats {
        n,
        min_ms: ms.first().copied().unwrap_or(0.0),
        p25_ms: p25,
        median_ms: percentile_linear(&ms, 0.50),
        p75_ms: p75,
        iqr_ms: p75 - p25,
        p95_ms: percentile_linear(&ms, 0.95),
        p99_ms: percentile_linear(&ms, 0.99),
        max_ms: ms.last().copied().unwrap_or(0.0),
        mean_ms,
    }
}

impl SummaryStats {
    fn to_json(&self) -> Value {
        json!({
            "n": self.n,
            "min_ms": self.min_ms,
            "p25_ms": self.p25_ms,
            "median_ms": self.median_ms,
            "p75_ms": self.p75_ms,
            "iqr_ms": self.iqr_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "max_ms": self.max_ms,
            "mean_ms": self.mean_ms,
        })
    }
}

fn emit_receipt(name: &str, payload: Value) {
    println!("[curation_ops_scale::{name}] {payload}");
    if let Ok(path) = std::env::var("SORREL_BENCH_OUT_JSONL") {
        if !path.is_empty() {
            if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
                let record = json!({
                    "benchmark": name,
                    "result": payload,
                });
                let _ = writeln!(file, "{record}");
            }
        }
    }
}

#[test]
fn bench_session_open_scale() {
    let spec = scale_spec();
    let provider = SyntheticProvider::build(spec.n_clusters, spec.total_spikes);
    let total_spikes = provider.total_spikes();

    // 1. ClusterIndex::from_provider
    let mut index_trials = Vec::with_capacity(spec.trials);
    for _ in 0..spec.trials {
        let t0 = Instant::now();
        let idx = ClusterIndex::from_provider(&provider);
        index_trials.push(t0.elapsed());
        black_box(idx.n_clusters());
    }

    // 2. Full Session::new + DiskJournal::open + seed_amplitudes (cold vs warm disk cache)
    let mut cold_open_trials = Vec::with_capacity(spec.trials);
    let mut warm_open_trials = Vec::with_capacity(spec.trials);

    for _ in 0..spec.trials {
        let dir = tempfile::tempdir().expect("tempdir");
        let jpath = dir.path().join("sorrel.journal");

        let t_cold = Instant::now();
        {
            let journal = Journal::open(&jpath).expect("open cold journal");
            let mut session = Session::new(provider.clone(), journal);
            session.seed_amplitudes();
            black_box(session.n_live_clusters());
        }
        cold_open_trials.push(t_cold.elapsed());

        let t_warm = Instant::now();
        {
            let journal = Journal::open(&jpath).expect("open warm journal");
            let mut session = Session::new(provider.clone(), journal);
            session.seed_amplitudes();
            black_box(session.n_live_clusters());
        }
        warm_open_trials.push(t_warm.elapsed());
    }

    let index_stats = summarize_ms(&index_trials);
    let cold_stats = summarize_ms(&cold_open_trials);
    let warm_stats = summarize_ms(&warm_open_trials);

    emit_receipt(
        "session_open_scale",
        json!({
            "scale": spec.name,
            "n_clusters": spec.n_clusters,
            "total_spikes": total_spikes,
            "cluster_index_build": index_stats.to_json(),
            "session_open_cold_cache": cold_stats.to_json(),
            "session_open_warm_cache": warm_stats.to_json(),
            "warm_cache_speedup": cold_stats.median_ms / warm_stats.median_ms.max(1e-6),
        }),
    );
}

#[test]
fn bench_curation_journal_commits() {
    let spec = scale_spec();
    // Bound in-memory copy size for fast repeated journal commits while still
    // exercising realistic cluster sizes.
    let commit_spikes = spec.total_spikes.min(2_000_000);
    let provider = SyntheticProvider::build(spec.n_clusters, commit_spikes);
    let ops = spec.trials.max(7);

    let run_suite = |durable_disk: bool| {
        let dir = tempfile::tempdir().expect("tempdir");
        let journal = if durable_disk {
            Journal::open(&dir.path().join("sorrel.journal")).expect("disk journal")
        } else {
            Journal::in_memory(0, provider.n_clusters())
        };
        let mut session = Session::new(provider.clone(), journal);
        session.seed_amplitudes();

        let mut split_times = Vec::with_capacity(ops);
        let mut undo_split_times = Vec::with_capacity(ops);
        let mut merge_times = Vec::with_capacity(ops);
        let mut undo_merge_times = Vec::with_capacity(ops);

        for i in 0..ops {
            let target_cluster = ClusterId((i % (spec.n_clusters - 2)) as u32);
            let n_in_cluster = session.spike_times(target_cluster).len();
            let half: Vec<u32> = (0..(n_in_cluster / 2) as u32).collect();
            let new_id = ClusterId(session.n_clusters());

            let t_split = Instant::now();
            session
                .dispatch(CurationCommand::Split {
                    cluster: target_cluster,
                    spike_idx: half,
                    new_cluster: new_id,
                    by: Method::Manual,
                })
                .expect("split");
            split_times.push(t_split.elapsed());

            let t_undo_split = Instant::now();
            session.dispatch(CurationCommand::Undo).expect("undo split");
            undo_split_times.push(t_undo_split.elapsed());

            let src = ClusterId(((i + 1) % (spec.n_clusters - 1)) as u32);
            let dst = ClusterId(((i + 2) % (spec.n_clusters - 1)) as u32);
            let t_merge = Instant::now();
            session
                .dispatch(CurationCommand::Merge {
                    sources: vec![src],
                    target: dst,
                })
                .expect("merge");
            merge_times.push(t_merge.elapsed());

            let t_undo_merge = Instant::now();
            session.dispatch(CurationCommand::Undo).expect("undo merge");
            undo_merge_times.push(t_undo_merge.elapsed());
        }

        let mut all_undo = undo_split_times;
        all_undo.extend(undo_merge_times);

        (
            summarize_ms(&split_times),
            summarize_ms(&merge_times),
            summarize_ms(&all_undo),
            session.journal().n_records(),
        )
    };

    let (disk_split, disk_merge, disk_undo, disk_records) = run_suite(true);
    let (mem_split, mem_merge, mem_undo, mem_records) = run_suite(false);

    assert_eq!(disk_records, mem_records);

    emit_receipt(
        "curation_journal_commits",
        json!({
            "scale": spec.name,
            "n_clusters": spec.n_clusters,
            "total_spikes": provider.total_spikes(),
            "ops_per_kind": ops,
            "disk_journal_with_fsync": {
                "durable_fsync": true,
                "split": disk_split.to_json(),
                "merge": disk_merge.to_json(),
                "undo": disk_undo.to_json(),
                "records_committed": disk_records,
            },
            "in_memory_journal_no_fsync": {
                "durable_fsync": false,
                "split": mem_split.to_json(),
                "merge": mem_merge.to_json(),
                "undo": mem_undo.to_json(),
                "records_committed": mem_records,
            },
            "fsync_overhead_median_ms": {
                "split": (disk_split.median_ms - mem_split.median_ms).max(0.0),
                "merge": (disk_merge.median_ms - mem_merge.median_ms).max(0.0),
                "undo": (disk_undo.median_ms - mem_undo.median_ms).max(0.0),
            },
        }),
    );
}

#[test]
fn bench_acg_ccg_cache_scaling() {
    let spec = scale_spec();
    // Directly supports up to 40M spikes via SORREL_BENCH_SCALE=40m or SORREL_BENCH_SPIKES=40000000.
    let provider = SyntheticProvider::build(spec.n_clusters, spec.total_spikes);
    let total_spikes = provider.total_spikes();

    let dir = tempfile::tempdir().expect("tempdir");
    let journal = Journal::open(&dir.path().join("sorrel.journal")).expect("disk journal");
    let mut session = Session::new(provider, journal);

    let probe_units = spec.n_clusters.min(16);
    let mut acg_miss = Vec::with_capacity(probe_units);
    let mut acg_hit = Vec::with_capacity(probe_units);
    let mut ccg_miss = Vec::with_capacity(probe_units / 2);
    let mut ccg_hit = Vec::with_capacity(probe_units / 2);

    // Cold pass: ACG cache miss (compute + rkyv write)
    for c in 0..probe_units {
        let t0 = Instant::now();
        let bins = acg_or_compute(
            &session,
            ClusterId(c as u32),
            BIN_SIZE_SAMPLES,
            WINDOW_SAMPLES,
        );
        acg_miss.push(t0.elapsed());
        assert!(!bins.is_empty());
        black_box(&bins);
    }

    // Warm pass: ACG cache hit (rkyv read)
    for c in 0..probe_units {
        let t0 = Instant::now();
        let bins = acg_or_compute(
            &session,
            ClusterId(c as u32),
            BIN_SIZE_SAMPLES,
            WINDOW_SAMPLES,
        );
        acg_hit.push(t0.elapsed());
        assert!(!bins.is_empty());
        black_box(&bins);
    }

    // Cold pass: CCG cache miss
    for p in 0..(probe_units / 2) {
        let a = ClusterId((p * 2) as u32);
        let b = ClusterId((p * 2 + 1) as u32);
        let t0 = Instant::now();
        let bins = ccg_or_compute(&session, a, b, BIN_SIZE_SAMPLES, WINDOW_SAMPLES);
        ccg_miss.push(t0.elapsed());
        assert!(!bins.is_empty());
        black_box(&bins);
    }

    // Warm pass: CCG cache hit
    for p in 0..(probe_units / 2) {
        let a = ClusterId((p * 2) as u32);
        let b = ClusterId((p * 2 + 1) as u32);
        let t0 = Instant::now();
        let bins = ccg_or_compute(&session, a, b, BIN_SIZE_SAMPLES, WINDOW_SAMPLES);
        ccg_hit.push(t0.elapsed());
        assert!(!bins.is_empty());
        black_box(&bins);
    }

    // Post-edit incremental cache behavior: merge cluster 0 into 1; cluster 1
    // fingerprint changes (ACG + CCG touching cluster 1 miss & recompute), while
    // untouched clusters >= 2 and untouched CCG pairs (2,3), (4,5), ... stay cached hits.
    session
        .dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(0)],
            target: ClusterId(1),
        })
        .expect("merge for incremental cache test");

    let t_touched_acg = Instant::now();
    let merged_acg = acg_or_compute(&session, ClusterId(1), BIN_SIZE_SAMPLES, WINDOW_SAMPLES);
    let post_edit_touched_acg_miss_ms = t_touched_acg.elapsed().as_secs_f64() * 1_000.0;
    assert!(!merged_acg.is_empty());
    black_box(&merged_acg);

    let mut untouched_acg_hits = Vec::with_capacity(probe_units.saturating_sub(2));
    for c in 2..probe_units {
        let t0 = Instant::now();
        let bins = acg_or_compute(
            &session,
            ClusterId(c as u32),
            BIN_SIZE_SAMPLES,
            WINDOW_SAMPLES,
        );
        untouched_acg_hits.push(t0.elapsed());
        assert!(!bins.is_empty());
        black_box(&bins);
    }

    // Post-edit CCG touched pair (cluster 1 changed -> miss) vs immediate repeat (hit)
    let t_touched_ccg_miss = Instant::now();
    let touched_ccg = ccg_or_compute(
        &session,
        ClusterId(1),
        ClusterId(2),
        BIN_SIZE_SAMPLES,
        WINDOW_SAMPLES,
    );
    let post_edit_touched_ccg_miss_ms = t_touched_ccg_miss.elapsed().as_secs_f64() * 1_000.0;
    assert!(!touched_ccg.is_empty());
    black_box(&touched_ccg);

    let t_touched_ccg_hit = Instant::now();
    let touched_ccg_repeat = ccg_or_compute(
        &session,
        ClusterId(1),
        ClusterId(2),
        BIN_SIZE_SAMPLES,
        WINDOW_SAMPLES,
    );
    let post_edit_touched_ccg_repeat_hit_ms = t_touched_ccg_hit.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(touched_ccg, touched_ccg_repeat);
    black_box(&touched_ccg_repeat);

    // Post-edit untouched CCG pairs: (2,3), (4,5), ... must remain warm cache hits
    let mut untouched_ccg_hits = Vec::with_capacity((probe_units / 2).saturating_sub(1));
    for p in 1..(probe_units / 2) {
        let a = ClusterId((p * 2) as u32);
        let b = ClusterId((p * 2 + 1) as u32);
        let t0 = Instant::now();
        let bins = ccg_or_compute(&session, a, b, BIN_SIZE_SAMPLES, WINDOW_SAMPLES);
        untouched_ccg_hits.push(t0.elapsed());
        assert!(!bins.is_empty());
        black_box(&bins);
    }

    let acg_miss_stats = summarize_ms(&acg_miss);
    let acg_hit_stats = summarize_ms(&acg_hit);
    let ccg_miss_stats = summarize_ms(&ccg_miss);
    let ccg_hit_stats = summarize_ms(&ccg_hit);
    let untouched_acg_hit_stats = summarize_ms(&untouched_acg_hits);
    let untouched_ccg_hit_stats = summarize_ms(&untouched_ccg_hits);

    emit_receipt(
        "acg_ccg_cache_scaling",
        json!({
            "scale": spec.name,
            "n_clusters": spec.n_clusters,
            "total_spikes": total_spikes,
            "spikes_per_cluster_avg": total_spikes / spec.n_clusters.max(1),
            "probe_units": probe_units,
            "acg_cache_miss": acg_miss_stats.to_json(),
            "acg_cache_hit": acg_hit_stats.to_json(),
            "acg_hit_speedup": acg_miss_stats.median_ms / acg_hit_stats.median_ms.max(1e-6),
            "ccg_cache_miss": ccg_miss_stats.to_json(),
            "ccg_cache_hit": ccg_hit_stats.to_json(),
            "ccg_hit_speedup": ccg_miss_stats.median_ms / ccg_hit_stats.median_ms.max(1e-6),
            "post_edit_touched_acg_miss_ms": post_edit_touched_acg_miss_ms,
            "post_edit_untouched_acg_hit": untouched_acg_hit_stats.to_json(),
            "post_edit_touched_ccg_miss_ms": post_edit_touched_ccg_miss_ms,
            "post_edit_touched_ccg_repeat_hit_ms": post_edit_touched_ccg_repeat_hit_ms,
            "post_edit_untouched_ccg_hit": untouched_ccg_hit_stats.to_json(),
        }),
    );
}

#[test]
fn bench_brief_l1_l3_throughput() {
    let spec = scale_spec();
    let brief_spikes = spec.total_spikes.min(1_000_000);
    let provider = SyntheticProvider::build(spec.n_clusters, brief_spikes);

    let dir = tempfile::tempdir().expect("tempdir");
    let journal = Journal::open(&dir.path().join("sorrel.journal")).expect("disk journal");
    let mut session = Session::new(provider, journal);
    session.seed_amplitudes();

    let rows = collect_qc_rows(&session);
    let n_units = rows.iter().filter(|r| r.n_spikes > 0).count().max(1);
    let suggest_cfg = SuggestConfig {
        top_merges: 64,
        top_splits: 64,
        min_score: 0.0,
        ..Default::default()
    };
    let merges = rank_merge_candidates(&session, &suggest_cfg);
    let splits = rank_split_candidates(&session, &suggest_cfg);

    // Build L3 relations through the production Handles pipeline.
    let mut handles = Handles::default();
    handles.refresh(&session, &merges, &splits);
    let relations = handles.relations(&session, &merges, None);

    // Uncompressed JSON baselines matching the content at each brief level:
    // - L1/L2 baseline: full per-unit QcRow JSON payload (all 41 metrics per unit)
    // - L3 baseline: full QC rows + full merge/split candidate structs + full relation objects
    let raw_json_units: Vec<Value> = rows
        .iter()
        .filter(|r| r.n_spikes > 0)
        .map(|r| {
            let mut obj = serde_json::Map::new();
            obj.insert("cluster_id".to_string(), json!(r.cluster_id));
            obj.insert("n_spikes".to_string(), json!(r.n_spikes));
            for metric in sorrel_data::QcRow::METRICS {
                let val = r.get(metric).unwrap_or(f32::NAN);
                if val.is_finite() {
                    obj.insert(metric.to_string(), json!(val));
                } else {
                    obj.insert(metric.to_string(), Value::Null);
                }
            }
            Value::Object(obj)
        })
        .collect();
    let raw_json_relations: Vec<Value> = relations
        .iter()
        .map(|rel| {
            json!({
                "handle": rel.handle,
                "clusters": rel.clusters,
                "line": rel.line,
            })
        })
        .collect();
    let raw_units_only_bytes = serde_json::to_vec(&json!({
        "units": &raw_json_units,
    }))
    .expect("serialize raw units baseline")
    .len();
    let raw_full_l3_bytes = serde_json::to_vec(&json!({
        "units": &raw_json_units,
        "merges": &merges,
        "splits": &splits,
        "relations": &raw_json_relations,
    }))
    .expect("serialize raw full L3 baseline")
    .len();
    let label_str = |lbl: &u8| -> &'static str {
        match *lbl {
            1 => "good",
            2 => "mua",
            3 => "noise",
            _ => "unsorted",
        }
    };

    let mut level_results = serde_json::Map::new();
    for level in [1u8, 2u8, 3u8] {
        let opts = BriefOpts {
            level,
            clusters: None,
            budget_tokens: None,
            extra: Vec::new(),
        };
        // Warmup once so ACG caches populated by L2 cards are steady-state.
        let warmup = render_brief(
            &session,
            &rows,
            &merges,
            &splits,
            &relations,
            label_str,
            dir.path(),
            &opts,
        );
        black_box(warmup.len());

        let mut durations = Vec::with_capacity(spec.trials);
        let mut last_bytes = 0usize;
        for _ in 0..spec.trials {
            let t0 = Instant::now();
            let text = render_brief(
                &session,
                &rows,
                &merges,
                &splits,
                &relations,
                label_str,
                dir.path(),
                &opts,
            );
            durations.push(t0.elapsed());
            last_bytes = text.len();
            black_box(text);
        }

        let stats = summarize_ms(&durations);
        let units_per_sec = if stats.median_ms > 0.0 {
            (n_units as f64) / (stats.median_ms / 1_000.0)
        } else {
            0.0
        };
        let est_tokens = (last_bytes as f64) / 3.5;
        let baseline_bytes = if level == 3 {
            raw_full_l3_bytes
        } else {
            raw_units_only_bytes
        };
        let baseline_est_tokens = (baseline_bytes as f64) / 3.5;
        let compression_ratio = (baseline_bytes as f64) / (last_bytes.max(1) as f64);

        level_results.insert(
            format!("L{level}"),
            json!({
                "latency": stats.to_json(),
                "units_per_sec": units_per_sec,
                "output_bytes": last_bytes,
                "estimated_tokens": est_tokens,
                "matched_raw_json_baseline_bytes": baseline_bytes,
                "compression_ratio_vs_raw_json": compression_ratio,
                "token_ratio_vs_raw_json": baseline_est_tokens / est_tokens.max(1.0),
            }),
        );
    }

    emit_receipt(
        "brief_l1_l3_throughput",
        json!({
            "scale": spec.name,
            "n_units": n_units,
            "total_spikes": session.cluster_index().n_spikes(),
            "raw_units_json_bytes": raw_units_only_bytes,
            "raw_full_l3_json_bytes": raw_full_l3_bytes,
            "merges_serialized": merges.len(),
            "splits_serialized": splits.len(),
            "relations_serialized": relations.len(),
            "levels": level_results,
        }),
    );
}
