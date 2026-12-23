//! `cargo test -p sorrel-ui --test frame_profile_bench -- --nocapture`
//! For a longer run set SORREL_PROFILE_BENCH_SCRIPT=scaling:100. If
//! SORREL_PROFILE_FRAMES_JSON is supplied, reports are retained alongside
//! that path in `<channels>ch-<backend>/frame_profile.json`.
#![recursion_limit = "256"]

use eframe::App;
use egui_kittest::{wgpu::WgpuTestRenderer, TestRenderer};
use serde_json::Value;
use sorrel_data::{session::ApplyPhyLabel, Journal, PhyLabelOp, Session};
use sorrel_io::{
    ClusterId, DataProvider, HasGeometry, HasPcFeatures, HasSpikeTemplates, SampleIndex,
    TraceSamples, TraceSlice,
};
use sorrel_ui::{RasterPipeline, ScatterPipeline, SorrelApp, TracePipeline};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

// One periodic interleaved buffer, not a 384-channel recording in memory.
// Every spike has an original PC row; sparse template channels are 0..4.
struct Probe {
    xy: Vec<[f32; 2]>,
    times: Vec<Vec<SampleIndex>>,
    rows: Vec<Vec<u32>>,
    template: Vec<u32>,
    pcs: Arc<[f32]>,
    raw: Vec<i16>,
}

impl Probe {
    fn new(channels: usize, spikes: usize) -> Self {
        let clusters = if channels == 4 { 10 } else { 100 };
        let rows: Vec<Vec<_>> = (0..clusters)
            .map(|c| (c as u32..spikes as u32).step_by(clusters).collect())
            .collect();
        let mut seed = 1347u32;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as i16) / 128
        };
        let pcs = (0..spikes * 8).map(|_| noise() as f32 / 128.0).collect();
        let mut raw = Vec::with_capacity(8192 * channels);
        raw.extend((0..4096 * channels).map(|_| noise()));
        raw.extend_from_within(..);
        Self {
            xy: (0..channels)
                .map(|i| [(i % 2) as f32 * 20.0, (i / 2) as f32 * 20.0])
                .collect(),
            times: rows
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|&i| SampleIndex(256 + 37 * u64::from(i)))
                        .collect()
                })
                .collect(),
            rows,
            template: vec![0; spikes / clusters],
            pcs,
            raw,
        }
    }
}

impl DataProvider for Probe {
    type Label = u8;
    fn sample_rate(&self) -> f32 {
        30_000.0
    }
    fn n_channels(&self) -> u32 {
        self.xy.len() as u32
    }
    fn n_samples(&self) -> SampleIndex {
        SampleIndex(512 + 37 * (self.pcs.len() / 8) as u64)
    }
    fn n_clusters(&self) -> u32 {
        self.times.len() as u32
    }
    fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
        &self.times[c.idx()]
    }
    fn initial_labels(&self) -> Vec<u8> {
        vec![0; self.times.len()]
    }
    fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
        let i = start.0 as usize % 4096;
        let nc = self.xy.len();
        let len = self
            .n_samples()
            .0
            .saturating_sub(start.0)
            .min(u64::from(len)) as usize;
        let samples = if len <= 4096 {
            TraceSamples::I16(&self.raw[i * nc..(i + len) * nc])
        } else {
            TraceSamples::OwnedI16(
                self.raw[i * nc..(i + 4096) * nc]
                    .iter()
                    .copied()
                    .cycle()
                    .take(len * nc)
                    .collect(),
            )
        };
        TraceSlice {
            start,
            n_channels: nc as u32,
            samples,
        }
    }
}
impl HasGeometry for Probe {
    fn channel_positions(&self) -> &[[f32; 2]] {
        &self.xy
    }
}
impl HasSpikeTemplates for Probe {
    fn spike_templates(&self, _: ClusterId) -> &[u32] {
        &self.template
    }
}
impl HasPcFeatures for Probe {
    fn pc_features(&self) -> &[f32] {
        &self.pcs
    }
    fn pc_features_shared(&self) -> Arc<[f32]> {
        self.pcs.clone()
    }
    fn pc_shape(&self) -> (usize, usize) {
        (2, 4)
    }
    fn pc_feature_ind(&self) -> &[u32] {
        &[0, 1, 2, 3]
    }
    fn spike_pc_indices(&self, c: ClusterId) -> &[u32] {
        &self.rows[c.idx()]
    }
}
impl ApplyPhyLabel for Probe {
    fn label_from_op(op: PhyLabelOp) -> u8 {
        match op {
            PhyLabelOp::SetUnsorted => 0,
            PhyLabelOp::SetGood => 1,
            PhyLabelOp::SetMua => 2,
            PhyLabelOp::SetNoise => 3,
        }
    }
}

fn drive(path: &Path, channels: usize, spikes: usize, backend: &str, cycles: usize) {
    let mut frame = eframe::Frame::_new_kittest();
    let mut renderer = None;
    if backend == "wgpu" {
        if let Some(icd) = std::env::var_os("SORREL_LAVAPIPE_ICD") {
            std::env::set_var("VK_DRIVER_FILES", &icd);
            std::env::set_var("VK_ICD_FILENAMES", &icd);
            std::env::remove_var("VK_LOADER_DRIVERS_SELECT");
            std::env::remove_var("VK_LOADER_DRIVERS_DISABLE");
        }
        let (gpu, adapter) = match sorrel_gpu::GpuContext::headless_with_adapter() {
            Ok(pair) => pair,
            Err(e) if std::env::var_os("SORREL_REQUIRE_GPU").is_none() => {
                eprintln!("skipping wgpu: {e}");
                return;
            }
            Err(e) => panic!("GPU required: {e}"),
        };
        let target_format = wgpu::TextureFormat::Rgba8Unorm;
        let rs = egui_wgpu::RenderState {
            adapter,
            available_adapters: vec![],
            device: (*gpu.device).clone(),
            queue: (*gpu.queue).clone(),
            target_format,
            renderer: Arc::new(egui::mutex::RwLock::new(egui_wgpu::Renderer::new(
                &gpu.device,
                target_format,
                egui_wgpu::RendererOptions::PREDICTABLE,
            ))),
        };
        TracePipeline::install(&rs);
        RasterPipeline::install(&rs);
        ScatterPipeline::install(&rs);
        sorrel_ui::wgpu_scene3d::Scene3dPipeline::install(&rs);
        frame.wgpu_render_state = Some(rs.clone());
        renderer = Some(WgpuTestRenderer::from_render_state(rs));
    }
    let probe = Probe::new(channels, spikes);
    let journal = Journal::in_memory(1347, probe.n_clusters());
    let mut session = Session::new(probe, journal);
    session.seed_templates();
    session.seed_pc_features();
    let mut app = SorrelApp::new(session, |_| "unsorted");
    if let Some(rs) = frame.wgpu_render_state() {
        app.install_gpu_compute(
            rs.device.clone().into(),
            rs.queue.clone().into(),
            &rs.adapter.get_info(),
        );
    }
    let ctx = egui::Context::default();
    let before = Instant::now();
    for i in 0.. {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960., 720.),
            )),
            time: Some(i as f64 / 60.0),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| app.ui(ui, &mut frame));
        if let Some(renderer) = &mut renderer {
            renderer.handle_delta(&out.textures_delta);
            renderer.render(&ctx, &out).unwrap();
        } else {
            std::hint::black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        }
        if path.exists() {
            break;
        }
        assert!(
            before.elapsed() < Duration::from_secs(60 * cycles as u64),
            "script stalled"
        );
    }
    app.on_exit();
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(v["backend_mode"], backend);
    assert_eq!(v["adapter"].is_object(), backend == "wgpu");
    assert_eq!(v["spikes"], spikes);
    assert_eq!(v["channels"], channels);
    assert_eq!(v["schema_version"], 1);
    assert_eq!(
        v["trace_by_backend"][backend],
        v["stages"]["trace_filter_and_draw_us"]
    );
    let frames = v["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 14 * cycles, "{}", v["stages"]);
    for block in frames.as_chunks::<14>().0 {
        for f in &block[..5] {
            assert_eq!(f["scatter_panels"], 16);
        }
        assert_eq!(block[0]["feature_basis"], "PC (2 ch)");
        assert_eq!(block[3]["contours"], true);
        assert_eq!(block[4]["lasso_points"], block[4]["selected_spikes"]);
        let n = block[4]["lasso_hits"].as_u64().unwrap();
        assert!(n > 0 && n < block[4]["lasso_points"].as_u64().unwrap());
        for (f, basis) in block[7..10]
            .iter()
            .zip(["Energy (4 ch)", "Peak (4 ch)", "Valley (4 ch)"])
        {
            assert_eq!(f["feature_basis"], basis);
            assert_eq!(f["scatter_panels"], 16);
            assert!(f["scatter_points"].as_u64().unwrap() > 0);
        }
        for (f, (start, len)) in block[10..13]
            .iter()
            .zip([(0, 2048), (512, 2048), (768, 1024)])
        {
            assert_eq!(f["trace_backend_mode"], backend);
            assert_eq!(f["trace_samples"], len);
            assert_eq!(f["trace_start"], start);
        }
        assert_eq!(block[13]["raster_points"], spikes);
    }
    for (stage, count) in [
        ("cluster_switch_us", 3),
        ("scatter_build_and_draw_us", 8),
        ("trace_filter_and_draw_us", 3),
        ("lasso_hit_test_us", 1),
        ("scene3d_orbit_draw_us", 2),
        ("raster_draw_us", 1),
        ("total_frame_us", 14),
    ] {
        let mut samples: Vec<_> = frames.iter().filter_map(|f| f[stage].as_u64()).collect();
        samples.sort_unstable();
        let s = &v["stages"][stage];
        assert_eq!(s["count"], count * cycles, "{stage}: {s}");
        assert_eq!(s["min_us"], samples[0]);
        assert_eq!(s["max_us"], *samples.last().unwrap());
        for p in [50, 95, 99] {
            assert_eq!(
                s[format!("p{p}_us")],
                samples[(samples.len() * p).div_ceil(100) - 1]
            );
        }
        let mean = samples.iter().sum::<u64>() as f64 / samples.len() as f64;
        assert!((s["mean_us"].as_f64().unwrap() - mean).abs() < 1e-6);
    }
    println!("{channels}ch {backend}: {}", v["stages"]);
}

/// No benchmark state machine: the file should only appear at clean exit,
/// and discarded egui layout passes must not turn into additional frames.
#[test]
fn manual_profile_flushes_on_exit() {
    if std::env::var_os("SORREL_TEST_MANUAL_PROFILE").is_none() {
        let dir = tempfile::tempdir().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "manual_profile_flushes_on_exit"])
            .env("SORREL_TEST_MANUAL_PROFILE", "1")
            .env_remove("SORREL_PROFILE_BENCH_SCRIPT")
            .env(
                "SORREL_PROFILE_FRAMES_JSON",
                dir.path().join("frame_profile.json"),
            )
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let path = std::env::var_os("SORREL_PROFILE_FRAMES_JSON").unwrap();
    let probe = Probe::new(4, 1000);
    let journal = Journal::in_memory(1347, probe.n_clusters());
    let mut app = SorrelApp::new(Session::new(probe, journal), |_| "unsorted");
    let ctx = egui::Context::default();
    let mut frame = eframe::Frame::_new_kittest();
    let mut passes = 0;
    for _ in 0..3 {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(3200.0, 1200.0),
            )),
            max_texture_side: Some(2048),
            ..Default::default()
        };
        let _ = ctx.run_ui(input, |ui| {
            passes += 1;
            if passes == 1 {
                ui.ctx().request_discard("measure layout");
            }
            app.ui(ui, &mut frame);
        });
    }
    assert!(passes > 3);
    assert!(!Path::new(&path).exists());
    app.on_exit();
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(v["stages"]["total_frame_us"]["count"], 3);
    assert!(v["scenario"].is_null());
    assert_eq!(v["spikes"], 1000);
}

#[test]
fn frame_profile_bench() {
    let cycles = std::env::var("SORREL_PROFILE_BENCH_SCRIPT")
        .ok()
        .and_then(|s| s.strip_prefix("scaling:")?.parse::<usize>().ok())
        .unwrap_or(1);
    assert!(
        (1..=292).contains(&cycles),
        "choose 1..=292 cycles to retain every frame"
    );
    if let Ok(child) = std::env::var("SORREL_TEST_PROFILE_CHILD") {
        let (channels, backend) = child.split_once(':').unwrap();
        let channels = channels.parse().unwrap();
        drive(
            Path::new(&std::env::var_os("SORREL_PROFILE_FRAMES_JSON").unwrap()),
            channels,
            if channels == 4 { 250_000 } else { 2_000_000 },
            backend,
            cycles,
        );
        return;
    }
    // Subprocesses prevent global environment changes racing egui/rayon workers.
    let tmp = tempfile::tempdir().unwrap();
    for channels in [4, 384] {
        for backend in ["cpu_fallback", "wgpu"] {
            let name = format!("{channels}ch-{backend}");
            let dir = tmp.path().join(&name);
            std::fs::create_dir(&dir).unwrap();
            let path = dir.join("frame_profile.json");
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "frame_profile_bench", "--nocapture"])
                .env("SORREL_TEST_PROFILE_CHILD", format!("{channels}:{backend}"))
                .env("SORREL_PROFILE_BENCH_SCRIPT", format!("scaling:{cycles}"))
                .env("SORREL_PROFILE_FRAMES_JSON", &path);
            if backend == "wgpu" {
                if let Some(icd) = std::env::var_os("SORREL_LAVAPIPE_ICD") {
                    cmd.env("VK_DRIVER_FILES", &icd)
                        .env("VK_ICD_FILENAMES", &icd)
                        .env_remove("VK_LOADER_DRIVERS_SELECT")
                        .env_remove("VK_LOADER_DRIVERS_DISABLE");
                }
            }
            let status = cmd.status().unwrap();
            assert!(status.success(), "{name} failed: {status}");
            if let Some(target) =
                std::env::var_os("SORREL_PROFILE_FRAMES_JSON").filter(|_| path.exists())
            {
                let dest = Path::new(&target).with_file_name(&name);
                std::fs::create_dir_all(&dest).unwrap();
                std::fs::copy(&path, dest.join("frame_profile.json")).unwrap();
            }
        }
    }
}
