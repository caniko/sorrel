use super::*;
use crate::rehome_view::rehome_view;
use egui_kittest::{kittest::Queryable, Harness};
use sorrel_data::command::Method;
use sorrel_data::rerun::{
    RerunOutputPayload, RerunOutputProvenance, RerunOutputUnit, RerunPlan, RerunPlanConfig,
};
use sorrel_data::sorters::{
    ComputeDevice, GpuRuntimeInfo, PreprocessingOwner, SorterAvailability, SorterId,
    SorterProbeReport,
};
use sorrel_io::{RawFile, SampleIndex, TraceDtype, TraceSamples, TraceSlice};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DONOR: ClusterId = ClusterId(0);
const DEST: ClusterId = ClusterId(1);
const CHANNELS: usize = 9;
const FRAMES: usize = 12_000;

type Gate = Mutex<Option<(Sender<()>, Receiver<()>)>>;

fn pause_once(gate: &Gate) {
    let gate = gate.lock().unwrap().take();
    if let Some((started, release)) = gate {
        started.send(()).unwrap();
        release.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}

struct Fixture {
    times: [Vec<SampleIndex>; 2],
    trace: Vec<f32>,
    raw: Option<tempfile::NamedTempFile>,
    sample_rate: f32,
    has_positions: bool,
    has_shanks: bool,
    trace_gate: Gate,
    raw_file_gate: Gate,
}

impl DataProvider for Fixture {
    type Label = u8;

    fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    fn n_channels(&self) -> u32 {
        CHANNELS as u32
    }

    fn n_samples(&self) -> SampleIndex {
        SampleIndex(FRAMES as u64)
    }

    fn n_clusters(&self) -> u32 {
        2
    }

    fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
        self.times.get(c.idx()).map_or(&[], Vec::as_slice)
    }

    fn initial_labels(&self) -> Vec<Self::Label> {
        vec![0; 2]
    }

    fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
        pause_once(&self.trace_gate);
        let lo = (start.0 as usize).min(FRAMES);
        let hi = (lo + len as usize).min(FRAMES);
        TraceSlice {
            start,
            n_channels: CHANNELS as u32,
            samples: TraceSamples::F32(&self.trace[lo * CHANNELS..hi * CHANNELS]),
        }
    }

    fn raw_file(&self) -> Option<RawFile> {
        pause_once(&self.raw_file_gate);
        Some(RawFile {
            path: self
                .raw
                .as_ref()
                .map_or_else(PathBuf::new, |file| file.path().to_path_buf()),
            dtype: TraceDtype::F32,
            offset: 0,
            hp_filtered: true,
        })
    }
}

impl ApplyPhyLabel for Fixture {
    fn label_from_op(op: PhyLabelOp) -> u8 {
        op as u8
    }
}

impl HasGeometry for Fixture {
    fn channel_positions(&self) -> &[[f32; 2]] {
        if !self.has_positions {
            return &[];
        }
        &[
            [0., 90.],
            [0., 30.],
            [0., 120.],
            [0., 60.],
            [0., 150.],
            [0., 0.],
            [0., 180.],
            [0., 0.],
            [0., 30.],
        ]
    }

    fn channel_shanks(&self) -> &[u32] {
        if self.has_shanks {
            &[0, 0, 0, 0, 0, 0, 0, 1, 1]
        } else {
            &[]
        }
    }
}

fn fixture(partial: bool) -> SorrelApp<Fixture> {
    build_fixture(partial, false)
}

fn build_fixture(partial: bool, local_raw: bool) -> SorrelApp<Fixture> {
    let train = |start: u64, count: u64, step: u64| {
        (0..count)
            .map(|i| SampleIndex(start + i * step))
            .collect::<Vec<_>>()
    };
    let matching = train(1_031, 12, 150);
    let dest = train(1_081, 32, 75);
    let remaining = if partial {
        train(1_065, 12, 150)
    } else {
        Vec::new()
    };
    let mut rng = 9343583_u32;
    let mut trace: Vec<_> = (0..FRAMES)
        .flat_map(|t| {
            let common = ((t % 11) as f32 - 5.0) * 0.2;
            [(); CHANNELS].map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                common + ((rng >> 24) as f32 - 127.5) * 0.0007
            })
        })
        .collect();
    for (&time, other) in matching
        .iter()
        .chain(&dest)
        .map(|t| (t, false))
        .chain(remaining.iter().map(|t| (t, true)))
    {
        let (wave, second) = if other {
            ([0.0, 0.5, 0.1, -1.0, 0.4], 3)
        } else {
            ([0.0, -0.5, -1.0, 0.35, 0.2], 1)
        };
        for (i, w) in wave.into_iter().enumerate() {
            let frame = (time.0 as usize + i - 2) * CHANNELS;
            trace[frame + 5] += 5.0 * w;
            trace[frame + second] += 5.0 * w * 0.45;
        }
    }
    let mut donor = matching;
    donor.extend(remaining);
    donor.sort_unstable();
    let raw = local_raw.then(|| {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), bytemuck::cast_slice::<_, u8>(&trace)).unwrap();
        file
    });
    let session = Session::in_memory(Fixture {
        times: [donor, dest],
        trace,
        raw,
        sample_rate: 10_000.0,
        has_positions: true,
        has_shanks: true,
        trace_gate: Gate::default(),
        raw_file_gate: Gate::default(),
    });
    let mut app = SorrelApp::new(session, |_| "unit");
    app.selection.replace(DONOR);
    app
}

fn draw_view(app: &mut SorrelApp<Fixture>, ui: &mut egui::Ui) {
    let action = {
        let session = app.host.read();
        rehome_view(
            ui,
            &session,
            app.selection.anchor(),
            &mut app.rehome,
            &app.host,
            &mut app.brushes,
        )
    };
    app.rehome.settle_test_job();
    if let Some(action) = action {
        app.apply_view_action(ViewAction::Rehome(action));
    }
}

fn review_and_stage(app: &mut SorrelApp<Fixture>, partial: bool) {
    let mut h = Harness::new_ui(|ui| draw_view(app, ui));
    h.run_ok();
    let verdict = if partial {
        "Partial match"
    } else {
        "Whole match"
    };
    assert!(h.query_by_label(verdict).is_some());
    h.get_by_label("Review").click();
    h.run_ok();
    let label = if partial {
        "Split & merge (12/24 spikes) → #1"
    } else {
        "Merge all (12 spikes) → #1"
    };
    h.get_by_label(label).click();
    h.run_ok();
}

fn confirm(app: &mut SorrelApp<Fixture>) {
    assert!(app.pending_confirm.is_some());
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        events: vec![egui::Event::Key {
            key: egui::Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    let _ = ctx.run_ui(input, |ui| app.show_confirm_dialog(ui.ctx()));
    assert!(app.pending_confirm.is_none());
}

#[test]
fn rehome_review_and_confirm_follow_destination_for_whole_and_partial() {
    for partial in [false, true] {
        let mut app = fixture(partial);
        review_and_stage(&mut app, partial);
        assert_eq!(app.selection.as_slice(), &[DONOR, DEST]);
        if partial {
            let brush = app.brushes.spikes.as_ref().unwrap();
            assert_eq!(
                brush.of(DONOR),
                &[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
            );
        } else {
            assert!(app.brushes.spikes.is_none());
        }
        assert_eq!(app.host.read().n_clusters(), 2);
        assert_eq!(app.host.read().spike_times(DEST).len(), 32);
        confirm(&mut app);
        assert_eq!(app.selection.as_slice(), &[DEST]);
        assert!(app.brushes.spikes.is_none());
        let session = app.host.read();
        let left: Vec<_> = if partial {
            (0..12).map(|i| SampleIndex(1_065 + 150 * i)).collect()
        } else {
            Vec::new()
        };
        assert_eq!(session.spike_times(DONOR), left);
        assert_eq!(session.spike_times(DEST).len(), 44);
        assert_eq!(session.n_clusters(), if partial { 3 } else { 2 });
        assert!(session.spike_times(ClusterId(2)).is_empty());
    }
}

#[test]
fn rehome_confirm_rejects_stale_basis_without_changing_selection() {
    let mut app = fixture(true);
    review_and_stage(&mut app, true);
    app.selection.replace(DEST);
    app.host
        .apply(
            Actor::Human,
            CurationCommand::Relabel {
                cluster: DEST,
                op: PhyLabelOp::SetGood,
            },
        )
        .unwrap();
    let before = app.host.read().version();
    confirm(&mut app);
    assert_eq!(app.host.read().version(), before);
    assert_eq!(app.host.read().n_clusters(), 2);
    assert_eq!(app.selection.as_slice(), &[DEST]);
    assert_eq!(
        app.rehome.stale_basis,
        Some("shortlist, tags or metrics changed")
    );
    assert!(app.error.is_none());
    // The failed edit refreshes the old donor even though focus is now on #1.
    let mut h = Harness::new_ui(|ui| draw_view(&mut app, ui));
    h.run_ok();
    assert!(h.query_by_label("Donor #0 (24 spikes)").is_some());
    assert!(h.query_by_label("Partial match").is_some());
}

#[test]
fn rehome_rapid_donor_changes_wait_for_cancelled_capture() {
    let mut app = fixture(true);
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    *app.host.read().provider.trace_gate.lock().unwrap() = Some((started_tx, release_rx));
    let donor = Cell::new(DONOR);
    let settle = Cell::new(false);
    let capture = Cell::new(None);
    let mut h = Harness::new_ui(|ui| {
        {
            let session = app.host.read();
            rehome_view(
                ui,
                &session,
                Some(donor.get()),
                &mut app.rehome,
                &app.host,
                &mut app.brushes,
            );
        }
        capture.set(app.rehome.test_capture());
        if settle.get() {
            app.rehome.settle_test_job();
        }
    });
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(capture.get(), Some((DONOR, false)));

    for next in [DEST, DONOR, DEST] {
        donor.set(next);
        h.step();
        assert_eq!(capture.get(), Some((DONOR, true)));
        h.get_by_label("Analyzing donor in the background…");
    }
    release_tx.send(()).unwrap();
    settle.set(true);
    h.run_ok();
    h.get_by_label("#0 (24 spikes)");
    assert!(h.query_by_label("#1 (32 spikes)").is_none());
}

const RERUN_SECTION: &str = "Second opinion (Local sorter)";
const RUN_SORTER: &str = "Run local sorter (advisory)";
const MATRIX_TITLE: &str = "Rerun Unit × Curated Unit";
const CORE_MOVE: &str = "Apply core move (2 spikes → #1)";
const CHANCE_WINDOW: (u64, u64) = (300, 1300); // One legal circular offset: 500 frames.

fn rerun_fixture(window: (u64, u64)) -> SorrelApp<Fixture> {
    let mut app = build_fixture(true, true);
    app.rehome
        .rerun
        .sync_basis(Some(DONOR), app.host.read().metrics_version());
    *app.rehome.rerun.test_config() = RerunPlanConfig {
        window_core: Some(window),
        pad_sec: 0.02,
        min_effective_pad_sec: 0.005,
        min_core_sec: 0.002,
        max_core_sec: 0.5,
        ..Default::default()
    };
    app
}

fn output(plan: &RerunPlan) -> RerunOutputPayload {
    let p = &plan.provenance;
    let resolved_device = match p.requested_device {
        ComputeDevice::Auto => ComputeDevice::Cpu,
        device => device,
    };
    let unit = |unit_id, frames: &[u64]| RerunOutputUnit {
        unit_id,
        crop_frames: frames.iter().map(|&frame| frame - p.pad_start).collect(),
        peak_raw_col: Some(5),
    };
    RerunOutputPayload {
        provenance: RerunOutputProvenance {
            plan_id: plan.plan_id().into(),
            dataset_identity: p.dataset_identity.clone(),
            raw_path: p.raw_path.clone(),
            sample_rate_hz: p.sample_rate_hz,
            channel_raw_cols: p.channels.iter().map(|c| c.raw_col).collect(),
            segment_index: p.segment_index,
            pad_start: p.pad_start,
            pad_end: p.pad_end,
            sorter: p.sorter,
            requested_device: p.requested_device,
            resolved_device,
            preprocessing_owner: p.preprocessing_owner,
            sorter_version: "test".into(),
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
            unit(7, &[1031, 1073, 1120, 1181, 1231, 1331]),
            unit(8, &[1156]),
            unit(9, &[1350]),
        ],
    }
}

fn open_rerun(h: &mut Harness<'_, ()>) {
    h.set_size(egui::vec2(960.0, 960.0));
    h.run_ok();
    assert!(h.query_by_label(RUN_SORTER).is_none());
    h.get_by_label(RERUN_SECTION).click();
    h.run_ok();
    h.get_by_label(RUN_SORTER);
}

fn pick(h: &mut Harness<'_, ()>, current: &str, choice: &str) {
    h.get_by_value(current).click();
    h.run_ok();
    h.get_by_label(choice).click();
    h.run_ok();
}

#[test]
fn rerun_sorter_specific_preflight_refuses_unverified_positions_and_vanilla_limits() {
    let mut missing_positions = rerun_fixture((1000, 1300));
    missing_positions
        .host
        .session()
        .write()
        .unwrap()
        .provider
        .has_positions = false;
    missing_positions
        .rehome
        .rerun
        .test_config()
        .explicit_channels = Some(vec![5, 1, 3, 0]);

    let low_rate = rerun_fixture((1000, 1300));
    low_rate
        .host
        .session()
        .write()
        .unwrap()
        .provider
        .sample_rate = 12_000.0;

    let mut too_few_contacts = rerun_fixture((1000, 1300));
    too_few_contacts
        .host
        .session()
        .write()
        .unwrap()
        .provider
        .sample_rate = 20_000.0;
    too_few_contacts
        .rehome
        .rerun
        .test_config()
        .explicit_channels = Some(vec![5, 1, 3, 7]);

    for (app, sorter, error) in [
        (
            missing_positions,
            "Kilosort4",
            "Preflight: kilosort4 requires verified positions for every selected contact",
        ),
        (
            low_rate,
            "VanillaSort",
            "Preflight: unsupported sorter configuration: vanillasort needs a sample rate above 12000 Hz; got 12000 Hz",
        ),
        (
            too_few_contacts,
            "VanillaSort",
            "Preflight: unsupported sorter configuration: vanillasort needs at least 4 contacts per shank; shank 0 has 3",
        ),
    ] {
        let mut app =
            app.with_rerun_executor(Arc::new(|_, _| panic!("invalid preflight launched")));
        let mut h = Harness::new_ui(|ui| draw_view(&mut app, ui));
        open_rerun(&mut h);
        pick(&mut h, "Lupin", sorter);
        h.get_by_label(error);
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        assert!(h.query_by_label("Cancel").is_none());
    }
}

#[test]
fn rerun_setting_changes_replan_and_discard_evidence() {
    let app = rerun_fixture(CHANCE_WINDOW);
    let host = Arc::clone(&app.host);
    let mut app = app.with_rerun_executor(Arc::new(|plan, _| Ok(output(plan))));
    {
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.settle_test_job();
            draw_view(&mut app, ui);
        });
        open_rerun(&mut h);
        for (current, choice, summary) in [
            (
                "Auto",
                "MPS",
                "Sorter: Lupin · Requested: mps · Preprocessing: Sorter (recommended)",
            ),
            (
                "Sorter (recommended)",
                "Sorrel (300 Hz HP + CMR)",
                "Sorter: Lupin · Requested: mps · Preprocessing: Sorrel (300 Hz HP + CMR)",
            ),
            (
                "Lupin",
                "Kilosort4",
                "Sorter: Kilosort4 · Requested: auto · Preprocessing: Sorrel (300 Hz HP + CMR)",
            ),
        ] {
            h.get_by_label(RUN_SORTER).click();
            h.run_ok();
            h.get_by_label(MATRIX_TITLE);
            h.get_by_label(CORE_MOVE).click();
            h.run_ok();
            pick(&mut h, current, choice);
            h.get_by_label(summary);
            assert!(h.query_by_label(MATRIX_TITLE).is_none());
            assert!(h.query_by_label(CORE_MOVE).is_none());
        }
        h.get_by_value("Auto").click();
        h.run_ok();
        assert!(h.query_by_label("MPS").is_none());
        h.get_by_label("ROCm");
    }
    let version = host.read().version();
    confirm(&mut app);
    assert_eq!(host.read().version(), version);
}

fn probe_report() -> SorterProbeReport {
    SorterProbeReport {
        python_executable: None,
        python_version: None,
        spikeinterface_version: None,
        gpu: Some(GpuRuntimeInfo {
            backend: "rocm".into(),
            available: true,
            device_count: 1,
            devices: vec!["AMD Radeon Test".into()],
            torch_version: None,
            cuda_version: None,
            hip_version: Some("test".into()),
            mps_available: false,
        }),
        sorters: vec![
            SorterAvailability {
                sorter: SorterId::Lupin,
                available: true,
                version: Some("test".into()),
                supported_devices: vec![ComputeDevice::Cpu, ComputeDevice::Rocm(None)],
                resolved_auto_device: Some(ComputeDevice::Rocm(None)),
                error: None,
                python_executable: None,
                python_version: None,
                spikeinterface_version: None,
                gpu: None,
            },
            SorterAvailability {
                sorter: SorterId::SpykingCircus2,
                available: true,
                version: Some("test".into()),
                supported_devices: vec![ComputeDevice::Cpu],
                resolved_auto_device: Some(ComputeDevice::Cpu),
                error: None,
                python_executable: None,
                python_version: None,
                spikeinterface_version: None,
                gpu: None,
            },
            SorterAvailability {
                sorter: SorterId::Kilosort4,
                available: false,
                version: None,
                supported_devices: vec![],
                resolved_auto_device: None,
                error: Some("Kilosort4 is not installed".into()),
                python_executable: None,
                python_version: None,
                spikeinterface_version: None,
                gpu: None,
            },
        ],
    }
}

#[test]
fn rerun_probe_reports_runtime_and_sorter_availability_off_lock() {
    let app = rerun_fixture((1000, 1300));
    let host = Arc::clone(&app.host);
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let release_rx = Mutex::new(release_rx);
    let mut app = app.with_sorter_probe_executor(Arc::new(move |_| {
        started_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        Ok(probe_report())
    }));
    let settle = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        if settle.get() {
            app.rehome.rerun.settle_test_job();
        }
        draw_view(&mut app, ui);
    });
    open_rerun(&mut h);
    h.get_by_label("Probe sorters").click();
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(
        host.session().try_write().is_ok(),
        "probe holds the session lock"
    );
    h.step();
    h.get_by_label("Cancel probe");
    release_tx.send(()).unwrap();
    settle.set(true);
    h.run_ok();
    h.get_by_label("GPU: ROCm (AMD Radeon Test)");
    h.get_by_label("GPU");
    pick(&mut h, "Lupin", "Spyking Circus 2");
    h.get_by_label("CPU only");
    pick(&mut h, "Spyking Circus 2", "Kilosort4");
    h.get_by_label("Unavailable");
}

#[test]
fn rerun_probe_shows_only_the_selected_runtime_gpu() {
    let mut report = probe_report();
    let rocm = report.gpu.take().unwrap();
    for entry in &mut report.sorters {
        match entry.sorter {
            SorterId::Lupin => entry.gpu = Some(rocm.clone()),
            SorterId::SpykingCircus2 => {
                entry.gpu = Some(GpuRuntimeInfo {
                    backend: "none".into(),
                    available: false,
                    device_count: 0,
                    devices: Vec::new(),
                    hip_version: None,
                    ..rocm.clone()
                });
            }
            SorterId::Kilosort4 => entry.error = Some("interpreter exited".into()),
            _ => unreachable!(),
        }
    }
    let mut app = rerun_fixture((1000, 1300))
        .with_sorter_probe_executor(Arc::new(move |_| Ok(report.clone())));
    let settle = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        if settle.get() {
            app.rehome.rerun.settle_test_job();
        }
        draw_view(&mut app, ui);
    });
    open_rerun(&mut h);
    h.get_by_label("Probe sorters").click();
    h.step();
    settle.set(true);
    h.run_ok();

    let rocm = "Lupin runtime · GPU: ROCm (AMD Radeon Test)";
    let cpu = "Spyking Circus 2 runtime · GPU: none (CPU only)";
    h.get_by_label(rocm);
    pick(&mut h, "Lupin", "Spyking Circus 2");
    h.get_by_label(cpu);
    assert!(h.query_by_label(rocm).is_none());
    pick(&mut h, "Spyking Circus 2", "Kilosort4");
    h.get_by_label("Kilosort4 runtime probe failed");
    assert!(h.query_by_label(cpu).is_none());
    assert!(h.query_by_label(rocm).is_none());
}

#[test]
fn rerun_probe_cancel_signals_executor_and_discards_late_report() {
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let (cancelled_tx, cancelled_rx) = channel();
    let release_rx = Mutex::new(release_rx);
    let mut app = rerun_fixture((1000, 1300)).with_sorter_probe_executor(Arc::new(move |cancel| {
        started_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        cancelled_tx.send(cancel.load(Ordering::Relaxed)).unwrap();
        Ok(probe_report())
    }));
    let settle = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        if settle.get() {
            app.rehome.rerun.settle_test_job();
        }
        draw_view(&mut app, ui);
    });
    open_rerun(&mut h);
    h.get_by_label("Probe sorters").click();
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    h.step();
    h.get_by_label("Cancel probe").click();
    h.step();
    h.step();
    h.get_by_label("Cancelling probe…");
    release_tx.send(()).unwrap();
    assert!(cancelled_rx.recv_timeout(Duration::from_secs(5)).unwrap());
    settle.set(true);
    h.run_ok();
    assert!(h.query_by_label("GPU: ROCm (AMD Radeon Test)").is_none());
    assert!(h.query_by_label("Cancelling probe…").is_none());
}

#[test]
fn rerun_shutdown_waits_for_sorter_and_probe_cleanup() {
    fn wait_for_cleanup(
        cancel: &AtomicBool,
        started: &Sender<()>,
        release: &Mutex<Receiver<()>>,
        cleaned: &AtomicBool,
    ) {
        started.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cancel.load(Ordering::Relaxed) {
            assert!(
                Instant::now() < deadline,
                "shutdown did not signal cancellation"
            );
            std::thread::yield_now();
        }
        release
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        cleaned.store(true, Ordering::Release);
    }

    let (started_tx, started_rx) = channel();
    let (sorter_release_tx, sorter_release_rx) = channel();
    let (probe_release_tx, probe_release_rx) = channel();
    let sorter_release_rx = Mutex::new(sorter_release_rx);
    let probe_release_rx = Mutex::new(probe_release_rx);
    let sorter_cleaned = Arc::new(AtomicBool::new(false));
    let probe_cleaned = Arc::new(AtomicBool::new(false));
    let mut app = rerun_fixture(CHANCE_WINDOW)
        .with_rerun_executor(Arc::new({
            let cleaned = Arc::clone(&sorter_cleaned);
            let started = started_tx.clone();
            move |_, cancel| {
                wait_for_cleanup(cancel, &started, &sorter_release_rx, &cleaned);
                Err("cancelled".into())
            }
        }))
        .with_sorter_probe_executor(Arc::new({
            let cleaned = Arc::clone(&probe_cleaned);
            move |cancel| {
                wait_for_cleanup(cancel, &started_tx, &probe_release_rx, &cleaned);
                Err("cancelled".into())
            }
        }));
    {
        let mut h = Harness::new_ui(|ui| draw_view(&mut app, ui));
        open_rerun(&mut h);
        h.get_by_label("Probe sorters").click();
        h.step();
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        h.get_by_label(RUN_SORTER).click();
        h.step();
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    let (returned_tx, returned_rx) = channel();
    let release = std::thread::spawn(move || {
        let early = returned_rx.recv_timeout(Duration::from_millis(50)).is_ok();
        sorter_release_tx.send(()).unwrap();
        probe_release_tx.send(()).unwrap();
        assert!(!early, "shutdown returned before cleanup was released");
    });
    app.rehome.shutdown();
    let _ = returned_tx.send(());
    release.join().unwrap();
    assert!(sorter_cleaned.load(Ordering::Acquire));
    assert!(probe_cleaned.load(Ordering::Acquire));
}

#[test]
fn rerun_shutdown_waits_for_preflight_to_release_session() {
    let mut app = rerun_fixture(CHANCE_WINDOW);
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let metrics_version = app.host.read().metrics_version();
    *app.host.read().provider.raw_file_gate.lock().unwrap() = Some((started_tx, release_rx));
    {
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.show(ui, &app.host, DONOR, metrics_version);
        });
        h.step();
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    let (returned_tx, returned_rx) = channel();
    let release = std::thread::spawn(move || {
        let early = returned_rx.recv_timeout(Duration::from_millis(50)).is_ok();
        release_tx.send(()).unwrap();
        assert!(
            !early,
            "shutdown returned while preflight held the session lock"
        );
    });
    app.rehome.shutdown();
    let _ = returned_tx.send(());
    release.join().unwrap();
    assert!(app.host.session().try_write().is_ok());
}

#[test]
fn rerun_preflight_discards_superseded_window() {
    let mut app = rerun_fixture((1000, 1300));
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let metrics_version = app.host.read().metrics_version();
    *app.host.read().provider.raw_file_gate.lock().unwrap() = Some((started_tx, release_rx));
    let window = Cell::new((1000, 1300));
    let settle = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        app.rehome.rerun.test_config().window_core = Some(window.get());
        app.rehome.rerun.show(ui, &app.host, DONOR, metrics_version);
        if settle.get() {
            app.rehome.rerun.settle_test_job();
        }
    });
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    h.get_by_label("Checking preflight…");

    let old_core = "Core: [0.100, 0.130) s · [1000, 1300) frames";
    let new_core = "Core: [0.102, 0.106) s · [1020, 1060) frames";
    window.set((1020, 1060));
    h.step();
    h.get_by_label("Checking preflight…");
    assert!(h.query_by_label(new_core).is_none());
    release_tx.send(()).unwrap();
    settle.set(true);
    h.run_ok();
    h.get_by_label(new_core);
    assert!(h.query_by_label(old_core).is_none());
}

#[test]
fn rerun_preflight_explains_missing_local_raw_file_or_verified_shanks() {
    let missing_shanks = rerun_fixture((1000, 1300));
    missing_shanks
        .host
        .session()
        .write()
        .unwrap()
        .provider
        .has_shanks = false;
    for (app, reason) in [
        (
            fixture(true),
            "Preflight: rerun needs a local raw recording file accessible to the sorter",
        ),
        (
            missing_shanks,
            "Preflight: rerun requires verified shank metadata or explicit raw columns",
        ),
    ] {
        let mut app =
            app.with_rerun_executor(Arc::new(|_, _| panic!("invalid preflight launched")));
        let mut h = Harness::new_ui(|ui| draw_view(&mut app, ui));
        open_rerun(&mut h);
        h.get_by_label(reason);
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        assert!(h.query_by_label("Cancel").is_none());
    }
}

#[test]
fn rerun_preflight_shows_trim_and_uses_the_suggested_anchor_window() {
    let mut app = rerun_fixture((0, 1060));
    let mut h = Harness::new_ui(|ui| draw_view(&mut app, ui));
    open_rerun(&mut h);
    h.get_by_label("Local sorter runner is not configured in this host.");
    h.get_by_label("Verified channels (7): 5, 1, 3, 0, 2, 4, 6");
    h.get_by_label("Core: [0.005, 0.106) s · [50, 1060) frames");
    h.get_by_label("Actual padding: left 0.005 s (50 frames), right 0.020 s (200 frames)");
    h.get_by_label("Boundary trimmed");
    h.get_by_label("Donor spikes in core: 1");
    h.get_by_label("#1: Unassessable (0 anchors in core)");
    h.get_by_label("Use anchor window").click();
    h.run_ok();
    h.get_by_label("Core: [0.106, 0.108) s · [1064, 1084) frames");
    h.get_by_label("#1: Assessable (1 anchors)");
    assert!(h.query_by_label("Use anchor window").is_none());
}

#[test]
fn rerun_executes_off_lock_and_membership_change_invalidates_evidence_and_confirmation() {
    let app = rerun_fixture(CHANCE_WINDOW);
    let host = Arc::clone(&app.host);
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let release_rx = Mutex::new(release_rx);
    let mut app = app.with_rerun_executor(Arc::new(move |plan, _| {
        started_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        Ok(output(plan))
    }));
    let settle = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        if settle.get() {
            app.rehome.rerun.settle_test_job();
        }
        draw_view(&mut app, ui);
    });
    open_rerun(&mut h);
    h.get_by_label(RUN_SORTER).click();
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(
        host.session().try_write().is_ok(),
        "sorter holds the session lock"
    );
    release_tx.send(()).unwrap();
    settle.set(true);
    h.run_ok();
    for label in [
        "Lupin test · Resolved: cpu · Preprocessing: Sorter (recommended)",
        MATRIX_TITLE,
        "Rerun purity (M/|R|)",
        "Curated recall (M/|U|)",
        "Chance (exp / p95)",
        "Total rerun units: 3 (2 in core)",
        "Contested detections: 0",
        "Unmatched rerun detections: 2",
        "Applied global lag: 0 samples",
        "40.0%",
        "20.0%",
        "100.0%",
        "50.0%",
    ] {
        h.get_by_label(label);
    }
    h.get_by_label(CORE_MOVE).click();
    h.run_ok();
    let metrics_version = host.read().metrics_version();
    host.apply(
        Actor::Human,
        CurationCommand::Split {
            cluster: DONOR,
            spike_idx: vec![1],
            new_cluster: ClusterId(u32::MAX),
            by: Method::Manual,
        },
    )
    .unwrap();
    assert_ne!(host.read().metrics_version(), metrics_version);
    h.run_ok();
    assert!(h.query_by_label(MATRIX_TITLE).is_none());
    assert!(h.query_by_label(CORE_MOVE).is_none());
    drop(h);
    let before = host.read().version();
    confirm(&mut app);
    assert_eq!(host.read().version(), before);
    assert_eq!(host.read().spike_times(DEST).len(), 32);
}

#[test]
fn rerun_refresh_preserves_active_sort_and_evidence_for_same_plan() {
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let release_rx = Mutex::new(release_rx);
    let mut app = rerun_fixture(CHANCE_WINDOW).with_rerun_executor(Arc::new(move |plan, _| {
        started_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        Ok(output(plan))
    }));
    let host = Arc::clone(&app.host);
    let refresh_gate = || {
        let (started_tx, started_rx) = channel();
        let (release_tx, release_rx) = channel();
        release_tx.send(()).unwrap();
        *host.read().provider.raw_file_gate.lock().unwrap() = Some((started_tx, release_rx));
        started_rx
    };
    let settle = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        if settle.get() {
            app.rehome.rerun.settle_test_job();
        }
        draw_view(&mut app, ui);
    });
    open_rerun(&mut h);
    h.get_by_label(RUN_SORTER).click();
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let refreshed = refresh_gate();
    h.get_by_label("Refresh Preflight").click();
    h.step();
    refreshed.recv_timeout(Duration::from_secs(5)).unwrap();
    release_tx.send(()).unwrap();
    settle.set(true);
    h.run_ok();
    h.get_by_label(CORE_MOVE);

    let refreshed = refresh_gate();
    h.get_by_label("Refresh Preflight").click();
    h.run_ok();
    h.get_by_label(CORE_MOVE);
    refreshed.recv_timeout(Duration::from_secs(5)).unwrap();
}

#[test]
fn rerun_refresh_discards_evidence_for_changed_or_failed_plan() {
    for changed_plan in [true, false] {
        let app = rerun_fixture(CHANCE_WINDOW);
        let host = Arc::clone(&app.host);
        let mut app = app.with_rerun_executor(Arc::new(|plan, _| Ok(output(plan))));
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.settle_test_job();
            draw_view(&mut app, ui);
        });
        open_rerun(&mut h);
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label(CORE_MOVE);

        let expected = {
            let mut session = host.session().write().unwrap();
            if changed_plan {
                session.provider.sample_rate = 12_500.0;
                "Core: [0.024, 0.104) s · [300, 1300) frames"
            } else {
                session.provider.has_shanks = false;
                "Preflight: rerun requires verified shank metadata or explicit raw columns"
            }
        };
        h.get_by_label("Refresh Preflight").click();
        h.run_ok();
        h.get_by_label(expected);
        assert!(h.query_by_label(MATRIX_TITLE).is_none());
    }
}

#[test]
fn rerun_confirmation_rejects_pending_and_unpolled_failed_refresh() {
    let mut app =
        rerun_fixture(CHANCE_WINDOW).with_rerun_executor(Arc::new(|plan, _| Ok(output(plan))));
    let host = Arc::clone(&app.host);
    let metrics_version = host.read().metrics_version();
    let confirmation = RefCell::new(None);
    let commit = |rerun: &mut crate::rerun_ui::RerunUiState| {
        let action = confirmation.borrow();
        let Some(RehomeAction::ConfirmCoreMove {
            plan_id,
            candidate,
            rerun_unit,
            apply_digest,
            ..
        }) = action.as_ref()
        else {
            panic!("expected a reviewed core move");
        };
        rerun.commit_plan(&host.read(), plan_id, *candidate, *rerun_unit, apply_digest)
    };

    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let refreshing = Cell::new(false);
    let check_commit = Cell::new(false);
    {
        let mut h = Harness::new_ui(|ui| {
            let rerun = &mut app.rehome.rerun;
            if !refreshing.get() {
                rerun.settle_test_job();
            }
            if let Some(action) = rerun.show(ui, &host, DONOR, metrics_version) {
                *confirmation.borrow_mut() = Some(action);
            }
            if check_commit.replace(false) {
                assert_eq!(
                    commit(rerun).err().as_deref(),
                    Some("Preflight refresh is in progress; wait for it to finish before applying"),
                );
            }
        });
        h.set_size(egui::vec2(960.0, 960.0));
        h.run_ok();
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label(CORE_MOVE).click();
        h.run_ok();
        assert!(confirmation.borrow().is_some());

        {
            let mut session = host.session().write().unwrap();
            session.provider.has_shanks = false;
            *session.provider.raw_file_gate.lock().unwrap() = Some((started_tx, release_rx));
        }
        refreshing.set(true);
        h.get_by_label("Refresh Preflight").click();
        h.step();
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        check_commit.set(true);
        h.step();
        assert!(h.query_by_label(CORE_MOVE).is_none());
        h.get_by_label("Refreshing preflight…");
        h.get_by_label(MATRIX_TITLE);
        h.get_by_label("Inspect core rows");
    }
    release_tx.send(()).unwrap();
    app.rehome.rerun.settle_test_preflight();
    assert_eq!(
        commit(&mut app.rehome.rerun).err().as_deref(),
        Some("Stale rerun evidence; run the local sorter again"),
    );
}

#[test]
fn rerun_confirmation_rejects_superseded_refresh_before_next_poll() {
    let mut app =
        rerun_fixture(CHANCE_WINDOW).with_rerun_executor(Arc::new(|plan, _| Ok(output(plan))));
    let host = Arc::clone(&app.host);
    let metrics_version = host.read().metrics_version();
    let confirmation = RefCell::new(None);
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let refreshing = Cell::new(false);
    {
        let mut h = Harness::new_ui(|ui| {
            let rerun = &mut app.rehome.rerun;
            if !refreshing.get() {
                rerun.settle_test_job();
            }
            if let Some(action) = rerun.show(ui, &host, DONOR, metrics_version) {
                *confirmation.borrow_mut() = Some(action);
            }
        });
        h.set_size(egui::vec2(960.0, 960.0));
        h.run_ok();
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label(CORE_MOVE).click();
        h.run_ok();

        *host.read().provider.raw_file_gate.lock().unwrap() = Some((started_tx, release_rx));
        refreshing.set(true);
        h.get_by_label("Refresh Preflight").click();
        h.step();
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        // Request a second refresh while the first refresh is still blocked.
        h.get_by_label("Refresh Preflight").click();
        h.step();
    }
    release_tx.send(()).unwrap();
    app.rehome.rerun.settle_test_preflight();
    host.session().write().unwrap().provider.has_shanks = false;
    let action = confirmation.borrow();
    let Some(RehomeAction::ConfirmCoreMove {
        plan_id,
        candidate,
        rerun_unit,
        apply_digest,
        ..
    }) = action.as_ref()
    else {
        panic!("expected a reviewed core move");
    };
    assert_eq!(
        app.rehome
            .rerun
            .commit_plan(&host.read(), plan_id, *candidate, *rerun_unit, apply_digest)
            .err()
            .as_deref(),
        Some("Preflight refresh is in progress; wait for it to finish before applying"),
    );
}

#[test]
fn rerun_replanned_window_discards_evidence_without_a_membership_change() {
    let mut app =
        rerun_fixture(CHANCE_WINDOW).with_rerun_executor(Arc::new(|plan, _| Ok(output(plan))));
    {
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.settle_test_job();
            draw_view(&mut app, ui);
        });
        open_rerun(&mut h);
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label(MATRIX_TITLE);
        h.get_by_label(CORE_MOVE).click();
        h.run_ok();
    }
    app.rehome.rerun.test_config().window_core = Some((1020, 1060));
    let mut h = Harness::new_ui(|ui| draw_view(&mut app, ui));
    open_rerun(&mut h);
    h.get_by_label("Refresh Preflight").click();
    h.run_ok();
    h.get_by_label("Core: [0.102, 0.106) s · [1020, 1060) frames");
    assert!(h.query_by_label(MATRIX_TITLE).is_none());
    drop(h);
    confirm(&mut app);
    assert_eq!(app.host.read().spike_times(DEST).len(), 32);
}

#[test]
fn rerun_cancel_signals_the_executor_and_discards_late_output() {
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let (cancelled_tx, cancelled_rx) = channel();
    let release_rx = Mutex::new(release_rx);
    let mut app = rerun_fixture((1000, 1300)).with_rerun_executor(Arc::new(move |plan, cancel| {
        started_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        cancelled_tx.send(cancel.load(Ordering::Relaxed)).unwrap();
        Ok(output(plan))
    }));
    let settle = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        if settle.get() {
            app.rehome.rerun.settle_test_job();
        }
        draw_view(&mut app, ui);
    });
    open_rerun(&mut h);
    h.get_by_label(RUN_SORTER).click();
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    h.step();
    h.get_by_label("Cancel").click();
    h.step();
    assert!(
        h.query_by_label(RUN_SORTER).is_none(),
        "cannot start a second worker during cancellation"
    );
    release_tx.send(()).unwrap();
    assert!(cancelled_rx.recv_timeout(Duration::from_secs(5)).unwrap());
    settle.set(true);
    h.run_ok();
    h.get_by_label(RUN_SORTER);
    assert!(h.query_by_label(MATRIX_TITLE).is_none());
}

#[test]
fn rerun_core_move_requires_an_above_chance_pair() {
    for (window, at_chance, warning) in [
        ((1000, 1300), false, Some("No chance baseline")),
        (CHANCE_WINDOW, true, Some("At chance (≤ p95)")),
        (CHANCE_WINDOW, false, None),
    ] {
        let mut app = rerun_fixture(window).with_rerun_executor(Arc::new(move |plan, _| {
            let mut payload = output(plan);
            if at_chance {
                // This detection shifts onto the destination's 1081 anchor under the null.
                payload.units[0]
                    .crop_frames
                    .insert(0, 581 - plan.provenance.pad_start);
            }
            Ok(payload)
        }));
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.settle_test_job();
            draw_view(&mut app, ui);
        });
        open_rerun(&mut h);
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label("Inspect core rows");
        if let Some(warning) = warning {
            h.get_by_label(warning);
            assert!(h.query_by_label(CORE_MOVE).is_none());
        } else {
            h.get_by_label(CORE_MOVE);
        }
    }
}

#[test]
fn rerun_confirmation_rejects_replaced_rows_for_same_plan_and_unit() {
    let replace_rows = Arc::new(AtomicBool::new(false));
    let mut app = rerun_fixture(CHANCE_WINDOW).with_rerun_executor(Arc::new({
        let replace_rows = Arc::clone(&replace_rows);
        move |plan, _| {
            let mut payload = output(plan);
            if replace_rows.load(Ordering::Relaxed) {
                payload.units[0].crop_frames = [1065, 1081, 1215, 1231, 1331]
                    .map(|frame| frame - plan.provenance.pad_start)
                    .into();
            }
            Ok(payload)
        }
    }));
    {
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.settle_test_job();
            draw_view(&mut app, ui);
        });
        open_rerun(&mut h);
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label("Inspect core rows").click();
        h.run_ok();
        h.get_by_label(CORE_MOVE).click();
        h.run_ok();
    }
    assert_eq!(app.brushes.spikes.as_ref().unwrap().of(DONOR), &[0, 2]);
    let before = app.host.read().version();
    replace_rows.store(true, Ordering::Relaxed);
    let replacement = Cell::new(None);
    {
        let metrics_version = app.host.read().metrics_version();
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.settle_test_job();
            if let Some(action) = app.rehome.rerun.show(ui, &app.host, DONOR, metrics_version) {
                replacement.set(Some(action));
            }
        });
        h.set_size(egui::vec2(960.0, 960.0));
        h.run_ok();
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label(CORE_MOVE).click();
        h.run_ok();
    }
    let Some(RehomeAction::ConfirmCoreMove {
        plan_id,
        candidate,
        rerun_unit,
        apply_digest,
        ..
    }) = replacement.into_inner()
    else {
        panic!("replacement evidence must be eligible for a core move");
    };
    let ConfirmAction::Rerun {
        plan_id: reviewed_plan,
        candidate: reviewed_candidate,
        rerun_unit: reviewed_unit,
        apply_digest: reviewed_digest,
    } = &app.pending_confirm.as_ref().unwrap().action
    else {
        panic!("expected the original rerun confirmation");
    };
    assert_eq!(
        (&plan_id, candidate, rerun_unit),
        (reviewed_plan, *reviewed_candidate, *reviewed_unit)
    );
    assert_ne!(&apply_digest, reviewed_digest);
    confirm(&mut app);
    assert_eq!(app.host.read().version(), before);
    assert_eq!(
        app.status.as_ref().map(|(message, _)| message.as_str()),
        Some("Core move not applied: Stale rerun selection; inspect or run the local sorter again")
    );
}

#[test]
fn rerun_inspects_and_commits_only_matched_core_rows_and_follows_destination() {
    let mut app =
        rerun_fixture(CHANCE_WINDOW).with_rerun_executor(Arc::new(|plan, _| Ok(output(plan))));
    let config = app.rehome.rerun.test_config();
    config.device = ComputeDevice::Rocm(None);
    config.preprocessing_owner = PreprocessingOwner::Sorrel;
    let host = Arc::clone(&app.host);
    let before = host.read().spike_times(DONOR).to_vec();
    {
        let mut h = Harness::new_ui(|ui| {
            app.rehome.rerun.settle_test_job();
            draw_view(&mut app, ui);
        });
        open_rerun(&mut h);
        h.get_by_label(RUN_SORTER).click();
        h.run_ok();
        h.get_by_label("Lupin test · Resolved: rocm · Preprocessing: Sorrel (300 Hz HP + CMR)");
        h.get_by_label("Inspect core rows").click();
        h.run_ok();
        h.get_by_label(CORE_MOVE).click();
        h.run_ok();
    }
    assert_eq!(app.selection.as_slice(), &[DONOR, DEST]);
    assert_eq!(app.brushes.spikes.as_ref().unwrap().of(DONOR), &[0, 2]);
    assert_eq!(host.read().spike_times(DONOR), before);
    confirm(&mut app);
    assert_eq!(app.selection.as_slice(), &[DEST]);
    assert!(app.brushes.spikes.is_none());
    let session = host.read();
    let moved = [SampleIndex(1031), SampleIndex(1181)];
    let left: Vec<_> = before.into_iter().filter(|t| !moved.contains(t)).collect();
    assert_eq!(session.spike_times(DONOR), left);
    assert!(moved.iter().all(|t| session.spike_times(DEST).contains(t)));
    assert_eq!(session.spike_times(DEST).len(), 34);
}

#[test]
fn rehome_shutdown_waits_for_blocked_capture_to_release_session() {
    let mut app = fixture(true);
    let host = Arc::clone(&app.host);
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    *host.read().provider.trace_gate.lock().unwrap() = Some((started_tx, release_rx));
    {
        let mut h = Harness::new_ui(|ui| {
            let session = app.host.read();
            rehome_view(
                ui,
                &session,
                app.selection.anchor(),
                &mut app.rehome,
                &app.host,
                &mut app.brushes,
            );
        });
        h.step();
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    assert!(
        host.session().try_write().is_err(),
        "blocked capture should hold the session read guard"
    );
    let mut rehome = std::mem::take(&mut app.rehome);
    let (done_tx, done_rx) = channel();
    let closer = std::thread::spawn(move || {
        rehome.shutdown();
        done_tx.send(()).unwrap();
    });
    assert!(
        done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
        "shutdown returned before the blocked capture worker released the session"
    );
    release_tx.send(()).unwrap();
    done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    closer.join().unwrap();
    assert!(
        host.session().try_write().is_ok(),
        "session read guard was not released before shutdown returned"
    );
    assert_eq!(
        Arc::strong_count(&host),
        2,
        "capture worker should have dropped its Arc<SessionHost>"
    );
}

#[test]
fn rerun_refresh_blocks_new_sorter_launch_until_refresh_finishes() {
    let executor_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut app = rerun_fixture(CHANCE_WINDOW).with_rerun_executor(Arc::new({
        let executor_calls = Arc::clone(&executor_calls);
        move |plan, _| {
            executor_calls.fetch_add(1, Ordering::Relaxed);
            Ok(output(plan))
        }
    }));
    let host = Arc::clone(&app.host);
    let metrics_version = host.read().metrics_version();
    let (started_tx, started_rx) = channel();
    let (release_tx, release_rx) = channel();
    let refreshing = Cell::new(false);
    let mut h = Harness::new_ui(|ui| {
        if !refreshing.get() {
            app.rehome.rerun.settle_test_job();
        }
        app.rehome.rerun.show(ui, &host, DONOR, metrics_version);
    });
    h.set_size(egui::vec2(960.0, 960.0));
    h.run_ok();
    h.get_by_label(RUN_SORTER);

    {
        let mut session = host.session().write().unwrap();
        session.provider.has_shanks = false;
        *session.provider.raw_file_gate.lock().unwrap() = Some((started_tx, release_rx));
    }
    refreshing.set(true);
    h.get_by_label("Refresh Preflight").click();
    h.step();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    h.step();
    h.get_by_label(RUN_SORTER).click();
    h.step();
    assert_eq!(
        executor_calls.load(Ordering::Relaxed),
        0,
        "must not launch a fresh sorter on the old crop while refresh is pending"
    );

    release_tx.send(()).unwrap();
    refreshing.set(false);
    h.run_ok();
    h.get_by_label("Preflight: rerun requires verified shank metadata or explicit raw columns");
    assert_eq!(executor_calls.load(Ordering::Relaxed), 0);
}

#[cfg(unix)]
#[test]
fn gui_can_preview_and_accept_fresh_propose_rerun_proposal() {
    use serde_json::{json, Value};
    use sorrel_data::{
        proposals::{self, Outcome},
        serve::{handle_line, Env},
        AgentPolicy,
    };
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let raw_path = dir.path().join("raw.bin");
    let mut samples = vec![0f32; 80_000];
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..80u64 {
        let t = 6000 + i * 100;
        times[0].push(SampleIndex(t));
        let dest_t = 6025 + i * 100;
        times[1].push(SampleIndex(dest_t));
        for dt in -2i64..=2 {
            let w = if dt == 0 { -5.0 } else { 1.0 };
            let f0 = (t as i64 + dt) as usize * 4;
            let f1 = (dest_t as i64 + dt) as usize * 4;
            samples[f0] += w;
            samples[f1] += w;
        }
    }
    std::fs::write(&raw_path, bytemuck::cast_slice::<_, u8>(&samples)).unwrap();

    struct MiniRec {
        path: PathBuf,
        times: [Vec<SampleIndex>; 2],
        samples: Vec<f32>,
    }
    impl DataProvider for MiniRec {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            1000.0
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(20_000)
        }
        fn n_channels(&self) -> u32 {
            4
        }
        fn n_clusters(&self) -> u32 {
            2
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            &self.times[c.idx()]
        }
        fn initial_labels(&self) -> Vec<u8> {
            vec![0, 0]
        }
        fn has_trace(&self) -> bool {
            true
        }
        fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
            let at = start.0 as usize * 4;
            TraceSlice {
                start,
                n_channels: 4,
                samples: TraceSamples::F32(&self.samples[at..at + len as usize * 4]),
            }
        }
        fn raw_file(&self) -> Option<RawFile> {
            Some(RawFile {
                path: self.path.clone(),
                dtype: TraceDtype::F32,
                offset: 0,
                hp_filtered: true,
            })
        }
        fn phy_dir(&self) -> Option<&Path> {
            self.path.parent()
        }
        fn session_span(&self) -> sorrel_io::SessionSpan {
            20_000u64.into()
        }
    }
    impl HasGeometry for MiniRec {
        fn channel_positions(&self) -> &[[f32; 2]] {
            &[[0., 0.], [0., 20.], [0., 40.], [0., 60.]]
        }
        fn channel_shanks(&self) -> &[u32] {
            &[1, 1, 1, 1]
        }
        fn channel_map(&self) -> &[sorrel_io::ChannelId] {
            &[
                sorrel_io::ChannelId(0),
                sorrel_io::ChannelId(1),
                sorrel_io::ChannelId(2),
                sorrel_io::ChannelId(3),
            ]
        }
    }
    impl ApplyPhyLabel for MiniRec {
        fn label_from_op(op: PhyLabelOp) -> u8 {
            op as u8
        }
    }

    let script = r#"#!/bin/sh
exec python3 - "$@" <<'PY'
import json, sys
plan = json.load(open(sys.argv[sys.argv.index('--plan') + 1]))
p = plan['provenance']
q = {k:p[k] for k in ('dataset_identity','raw_path','sample_rate_hz','pad_start','pad_end','segment_index','sorter','requested_device','preprocessing_owner')}
q.update(plan_id=plan['plan_id'],channel_raw_cols=[c['raw_col'] for c in p['channels']],sorter_version='fixture',resolved_device='cpu',effective_params_json=p['effective_sorter_params_json'])
def unit(k, frames):
    return dict(unit_id=k, crop_frames=sorted(t-p['pad_start'] for t in frames), peak_raw_col=0)
units = [unit(7, list(range(6000,14000,200))+list(range(6025,14000,100))),unit(8,range(6100,14000,200))]
json.dump(dict(provenance=q,units=units),open(sys.argv[sys.argv.index('--out')+1],'w'))
PY
"#;
    let interp = dir.path().join("interpreter");
    std::fs::write(&interp, script).unwrap();
    std::fs::set_permissions(&interp, std::fs::Permissions::from_mode(0o700)).unwrap();

    let session = Session::in_memory(MiniRec {
        path: raw_path,
        times,
        samples,
    });
    let mut app = SorrelApp::new(session, |_| "unsorted");
    app.set_save_dir(dir.path().to_path_buf(), false);
    app.host.set_policy(AgentPolicy::ProposeOnly);

    fn label_fn(_: &u8) -> &'static str {
        "unsorted"
    }
    let mut env =
        Env::new(dir.path(), false, label_fn as fn(&u8) -> &'static str).with_sorter_python(interp);
    let call = |env: &mut Env<fn(&u8) -> &'static str>,
                id: u64,
                name: &str,
                args: Value|
     -> Value {
        let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}});
        let resp = handle_line(&app.host, env, &req.to_string()).unwrap();
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let txt = resp["result"]["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(txt).unwrap()
    };
    let crop = json!({
        "donor": 0, "sorter": "simple", "start_s": 5, "duration_s": 10,
        "max_channels": 4, "radius_um": 65
    });
    let report = call(&mut env, 1, "rerun_crop", crop);
    let cand = report["candidates"][0]["candidate"]
        .as_str()
        .unwrap()
        .to_owned();
    let queued = call(&mut env, 2, "propose_rerun", json!({"candidate": cand}));
    let prop_id = queued["id"].as_u64().unwrap();

    let prop = app
        .host
        .proposals()
        .into_iter()
        .find(|p| p.id == prop_id)
        .unwrap();
    assert!(prop.is_rerun_rehome());
    assert!(describe_proposal(&prop).contains("rehome 40 core spikes from 0 into 1"));

    // Fresh rerun proposal must preview cleanly in GUI without reporting stale.
    app.apply_view_action(ViewAction::PreviewSplit(prop_id));
    assert!(
        app.preview_split.is_some(),
        "fresh rerun proposal must preview"
    );

    // Accepting through the GUI must run accept_rerun atomically, NOT mark Superseded!
    app.apply_view_action(ViewAction::Decide {
        id: prop_id,
        accept: true,
    });
    assert!(app.error.is_none(), "GUI accept failed: {:?}", app.error);
    assert_eq!(app.host.read().spike_times(ClusterId(1)).len(), 120);
    assert_eq!(app.host.read().spike_times(ClusterId(0)).len(), 40);
    assert_eq!(app.selected_clusters(), &[ClusterId(1)]);
    let log = proposals::read_log(dir.path());
    assert_eq!(log[0].outcome, Outcome::Accepted);
}
