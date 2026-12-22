//! Opt in at startup with `SORREL_PROFILE_FRAMES_JSON=frame_profile.json`.
//! With no script, use the app normally and close it to flush. Set
//! `SORREL_PROFILE_BENCH_SCRIPT=scaling` (or `scaling:100` for 100 cycles)
//! to replay the read-only benchmark on the active dataset and flush when done.
//!
//! Schema 1: `frames` is the chronological tail of `capacity` completed UI
//! frames; `dropped` counts evictions. `stages` summarizes non-null observations
//! (integer µs, nearest-rank percentiles, arithmetic mean; empty stats are null).
//! Each row retains dataset spikes/channels, maximum selected vertices per
//! populated projection (all input rows for contours), populated panel count,
//! selected input rows, lasso population, raster/scene points, trace samples per
//! channel and actual filter path. `backend_mode` describes drawing, not filtering.
//! `adapter` is null for CPU, otherwise identifies the wgpu device and driver.
//! `trace_by_backend` separates successful WGSL filters from CPU filters
//! even when the latter are subsequently drawn by wgpu. A scripted cycle
//! retains 14 completed interactions (not loading/spinner repaints). Without
//! a script, every completed root frame is retained. The headless CPU path
//! draws the plot layers into software images; timing excludes egui chrome
//! tessellation, platform presentation, and any screenshot readback.
//!
//! Timings are overlapping wall latencies, **not** additive GPU kernel times.
//! Total starts at root UI entry. Draws start at the pane (first request for
//! asynchronous feature builds) and end at the shared frame completion fence
//! on wgpu, or after CPU painting without a GPU. Includes queue and callback
//! scheduling, not display scanout. Cluster switches end at ready view state;
//! lasso measures the actual hit loop, excluding worker scheduling. Pending,
//! superseded and cached filter requests are not zero-duration observations.

mod script;
mod software;
pub(crate) use script::Script;
pub(crate) use software::{dots, orbit_image, trace_image};

use egui_wgpu::{CallbackResources, CallbackTrait, RenderState};
use serde::Serialize;
use sorrel_data::Session;
use sorrel_gpu::completion::Completion;
use sorrel_io::{ClusterId, DataProvider};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const CAPACITY: usize = 4096;

#[derive(Default, Clone, Copy, Serialize)]
struct Sample {
    spikes: usize,
    channels: u32,
    selected_spikes: usize,
    scatter_points: usize,
    scatter_panels: usize,
    feature_basis: Option<&'static str>,
    contours: bool,
    lasso_points: usize,
    lasso_hits: usize,
    scene3d_points: usize,
    raster_points: usize,
    trace_samples: u32,
    trace_start: u64,
    trace_backend_mode: Option<&'static str>,
    trace_filter: Option<&'static str>,
    cluster_switch_us: Option<u64>,
    scatter_build_and_draw_us: Option<u64>,
    trace_filter_and_draw_us: Option<u64>,
    lasso_hit_test_us: Option<u64>,
    scene3d_orbit_draw_us: Option<u64>,
    raster_draw_us: Option<u64>,
    total_frame_us: u64,
}

#[derive(Default, Serialize)]
struct Stats {
    count: usize,
    min_us: Option<u64>,
    p50_us: Option<u64>,
    p95_us: Option<u64>,
    p99_us: Option<u64>,
    max_us: Option<u64>,
    mean_us: Option<f64>,
}

fn stats(values: impl Iterator<Item = u64>) -> Stats {
    let mut v: Vec<_> = values.collect();
    let n = v.len();
    if n == 0 {
        return Stats::default();
    }
    v.sort_unstable();
    let rank = |p: usize| Some(v[(n * p).div_ceil(100) - 1]);
    Stats {
        count: n,
        min_us: v.first().copied(),
        max_us: v.last().copied(),
        p50_us: rank(50),
        p95_us: rank(95),
        p99_us: rank(99),
        mean_us: Some(v.iter().map(|&x| x as f64).sum::<f64>() / n as f64),
    }
}

struct Ring {
    rows: VecDeque<Sample>,
    dropped: usize,
}

impl Ring {
    fn push(&mut self, row: Sample) {
        if self.rows.len() == CAPACITY {
            self.rows.pop_front();
            self.dropped += 1;
        }
        self.rows.push_back(row);
    }

    fn summary(&self) -> serde_json::Value {
        let v = &self.rows;
        serde_json::json!({
            "total_frame_us": stats(v.iter().map(|r| r.total_frame_us)),
            "cluster_switch_us": stats(v.iter().filter_map(|r| r.cluster_switch_us)),
            "scatter_build_and_draw_us": stats(v.iter().filter_map(|r| r.scatter_build_and_draw_us)),
            "trace_filter_and_draw_us": stats(v.iter().filter_map(|r| r.trace_filter_and_draw_us)),
            "lasso_hit_test_us": stats(v.iter().filter_map(|r| r.lasso_hit_test_us)),
            "scene3d_orbit_draw_us": stats(v.iter().filter_map(|r| r.scene3d_orbit_draw_us)),
            "raster_draw_us": stats(v.iter().filter_map(|r| r.raster_draw_us)),
        })
    }

    fn trace_stats(&self, backend: &str) -> Stats {
        stats(
            self.rows
                .iter()
                .filter(|r| r.trace_backend_mode == Some(backend))
                .filter_map(|r| r.trace_filter_and_draw_us),
        )
    }
}

#[derive(Clone, Copy)]
struct Frame {
    start: Instant,
    scatter: Option<Instant>,
    trace: Option<Instant>,
    raster: Option<Instant>,
    scene: Option<Instant>,
    row: Sample,
}

impl Frame {
    fn finish(mut self, ring: &Mutex<Ring>) {
        let end = Instant::now();
        let us = |start| end.duration_since(start).as_micros() as u64;
        self.row.total_frame_us = end.duration_since(self.start).as_micros() as u64;
        self.row.scatter_build_and_draw_us = self.scatter.map(us);
        self.row.trace_filter_and_draw_us = self.trace.map(us);
        self.row.raster_draw_us = self.raster.map(us);
        self.row.scene3d_orbit_draw_us = self.scene.map(us);
        ring.lock().unwrap().push(self.row);
    }
}

#[derive(Default)]
struct Pending {
    selection: Option<u64>,
    switch: Option<Instant>,
    feature: Option<(u64, Instant)>,
}

struct Active {
    frame: Frame,
    pending: Pending,
    waiting: bool,
    feature_waiting: bool,
    scripted: bool,
    step_ready: bool,
    last_step: bool,
    software: bool,
}

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}

#[inline]
pub(crate) fn enabled() -> bool {
    ENABLED.get()
}

#[inline]
pub(crate) fn software() -> bool {
    enabled() && ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|a| a.software))
}

#[inline]
fn update(f: impl FnOnce(&mut Active)) {
    if enabled() {
        ACTIVE.with_borrow_mut(|a| f(a.as_mut().unwrap()));
    }
}

/// Results in inactive pop-outs don't belong to the selected dataset.
pub(crate) fn inactive_tab(f: impl FnOnce()) {
    let active = ENABLED.replace(false);
    f();
    ENABLED.set(active);
}

fn selection_key<P: DataProvider>(session: &Session<P>, ids: &[ClusterId]) -> u64 {
    let mut hash = std::hash::DefaultHasher::new();
    std::ptr::hash(session, &mut hash);
    ids.hash(&mut hash);
    hash.finish()
}

/// View actions run after the old panels have painted. Start this switch
/// now, but don't credit the old geometry as a ready view of the new ids.
pub(crate) fn after_actions<P: DataProvider>(session: &Session<P>, ids: &[ClusterId]) {
    update(|a| {
        let key = selection_key(session, ids);
        if a.pending.selection != Some(key) {
            a.pending.selection = Some(key);
            a.pending.switch = (!ids.is_empty()).then(Instant::now);
            a.pending.feature = None;
            a.waiting = true;
        }
    });
}

pub(crate) fn selection<P: DataProvider>(session: &Session<P>, ids: &[ClusterId]) {
    update(|a| {
        let key = selection_key(session, ids);
        if a.pending.selection != Some(key) {
            a.pending.switch = (!ids.is_empty()).then(Instant::now);
            a.pending.selection = Some(key);
            a.pending.feature = None;
        }
        let r = &mut a.frame.row;
        r.spikes = session.cluster_index().n_spikes();
        r.channels = session.provider.n_channels();
        r.selected_spikes = ids.iter().map(|&c| session.spike_times(c).len()).sum();
    });
}

/// A selection-dependent pane still has a worker result or upload outstanding.
#[inline]
pub(crate) fn view_pending() {
    update(|a| a.waiting = true);
}

pub(crate) fn feature_request(key: impl Hash) {
    update(|a| {
        let mut h = std::hash::DefaultHasher::new();
        key.hash(&mut h);
        let id = h.finish();
        if a.pending.feature.is_none_or(|(k, _)| k != id) {
            a.pending.feature = Some((id, Instant::now()));
        }
        a.feature_waiting = true;
    });
}

pub(crate) fn scatter(points: usize, panels: usize, basis: &'static str, contours: bool) {
    update(|a| {
        a.feature_waiting = false;
        a.frame.scatter = a.pending.feature.take().map(|(_, start)| start);
        a.frame.row.scatter_points = points;
        a.frame.row.scatter_panels = panels;
        a.frame.row.feature_basis = Some(basis);
        a.frame.row.contours = contours;
    });
}

pub(crate) fn scene(points: usize) {
    update(|a| {
        a.feature_waiting = false;
        a.frame.scene = a.pending.feature.take().map(|(_, start)| start);
        a.frame.row.scene3d_points = points;
    });
}

pub(crate) fn lasso(us: u64, points: usize, hits: usize) {
    update(|a| {
        a.frame.row.lasso_hit_test_us = Some(us);
        a.frame.row.lasso_points = points;
        a.frame.row.lasso_hits = hits;
    });
}

pub(crate) fn trace(start: Instant, offset: u64, samples: u32, gpu: bool, filter: &'static str) {
    update(|a| {
        a.frame.trace = Some(start);
        a.frame.row.trace_start = offset;
        a.frame.row.trace_samples = samples;
        a.frame.row.trace_filter = Some(filter);
        a.frame.row.trace_backend_mode = Some(if gpu { "wgpu" } else { "cpu_fallback" });
    });
}

pub(crate) fn raster(start: Instant, points: usize) {
    update(|a| {
        a.frame.raster = Some(start);
        a.frame.row.raster_points = points;
    });
}

// Reuse the same paint marker. The timing ring and UI probes allocate nothing
// per frame; wgpu itself boxes its completion callback once per submission.
struct Fence {
    completion: Arc<Completion>,
    ring: Arc<Mutex<Ring>>,
    next: Arc<Mutex<Option<Frame>>>,
}

impl CallbackTrait for Fence {
    fn finish_prepare(
        &self,
        _: &wgpu::Device,
        _: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        _: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(frame) = self.next.lock().unwrap().take() {
            let ring = self.ring.clone();
            self.completion.track(encoder, move || frame.finish(&ring));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        _: &mut wgpu::RenderPass<'static>,
        _: &CallbackResources,
    ) {
    }
}

pub(crate) struct Profile {
    path: PathBuf,
    script: Option<String>,
    pending: Pending,
    ring: Arc<Mutex<Ring>>,
    discarded: Option<Active>,
    next: Arc<Mutex<Option<Frame>>>,
    gpu: Option<(Arc<Completion>, egui::PaintCallback)>,
    adapter: serde_json::Value,
    finished: bool,
    flush_next: bool,
}

impl Profile {
    pub(crate) fn from_env() -> Option<Box<Self>> {
        let path = std::env::var_os("SORREL_PROFILE_FRAMES_JSON").filter(|p| !p.is_empty())?;
        Some(Box::new(Self::new(
            path.into(),
            std::env::var("SORREL_PROFILE_BENCH_SCRIPT").ok(),
        )))
    }

    fn new(path: PathBuf, script: Option<String>) -> Self {
        Self {
            path,
            script,
            pending: Pending::default(),
            discarded: None,
            ring: Arc::new(Mutex::new(Ring {
                rows: VecDeque::with_capacity(CAPACITY),
                dropped: 0,
            })),
            next: Arc::default(),
            gpu: None,
            adapter: serde_json::Value::Null,
            finished: false,
            flush_next: false,
        }
    }

    pub(crate) fn begin(&mut self, rs: Option<&RenderState>) {
        if self.flush_next {
            self.finish();
        }
        if self.finished {
            return;
        }
        if let Some(rs) = rs.filter(|_| self.gpu.is_none()) {
            let info = rs.adapter.get_info();
            self.adapter = serde_json::json!({"name":info.name, "driver":info.driver,
                "driver_info":info.driver_info, "backend":format!("{:?}",info.backend),
                "device_type":format!("{:?}",info.device_type), "vendor":info.vendor,"device":info.device});
            let completion = Arc::new(Completion::new(&rs.device));
            let marker = egui_wgpu::Callback::new_paint_callback(
                egui::Rect::NOTHING,
                Fence {
                    completion: completion.clone(),
                    ring: self.ring.clone(),
                    next: self.next.clone(),
                },
            );
            self.gpu = Some((completion, marker));
        }
        ENABLED.set(true);
        if let Some(active) = self.discarded.take() {
            ACTIVE.set(Some(active));
            return;
        }
        ACTIVE.set(Some(Active {
            frame: Frame {
                start: Instant::now(),
                scatter: None,
                trace: None,
                raster: None,
                scene: None,
                row: Sample::default(),
            },
            pending: std::mem::take(&mut self.pending),
            waiting: false,
            feature_waiting: false,
            scripted: script::cycles(self.script.as_deref()).is_some(),
            step_ready: false,
            last_step: false,
            software: self.gpu.is_none(),
        }));
    }

    pub(crate) fn end(&mut self, ui: &egui::Ui) {
        if self.finished {
            return;
        }
        ENABLED.set(false);
        let mut a = ACTIVE.take().unwrap();
        if ui.ctx().will_discard() {
            self.discarded = Some(a);
            return;
        }
        if !a.waiting && !a.feature_waiting && a.frame.row.channels != 0 {
            a.pending.feature = None;
            a.frame.row.cluster_switch_us = a
                .pending
                .switch
                .take()
                .map(|t| t.elapsed().as_micros() as u64);
        }
        self.flush_next = a.last_step;
        self.pending = a.pending;
        if a.scripted && !a.step_ready {
            return;
        }
        if let Some((_, marker)) = &mut self.gpu {
            *self.next.lock().unwrap() = Some(a.frame);
            marker.rect = ui.clip_rect();
            ui.painter().add(marker.clone());
        } else {
            a.frame.finish(&self.ring);
        }
    }

    pub(crate) fn flush(&self) -> anyhow::Result<()> {
        if let Some((gpu, _)) = &self.gpu {
            gpu.drain()?;
        }
        let ring = self.ring.lock().unwrap();
        let path = &self.path;
        let folder = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        std::fs::create_dir_all(folder)?;
        let mut out = tempfile::NamedTempFile::new_in(folder)?;
        // The last tab can close before the window, leaving launcher frames.
        let last = ring
            .rows
            .iter()
            .rev()
            .find(|r| r.channels != 0 || r.spikes != 0);
        serde_json::to_writer_pretty(
            &mut out,
            &serde_json::json!({
                "schema_version":1, "scenario":self.script, "capacity":CAPACITY, "dropped":ring.dropped,
                "backend_mode":if self.gpu.is_some() { "wgpu" } else { "cpu_fallback" },
                "adapter": self.adapter, "spikes":last.map(|r|r.spikes), "channels":last.map(|r|r.channels),
                "frames":ring.rows, "stages":ring.summary(),
                "trace_by_backend": {
                    "wgpu":ring.trace_stats("wgpu"),
                    "cpu_fallback":ring.trace_stats("cpu_fallback"),
                },
            }),
        )?;
        out.persist(path)?;
        Ok(())
    }

    pub(crate) fn finish(&mut self) {
        if !self.finished {
            match self.flush() {
                Ok(()) => self.finished = true,
                Err(e) => log::error!("writing frame profile {}: {e}", self.path.display()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_waits_for_other_panes_and_launcher_keeps_scale() {
        let (session, dir) = crate::waveform_view::stored_test::session(5);
        let mut profile = Profile::new(dir.path().join("frame_profile.json"), None);
        let ctx = egui::Context::default();
        for frame in 0..3 {
            let _ = ctx.run_ui(Default::default(), |ui| {
                profile.begin(None);
                if frame < 2 {
                    selection(&session, &[ClusterId(0)]);
                    if frame == 0 {
                        view_pending();
                    }
                    feature_request(1);
                    scatter(5, 16, "PC", false);
                }
                profile.end(ui);
            });
        }
        profile.flush().unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(profile.path).unwrap()).unwrap();
        assert!(json["frames"][0]["cluster_switch_us"].is_null());
        assert!(json["frames"][1]["cluster_switch_us"].is_u64());
        assert_eq!(json["spikes"], 5);
        assert_eq!(json["channels"], session.provider.n_channels());
    }

    #[test]
    fn software_marker_overlapping_left_edge_survives_at_2x() {
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(2.0);
        let output = ctx.run_ui(Default::default(), |ui| {
            dots(
                ui.painter(),
                egui::Rect::from_min_size(egui::pos2(10., 10.), egui::vec2(8., 8.)),
                1.,
                std::iter::once((egui::pos2(9.75, 14.), u32::MAX)),
            );
        });
        assert!(output.textures_delta.set.iter().any(|(_, delta)| {
            let egui::ImageData::Color(image) = &delta.image;
            image.size == [16, 16] && image[(0, 8)] == egui::Color32::WHITE
        }));
    }

    /// An informational paired microbenchmark, not a scheduler-sensitive
    /// timing threshold. Hold the borrow across the probes so accidental
    /// access to the frame, even a read, fails deterministically.
    #[test]
    fn disabled_probes_bypass_frame_state() {
        use std::hint::black_box;
        assert!(!enabled());
        ACTIVE.with_borrow_mut(|state| {
            assert!(state.is_none());
            let batch = |instrument: bool| {
                let start = Instant::now();
                for i in 0..1000 {
                    black_box(i);
                    if instrument {
                        if enabled() {
                            feature_request(i);
                            scatter(i, 16, "PC", false);
                        }
                        scene(i);
                        black_box(enabled().then(Instant::now));
                        black_box(enabled().then(Instant::now));
                    }
                    for j in 0..32 {
                        black_box(j);
                        if instrument {
                            black_box(software());
                        }
                    }
                }
                start.elapsed().as_nanos() as i64
            };
            let mut deltas = [0; 101];
            for (i, d) in deltas.iter_mut().enumerate() {
                let first = batch(i % 2 == 0);
                let second = batch(i % 2 != 0);
                *d = if i % 2 == 0 {
                    first - second
                } else {
                    second - first
                };
            }
            deltas.sort_unstable();
            eprintln!(
                "disabled probes: median paired delta {:.1} ns/frame",
                deltas[50] as f64 / 1000.0
            );
        });
    }

    #[test]
    fn nearest_rank_and_wraparound() {
        let mut ring = Ring {
            rows: VecDeque::with_capacity(CAPACITY),
            dropped: 0,
        };
        let cap = ring.rows.capacity();
        for i in 0..=CAPACITY {
            ring.push(Sample {
                total_frame_us: i as u64,
                ..Default::default()
            });
        }
        assert_eq!(ring.rows.capacity(), cap);
        assert_eq!(ring.dropped, 1);
        assert_eq!(ring.rows.front().unwrap().total_frame_us, 1);
        let s = ring.summary();
        assert!(s["lasso_hit_test_us"]["mean_us"].is_null());
        let v = stats((1..=100).rev());
        assert_eq!(
            (v.p50_us, v.p95_us, v.p99_us, v.mean_us),
            (Some(50), Some(95), Some(99), Some(50.5))
        );
    }
}
