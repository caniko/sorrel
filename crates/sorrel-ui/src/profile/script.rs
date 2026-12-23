//! A private set of view caches: no changes to the user's selection, layout,
//! preferences or journal. Never request a split, only its polygon preview.
use crate::brush::Brushes;
use crate::feature_view::{feature_view, FeatureViewState, ViewMode};
use crate::jobs::{read, JobCtx};
use crate::prefs::{FeatureBasis, FeatureDisplayMode, FeatureParams};
use crate::views::{raster_view, RasterCache};
use crate::widgets::{trace_view, TraceCache, TraceDisplay};
use sorrel_data::Session;
use sorrel_io::{ClusterId, DataProvider};
use sorrel_render::{GpuTracePreproc, TracePreproc};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

pub(super) fn cycles(name: Option<&str>) -> Option<usize> {
    match name? {
        "scaling" => Some(1),
        s => s.strip_prefix("scaling:")?.parse().ok().filter(|n| *n > 0),
    }
}

#[derive(Default)]
pub(crate) struct Script {
    remaining: usize,
    step: usize,
    started: Option<Instant>,
    features: FeatureViewState,
    params: FeatureParams,
    trace: TraceCache,
    raster: RasterCache,
    brushes: Brushes,
}

impl Script {
    pub(crate) fn from_env() -> Option<Box<Self>> {
        std::env::var_os("SORREL_PROFILE_FRAMES_JSON").filter(|p| !p.is_empty())?;
        let name = std::env::var("SORREL_PROFILE_BENCH_SCRIPT").ok()?;
        let remaining = cycles(Some(&name))?;
        Some(Box::new(Self {
            remaining,
            raster: RasterCache::new(),
            ..Default::default()
        }))
    }

    pub(crate) fn run<P: DataProvider>(
        &mut self,
        ui: &mut egui::Ui,
        session: &Arc<RwLock<Session<P>>>,
        gpu: Option<&GpuTracePreproc>,
    ) -> bool {
        if self.remaining == 0 || !super::enabled() {
            return false;
        }
        let s = read(session);
        let mut live = (0..s.n_clusters())
            .map(ClusterId)
            .filter(|&c| !s.spike_times(c).is_empty());
        let Some(first) = live.next() else {
            log::error!("scaling requires a non-empty dataset");
            super::update(|a| a.last_step = true);
            ui.ctx().request_repaint();
            return false;
        };
        let second = live.next().unwrap_or(first);
        let third = live.next().unwrap_or(first);
        let ids = [match self.step {
            0 => first,
            1 => second,
            _ => third,
        }];
        super::selection(&s, &ids);
        let entering = self.started.is_none();
        let elapsed = self.started.get_or_insert_with(Instant::now).elapsed();
        if elapsed > Duration::from_secs(30) {
            log::error!(
                "scaling step {} timed out; flushing incomplete profile",
                self.step
            );
            super::update(|a| a.last_step = true);
            ui.ctx().request_repaint();
            return false;
        }
        match self.step {
            0..=9 => {
                if entering {
                    self.params.basis = match self.step {
                        7 => FeatureBasis::Energy4Ch,
                        8 => FeatureBasis::Peak4Ch,
                        9 => FeatureBasis::Valley4Ch,
                        _ => FeatureBasis::Pc2Ch,
                    };
                    self.params.display_mode = if self.step == 3 {
                        FeatureDisplayMode::Contours
                    } else {
                        FeatureDisplayMode::Points
                    };
                    self.features.mode = if matches!(self.step, 5 | 6) {
                        ViewMode::Three
                    } else {
                        ViewMode::Two
                    };
                    match self.step {
                        4 => self.features.profile_polygon(),
                        5 => self.features.cancel_lasso(),
                        6 => self.features.view3d.orbit.yaw += 0.35,
                        _ => (),
                    }
                }
                let jobs = JobCtx {
                    session: session.clone(),
                    egui: ui.ctx().clone(),
                };
                feature_view(
                    ui,
                    &s,
                    &ids,
                    &mut self.features,
                    &mut self.params,
                    &jobs,
                    TracePreproc::Off,
                    &[],
                    &[],
                    false,
                    &mut self.brushes,
                    None,
                    (0, 1024),
                );
            }
            10..=12 => {
                let (offset, len) = [(0, 2048), (512, 2048), (768, 1024)][self.step - 10];
                trace_view(
                    ui,
                    &s,
                    offset,
                    len,
                    512,
                    TracePreproc::HpAndCmr(300.0),
                    gpu,
                    &[],
                    TraceDisplay::default(),
                    &[],
                    &mut self.trace,
                    &mut self.brushes,
                );
            }
            _ => {
                raster_view(
                    ui,
                    &s,
                    &ids,
                    (768, 1024),
                    &mut self.raster,
                    (&[], 0),
                    &mut 0,
                    &mut self.brushes,
                );
            }
        }
        // A worker's done bit alone isn't sufficient: the UI must have consumed
        // the matching result and painted the pane before advancing the state.
        super::update(|a| {
            let f = &a.frame;
            a.step_ready = match self.step {
                4 => f.row.lasso_hit_test_us.is_some(),
                5 | 6 => f.scene.is_some(),
                10..=12 => f.trace.is_some(),
                13 => f.raster.is_some(),
                _ => f.scatter.is_some(),
            };
            if a.step_ready && !ui.ctx().will_discard() {
                self.step += 1;
                self.started = None;
                if self.step == 14 {
                    self.step = 0;
                    self.remaining -= 1;
                    a.last_step = self.remaining == 0;
                }
            }
        });
        ui.ctx().request_repaint();
        true
    }
}

#[test]
fn janus_pan_and_zoom_reach_raster() {
    let dir = tempfile::tempdir().unwrap();
    crate::waveform_view::janus_fixture::write_bundle(dir.path());
    let mut session = sorrel_data::open_janus(dir.path()).unwrap();
    sorrel_data::seed_janus(&mut session).unwrap();
    let session = Arc::new(RwLock::new(session));
    let mut script = Script {
        remaining: 1,
        step: 10,
        raster: RasterCache::new(),
        ..Default::default()
    };
    let mut profile = super::Profile::new(
        dir.path().join("frame_profile.json"),
        Some("scaling".into()),
    );
    let ctx = egui::Context::default();
    for _ in 0..4 {
        let _ = ctx.run_ui(Default::default(), |ui| {
            profile.begin(None);
            script.run(ui, &session, None);
            profile.end(ui);
        });
    }
    let ring = profile.ring.lock().unwrap();
    assert_eq!(ring.trace_stats("cpu_fallback").count, 3);
    assert_eq!(ring.rows[0].trace_filter, Some("janus_cmr"));
    assert!(ring.rows[3].raster_draw_us.is_some());
}
