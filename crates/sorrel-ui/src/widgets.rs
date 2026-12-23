use crate::brush::{BrushSource, Brushes, HoverSpike, SpikeBrush, TimeBrush};
use crate::theme::Theme;
use crate::views::{axes_data_rect, draw_axes};
use crate::wgpu_trace::TraceCallback;
use egui::{Color32, Sense, Stroke, Ui};
use sorrel_data::Session;
use sorrel_io::{ClusterId, DataProvider, SampleIndex};
use sorrel_render::{
    buffers::build_trace_with_backend, GpuTracePreproc, TracePreproc, TraceVertex,
};
use std::sync::Arc;

pub use crate::cluster_view::{cluster_table, ClusterColumn, ClusterTableState};

/// One selected cluster's spikes to mark on the trace.
/// phy TraceView display toggles: gain (`Ctrl+Alt+↑/↓`), origin (`Alt+O`),
/// channel labels (`Alt+L`) and whether every cluster's spikes are marked
/// (`Alt+S`) or only the selection's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceDisplay {
    pub gain: f32,
    pub flip: bool,
    pub labels: bool,
    pub all_spikes: bool,
}

impl Default for TraceDisplay {
    fn default() -> Self {
        Self {
            gain: 1.0,
            flip: false,
            labels: true,
            all_spikes: false,
        }
    }
}

pub struct TraceMarker<'a> {
    pub cluster: ClusterId,
    pub colour: Color32,
    /// Sorted spike times (global samples).
    pub times: &'a [SampleIndex],
    /// Peak channel row to draw the tick on; `None` = full height.
    pub channel: Option<usize>,
}

/// Navigation the user requested with the mouse on the trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceNav {
    /// Pan in samples (positive = later in the recording).
    pub pan: i64,
    /// Factor to divide the window length by (`> 1` zooms in).
    pub zoom: f32,
    /// Horizontal fraction of the view the zoom should pivot around.
    pub anchor: f32,
    /// phy: Ctrl+click picks the spike nearest this sample.
    pub pick: Option<u64>,
}

impl Default for TraceNav {
    fn default() -> Self {
        Self {
            pan: 0,
            zoom: 1.0,
            anchor: 0.5,
            pick: None,
        }
    }
}

/// Memo of the downsampled vertices for the current window, so the mmap
/// read plus LTTB run once per change instead of every frame.
#[derive(Default)]
pub struct TraceCache {
    /// `(window_start, window_len, target_points, hp bits, cmr, per-shank)`.
    key: Option<(u64, u32, usize, Option<u32>, bool, bool)>,
    verts: Arc<Vec<TraceVertex>>,
    /// Largest |sample| in `verts`; sets the gain.
    peak: f32,
    generation: u64,
    /// The spike a plain click picked, with the session version it was
    /// picked under. Re-written as the hover every frame until the next
    /// click, since hover lives one frame.
    pick: Option<(u64, HoverSpike)>,
    /// Allocated only for providers with a fitted model.
    pub(crate) janus: Option<Box<janus::State>>,
}

/// Trace view. CPU runs LTTB to bound point count; GPU draws one line strip
/// per channel via [`TraceCallback`] so we scale to Neuropixels-grade
/// `n_channels × points_per_channel` without choking the egui painter.
/// Selected clusters' spikes are ticked on their peak channel, the time
/// axis is labelled, and the mouse pans (drag / wheel) and zooms
/// (Ctrl-wheel / pinch).
#[allow(clippy::too_many_arguments)]
pub fn trace_view<P: DataProvider>(
    ui: &mut Ui,
    session: &Session<P>,
    window_start: u64,
    window_len: u32,
    target_points: usize,
    cfg: TracePreproc,
    gpu: Option<&GpuTracePreproc>,
    markers: &[TraceMarker<'_>],
    display: TraceDisplay,
    shanks: &[u32],
    cache: &mut TraceCache,
    brushes: &mut Brushes,
) -> Option<TraceNav> {
    let theme = Theme::from_ui(ui);
    let janus = if session.provider.generative().is_some() {
        let state = cache.janus.get_or_insert_with(Default::default);
        state.sync(session);
        let span = state.span();
        let target = target_points.min(ui.available_width().ceil().max(3.0) as usize);
        match state.frame(
            session,
            (window_start, window_len, target),
            cfg.has_cmr(),
            shanks,
            gpu,
        ) {
            Ok(frame) => {
                ui.label(format!("Residual energy: {:.6e} µV²", frame.residual_energy))
                    .on_hover_text("Sum of r² across all channels and samples in this window, before downsampling.");
                Some((frame, span))
            }
            Err(message) => {
                ui.colored_label(theme.danger, format!("Janus trace unavailable: {message}"));
                return None;
            }
        }
    } else {
        None
    };
    let avail = ui.available_size();
    let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme.plot_bg);

    let n_channels = session.provider.n_channels();
    if n_channels == 0 {
        return None;
    }

    let key = (
        window_start,
        window_len,
        target_points,
        cfg.hp().map(f32::to_bits),
        cfg.has_cmr(),
        !shanks.is_empty(),
    );
    // A remote guest's provider returns an empty window while the bytes
    // are in flight; keep the key unset so the window is rebuilt once they
    // land instead of caching the gap.
    let fetching = session.provider.pending_fetches() > 0;
    if janus.is_none() && (cache.key != Some(key) || fetching) {
        let start = SampleIndex(window_start);
        let started = crate::profile::enabled().then(std::time::Instant::now);
        let (verts, accelerated, samples) =
            build_trace_with_backend(session, start, window_len, target_points, cfg, gpu, shanks);
        if let Some(started) = started.filter(|_| !verts.is_empty() && !cfg.is_off()) {
            let filter = match (cfg.has_cmr(), cfg.hp().is_some()) {
                (true, true) => "cmr_hp",
                (true, false) => "cmr",
                _ => "hp",
            };
            crate::profile::trace(started, window_start, samples, accelerated, filter);
        }
        cache.peak = verts.iter().fold(0.0, |m, v| m.max(v.pos[1].abs()));
        cache.verts = Arc::new(verts);
        cache.generation = fresh_generation();
        cache.key = (!fetching).then_some(key);
    }
    let (verts, peak, generation) = match janus {
        Some((frame, _)) => (&frame.signal, frame.peak, frame.generation),
        None => (&cache.verts, cache.peak, cache.generation),
    };
    if verts.is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "no trace data",
            egui::FontId::proportional(14.0),
            theme.caption,
        );
        return None;
    }

    // Each channel's strip is contiguous in the buffer; total len = n_channels * pts.
    let points_per_channel = (verts.len() / n_channels as usize) as u32;
    let (t0, t_span) = if janus.is_some() {
        // Half-open, window-relative ticks, including on long recordings.
        (0.0, window_len as f32)
    } else {
        let t0 = verts[0].pos[0];
        (t0, (verts[verts.len() - 1].pos[0] - t0).max(1e-9))
    };

    // Channel separators + labels, painted on the egui side so they pick
    // up theming. Labels thin out when rows get shorter than the text.
    // The time strip sits below the plot and the channel labels in a 40 px
    // gutter left of it, so neither overprints the traces.
    let data = axes_data_rect(rect, false);
    let strip = data.width() >= 160.0 && data.height() >= 75.0;
    let plot = egui::Rect::from_min_max(
        egui::pos2(
            data.left() + 40.0,
            data.top() + if strip { 26.0 } else { 0.0 },
        ),
        data.right_bottom(),
    );
    if !plot.is_positive() {
        return None;
    }
    if let Some((_, Some((start, stop)))) = janus {
        let x = |sample: u64| {
            plot.left()
                + sample.saturating_sub(window_start).min(window_len as u64) as f32 / t_span
                    * plot.width()
        };
        let band = egui::Rect::from_x_y_ranges(x(start)..=x(stop), plot.y_range());
        if band.is_positive() {
            let colour = accent(ui);
            painter.rect_filled(band, 0.0, colour.gamma_multiply(0.16));
            for edge in [band.left(), band.right()] {
                painter.vline(edge, plot.y_range(), Stroke::new(1.0_f32, colour));
            }
        }
    }
    let row_h = plot.height() / n_channels as f32;
    let label_every = (15.0 / row_h).ceil().max(1.0) as u32;
    // Display row of a channel (rows count from the top).
    let row_of = |ch: u32| {
        if display.flip {
            n_channels - 1 - ch
        } else {
            ch
        }
    };
    for row in 0..n_channels {
        let ch = row_of(row);
        let y = plot.top() + row_h * row as f32;
        if row > 0 {
            painter.hline(plot.x_range(), y, Stroke::new(0.5_f32, theme.grid));
        }
        let center = y + row_h * 0.5;
        if display.labels
            && row % label_every == 0
            && center >= plot.top() + 7.0
            && center <= plot.bottom() - 7.0
        {
            painter.text(
                egui::pos2(plot.left() - 6.0, center),
                egui::Align2::RIGHT_CENTER,
                format!("{ch}"),
                egui::FontId::monospace(11.0),
                theme.text,
            );
        }
    }

    // Gain: the window's largest excursion spans one row, so spikes of a
    // few hundred counts stay visible (dtype full-scale flattened them).
    // ponytail: per-window auto-gain rescales while panning; add a gain
    // knob if users want it fixed.
    let row_clip_height = 2.0 / n_channels as f32;
    let amp_scale = row_clip_height * 0.5 / peak.max(f32::EPSILON) * display.gain;
    if strip && peak > 0.0 {
        let span_ms = if janus.is_some() {
            t_span * 1000.0 / session.provider.sample_rate()
        } else {
            t_span * 1000.0
        };
        crate::waveform_view::scale_bar(
            &painter,
            data.left_top() + egui::vec2(8.0, 21.0),
            plot.width() / span_ms,
            amp_scale * plot.height() * 0.5,
            janus.is_some(),
            &theme,
        );
        if let Some(hz) = cfg
            .hp()
            .filter(|_| janus.is_none() && data.width() >= 270.0)
        {
            painter.text(
                data.right_top() + egui::vec2(-6.0, 13.0),
                egui::Align2::RIGHT_CENTER,
                format!("HP {hz} Hz"),
                egui::FontId::proportional(11.0),
                theme.text,
            );
        }
    }

    let callback = TraceCallback {
        vertices: Arc::clone(verts),
        generation,
        n_channels,
        points_per_channel,
        t0,
        t_span,
        flip: display.flip,
        amp_scale,
        // Neutral so the slot-coloured markers (slot 0 is blue) stand out.
        color: if theme.dark {
            [0.745, 0.745, 0.745, 1.0]
        } else {
            [0.235, 0.235, 0.235, 1.0]
        },
    };
    if crate::profile::software() {
        crate::profile::trace_image(&painter, plot, &callback);
    } else {
        ui.painter()
            .add(eframe::egui_wgpu::Callback::new_paint_callback(
                plot, callback,
            ));
    }
    if let Some((frame, _)) = janus {
        // Only y uses the shared TracePipeline. Overlay strips have independent
        // LTTB ticks and footprints may cover just part of this window.
        frame.paint(
            &painter.with_clip_rect(plot),
            &theme,
            n_channels as usize,
            |v| {
                egui::pos2(
                    plot.left() + v.pos[0] / t_span * plot.width(),
                    plot.top()
                        + row_h * (row_of(v.channel) as f32 + 0.5)
                        + v.pos[1] * amp_scale * plot.height() * 0.5,
                )
            },
        );
        cache.janus.as_mut().unwrap().trace_cursor(
            ui,
            &resp,
            plot,
            (window_start, window_len),
            n_channels,
            display.flip,
        );
    }

    // Spike markers for the selection: a translucent band on the peak-channel
    // row with a solid tick through it. Brushed spikes get an ink tick on
    // top; every tick is a click target for the sticky pick below.
    let w_end = window_start + window_len as u64;
    let ink_colour = ink(theme.dark);
    // `(spike, x, tick top, tick bottom)`.
    let mut ticks: Vec<(HoverSpike, f32, f32, f32)> = Vec::new();
    let sr = session.provider.sample_rate().max(1.0);
    for m in markers {
        let lo = m.times.partition_point(|t| t.0 < window_start);
        let hi = m.times.partition_point(|t| t.0 < w_end);
        let brushed = brushes.spikes.as_ref().map_or(&[][..], |b| b.of(m.cluster));
        for (local, t) in m.times.iter().enumerate().take(hi).skip(lo) {
            // Time brush: fade outside the range, hide (and unpickable)
            // when `only`.
            let Some(fade) = time_alpha(brushes.time, t.0 as f32 / sr, 255) else {
                continue;
            };
            let fade = fade as f32 / 255.0;
            let colour = m.colour.gamma_multiply(fade);
            let stroke = Stroke::new(1.5_f32, colour);
            let x = plot.left() + (t.0 - window_start) as f32 / window_len as f32 * plot.width();
            let (y0, y1) = match m.channel {
                Some(ch) if (ch as u32) < n_channels => {
                    let y = plot.top() + row_h * row_of(ch as u32) as f32;
                    (y, y + row_h)
                }
                _ => (plot.top(), plot.bottom()),
            };
            let band = egui::Rect::from_min_max(egui::pos2(x - 2.5, y0), egui::pos2(x + 2.5, y1));
            painter.rect_filled(band, 0.0, colour.gamma_multiply(0.3));
            painter.line_segment([egui::pos2(x, y0), egui::pos2(x, y1)], stroke);
            if brushed.binary_search(&(local as u32)).is_ok() {
                painter.line_segment(
                    [egui::pos2(x, y0), egui::pos2(x, y1)],
                    Stroke::new(2.0_f32, ink_colour.gamma_multiply(fade)),
                );
            }
            let hover = HoverSpike {
                cluster: m.cluster,
                local: local as u32,
                sample: t.0,
            };
            ticks.push((hover, x, y0, y1));
        }
    }
    time_overlays(
        ui,
        &painter,
        plot,
        (window_start as f32 / sr, w_end as f32 / sr),
        brushes,
        sr,
    );

    // Outer rect: the plot's left edge and the pane's bottom, so the
    // x ticks land in the time strip under the plot.
    let axes_rect =
        egui::Rect::from_min_max(egui::pos2(plot.left(), rect.top()), rect.right_bottom());
    draw_axes(
        &painter,
        axes_rect,
        (window_start as f32 / sr, w_end as f32 / sr),
        (0.0, 0.0),
        "time (s)",
        "",
        &theme,
    );

    // Mouse navigation: drag or wheel pans, Ctrl-wheel / pinch zooms
    // around the pointer.
    let mut nav = TraceNav::default();
    if resp.dragged() {
        nav.pan -= (resp.drag_delta().x / plot.width() * window_len as f32) as i64;
    }
    if resp.hovered() {
        let (scroll, zoom, pointer) =
            ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta(), i.pointer.hover_pos()));
        let d = if scroll.x.abs() > scroll.y.abs() {
            scroll.x
        } else {
            scroll.y
        };
        nav.pan -= (d / plot.width() * window_len as f32) as i64;
        nav.zoom = zoom;
        if let Some(p) = pointer {
            nav.anchor = ((p.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        }
    }
    let m = ui.input(|i| i.modifiers);
    if resp.clicked() && m.command {
        if let Some(p) = resp.interact_pointer_pos() {
            let frac = ((p.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
            nav.pick = Some(window_start + (frac * window_len as f32) as u64);
        }
    } else if resp.clicked() && !m.any() {
        // A plain click on a tick picks that spike (within 4 px of the
        // tick), anything else drops the pick.
        let version = session.version();
        cache.pick = resp.interact_pointer_pos().and_then(|p| {
            let on_tick = ticks
                .iter()
                .map(|&(h, x, y0, y1)| (h, egui::pos2(x, p.y.clamp(y0, y1))));
            nearest_within(on_tick, p, 4.0).map(|h| (version, h))
        });
    }
    // Hover lives one frame: re-write the pick until the next click, unless
    // another view is hovering a spike.
    if cache.pick.is_some_and(|(v, h)| {
        v != session.version() || !markers.iter().any(|m| m.cluster == h.cluster)
    }) {
        cache.pick = None;
    }
    if let (Some((_, h)), None) = (cache.pick, brushes.hover_next) {
        brushes.hover_next = Some(h);
    }
    (nav.pan != 0 || nav.zoom != 1.0 || nav.pick.is_some()).then_some(nav)
}

/// Recording-local Janus state. Only the current component owns full evidence;
/// the queue is built on first use, not at recording open.
pub(crate) mod janus {
    mod edits;
    mod input;
    mod refit;

    use super::*;
    use crate::jobs::{Job, JobCtx, JobPoll};
    use crate::shortcuts::{Action, JanusAction, Scope};
    use edits::{Editor, Rescue};
    use sorrel_data::CurationCommand;
    use sorrel_io::janus::{Alternative, Component, Event};
    use sorrel_render::{build_janus_trace, JanusTrace, JanusTraceRequest};
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Layers {
        model: bool,
        footprints: bool,
        residual: bool,
    }

    impl Default for Layers {
        fn default() -> Self {
            Self {
                model: true,
                footprints: false,
                residual: true,
            }
        }
    }

    #[derive(PartialEq, Eq)]
    struct Key {
        version: u64,
        window: (u64, u32, usize),
        cmr: bool,
        gpu: bool,
        layers: Layers,
        preview: Option<(i64, u32)>,
    }

    pub(super) struct Frame {
        pub signal: Arc<Vec<TraceVertex>>,
        pub generation: u64,
        pub peak: f32,
        pub residual_energy: f64,
        model: Vec<TraceVertex>,
        residual: Vec<TraceVertex>,
        footprints: Vec<(ClusterId, Vec<TraceVertex>)>,
    }

    impl Frame {
        fn new(trace: JanusTrace) -> Self {
            let peak = trace
                .signal
                .iter()
                .chain(&trace.model)
                .chain(&trace.residual)
                .chain(trace.footprints.iter().flat_map(|(_, vertices)| vertices))
                .fold(0.0_f32, |m, v| m.max(v.pos[1].abs()));
            Self {
                signal: Arc::new(trace.signal),
                generation: fresh_generation(),
                peak,
                residual_energy: trace.residual_energy,
                model: trace.model,
                residual: trace.residual,
                footprints: trace.footprints,
            }
        }

        pub(super) fn paint(
            &self,
            painter: &egui::Painter,
            theme: &Theme,
            channels: usize,
            project: impl Fn(&TraceVertex) -> egui::Pos2,
        ) {
            let draw = |vertices: &[TraceVertex], colour: Color32, event: bool| {
                if vertices.is_empty() {
                    return;
                }
                for strip in vertices.chunks_exact(vertices.len() / channels) {
                    if event && strip.iter().all(|v| v.pos[1] == 0.0) {
                        continue;
                    }
                    if let [v] = strip {
                        painter.circle_filled(project(v), 1.5, colour);
                    } else {
                        painter.add(egui::Shape::line(
                            strip.iter().map(&project).collect(),
                            Stroke::new(1.25_f32, colour),
                        ));
                    }
                }
            };
            // A GPU line strip needs two points. A one-tick zoom is still data.
            if self.signal.len() == channels {
                draw(&self.signal, theme.text, false);
            }
            draw(&self.model, theme.good, false);
            draw(&self.residual, theme.warn, false);
            for (cluster, vertices) in &self.footprints {
                draw(vertices, crate::cluster_colour(*cluster), true);
            }
        }
    }

    #[derive(Default)]
    pub(crate) struct State {
        layers: Layers,
        shanks: Vec<u32>,
        frame: Option<(Key, Result<Frame, String>)>,
        open: bool,
        job: Option<Job<(), Queue>>,
        queue: Option<Queue>,
        selected: Option<Selection>,
        head: Option<u64>,
        requested: Option<JanusAction>,
        editor: Option<Editor>,
        note_unit: Option<i32>,
        rescue: Rescue,
        pending: Vec<CurationCommand>,
        pub(crate) refit: refit::Refit,
        error: Option<String>,
    }

    impl State {
        fn keys(&mut self, ui: &Ui, cfg: &mut TracePreproc) {
            // Only the focused Janus note editor may consume Apply Note while typing.
            if crate::settings::text_input_active(ui.ctx()) {
                return;
            }
            for action in crate::settings::consume(ui.ctx(), Scope::Janus) {
                if let Action::Janus(action) = action {
                    match action {
                        JanusAction::Cmr => *cfg = TracePreproc::from_flags(None, !cfg.has_cmr()),
                        JanusAction::Model => self.layers.model = !self.layers.model,
                        JanusAction::Footprints => self.layers.footprints = !self.layers.footprints,
                        JanusAction::Residual => self.layers.residual = !self.layers.residual,
                        edit => self.requested = Some(edit),
                    }
                }
            }
        }

        pub(crate) fn toolbar<P: DataProvider>(
            &mut self,
            ui: &mut Ui,
            cfg: &mut TracePreproc,
            session: &Session<P>,
            focused: Option<ClusterId>,
            window: (u64, u32),
        ) {
            self.keys(ui, cfg);
            let mut cmr = cfg.has_cmr();
            let theme = Theme::from_ui(ui);
            ui.horizontal_wrapped(|ui| {
                let hint = |id| crate::settings::hint(ui.ctx(), id);
                let band = if cmr { "Per-shank CMR" } else { "Spike band" };
                let band = format!("y: {band} [{}]", hint("janus.cmr"));
                let model = format!("Model ŷ [{}]", hint("janus.model"));
                let events = format!("Footprints [{}]", hint("janus.footprints"));
                let residual = format!("Residual [{}]", hint("janus.residual"));
                ui.toggle_value(&mut cmr, band)
                    .on_hover_text("Switch y between spike band and per-shank CMR. CMR is applied separately to y and the summed model.");
                ui.checkbox(&mut self.layers.model, egui::RichText::new(model).color(theme.good));
                ui.checkbox(&mut self.layers.footprints, events)
                    .on_hover_text("Template contributions by unit, coloured by current cluster.");
                ui.checkbox(&mut self.layers.residual, egui::RichText::new(residual).color(theme.warn))
                    .on_hover_text("r = y − ŷ; in CMR, r = C(y) − C(ŷ).");
                if ui.toggle_value(&mut self.open, "Components").changed() {
                    ui.ctx().request_repaint_of(egui::ViewportId::ROOT);
                }
                if let Some(selected) = &mut self.selected {
                    selected.preview_controls(ui);
                    if !self.open && selected.preview().is_some() {
                        selected.commit_button(ui, &mut self.requested);
                    }
                }
                self.pending_badge(ui);
                if !self.open {
                    self.refit.status(ui);
                }
                if self.can_rescue() {
                    ui.add_enabled_ui(!self.refit.busy(), |ui| {
                        self.rescue.controls(ui, session, focused, window, &mut self.requested);
                    });
                }
            });
            *cfg = TracePreproc::from_flags(None, cmr);
        }

        pub(super) fn span(&self) -> Option<(u64, u64)> {
            self.selected.as_ref().map(|s| s.span)
        }

        pub(super) fn frame<P: DataProvider>(
            &mut self,
            session: &Session<P>,
            window: (u64, u32, usize),
            cmr: bool,
            shanks: &[u32],
            gpu: Option<&GpuTracePreproc>,
        ) -> &Result<Frame, String> {
            let preview = self.selected.as_ref().and_then(Selection::preview);
            let key = Key {
                version: session.version(),
                window,
                cmr,
                gpu: gpu.is_some(),
                layers: self.layers,
                preview: preview.map(|alt| (alt.component_id, alt.alt_idx)),
            };
            if self.frame.as_ref().is_none_or(|(k, _)| *k != key) || self.shanks != shanks {
                self.shanks.clear();
                self.shanks.extend_from_slice(shanks);
                // Janus stores the spike band, so only the live grouped CMR
                // runs here. Don't count cached tiles or claim another HP.
                let started = (cmr && crate::profile::enabled()).then(std::time::Instant::now);
                let trace = build_janus_trace(
                    session,
                    JanusTraceRequest {
                        start: SampleIndex(window.0),
                        len: window.1,
                        target_points: window.2,
                        cmr,
                        shanks,
                        gpu,
                        preview,
                        model: self.layers.model,
                        residual: self.layers.residual,
                        footprints: self.layers.footprints,
                    },
                );
                if let (Some(start), Ok(tile)) = (started, &trace) {
                    if !tile.signal.is_empty() {
                        crate::profile::trace(
                            start,
                            window.0,
                            tile.samples,
                            tile.gpu_cmr,
                            "janus_cmr",
                        );
                    }
                }
                // Cache errors under the same key: never display a previous
                // window's traces or energy for a failed preview.
                self.frame = Some((key, trace.map(Frame::new)));
            }
            &self.frame.as_ref().unwrap().1
        }

        pub(crate) fn cancel(&mut self) {
            self.job = None;
        }

        #[cfg(test)]
        pub(crate) fn settle_test_job(&self) {
            if let Some(job) = &self.job {
                job.settle_test_job();
            }
        }

        pub(crate) fn side_panel<P: DataProvider>(
            &mut self,
            ui: &mut Ui,
            session: &Session<P>,
            jobs: &JobCtx<Session<P>>,
            window: (u64, u32),
            focused: Option<ClusterId>,
            cfg: &mut TracePreproc,
        ) -> Option<(u64, u32)> {
            if !self.open {
                self.cancel();
                return None;
            }
            self.keys(ui, cfg);
            let model = session.provider.generative().unwrap();
            egui::Panel::right(ui.id().with("janus-components"))
                .default_size(340.0)
                .size_range(260.0..=560.0)
                .resizable(true)
                .show_inside(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.heading("Components / Uncertainty");
                        if ui.small_button("Close").clicked() {
                            self.open = false;
                        }
                    });
                    self.refit.inspector(ui, session, &self.pending);
                    if self.notes(ui, session, window, focused) {
                        return None;
                    }
                    if self.queue.is_none() {
                        let job = self.job.get_or_insert_with(|| {
                            Job::spawn((), Arc::clone(&jobs.session), jobs.repaint(), Queue::load)
                        });
                        match job.poll_result() {
                            JobPoll::Pending => {
                                ui.spinner();
                                ui.weak(format!("Indexing {} components…", model.n_components()));
                                return None;
                            }
                            JobPoll::Disconnected => {
                                ui.colored_label(
                                    ui.visuals().error_fg_color,
                                    "Component index worker stopped.",
                                );
                                if ui.button("Retry").clicked() {
                                    self.cancel();
                                }
                                return None;
                            }
                            JobPoll::Ready(queue) => {
                                self.queue = Some(queue);
                                self.job = None;
                            }
                        }
                    }
                    let selected = self.selected.as_ref().map(|s| s.component.component_id);
                    let clicked = self.queue.as_mut().unwrap().ui(ui, selected);
                    let mut jump = None;
                    if let Some(id) = clicked {
                        self.select(session, id);
                        jump = self.selected.as_ref().map(|s| s.window);
                    }
                    if let Some(error) = &self.error {
                        ui.colored_label(ui.visuals().error_fg_color, error);
                    }
                    if let Some(s) = &mut self.selected {
                        ui.separator();
                        s.preview_controls(ui);
                        egui::ScrollArea::vertical()
                            .id_salt(("evidence", s.component.component_id))
                            .show(ui, |ui| {
                                self.refit.component(ui, session, &s.component);
                                s.actions(
                                    ui,
                                    session,
                                    &mut self.requested,
                                    &mut self.editor,
                                    !self.refit.busy(),
                                );
                                if s.details(ui) {
                                    self.layers.model = true;
                                    self.layers.residual = true;
                                    jump = Some(s.window);
                                }
                                ui.add_enabled_ui(!self.refit.busy(), |ui| {
                                    s.promotion(ui, session, &self.pending, &mut self.requested);
                                });
                            });
                    } else {
                        ui.weak("Select a component to jump to its span and inspect the evidence.");
                    }
                    jump
                })
                .inner
        }
    }

    fn active_events<'a, P: DataProvider>(
        session: &'a Session<P>,
        component: &Component,
    ) -> anyhow::Result<impl Iterator<Item = Event> + 'a> {
        let model = session.provider.generative().unwrap();
        let id = component.component_id;
        let bounds = session.janus_component_bounds(component);
        Ok(model
            .event_rows(component.segment_id, bounds.start, bounds.end)?
            .filter_map(move |row| model.event_for_spike(row))
            .filter(move |event| event.component_id == id))
    }

    struct Selection {
        component: Component,
        refit_alternatives: bool,
        span: (u64, u64),
        window: (u64, u32),
        preview: Option<u32>,
        active: Vec<(Event, bool)>,
        seed: Option<(i64, i32)>,
    }

    impl Selection {
        fn load<P: DataProvider>(session: &Session<P>, id: i64) -> anyhow::Result<Self> {
            let model = session.provider.generative().unwrap();
            let component = model.component(id)?;
            let segment = &model.segments()[component.segment_id as usize];
            // Show at least one full template or 2 ms on either side. Clip
            // locally before applying the concatenated display offset.
            let pad = (model.template_window().n_samples as u64)
                .max((model.manifest().sampling_rate_hz * 0.002).ceil() as u64);
            let first = component.t_start.saturating_sub(pad);
            let stop = component.t_stop.saturating_add(pad).min(segment.n_samples);
            let offset = segment.start_sample;
            let active = active_events(session, &component)?
                .map(|event| (event, true))
                .collect();
            let seed = component
                .rejected
                .iter()
                .find(|seed| seed.is_abstention(&component.status))
                .map(|r| (r.seed_id, r.unit_idx as i32));
            Ok(Self {
                span: (offset + component.t_start, offset + component.t_stop),
                window: (offset + first, u32::try_from(stop - first)?),
                component,
                refit_alternatives: model.has_refit_alternatives(id),
                preview: None,
                active,
                seed,
            })
        }

        fn preview(&self) -> Option<&Alternative> {
            let idx = self.preview?;
            self.component
                .alternatives
                .iter()
                .find(|alt| alt.alt_idx == idx && alt.replayable)
        }

        fn preview_controls(&mut self, ui: &mut Ui) {
            if let Some(alt) = self.preview() {
                let label = format!("Preview #{} · alt {}", alt.component_id, alt.alt_idx);
                ui.horizontal_wrapped(|ui| {
                    ui.strong(label);
                    if ui.button("Clear preview").clicked() {
                        self.preview = None;
                    }
                });
            }
        }

        fn details(&mut self, ui: &mut Ui) -> bool {
            let c = &self.component;
            ui.strong(format!("#{} · {}", c.component_id, c.status));
            ui.label(format!(
                "Segment {} · [{}, {})",
                c.segment_id, c.t_start, c.t_stop
            ));
            ui.label(format!(
                "Unexplained energy: {} µV²\nAmbiguity margin: {}\nPrimary seeds: {}",
                c.unexplained_residual_energy,
                evidence(c.ambiguity_margin),
                c.n_primary_seeds
            ));
            if c.alternatives.is_empty() {
                ui.weak("No alternative evidence available.");
            }
            let mut previewed = false;
            for alt in &c.alternatives {
                ui.separator();
                let fitted = if Some(alt.alt_idx) == c.selected_alternative_idx {
                    " · fitted"
                } else {
                    ""
                };
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!("Alternative {}{fitted}", alt.alt_idx));
                    if ui
                        .add_enabled(alt.replayable, egui::Button::new("Preview"))
                        .clicked()
                    {
                        self.preview = Some(alt.alt_idx);
                        previewed = true;
                    }
                });
                ui.label(format!(
                    "Score: {} · loss_delta: {}\nSeed IDs: {:?}",
                    evidence(alt.score),
                    evidence(alt.loss_delta),
                    alt.seed_ids
                ));
                if !alt.replayable {
                    ui.weak(match (alt.score, alt.events.is_empty()) {
                        (Some(_), true) => {
                            "Score only · event evidence unavailable; preview disabled."
                        }
                        (None, true) => "Unscored · no events recorded; preview disabled.",
                        (None, false) => "Unscored · events recorded; preview disabled.",
                        (Some(_), false) => "Events recorded; preview disabled.",
                    });
                } else if alt.events.is_empty() {
                    ui.label("No events (silent hypothesis).");
                }
                for event in &alt.events {
                    ui.label(format!(
                        "Event {} · unit {} · template {}\nTick {} · offset {} · relative amplitude {}",
                        event.event_id, event.unit_idx, event.template_version_idx,
                        event.sample_index, event.fractional_offset, event.amplitude_rel
                    ));
                }
            }
            ui.separator();
            ui.strong("Rejected seeds");
            if c.rejected.is_empty() {
                ui.weak("No rejections recorded.");
            }
            for seed in &c.rejected {
                if c.rejected.len() > 1
                    && seed.is_abstention(&c.status)
                    && ui
                        .radio(
                            self.seed.is_some_and(|(id, _)| id == seed.seed_id),
                            format!("Select seed {}", seed.seed_id),
                        )
                        .clicked()
                {
                    self.seed = Some((seed.seed_id, seed.unit_idx as i32));
                }
                ui.label(format!(
                    "Seed {} · {}\nsingleton_loss_delta: {}\nUnit {} · template {} · tick {}\nOffset {} · relative amplitude {}",
                    seed.seed_id, seed.reason, evidence(seed.singleton_loss_delta),
                    seed.unit_idx, seed.template_version_idx, seed.sample_index,
                    seed.fractional_offset, seed.amplitude_rel
                ));
            }
            previewed
        }
    }

    fn evidence(value: Option<f64>) -> String {
        value.map_or_else(|| "unavailable".into(), |v| v.to_string())
    }

    #[derive(Clone, Copy, Default, PartialEq, Eq)]
    enum Filter {
        #[default]
        All,
        Truncated,
        Ambiguous,
        Abstained,
        Duplicate,
    }

    #[derive(Clone, Copy, Default, PartialEq, Eq)]
    enum Sort {
        #[default]
        Energy,
        Margin,
        Time,
    }

    struct Row {
        id: i64,
        status: String,
        cross_group: bool,
        start: u64,
        energy: f64,
        margin: Option<f64>,
    }

    #[derive(Default)]
    struct Queue {
        rows: Vec<Row>,
        visible: Vec<usize>,
        filter: Filter,
        sort: Sort,
        first_error: Option<String>,
        failures: usize,
    }

    impl Queue {
        fn refresh(&mut self) {
            let rows = &self.rows;
            self.visible.clear();
            self.visible.extend((0..rows.len()).filter(|&i| {
                let r = &rows[i];
                match self.filter {
                    Filter::All => true,
                    Filter::Truncated => r.status == "truncated",
                    Filter::Ambiguous => r.status == "ambiguous",
                    Filter::Abstained => r.status == "abstained",
                    Filter::Duplicate => r.status == "cross_group_duplicate" || r.cross_group,
                }
            }));
            self.visible.sort_unstable_by(|&a, &b| {
                let (a, b) = (&rows[a], &rows[b]);
                match self.sort {
                    Sort::Energy => b.energy.total_cmp(&a.energy),
                    Sort::Margin => a
                        .margin
                        .unwrap_or(f64::INFINITY)
                        .total_cmp(&b.margin.unwrap_or(f64::INFINITY)),
                    Sort::Time => a.start.cmp(&b.start),
                }
                .then_with(|| a.start.cmp(&b.start))
                .then_with(|| a.id.cmp(&b.id))
            });
        }

        fn load<P: DataProvider>(session: &Session<P>, cancel: &AtomicBool) -> Self {
            let model = session.provider.generative().unwrap();
            let mut queue = Self::default();
            for id in 0..model.n_components() as i64 {
                if cancel.load(Ordering::Relaxed) {
                    return queue;
                }
                match Self::row(session, id) {
                    Ok(row) => queue.rows.push(row),
                    Err(err) => {
                        queue.failures += 1;
                        queue
                            .first_error
                            .get_or_insert_with(|| format!("#{id}: {err:#}"));
                    }
                }
            }
            queue.refresh();
            queue
        }

        fn row<P: DataProvider>(session: &Session<P>, id: i64) -> anyhow::Result<Row> {
            let model = session.provider.generative().unwrap();
            let c = model.component(id)?;
            let cross_group =
                active_events(session, &c)?.any(|e| e.flags & Event::CROSS_GROUP_CANDIDATE != 0);
            Ok(Row {
                id,
                status: c.status,
                cross_group,
                start: model.segments()[c.segment_id as usize].start_sample + c.t_start,
                energy: c.unexplained_residual_energy,
                margin: c.ambiguity_margin,
            })
        }

        fn ui(&mut self, ui: &mut Ui, selected: Option<i64>) -> Option<i64> {
            if let Some(error) = &self.first_error {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("{} unreadable · first: {error}", self.failures),
                );
            }
            let previous = (self.filter, self.sort);
            egui::ComboBox::from_label("Filter")
                .selected_text(match self.filter {
                    Filter::All => "All",
                    Filter::Truncated => "Truncated",
                    Filter::Ambiguous => "Ambiguous",
                    Filter::Abstained => "Abstained",
                    Filter::Duplicate => "Cross-Group Duplicate",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.filter, Filter::All, "All");
                    ui.selectable_value(&mut self.filter, Filter::Truncated, "Truncated");
                    ui.selectable_value(&mut self.filter, Filter::Ambiguous, "Ambiguous");
                    ui.selectable_value(&mut self.filter, Filter::Abstained, "Abstained");
                    ui.selectable_value(
                        &mut self.filter,
                        Filter::Duplicate,
                        "Cross-Group Duplicate",
                    );
                });
            egui::ComboBox::from_label("Sort")
                .selected_text(match self.sort {
                    Sort::Energy => "Unexplained energy ↓",
                    Sort::Margin => "Ambiguity margin ↑",
                    Sort::Time => "Chronological",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.sort, Sort::Energy, "Unexplained energy ↓");
                    ui.selectable_value(&mut self.sort, Sort::Margin, "Ambiguity margin ↑");
                    ui.selectable_value(&mut self.sort, Sort::Time, "Chronological");
                });
            if previous != (self.filter, self.sort) {
                self.refresh();
            }
            ui.weak(format!(
                "{} / {} components",
                self.visible.len(),
                self.rows.len()
            ));
            let mut clicked = None;
            let height = ui.spacing().interact_size.y;
            egui::ScrollArea::vertical()
                .id_salt("janus-queue")
                .max_height((ui.available_height() * 0.36).max(height * 2.0))
                .show_rows(ui, height, self.visible.len(), |ui, range| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                    for &index in &self.visible[range] {
                        let row = &self.rows[index];
                        let value = match self.sort {
                            Sort::Energy => format!("{:.4e} µV²", row.energy),
                            Sort::Margin => evidence(row.margin),
                            Sort::Time => format!("tick {}", row.start),
                        };
                        let label = format!("#{} · {} · {value}", row.id, row.status);
                        if ui
                            .selectable_label(selected == Some(row.id), label)
                            .clicked()
                        {
                            clicked = Some(row.id);
                        }
                    }
                });
            clicked
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{Alternative, Selection};
        use crate::waveform_view::janus_session;
        use egui_kittest::kittest::{NodeT, Queryable};
        use egui_kittest::Harness;

        fn details(edit: impl FnOnce(&mut Alternative)) -> Harness<'static, ()> {
            let (_dir, session) = janus_session();
            let mut selected = Selection::load(&session, 1).unwrap();
            edit(&mut selected.component.alternatives[0]);
            Harness::new_ui(move |ui| {
                selected.preview_controls(ui);
                selected.details(ui);
            })
        }

        #[test]
        fn shifted_refit_updates_inspector_and_duplicate_filter_across_undo() {
            use super::{AtomicBool, CurationCommand, Event, Filter, Queue, State};
            use sorrel_data::{open_janus, seed_janus, GenerativeEvent};

            let dir = tempfile::tempdir().unwrap();
            crate::waveform_view::janus_fixture::write_bundle(dir.path());
            let mut session = open_janus(dir.path()).unwrap();
            seed_janus(&mut session).unwrap();
            let mut queue = Queue::load(&session, &AtomicBool::new(false));
            queue.filter = Filter::Duplicate;
            queue.refresh();
            let mut state = State {
                selected: Some(Selection::load(&session, 2).unwrap()),
                queue: Some(queue),
                ..Default::default()
            };
            let check = |state: &State, tick, duplicate| {
                let active = &state.selected.as_ref().unwrap().active;
                assert_eq!(active.len(), 1);
                assert_eq!(active[0].0.sample_index, tick);
                let queue = state.queue.as_ref().unwrap();
                assert_eq!(
                    queue.visible.iter().any(|&i| queue.rows[i].id == 2),
                    duplicate
                );
            };
            check(&state, 0, false);
            session
                .dispatch(CurationCommand::ApplyRefitPatch {
                    refit_id: "shift".into(),
                    component_id: Some(2),
                    replaced_event_ids: vec![501],
                    new_events: vec![GenerativeEvent {
                        event_id: 501,
                        segment_id: 1,
                        sample_index: 10, // Outside component 2's [0, 9) evidence.
                        template_version_idx: 2,
                        amplitude_rel: 1.0,
                        flags: Some(Event::CROSS_GROUP_CANDIDATE),
                        ..Default::default()
                    }],
                    new_residual_l2: 1.0,
                    patch_sha256: "ab".repeat(32),
                })
                .unwrap();
            state.sync(&session);
            check(&state, 10, true);
            session.dispatch(CurationCommand::Undo).unwrap();
            state.sync(&session);
            check(&state, 0, false);
        }

        #[test]
        fn unscored_selection_keeps_events_without_enabling_preview() {
            let h = details(|alt| alt.replayable = false);
            h.get_by_label_contains("Score: unavailable");
            h.get_by_label_contains("Unscored · events recorded");
            h.get_by_label_contains("Event 301 · unit 0 · template 0");
            h.get_by_label_contains("Tick 8191 · offset 0.25 · relative amplitude 1");
            assert!(h
                .query_by_label_contains("event evidence unavailable")
                .is_none());
            assert!(h.get_by_label("Preview").accesskit_node().is_disabled());
        }

        #[test]
        fn missing_event_evidence_is_not_a_silent_hypothesis() {
            for (score, message) in [
                (None, "Unscored · no events recorded"),
                (Some(0.0), "Score only · event evidence unavailable"),
            ] {
                let h = details(|alt| {
                    alt.replayable = false;
                    alt.score = score;
                    alt.events.clear();
                });
                h.get_by_label_contains(message);
                assert!(h.query_by_label_contains("silent hypothesis").is_none());
                assert!(h.get_by_label("Preview").accesskit_node().is_disabled());
            }
        }

        #[test]
        fn scored_silent_hypothesis_can_be_previewed() {
            let mut h = details(|alt| {
                alt.replayable = true;
                alt.score = Some(0.0);
                alt.events.clear();
            });
            h.get_by_label("No events (silent hypothesis).");
            h.get_by_label("Preview").click();
            h.run_ok();
            h.get_by_label("Preview #1 · alt 0");
            h.get_by_label("Clear preview");
        }

        #[test]
        fn scored_refit_preview_cannot_commit_from_inspector_toolbar_or_shortcut() {
            use super::{State, TracePreproc};
            use sorrel_io::GenerativeProvider;

            let (_dir, mut session) = janus_session();
            let trial = session
                .provider
                .component(0)
                .unwrap()
                .alternatives
                .remove(1);
            session
                .provider
                .swap_refit_alternatives(0, Some(vec![trial]));
            let mut state = State {
                open: true,
                selected: Some(Selection::load(&session, 0).unwrap()),
                ..Default::default()
            };
            let mut cfg = TracePreproc::Off;
            let mut h = Harness::new_ui(|ui| {
                state.toolbar(ui, &mut cfg, &session, None, (1016, 17));
                if state.open {
                    let selected = state.selected.as_mut().unwrap();
                    selected.actions(ui, &session, &mut state.requested, &mut state.editor, true);
                    selected.details(ui);
                }
                assert!(state.take_command(&session).is_none());
            });
            h.get_by_label("Preview").click();
            h.run_ok();
            for open in [true, false] {
                if !open {
                    h.get_by_label("Components").click();
                    h.run_ok();
                }
                h.get_by_label("Preview #0 · alt 1");
                assert!(h
                    .get_by_label("Commit Alternative")
                    .accesskit_node()
                    .is_disabled());
                h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::C);
                h.run_ok();
            }
        }

        #[test]
        fn commit_uses_the_wire_index_and_requires_replayable_scored_evidence() {
            use super::{CurationCommand, JanusAction, State};
            let (_dir, session) = janus_session();
            let mut selected = Selection::load(&session, 1).unwrap();
            selected.component.alternatives[0].alt_idx = 41;
            selected.component.alternatives[0].events.clear();
            selected.preview = Some(41);
            let mut state = State {
                open: true,
                selected: Some(selected),
                ..Default::default()
            };
            for (replayable, score) in [(true, None), (false, Some(0.0)), (true, Some(0.0))] {
                let alt = &mut state.selected.as_mut().unwrap().component.alternatives[0];
                alt.replayable = replayable;
                alt.score = score;
                state.requested = Some(JanusAction::CommitAlternative);
                let cmd = state.take_command(&session);
                if replayable && score.is_some() {
                    assert!(matches!(
                        cmd,
                        Some(CurationCommand::SelectAlternative {
                            component_id: 1,
                            alt_idx: 41,
                        })
                    ));
                } else {
                    assert!(cmd.is_none());
                }
            }
        }
    }
}

// ---- cross-view brushing helpers (ink, hover, time band) ------------------

/// Brush ink: white in dark, near-black in light, drawn on top of the
/// ordinary points.
pub(crate) fn ink(dark: bool) -> Color32 {
    if dark {
        Color32::from_rgba_unmultiplied(255, 255, 255, 240)
    } else {
        Color32::from_rgba_unmultiplied(20, 20, 20, 240)
    }
}

pub(crate) fn ink_packed(dark: bool) -> u32 {
    let c = ink(dark);
    crate::wgpu_raster::pack_rgba(c.r(), c.g(), c.b(), c.a())
}

/// Accent of the hovered spike (ring and time line).
pub(crate) fn accent(ui: &Ui) -> Color32 {
    ui.visuals().hyperlink_color
}

/// The hovered spike's ring on a point view.
pub(crate) fn ring(painter: &egui::Painter, ui: &Ui, at: egui::Pos2) {
    painter.circle_stroke(at, 6.0, Stroke::new(1.5_f32, accent(ui)));
}

/// The item whose position is nearest `p` and within `r` px, if any.
/// ponytail: callers scan every point (O(n), n <= ~15k); a grid index if a
/// view ever hovers a million.
pub(crate) fn nearest_within<T>(
    items: impl Iterator<Item = (T, egui::Pos2)>,
    p: egui::Pos2,
    r: f32,
) -> Option<T> {
    items
        .map(|(t, q)| (t, q.distance_sq(p)))
        .filter(|(_, d)| *d <= r * r)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(t, _)| t)
}

/// Alpha of a spike at `t` seconds under the time brush: faded to 20 %
/// outside it, or `None` (hidden) when the brush is `only`.
pub(crate) fn time_alpha(tb: Option<TimeBrush>, t: f32, a: u8) -> Option<u8> {
    match tb {
        Some(b) if !b.contains(t) => (!b.only).then_some((a as f32 * 0.2) as u8),
        _ => Some(a),
    }
}

/// Cache identity of a time brush.
pub(crate) fn time_key(tb: Option<TimeBrush>) -> Option<(u32, u32, bool)> {
    tb.map(|b| (b.start.to_bits(), b.end.to_bits(), b.only))
}

fn x_to_t(data: egui::Rect, x: (f32, f32), px: f32) -> f32 {
    x.0 + (px - data.left()) / data.width().max(1.0) * (x.1 - x.0)
}

fn t_to_x(data: egui::Rect, x: (f32, f32), t: f32) -> f32 {
    data.left() + (t - x.0) / (x.1 - x.0).max(1e-9) * data.width()
}

/// The time brush of a Shift+drag from `press_x` to `cur_x` on a time axis
/// spanning `x` seconds over `data`.
pub(crate) fn drag_brush(
    data: egui::Rect,
    x: (f32, f32),
    press_x: f32,
    cur_x: f32,
) -> Option<TimeBrush> {
    let at = |px: f32| x_to_t(data, x, px.clamp(data.left(), data.right()));
    TimeBrush::new(at(press_x), at(cur_x))
}

/// Shift+drag along a time axis sets `brushes.time`; Shift+click clears it
/// (`clear_on_click`, off where Shift+click already means something).
pub(crate) fn time_brush_gesture(
    resp: &egui::Response,
    brushes: &mut Brushes,
    data: egui::Rect,
    x: (f32, f32),
    clear_on_click: bool,
) {
    let (m, press) = resp.ctx.input(|i| (i.modifiers, i.pointer.press_origin()));
    if !m.shift || m.command || m.alt {
        return;
    }
    if clear_on_click && resp.clicked() {
        brushes.time = None;
    } else if resp.dragged_by(egui::PointerButton::Primary) {
        if let (Some(p0), Some(p1)) = (press, resp.interact_pointer_pos()) {
            if let Some(b) = drag_brush(data, x, p0.x, p1.x) {
                let only = brushes.time.is_some_and(|t| t.only);
                brushes.time = Some(TimeBrush { only, ..b });
            }
        }
    }
}

/// The time band and the hovered spike's vertical line on a time axis
/// spanning `x` seconds over `data`.
pub(crate) fn time_overlays(
    ui: &Ui,
    painter: &egui::Painter,
    data: egui::Rect,
    x: (f32, f32),
    brushes: &Brushes,
    sr: f32,
) {
    let inside = |px: f32| (data.left()..=data.right()).contains(&px);
    if let Some(t) = brushes.time {
        let (a, b) = (t_to_x(data, x, t.start), t_to_x(data, x, t.end));
        let band = egui::Rect::from_x_y_ranges(
            a.clamp(data.left(), data.right())..=b.clamp(data.left(), data.right()),
            data.y_range(),
        );
        let sel = ui.visuals().selection;
        painter.rect_filled(band, 0.0, sel.bg_fill.gamma_multiply(0.22));
        for px in [a, b].into_iter().filter(|&px| inside(px)) {
            painter.vline(px, data.y_range(), Stroke::new(1.0_f32, sel.stroke.color));
        }
    }
    if let Some(h) = brushes.hover {
        let px = t_to_x(data, x, h.sample as f32 / sr.max(1.0));
        if inside(px) {
            let c = accent(ui).gamma_multiply(200.0 / 255.0);
            painter.vline(px, data.y_range(), Stroke::new(1.0_f32, c));
        }
    }
}

/// Upload counter for ink layers, so a recreated layer never matches a
/// stale GPU slot.
static INK_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A fresh upload generation for a scatter slot.
pub(crate) fn fresh_generation() -> u64 {
    INK_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// `(set generation, dark, spike brush key, time brush)`: what an ink layer
/// is built from.
pub(crate) type InkKey = (
    u64,
    bool,
    Option<(BrushSource, u64, usize, usize)>,
    Option<(u32, u32, bool)>,
);

pub(crate) fn ink_key(set_generation: u64, dark: bool, b: &Brushes) -> InkKey {
    (
        set_generation,
        dark,
        b.spikes.as_ref().map(SpikeBrush::key),
        time_key(b.time),
    )
}

/// The brushed spikes of a scatter view, drawn as a second, larger scatter
/// on top of it.
#[derive(Default)]
pub(crate) struct InkLayer {
    key: Option<InkKey>,
    generation: u64,
    verts: Arc<Vec<crate::wgpu_scatter::ScatterVertex>>,
}

impl InkLayer {
    /// `build` runs only when `key` changed.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &mut self,
        ui: &Ui,
        data: egui::Rect,
        id: &str,
        key: InkKey,
        x: (f32, f32),
        y: (f32, f32),
        build: impl FnOnce() -> Vec<crate::wgpu_scatter::ScatterVertex>,
    ) {
        if self.key != Some(key) {
            self.verts = Arc::new(build());
            self.generation = fresh_generation();
            self.key = Some(key);
        }
        if self.verts.is_empty() {
            return;
        }
        ui.painter()
            .add(eframe::egui_wgpu::Callback::new_paint_callback(
                data,
                crate::wgpu_scatter::ScatterCallback {
                    id: ui.id().with(id).value(),
                    vertices: Arc::clone(&self.verts),
                    generation: self.generation,
                    x,
                    y,
                    radius: 2.2,
                    size: data.size(),
                },
            ));
    }
}

/// Identity of a lasso / threshold selection over one point set: changes
/// when the set, the polygon or the threshold does.
pub(crate) fn selection_key(
    set_generation: u64,
    lasso: &crate::lasso::Lasso,
    threshold: Option<f32>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    set_generation.hash(&mut h);
    (lasso.is_closed(), threshold.map(f32::to_bits)).hash(&mut h);
    for p in &lasso.points {
        (p[0].to_bits(), p[1].to_bits()).hash(&mut h);
    }
    h.finish()
}

/// Write a view's lasso / threshold hits as the spike brush, only when
/// `key` changed since the last call. `key == None` (nothing armed) clears
/// the brush when `mine` wrote it; another view's brush stays.
pub(crate) fn sync_spike_brush(
    brushes: &mut Brushes,
    last: &mut Option<u64>,
    key: Option<u64>,
    mine: &[BrushSource],
    make: impl FnOnce() -> Option<SpikeBrush>,
) {
    if *last == key {
        return;
    }
    *last = key;
    match key {
        Some(_) => brushes.spikes = make(),
        None if brushes
            .spikes
            .as_ref()
            .is_some_and(|b| mine.contains(&b.source)) =>
        {
            brushes.spikes = None;
        }
        None => {}
    }
}

#[cfg(test)]
mod brush_tests {
    use super::*;
    use egui::{pos2, Rect};
    use sorrel_io::ClusterId;

    #[test]
    fn spike_brush_is_written_on_change_and_cleared_only_by_its_source() {
        let mut b = Brushes::default();
        let mut last = None;
        let mine = [BrushSource::AmplitudeLasso, BrushSource::AmplitudeThreshold];
        let make = || SpikeBrush::new(BrushSource::AmplitudeLasso, 1, [(ClusterId(2), vec![3, 1])]);
        let mut calls = 0;
        for _ in 0..3 {
            sync_spike_brush(&mut b, &mut last, Some(7), &mine, || {
                calls += 1;
                make()
            });
        }
        assert_eq!(calls, 1, "same key: no rewrite");
        assert_eq!(b.spikes.as_ref().unwrap().of(ClusterId(2)), &[1, 3]);
        // Another view takes over; our unchanged key must not take it back.
        b.spikes = SpikeBrush::new(BrushSource::FeatureLasso, 1, [(ClusterId(2), vec![9])]);
        sync_spike_brush(&mut b, &mut last, Some(7), &mine, make);
        assert_eq!(b.spikes.as_ref().unwrap().source, BrushSource::FeatureLasso);
        sync_spike_brush(&mut b, &mut last, None, &mine, make);
        assert!(b.spikes.is_some(), "not our brush: kept");
        sync_spike_brush(&mut b, &mut last, Some(8), &mine, make);
        sync_spike_brush(&mut b, &mut last, None, &mine, make);
        assert!(b.spikes.is_none(), "our brush: cleared with our lasso");
    }

    #[test]
    fn shift_drag_maps_to_data_seconds_and_clamps_to_the_plot() {
        let data = Rect::from_min_max(pos2(100.0, 0.0), pos2(300.0, 50.0));
        let x = (0.0, 20.0);
        let b = drag_brush(data, x, 200.0, 150.0).unwrap();
        assert_eq!((b.start, b.end, b.only), (5.0, 10.0, false));
        let b = drag_brush(data, x, 250.0, 900.0).unwrap();
        assert_eq!((b.start, b.end), (15.0, 20.0), "pointer clamps to the plot");
        assert!(
            drag_brush(data, x, 200.0, 200.0).is_none(),
            "a click is no range"
        );
    }

    #[test]
    fn nearest_spike_is_the_closest_within_the_radius() {
        let pts = [
            (0, pos2(10.0, 10.0)),
            (1, pos2(14.0, 10.0)),
            (2, pos2(40.0, 40.0)),
        ];
        let at = |p| nearest_within(pts.iter().copied(), p, 6.0);
        assert_eq!(at(pos2(13.0, 10.0)), Some(1));
        assert_eq!(at(pos2(11.0, 11.0)), Some(0));
        assert_eq!(at(pos2(25.0, 25.0)), None, "nothing within 6 px");
    }

    #[test]
    fn time_brush_fades_or_hides_outside() {
        let b = TimeBrush::new(1.0, 2.0).unwrap();
        assert_eq!(time_alpha(Some(b), 1.5, 200), Some(200));
        assert_eq!(time_alpha(Some(b), 3.0, 200), Some(40));
        assert_eq!(
            time_alpha(Some(TimeBrush { only: true, ..b }), 3.0, 200),
            None
        );
        assert_eq!(time_alpha(None, 3.0, 200), Some(200));
    }
}
