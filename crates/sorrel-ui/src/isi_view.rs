//! phy ISIView: inter-spike-interval histograms, overlaid per cluster.
//!
//! One plot, one slot-coloured step outline per cluster. `n_bins` bins span
//! exactly `[x_min, x_max)` (`n_bins + 1` edges; phy's `linspace` loses one).

use std::sync::Arc;

use egui::{Sense, Shape, Stroke, Ui};
use sorrel_compute::{
    duplicate_spike_indices, isi_histogram_log, isi_histogram_range, isi_violations,
    refractory_evidence,
};
use sorrel_data::{preview_split, Session, SplitPreview};
use sorrel_io::{ClusterId, DataProvider, SampleIndex};

use crate::brush::{BrushSource, Brushes, SpikeBrush, SpikeBrushKey};
use crate::correlogram_view::{band_fill, wheel_scale};
use crate::intent::Intent;
use crate::layout::ViewAction;
use crate::prefs::IsiParams;
use crate::theme::{contrast_text, selection_colour, Theme};
use crate::views::{axes, axes_data_rect, fill_height, int_ticks, param_bar, AxisOpts, TICK_PX};

/// Rows past this are not drawn (phy's grid limit; keeps the pane legible).
const MAX_CLUSTERS: usize = 20;
const MAX_BINS: usize = 500;
const DUP_TOL_MS: f32 = 0.2;
const LOG_TICKS: &[(f32, &str)] = &[
    (0.2, "0.2"),
    (1.0, "1"),
    (10.0, "10"),
    (100.0, "100"),
    (1_000.0, "1s"),
    (10_000.0, "10s"),
];

type IsiKey = (Vec<ClusterId>, u64, bool, u64, u64, usize);

/// Histograms and duplicate spike indices for one key, parked in egui's temp
/// memory: the compute is a linear scan per cluster, so a key-compared cache
/// is all it needs.
#[derive(Clone)]
struct IsiEntry {
    key: IsiKey,
    hists: Arc<Vec<Vec<u32>>>,
    dups: Arc<Vec<Vec<u32>>>,
}

fn isi_cache_id<P: DataProvider>(session: &Session<P>) -> egui::Id {
    egui::Id::new(("isi_view_cache", session.journal_path()))
}

/// Local indices of every spike that is part of an ISI below `refractory`
/// samples (both members of each pair, ascending), and the pair count.
pub(crate) fn isi_violators(times: &[SampleIndex], refractory: u64) -> (Vec<u32>, usize) {
    let mut out: Vec<u32> = Vec::new();
    let mut pairs = 0;
    for (i, w) in times.windows(2).enumerate() {
        if w[1].0.saturating_sub(w[0].0) < refractory {
            pairs += 1;
            // Consecutive pairs share a member: push it once.
            if out.last() != Some(&(i as u32)) {
                out.push(i as u32);
            }
            out.push(i as u32 + 1);
        }
    }
    (out, pairs)
}

/// The cluster the split what-if is about: the first selected cluster that
/// the spike brush covers, when the brush is not diagnostic and leaves at
/// least one spike outside. Returns the brushed
/// local indices.
pub(crate) fn split_target(
    brushes: &Brushes,
    selection: &[ClusterId],
    session_n: impl Fn(ClusterId) -> usize,
) -> Option<(ClusterId, std::sync::Arc<[u32]>)> {
    let b = brushes.spikes.as_ref()?;
    if b.source.is_diagnostic() {
        return None;
    }
    selection.iter().find_map(|&c| {
        let (_, idx) = b.spikes.iter().find(|(bc, _)| *bc == c)?;
        (idx.len() < session_n(c)).then(|| (c, std::sync::Arc::clone(idx)))
    })
}

type SplitMemo =
    std::sync::Arc<std::sync::Mutex<crate::jobs::Memo<SplitKey, std::sync::Arc<SplitPreview>>>>;
type SplitKey = ((BrushSource, u64, usize, usize), ClusterId, u64);

/// The what-if for the current brush, computed off the UI thread. Shared by
/// the ISI and Quality panes (one memo in egui's temp memory, keyed by the
/// brush). `None` while it computes or when no brush qualifies.
/// ponytail: not cancelled before a curation write (the Memo is not owned by
/// the app); the job is O(spikes of one cluster) and holds a read lock briefly.
pub(crate) fn split_preview<P: DataProvider>(
    ui: &Ui,
    session: &Session<P>,
    jobs: &crate::jobs::JobCtx<Session<P>>,
    brushes: &Brushes,
    selection: &[ClusterId],
) -> Option<std::sync::Arc<SplitPreview>> {
    let (c, idx) = split_target(brushes, selection, |c| session.spike_times(c).len())?;
    let key = (brushes.spikes.as_ref()?.key(), c, session.metrics_version());
    let id = egui::Id::new(("split_whatif_memo", session.journal_path()));
    let memo: SplitMemo = ui.data_mut(|d| {
        d.get_temp_mut_or_insert_with(id, SplitMemo::default)
            .clone()
    });
    let mut memo = memo.lock().unwrap_or_else(|p| p.into_inner());
    memo.ensure(key, &jobs.session, jobs.repaint(), move |s, _| {
        std::sync::Arc::new(preview_split(s, c, &idx))
    })
    .cloned()
}

/// Refractory share of a spike train, for captions.
fn refractory_pct(times: &[SampleIndex], refractory: u64) -> f32 {
    if times.is_empty() {
        0.0
    } else {
        isi_violations(times, refractory) as f32 / times.len() as f32 * 100.0
    }
}

fn refractory_tooltip<P: DataProvider>(ui: &Ui, session: &Session<P>, c: ClusterId) -> String {
    type Tooltip = ((ClusterId, u64), String);
    let key = (c, session.metrics_version());
    // Metrics versions are session-local; different tabs can have the same one.
    let id = egui::Id::new(("isi_refractory_tooltip", session.journal_path()));
    if let Some((_, text)) = ui
        .data(|d| d.get_temp::<Tooltip>(id))
        .filter(|(k, _)| *k == key)
    {
        return text;
    }
    let span = session.unit_span(c);
    let (srp, post) = refractory_evidence(
        &span.metric_spikes(session.spike_times(c)),
        &span,
        session.provider.sample_rate(),
        session.refractory(),
    );
    // Two significant digits, so a tiny but non-zero bound does not print as 0.
    let pct = |f: f32| {
        let p = 100.0 * f;
        let decimals = match p > 0.0 && p < 1.0 {
            true => (1 - p.log10().floor() as i32) as usize,
            false => 1,
        };
        format!("{p:.decimals$}%")
    };
    let srp = match (srp.min_contamination.is_nan(), srp.tested) {
        (true, false) => "SRP n/a".to_owned(),
        // Tested but nothing passed: too few spikes or heavy contamination.
        (true, true) => "SRP unconfirmed ≤35%".to_owned(),
        (false, _) => format!(
            "SRP ≤{} (90%) @ {:.2} ms",
            pct(srp.min_contamination),
            srp.rp_ms
        ),
    };
    // The posterior uses the fixed window, not the SRP one; disagreement can
    // mean the fixed window is longer than this unit's refractory period.
    // Shown as the sample edge actually used, like the SRP window.
    let sr = session.provider.sample_rate();
    let fixed = session.refractory().fixed_samples(sr) as f32 * 1000.0 / sr;
    let text = if post.mean.is_nan() {
        // No window: it may not exist (e.g. a zero sample rate gives NaN ms).
        format!("{srp} · posterior n/a")
    } else {
        format!(
            "{srp} · {fixed:.2} ms posterior {} (95% CrI {}–{})",
            pct(post.mean),
            pct(post.lo95),
            pct(post.hi95)
        )
    };
    ui.data_mut(|d| d.insert_temp(id, (key, text.clone())));
    text
}

/// phy status text: `[x_min ms, x_max ms]`.
pub(crate) fn isi_caption(x_min_ms: f32, x_max_ms: f32) -> String {
    format!("[{x_min_ms:.1} ms, {x_max_ms:.1} ms]")
}

/// Keep the range non-empty and the bin count drawable.
pub(crate) fn clamp_params(p: &mut IsiParams) {
    let fin = |x: f32, lo: f32, hi: f32, d: f32| if x.is_finite() { x.clamp(lo, hi) } else { d };
    p.x_min_ms = fin(p.x_min_ms, 0.0, 9_999.0, 0.0);
    p.x_max_ms = fin(p.x_max_ms, 0.1, 10_000.0, 50.0).max(p.x_min_ms + 0.1);
    p.n_bins = p.n_bins.clamp(1, MAX_BINS);
    p.log_min_ms = fin(p.log_min_ms, 0.05, 50_000.0, 0.2);
    p.log_max_ms = fin(p.log_max_ms, 0.1, 100_000.0, 10_000.0).max(p.log_min_ms + 0.05);
    p.log_n_bins = p.log_n_bins.clamp(4, MAX_BINS);
}

/// Scale a bin count by a wheel factor, always moving at least one step
/// when the factor is not 1 (×1.1 of 5 would otherwise round back to 5).
pub(crate) fn scale_bins(n: usize, f: f32) -> usize {
    let m = (n as f32 * f).round() as usize;
    match (m == n, f.partial_cmp(&1.0)) {
        (true, Some(std::cmp::Ordering::Greater)) => n + 1,
        (true, Some(std::cmp::Ordering::Less)) => n.saturating_sub(1),
        _ => m,
    }
}

/// One row: log toggle + x max inline, min/max/bins behind the gear.
fn header(ui: &mut Ui, p: &mut IsiParams) {
    let caption = if p.log_x {
        format!(
            "ISI histogram (log) · {} · {} bins",
            isi_caption(p.log_min_ms, p.log_max_ms),
            p.log_n_bins
        )
    } else {
        format!(
            "ISI histogram · {} · {} bins",
            isi_caption(p.x_min_ms, p.x_max_ms),
            p.n_bins
        )
    };
    let is_log = p.log_x;
    let mut log_x = p.log_x;
    let mut log_max_primary = p.log_max_ms;
    let mut log_max_primary_changed = false;
    param_bar(
        ui,
        &caption,
        |ui| {
            ui.toggle_value(&mut log_x, "log")
                .on_hover_text("Logarithmic x-axis (ms)");
            ui.label("x max");
            if is_log {
                log_max_primary_changed = ui
                    .add(
                        egui::DragValue::new(&mut log_max_primary)
                            .speed(10.0)
                            .range(0.1..=100_000.0)
                            .suffix(" ms"),
                    )
                    .changed();
            } else {
                ui.add(
                    egui::DragValue::new(&mut p.x_max_ms)
                        .speed(0.5)
                        .range(0.1..=10_000.0)
                        .suffix(" ms"),
                );
            }
        },
        |ui| {
            egui::Grid::new("isi_params").show(ui, |ui| {
                if is_log {
                    ui.label("log min");
                    ui.add(
                        egui::DragValue::new(&mut p.log_min_ms)
                            .speed(0.05)
                            .range(0.05..=50_000.0)
                            .suffix(" ms"),
                    );
                    ui.end_row();
                    ui.label("log max");
                    ui.add(
                        egui::DragValue::new(&mut p.log_max_ms)
                            .speed(10.0)
                            .range(0.1..=100_000.0)
                            .suffix(" ms"),
                    );
                    ui.end_row();
                    ui.label("log bins");
                    ui.add(egui::DragValue::new(&mut p.log_n_bins).range(4..=MAX_BINS));
                    ui.end_row();
                } else {
                    ui.label("x min");
                    ui.add(
                        egui::DragValue::new(&mut p.x_min_ms)
                            .speed(0.5)
                            .range(0.0..=9_999.0)
                            .suffix(" ms"),
                    );
                    ui.end_row();
                    ui.label("bins");
                    ui.add(egui::DragValue::new(&mut p.n_bins).range(1..=MAX_BINS));
                    ui.end_row();
                }
            });
        },
    );
    p.log_x = log_x;
    if log_max_primary_changed {
        p.log_max_ms = log_max_primary;
    }
}

/// Inter-spike-interval histograms of the selection, overlaid in one plot
/// as slot-coloured step outlines, with a per-cluster violations legend.
pub fn isi_view<P: DataProvider>(
    ui: &mut Ui,
    session: &Session<P>,
    selection: &[ClusterId],
    p: &mut IsiParams,
    brushes: &mut Brushes,
    jobs: &crate::jobs::JobCtx<Session<P>>,
    actions: &mut Vec<ViewAction>,
) {
    let theme = Theme::from_ui(ui);
    if selection.is_empty() {
        ui.label("no selection");
        return;
    }
    if p.log_x {
        p.log_max_ms *= wheel_scale(ui, true);
        p.log_n_bins = scale_bins(p.log_n_bins, wheel_scale(ui, false));
    } else {
        p.x_max_ms *= wheel_scale(ui, true);
        p.n_bins = scale_bins(p.n_bins, wheel_scale(ui, false));
    }
    header(ui, p);
    clamp_params(p);

    let shown = &selection[..selection.len().min(MAX_CLUSTERS)];
    if selection.len() > shown.len() {
        ui.weak(format!(
            "showing the first {MAX_CLUSTERS} of {} selected clusters",
            selection.len()
        ));
    }
    let sr = session.provider.sample_rate().max(1.0);
    let to_samples_u64 = |ms: f32| (sr as f64 * ms as f64 / 1e3).round() as u64;
    // Canonicalize the f32 control values to microseconds before converting.
    // In particular, 0.2 ms must include a six-sample interval at 30 kHz.
    let to_samples_f64 = |ms: f32| (f64::from(ms) * 1e3).round() / 1e3 * (f64::from(sr) / 1e3);
    let (lo_u64, hi_u64) = (to_samples_u64(p.x_min_ms), to_samples_u64(p.x_max_ms));
    let (log_lo_f64, log_hi_f64) = (to_samples_f64(p.log_min_ms), to_samples_f64(p.log_max_ms));
    let n_bins = if p.log_x { p.log_n_bins } else { p.n_bins };
    let (lo_key, hi_key) = if p.log_x {
        (log_lo_f64.to_bits(), log_hi_f64.to_bits())
    } else {
        (lo_u64, hi_u64)
    };
    let key: IsiKey = (
        shown.to_vec(),
        session.version(),
        p.log_x,
        lo_key,
        hi_key,
        n_bins,
    );
    let id = isi_cache_id(session);
    let (hists, dups) = match ui.data(|d| d.get_temp::<IsiEntry>(id)) {
        Some(e) if e.key == key => (e.hists, e.dups),
        _ => {
            let hists = Arc::new(
                shown
                    .iter()
                    .map(|&c| {
                        let times = session.spike_times(c);
                        if p.log_x {
                            isi_histogram_log(times, log_lo_f64, log_hi_f64, n_bins)
                        } else {
                            isi_histogram_range(times, lo_u64, hi_u64, n_bins)
                        }
                    })
                    .collect::<Vec<_>>(),
            );
            let tol_samples = (DUP_TOL_MS as f64 * 1e-3 * sr as f64).round().max(0.0) as u64;
            let dups = Arc::new(
                shown
                    .iter()
                    .map(|&c| {
                        duplicate_spike_indices(
                            session.spike_times(c),
                            session.spike_amplitudes(c),
                            tol_samples,
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            ui.data_mut(|d| {
                d.insert_temp(
                    id,
                    IsiEntry {
                        key,
                        hists: Arc::clone(&hists),
                        dups: Arc::clone(&dups),
                    },
                )
            });
            (hists, dups)
        }
    };

    let refractory_ms = session.refractory().fixed_ms;
    let refractory_samples = session.refractory().fixed_samples(sr);
    let mut clicked: Vec<ClusterId> = Vec::new();
    ui.horizontal_wrapped(|ui| {
        for (slot, &c) in shown.iter().enumerate() {
            let n = session.spike_times(c).len();
            let viol = isi_violations(session.spike_times(c), refractory_samples);
            let pct = if n == 0 {
                0.0
            } else {
                viol as f32 / n as f32 * 100.0
            };
            let (bg, text) = (
                selection_colour(slot),
                format!("c{c} <{refractory_ms} ms {viol}/{n} ({pct:.1}%)"),
            );
            let fg = contrast_text(bg);
            let g = ui
                .painter()
                .layout_no_wrap(text, egui::FontId::proportional(TICK_PX), fg);
            let (r, resp) =
                ui.allocate_exact_size(g.size() + egui::vec2(10.0, 4.0), Sense::click());
            ui.painter().rect_filled(r, 3.0, bg);
            ui.painter().galley(r.min + egui::vec2(5.0, 2.0), g, fg);
            resp.widget_info(|| {
                egui::WidgetInfo::labeled(
                    egui::WidgetType::Button,
                    true,
                    format!("isi violators c{c}"),
                )
            });
            if resp
                .on_hover_ui(|ui| {
                    ui.label("Click to brush this cluster's violating spikes");
                    ui.label(refractory_tooltip(ui, session, c));
                })
                .clicked()
            {
                clicked.push(c);
            }
        }
    });

    let total_dups: usize = dups.iter().map(Vec::len).sum();
    if total_dups > 0 {
        let mut clicked_dup: Option<(ClusterId, Vec<u32>)> = None;
        ui.horizontal_wrapped(|ui| {
            for (slot, &c) in shown.iter().enumerate() {
                let Some(dup_idx) = dups.get(slot).filter(|v| !v.is_empty()) else {
                    continue;
                };
                let k = dup_idx.len();
                let bg = theme.warn;
                let fg = contrast_text(bg);
                let text = format!("c{c} · {k} dup (≤0.2 ms)");
                let g = ui
                    .painter()
                    .layout_no_wrap(text, egui::FontId::proportional(TICK_PX), fg);
                let (r, resp) =
                    ui.allocate_exact_size(g.size() + egui::vec2(10.0, 4.0), Sense::click());
                ui.painter().rect_filled(r, 3.0, bg);
                ui.painter().galley(r.min + egui::vec2(5.0, 2.0), g, fg);
                resp.widget_info(|| {
                    egui::WidgetInfo::labeled(
                        egui::WidgetType::Button,
                        true,
                        format!("duplicates c{c}"),
                    )
                });
                if resp
                    .on_hover_text("Click to brush this cluster's duplicate spikes (≤0.2 ms)")
                    .clicked()
                {
                    clicked_dup = Some((c, dup_idx.clone()));
                }
            }
            if ui
                .small_button("Remove duplicates")
                .on_hover_text(
                    "Split duplicate spikes (≤0.2 ms) into a noise cluster tagged \"duplicate\" (undoable)",
                )
                .clicked()
            {
                actions.push(ViewAction::Intent(Intent::RemoveDuplicates));
            }
        });
        if let Some((c, dup_idx)) = clicked_dup {
            if let Some(b) =
                SpikeBrush::new(BrushSource::Duplicates, session.version(), [(c, dup_idx)])
            {
                brushes.spikes = Some(b);
            }
        }
    }

    let split =
        split_preview(ui, session, jobs, brushes, shown).filter(|sp| shown.contains(&sp.cluster));
    if let Some(sp) = &split {
        // Above the plot: the plot fills what is left of the pane.
        ui.weak(format!(
            "if split: inside {:.1} % · outside {:.1} % refractory  (dashed inside · dotted outside)",
            refractory_pct(&sp.inside_times, refractory_samples),
            refractory_pct(&sp.outside_times, refractory_samples),
        ));
    }
    let candidate = brushes.spikes.as_ref().and_then(|brush| {
        if brush.source != BrushSource::ReclusterCandidate || brush.version != session.version() {
            return None;
        }
        type CandidateKey = (SpikeBrushKey, bool, u64, u64, usize);
        type CandidateMemo = Arc<std::sync::Mutex<crate::Memo<CandidateKey, Arc<Vec<u32>>>>>;
        let id = ui.id().with("re-cluster candidate ISI");
        let memo = ui.data_mut(|d| d.get_temp_mut_or_default::<CandidateMemo>(id).clone());
        let key = (brush.key(), p.log_x, lo_key, hi_key, n_bins);
        let brush = brush.clone();
        let log_x = p.log_x;
        let mut memo = memo.lock().unwrap_or_else(|poison| poison.into_inner());
        memo.ensure_optional(key, &jobs.session, jobs.repaint(), move |s, _| {
            if s.version() != brush.version {
                return None;
            }
            let mut times = Vec::with_capacity(brush.len());
            for (cluster, locals) in &brush.spikes {
                let bucket = s.spike_times(*cluster);
                times.extend(
                    locals
                        .iter()
                        .filter_map(|&local| bucket.get(local as usize).copied()),
                );
            }
            times.sort_unstable();
            let hist = if log_x {
                isi_histogram_log(&times, log_lo_f64, log_hi_f64, n_bins)
            } else {
                isi_histogram_range(&times, lo_u64, hi_u64, n_bins)
            };
            Some(Arc::new(hist))
        })
        .cloned()
    });
    if candidate.is_some() {
        ui.colored_label(
            ui.visuals().hyperlink_color,
            "Re-cluster candidate · dashed outline",
        );
    }
    let (rect, _resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(120.0), fill_height(ui).max(160.0)),
        Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme.plot_bg);
    let data = axes_data_rect(rect, true);
    let max_count = hists
        .iter()
        .flatten()
        .chain(candidate.iter().flat_map(|hist| hist.iter()))
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f32;
    let y_top = max_count * 1.1;
    let yt = int_ticks(max_count, 3);
    let log_min = p.log_min_ms.log10();
    let log_max = p.log_max_ms.log10();
    let x_of = |ms: f32| {
        if p.log_x {
            data.left() + (ms.log10() - log_min) / (log_max - log_min) * data.width()
        } else {
            data.left() + (ms - p.x_min_ms) / (p.x_max_ms - p.x_min_ms) * data.width()
        }
    };
    if p.log_x {
        axes(
            &painter,
            rect,
            (log_min, log_max),
            (0.0, y_top),
            "",
            "",
            &theme,
            AxisOpts {
                grid: true,
                hide_x: true,
                x_ticks: Some(&[]),
                y_ticks: Some(&yt),
                ..AxisOpts::default()
            },
        );
        let font = egui::FontId::proportional(TICK_PX);
        let ink = theme.caption;
        let tick_stroke = Stroke::new(1.0_f32, ink);
        let label_top = data.bottom() + 5.0;
        let mut right_edge = f32::NEG_INFINITY;
        for &(t_ms, label) in LOG_TICKS {
            if t_ms < p.log_min_ms - 1e-4 || t_ms > p.log_max_ms + 1e-4 {
                continue;
            }
            let sx = x_of(t_ms).clamp(data.left(), data.right());
            painter.line_segment(
                [
                    egui::pos2(sx, data.bottom()),
                    egui::pos2(sx, data.bottom() + 3.0),
                ],
                tick_stroke,
            );
            let g = painter.layout_no_wrap(label.to_owned(), font.clone(), ink);
            let w = g.size().x;
            let left = (sx - w / 2.0).clamp(rect.left(), (rect.right() - w).max(rect.left()));
            if left < right_edge + 4.0 {
                continue;
            }
            right_edge = left + w;
            painter.galley(egui::pos2(left, label_top), g, ink);
        }
        let unit = painter.layout_no_wrap("ms".to_owned(), font, ink);
        let unit_x = rect.right() - unit.size().x - 2.0;
        if right_edge + 6.0 <= unit_x {
            painter.galley(egui::pos2(unit_x, label_top), unit, ink);
        }
    } else {
        axes(
            &painter,
            rect,
            (p.x_min_ms, p.x_max_ms),
            (0.0, y_top),
            "ms",
            "",
            &theme,
            AxisOpts {
                grid: true,
                y_ticks: Some(&yt),
                ..AxisOpts::default()
            },
        );
    }
    let dp = painter.with_clip_rect(data);

    // Shade the fixed refractory window, clipped to the visible range.
    let band = if p.log_x {
        (p.log_min_ms, refractory_ms.min(p.log_max_ms))
    } else {
        (p.x_min_ms.max(0.0), refractory_ms.min(p.x_max_ms))
    };
    if band.1 > band.0 {
        let (x0, x1) = (x_of(band.0), x_of(band.1).max(x_of(band.0) + 3.0));
        dp.rect_filled(
            egui::Rect::from_min_max(egui::pos2(x0, data.top()), egui::pos2(x1, data.bottom())),
            0.0,
            band_fill(&theme),
        );
        dp.line_segment(
            [egui::pos2(x1, data.top()), egui::pos2(x1, data.bottom())],
            Stroke::new(1.0_f32, theme.danger),
        );
        dp.text(
            egui::pos2(x1 + 4.0, data.top() + 2.0),
            egui::Align2::LEFT_TOP,
            format!("{refractory_ms} ms"),
            egui::FontId::proportional(TICK_PX),
            theme.danger,
        );
        // The band is a button: click brushes every violating spike of the
        // shown clusters.
        let band_rect =
            egui::Rect::from_min_max(egui::pos2(x0, data.top()), egui::pos2(x1, data.bottom()));
        let resp = ui.interact(band_rect, ui.id().with("isi_band"), Sense::click());
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "isi violators")
        });
        let all: Vec<(ClusterId, Vec<u32>, usize)> = shown
            .iter()
            .map(|&c| {
                let (v, pairs) = isi_violators(session.spike_times(c), refractory_samples);
                (c, v, pairs)
            })
            .collect();
        let picked = brushes
            .spikes
            .as_ref()
            .is_some_and(|b| b.source == BrushSource::IsiViolators);
        if resp.hovered() || picked {
            dp.rect_stroke(
                band_rect,
                0.0,
                Stroke::new(1.5_f32, theme.text),
                egui::StrokeKind::Inside,
            );
        }
        let (n, m) = all
            .iter()
            .fold((0, 0), |a, (_, v, p)| (a.0 + v.len(), a.1 + p));
        let resp = resp.on_hover_text(format!(
            "{n} spikes in {m} violating pairs · click to brush"
        ));
        if resp.clicked() {
            brush_violators(
                brushes,
                session.version(),
                all.into_iter().map(|(c, v, _)| (c, v)),
            );
        }
    }

    if !clicked.is_empty() {
        brush_violators(
            brushes,
            session.version(),
            clicked.iter().map(|&c| {
                (
                    c,
                    isi_violators(session.spike_times(c), refractory_samples).0,
                )
            }),
        );
    }

    // Step outlines, one per cluster, on a shared count axis.
    let bw = data.width() / n_bins as f32;
    let y_of = |count: u32| data.bottom() - count as f32 / y_top * data.height();
    let step = |h: &[u32]| {
        let mut pts = Vec::with_capacity(h.len() * 2);
        for (i, &count) in h.iter().enumerate() {
            let x0 = data.left() + bw * i as f32;
            pts.push(egui::pos2(x0, y_of(count)));
            pts.push(egui::pos2(x0 + bw, y_of(count)));
        }
        pts
    };
    for (slot, h) in hists.iter().enumerate() {
        let mut pts = Vec::with_capacity(h.len() * 2 + 2);
        pts.push(egui::pos2(data.left(), data.bottom()));
        for (i, &count) in h.iter().enumerate() {
            let x0 = data.left() + bw * i as f32;
            pts.push(egui::pos2(x0, y_of(count)));
            pts.push(egui::pos2(x0 + bw, y_of(count)));
        }
        pts.push(egui::pos2(data.left() + bw * h.len() as f32, data.bottom()));
        dp.add(egui::Shape::line(
            pts,
            Stroke::new(2.0_f32, selection_colour(slot)),
        ));
    }
    if let Some(hist) = candidate {
        dp.extend(Shape::dashed_line(
            &step(&hist),
            Stroke::new(2.0_f32, ui.visuals().hyperlink_color),
            6.0,
            4.0,
        ));
    }

    // Split what-if: inside dashed, outside dotted, in the cluster colour,
    // each part's own counts on the same axis.
    if let Some(sp) = split {
        if let Some(slot) = shown.iter().position(|&c| c == sp.cluster) {
            let colour = selection_colour(slot);
            // Parts' histograms, cached per preview and bin range.
            let hid = egui::Id::new(("isi_split_hists", session.journal_path()));
            let hkey = (Arc::as_ptr(&sp) as usize, p.log_x, lo_key, hi_key, n_bins);
            let h = match ui.data(|d| {
                d.get_temp::<((usize, bool, u64, u64, usize), Arc<(Vec<u32>, Vec<u32>)>)>(hid)
            }) {
                Some((k, h)) if k == hkey => h,
                _ => {
                    let h = Arc::new(if p.log_x {
                        (
                            isi_histogram_log(&sp.inside_times, log_lo_f64, log_hi_f64, n_bins),
                            isi_histogram_log(&sp.outside_times, log_lo_f64, log_hi_f64, n_bins),
                        )
                    } else {
                        (
                            isi_histogram_range(&sp.inside_times, lo_u64, hi_u64, n_bins),
                            isi_histogram_range(&sp.outside_times, lo_u64, hi_u64, n_bins),
                        )
                    });
                    ui.data_mut(|d| d.insert_temp(hid, (hkey, Arc::clone(&h))));
                    h
                }
            };
            dp.extend(Shape::dashed_line(
                &step(&h.0),
                Stroke::new(2.0_f32, colour),
                6.0,
                4.0,
            ));
            dp.extend(Shape::dotted_line(&step(&h.1), colour, 4.0, 1.2));
        }
    }
}

fn brush_violators(
    brushes: &mut Brushes,
    version: u64,
    per_cluster: impl Iterator<Item = (ClusterId, Vec<u32>)>,
) {
    // No violators (a clean cluster): keep whatever brush is up.
    if let Some(b) = SpikeBrush::new(BrushSource::IsiViolators, version, per_cluster) {
        brushes.spikes = Some(b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use sorrel_data::Journal;
    use sorrel_io::{TraceSamples, TraceSlice};

    struct Provider(Vec<SampleIndex>, f32);
    impl DataProvider for Provider {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            self.1
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(1_000)
        }
        fn n_channels(&self) -> u32 {
            1
        }
        fn n_clusters(&self) -> u32 {
            1
        }
        fn spike_times(&self, _: ClusterId) -> &[SampleIndex] {
            &self.0
        }
        fn initial_labels(&self) -> Vec<u8> {
            vec![0]
        }
        fn trace(&self, start: SampleIndex, _: u32) -> TraceSlice<'_> {
            TraceSlice {
                start,
                n_channels: 1,
                samples: TraceSamples::I16(&[]),
            }
        }
    }

    #[test]
    fn isi_cache_keeps_duplicate_indices_and_histograms_isolated() {
        use std::sync::RwLock;

        let dir = tempfile::tempdir().unwrap();
        let make = |name, times: [u64; 2]| {
            let session = Session::new(
                Provider(times.map(SampleIndex).into(), 30_000.0),
                Journal::open(&dir.path().join(name)).unwrap(),
            );
            Arc::new(RwLock::new(session))
        };
        let a = make("duplicates", [10, 16]);
        let b = make("clean", [10, 310]);
        let ctx = egui::Context::default();
        let mut params = IsiParams {
            log_x: true,
            ..Default::default()
        };
        let mut draw = |session: &Arc<RwLock<Session<Provider>>>| {
            let session_guard = session.read().unwrap();
            let jobs = crate::jobs::JobCtx {
                session: Arc::clone(session),
                egui: ctx.clone(),
            };
            let mut entry = None;
            let output = ctx.run_ui(Default::default(), |ui| {
                isi_view(
                    ui,
                    &session_guard,
                    &[ClusterId(0)],
                    &mut params,
                    &mut Brushes::default(),
                    &jobs,
                    &mut Vec::new(),
                );
                entry = ui.data(|d| d.get_temp::<IsiEntry>(isi_cache_id(&session_guard)));
            });
            (entry.unwrap(), output)
        };
        let (first, output) = draw(&a);
        let (second, _) = draw(&b);
        assert_eq!(
            first.key, second.key,
            "same version, selection, and parameters"
        );
        assert_eq!(*first.dups, [vec![1]]);
        assert!(second.dups[0].is_empty());
        assert_ne!(first.hists, second.hists);

        assert_eq!(first.hists[0].iter().sum::<u32>(), 1);
        assert_eq!(first.hists[0][0], 1);
        let plots = sorrel_data::report::render_cluster_svgs(&a.read().unwrap(), ClusterId(0));
        assert_eq!(plots.log_isi.matches("<rect x=\"0.0\"").count(), 1);
        assert!(output.shapes.iter().any(|clipped| {
            matches!(&clipped.shape, Shape::Text(text) if text.galley.text() == "c0 · 1 dup (≤0.2 ms)")
        }));
    }

    #[test]
    fn refractory_tooltip_refreshes_and_keeps_sessions_isolated() {
        use sorrel_compute::RefractoryParams;
        let dir = tempfile::tempdir().unwrap();
        let make = |name, n: u64| {
            Session::new(
                Provider((0..n).map(|i| SampleIndex(i * 10)).collect(), 1_000.0),
                Journal::open(&dir.path().join(name)).unwrap(),
            )
        };
        let mut clean = make("clean", 100);
        let mut sparse = make("sparse", 2);
        let params = RefractoryParams {
            fixed_ms: 4.0,
            ..Default::default()
        };
        clean.set_refractory(params).unwrap();
        sparse.set_refractory(params).unwrap();
        assert_eq!(clean.metrics_version(), sparse.metrics_version());
        let ctx = egui::Context::default();
        let c = ClusterId(0);
        let _ = ctx.run_ui(Default::default(), |ui| {
            let confirmed = refractory_tooltip(ui, &clean, c);
            assert!(
                confirmed.contains("SRP ≤1.5% (90%) @ 10.00 ms"),
                "{confirmed}"
            );
            assert!(confirmed.contains("4.00 ms posterior"), "{confirmed}");
            let unconfirmed = refractory_tooltip(ui, &sparse, c);
            assert!(
                unconfirmed.starts_with("SRP unconfirmed ≤35%"),
                "{unconfirmed}"
            );
            assert!(unconfirmed.contains("4.00 ms posterior"), "{unconfirmed}");
        });
        clean
            .set_refractory(RefractoryParams {
                fixed_ms: 1.0,
                sweep_max_ms: 1.25,
                ..params
            })
            .unwrap();
        let _ = ctx.run_ui(Default::default(), |ui| {
            assert_eq!(refractory_tooltip(ui, &clean, c), "SRP n/a · posterior n/a");
        });
    }

    #[test]
    fn violators_include_both_members_once() {
        let t = |v: &[u64]| v.iter().map(|&x| SampleIndex(x)).collect::<Vec<_>>();
        // Refractory 10: pairs (0,1), (3,4) and (4,5) are < 10 apart; 4 is shared.
        let times = t(&[0, 5, 100, 200, 203, 207, 400]);
        let (v, pairs) = isi_violators(&times, 10);
        assert_eq!((v, pairs), (vec![0, 1, 3, 4, 5], 3));
        assert_eq!(isi_violators(&times, 3), (vec![], 0), "strictly below");
        assert_eq!(isi_violators(&times[..1], 10), (vec![], 0));
        assert_eq!(isi_violations(&times, 10), 3, "same rule as the legend");
    }

    #[test]
    fn split_target_needs_a_part_brush_and_a_remainder() {
        let (a, b) = (ClusterId(1), ClusterId(2));
        let mk = |src, c, idx: Vec<u32>| Brushes {
            spikes: SpikeBrush::new(src, 0, [(c, idx)]),
            ..Default::default()
        };
        let n = |_| 10;
        let br = mk(BrushSource::FeatureLasso, b, vec![1, 2]);
        assert_eq!(split_target(&br, &[a, b], n).map(|t| t.0), Some(b));
        assert!(split_target(&br, &[a], n).is_none(), "cluster not selected");
        let isi = mk(BrushSource::IsiViolators, b, vec![1, 2]);
        assert!(split_target(&isi, &[b], n).is_none());
        let dup = mk(BrushSource::Duplicates, b, vec![1, 2]);
        assert!(split_target(&dup, &[b], n).is_none());
        let ccg = mk(BrushSource::CcgBin, b, vec![1, 2]);
        assert!(split_target(&ccg, &[b], n).is_none());
        let all = mk(BrushSource::KMeansPart, b, (0..10).collect());
        assert!(
            split_target(&all, &[b], n).is_none(),
            "nothing left outside"
        );
    }

    #[test]
    fn caption_matches_phy_status() {
        assert_eq!(isi_caption(0.0, 50.0), "[0.0 ms, 50.0 ms]");
    }

    #[test]
    fn wheel_always_moves_the_bin_count() {
        assert_eq!(scale_bins(50, 1.0), 50);
        assert_eq!(scale_bins(50, 1.1), 55);
        assert_eq!(
            scale_bins(5, 1.1),
            6,
            "rounding back to 5 would be a dead wheel"
        );
        assert_eq!(scale_bins(5, 1.0 / 1.1), 4);
        assert_eq!(scale_bins(1, 1.0 / 1.1), 0, "clamp_params restores 1");
    }

    #[test]
    fn clamp_keeps_range_non_empty() {
        let mut p = IsiParams {
            x_min_ms: 60.0,
            x_max_ms: 50.0,
            n_bins: 0,
            log_min_ms: 0.01,
            log_max_ms: 0.005,
            log_n_bins: 1,
            ..Default::default()
        };
        clamp_params(&mut p);
        assert!(p.x_max_ms > p.x_min_ms);
        assert_eq!(p.n_bins, 1);
        assert!(p.log_min_ms >= 0.05);
        assert!(p.log_max_ms > p.log_min_ms);
        assert_eq!(p.log_n_bins, 4);
        p.x_min_ms = f32::NAN;
        p.log_min_ms = f32::NAN;
        clamp_params(&mut p);
        assert_eq!(p.x_min_ms, 0.0);
        assert_eq!(p.log_min_ms, 0.2);
    }
}
