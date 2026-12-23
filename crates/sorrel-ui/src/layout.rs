//! Dockable layout. Every view is a [`Pane`] in an [`egui_tiles::Tree`], so
//! the curator can put waveforms, correlograms and features side by side
//! (phy's workflow) instead of flipping through one tab at a time. The tree
//! is plain data: it serialises for the per-dataset prefs file.

use crate::amplitude_view::{amplitude_view, AmpAction, AmplitudeViewState};
use crate::cluster_scatter::{cluster_scatter_view, ClusterScatterState};
use crate::feature_view::{feature_view, FeatureViewState};
use crate::jobs::JobCtx;
use crate::rehome_view::{rehome_view, RehomeAction, RehomeState};
use crate::similarity_view::{similarity_view, SimilarityPane};
use crate::spike_attr_view::{spike_attr_view, SpikeAttrState};
use crate::template_feature_view::{template_feature_view, TemplateFeatureState};
use crate::template_grid::{template_grid_view, TemplateGridCache};
use crate::theme::selection_colour;
use crate::trace_image::{trace_image_view, TraceImageCache};
use crate::views::{
    cluster_statistics_view_for, contamination_over_time_view, correlogram_grid_view,
    drift_map_view, firing_rate_view, isi_view, probe_view, psth_view, quality_view, raster_view,
    selection_summary, suggest_view, CcgCache, PsthCache, PsthState, QualityCache, RasterCache,
    RasterClick, SuggestAction, SuggestCache, WaveformCache,
};
use crate::widgets::{trace_view, TraceCache, TraceMarker};
use egui::Ui;
use egui_tiles::{
    Behavior, Container, Linear, LinearDir, SimplificationOptions, Tile, TileId, Tiles, Tree,
    UiResponse,
};
use serde::{Deserialize, Serialize};
use sorrel_data::proposals::Proposal;
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::{Session, SpikeDepths};
use sorrel_io::{ClusterId, DataProvider, Events, HasGeometry};
use sorrel_render::{GpuTracePreproc, TracePreproc};

/// One dockable view.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum Pane {
    Trace,
    Summary,
    Waveforms,
    Templates,
    Amplitudes,
    Isi,
    Ccg,
    Features,
    Raster,
    Rate,
    Probe,
    Similar,
    Stats,
    Quality,
    Suggest,
    DriftMap,
    ContamTime,
    Psth,
    ClusterScatter,
    TemplateFeatures,
    TraceImage,
    SpikeData,
    Proposals,
    History,
    Rehome,
    Sort,
}

pub(crate) fn pane_selection<'a>(
    frozen: &'a std::collections::HashMap<Pane, Vec<ClusterId>>,
    pane: Pane,
    global: &'a [ClusterId],
) -> &'a [ClusterId] {
    frozen.get(&pane).map_or(global, Vec::as_slice)
}

impl Pane {
    pub const ALL: [Pane; 26] = [
        Pane::Trace,
        Pane::Summary,
        Pane::Waveforms,
        Pane::Templates,
        Pane::Amplitudes,
        Pane::Isi,
        Pane::Ccg,
        Pane::Features,
        Pane::Raster,
        Pane::Rate,
        Pane::Probe,
        Pane::Similar,
        Pane::Stats,
        Pane::Quality,
        Pane::Suggest,
        Pane::Rehome,
        Pane::DriftMap,
        Pane::ContamTime,
        Pane::Psth,
        Pane::ClusterScatter,
        Pane::TemplateFeatures,
        Pane::TraceImage,
        Pane::SpikeData,
        Pane::Proposals,
        Pane::History,
        Pane::Sort,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Pane::Trace => "Trace",
            Pane::Summary => "Summary",
            Pane::Waveforms => "Waveforms",
            Pane::Templates => "Templates",
            Pane::Amplitudes => "Amplitudes",
            Pane::Isi => "ISI",
            Pane::Ccg => "CCG",
            Pane::Features => "Features",
            Pane::Raster => "Raster",
            Pane::Rate => "Rate",
            Pane::Probe => "Probe",
            Pane::Similar => "Similar",
            Pane::Stats => "Stats",
            Pane::Quality => "Quality",
            Pane::Suggest => "Suggest",
            Pane::Rehome => "Re-home",
            Pane::DriftMap => "Drift",
            Pane::ContamTime => "Contam·time",
            Pane::Psth => "PSTH",
            Pane::ClusterScatter => "Scatter",
            Pane::TemplateFeatures => "Tmpl features",
            Pane::TraceImage => "Trace image",
            Pane::SpikeData => "Spike data",
            Pane::Proposals => "Proposals",
            Pane::History => "History",
            Pane::Sort => "Re-cluster",
        }
    }
}

const TREE_ID: &str = "sorrel-layout";

/// Three tab groups side by side (shape / comparison / assessment) over the
/// trace with a time-view group (raster / drift / contamination / PSTH)
/// beside it. Opt-in workflow panes like Sort can be opened from View.
pub fn default_tree() -> Tree<Pane> {
    let mut tiles: Tiles<Pane> = Tiles::default();
    let group = |tiles: &mut Tiles<Pane>, panes: &[Pane]| {
        let ids: Vec<TileId> = panes.iter().map(|&p| tiles.insert_pane(p)).collect();
        tiles.insert_tab_tile(ids)
    };
    let shape = group(
        &mut tiles,
        &[
            Pane::Waveforms,
            Pane::Templates,
            Pane::TemplateFeatures,
            Pane::Probe,
            Pane::Summary,
        ],
    );
    let compare = group(
        &mut tiles,
        &[
            Pane::Ccg,
            Pane::Features,
            Pane::Amplitudes,
            Pane::Isi,
            Pane::Similar,
        ],
    );
    let assess = group(
        &mut tiles,
        &[
            Pane::Quality,
            Pane::Suggest,
            Pane::Stats,
            Pane::Rate,
            Pane::SpikeData,
            Pane::Proposals,
            Pane::History,
            Pane::Rehome,
        ],
    );
    let top = tiles.insert_horizontal_tile(vec![shape, compare, assess]);
    let trace = group(&mut tiles, &[Pane::Trace, Pane::TraceImage]);
    let time = group(
        &mut tiles,
        &[
            Pane::Raster,
            Pane::DriftMap,
            Pane::ContamTime,
            Pane::Psth,
            Pane::ClusterScatter,
        ],
    );
    let bottom = tiles.insert_container(Linear::new_binary(
        LinearDir::Horizontal,
        [trace, time],
        0.7,
    ));
    let root = tiles.insert_container(Linear::new_binary(LinearDir::Vertical, [top, bottom], 0.62));
    Tree::new(TREE_ID, root, tiles)
}

/// Panes the user has closed — candidates for the "View" menu.
pub fn missing_panes(tree: &Tree<Pane>) -> Vec<Pane> {
    Pane::ALL
        .into_iter()
        .filter(|p| tree.tiles.find_pane(p).is_none())
        .collect()
}

/// The active child of every tab group.
pub fn active_tabs(tree: &Tree<Pane>) -> Vec<TileId> {
    tree.tiles
        .tiles()
        .filter_map(|t| match t {
            Tile::Container(Container::Tabs(tabs)) => tabs.active,
            _ => None,
        })
        .collect()
}

fn is_tabs(tiles: &Tiles<Pane>, id: TileId) -> bool {
    matches!(tiles.get(id), Some(Tile::Container(Container::Tabs(_))))
}

/// Depth-first search for the first tab group under `id`.
fn first_tabs(tiles: &Tiles<Pane>, id: TileId) -> Option<TileId> {
    if is_tabs(tiles, id) {
        return Some(id);
    }
    let Some(Tile::Container(c)) = tiles.get(id) else {
        return None;
    };
    c.children_vec()
        .into_iter()
        .find_map(|child| first_tabs(tiles, child))
}

/// Open `pane` as the active tab of `into` (when it is a tab group), else
/// of the first tab group in the tree, else as a new root. Re-opening a
/// pane that is already in the tree just activates it.
pub fn add_pane(tree: &mut Tree<Pane>, pane: Pane, into: Option<TileId>) {
    if let Some(existing) = tree.tiles.find_pane(&pane) {
        tree.make_active(|id, _| id == existing);
        return;
    }
    let id = tree.tiles.insert_pane(pane);
    let group = into
        .filter(|&t| is_tabs(&tree.tiles, t))
        .or_else(|| tree.root().and_then(|root| first_tabs(&tree.tiles, root)));
    match group {
        Some(g) => {
            if let Some(Tile::Container(Container::Tabs(tabs))) = tree.tiles.get_mut(g) {
                tabs.add_child(id);
                tabs.set_active(id);
            }
        }
        None => {
            let children = match tree.root() {
                Some(root) => vec![root, id],
                None => vec![id],
            };
            tree.root = Some(tree.tiles.insert_tab_tile(children));
        }
    }
}

/// Panes taken out of the tile tree's normal flow: one maximized over the
/// whole central area, any number shown in their own OS windows. Plain state
/// so the transitions are unit-testable; drawing is [`show_tiles`] and
/// [`show_popouts`].
#[derive(Default)]
pub struct Detached {
    pub maximized: Option<TileId>,
    pub popped: Vec<Pane>,
    /// The pane the pointer was last over: what `:max`, `:pop` and
    /// Ctrl+Shift+M act on (Features when no pane was hovered yet).
    pub hovered: Option<TileId>,
    /// Pop-outs in full screen (F11). The state lives here, not only in the
    /// window: egui may recreate an immediate viewport's window, and the
    /// builder passed each frame must then bring it back the same way.
    pub fullscreen: Vec<Pane>,
}

impl Detached {
    /// F11 in `pane`'s pop-out.
    fn toggle_fullscreen(&mut self, pane: Pane) {
        if let Some(i) = self.fullscreen.iter().position(|&p| p == pane) {
            self.fullscreen.remove(i);
        } else {
            self.fullscreen.push(pane);
        }
    }

    fn pane_of(tree: &Tree<Pane>, tile: TileId) -> Option<Pane> {
        match tree.tiles.get(tile) {
            Some(Tile::Pane(p)) => Some(*p),
            _ => None,
        }
    }

    fn target(&self, tree: &Tree<Pane>) -> Option<TileId> {
        self.hovered
            .filter(|&t| Self::pane_of(tree, t).is_some())
            .or_else(|| tree.tiles.find_pane(&Pane::Features))
    }

    /// Maximize `tile`, or restore if it already is. A popped-out pane stays
    /// in its window.
    pub fn toggle_maximize(&mut self, tree: &Tree<Pane>, tile: TileId) {
        if self.maximized == Some(tile) {
            self.maximized = None;
        } else if Self::pane_of(tree, tile).is_some_and(|p| !self.popped.contains(&p)) {
            self.maximized = Some(tile);
        }
    }

    /// `:max` / Ctrl+Shift+M: restore, else maximize the targeted pane.
    pub fn toggle_maximize_target(&mut self, tree: &Tree<Pane>) {
        if let Some(t) = self.maximized.or_else(|| self.target(tree)) {
            self.toggle_maximize(tree, t);
        }
    }

    pub fn pop_out(&mut self, tree: &Tree<Pane>, pane: Pane) {
        if tree.tiles.find_pane(&pane).is_none() || self.popped.contains(&pane) {
            return;
        }
        self.popped.push(pane);
        // Maximizing a pane and then popping it out leaves the tree intact.
        if self
            .maximized
            .is_some_and(|t| Self::pane_of(tree, t) == Some(pane))
        {
            self.maximized = None;
        }
    }

    /// `:pop`: pop out the targeted pane.
    pub fn pop_out_target(&mut self, tree: &Tree<Pane>) {
        if let Some(pane) = self.target(tree).and_then(|t| Self::pane_of(tree, t)) {
            self.pop_out(tree, pane);
        }
    }

    pub fn bring_back(&mut self, pane: Pane) {
        self.popped.retain(|&p| p != pane);
        self.fullscreen.retain(|&p| p != pane);
    }

    /// Forget panes the tree no longer has (closed tab, new layout).
    pub fn prune(&mut self, tree: &Tree<Pane>) {
        self.popped.retain(|p| tree.tiles.find_pane(p).is_some());
        if self
            .maximized
            .is_some_and(|t| Self::pane_of(tree, t).is_none())
        {
            self.maximized = None;
        }
    }
}

/// A small painted icon button (egui's bundled fonts have no ⛶ / ⧉), named
/// for screen readers and AccessKit-driven tests.
fn icon_button(ui: &mut Ui, name: &str, popout: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, name));
    if ui.is_rect_visible(rect) {
        let v = ui.style().interact(&resp);
        if resp.hovered() {
            ui.painter().rect_filled(rect, 3.0, v.bg_fill);
        }
        let c = rect.center();
        let sq = |dx: f32, dy: f32, s: f32| {
            egui::Rect::from_center_size(c + egui::vec2(dx, dy), egui::vec2(s, s))
        };
        let stroke = egui::Stroke::new(1.3_f32, v.fg_stroke.color);
        let paint = ui.painter();
        if popout {
            paint.rect_stroke(sq(-2.0, 2.0, 8.0), 1.0, stroke, egui::StrokeKind::Inside);
            paint.rect_stroke(sq(2.0, -2.0, 8.0), 1.0, stroke, egui::StrokeKind::Inside);
        } else {
            paint.rect_stroke(sq(0.0, 0.0, 11.0), 1.0, stroke, egui::StrokeKind::Inside);
        }
    }
    resp.on_hover_text(name)
}

/// Draw the tile tree, or only the maximized pane under a slim header
/// ("<Pane> · maximized", Restore, pop out). A maximized tile that vanished
/// is cleared and the tree draws as usual.
pub fn show_tiles<P>(tree: &mut Tree<Pane>, b: &mut ViewBehavior<'_, P>, ui: &mut Ui)
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    let max = b
        .detached
        .maximized
        .and_then(|t| Detached::pane_of(tree, t).map(|p| (t, p)));
    let Some((tile, mut pane)) = max else {
        b.detached.maximized = None;
        tree.ui(b, ui);
        return;
    };
    ui.horizontal(|ui| {
        ui.strong(format!("{} · maximized", pane.title()));
        if ui
            .button("Restore")
            .on_hover_text(format!(
                "Back to the full layout ({})",
                crate::settings::hint(ui.ctx(), "app.cancel")
            ))
            .clicked()
        {
            b.actions.push(ViewAction::ToggleMaximize(tile));
        }
        if icon_button(ui, "pop out pane", true).clicked() {
            b.actions.push(ViewAction::PopOut(pane));
        }
    });
    ui.separator();
    // `pane_ui` draws into `max_rect`, which a tile normally gets exactly.
    let rect = ui.available_rect_before_wrap();
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    let _ = b.pane_ui(&mut child, tile, &mut pane);
}

/// One native window per popped pane, drawn with the same behaviour (and so
/// the same borrows of app state) as the tree. Closing the OS window brings
/// the pane back; the close request belongs to that viewport, so the shell's
/// quit handling on the root viewport never sees it.
pub fn show_popouts<P>(
    ctx: &egui::Context,
    tree: &Tree<Pane>,
    dataset: &str,
    b: &mut ViewBehavior<'_, P>,
) where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    for mut pane in b.detached.popped.clone() {
        let Some(tile) = tree.tiles.find_pane(&pane) else {
            continue;
        };
        let id = egui::ViewportId::from_hash_of(("sorrel-popout", dataset, pane));
        let builder = egui::ViewportBuilder::default()
            .with_title(format!("{} — Sorrel", pane.title()))
            .with_inner_size([900.0, 640.0])
            .with_fullscreen(b.detached.fullscreen.contains(&pane));
        b.in_popout = true;
        let closed = ctx.show_viewport_immediate(id, builder, |ui, class| {
            crate::settings::capture_input(ui.ctx());
            if class == egui::ViewportClass::EmbeddedWindow {
                // No native windows here (tests, exotic backends): a floating
                // egui window; its close is the placeholder's button.
                // allocate_ui keeps only the content's used rect, which can be
                // empty (plots fill what they are given): pin the size so the
                // window frames the pane and receives the pointer over it.
                let size = egui::vec2(640.0, 440.0);
                ui.allocate_ui(size, |ui| {
                    ui.set_min_size(size);
                    let _ = b.pane_ui(ui, tile, &mut pane);
                });
                return false;
            }
            // The builder above applies the stored fullscreen state.
            for action in crate::settings::consume(ui.ctx(), crate::shortcuts::Scope::Window) {
                match action {
                    crate::shortcuts::Action::Fullscreen => {
                        b.detached.toggle_fullscreen(pane);
                        ui.ctx().request_repaint_of(egui::ViewportId::ROOT);
                    }
                    crate::shortcuts::Action::Settings => {
                        crate::settings::request_window(ui.ctx(), action);
                    }
                    _ => {}
                }
            }
            b.actions.extend(
                screenshot_events(ui.ctx())
                    .into_iter()
                    .map(|(pane, image)| ViewAction::SaveScreenshot(pane, image)),
            );
            // Only the focused window receives key events, so a chord is
            // handled once, by whichever window has focus. Esc here runs the
            // normal cancel chain (lasso first) and never closes the window.
            for action in crate::settings::consume(ui.ctx(), crate::shortcuts::Scope::Application) {
                crate::settings::request_window(ui.ctx(), action);
            }
            let keys = configured_key_intents(ui.ctx());
            b.actions.extend(keys.into_iter().map(ViewAction::Intent));
            egui::CentralPanel::default().show_inside(ui, |ui| {
                let _ = b.pane_ui(ui, tile, &mut pane);
            });
            ui.input(|i| i.viewport().close_requested())
        });
        b.in_popout = false;
        if closed {
            b.actions.push(ViewAction::BringBack(pane));
        }
    }
}

/// Default-map test adapter. Production dispatch always uses the shared,
/// user-configured map in `configured_key_intents`.
#[cfg(test)]
fn key_intents(events: &[egui::Event], text_input_active: bool) -> Vec<crate::intent::Intent> {
    crate::shortcuts::Keymap::default()
        .actions(
            events,
            crate::shortcuts::Scope::Recording,
            text_input_active,
        )
        .into_iter()
        .filter_map(|a| match a {
            crate::shortcuts::Action::Intent(i) => Some(i),
            _ => None,
        })
        .collect()
}

pub fn configured_key_intents(ctx: &egui::Context) -> Vec<crate::intent::Intent> {
    crate::settings::actions(ctx, crate::shortcuts::Scope::Recording)
        .into_iter()
        .filter_map(|a| match a {
            crate::shortcuts::Action::Intent(i) => Some(i),
            _ => None,
        })
        .collect()
}

/// The pane screenshots delivered to the viewport `ctx` is drawing, each
/// cropped to the rect it asked for. A screenshot event belongs to the
/// viewport it was requested from; the rect is in that viewport's
/// coordinates, so a pop-out's crop is never taken from the main window.
pub fn screenshot_events(ctx: &egui::Context) -> Vec<(Pane, egui::ColorImage)> {
    let (vp, ppp) = (ctx.viewport_id(), ctx.pixels_per_point());
    ctx.input(|i| screenshots_in(&i.events, vp, ppp))
}

fn screenshots_in(
    events: &[egui::Event],
    viewport: egui::ViewportId,
    ppp: f32,
) -> Vec<(Pane, egui::ColorImage)> {
    events
        .iter()
        .filter_map(|ev| match ev {
            egui::Event::Screenshot {
                viewport_id,
                user_data,
                image,
            } if *viewport_id == viewport => {
                let &(pane, rect) = user_data
                    .data
                    .as_ref()?
                    .downcast_ref::<(Pane, egui::Rect)>()?;
                Some((pane, image.region(&rect, Some(ppp))))
            }
            _ => None,
        })
        .collect()
}

/// Configured window actions for the root viewport (pop-outs keep their
/// fullscreen state in `Detached` instead).
pub fn window_shortcuts(ctx: &egui::Context) {
    for action in crate::settings::consume(ctx, crate::shortcuts::Scope::Window) {
        match action {
            crate::shortcuts::Action::Fullscreen => {
                let on = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!on));
            }
            crate::shortcuts::Action::Settings => crate::settings::open(ctx),
            _ => {}
        }
    }
}

/// Side effects a pane wants the app to apply after the frame — views only
/// read the session, so mutations are queued here.
pub enum ViewAction {
    /// Seek the trace window to this sample (Raster click).
    Seek(u64),
    Janus {
        expected_version: u64,
        command: sorrel_data::CurationCommand,
    },
    /// Lasso and k-means keep the hits in the original cluster; a threshold moves them out.
    Split {
        expected_version: u64,
        splits: Vec<(ClusterId, Vec<u32>)>,
        keep_selected: bool,
    },
    CutCcgBin(crate::brush::SpikeBrushKey),
    Suggest(SuggestAction),
    Rehome(RehomeAction),
    /// Similar-pane row click: make `cluster` the similar selection
    /// (`add == false`) or toggle it in the similar part (`add == true`).
    /// The best clusters are kept either way (phy `_similar_selected`).
    SelectSimilar {
        cluster: ClusterId,
        add: bool,
    },
    /// Waveforms click on a channel box: edit the FeatureView's channel set
    /// (Shift toggles, Ctrl sets A, Ctrl+right sets B; phy `select_channel`).
    Channel(crate::feature_view::ChannelEdit),
    /// Open a closed pane in the tab group that asked for it.
    AddPane(Pane, TileId),
    /// Tab-bar button, header button, `:max`: maximize this pane's tile, or
    /// restore when it already is.
    ToggleMaximize(TileId),
    /// Move the pane to its own OS window.
    PopOut(Pane),
    /// Pop-out closed or "Bring back" clicked.
    BringBack(Pane),
    /// A key chord pressed in a pop-out window, run like the main window's.
    Intent(crate::intent::Intent),
    /// phy `screenshot`: save this pane's area of the window as a PNG.
    /// `rect` is in the coordinates of the viewport that drew the pane (the
    /// main window or a pop-out), which the screenshot is requested from.
    Screenshot(Pane, egui::Rect, egui::ViewportId),
    /// A pop-out's pane screenshot, cropped, ready to save.
    SaveScreenshot(Pane, egui::ColorImage),
    /// Inspect a pending split without arming a cut or deciding the proposal.
    PreviewSplit(u64),
    /// Proposals card: accept or reject proposal `id`.
    Decide {
        id: u64,
        accept: bool,
    },
    /// History row: check out this node (`None` = the sort as loaded).
    Checkout(Option<u64>),
    PreviewRecluster {
        brush: crate::brush::SpikeBrush,
        select_sources: bool,
    },
    ApplyRecluster,
}

/// One card per waiting proposal: who proposed what and how sure, the
/// reasons, the clusters (click to select them and see the evidence in the
/// other panes), and Accept / Reject.
fn proposals_view(
    ui: &mut Ui,
    proposals: &[Proposal],
    actions: &mut Vec<ViewAction>,
    selected: &[ClusterId],
    brushes: &mut crate::brush::Brushes,
) {
    if proposals.is_empty() {
        ui.weak(
            "No proposals. With Agent: Propose in the top bar, MCP agents' edits wait here \
             for you; `propose` always does.",
        );
        return;
    }
    let theme = crate::theme::Theme::from_ui(ui);
    for p in proposals {
        let card = egui::Frame::group(ui.style())
            .stroke(egui::Stroke::new(
                1.0_f32,
                theme.caption.gamma_multiply(0.5),
            ))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(egui::RichText::new(crate::app::describe_proposal(p)).strong());
                for r in &p.reasons {
                    ui.label(format!("• {r}"));
                }
                ui.horizontal_wrapped(|ui| {
                    let clusters = p.clusters();
                    for &c in &clusters {
                        if ui
                            .small_button(format!("c{}", c.0))
                            .on_hover_text("Select the proposal's clusters")
                            .clicked()
                        {
                            actions
                                .push(ViewAction::Suggest(SuggestAction::Select(clusters.clone())));
                        }
                    }
                    if matches!(p.action, sorrel_data::proposals::Action::Split { .. }) {
                        let (label, tip) = if p.is_rerun_rehome() {
                            (
                                "Preview re-home",
                                "Highlight the proposed core spikes to move in Features and Amplitudes. Esc clears the preview.",
                            )
                        } else {
                            (
                                "Preview split",
                                "Highlight the proposed spikes in Features and Amplitudes. Esc clears the preview.",
                            )
                        };
                        if ui.button(label).on_hover_text(tip).clicked() {
                            actions.push(ViewAction::PreviewSplit(p.id));
                        }
                    }
                    ui.separator();
                    if ui.button("Accept").clicked() {
                        actions.push(ViewAction::Decide {
                            id: p.id,
                            accept: true,
                        });
                    }
                    if ui.button("Reject").clicked() {
                        actions.push(ViewAction::Decide {
                            id: p.id,
                            accept: false,
                        });
                    }
                });
            });
        if card.response.contains_pointer() {
            if let sorrel_data::proposals::Action::Merge { clusters } = &p.action {
                if clusters.iter().any(|c| selected.contains(c)) {
                    if let Some(&c) = clusters.iter().find(|c| !selected.contains(c)) {
                        brushes.ghost_next = Some(crate::brush::Ghost::Merge(c));
                    }
                }
            }
        }
    }
}

/// Trace-pane state the toolbar and mouse navigation edit in place.
pub struct TraceControls<'a> {
    pub window_start: &'a mut u64,
    pub window_len: &'a mut u32,
    pub target_points: usize,
    pub cfg: &'a mut TracePreproc,
    pub gpu: Option<&'a GpuTracePreproc>,
    pub cache: &'a mut TraceCache,
    /// Shank id per raw channel (empty = one shank); enables per-shank CMR.
    pub shanks: &'a [u32],
    pub per_shank: &'a mut bool,
    pub display: crate::widgets::TraceDisplay,
}

/// Borrows of everything the panes draw from, built fresh each frame.
pub struct ViewBehavior<'a, P: DataProvider> {
    pub session: &'a Session<P>,
    pub selection: &'a [ClusterId],
    /// Agent proposals waiting for a decision, oldest first.
    pub proposals: &'a [Proposal],
    pub label_str: fn(&P::Label) -> &'static str,
    pub channel_positions: &'a [[f32; 2]],
    pub waveform_cache: &'a mut WaveformCache,
    pub feature_state: &'a mut FeatureViewState,
    /// `feature_state.link()`, taken once per frame: what the Features pane
    /// shares with the Waveforms pane (channel set, focus, linked spikes).
    pub feature_link: &'a crate::feature_view::FeatureLink,
    pub amplitude_state: &'a mut AmplitudeViewState,
    pub raster_cache: &'a mut RasterCache,
    pub suggest_cache: &'a mut SuggestCache,
    pub rehome: &'a mut RehomeState,
    pub host: &'a std::sync::Arc<sorrel_data::SessionHost<P>>,
    pub focused_cluster: Option<ClusterId>,
    pub ccg_cache: &'a mut CcgCache,
    /// Persisted per-view parameters (`UiPrefs.views`).
    pub view_params: &'a mut crate::prefs::ViewParams,
    /// SimilarityView: ranked list memo, table state, row cache, best clusters.
    pub similar: SimilarityPane<'a>,
    pub quality_cache: &'a mut QualityCache,
    /// Shared session + repaint handle for panes that compute on a worker.
    pub jobs: &'a JobCtx<Session<P>>,
    /// Dataset events (`events.csv` / `events.npy`), if any.
    pub events: Option<&'a Events>,
    /// Per-spike depths when the backend can estimate them.
    pub depths: Option<&'a SpikeDepths>,
    pub cluster_scatter: &'a mut ClusterScatterState,
    pub template_features: &'a mut TemplateFeatureState,
    pub psth_state: &'a mut PsthState,
    pub psth_cache: &'a mut PsthCache,
    pub trace: TraceControls<'a>,
    /// Panes currently closed, for the per-group "+" menu.
    pub closed: Vec<Pane>,
    /// The visible tab of every tab group; only these show a close button.
    pub active_tabs: Vec<TileId>,
    /// phy `toggle_auto_update`: panes showing a frozen selection instead
    /// of the live one.
    pub frozen: &'a mut std::collections::HashMap<Pane, Vec<ClusterId>>,
    /// The cluster table's visible rows, in display order.
    pub table_order: &'a [ClusterId],
    pub template_grid: &'a mut TemplateGridCache,
    pub trace_image: &'a mut TraceImageCache,
    pub spike_attrs: &'a mut SpikeAttrState,
    pub(crate) sort: &'a mut crate::sort_view::SortView,
    pub(crate) recluster: Option<&'a crate::sort_view::ReclusterBackend<P>>,
    /// Colour of each unselected cluster under the colour scheme, and a
    /// generation that changes with it.
    pub colours: &'a [Option<egui::Color32>],
    pub colours_gen: u64,
    /// Shift+wheel notches over the coloured panes this frame.
    pub scheme_delta: i32,
    /// phy `toggle_spike_reorder` (Ctrl+R).
    pub spike_reorder: bool,
    /// Pane whose screenshot was asked for from its tab menu.
    pub screenshot: &'a mut Option<Pane>,
    /// Maximized and popped-out panes; also records the pane under the pointer.
    pub detached: &'a mut Detached,
    /// Cross-view brushes (spikes, time range, hovered spike, ghost): read
    /// the current values, write `spikes` / `time` / `*_next`.
    pub brushes: &'a mut crate::brush::Brushes,
    /// Set while a pop-out window draws its pane, so the pane is not replaced
    /// by the "In its own window" placeholder there.
    pub in_popout: bool,
    pub actions: Vec<ViewAction>,
}

impl<P: DataProvider> ViewBehavior<'_, P> {
    fn trace_pane(&mut self, ui: &mut Ui) {
        let session = self.session;
        let sr = session.provider.sample_rate().max(1.0);
        let n_samples = session.provider.n_samples().0;
        let janus = session.provider.generative().is_some();
        // A padded component can be shorter than the classical minimum,
        // especially where a recording ends. Do not expand it on the next frame.
        let min_len = if janus {
            1
        } else {
            ((sr * 0.001) as u32).max(1)
        };
        let max_len = ((sr * 5.0) as u32).max(min_len);
        if janus {
            self.trace
                .cache
                .janus
                .get_or_insert_with(Default::default)
                .toolbar(
                    ui,
                    self.trace.cfg,
                    session,
                    self.focused_cluster,
                    (*self.trace.window_start, *self.trace.window_len),
                );
        }
        ui.horizontal(|ui| {
            let window_ms = *self.trace.window_len as f32 * 1000.0 / sr;
            ui.label(format!(
                "t = {:.3} / {:.1} s",
                *self.trace.window_start as f64 / sr as f64,
                n_samples as f64 / sr as f64
            ))
            .on_hover_text(format!(
                "Window start sample: {}\nWindow length samples: {}\n\
                 Sample rate: {:.1} kHz\nAlt+Left/Right pan by one window · drag or wheel \
                 pans · Ctrl-wheel zooms",
                *self.trace.window_start,
                *self.trace.window_len,
                sr / 1000.0
            ));
            ui.separator();
            let mut new_ms = window_ms;
            let resp = ui.add(
                egui::Slider::new(&mut new_ms, 1.0..=5000.0)
                    .logarithmic(true)
                    .text("ms")
                    .clamping(if janus {
                        egui::SliderClamping::Edits
                    } else {
                        egui::SliderClamping::Always
                    }),
            );
            if resp.changed() {
                *self.trace.window_len =
                    (((new_ms / 1000.0) * sr).round() as u32).clamp(min_len, max_len);
            }
            if janus {
                let len = (*self.trace.window_len)
                    .max(1)
                    .min(n_samples.min(u32::MAX as u64) as u32);
                *self.trace.window_len = len;
                *self.trace.window_start =
                    (*self.trace.window_start).min(n_samples.saturating_sub(len as u64));
                return;
            }
            ui.separator();
            let mut hp_on = self.trace.cfg.hp().is_some();
            let mut cmr_on = self.trace.cfg.has_cmr();
            let hp_changed = ui
                .checkbox(&mut hp_on, "HP 300 Hz")
                .on_hover_text("High-pass filter the trace before display.")
                .changed();
            let cmr_changed = ui
                .checkbox(&mut cmr_on, "CMR")
                .on_hover_text("Common-median referencing across channels.")
                .changed();
            if hp_changed || cmr_changed {
                let hp = hp_on.then_some(TracePreproc::HP_DEFAULT_HZ);
                *self.trace.cfg = TracePreproc::from_flags(hp, cmr_on);
            }
            let n_shanks = {
                let mut ids: Vec<u32> = self.trace.shanks.to_vec();
                ids.sort_unstable();
                ids.dedup();
                ids.len()
            };
            if n_shanks > 1 {
                ui.add_enabled(
                    cmr_on,
                    egui::Checkbox::new(self.trace.per_shank, "per shank"),
                )
                .on_hover_text(format!(
                    "Reference each of the {n_shanks} shanks by its own median (CPU path)."
                ));
            }
            // Remote guest: the raw window streams in; keep repainting so
            // it fills in without the user having to move the mouse.
            if session.provider.pending_fetches() > 0 {
                ui.separator();
                ui.spinner();
                ui.weak("fetching trace…");
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(50));
            }
            if !self.selection.is_empty() {
                let (lo, hi) = (
                    *self.trace.window_start,
                    *self.trace.window_start + *self.trace.window_len as u64,
                );
                let n: usize = self
                    .selection
                    .iter()
                    .map(|&c| {
                        let t = session.spike_times(c);
                        t.partition_point(|s| s.0 < hi) - t.partition_point(|s| s.0 < lo)
                    })
                    .sum();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let text = format!(
                        "{n} selected spike{} in window",
                        if n == 1 { "" } else { "s" }
                    );
                    ui.add(egui::Label::new(egui::RichText::new(text).weak()).truncate());
                });
            }
        });

        // Spike markers for the selection, on each cluster's peak channel.
        let selected = self.selection;
        let (pre, post) = crate::waveform_view::waveform_window(&session.provider);
        self.waveform_cache.ensure(session, selected, pre, post);
        let markers: Vec<TraceMarker<'_>> = selected
            .iter()
            .enumerate()
            .map(|(slot, &c)| TraceMarker {
                cluster: c,
                colour: selection_colour(slot),
                times: session.spike_times(c),
                channel: self.waveform_cache.peak_channel(slot),
            })
            .collect();
        // phy `toggle_highlighted_spikes` (Alt+S): every other cluster with a
        // spike in the window too, neutral, on its template's peak channel.
        let mut markers = markers;
        let ghost = match self.brushes.ghost {
            Some(crate::brush::Ghost::Merge(c)) if !selected.contains(&c) => Some(c),
            _ => None,
        };
        if self.trace.display.all_spikes {
            let times = session.cluster_index().all_spike_times();
            let (lo, hi) = (
                *self.trace.window_start,
                *self.trace.window_start + *self.trace.window_len as u64,
            );
            let (a, b) = (
                times.partition_point(|t| t.0 < lo),
                times.partition_point(|t| t.0 < hi),
            );
            let mut in_window: Vec<ClusterId> = session.spike_clusters_global()[a..b].to_vec();
            in_window.sort_unstable();
            in_window.dedup();
            for c in in_window
                .into_iter()
                .filter(|c| !selected.contains(c) && Some(*c) != ghost)
            {
                markers.push(TraceMarker {
                    cluster: c,
                    colour: ui.visuals().weak_text_color(),
                    times: session.spike_times(c),
                    channel: session
                        .primary_template(c)
                        .and_then(|t| crate::amplitude_view::peak_channel(session, t))
                        .map(|ch| ch as usize),
                });
            }
        }
        if let Some(c) = ghost {
            markers.push(TraceMarker {
                cluster: c,
                colour: crate::theme::candidate(ui.visuals().dark_mode),
                times: session.spike_times(c),
                channel: session
                    .primary_template(c)
                    .and_then(|t| crate::amplitude_view::peak_channel(session, t))
                    .map(|ch| ch as usize),
            });
        }

        let nav = trace_view(
            ui,
            session,
            *self.trace.window_start,
            *self.trace.window_len,
            self.trace.target_points,
            *self.trace.cfg,
            self.trace.gpu,
            &markers,
            self.trace.display,
            if janus || *self.trace.per_shank {
                self.trace.shanks
            } else {
                &[]
            },
            self.trace.cache,
            &mut *self.brushes,
        );
        if let Some(nav) = nav {
            let old_len = *self.trace.window_len;
            let new_len = ((old_len as f32 / nav.zoom).round() as u32).clamp(min_len, max_len);
            // Keep the time under the pointer fixed while zooming.
            let pivot = (nav.anchor * (old_len as f32 - new_len as f32)) as i64;
            let max_start = n_samples.saturating_sub(new_len as u64) as i64;
            let start = *self.trace.window_start as i64 + nav.pan + pivot;
            *self.trace.window_start = start.clamp(0, max_start.max(0)) as u64;
            *self.trace.window_len = new_len;
            if let Some(sample) = nav.pick {
                // ponytail: nearest spike in time within 1 ms on any
                // channel; phy also weighs the clicked channel.
                let times = self.session.cluster_index().all_spike_times();
                let i = times.partition_point(|t| t.0 < sample);
                let tol = (self.session.provider.sample_rate() * 0.001) as u64;
                let nearest = [i.checked_sub(1), Some(i)]
                    .into_iter()
                    .flatten()
                    .filter(|&j| j < times.len())
                    .min_by_key(|&j| times[j].0.abs_diff(sample))
                    .filter(|&j| times[j].0.abs_diff(sample) <= tol);
                if let Some(j) = nearest {
                    let c = self.session.spike_clusters_global()[j];
                    self.actions
                        .push(ViewAction::Suggest(SuggestAction::Select(vec![c])));
                }
            }
        }
    }
}

impl<P> Behavior<Pane> for ViewBehavior<'_, P>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    fn pane_ui(&mut self, ui: &mut Ui, tile_id: TileId, pane: &mut Pane) -> UiResponse {
        if !self.in_popout {
            if self.detached.popped.contains(pane) {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.3);
                    ui.weak("In its own window");
                    if ui.button("Bring back").clicked() {
                        self.actions.push(ViewAction::BringBack(*pane));
                    }
                });
                return UiResponse::None;
            }
            if ui.rect_contains_pointer(ui.max_rect()) {
                self.detached.hovered = Some(tile_id);
            }
        }
        if *self.screenshot == Some(*pane) {
            *self.screenshot = None;
            self.actions.push(ViewAction::Screenshot(
                *pane,
                ui.max_rect(),
                ui.ctx().viewport_id(),
            ));
        }
        let frozen = self.frozen.get(pane).map(|ids| {
            ids.iter()
                .copied()
                .filter(|&c| !self.session.spike_times(c).is_empty())
                .collect::<Vec<_>>()
        });
        // Inner padding: views draw edge to edge in the rect they are given.
        let padded = ui.max_rect().shrink2(egui::vec2(6.0, 4.0));
        let mut ui = ui.new_child(egui::UiBuilder::new().max_rect(padded));
        let ui = &mut ui;
        let session = self.session;
        let selected = frozen.as_deref().unwrap_or(self.selection);
        let scroll = |ui: &mut Ui, pane: Pane, f: &mut dyn FnMut(&mut Ui)| {
            egui::ScrollArea::vertical()
                .id_salt(pane.title())
                .show(ui, |ui| f(ui));
        };
        match *pane {
            Pane::Trace => self.trace_pane(ui),
            Pane::Summary => {
                selection_summary(ui, session, selected, self.label_str);
                ui.separator();
                ui.weak(format!(
                    "Keyboard and mouse help: {}.",
                    crate::settings::hint(ui.ctx(), "app.help")
                ));
            }
            Pane::Waveforms => crate::waveform_view::waveform_view_with_jobs(
                ui,
                session,
                selected,
                self.channel_positions,
                self.trace.shanks,
                self.waveform_cache,
                &mut self.view_params.waveform,
                self.feature_link,
                &*self.brushes,
                self.jobs,
                &mut self.actions,
            ),
            Pane::SpikeData => {
                if let Some(splits) = spike_attr_view(
                    ui,
                    session,
                    selected,
                    self.spike_attrs,
                    self.jobs,
                    self.spike_reorder,
                    &mut *self.brushes,
                ) {
                    self.actions.push(ViewAction::Split {
                        expected_version: session.version(),
                        splits,
                        keep_selected: true,
                    });
                }
            }
            Pane::TraceImage => {
                let shanks = if *self.trace.per_shank {
                    self.trace.shanks
                } else {
                    &[]
                };
                trace_image_view(
                    ui,
                    session,
                    *self.trace.window_start,
                    *self.trace.window_len,
                    *self.trace.cfg,
                    shanks,
                    self.trace.display.flip,
                    self.trace_image,
                );
            }
            Pane::Templates => {
                if let Some(next) = template_grid_view(
                    ui,
                    session,
                    selected,
                    self.table_order,
                    self.template_grid,
                    self.colours,
                    &mut self.scheme_delta,
                ) {
                    self.actions
                        .push(ViewAction::Suggest(SuggestAction::Select(next)));
                }
            }
            Pane::Amplitudes => {
                let shanks = if *self.trace.per_shank {
                    self.trace.shanks
                } else {
                    &[]
                };
                let feature = self.feature_state.amplitude_feature();
                match amplitude_view(
                    ui,
                    session,
                    selected,
                    self.amplitude_state,
                    self.jobs,
                    *self.trace.cfg,
                    shanks,
                    feature,
                    self.spike_reorder,
                    &mut *self.brushes,
                ) {
                    Some(AmpAction::LassoSplit(splits)) => self.actions.push(ViewAction::Split {
                        expected_version: session.version(),
                        splits,
                        keep_selected: true,
                    }),
                    Some(AmpAction::ThresholdSplit(splits)) => {
                        self.actions.push(ViewAction::Split {
                            expected_version: session.version(),
                            splits,
                            keep_selected: false,
                        })
                    }
                    Some(AmpAction::Seek(sample)) => self.actions.push(ViewAction::Seek(sample)),
                    None => {}
                }
            }
            Pane::Isi => {
                let (p, brushes, jobs, actions) = (
                    &mut self.view_params.isi,
                    &mut *self.brushes,
                    self.jobs,
                    &mut self.actions,
                );
                scroll(ui, *pane, &mut |ui| {
                    isi_view(ui, session, selected, p, brushes, jobs, actions)
                });
            }
            Pane::Ccg => {
                let (cache, p, jobs) = (&mut *self.ccg_cache, &mut self.view_params.ccg, self.jobs);
                let brushes = &mut *self.brushes;
                let actions = &mut self.actions;
                scroll(ui, *pane, &mut |ui| {
                    correlogram_grid_view(ui, session, selected, cache, jobs, p, brushes, actions)
                });
            }
            Pane::Features => {
                // Computed PCs and waveform scalars follow the trace pane's HP/CMR toggles.
                let shanks = if *self.trace.per_shank {
                    self.trace.shanks
                } else {
                    &[]
                };
                let cfg = *self.trace.cfg;
                if let Some(splits) = feature_view(
                    ui,
                    session,
                    selected,
                    self.feature_state,
                    &mut self.view_params.feature,
                    self.jobs,
                    cfg,
                    shanks,
                    self.trace.shanks,
                    self.spike_reorder,
                    self.brushes,
                    self.depths,
                    (*self.trace.window_start, *self.trace.window_len),
                ) {
                    self.actions.push(ViewAction::Split {
                        expected_version: session.version(),
                        splits,
                        keep_selected: true,
                    });
                }
                if let Some(sample) = self.feature_state.seek.take() {
                    self.actions.push(ViewAction::Seek(sample));
                }
            }
            Pane::Raster => {
                let window = (*self.trace.window_start, *self.trace.window_len);
                match raster_view(
                    ui,
                    session,
                    selected,
                    window,
                    self.raster_cache,
                    (self.colours, self.colours_gen),
                    &mut self.scheme_delta,
                    &mut *self.brushes,
                ) {
                    Some(RasterClick::Seek(sample)) => self.actions.push(ViewAction::Seek(sample)),
                    Some(RasterClick::Select(c, add)) => {
                        let mut next = if add { selected.to_vec() } else { Vec::new() };
                        match next.iter().position(|&s| s == c) {
                            Some(i) => {
                                next.remove(i);
                            }
                            None => next.push(c),
                        }
                        if !next.is_empty() {
                            self.actions
                                .push(ViewAction::Suggest(SuggestAction::Select(next)));
                        }
                    }
                    None => {}
                }
            }
            Pane::Rate => firing_rate_view(
                ui,
                session,
                selected,
                &mut self.view_params.rate,
                &mut *self.brushes,
            ),
            Pane::Probe => {
                if let Some(edit) = probe_view(
                    ui,
                    session,
                    selected,
                    self.channel_positions,
                    self.waveform_cache,
                    self.feature_link,
                ) {
                    self.actions.push(ViewAction::Channel(edit));
                }
            }
            Pane::Similar => {
                let hidden = &mut self.view_params.hidden_cols;
                if let Some((cluster, add)) = similarity_view(
                    ui,
                    session,
                    selected,
                    &mut self.similar,
                    hidden,
                    self.jobs,
                    self.brushes,
                ) {
                    self.actions
                        .push(ViewAction::SelectSimilar { cluster, add });
                }
            }
            Pane::Stats => scroll(ui, *pane, &mut |ui| {
                cluster_statistics_view_for(ui, session, selected)
            }),
            Pane::Quality => {
                let cache = &mut *self.quality_cache;
                let (jobs, brushes) = (self.jobs, &*self.brushes);
                scroll(ui, *pane, &mut |ui| {
                    quality_view(ui, session, selected, cache, jobs, brushes)
                });
            }
            Pane::Suggest => {
                self.suggest_cache.selection = selected.to_vec();
                let brushes = &mut *self.brushes;
                let label_str = self.label_str;
                let jobs = self.jobs;
                let action = egui::ScrollArea::vertical()
                    .id_salt(pane.title())
                    .show(ui, |ui| {
                        suggest_view(ui, session, self.suggest_cache, label_str, jobs, brushes)
                    })
                    .inner;
                if let Some(act) = action {
                    self.actions.push(ViewAction::Suggest(act));
                }
            }
            Pane::Rehome => {
                let donor = frozen.as_ref().map_or_else(
                    || self.focused_cluster.or_else(|| selected.first().copied()),
                    |ids| ids.first().copied(),
                );
                let action = egui::ScrollArea::vertical()
                    .id_salt(pane.title())
                    .show(ui, |ui| {
                        rehome_view(ui, session, donor, self.rehome, self.host, self.brushes)
                    })
                    .inner;
                if let Some(action) = action {
                    self.actions.push(ViewAction::Rehome(action));
                }
            }
            Pane::Proposals => {
                let proposals = self.proposals;
                let actions = &mut self.actions;
                scroll(ui, *pane, &mut |ui| {
                    proposals_view(ui, proposals, actions, self.selection, self.brushes)
                });
            }
            Pane::History => {
                let actions = &mut self.actions;
                let brushes = &mut *self.brushes;
                scroll(ui, *pane, &mut |ui| {
                    if let Some(node) = crate::history_view::history_view(ui, session, brushes) {
                        actions.push(ViewAction::Checkout(node));
                    }
                });
            }
            Pane::Sort => self.sort.show(
                ui,
                crate::sort_view::SortContext {
                    session,
                    selected: self.selection,
                    jobs: self.jobs,
                    backend: self.recluster,
                    label_str: self.label_str,
                },
                self.brushes,
                &mut self.actions,
            ),
            Pane::DriftMap => {
                drift_map_view(ui, session, selected, self.depths, &mut *self.brushes)
            }
            Pane::ContamTime => contamination_over_time_view(ui, session, selected),
            Pane::Psth => psth_view(
                ui,
                session,
                selected,
                self.events,
                self.psth_state,
                self.psth_cache,
            ),
            Pane::TemplateFeatures => {
                if let Some(splits) = template_feature_view(
                    ui,
                    session,
                    selected,
                    self.template_features,
                    self.jobs,
                    &mut *self.brushes,
                ) {
                    self.actions.push(ViewAction::Split {
                        expected_version: session.version(),
                        splits,
                        keep_selected: true,
                    });
                }
            }
            Pane::ClusterScatter => {
                if let Some(clusters) = cluster_scatter_view(
                    ui,
                    session,
                    selected,
                    self.depths,
                    self.cluster_scatter,
                    self.colours,
                    &mut self.scheme_delta,
                ) {
                    self.actions
                        .push(ViewAction::Suggest(SuggestAction::Select(clusters)));
                }
            }
        }
        UiResponse::None
    }

    fn tab_title_for_pane(&mut self, pane: &Pane) -> egui::WidgetText {
        if self.frozen.contains_key(pane) {
            format!("🔒 {}", pane.title()).into()
        } else {
            pane.title().into()
        }
    }

    /// egui_tiles paints tab titles without widget info, so screen readers
    /// (and AccessKit-driven tests) cannot find or switch panes. Name them.
    fn on_tab_button(
        &mut self,
        tiles: &mut Tiles<Pane>,
        tile_id: TileId,
        response: egui::Response,
    ) -> egui::Response {
        if let Some(Tile::Pane(pane)) = tiles.get(tile_id) {
            let title = pane.title();
            response
                .widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, title));
            // phy view menu: freeze the view on this selection, or save it.
            let pane = *pane;
            response.context_menu(|ui| {
                let frozen = self.frozen.contains_key(&pane);
                if pane != Pane::Sort
                    && ui
                        .button(if frozen {
                            "Follow the selection"
                        } else {
                            "Freeze on this selection"
                        })
                        .clicked()
                {
                    if frozen {
                        self.frozen.remove(&pane);
                    } else {
                        self.frozen.insert(pane, self.selection.to_vec());
                    }
                    ui.close();
                }
                if ui.button("Save screenshot").clicked() {
                    *self.screenshot = Some(pane);
                    ui.close();
                }
            });
        }
        // egui_tiles never scrolls the strip to the active tab, so a tab
        // opened from the View menu or a keyboard shortcut could sit behind
        // the overflow arrows. Scroll once when a tab becomes active; the
        // user can still scroll the strip freely afterwards.
        let key = egui::Id::new("sorrel-tab-shown").with(tile_id);
        let active = self.active_tabs.contains(&tile_id);
        let shown = response
            .ctx
            .data(|d| d.get_temp::<bool>(key))
            .unwrap_or(false);
        if active && !shown {
            response.scroll_to_me(Some(egui::Align::Center));
        }
        response.ctx.data_mut(|d| d.insert_temp(key, active));
        response
    }

    /// Only the active tab shows its close button; a × on every tab cost
    /// ~20 px each and pushed most titles behind the overflow arrows.
    fn is_tab_closable(&self, _tiles: &Tiles<Pane>, tile_id: TileId) -> bool {
        // egui_tiles detaches the tab group while drawing its bar, so the
        // parent cannot be looked up here; `active_tabs` is taken up front.
        self.active_tabs.contains(&tile_id)
    }

    fn tab_bar_height(&self, _style: &egui::Style) -> f32 {
        30.0
    }

    fn gap_width(&self, _style: &egui::Style) -> f32 {
        6.0
    }

    fn tab_title_spacing(&self, _visuals: &egui::Visuals) -> f32 {
        5.0
    }

    /// 16 px hit target around an 8 px cross.
    fn close_button_outer_size(&self) -> f32 {
        16.0
    }

    fn close_button_inner_margin(&self) -> f32 {
        4.0
    }

    fn simplification_options(&self) -> SimplificationOptions {
        SimplificationOptions {
            // Keep a tab bar on lone panes so they stay named and closable.
            all_panes_must_have_tabs: true,
            ..Default::default()
        }
    }

    fn top_bar_right_ui(
        &mut self,
        tiles: &Tiles<Pane>,
        ui: &mut Ui,
        tile_id: TileId,
        tabs: &egui_tiles::Tabs,
        _scroll_offset: &mut f32,
    ) {
        // Right to left: pop out, maximize, then "+".
        if let Some((active, Tile::Pane(pane))) =
            tabs.active.and_then(|a| tiles.get(a).map(|t| (a, t)))
        {
            if icon_button(ui, "pop out pane", true).clicked() {
                self.actions.push(ViewAction::PopOut(*pane));
            }
            if icon_button(ui, "maximize pane", false).clicked() {
                self.actions.push(ViewAction::ToggleMaximize(active));
            }
        }
        if self.closed.is_empty() {
            return;
        }
        ui.menu_button("+", |ui| {
            for pane in self.closed.clone() {
                if ui.button(pane.title()).clicked() {
                    self.actions.push(ViewAction::AddPane(pane, tile_id));
                    ui.close();
                }
            }
        })
        .response
        .on_hover_text("Open a closed view in this group");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screenshots_belong_to_the_requesting_viewport() {
        let (root, popout) = (
            egui::ViewportId::ROOT,
            egui::ViewportId::from_hash_of("popout"),
        );
        let shot = |viewport_id| egui::Event::Screenshot {
            viewport_id,
            user_data: egui::UserData::new((
                Pane::Ccg,
                egui::Rect::from_min_size(egui::pos2(1.0, 1.0), egui::vec2(2.0, 3.0)),
            )),
            image: std::sync::Arc::new(egui::ColorImage::filled([8, 8], egui::Color32::RED)),
        };
        let events = [shot(root), shot(popout)];
        // Each viewport crops its own frame, once.
        for vp in [root, popout] {
            let got = screenshots_in(&events, vp, 1.0);
            assert_eq!(got.len(), 1);
            assert_eq!((got[0].0, got[0].1.size), (Pane::Ccg, [2, 3]));
        }
        assert!(screenshots_in(&events, egui::ViewportId::from_hash_of("other"), 1.0).is_empty());
    }

    #[test]
    fn default_tree_has_every_curation_pane_exactly_once() {
        let tree = default_tree();
        let n_panes = tree
            .tiles
            .tiles()
            .filter(|t| matches!(t, Tile::Pane(_)))
            .count();
        assert_eq!(n_panes, Pane::ALL.len() - 1);
        assert_eq!(missing_panes(&tree), vec![Pane::Sort]);
    }

    #[test]
    fn closing_then_adding_a_pane_round_trips() {
        let mut tree = default_tree();
        let id = tree.tiles.find_pane(&Pane::Ccg).unwrap();
        tree.remove_recursively(id);
        assert_eq!(missing_panes(&tree), vec![Pane::Ccg, Pane::Sort]);
        add_pane(&mut tree, Pane::Ccg, None);
        assert_eq!(missing_panes(&tree), vec![Pane::Sort]);
        // Adding again is idempotent.
        add_pane(&mut tree, Pane::Ccg, None);
        let n_ccg = tree
            .tiles
            .tiles()
            .filter(|t| matches!(t, Tile::Pane(Pane::Ccg)))
            .count();
        assert_eq!(n_ccg, 1);
    }

    #[test]
    fn empty_tree_gets_a_root_when_a_pane_is_added() {
        let mut tree: Tree<Pane> = Tree::empty(TREE_ID);
        add_pane(&mut tree, Pane::Trace, None);
        assert!(tree.root().is_some());
        assert_eq!(missing_panes(&tree).len(), Pane::ALL.len() - 1);
    }

    #[test]
    fn maximize_and_pop_out_transitions() {
        let mut tree = default_tree();
        let mut d = Detached::default();
        let features = tree.tiles.find_pane(&Pane::Features).unwrap();
        // No hovered pane yet: the target is Features, and it toggles.
        d.toggle_maximize_target(&tree);
        assert_eq!(d.maximized, Some(features));
        d.toggle_maximize_target(&tree);
        assert_eq!(d.maximized, None);
        // Popping out the maximized pane restores the tree first.
        d.toggle_maximize(&tree, features);
        d.pop_out(&tree, Pane::Features);
        assert_eq!((d.maximized, &d.popped[..]), (None, &[Pane::Features][..]));
        // A popped pane cannot be maximized, and popping twice is a no-op.
        d.toggle_maximize(&tree, features);
        d.pop_out(&tree, Pane::Features);
        assert_eq!((d.maximized, d.popped.len()), (None, 1));
        // F11 in a pop-out is remembered per pane (a recreated window comes
        // back full screen); bringing the pane back forgets it.
        d.toggle_fullscreen(Pane::Features);
        assert_eq!(d.fullscreen, [Pane::Features]);
        d.toggle_fullscreen(Pane::Features);
        assert!(d.fullscreen.is_empty());
        d.toggle_fullscreen(Pane::Features);
        d.bring_back(Pane::Features);
        assert!(d.popped.is_empty() && d.fullscreen.is_empty());
        // Closing a tab drops its pop-out and maximize state.
        d.pop_out(&tree, Pane::Ccg);
        d.toggle_maximize(&tree, features);
        tree.remove_recursively(tree.tiles.find_pane(&Pane::Ccg).unwrap());
        tree.remove_recursively(features);
        d.prune(&tree);
        assert!(d.popped.is_empty() && d.maximized.is_none());
    }

    #[test]
    fn key_intents_route_chords_and_ignore_releases_and_typing() {
        use crate::intent::Intent;
        let key = |key, pressed, modifiers| egui::Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers,
        };
        let none = egui::Modifiers::NONE;
        let events = [
            key(egui::Key::K, true, none),
            key(egui::Key::K, false, none),
            key(egui::Key::Escape, true, none),
            egui::Event::Text("k".into()),
        ];
        assert_eq!(
            key_intents(&events, false),
            vec![Intent::Split, Intent::Cancel]
        );
        // Typing in a text field: plain K is dropped, Esc still cancels.
        assert_eq!(key_intents(&events, true), vec![Intent::Cancel]);
    }

    #[test]
    fn tree_serialises_round_trip() {
        let mut tree = default_tree();
        add_pane(&mut tree, Pane::Sort, None);
        let json = serde_json::to_string(&tree).unwrap();
        let back: Tree<Pane> = serde_json::from_str(&json).unwrap();
        assert!(missing_panes(&back).is_empty());
        let sort = back.tiles.find_pane(&Pane::Sort).unwrap();
        assert!(active_tabs(&back).contains(&sort));
    }
}
