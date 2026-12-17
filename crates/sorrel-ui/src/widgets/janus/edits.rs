//! Inspector edits are staged against one session read. The app rechecks its
//! version under the host write lock before committing the command.

use super::input::{Cursor, Draft};
use super::{Action, Event, JanusAction, Queue, Scope, Selection, State};
use crate::theme::Theme;
use egui::Ui;
use sorrel_data::{CurationCommand as Cmd, DuplicateMode, NoteTarget, Session};
use sorrel_io::{ClusterId, DataProvider, SampleIndex};

fn button(ui: &mut Ui, label: &str, id: &str, enabled: bool) -> bool {
    ui.add_enabled(enabled, egui::Button::new(label))
        .on_hover_text(crate::settings::hint(ui.ctx(), id))
        .clicked()
}

/// The picker iterates dense Sorrel clusters, but stores only Janus unit IDs.
fn unit_picker<P: DataProvider>(
    ui: &mut Ui,
    session: &Session<P>,
    id: &str,
    focused: Option<ClusterId>,
    unit: &mut Option<i32>,
) {
    let units = || (0..session.n_clusters()).filter_map(|c| session.janus_unit_idx(ClusterId(c)));
    if unit.is_none_or(|u| session.janus_cluster(u).is_none()) {
        *unit = focused
            .and_then(|c| session.janus_unit_idx(c))
            .or_else(|| units().next());
    }
    egui::ComboBox::from_id_salt(id)
        .selected_text(unit.map_or_else(|| "No units".into(), |u| format!("Unit {u}")))
        .show_ui(ui, |ui| {
            for u in units() {
                ui.selectable_value(unit, Some(u), format!("Unit {u}"));
            }
        });
}

fn steps(cmd: &Cmd) -> &[Cmd] {
    match cmd {
        Cmd::Batch { children } => children,
        _ => std::slice::from_ref(cmd),
    }
}

impl State {
    pub(super) fn select<P: DataProvider>(&mut self, session: &Session<P>, id: i64) {
        self.error = None;
        self.selected = Selection::load(session, id)
            .map_err(|e| self.error = Some(format!("Component {id}: {e:#}")))
            .ok();
    }

    pub(crate) fn sync<P: DataProvider>(&mut self, session: &Session<P>) {
        let mut old = self.head;
        let mut new = session.head();
        if old == new {
            return;
        }
        self.head = new;
        self.cancel();
        self.requested = None;
        if let Some(s) = &self.selected {
            // Never reuse a preview, checkbox partition or seed from another head.
            self.select(session, s.component.component_id);
        }
        if let Some(editor) = &mut self.editor {
            editor.sync(session);
        }
        // Node IDs grow from parent to child. Walk both sides to their
        // common ancestor, including changes undone by a branch checkout.
        let mut components = std::collections::BTreeSet::new();
        let mut pending_changed = false;
        while old != new {
            let tip = if old > new { &mut old } else { &mut new };
            let (parent, _, _, cmd) = session.node(tip.unwrap()).unwrap();
            *tip = parent;
            for step in steps(cmd) {
                match step {
                    Cmd::SelectAlternative { component_id, .. }
                    | Cmd::ResolveDuplicate { component_id, .. }
                        if self.queue.is_some() =>
                    {
                        components.insert(*component_id);
                    }
                    Cmd::ApplyRefitPatch { component_id, .. } => {
                        pending_changed = true;
                        if let Some(id) = component_id {
                            components.insert(*id);
                        } else {
                            // A free window can touch more than one component.
                            self.queue = None;
                        }
                    }
                    Cmd::PromoteAbstention { .. }
                    | Cmd::RequestRescueSpike { .. }
                    | Cmd::RequestDeleteEvent { .. } => pending_changed = true,
                    _ => {}
                }
            }
        }
        if pending_changed {
            self.pending.clear();
            for record in session.pending_refits() {
                match record.command() {
                    Ok(cmd) => self.pending.push(cmd),
                    Err(err) => self.error = Some(format!("Pending refit: {err:#}")),
                }
            }
        }
        // Cross-group flags belong to active events, not evidence alternatives.
        if let Some(queue) = &mut self.queue {
            let mut changed = false;
            for id in components {
                if let Ok(i) = queue.rows.binary_search_by_key(&id, |r| r.id) {
                    if let Ok(row) = Queue::row(session, id) {
                        changed |= row.cross_group != queue.rows[i].cross_group;
                        queue.rows[i] = row;
                    }
                }
            }
            if changed {
                queue.refresh();
            }
        }
    }

    pub(super) fn pending_badge(&self, ui: &mut Ui) {
        if !self.pending.is_empty() {
            let deletes = self
                .pending
                .iter()
                .filter(|cmd| matches!(cmd, Cmd::RequestDeleteEvent { .. }))
                .count();
            for (label, count) in [
                ("rescued_pending_refit", self.pending.len() - deletes),
                ("delete_pending_refit", deletes),
            ] {
                if count > 0 {
                    ui.colored_label(Theme::from_ui(ui).warn, format!("{label} ×{count}"))
                        .on_hover_ui(|ui| {
                            for cmd in &self.pending {
                                ui.label(sorrel_data::describe_command(cmd));
                            }
                        });
                }
            }
        }
    }

    pub(crate) fn take_command<P: DataProvider>(&mut self, session: &Session<P>) -> Option<Cmd> {
        let action = self.requested.take()?;
        if self.refit.busy()
            && matches!(
                action,
                JanusAction::Rescue | JanusAction::PromoteSeed | JanusAction::DeleteEvent(_)
            )
        {
            return None;
        }
        if action == JanusAction::Rescue {
            let Cursor { tick, channel } = self.rescue.mark.take()?;
            let segment = session
                .provider
                .generative()?
                .segment_at(SampleIndex(tick))?;
            let target_unit_idx = self.rescue.unit?;
            session.janus_cluster(target_unit_idx)?;
            return Some(Cmd::RequestRescueSpike {
                segment_id: segment.segment_id,
                sample_index: i64::try_from(tick - segment.start_sample).ok()?,
                channel_hint: (!self.rescue.omit_channel).then_some(channel),
                target_unit_idx,
            });
        }
        if !self.open && action != JanusAction::CommitAlternative {
            return None;
        }
        if let Some(editor) = self.editor.as_ref().filter(|_| self.open) {
            return (action == JanusAction::ApplyNote && editor.can_apply()).then(|| {
                Cmd::SetNote {
                    target: editor.target,
                    text: editor.draft.text.clone(),
                }
            });
        }
        if let JanusAction::DeleteEvent(event_id) = action {
            return Some(Cmd::RequestDeleteEvent { event_id });
        }
        self.selected
            .as_ref()?
            .command(action, session, &self.pending)
    }
}

impl Selection {
    fn can_keep(&self, mode: DuplicateMode) -> bool {
        let kept = self.active.iter().filter(|(_, keep)| *keep).take(2).count();
        self.active.len() >= 2
            && match mode {
                DuplicateMode::SingleUnit => kept == 1,
                DuplicateMode::Superposition => kept >= 2,
            }
    }

    fn promoted_seeds<'a>(&self, pending: &'a [Cmd]) -> impl Iterator<Item = i64> + 'a {
        let id = self.component.component_id;
        pending.iter().filter_map(move |cmd| match cmd {
            Cmd::PromoteAbstention {
                component_id,
                rejected_seed_id,
                ..
            } if *component_id == id => Some(*rejected_seed_id),
            _ => None,
        })
    }

    fn commit_index(&self) -> Result<usize, &'static str> {
        if self.refit_alternatives {
            return Err(
                "Session-only refit alternatives are preview-only. The v1 journal cannot save their evidence.",
            );
        }
        self.preview()
            .filter(|alt| alt.score.is_some())
            .map(|alt| alt.alt_idx as usize)
            .ok_or("Preview a replayable, scored alternative first.")
    }

    fn command<P: DataProvider>(
        &self,
        action: JanusAction,
        session: &Session<P>,
        pending: &[Cmd],
    ) -> Option<Cmd> {
        let component_id = self.component.component_id;
        match action {
            JanusAction::CommitAlternative => Some(Cmd::SelectAlternative {
                component_id,
                alt_idx: self.commit_index().ok()?,
            }),
            JanusAction::PromoteSeed => {
                let (rejected_seed_id, target_unit_idx) = self.seed?;
                session.janus_cluster(target_unit_idx)?;
                if self
                    .promoted_seeds(pending)
                    .any(|id| id == rejected_seed_id)
                {
                    return None;
                }
                Some(Cmd::PromoteAbstention {
                    component_id,
                    rejected_seed_id,
                    target_unit_idx,
                })
            }
            JanusAction::KeepSingle | JanusAction::KeepSuperposition => {
                let mode = if action == JanusAction::KeepSingle {
                    DuplicateMode::SingleUnit
                } else {
                    DuplicateMode::Superposition
                };
                if !self.can_keep(mode) {
                    return None;
                }
                let mut keep_event_ids = Vec::new();
                let mut drop_event_ids = Vec::new();
                for (event, keep) in &self.active {
                    if *keep {
                        keep_event_ids.push(event.event_id);
                    } else {
                        drop_event_ids.push(event.event_id);
                    }
                }
                Some(Cmd::ResolveDuplicate {
                    component_id,
                    keep_event_ids,
                    drop_event_ids,
                    mode,
                })
            }
            _ => None,
        }
    }

    pub(super) fn commit_button(&self, ui: &mut Ui, requested: &mut Option<JanusAction>) {
        let commit = self.commit_index();
        let button = ui.add_enabled(commit.is_ok(), egui::Button::new("Commit Alternative"));
        if let Err(reason) = commit {
            button.on_disabled_hover_text(reason);
        } else if button
            .on_hover_text(crate::settings::hint(ui.ctx(), "janus.commit_alternative"))
            .clicked()
        {
            *requested = Some(JanusAction::CommitAlternative);
        }
    }

    pub(super) fn actions<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        session: &Session<P>,
        requested: &mut Option<JanusAction>,
        editor: &mut Option<Editor>,
        can_request: bool,
    ) {
        ui.horizontal_wrapped(|ui| {
            self.commit_button(ui, requested);
            if ui.button("Component note").clicked() {
                *editor = Some(Editor::new(
                    session,
                    NoteTarget::Component(self.component.component_id),
                    None,
                ));
            }
        });
        let duplicate = self.active.len() >= 2;
        ui.strong(if duplicate {
            "Resolve Duplicate · check active events to keep"
        } else {
            "Active events"
        });
        if self.active.is_empty() {
            ui.weak("No active events.");
        }
        for (event, keep) in &mut self.active {
            ui.horizontal_wrapped(|ui| {
                let label = event_label(event);
                if duplicate {
                    ui.checkbox(keep, label);
                } else {
                    ui.label(label);
                }
                if ui
                    .small_button(format!("Note event {}", event.event_id))
                    .clicked()
                {
                    *editor = Some(Editor::event(session, event));
                }
                if ui
                    .add_enabled(
                        can_request,
                        egui::Button::new(format!("Delete event {}", event.event_id)).small(),
                    )
                    .on_hover_text("Request deletion via refit. Offline requests remain pending.")
                    .clicked()
                {
                    *requested = Some(JanusAction::DeleteEvent(event.event_id));
                }
            });
        }
        if duplicate {
            ui.horizontal_wrapped(|ui| {
                if button(
                    ui,
                    "Keep Single",
                    "janus.keep_single",
                    self.can_keep(DuplicateMode::SingleUnit),
                ) {
                    *requested = Some(JanusAction::KeepSingle);
                }
                if button(
                    ui,
                    "Keep Superposition",
                    "janus.keep_superposition",
                    self.can_keep(DuplicateMode::Superposition),
                ) {
                    *requested = Some(JanusAction::KeepSuperposition);
                }
            });
        }
        ui.separator();
    }

    pub(super) fn promotion<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        session: &Session<P>,
        pending: &[Cmd],
        requested: &mut Option<JanusAction>,
    ) {
        let Some((id, unit)) = self.seed else { return };
        // A head change resets the picker, not the badges for other seeds.
        let mut selected_pending = false;
        for seed in self.promoted_seeds(pending) {
            selected_pending |= seed == id;
            ui.colored_label(
                Theme::from_ui(ui).warn,
                format!("Seed {seed} · rescued_pending_refit"),
            );
        }
        if selected_pending {
            return;
        }
        let mut target = Some(unit);
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("Seed {id} →"));
            unit_picker(ui, session, "promote-unit", None, &mut target);
            if button(
                ui,
                "Promote Rejected Seed",
                "janus.promote_seed",
                target.is_some(),
            ) {
                *requested = Some(JanusAction::PromoteSeed);
            }
        });
        if let Some(unit) = target {
            self.seed = Some((id, unit));
        }
    }
}

fn event_label(event: &Event) -> String {
    let badge = if event.flags & Event::RESCUED_PENDING_REFIT != 0 {
        " · rescued_pending_refit"
    } else {
        ""
    };
    format!(
        "Event {} · unit {} · segment {} · tick {}{badge}",
        event.event_id, event.unit_idx, event.segment_id, event.sample_index
    )
}

#[derive(Default)]
pub(super) struct Rescue {
    pinned: Option<Cursor>,
    unit: Option<i32>,
    omit_channel: bool,
    mark: Option<Cursor>,
}

impl Rescue {
    pub(super) fn controls<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        session: &Session<P>,
        focused: Option<ClusterId>,
        window: (u64, u32),
        requested: &mut Option<JanusAction>,
    ) {
        self.pinned = self.pinned.filter(|cursor| cursor.visible(window));
        unit_picker(ui, session, "rescue-unit", focused, &mut self.unit);
        if let Some(Cursor { tick, channel }) = self.pinned {
            if let Some(segment) = session
                .provider
                .generative()
                .unwrap()
                .segment_at(SampleIndex(tick))
            {
                ui.label(format!(
                    "Segment {} · tick {}",
                    segment.segment_id,
                    tick - segment.start_sample
                ));
            }
            let mut hint = !self.omit_channel;
            ui.checkbox(&mut hint, format!("Channel {channel}"));
            self.omit_channel = !hint;
        }
        let hint = format!("Click the residual to pin a sample, or press {} over it. Requests a refit; does not add an event.",
            crate::settings::hint(ui.ctx(), "janus.rescue"));
        if ui
            .add_enabled(
                self.pinned.is_some() && self.unit.is_some(),
                egui::Button::new("Mark Rescue Spike at Cursor"),
            )
            .on_hover_text(&hint)
            .on_disabled_hover_text(hint)
            .clicked()
        {
            *requested = Some(JanusAction::Rescue);
        }
    }
}

impl State {
    pub(super) fn can_rescue(&self) -> bool {
        self.layers.residual
            && self
                .selected
                .as_ref()
                .and_then(Selection::preview)
                .is_none()
    }

    pub(in crate::widgets) fn trace_cursor(
        &mut self,
        ui: &Ui,
        response: &egui::Response,
        plot: egui::Rect,
        (start, len): (u64, u32),
        channels: u32,
        flip: bool,
    ) {
        if !self.can_rescue() {
            return;
        }
        // The window slider can move the trace after the toolbar was drawn.
        self.rescue.pinned = self
            .rescue
            .pinned
            .filter(|cursor| cursor.visible((start, len)));
        let pin = response.clicked() && !ui.input(|i| i.modifiers.any());
        let mark = self.requested == Some(JanusAction::Rescue);
        if pin || mark {
            let pointer = if pin {
                response.interact_pointer_pos()
            } else {
                response.hover_pos()
            };
            let hovered = pointer.filter(|p| plot.contains(*p)).map(|p| {
                let x = f64::from(p.x - plot.left()) / f64::from(plot.width());
                let y = f64::from(p.y - plot.top()) / f64::from(plot.height());
                Cursor::from_plot((start, len), channels, flip, x, y)
            });
            if pin {
                self.rescue.pinned = hovered;
                ui.ctx().request_repaint();
            }
            if mark {
                self.rescue.mark = hovered.or(self.rescue.pinned);
            }
        }
        if let Some(cursor) = self.rescue.pinned {
            let x = plot.left() + (cursor.tick - start) as f32 / len as f32 * plot.width();
            ui.painter().vline(
                x,
                plot.y_range(),
                egui::Stroke::new(1.0_f32, Theme::from_ui(ui).warn),
            );
        }
    }
}

pub(super) struct Editor {
    target: NoteTarget,
    event_tick: Option<(u32, u64)>,
    draft: Draft,
    history: Vec<usize>,
    active: bool,
}

impl Editor {
    fn new<P: DataProvider>(
        session: &Session<P>,
        target: NoteTarget,
        event_tick: Option<(u32, u64)>,
    ) -> Self {
        let mut editor = Self {
            target,
            event_tick,
            draft: Draft::default(),
            history: Vec::new(),
            active: true,
        };
        editor.sync(session);
        editor
    }

    fn event<P: DataProvider>(session: &Session<P>, event: &Event) -> Self {
        Self::new(
            session,
            NoteTarget::Event(event.event_id),
            Some((event.segment_id, event.sample_index)),
        )
    }

    fn sync<P: DataProvider>(&mut self, session: &Session<P>) {
        let model = session.provider.generative().unwrap();
        self.active = match self.target {
            NoteTarget::Unit(u) => session.janus_cluster(u).is_some(),
            NoteTarget::Component(_) => true,
            NoteTarget::Event(id) => {
                let (segment, t) = self.event_tick.unwrap();
                model.event_rows(segment, t, t + 1).is_ok_and(|rows| {
                    rows.filter_map(|r| model.event_for_spike(r))
                        .any(|e| e.event_id == id)
                })
            }
        };
        // Historical unit notes can use the template's name. Resolve that
        // once per head, not once per note per repaint.
        let (kind, id, name) = match self.target {
            NoteTarget::Component(id) => ("component", id, None),
            NoteTarget::Event(id) => ("event", id, None),
            NoteTarget::Unit(id) => {
                let name = model
                    .template_versions()
                    .iter()
                    .find(|v| v.unit_idx == id as u32)
                    .map(|v| v.unit_id.as_str());
                ("unit", i64::from(id), name)
            }
        };
        let notes = session.bundle_notes();
        self.history.clear();
        for (i, note) in notes.iter().enumerate().rev() {
            if note.target_kind == kind
                && (note.target_id.as_i64() == Some(id)
                    || name.is_some_and(|s| note.target_id.as_str() == Some(s)))
            {
                self.history.push(i);
            }
        }
        self.draft
            .sync(self.history.first().map_or("", |&i| notes[i].text.as_str()));
    }

    fn can_apply(&self) -> bool {
        self.active && !self.draft.conflict && self.draft.changed()
    }

    fn ui<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        session: &Session<P>,
        requested: &mut Option<JanusAction>,
    ) -> bool {
        let title = match self.target {
            NoteTarget::Unit(id) => format!("Note · unit {id}"),
            NoteTarget::Component(id) => format!("Note · component {id}"),
            NoteTarget::Event(id) => format!("Note · event {id}"),
        };
        ui.push_id(&title, |ui| {
            ui.heading(&title);
            let label = ui.label("Note text");
            let id = ui.id().with("note");
            if ui.memory(|m| m.focused() == Some(id)) {
                if crate::settings::consume(ui.ctx(), Scope::Janus)
                    .contains(&Action::Janus(JanusAction::ApplyNote))
                {
                    *requested = Some(JanusAction::ApplyNote);
                }
                // Recording dispatch already handled undo/redo. Don't replay
                // the text widget's private undo stack over the new head.
                let shared = crate::settings::shared(ui.ctx());
                let settings = shared.lock().unwrap();
                ui.ctx().input_mut(|input| {
                    input.events.retain(|e| {
                        !matches!(e,
                        egui::Event::Key { key, pressed: true, modifiers, .. }
                            if settings.keymap.matches("curation.undo", *key, *modifiers)
                                || settings.keymap.matches("curation.redo", *key, *modifiers))
                    });
                });
            }
            ui.add(
                egui::TextEdit::multiline(&mut self.draft.text)
                    .id(id)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            )
            .labelled_by(label.id);
        });
        if !self.active {
            ui.colored_label(Theme::from_ui(ui).warn, "Target no longer active.");
        } else if self.draft.conflict {
            ui.colored_label(
                Theme::from_ui(ui).warn,
                "Note changed elsewhere. Copy your draft before reloading.",
            );
            if ui.button("Reload note").clicked() {
                self.draft = Draft::default();
                self.sync(session);
            }
        }
        let close = ui
            .horizontal(|ui| {
                if button(ui, "Apply note", "janus.apply_note", self.can_apply()) {
                    *requested = Some(JanusAction::ApplyNote);
                }
                ui.button(if self.draft.changed() {
                    "Discard draft"
                } else {
                    "Back"
                })
                .clicked()
            })
            .inner;
        ui.separator();
        ui.strong("Active note history · newest first");
        let notes = session.bundle_notes();
        egui::ScrollArea::vertical().show(ui, |ui| {
            for &i in &self.history {
                let note = &notes[i];
                if let Some(seq) = note.seq {
                    ui.weak(format!("#{seq}"));
                }
                ui.label(&note.text);
            }
        });
        close
    }
}

impl State {
    pub(super) fn notes<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        session: &Session<P>,
        (start, len): (u64, u32),
        focused: Option<ClusterId>,
    ) -> bool {
        if let Some(editor) = &mut self.editor {
            if editor.ui(ui, session, &mut self.requested) {
                self.editor = None;
            }
            return true;
        }
        ui.horizontal_wrapped(|ui| {
            unit_picker(ui, session, "note-unit", focused, &mut self.note_unit);
            if let Some(unit) = self.note_unit {
                if ui.button("Unit note").clicked() {
                    self.editor = Some(Editor::new(session, NoteTarget::Unit(unit), None));
                }
            }
            // Include isolated events. Trace rows and event_for_spike share tie
            // order; neither the time nor the wire row alone identifies a spike.
            let mut events = |ui: &mut Ui, delete: bool| {
                let model = session.provider.generative().unwrap();
                let times = session.cluster_index().all_spike_times();
                let lo = times.partition_point(|t| t.0 < start);
                let hi = times.partition_point(|t| t.0 < start + u64::from(len));
                if lo == hi {
                    ui.weak("No active events in the trace window.");
                }
                let height = ui.spacing().interact_size.y;
                egui::ScrollArea::vertical().max_height(280.0).show_rows(
                    ui,
                    height,
                    hi - lo,
                    |ui, rows| {
                        for row in rows {
                            if let Some(event) = model.event_for_spike(lo + row) {
                                if ui.button(event_label(&event)).clicked() {
                                    if delete {
                                        self.requested =
                                            Some(JanusAction::DeleteEvent(event.event_id));
                                    } else {
                                        self.editor = Some(Editor::event(session, &event));
                                    }
                                    ui.close();
                                }
                            }
                        }
                    },
                );
            };
            ui.menu_button("Event note", |ui| events(ui, false));
            ui.add_enabled_ui(!self.refit.busy(), |ui| {
                ui.menu_button("Delete event", |ui| events(ui, true))
                    .response
                    .on_hover_text("Request deletion of an active event in the trace window.");
            });
        });
        false
    }
}
