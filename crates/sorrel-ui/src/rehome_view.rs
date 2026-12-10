use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use egui::{RichText, Ui};
use sorrel_compute::rehome::TemporalStatus;
use sorrel_data::command::Method;
use sorrel_data::rehome::{
    analyze_rehome, capture_rehome_snapshot, RehomeCandidateReport, RehomeCommitPlan, RehomeConfig,
    RehomeReport, RehomeVerdict, RehomeWarning, ShortlistedCandidate, WaveformStatus,
};
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::{Session, SessionHost};
use sorrel_io::{ClusterId, DataProvider, HasGeometry};

use crate::brush::{BrushSource, Brushes, SpikeBrush};
use crate::jobs::Memo;
use crate::rerun_ui::RerunUiState;
use crate::theme::Theme;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RehomeKey {
    donor: ClusterId,
    metrics_version: u64,
    config_hash: u8,
    recompute_nonce: u64,
}

type RehomeResult = Result<RehomeReport, String>;

#[derive(Default)]
pub struct RehomeState {
    memo: Memo<RehomeKey, RehomeResult>,
    requested: Option<RehomeKey>,
    include_noise: bool,
    allow_notmerge_override: bool,
    recompute_nonce: u64,
    pub(crate) stale_basis: Option<&'static str>,
    pub(crate) rerun: RerunUiState,
    // Keep the stale plan's donor even if a concurrent edit changed the app
    // selection. A subsequent change of focus restores selection-following.
    retry_donor: Option<(ClusterId, Option<ClusterId>)>,
}

impl RehomeState {
    fn key(&self, donor: ClusterId, metrics_version: u64) -> RehomeKey {
        RehomeKey {
            donor,
            metrics_version,
            // All other config fields use defaults. Pack both editable bits without collisions.
            config_hash: u8::from(self.include_noise)
                | (u8::from(self.allow_notmerge_override) << 1),
            recompute_nonce: self.recompute_nonce,
        }
    }

    pub(crate) fn cancel(&mut self) {
        self.memo.cancel();
        self.rerun.cancel();
    }

    pub(crate) fn pending(&self) -> bool {
        self.memo.pending()
    }

    pub(crate) fn refresh(&mut self) {
        self.recompute_nonce = self.recompute_nonce.wrapping_add(1);
        self.set_requested(None);
    }

    pub(crate) fn basis_changed(
        &mut self,
        donor: ClusterId,
        focus: Option<ClusterId>,
        reason: &'static str,
    ) {
        self.refresh();
        self.stale_basis = Some(reason);
        self.retry_donor = Some((donor, focus));
    }

    pub(crate) fn follow_selection(&mut self) {
        self.retry_donor = None;
        self.stale_basis = None;
    }

    pub(crate) fn sync_rerun_basis<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        focus: Option<ClusterId>,
    ) -> Option<ClusterId> {
        if self
            .retry_donor
            .is_some_and(|(_, previous)| previous != focus)
        {
            self.follow_selection();
        }
        let donor = self
            .retry_donor
            .map_or(focus, |(id, _)| Some(id))
            .filter(|&id| !session.spike_times(id).is_empty());
        self.rerun.sync_basis(donor, session.metrics_version());
        donor
    }

    fn set_requested(&mut self, next: Option<RehomeKey>) -> bool {
        if self.requested == next {
            return false;
        }
        // Drop the receiver before polling, even if a superseded worker already sent its result.
        self.memo.invalidate();
        self.requested = next;
        true
    }

    #[cfg(test)]
    pub(crate) fn settle_test_job(&mut self) {
        self.memo.settle_test_job();
    }
}

fn rehome_job<P>(
    host: &SessionHost<P>,
    key: RehomeKey,
    config: &RehomeConfig,
    cancel: &AtomicBool,
) -> Option<RehomeResult>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    let snapshot = {
        let session = host.read();
        if cancel.load(Ordering::Relaxed)
            || session.metrics_version() != key.metrics_version
            || session.spike_times(key.donor).is_empty()
        {
            return None;
        }
        capture_rehome_snapshot(&session, key.donor, config)
    };
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    // The kernel has no internal cancellation hook. Job also checks the flag before publishing.
    Some(snapshot.map(|snapshot| {
        let mut report = analyze_rehome(&snapshot);
        // The pane needs the proposed rows, not every row's candidate fits.
        report.rows = Vec::new();
        report
    }))
}

pub enum RehomeAction {
    Review {
        donor: ClusterId,
        candidate: ClusterId,
        metrics_version: u64,
        global_rows: Vec<u32>,
    },
    Confirm {
        title: String,
        body: String,
        plan: Box<RehomeCommitPlan>,
    },
    ConfirmCoreMove {
        title: String,
        body: String,
        plan_id: String,
        candidate: ClusterId,
        rerun_unit: u32,
    },
}

pub(crate) fn clear_review_brush(brushes: &mut Brushes) {
    if brushes
        .spikes
        .as_ref()
        .is_some_and(|b| b.source == BrushSource::RehomePreview)
    {
        brushes.spikes = None;
    }
}

pub(crate) fn review_brush<P: DataProvider>(
    session: &Session<P>,
    donor: ClusterId,
    rows: &[u32],
) -> Option<SpikeBrush> {
    if rows.is_empty() {
        return None;
    }
    let live = session.cluster_index().global_indices(donor);
    let mut next = 0;
    let mut local = Vec::with_capacity(rows.len());
    for row in rows {
        next += live[next..].partition_point(|r| r < row);
        if live.get(next) != Some(row) {
            return None;
        }
        local.push(next as u32);
        next += 1;
    }
    SpikeBrush::new(
        BrushSource::RehomePreview,
        session.version(),
        [(donor, local)],
    )
}

pub(crate) fn rehome_view<P>(
    ui: &mut Ui,
    session: &Session<P>,
    donor: Option<ClusterId>,
    state: &mut RehomeState,
    host: &Arc<SessionHost<P>>,
    brushes: &mut Brushes,
) -> Option<RehomeAction>
where
    P: DataProvider + HasGeometry + ApplyPhyLabel,
    P::Label: PartialEq,
{
    ui.heading("Find where these spikes belong");
    let theme = Theme::from_ui(ui);
    let donor = state.sync_rerun_basis(session, donor);
    if let Some(reason) = state.stale_basis {
        let next = if donor.is_some() {
            "re-analyzing"
        } else {
            "donor is empty"
        };
        chip(
            ui,
            theme.warn,
            &format!("Basis changed ({reason}) — {next}"),
        );
    }
    let Some(donor) = donor else {
        if state.set_requested(None) {
            clear_review_brush(brushes);
        }
        ui.weak("Select a non-empty donor cluster.");
        return None;
    };
    let n = session.spike_times(donor).len();
    ui.horizontal_wrapped(|ui| {
        ui.strong(format!("Donor #{donor} ({n} spikes)"));
        if ui.small_button("Refresh").clicked() {
            state.refresh();
        }
        ui.checkbox(&mut state.include_noise, "Include noise");
        ui.checkbox(
            &mut state.allow_notmerge_override,
            "Allow notmerge override",
        );
    });
    let parents = session.parents(donor);
    if !parents.is_empty() {
        let parents = parents
            .iter()
            .map(|p| format!("#{p}"))
            .collect::<Vec<_>>()
            .join(", ");
        chip(
            ui,
            theme.caption,
            &format!("Split from: {parents} (provenance only — not default)"),
        );
    }
    ui.separator();

    let key = state.key(donor, session.metrics_version());
    if state.set_requested(Some(key)) {
        clear_review_brush(brushes);
    }
    let config = RehomeConfig {
        include_noise: state.include_noise,
        allow_notmerge_override: state.allow_notmerge_override,
        ..Default::default()
    };
    state.rerun.sync_rehome_config(&config);
    let rerun_action = ui
        .collapsing("Second opinion (Local sorter)", |ui| {
            state.rerun.show(ui, session, donor)
        })
        .body_returned
        .flatten();
    let ctx = ui.ctx().clone();
    let viewport = ctx.viewport_id();
    let host = Arc::clone(host);
    let report = state.memo.ensure_owned_optional(
        key,
        move || {
            ctx.request_repaint_of(viewport);
            if viewport != egui::ViewportId::ROOT {
                ctx.request_repaint_of(egui::ViewportId::ROOT);
            }
        },
        move |cancel| rehome_job(&host, key, &config, cancel),
    );
    let rehome_action = match report {
        Some(report) => {
            if state.stale_basis.take().is_some() {
                ui.ctx().request_repaint();
            }
            match report {
                Ok(report) => render_report(ui, report, key.metrics_version),
                Err(error) => {
                    ui.colored_label(theme.danger, error);
                    None
                }
            }
        }
        None => {
            if state.memo.pending() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.weak("Analyzing donor in the background…");
                });
            } else {
                ui.weak("No analysis result. Refresh to try again.");
            }
            None
        }
    };
    rerun_action.or(rehome_action)
}

pub(crate) fn chip(ui: &mut Ui, colour: egui::Color32, text: &str) {
    egui::Frame::new()
        .fill(colour.gamma_multiply(0.13))
        .corner_radius(5)
        .inner_margin(egui::Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(colour).strong())
        });
}

fn warning_label(warning: RehomeWarning) -> &'static str {
    match warning {
        RehomeWarning::DriftExtrapolation => "Drift extrapolation",
        RehomeWarning::UninformativeTemporalOverlap => "Uninformative temporal overlap",
        RehomeWarning::PotentialDuplicates => "Potential duplicates",
        RehomeWarning::WaveformUnavailable => "Waveform unavailable",
        RehomeWarning::PendingRemoteTrace => "Pending remote trace",
        RehomeWarning::NotMergeVeto => "notmerge veto",
        RehomeWarning::CollisionFlaggedRowsExcluded => "Collision-flagged rows excluded",
        RehomeWarning::TiedRowsUnresolved => "Tied rows unresolved",
    }
}

fn render_report(ui: &mut Ui, report: &RehomeReport, metrics_version: u64) -> Option<RehomeAction> {
    let theme = Theme::from_ui(ui);
    let (label, colour) = match report.verdict {
        RehomeVerdict::WholeMatch => ("Whole match", theme.good),
        RehomeVerdict::PartialMatch => ("Partial match", theme.text),
        RehomeVerdict::Ambiguous => ("Ambiguous", theme.warn),
        RehomeVerdict::NoConfidentMatch => ("No confident match", theme.caption),
        RehomeVerdict::InsufficientEvidence => ("Insufficient evidence", theme.warn),
        RehomeVerdict::ContradictedByTemporal => {
            ("Contradicted by temporal evidence", theme.danger)
        }
        RehomeVerdict::NotMergeVeto => ("Blocked by notmerge veto", theme.danger),
    };
    chip(ui, colour, label);
    if !report.warnings.is_empty() {
        ui.horizontal_wrapped(|ui| {
            for &warning in &report.warnings {
                chip(ui, theme.warn, warning_label(warning));
            }
        });
    }
    match &report.waveform_status {
        WaveformStatus::Unavailable(reason) => {
            ui.weak(reason);
        }
        WaveformStatus::PendingRemote => {
            ui.weak("Refresh once the host trace windows arrive.");
        }
        WaveformStatus::Usable => {}
    }
    if report.shortlist.is_empty() {
        ui.weak("No candidates shortlisted.");
    }
    let ordered = report.best.into_iter().chain(report.runner_up).chain(
        report
            .shortlist
            .iter()
            .map(|c| c.cluster)
            .filter(|&c| Some(c) != report.best && Some(c) != report.runner_up),
    );
    let mut action = None;
    for id in ordered {
        let (Some(info), Some(evidence)) = (
            report.shortlist.iter().find(|c| c.cluster == id),
            report.candidates.iter().find(|c| c.cluster == id),
        ) else {
            continue;
        };
        ui.separator();
        ui.push_id(id, |ui| {
            if let Some(next) = candidate_row(ui, report, info, evidence, metrics_version) {
                action = Some(next);
            }
        });
    }
    action
}

fn candidate_row(
    ui: &mut Ui,
    report: &RehomeReport,
    info: &ShortlistedCandidate,
    evidence: &RehomeCandidateReport,
    metrics_version: u64,
) -> Option<RehomeAction> {
    let theme = Theme::from_ui(ui);
    let id = info.cluster;
    ui.horizontal_wrapped(|ui| {
        ui.strong(format!("#{id} ({} spikes)", info.n_spikes));
        if Some(id) == report.best {
            chip(ui, theme.text, "Best");
        } else if Some(id) == report.runner_up {
            chip(ui, theme.caption, "Runner-up");
        }
        if info.is_direct_parent {
            chip(ui, theme.caption, "Parent");
        }
        if info.vetoed_notmerge {
            chip(ui, theme.warn, "Vetoed");
        }
    });
    let mean = evidence
        .mean_waveform_distance
        .map_or_else(|| "—".into(), |d| format!("{d:.3}"));
    ui.label(format!(
        "Waveform: {} / {} votes · mean distance {mean}",
        evidence.waveform_votes, evidence.evaluated_rows
    ));
    if let (Some(temporal), Some(moved)) = (
        evidence.temporal,
        evidence.merged.as_ref().and_then(|m| m.parts.first()),
    ) {
        let verdict = match temporal.status {
            TemporalStatus::Consistent => "Consistent".into(),
            TemporalStatus::Contradicts => "Contradicts".into(),
            TemporalStatus::Uninformative {
                expected_coincidences,
            } => format!("Uninformative (exp={expected_coincidences:.2})"),
        };
        ui.label(format!(
            "Temporal: {verdict} · cross violations {}/{} moved · {} duplicates",
            temporal.donor_spikes_violating, moved.n, temporal.near_zero_coincidences
        ));
    } else {
        ui.weak("Temporal: not evaluated");
    }
    if let Some((merged, dest)) = evidence
        .merged
        .as_ref()
        .and_then(|m| Some((&m.merged, m.parts.get(1)?)))
    {
        let delta = merged.rp_contamination - dest.rp_contamination;
        if delta.is_finite() {
            ui.label(format!(
                "Contamination vs destination: {:+.2} pp",
                100.0 * delta
            ));
        }
    }
    let committable = report
        .basis
        .as_ref()
        .is_some_and(|basis| basis.destination == id);
    let (k, n) = (report.selected_global_rows.len(), report.donor_spikes);
    let partial = committable && k < n;
    let mut action = None;
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Review").clicked() {
            action = Some(RehomeAction::Review {
                donor: report.donor,
                candidate: id,
                metrics_version,
                global_rows: if partial {
                    report.selected_global_rows.clone()
                } else {
                    Vec::new()
                },
            });
        }
        if committable {
            let label = if partial {
                format!("Split & merge ({k}/{n} spikes) → #{id}")
            } else {
                format!("Merge all ({n} spikes) → #{id}")
            };
            let plan = ui
                .button(&label)
                .clicked()
                .then(|| report.commit_plan(Method::Manual))
                .flatten();
            if let Some(plan) = plan {
                let mut body = format!(
                    "Move {k} of {n} spikes from #{} to #{id}. One Undo reverts the edit.",
                    report.donor
                );
                for warning in report.warnings.iter().copied().filter(|w| {
                    matches!(
                        w,
                        RehomeWarning::PotentialDuplicates
                            | RehomeWarning::DriftExtrapolation
                            | RehomeWarning::UninformativeTemporalOverlap
                    )
                }) {
                    body.push_str("\n• ");
                    body.push_str(warning_label(warning));
                }
                if info.vetoed_notmerge {
                    body.push_str("\n• Overrides the notmerge veto for this pair.");
                }
                action = Some(RehomeAction::Confirm {
                    title: format!("{label}?"),
                    body,
                    plan: Box::new(plan),
                });
            }
        }
    });
    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn rehome_discards_already_delivered_results_when_inputs_change() {
        for change in 0..5 {
            let donor = ClusterId(4);
            let mut state = RehomeState::default();
            let old = state.key(donor, 17);
            assert!(state.set_requested(Some(old)));
            let (done, delivered) = std::sync::mpsc::channel();
            state.memo.ensure_owned(
                old,
                move || {
                    let _ = done.send(());
                },
                |_| Err("old result".into()),
            );
            delivered.recv_timeout(Duration::from_secs(5)).unwrap();

            let next = match change {
                0 => state.key(ClusterId(5), 17),
                1 => state.key(donor, 18),
                2 => {
                    state.include_noise = true;
                    state.key(donor, 17)
                }
                3 => {
                    state.allow_notmerge_override = true;
                    state.key(donor, 17)
                }
                _ => {
                    state.refresh();
                    state.key(donor, 17)
                }
            };
            assert_ne!(old, next);
            assert!(state.set_requested(Some(next)));
            let result = state
                .memo
                .ensure_owned(next, || {}, |_| Err("new result".into()));
            assert!(result.is_none());
            state.memo.settle_test_job();
            assert_eq!(state.memo.last_key(), Some(&next));
            assert_eq!(
                state.memo.last().unwrap().as_ref().unwrap_err(),
                "new result"
            );
        }
    }
}
