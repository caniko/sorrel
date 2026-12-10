use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use egui::{RichText, Ui};
use sorrel_compute::rehome::TemporalStatus;
use sorrel_data::command::Method;
use sorrel_data::rehome::{
    analyze_rehome_cancellable, capture_rehome_snapshot_cancellable, RehomeCandidateReport,
    RehomeCommitPlan, RehomeConfig, RehomeReport, RehomeVerdict, RehomeWarning,
    ShortlistedCandidate, WaveformStatus,
};
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::{Session, SessionHost};
use sorrel_io::{ClusterId, DataProvider, HasGeometry};

use crate::brush::{BrushSource, Brushes, SpikeBrush};
use crate::jobs::Job;
use crate::rerun_ui::{repaint_on_finish, RerunUiState};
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
    job: Option<Job<RehomeKey, Option<RehomeResult>>>,
    report: Option<RehomeResult>,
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

impl Drop for RehomeState {
    fn drop(&mut self) {
        self.shutdown();
    }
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
        if let Some(job) = &self.job {
            job.cancel();
        }
        self.rerun.cancel_preflight();
        self.rerun.cancel();
    }

    pub(crate) fn shutdown(&mut self) {
        self.cancel();
        self.rerun.cancel_probe();
        if let Some(mut job) = self.job.take() {
            job.cancel_and_join();
        }
        self.rerun.shutdown();
    }

    pub(crate) fn pending(&self) -> bool {
        self.job.as_ref().is_some_and(Job::is_running)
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
        if let Some(job) = &self.job {
            job.cancel();
        }
        self.report = None;
        self.requested = next;
        true
    }

    fn poll_report(&mut self, key: RehomeKey) {
        if let Some(job) = self.job.take_if(|job| !job.is_running()) {
            if *job.key() == key && !job.is_cancelled() {
                let result = job
                    .try_take()
                    .flatten()
                    .unwrap_or_else(|| Err("No analysis result. Refresh to try again.".into()));
                self.report = Some(result);
            }
        }
    }

    fn ensure_report<P>(
        &mut self,
        ctx: &egui::Context,
        host: &Arc<SessionHost<P>>,
        key: RehomeKey,
        config: RehomeConfig,
    ) where
        P: DataProvider + HasGeometry + ApplyPhyLabel,
        P::Label: PartialEq,
    {
        self.poll_report(key);
        if self.report.is_none() && self.job.is_none() {
            let host = Arc::clone(host);
            self.job = Some(Job::spawn_owned(
                key,
                repaint_on_finish(ctx),
                move |cancel| rehome_job(&host, key, &config, cancel),
            ));
        }
    }

    #[cfg(test)]
    pub(crate) fn test_capture(&self) -> Option<(ClusterId, bool)> {
        self.job
            .as_ref()
            .map(|job| (job.key().donor, job.is_cancelled()))
    }

    #[cfg(test)]
    pub(crate) fn settle_test_job(&self) {
        if let Some(job) = &self.job {
            job.settle_test_job();
        }
        self.rerun.settle_test_preflight();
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
        capture_rehome_snapshot_cancellable(&session, key.donor, config, cancel)
    };
    match snapshot {
        Ok(Some(snapshot)) => {
            let mut report = analyze_rehome_cancellable(&snapshot, cancel)?;
            // The pane needs the proposed rows, not every row's candidate fits.
            report.rows = Vec::new();
            Some(Ok(report))
        }
        Ok(None) => None,
        Err(error) => Some(Err(error)),
    }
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
        apply_digest: String,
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
        state.job.take_if(|job| !job.is_running());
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
            state.rerun.show(ui, host, donor, key.metrics_version)
        })
        .body_returned
        .flatten();
    state.ensure_report(ui.ctx(), host, key, config);
    let rehome_action = match state.report.as_ref() {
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
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak("Analyzing donor in the background…");
            });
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

    #[test]
    fn rehome_discards_already_delivered_results_when_inputs_change() {
        for change in 0..5 {
            let donor = ClusterId(4);
            let mut state = RehomeState::default();
            let old = state.key(donor, 17);
            assert!(state.set_requested(Some(old)));
            state.job = Some(Job::spawn_owned(
                old,
                || {},
                |_| Some(Err("old result".into())),
            ));
            state.settle_test_job();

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
            state.poll_report(next);
            assert!(state.report.is_none());
        }
    }
}
