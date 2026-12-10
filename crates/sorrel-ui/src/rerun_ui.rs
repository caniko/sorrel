use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::Ui;
use sorrel_compute::rerun::RerunMatchConfig;
use sorrel_data::command::Method;
use sorrel_data::rehome::{RehomeCommitPlan, RehomeConfig};
use sorrel_data::rerun::{
    evaluate_rerun_output, plan_bounded_rerun, AnchorStatus, RerunEvidenceReport,
    RerunOutputPayload, RerunPlan, RerunPlanConfig, RerunPreflightError, RerunProvenance,
};
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::sorters::{
    ComputeDevice, GpuRuntimeInfo, PreprocessingOwner, SorterAvailability, SorterId,
    SorterProbeReport,
};
use sorrel_data::Session;
use sorrel_io::{ClusterId, DataProvider, HasGeometry};

use crate::jobs::Job;
use crate::rehome_view::{chip, RehomeAction};
use crate::theme::Theme;

/// Run a local sorter against an owned preflight snapshot, off the session lock.
/// The host executor must stop its subprocesses when `cancel` is set.
pub type RerunExecutor =
    Arc<dyn Fn(&RerunPlan, &AtomicBool) -> Result<RerunOutputPayload, String> + Send + Sync>;

/// Discover local sorter and GPU availability off the session lock.
/// The executor must stop its subprocesses when `cancel` is set.
pub type SorterProbeExecutor =
    Arc<dyn Fn(&AtomicBool) -> Result<SorterProbeReport, String> + Send + Sync>;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SorterSettings {
    sorter: SorterId,
    device: ComputeDevice,
    preprocessing: PreprocessingOwner,
}

impl SorterSettings {
    fn from_config(config: &RerunPlanConfig) -> Self {
        Self {
            sorter: config.sorter,
            device: config.device,
            preprocessing: config.preprocessing_owner,
        }
    }

    fn matches(self, p: &RerunProvenance) -> bool {
        self.sorter == p.sorter
            && self.device == p.requested_device
            && self.preprocessing == p.preprocessing_owner
    }

    fn select_sorter(&mut self, sorter: SorterId) {
        self.sorter = sorter;
        if sorter.spec().validate_device(self.device).is_err() {
            self.device = ComputeDevice::Auto;
        }
    }
}

#[derive(PartialEq, Eq)]
struct RerunKey {
    donor: ClusterId,
    metrics_version: u64,
    plan_id: String,
}

impl RerunKey {
    fn matches(&self, plan: &RerunPlan) -> bool {
        self.donor == plan.donor
            && self.metrics_version == plan.metrics_version
            && self.plan_id == plan.plan_id()
    }
}

struct Evidence {
    total_units: usize,
    report: RerunEvidenceReport,
}

type RunResult = Result<Evidence, String>;

struct Run {
    job: Job<RerunKey, RunResult>,
    started: Instant,
    cancelled: bool,
}

pub(crate) struct RerunUiState {
    executor: Option<RerunExecutor>,
    probe: SorterProbe,
    basis: Option<(Option<ClusterId>, u64)>,
    config: RerunPlanConfig,
    needs_preflight: bool,
    preflight: Option<Result<Arc<RerunPlan>, RerunPreflightError>>,
    run: Option<Run>,
    evidence: Option<RunResult>,
    handoff_error: Option<String>,
}

impl Default for RerunUiState {
    fn default() -> Self {
        Self {
            executor: None,
            probe: SorterProbe::default(),
            basis: None,
            needs_preflight: true,
            config: RerunPlanConfig::default(),
            preflight: None,
            run: None,
            evidence: None,
            handoff_error: None,
        }
    }
}

impl RerunUiState {
    pub(crate) fn set_executor(&mut self, executor: RerunExecutor) {
        self.discard_evidence();
        self.executor = Some(executor);
    }

    pub(crate) fn set_probe_executor(&mut self, executor: SorterProbeExecutor) {
        self.probe = SorterProbe {
            executor: Some(executor),
            ..Default::default()
        };
    }

    pub(crate) fn probe_pending(&self) -> bool {
        self.probe.job.as_ref().is_some_and(Job::is_running)
    }

    pub(crate) fn cancel(&mut self) {
        if let Some(run) = &mut self.run {
            run.job.cancel();
            run.cancelled = true;
        }
    }

    pub(crate) fn pending(&self) -> bool {
        self.run.as_ref().is_some_and(|run| run.job.is_running())
    }

    fn discard_evidence(&mut self) {
        self.cancel();
        self.evidence = None;
        self.handoff_error = None;
    }

    fn invalidate(&mut self) {
        self.discard_evidence();
        self.preflight = None;
    }

    pub(crate) fn sync_basis(&mut self, donor: Option<ClusterId>, metrics_version: u64) {
        let basis = (donor, metrics_version);
        if self.basis != Some(basis) {
            if self.basis.and_then(|(previous, _)| previous) != donor {
                self.config.window_core = None;
            }
            self.invalidate();
            self.needs_preflight = true;
            self.basis = Some(basis);
        }
    }

    pub(crate) fn sync_rehome_config(&mut self, config: &RehomeConfig) {
        let previous = &self.config.rehome_config;
        if previous.include_noise != config.include_noise
            || previous.allow_notmerge_override != config.allow_notmerge_override
        {
            self.config.rehome_config = config.clone();
            self.invalidate();
            self.needs_preflight = true;
        }
    }

    fn plan(&self) -> Option<&Arc<RerunPlan>> {
        let plan = self.preflight.as_ref()?.as_ref().ok()?;
        SorterSettings::from_config(&self.config)
            .matches(&plan.provenance)
            .then_some(plan)
    }

    fn preflight<P>(&mut self, session: &Session<P>, donor: ClusterId)
    where
        P: DataProvider + HasGeometry + ApplyPhyLabel,
        P::Label: PartialEq,
    {
        let next = plan_bounded_rerun(session, donor, &self.config).map(Arc::new);
        if !matches!((self.plan(), &next), (Some(old), Ok(new)) if old.plan_id() == new.plan_id()) {
            self.discard_evidence();
        }
        self.preflight = Some(next);
        self.needs_preflight = false;
    }

    fn start(&mut self, ctx: &egui::Context) {
        let (Some(plan), Some(executor), None) = (self.plan(), &self.executor, &self.run) else {
            return;
        };
        let key = RerunKey {
            donor: plan.donor,
            metrics_version: plan.metrics_version,
            plan_id: plan.plan_id().into(),
        };
        let plan = Arc::clone(plan);
        let executor = Arc::clone(executor);
        let repaint = repaint_on_finish(ctx);
        let job = Job::spawn_owned(key, repaint, move |cancel| {
            let payload = executor(&plan, cancel)?;
            if cancel.load(Ordering::Relaxed) {
                return Err("Local sorter cancelled".into());
            }
            let config = RerunMatchConfig::for_sample_rate(plan.provenance.sample_rate_hz);
            Ok(Evidence {
                total_units: payload.units.len(),
                report: evaluate_rerun_output(&plan, &payload, &config)?,
            })
        });
        self.discard_evidence();
        self.run = Some(Run {
            job,
            started: Instant::now(),
            cancelled: false,
        });
    }

    fn poll(&mut self) {
        // Keep cancelled workers until they exit so another sorter cannot start
        // while the previous executor is still cleaning up its subprocesses.
        let Some(run) = self.run.take_if(|run| !run.job.is_running()) else {
            return;
        };
        if !run.cancelled && self.plan().is_some_and(|plan| run.job.key().matches(plan)) {
            self.evidence = Some(
                run.job
                    .try_take()
                    .unwrap_or_else(|| Err("Local sorter worker stopped without a result".into())),
            );
        }
    }

    pub(crate) fn commit_plan<P: DataProvider>(
        &mut self,
        session: &Session<P>,
        plan_id: &str,
        candidate: ClusterId,
        rerun_unit: u32,
    ) -> Result<RehomeCommitPlan, String> {
        let Some((plan, evidence)) = self.plan().zip(
            self.evidence
                .as_ref()
                .and_then(|result| result.as_ref().ok()),
        ) else {
            return Err("Stale rerun evidence; run the local sorter again".into());
        };
        if plan.plan_id() != plan_id {
            return Err("Stale rerun plan; run the local sorter again".into());
        }
        let result = evidence.report.commit_plan_for_candidate(
            plan,
            session,
            candidate,
            rerun_unit,
            Method::Algo("rerun".into()),
        );
        if let Err(error) = &result {
            self.invalidate();
            self.handoff_error = Some(error.clone());
        }
        result
    }

    pub(crate) fn show<P>(
        &mut self,
        ui: &mut Ui,
        session: &Session<P>,
        donor: ClusterId,
    ) -> Option<RehomeAction>
    where
        P: DataProvider + HasGeometry + ApplyPhyLabel,
        P::Label: PartialEq,
    {
        let theme = Theme::from_ui(ui);
        self.probe.poll();
        let mut settings = SorterSettings::from_config(&self.config);
        let refresh = ui
            .horizontal_wrapped(|ui| {
                show_sorter_controls(ui, &mut settings, self.probe.report());
                ui.button("Refresh Preflight").clicked()
            })
            .inner;
        if settings != SorterSettings::from_config(&self.config) {
            self.config.sorter = settings.sorter;
            self.config.device = settings.device;
            self.config.preprocessing_owner = settings.preprocessing;
            self.invalidate();
            self.needs_preflight = true;
        }
        self.probe.show(ui, &theme, settings.sorter);
        if refresh || self.needs_preflight {
            self.preflight(session, donor);
        }
        self.poll();
        let window = match self.preflight.as_ref() {
            Some(Ok(plan)) => show_preflight(ui, plan),
            Some(Err(error)) => {
                ui.colored_label(theme.danger, format!("Preflight: {error}"));
                None
            }
            None => {
                ui.weak("Refresh Preflight to verify this sorter and crop.");
                None
            }
        };
        if let Some(window) = window {
            self.config.window_core = Some(window);
            self.preflight(session, donor);
            ui.ctx().request_repaint();
            // Do not show actions under the previous preflight summary.
            return None;
        }
        if self.executor.is_none() {
            ui.weak("Local sorter runner is not configured in this host.");
        }
        if let Some(run) = &self.run {
            let cancel = ui
                .horizontal_wrapped(|ui| {
                    ui.spinner();
                    let status = if run.cancelled {
                        "Cancelling"
                    } else {
                        "Running"
                    };
                    ui.label(format!(
                        "{status} · {:.1} s",
                        run.started.elapsed().as_secs_f64()
                    ));
                    ui.add_enabled(!run.cancelled, egui::Button::new("Cancel"))
                        .clicked()
                })
                .inner;
            if cancel {
                self.cancel();
            }
            self.poll();
            if self.run.is_some() {
                ui.ctx().request_repaint_after(Duration::from_millis(100));
            } else {
                ui.ctx().request_repaint();
            }
        } else if ui
            .add_enabled(
                self.plan().is_some() && self.executor.is_some(),
                egui::Button::new("Run local sorter (advisory)"),
            )
            .clicked()
        {
            self.start(ui.ctx());
            ui.ctx().request_repaint();
        }
        if let Some(error) = &self.handoff_error {
            ui.colored_label(theme.danger, error);
        }
        match &self.evidence {
            Some(Ok(evidence)) => self
                .plan()
                .and_then(|plan| show_evidence(ui, plan, evidence)),
            Some(Err(error)) => {
                ui.colored_label(theme.danger, error);
                None
            }
            None => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn test_config(&mut self) -> &mut RerunPlanConfig {
        &mut self.config
    }

    #[cfg(test)]
    pub(crate) fn settle_test_job(&self) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.pending() || self.probe_pending() {
            assert!(
                Instant::now() < deadline,
                "local sorter or probe worker did not finish"
            );
            std::thread::yield_now();
        }
    }
}

type ProbeResult = Result<SorterProbeReport, String>;

#[derive(Default)]
struct SorterProbe {
    executor: Option<SorterProbeExecutor>,
    job: Option<Job<(), ProbeResult>>,
    result: Option<ProbeResult>,
    cancelled: bool,
}

impl SorterProbe {
    fn report(&self) -> Option<&SorterProbeReport> {
        self.result.as_ref()?.as_ref().ok()
    }

    fn poll(&mut self) {
        let Some(job) = self.job.take_if(|job| !job.is_running()) else {
            return;
        };
        if !self.cancelled {
            self.result = Some(
                job.try_take()
                    .unwrap_or_else(|| Err("Sorter probe worker stopped without a result".into())),
            );
        }
    }

    fn show(&mut self, ui: &mut Ui, theme: &Theme, selected_sorter: SorterId) {
        ui.horizontal_wrapped(|ui| {
            let button = ui.add_enabled(
                self.executor.is_some() && self.job.is_none(),
                egui::Button::new("Probe sorters"),
            );
            let button = if self.executor.is_none() {
                button.on_disabled_hover_text("Sorter discovery is not configured in this host.")
            } else {
                button
            };
            if let Some(executor) = self.executor.as_ref().filter(|_| button.clicked()) {
                let executor = Arc::clone(executor);
                self.cancelled = false;
                self.job = Some(Job::spawn_owned(
                    (),
                    repaint_on_finish(ui.ctx()),
                    move |cancel| executor(cancel),
                ));
            }
            if let Some(job) = &self.job {
                ui.spinner();
                if self.cancelled {
                    ui.weak("Cancelling probe…");
                } else if ui.small_button("Cancel probe").clicked() {
                    job.cancel();
                    self.cancelled = true;
                }
            }
        });
        match self.result.as_ref() {
            Some(Ok(report)) => {
                let selected = report
                    .sorters
                    .iter()
                    .find(|entry| entry.sorter == selected_sorter);
                let gpu = selected
                    .and_then(|entry| entry.gpu.as_ref())
                    .or(report.gpu.as_ref());
                if let Some(gpu) = gpu {
                    let summary = gpu_summary(gpu);
                    ui.weak(if report.gpu.is_some() {
                        summary
                    } else {
                        format!("{} runtime · {summary}", selected_sorter.display_name())
                    });
                } else {
                    ui.colored_label(
                        theme.warn,
                        format!("{} runtime probe failed", selected_sorter.display_name()),
                    );
                }
            }
            Some(Err(error)) => {
                ui.colored_label(theme.danger, format!("Sorter probe: {error}"));
            }
            None => {}
        }
    }
}

fn repaint_on_finish(ctx: &egui::Context) -> impl Fn() + Send + 'static {
    let ctx = ctx.clone();
    let viewport = ctx.viewport_id();
    move || {
        ctx.request_repaint_of(viewport);
        if viewport != egui::ViewportId::ROOT {
            ctx.request_repaint_of(egui::ViewportId::ROOT);
        }
    }
}

fn gpu_summary(gpu: &GpuRuntimeInfo) -> String {
    if gpu.available {
        let backend = if gpu.backend.eq_ignore_ascii_case("rocm") {
            "ROCm"
        } else if gpu.backend.eq_ignore_ascii_case("cuda") {
            "CUDA"
        } else if gpu.backend.eq_ignore_ascii_case("mps") {
            return "GPU: Apple Silicon MPS".into();
        } else {
            &gpu.backend
        };
        match gpu.devices.first() {
            Some(device) => format!("GPU: {backend} ({device})"),
            None => format!("GPU: {backend}"),
        }
    } else if gpu.mps_available {
        "GPU: Apple Silicon MPS".into()
    } else {
        "GPU: none (CPU only)".into()
    }
}

fn device_label(device: ComputeDevice) -> &'static str {
    match device {
        ComputeDevice::Auto => "Auto",
        ComputeDevice::Cpu => "CPU",
        ComputeDevice::Cuda(_) => "CUDA",
        ComputeDevice::Rocm(_) => "ROCm",
        ComputeDevice::Mps => "MPS",
    }
}

fn preprocessing_label(owner: PreprocessingOwner) -> &'static str {
    match owner {
        PreprocessingOwner::Sorter => "Sorter (recommended)",
        PreprocessingOwner::Sorrel => "Sorrel (300 Hz HP + CMR)",
    }
}

fn show_availability(ui: &mut Ui, entry: &SorterAvailability) {
    let theme = Theme::from_ui(ui);
    let (colour, label) = if !entry.available {
        (theme.warn, "Unavailable")
    } else if entry
        .resolved_auto_device
        .iter()
        .chain(&entry.supported_devices)
        .any(|device| {
            matches!(
                device,
                ComputeDevice::Cuda(_) | ComputeDevice::Rocm(_) | ComputeDevice::Mps
            )
        })
    {
        (theme.caption, "GPU")
    } else if entry.resolved_auto_device == Some(ComputeDevice::Cpu)
        || entry.supported_devices.contains(&ComputeDevice::Cpu)
    {
        (theme.caption, "CPU only")
    } else {
        (theme.caption, "Installed")
    };
    chip(ui, colour, label);
}

fn sorter_tooltip(response: egui::Response, sorter: SorterId, entry: Option<&SorterAvailability>) {
    let hint = sorter.spec().nix_env_hint;
    let version = entry.and_then(|entry| entry.version.as_deref());
    let error = entry.and_then(|entry| entry.error.as_deref());
    if hint.is_some() || version.is_some() || error.is_some() {
        response.on_hover_ui(|ui| {
            if let Some(version) = version {
                ui.label(format!("Version: {version}"));
            }
            if let Some(error) = error {
                ui.label(error);
            }
            if let Some(hint) = hint {
                ui.label(format!("Nix environments: {hint}"));
            }
        });
    }
}

fn show_sorter_controls(
    ui: &mut Ui,
    settings: &mut SorterSettings,
    report: Option<&SorterProbeReport>,
) {
    let availability = |sorter| report?.sorters.iter().find(|entry| entry.sorter == sorter);
    let mut sorter = settings.sorter;
    ui.label("Sorter");
    let combo = egui::ComboBox::from_id_salt("rerun_sorter")
        .selected_text(sorter.display_name())
        .show_ui(ui, |ui| {
            for id in SorterId::ALL {
                ui.horizontal(|ui| {
                    let entry = availability(id);
                    let row = ui.selectable_value(&mut sorter, id, id.display_name());
                    sorter_tooltip(row, id, entry);
                    if let Some(entry) = entry {
                        show_availability(ui, entry);
                    }
                });
            }
        });
    settings.select_sorter(sorter);
    let entry = availability(sorter);
    sorter_tooltip(combo.response, sorter, entry);
    if let Some(entry) = entry {
        show_availability(ui, entry);
    }

    ui.label("Device");
    let spec = sorter.spec();
    egui::ComboBox::from_id_salt("rerun_device")
        .selected_text(device_label(settings.device))
        .show_ui(ui, |ui| {
            for device in [
                ComputeDevice::Auto,
                ComputeDevice::Cpu,
                ComputeDevice::Cuda(None),
                ComputeDevice::Rocm(None),
                ComputeDevice::Mps,
            ]
            .into_iter()
            .filter(|&device| spec.validate_device(device).is_ok())
            {
                ui.selectable_value(&mut settings.device, device, device_label(device));
            }
        });

    ui.label("Preprocessing");
    egui::ComboBox::from_id_salt("rerun_preprocessing")
        .selected_text(preprocessing_label(settings.preprocessing))
        .show_ui(ui, |ui| {
            for owner in [PreprocessingOwner::Sorter, PreprocessingOwner::Sorrel] {
                ui.selectable_value(
                    &mut settings.preprocessing,
                    owner,
                    preprocessing_label(owner),
                );
            }
        });
}

fn show_preflight(ui: &mut Ui, plan: &RerunPlan) -> Option<(u64, u64)> {
    let p = &plan.provenance;
    ui.label(format!(
        "Sorter: {} · Requested: {} · Preprocessing: {}",
        p.sorter.display_name(),
        p.requested_device,
        preprocessing_label(p.preprocessing_owner)
    ));
    let seconds = |frames| frames as f64 / p.sample_rate_hz;
    let ids = p
        .channels
        .iter()
        .filter(|channel| channel.position_verified)
        .map(|channel| channel.device_id.to_string())
        .collect::<Vec<_>>();
    ui.label(format!(
        "Verified channels ({}): {}",
        ids.len(),
        ids.join(", ")
    ));
    if ids.len() != p.channels.len() {
        ui.weak(format!(
            "{} selected channels lack verified positions.",
            p.channels.len() - ids.len()
        ));
    }
    ui.label(format!(
        "Core: [{:.3}, {:.3}) s · [{}, {}) frames",
        seconds(p.core_start),
        seconds(p.core_end),
        p.core_start,
        p.core_end
    ));
    ui.label(format!(
        "Padded window: [{}, {}) frames",
        p.pad_start, p.pad_end
    ));
    ui.label(format!(
        "Actual padding: left {:.3} s ({} frames), right {:.3} s ({} frames)",
        seconds(plan.actual_pad_left_samples),
        plan.actual_pad_left_samples,
        seconds(plan.actual_pad_right_samples),
        plan.actual_pad_right_samples
    ));
    if plan.boundary_trimmed {
        chip(ui, Theme::from_ui(ui).warn, "Boundary trimmed");
    }
    ui.label(format!(
        "Donor spikes in core: {}",
        plan.donor_core_anchor_count
    ));
    let mut window = None;
    for anchor in &plan.candidate_anchors {
        ui.push_id(anchor.cluster, |ui| {
            ui.horizontal_wrapped(|ui| {
                let status = match anchor.status {
                    AnchorStatus::Assessable => {
                        format!("Assessable ({} anchors)", anchor.core_anchor_count)
                    }
                    AnchorStatus::UnassessableNoAnchors => {
                        "Unassessable (0 anchors in core)".into()
                    }
                };
                ui.label(format!("#{}: {status}", anchor.cluster));
                if let Some(suggested) = anchor.suggested_anchor_window {
                    if ui.small_button("Use anchor window").clicked() {
                        window = Some(suggested);
                    }
                }
            });
        });
    }
    window
}

fn show_evidence(ui: &mut Ui, plan: &RerunPlan, evidence: &Evidence) -> Option<RehomeAction> {
    let matrix = &evidence.report.matrix;
    ui.separator();
    ui.strong("Advisory second opinion only — unmatched detections are not added as spikes; selections apply strictly to core-window rows.");
    let p = &evidence.report.provenance;
    ui.label(format!(
        "{} {} · Resolved: {} · Preprocessing: {}",
        p.sorter.display_name(),
        p.sorter_version,
        p.resolved_device,
        preprocessing_label(p.preprocessing_owner)
    ));
    ui.label(format!(
        "Total rerun units: {} ({} in core)",
        evidence.total_units,
        matrix.rerun_units.len()
    ));
    let contested = format!("Contested detections: {}", matrix.contested.len());
    if matrix.contested.is_empty() {
        ui.label(contested);
    } else {
        chip(ui, Theme::from_ui(ui).warn, &contested);
    }
    let unmatched: usize = matrix
        .rerun_units
        .iter()
        .map(|unit| unit.unmatched_detections)
        .sum();
    ui.label(format!("Unmatched rerun detections: {unmatched}"));
    ui.label(format!(
        "Applied global lag: {} samples",
        matrix.applied_global_lag
    ));
    if matrix.rerun_units.is_empty() {
        ui.weak("No rerun detections in the scored core.");
    } else {
        show_matrix(ui, matrix);
    }

    let mut action = None;
    for candidate in &evidence.report.candidates {
        let id = candidate.cluster;
        for unit in &candidate.rerun_units {
            let rows = &unit.core_only_donor_global_rows;
            let k = rows.len();
            ui.push_id((id, unit.rerun_unit), |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("Rerun unit #{} → #{id}", unit.rerun_unit));
                    if ui.small_button("Inspect core rows").clicked() {
                        action = Some(RehomeAction::Review {
                            donor: plan.donor,
                            candidate: id,
                            metrics_version: plan.metrics_version,
                            global_rows: rows.clone(),
                        });
                    }
                    let label = format!("Apply core move ({k} spikes → #{id})");
                    if ui.button(&label).clicked() {
                        action = Some(RehomeAction::ConfirmCoreMove {
                            title: format!("{label}?"),
                            body: format!(
                                "Move {k} matched core-window spikes from #{} to #{id}. No other spikes will move. One Undo reverts the edit.",
                                plan.donor
                            ),
                            plan_id: plan.plan_id().into(),
                            candidate: id,
                            rerun_unit: unit.rerun_unit,
                        });
                    }
                });
            });
        }
    }
    action
}

fn show_matrix(ui: &mut Ui, matrix: &sorrel_compute::rerun::RerunCorrespondenceMatrix) {
    ui.heading("Rerun Unit × Curated Unit");
    ui.weak("Chance estimates are shown for observed matches when shift trials are available.");
    egui::ScrollArea::horizontal()
        .id_salt("rerun-matrix-scroll")
        .show(ui, |ui| {
            egui::Grid::new("rerun-matrix")
                .striped(true)
                .show(ui, |ui| {
                    for title in [
                        "Rerun Unit",
                        "Curated Unit",
                        "Matched",
                        "Rerun purity (M/|R|)",
                        "Curated recall (M/|U|)",
                        "Chance (exp / p95)",
                    ] {
                        ui.strong(title);
                    }
                    ui.end_row();
                    let mut cells = matrix.cells.iter().peekable();
                    for r in &matrix.rerun_units {
                        for c in &matrix.curated_units {
                            ui.label(format!("#{}", r.rerun_unit));
                            ui.label(format!("#{}", c.curated_cluster));
                            if let Some(cell) = cells.next_if(|cell| {
                                (cell.rerun_unit, cell.curated_cluster)
                                    == (r.rerun_unit, c.curated_cluster)
                            }) {
                                ui.label(cell.matched_count.to_string());
                                ui.label(format!("{:.1}%", cell.rerun_fraction * 100.0));
                                ui.label(format!("{:.1}%", cell.curated_fraction * 100.0));
                                if matrix.chance_shift_trials > 0 {
                                    ui.label(format!(
                                        "{:.2} / {:.0}",
                                        cell.expected_chance_matches, cell.chance_p95_matches
                                    ));
                                } else {
                                    ui.label("—");
                                }
                            } else {
                                ui.label("0");
                                ui.label("0.0%");
                                ui.label("0.0%");
                                ui.label("—");
                            }
                            ui.end_row();
                        }
                    }
                });
        });
}
