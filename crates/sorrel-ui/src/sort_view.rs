//! Dockable native re-clustering of unresolved spikes.

use crate::brush::{BrushSource, Brushes, SpikeBrush};
use crate::jobs::{Job, JobCtx, JobPoll, Memo};
use crate::layout::ViewAction;
use egui::Ui;
use egui_extras::{Column, TableBuilder};
use sorrel_data::recluster::{
    apply_recluster_plan, run_recluster_shared, summarize_pool, CandidateKind, FeatureBasisChoice,
    ReclusterCommitChoice, ReclusterCommitSummary, ReclusterConfig, ReclusterMethod, ReclusterPlan,
    ReclusterScope,
};
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::{Actor, ClusterIndex, Session, SessionHost};
use sorrel_io::{ClusterId, DataProvider, HasGeometry, PhyLabel};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

type PoolSize = Result<(usize, usize), String>;
type PoolSizeKey = (u64, ReclusterScope, u32);
type ReclusterJob = Job<(), Result<ReclusterPlan, String>>;
type PoolCounter<P> = fn(&Session<P>, &ReclusterConfig, &AtomicBool) -> PoolSize;
type Fit<P> =
    fn(&RwLock<Session<P>>, u64, &ReclusterConfig, &AtomicBool) -> Result<ReclusterPlan, String>;
type Commit<P> = fn(
    &SessionHost<P>,
    Actor,
    &ReclusterPlan,
    &ReclusterCommitChoice,
) -> Result<ReclusterCommitSummary, String>;

/// Keep the generic UI usable with providers that don't use Phy labels or
/// expose geometry. The desktop enables these hooks on its Phy providers.
pub(crate) struct ReclusterBackend<P: DataProvider> {
    count: PoolCounter<P>,
    fit: Fit<P>,
    pub commit: Commit<P>,
    shanks: fn(&P) -> &[u32],
}

impl<P: DataProvider<Label = PhyLabel> + ApplyPhyLabel + HasGeometry> ReclusterBackend<P> {
    pub fn new() -> Self {
        Self {
            count: summarize_pool::<P>,
            fit: run_recluster_shared::<P>,
            commit: apply_recluster_plan::<P>,
            shanks: P::channel_shanks,
        }
    }
}

#[derive(Default)]
pub(crate) struct SortView {
    native: Option<NativeSort>,
}

pub(crate) struct SortContext<'a, P: DataProvider> {
    pub session: &'a Session<P>,
    pub selected: &'a [ClusterId],
    pub jobs: &'a JobCtx<Session<P>>,
    pub backend: Option<&'a ReclusterBackend<P>>,
    pub label_str: fn(&P::Label) -> &'static str,
}

impl SortView {
    pub fn show<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        ctx: SortContext<'_, P>,
        brushes: &mut Brushes,
        actions: &mut Vec<ViewAction>,
    ) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            if let Some(backend) = ctx.backend {
                let native = self.native.get_or_insert_with(|| {
                    let snippets = ctx.session.provider.stored_snippet_window().is_some();
                    let seeded = ctx.session.has_pc_features();
                    let unresolved_selected = ctx.selected.iter().any(|&cluster| {
                        !ctx.session.spike_times(cluster).is_empty()
                            && ctx.session.label(cluster).is_some_and(|label| {
                                matches!((ctx.label_str)(&label), "unsorted" | "noise")
                            })
                    });
                    NativeSort::new(
                        snippets,
                        ctx.session.provider.has_trace(),
                        seeded,
                        unresolved_selected,
                    )
                });
                native.show(ui, &ctx, backend, brushes, actions);
            } else {
                ui.weak("Native re-clustering is unavailable for this provider.");
            }
        });
    }

    pub fn choice(
        &self,
        selected: &[ClusterId],
    ) -> Option<(&ReclusterPlan, ReclusterCommitChoice)> {
        let native = self.native.as_ref()?;
        let preview = native.preview.as_ref()?;
        let current = ReclusterConfig {
            scope: native.scope.engine_scope(selected),
            ..native.config.clone()
        };
        (preview.plan.config == current).then(|| (&preview.plan, preview.choice()))
    }

    pub fn committed(&mut self, status: String) {
        if let Some(native) = &mut self.native {
            native.preview = None;
            native.notice = Some(Ok(status));
        }
    }

    pub fn commit_error(&mut self, error: String) {
        if let Some(native) = &mut self.native {
            native.notice = Some(Err(error));
        }
    }

    pub fn cancel_native_jobs(&mut self) {
        if let Some(native) = &mut self.native {
            native.pool_size.cancel();
            native.cancel("Re-clustering stopped for a curation edit; fit candidates again.");
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Selected,
    Unsorted,
    Noise,
    Both,
}

impl Scope {
    fn name(self) -> &'static str {
        match self {
            Self::Selected => "Selected",
            Self::Unsorted => "All Unsorted",
            Self::Noise => "All Noise",
            Self::Both => "Unsorted + Noise",
        }
    }

    fn engine_scope(self, selected: &[ClusterId]) -> ReclusterScope {
        match self {
            Self::Selected => {
                let mut ids = selected.to_vec();
                ids.sort_unstable();
                ids.dedup();
                ReclusterScope::Selected(ids)
            }
            Self::Unsorted => ReclusterScope::AllUnsorted,
            Self::Noise => ReclusterScope::AllNoise,
            Self::Both => ReclusterScope::UnsortedAndNoise,
        }
    }
}

fn basis_name(basis: FeatureBasisChoice) -> &'static str {
    match basis {
        FeatureBasisChoice::LocalWaveformPca { .. } => "Local Waveform PCA",
        FeatureBasisChoice::TetrodeWaveformFeatures => "Tetrode Features (Peak/Valley/Energy)",
        FeatureBasisChoice::SeededPcs { .. } => "Seeded Sorter PCs",
    }
}

fn method_name(method: ReclusterMethod) -> &'static str {
    match method {
        ReclusterMethod::IsoSplit { .. } => "ISO-SPLIT (Auto-K)",
        ReclusterMethod::Hdbscan { .. } => "HDBSCAN (Noise-preserving)",
        ReclusterMethod::GmmNd { .. } => "Full-Cov GMM",
        ReclusterMethod::KMeans { .. } => "K-Means",
    }
}

struct NativeSort {
    scope: Scope,
    config: ReclusterConfig,
    pool_size: Memo<PoolSizeKey, PoolSize>,
    job: Option<ReclusterJob>,
    cancelling: Option<&'static str>,
    preview: Option<Preview>,
    notice: Option<Result<String, String>>,
}

impl NativeSort {
    fn new(snippets: bool, trace: bool, seeded: bool, unresolved_selected: bool) -> Self {
        let scope = if unresolved_selected {
            Scope::Selected
        } else {
            Scope::Unsorted
        };
        let basis = if snippets {
            FeatureBasisChoice::TetrodeWaveformFeatures
        } else if seeded && !trace {
            FeatureBasisChoice::SeededPcs { max_pcs: 3 }
        } else {
            ReclusterConfig::default().basis
        };
        Self {
            scope,
            config: ReclusterConfig {
                basis,
                ..ReclusterConfig::default()
            },
            pool_size: Memo::new(),
            job: None,
            cancelling: None,
            preview: None,
            notice: None,
        }
    }

    fn show<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        ctx: &SortContext<'_, P>,
        backend: &ReclusterBackend<P>,
        brushes: &mut Brushes,
        actions: &mut Vec<ViewAction>,
    ) {
        self.poll();
        let version = ctx.session.metrics_version();
        let seeded = ctx.session.has_pc_features();
        let shanks = (backend.shanks)(&ctx.session.provider);
        ui.add_enabled_ui(self.job.is_none(), |ui| {
            self.controls(ui, ctx.selected, seeded, shanks);
            let size = self.pool_count(ctx, backend);
            let has_pool = match size {
                Some(Ok((clusters, spikes))) => {
                    ui.label(format!("{clusters} targeted clusters · {spikes} spikes"));
                    spikes > 0
                }
                Some(Err(error)) => {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                    false
                }
                None => {
                    ui.weak("Counting the shank pool…");
                    false
                }
            };
            if ui
                .add_enabled(has_pool, egui::Button::new("Fit Candidates"))
                .clicked()
            {
                let shared = Arc::clone(&ctx.jobs.session);
                let config = self.config.clone();
                let fit = backend.fit;
                let repaint = ui.ctx().clone();
                self.job = Some(Job::spawn_owned(
                    (),
                    move || repaint.request_repaint(),
                    move |cancel| fit(&shared, version, &config, cancel),
                ));
                self.preview = None;
                self.notice = None;
                self.cancelling = None;
                clear_preview(brushes);
            }
        });
        if self.job.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(if self.cancelling.is_some() {
                    "Cancelling…"
                } else {
                    "Fitting candidates…"
                });
                if ui
                    .add_enabled(self.cancelling.is_none(), egui::Button::new("Cancel"))
                    .clicked()
                {
                    self.cancel("Re-clustering cancelled");
                }
            });
        }
        if let Some(notice) = &self.notice {
            match notice {
                Ok(text) => {
                    ui.label(text);
                }
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
            }
        }
        if let Some(preview) = &mut self.preview {
            ui.separator();
            ui.label(format!("Fitted on: {}", preview.scope_label()));
            let stale = if preview.plan.snapshot.metrics_version != version {
                Some("Session changed since fitting; fit candidates again.")
            } else if preview.plan.config != self.config {
                Some("Selection or settings changed since this preview was fitted — click Fit Candidates to refresh.")
            } else {
                None
            };
            if let Some(message) = stale {
                ui.colored_label(ui.visuals().error_fg_color, message);
                clear_preview(brushes);
            } else {
                preview.show(ui, ctx.session.cluster_index(), brushes, actions);
            }
        }
    }

    fn pool_count<P: DataProvider>(
        &mut self,
        ctx: &SortContext<'_, P>,
        backend: &ReclusterBackend<P>,
    ) -> Option<PoolSize> {
        let count = backend.count;
        let version = ctx.session.version();
        let Some(shank) = self.config.shank_filter else {
            self.pool_size.cancel();
            return Some(count(ctx.session, &self.config, &AtomicBool::new(false)));
        };
        let key = (version, self.config.scope.clone(), shank);
        let config = self.config.clone();
        self.pool_size
            .ensure(
                key,
                &ctx.jobs.session,
                ctx.jobs.repaint(),
                move |s, cancel| {
                    if s.version() == version {
                        count(s, &config, cancel)
                    } else {
                        Err("Session changed while counting the pool".into())
                    }
                },
            )
            .cloned()
    }

    fn controls(&mut self, ui: &mut Ui, selected: &[ClusterId], seeded: bool, shanks: &[u32]) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Scope");
            egui::ComboBox::from_id_salt("re-cluster scope")
                .selected_text(self.scope.name())
                .show_ui(ui, |ui| {
                    for scope in [Scope::Selected, Scope::Unsorted, Scope::Noise, Scope::Both] {
                        ui.selectable_value(&mut self.scope, scope, scope.name());
                    }
                });
            let mut shanks = shanks.to_vec();
            shanks.sort_unstable();
            shanks.dedup();
            if shanks.len() > 1 {
                egui::ComboBox::from_id_salt("re-cluster shank")
                    .selected_text(
                        self.config
                            .shank_filter
                            .map_or("All shanks / tetrodes".into(), |shank| {
                                format!("Shank / tetrode {shank}")
                            }),
                    )
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.config.shank_filter,
                            None,
                            "All shanks / tetrodes",
                        );
                        for shank in shanks {
                            ui.selectable_value(
                                &mut self.config.shank_filter,
                                Some(shank),
                                format!("Shank / tetrode {shank}"),
                            );
                        }
                    });
            }
        });
        self.config.scope = self.scope.engine_scope(selected);
        ui.weak("Good / MUA locked: only Unsorted and Noise spikes can enter the pool.");
        if !seeded {
            if matches!(self.config.basis, FeatureBasisChoice::SeededPcs { .. }) {
                self.config.basis = ReclusterConfig::default().basis;
            }
            ui.weak("Seeded sorter PCs are unavailable for this dataset.");
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Feature basis");
            egui::ComboBox::from_id_salt("re-cluster basis")
                .selected_text(basis_name(self.config.basis))
                .show_ui(ui, |ui| {
                    for basis in [
                        ReclusterConfig::default().basis,
                        FeatureBasisChoice::TetrodeWaveformFeatures,
                        FeatureBasisChoice::SeededPcs { max_pcs: 3 },
                    ] {
                        ui.add_enabled_ui(
                            seeded || !matches!(basis, FeatureBasisChoice::SeededPcs { .. }),
                            |ui| {
                                if ui
                                    .selectable_label(
                                        basis_name(self.config.basis) == basis_name(basis),
                                        basis_name(basis),
                                    )
                                    .clicked()
                                {
                                    self.config.basis = basis;
                                }
                            },
                        );
                    }
                });
        });
        self.method_controls(ui);
        ui.horizontal_wrapped(|ui| {
            ui.label("Min. cluster size");
            ui.add(egui::DragValue::new(&mut self.config.min_cluster_size).range(2..=1_000_000));
            let mut pct = self.config.max_contamination_for_unit * 100.0;
            ui.label("Max. ISI contamination");
            if ui
                .add(
                    egui::DragValue::new(&mut pct)
                        .range(0.0..=100.0)
                        .speed(0.1)
                        .suffix("%"),
                )
                .changed()
            {
                self.config.max_contamination_for_unit = pct / 100.0;
            }
        });
        ui.checkbox(
            &mut self.config.match_good_units,
            "Match against Good units",
        );
    }

    fn method_controls(&mut self, ui: &mut Ui) {
        use ReclusterMethod::*;
        ui.horizontal_wrapped(|ui| {
            ui.label("Algorithm");
            egui::ComboBox::from_id_salt("re-cluster algorithm")
                .selected_text(method_name(self.config.method))
                .show_ui(ui, |ui| {
                    let hdbscan = sorrel_compute::HdbscanConfig::default();
                    let gmm = sorrel_compute::GmmNdConfig::default();
                    for method in [
                        ReclusterConfig::default().method,
                        Hdbscan {
                            min_samples: hdbscan.min_samples,
                        },
                        GmmNd {
                            k_min: gmm.k_min,
                            k_max: gmm.k_max,
                            noise_weight: gmm.noise_weight,
                        },
                        KMeans { k: None },
                    ] {
                        let active = method_name(self.config.method) == method_name(method);
                        if ui.selectable_label(active, method_name(method)).clicked() && !active {
                            self.config.method = method;
                        }
                    }
                });
            match &mut self.config.method {
                IsoSplit { isocut_threshold } => {
                    ui.label("Isocut threshold");
                    ui.add(
                        egui::DragValue::new(isocut_threshold)
                            .speed(0.05)
                            .range(0.05..=100.0),
                    );
                }
                Hdbscan { min_samples } => {
                    ui.label("Min. samples");
                    ui.add(egui::DragValue::new(min_samples).range(1..=10_000));
                }
                GmmNd {
                    k_min,
                    k_max,
                    noise_weight,
                } => {
                    ui.label("Min. k");
                    ui.add(egui::DragValue::new(k_min).range(1..=*k_max));
                    ui.label("Max. k");
                    ui.add(egui::DragValue::new(k_max).range(*k_min..=64));
                    ui.label("Noise weight");
                    ui.add(
                        egui::DragValue::new(noise_weight)
                            .speed(0.01)
                            .range(0.0..=0.99),
                    );
                }
                KMeans { k } => {
                    let mut fixed = k.is_some();
                    if ui.checkbox(&mut fixed, "Fixed k").changed() {
                        *k = fixed.then_some(2);
                    }
                    if let Some(k) = k {
                        ui.add(egui::DragValue::new(k).range(2..=64).prefix("k = "));
                    } else {
                        ui.weak("Auto k");
                    }
                }
            }
        });
    }

    fn poll(&mut self) {
        let Some(job) = &self.job else { return };
        match job.poll_result() {
            JobPoll::Pending => return,
            JobPoll::Ready(Ok(plan)) => {
                self.preview = Some(Preview::new(plan));
            }
            JobPoll::Ready(Err(error)) => self.notice = Some(Err(error)),
            JobPoll::Disconnected => {
                self.notice = Some(if let Some(reason) = self.cancelling {
                    Ok(reason.into())
                } else {
                    Err("Re-clustering worker stopped unexpectedly".into())
                });
            }
        }
        self.job = None;
    }

    fn cancel(&mut self, reason: &'static str) {
        if let Some(job) = self.job.as_ref().filter(|job| job.is_running()) {
            self.cancelling.get_or_insert(reason);
            job.cancel();
        }
    }
}

fn clear_preview(brushes: &mut Brushes) {
    if brushes
        .spikes
        .as_ref()
        .is_some_and(|brush| brush.source == BrushSource::ReclusterCandidate)
    {
        brushes.spikes = None;
    }
}

struct Preview {
    plan: ReclusterPlan,
    residual_label: PhyLabel,
    included: Vec<bool>,
    active: Option<(usize, crate::brush::SpikeBrushKey)>,
}

impl Preview {
    fn new(plan: ReclusterPlan) -> Self {
        let included = plan
            .candidates
            .iter()
            .map(|candidate| candidate.kind == CandidateKind::NewUnit)
            .collect();
        Self {
            residual_label: ReclusterCommitChoice::for_pool(&plan.snapshot).residual_label,
            plan,
            included,
            active: None,
        }
    }

    fn scope_label(&self) -> String {
        let scope = match &self.plan.config.scope {
            ReclusterScope::Selected(ids) => match ids.as_slice() {
                [id] => format!("Selected (#{id})"),
                _ => format!("Selected ({} clusters)", ids.len()),
            },
            ReclusterScope::AllUnsorted => Scope::Unsorted.name().into(),
            ReclusterScope::AllNoise => Scope::Noise.name().into(),
            ReclusterScope::UnsortedAndNoise => Scope::Both.name().into(),
        };
        match self.plan.config.shank_filter {
            Some(shank) => format!("{scope} · shank / tetrode {shank}"),
            None => scope,
        }
    }

    fn choice(&self) -> ReclusterCommitChoice {
        ReclusterCommitChoice {
            accept_as_new: self
                .included
                .iter()
                .enumerate()
                .filter_map(|(i, &include)| include.then_some(i))
                .collect(),
            residual_label: self.residual_label,
        }
    }

    fn show(
        &mut self,
        ui: &mut Ui,
        cluster_index: &ClusterIndex,
        brushes: &mut Brushes,
        actions: &mut Vec<ViewAction>,
    ) {
        ui.label(&self.plan.feature_summary);
        let missing = self.plan.missing_feature_count;
        let candidates = &self.plan.candidates;
        ui.label(format!(
            "{} candidates · {} residual spikes from fit",
            candidates.len(),
            self.plan.residual_global_rows.len(),
        ));
        if missing > 0 {
            ui.weak(format!(
                "{missing} spikes have missing features and remain residual."
            ));
        }
        self.active = self
            .active
            .filter(|&(_, key)| brushes.spikes.as_ref().map(SpikeBrush::key) == Some(key));
        ui.horizontal_wrapped(|ui| {
            if ui.button("Select Units").clicked() {
                for (include, candidate) in self.included.iter_mut().zip(candidates) {
                    *include = candidate.kind == CandidateKind::NewUnit;
                }
            }
            if ui.button("Select None").clicked() {
                self.included.fill(false);
            }
            if ui
                .add_enabled(self.active.is_some(), egui::Button::new("Clear Preview"))
                .clicked()
            {
                clear_preview(brushes);
                self.active = None;
            }
            if ui
                .add_enabled(
                    self.included.contains(&true),
                    egui::Button::new("Apply Selected (1 Undo)"),
                )
                .on_hover_text("Each checked candidate becomes an Unsorted unit. Unchecked spikes go into one residual cluster.")
                .clicked()
            {
                actions.push(ViewAction::ApplyRecluster);
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Residual label");
            ui.radio_value(&mut self.residual_label, PhyLabel::Noise, "Noise");
            ui.radio_value(&mut self.residual_label, PhyLabel::Unsorted, "Unsorted");
        });
        let theme = crate::theme::Theme::from_ui(ui);
        let match_color = ui.visuals().hyperlink_color;
        let mut clicked = None;
        egui::ScrollArea::horizontal().show(ui, |ui| {
            // Selectable cell text would intercept clicks meant for the candidate row.
            ui.style_mut().interaction.selectable_labels = false;
            TableBuilder::new(ui)
                .striped(true)
                .sense(egui::Sense::click())
                .vscroll(false)
                .column(Column::exact(24.0))
                .column(Column::auto().at_least(140.0))
                .columns(Column::auto().at_least(58.0), 4)
                .header(20.0, |mut header| {
                    for text in ["✓", "Candidate", "Spikes", "Rate", "ISI", "P–P"] {
                        header.col(|ui| {
                            ui.strong(text);
                        });
                    }
                })
                .body(|body| {
                    body.rows(23.0, candidates.len(), |mut table_row| {
                        let index = table_row.index();
                        let candidate = &candidates[index];
                        table_row
                            .set_selected(self.active.is_some_and(|(active, _)| active == index));
                        table_row.col(|ui| {
                            ui.checkbox(&mut self.included[index], "");
                        });
                        let (badge, color) = match candidate.kind {
                            CandidateKind::NewUnit => ("New Unit".into(), theme.good),
                            CandidateKind::MatchesGood {
                                target,
                                waveform_corr,
                                ..
                            } => (
                                format!("Possible Good #{target} match (r={waveform_corr:.2})"),
                                match_color,
                            ),
                            CandidateKind::ResidualNoise => ("Residual Noise".into(), theme.warn),
                        };
                        table_row.col(|ui| {
                            ui.colored_label(color, format!("#{} · {badge}", index + 1));
                        });
                        table_row.col(|ui| {
                            ui.label(candidate.n_spikes.to_string());
                        });
                        table_row.col(|ui| {
                            ui.label(
                                candidate
                                    .firing_rate_hz
                                    .map_or("—".into(), |rate| format!("{rate:.2} Hz")),
                            );
                        });
                        table_row.col(|ui| {
                            ui.label(format!("{:.2}%", 100.0 * candidate.isi_contamination));
                        });
                        table_row.col(|ui| {
                            ui.label(if let Some(uv) = candidate.peak_to_peak_uv {
                                format!("{uv:.2} µV")
                            } else {
                                candidate
                                    .peak_to_peak
                                    .map_or("—".into(), |value| format!("{value:.2}"))
                            });
                        });
                        if table_row.response().clicked() {
                            clicked = Some(index);
                        }
                    });
                });
        });
        if let Some(index) = clicked {
            if self.active.is_some_and(|(active, _)| active == index) {
                clear_preview(brushes);
                self.active = None;
            } else if let Some(brush) = self.candidate_brush(index, cluster_index) {
                self.active = Some((index, brush.key()));
                actions.push(ViewAction::PreviewRecluster {
                    brush,
                    select_sources: !matches!(self.plan.config.scope, ReclusterScope::Selected(_)),
                });
            }
        }
    }

    fn candidate_brush(&self, candidate: usize, index: &ClusterIndex) -> Option<SpikeBrush> {
        let globals = &self.plan.candidates.get(candidate)?.global_rows;
        let mut locals = BTreeMap::<ClusterId, Vec<u32>>::new();
        for row in globals {
            let &cluster = index.spike_clusters().get(*row as usize)?;
            let local = index.global_indices(cluster).binary_search(row).ok()?;
            locals.entry(cluster).or_default().push(local as u32);
        }
        SpikeBrush::new(
            BrushSource::ReclusterCandidate,
            self.plan.snapshot.session_version,
            locals,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sorrel_data::recluster::{PoolSnapshot, ReclusterCandidate};

    #[test]
    fn default_scope_and_basis_follow_data_and_selection() {
        let ntt = NativeSort::new(true, false, false, true);
        assert!(matches!(ntt.scope, Scope::Selected));
        assert!(matches!(
            ntt.config.basis,
            FeatureBasisChoice::TetrodeWaveformFeatures
        ));

        let continuous = NativeSort::new(false, true, true, false);
        assert!(matches!(continuous.scope, Scope::Unsorted));
        assert!(matches!(
            NativeSort::new(false, false, true, false).config.basis,
            FeatureBasisChoice::SeededPcs { .. }
        ));
        assert!(matches!(
            continuous.config.method,
            ReclusterMethod::IsoSplit { .. }
        ));

        assert!(matches!(
            continuous.config.basis,
            FeatureBasisChoice::LocalWaveformPca { .. }
        ));
    }

    fn candidate(kind: CandidateKind) -> ReclusterCandidate {
        ReclusterCandidate {
            cluster_label: 0,
            kind,
            global_rows: Vec::new(),
            spike_times: Vec::new(),
            n_spikes: 0,
            firing_rate_hz: None,
            isi_contamination: 0.0,
            mean_waveform: None,
            peak_to_peak: None,
            peak_to_peak_uv: None,
            snr: None,
        }
    }

    fn plan(candidates: Vec<ReclusterCandidate>) -> ReclusterPlan {
        ReclusterPlan {
            snapshot: PoolSnapshot {
                source_clusters: Vec::new(),
                global_rows: Vec::new(),
                spike_times: Vec::new(),
                session_version: 12,
                metrics_version: 34,
            },
            config: ReclusterConfig::default(),
            candidates,
            residual_global_rows: Vec::new(),
            missing_feature_count: 0,
            feature_summary: String::new(),
        }
    }

    #[test]
    fn possible_good_matches_are_unchecked_by_default_and_only_create_new_units() {
        let matched = ClusterId(6);
        let mut preview = Preview::new(plan(vec![
            candidate(CandidateKind::NewUnit),
            candidate(CandidateKind::MatchesGood {
                target: matched,
                waveform_corr: 0.91,
                combined_isi_violation: 0.007,
            }),
            candidate(CandidateKind::ResidualNoise),
        ]));
        assert_eq!(preview.choice().accept_as_new, vec![0]);
        preview.included[1] = true;
        preview.residual_label = PhyLabel::Noise;
        let choice = preview.choice();
        assert_eq!(choice.accept_as_new, vec![0, 1]);
        assert_eq!(choice.residual_label, PhyLabel::Noise);
        assert_eq!(
            Preview::new(preview.plan).choice().residual_label,
            PhyLabel::Unsorted
        );
    }

    #[test]
    fn selected_scope_preview_cannot_apply_after_selection_or_settings_change() {
        let first = ClusterId(1);
        let second = ClusterId(2);
        let mut native = NativeSort::new(false, true, false, true);
        native.config.scope = Scope::Selected.engine_scope(&[first, second]);
        let mut fitted = plan(vec![candidate(CandidateKind::NewUnit)]);
        fitted.config = native.config.clone();
        native.preview = Some(Preview::new(fitted));
        let mut sort = SortView {
            native: Some(native),
        };
        assert!(sort.choice(&[first, second]).is_some());
        assert!(sort.choice(&[second, first]).is_some());
        assert!(sort.choice(&[second]).is_none());
        sort.native.as_mut().unwrap().config.min_cluster_size += 1;
        assert!(sort.choice(&[first, second]).is_none());
    }

    #[test]
    fn candidate_brush_links_only_its_exact_rows_in_each_source() {
        let provider = sorrel_data::synthetic::build_ground_truth();
        let index = ClusterIndex::from_provider(&provider);
        let first = ClusterId(0);
        let second = ClusterId(1);
        let mut unit = candidate(CandidateKind::NewUnit);
        unit.global_rows = vec![
            index.global_indices(first)[2],
            index.global_indices(second)[1],
            index.global_indices(first)[4],
        ];
        unit.global_rows.sort_unstable();
        let preview = Preview::new(plan(vec![unit]));
        let brush = preview.candidate_brush(0, &index).unwrap();
        assert_eq!(brush.version, 12);
        assert_eq!(brush.source, BrushSource::ReclusterCandidate);
        assert_eq!(brush.of(first), &[2, 4]);
        assert_eq!(brush.of(second), &[1]);
        assert_eq!(brush.len(), 3);
    }
}
