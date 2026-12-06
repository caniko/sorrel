//! Materialize a public, read-only snapshot before starting the HTTP server.

use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::Path,
    sync::Arc,
};

use nexus_review::*;
use rayon::prelude::*;
use sorrel_data::{
    auto_review::{
        contains_host_path, AutoCurationResult, ClusterReviewItem, EvidenceFreshness,
        MergeAutoEvidence,
    },
    qc_export::QcRow,
    report::{format_metric, render_cluster_svgs_read_only, ClusterSvgs, KPIS},
    Session,
};
use sorrel_io::{ClusterId, DataProvider};

pub fn build_review_adapter<P: DataProvider>(
    session: &Session<P>,
    positions: Option<&[[f32; 2]]>,
    label_str: impl Fn(&P::Label) -> &'static str,
    save_dir: Option<&Path>,
) -> SnapshotReviewAdapter {
    let result = AutoCurationResult::from_session(session, positions, label_str, save_dir);
    let items: Vec<_> = result.clusters.iter().map(item_row).collect();
    let advisory = freshness_advisory(&result.freshness);
    let clusters_by_id: BTreeMap<_, _> = result
        .clusters
        .iter()
        .map(|item| (item.cluster_id, item))
        .collect();
    let groups: Vec<_> = result
        .merges
        .iter()
        .filter_map(|merge| {
            let item = clusters_by_id.get(&merge.cluster_id)?;
            let mut provenance = Vec::new();
            if merge.accepted_by_auto {
                provenance.push("Accepted in auto curation".into());
            } else {
                provenance.push("Current membership not confirmed by auto curation".into());
            }
            if merge.consensus {
                provenance.push("Preset consensus".into());
            }
            provenance.extend(
                merge
                    .presets
                    .iter()
                    .map(|name| format!("Preset: {}", public_text(name))),
            );
            let (verdicts, reasons) = merge_verdicts(&merge.merge_evidence);
            Some(ReviewGroup {
                id: merge.cluster_id.to_string(),
                target_item_id: item.cluster_id.to_string(),
                member_ids: merge
                    .lineage
                    .iter()
                    .map(|id| public_text(id).into())
                    .collect(),
                status: status(item.label),
                provenance,
                summary: (!verdicts.is_empty()).then(|| verdicts.join(" · ")),
                reasons,
            })
        })
        .collect();
    let groups_by_id: BTreeMap<_, _> = groups
        .iter()
        .map(|group| (group.target_item_id.as_str(), group))
        .collect();
    let freshness_index = FreshnessIndex::new(&result.freshness);
    let details = result
        .clusters
        .par_iter()
        .zip(&items)
        .map(|(item, row)| {
            let cluster = ClusterId(item.cluster_id);
            let duration = session
                .unit_span(cluster)
                .duration_seconds(result.sample_rate_hz);
            let plots = plot_panels(
                render_cluster_svgs_read_only(session, cluster),
                &item.shape_summary,
                duration,
            );
            let group = groups_by_id.get(row.id.as_str()).copied();
            (
                row.id.clone(),
                item_detail(item, row, &freshness_index, group, plots),
            )
        })
        .collect();
    SnapshotReviewAdapter::new(ReviewSnapshot {
        overview: overview(&result, &items, advisory),
        items,
        details,
        groups,
    })
}

#[cfg(test)]
mod tests;

const MAX_OVERVIEW_REASONS: usize = 5;

fn summarize_reasons(reasons: &[String], max_items: usize) -> String {
    if reasons.len() <= max_items {
        return reasons.join(" ");
    }
    let shown = reasons[..max_items].join(" ");
    format!("{shown} (+{} more)", reasons.len() - max_items)
}

fn freshness_advisory(freshness: &EvidenceFreshness) -> Advisory {
    use AdvisoryTone::{Info, Warning};
    let (tone, title, message) = match freshness {
        EvidenceFreshness::Matched => (
            Info,
            "Evidence matched",
            "Decision-time sidecar evidence matches the replayed session.".into(),
        ),
        EvidenceFreshness::SessionModified { reasons } => (
            Warning,
            "Session modified",
            format!(
                "Sidecar evidence does not match a verified auto-curation state. {}",
                summarize_reasons(reasons, MAX_OVERVIEW_REASONS)
            ),
        ),
        EvidenceFreshness::Partial {
            matched_units,
            total_units,
        } => (
            Warning,
            "Partial evidence",
            format!(
                "Decision-time evidence matches {matched_units} of {total_units} eligible clusters."
            ),
        ),
        EvidenceFreshness::Missing => (
            Info,
            "Evidence missing",
            "No readable sorrel_auto/evidence.json was found. Showing replayed session state only."
                .into(),
        ),
    };
    Advisory {
        tone,
        title: title.into(),
        message,
    }
}

fn overview(
    result: &AutoCurationResult,
    items: &[ReviewItemRow],
    advisory: Advisory,
) -> ReviewOverview {
    use StatusTone::{Bad, Good, Neutral, Warn};
    let label_count = |label| {
        result
            .label_counts
            .iter()
            .find(|(name, _)| *name == label)
            .map_or(0, |(_, n)| *n)
    };
    let counts = [
        (
            "all",
            "All",
            "Total clusters",
            result.total_clusters,
            Neutral,
        ),
        (
            "review",
            "Review queue",
            "Needs review",
            result.review_count,
            if result.review_count > 0 { Warn } else { Good },
        ),
        ("good", "Good", "Good", label_count("good"), Good),
        ("mua", "MUA", "MUA", label_count("mua"), Warn),
        ("noise", "Noise", "Noise", label_count("noise"), Bad),
        ("merged", "Merged", "Merged", result.merged_count, Neutral),
        (
            "redundant",
            "Redundant",
            "Redundant",
            result.redundant_count,
            if result.redundant_count > 0 {
                Warn
            } else {
                Neutral
            },
        ),
    ];
    let sample_rate = format!("{:.3} kHz", result.sample_rate_hz / 1000.0);
    let duration = minutes(result.duration_s);
    let mut metadata = vec![
        ("Sample rate".into(), sample_rate.clone()),
        ("Duration".into(), duration.clone()),
        ("Evidence freshness".into(), advisory.title.clone()),
    ];
    let mut add = |key: &str, value: Option<&str>| {
        if let Some(value) = value {
            metadata.push((key.into(), public_text(value).into()));
        }
    };
    add("Sorter", result.sorter_name.as_deref());
    if let Some(run) = &result.run_metadata {
        add("SpikeInterface version", run.spikeinterface.as_deref());
        let yes_no = |value: bool| if value { "Yes" } else { "No" };
        add("Amplitudes in µV", run.amplitudes_in_uv.map(yes_no));
        add("Geometry OK", run.geometry_ok.map(yes_no));
        add("Prompt rev", run.prompt_rev.as_deref());
    }
    ReviewOverview {
        title: "Sorrel auto-curation review".into(),
        subtitle: format!(
            "{} clusters · {sample_rate} · {duration}",
            result.total_clusters
        ),
        badge: "Read-only".into(),
        summary_cards: counts
            .iter()
            .map(|&(_, _, label, count, tone)| SummaryCard {
                label: label.into(),
                value: count.to_string(),
                tone,
                detail: None,
            })
            .collect(),
        metadata,
        advisories: vec![advisory],
        tabs: counts
            .iter()
            .filter(|&&(id, _, _, _, _)| id != "all")
            .map(|&(id, label, _, count, _)| FilterTab {
                id: id.into(),
                label: label.into(),
                count,
            })
            .collect(),
        status_facets: facets(items.iter().map(|row| row.status.label.as_str())),
        tag_facets: facets(
            items
                .iter()
                .flat_map(|row| row.tags.iter().map(|tag| tag.text.as_str())),
        ),
        columns: table_metrics()
            .map(|(label, key, unit)| ColumnDef {
                key: key.into(),
                label: label.into(),
                tooltip: Some(tooltip(key).into()),
                unit: nonempty(unit),
                numeric: true,
            })
            .collect(),
        has_groups: !result.merges.is_empty(),
    }
}

fn facets<'a>(values: impl Iterator<Item = &'a str>) -> Vec<FacetCount> {
    let mut counts = BTreeMap::new();
    for value in values {
        *counts.entry(value).or_default() += 1;
    }
    counts
        .into_iter()
        .map(|(value, count)| FacetCount {
            value: value.into(),
            count,
        })
        .collect()
}

fn status(label: &str) -> StatusBadge {
    let tone = match label.to_ascii_lowercase().as_str() {
        "good" => StatusTone::Good,
        "mua" => StatusTone::Warn,
        "noise" => StatusTone::Bad,
        _ => StatusTone::Neutral,
    };
    StatusBadge {
        label: public_text(label).into(),
        tone,
    }
}

fn member_ids(lineage: &[u64]) -> Vec<String> {
    lineage.iter().map(u64::to_string).collect()
}

fn nonempty(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| text.into())
}

// Drop the entire free-text field when it looks like a filesystem path,
// while preserving scientific units and ratios such as `spikes/s` or `peak/trough`.
fn public_text(text: &str) -> &str {
    if contains_host_path(text) {
        "[path redacted]"
    } else {
        text
    }
}

fn item_row(item: &ClusterReviewItem) -> ReviewItemRow {
    let mut tab_ids = vec!["all".into()];
    if matches!(item.label, "good" | "mua" | "noise") {
        tab_ids.push(item.label.into());
    }
    for (include, id) in [
        (!item.review_tags.is_empty(), "review"),
        (item.is_merged, "merged"),
        (item.is_redundant, "redundant"),
    ] {
        if include {
            tab_ids.push(id.into());
        }
    }
    let lineage: Vec<String> = item
        .lineage
        .iter()
        .map(|id| public_text(id).to_owned())
        .collect();
    let mut tags: Vec<_> = item
        .tags
        .iter()
        .map(|tag| public_text(tag).to_owned())
        .collect();
    // Keep an emphasized badge when a path-bearing review tag was redacted.
    if item
        .review_tags
        .iter()
        .any(|tag| !public_text(tag).starts_with("review:"))
    {
        tags.push("review:[path redacted]".into());
    }
    tags.sort_unstable();
    tags.dedup();
    let decision_summary = item.decision_summary.as_deref().map(public_text);
    let search_terms = lineage
        .iter()
        .cloned()
        .chain(tags.iter().cloned())
        .chain(
            decision_summary
                .unwrap_or("")
                .split_whitespace()
                .map(str::to_owned),
        )
        .collect();
    ReviewItemRow {
        id: item.cluster_id.to_string(),
        title: format!("Cluster {}", item.cluster_id),
        status: status(item.label),
        origin: Some(public_text(&item.origin).into()),
        lineage,
        tags: tags
            .into_iter()
            .map(|text| TagBadge {
                emphasized: text.starts_with("review:"),
                text,
            })
            .collect(),
        decision_summary: decision_summary.map(str::to_owned),
        cells: table_metrics()
            .map(|(_, key, _)| {
                let value = metric(&item.qc, key);
                MetricCell {
                    display: format_metric(value),
                    sort_value: value.is_finite().then(|| f64::from(value)),
                }
            })
            .collect(),
        search_terms,
        tab_ids,
    }
}

fn table_metrics() -> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    KPIS.into_iter()
        .chain([("quality", "composite_quality", "")])
}

fn metric(qc: &QcRow, key: &str) -> f32 {
    qc.get(key).filter(|v| v.is_finite()).unwrap_or(f32::NAN)
}

fn tooltip(key: &str) -> &str {
    match key {
        "n_spikes" => "Spike count",
        "firing_rate" => "Mean firing rate",
        "amplitude_snr" => "Amplitude signal-to-noise ratio",
        "presence_ratio" => "Fraction of time bins with spikes",
        "isi_violation_ratio" => "ISI violations per second of the unit’s spike span",
        "rp_contamination" => "Estimated refractory-period contamination fraction",
        "isolation_distance_sq" => "Squared isolation distance in feature space",
        "l_ratio" => "L-ratio in feature space",
        "composite_quality" => "Sorrel composite QC score",
        _ => key,
    }
}

struct FreshnessIndex<'a> {
    freshness: &'a EvidenceFreshness,
    global: Vec<&'a str>,
    by_cluster: BTreeMap<u32, Vec<&'a str>>,
}

impl<'a> FreshnessIndex<'a> {
    fn new(freshness: &'a EvidenceFreshness) -> Self {
        let mut global = Vec::new();
        let mut by_cluster: BTreeMap<u32, Vec<&'a str>> = BTreeMap::new();
        if let EvidenceFreshness::SessionModified { reasons } = freshness {
            for reason in reasons {
                let cluster_id = reason
                    .strip_prefix("Cluster ")
                    .or_else(|| reason.strip_prefix("Redundant cluster "))
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|id| id.parse::<u32>().ok());
                if let Some(id) = cluster_id {
                    by_cluster.entry(id).or_default().push(reason.as_str());
                } else {
                    global.push(reason.as_str());
                }
            }
        }
        Self {
            freshness,
            global,
            by_cluster,
        }
    }

    fn note_for(&self, cluster_id: u32) -> (&'static str, String) {
        match self.freshness {
            EvidenceFreshness::Matched => (
                "Evidence matched",
                "Decision-time sidecar evidence matches the replayed session.".into(),
            ),
            EvidenceFreshness::SessionModified { .. } => {
                let mut relevant: Vec<String> = self
                    .global
                    .iter()
                    .copied()
                    .chain(
                        self.by_cluster
                            .get(&cluster_id)
                            .into_iter()
                            .flatten()
                            .copied(),
                    )
                    .map(str::to_owned)
                    .collect();
                let detail = if relevant.is_empty() {
                    "Other clusters in this session differ from auto curation; see the overview banner."
                        .into()
                } else {
                    relevant.truncate(MAX_OVERVIEW_REASONS + 1);
                    let total = self.global.len()
                        + self.by_cluster.get(&cluster_id).map_or(0, Vec::len);
                    if total <= MAX_OVERVIEW_REASONS {
                        relevant.join(" ")
                    } else {
                        let shown = relevant[..MAX_OVERVIEW_REASONS].join(" ");
                        format!("{shown} (+{} more)", total - MAX_OVERVIEW_REASONS)
                    }
                };
                (
                    "Session modified",
                    format!(
                        "Sidecar evidence does not match a verified auto-curation state. {detail}"
                    ),
                )
            }
            EvidenceFreshness::Partial {
                matched_units,
                total_units,
            } => (
                "Partial evidence",
                format!(
                    "Matched decision-time sidecar evidence for {matched_units} of {total_units} non-redundant units."
                ),
            ),
            EvidenceFreshness::Missing => (
                "Evidence missing",
                "No sorrel_auto/evidence.json sidecar was found; showing the replayed session state only."
                    .into(),
            ),
        }
    }
}

fn item_detail(
    item: &ClusterReviewItem,
    row: &ReviewItemRow,
    freshness: &FreshnessIndex<'_>,
    group: Option<&ReviewGroup>,
    plots: Vec<PlotPanel>,
) -> ReviewItemDetail {
    let mut evidence_sections = Vec::new();
    if !matches!(freshness.freshness, EvidenceFreshness::Matched) || item.evidence.is_none() {
        let (title, note) = freshness.note_for(item.cluster_id);
        let mut section = evidence_section("Evidence freshness");
        section.badge = Some(EvidenceBadge {
            label: title.into(),
            tone: StatusTone::Warn,
        });
        section.note = Some(note);
        if item.evidence.is_none() {
            section.items.push(("This cluster".into(), if item.is_redundant {
                "No matched unit record. Auto curation normally omits unit records for redundant units."
            } else {
                "No matched unit record."
            }.into()));
        }
        evidence_sections.push(section);
    }
    if let Some(evidence) = &item.evidence {
        if evidence.bombcell.is_some() || !evidence.bombcell_details.is_empty() {
            let mut section = evidence_section("Bombcell");
            section.badge = evidence.bombcell.as_deref().map(evidence_badge);
            section.items.extend(
                evidence
                    .bombcell_details
                    .iter()
                    .map(|(key, value)| (public_text(key).into(), public_text(value).into())),
            );
            for tag in row.tags.iter().filter(|tag| tag.text.starts_with("bc:")) {
                section.items.push(("Current tag".into(), tag.text.clone()));
            }
            evidence_sections.push(section);
        }
        if evidence.unitrefine.is_some() || evidence.unitrefine_probability.is_some() {
            let mut section = evidence_section("UnitRefine");
            section.badge = evidence.unitrefine.as_deref().map(evidence_badge);
            add_probability(&mut section, "Probability", evidence.unitrefine_probability);
            for tier in row
                .tags
                .iter()
                .filter_map(|tag| tag.text.strip_prefix("conf:"))
            {
                section
                    .items
                    .push(("Confidence tier (current tag)".into(), tier.into()));
            }
            evidence_sections.push(section);
        }
        if let Some(llm) = &evidence.llm {
            let mut section = evidence_section("LLM Adjudication");
            section.badge = Some(evidence_badge(&llm.label));
            add_probability(&mut section, "Confidence", llm.confidence);
            section.reasons = llm
                .reasons
                .iter()
                .map(|reason| public_text(reason).into())
                .collect();
            evidence_sections.push(section);
        }
    }
    if group.is_some() || !item.merge_evidence.is_empty() {
        let mut section = evidence_section(if group.is_some() {
            "Merge Provenance"
        } else {
            "Merge Proposals"
        });
        section.subtitle = Some(if group.is_some() {
            "Current lineage and decision-time evidence from sorrel_auto".into()
        } else {
            "Decision-time merge proposals from sorrel_auto".into()
        });
        if let Some(group) = group {
            section
                .items
                .push(("Original units".into(), group.member_ids.join(", ")));
            section
                .items
                .push(("Provenance".into(), group.provenance.join(" · ")));
        }
        let (verdicts, reasons) = merge_verdicts(&item.merge_evidence);
        section.items.extend(
            verdicts
                .into_iter()
                .map(|verdict| ("Proposal".into(), verdict)),
        );
        section.reasons = reasons;
        evidence_sections.push(section);
    }
    if !item.review_tags.is_empty() {
        let mut section = evidence_section("Review Flags");
        section.subtitle = Some("Current replayed-session tags".into());
        section.items.extend(
            row.tags
                .iter()
                .filter(|tag| tag.emphasized)
                .map(|tag| ("Flag".into(), tag.text.clone())),
        );
        evidence_sections.push(section);
    }
    ReviewItemDetail {
        id: row.id.clone(),
        title: row.title.clone(),
        status: row.status.clone(),
        origin: row.origin.clone(),
        lineage: row.lineage.clone(),
        tags: row.tags.clone(),
        note: item.note.as_deref().map(public_text).map(str::to_owned),
        prev_id: None,
        next_id: None,
        position: None,
        kpis: KPIS
            .into_iter()
            .map(|(label, key, unit)| KpiTile {
                label: label.into(),
                tooltip: Some(tooltip(key).into()),
                value: format_metric(metric(&item.qc, key)),
                unit: nonempty(unit),
            })
            .collect(),
        evidence_sections,
        plots,
        metric_groups: metric_groups(&item.qc),
    }
}

fn evidence_section(title: &str) -> EvidenceSection {
    EvidenceSection {
        title: title.into(),
        subtitle: Some("Decision-time evidence from sorrel_auto".into()),
        badge: None,
        items: Vec::new(),
        reasons: Vec::new(),
        note: None,
    }
}

fn evidence_badge(label: &str) -> EvidenceBadge {
    let StatusBadge { label, tone } = status(label);
    EvidenceBadge { label, tone }
}

fn add_probability(section: &mut EvidenceSection, label: &str, value: Option<f64>) {
    if let Some(value) = value {
        section.items.push((label.into(), format!("{value:.3}")));
    }
}

fn merge_verdicts(proposals: &[MergeAutoEvidence]) -> (Vec<String>, Vec<String>) {
    let mut verdicts = Vec::new();
    let mut reasons = Vec::new();
    for proposal in proposals {
        let members = member_ids(&proposal.units).join(", ");
        let Some(verdict) = &proposal.verdict else {
            verdicts.push(format!("Units {members}: no LLM verdict"));
            continue;
        };
        let label = if verdict.merge {
            "merge"
        } else {
            "do not merge"
        };
        let confidence = verdict
            .confidence
            .map_or_else(String::new, |p| format!(" (confidence {p:.3})"));
        verdicts.push(format!("Units {members}: LLM says {label}{confidence}"));
        reasons.extend(
            verdict
                .reasons
                .iter()
                .map(|reason| format!("Units {members}: {}", public_text(reason))),
        );
    }
    (verdicts, reasons)
}

fn metric_groups(qc: &QcRow) -> Vec<MetricGroup> {
    let mut groups = [
        "Identity & Activity",
        "Isolation & Separation",
        "Waveform & Geometry",
        "Refractory & Stability",
    ]
    .map(|title| MetricGroup {
        title: title.into(),
        subtitle: Some("Current replayed-session metrics".into()),
        rows: Vec::new(),
    });
    for key in QcRow::METRICS {
        let group = match key {
            "n_spikes" | "firing_rate" | "mean_amplitude" | "presence_ratio"
            | "composite_quality" => 0,
            "amplitude_snr"
            | "isolation_distance_sq"
            | "l_ratio"
            | "nn_isolation"
            | "d_prime"
            | "silhouette" => 1,
            "trough_to_peak_ms"
            | "half_width_ms"
            | "peak_trough_ratio"
            | "repolarisation_slope"
            | "n_extrema"
            | "x_um"
            | "y_um"
            | "footprint_decay_um"
            | "footprint_r80_um"
            | "n_active_channels"
            | "propagation_ms_per_100um" => 2,
            _ => 3,
        };
        groups[group]
            .rows
            .push((key.into(), format_metric(metric(qc, key))));
    }
    Vec::from(groups)
}

fn minutes(seconds: f32) -> String {
    format!("{:.2} min", seconds / 60.0)
}

fn plot_panels(svgs: ClusterSvgs, shape: &str, duration: f32) -> Vec<PlotPanel> {
    let plot =
        |title: &str, [left, center, right]: [&str; 3], wide, svg: Option<String>, empty: &str| {
            PlotPanel {
                title: title.into(),
                caption_left: nonempty(left),
                caption_center: nonempty(center),
                caption_right: nonempty(right),
                wide,
                svg: svg.and_then(|svg| TrustedSvg::try_new(svg).ok()),
                empty_label: empty.into(),
            }
        };
    let duration = minutes(duration);
    let mut plots = vec![
        plot(
            "Template waveform",
            ["", "", shape],
            false,
            svgs.waveform,
            "No templates",
        ),
        plot(
            "Linear ISI",
            ["0", "ISI", "50 ms"],
            false,
            Some(svgs.isi),
            "No intervals",
        ),
        plot(
            "Log-ISI",
            ["0.2 ms", "Log-ISI", "10 s"],
            false,
            Some(svgs.log_isi),
            "No intervals",
        ),
        plot(
            "ACG",
            ["−50", "ACG", "+50 ms"],
            false,
            Some(svgs.acg),
            "No correlogram",
        ),
        plot(
            "Amplitude over time",
            ["0", "amplitude over time", &duration],
            true,
            svgs.amplitude,
            "No amplitudes",
        ),
    ];
    if let Some(iqr) = svgs.amplitude_iqr {
        plots.push(plot(
            "Amplitude median + IQR",
            ["0", "amplitude over time (median + IQR)", &duration],
            true,
            Some(iqr),
            "No amplitudes",
        ));
    }
    plots
}

pub(crate) struct ReviewVisitor<'a> {
    pub adapter: &'a mut Option<SnapshotReviewAdapter>,
    pub root: &'a Path,
}

impl super::SessionVisitor for ReviewVisitor<'_> {
    fn read_only(&self) -> bool {
        true
    }

    fn visit<P>(
        self,
        session: Session<P>,
        seed: super::Seed<P>,
        ctx: super::OpenCtx<P>,
    ) -> anyhow::Result<()>
    where
        P: DataProvider<Label = sorrel_io::PhyLabel>
            + sorrel_data::session::ApplyPhyLabel
            + sorrel_io::HasGeometry,
    {
        let session = super::seeded(session, seed)?;
        // Match `sorrel auto`'s dataset-scoped sidecar directory: directory inputs
        // store `sorrel_auto/` inside the dataset root, remote sessions store it
        // under their per-session host directory, and local single-file inputs
        // have no dataset-scoped `sorrel_auto/` directory (their `ctx.save_dir` is
        // a shared parent folder that could belong to another recording).
        let save_dir = if ctx.remote {
            Some(ctx.save_dir.as_path())
        } else if self.root.is_dir() {
            Some(self.root)
        } else {
            None
        };
        let positions = session.provider.channel_positions();
        *self.adapter = Some(build_review_adapter(
            &session,
            (!positions.is_empty()).then_some(positions),
            super::phy_label_str,
            save_dir,
        ));
        Ok(())
    }
}

fn browser_url(addr: SocketAddr) -> String {
    let target = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), addr.port())
        }
        IpAddr::V6(ip) if ip.is_unspecified() => {
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), addr.port())
        }
        _ => addr,
    };
    format!("http://{target}")
}

pub fn run_review_server(
    adapter: SnapshotReviewAdapter,
    bind: SocketAddr,
    open_browser: bool,
) -> anyhow::Result<()> {
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async {
        let server = nexus_review::serve(Arc::new(adapter), bind).await?;
        let bound = server.addr();
        let url = server.url();
        if !bound.ip().is_loopback() {
            eprintln!("Warning: this read-only server has no authentication; anyone who can reach {bound} can inspect the review.");
        }
        println!("{url}");
        if open_browser {
            let open_url = browser_url(bound);
            let result = std::thread::Builder::new().spawn(move || {
                use std::process::Command;
                #[cfg(target_os = "windows")]
                let result = Command::new("cmd")
                    .args(["/C", "start", "", &open_url])
                    .status();
                #[cfg(target_os = "macos")]
                let result = Command::new("open").arg(&open_url).status();
                #[cfg(not(any(target_os = "windows", target_os = "macos")))]
                let result = Command::new("xdg-open").arg(&open_url).status();
                match result {
                    Ok(status) if status.success() => {}
                    Ok(status) => eprintln!("Could not open the review URL: {status}"),
                    Err(error) => eprintln!("Could not open the review URL: {error}"),
                }
            });
            if let Err(error) = result {
                eprintln!("Could not start the browser launcher: {error}");
            }
        }
        server.run_until_shutdown().await?;
        Ok(())
    })
}
