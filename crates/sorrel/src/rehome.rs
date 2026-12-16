use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use clap::{builder::TypedValueParser, Args};
use serde::{ser::SerializeMap, Serialize, Serializer};
use sorrel_compute::rehome::{
    CandidateFit, RowAssignment, RowEvidence, TemporalStatus, WaveformFit,
};
use sorrel_data::rehome::{
    apply_rehome, rehome_cluster, RehomeCommitKind, RehomeCommitOutcome, RehomeConfig,
    RehomeReport, WaveformStatus,
};
use sorrel_data::{Actor, Method, Session, SessionHost};
use sorrel_io::kilosort::PhyLabel;
use sorrel_io::{ClusterId, DataProvider, HasGeometry};

use super::{
    phy_label_str, save_dir_session, seeded, ApplyPhyLabel, OpenCtx, Seed, SessionVisitor,
};

#[derive(Args, Debug)]
pub(super) struct RehomeArgs {
    /// Donor cluster ID
    #[arg(long, value_name = "ID", value_parser = clap::value_parser!(u32).map(ClusterId))]
    cluster: ClusterId,
    /// Emit the full report and any commit outcome as one JSON document
    #[arg(long)]
    json: bool,
    /// Journal a supported move as one undoable edit
    #[arg(long)]
    apply: bool,
    /// With --apply, also write the phy artifacts (same as `apply --save`)
    #[arg(long, requires = "apply")]
    save: bool,
    /// Candidate radius on the same shank, in micrometres
    #[arg(long, value_name = "UM")]
    radius_um: Option<f32>,
    /// Candidate radius for complementary drift epochs, in micrometres
    #[arg(long, value_name = "UM")]
    drift_radius_um: Option<f32>,
    /// Target shortlist size; direct parents may exceed it
    #[arg(long, value_name = "N")]
    max_candidates: Option<usize>,
    /// Include noise-labelled candidates
    #[arg(long)]
    include_noise: bool,
    /// Ignore notmerge tags (waveform and temporal checks still apply)
    #[arg(long)]
    override_notmerge: bool,
}

impl RehomeArgs {
    fn config(&self) -> RehomeConfig {
        let defaults = RehomeConfig::default();
        RehomeConfig {
            shortlist_radius_um: self.radius_um.unwrap_or(defaults.shortlist_radius_um),
            drift_radius_um: self.drift_radius_um.unwrap_or(defaults.drift_radius_um),
            max_candidates: self.max_candidates.unwrap_or(defaults.max_candidates),
            include_noise: self.include_noise,
            allow_notmerge_override: self.override_notmerge,
            ..defaults
        }
    }

    fn run<P>(self, host: &SessionHost<P>, ctx: &OpenCtx<P>, mut out: impl Write) -> Result<()>
    where
        P: DataProvider<Label = PhyLabel> + ApplyPhyLabel + HasGeometry,
    {
        let config = self.config();
        // The host is local to this invocation. Release its read guard before applying.
        let (report, direct_parents) = {
            let session = host.read();
            let report =
                rehome_cluster(&session, self.cluster, &config).map_err(anyhow::Error::msg)?;
            (report, session.parents(self.cluster).to_vec())
        };
        let mut output = Output {
            report: &report,
            direct_parents: &direct_parents,
            commit: None,
            saved_to: None,
            error: None,
        };
        let result = if self.apply {
            let result = report
                .commit_plan(Method::Algo("rehome".into()))
                .ok_or_else(|| anyhow!("rehome refused: {:?}; no move was applied", report.verdict))
                .and_then(|plan| apply_rehome(host, Actor::Human, &plan).context("rehome refused"));
            result.and_then(|commit| {
                output.commit = Some(commit);
                if self.save {
                    save_dir_session(
                        &mut host.write(),
                        &ctx.save_dir,
                        ctx.reseal_on_save,
                        phy_label_str,
                    )
                    .with_context(|| {
                        format!(
                            "rehome applied, but could not save to {}",
                            ctx.save_dir.display()
                        )
                    })?;
                    output.saved_to = Some(&ctx.save_dir);
                }
                Ok(())
            })
        } else {
            Ok(())
        };
        let error = result.as_ref().err().map(|err| format!("{err:#}"));
        output.error = error.as_deref();
        if self.json {
            serde_json::to_writer_pretty(&mut out, &output)?;
            writeln!(out)?;
        } else {
            write_human(&mut out, &output, &config, !self.apply)?;
        }
        out.flush()?;
        result
    }
}

impl SessionVisitor for RehomeArgs {
    fn read_only(&self) -> bool {
        !self.apply
    }

    fn visit<P>(self, session: Session<P>, seed: Seed<P>, ctx: OpenCtx<P>) -> Result<()>
    where
        P: DataProvider<Label = PhyLabel> + ApplyPhyLabel + HasGeometry,
    {
        anyhow::ensure!(
            self.read_only() || !P::READ_ONLY,
            "Janus bundles are read-only"
        );
        let session = seeded(session, seed)?;
        self.run(
            &SessionHost::new(session),
            &ctx,
            BufWriter::new(std::io::stdout().lock()),
        )
    }
}

struct Output<'a> {
    report: &'a RehomeReport,
    direct_parents: &'a [ClusterId],
    commit: Option<RehomeCommitOutcome>,
    saved_to: Option<&'a Path>,
    error: Option<&'a str>,
}

fn write_human(
    out: &mut impl Write,
    output: &Output<'_>,
    config: &RehomeConfig,
    dry_run: bool,
) -> std::io::Result<()> {
    let report = output.report;
    writeln!(
        out,
        "Donor {}: {} spikes{}",
        report.donor,
        report.donor_spikes,
        if dry_run { " (dry run)" } else { "" }
    )?;
    write!(out, "Direct parents (provenance only):")?;
    if output.direct_parents.is_empty() {
        write!(out, " none")?;
    }
    for id in output.direct_parents {
        write!(out, " {id}")?;
    }
    writeln!(out)?;
    match &report.waveform_status {
        WaveformStatus::Usable => writeln!(
            out,
            "Waveform evidence: Usable ({} donor waveforms)",
            report.available_waveforms
        )?,
        WaveformStatus::PendingRemote => writeln!(out, "Waveform evidence: PendingRemote")?,
        WaveformStatus::Unavailable(reason) => {
            writeln!(out, "Waveform evidence: Unavailable ({reason})")?;
        }
    }
    writeln!(out, "Verdict: {:?}", report.verdict)?;
    if !report.warnings.is_empty() {
        writeln!(out, "Warnings:")?;
        for warning in &report.warnings {
            writeln!(out, "  {warning:?}")?;
        }
    }
    if report.shortlist.is_empty() {
        writeln!(out, "Shortlist: empty")?;
    } else {
        writeln!(out, "Rank\tCandidate\tProvenance\tVeto\tVotes/Evaluated\tMean waveform distance\tCross-RP violating/moved\tNear-zero duplicates\tTemporal status\tRP contamination delta (vs destination)")?;
        // Match the analysis ranking: recommended destination, then votes, distance and ID.
        let mut ranked: Vec<_> = report.shortlist.iter().zip(&report.candidates).collect();
        ranked.sort_unstable_by(|(_, a), (_, b)| {
            (report.best == Some(b.cluster))
                .cmp(&(report.best == Some(a.cluster)))
                .then(b.waveform_votes.cmp(&a.waveform_votes))
                .then(
                    a.mean_waveform_distance
                        .unwrap_or(f64::INFINITY)
                        .total_cmp(&b.mean_waveform_distance.unwrap_or(f64::INFINITY)),
                )
                .then(a.cluster.cmp(&b.cluster))
        });
        for (i, (info, candidate)) in ranked.into_iter().enumerate() {
            if candidate.mean_waveform_distance.is_some() {
                write!(out, "{}", i + 1)?;
            } else {
                write!(out, "-")?;
            }
            let parent = if info.is_direct_parent {
                "direct parent"
            } else {
                "-"
            };
            let veto = match (info.vetoed_notmerge, config.allow_notmerge_override) {
                (true, false) => "notmerge",
                (true, true) => "notmerge (overridden)",
                (false, _) => "-",
            };
            write!(
                out,
                "\t{}\t{parent}\t{veto}\t{}/{}\t",
                candidate.cluster, candidate.waveform_votes, candidate.evaluated_rows
            )?;
            if let Some(distance) = candidate.mean_waveform_distance {
                write!(out, "{distance:.3}")?;
            } else {
                write!(out, "-")?;
            }
            if let (Some(temporal), Some(eval)) = (candidate.temporal, &candidate.merged) {
                // eval parts are [selected donor rows, destination]; exposure count is not the denominator.
                write!(
                    out,
                    "\t{}/{}\t{}\t",
                    temporal.donor_spikes_violating,
                    eval.parts[0].n,
                    temporal.near_zero_coincidences
                )?;
                match temporal.status {
                    TemporalStatus::Consistent => write!(out, "Consistent")?,
                    TemporalStatus::Contradicts => write!(out, "Contradicts")?,
                    TemporalStatus::Uninformative {
                        expected_coincidences,
                    } => {
                        write!(out, "Uninformative (expected={expected_coincidences:.2})")?;
                    }
                }
            } else {
                write!(out, "\t-\t-\t-")?;
            }
            let delta = candidate
                .merged
                .as_ref()
                .map(|eval| eval.merged.rp_contamination - eval.parts[1].rp_contamination);
            if let Some(delta) = delta.filter(|d| d.is_finite()) {
                writeln!(out, "\t{delta:+.4}")?;
            } else {
                writeln!(out, "\t-")?;
            }
        }
    }
    if let Some(commit) = output.commit {
        match commit.kind {
            RehomeCommitKind::WholeMerge => write!(out, "Applied WholeMerge:")?,
            RehomeCommitKind::PartialSplitMerge { temp_child } => {
                write!(
                    out,
                    "Applied PartialSplitMerge (temporary child {temp_child}):"
                )?;
            }
        }
        writeln!(
            out,
            " moved {} to cluster {}; {} remain in donor",
            commit.moved_count, commit.destination, commit.remainder_count
        )?;
    }
    if let Some(path) = output.saved_to {
        writeln!(out, "saved → {}", sorrel_io::fsutil::display_path(path))?;
    }
    Ok(())
}

// The report and kernel rows aren't Serialize. Borrow them rather than building
// a second tree of potentially millions of donor row/fit values.
impl Serialize for Output<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let report = self.report;
        let mut doc = serializer.serialize_map(None)?;
        doc.serialize_entry("donor", &report.donor)?;
        doc.serialize_entry("donor_spikes", &report.donor_spikes)?;
        doc.serialize_entry("direct_parents", self.direct_parents)?;
        doc.serialize_entry("provenance", &report.provenance)?;
        doc.serialize_entry("shortlist", &report.shortlist)?;
        doc.serialize_entry("waveform_status", &report.waveform_status)?;
        doc.serialize_entry("available_waveforms", &report.available_waveforms)?;
        doc.serialize_entry("comparison_raw_channels", &report.comparison_raw_channels)?;
        doc.serialize_entry("reference_raw_channels", &report.reference_raw_channels)?;
        doc.serialize_entry("verdict", &report.verdict)?;
        doc.serialize_entry("best", &report.best)?;
        doc.serialize_entry("runner_up", &report.runner_up)?;
        doc.serialize_entry("candidates", &report.candidates)?;
        doc.serialize_entry("warnings", &report.warnings)?;
        doc.serialize_entry("rows", &Rows(&report.rows))?;
        doc.serialize_entry("basis", &report.basis)?;
        doc.serialize_entry("selected_global_rows", &report.selected_global_rows)?;
        doc.serialize_entry("commit", &self.commit)?;
        doc.serialize_entry("saved_to", &self.saved_to.map(Path::to_string_lossy))?;
        doc.serialize_entry("error", &self.error)?;
        doc.end()
    }
}

#[derive(Serialize)]
#[serde(remote = "WaveformFit")]
struct JsonWaveformFit {
    distance: f64,
    lag: isize,
    amplitude_ratio: f64,
}

#[derive(Serialize)]
struct Waveform<'a>(#[serde(with = "JsonWaveformFit")] &'a WaveformFit);

#[derive(Serialize)]
#[serde(remote = "CandidateFit")]
struct JsonCandidateFit {
    target: ClusterId,
    #[serde(serialize_with = "serialize_waveform")]
    waveform: Option<WaveformFit>,
    residual_quantile: Option<f64>,
    stay_unknown_distance: Option<f64>,
    drift_extrapolation: bool,
    collision_with_candidate: bool,
}

fn serialize_waveform<S: Serializer>(
    fit: &Option<WaveformFit>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    fit.as_ref().map(Waveform).serialize(serializer)
}

#[derive(Serialize)]
struct Fit<'a>(#[serde(with = "JsonCandidateFit")] &'a CandidateFit);

fn serialize_fits<S: Serializer>(fits: &[CandidateFit], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(fits.iter().map(Fit))
}

#[derive(Serialize)]
#[serde(remote = "RowAssignment", rename_all = "snake_case")]
enum JsonRowAssignment {
    Assigned(ClusterId),
    UnresolvedTied,
    StayUnknown,
    RunnerUpTooClose,
    DriftExtrapolation,
    Uncalibrated,
}

#[derive(Serialize)]
#[serde(remote = "RowEvidence", tag = "status", rename_all = "snake_case")]
enum JsonRowEvidence {
    Unavailable {
        global_row: u32,
    },
    Assessed {
        global_row: u32,
        #[serde(with = "JsonRowAssignment")]
        assignment: RowAssignment,
        #[serde(serialize_with = "serialize_fits")]
        fits: Vec<CandidateFit>,
    },
}

#[derive(Serialize)]
struct Row<'a>(#[serde(with = "JsonRowEvidence")] &'a RowEvidence);

struct Rows<'a>(&'a [RowEvidence]);

impl Serialize for Rows<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(Row))
    }
}

#[cfg(test)]
mod tests;
