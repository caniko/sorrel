//! Build the same curated Units payload for the CLI and PyNWB.

use crate::{collect_qc_rows_with, provenance, QcRow, Session};
use anyhow::{ensure, Result};
use sorrel_io::curation_json::unit_id_text;
use sorrel_io::extras::QualityMetrics;
use sorrel_io::kilosort::PhyLabel;
use sorrel_io::nwb_units::{exact_sample, Column, Units, Values};
use sorrel_io::{ClusterId, DataProvider, HasGeometry};
use std::collections::BTreeMap;

/// `rate` and `starting_time` place the recording's sample indices on the NWB time axis.
pub fn collect_units<P>(
    session: &Session<P>,
    rate: f64,
    starting_time: f64,
    stored_metrics: Option<&QualityMetrics>,
) -> Result<Units>
where
    P: DataProvider<Label = PhyLabel> + HasGeometry,
{
    ensure!(
        (rate as f32).is_finite() && (rate as f32) > 0.0,
        "invalid sample rate {rate}"
    );
    let resolution = rate.recip();
    let units_rate = resolution.recip();
    // Both clocks must be readable. The f32 check is the provider's range
    // check, not a requirement that the clocks round to the same rate.
    ensure!(
        (units_rate as f32).is_finite() && (units_rate as f32) > 0.0,
        "invalid Units sample rate {units_rate} recovered from resolution {resolution}"
    );
    ensure!(starting_time.is_finite(), "starting_time must be finite");
    let clusters: Vec<_> = (0..session.n_clusters())
        .map(ClusterId)
        .filter(|&c| !session.spike_times(c).is_empty())
        .collect();
    ensure!(!clusters.is_empty(), "the session has no units with spikes");
    let provider = &session.provider;
    let id: Vec<_> = clusters
        .iter()
        .map(|&c| i64::from(provider.unit_id(c)))
        .collect();
    let mut times = Vec::new();
    let mut times_index = Vec::with_capacity(clusters.len());
    for &c in &clusters {
        for &s in session.spike_times(c) {
            let sample = s.0 as f64;
            let seconds = sample / rate + starting_time;
            // Check both the selected clock and the clock recovered from the
            // written resolution (whose reciprocal can differ by one ULP).
            ensure!(
                exact_sample(seconds, starting_time, rate) == sample
                    && (units_rate == rate || exact_sample(seconds, starting_time, units_rate) == sample),
                "unit {}: cannot represent sample {} on the NWB time axis (starting time {starting_time} s, {rate} Hz)",
                provider.unit_id(c), s.0
            );
            times.push(seconds);
        }
        times_index.push(times.len() as u64);
    }
    let parents = ragged(clusters.iter().map(|&c| {
        session
            .parents(c)
            .iter()
            .map(|&p| i64::from(provider.unit_id(p)))
            .chain(session.missing_parent_unit_ids(c).iter().copied())
    }));
    let tags = ragged(clusters.iter().map(|&c| session.tags(c).iter().cloned()));
    let mut columns = vec![
        column("spike_times", "Spike times in seconds: sample_index / sample_rate + starting_time.", Values::Float(times), Some(times_index)),
        column("quality", "Sorrel curation label: good, mua, noise or unsorted.", Values::Text(clusters.iter().map(|c| session.labels()[c.idx()].as_str().to_owned()).collect()), None),
        column("origin", "How the unit was made: Auto[<sorter>] if the sorter produced it, Sorrel[<method>] if a Sorrel split created it (Manual, Algo:<name>, LLM:<name>).", Values::Text(clusters.iter().map(|&c| session.origin_label(c)).collect()), None),
        column("parent_unit_ids", "Unit ids this unit came from in Sorrel: the unit it was split from, or the units merged into it. A parent with no spikes left has no row in this table.", Values::Int(parents.0), Some(parents.1)),
        column("tags", "Sorrel tags: src:* is who last touched the unit, review:* asks for review, split/tuned mark structural edits.", Values::Text(tags.0), Some(tags.1)),
    ];

    let names: Vec<_> = clusters.iter().map(|&c| unit_name(provider, c)).collect();
    if names.iter().zip(&id).any(|(n, id)| *n != id.to_string()) {
        columns.push(column(
            "unit_name",
            "The sorter's unit id (SpikeInterface unit_ids) when it is not an integer.",
            Values::Text(names),
            None,
        ));
    }

    let qc = std::cell::OnceCell::new();
    let qc_rows =
        || qc.get_or_init(|| collect_qc_rows_with(session, Some(provider.channel_positions())));
    if let Some(stored) = stored_metrics.filter(|m| !m.is_empty()) {
        for name in stored.names() {
            if name == "id"
                || columns.iter().any(|c| {
                    c.name == *name
                        || (c.index.is_some() && name.strip_suffix("_index") == Some(&c.name))
                })
            {
                continue;
            }
            // Imported metrics describe the original trains. Keep them for
            // unchanged rows; recompute what we can for edited trains.
            let original = stored.get(name).unwrap_or_default();
            let count = qc_count(name);
            let values = clusters
                .iter()
                .map(|&c| {
                    if session.spike_times(c) == provider.spike_times(c) {
                        f64::from(original.get(c.idx()).copied().unwrap_or(f32::NAN))
                    } else {
                        let row = &qc_rows()[c.idx()];
                        count.map_or_else(|| qc_float(row, name), |count| f64::from(count(row)))
                    }
                })
                .collect();
            let doc = metric_docs().find(|(key, _)| *key == name).map_or(
                "Metric imported from the source Units table.",
                |(_, doc)| doc,
            );
            columns.push(column(
                name,
                format!("Sorrel QC metric. {doc}"),
                Values::Float(values),
                None,
            ));
        }
    } else {
        let rows = qc_rows();
        for (name, doc) in metric_docs() {
            let data = computed_qc_values(name, clusters.iter().map(|&c| &rows[c.idx()]));
            if !matches!(&data, Values::Float(values) if values.iter().all(|v| v.is_nan())) {
                columns.push(column(name, format!("Sorrel QC metric. {doc}"), data, None));
            }
        }
    }

    let p = provenance(session)?;
    let version = env!("CARGO_PKG_VERSION");
    let description = format!(
        "Units from {} spike sorting, curated in Sorrel {version}. Curation provenance: \
         journal_xxh3={}, head_sealed={}, edits on the applied path={} of {} in the history; \
         by actor: {}; by method: {}; pure_manual={}, machine_anchored={}.",
        session.sorter(),
        p.journal_xxh3,
        p.sealed,
        p.n_applied,
        p.n_nodes,
        counts(&p.by_actor),
        counts(&p.by_method),
        p.pure_manual,
        p.anchored,
    );
    Ok(Units {
        description,
        resolution,
        id,
        columns,
        generated_by: ["sorrel-ephys", version],
    })
}

fn qc_count(name: &str) -> Option<fn(&QcRow) -> u32> {
    match name {
        "n_spikes" => Some(|row| row.n_spikes),
        "isi_violations" => Some(|row| row.isi_violations),
        "duplicate_spikes" => Some(|row| row.duplicate_spikes),
        _ => None,
    }
}

fn qc_float(row: &QcRow, name: &str) -> f64 {
    f64::from(row.get(name).filter(|v| v.is_finite()).unwrap_or(f32::NAN))
}

fn computed_qc_values<'a>(name: &str, rows: impl Iterator<Item = &'a QcRow>) -> Values {
    if let Some(count) = qc_count(name) {
        Values::Int(rows.map(|row| i64::from(count(row))).collect())
    } else {
        Values::Float(rows.map(|row| qc_float(row, name)).collect())
    }
}

pub fn unit_name<P: DataProvider>(provider: &P, cluster: ClusterId) -> String {
    let id = provider.unit_id_json(cluster);
    unit_id_text(&id).unwrap_or_else(|| id.to_string())
}

fn ragged<T>(rows: impl Iterator<Item = impl IntoIterator<Item = T>>) -> (Vec<T>, Vec<u64>) {
    let mut data = Vec::new();
    let index = rows
        .map(|row| {
            data.extend(row);
            data.len() as u64
        })
        .collect();
    (data, index)
}

fn column(
    name: &str,
    description: impl Into<String>,
    data: Values,
    index: Option<Vec<u64>>,
) -> Column {
    Column {
        name: name.to_owned(),
        description: description.into(),
        data,
        index,
    }
}

fn metric_docs() -> impl Iterator<Item = (&'static str, &'static str)> {
    include_str!("nwb_metrics.tsv")
        .lines()
        .filter_map(|line| line.split_once('\t'))
}

fn counts(map: &BTreeMap<String, u32>) -> String {
    if map.is_empty() {
        return "none".to_owned();
    }
    map.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{synthetic::build_demo_sandbox, CurationCommand, PhyLabelOp};

    #[test]
    fn collects_units_from_a_memory_session_before_and_after_edits() -> Result<()> {
        let mut session = Session::in_memory(build_demo_sandbox());
        session.seed_amplitudes();
        session.seed_templates();
        session.seed_template_waveforms();
        let collect = |s: &Session<_>| collect_units(s, 30_000.0, 0.0, None);
        let before = collect(&session)?;
        assert_eq!(before.id, [14, 19, 27, 31]);
        assert!(matches!(&before.columns[1].data, Values::Text(v) if v == &["unsorted"; 4]));
        let before_offsets = before.columns[0].index.as_ref().unwrap();
        let root_digest = session.journal().digest()?;
        assert!(before.description.contains(&root_digest));

        session.dispatch(CurationCommand::Merge {
            sources: vec![ClusterId(1)],
            target: ClusterId(0),
        })?;
        session.dispatch(CurationCommand::Relabel {
            cluster: ClusterId(0),
            op: PhyLabelOp::SetGood,
        })?;
        let after = collect(&session)?;
        assert_eq!(after.id, [14, 27, 31]);
        assert!(
            matches!(&after.columns[1].data, Values::Text(v) if v == &["good", "unsorted", "unsorted"])
        );
        assert_eq!(
            after.columns[0].index.as_deref(),
            Some(&before_offsets[1..])
        );
        assert!(matches!(&after.columns[3].data, Values::Int(v) if v == &[19]));
        let digest = session.journal().digest()?;
        assert_ne!(digest, root_digest);
        assert!(after.description.contains(&digest));
        Ok(())
    }

    #[test]
    fn nwb_duplicate_spike_count_does_not_round_through_f32() {
        let row = crate::QcRow {
            duplicate_spikes: 16_777_217,
            ..Default::default()
        };
        let Values::Int(counts) = computed_qc_values("duplicate_spikes", std::iter::once(&row))
        else {
            panic!("duplicate_spikes must be an integer column");
        };
        assert_eq!(counts, [16_777_217]);
    }

    #[test]
    fn documents_all_qc_metrics() {
        assert_eq!(
            super::metric_docs()
                .map(|(name, _)| name)
                .collect::<Vec<_>>(),
            crate::QcRow::METRICS
        );
    }
}
