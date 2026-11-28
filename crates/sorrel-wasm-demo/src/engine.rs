use serde::Serialize;
use serde_json::{json, Value};
use sorrel_compute::{
    metrics::{
        auto_correlogram, ccg_baseline, cross_correlogram, isi_violation_rate, isi_violations,
    },
    quality::QualityBreakdown,
};
use sorrel_data::{
    describe_command,
    nwb_export::collect_units,
    preview::preview_merge,
    probe::compare_templates,
    synthetic::{build_demo_sandbox, InMemoryProvider},
    CurationCommand, PhyLabelOp, Session,
};
use sorrel_io::{nwb_units::Values, ClusterId, DataProvider, HasGeometry, SampleIndex};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, String>;
type Sandbox = Session<InMemoryProvider>;
const PRIMARY: ClusterId = ClusterId(0);
const LAG_MS: u64 = 25;
const BINS: usize = 100;
const REFRACTORY_MS: f32 = 1.5;

#[derive(Clone, Copy)]
enum Pair {
    Same,
    Decoy,
}

impl Pair {
    fn key(self) -> &'static str {
        match self {
            Self::Same => "same",
            Self::Decoy => "decoy",
        }
    }

    fn other(self) -> ClusterId {
        match self {
            Self::Same => ClusterId(1),
            Self::Decoy => ClusterId(2),
        }
    }

    fn alternate(self) -> Self {
        match self {
            Self::Same => Self::Decoy,
            Self::Decoy => Self::Same,
        }
    }
}

#[derive(Serialize, PartialEq)]
struct UnitRow {
    id: i64,
    label: String,
    spikes: u64,
    isi_per_second: Option<f64>,
    quality: Option<f64>,
    parents: Vec<i64>,
    tags: Vec<String>,
}

fn units(session: &Sandbox) -> Result<Vec<UnitRow>> {
    let payload = collect_units(
        session,
        f64::from(session.provider.sample_rate()),
        0.0,
        None,
    )
    .map_err(|e| e.to_string())?;
    let col = |name| payload.columns.iter().find(|c| c.name == name);
    let float = |name, i| match col(name).map(|c| &c.data) {
        Some(Values::Float(values)) => values.get(i).copied().filter(|v: &f64| v.is_finite()),
        _ => None,
    };
    let (Some(labels), Some(spikes), Some(parents), Some(tags)) = (
        col("quality"),
        col("spike_times"),
        col("parent_unit_ids"),
        col("tags"),
    ) else {
        return Err("NWB Units columns are missing".into());
    };
    let (
        Values::Text(labels),
        Some(spikes),
        Values::Int(parents),
        Some(parent_ends),
        Values::Text(tags),
        Some(tag_ends),
    ) = (
        &labels.data,
        &spikes.index,
        &parents.data,
        &parents.index,
        &tags.data,
        &tags.index,
    )
    else {
        return Err("NWB Units columns have unexpected types".into());
    };
    let bounds = |ends: &[u64], i: usize| {
        let start = i.checked_sub(1).map_or(0, |previous| ends[previous]);
        start as usize..ends[i] as usize
    };
    Ok(payload
        .id
        .iter()
        .enumerate()
        .map(|(i, &id)| UnitRow {
            id,
            label: labels[i].clone(),
            spikes: bounds(spikes, i).len() as u64,
            isi_per_second: float("isi_violation_ratio", i),
            quality: float("composite_quality", i),
            parents: parents[bounds(parent_ends, i)].to_vec(),
            tags: tags[bounds(tag_ends, i)].to_vec(),
        })
        .collect())
}

fn quality(q: QualityBreakdown) -> Value {
    json!({
        "composite": q.composite(), "contamination": q.raw_contamination,
        "contamination_score": q.contamination_score, "presence": q.presence_score,
        "coverage": q.coverage_score, "snr": q.snr_score, "completeness": q.completeness_score,
        "stability": q.stability_score, "isi_violations": q.raw_isi_violations,
        "spikes": q.n_spikes,
    })
}

fn isi(times: &[SampleIndex], samples: u64, rate: f32) -> Value {
    let count = isi_violations(times, samples);
    json!({
        "count": count,
        "per_second": isi_violation_rate(times, samples, rate),
        "fraction": (times.len() > 1).then(|| count as f64 / (times.len() - 1) as f64),
    })
}

/// The sandbox owns its real curation session and immutable root NWB preview.
pub struct DemoEngine {
    session: Sandbox,
    pair: Pair,
    before: Vec<UnitRow>,
    before_digest: String,
}

impl DemoEngine {
    pub fn new() -> Result<Self> {
        let mut session = Session::in_memory(build_demo_sandbox());
        session.seed_amplitudes();
        session.seed_templates();
        session.seed_template_waveforms();
        Ok(Self {
            before: units(&session)?,
            before_digest: session.journal().digest().map_err(|e| e.to_string())?,
            session,
            pair: Pair::Same,
        })
    }

    fn other_merged_unit(&self) -> Option<u32> {
        let other = self.pair.alternate().other();
        self.session
            .spike_times(other)
            .is_empty()
            .then(|| self.session.provider.unit_id(other))
    }

    fn pair_active(&self) -> bool {
        self.other_merged_unit().is_none()
            && [PRIMARY, self.pair.other()]
                .into_iter()
                .all(|c| !self.session.spike_times(c).is_empty())
    }

    fn decision_tag(&self) -> String {
        format!(
            "keep-separate:{}",
            self.session.provider.unit_id(self.pair.other())
        )
    }

    fn kept_separate(&self) -> bool {
        self.session.tags(PRIMARY).contains(&self.decision_tag())
    }

    pub fn act(&mut self, action: &str) -> Result<()> {
        let cmd = match action {
            "same" | "decoy" => {
                self.pair = if action == "same" {
                    Pair::Same
                } else {
                    Pair::Decoy
                };
                return Ok(());
            }
            "reset" => {
                *self = Self::new()?;
                return Ok(());
            }
            "root" => return self.checkout(None),
            "commit-merge" if self.pair_active() => CurationCommand::Merge {
                sources: vec![PRIMARY, self.pair.other()],
                target: PRIMARY,
            },
            "keep-separate" if self.pair_active() && !self.kept_separate() => {
                let mut tags = self.session.tags(PRIMARY).to_vec();
                tags.push(self.decision_tag());
                CurationCommand::Tag {
                    cluster: PRIMARY,
                    tags,
                }
            }
            "label-good" if self.can_label() => CurationCommand::Relabel {
                cluster: PRIMARY,
                op: PhyLabelOp::SetGood,
            },
            "undo" if self.session.history_len() > 0 => CurationCommand::Undo,
            "redo" if self.session.redo_len() > 0 => CurationCommand::Redo,
            _ => {
                if let Some(id) = action
                    .strip_prefix("checkout:")
                    .and_then(|id| id.parse().ok())
                {
                    return self.checkout(Some(id));
                }
                return Err(format!("Action unavailable: {action}"));
            }
        };
        self.session.dispatch(cmd).map_err(|e| e.to_string())
    }

    pub fn checkout(&mut self, node: Option<u64>) -> Result<()> {
        self.session.checkout(node).map_err(|e| e.to_string())
    }

    fn can_label(&self) -> bool {
        !self.session.spike_times(PRIMARY).is_empty()
            && self.session.label(PRIMARY) != Some(sorrel_io::PhyLabel::Good)
    }

    fn evidence(&self) -> Result<Value> {
        let s = &self.session;
        let [a, b] = [PRIMARY, self.pair.other()];
        let rate = s.provider.sample_rate();
        let (_, ns, nc) = s.template_shape();
        let template = |cluster| {
            s.primary_template(cluster)
                .and_then(|id| s.template_waveform(id))
                .ok_or_else(|| "Candidate template unavailable".to_owned())
        };
        let (wa, wb) = (template(a)?, template(b)?);
        let compare = compare_templates(wa, wb, ns, nc, Some(s.provider.channel_positions()), rate)
            .ok_or_else(|| "Candidate templates cannot be compared".to_owned())?;
        let (ka, kb) = compare.peak_ch;
        let trace = |waveform: &[f32], k| {
            waveform
                .chunks_exact(nc)
                .map(|row| row[k])
                .collect::<Vec<f32>>()
        };

        let (ta, tb) = (s.spike_times(a), s.spike_times(b));
        let lag = (f64::from(rate) * LAG_MS as f64 / 1000.0).round() as u64;
        let refractory = (rate * REFRACTORY_MS / 1000.0).round() as u64;
        let ccg = cross_correlogram(ta, tb, lag, BINS);
        let duration = s.provider.session_span().duration_seconds(rate);
        let baseline = ccg_baseline(ta.len(), tb.len(), 0.0005, duration.into());
        // With half-millisecond bins, the shaded half-open interval contains six bins.
        let refractory_pairs: u32 = ccg[BINS / 2 - 3..BINS / 2 + 3].iter().sum();
        let mut combined = [ta, tb].concat();
        combined.sort_unstable();
        let preview = preview_merge(s, &[a, b], a);
        Ok(json!({
            "waves": [trace(wa, ka), trace(wb, kb)], "peak_channels": [ka, kb],
            "duration_ms": (ns - 1) as f32 * 1000.0 / rate,
            "half_width_ms": compare.half_width_ms,
            "distance_um": compare.dist_um, "cosine": compare.cosine,
            "ccg": ccg, "acgs": [auto_correlogram(ta, lag, BINS), auto_correlogram(tb, lag, BINS)],
            "lag_ms": LAG_MS, "refractory_ms": REFRACTORY_MS,
            "ccg_baseline": baseline, "refractory_pairs": refractory_pairs,
            "isi": [isi(ta, refractory, rate), isi(tb, refractory, rate)],
            "merged_isi": isi(&combined, refractory, rate), "combined_spikes": combined.len(),
            "pre": quality(preview.pre), "post": quality(preview.post),
            "composite_delta": preview.composite_delta(), "contamination_delta": preview.contamination_delta(),
            "warning": preview.warns(),
        }))
    }

    fn history(&self) -> Vec<Value> {
        let s = &self.session;
        let count = s.n_nodes() as u64;
        let mut children = BTreeMap::new();
        for id in 0..count {
            if let Some((parent, ..)) = s.node(id) {
                *children.entry(parent).or_insert(0usize) += 1;
            }
        }
        let mut depths = BTreeMap::new();
        let mut nodes = Vec::with_capacity(s.n_nodes());
        let mut active = std::collections::BTreeSet::new();
        let mut cursor = s.head();
        while let Some(id) = cursor {
            active.insert(id);
            cursor = s.node(id).and_then(|(parent, ..)| parent);
        }
        for id in 0..count {
            let Some((parent, _, _, cmd)) = s.node(id) else {
                continue;
            };
            let hash = s.node_key(id).unwrap_or_default();
            let depth = parent.map_or(0, |p| depths[&p] + 1);
            depths.insert(id, depth);
            let unit = |c| s.provider.unit_id(c);
            let summary = match cmd {
                CurationCommand::Merge { sources, target } => format!(
                    "Merge units {} into {}",
                    sources
                        .iter()
                        .map(|&c| unit(c).to_string())
                        .collect::<Vec<_>>()
                        .join(" + "),
                    unit(*target)
                ),
                CurationCommand::Relabel {
                    cluster,
                    op: PhyLabelOp::SetGood,
                } => format!("Label unit {} good", unit(*cluster)),
                CurationCommand::Tag { cluster, tags } => tags
                    .iter()
                    .rev()
                    .find_map(|t| t.strip_prefix("keep-separate:"))
                    .map_or_else(
                        || describe_command(cmd),
                        |other| format!("Keep units {} + {other} separate", unit(*cluster)),
                    ),
                _ => describe_command(cmd),
            };
            nodes.push(json!({
                "id": id, "parent": parent, "hash": &format!("{hash:016x}")[..8],
                "summary": summary, "depth": depth, "head": s.head() == Some(id),
                "active": active.contains(&id), "branch": children[&parent] > 1,
            }));
        }
        nodes
    }

    pub fn snapshot(&self) -> Result<Value> {
        let s = &self.session;
        let after = units(s)?;
        let after_digest = s.journal().digest().map_err(|e| e.to_string())?;
        let rows: Vec<_> = self
            .before
            .iter()
            .map(|before| {
                let live = after.iter().find(|r| r.id == before.id);
                let target = after.iter().find(|r| r.parents.contains(&before.id));
                let status = match live {
                    None if target.is_some() => "merged_into",
                    None => "removed",
                    Some(now) if now == before => "unchanged",
                    Some(now) if now.label != before.label => "relabeled",
                    Some(_) => "updated",
                };
                json!({"before": before, "after": live, "status": status,
                "merged_into": target.filter(|_| live.is_none()).map(|r| r.id)})
            })
            .collect();
        let blocked_by = self.other_merged_unit();
        let current_merged = s.spike_times(self.pair.other()).is_empty();
        let can_merge = self.pair_active();
        let kept = self.kept_separate();
        let [a, b] = [
            s.provider.unit_id(PRIMARY),
            s.provider.unit_id(self.pair.other()),
        ];
        let feedback = match (blocked_by, current_merged, kept, self.pair) {
            (Some(other), _, _, Pair::Same) => Some((
                "incorrect",
                format!(
                    "Unit {a} already contains unit {other}. Undo or check out an earlier entry before evaluating units {a} and {b}."
                ),
            )),
            (Some(other), _, _, Pair::Decoy) => Some((
                "info",
                format!(
                    "Unit {a} already contains unit {other}. Undo or check out an earlier entry before evaluating units {a} and {b}."
                ),
            )),
            (None, true, _, Pair::Same) => Some((
                "correct",
                "Correct: units 14 and 19 are fragments of the same simulated neuron.".into(),
            )),
            (None, true, _, Pair::Decoy) => Some((
                "incorrect",
                "Units 14 and 27 came from different simulated neurons. Undo and try keeping them separate.".into(),
            )),
            (None, false, true, Pair::Same) => Some((
                "incorrect",
                "Units 14 and 19 came from the same simulated neuron. Check the waveform overlap and the refractory trough.".into(),
            )),
            (None, false, true, Pair::Decoy) => Some((
                "correct",
                "Correct: units 14 and 27 came from different simulated neurons.".into(),
            )),
            _ => None,
        };
        Ok(json!({
            "pair": self.pair.key(), "candidate_ids": [a, b],
            "blocked_by": blocked_by,
            "preview": if can_merge { Some(self.evidence()?) } else { None },
            "feedback": feedback.map(|(kind, text)| json!({"kind": kind, "text": text})),
            "can_merge": can_merge, "can_keep": can_merge && !kept, "can_label": self.can_label(),
            "can_undo": s.history_len() > 0, "can_redo": s.redo_len() > 0,
            "head": s.head(), "history": self.history(),
            "nwb": {"before_digest": self.before_digest, "after_digest": after_digest, "rows": rows},
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn num(value: &Value) -> f64 {
        value.as_f64().unwrap()
    }

    #[test]
    fn candidate_evidence_discriminates_true_fragments_and_decoy() {
        let mut demo = DemoEngine::new().unwrap();
        let initial = demo.snapshot().unwrap();
        let same = &initial["preview"];
        assert_eq!(initial["candidate_ids"], json!([14, 19]));
        assert!(num(&same["cosine"]) > 0.90);
        assert!(num(&same["merged_isi"]["fraction"]) < 0.01);
        assert_eq!(same["refractory_pairs"], 0);
        assert_eq!(same["ccg"].as_array().unwrap().len(), 100);
        assert_eq!(same["acgs"][1].as_array().unwrap().len(), 100);
        assert!(num(&same["ccg_baseline"]) > 0.0);
        assert!(initial["feedback"].is_null());

        demo.act("decoy").unwrap();
        let opposite = demo.snapshot().unwrap();
        let decoy = &opposite["preview"];
        assert_eq!(opposite["candidate_ids"], json!([14, 27]));
        assert!(num(&decoy["cosine"]) < 0.55);
        assert!(num(&decoy["distance_um"]) > 60.0);
        assert!(num(&decoy["merged_isi"]["fraction"]) > 0.01);
        assert!(num(&decoy["refractory_pairs"]) >= 3.0 * num(&decoy["ccg_baseline"]));
        assert!(num(&decoy["merged_isi"]["per_second"]) > num(&same["merged_isi"]["per_second"]));
    }

    #[test]
    fn merge_preview_matches_committed_units_and_root_is_immutable() {
        let mut demo = DemoEngine::new().unwrap();
        let initial = demo.snapshot().unwrap();
        let pre = &initial["preview"];
        let original_rows = initial["nwb"]["rows"].as_array().unwrap();
        assert_eq!(original_rows.len(), 4);
        for row in original_rows {
            assert_eq!(row["status"], "unchanged");
        }
        assert_eq!(
            initial["nwb"]["before_digest"],
            initial["nwb"]["after_digest"]
        );
        assert_eq!(pre["combined_spikes"], pre["post"]["spikes"]);
        assert!(num(&pre["post"]["composite"]).is_finite());
        demo.act("commit-merge").unwrap();
        assert!(demo.act("commit-merge").is_err());
        let merged = demo.snapshot().unwrap();
        assert!(merged["preview"].is_null());
        assert_eq!(merged["feedback"]["kind"], "correct");
        assert_eq!(merged["can_merge"], false);
        let rows = &merged["nwb"]["rows"];
        assert_eq!(rows[0]["status"], "updated");
        assert_eq!(rows[1]["status"], "merged_into");
        assert_eq!(rows[1]["merged_into"], 14);
        assert_eq!(rows[0]["after"]["spikes"], pre["combined_spikes"]);
        assert!((num(&rows[0]["after"]["quality"]) - num(&pre["post"]["composite"])).abs() < 1e-6);
        assert!(
            (num(&rows[0]["after"]["isi_per_second"]) - num(&pre["merged_isi"]["per_second"]))
                .abs()
                < 1e-6
        );
        assert_eq!(rows[0]["before"], original_rows[0]["before"]);
        assert!(rows[1]["after"].is_null());
        assert_ne!(
            merged["nwb"]["before_digest"],
            merged["nwb"]["after_digest"]
        );

        demo.act("label-good").unwrap();
        let labeled = demo.snapshot().unwrap();
        assert_eq!(labeled["nwb"]["rows"][0]["status"], "relabeled");
        assert_eq!(labeled["nwb"]["rows"][0]["after"]["label"], "good");
        assert_eq!(labeled["can_label"], false);
        assert_ne!(
            labeled["nwb"]["after_digest"],
            merged["nwb"]["after_digest"]
        );
        demo.act("undo").unwrap();
        assert_eq!(
            demo.snapshot().unwrap()["nwb"]["rows"],
            merged["nwb"]["rows"]
        );
        demo.act("redo").unwrap();
        assert_eq!(
            demo.snapshot().unwrap()["nwb"]["rows"],
            labeled["nwb"]["rows"]
        );
    }

    #[test]
    fn alternate_decision_is_a_sibling_and_checkout_restores_feedback() {
        let mut demo = DemoEngine::new().unwrap();
        demo.act("decoy").unwrap();
        demo.act("commit-merge").unwrap();
        let merge = demo.snapshot().unwrap();
        let merge_id = merge["head"].as_u64().unwrap();
        assert_eq!(merge["feedback"]["kind"], "incorrect");
        demo.act("undo").unwrap();
        assert_eq!(demo.snapshot().unwrap()["can_redo"], true);
        demo.act("keep-separate").unwrap();
        let kept = demo.snapshot().unwrap();
        let keep_id = kept["head"].as_u64().unwrap();
        assert_ne!(merge_id, keep_id);
        assert_eq!(kept["feedback"]["kind"], "correct");
        assert_eq!(kept["can_redo"], false);
        assert_eq!(kept["nwb"]["rows"][0]["status"], "updated");
        assert!(kept["nwb"]["rows"][2]["after"].is_object());
        let history = kept["history"].as_array().unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0]["hash"], merge["history"][0]["hash"]);
        assert_ne!(history[0]["hash"], history[1]["hash"]);
        for node in history {
            assert!(node["parent"].is_null());
            assert_eq!(node["branch"], true);
        }
        assert_eq!(history[0]["head"], false);
        assert_eq!(history[1]["head"], true);

        demo.checkout(Some(merge_id)).unwrap();
        assert_eq!(demo.snapshot().unwrap()["feedback"], merge["feedback"]);
        demo.act(&format!("checkout:{keep_id}")).unwrap();
        assert_eq!(demo.snapshot().unwrap()["feedback"], kept["feedback"]);
        demo.checkout(None).unwrap();
        let root = demo.snapshot().unwrap();
        assert_eq!(root["history"].as_array().unwrap().len(), 2);
        assert!(root["preview"].is_object());
        assert!(root["feedback"].is_null());
        assert_eq!(root["nwb"]["rows"][2]["status"], "unchanged");
        assert!(demo.act("checkout:999").is_err());
        demo.act("reset").unwrap();
        assert_eq!(
            demo.snapshot().unwrap(),
            DemoEngine::new().unwrap().snapshot().unwrap()
        );
    }

    #[test]
    fn mixed_lineage_blocks_second_pair_decision() {
        let mut demo = DemoEngine::new().unwrap();
        demo.act("decoy").unwrap();
        demo.act("commit-merge").unwrap();
        demo.act("same").unwrap();
        let blocked = demo.snapshot().unwrap();
        assert_eq!(blocked["blocked_by"], 27);
        assert_eq!(blocked["can_merge"], false);
        assert_eq!(blocked["can_keep"], false);
        assert!(blocked["preview"].is_null());
        assert_eq!(blocked["feedback"]["kind"], "incorrect");
        assert!(demo.act("commit-merge").is_err());
        assert!(demo.act("keep-separate").is_err());

        demo.act("undo").unwrap();
        demo.act("commit-merge").unwrap();
        demo.act("decoy").unwrap();
        let blocked_decoy = demo.snapshot().unwrap();
        assert_eq!(blocked_decoy["blocked_by"], 19);
        assert_eq!(blocked_decoy["can_merge"], false);
        assert_eq!(blocked_decoy["can_keep"], false);
        assert!(blocked_decoy["preview"].is_null());
        assert_eq!(blocked_decoy["feedback"]["kind"], "info");
        assert!(demo.act("commit-merge").is_err());
    }
}
