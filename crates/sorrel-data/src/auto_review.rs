//! Read-only inspection of the replayed session and the `sorrel auto` sidecars.

use crate::qc_export::{collect_qc_rows_read_only, QcRow};
use crate::rules::label_op;
use crate::session::{TAG_SPLIT, TAG_TUNED};
use crate::{Actor, CurationCommand, Session, UnitOrigin};
use serde_json::Value;
use sorrel_io::{ClusterId, DataProvider, PhyLabel};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::path::Path;

pub use crate::report::{format_metric, shape_summary, KPIS};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoRunMetadata {
    pub spikeinterface: Option<String>,
    pub amplitudes_in_uv: Option<bool>,
    pub geometry_ok: Option<bool>,
    pub prompt_rev: Option<String>,
    pub redundant_ids: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LlmUnitVerdict {
    pub label: String,
    pub confidence: Option<f64>,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LlmMergeVerdict {
    pub merge: bool,
    pub confidence: Option<f64>,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnitAutoEvidence {
    pub members: Vec<u64>,
    pub bombcell: Option<String>,
    pub bombcell_details: Vec<(String, String)>,
    pub unitrefine: Option<String>,
    pub unitrefine_probability: Option<f64>,
    pub llm: Option<LlmUnitVerdict>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MergeAutoEvidence {
    pub units: Vec<u64>,
    pub verdict: Option<LlmMergeVerdict>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvidenceFreshness {
    Matched,
    SessionModified {
        reasons: Vec<String>,
    },
    /// Coverage among final clusters for which the pipeline writes unit evidence.
    /// Redundant units are intentionally classified as noise without a unit record.
    Partial {
        matched_units: usize,
        total_units: usize,
    },
    /// No readable evidence document, regardless of the current session state.
    Missing,
}

#[derive(Clone, Debug)]
pub struct MergedClusterSummary {
    pub cluster_id: u32,
    pub lineage: Vec<String>,
    /// The final constituents exactly match an accepted group in `curation.json`.
    pub accepted_by_auto: bool,
    pub presets: Vec<String>,
    pub consensus: bool,
    pub merge_evidence: Vec<MergeAutoEvidence>,
}

#[derive(Clone, Debug)]
pub struct ClusterReviewItem {
    pub cluster_id: u32,
    pub label: &'static str,
    pub origin: String,
    pub lineage: Vec<String>,
    pub tags: Vec<String>,
    pub review_tags: Vec<String>,
    pub note: Option<String>,
    pub is_merged: bool,
    pub is_redundant: bool,
    pub qc: QcRow,
    pub shape_summary: String,
    pub evidence: Option<UnitAutoEvidence>,
    /// Proposals involving any of the cluster's original units, including vetoes.
    pub merge_evidence: Vec<MergeAutoEvidence>,
    pub decision_summary: Option<String>,
}

#[derive(Clone, Debug)]
pub struct AutoCurationResult {
    pub sample_rate_hz: f32,
    pub duration_s: f32,
    pub sorter_name: Option<String>,
    pub total_clusters: usize,
    pub label_counts: Vec<(&'static str, usize)>,
    pub review_count: usize,
    pub merged_count: usize,
    pub redundant_count: usize,
    pub freshness: EvidenceFreshness,
    pub run_metadata: Option<AutoRunMetadata>,
    pub merges: Vec<MergedClusterSummary>,
    pub clusters: Vec<ClusterReviewItem>,
}

#[derive(Default)]
struct Evidence {
    metadata: AutoRunMetadata,
    by_members: BTreeMap<Vec<u64>, UnitAutoEvidence>,
    duplicate_members: BTreeSet<Vec<u64>>,
    by_original_id: BTreeMap<u64, UnitAutoEvidence>,
    duplicate_original_ids: BTreeSet<u64>,
    merges: Vec<MergeAutoEvidence>,
    merge_indices: BTreeMap<u64, Vec<usize>>,
}

/// Same confidence cutoffs `sorrel_auto.py` uses for UnitRefine tiers and LLM vetoes/uncertainty.
const LOW_CONF: f64 = 0.60;
const HIGH_CONF: f64 = 0.85;
const LLM_UNSURE: f64 = 0.70;

impl Evidence {
    fn read(path: &Path) -> Option<Self> {
        let doc: Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        let doc = doc.as_object()?;
        let llm_header = doc.get("llm_header").and_then(Value::as_str);
        let mut out = Self {
            metadata: AutoRunMetadata {
                spikeinterface: doc.get("spikeinterface").and_then(text),
                amplitudes_in_uv: doc.get("amplitudes_in_uv").and_then(Value::as_bool),
                geometry_ok: doc.get("geometry_ok").and_then(Value::as_bool),
                prompt_rev: doc.get("prompt_rev").and_then(text),
                redundant_ids: doc.get("redundant").and_then(ids).unwrap_or_default(),
            },
            ..Self::default()
        };
        for (key, unit) in doc
            .get("units")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            let Some(unit) = unit.as_object() else {
                continue;
            };
            let members = match unit.get("members") {
                Some(m) => match ids(m) {
                    Some(m) if !m.is_empty() => m,
                    _ => continue, // A malformed explicit set must never fall back to the key.
                },
                None => Vec::new(),
            };
            let bc = unit.get("bombcell");
            let details = bc.and_then(Value::as_object);
            let record = UnitAutoEvidence {
                members: members.clone(),
                bombcell: bc.and_then(text).or_else(|| {
                    let details = details?;
                    details
                        .get("label")
                        .or_else(|| details.get("bombcell_label"))
                        .and_then(text)
                }),
                bombcell_details: details
                    .into_iter()
                    .flatten()
                    .filter(|(k, _)| {
                        let k = k.to_ascii_lowercase();
                        !matches!(k.as_str(), "label" | "bombcell_label")
                            && !["llm", "prompt", "header", "input", "path"]
                                .iter()
                                .any(|s| k.contains(s))
                    })
                    .filter_map(|(k, v)| {
                        let value = match v {
                            Value::Bool(_) | Value::Number(_) => v.to_string(),
                            _ => text(v)?,
                        };
                        Some((safe_text(k), value))
                    })
                    .collect(),
                unitrefine: unit.get("unitrefine").and_then(text),
                unitrefine_probability: unit.get("unitrefine_probability").and_then(Value::as_f64),
                llm: unit.get("llm").and_then(|v| {
                    let prompts = [llm_header, unit.get("llm_input").and_then(Value::as_str)];
                    Some(LlmUnitVerdict {
                        label: text(&v["label"])?,
                        confidence: v["confidence"].as_f64(),
                        reasons: filter_reasons(&v["reasons"], &prompts),
                    })
                }),
            };
            if record.bombcell.is_none()
                && record.bombcell_details.is_empty()
                && record.unitrefine.is_none()
                && record.unitrefine_probability.is_none()
                && record.llm.is_none()
            {
                continue;
            }
            if members.is_empty() {
                if let Ok(id) = key.parse() {
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        out.by_original_id.entry(id)
                    {
                        e.insert(record);
                    } else {
                        out.duplicate_original_ids.insert(id);
                    }
                }
            } else {
                match out.by_members.entry(members) {
                    std::collections::btree_map::Entry::Vacant(e) => {
                        e.insert(record);
                    }
                    std::collections::btree_map::Entry::Occupied(e) => {
                        out.duplicate_members.insert(e.key().clone());
                    }
                }
            }
        }
        for merge in doc
            .get("merges")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(units) = ids(&merge["units"]).filter(|u| u.len() > 1) else {
                continue;
            };
            for &id in &units {
                out.merge_indices
                    .entry(id)
                    .or_default()
                    .push(out.merges.len());
            }
            let v = &merge["verdict"];
            let prompts = [llm_header, merge.get("llm_input").and_then(Value::as_str)];
            out.merges.push(MergeAutoEvidence {
                units,
                verdict: v["merge"].as_bool().map(|merge| LlmMergeVerdict {
                    merge,
                    confidence: v["confidence"].as_f64(),
                    reasons: filter_reasons(&v["reasons"], &prompts),
                }),
            });
        }
        Some(out)
    }

    fn has_duplicate_unit(&self, lineage: &[u64], original: bool) -> bool {
        if self.duplicate_members.contains(lineage) {
            return true;
        }
        let &[id] = lineage else { return false };
        original
            && (self.duplicate_original_ids.contains(&id)
                || (self.by_members.contains_key(lineage) && self.by_original_id.contains_key(&id)))
    }

    fn unit(&self, lineage: &[u64], original: bool) -> Option<UnitAutoEvidence> {
        if self.has_duplicate_unit(lineage, original) {
            return None;
        }
        self.by_members.get(lineage).cloned().or_else(|| {
            let &[id] = lineage else { return None };
            let mut record = original
                .then(|| self.by_original_id.get(&id))
                .flatten()?
                .clone();
            record.members.push(id);
            Some(record)
        })
    }

    fn proposals(&self, lineage: &[u64]) -> Vec<MergeAutoEvidence> {
        lineage
            .iter()
            .filter_map(|id| self.merge_indices.get(id))
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|i| self.merges[i].clone())
            .collect()
    }
}

fn numeric_id(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str()?.trim().parse().ok())
}

fn ids(v: &Value) -> Option<Vec<u64>> {
    let mut ids = v
        .as_array()?
        .iter()
        .map(numeric_id)
        .collect::<Option<Vec<_>>>()?;
    ids.sort_unstable();
    ids.dedup();
    Some(ids)
}

fn text(v: &Value) -> Option<String> {
    v.as_str().map(safe_text)
}

/// Free text can cite local files. Redact the whole field if it contains a
/// filesystem path so quoted paths with spaces cannot leak a suffix, while
/// keeping scientific ratios and units (`spikes/s`, `peak/trough`, `µV/ms`).
pub fn contains_host_path(s: &str) -> bool {
    if s.contains('\\') {
        return true;
    }
    s.split(|c: char| c.is_whitespace() || "'\"`([{<=>,:;".contains(c))
        .any(token_looks_like_path)
}

fn token_looks_like_path(raw: &str) -> bool {
    let token = raw.trim_end_matches(['.', ')', ']', '}', '>', ',', ';', '!', '?']);
    if token.len() <= 1 {
        return false;
    }
    // Absolute, home, dot-relative, or file URI paths (after splitting on `:`,
    // `C:/...` becomes `/...` and `file:///...` becomes `///...`).
    if token.starts_with('/')
        || token.starts_with("~/")
        || token.starts_with("./")
        || token.starts_with("../")
    {
        return true;
    }
    let Some((head, tail)) = token.split_once('/') else {
        return false;
    };
    if head.is_empty() || tail.is_empty() {
        return false;
    }
    // Multi-segment slash path like `data/session/ks4` (not a simple `a/b` ratio).
    if tail.contains('/') {
        return true;
    }
    // Relative path with a filename extension like `recordings/private.npy`,
    // excluding numeric ratios such as `1/2.5` or `0.5/1.2`.
    let head_is_num = head
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'+' | b'-'));
    if head_is_num {
        return false;
    }
    if let Some((stem, ext)) = tail.rsplit_once('.') {
        let stem_ok = !stem.is_empty()
            && stem
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
        let ext_ok = (1..=8).contains(&ext.len())
            && ext.bytes().all(|b| b.is_ascii_alphanumeric())
            && ext.bytes().any(|b| b.is_ascii_alphabetic());
        if stem_ok && ext_ok {
            return true;
        }
    }
    false
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn echoes_prompt(reason: &str, prompts: &[Option<&str>]) -> bool {
    let norm_reason = collapse_ws(reason);
    if norm_reason.is_empty() {
        return true;
    }
    prompts
        .iter()
        .flatten()
        .map(|prompt| collapse_ws(prompt))
        .filter(|prompt| !prompt.is_empty())
        .any(|prompt| {
            norm_reason == prompt
                || norm_reason.contains(&prompt)
                || (norm_reason.len() >= 12 && prompt.contains(&norm_reason))
        })
}

fn filter_reasons(value: &Value, prompts: &[Option<&str>]) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| {
            let raw = v.as_str()?.trim();
            if echoes_prompt(raw, prompts) {
                return None;
            }
            Some(safe_text(raw))
        })
        .collect()
}

fn safe_text(s: &str) -> String {
    if contains_host_path(s) {
        "[path redacted]".into()
    } else {
        s.to_owned()
    }
}

fn id_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(an), Ok(bn)) => an.cmp(&bn).then_with(|| a.cmp(b)),
        (Ok(_), Err(_)) => std::cmp::Ordering::Less,
        (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
        (Err(_), Err(_)) => a.cmp(b),
    }
}

#[derive(Default)]
struct ExpectedCuration {
    labels: BTreeMap<ClusterId, (Option<PhyLabel>, Vec<String>)>,
    merges: Vec<Vec<ClusterId>>,
    member_group: BTreeMap<ClusterId, usize>,
    unknown_labels: Vec<String>,
    missing_roster: bool,
    roster_mismatch: bool,
}

fn redact_id(id: &str) -> String {
    if id.contains(['/', '\\']) || contains_host_path(id) {
        "[path redacted]".into()
    } else {
        id.to_owned()
    }
}

impl ExpectedCuration {
    fn read<P: DataProvider>(path: &Path, session: &Session<P>) -> Option<Self> {
        let raw_bytes = std::fs::read(path).ok()?;
        let raw_json: Value = serde_json::from_slice(&raw_bytes).ok()?;
        let doc =
            sorrel_io::curation_json::parse_curation_value(&raw_json, "curation.json").ok()?;
        let resolver = crate::curation_json::UnitIdResolver::new(&session.provider);
        let mut out = Self::default();
        let mut declared_slots = Option::<BTreeSet<ClusterId>>::None;
        if let Some(unit_ids) = raw_json.get("unit_ids") {
            let Some(entries) = unit_ids.as_array() else {
                out.unknown_labels.push("<invalid unit_ids>".into());
                return Some(out);
            };
            let mut set = BTreeSet::new();
            for entry in entries {
                match sorrel_io::curation_json::unit_id_text(entry) {
                    Some(uid) => match resolver.resolve(&uid) {
                        Some(slot) => {
                            set.insert(slot);
                        }
                        None => out.unknown_labels.push(redact_id(&uid)),
                    },
                    None => out.unknown_labels.push("<invalid unit_id>".into()),
                }
            }
            declared_slots = Some(set);
        } else {
            out.missing_roster = true;
        }
        for (id, label, tags) in doc.labels {
            let Some(slot) = resolver.resolve(&id) else {
                out.unknown_labels.push(redact_id(&id));
                continue;
            };
            if declared_slots
                .as_ref()
                .is_some_and(|set| !set.contains(&slot))
            {
                out.roster_mismatch = true;
            }
            out.labels.insert(slot, (label, tags));
        }
        out.unknown_labels.sort_by(|a, b| id_cmp(a, b));
        out.unknown_labels.dedup();
        for group in doc.merges {
            let mut slots = group
                .iter()
                .map(|id| resolver.resolve(id))
                .collect::<Option<Vec<_>>>()?;
            slots.sort_unstable();
            slots.dedup();
            if slots.len() < 2 {
                return None;
            }
            for &slot in &slots {
                if out.member_group.insert(slot, out.merges.len()).is_some() {
                    return None;
                }
            }
            out.merges.push(slots);
        }
        Some(out)
    }

    fn group(&self, slot: ClusterId) -> Option<&[ClusterId]> {
        self.member_group
            .get(&slot)
            .map(|&i| self.merges[i].as_slice())
    }

    fn accepts(&self, slots: &[ClusterId]) -> bool {
        slots.first().and_then(|&slot| self.group(slot)) == Some(slots)
    }
}

fn source_unit_id<P: DataProvider>(session: &Session<P>, c: ClusterId) -> String {
    match session.provider.unit_id_json(c) {
        Value::String(s) => safe_text(&s),
        Value::Number(n) => n.to_string(),
        _ => session.provider.unit_id(c).to_string(),
    }
}

fn numeric_unit_id<P: DataProvider>(session: &Session<P>, c: ClusterId) -> Option<u64> {
    numeric_id(&session.provider.unit_id_json(c))
}

fn numeric_id_counts<P: DataProvider>(session: &Session<P>) -> BTreeMap<u64, usize> {
    let mut counts = BTreeMap::new();
    for raw in 0..session.provider.n_clusters() {
        let c = ClusterId(raw);
        if session.provider.spike_times(c).is_empty() {
            continue;
        }
        if let Some(n) = numeric_unit_id(session, c) {
            *counts.entry(n).or_insert(0) += 1;
        }
    }
    counts
}

fn unambiguous_numeric_id<P: DataProvider>(
    session: &Session<P>,
    c: ClusterId,
    counts: &BTreeMap<u64, usize>,
) -> Option<u64> {
    let n = numeric_unit_id(session, c)?;
    (counts.get(&n).copied() == Some(1)).then_some(n)
}

/// Parents are cluster slots, not unit IDs. Merge targets retain their own
/// original spikes; emptied intermediate targets still lead to their parents.
fn ancestors<P: DataProvider>(session: &Session<P>, c: ClusterId) -> BTreeSet<ClusterId> {
    let mut todo = vec![c];
    let mut visited = BTreeSet::new();
    let mut originals = BTreeSet::new();
    while let Some(c) = todo.pop() {
        if visited.insert(c) {
            if c.0 < session.provider.n_clusters() && !session.provider.spike_times(c).is_empty() {
                originals.insert(c);
            }
            todo.extend(session.parents(c));
        }
    }
    originals
}

/// Splits and reused slots make the parent graph an overestimate. Resolve
/// ambiguous lineage against the original spikes, using the index's stable
/// time/cluster ordering (rescued spikes follow originals at equal times).
fn spike_ancestry<P: DataProvider>(session: &Session<P>) -> Vec<BTreeMap<ClusterId, usize>> {
    let mut originals: Vec<_> = (0..session.provider.n_clusters())
        .map(|id| session.provider.spike_times(ClusterId(id)).iter())
        .collect();
    let mut next: BinaryHeap<_> = originals
        .iter_mut()
        .enumerate()
        .filter_map(|(i, times)| Some(Reverse((*times.next()?, ClusterId(i as u32)))))
        .collect();
    let mut counts = vec![BTreeMap::new(); session.n_clusters() as usize];
    let index = session.cluster_index();
    for (&time, &target) in index.all_spike_times().iter().zip(index.spike_clusters()) {
        if let Some(&Reverse((t, source))) = next.peek() {
            if t == time {
                *counts[target.idx()].entry(source).or_default() += 1;
                next.pop();
                if let Some(&t) = originals[source.idx()].next() {
                    next.push(Reverse((t, source)));
                }
            }
        }
    }
    counts
}

fn children(command: &CurationCommand) -> &[CurationCommand] {
    match command {
        CurationCommand::Batch { children } => children,
        command => std::slice::from_ref(command),
    }
}

fn edited_source(tag: &str) -> bool {
    matches!(tag, "src:human" | "src:agent" | "src:mcp")
}

fn comparable_tags(tags: &[String]) -> BTreeSet<&str> {
    tags.iter()
        .map(String::as_str)
        .filter(|t| {
            !matches!(
                *t,
                "review:split"
                    | "src:sorrel"
                    | TAG_TUNED
                    | TAG_SPLIT
                    | sorrel_io::kilosort::TAG_EXTERNAL
            )
        })
        .collect()
}

/// The auto CLI uses an ordinary Human batch. Recognize it by its shape
/// and provenance rather than attributing all Human records to manual edits.
fn import_batch<P: DataProvider>(
    session: &Session<P>,
    command: &CurationCommand,
    expected: Option<&ExpectedCuration>,
    evidence: &Evidence,
    num_counts: &BTreeMap<u64, usize>,
) -> bool {
    let CurationCommand::Batch { children } = command else {
        return false;
    };
    let mut has_auto_provenance = false;
    for cmd in children {
        match cmd {
            CurationCommand::Tag { cluster, tags } => {
                let wanted = expected.and_then(|e| e.labels.get(cluster));
                if tags.iter().any(|t| edited_source(t))
                    || wanted
                        .is_some_and(|(_, want)| comparable_tags(want) != comparable_tags(tags))
                {
                    return false;
                }
                has_auto_provenance |= tags.iter().any(|t| {
                    matches!(
                        t.as_str(),
                        "src:bombcell" | "src:unitrefine" | "src:llm" | "src:spikeinterface"
                    )
                });
            }
            CurationCommand::Relabel { cluster, op } => {
                if let Some(expected) = expected {
                    if expected
                        .labels
                        .get(cluster)
                        .and_then(|(label, _)| label.as_ref())
                        .and_then(|label| label_op(label.as_str()).ok())
                        != Some(*op)
                    {
                        return false;
                    }
                }
            }
            CurationCommand::Merge { sources, target } => {
                let mut group: Vec<_> = sources.iter().chain([target]).copied().collect();
                group.sort_unstable();
                group.dedup();
                let accepted = match expected {
                    Some(e) => e.accepts(&group),
                    None => group
                        .iter()
                        .map(|&c| unambiguous_numeric_id(session, c, num_counts))
                        .collect::<Option<Vec<_>>>()
                        .is_some_and(|mut nums| {
                            nums.sort_unstable();
                            nums.dedup();
                            evidence.by_members.contains_key(&nums)
                        }),
                };
                if !accepted {
                    return false;
                }
                has_auto_provenance = true;
            }
            _ => return false,
        }
    }
    has_auto_provenance
}

fn later_edits<P: DataProvider>(
    session: &Session<P>,
    expected: Option<&ExpectedCuration>,
    evidence: &Evidence,
    num_counts: &BTreeMap<u64, usize>,
) -> bool {
    let mut node = session.head();
    let mut changed = false;
    let mut other_actor = false;
    while let Some((parent, actor, _, cmd)) = node.and_then(|id| session.node(id)) {
        if *actor == Actor::Human && import_batch(session, cmd, expected, evidence, num_counts) {
            return changed || other_actor;
        }
        other_actor |= *actor != Actor::Human;
        changed |= children(cmd).iter().any(|c| match c {
            // These may be applied alongside, or separately from, the auto import.
            CurationCommand::Tag { cluster, tags } => {
                let tags = comparable_tags(tags);
                expected
                    .and_then(|e| e.labels.get(cluster))
                    .is_some_and(|(_, want)| comparable_tags(want) != tags)
            }
            _ => true,
        });
        node = parent;
    }
    other_actor
}

fn decision_summary(evidence: &UnitAutoEvidence) -> Option<String> {
    let part = |name, label: &str, confidence: Option<f64>| {
        let label = label.split_whitespace().collect::<Vec<_>>().join(" ");
        match confidence {
            Some(p) => {
                let p = format_metric(p as f32);
                let p = if p.contains('.') {
                    p.trim_end_matches('0').trim_end_matches('.')
                } else {
                    &p
                };
                format!("{name}: {label} ({p})")
            }
            None => format!("{name}: {label}"),
        }
    };
    if let Some(llm) = &evidence.llm {
        return Some(part("LLM", &llm.label, llm.confidence));
    }
    let parts: Vec<_> = [
        evidence.bombcell.as_deref().map(|b| part("BC", b, None)),
        evidence
            .unitrefine
            .as_deref()
            .map(|u| part("UR", u, evidence.unitrefine_probability)),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!parts.is_empty()).then(|| parts.join(" · "))
}

impl AutoCurationResult {
    /// Inspect a session that has already replayed its journal. The save
    /// directory is only used to read the two optional auto sidecars.
    pub fn from_session<P: DataProvider>(
        session: &Session<P>,
        positions: Option<&[[f32; 2]]>,
        label_str: impl Fn(&P::Label) -> &'static str,
        save_dir: Option<&Path>,
    ) -> Self {
        let num_counts = numeric_id_counts(session);
        let sidecars = save_dir.map(|dir| dir.join("sorrel_auto"));
        let evidence = sidecars
            .as_ref()
            .and_then(|dir| Evidence::read(&dir.join("evidence.json")));
        let expected =
            sidecars.and_then(|dir| ExpectedCuration::read(&dir.join("curation.json"), session));
        let rows: Vec<_> = collect_qc_rows_read_only(session, positions)
            .into_iter()
            .filter(|row| row.n_spikes > 0)
            .collect();
        let walked: Vec<_> = rows
            .iter()
            .map(|row| ancestors(session, ClusterId(row.cluster_id)))
            .collect();
        let mut split = false;
        let mut rescued = false;
        for cmd in session.history_commands().flat_map(children) {
            split |= matches!(cmd, CurationCommand::Split { .. });
            rescued |= matches!(cmd, CurationCommand::AddSpikes(batch) if !batch.times.is_empty());
        }
        let n_original = |c| session.provider.spike_times(c).len();
        let ambiguous = split
            || rescued
            || rows.iter().zip(&walked).any(|(row, ids)| {
                ids.iter().map(|&c| n_original(c)).sum::<usize>() != row.n_spikes as usize
            });
        let exact = ambiguous.then(|| spike_ancestry(session));
        let mut reasons = Vec::new();
        if split {
            reasons.push("The session contains spike splits.".into());
        }
        if rescued {
            reasons.push("The session contains added spikes.".into());
        }
        if evidence
            .as_ref()
            .is_some_and(|ev| later_edits(session, expected.as_ref(), ev, &num_counts))
        {
            reasons.push("The journal contains edits outside the auto import.".into());
        }
        if let Some(exp) = &expected {
            if !exp.unknown_labels.is_empty() {
                reasons.push(format!(
                    "sorrel_auto/curation.json references unknown unit ID(s): {}.",
                    exp.unknown_labels.join(", ")
                ));
            }
            if exp.missing_roster {
                reasons.push("sorrel_auto/curation.json is missing its unit_ids roster.".into());
            }
            if exp.roster_mismatch {
                reasons.push(
                    "sorrel_auto/curation.json unit_ids roster does not cover all manual_labels."
                        .into(),
                );
            }
        }
        let mut clusters = Vec::new();
        let mut merges = Vec::new();
        let mut label_counts = BTreeMap::new();
        let mut seen_numeric_ids = BTreeSet::new();
        for (qc, walked) in rows.into_iter().zip(walked) {
            let c = ClusterId(qc.cluster_id);
            let (mut source_slots, whole): (Vec<ClusterId>, _) = if let Some(exact) = &exact {
                let origins = &exact[c.idx()];
                let whole = origins.values().sum::<usize>() == qc.n_spikes as usize
                    && origins.iter().all(|(&c, &n)| n == n_original(c));
                (origins.keys().copied().collect(), whole)
            } else {
                (walked.into_iter().collect(), true)
            };
            source_slots.sort_unstable();
            source_slots.dedup();
            let is_merged = source_slots.len() > 1;
            let mut lineage: Vec<String> = source_slots
                .iter()
                .map(|&slot| source_unit_id(session, slot))
                .collect();
            lineage.sort_by(|a, b| id_cmp(a, b));
            let numeric_lineage: Option<Vec<u64>> = source_slots
                .iter()
                .map(|&slot| unambiguous_numeric_id(session, slot, &num_counts))
                .collect::<Option<Vec<_>>>()
                .map(|mut nums| {
                    nums.sort_unstable();
                    nums.dedup();
                    nums
                })
                .filter(|nums| nums.len() == source_slots.len());
            if let Some(nums) = &numeric_lineage {
                seen_numeric_ids.extend(nums.iter().copied());
            }
            let tags = session.tags(c);
            let original = *session.origin(c) == UnitOrigin::Auto;
            let label = session.label(c).map_or("unsorted", |l| label_str(&l));
            let label = if contains_host_path(label) {
                "[path redacted]"
            } else {
                label
            };
            let is_redundant = tags.iter().any(|t| t == "redundant");
            let evidence_says_redundant = evidence.as_ref().is_some_and(|ev| {
                numeric_lineage.as_deref().is_some_and(|nums| {
                    nums.iter()
                        .any(|id| ev.metadata.redundant_ids.binary_search(id).is_ok())
                })
            });
            if evidence.is_some() && is_redundant != evidence_says_redundant {
                reasons.push(format!(
                    "Cluster {} redundancy differs from sidecar evidence.",
                    c.0
                ));
            }
            let accepted_by_auto = whole
                && expected
                    .as_ref()
                    .is_some_and(|exp| exp.accepts(&source_slots));
            if !original || tags.iter().any(|t| edited_source(t) || t == TAG_SPLIT) {
                reasons.push(format!("Cluster {} has non-auto edits or origin.", c.0));
            }
            let mut historical_bc = BTreeSet::new();
            let mut historical_merge_presets = BTreeSet::new();
            let mut historical_consensus = false;
            if let Some(exp) = &expected {
                if !whole
                    || (is_merged && !accepted_by_auto)
                    || (!accepted_by_auto && source_slots.iter().any(|&s| exp.group(s).is_some()))
                {
                    reasons.push(format!(
                        "Cluster {} membership differs from auto curation.",
                        c.0
                    ));
                }
                let mut expected_tags = BTreeSet::new();
                let mut has_tags = false;
                let mut wrong_label = false;
                let mut missing_label = false;
                for &slot in &source_slots {
                    if let Some((quality, exp_tags)) = exp.labels.get(&slot) {
                        if let Some(q) = quality {
                            wrong_label |= !q.as_str().eq_ignore_ascii_case(label);
                        } else {
                            missing_label = true;
                        }
                        expected_tags.extend(comparable_tags(exp_tags));
                        for tag in exp_tags {
                            if let Some(failed) = tag.strip_prefix("bc:") {
                                historical_bc.insert(safe_text(failed));
                            }
                            if accepted_by_auto {
                                if tag == "merged:consensus" {
                                    historical_consensus = true;
                                } else if let Some(preset) = tag.strip_prefix("merged:") {
                                    historical_merge_presets.insert(safe_text(preset));
                                }
                            }
                        }
                        has_tags = true;
                    } else {
                        missing_label = true;
                    }
                }
                if missing_label {
                    reasons.push(format!(
                        "Cluster {} is missing a label in sorrel_auto/curation.json.",
                        c.0
                    ));
                }
                if wrong_label {
                    reasons.push(format!("Cluster {} label differs from auto curation.", c.0));
                }
                if has_tags && comparable_tags(tags) != expected_tags {
                    reasons.push(format!("Cluster {} tags differ from auto curation.", c.0));
                }
            }
            if whole
                && evidence.as_ref().is_some_and(|ev| {
                    numeric_lineage
                        .as_deref()
                        .is_some_and(|nums| ev.has_duplicate_unit(nums, original))
                })
            {
                reasons.push(format!(
                    "Cluster {} has duplicate/conflicting sidecar unit evidence.",
                    c.0
                ));
            }
            let mut unit = evidence.as_ref().and_then(|ev| {
                if whole {
                    ev.unit(numeric_lineage.as_deref()?, original)
                } else {
                    None
                }
            });
            if let Some(unit) = &mut unit {
                for failed in historical_bc {
                    let entry = (failed, "failed".into());
                    if !unit.bombcell_details.contains(&entry) {
                        unit.bombcell_details.push(entry);
                    }
                }
            }
            let merge_evidence = evidence
                .as_ref()
                .zip(numeric_lineage.as_deref())
                .map_or_else(Vec::new, |(ev, nums)| ev.proposals(nums));
            if let Some(unit) = &unit {
                if let Some(implied) = implied_evidence_label(unit) {
                    if !implied.eq_ignore_ascii_case(label) {
                        reasons.push(format!(
                            "Cluster {} label '{}' contradicts sidecar evidence verdict '{}'.",
                            c.0, label, implied
                        ));
                    }
                }
            }
            if let Some(unit_rec) = &unit {
                let has_bombcell = unit_rec.bombcell.is_some();
                let has_unitrefine = unit_rec.unitrefine.is_some();
                let unit_llm = unit_rec.llm.as_ref();
                let has_unit_llm = unit_llm.is_some();
                let has_merge_llm = if is_merged {
                    !historical_consensus
                        && numeric_lineage.as_deref().is_some_and(|nums| {
                            merge_evidence.iter().any(|m| {
                                m.units == nums
                                    && m.verdict.as_ref().is_some_and(|v| {
                                        v.merge
                                            && v.confidence.is_some_and(|conf| conf >= LLM_UNSURE)
                                    })
                            })
                        })
                } else {
                    merge_evidence.iter().any(|m| {
                        m.verdict.as_ref().is_some_and(|v| {
                            !v.merge && v.confidence.is_some_and(|conf| conf >= LLM_UNSURE)
                        })
                    })
                };
                let has_src_bc = tags.iter().any(|t| t == "src:bombcell");
                if has_src_bc != has_bombcell {
                    reasons.push(format!(
                        "Cluster {} Bombcell source tag disagrees with sidecar Bombcell record.",
                        c.0
                    ));
                }
                let bc_non_somatic = unit_rec
                    .bombcell
                    .as_deref()
                    .is_some_and(|raw| raw.contains("non_soma"));
                let tagged_non_somatic = tags.iter().any(|t| t == "non-somatic");
                if bc_non_somatic != tagged_non_somatic {
                    reasons.push(format!(
                        "Cluster {} non-somatic tag disagrees with sidecar Bombcell record.",
                        c.0
                    ));
                }
                if let Some(geometry_ok) = evidence.as_ref().and_then(|ev| ev.metadata.geometry_ok)
                {
                    let tagged_geometry = tags.iter().any(|t| t == "review:geometry");
                    if (!geometry_ok) != tagged_geometry {
                        reasons.push(format!(
                            "Cluster {} review:geometry tag disagrees with sidecar geometry_ok.",
                            c.0
                        ));
                    }
                }
                let has_src_ur = tags.iter().any(|t| t == "src:unitrefine");
                let expects_unitrefine = has_src_ur
                    || tags.iter().any(|t| {
                        matches!(
                            t.as_str(),
                            "agree" | "disagree" | "conf:high" | "conf:mid" | "conf:low"
                        )
                    });
                if expects_unitrefine != has_unitrefine {
                    reasons.push(format!(
                        "Cluster {} UnitRefine tags disagree with sidecar UnitRefine verdict.",
                        c.0
                    ));
                }
                if let (Some(raw_bc), Some(raw_ur)) =
                    (unit_rec.bombcell.as_deref(), unit_rec.unitrefine.as_deref())
                {
                    let bc_norm = norm_auto_label(&raw_bc.replace("non_soma", "")).unwrap_or("mua");
                    let ur_norm = norm_auto_label(raw_ur);
                    let classifiers_agree = ur_norm == Some(bc_norm);
                    let tagged_agree = tags.iter().any(|t| t == "agree");
                    let tagged_disagree = tags.iter().any(|t| t == "disagree");
                    if (tagged_agree && !classifiers_agree)
                        || (tagged_disagree && classifiers_agree)
                    {
                        reasons.push(format!(
                            "Cluster {} classifier agreement tag contradicts sidecar Bombcell/UnitRefine verdicts.",
                            c.0
                        ));
                    }
                }
                let tagged_conf = tags.iter().find_map(|t| {
                    matches!(t.as_str(), "conf:high" | "conf:mid" | "conf:low")
                        .then_some(t.as_str())
                });
                let expected_tier = unit_rec
                    .unitrefine_probability
                    .filter(|p| p.is_finite())
                    .map(|p| {
                        if p >= HIGH_CONF {
                            "conf:high"
                        } else if p < LOW_CONF {
                            "conf:low"
                        } else {
                            "conf:mid"
                        }
                    });
                if tagged_conf != expected_tier {
                    reasons.push(format!(
                        "Cluster {} confidence tier disagrees with sidecar UnitRefine probability.",
                        c.0
                    ));
                }
                let has_src_llm = tags.iter().any(|t| t == "src:llm");
                let has_llm_unsure = tags.iter().any(|t| t == "review:llm-unsure");
                let llm_is_unsure =
                    unit_llm.is_some_and(|v| v.confidence.is_some_and(|conf| conf < LLM_UNSURE));
                let llm_is_confident =
                    unit_llm.is_some_and(|v| v.confidence.is_some_and(|conf| conf >= LLM_UNSURE));
                let resolved_unit_uncertainty = has_src_llm
                    && ((tags.iter().any(|t| t == "disagree")
                        && !tags.iter().any(|t| t == "review:disagree"))
                        || (tags.iter().any(|t| t == "conf:low")
                            && !tags.iter().any(|t| t == "review:low-conf")));
                if has_unit_llm && !has_src_llm {
                    reasons.push(format!(
                        "Cluster {} has a sidecar unit LLM verdict without src:llm.",
                        c.0
                    ));
                } else if llm_is_confident
                    && tags
                        .iter()
                        .any(|t| matches!(t.as_str(), "review:disagree" | "review:low-conf"))
                {
                    reasons.push(format!(
                        "Cluster {} still carries review:disagree/low-conf despite a confident sidecar LLM verdict.",
                        c.0
                    ));
                } else if has_llm_unsure && !llm_is_unsure {
                    reasons.push(format!(
                        "Cluster {} carries review:llm-unsure without a low-confidence sidecar unit LLM verdict.",
                        c.0
                    ));
                } else if !has_llm_unsure && llm_is_unsure {
                    reasons.push(format!(
                        "Cluster {} has a low-confidence sidecar unit LLM verdict without review:llm-unsure.",
                        c.0
                    ));
                } else if resolved_unit_uncertainty && !has_unit_llm {
                    reasons.push(format!(
                        "Cluster {} is missing its sidecar unit LLM verdict.",
                        c.0
                    ));
                } else if has_src_llm && !has_unit_llm && !has_merge_llm {
                    reasons.push(format!(
                        "Cluster {} carries src:llm without a sidecar LLM verdict.",
                        c.0
                    ));
                }
            }
            if evidence.is_some() && is_redundant {
                if !label.eq_ignore_ascii_case("noise") {
                    reasons.push(format!(
                        "Redundant cluster {} label '{}' contradicts auto curation.",
                        c.0, label
                    ));
                }
                if is_merged || !merge_evidence.is_empty() {
                    reasons.push(format!(
                        "Redundant cluster {} cannot participate in merges or merge proposals.",
                        c.0
                    ));
                }
                if unit.is_some() {
                    reasons.push(format!(
                        "Redundant cluster {} cannot have sidecar classifier or unit LLM evidence.",
                        c.0
                    ));
                }
            }
            if evidence.is_some() {
                let is_confident_veto = |m: &MergeAutoEvidence| {
                    m.verdict.as_ref().is_some_and(|v| {
                        !v.merge && v.confidence.is_some_and(|conf| conf >= LLM_UNSURE)
                    })
                };
                let is_confident_approval = |m: &MergeAutoEvidence| {
                    m.verdict.as_ref().is_some_and(|v| {
                        v.merge && v.confidence.is_some_and(|conf| conf >= LLM_UNSURE)
                    })
                };
                let mut seen_groups = BTreeSet::new();
                if merge_evidence.iter().any(|m| !seen_groups.insert(&m.units)) {
                    reasons.push(format!(
                        "Cluster {} has duplicate/conflicting sidecar merge records.",
                        c.0
                    ));
                }
                let has_src_llm = tags.iter().any(|t| t == "src:llm");
                let has_review_merge = tags.iter().any(|t| t == "review:merge");
                if is_merged {
                    let (exact_proposals, other_proposals): (Vec<_>, Vec<_>) = numeric_lineage
                        .as_deref()
                        .map(|nums| merge_evidence.iter().partition(|m| m.units == nums))
                        .unwrap_or_default();
                    if !other_proposals.is_empty() {
                        reasons.push(format!(
                            "Cluster {} has overlapping sidecar merge records.",
                            c.0
                        ));
                    }
                    if exact_proposals.iter().any(|m| is_confident_veto(m)) {
                        reasons.push(format!(
                            "Cluster {} is merged despite a sidecar merge veto.",
                            c.0
                        ));
                    } else if accepted_by_auto && historical_consensus {
                        if !exact_proposals.is_empty() {
                            reasons.push(format!(
                                "Cluster {} is a preset-consensus merge but has sidecar LLM merge adjudication.",
                                c.0
                            ));
                        }
                        if has_review_merge {
                            reasons.push(format!(
                                "Cluster {} is a preset-consensus merge carrying review:merge.",
                                c.0
                            ));
                        }
                    } else if accepted_by_auto {
                        let confident_approval =
                            exact_proposals.len() == 1 && is_confident_approval(exact_proposals[0]);
                        if confident_approval && (!has_src_llm || has_review_merge) {
                            reasons.push(format!(
                                "Cluster {} merge tags disagree with confident sidecar LLM merge approval.",
                                c.0
                            ));
                        } else if !confident_approval && !has_review_merge {
                            reasons.push(format!(
                                "Cluster {} is missing review:merge for a non-consensus uncertain merge.",
                                c.0
                            ));
                        }
                    }
                } else {
                    if merge_evidence.iter().any(|m| !is_confident_veto(m)) {
                        reasons.push(format!(
                            "Cluster {} is unmerged despite a non-vetoed sidecar merge proposal.",
                            c.0
                        ));
                    }
                    let has_confident_veto = merge_evidence.iter().any(is_confident_veto);
                    if has_confident_veto && (!has_src_llm || !has_review_merge) {
                        reasons.push(format!(
                            "Cluster {} has a sidecar merge veto without src:llm and review:merge.",
                            c.0
                        ));
                    } else if has_review_merge && !has_confident_veto {
                        reasons.push(format!(
                            "Cluster {} carries review:merge without a confident sidecar merge veto.",
                            c.0
                        ));
                    }
                }
            }
            if is_merged {
                merges.push(MergedClusterSummary {
                    cluster_id: c.0,
                    lineage: lineage.clone(),
                    accepted_by_auto,
                    presets: historical_merge_presets.into_iter().collect(),
                    consensus: historical_consensus,
                    merge_evidence: numeric_lineage.as_deref().map_or_else(Vec::new, |nums| {
                        merge_evidence
                            .iter()
                            .filter(|m| m.units == nums)
                            .cloned()
                            .collect()
                    }),
                });
            }
            *label_counts.entry(label).or_insert(0) += 1;
            clusters.push(ClusterReviewItem {
                cluster_id: c.0,
                label,
                origin: safe_text(&session.origin_label(c)),
                lineage,
                tags: tags.iter().map(|t| safe_text(t)).collect(),
                review_tags: tags
                    .iter()
                    .filter(|t| t.starts_with("review:"))
                    .map(|t| safe_text(t))
                    .collect(),
                note: (!session.note(c).is_empty()).then(|| safe_text(session.note(c))),
                is_merged,
                is_redundant,
                shape_summary: shape_summary(&qc),
                qc,
                decision_summary: unit.as_ref().and_then(decision_summary),
                evidence: unit,
                merge_evidence,
            });
        }
        if let Some(ev) = &evidence {
            if ev
                .merges
                .iter()
                .any(|m| m.units.iter().any(|id| !seen_numeric_ids.contains(id)))
            {
                reasons.push("sorrel_auto/evidence.json references unknown merge unit IDs.".into());
            }
            if ev.merges.iter().any(|m| {
                m.units
                    .iter()
                    .any(|id| ev.metadata.redundant_ids.binary_search(id).is_ok())
            }) {
                reasons.push(
                    "sorrel_auto/evidence.json includes a redundant unit in a merge proposal."
                        .into(),
                );
            }
            let mut seen_merge_units = BTreeSet::new();
            if ev
                .merges
                .iter()
                .any(|m| m.units.iter().any(|&id| !seen_merge_units.insert(id)))
            {
                reasons.push(
                    "sorrel_auto/evidence.json contains overlapping or duplicate merge proposals."
                        .into(),
                );
            }
            if ev
                .by_members
                .keys()
                .flat_map(|members| members.iter())
                .chain(ev.by_original_id.keys())
                .any(|id| ev.metadata.redundant_ids.binary_search(id).is_ok())
            {
                reasons.push(
                    "sorrel_auto/evidence.json includes a redundant unit in unit evidence.".into(),
                );
            }
        }
        let redundant_count = clusters.iter().filter(|c| c.is_redundant).count();
        let total_units = clusters.len() - redundant_count;
        let matched_units = clusters
            .iter()
            .filter(|c| !c.is_redundant && c.evidence.is_some())
            .count();
        let freshness = if evidence.is_none() {
            EvidenceFreshness::Missing
        } else if expected.is_none() {
            let mut all_reasons = vec![
                "sorrel_auto/curation.json is missing; sidecar evidence cannot be verified against a completed auto-curation run.".into(),
            ];
            all_reasons.extend(reasons);
            EvidenceFreshness::SessionModified {
                reasons: all_reasons,
            }
        } else if !reasons.is_empty() {
            EvidenceFreshness::SessionModified { reasons }
        } else if matched_units < total_units {
            EvidenceFreshness::Partial {
                matched_units,
                total_units,
            }
        } else {
            EvidenceFreshness::Matched
        };
        let sample_rate_hz = session.provider.sample_rate();
        Self {
            sample_rate_hz,
            duration_s: session
                .provider
                .session_span()
                .duration_seconds(sample_rate_hz),
            sorter_name: (session.sorter() != "unknown").then(|| safe_text(session.sorter())),
            total_clusters: clusters.len(),
            label_counts: label_counts.into_iter().collect(),
            review_count: clusters
                .iter()
                .filter(|c| !c.review_tags.is_empty())
                .count(),
            merged_count: merges.len(),
            redundant_count,
            freshness,
            run_metadata: evidence.map(|ev| ev.metadata),
            merges,
            clusters,
        }
    }
}

fn norm_auto_label(raw: &str) -> Option<&'static str> {
    let s = raw.to_ascii_lowercase();
    if s.contains("noise") {
        Some("noise")
    } else if s.contains("mua") || s.contains("multi") {
        Some("mua")
    } else if s.contains("sua")
        || s.contains("good")
        || s.contains("single")
        || s.contains("neural")
    {
        Some("good")
    } else {
        None
    }
}

fn implied_evidence_label(unit: &UnitAutoEvidence) -> Option<&'static str> {
    if let Some(llm) = &unit.llm {
        return norm_auto_label(&llm.label);
    }
    let bc = unit
        .bombcell
        .as_deref()
        .map(|raw| norm_auto_label(&raw.replace("non_soma", "")).unwrap_or("mua"));
    if let Some(ur) = &unit.unitrefine {
        return norm_auto_label(ur).or(bc);
    }
    bc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curation_json::import_commands;
    use crate::synthetic::{build_demo_sandbox, InMemoryProvider};
    use crate::{Journal, Method, PhyLabelOp};
    use serde_json::json;
    use std::fs;

    fn label_str(label: &PhyLabel) -> &'static str {
        label.as_str()
    }

    fn sidecar(dir: &Path, file: &str, doc: Value) {
        let out = dir.join("sorrel_auto");
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join(file), doc.to_string()).unwrap();
    }

    fn auto_session() -> (tempfile::TempDir, Session<InMemoryProvider>) {
        let dir = tempfile::tempdir().unwrap();
        let merged = ["src:llm", "src:bombcell", "merged:slay"];
        sidecar(
            dir.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["mua"], "tags": merged}},
                    {"unit_id": "19", "labels": {"quality": ["mua"], "tags": merged}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:unitrefine", "agree", "conf:high", "bc:noise"]}},
                    {"unit_id": 31, "labels": {"quality": ["noise"], "tags": ["redundant", "src:spikeinterface"]}}
                ],
                "merges": [{"unit_ids": [19, 14]}],
                "splits": [], "removed": [],
            }),
        );
        sidecar(
            dir.path(),
            "evidence.json",
            json!({
                "spikeinterface": "0.104.0", "prompt_rev": "abc123",
                "geometry_ok": true, "amplitudes_in_uv": false, "redundant": [31],
                "llm_header": "PRIVATE_HEADER",
                "units": {
                    "41": {"members": [19, "14"], "bombcell": "good", "llm_input": "PRIVATE_UNIT_PROMPT",
                           "llm": {"label": "mua", "confidence": 0.78, "reasons": ["drift", "see /home/private/recording"]}},
                    "27": {"members": [27], "bombcell": "good", "unitrefine": "good", "unitrefine_probability": 0.94},
                    "14": {"members": [14], "bombcell": "noise"},
                },
                "merges": [
                    {"units": [19, 14], "llm_input": "PRIVATE_MERGE_PROMPT", "verdict": {"merge": true, "confidence": 0.9, "reasons": ["ISI"]}},
                ],
            }),
        );
        let mut session = Session::in_memory(build_demo_sandbox());
        let doc =
            sorrel_io::curation_json::read_curation(&dir.path().join("sorrel_auto/curation.json"))
                .unwrap();
        let mut cmds =
            import_commands(&session, &doc, |c| session.label(c).unwrap().as_str()).unwrap();
        // The extra tags Apply::visit appends to split candidates.
        for cmd in &mut cmds {
            if let CurationCommand::Tag {
                cluster: ClusterId(2),
                tags,
            } = cmd
            {
                tags.extend(["review:split".into(), "src:sorrel".into()]);
            }
        }
        session
            .dispatch(CurationCommand::batch(cmds).unwrap())
            .unwrap();
        (dir, session)
    }

    #[test]
    fn matches_original_members_and_merge_provenance_with_rust_split_suggestions() {
        let (dir, session) = auto_session();
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert_eq!(result.freshness, EvidenceFreshness::Matched);
        assert_eq!(
            result
                .clusters
                .iter()
                .map(|c| c.cluster_id)
                .collect::<Vec<_>>(),
            [0, 2, 3]
        );
        assert_eq!(result.label_counts, [("good", 1), ("mua", 1), ("noise", 1)]);
        assert_eq!(
            (
                result.total_clusters,
                result.review_count,
                result.merged_count,
                result.redundant_count
            ),
            (3, 1, 1, 1)
        );
        assert_eq!(result.sample_rate_hz, 30_000.0);
        assert_eq!(result.duration_s, 60.0);
        assert_eq!(result.sorter_name.as_deref(), Some("synthetic"));
        let metadata = result.run_metadata.unwrap();
        assert_eq!(metadata.spikeinterface.as_deref(), Some("0.104.0"));
        assert_eq!(metadata.prompt_rev.as_deref(), Some("abc123"));
        assert_eq!(metadata.geometry_ok, Some(true));
        assert_eq!(metadata.amplitudes_in_uv, Some(false));
        assert_eq!(metadata.redundant_ids, [31]);
        let merged = &result.clusters[0];
        assert_eq!(merged.lineage, ["14", "19"]);
        let ev = merged.evidence.as_ref().unwrap();
        assert_eq!(ev.members, [14, 19]);
        assert_eq!(ev.bombcell.as_deref(), Some("good"));
        assert_eq!(ev.llm.as_ref().unwrap().reasons[0], "drift");
        assert_eq!(merged.decision_summary.as_deref(), Some("LLM: mua (0.78)"));
        assert_eq!(
            merged.qc.n_spikes as usize,
            session.spike_times(ClusterId(0)).len()
        );
        let merge = &result.merges[0];
        assert!(merge.accepted_by_auto);
        assert_eq!(merge.presets, ["slay"]);
        assert!(merge.merge_evidence[0].verdict.as_ref().unwrap().merge);
        let single = &result.clusters[1];
        assert_eq!(single.lineage, ["27"]);
        assert_eq!(single.review_tags, ["review:split"]);
        assert_eq!(
            single.decision_summary.as_deref(),
            Some("BC: good · UR: good (0.94)")
        );
        let ev = single.evidence.as_ref().unwrap();
        assert_eq!(ev.unitrefine_probability, Some(0.94));
        assert_eq!(ev.bombcell_details, [("noise".into(), "failed".into())]);
        assert!(result.clusters[2].is_redundant && result.clusters[2].evidence.is_none());
    }

    #[test]
    fn public_inspection_never_contains_prompts_or_host_paths() {
        let (dir, mut session) = auto_session();
        session
            .dispatch(CurationCommand::Note {
                cluster: ClusterId(0),
                text: "see C:\\Users\\can\\spikes".into(),
            })
            .unwrap();
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let dump = format!("{result:?}");
        for secret in [
            "llm_header",
            "llm_input",
            "PRIVATE_",
            "/home/private",
            "Users",
            dir.path().to_str().unwrap(),
        ] {
            assert!(!dump.contains(secret), "inspection leaked {secret}");
        }
        assert_eq!(result.clusters[0].note.as_deref(), Some("[path redacted]"));
    }

    #[test]
    fn post_auto_relabel_mcp_and_split_are_stale_but_undo_restores_match() {
        let (dir, mut session) = auto_session();
        let inspect =
            |s: &Session<_>| AutoCurationResult::from_session(s, None, label_str, Some(dir.path()));
        let relabel = CurationCommand::Relabel {
            cluster: ClusterId(2),
            op: PhyLabelOp::SetNoise,
        };
        session.dispatch(relabel).unwrap();
        let EvidenceFreshness::SessionModified { reasons } = inspect(&session).freshness else {
            panic!("manual relabel was missed")
        };
        assert!(reasons.iter().any(|r| r.contains("label differs")));
        session.dispatch(CurationCommand::Undo).unwrap();
        assert_eq!(inspect(&session).freshness, EvidenceFreshness::Matched);

        session
            .dispatch_as(
                Actor::Agent {
                    client: "test".into(),
                },
                CurationCommand::Relabel {
                    cluster: ClusterId(2),
                    op: PhyLabelOp::SetGood,
                },
            )
            .unwrap();
        assert!(matches!(
            inspect(&session).freshness,
            EvidenceFreshness::SessionModified { .. }
        ));
        session.dispatch(CurationCommand::Undo).unwrap();

        session
            .dispatch(CurationCommand::Split {
                cluster: ClusterId(2),
                spike_idx: vec![0],
                new_cluster: ClusterId(4),
                by: Method::Manual,
            })
            .unwrap();
        let result = inspect(&session);
        assert!(matches!(
            result.freshness,
            EvidenceFreshness::SessionModified { .. }
        ));
        for split in result.clusters.iter().filter(|c| c.lineage == ["27"]) {
            assert!(
                split.evidence.is_none(),
                "a partial spike train is not the original unit"
            );
        }
        assert_eq!(result.clusters.last().unwrap().lineage, ["27"]);
    }

    #[test]
    fn missing_evidence_still_shows_session_and_does_not_create_disk_cache() {
        let (dir, session) = auto_session();
        fs::remove_file(dir.path().join("sorrel_auto/evidence.json")).unwrap();
        let journal_path = dir.path().join("inspection.journal");
        let mut replayed =
            Session::new(build_demo_sandbox(), Journal::open(&journal_path).unwrap());
        for cmd in session.applied_commands() {
            replayed.dispatch(cmd).unwrap();
        }
        drop(replayed);
        let mut replayed =
            Session::new(build_demo_sandbox(), Journal::open(&journal_path).unwrap());
        replayed.replay_journal().unwrap();
        let cache_dir = dir.path().join(".sorrel/cache");
        if cache_dir.exists() {
            fs::remove_dir_all(&cache_dir).unwrap();
        }
        let files = || {
            fs::read_dir(dir.path())
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect::<BTreeSet<_>>()
        };
        let before = files();
        let journal = fs::read(&journal_path).unwrap();
        let version = replayed.version();
        let result = AutoCurationResult::from_session(&replayed, None, label_str, Some(dir.path()));
        assert_eq!(result.freshness, EvidenceFreshness::Missing);
        assert!(result.run_metadata.is_none());
        assert_eq!(result.total_clusters, 3);
        assert_eq!(result.clusters[1].label, "good");
        assert_eq!(result.clusters[1].review_tags, ["review:split"]);
        assert!(result.clusters.iter().all(|c| c.qc.n_spikes > 0));
        assert_eq!(replayed.version(), version);
        assert_eq!(fs::read(journal_path).unwrap(), journal);
        assert_eq!(files(), before);
        assert!(!cache_dir.exists());
        let cached = crate::collect_qc_rows(&replayed);
        assert!(cache_dir.exists(), "normal QC should use the disk cache");
        for item in &result.clusters {
            assert_eq!(
                item.qc.to_json(),
                cached[item.cluster_id as usize].to_json()
            );
        }
    }

    #[test]
    fn partial_records_fall_back_only_without_an_explicit_member_set() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc =
            sorrel_io::curation_json::read_curation(&dir.path().join("sorrel_auto/curation.json"))
                .unwrap();
        let cmds = import_commands(&session, &doc, |c| session.label(c).unwrap().as_str()).unwrap();
        session
            .dispatch(CurationCommand::batch(cmds).unwrap())
            .unwrap();
        sidecar(
            dir.path(),
            "evidence.json",
            json!({
                "geometry_ok": [true],
                "units": {
                    "14": {"bombcell": {"label": "good", "metric": 3, "llm_input": "PRIVATE_PROMPT"}},
                    "19": {"members": [777], "bombcell": "good"},
                    "27": {"members": [27, null], "bombcell": "good"},
                    "31": "broken"
                },
                "merges": [null],
            }),
        );
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert_eq!(
            result.freshness,
            EvidenceFreshness::Partial {
                matched_units: 1,
                total_units: 4
            }
        );
        let ev = result.clusters[0].evidence.as_ref().unwrap();
        assert_eq!(ev.members, [14]);
        assert_eq!(ev.bombcell.as_deref(), Some("good"));
        assert_eq!(ev.bombcell_details, [("metric".into(), "3".into())]);
        assert!(result.clusters[1..].iter().all(|c| c.evidence.is_none()));
        sidecar(
            dir.path(),
            "evidence.json",
            json!({
                "units": {"14": {"bombcell": "good"}},
                "merges": [null, {"units": [14, 19], "verdict": null}],
            }),
        );
        let null_merge =
            AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert!(null_merge.clusters[0].merge_evidence[0].verdict.is_none());
        assert!(matches!(
            null_merge.freshness,
            EvidenceFreshness::SessionModified { .. }
        ));
        fs::write(dir.path().join("sorrel_auto/evidence.json"), "{truncated").unwrap();
        assert_eq!(
            AutoCurationResult::from_session(&session, None, label_str, Some(dir.path())).freshness,
            EvidenceFreshness::Missing
        );
    }

    #[test]
    fn missing_curation_or_contradictory_evidence_is_never_marked_matched() {
        let (dir, session) = auto_session();
        // Contradictory evidence (LLM says noise on a good unit) must not report Matched.
        let mut ev: Value = serde_json::from_str(
            &fs::read_to_string(dir.path().join("sorrel_auto/evidence.json")).unwrap(),
        )
        .unwrap();
        ev["units"]["27"]["llm"] = json!({"label": "noise", "confidence": 0.99, "reasons": []});
        sidecar(dir.path(), "evidence.json", ev);
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let EvidenceFreshness::SessionModified { reasons } = result.freshness else {
            panic!("contradictory evidence must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("contradicts sidecar")));

        // Removing curation.json must also refuse Matched even when evidence covers all units.
        let (dir2, session2) = auto_session();
        fs::remove_file(dir2.path().join("sorrel_auto/curation.json")).unwrap();
        let result2 =
            AutoCurationResult::from_session(&session2, None, label_str, Some(dir2.path()));
        let EvidenceFreshness::SessionModified { reasons } = result2.freshness else {
            panic!("evidence without curation.json must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("curation.json is missing")));

        // Replacing curation.json with `{}` (no unit labels) must also refuse Matched.
        let (dir3, session3) = auto_session();
        sidecar(dir3.path(), "curation.json", json!({}));
        let result3 =
            AutoCurationResult::from_session(&session3, None, label_str, Some(dir3.path()));
        let EvidenceFreshness::SessionModified { reasons } = result3.freshness else {
            panic!("empty curation.json must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("missing a label")));
    }

    #[test]
    fn prompt_echoes_in_unit_and_merge_reasons_are_suppressed() {
        let (dir, session) = auto_session();
        let mut ev: Value = serde_json::from_str(
            &fs::read_to_string(dir.path().join("sorrel_auto/evidence.json")).unwrap(),
        )
        .unwrap();
        ev["llm_header"] = json!("SYSTEM HEADER SECRET PROMPT CONTEXT");
        ev["units"]["41"]["llm_input"] = json!("UNIT 41 FULL PROMPT TRANSCRIPT");
        ev["units"]["41"]["llm"]["reasons"] = json!([
            "drift",
            "UNIT 41 FULL PROMPT TRANSCRIPT",
            "copied: SYSTEM HEADER SECRET PROMPT CONTEXT",
            "FULL PROMPT TRANSCRIPT"
        ]);
        ev["merges"][0]["llm_input"] = json!("MERGE 14 19 FULL PROMPT TRANSCRIPT");
        ev["merges"][0]["verdict"]["reasons"] = json!([
            "ISI",
            "MERGE 14 19 FULL PROMPT TRANSCRIPT",
            "SYSTEM HEADER SECRET PROMPT CONTEXT"
        ]);
        sidecar(dir.path(), "evidence.json", ev);
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let dump = format!("{result:?}");
        assert!(
            !dump.contains("PROMPT TRANSCRIPT"),
            "leaked prompt echo: {dump}"
        );
        assert!(
            !dump.contains("SYSTEM HEADER SECRET"),
            "leaked header echo: {dump}"
        );
        assert_eq!(
            result.clusters[0]
                .evidence
                .as_ref()
                .unwrap()
                .llm
                .as_ref()
                .unwrap()
                .reasons,
            ["drift"]
        );
        assert_eq!(
            result.merges[0].merge_evidence[0]
                .verdict
                .as_ref()
                .unwrap()
                .reasons,
            ["ISI"]
        );
    }

    #[test]
    fn merge_veto_check_matches_producer_confidence_threshold() {
        // Confidence below 0.70 does not veto a merge in sorrel_auto.py (it leaves `review:merge`).
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::in_memory(build_demo_sandbox());
        let merged = ["src:bombcell", "merged:slay", "review:merge"];
        sidecar(
            dir.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": merged}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": merged}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["noise"], "tags": ["redundant", "src:spikeinterface"]}}
                ],
                "merges": [{"unit_ids": [19, 14]}],
                "splits": [], "removed": [],
            }),
        );
        let doc =
            sorrel_io::curation_json::read_curation(&dir.path().join("sorrel_auto/curation.json"))
                .unwrap();
        let cmds = import_commands(&session, &doc, |c| session.label(c).unwrap().as_str()).unwrap();
        session
            .dispatch(CurationCommand::batch(cmds).unwrap())
            .unwrap();
        let mut ev = json!({
            "redundant": [31],
            "units": {
                "41": {"members": [14, 19], "bombcell": "good"},
                "27": {"members": [27], "bombcell": "good"}
            },
            "merges": [
                {"units": [14, 19], "verdict": {"merge": false, "confidence": 0.55, "reasons": ["borderline"]}}
            ]
        });
        sidecar(dir.path(), "evidence.json", ev.clone());
        let below = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert_eq!(below.freshness, EvidenceFreshness::Matched);

        // Replacing evidence with a confident approval (`0.93`) on a `review:merge` non-consensus
        // merge without `src:llm` must not report matched.
        ev["merges"][0]["verdict"] =
            json!({"merge": true, "confidence": 0.93, "reasons": ["same neuron"]});
        sidecar(dir.path(), "evidence.json", ev.clone());
        let approval_mismatch =
            AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let EvidenceFreshness::SessionModified { reasons } = approval_mismatch.freshness else {
            panic!("confident merge approval cannot satisfy review:merge without src:llm");
        };
        assert!(reasons.iter().any(|r| r.contains("merge approval")));

        // Confidence >= 0.70 is a veto, so an applied merge contradicts sidecar evidence.
        ev["merges"][0]["verdict"] =
            json!({"merge": false, "confidence": 0.70, "reasons": ["separate neurons"]});
        sidecar(dir.path(), "evidence.json", ev);
        let at_cutoff =
            AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let EvidenceFreshness::SessionModified { reasons } = at_cutoff.freshness else {
            panic!("merge veto at >= 0.70 must flag SessionModified");
        };
        assert!(reasons.iter().any(|r| r.contains("merge veto")));
    }

    #[test]
    fn evidence_redundant_list_cannot_exempt_non_redundant_unit() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["noise"], "tags": ["src:bombcell"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc =
            sorrel_io::curation_json::read_curation(&dir.path().join("sorrel_auto/curation.json"))
                .unwrap();
        let cmds = import_commands(&session, &doc, |c| session.label(c).unwrap().as_str()).unwrap();
        session
            .dispatch(CurationCommand::batch(cmds).unwrap())
            .unwrap();
        // Tampered/stale evidence drops unit 14's record and tries to mark it redundant.
        sidecar(
            dir.path(),
            "evidence.json",
            json!({
                "redundant": [14],
                "units": {
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                }
            }),
        );
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let EvidenceFreshness::SessionModified { reasons } = result.freshness else {
            panic!("stale redundant id in evidence.json must not self-exempt");
        };
        assert!(reasons.iter().any(|r| r.contains("redundancy differs")));
    }

    #[test]
    fn baseline_external_provenance_is_not_flagged_as_post_auto_edit() {
        let (dir, mut session) = auto_session();
        // Simulate a pre-existing baseline `external` tag preserved alongside auto tags.
        let mut tags = session.tags(ClusterId(2)).to_vec();
        tags.push(sorrel_io::kilosort::TAG_EXTERNAL.into());
        session
            .dispatch(CurationCommand::Tag {
                cluster: ClusterId(2),
                tags,
            })
            .unwrap();
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert_eq!(result.freshness, EvidenceFreshness::Matched);
    }

    #[test]
    fn geometry_positions_populate_footprint_metrics_read_only() {
        use sorrel_io::HasGeometry;
        let (dir, mut session) = auto_session();
        session.seed_templates();
        session.seed_template_waveforms();
        let with_geom = AutoCurationResult::from_session(
            &session,
            Some(session.provider.channel_positions()),
            label_str,
            Some(dir.path()),
        );
        let without_geom =
            AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert!(with_geom.clusters[0].qc.n_active_channels.is_finite());
        assert!(with_geom.clusters[0].qc.n_active_channels > 0.0);
        assert!(without_geom.clusters[0].qc.n_active_channels.is_nan());
    }

    #[test]
    fn walks_multistep_merges_and_resolves_cycles_when_slots_are_reused() {
        let (dir, mut session) = auto_session();
        for (source, target) in [(0, 2), (2, 0), (3, 2)] {
            session
                .dispatch(CurationCommand::Merge {
                    sources: vec![ClusterId(source)],
                    target: ClusterId(target),
                })
                .unwrap();
        }
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert_eq!(result.clusters[0].lineage, ["14", "19", "27"]);
        assert!(result.clusters[0].evidence.is_none());
        assert!(!result.merges[0].accepted_by_auto);
        assert_eq!(result.clusters[1].lineage, ["31"]); // The reused slot no longer holds 27.
        assert!(!result.clusters[1].is_merged);
        assert!(matches!(
            result.freshness,
            EvidenceFreshness::SessionModified { .. }
        ));
    }

    #[test]
    fn interrupted_rerun_missing_llm_verdict_is_not_marked_matched() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:unitrefine", "src:llm", "disagree"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc =
            sorrel_io::curation_json::read_curation(&dir.path().join("sorrel_auto/curation.json"))
                .unwrap();
        let cmds = import_commands(&session, &doc, |c| session.label(c).unwrap().as_str()).unwrap();
        session
            .dispatch(CurationCommand::batch(cmds).unwrap())
            .unwrap();
        // Preliminary evidence.json written before unit LLM adjudication: Bombcell/UnitRefine
        // agrees with the final label ("good"), but unit 14 has no `llm` verdict.
        sidecar(
            dir.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "mua", "unitrefine": "good", "unitrefine_probability": 0.91},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                }
            }),
        );
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let EvidenceFreshness::SessionModified { reasons } = result.freshness else {
            panic!("preliminary evidence missing unit LLM verdict must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("LLM verdict")));
    }

    #[test]
    fn post_auto_bc_retag_does_not_mutate_historical_bombcell_details() {
        let (dir, mut session) = auto_session();
        let mut tags = session.tags(ClusterId(2)).to_vec();
        tags.push("bc:manual_added".into());
        session
            .dispatch(CurationCommand::Tag {
                cluster: ClusterId(2),
                tags,
            })
            .unwrap();
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let ev = result.clusters[1].evidence.as_ref().unwrap();
        assert_eq!(ev.bombcell_details, [("noise".into(), "failed".into())]);
    }

    #[test]
    fn preserves_string_source_ids_and_merges_colliding_numeric_aliases() {
        use crate::session::ApplyPhyLabel;
        struct StringIdProvider {
            inner: InMemoryProvider,
            ids: Vec<Value>,
        }
        impl DataProvider for StringIdProvider {
            type Label = PhyLabel;
            fn n_clusters(&self) -> u32 {
                self.inner.n_clusters()
            }
            fn n_channels(&self) -> u32 {
                self.inner.n_channels()
            }
            fn sample_rate(&self) -> f32 {
                self.inner.sample_rate()
            }
            fn n_samples(&self) -> sorrel_io::SampleIndex {
                self.inner.n_samples()
            }
            fn spike_times(&self, c: ClusterId) -> &[sorrel_io::SampleIndex] {
                self.inner.spike_times(c)
            }
            fn trace(&self, start: sorrel_io::SampleIndex, len: u32) -> sorrel_io::TraceSlice<'_> {
                self.inner.trace(start, len)
            }
            fn initial_labels(&self) -> Vec<Self::Label> {
                self.inner.initial_labels()
            }
            fn unit_id(&self, c: ClusterId) -> u32 {
                self.ids
                    .get(c.idx())
                    .and_then(|v| {
                        v.as_u64()
                            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                    })
                    .and_then(|n| u32::try_from(n).ok())
                    .unwrap_or_else(|| self.inner.unit_id(c))
            }
            fn unit_id_json(&self, c: ClusterId) -> Value {
                self.ids
                    .get(c.idx())
                    .cloned()
                    .unwrap_or_else(|| self.inner.unit_id_json(c))
            }
        }
        impl ApplyPhyLabel for StringIdProvider {
            fn label_from_op(op: PhyLabelOp) -> PhyLabel {
                InMemoryProvider::label_from_op(op)
            }
        }
        let provider = StringIdProvider {
            inner: build_demo_sandbox(),
            ids: vec![json!("007"), json!("7"), json!("unit_a"), json!(31)],
        };
        let mut session = Session::in_memory(provider);
        session
            .dispatch(CurationCommand::Merge {
                sources: vec![ClusterId(1)],
                target: ClusterId(0),
            })
            .unwrap();
        let result = AutoCurationResult::from_session(&session, None, label_str, None);
        assert!(result.clusters[0].is_merged);
        assert_eq!(result.clusters[0].lineage, ["007", "7"]);
        assert_eq!(result.merges.len(), 1);
        assert_eq!(result.merges[0].lineage, ["007", "7"]);
        assert_eq!(result.clusters[1].lineage, ["unit_a"]);

        // Unambiguous numeric alias: source ID `"007"` (with no competing `"7"`) resolves
        // curation/evidence entries keyed by integer `7` while preserving `"007"` for display.
        let dir = tempfile::tempdir().unwrap();
        let alias_provider = StringIdProvider {
            inner: build_demo_sandbox(),
            ids: vec![json!("007"), json!(19), json!("unit_a"), json!(31)],
        };
        let mut alias_session = Session::in_memory(alias_provider);
        sidecar(
            dir.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [7, 19, "unit_a", 31],
                "manual_labels": [
                    {"unit_id": 7, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": "unit_a", "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["noise"], "tags": ["redundant", "src:spikeinterface"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc =
            sorrel_io::curation_json::read_curation(&dir.path().join("sorrel_auto/curation.json"))
                .unwrap();
        let cmds = import_commands(&alias_session, &doc, |c| {
            alias_session.label(c).unwrap().as_str()
        })
        .unwrap();
        alias_session
            .dispatch(CurationCommand::batch(cmds).unwrap())
            .unwrap();
        sidecar(
            dir.path(),
            "evidence.json",
            json!({
                "redundant": [31],
                "units": {
                    "7": {"members": [7], "bombcell": "good"},
                    "19": {"members": [19], "bombcell": "good"}
                }
            }),
        );
        let alias_res =
            AutoCurationResult::from_session(&alias_session, None, label_str, Some(dir.path()));
        assert_eq!(alias_res.clusters[0].lineage, ["007"]);
        assert_eq!(
            alias_res.clusters[0]
                .evidence
                .as_ref()
                .and_then(|e| e.bombcell.as_deref()),
            Some("good")
        );
        assert_eq!(
            alias_res.freshness,
            EvidenceFreshness::Partial {
                matched_units: 2,
                total_units: 3
            }
        );
        // SortingAnalyzer-style numeric fallback: slot 0 displays `"007"` while
        // `provider.unit_id(ClusterId(0))` returns `1`. Both `import_commands` and review
        // resolve a curation entry keyed by `1` to slot 0 and display `"007"`.
        struct SplitNumericProvider {
            inner: InMemoryProvider,
        }
        impl DataProvider for SplitNumericProvider {
            type Label = PhyLabel;
            fn n_clusters(&self) -> u32 {
                self.inner.n_clusters()
            }
            fn n_channels(&self) -> u32 {
                self.inner.n_channels()
            }
            fn sample_rate(&self) -> f32 {
                self.inner.sample_rate()
            }
            fn n_samples(&self) -> sorrel_io::SampleIndex {
                self.inner.n_samples()
            }
            fn spike_times(&self, c: ClusterId) -> &[sorrel_io::SampleIndex] {
                self.inner.spike_times(c)
            }
            fn trace(&self, start: sorrel_io::SampleIndex, len: u32) -> sorrel_io::TraceSlice<'_> {
                self.inner.trace(start, len)
            }
            fn initial_labels(&self) -> Vec<Self::Label> {
                self.inner.initial_labels()
            }
            fn unit_id(&self, c: ClusterId) -> u32 {
                match c.0 {
                    0 => 1,
                    1 => 19,
                    2 => 2,
                    _ => 31,
                }
            }
            fn unit_id_json(&self, c: ClusterId) -> Value {
                match c.0 {
                    0 => json!("007"),
                    1 => json!(19),
                    2 => json!("unit_a"),
                    _ => json!(31),
                }
            }
        }
        impl ApplyPhyLabel for SplitNumericProvider {
            fn label_from_op(op: PhyLabelOp) -> PhyLabel {
                InMemoryProvider::label_from_op(op)
            }
        }
        let dir_sa = tempfile::tempdir().unwrap();
        let mut sa_session = Session::in_memory(SplitNumericProvider {
            inner: build_demo_sandbox(),
        });
        sidecar(
            dir_sa.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [1, 19, "unit_a", 31],
                "manual_labels": [
                    {"unit_id": 1, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": "unit_a", "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["noise"], "tags": ["redundant", "src:spikeinterface"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let sa_doc = sorrel_io::curation_json::read_curation(
            &dir_sa.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let sa_cmds = import_commands(&sa_session, &sa_doc, |c| {
            sa_session.label(c).unwrap().as_str()
        })
        .unwrap();
        sa_session
            .dispatch(CurationCommand::batch(sa_cmds).unwrap())
            .unwrap();
        sidecar(
            dir_sa.path(),
            "evidence.json",
            json!({
                "redundant": [31],
                "units": {
                    "7": {"members": [7], "bombcell": "good"},
                    "19": {"members": [19], "bombcell": "good"}
                }
            }),
        );
        let sa_res =
            AutoCurationResult::from_session(&sa_session, None, label_str, Some(dir_sa.path()));
        assert_eq!(sa_res.clusters[0].lineage, ["007"]);
        assert_eq!(
            sa_res.freshness,
            EvidenceFreshness::Partial {
                matched_units: 2,
                total_units: 3
            }
        );
    }

    #[test]
    fn unitrefine_and_llm_unsure_confidence_must_match_sidecar() {
        // 1. `--no-unitrefine` rerun leaves Bombcell-only evidence while session carries src:unitrefine.
        let (dir, session) = auto_session();
        let mut ev: Value = serde_json::from_str(
            &fs::read_to_string(dir.path().join("sorrel_auto/evidence.json")).unwrap(),
        )
        .unwrap();
        ev["units"]["27"] = json!({"members": [27], "bombcell": "good"});
        sidecar(dir.path(), "evidence.json", ev);
        let res = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        let EvidenceFreshness::SessionModified { reasons } = res.freshness else {
            panic!("missing UnitRefine verdict for src:unitrefine must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("UnitRefine")));

        // 2. Contradictory `agree` tag (Bombcell noise vs UnitRefine good at 0.90) must not match.
        let dir_agree = tempfile::tempdir().unwrap();
        let mut session_agree = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_agree.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:unitrefine", "agree", "conf:high"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_agree = sorrel_io::curation_json::read_curation(
            &dir_agree.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_agree = import_commands(&session_agree, &doc_agree, |c| {
            session_agree.label(c).unwrap().as_str()
        })
        .unwrap();
        session_agree
            .dispatch(CurationCommand::batch(cmds_agree).unwrap())
            .unwrap();
        sidecar(
            dir_agree.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "noise", "unitrefine": "good", "unitrefine_probability": 0.90},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                }
            }),
        );
        let res_agree = AutoCurationResult::from_session(
            &session_agree,
            None,
            label_str,
            Some(dir_agree.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_agree.freshness else {
            panic!("agree tag with disagreeing Bombcell/UnitRefine must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("agreement tag")));

        // 3. Reverse source check: Bombcell-only session rejects extra UnitRefine verdict in evidence.
        sidecar(
            dir_agree.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "good", "unitrefine": "good", "unitrefine_probability": 0.90},
                    "19": {"members": [19], "bombcell": "good", "unitrefine": "good", "unitrefine_probability": 0.90},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                }
            }),
        );
        let res_extra_ur = AutoCurationResult::from_session(
            &session_agree,
            None,
            label_str,
            Some(dir_agree.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_extra_ur.freshness else {
            panic!("Bombcell-only cluster must reject extra UnitRefine verdict");
        };
        assert!(reasons.iter().any(|r| r.contains("Cluster 1 UnitRefine")));

        // 4. High-confidence LLM verdict cannot satisfy `review:llm-unsure`.
        let dir2 = tempfile::tempdir().unwrap();
        let mut session2 = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir2.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["mua"], "tags": ["src:bombcell", "src:llm", "review:llm-unsure"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc =
            sorrel_io::curation_json::read_curation(&dir2.path().join("sorrel_auto/curation.json"))
                .unwrap();
        let cmds =
            import_commands(&session2, &doc, |c| session2.label(c).unwrap().as_str()).unwrap();
        session2
            .dispatch(CurationCommand::batch(cmds).unwrap())
            .unwrap();
        sidecar(
            dir2.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "good", "llm": {"label": "mua", "confidence": 0.95, "reasons": []}},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                }
            }),
        );
        let res2 = AutoCurationResult::from_session(&session2, None, label_str, Some(dir2.path()));
        let EvidenceFreshness::SessionModified { reasons } = res2.freshness else {
            panic!("high-confidence LLM verdict cannot satisfy review:llm-unsure");
        };
        assert!(reasons.iter().any(|r| r.contains("review:llm-unsure")));

        // 5. Replacement sidecar adding a confident LLM verdict to a non-LLM `review:disagree` unit
        //    must not report matched.
        let dir_stale_llm = tempfile::tempdir().unwrap();
        let mut session_stale_llm = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_stale_llm.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:unitrefine", "disagree", "review:disagree", "conf:high"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:unitrefine", "agree"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_stale = sorrel_io::curation_json::read_curation(
            &dir_stale_llm.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_stale = import_commands(&session_stale_llm, &doc_stale, |c| {
            session_stale_llm.label(c).unwrap().as_str()
        })
        .unwrap();
        session_stale_llm
            .dispatch(CurationCommand::batch(cmds_stale).unwrap())
            .unwrap();
        sidecar(
            dir_stale_llm.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "mua", "unitrefine": "good", "unitrefine_probability": 0.92,
                           "llm": {"label": "good", "confidence": 0.91, "reasons": ["clean"]}},
                    "19": {"members": [19], "bombcell": "good", "unitrefine": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                }
            }),
        );
        let res_stale_llm = AutoCurationResult::from_session(
            &session_stale_llm,
            None,
            label_str,
            Some(dir_stale_llm.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_stale_llm.freshness else {
            panic!("stale LLM verdict on unit without src:llm must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("without src:llm")));

        // 6. Replacement sidecar adding a finite UnitRefine probability when the run had no conf:* tier.
        sidecar(
            dir_stale_llm.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "mua", "unitrefine": "good", "unitrefine_probability": 0.92},
                    "19": {"members": [19], "bombcell": "good", "unitrefine": "good", "unitrefine_probability": 0.91},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                }
            }),
        );
        let res_extra_conf = AutoCurationResult::from_session(
            &session_stale_llm,
            None,
            label_str,
            Some(dir_stale_llm.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_extra_conf.freshness else {
            panic!("extra UnitRefine probability without conf:* tag must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("Cluster 1 confidence tier")));

        // 7. Foreign unit ID in curation.json (manual_labels or unit_ids) makes the document
        //    unverifiable, names plain IDs, and redacts relative paths.
        let (dir_foreign, session_foreign) = auto_session();
        let mut cur: Value = serde_json::from_str(
            &fs::read_to_string(dir_foreign.path().join("sorrel_auto/curation.json")).unwrap(),
        )
        .unwrap();
        cur["manual_labels"].as_array_mut().unwrap().push(
            json!({"unit_id": "recordings/private.npy", "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}),
        );
        cur["unit_ids"].as_array_mut().unwrap().push(json!(999));
        sidecar(dir_foreign.path(), "curation.json", cur);
        let res_foreign = AutoCurationResult::from_session(
            &session_foreign,
            None,
            label_str,
            Some(dir_foreign.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_foreign.freshness else {
            panic!("curation.json with unknown foreign unit ID must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("999")));
        assert!(
            reasons
                .iter()
                .all(|r| !r.contains("recordings/private.npy")),
            "relative path in unknown ID leaked: {reasons:?}"
        );

        // 8. geometry_ok == false without review:geometry and Bombcell non_soma without non-somatic.
        let (dir_geom, session_geom) = auto_session();
        let mut ev_geom: Value = serde_json::from_str(
            &fs::read_to_string(dir_geom.path().join("sorrel_auto/evidence.json")).unwrap(),
        )
        .unwrap();
        ev_geom["geometry_ok"] = json!(false);
        sidecar(dir_geom.path(), "evidence.json", ev_geom.clone());
        let res_geom =
            AutoCurationResult::from_session(&session_geom, None, label_str, Some(dir_geom.path()));
        let EvidenceFreshness::SessionModified { reasons } = res_geom.freshness else {
            panic!("geometry_ok=false without review:geometry must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("review:geometry")));

        ev_geom["geometry_ok"] = json!(true);
        ev_geom["units"]["27"]["bombcell"] = json!("non_soma_good");
        sidecar(dir_geom.path(), "evidence.json", ev_geom);
        let res_ns =
            AutoCurationResult::from_session(&session_geom, None, label_str, Some(dir_geom.path()));
        let EvidenceFreshness::SessionModified { reasons } = res_ns.freshness else {
            panic!("non_soma Bombcell record without non-somatic tag must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("non-somatic")));

        // 9. Removing `evidence.merges` on an accepted non-consensus merge without `review:merge`
        //    must not report matched even when the unit has its own LLM verdict.
        let (dir_missing_merge, session_missing_merge) = auto_session();
        let mut ev_missing: Value = serde_json::from_str(
            &fs::read_to_string(dir_missing_merge.path().join("sorrel_auto/evidence.json"))
                .unwrap(),
        )
        .unwrap();
        ev_missing["merges"] = json!([]);
        sidecar(dir_missing_merge.path(), "evidence.json", ev_missing);
        let res_missing_merge = AutoCurationResult::from_session(
            &session_missing_merge,
            None,
            label_str,
            Some(dir_missing_merge.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_missing_merge.freshness else {
            panic!(
                "missing merge proposal on non-consensus merge without review:merge must not match"
            );
        };
        assert!(reasons.iter().any(|r| r.contains("review:merge")));

        // 10. Flipping a vetoed merge verdict (`merge: false`) to a confident approval (`merge: true`)
        //     for an unmerged `review:merge` + `src:llm` pair must not report matched.
        let dir_veto_flip = tempfile::tempdir().unwrap();
        let mut session_veto_flip = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_veto_flip.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_vf = sorrel_io::curation_json::read_curation(
            &dir_veto_flip.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_vf = import_commands(&session_veto_flip, &doc_vf, |c| {
            session_veto_flip.label(c).unwrap().as_str()
        })
        .unwrap();
        session_veto_flip
            .dispatch(CurationCommand::batch(cmds_vf).unwrap())
            .unwrap();
        sidecar(
            dir_veto_flip.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "good"},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                },
                "merges": [
                    {"units": [14, 19], "verdict": {"merge": true, "confidence": 0.95, "reasons": ["same neuron"]}}
                ]
            }),
        );
        let res_vf = AutoCurationResult::from_session(
            &session_veto_flip,
            None,
            label_str,
            Some(dir_veto_flip.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_vf.freshness else {
            panic!("confident merge approval on unmerged units must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("unmerged despite")));

        // 11. Invalid entries (`-1`, `null`) in `curation.json.unit_ids` make it unverifiable.
        let (dir_bad_uid, session_bad_uid) = auto_session();
        let mut cur_bad: Value = serde_json::from_str(
            &fs::read_to_string(dir_bad_uid.path().join("sorrel_auto/curation.json")).unwrap(),
        )
        .unwrap();
        cur_bad["unit_ids"].as_array_mut().unwrap().push(json!(-1));
        cur_bad["unit_ids"]
            .as_array_mut()
            .unwrap()
            .push(Value::Null);
        sidecar(dir_bad_uid.path(), "curation.json", cur_bad);
        let res_bad_uid = AutoCurationResult::from_session(
            &session_bad_uid,
            None,
            label_str,
            Some(dir_bad_uid.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_bad_uid.freshness else {
            panic!("invalid entries in unit_ids must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("invalid unit_id")));

        // 12. Duplicate/conflicting merge verdicts for the same pair must not report matched.
        let (dir_dup, session_dup) = auto_session();
        let mut ev_dup: Value = serde_json::from_str(
            &fs::read_to_string(dir_dup.path().join("sorrel_auto/evidence.json")).unwrap(),
        )
        .unwrap();
        ev_dup["merges"].as_array_mut().unwrap().push(json!({
            "units": [14, 19],
            "verdict": {"merge": false, "confidence": 0.95, "reasons": ["separate"]}
        }));
        sidecar(dir_dup.path(), "evidence.json", ev_dup);
        let res_dup =
            AutoCurationResult::from_session(&session_dup, None, label_str, Some(dir_dup.path()));
        let EvidenceFreshness::SessionModified { reasons } = res_dup.freshness else {
            panic!("conflicting merge verdicts for the same pair must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("duplicate/conflicting")));

        // 13. Confident merge veto on unmerged Bombcell-only units without `src:llm` + `review:merge`.
        let dir_veto_missing = tempfile::tempdir().unwrap();
        let mut session_vm = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_veto_missing.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_vm = sorrel_io::curation_json::read_curation(
            &dir_veto_missing.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_vm = import_commands(&session_vm, &doc_vm, |c| {
            session_vm.label(c).unwrap().as_str()
        })
        .unwrap();
        session_vm
            .dispatch(CurationCommand::batch(cmds_vm).unwrap())
            .unwrap();
        sidecar(
            dir_veto_missing.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "good"},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                },
                "merges": [
                    {"units": [14, 19], "verdict": {"merge": false, "confidence": 0.95, "reasons": ["separate"]}}
                ]
            }),
        );
        let res_vm = AutoCurationResult::from_session(
            &session_vm,
            None,
            label_str,
            Some(dir_veto_missing.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_vm.freshness else {
            panic!("confident veto on Bombcell-only units must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("merge veto without")));

        // 14. Empty `unit_ids: []` roster contradicting populated `manual_labels`.
        let (dir_roster, session_roster) = auto_session();
        let mut cur_roster: Value = serde_json::from_str(
            &fs::read_to_string(dir_roster.path().join("sorrel_auto/curation.json")).unwrap(),
        )
        .unwrap();
        cur_roster["unit_ids"] = json!([]);
        sidecar(dir_roster.path(), "curation.json", cur_roster);
        let res_roster = AutoCurationResult::from_session(
            &session_roster,
            None,
            label_str,
            Some(dir_roster.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_roster.freshness else {
            panic!("empty unit_ids roster contradicting manual_labels must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("unit_ids roster")));

        // 15. Unmerged units with unit LLM verdicts + `review:merge` must require a confident merge veto.
        let dir_rm = tempfile::tempdir().unwrap();
        let mut session_rm = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_rm.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:llm", "review:merge"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:llm", "review:merge"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_rm = sorrel_io::curation_json::read_curation(
            &dir_rm.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_rm = import_commands(&session_rm, &doc_rm, |c| {
            session_rm.label(c).unwrap().as_str()
        })
        .unwrap();
        session_rm
            .dispatch(CurationCommand::batch(cmds_rm).unwrap())
            .unwrap();
        for merges_val in [
            json!([]),
            json!([{"units": [14, 19], "verdict": {"merge": false, "confidence": 0.50, "reasons": ["unsure"]}}]),
        ] {
            sidecar(
                dir_rm.path(),
                "evidence.json",
                json!({
                    "units": {
                        "14": {"members": [14], "llm": {"label": "good", "confidence": 0.90, "reasons": ["clean"]}},
                        "19": {"members": [19], "llm": {"label": "good", "confidence": 0.90, "reasons": ["clean"]}},
                        "27": {"members": [27], "bombcell": "good"},
                        "31": {"members": [31], "bombcell": "good"}
                    },
                    "merges": merges_val
                }),
            );
            let res_rm =
                AutoCurationResult::from_session(&session_rm, None, label_str, Some(dir_rm.path()));
            let EvidenceFreshness::SessionModified { reasons } = res_rm.freshness else {
                panic!("unmerged review:merge without confident veto must not report matched");
            };
            assert!(reasons
                .iter()
                .any(|r| r.contains("review:merge without a confident sidecar merge veto")));
        }

        // 16. Duplicate/conflicting unit evidence for the same members must not report matched.
        let (dir_dup_unit, session_dup_unit) = auto_session();
        let mut ev_dup_unit: Value = serde_json::from_str(
            &fs::read_to_string(dir_dup_unit.path().join("sorrel_auto/evidence.json")).unwrap(),
        )
        .unwrap();
        ev_dup_unit["units"].as_object_mut().unwrap().insert(
            "27_dup".into(),
            json!({"members": [27], "bombcell": "noise"}),
        );
        sidecar(dir_dup_unit.path(), "evidence.json", ev_dup_unit);
        let res_dup_unit = AutoCurationResult::from_session(
            &session_dup_unit,
            None,
            label_str,
            Some(dir_dup_unit.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_dup_unit.freshness else {
            panic!("duplicate/conflicting unit evidence must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("duplicate/conflicting sidecar unit evidence")));

        // 17. Missing `unit_ids` key altogether in v2 auto curation.json must not report matched.
        let (dir_no_roster, session_no_roster) = auto_session();
        let mut cur_no_roster: Value = serde_json::from_str(
            &fs::read_to_string(dir_no_roster.path().join("sorrel_auto/curation.json")).unwrap(),
        )
        .unwrap();
        cur_no_roster.as_object_mut().unwrap().remove("unit_ids");
        sidecar(dir_no_roster.path(), "curation.json", cur_no_roster);
        let res_no_roster = AutoCurationResult::from_session(
            &session_no_roster,
            None,
            label_str,
            Some(dir_no_roster.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_no_roster.freshness else {
            panic!("missing unit_ids key in auto curation.json must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("missing its unit_ids roster")));

        // 18. Preset-consensus merge with sidecar LLM merge adjudication cannot come from `sorrel auto`.
        let dir_cons = tempfile::tempdir().unwrap();
        let mut session_cons = Session::in_memory(build_demo_sandbox());
        let cons_tags = [
            "src:bombcell",
            "merged:slay",
            "merged:similarity",
            "merged:consensus",
        ];
        sidecar(
            dir_cons.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": cons_tags}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": cons_tags}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [{"unit_ids": [14, 19]}], "splits": [], "removed": [],
            }),
        );
        let doc_cons = sorrel_io::curation_json::read_curation(
            &dir_cons.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_cons = import_commands(&session_cons, &doc_cons, |c| {
            session_cons.label(c).unwrap().as_str()
        })
        .unwrap();
        session_cons
            .dispatch(CurationCommand::batch(cmds_cons).unwrap())
            .unwrap();
        sidecar(
            dir_cons.path(),
            "evidence.json",
            json!({
                "units": {
                    "41": {"members": [14, 19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                },
                "merges": [
                    {"units": [14, 19], "verdict": {"merge": true, "confidence": 0.92, "reasons": ["same"]}}
                ]
            }),
        );
        let res_cons =
            AutoCurationResult::from_session(&session_cons, None, label_str, Some(dir_cons.path()));
        let EvidenceFreshness::SessionModified { reasons } = res_cons.freshness else {
            panic!("preset-consensus merge with LLM merge adjudication must not report matched");
        };
        assert!(reasons.iter().any(|r| r.contains("preset-consensus merge")));

        // 19. Unmerged pair with weak (0.50) merge veto and no `review:merge` cannot come from `sorrel auto`.
        let dir_weak = tempfile::tempdir().unwrap();
        let mut session_weak = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_weak.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_weak = sorrel_io::curation_json::read_curation(
            &dir_weak.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_weak = import_commands(&session_weak, &doc_weak, |c| {
            session_weak.label(c).unwrap().as_str()
        })
        .unwrap();
        session_weak
            .dispatch(CurationCommand::batch(cmds_weak).unwrap())
            .unwrap();
        sidecar(
            dir_weak.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "good"},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                },
                "merges": [
                    {"units": [14, 19], "verdict": {"merge": false, "confidence": 0.50, "reasons": ["unsure"]}}
                ]
            }),
        );
        let res_weak =
            AutoCurationResult::from_session(&session_weak, None, label_str, Some(dir_weak.path()));
        let EvidenceFreshness::SessionModified { reasons } = res_weak.freshness else {
            panic!("unmerged pair with weak 0.50 veto must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("unmerged despite a non-vetoed sidecar merge proposal")));

        // 20. Redundant unit cannot participate in a merge veto proposal.
        let dir_red = tempfile::tempdir().unwrap();
        let mut session_red = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_red.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                    {"unit_id": 31, "labels": {"quality": ["noise"], "tags": ["redundant", "src:spikeinterface", "src:llm", "review:merge"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_red = sorrel_io::curation_json::read_curation(
            &dir_red.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_red = import_commands(&session_red, &doc_red, |c| {
            session_red.label(c).unwrap().as_str()
        })
        .unwrap();
        session_red
            .dispatch(CurationCommand::batch(cmds_red).unwrap())
            .unwrap();
        sidecar(
            dir_red.path(),
            "evidence.json",
            json!({
                "redundant": [31],
                "units": {
                    "14": {"members": [14], "bombcell": "good"},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"}
                },
                "merges": [
                    {"units": [27, 31], "verdict": {"merge": false, "confidence": 0.95, "reasons": ["separate"]}}
                ]
            }),
        );
        let res_red =
            AutoCurationResult::from_session(&session_red, None, label_str, Some(dir_red.path()));
        let EvidenceFreshness::SessionModified { reasons } = res_red.freshness else {
            panic!("redundant unit in a merge veto must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("redundant unit in a merge")));

        // 21. Overlapping confident vetoes `[14, 19]` and `[19, 27]` cannot come from `resolve_groups`.
        let dir_ov = tempfile::tempdir().unwrap();
        let mut session_ov = Session::in_memory(build_demo_sandbox());
        sidecar(
            dir_ov.path(),
            "curation.json",
            json!({
                "format_version": "2",
                "unit_ids": [14, 19, 27, 31],
                "manual_labels": [
                    {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                    {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                    {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                    {"unit_id": 31, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}}
                ],
                "merges": [], "splits": [], "removed": [],
            }),
        );
        let doc_ov = sorrel_io::curation_json::read_curation(
            &dir_ov.path().join("sorrel_auto/curation.json"),
        )
        .unwrap();
        let cmds_ov = import_commands(&session_ov, &doc_ov, |c| {
            session_ov.label(c).unwrap().as_str()
        })
        .unwrap();
        session_ov
            .dispatch(CurationCommand::batch(cmds_ov).unwrap())
            .unwrap();
        sidecar(
            dir_ov.path(),
            "evidence.json",
            json!({
                "units": {
                    "14": {"members": [14], "bombcell": "good"},
                    "19": {"members": [19], "bombcell": "good"},
                    "27": {"members": [27], "bombcell": "good"},
                    "31": {"members": [31], "bombcell": "good"}
                },
                "merges": [
                    {"units": [14, 19], "verdict": {"merge": false, "confidence": 0.95, "reasons": ["separate"]}},
                    {"units": [19, 27], "verdict": {"merge": false, "confidence": 0.95, "reasons": ["separate"]}}
                ]
            }),
        );
        let res_ov =
            AutoCurationResult::from_session(&session_ov, None, label_str, Some(dir_ov.path()));
        let EvidenceFreshness::SessionModified { reasons } = res_ov.freshness else {
            panic!("overlapping unmerged vetoes must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("overlapping or duplicate merge proposals")));

        // 22. Extra unit evidence record referencing a redundant unit (e.g. `members: [27, 31]`).
        let (dir_red_unit, session_red_unit) = auto_session();
        let mut ev_red_unit: Value = serde_json::from_str(
            &fs::read_to_string(dir_red_unit.path().join("sorrel_auto/evidence.json")).unwrap(),
        )
        .unwrap();
        ev_red_unit["units"].as_object_mut().unwrap().insert(
            "99".into(),
            json!({"members": [27, 31], "bombcell": "good"}),
        );
        sidecar(dir_red_unit.path(), "evidence.json", ev_red_unit);
        let res_red_unit = AutoCurationResult::from_session(
            &session_red_unit,
            None,
            label_str,
            Some(dir_red_unit.path()),
        );
        let EvidenceFreshness::SessionModified { reasons } = res_red_unit.freshness else {
            panic!("extra unit evidence referencing a redundant unit must not report matched");
        };
        assert!(reasons
            .iter()
            .any(|r| r.contains("redundant unit in unit evidence")));
    }

    #[test]
    fn post_auto_merge_retag_does_not_forge_historical_consensus() {
        let (dir, mut session) = auto_session();
        let mut tags = session.tags(ClusterId(0)).to_vec();
        tags.push("merged:consensus".into());
        tags.push("merged:fake_preset".into());
        session
            .dispatch(CurationCommand::Tag {
                cluster: ClusterId(0),
                tags,
            })
            .unwrap();
        let result = AutoCurationResult::from_session(&session, None, label_str, Some(dir.path()));
        assert!(!result.merges[0].consensus);
        assert_eq!(result.merges[0].presets, ["slay"]);
    }

    #[test]
    fn host_path_redaction_preserves_scientific_slashes() {
        for path in [
            "/home/private/recording",
            "see /tmp/foo bar/baz.npy",
            "C:\\Users\\can\\spikes",
            "C:/Users/can/spikes",
            "~/recordings/mouse1",
            "./local/file",
            "../parent/file",
            "file:///data/rec.dat",
            "see recordings/private.npy",
            "check sorrel_auto/evidence.json.",
            "nested data/mouse1/ks4",
            "review:/tmp/secret",
            "review:recordings/private.npy",
        ] {
            assert!(contains_host_path(path), "expected path redaction: {path}");
        }
        for prose in [
            "firing rate 12.5 spikes/s",
            "peak/trough ratio = 0.85",
            "amplitude 45 µV/ms",
            "Bombcell/UnitRefine agree",
            "good/MUA border",
            "waveform/ACG clean",
            "1/2.5 ms refractory ratio",
            "SpikeInterface/UnitRefine_sua_mua_classifier",
            "ratio 3/4.",
        ] {
            assert!(
                !contains_host_path(prose),
                "scientific slash should stay readable: {prose}"
            );
        }
    }
}
