//! JSON records from a Janus bundle. Unknown fields do not change v1 semantics.

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::{hash_map::Entry, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, ErrorKind};
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub producer: Producer,
    pub sampling_rate_hz: f64,
    pub n_channels: u32,
    pub channel_positions_um: Vec<[f64; 3]>,
    pub channel_groups: Vec<String>,
    pub views: Views,
    pub template_window: TemplateWindow,
    #[serde(default)]
    pub capabilities: Value,
    pub invariants: Invariants,
}

#[derive(Debug, Deserialize)]
pub struct Producer {
    pub name: String,
    pub version: Option<String>,
    pub git_rev: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct Views {
    pub spike_band: SpikeBand,
    #[serde(default)]
    pub cmr: Cmr,
}

#[derive(Debug, Deserialize)]
pub struct SpikeBand {
    pub dtype: String,
    pub scale_uv: f64,
    pub available: bool,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Cmr {
    pub dtype: String,
    pub derived_on_gpu: bool,
    pub available: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub struct TemplateWindow {
    pub pre_samples: usize,
    pub post_samples: usize,
    pub n_samples: usize,
}

#[derive(Debug, Deserialize)]
pub struct Invariants {
    pub events_sha256: String,
    pub templates_sha256: String,
    pub residual_l2_by_segment: Vec<f64>,
}

impl Manifest {
    pub(super) fn validate(&self, n_segments: usize) -> Result<()> {
        ensure!(self.schema == super::SCHEMA, "unsupported Janus schema");
        let rate = self.sampling_rate_hz as f32;
        ensure!(rate.is_finite() && rate > 0.0, "invalid sampling_rate_hz");
        ensure!(
            self.n_channels > 0
                && self.channel_positions_um.len() == self.n_channels as usize
                && self.channel_groups.len() == self.n_channels as usize,
            "Janus channel metadata does not match n_channels"
        );
        let spike_band = &self.views.spike_band;
        ensure!(
            spike_band.available && spike_band.dtype == "float32" && spike_band.scale_uv == 1.0,
            "Janus requires available float32 spike_band in µV"
        );
        let w = self.template_window;
        ensure!(
            w.n_samples > 0
                && w.n_samples <= isize::MAX as usize / std::mem::size_of::<f32>()
                && w.pre_samples == w.n_samples / 2
                && w.post_samples == w.n_samples - w.pre_samples,
            "invalid template_window"
        );
        let norms = &self.invariants.residual_l2_by_segment;
        ensure!(
            norms.len() == n_segments && norms.iter().all(|&x| x >= 0.0),
            "invalid residual_l2_by_segment"
        );
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
pub struct Segment {
    pub segment_id: u32,
    pub n_samples: u64,
    /// Global tick at which this segment starts in the concatenated display.
    pub start_sample: u64,
    pub path: PathBuf,
}

#[derive(Debug, Deserialize)]
pub struct TemplateVersion {
    pub template_version_idx: u32,
    pub unit_idx: u32,
    pub unit_id: String,
    pub template_version: String,
    #[serde(default)]
    pub origin: String,
}

/// One fitted event. Wire floats are promoted exactly; JSON alternatives retain f64.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Event {
    pub event_id: i64,
    #[serde(skip)]
    pub segment_id: u32,
    /// Local integer tick, not shifted by the fractional offset or segment start.
    pub sample_index: u64,
    pub fractional_offset: f64,
    pub amplitude_rel: f64,
    pub unit_idx: u32,
    pub template_version_idx: u32,
    /// -1 for an isolated event.
    #[serde(skip)]
    pub component_id: i64,
    #[serde(default)]
    pub flags: u16,
}

impl Event {
    pub const AMBIGUOUS: u16 = 1;
    pub const TRUNCATED: u16 = 2;
    pub const CROSS_GROUP_CANDIDATE: u16 = 4;
    pub const USER_PINNED: u16 = 8;
    pub const RESCUED_PENDING_REFIT: u16 = 16;

    pub(super) fn validate(&self, segment: &Segment, versions: &[TemplateVersion]) -> Result<()> {
        ensure!(
            self.segment_id == segment.segment_id && self.sample_index < segment.n_samples,
            "event {} outside segment {}",
            self.event_id,
            segment.segment_id
        );
        ensure!(
            versions
                .get(self.template_version_idx as usize)
                .is_some_and(|v| v.unit_idx == self.unit_idx),
            "invalid template version or unit for event {}",
            self.event_id
        );
        ensure!(
            self.amplitude_rel.is_finite() && self.fractional_offset.is_finite(),
            "non-finite fit for event {}",
            self.event_id
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Component {
    pub component_id: i64,
    pub segment_id: u32,
    pub t_start: u64,
    pub t_stop: u64,
    pub status: String,
    pub ambiguity_margin: Option<f64>,
    pub unexplained_residual_energy: f64,
    pub n_primary_seeds: u32,
    pub selected_alternative_idx: Option<u32>,
    pub alternatives: Vec<Alternative>,
    pub rejected: Vec<Rejection>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
pub struct Alternative {
    /// Inherited even for an alternative with no events.
    #[serde(skip)]
    pub component_id: i64,
    #[serde(skip)]
    pub segment_id: u32,
    pub alt_idx: u32,
    /// Older v1 bundles only stored alternatives that could be replayed.
    #[serde(default = "default_true")]
    pub replayable: bool,
    pub score: Option<f64>,
    pub loss_delta: Option<f64>,
    pub seed_ids: Vec<i64>,
    #[serde(default)]
    pub events: Vec<Event>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Rejection {
    pub seed_id: i64,
    pub reason: String,
    pub unit_idx: u32,
    pub template_version_idx: u32,
    pub sample_index: u64,
    pub fractional_offset: f64,
    pub amplitude_rel: f64,
    pub singleton_loss_delta: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Note {
    pub seq: Option<u64>,
    pub target_kind: String,
    pub target_id: Value,
    pub text: String,
    #[serde(default)]
    pub metadata: Value,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
    /// SetNote envelope, including author, timestamp, class and additive fields.
    #[serde(skip)]
    pub journal: Option<Map<String, Value>>,
}

// A materialized note may contain only part of the journal payload.
fn merge_fields(into: &mut Map<String, Value>, fields: Map<String, Value>, seq: u64) -> Result<()> {
    for (key, value) in fields {
        if let Some(existing) = into.get(&key) {
            ensure!(*existing == value, "conflicting SetNote {key} at seq {seq}");
        } else {
            into.insert(key, value);
        }
    }
    Ok(())
}

fn merge_materialized(
    note: &mut Note,
    metadata: Value,
    extra: Map<String, Value>,
    seq: u64,
) -> Result<()> {
    match (&mut note.metadata, metadata) {
        (into @ Value::Null, value) => *into = value,
        (_, Value::Null) => {}
        (Value::Object(into), Value::Object(fields)) => merge_fields(into, fields, seq)?,
        (a, b) => ensure!(*a == b, "conflicting SetNote metadata at seq {seq}"),
    }
    merge_fields(&mut note.extra, extra, seq)
}

fn lines(path: &Path, mut visit: impl FnMut(usize, &str) -> Result<()>) -> Result<()> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("open {}", path.display())),
    };
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if !line.trim().is_empty() {
            visit(i + 1, &line).with_context(|| format!("{}:{}", path.display(), i + 1))?;
        }
    }
    Ok(())
}

pub(super) fn read_notes(root: &Path) -> Result<Vec<Note>> {
    let mut notes = Vec::new();
    let mut by_seq = HashMap::new();
    lines(&root.join("notes.jsonl"), |_, line| {
        let note: Note = serde_json::from_str(line)?;
        if let Some(seq) = note.seq {
            match by_seq.entry(seq) {
                Entry::Occupied(entry) => {
                    ensure!(
                        notes[*entry.get()] == note,
                        "conflicting SetNote at seq {seq}"
                    );
                    return Ok(());
                }
                Entry::Vacant(entry) => {
                    entry.insert(notes.len());
                }
            }
        }
        notes.push(note);
        Ok(())
    })?;
    // Compare repeats against the first journal payload, not a union with notes.jsonl.
    let mut pending_fields = Vec::new();
    let journal = root.join("curation_journal.jsonl");
    lines(&journal, |row, line| {
        let mut envelope: Map<String, Value> = serde_json::from_str(line)?;
        if envelope.get("kind").and_then(Value::as_str) != Some("SetNote") {
            return Ok(());
        }
        let seq = envelope
            .get("seq")
            .and_then(Value::as_u64)
            .context("missing SetNote seq")?;
        let payload = envelope
            .remove("payload")
            .context("missing SetNote payload")?;
        if let Some(payload_seq) = payload.get("seq") {
            ensure!(
                payload_seq.as_u64() == Some(seq),
                "conflicting SetNote payload.seq at seq {seq}"
            );
        }
        let mut note: Note = serde_json::from_value(payload)?;
        note.seq = Some(seq);
        note.journal = Some(envelope);
        if let Some(&i) = by_seq.get(&seq) {
            let mirror = &mut notes[i];
            if mirror.journal.is_some() {
                ensure!(*mirror == note, "conflicting SetNote at seq {seq}");
                return Ok(());
            }
            ensure!(
                mirror.target_kind == note.target_kind
                    && mirror.target_id == note.target_id
                    && mirror.text == note.text,
                "conflicting SetNote at seq {seq}"
            );
            let materialized = std::mem::replace(mirror, note);
            let Note {
                metadata, extra, ..
            } = materialized;
            if !metadata.is_null() || !extra.is_empty() {
                pending_fields.push((i, row, seq, metadata, extra));
            }
        } else {
            by_seq.insert(seq, notes.len());
            notes.push(note);
        }
        Ok(())
    })?;
    for (i, row, seq, metadata, extra) in pending_fields {
        merge_materialized(&mut notes[i], metadata, extra, seq)
            .with_context(|| format!("{}:{row}", journal.display()))?;
    }
    Ok(notes)
}
