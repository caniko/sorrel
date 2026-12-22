//! Janus v1 curation log. The applied path, not Sorrel's undo tree, is the wire history.

use crate::{CommandClass, CurationCommand, NoteTarget, PhyLabelOp};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sorrel_io::janus::Note;
use sorrel_io::GenerativeProvider;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

#[path = "bundle_files.rs"]
mod files;
pub(crate) use files::BundleSource;
use files::{Sidecar, JOURNAL, NOTES};

/// The API accepts shorthand; on disk only the canonical names are legal.
pub fn decode_command(kind: &str, payload: Value) -> Result<CurationCommand> {
    let kind = match kind {
        "label" | "label_unit" => "LabelUnit",
        "merge" | "merge_units" => "MergeUnits",
        "split" | "split_unit" => "SplitUnit",
        "select_alternative" => "SelectAlternative",
        "resolve_duplicate" => "ResolveDuplicate",
        "set_note" => "SetNote",
        "promote_abstention" => "PromoteAbstention",
        "request_rescue_spike" => "RequestRescueSpike",
        "request_delete_event" => "RequestDeleteEvent",
        "apply_refit_patch" => "ApplyRefitPatch",
        other => other,
    };
    if kind == "SetNote" {
        // A bare command cannot carry metadata. Only a record retains it.
        ensure!(
            payload.as_object().is_some_and(|p| p.len() == 3),
            "expected SetNote target_kind, target_id and text"
        );
    }
    decode(kind, &payload)
}

fn field<'a, T: Deserialize<'a>>(payload: &'a Value, key: &str) -> Result<T> {
    let value = payload.get(key).with_context(|| format!("missing {key}"))?;
    T::deserialize(value).with_context(|| format!("invalid {key}"))
}

fn decode(kind: &str, payload: &Value) -> Result<CurationCommand> {
    let fields = payload.as_object().context("expected a payload object")?;
    // Require every key, including nullable keys. Decode directly to the Rust
    // field type so even very large event IDs never pass through a float.
    macro_rules! command {
        ($variant:ident { $($key:ident),+ $(,)? }) => {{
            let keys = [$(stringify!($key)),+];
            ensure!(fields.len() == keys.len(), "expected {kind} fields {keys:?}");
            CurationCommand::$variant { $($key: field(payload, stringify!($key))?),+ }
        }};
    }
    let cmd = match kind {
        "LabelUnit" => {
            ensure!(fields.len() == 2, "expected unit_idx and label");
            CurationCommand::LabelUnit {
                unit_idx: field(payload, "unit_idx")?,
                label: match field(payload, "label")? {
                    "good" => PhyLabelOp::SetGood,
                    "mua" => PhyLabelOp::SetMua,
                    "noise" => PhyLabelOp::SetNoise,
                    "unsorted" => PhyLabelOp::SetUnsorted,
                    other => bail!("invalid label {other:?}"),
                },
            }
        }
        "MergeUnits" => command!(MergeUnits {
            source_unit_idxs,
            target_unit_idx
        }),
        "SplitUnit" => command!(SplitUnit {
            source_unit_idx,
            event_ids,
            new_unit_idx
        }),
        "SelectAlternative" => command!(SelectAlternative {
            component_id,
            alt_idx
        }),
        "ResolveDuplicate" => {
            ensure!(
                payload["mode"].is_string(),
                "expected a duplicate mode string"
            );
            command!(ResolveDuplicate {
                component_id,
                keep_event_ids,
                drop_event_ids,
                mode
            })
        }
        "SetNote" => {
            ensure!(
                payload["target_kind"].is_string(),
                "expected a note target kind string"
            );
            CurationCommand::SetNote {
                target: NoteTarget::deserialize(payload).context("invalid SetNote target")?,
                text: field(payload, "text")?,
            }
        }
        "PromoteAbstention" => command!(PromoteAbstention {
            component_id,
            rejected_seed_id,
            target_unit_idx,
        }),
        "RequestRescueSpike" => command!(RequestRescueSpike {
            segment_id,
            sample_index,
            channel_hint,
            target_unit_idx,
        }),
        "RequestDeleteEvent" => command!(RequestDeleteEvent { event_id }),
        "ApplyRefitPatch" => command!(ApplyRefitPatch {
            refit_id,
            component_id,
            replaced_event_ids,
            new_events,
            new_residual_l2,
            patch_sha256,
        }),
        _ => bail!("unknown Janus v1 command {kind:?}"),
    };
    check_patch(&cmd)?;
    Ok(cmd)
}

fn check_patch(cmd: &CurationCommand) -> Result<()> {
    if let CurationCommand::ApplyRefitPatch {
        refit_id,
        new_events,
        new_residual_l2,
        patch_sha256,
        ..
    } = cmd
    {
        ensure!(!refit_id.trim().is_empty(), "missing refit_id");
        ensure!(
            patch_sha256.len() == 64 && patch_sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid patch_sha256"
        );
        ensure!(
            new_events
                .iter()
                .map(|e| (e.segment_id, e.sample_index, e.event_id))
                .is_sorted(),
            "patch events not in wire order"
        );
        // serde_json would otherwise serialize a non-finite float as null.
        ensure!(
            new_residual_l2.is_finite() && *new_residual_l2 >= 0.0,
            "invalid new_residual_l2"
        );
        for event in new_events {
            ensure!(
                event.fractional_offset.is_finite() && event.amplitude_rel.is_finite(),
                "non-finite fit for event {}",
                event.event_id
            );
            for key in event.extra.keys() {
                ensure!(
                    !matches!(
                        key.as_str(),
                        "event_id"
                            | "segment_id"
                            | "sample_index"
                            | "fractional_offset"
                            | "amplitude_rel"
                            | "unit_idx"
                            | "template_version_idx"
                            | "component_id"
                            | "flags"
                    ),
                    "duplicate event field {key}"
                );
            }
        }
    }
    Ok(())
}

/// Encode only Janus commands. The label and note have a different JSON shape
/// from the corresponding Rust fields; other payloads match the variant exactly.
pub fn encode_command(cmd: &CurationCommand) -> Result<(String, Value)> {
    match cmd {
        CurationCommand::LabelUnit { unit_idx, label } => {
            let label = match label {
                PhyLabelOp::SetGood => "good",
                PhyLabelOp::SetMua => "mua",
                PhyLabelOp::SetNoise => "noise",
                PhyLabelOp::SetUnsorted => "unsorted",
            };
            Ok((
                "LabelUnit".into(),
                json!({"unit_idx": unit_idx, "label": label}),
            ))
        }
        CurationCommand::SetNote { target, text } => {
            let mut payload = serde_json::to_value(target)?;
            payload["text"] = Value::String(text.clone());
            Ok(("SetNote".into(), payload))
        }
        _ => {
            ensure!(cmd.is_bundle_command(), "not a Janus v1 command");
            check_patch(cmd)?;
            let Value::Object(tagged) = serde_json::to_value(cmd)? else {
                bail!("expected a tagged Janus command");
            };
            tagged.into_iter().next().context("missing command kind")
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BundleRecord {
    pub seq: u64,
    pub timestamp_utc: String,
    pub author: String,
    #[serde(deserialize_with = "read_class")]
    pub class: CommandClass,
    pub kind: String,
    #[serde(deserialize_with = "read_payload")]
    pub payload: Value,
}

// A unit enum's default JSON decoder also accepts {"physical": null}.
fn read_class<'de, D: serde::Deserializer<'de>>(d: D) -> Result<CommandClass, D::Error> {
    let text = String::deserialize(d)?;
    CommandClass::deserialize(serde::de::value::StrDeserializer::new(&text))
}

// Parsing straight into Value would silently accept two different event IDs
// under the same payload key and use only the last one.
fn read_payload<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Value, D::Error> {
    struct Payload;
    impl<'de> serde::de::Visitor<'de> for Payload {
        type Value = Value;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a Janus payload object")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut fields: A) -> Result<Value, A::Error> {
            let mut payload = Map::new();
            while let Some((key, value)) = fields.next_entry()? {
                if payload.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate payload key"));
                }
            }
            Ok(Value::Object(payload))
        }
    }
    d.deserialize_map(Payload)
}

impl BundleRecord {
    pub fn new(seq: u64, author: &str, cmd: &CurationCommand) -> Result<Self> {
        let (kind, payload) = encode_command(cmd)?;
        Ok(Self {
            seq,
            timestamp_utc: jiff::Timestamp::now().to_string(),
            author: author.into(),
            class: cmd.class(),
            kind,
            payload,
        })
    }

    fn validate_envelope(&self, class: CommandClass) -> Result<()> {
        ensure!(self.class == class, "incorrect class for {}", self.kind);
        let t = &self.timestamp_utc;
        ensure!(
            t.as_bytes().get(10) == Some(&b'T')
                && (t.ends_with('Z') || t.ends_with("+00:00") || t.ends_with("-00:00"))
                && t.parse::<jiff::Timestamp>().is_ok(),
            "invalid timestamp_utc {t:?}"
        );
        Ok(())
    }

    /// Historical string unit names require resolution against template_versions
    /// by the session. `note()` exposes those targets without normalizing them.
    pub fn command(&self) -> Result<CurationCommand> {
        if self.kind == "SetNote" && self.payload.as_object().is_some_and(|p| p.len() > 3) {
            self.note()?;
        }
        let cmd = decode(&self.kind, &self.payload)?;
        self.validate_envelope(cmd.class())?;
        Ok(cmd)
    }

    pub fn note(&self) -> Result<Option<Note>> {
        if self.kind != "SetNote" {
            return Ok(None);
        }
        self.validate_envelope(CommandClass::Topological)?;
        ensure!(self.payload.is_object(), "expected SetNote payload object");
        if let Some(seq) = self.payload.get("seq") {
            ensure!(
                seq.as_u64() == Some(self.seq),
                "conflicting SetNote payload.seq at seq {}",
                self.seq
            );
        }
        let mut note = Note::deserialize(&self.payload)?;
        check_target(&note)?;
        let mut envelope = note.journal.take().unwrap_or_default();
        for (key, value) in [
            ("seq", self.seq.into()),
            ("timestamp_utc", self.timestamp_utc.clone().into()),
            ("author", self.author.clone().into()),
            ("class", serde_json::to_value(self.class)?),
            ("kind", self.kind.clone().into()),
        ] {
            if let Some(other) = envelope.get(key) {
                ensure!(
                    *other == value,
                    "conflicting SetNote {key} at seq {}",
                    self.seq
                );
            } else {
                envelope.insert(key.into(), value);
            }
        }
        for (key, value) in &envelope {
            if let Some(other) = note.extra.get(key) {
                ensure!(
                    other == value,
                    "conflicting SetNote {key} at seq {}",
                    self.seq
                );
            }
        }
        note.seq = Some(self.seq);
        note.journal = Some(envelope);
        Ok(Some(note))
    }

    fn validate(&self, prev: Option<u64>) -> Result<()> {
        ensure!(
            prev.is_none_or(|p| p < self.seq),
            "non-increasing seq {}",
            self.seq
        );
        if self.kind == "SetNote" {
            self.note()?;
        } else {
            self.command()?;
        }
        Ok(())
    }
}

fn check_target(note: &Note) -> Result<()> {
    let valid = match note.target_kind.as_str() {
        "unit" => {
            note.target_id.as_str().is_some_and(|s| !s.is_empty())
                || note
                    .target_id
                    .as_i64()
                    .is_some_and(|i| i32::try_from(i).is_ok())
        }
        "component" | "event" => note.target_id.is_i64(),
        _ => false,
    };
    ensure!(
        valid,
        "invalid {} note target {}",
        note.target_kind,
        note.target_id
    );
    Ok(())
}

fn lines(path: &Path, bytes: &[u8], mut visit: impl FnMut(&str) -> Result<()>) -> Result<()> {
    let text = std::str::from_utf8(bytes).with_context(|| format!("read {}", path.display()))?;
    for (i, line) in text.lines().enumerate() {
        let at = || format!("{}:{}", path.display(), i + 1);
        // Serde also accepts positional arrays for structs; v1 requires objects.
        ensure!(
            line.trim_start().starts_with('{'),
            "{}: expected JSON object",
            at()
        );
        visit(line).with_context(at)?;
    }
    Ok(())
}

fn parse_records(path: &Path, bytes: &[u8]) -> Result<Vec<BundleRecord>> {
    let mut records: Vec<BundleRecord> = Vec::new();
    lines(path, bytes, |line| {
        let record: BundleRecord = serde_json::from_str(line)?;
        record.validate(records.last().map(|r| r.seq))?;
        records.push(record);
        Ok(())
    })?;
    Ok(records)
}

/// Read an existing journal without opening a dataset or writing any files.
pub fn read_records(path: &Path) -> Result<Vec<BundleRecord>> {
    parse_records(
        path,
        &fs::read(path).with_context(|| format!("read {}", path.display()))?,
    )
}

/// Return unresolved requests in validated journal order. V1 patches identify
/// effects, not request sequences. Without a model, promotions stay pending
/// because the rejected seed's sample is not in the journal.
pub fn pending_refits<'a>(
    records: &'a [BundleRecord],
    model: Option<&dyn GenerativeProvider>,
) -> Vec<&'a BundleRecord> {
    let mut pending = Vec::<&BundleRecord>::new();
    for record in records {
        if record.class != CommandClass::Physical {
            continue;
        }
        if record.kind != "ApplyRefitPatch" {
            pending.push(record);
            continue;
        }
        let patch = &record.payload;
        let added = patch["new_events"].as_array().unwrap();
        let removed = patch["replaced_event_ids"].as_array().unwrap();
        pending.retain(|request| {
            let p = &request.payload;
            let satisfied = match request.kind.as_str() {
                "RequestDeleteEvent" => {
                    removed.contains(&p["event_id"])
                        && !added.iter().any(|e| e["event_id"] == p["event_id"])
                }
                "RequestRescueSpike" => {
                    let hint = p["sample_index"].as_i64();
                    added.iter().any(|e| {
                        e["segment_id"] == p["segment_id"]
                            && e["unit_idx"] == p["target_unit_idx"]
                            && e["sample_index"]
                                .as_i64()
                                .zip(hint)
                                .is_some_and(|(s, h)| (s - h).abs() <= 1)
                    })
                }
                "PromoteAbstention" => model.is_some_and(|model| {
                    let id = p["component_id"].as_i64().unwrap();
                    let mut component = None;
                    added.iter().any(|e| {
                        let owner = e["component_id"]
                            .as_i64()
                            .or_else(|| patch["component_id"].as_i64());
                        let sample = e["sample_index"].as_u64();
                        owner == Some(id)
                            && e["unit_idx"] == p["target_unit_idx"]
                            && component
                                .get_or_insert_with(|| model.component(id))
                                .as_ref()
                                .is_ok_and(|component| {
                                    component.rejected.iter().any(|seed| {
                                        seed.seed_id == p["rejected_seed_id"]
                                            && sample
                                                .is_some_and(|s| s.abs_diff(seed.sample_index) <= 1)
                                    })
                                })
                    })
                }),
                _ => unreachable!("validated Janus physical request"),
            };
            !satisfied
        });
    }
    pending
}

/// A producer may materialize only part of a note. Values present in both
/// sources must agree, including overlapping keys in metadata objects.
fn check_mirror(record: &BundleRecord, mirror: &Note) -> Result<()> {
    let seq = record.seq;
    let Some(note) = record.note()? else {
        bail!("note at seq {seq} conflicts with {}", record.kind);
    };
    ensure!(
        mirror.target_kind == note.target_kind
            && mirror.target_id == note.target_id
            && mirror.text == note.text,
        "conflicting SetNote at seq {seq}"
    );
    match (&mirror.metadata, &note.metadata) {
        (Value::Null, _) | (_, Value::Null) => {}
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in a {
                ensure!(
                    b.get(key).is_none_or(|v| v == value),
                    "conflicting metadata.{key} at seq {seq}"
                );
            }
        }
        (a, b) => ensure!(a == b, "conflicting metadata at seq {seq}"),
    }
    for (key, value) in mirror.extra.iter().chain(mirror.journal.iter().flatten()) {
        let expected = note
            .extra
            .get(key)
            .or_else(|| note.journal.as_ref()?.get(key));
        ensure!(
            expected.is_none_or(|v| v == value),
            "conflicting {key} at seq {seq}"
        );
    }
    Ok(())
}

fn read_mirrors(path: &Path, bytes: &[u8]) -> Result<HashMap<u64, Note>> {
    let mut mirrors = HashMap::new();
    lines(path, bytes, |line| {
        let note: Note = serde_json::from_str(line)?;
        check_target(&note)?;
        if let Some(journal) = &note.journal {
            for (key, value) in journal {
                ensure!(
                    note.extra.get(key).is_none_or(|v| v == value),
                    "conflicting SetNote {key}"
                );
            }
        }
        if let Some(seq) = note.seq {
            if let Some(old) = mirrors.get(&seq) {
                ensure!(old == &note, "conflicting SetNote at seq {seq}");
            } else {
                mirrors.insert(seq, note);
            }
        }
        Ok(())
    })?;
    Ok(mirrors)
}

fn append_line(bytes: &mut Vec<u8>, value: &impl Serialize) -> Result<()> {
    if !bytes.is_empty() && !bytes.ends_with(b"\n") {
        bytes.push(b'\n');
    }
    serde_json::to_writer(&mut *bytes, value)?;
    bytes.push(b'\n');
    Ok(())
}

#[derive(Debug)]
pub struct BundleJournal {
    source: Arc<BundleSource>,
    records: Vec<BundleRecord>,
    journal_hash: Option<blake3::Hash>,
    notes_hash: Option<blake3::Hash>,
    /// Sequenced materializations without a corresponding journal entry yet.
    unpaired: HashMap<u64, Note>,
}

impl BundleJournal {
    pub fn open(root: &Path) -> Result<Self> {
        Self::load(BundleSource::open(root)?)
    }

    pub(crate) fn load(source: Arc<BundleSource>) -> Result<Self> {
        let root = source.root();
        let path = root.join(JOURNAL);
        let journal = Sidecar::read(&path)?;
        let records = parse_records(&path, &journal.bytes)?;
        let path = root.join(NOTES);
        let notes = Sidecar::read(&path)?;
        let mut unpaired = read_mirrors(&path, &notes.bytes)?;
        for record in &records {
            if let Some(mirror) = unpaired.remove(&record.seq) {
                check_mirror(record, &mirror)?;
            }
        }
        Ok(Self {
            source,
            records,
            journal_hash: journal.prefix().map(blake3::hash),
            notes_hash: notes.prefix().map(blake3::hash),
            unpaired,
        })
    }

    pub fn records(&self) -> &[BundleRecord] {
        &self.records
    }

    fn unchanged(&self, name: &str, expected: Option<blake3::Hash>) -> Result<Sidecar> {
        let file = Sidecar::read(&self.source.root().join(name))?;
        ensure!(
            file.prefix().map(blake3::hash) == expected,
            "{name} changed outside this session; reopen the bundle"
        );
        Ok(file)
    }

    /// Publish only a validated extension of the last successful save. Preserve
    /// the producer's bytes (including metadata, field order and whitespace).
    pub fn save(&mut self, active: &[BundleRecord]) -> Result<()> {
        let suffix = active
            .strip_prefix(self.records.as_slice())
            .context("cannot rewrite the saved Janus journal; expected the full saved prefix")?;
        self.source.verify()?;
        let mut journal = self.unchanged(JOURNAL, self.journal_hash)?;
        let mut notes = self.unchanged(NOTES, self.notes_hash)?;
        if suffix.is_empty() {
            return Ok(());
        }
        let mut prev = self.records.last().map(|r| r.seq);
        for record in suffix {
            record.validate(prev)?;
            if record.kind == "SetNote" {
                ensure!(
                    record.payload["target_id"].is_i64(),
                    "new notes require a numeric target_id"
                );
            }
            if let Some(mirror) = self.unpaired.get(&record.seq) {
                check_mirror(record, mirror)?;
            } else if record.kind == "SetNote" {
                let mut mirror = record.payload.clone();
                mirror["seq"] = record.seq.into();
                mirror["author"] = record.author.clone().into();
                mirror["timestamp_utc"] = record.timestamp_utc.clone().into();
                append_line(&mut notes.bytes, &mirror)?;
            }
            append_line(&mut journal.bytes, record)?;
            prev = Some(record.seq);
        }

        files::publish(&self.source, &journal, &notes).context("save Janus journal")?;
        self.journal_hash = Some(blake3::hash(&journal.bytes));
        if notes.appended() {
            self.notes_hash = Some(blake3::hash(&notes.bytes));
        }
        for record in suffix {
            self.unpaired.remove(&record.seq);
        }
        self.records.extend_from_slice(suffix);
        Ok(())
    }
}

#[cfg(test)]
use crate::raw_waveform::janus_fixture as fixture;

#[cfg(test)]
#[path = "bundle_tests.rs"]
mod tests;
