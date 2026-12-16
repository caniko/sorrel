//! Native Janus v1 bundle integration, active model and producer parity.
#![cfg(feature = "native-io")]

#[path = "support/janus.rs"]
mod fixture;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sorrel_io::janus::{Alternative, Event};
use sorrel_io::{
    detect_backend, detect_sorter, npy, Backend, ClusterId, DataProvider, GenerativeProvider,
    HasAmplitudes, HasSpikeTemplates, JanusBundleProvider, SampleIndex, TraceSamples,
};
use std::fmt::Write;
use std::fs;
use std::path::Path;
use tempfile::TempDir;

fn synthetic() -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_bundle(dir.path());
    dir
}

fn check_norm(segment: u32, actual: f64, expected: f64) {
    let matches = if expected == 0.0 {
        actual == 0.0
    } else {
        (actual - expected).abs() / expected < 1e-4
    };
    assert!(
        matches,
        "segment {segment}: L2 {actual}, expected {expected}"
    );
}

fn check_parity(root: &Path) -> Result<JanusBundleProvider> {
    let backend = detect_backend(root)?;
    assert_eq!(backend, Backend::Janus);
    assert_eq!(detect_sorter(root, backend).as_deref(), Some("janus"));
    let p = JanusBundleProvider::open(root)?;
    let model = p.generative().context("missing Janus model")?;
    let channels = p.n_channels() as usize;
    assert!(!model.segments().is_empty());
    let first = model.event(0).context("bundle has no events")?;
    let version = &model.template_versions()[first.template_version_idx as usize];
    assert_eq!(version.unit_idx, first.unit_idx);
    assert!(model.n_components() > 0);
    for version in model.template_versions() {
        let template = model.render_template(version.template_version_idx)?;
        assert_eq!(template.len(), model.template_window().n_samples * channels);
        assert!(template.iter().all(|v| v.is_finite()));
    }
    for id in 0..model.n_components() as i64 {
        let component = model.component(id)?;
        assert_eq!(component.component_id, id);
        assert!(!component.status.is_empty());
    }
    let norms = &model.manifest().invariants.residual_l2_by_segment;
    assert_eq!(norms.len(), model.segments().len());
    let mut has_signal = false;
    let mut has_model = false;
    for (segment, &expected) in model.segments().iter().zip(norms) {
        let id = segment.segment_id;
        assert!(segment.n_samples > 0);
        // Accumulate spike-band µV independently of residual_l2's chunking and trace access.
        let mut energy = 0.0_f64;
        for start in (0..segment.n_samples).step_by(1024) {
            let stop = (start + 1024).min(segment.n_samples);
            let frames = (stop - start) as u32;
            let trace = p.trace(SampleIndex(segment.start_sample + start), frames);
            let TraceSamples::F32(signal) = trace.samples else {
                panic!("expected a borrowed spike-band trace inside segment {id}");
            };
            let rendered = model.reconstruct_window(id, start, stop, None)?;
            assert_eq!(signal.len(), frames as usize * channels);
            assert_eq!(rendered.len(), signal.len());
            for (&v, &m) in signal.iter().zip(&rendered) {
                has_signal |= v != 0.0;
                has_model |= m != 0.0;
                energy += (f64::from(v) - m).powi(2);
            }
        }
        check_norm(id, energy.sqrt(), expected);
        check_norm(id, model.residual_l2(id)?, expected);
    }
    assert!(has_signal && has_model, "empty signal or model");
    Ok(p)
}

#[test]
fn janus_golden_bundle_parity() -> Result<()> {
    let Some(dir) = std::env::var_os("JANUS_GOLDEN_BUNDLE_DIR") else {
        eprintln!("JANUS_GOLDEN_BUNDLE_DIR not set; skipping external bundle");
        return Ok(());
    };
    ensure!(!dir.is_empty(), "JANUS_GOLDEN_BUNDLE_DIR is empty");
    let root = Path::new(&dir);
    let mut entries = fs::read_dir(root).with_context(|| format!("read {}", root.display()))?;
    ensure!(
        entries.next().transpose()?.is_some(),
        "empty bundle directory"
    );
    check_parity(root)?;
    Ok(())
}

#[test]
fn janus_synthetic_bundle_parity() -> Result<()> {
    let dir = synthetic();
    let p = check_parity(dir.path())?;
    assert_eq!(p.manifest().producer.version.as_deref(), Some("1"));
    assert_eq!(p.n_samples(), SampleIndex(18_432));
    let TraceSamples::OwnedF32(boundary) = p.trace(SampleIndex(8191), 2).samples else {
        panic!("expected a concatenated trace");
    };
    assert_eq!(boundary, [2., -12.875, -61.75, -55.25, -64.125, 10.]);
    assert_eq!(p.trace(SampleIndex(18_431), 2).samples.len(), 3);
    assert!(p.trace(p.n_samples(), 1).samples.is_empty());
    assert_eq!(p.event_rows(0, 4096, 4097)?, 2..3);
    assert_eq!(p.event_rows(1, 4096, 4097)?, 6..7);
    assert_eq!(p.event_rows(1, 0, 1)?, 5..6);
    assert!(p.reconstruct_window(0, 8191, 8193, None).is_err());
    for (id, numerator) in [(0, 1_615_089_141.0), (1, 2_028_170_597.0)] {
        let expected = (numerator / 1_048_576.0_f64).sqrt();
        assert!((p.residual_l2(id)? - expected).abs() < 1e-10);
    }
    assert_eq!(&p.render_template(0)?[6..9], &[-55., -20., 4.]);
    let TraceSamples::F32(v) = p.trace(SampleIndex(1024), 1).samples else {
        panic!("expected mmap");
    };
    let m = p.reconstruct_window(0, 1024, 1025, None)?;
    assert_eq!(v[2], -42.25);
    assert_eq!(m[2], -41.921875);
    assert_eq!(f64::from(v[2]) - m[2], -0.328125);
    let c = p.component(0)?;
    assert_eq!(c.selected_alternative_idx, Some(0));
    assert_eq!(c.ambiguity_margin, Some(0.125));
    let selected = &c.alternatives[0];
    assert!(selected.replayable);
    for (i, &event) in selected.events.iter().enumerate() {
        let original = p.event(i).unwrap();
        assert_eq!(
            event,
            Event {
                flags: 0,
                ..original
            }
        );
    }
    let alt = &c.alternatives[1];
    assert_eq!(p.preview_window(0, 1024, 1025, None, alt)?[2], 4.58984375);
    let full = p.reconstruct_window(0, 1016, 1033, None)?;
    assert_eq!(p.preview_window(0, 1016, 1033, None, selected)?, full);
    assert_eq!(p.reconstruct_window(0, 1020, 1029, None)?, full[12..39]);
    assert_eq!(p.reconstruct_window(0, 1024, 1025, Some(&[]))?, [0.; 3]);
    Ok(())
}

#[test]
fn janus_indexed_evidence_and_notes() -> Result<()> {
    let dir = synthetic();
    // Corrupt only record zero. Opening and reading other indexed records must still work.
    let path = dir.path().join("components.jsonl");
    let mut records = fs::read(&path)?;
    records[0] = b'!';
    fs::write(path, records)?;
    let p = JanusBundleProvider::open(dir.path())?;
    assert!(p.component(0).is_err());
    assert!(p.component(-1).is_err());
    assert!(p.component(4).is_err());
    let c = p.component(2)?;
    assert_eq!(c.status, "truncated");
    assert_eq!(c.ambiguity_margin, None);
    let alt = &c.alternatives[0];
    assert_eq!((alt.segment_id, alt.component_id), (1, 2));
    assert_eq!((alt.score, alt.loss_delta), (None, None));
    assert_eq!(alt.seed_ids, [31]);
    assert_eq!(
        alt.events[0],
        Event {
            flags: 0,
            ..p.event(5).unwrap()
        }
    );
    let c = p.component(3)?;
    assert_eq!(c.selected_alternative_idx, None);
    assert!(c.alternatives.is_empty());
    let rejected = &c.rejected[0];
    assert_eq!(rejected.seed_id, 41);
    assert_eq!(rejected.reason, "abstained");
    assert_eq!(rejected.sample_index, 2048);
    assert_eq!(rejected.singleton_loss_delta, Some(0.25));

    let [component, mirror, distinct] = p.notes() else {
        panic!("expected exactly one note per mirrored sequence");
    };
    assert_eq!(component.target_id, 0);
    assert_eq!(component.text, "  Check overlap.\nBoth groups.  ");
    assert_eq!(component.metadata["scale"], "µV");
    assert_eq!(mirror.seq, Some(1));
    assert_eq!(distinct.seq, Some(2));
    assert_eq!(mirror.text, distinct.text);
    assert_eq!(mirror.journal.as_ref().unwrap()["author"], "Ada");
    assert_eq!(distinct.journal.as_ref().unwrap()["author"], "Ben");
    Ok(())
}

#[test]
fn janus_repeated_mirrors_keep_first_position_and_unsequenced_notes() -> Result<()> {
    let dir = synthetic();
    let path = dir.path().join("notes.jsonl");
    let records = fs::read_to_string(&path)?;
    let mirror = records.lines().last().unwrap();
    fs::write(&path, format!("{records}{mirror}\n"))?;
    let journal = dir.path().join("curation_journal.jsonl");
    fs::write(&journal, fs::read_to_string(&journal)?.repeat(2))?;
    let p = JanusBundleProvider::open(dir.path())?;
    let [component, first, second] = p.notes() else {
        panic!("expected only one materialization of seq 1");
    };
    assert_eq!(
        (component.seq, first.seq, second.seq),
        (None, Some(1), Some(2))
    );
    assert_eq!(first.text, second.text);
    assert_eq!(first.journal.as_ref().unwrap()["author"], "Ada");
    assert_eq!(second.journal.as_ref().unwrap()["author"], "Ben");

    // A second unsequenced note separates the two copies of seq 1.
    fs::write(path, records.repeat(2))?;
    let repeated = JanusBundleProvider::open(dir.path())?;
    assert!(repeated
        .notes()
        .iter()
        .eq([component, first, component, second]));
    Ok(())
}

#[test]
fn janus_rejects_conflicting_materialized_notes_before_journal_merge() -> Result<()> {
    let dir = synthetic();
    let path = dir.path().join("notes.jsonl");
    let records = fs::read_to_string(&path)?;
    let mut mirror: Value = serde_json::from_str(records.lines().last().unwrap())?;
    mirror["metadata"] = json!({"review": {"event": BIG}});
    mirror["source"] = json!({"id": BIG});
    let text = mirror["text"].as_str().unwrap();
    for (field, value) in [
        ("target_kind", json!("event")),
        ("target_id", json!(BIG)),
        ("text", json!(format!("{text} "))),
        ("metadata", json!({"review": {"event": BIG - 1}})),
        ("source", json!({"id": BIG - 1})),
        ("other", json!(true)),
    ] {
        let mut earlier = mirror.clone();
        earlier[field] = value;
        // The last mirror agrees with the journal and must not hide the conflict.
        fs::write(&path, format!("{earlier}\n{mirror}\n"))?;
        let error = JanusBundleProvider::open(dir.path()).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("notes.jsonl:2") && message.contains("conflicting SetNote at seq 1"),
            "{field}: {message}"
        );
    }
    Ok(())
}

#[test]
fn janus_rejects_conflicting_journal_notes() -> Result<()> {
    let dir = synthetic();
    let journal = dir.path().join("curation_journal.jsonl");
    let records = fs::read_to_string(&journal)?;
    let mut lines = records.lines();
    let mut ada: Value = serde_json::from_str(lines.next().unwrap())?;
    let mut ben: Value = serde_json::from_str(lines.next().unwrap())?;
    let reject = |first: &Value, second: &Value| -> Result<()> {
        fs::write(&journal, format!("{first}\n{second}\n"))?;
        let error = JanusBundleProvider::open(dir.path()).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("curation_journal.jsonl:2")
                && message.contains("conflicting SetNote at seq 1"),
            "{second}: {message}"
        );
        Ok(())
    };

    ben["seq"] = json!(1);
    reject(&ada, &ben)?;
    ada["review"] = json!({"source": {"id": BIG}});
    ada["payload"]["metadata"] = json!({"event": BIG});
    for (field, value) in [
        ("/author", ben["author"].clone()),
        ("/timestamp_utc", ben["timestamp_utc"].clone()),
        ("/review/source/id", json!(BIG - 1)),
        ("/payload/text", json!("Keep both versions. ")),
        ("/payload/metadata/event", json!(BIG - 1)),
    ] {
        let mut other = ada.clone();
        *other.pointer_mut(field).unwrap() = value;
        reject(&ada, &other)?;
    }
    let mut other = ada.clone();
    other["source"] = json!("review");
    reject(&ada, &other)?;

    // A materialized field must not hide a change between journal payloads.
    let mut other = ada.clone();
    other["payload"]["source"] = json!("review");
    let mut mirror = other["payload"].clone();
    mirror["seq"] = json!(1);
    fs::write(dir.path().join("notes.jsonl"), format!("{mirror}\n"))?;
    reject(&ada, &other)?;
    reject(&other, &ada)
}

#[test]
fn janus_note_payload_seq_must_match_journal() -> Result<()> {
    let dir = synthetic();
    let journal = dir.path().join("curation_journal.jsonl");
    let records = fs::read_to_string(&journal)?;
    let mut entry: Value = serde_json::from_str(records.lines().last().unwrap())?;
    for (seq, payload_seq) in [
        (1, json!(2)),
        (2, Value::Null),
        (2, json!("2")),
        (u64::MAX, json!(u64::MAX - 1)),
    ] {
        entry["seq"] = json!(seq);
        entry["payload"]["seq"] = payload_seq;
        fs::write(&journal, format!("{entry}\n"))?;
        let error = JanusBundleProvider::open(dir.path()).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("curation_journal.jsonl:1")
                && message.contains(&format!("conflicting SetNote payload.seq at seq {seq}")),
            "{entry}: {message}"
        );
    }
    entry["seq"] = json!(u64::MAX);
    entry["payload"]["seq"] = json!(u64::MAX);
    fs::write(journal, format!("{entry}\n{entry}\n"))?;
    let p = JanusBundleProvider::open(dir.path())?;
    let [_, _, note] = p.notes() else {
        panic!("expected one journal-only note at u64::MAX");
    };
    assert_eq!(note.seq, Some(u64::MAX));
    assert_eq!(note.journal.as_ref().unwrap()["author"], "Ben");
    Ok(())
}

#[test]
fn janus_mirrored_note_keeps_metadata_from_both_sources() -> Result<()> {
    let dir = synthetic();
    let root = dir.path();
    let notes = root.join("notes.jsonl");
    let journal = root.join("curation_journal.jsonl");
    let mut materialized = fs::read_to_string(&notes)?;
    let mut entries = fs::read_to_string(&journal)?;
    for seq in [3, 4] {
        let mut note = json!({
            "seq": seq, "target_kind": "event", "target_id": BIG, "text": "  same  "
        });
        if seq == 4 {
            note["metadata"] = json!({"channel": 2});
        }
        writeln!(materialized, "{note}\n{note}")?;
        note["metadata"] = json!({"scale": "µV"});
        note["source"] = json!("review");
        let entry = json!({"seq": seq, "kind": "SetNote", "payload": note});
        writeln!(entries, "{entry}\n{entry}")?;
    }
    fs::write(notes, materialized)?;
    fs::write(journal, entries)?;
    let p = JanusBundleProvider::open(root)?;
    assert_eq!(p.notes().len(), 5);
    for seq in [3, 4] {
        let note = p.notes().iter().find(|n| n.seq == Some(seq)).unwrap();
        assert_eq!(note.target_id, BIG);
        assert_eq!(note.text, "  same  ");
        assert_eq!(note.metadata["scale"], "µV");
        assert_eq!(note.extra["source"], "review");
        if seq == 4 {
            assert_eq!(note.metadata["channel"], 2);
        }
    }
    Ok(())
}

#[test]
fn janus_mirrors_check_flat_and_nested_provenance_before_export() -> Result<()> {
    let dir = synthetic();
    let root = dir.path();
    let notes = root.join("notes.jsonl");
    let entries = fs::read_to_string(root.join("curation_journal.jsonl"))?;
    let entry: Value = serde_json::from_str(entries.lines().next().unwrap())?;
    let mut mirror = entry["payload"].clone();
    mirror["seq"] = json!(1);
    for (field, value) in [
        ("author", json!("Ben")),
        ("timestamp_utc", json!("2026-01-02T03:05:06Z")),
        ("class", json!("other")),
    ] {
        for nested in [false, true] {
            let mut conflict = mirror.clone();
            if nested {
                conflict["journal"][field] = value.clone();
            } else {
                conflict[field] = value.clone();
            }
            fs::write(&notes, format!("{conflict}\n"))?;
            let error = JanusBundleProvider::open(root).unwrap_err();
            let message = format!("{error:#}");
            assert!(
                message.contains(field) && message.contains("seq 1"),
                "{message}"
            );
        }
    }

    mirror["author"] = entry["author"].clone();
    mirror["journal"] = json!({"revision": BIG});
    mirror["metadata"] = json!({"scale": "µV"});
    fs::write(notes, format!("{mirror}\n{mirror}\n"))?;
    let p = JanusBundleProvider::open(root)?;
    let [first, second] = p.notes() else {
        panic!("one note per sequence");
    };
    let note = serde_json::to_value(first)?;
    assert_eq!(note["target_id"], "unit-A");
    assert_eq!(note["author"], "Ada");
    assert_eq!(note["journal"]["author"], "Ada");
    assert_eq!(note["journal"]["timestamp_utc"], entry["timestamp_utc"]);
    assert_eq!(note["journal"]["revision"], BIG);
    assert_eq!(note["metadata"]["scale"], "µV");
    assert_eq!(note["text"], second.text);
    assert_eq!(second.journal.as_ref().unwrap()["author"], "Ben");
    Ok(())
}

fn edit_json(path: &Path, edit: impl FnOnce(&mut Value)) -> Result<()> {
    let mut value = serde_json::from_slice(&fs::read(path)?)?;
    edit(&mut value);
    fs::write(path, serde_json::to_vec(&value)?)?;
    Ok(())
}

fn edit_first_component(root: &Path, edit: impl FnOnce(&mut Value)) -> Result<()> {
    // Pad the shortened line so later index entries remain valid.
    let path = root.join("components.jsonl");
    let records = fs::read_to_string(&path)?;
    let (first, rest) = records.split_once('\n').unwrap();
    let mut component: Value = serde_json::from_str(first)?;
    edit(&mut component);
    let line = serde_json::to_string(&component)?;
    assert!(line.len() <= first.len());
    fs::write(path, format!("{line:width$}\n{rest}", width = first.len()))?;
    Ok(())
}

fn reject_preview(p: &JanusBundleProvider, alt: &Alternative, reason: &str) {
    let clusters = vec![ClusterId(0); p.n_events()];
    let window = p.preview_window(0, 1016, 1033, None, alt).unwrap_err();
    let footprints = p
        .visit_footprints(0, 1016..1033, &clusters, None, Some(alt), &mut |_| {
            panic!("invalid preview reached renderer")
        })
        .unwrap_err();
    for error in [window, footprints] {
        assert!(error.to_string().contains(reason), "{error:#}");
    }
}

#[test]
fn janus_refit_config_is_optional_metadata() -> Result<()> {
    let dir = synthetic();
    let root = dir.path();
    assert_eq!(JanusBundleProvider::open(root)?.manifest().refit, None);
    edit_json(&root.join("manifest.json"), |m| {
        m["refit"] = json!({"cmd":"missing-refitter --stdio", "socket":"unix:///missing.sock"});
    })?;
    let provider = JanusBundleProvider::open(root)?;
    let config = provider.manifest().refit.as_ref().unwrap();
    assert_eq!(config.cmd.as_deref(), Some("missing-refitter --stdio"));
    assert_eq!(
        config.socket.as_deref(),
        Some(Path::new("unix:///missing.sock"))
    );
    Ok(())
}

#[test]
fn janus_minimal_producer_and_non_replayable_evidence() -> Result<()> {
    let dir = synthetic();
    let root = dir.path();
    edit_json(&root.join("manifest.json"), |m| {
        m["producer"] = json!({"name": "janus"});
        m["extra"] = json!({"future": true});
        m.as_object_mut().unwrap().remove("capabilities");
        m["views"].as_object_mut().unwrap().remove("cmr");
    })?;
    edit_json(&root.join("template_versions.json"), |v| {
        v[0].as_object_mut().unwrap().remove("origin");
    })?;
    edit_first_component(root, |component| {
        let alt = &mut component["alternatives"][1];
        alt["replayable"] = json!(false);
        alt.as_object_mut().unwrap().remove("events");
        alt["extra"] = json!("future");
    })?;

    let p = check_parity(root)?;
    let producer = &p.manifest().producer;
    assert_eq!(producer.name, "janus");
    assert_eq!(producer.version, None);
    assert_eq!(producer.git_rev, None);
    let c = p.component(0)?;
    let alt = &c.alternatives[1];
    assert!(!alt.replayable);
    assert!(alt.events.is_empty());
    assert_eq!((alt.score, alt.loss_delta), (Some(7.875), Some(0.125)));
    assert_eq!(alt.seed_ids, [12]);
    reject_preview(&p, alt, "not replayable");
    reject_preview(&p, &p.component(2)?.alternatives[0], "outside segment");
    let mut invalid = c.alternatives[0].clone();
    invalid.events[1].component_id = -1;
    reject_preview(&p, &invalid, "wrong component");
    Ok(())
}

fn set_event(root: &Path, name: &str, row: usize, bytes: &[u8]) -> Result<()> {
    let path = root.join("events").join(format!("{name}.npy"));
    let start = npy::read_header(&path)?.data_offset as usize + row * bytes.len();
    let mut data = fs::read(&path)?;
    data[start..start + bytes.len()].copy_from_slice(bytes);
    fs::write(path, data)?;
    Ok(())
}

fn rehash_events(root: &Path) -> Result<()> {
    let mut paths = fs::read_dir(root.join("events"))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.retain(|p| p.extension().is_some_and(|ext| ext == "npy"));
    paths.sort_unstable();
    let mut hash = Sha256::new();
    for path in paths {
        hash.update(fs::read(path)?);
    }
    let mut digest = String::new();
    for byte in hash.finalize().iter() {
        write!(digest, "{byte:02x}")?;
    }
    edit_json(&root.join("manifest.json"), |m| {
        m["invariants"]["events_sha256"] = Value::String(digest);
    })
}

const BIG: i64 = 9_007_199_254_740_993;

// Move an isolated spike into the tie, with a different version of the same unit.
fn tied_bundle() -> Result<TempDir> {
    let dir = synthetic();
    let root = dir.path();
    set_event(root, "sample_index", 2, &1024_i64.to_le_bytes())?;
    set_event(root, "template_version_idx", 2, &2_i32.to_le_bytes())?;
    set_event(root, "sample_index", 6, &1024_i64.to_le_bytes())?;
    set_event(root, "event_id", 6, &(BIG - 1).to_le_bytes())?;
    set_event(root, "event_id", 7, &i64::MIN.to_le_bytes())?;
    rehash_events(root)?;
    Ok(dir)
}

#[test]
fn janus_selection_round_trip_preserves_wire_rows() -> Result<()> {
    let dir = tied_bundle()?;
    let p = JanusBundleProvider::open(dir.path())?;
    assert_eq!(p.event_rows(0, 1024, 1025)?, 0..3);
    assert_eq!(p.event_rows(1, 1024, 1025)?, 6..7);
    assert_eq!(p.event_rows(0, 1024, 1024)?, 0..0);
    assert_eq!(p.n_events(), 8);
    let wire = [
        (101, 0, 1024, 0.25, 0.75, 1, 1, 0, 5),
        (102, 0, 1024, -0.25, 1.25, 0, 0, 0, 1),
        (BIG, 0, 1024, -0.375, 1., 0, 2, -1, 8),
        (301, 0, 8189, -0.125, 0.5, 0, 0, 1, 2),
        (302, 0, 8191, 0.25, 1., 1, 1, 1, 2),
        (501, 1, 0, 0.375, 1.5, 0, 2, 2, 2),
        (BIG - 1, 1, 1024, -0.375, 1., 0, 2, -1, 0),
        (i64::MIN, 1, 7168, 0., 1., 1, 1, -1, 16),
    ]
    .map(
        |(id, segment, tick, offset, amp, unit, version, component, flags)| Event {
            event_id: id,
            segment_id: segment,
            sample_index: tick,
            fractional_offset: offset,
            amplitude_rel: amp,
            unit_idx: unit,
            template_version_idx: version,
            component_id: component,
            flags,
        },
    );
    for (i, &event) in wire.iter().enumerate() {
        assert_eq!(p.event(i), Some(event));
    }
    let unit = ClusterId(0);
    assert_eq!(
        p.spike_times(unit),
        [1024, 1024, 8189, 8192, 9216].map(SampleIndex)
    );
    assert_eq!(p.spike_amplitudes(unit), [1.25, 1., 0.5, 1.5, 1.]);
    assert_eq!(p.spike_templates(unit), [0, 2, 0, 2, 2]);
    let mut selection = [6, 2, 1, 7, 0, 3, 5, 4].map(|i| p.event_for_spike(i).unwrap());
    assert_eq!(selection, [6, 0, 2, 7, 1, 3, 5, 4].map(|i| wire[i]));
    selection.sort_unstable_by_key(|e| (e.segment_id, e.sample_index, e.event_id));
    assert_eq!(selection, wire);
    Ok(())
}

#[test]
fn janus_exports_inherited_ids_and_borrowed_knots() -> Result<()> {
    let dir = tied_bundle()?;
    let p = JanusBundleProvider::open(dir.path())?;
    let event = serde_json::to_value(p.event(7).unwrap())?;
    assert_eq!(event["event_id"], i64::MIN);
    assert_eq!(event["segment_id"], 1);
    assert_eq!(event["component_id"], -1);
    let c = serde_json::to_value(p.component(2)?)?;
    let alt = &c["alternatives"][0];
    for record in [alt, &alt["events"][0]] {
        assert_eq!(record["segment_id"], 1);
        assert_eq!(record["component_id"], 2);
    }
    assert_eq!(
        serde_json::to_value(p.component(3)?)?["rejected"][0]["seed_id"],
        41
    );
    assert_eq!(serde_json::to_value(p.segments())?[1]["start_sample"], 8192);
    assert_eq!(
        serde_json::to_value(p.template_versions())?[2]["unit_id"],
        "unit-A"
    );
    let knots = p.template_coefficients(2)?;
    assert_eq!(knots.len(), 15);
    assert_eq!(knots[6..9], [-60., -66., 12.]);
    assert!(p.template_coefficients(u32::MAX).is_err());
    Ok(())
}

fn active_rows(p: &dyn GenerativeProvider) -> (Vec<Event>, Vec<Event>) {
    (0..p.n_events())
        .map(|row| (p.event(row).unwrap(), p.event_for_spike(row).unwrap()))
        .unzip()
}

// Preview adds the substituted events after neighbors; wire order can round
// the same contributions differently.
fn check_sum(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
}

#[test]
fn janus_relabels_keep_fitted_tie_order_across_replacement_and_restore() -> Result<()> {
    let dir = tied_bundle()?;
    let mut p = JanusBundleProvider::open(dir.path())?;
    let baseline = p.reconstruct_window(0, 1016, 1033, None)?;
    let (mut wire, mut spikes) = active_rows(&p);
    let split = i32::MAX as u32;
    for (row, index, unit) in [(0, 1, split), (1, 2, 73), (2, 0, 0), (6, 6, 21)] {
        p.janus_mut().unwrap().set_spike_unit(row, unit);
        wire[index].unit_idx = unit;
        spikes[row].unit_idx = unit;
    }
    assert_eq!(
        active_rows(p.generative().unwrap()),
        (wire.clone(), spikes.clone())
    );
    assert_eq!(p.reconstruct_window(0, 1016, 1033, None)?, baseline);
    assert_eq!(
        p.reconstruct_window(0, 1020, 1021, Some(&[split]))?[0],
        0.01953125
    );

    let c = p.component(0)?;
    let alt = &c.alternatives[1];
    let preview = p.preview_window(0, 1016, 1033, None, alt)?;
    p.replace_component(0, &alt.events, Some(1))?;
    assert_eq!(p.component(0)?.selected_alternative_idx, Some(1));
    assert_eq!(p.n_events(), 7);
    assert_eq!(p.event_rows(0, 1024, 1025)?, 0..2);
    assert_eq!(p.event_rows(1, 1024, 1025)?, 5..6);
    assert_eq!(p.event_for_spike(5), Some(wire[6]));
    assert_eq!(p.event(6).unwrap().event_id, i64::MIN);
    check_sum(&p.reconstruct_window(0, 1016, 1033, None)?, &preview);
    assert_eq!(p.n_clusters(), 2);
    assert_eq!(
        p.spike_times(ClusterId(0)),
        [1024, 1024, 8189, 8192, 9216].map(SampleIndex)
    );
    assert_eq!(p.spike_templates(ClusterId(0)), [0, 2, 0, 2, 2]);
    assert_eq!(p.spike_amplitudes(ClusterId(1)), [0.75, 1., 1.]);

    // Neither the external unit nor template version orders this tie.
    let a = Event {
        event_id: -BIG,
        ..wire[0]
    };
    let b = Event {
        event_id: BIG + 1,
        amplitude_rel: 1.25 + 1e-10,
        ..wire[1]
    };
    p.replace_component(0, &[b, a], None)?;
    assert_eq!(p.component(0)?.selected_alternative_idx, None);
    assert_eq!([0, 1, 2].map(|i| p.event(i).unwrap()), [a, wire[2], b]);
    assert_eq!(
        [0, 1, 2].map(|i| p.event_for_spike(i).unwrap()),
        [wire[2], b, a]
    );
    let model = p.reconstruct_window(0, 1016, 1033, None)?;
    let outer = p.reconstruct_window(0, 1020, 1021, Some(&[split]))?[0];
    assert!((outer - b.amplitude_rel / 64.).abs() < 1e-14);
    let mut trial = alt.clone();
    trial.events = vec![b];
    assert_eq!(
        p.preview_window(0, 1020, 1021, Some(&[split]), &trial)?[0],
        outer
    );
    p.set_spike_unit(1, 5);
    assert_eq!(p.event(2), Some(Event { unit_idx: 5, ..b }));
    assert_eq!(p.event_for_spike(2), Some(a));
    assert_eq!(p.reconstruct_window(0, 1016, 1033, None)?, model);
    assert_eq!(
        p.component(0)?.alternatives[0].events,
        c.alternatives[0].events
    );
    p.replace_component(0, &wire[..2], Some(0))?;
    assert_eq!(p.component(0)?.selected_alternative_idx, Some(0));
    assert_eq!(active_rows(&p), (wire, spikes));
    assert_eq!(p.reconstruct_window(0, 1016, 1033, None)?, baseline);
    Ok(())
}

#[test]
fn janus_scored_silence_and_simultaneous_preview_keep_neighbor_halos() -> Result<()> {
    let dir = tied_bundle()?;
    edit_first_component(dir.path(), |c| c["alternatives"][1]["events"] = json!([]))?;
    let mut p = JanusBundleProvider::open(dir.path())?;
    p.set_spike_unit(1, 73);
    let c = p.component(0)?;
    let pair = &c.alternatives[0];
    let silence = &c.alternatives[1];
    assert!(silence.score.is_some() && silence.replayable && silence.events.is_empty());
    let full = p.reconstruct_window(0, 1016, 1033, None)?;
    let neighbor = p.reconstruct_window(0, 1016, 1033, Some(&[73]))?;
    let original_norm = p.residual_l2(0)?;
    p.replace_component(0, &silence.events, Some(silence.alt_idx))?;
    assert_eq!(p.event_rows(0, 1024, 1025)?, 0..1);
    assert_eq!(p.event_rows(1, 1024, 1025)?, 4..5);
    assert_eq!(p.reconstruct_window(0, 1016, 1033, None)?, neighbor);
    check_sum(&p.preview_window(0, 1016, 1033, None, pair)?, &full);
    assert_eq!(
        p.preview_window(0, 1016, 1033, Some(&[73]), pair)?,
        neighbor
    );
    let TraceSamples::F32(signal) = p.trace(SampleIndex(0), 8192).samples else {
        panic!("expected mapped voltage");
    };
    let energy: f64 = signal
        .iter()
        .zip(p.reconstruct_window(0, 0, 8192, None)?)
        .map(|(&v, m)| (f64::from(v) - m).powi(2))
        .sum();
    let active_norm = p.residual_l2(0)?;
    assert_ne!(active_norm, original_norm);
    assert!((active_norm - energy.sqrt()).abs() < 1e-10);

    let clusters = [3, 0, 1, 0, 0, 1].map(ClusterId);
    let mut seen = Vec::new();
    p.visit_footprints(0, 1020..1021, &clusters, None, Some(pair), &mut |f| {
        seen.push((f.spike_row, f.cluster, f.event.event_id, f.event.unit_idx));
    })?;
    assert!(seen.contains(&(Some(0), ClusterId(3), BIG, 73)));
    assert!(seen.contains(&(None, ClusterId(0), 102, 0)));
    p.replace_component(0, &pair.events, Some(pair.alt_idx))?;
    assert_eq!(p.reconstruct_window(0, 1016, 1033, None)?, full);
    assert_eq!(p.preview_window(0, 1016, 1033, None, silence)?, neighbor);
    let mut halo = Vec::new();
    let clusters = [7, 3, 9, 0, 1, 0, 0, 1].map(ClusterId);
    p.visit_footprints(
        0,
        1028..1029,
        &clusters,
        Some(&[ClusterId(9)]),
        None,
        &mut |f| {
            halo.push((f.spike_row, f.event.event_id, f.samples[2]));
        },
    )?;
    assert_eq!(halo, [(Some(2), 101, 0.0234375)]);
    Ok(())
}

#[test]
fn janus_failed_replacement_is_atomic_across_mapped_and_edited_ticks() -> Result<()> {
    let dir = tied_bundle()?;
    let mut p = JanusBundleProvider::open(dir.path())?;
    let (wire, spikes) = active_rows(&p);
    let moved = Event {
        event_id: -BIG,
        sample_index: 1026,
        ..wire[0]
    };
    p.replace_component(0, &[moved], None)?;
    p.replace_component(1, &[], None)?;
    assert_eq!(p.event_rows(0, 1024, 1027)?, 0..2);
    assert_eq!(p.event_rows(0, 8189, 8192)?, 2..2);
    assert_eq!(p.event_for_spike(2), Some(wire[5]));
    let before = active_rows(&p);
    for bad in [
        Event {
            event_id: -BIG,
            ..wire[4]
        },
        Event {
            event_id: BIG,
            ..wire[4]
        },
        Event {
            event_id: i64::MIN,
            ..wire[4]
        },
        Event {
            event_id: wire[3].event_id,
            ..wire[4]
        },
        Event {
            unit_idx: u32::MAX,
            ..wire[4]
        },
        Event {
            template_version_idx: 3,
            ..wire[4]
        },
        Event {
            segment_id: 1,
            ..wire[4]
        },
        Event {
            sample_index: 8192,
            ..wire[4]
        },
        Event {
            component_id: 0,
            ..wire[4]
        },
    ] {
        assert!(p.replace_component(1, &[wire[3], bad], Some(0)).is_err());
        assert_eq!(active_rows(&p), before);
        assert_eq!(p.component(1)?.selected_alternative_idx, None);
    }
    p.replace_component(1, &wire[3..5], Some(0))?;
    assert_eq!(p.event(1), Some(moved));
    p.replace_component(0, &wire[..2], Some(0))?;
    assert_eq!(active_rows(&p), (wire, spikes));
    Ok(())
}

#[test]
fn janus_preview_preserves_neighbors_and_spline_halo() -> Result<()> {
    let dir = tied_bundle()?;
    let p = JanusBundleProvider::open(dir.path())?;
    let clusters = [7, 8, 9, 0, 1, 0, 0, 1].map(ClusterId);
    let c = p.component(0)?;
    let alt = &c.alternatives[1];
    let preview = p.preview_window(0, 1016, 1033, None, alt)?;
    // Alternative 1 drops only unit 1; the isolated same-tick event must remain.
    assert_ne!(preview, p.reconstruct_window(0, 1016, 1033, None)?);
    let kept = p.reconstruct_window(0, 1016, 1033, Some(&[0]))?;
    let mut sum = vec![0.; preview.len()];
    let mut seen = Vec::new();
    p.visit_footprints(0, 1016..1033, &clusters, None, Some(alt), &mut |f| {
        seen.push((f.spike_row, f.cluster, f.event));
        let start = (f.t_start - 1016) as usize * 3;
        for (total, sample) in sum[start..].iter_mut().zip(f.samples) {
            *total += sample;
        }
    })?;
    assert_eq!(seen.len(), 2);
    assert!(seen.contains(&(Some(1), ClusterId(8), p.event(2).unwrap())));
    assert_eq!(alt.events[0].event_id, 1001);
    assert!(seen.contains(&(None, ClusterId(0), alt.events[0])));
    for ((&actual, total), expected) in preview.iter().zip(sum).zip(kept) {
        assert!((actual - expected).abs() < 1e-12);
        assert!((actual - total).abs() < 1e-12);
    }
    assert_eq!(p.preview_window(0, 1020, 1029, None, alt)?, preview[12..39]);
    let mut ids = Vec::new();
    p.visit_footprints(
        0,
        1024..1025,
        &clusters,
        Some(&[ClusterId(9)]),
        None,
        &mut |f| ids.push((f.spike_row, f.event.event_id)),
    )?;
    assert_eq!(ids, [(Some(2), 101)]);
    // Outermost j=-2 and j=+2 contributions; the center is outside each single-tick crop.
    for (tick, unit, index, channel, expected) in
        [(1020, 0, 1, 0, 0.01953125), (1028, 1, 0, 2, 0.0234375)]
    {
        let mut samples = Vec::new();
        p.visit_footprints(
            0,
            tick..tick + 1,
            &clusters,
            Some(&[ClusterId(unit)]),
            Some(&c.alternatives[index]),
            &mut |f| {
                assert_eq!(f.t_start, tick);
                assert_eq!(f.spike_row, None);
                samples.extend_from_slice(f.samples);
            },
        )?;
        assert_eq!(samples.len(), 3);
        assert_eq!(samples[channel], expected);
    }
    for ticks in [1019..1020, 1024..1024, 1029..1030] {
        p.visit_footprints(0, ticks, &clusters, None, Some(alt), &mut |_| {
            panic!("outside half-open support")
        })?;
    }
    Ok(())
}

#[test]
fn janus_sha256_includes_headers_and_payloads() -> Result<()> {
    for (name, digest) in [
        ("events/flags.npy", "events_sha256"),
        ("templates.npy", "templates_sha256"),
    ] {
        let dir = synthetic();
        let path = dir.path().join(name);
        let mut data = fs::read(&path)?;
        // Header padding is semantically irrelevant, but still covered by the digest.
        let padding = npy::read_header(&path)?.data_offset as usize - 2;
        for (i, mask) in [(padding, b' ' ^ b'\t'), (data.len() - 1, 1)] {
            data[i] ^= mask;
            fs::write(&path, &data)?;
            let error = JanusBundleProvider::open(dir.path()).unwrap_err();
            assert!(error.to_string().contains(digest), "{error:#}");
            data[i] ^= mask;
        }
    }
    Ok(())
}

#[test]
fn janus_hashes_additive_event_columns_in_filename_order() -> Result<()> {
    let dir = synthetic();
    let root = dir.path();
    let events = root.join("events");
    let extra = events.join("confidence.npy");
    fs::copy(events.join("amplitude_rel.npy"), &extra)?;
    rehash_events(root)?;
    fs::write(events.join("description.txt"), "not an array")?;
    let p = JanusBundleProvider::open(root)?;
    assert_eq!(p.event(2).unwrap().event_id, BIG);
    drop(p);
    fs::remove_file(extra)?;
    let error = JanusBundleProvider::open(root).unwrap_err();
    assert!(error.to_string().contains("events_sha256"), "{error:#}");
    Ok(())
}

#[test]
fn janus_rejects_bad_wire_order_duplicate_ids_and_global_ticks() -> Result<()> {
    for (name, row, value, reason) in [
        ("event_id", 1, 100_i64, "unsorted"),
        ("event_id", 6, 101, "duplicate"),
        ("sample_index", 6, 8192 + 4096, "outside segment"),
    ] {
        let dir = synthetic();
        set_event(dir.path(), name, row, &value.to_le_bytes())?;
        rehash_events(dir.path())?;
        let error = JanusBundleProvider::open(dir.path()).unwrap_err();
        assert!(error.to_string().contains(reason), "{error:#}");
    }
    Ok(())
}

#[test]
fn janus_zero_residual_segment() -> Result<()> {
    let dir = synthetic();
    let root = dir.path();
    for row in 5..8 {
        set_event(root, "amplitude_rel", row, &0_f32.to_le_bytes())?;
    }
    rehash_events(root)?;
    fs::write(root.join("segments/seg_0001.f32"), vec![0; 10240 * 3 * 4])?;
    edit_json(&root.join("manifest.json"), |m| {
        m["invariants"]["residual_l2_by_segment"][1] = json!(0);
    })?;
    let p = check_parity(root)?;
    assert_eq!(p.residual_l2(1)?, 0.0);
    Ok(())
}

#[test]
fn janus_rejects_shifted_template_center() -> Result<()> {
    let dir = synthetic();
    edit_json(&dir.path().join("manifest.json"), |m| {
        m["template_window"]["pre_samples"] = json!(3);
        m["template_window"]["post_samples"] = json!(2);
    })?;
    let error = JanusBundleProvider::open(dir.path()).unwrap_err();
    assert!(error.to_string().contains("template_window"), "{error:#}");
    Ok(())
}
