use super::*;
use crate::DuplicateMode;
use sorrel_io::{ClusterId, GenerativeProvider, JanusBundleProvider};

const BIG: i64 = 9_007_199_254_740_993;

fn note(seq: u64) -> Result<BundleRecord> {
    BundleRecord::new(
        seq,
        "Ada",
        &CurationCommand::SetNote {
            target: NoteTarget::Event(BIG),
            text: "  Check overlap.\nBoth groups.  ".into(),
        },
    )
}

fn patch() -> Value {
    json!({
        "refit_id": "refit-A", "component_id": null, "replaced_event_ids": [i64::MIN],
        "new_events": [{"event_id": BIG, "segment_id": 0, "sample_index": i64::MAX,
            "fractional_offset": -0.125, "amplitude_rel": 0.75, "unit_idx": 2,
            "template_version_idx": 11, "component_id": -1, "flags": 9,
            "producer_fit": {"seed": BIG}}],
        "new_residual_l2": 1.25, "patch_sha256": "a".repeat(64)
    })
}

#[test]
fn exact_v1_envelopes_and_typed_payloads() -> Result<()> {
    let rows = [
        ("label", "LabelUnit", json!({"unit_idx": 1, "label": "mua"})),
        (
            "merge",
            "MergeUnits",
            json!({"source_unit_idxs":[3,1], "target_unit_idx":2}),
        ),
        (
            "split",
            "SplitUnit",
            json!({"source_unit_idx":1, "event_ids":[BIG, i64::MIN], "new_unit_idx":3}),
        ),
        (
            "select_alternative",
            "SelectAlternative",
            json!({"component_id":BIG, "alt_idx":1}),
        ),
        (
            "resolve_duplicate",
            "ResolveDuplicate",
            json!({"component_id":BIG,
            "keep_event_ids":[1], "drop_event_ids":[2], "mode":"superposition"}),
        ),
        (
            "set_note",
            "SetNote",
            json!({"target_kind":"event", "target_id":BIG, "text":" good \n"}),
        ),
        (
            "promote_abstention",
            "PromoteAbstention",
            json!({"component_id":2,
            "rejected_seed_id":i64::MAX, "target_unit_idx":0}),
        ),
        (
            "request_rescue_spike",
            "RequestRescueSpike",
            json!({"segment_id":0,
            "sample_index":BIG, "channel_hint":null, "target_unit_idx":1}),
        ),
        (
            "request_delete_event",
            "RequestDeleteEvent",
            json!({"event_id":i64::MIN}),
        ),
        ("apply_refit_patch", "ApplyRefitPatch", patch()),
    ];
    for (i, (alias, kind, payload)) in rows.into_iter().enumerate() {
        let cmd = decode_command(alias, payload.clone())?;
        let class = if i < 6 { "topological" } else { "physical" };
        let record = BundleRecord::new(u64::MAX, "Ben", &cmd)?;
        assert_eq!(
            serde_json::to_value(&record)?,
            json!({
                "seq":u64::MAX, "timestamp_utc":record.timestamp_utc, "author":"Ben",
                "class":class, "kind":kind, "payload":payload,
            })
        );
        assert!(record.timestamp_utc.ends_with('Z'));
        let decoded = record.command()?;
        // Bundle sessions also replay the typed command from the in-memory journal.
        let replayed = rmp_serde::from_slice(&rmp_serde::to_vec(&decoded)?)?;
        assert_eq!(encode_command(&replayed)?, (kind.into(), payload));
        match decoded {
            CurationCommand::MergeUnits { .. } => {
                assert_eq!(cmd.primary_cluster(), Some(ClusterId(2)));
                assert_eq!(cmd.clusters(), [ClusterId(1), ClusterId(2), ClusterId(3)]);
            }
            CurationCommand::SplitUnit { event_ids, .. } => assert_eq!(event_ids, [BIG, i64::MIN]),
            CurationCommand::ResolveDuplicate { mode, .. } => {
                assert_eq!(mode, DuplicateMode::Superposition)
            }
            CurationCommand::ApplyRefitPatch { new_events, .. } => {
                assert_eq!(new_events[0].event_id, BIG);
                assert_eq!(new_events[0].extra["producer_fit"]["seed"], BIG);
            }
            _ => {}
        }
    }
    for label in ["good", "noise", "unsorted"] {
        let payload = json!({"unit_idx": 1, "label":label});
        assert_eq!(
            encode_command(&decode_command("label_unit", payload.clone())?)?.1,
            payload
        );
    }
    for cmd in [
        CurationCommand::Undo,
        CurationCommand::Redo,
        CurationCommand::Note {
            cluster: ClusterId(1),
            text: "Phy".into(),
        },
    ] {
        assert!(BundleRecord::new(1, "Ben", &cmd).is_err());
    }
    Ok(())
}

#[test]
fn malformed_jsonl_never_becomes_a_command() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(JOURNAL);
    let valid = json!({"seq":9,"author":"Ada","timestamp_utc":"2026-01-02T03:04:05.001+00:00",
        "kind":"RequestDeleteEvent","class":"physical","payload":{"event_id":BIG}});
    fs::write(&path, valid.to_string())?;
    assert!(matches!(
        read_records(&path)?[0].command()?,
        CurationCommand::RequestDeleteEvent { event_id: BIG }
    ));
    for (key, bad) in [
        ("seq", json!(-1)),
        ("seq", json!(1.5)),
        ("author", Value::Null),
        ("timestamp_utc", json!("2026-02-29T00:00:00Z")),
        ("timestamp_utc", json!("2026-01-02 03:04:05Z")),
        ("timestamp_utc", json!("2026-01-02T03:04:05+01:00")),
        ("timestamp_utc", json!("2026-01-02T03:04:05")),
        ("kind", json!("request_delete_event")),
        ("kind", json!("Undo")),
        ("class", json!("topological")),
        ("class", json!({"physical":null})),
        ("payload", json!({"event_id": 1.0})),
        ("payload", json!({"event_id": u64::MAX})),
        ("payload", json!({"event_id":"42"})),
        ("payload", json!({"event_id": BIG,"extra":true})),
        ("payload", json!([BIG])),
        ("head", Value::Null),
    ] {
        let mut row = valid.clone();
        row[key] = bad;
        fs::write(&path, row.to_string())?;
        assert!(read_records(&path).is_err(), "accepted {row}");
    }
    for text in [
        format!("{valid}\n{valid}"),
        format!("{valid} {valid}"),
        format!("{valid}\n\n"),
        format!("{valid}\n{{"),
        valid
            .to_string()
            .replace("\"event_id\":", "\"event_id\":1,\"event_id\":"),
    ] {
        fs::write(&path, &text)?;
        assert!(read_records(&path).is_err(), "accepted {text}");
    }
    assert!(decode_command("label", json!({"unit_idx":1,"label":"Good"})).is_err());
    assert!(decode_command(
        "set_note",
        json!({"target_kind":"event", "target_id":1.0, "text":"x"})
    )
    .is_err());
    assert!(decode_command(
        "RequestRescueSpike",
        json!({
            "segment_id":0, "sample_index":10, "target_unit_idx":1
        })
    )
    .is_err());
    let mut bad_note = note(7)?;
    bad_note.payload["seq"] = json!(8);
    assert!(bad_note.command().is_err());
    assert!(bad_note.note().is_err());
    let mut missing = patch();
    missing.as_object_mut().unwrap().remove("patch_sha256");
    assert!(decode_command("ApplyRefitPatch", missing).is_err());
    for (field, value) in [
        ("refit_id", json!(" ")),
        ("patch_sha256", json!("a".repeat(63))),
        ("patch_sha256", json!("g".repeat(64))),
        ("new_residual_l2", json!(-0.25)),
    ] {
        let mut invalid = patch();
        invalid[field] = value;
        assert!(decode_command("ApplyRefitPatch", invalid).is_err());
    }
    let mut cmd = decode_command("ApplyRefitPatch", patch())?;
    if let CurationCommand::ApplyRefitPatch { new_events, .. } = &mut cmd {
        new_events[0].amplitude_rel = f64::NAN;
    }
    assert!(encode_command(&cmd).is_err());
    Ok(())
}

#[test]
fn producer_notes_survive_save_and_provider_reopen() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixture::write_bundle(root);
    let path = root.join(JOURNAL);
    let notes = root.join(NOTES);
    let before = fs::read(&path)?;
    let original_notes = fs::read(&notes)?;
    let mut journal = BundleJournal::open(root)?;
    let mut active = journal.records().to_vec();
    assert_eq!(active[0].note()?.unwrap().target_id, "unit-A");
    assert!(active[0].command().is_err()); // Needs the session's template name lookup.
    let mut added = note(4)?;
    added.payload["metadata"] = json!({"scale":"µV", "source":BIG});
    added.payload["journal"] = json!({"site":"lab"});
    added.payload["reviewer"] = json!({"role":"second"});
    let decoded = added.note()?.unwrap();
    assert!(matches!(
        added.command()?,
        CurationCommand::SetNote {
            target: NoteTarget::Event(BIG),
            ..
        }
    ));
    assert_eq!(decoded.journal.as_ref().unwrap()["site"], "lab");
    assert_eq!(decoded.extra["reviewer"]["role"], "second");
    active.extend([added, note(5)?]);
    journal.save(&active)?;
    let saved = fs::read(&path)?;
    let mirrors = fs::read(&notes)?;
    assert!(saved.starts_with(&before));
    assert!(mirrors.starts_with(&original_notes));
    assert_eq!(read_records(&path)?, active);
    assert_eq!(BundleJournal::open(root)?.records(), active);
    journal.save(&active)?;
    assert_eq!(fs::read(path)?, saved);
    assert_eq!(fs::read(notes)?, mirrors);
    let materialized: Vec<Value> = std::str::from_utf8(&mirrors[original_notes.len()..])?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<_>>()?;
    assert_eq!(materialized.len(), 2);
    for (row, record) in materialized.iter().zip(&active[2..]) {
        let mut expected = record.payload.clone();
        expected["seq"] = record.seq.into();
        expected["author"] = json!("Ada");
        expected["timestamp_utc"] = json!(record.timestamp_utc);
        assert_eq!(*row, expected);
    }
    let provider = JanusBundleProvider::open(root)?;
    let all = provider.notes();
    assert_eq!(all.len(), 5);
    for (seq, author) in [(1, "Ada"), (2, "Ben"), (4, "Ada"), (5, "Ada")] {
        let entry = all.iter().find(|n| n.seq == Some(seq)).unwrap();
        assert_eq!(entry.journal.as_ref().unwrap()["author"], author);
        if seq == 4 {
            assert_eq!(entry.text, "  Check overlap.\nBoth groups.  ");
            assert_eq!(entry.target_id, BIG);
            assert_eq!(entry.metadata["source"], BIG);
            assert_eq!(entry.extra["reviewer"]["role"], "second");
        }
    }
    Ok(())
}

#[test]
fn mirror_identity_is_sequence_not_text() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let path = root.join(NOTES);
    let record = note(12)?;
    let mut mirror = record.payload.clone();
    mirror["seq"] = json!(12);
    mirror["metadata"] = json!({"confidence":0.5});
    let original = format!("{mirror}\n{mirror}");
    fs::write(&path, &original)?;
    let mut journal = BundleJournal::open(root)?;
    let mut conflict = record.clone();
    conflict.payload["metadata"] = json!({"confidence":0.1});
    assert!(journal.save(&[conflict]).is_err());
    assert!(!root.join(JOURNAL).exists());
    journal.save(std::slice::from_ref(&record))?;
    assert_eq!(fs::read_to_string(&path)?, original);
    journal.save(&[record, note(13)?])?;
    let after = fs::read_to_string(&path)?;
    assert!(after.starts_with(&format!("{original}\n")));
    let last: Value = serde_json::from_str(after.lines().next_back().unwrap())?;
    assert_eq!(last["seq"], 13);
    mirror["author"] = json!("different");
    fs::write(&path, mirror.to_string())?;
    assert!(BundleJournal::open(root).is_err());
    Ok(())
}

#[test]
fn failure_preserves_both_files_and_saved_prefix() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let path = root.join(JOURNAL);
    let notes = root.join(NOTES);
    let mut journal = BundleJournal::open(root)?;
    journal.save(&[])?;
    assert_eq!(fs::read_dir(root)?.count(), 0);
    let mut active = vec![note(1)?];
    journal.save(&active)?;
    let saved = fs::read(&path)?;
    let mirrors = fs::read(&notes)?;
    assert!(journal.save(&[]).is_err());
    let mut fork = active.clone();
    fork[0].author = "other".into();
    assert!(journal.save(&fork).is_err());
    active.extend([note(3)?, note(2)?]);
    assert!(journal.save(&active).is_err());
    assert_eq!(fs::read(&path)?, saved);
    assert_eq!(fs::read(&notes)?, mirrors);
    active.pop();
    fs::write(&path, [saved.as_slice(), b" "].concat())?;
    assert!(journal.save(&active).is_err());
    assert_eq!(fs::read(&notes)?, mirrors);
    fs::write(&path, &saved)?;
    fs::remove_file(&notes)?;
    fs::create_dir(&notes)?;
    assert!(journal.save(&active).is_err());
    assert_eq!(fs::read(&path)?, saved);
    fs::remove_dir(&notes)?;
    fs::write(&notes, [mirrors.as_slice(), b" "].concat())?;
    assert!(journal.save(&active).is_err());
    assert_eq!(journal.records(), &active[..1]);
    fs::write(&notes, mirrors)?;
    journal.save(&active)?;
    assert_eq!(journal.records(), active);
    Ok(())
}

#[test]
fn replacement_directory_is_not_the_open_journal_even_without_a_manifest() -> Result<()> {
    for present in [false, true] {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("live");
        let moved = dir.path().join("moved");
        let create = || -> Result<()> {
            fs::create_dir(&root)?;
            if present {
                fs::write(root.join(JOURNAL), b"")?;
                fs::write(root.join(NOTES), b"")?;
            }
            Ok(())
        };
        create()?;
        let mut journal = BundleJournal::open(&root)?;
        fs::rename(&root, &moved)?;
        create()?;
        assert!(journal.save(&[note(1)?]).is_err());
        assert!(journal.records().is_empty());
        for path in [&root, &moved] {
            assert_eq!(fs::read_dir(path)?.count(), if present { 2 } else { 0 });
            if present {
                assert_eq!(fs::read(path.join(JOURNAL))?, b"");
                assert_eq!(fs::read(path.join(NOTES))?, b"");
            }
        }
    }
    Ok(())
}

#[test]
fn fitted_metadata_cannot_change_between_open_seed_and_save() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixture::write_bundle(root);
    let mut session = crate::open_janus(root)?;
    let mut journal = BundleJournal::open(root)?;
    let mut active = journal.records().to_vec();
    active.push(note(3)?);
    let log = fs::read(root.join(JOURNAL))?;
    let notes = fs::read(root.join(NOTES))?;
    for (name, old, new) in [
        ("manifest.json", "0fd23b4b", "1fd23b4b"),
        ("template_versions.json", "unit-B", "unit-C"),
        ("segments.json", "seg_0000", "seg_0002"),
    ] {
        let path = root.join(name);
        let before = fs::read_to_string(&path)?;
        fs::write(&path, before.replace(old, new))?;
        assert!(crate::seed_janus(&mut session).is_err(), "{name}");
        assert!(journal.save(&active).is_err(), "{name}");
        assert_eq!(fs::read(root.join(JOURNAL))?, log);
        assert_eq!(fs::read(root.join(NOTES))?, notes);
        fs::write(path, before)?;
    }
    crate::seed_janus(&mut session)?;
    journal.save(&active)?;
    assert_eq!(read_records(&root.join(JOURNAL))?, active);
    Ok(())
}

#[test]
fn seeded_session_cannot_publish_into_a_replacement_with_identical_sidecars() -> Result<()> {
    check_replaced_session(true)?;
    check_replaced_session(false)
}

fn check_replaced_session(with_sidecars: bool) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("live");
    let moved = dir.path().join("moved");
    let create = |root: &std::path::Path| -> Result<()> {
        fs::create_dir(root)?;
        fixture::write_bundle(root);
        if !with_sidecars {
            fs::remove_file(root.join(JOURNAL))?;
            fs::remove_file(root.join(NOTES))?;
        }
        Ok(())
    };
    create(&root)?;
    let log = Sidecar::read(&root.join(JOURNAL))?;
    let notes = Sidecar::read(&root.join(NOTES))?;
    let mut pending = crate::open_janus(&root)?;
    let mut session = crate::open_janus(&root)?;
    // Windows refuses to rename a directory containing mapped files. Keep
    // both journals bound to live, but map an identical fit outside it.
    #[cfg(windows)]
    {
        let mapped = dir.path().join("mapped");
        create(&mapped)?;
        pending.provider = JanusBundleProvider::open(&mapped)?;
        session.provider = JanusBundleProvider::open(&mapped)?;
    }
    crate::seed_janus(&mut session)?;
    session.dispatch(CurationCommand::SelectAlternative {
        component_id: 0,
        alt_idx: 1,
    })?;
    session.dispatch(CurationCommand::RequestDeleteEvent { event_id: 1001 })?;
    session.dispatch(CurationCommand::SetNote {
        target: NoteTarget::Event(1001),
        text: "only in the original fit".into(),
    })?;

    fs::rename(&root, &moved)?;
    create(&root)?;
    // Same manifest and log, but this fit's alternative has no event 1001.
    let path = root.join("components.jsonl");
    let other = fs::read_to_string(&path)?.replace("\"event_id\":1001", "\"event_id\":1002");
    fs::write(path, other)?;
    assert!(crate::seed_janus(&mut pending).is_err());
    assert!(pending.save_bundle_journal().is_err());
    assert!(session.save_bundle_journal().is_err());
    assert!(!session.is_saved());
    for path in [&root, &moved] {
        assert_eq!(Sidecar::read(&path.join(JOURNAL))?.prefix(), log.prefix());
        assert_eq!(Sidecar::read(&path.join(NOTES))?.prefix(), notes.prefix());
    }
    let mut replacement = crate::open_janus(&root)?;
    crate::seed_janus(&mut replacement)?;
    replacement.dispatch(CurationCommand::SelectAlternative {
        component_id: 0,
        alt_idx: 1,
    })?;
    assert!(replacement
        .dispatch(CurationCommand::RequestDeleteEvent { event_id: 1001 })
        .is_err());
    Ok(())
}

#[cfg(unix)]
#[test]
fn linked_sidecars_cannot_mutate_sources() -> Result<()> {
    for sidecar in [JOURNAL, NOTES] {
        for hard in [true, false] {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let src = root.join("templates.npy");
            let dest = root.join(sidecar);
            fs::write(&src, b"")?;
            fs::write(&dest, b"")?;
            let mut journal = BundleJournal::open(root)?;
            fs::remove_file(&dest)?;
            if hard {
                fs::hard_link(&src, &dest)?;
            } else {
                std::os::unix::fs::symlink(&src, &dest)?;
            }
            assert!(BundleJournal::open(root).is_err());
            assert!(journal.save(&[note(1)?]).is_err());
            assert!(journal.records().is_empty());
            assert_eq!(fs::read(src)?, b"");
            assert_eq!(fs::read_dir(root)?.count(), 2);
        }
    }
    Ok(())
}
