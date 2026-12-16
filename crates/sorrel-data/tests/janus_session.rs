#![cfg(feature = "native")]

#[path = "../../sorrel-io/tests/support/janus.rs"]
mod fixture;

use anyhow::Result;
use serde_json::json;
use sorrel_data::bundle::BundleRecord;
use sorrel_data::{
    open_janus, save_session, seed_janus, Actor, CommandClass, CurationCommand as Cmd,
    DuplicateMode, GenerativeEvent, Method, NoteTarget, PhyLabelOp, Session, SessionHost,
};
use sorrel_io::{
    janus::Event, ClusterId, GenerativeProvider, JanusBundleProvider, PhyLabel, PinnedEvent,
    RefitPatch, RefitWindowRequest, SampleIndex,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

type Bundle = Session<JanusBundleProvider>;
const BIG: i64 = 9_007_199_254_740_993;
const JOURNAL: &str = "curation_journal.jsonl";
const NOTES: &str = "notes.jsonl";

fn fixture() -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_bundle(dir.path());
    dir
}

fn load(dir: &TempDir) -> Result<Bundle> {
    let mut session = open_janus(dir.path())?;
    seed_janus(&mut session)?;
    Ok(session)
}

#[test]
fn cross_correlograms_exclude_the_join_between_recordings() -> Result<()> {
    let dir = fixture();
    let s = load(&dir)?;
    let a = s.janus_cluster(0).unwrap();
    let b = s.janus_cluster(1).unwrap();
    // Keep the 1024 tie and 8189 -> 8191, but not 8192 -> 8191.
    let counts = sorrel_data::ccg_or_compute(&s, a, b, 1, 4);
    assert_eq!(counts, [0, 0, 0, 0, 1, 0, 1, 0]);
    let reverse = sorrel_data::ccg_or_compute(&s, b, a, 1, 4);
    assert_eq!(reverse, [0, 0, 1, 0, 1, 0, 0, 0]);
    Ok(())
}

fn files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(files(&path));
            out.insert(path, Vec::new());
        } else {
            out.insert(path.clone(), fs::read(path).unwrap());
        }
    }
    out
}

fn events(s: &Bundle) -> Vec<Event> {
    (0..s.provider.n_events())
        .map(|i| s.provider.event(i).unwrap())
        .collect()
}

fn assert_aligned(s: &Bundle) {
    let ci = s.cluster_index();
    assert_eq!(ci.n_spikes(), s.provider.n_events());
    let mut local = vec![0; s.n_clusters() as usize];
    for (row, &cluster) in ci.spike_clusters().iter().enumerate() {
        let e = s.provider.event_for_spike(row).unwrap();
        let time =
            SampleIndex(s.provider.segments()[e.segment_id as usize].start_sample + e.sample_index);
        assert_eq!(s.janus_unit_idx(cluster), Some(e.unit_idx as i32));
        assert_eq!(s.janus_cluster(e.unit_idx as i32), Some(cluster));
        assert_eq!(ci.all_spike_times()[row], time);
        assert_eq!(ci.spike_amplitudes_global()[row], e.amplitude_rel as f32);
        assert_eq!(ci.spike_templates_global()[row], e.template_version_idx);
        let i = &mut local[cluster.idx()];
        assert_eq!(ci.global_indices(cluster)[*i], row as u32);
        assert_eq!(s.spike_times(cluster)[*i], time);
        assert_eq!(s.spike_amplitudes(cluster)[*i], e.amplitude_rel as f32);
        assert_eq!(s.spike_templates(cluster)[*i], e.template_version_idx);
        *i += 1;
    }
    for (i, n) in local.into_iter().enumerate() {
        assert_eq!(s.spike_times(ClusterId(i as u32)).len(), n);
    }
}

fn label(unit_idx: i32) -> Cmd {
    Cmd::LabelUnit {
        unit_idx,
        label: PhyLabelOp::SetGood,
    }
}

fn split(source_unit_idx: i32, event_ids: &[i64], new_unit_idx: i32) -> Cmd {
    Cmd::SplitUnit {
        source_unit_idx,
        event_ids: event_ids.to_vec(),
        new_unit_idx,
    }
}

fn select(component_id: i64, alt_idx: usize) -> Cmd {
    Cmd::SelectAlternative {
        component_id,
        alt_idx,
    }
}

fn resolve(keep: &[i64], drop: &[i64], mode: DuplicateMode) -> Cmd {
    Cmd::ResolveDuplicate {
        component_id: 0,
        keep_event_ids: keep.to_vec(),
        drop_event_ids: drop.to_vec(),
        mode,
    }
}

fn note(target: NoteTarget) -> Cmd {
    Cmd::SetNote {
        target,
        text: "same text".into(),
    }
}

#[test]
fn replay_preserves_merged_notes_and_imports_and_only_save_appends() -> Result<()> {
    let dir = fixture();
    let root = dir.path();
    let notes = root.join(NOTES);
    let journal = root.join(JOURNAL);
    let extra = r#"{"seq":8,"target_kind":"event","target_id":502,"text":"standalone","journal":{"source":"archive"}}"#;
    let materialized = fs::read_to_string(&notes)?
        .replace(r#""seq":1,"#, r#""seq":1,"metadata":{"origin":"mirror"},"#);
    fs::write(&notes, format!("{materialized}{extra}\n"))?;
    let mut initial = files(root);
    let mut s = open_janus(root)?;
    assert!(s.dispatch(label(0)).is_err());
    assert!(s.save_bundle_journal().is_err());
    seed_janus(&mut s)?;
    assert!(s.journal().disk_path().is_none());
    assert!(s.is_saved());
    assert_eq!(s.bundle_records()[0].payload["target_id"], "unit-A");
    assert_eq!(s.note(ClusterId(0)), "Keep both versions.");
    let notes_before = s.bundle_notes().to_vec();
    assert_eq!(notes_before.len(), 4);
    let mirror = notes_before.iter().find(|n| n.seq == Some(1)).unwrap();
    assert_eq!(mirror.metadata["origin"], "mirror");
    assert_eq!(mirror.journal.as_ref().unwrap()["author"], "Ada");
    assert_eq!(s.bundle_notes().last().unwrap().seq, Some(2));
    s.checkout(None)?;
    assert!(s.bundle_records().is_empty());
    assert_eq!(
        s.bundle_notes().iter().map(|n| n.seq).collect::<Vec<_>>(),
        [None, Some(8)]
    );
    assert!(s.save_bundle_journal().is_err());
    s.checkout(Some(1))?;
    assert_eq!(s.bundle_notes(), notes_before);
    assert!(s
        .apply_bundle_record(BundleRecord::new(8, "other", &label(0))?)
        .is_err());
    s.dispatch(label(0))?;
    assert_eq!(s.bundle_records()[2].seq, 9);
    assert_eq!(s.bundle_records()[2].author, "curator");
    let mut imported = BundleRecord::new(42, "annotator", &note(NoteTarget::Event(BIG)))?;
    imported.timestamp_utc = "2025-02-01T04:05:06Z".into();
    imported.payload["metadata"] = json!({"evidence": [BIG]});
    s.apply_bundle_record(imported.clone())?;
    assert!(s.apply_bundle_record(imported.clone()).is_err());
    assert!(s
        .apply_bundle_record(BundleRecord::new(11, "other", &label(0))?)
        .is_err());
    let saved_node = s.head();
    let version = s.version();
    s.dispatch(Cmd::Undo)?;
    assert_eq!(s.bundle_notes(), notes_before);
    s.dispatch(Cmd::Redo)?;
    assert_eq!(s.bundle_records().last(), Some(&imported));
    assert_eq!(
        s.bundle_notes().last().unwrap().metadata["evidence"],
        json!([BIG])
    );
    s.invalidate_dataset_caches()?;
    assert_eq!(files(root), initial);
    save_session(&mut s, root, true, |_| panic!("phy export"))?;
    let mut saved = files(root);
    assert!(saved[&notes].starts_with(&initial[&notes]));
    assert!(saved[&journal].starts_with(&initial[&journal]));
    assert_eq!(String::from_utf8_lossy(&saved[&notes]).lines().count(), 4);
    save_session(&mut s, root, false, |_| panic!("phy export"))?;
    s.dispatch(Cmd::Undo)?;
    assert!(s.save_bundle_journal().is_err());
    s.dispatch(note(NoteTarget::Component(0)))?;
    assert!(s.save_bundle_journal().is_err());
    assert_eq!(files(root), saved);
    s.checkout(saved_node)?;
    assert!(s.is_saved());
    let mut reopened = load(&dir)?;
    assert_eq!(reopened.version(), version);
    assert_eq!(reopened.bundle_records(), s.bundle_records());
    assert_eq!(reopened.bundle_notes().len(), 5);
    assert_eq!(reopened.label(ClusterId(0)), Some(PhyLabel::Good));
    reopened.dispatch(Cmd::Undo)?;
    reopened.dispatch(Cmd::Redo)?;
    assert_eq!(reopened.bundle_records().last(), Some(&imported));
    for path in [notes, journal] {
        initial.remove(&path);
        saved.remove(&path);
    }
    assert_eq!(saved, initial);
    Ok(())
}

#[test]
fn divergent_historical_unit_notes_resolve_without_a_loaded_mirror() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let mut record = s.bundle_records()[1].clone();
    record.author = "other reviewer".into();
    s.checkout(Some(0))?;
    let mut unknown = record.clone();
    unknown.payload["target_id"] = json!("unit-unknown");
    assert!(s.apply_bundle_record(unknown).is_err());
    assert_eq!(s.head(), Some(0));
    s.apply_bundle_record(record.clone())?;
    assert_eq!(s.bundle_records().last(), Some(&record));
    let imported = s.bundle_notes().last().unwrap();
    assert_eq!(imported.target_id, "unit-A");
    assert_eq!(
        imported.journal.as_ref().unwrap()["author"],
        "other reviewer"
    );
    assert_eq!(s.note(ClusterId(0)), "Keep both versions.");
    assert_eq!(s.note(ClusterId(1)), "");
    s.dispatch(note(NoteTarget::Unit(0)))?;
    assert_eq!(s.bundle_records().last().unwrap().payload["target_id"], 0);
    Ok(())
}

fn standalone_mirror() -> Result<(TempDir, BundleRecord)> {
    let dir = fixture();
    let journal = dir.path().join(JOURNAL);
    let log = fs::read_to_string(&journal)?;
    fs::write(journal, format!("{}\n", log.lines().next().unwrap()))?;
    let mut record = BundleRecord::new(
        2,
        "Ben",
        &Cmd::SetNote {
            target: NoteTarget::Unit(0),
            text: "  keep\nboth lines  ".into(),
        },
    )?;
    record.timestamp_utc = "2026-01-02T03:05:06Z".into();
    record.payload["metadata"] = json!({"channel": 2, "shared": BIG});
    record.payload["evidence"] = json!([BIG]);
    let mirror = json!({
        "seq": 2, "target_kind": "unit", "target_id": 0, "text": record.payload["text"],
        "metadata": {"source": "mirror", "shared": BIG}, "author": record.author,
        "journal": {"timestamp_utc": record.timestamp_utc, "revision": 7}, "review": true,
    });
    let notes = dir.path().join(NOTES);
    let existing = fs::read_to_string(&notes)?;
    fs::write(notes, format!("{existing}{mirror}\n"))?;
    Ok((dir, record))
}

#[test]
fn matching_import_pairs_once_and_restores_the_standalone_note_on_other_branches() -> Result<()> {
    let (dir, record) = standalone_mirror()?;
    let root = dir.path();
    let before = files(root);
    let mut s = load(&dir)?;
    let standalone = s.bundle_notes().to_vec();
    assert_eq!(
        standalone.iter().map(|n| n.seq).collect::<Vec<_>>(),
        [None, Some(2), Some(1)]
    );
    s.apply_bundle_record(record.clone())?;
    let paired_head = s.head();
    let paired = s.bundle_notes().to_vec();
    assert_eq!(
        paired.iter().map(|n| n.seq).collect::<Vec<_>>(),
        [None, Some(1), Some(2)]
    );
    let joined = paired.last().unwrap();
    assert_eq!(
        joined.metadata,
        json!({"source": "mirror", "channel": 2, "shared": BIG})
    );
    assert_eq!(joined.extra["review"], true);
    assert_eq!(joined.extra["evidence"], json!([BIG]));
    let provenance = joined.journal.as_ref().unwrap();
    assert_eq!(provenance["author"], "Ben");
    assert_eq!(provenance["timestamp_utc"], "2026-01-02T03:05:06Z");
    assert_eq!(provenance["revision"], 7);
    assert_eq!(joined.text, "  keep\nboth lines  ");
    assert_eq!(s.note(ClusterId(0)), joined.text);
    assert!(s.apply_bundle_record(record.clone()).is_err());
    s.dispatch(Cmd::Undo)?;
    assert_eq!(s.bundle_notes(), standalone);
    assert_eq!(s.note(ClusterId(0)), "Keep both versions.");
    s.dispatch(Cmd::Redo)?;
    assert_eq!(s.bundle_notes(), paired);
    assert_eq!(s.bundle_records().last(), Some(&record));
    s.dispatch(Cmd::Undo)?;
    s.dispatch(label(1))?;
    let other = s.head();
    assert_eq!(s.bundle_records().last().unwrap().seq, 3);
    s.checkout(paired_head)?;
    assert_eq!(s.bundle_notes(), paired);
    s.checkout(other)?;
    assert_eq!(s.bundle_notes(), standalone);
    s.checkout(paired_head)?;
    assert_eq!(files(root), before);
    s.save_bundle_journal()?;
    assert_eq!(fs::read(root.join(NOTES))?, before[&root.join(NOTES)]);
    let mut reopened = load(&dir)?;
    assert_eq!(reopened.bundle_records(), s.bundle_records());
    assert_eq!(reopened.bundle_notes(), paired);
    assert_eq!(reopened.note(ClusterId(0)), joined.text);
    reopened.dispatch(Cmd::SetNote {
        target: NoteTarget::Unit(0),
        text: joined.text.clone(),
    })?;
    assert_eq!(reopened.bundle_records().last().unwrap().seq, 3);
    reopened.save_bundle_journal()?;
    let again = load(&dir)?;
    let repeated: Vec<_> = again
        .bundle_notes()
        .iter()
        .filter(|n| n.text == joined.text)
        .map(|n| n.seq)
        .collect();
    assert_eq!(repeated, [Some(2), Some(3)]);
    Ok(())
}

#[test]
fn conflicting_standalone_imports_are_atomic_and_preserve_redo() -> Result<()> {
    let (dir, record) = standalone_mirror()?;
    let mut s = load(&dir)?;
    s.dispatch(label(1))?;
    s.dispatch(Cmd::Undo)?;
    let digest = s.journal().digest()?;
    let notes = s.bundle_notes().to_vec();
    let records = s.bundle_records().to_vec();
    let mut author = record.clone();
    author.author = "Ada".into();
    let mut time = record.clone();
    time.timestamp_utc = "2026-01-02T03:05:07Z".into();
    let mut conflicts = vec![author, time, BundleRecord::new(2, "Ben", &label(0))?];
    for (field, value) in [
        ("target_kind", json!("component")),
        ("target_id", json!(1)),
        ("text", json!("keep\nboth lines")),
        ("metadata", json!({"shared": 0})),
        ("review", json!(false)),
        ("revision", json!(8)),
    ] {
        let mut conflict = record.clone();
        conflict.payload[field] = value;
        conflicts.push(conflict);
    }
    for conflict in conflicts {
        assert!(s.apply_bundle_record(conflict).is_err());
        assert_eq!(s.journal().digest()?, digest);
        assert_eq!(s.bundle_records(), records);
        assert_eq!(s.bundle_notes(), notes);
        assert_eq!(s.note(ClusterId(0)), "Keep both versions.");
        assert_eq!(s.labels(), [PhyLabel::Unsorted; 2]);
    }
    s.dispatch(Cmd::Redo)?;
    assert_eq!(s.label(ClusterId(1)), Some(PhyLabel::Good));
    Ok(())
}

#[test]
fn host_batch_uses_live_tied_spike_order_and_dense_ids_for_sparse_units() -> Result<()> {
    let dir = fixture();
    let s = load(&dir)?;
    let fitted = events(&s);
    let start = s.head();
    let host = SessionHost::new(s);
    let agent = Actor::Agent {
        client: "reviewer".into(),
    };
    let batch = Cmd::batch(vec![
        Cmd::Merge {
            sources: vec![ClusterId(0), ClusterId(1)],
            target: ClusterId(1),
        },
        Cmd::Split {
            cluster: ClusterId(1),
            spike_idx: vec![0, 2, 6],
            new_cluster: ClusterId(0),
            by: Method::Manual,
        },
        Cmd::Note {
            cluster: ClusterId(2),
            text: "both recordings".into(),
        },
        Cmd::Relabel {
            cluster: ClusterId(2),
            op: PhyLabelOp::SetGood,
        },
    ])
    .unwrap();
    let edit = host.apply(agent.clone(), batch)?;
    let records = host.read().bundle_records().to_vec();
    assert_eq!(records.len(), 6);
    assert!(records[2..].iter().all(|r| r.author == "reviewer"));
    assert_eq!(records[3].payload["event_ids"], json!([102, BIG, 502]));
    assert_eq!(
        host.read().spike_times(ClusterId(2)),
        [1024, 4096, 12288].map(SampleIndex)
    );
    assert_eq!(host.read().note(ClusterId(2)), "both recordings");
    assert_eq!(host.read().label(ClusterId(2)), Some(PhyLabel::Good));
    assert_eq!(host.read().provider.event(0).unwrap().unit_idx, 1);
    assert_eq!(host.read().provider.event(1).unwrap().unit_idx, 2);
    assert_aligned(&host.read());
    host.apply_built(Actor::Human, |_| Ok(Some(Cmd::Undo)))?;
    assert_eq!(host.read().head(), start);
    assert_eq!(events(&host.read()), fitted);
    assert_eq!(host.read().n_clusters(), 2);
    host.apply(Actor::Human, Cmd::Redo)?;
    assert_eq!(host.read().bundle_records(), records);
    assert_eq!(host.read().version(), edit.version);
    let child = ClusterId(3);
    let sparse = host.apply(Actor::Human, split(2, &[BIG, 502, 102], i32::MAX))?;
    assert_eq!(sparse.clusters, [ClusterId(2), child]);
    assert_eq!(host.read().janus_cluster(i32::MAX), Some(child));
    assert_eq!(host.read().n_clusters(), 4);
    let relabel = host
        .apply_built(agent, |_| {
            Ok(Some(Cmd::Relabel {
                cluster: child,
                op: PhyLabelOp::SetMua,
            }))
        })?
        .unwrap();
    assert_eq!(relabel.clusters, [child]);
    assert_eq!(
        host.read().bundle_records().last().unwrap().payload["unit_idx"],
        i32::MAX
    );
    assert_eq!(host.apply(Actor::Human, Cmd::Undo)?.clusters, [child]);
    host.checkout(Actor::Human, edit.node)?;
    assert_eq!(host.read().janus_cluster(i32::MAX), None);
    host.checkout(Actor::Human, relabel.node)?;
    assert_eq!(host.read().label(child), Some(PhyLabel::Mua));
    assert_aligned(&host.read());
    host.write().save_bundle_journal()?;
    let reopened = load(&dir)?;
    assert_eq!(reopened.version(), relabel.version);
    assert_eq!(events(&reopened), events(&host.read()));
    assert_eq!(reopened.janus_unit_idx(child), Some(i32::MAX));
    assert_aligned(&reopened);
    Ok(())
}

#[test]
fn janus_merge_changes_only_assignments_even_when_a_trial_repopulates_the_source() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let (source, target) = (ClusterId(0), ClusterId(1));
    s.dispatch(label(0))?;
    s.dispatch(Cmd::LabelUnit {
        unit_idx: 1,
        label: PhyLabelOp::SetMua,
    })?;
    s.dispatch(note(NoteTarget::Unit(1)))?;
    let annotations = |s: &Bundle| {
        assert_eq!(s.labels(), [PhyLabel::Good, PhyLabel::Mua]);
        assert_eq!(s.note(source), "Keep both versions.");
        assert_eq!(s.note(target), "same text");
        for unit in [source, target] {
            assert!(s.tags(unit).is_empty());
            assert!(s.parents(unit).is_empty());
        }
    };
    let fitted = events(&s);
    let memberships = [target, source].map(|c| (c, s.cluster_index().global_indices(c).to_vec()));
    let notes = s.bundle_notes().to_vec();
    s.dispatch(Cmd::MergeUnits {
        source_unit_idxs: vec![0],
        target_unit_idx: 1,
    })?;
    let merge = s.head().unwrap();
    let merged = events(&s);
    assert!(merged.iter().all(|e| e.unit_idx == 1));
    assert!(s.spike_times(source).is_empty());
    assert!(s.has_pre_edit(merge));
    assert_eq!(s.pre_edit_spikes(merge).unwrap(), memberships);
    assert_eq!(s.pre_merge_spikes(merge, target).unwrap(), memberships);
    assert_eq!(s.last_merge_into(target), Some(merge));
    annotations(&s);
    assert_aligned(&s);
    s.dispatch(select(0, 0))?;
    let selected = s.head();
    assert_eq!(s.spike_times(source), [SampleIndex(1024)]);
    assert_eq!(s.bundle_notes(), notes);
    assert!(s.pre_edit_spikes(merge).is_none());
    annotations(&s);
    assert_aligned(&s);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), merged);
    assert_eq!(s.last_merge_into(target), Some(merge));
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), fitted);
    annotations(&s);
    s.dispatch(Cmd::Redo)?;
    assert_eq!(events(&s), merged);
    annotations(&s);
    s.checkout(selected)?;
    s.save_bundle_journal()?;
    let mut reopened = load(&dir)?;
    assert_eq!(events(&reopened), events(&s));
    assert_eq!(reopened.bundle_records(), s.bundle_records());
    annotations(&reopened);
    reopened.checkout(Some(merge))?;
    assert_eq!(reopened.pre_edit_spikes(merge).unwrap(), memberships);
    annotations(&reopened);
    assert_aligned(&reopened);
    Ok(())
}

#[test]
fn sparse_merge_preserves_split_annotations_and_restores_wire_unit_ids() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    s.dispatch(split(0, &[BIG], i32::MAX))?;
    s.dispatch(label(i32::MAX))?;
    let child = s.janus_cluster(i32::MAX).unwrap();
    let parent = ClusterId(0);
    let before = events(&s);
    let tags = s.tags(parent).to_vec();
    s.dispatch(Cmd::MergeUnits {
        source_unit_idxs: vec![0],
        target_unit_idx: i32::MAX,
    })?;
    assert_eq!(s.tags(parent), tags);
    assert!(s.tags(child).is_empty());
    assert_eq!(s.parents(child), [parent]);
    assert_eq!(s.note(child), "");
    assert_eq!(s.last_merge_into(child), s.head());
    assert_aligned(&s);
    s.dispatch(Cmd::MergeUnits {
        source_unit_idxs: vec![i32::MAX],
        target_unit_idx: 1,
    })?;
    assert_eq!(s.label(child), Some(PhyLabel::Good));
    s.dispatch(Cmd::Undo)?;
    assert_eq!(s.provider.event(1).unwrap().unit_idx, i32::MAX as u32);
    assert_aligned(&s);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), before);
    assert_aligned(&s);
    Ok(())
}

#[test]
fn alternatives_and_resolutions_replace_only_the_active_component() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let fitted = events(&s);
    let waveform = s.template_waveform(1).unwrap().to_vec();
    let preview = s.provider.preview_window(
        0,
        1016,
        1033,
        None,
        &s.provider.component(0)?.alternatives[1],
    )?;
    s.dispatch(Cmd::MergeUnits {
        source_unit_idxs: vec![0, 1],
        target_unit_idx: 1,
    })?;
    let merge = s.head().unwrap();
    let merged = events(&s);
    s.dispatch(resolve(&[101, 102], &[], DuplicateMode::Superposition))?;
    s.dispatch(resolve(&[102], &[101], DuplicateMode::SingleUnit))?;
    let custom = events(&s);
    assert_eq!(custom, merged[1..]);
    assert_eq!(s.provider.component(0)?.selected_alternative_idx, None);
    assert!(s.pre_edit_spikes(merge).is_none());
    assert!(s.dispatch(note(NoteTarget::Event(101))).is_err());
    assert_aligned(&s);
    s.dispatch(select(0, 1))?;
    let selected = events(&s);
    assert_eq!((selected[0].event_id, selected[0].unit_idx), (1001, 0));
    assert_eq!(selected[1..], merged[2..]);
    assert_eq!(s.provider.reconstruct_window(0, 1016, 1033, None)?, preview);
    assert_eq!(s.template_waveform(1).unwrap(), waveform);
    assert_aligned(&s);
    s.save_bundle_journal()?;
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), custom);
    assert_eq!(s.provider.component(0)?.selected_alternative_idx, None);
    s.dispatch(Cmd::Redo)?;
    assert_eq!(events(&s), selected);
    let mut reopened = load(&dir)?;
    assert_eq!(events(&reopened), selected);
    assert_eq!(
        reopened.provider.component(0)?.selected_alternative_idx,
        Some(1)
    );
    reopened.checkout(Some(merge))?;
    assert_eq!(reopened.last_merge_into(ClusterId(1)), Some(merge));
    assert_eq!(events(&reopened), merged);
    reopened.dispatch(Cmd::Undo)?;
    assert_eq!(events(&reopened), fitted);
    assert_eq!(
        reopened.provider.component(0)?.selected_alternative_idx,
        Some(0)
    );
    assert_aligned(&reopened);
    Ok(())
}

#[test]
fn signed_trial_ids_survive_split_replacement_undo_and_save() -> Result<()> {
    let dir = fixture();
    let path = dir.path().join("components.jsonl");
    let data = fs::read_to_string(&path)?.replace("\"event_id\":1001", "\"event_id\":-901");
    fs::write(path, data)?;
    let mut s = load(&dir)?;
    s.dispatch(select(0, 1))?;
    s.dispatch(split(0, &[-901, BIG], 40))?;
    let split_events = events(&s);
    assert_eq!(split_events[0].event_id, -901);
    assert_eq!(split_events[0].unit_idx, 40);
    s.dispatch(select(0, 0))?;
    assert_eq!(s.spike_times(ClusterId(2)), [SampleIndex(4096)]);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), split_events);
    assert_aligned(&s);
    s.save_bundle_journal()?;
    let reopened = load(&dir)?;
    assert_eq!(events(&reopened), split_events);
    assert_aligned(&reopened);
    Ok(())
}

#[test]
fn scored_silence_is_distinct_from_unscored_or_nonreplayable_trials() -> Result<()> {
    let dir = fixture();
    // Replace one trial in the temporary copy without shifting JSONL index offsets.
    let path = dir.path().join("components.jsonl");
    let mut data = fs::read_to_string(&path)?;
    let start = data.find(r#"{"alt_idx":1,"#).unwrap();
    let end = data.find(r#"],"rejected":[]"#).unwrap();
    let trials = r#"{"alt_idx":7,"score":1,"seed_ids":[],"events":[]},{"alt_idx":8,"score":2,"seed_ids":[11],"replayable":false}"#;
    data.replace_range(start..end, &format!("{trials:width$}", width = end - start));
    fs::write(path, data)?;
    let mut s = load(&dir)?;
    let fitted = events(&s);
    assert!(s.dispatch(select(0, 8)).is_err());
    assert!(s.dispatch(select(1, 0)).is_err());
    assert!(s.dispatch(select(0, 1)).is_err());
    s.dispatch(select(0, 7))?;
    assert_eq!(events(&s), fitted[2..]);
    assert_eq!(s.provider.component(0)?.selected_alternative_idx, Some(7));
    assert_aligned(&s);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), fitted);
    assert_aligned(&s);
    Ok(())
}

#[test]
fn promotion_requires_a_matching_rejection_and_either_abstention_signal() -> Result<()> {
    for (status, reason, eligible) in [
        ("truncated", "abstained", true),
        ("truncated", "duplicate", false),
        ("abstained", "duplicate", true),
    ] {
        let dir = fixture();
        let path = dir.path().join("components.jsonl");
        // Same-width substitutions keep the component index intact.
        let data = fs::read_to_string(&path)?
            .replace(
                r#""status":"abstained""#,
                &format!(r#""status":"{status}""#),
            )
            .replace(
                r#""reason":"abstained""#,
                &format!(r#""reason":"{reason}""#),
            );
        fs::write(path, data)?;
        let mut s = load(&dir)?;
        let fitted = events(&s);
        let promote = |rejected_seed_id| Cmd::PromoteAbstention {
            component_id: 3,
            rejected_seed_id,
            target_unit_idx: 1,
        };
        assert!(s.dispatch(promote(42)).is_err());
        if eligible {
            s.dispatch(promote(41))?;
            assert_eq!(
                s.bundle_records().last().unwrap().class,
                CommandClass::Physical
            );
            s.save_bundle_journal()?;
            let reopened = load(&dir)?;
            assert_eq!(reopened.bundle_records(), s.bundle_records());
            assert_eq!(events(&reopened), fitted);
        } else {
            assert!(s.dispatch(promote(41)).is_err());
            assert_eq!(s.bundle_records().len(), 2);
        }
        assert_eq!(events(&s), fitted);
    }
    Ok(())
}

#[test]
fn physical_requests_are_deferred_but_patches_replace_only_named_events() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let fitted = events(&s);
    let cmd = Cmd::batch(vec![
        Cmd::PromoteAbstention {
            component_id: 3,
            rejected_seed_id: 41,
            target_unit_idx: 1,
        },
        Cmd::RequestRescueSpike {
            segment_id: 1,
            sample_index: 10239,
            channel_hint: Some(2),
            target_unit_idx: 0,
        },
        Cmd::RequestDeleteEvent { event_id: BIG },
        Cmd::ApplyRefitPatch {
            refit_id: "producer-patch".into(),
            component_id: Some(0),
            replaced_event_ids: vec![101],
            new_events: vec![GenerativeEvent {
                event_id: -91,
                unit_idx: 1,
                template_version_idx: 1,
                component_id: Some(0),
                sample_index: 1040,
                amplitude_rel: 1.25,
                ..Default::default()
            }],
            new_residual_l2: 3.25,
            patch_sha256: "ab".repeat(32),
        },
    ])
    .unwrap();
    s.dispatch(cmd)?;
    let records = s.bundle_records().to_vec();
    assert!(records[2..]
        .iter()
        .all(|r| r.class == CommandClass::Physical));
    assert_eq!(records[5].payload["patch_sha256"], "ab".repeat(32));
    assert_eq!(records[5].payload["new_events"][0]["event_id"], -91);
    let patched = events(&s);
    assert_eq!(patched[0], fitted[1]);
    assert_eq!(patched[1].event_id, -91);
    assert_eq!(patched[2..], fitted[2..]);
    assert_eq!(s.provider.component(0)?.selected_alternative_idx, None);
    assert_eq!(s.pending_refits(), records[2..5].iter().collect::<Vec<_>>());
    assert!(s.dispatch(note(NoteTarget::Event(101))).is_err());
    let baseline = load(&dir)?;
    let diff = sorrel_data::diff::diff_janus(&baseline, &s)?;
    assert_eq!(diff.assignments[0].event_id, -91);
    assert_eq!(diff.assignments[1].event_id, 101);
    let component = diff.components[0].after.as_ref().unwrap();
    assert_eq!(component.active_event_ids, [102, -91]);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), fitted);
    assert_eq!(s.provider.component(0)?.selected_alternative_idx, Some(0));
    assert_aligned(&s);
    assert_eq!(s.bundle_records(), &records[..2]);
    s.dispatch(Cmd::Redo)?;
    assert_eq!(events(&s), patched);
    s.save_bundle_journal()?;
    let reopened = load(&dir)?;
    assert_eq!(reopened.bundle_records(), records);
    assert_eq!(events(&reopened), patched);
    assert_eq!(reopened.pending_refits(), s.pending_refits());
    assert_aligned(&reopened);
    Ok(())
}

fn patch(removed: &[i64], new_events: Vec<GenerativeEvent>) -> RefitPatch {
    RefitPatch {
        refit_id: "fit-A".into(),
        replaced_event_ids: removed.to_vec(),
        new_events,
        alternatives: vec![],
        residual_l2_before: 7.5,
        residual_l2_after: 2.25,
        patch_sha256: "f0".repeat(32),
    }
}

fn fit(id: i64, segment_id: u32, sample_index: i64) -> GenerativeEvent {
    GenerativeEvent {
        event_id: id,
        segment_id,
        sample_index,
        amplitude_rel: 1.0,
        unit_idx: 1,
        template_version_idx: 1,
        ..Default::default()
    }
}

#[test]
fn live_refit_pins_constrain_survivors_and_replacements() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let before = events(&s);
    let digest = s.journal().digest()?;
    let mut req = RefitWindowRequest {
        t_start: 1016,
        t_stop: 1033,
        component_id: Some(0),
        pinned_events: vec![
            PinnedEvent {
                event_id: 101,
                unit_idx: 1,
            },
            PinnedEvent {
                event_id: 102,
                unit_idx: 0,
            },
        ],
        ..Default::default()
    };
    s.prepare_refit(&mut req)?;
    for bad in [
        patch(&[102], vec![]),
        patch(&[102], vec![fit(102, 0, 1025)]),
    ] {
        assert!(s.apply_refit(&req, bad, None).is_err());
    }
    // Pin 102 to a different unit: keeping its current fit no longer suffices.
    req.pinned_events[1].unit_idx = 1;
    s.prepare_refit(&mut req)?;
    assert!(s.apply_refit(&req, patch(&[], vec![]), None).is_err());
    assert_eq!(events(&s), before);
    assert_eq!(s.journal().digest()?, digest);
    s.apply_refit(&req, patch(&[102], vec![fit(102, 0, 1025)]), None)?;
    let after = events(&s);
    assert_eq!(after[0], before[0]);
    assert_eq!((after[1].event_id, after[1].unit_idx), (102, 1));
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), before);
    Ok(())
}

#[test]
fn live_evidence_only_refit_swaps_selection_without_changing_replay() -> Result<()> {
    for selected in [0, 1] {
        let dir = fixture();
        let mut s = load(&dir)?;
        let mut req = RefitWindowRequest {
            t_start: 1016,
            t_stop: 1033,
            component_id: Some(0),
            ..Default::default()
        };
        if selected == 1 {
            s.dispatch(select(0, 1))?;
        }
        let before = s.provider.component(0)?;
        assert_eq!(before.selected_alternative_idx, Some(selected));
        s.prepare_refit(&mut req)?;
        let mut trial = before.alternatives[0].clone();
        trial.alt_idx = 7;
        let mut response = patch(&[], vec![]);
        response.alternatives.push(trial);
        s.apply_refit(&req, response, None)?;
        let live = s.provider.component(0)?;
        assert_eq!(live.selected_alternative_idx, None);
        assert_eq!(live.alternatives[0].alt_idx, 7);
        s.dispatch(Cmd::Undo)?;
        assert_eq!(json!(s.provider.component(0)?), json!(before));
        s.dispatch(Cmd::Redo)?;
        assert_eq!(json!(s.provider.component(0)?), json!(live));
        s.save_bundle_journal()?;
        let reopened = load(&dir)?;
        assert_eq!(json!(reopened.provider.component(0)?), json!(before));
        assert_eq!(events(&reopened), events(&s));
    }
    Ok(())
}

#[test]
fn undo_does_not_make_an_allocated_refit_id_available_again() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let delete = Cmd::RequestDeleteEvent { event_id: BIG };
    let req = s.physical_refit(&delete)?;
    let id = req.min_next_event_id.unwrap();
    let before = events(&s);
    let version = s.version();
    let response = || patch(&[BIG], vec![fit(id, 0, 4096)]);
    s.apply_refit(&req, response(), None)?;
    let allocated = events(&s);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(s.version(), version);
    assert_eq!(events(&s), before);
    let digest = s.journal().digest()?;
    let request = Some((Actor::Human, delete.clone()));
    assert!(s.apply_refit(&req, response(), request).is_err());
    assert_eq!(s.journal().digest()?, digest);
    assert_eq!(events(&s), before);
    assert_eq!(s.physical_refit(&delete)?.min_next_event_id, Some(id + 1));
    s.dispatch(Cmd::Redo)?;
    assert_eq!(events(&s), allocated);
    Ok(())
}

#[test]
fn live_standalone_refit_is_atomic_and_replays_exactly() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let unrelated = Cmd::RequestDeleteEvent { event_id: 501 };
    s.dispatch(unrelated)?;
    s.dispatch(Cmd::MergeUnits {
        source_unit_idxs: vec![0],
        target_unit_idx: 1,
    })?;
    let merge = s.head().unwrap();
    let original = events(&s);
    let y = |s: &Bundle| s.provider.reconstruct_window(0, 4096, 4097, None);
    let before = y(&s)?;
    let norm = s.provider.residual_l2(0)?;
    let delete = Cmd::RequestDeleteEvent { event_id: BIG };
    let req = s.physical_refit(&delete)?;
    assert_eq!(req.component_id, None);
    assert_eq!(req.forbidden_event_ids, [BIG]);
    assert_eq!(req.current_events.as_deref().unwrap(), &original[2..3]);
    assert_eq!(req.min_next_event_id, Some(BIG + 1));
    s.dispatch(label(1))?;
    s.dispatch(Cmd::Undo)?;
    let digest = s.journal().digest()?;
    let records = s.bundle_records().to_vec();
    let request = || Some((Actor::Human, delete.clone()));
    let collision = patch(&[BIG], vec![fit(101, 0, 4096)]);
    assert!(s.apply_refit(&req, collision, request()).is_err());
    assert_eq!(s.bundle_records(), records);
    assert_eq!(s.journal().digest()?, digest);
    assert_eq!(s.head(), Some(merge));
    assert_eq!(events(&s), original);
    s.dispatch(Cmd::Redo)?;
    assert_eq!(s.label(ClusterId(1)), Some(PhyLabel::Good));
    s.dispatch(Cmd::Undo)?;
    s.apply_refit(&req, patch(&[BIG], vec![fit(BIG + 1, 0, 4096)]), request())?;
    let changed = events(&s);
    assert_eq!(changed[2].component_id, -1);
    assert_eq!(changed[2].event_id, BIG + 1);
    assert_eq!(y(&s)?, [-4., -15., -59.]);
    let after_norm = s.provider.residual_l2(0)?;
    assert_ne!(after_norm, norm);
    assert_aligned(&s);
    assert!(!s.has_pre_edit(merge));
    let records = s.bundle_records().to_vec();
    assert_eq!(s.pending_refits(), [&records[2]]);
    let record = records.last().unwrap();
    assert_eq!(record.author, "janus-refit/v1");
    assert_eq!(record.class, CommandClass::Physical);
    assert_eq!(record.kind, "ApplyRefitPatch");
    assert_eq!(
        record.payload,
        json!({
            "refit_id": "fit-A", "component_id": null, "replaced_event_ids": [BIG],
            "new_events": [fit(BIG + 1, 0, 4096)], "new_residual_l2": 2.25,
            "patch_sha256": "f0".repeat(32)
        })
    );
    s.dispatch(Cmd::Undo)?;
    assert_eq!(s.pending_refits(), [&records[2], &records[4]]);
    assert_eq!(events(&s), original);
    assert_eq!(y(&s)?, before);
    assert_eq!(s.provider.residual_l2(0)?, norm);
    assert!(s.has_pre_edit(merge));
    assert_aligned(&s);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(s.head(), Some(merge));
    assert_eq!(s.physical_refit(&delete)?.min_next_event_id, Some(BIG + 2));
    s.dispatch(Cmd::Redo)?;
    s.dispatch(Cmd::Redo)?;
    assert_eq!(events(&s), changed);
    assert_eq!(s.bundle_records(), records);
    s.save_bundle_journal()?;
    let reopened = load(&dir)?;
    assert_eq!(events(&reopened), changed);
    assert_eq!(reopened.provider.residual_l2(0)?, after_norm);
    assert_eq!(reopened.bundle_records(), records);
    assert_eq!(reopened.pending_refits(), [&records[2]]);
    assert_aligned(&reopened);
    Ok(())
}

#[test]
fn live_rescue_promotion_and_explicit_windows_use_local_active_evidence() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let mut req = RefitWindowRequest {
        segment_id: 1,
        t_start: 1,
        t_stop: 4001,
        ..Default::default()
    };
    s.prepare_refit(&mut req)?;
    assert_eq!(req.current_events.as_ref().unwrap()[0].event_id, 501);
    req.t_stop += 1;
    assert!(s.prepare_refit(&mut req).is_err());
    req.t_start = 10239;
    req.t_stop = 10241;
    assert!(s.prepare_refit(&mut req).is_err());
    let rescue = Cmd::RequestRescueSpike {
        segment_id: 1,
        sample_index: 10239,
        channel_hint: Some(2),
        target_unit_idx: 1,
    };
    let req = s.physical_refit(&rescue)?;
    assert_eq!(req.t_stop, 10240);
    assert_eq!(req.rescue_hints[0].channel_hint, Some(2));
    s.dispatch(rescue)?;
    let mut new = fit(BIG + 1, 1, 10239);
    new.amplitude_rel = 1.2345678901234567;
    s.apply_refit(&req, patch(&[], vec![new]), None)?;
    assert!(s.pending_refits().is_empty());
    assert_eq!(events(&s).last().unwrap().amplitude_rel, 1.2345678901234567);
    assert_aligned(&s);
    let promote = Cmd::PromoteAbstention {
        component_id: 3,
        rejected_seed_id: 41,
        target_unit_idx: 1,
    };
    let req = s.physical_refit(&promote)?;
    assert_eq!((req.segment_id, req.component_id), (1, Some(3)));
    assert_eq!(req.rescue_hints[0].sample_index, 2048);
    let mut response = patch(&[], vec![fit(BIG + 2, 1, 2048)]);
    let mut trial = s.provider.component(0)?.alternatives.remove(0);
    trial.events.clear();
    response.alternatives.push(trial);
    s.apply_refit(&req, response, Some((Actor::Human, promote)))?;
    assert_eq!(events(&s)[6].component_id, 3);
    assert!(s.pending_refits().is_empty());
    assert_eq!(s.provider.component(3)?.alternatives[0].segment_id, 1);
    assert!(s.dispatch(select(3, 0)).is_err());
    s.dispatch(Cmd::Undo)?;
    assert!(s.provider.component(3)?.alternatives.is_empty());
    assert_eq!(s.pending_refits()[0].kind, "PromoteAbstention");
    s.dispatch(Cmd::Redo)?;
    assert_eq!(s.provider.component(3)?.alternatives[0].component_id, 3);
    s.save_bundle_journal()?;
    let reopened = load(&dir)?;
    assert_eq!(events(&reopened), events(&s));
    assert!(reopened.pending_refits().is_empty());
    assert_aligned(&reopened);
    Ok(())
}

#[test]
fn patched_sparse_units_survive_ties_split_undo_and_replay() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let initial = events(&s);
    s.dispatch(split(0, &[102], i32::MAX))?;
    let split_events = events(&s);
    let mut req = RefitWindowRequest {
        t_start: 1016,
        t_stop: 1033,
        component_id: Some(0),
        ..Default::default()
    };
    s.prepare_refit(&mut req)?;
    let mut changed = fit(102, 0, 1024);
    changed.unit_idx = i32::MAX;
    changed.template_version_idx = 0;
    s.apply_refit(&req, patch(&[102], vec![fit(-5, 0, 1024), changed]), None)?;
    let patched = events(&s);
    assert_eq!(patched[0].event_id, -5);
    assert_eq!(s.provider.event_for_spike(0).unwrap().event_id, 102);
    assert_eq!(s.cluster_index().global_indices(ClusterId(2)), [0]);
    assert_aligned(&s);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), split_events);
    assert_aligned(&s);
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), initial);
    assert_eq!(s.n_clusters(), 2);
    s.dispatch(Cmd::Redo)?;
    s.dispatch(Cmd::Redo)?;
    assert_eq!(events(&s), patched);
    s.save_bundle_journal()?;
    let reopened = load(&dir)?;
    assert_eq!(events(&reopened), patched);
    assert_aligned(&reopened);
    Ok(())
}

#[test]
fn bad_patches_and_partial_batches_do_not_mutate_fit_or_history() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    let before = events(&s);
    let digest = s.journal().digest()?;
    let base = fit(99, 0, 1024);
    let cmd = |ids: &[i64], new_events| Cmd::ApplyRefitPatch {
        refit_id: "test".into(),
        component_id: None,
        replaced_event_ids: ids.to_vec(),
        new_events,
        new_residual_l2: 0.,
        patch_sha256: "a1".repeat(32),
    };
    for bad in [
        cmd(&[101, 101], vec![]),
        cmd(&[1001], vec![]),
        cmd(&[], vec![base.clone(), base.clone()]),
        cmd(&[], vec![fit(102, 0, 1024)]),
        cmd(&[], vec![fit(100, 0, 1024), base.clone()]),
        cmd(&[], vec![fit(100, 1, 0), base.clone()]),
        cmd(&[], vec![fit(100, 0, 1025), base.clone()]),
        cmd(&[], vec![fit(100, 2, 0)]),
        cmd(&[], vec![fit(100, 0, 8192)]),
        cmd(
            &[],
            vec![GenerativeEvent {
                component_id: Some(2),
                ..base.clone()
            }],
        ),
        cmd(
            &[],
            vec![GenerativeEvent {
                unit_idx: -1,
                ..base.clone()
            }],
        ),
        cmd(
            &[],
            vec![GenerativeEvent {
                template_version_idx: 3,
                ..base.clone()
            }],
        ),
        cmd(
            &[],
            vec![GenerativeEvent {
                amplitude_rel: f64::NAN,
                ..base.clone()
            }],
        ),
        cmd(
            &[],
            vec![GenerativeEvent {
                fractional_offset: f64::INFINITY,
                ..base.clone()
            }],
        ),
        Cmd::batch(vec![cmd(&[101], vec![base.clone()]), cmd(&[], vec![base])]).unwrap(),
    ] {
        assert!(s.dispatch(bad).is_err());
        assert_eq!(events(&s), before);
        assert_eq!(s.provider.component(0)?.selected_alternative_idx, Some(0));
        assert_eq!(s.journal().digest()?, digest);
        assert_aligned(&s);
    }
    let mut req = RefitWindowRequest {
        t_start: 1024,
        t_stop: 1025,
        ..Default::default()
    };
    s.prepare_refit(&mut req)?;
    let mut invalid = patch(&[101], vec![]);
    invalid.patch_sha256 = "z".repeat(64);
    assert!(s.apply_refit(&req, invalid, None).is_err());
    assert!(s.apply_refit(&req, patch(&[BIG], vec![]), None).is_err());
    assert!(s
        .apply_refit(&req, patch(&[], vec![fit(99, 0, 1025)]), None)
        .is_err());
    assert_eq!(s.journal().digest()?, digest);
    s.apply_refit(&req, patch(&[101], vec![]), None)?;
    assert_eq!(
        s.provider.reconstruct_window(0, 1024, 1025, None)?[2],
        4.58984375
    );
    assert!(s.apply_refit(&req, patch(&[102], vec![]), None).is_err());
    s.dispatch(Cmd::Undo)?;
    assert_eq!(events(&s), before);
    assert_eq!(
        s.provider.reconstruct_window(0, 1024, 1025, None)?[2],
        -41.921875
    );
    Ok(())
}

#[test]
fn invalid_steps_leave_no_node_or_partial_batch_and_preserve_redo() -> Result<()> {
    let dir = fixture();
    let mut s = load(&dir)?;
    s.dispatch(label(1))?;
    s.dispatch(Cmd::Undo)?;
    let before = events(&s);
    let head = s.head();
    let digest = s.journal().digest()?;
    let records = s.bundle_records().to_vec();
    let notes = s.bundle_notes().to_vec();
    let rescue = |segment_id, sample_index, channel_hint| Cmd::RequestRescueSpike {
        segment_id,
        sample_index,
        channel_hint,
        target_unit_idx: 1,
    };
    for cmd in [
        label(-1),
        label(9),
        split(0, &[], 2),
        split(0, &[101], 2),
        split(0, &[102, 102], 2),
        split(0, &[BIG], -1),
        split(0, &[102], 1),
        Cmd::Split {
            cluster: ClusterId(1),
            spike_idx: vec![0, 1, 2],
            new_cluster: ClusterId(2),
            by: Method::Manual,
        },
        Cmd::MergeUnits {
            source_unit_idxs: vec![0],
            target_unit_idx: 2,
        },
        Cmd::MergeUnits {
            source_unit_idxs: vec![0, 0],
            target_unit_idx: 1,
        },
        Cmd::Tag {
            cluster: ClusterId(0),
            tags: vec!["unsupported".into()],
        },
        Cmd::AddSpikes(Default::default()),
        resolve(&[101], &[], DuplicateMode::SingleUnit),
        resolve(&[101], &[101, 102], DuplicateMode::SingleUnit),
        resolve(&[101, 102], &[], DuplicateMode::SingleUnit),
        resolve(&[101, 101], &[102], DuplicateMode::Superposition),
        resolve(&[101], &[102], DuplicateMode::Superposition),
        resolve(&[101], &[301], DuplicateMode::SingleUnit),
        note(NoteTarget::Unit(4)),
        note(NoteTarget::Event(1001)),
        note(NoteTarget::Component(-1)),
        rescue(0, 8192, None),
        rescue(1, -1, None),
        rescue(0, 1024, Some(3)),
        rescue(2, 0, None),
        Cmd::RequestDeleteEvent { event_id: 1001 },
        Cmd::PromoteAbstention {
            component_id: 3,
            rejected_seed_id: 12,
            target_unit_idx: 1,
        },
        Cmd::PromoteAbstention {
            component_id: 3,
            rejected_seed_id: 41,
            target_unit_idx: 99,
        },
        Cmd::ApplyRefitPatch {
            refit_id: "wrong segment".into(),
            component_id: Some(2),
            replaced_event_ids: vec![501],
            new_events: vec![GenerativeEvent {
                event_id: -1,
                segment_id: 0,
                template_version_idx: 2,
                ..Default::default()
            }],
            new_residual_l2: 1.0,
            patch_sha256: "ab".repeat(32),
        },
        Cmd::Batch {
            children: vec![label(0), Cmd::Undo],
        },
        Cmd::Batch {
            children: vec![
                label(0),
                Cmd::Batch {
                    children: vec![label(1)],
                },
            ],
        },
        Cmd::batch(vec![
            split(0, &[102, BIG], 300),
            label(300),
            note(NoteTarget::Unit(300)),
            select(0, 1),
            split(300, &[102], 400),
        ])
        .unwrap(),
    ] {
        assert!(s.dispatch(cmd.clone()).is_err(), "accepted {cmd:?}");
        assert_eq!(s.head(), head);
        assert_eq!(s.n_nodes(), 3);
        assert_eq!(s.journal().digest()?, digest);
        assert_eq!(s.bundle_records(), records);
        assert_eq!(s.bundle_notes(), notes);
        assert_eq!(s.labels(), [PhyLabel::Unsorted; 2]);
        assert_eq!(s.janus_cluster(300), None);
        assert_eq!(events(&s), before);
        assert_aligned(&s);
    }
    s.dispatch(Cmd::Redo)?;
    assert_eq!(s.label(ClusterId(1)), Some(PhyLabel::Good));
    Ok(())
}

#[test]
fn invalid_replay_is_not_an_editable_prefix_and_phy_never_journals_v1() -> Result<()> {
    let dir = fixture();
    let path = dir.path().join(JOURNAL);
    let mut log = fs::read_to_string(&path)?;
    for (seq, cmd) in [(3, split(0, &[102], 9)), (4, select(0, 1)), (5, label(10))] {
        log.push_str(&serde_json::to_string(&BundleRecord::new(
            seq, "source", &cmd,
        )?)?);
        log.push('\n');
    }
    fs::write(&path, &log)?;
    let mut s = open_janus(dir.path())?;
    let fitted = events(&s);
    let err = seed_janus(&mut s).unwrap_err();
    assert!(format!("{err:#}").contains("seq 5"));
    assert_eq!(events(&s), fitted);
    assert_eq!(s.n_nodes(), 0);
    assert!(s.dispatch(label(1)).is_err());
    assert!(s.save_bundle_journal().is_err());
    assert_eq!(fs::read_to_string(path)?, log);

    let mut phy = Session::in_memory(sorrel_data::synthetic::build_ground_truth());
    assert!(phy.dispatch(label(1)).is_err());
    assert!(phy
        .dispatch(
            Cmd::batch(vec![
                Cmd::Relabel {
                    cluster: ClusterId(0),
                    op: PhyLabelOp::SetNoise
                },
                select(0, 1),
            ])
            .unwrap()
        )
        .is_err());
    assert_eq!(phy.journal().n_records(), 0);
    assert_eq!(phy.label(ClusterId(0)), Some(PhyLabel::Unsorted));
    Ok(())
}
