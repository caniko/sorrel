//! Janus v1 at the process boundary: the CLI, stdio MCP and saved files must agree.

use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

#[path = "../../sorrel-io/tests/support/janus.rs"]
mod janus;

const EVENT: i64 = 9_007_199_254_740_993;
const REPLACEMENT: i64 = -9_007_199_254_740_995;
const JOURNAL: &str = "data/curation_journal.jsonl";
const NOTES: &str = "data/notes.jsonl";

fn fixture() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    fs::create_dir(&data).unwrap();
    janus::write_bundle(&data);
    tmp
}

fn sorrel(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_sorrel"));
    cmd.current_dir(root)
        .env("SORREL_USER_DIR", root.join("user"));
    cmd
}

fn stdout(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn run(root: &Path, args: &[&str]) -> String {
    stdout(sorrel(root).args(args).output().unwrap())
}

fn fail(root: &Path, args: &[&str]) -> String {
    let out = sorrel(root).args(args).output().unwrap();
    assert!(
        !out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    String::from_utf8(out.stderr).unwrap()
}

fn doc(root: &Path, args: &[&str]) -> Value {
    serde_json::from_str(&run(root, args)).unwrap()
}

fn record(seq: u64, kind: &str, payload: Value) -> Value {
    let class = match kind {
        "PromoteAbstention" | "RequestRescueSpike" | "RequestDeleteEvent" | "ApplyRefitPatch" => {
            "physical"
        }
        _ => "topological",
    };
    let author = if kind == "ApplyRefitPatch" {
        "janus-refit/v1"
    } else {
        "Lin"
    };
    json!({"seq":seq, "timestamp_utc":"2026-03-04T05:06:07.125+00:00", "author":author,
           "class":class, "kind":kind, "payload":payload})
}

fn jsonl(records: &[Value]) -> String {
    records.iter().map(|r| format!("{r}\n")).collect()
}

#[test]
fn suggestions_include_ranked_segment_local_evidence() {
    let tmp = fixture();
    let root = tmp.path();
    let result = doc(root, &["suggest", "data", "--json"]);
    assert!(result.get("merges").is_none());
    let rows = result["generative"].as_array().unwrap();
    assert!(rows
        .windows(2)
        .all(|p| p[0]["score"].as_f64().unwrap() >= p[1]["score"].as_f64().unwrap()));
    assert!(rows.iter().any(|r| r["kind"] == "ambiguous_component"
        && r["evidence"]["component_id"] == 0
        && r["evidence"]["ambiguity_margin"] == 0.125));
    assert!(rows.iter().any(|r| r["kind"] == "truncated_component"
        && r["segment_id"] == 1
        && r["evidence"]["t_start"] == 0
        && r["evidence"]["t_stop"] == 9));
    let human = run(root, &["suggest", "data"]);
    assert!(human.contains("ambiguous_component 0") && human.contains("margin 0.125"));
    assert_eq!(doc(root, &["call", "data", "suggest"]), result);
}

#[test]
fn apply_replays_only_new_decisions_and_saves_only_on_request() {
    let tmp = fixture();
    let root = tmp.path();
    let journal = root.join(JOURNAL);
    let original = fs::read_to_string(&journal).unwrap();
    let notes = fs::read(root.join(NOTES)).unwrap();
    let edits = [
        record(
            4,
            "SetNote",
            json!({"target_kind":"event","target_id":EVENT,"text":"check fit"}),
        ),
        record(9, "RequestDeleteEvent", json!({"event_id":EVENT})),
    ];
    fs::write(root.join("edits.jsonl"), jsonl(&edits)).unwrap();
    for flags in [&[][..], &["--dry-run"][..], &["--dry-run", "--save"][..]] {
        let mut args = vec!["apply", "data", "--curation", "edits.jsonl"];
        args.extend_from_slice(flags);
        let out = run(root, &args);
        assert!(out.contains("check fit") && out.contains("pending") && out.contains("not saved"));
        assert!(out.contains(&EVENT.to_string()));
        assert_eq!(fs::read_to_string(&journal).unwrap(), original);
        assert_eq!(fs::read(root.join(NOTES)).unwrap(), notes);
    }
    let save = ["apply", "data", "--curation", "edits.jsonl", "--save"];
    assert!(run(root, &save).contains("saved curation_journal.jsonl"));
    let saved = fs::read_to_string(&journal).unwrap();
    assert!(saved.starts_with(&original));
    let suffix: Vec<Value> = saved[original.len()..]
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(suffix, edits);
    let label = record(15, "LabelUnit", json!({"unit_idx":1,"label":"good"}));
    fs::write(root.join("edits.jsonl"), format!("{saved}{label}\n")).unwrap();
    let out = run(root, &save);
    assert!(out.contains("LabelUnit") && !out.contains("RequestDeleteEvent"));
    assert!(run(root, &save).contains("0 new"));
    let rows = doc(root, &["journal", "dump", "data", "--json"]);
    assert_eq!(rows[0]["payload"]["target_id"], "unit-A");
    assert_eq!(rows[2], edits[0]);
    assert_eq!(rows[3], edits[1]);
    assert_eq!(rows[4], label);
    assert_eq!(
        rows,
        doc(root, &["journal", "dump", "edits.jsonl", "--json"])
    );
    let replay = fixture();
    fs::write(
        replay.path().join("edits.jsonl"),
        jsonl(rows.as_array().unwrap()),
    )
    .unwrap();
    assert!(run(replay.path(), &save).contains("RequestDeleteEvent"));
    let human = run(root, &["journal", "dump", JOURNAL]);
    assert!(human.contains("physical (pending)") && human.contains(&EVENT.to_string()));
    let live = doc(root, &["call", "data", "notes"]);
    let note = live["notes"].as_array().unwrap().last().unwrap();
    assert_eq!(note["target_id"], EVENT);
    assert_eq!(note["journal"]["author"], "Lin");
    assert_eq!(doc(root, &["call", "data", "events"])["total"], 8);
    for name in [
        "sorrel.journal",
        "spike_clusters.npy",
        "cluster_group.tsv",
        ".sorrel",
    ] {
        assert!(!root.join("data").join(name).exists());
    }
}

#[test]
fn divergent_histories_and_invalid_late_edits_never_persist() {
    let tmp = fixture();
    let root = tmp.path();
    let original = fs::read_to_string(root.join(JOURNAL)).unwrap();
    let notes = fs::read(root.join(NOTES)).unwrap();
    let note = record(
        3,
        "SetNote",
        json!({"target_kind":"component","target_id":0,"text":"new note"}),
    );
    let path = root.join("bad.jsonl");
    let save = ["apply", "data", "--curation", "bad.jsonl", "--save"];
    let divergent = original.replace("Ada", "Other");
    fs::write(&path, format!("{divergent}{note}\n")).unwrap();
    assert!(fail(root, &save).contains("overlap"));
    fs::write(root.join("original.jsonl"), &original).unwrap();
    let delta = doc(root, &["diff", "original.jsonl", "bad.jsonl", "--json"]);
    assert_eq!(delta["only_a"][0]["author"], "Ada");
    assert_eq!(delta["only_b"][0]["author"], "Other");
    // Replay the author-only divergence against the bundle, including the historical unit name.
    fs::write(&path, divergent).unwrap();
    let replayed = doc(
        root,
        &[
            "diff",
            "original.jsonl",
            "bad.jsonl",
            "--root",
            "data",
            "--json",
        ],
    );
    assert_eq!(
        replayed["state"]["notes_before"][0]["journal"]["author"],
        "Ada"
    );
    let changed = &replayed["state"]["notes_after"][0];
    assert_eq!(changed["journal"]["author"], "Other");
    assert_eq!(changed["target_kind"], "unit");
    assert_eq!(changed["target_id"], "unit-A");
    for bad in [
        record(
            4,
            "SelectAlternative",
            json!({"component_id":1,"alt_idx":0}),
        ),
        record(
            4,
            "SplitUnit",
            json!({"source_unit_idx":1,"event_ids":[EVENT],"new_unit_idx":7}),
        ),
        record(
            4,
            "ResolveDuplicate",
            json!({"component_id":0,"keep_event_ids":[101],"drop_event_ids":[101],"mode":"single_unit"}),
        ),
        record(
            4,
            "RequestRescueSpike",
            json!({"segment_id":1,"sample_index":10240,"channel_hint":null,"target_unit_idx":0}),
        ),
    ] {
        fs::write(&path, format!("{note}\n{bad}\n")).unwrap();
        assert!(fail(root, &save).contains("seq 4"));
    }
    assert_eq!(fs::read_to_string(root.join(JOURNAL)).unwrap(), original);
    assert_eq!(fs::read(root.join(NOTES)).unwrap(), notes);
    let mut wrong_class = note.clone();
    wrong_class["seq"] = json!(4);
    wrong_class["class"] = json!("physical");
    let mut wrong_time = note.clone();
    wrong_time["seq"] = json!(4);
    wrong_time["timestamp_utc"] = json!("2026-03-04T05:06:07+01:00");
    for bad in [&note, &wrong_class, &wrong_time] {
        fs::write(&path, format!("{note}\n{bad}\n")).unwrap();
        assert!(fail(root, &["journal", "dump", "bad.jsonl"]).contains("bad.jsonl:2"));
        assert!(fail(root, &["diff", "bad.jsonl", "bad.jsonl"]).contains("bad.jsonl:2"));
    }
    // The envelope is valid without a bundle, but the event is not active.
    let missing = record(3, "RequestDeleteEvent", json!({"event_id":-1}));
    fs::write(root.join(JOURNAL), format!("{original}{missing}\n")).unwrap();
    assert!(fail(root, &["journal", "dump", "data", "--json"]).contains("seq 3"));
}

#[test]
fn invalid_refit_payloads_never_reach_the_saved_journal() {
    let tmp = fixture();
    let root = tmp.path();
    let original = fs::read(root.join(JOURNAL)).unwrap();
    let event = |segment, sample, id| {
        json!({"event_id":id,"unit_idx":0,"template_version_idx":0,"segment_id":segment,
               "sample_index":sample,"fractional_offset":0.0,"amplitude_rel":1.0})
    };
    let patch = record(
        3,
        "ApplyRefitPatch",
        json!({"refit_id":"fit-1","component_id":null,"replaced_event_ids":[EVENT],
               "new_events":[],"new_residual_l2":0.0,"patch_sha256":"a".repeat(64)}),
    );
    let path = root.join("patch.jsonl");
    let first = event(1, 2000, 10);
    for (field, invalid) in [
        ("refit_id", json!("  ")),
        ("new_residual_l2", json!(-0.1)),
        ("patch_sha256", json!("a".repeat(63))),
        ("patch_sha256", json!("g".repeat(64))),
        ("new_events", json!([first, event(0, 3000, 11)])),
        ("new_events", json!([first, event(1, 1000, 11)])),
        ("new_events", json!([first, event(1, 2000, 9)])),
    ] {
        let mut bad = patch.clone();
        bad["payload"][field] = invalid;
        fs::write(&path, format!("{bad}\n")).unwrap();
        assert!(fail(root, &["journal", "dump", "patch.jsonl"]).contains("patch.jsonl:1"));
        assert!(fail(
            root,
            &["apply", "data", "--curation", "patch.jsonl", "--save"]
        )
        .contains("patch.jsonl:1"));
    }
    assert_eq!(fs::read(root.join(JOURNAL)).unwrap(), original);
}

#[test]
fn diff_reports_refits_even_when_ids_and_units_are_unchanged() {
    let tmp = fixture();
    let root = tmp.path();
    let before = fs::read_to_string(root.join(JOURNAL)).unwrap();
    fs::write(root.join("before.jsonl"), &before).unwrap();
    let patch = record(
        3,
        "ApplyRefitPatch",
        json!({"refit_id":"same-ids","component_id":null,"replaced_event_ids":[EVENT,502],
        "new_events":[
            {"event_id":EVENT,"unit_idx":0,"template_version_idx":0,"segment_id":0,
             "sample_index":4096,"fractional_offset":-0.375,"amplitude_rel":0.5,"flags":8},
            {"event_id":502,"unit_idx":0,"template_version_idx":2,"segment_id":1,
             "sample_index":4097,"fractional_offset":-0.375,"amplitude_rel":1.0}],
        "new_residual_l2":1.25,"patch_sha256":"a".repeat(64)}),
    );
    fs::write(root.join(JOURNAL), format!("{before}{patch}\n")).unwrap();
    let diff = doc(root, &["diff", "before.jsonl", "data", "--json"]);
    let state = &diff["state"];
    assert_eq!(state["assignments"], json!([]));
    let fits = &state["fits"];
    assert_eq!(fits[0]["before"]["event_id"], 502);
    assert_eq!(fits[0]["before"]["sample_index"], 4096);
    assert_eq!(fits[0]["after"]["sample_index"], 4097);
    assert_eq!(fits[1]["before"]["event_id"], EVENT);
    assert_eq!(fits[1]["before"]["amplitude_rel"], 1.0);
    assert_eq!(fits[1]["after"]["amplitude_rel"], 0.5);
    let human = run(root, &["diff", "before.jsonl", "data"]);
    assert!(human.contains("2 changed fits"));
    assert!(human.contains("event 502: fit"));
}

#[test]
fn diff_shows_changed_event_ids_components_notes_and_pending_requests() {
    let tmp = fixture();
    let root = tmp.path();
    let base = root.join("base");
    fs::create_dir(&base).unwrap();
    janus::write_bundle(&base);
    let baseline = fs::read_to_string(root.join(JOURNAL)).unwrap();
    fs::write(root.join("before.jsonl"), &baseline).unwrap();
    let edits = [
        record(
            3,
            "SelectAlternative",
            json!({"component_id":0,"alt_idx":1}),
        ),
        record(
            4,
            "ResolveDuplicate",
            json!({"component_id":1,"keep_event_ids":[301],"drop_event_ids":[302],"mode":"single_unit"}),
        ),
        record(
            5,
            "SplitUnit",
            json!({"source_unit_idx":0,"event_ids":[EVENT],"new_unit_idx":1_500_000_000}),
        ),
        record(
            6,
            "LabelUnit",
            json!({"unit_idx":1_500_000_000,"label":"good"}),
        ),
        record(
            7,
            "MergeUnits",
            json!({"source_unit_idxs":[1],"target_unit_idx":0}),
        ),
        record(
            8,
            "SetNote",
            json!({"target_kind":"event","target_id":EVENT,"text":"audit"}),
        ),
        record(
            9,
            "PromoteAbstention",
            json!({"component_id":3,"rejected_seed_id":41,"target_unit_idx":0}),
        ),
        record(
            10,
            "RequestRescueSpike",
            json!({"segment_id":1,"sample_index":10000,"channel_hint":null,"target_unit_idx":0}),
        ),
        record(11, "RequestDeleteEvent", json!({"event_id":EVENT})),
        record(
            12,
            "ApplyRefitPatch",
            json!({"refit_id":"review-1","component_id":null,"replaced_event_ids":[EVENT],
            "new_events":[{"event_id":REPLACEMENT,"unit_idx":0,"template_version_idx":0,
                "segment_id":0,"sample_index":4100,"fractional_offset":0.0,"amplitude_rel":1.0}],
            "new_residual_l2":1.25,"patch_sha256":"a".repeat(64)}),
        ),
    ];
    fs::write(
        root.join("after.jsonl"),
        format!("{baseline}{}", jsonl(&edits)),
    )
    .unwrap();
    let applied = run(
        root,
        &["apply", "data", "--curation", "after.jsonl", "--save"],
    );
    assert_eq!(applied.matches("physical (pending)").count(), 2);
    assert!(applied.contains("physical  ApplyRefitPatch"));
    let saved = doc(root, &["journal", "dump", "data", "--json"]);
    assert_eq!(&saved.as_array().unwrap()[2..], edits);
    let pending = doc(root, &["call", "data", "pending"]);
    assert_eq!(pending["pending"], json!(&edits[6..8]));
    let diff = doc(root, &["diff", "base", "data", "--json"]);
    let changes = diff["only_b"].as_array().unwrap();
    assert_eq!(changes.len(), edits.len());
    for (change, edit) in changes.iter().zip(&edits) {
        assert_eq!(change["kind"], edit["kind"]);
        assert_eq!(change["payload"], edit["payload"]);
        assert_eq!(
            change["status"] == "pending",
            matches!(
                edit["kind"].as_str(),
                Some("PromoteAbstention" | "RequestRescueSpike")
            )
        );
    }
    let state = &diff["state"];
    assert_eq!(
        state["assignments"],
        json!([
            {"event_id":REPLACEMENT,"before":null,"after":0},
            {"event_id":101,"before":1,"after":null}, {"event_id":102,"before":0,"after":null},
            {"event_id":302,"before":1,"after":null}, {"event_id":503,"before":1,"after":0},
            {"event_id":1001,"before":null,"after":0}, {"event_id":EVENT,"before":0,"after":null}
        ])
    );
    assert_eq!(
        state["labels"],
        json!([[1_500_000_000, "unsorted", "good"]])
    );
    assert_eq!(
        state["components"][0]["after"]["selected_alternative_idx"],
        1
    );
    assert_eq!(
        state["components"][1]["after"]["active_event_ids"],
        json!([301])
    );
    assert_eq!(state["notes_after"][0]["target_id"], EVENT);
    assert_eq!(state["notes_after"][0]["journal"]["author"], "Lin");
    let mixed = doc(root, &["diff", "before.jsonl", "data", "--json"]);
    assert_eq!(mixed, diff);
    let files = doc(root, &["diff", "before.jsonl", "after.jsonl", "--json"]);
    assert_eq!(files["only_b"], diff["only_b"]);
    assert!(files["state"].is_null());
    let replayed = doc(
        root,
        &[
            "diff",
            "before.jsonl",
            "after.jsonl",
            "--root",
            "base",
            "--json",
        ],
    );
    assert_eq!(replayed["state"]["assignments"], state["assignments"]);
    let human = run(root, &["diff", "base", "data"]);
    for text in [
        "pending",
        "ApplyRefitPatch",
        "-9007199254740995",
        "audit",
        "component 0",
        "event 503: unit 1 -> unit 0",
    ] {
        assert!(human.contains(text), "missing {text}: {human}");
    }
    assert!(fail(root, &["diff", "base", "data", "--root", "base"]).contains("event counts differ"));
    check_reopened_refit(root).unwrap();
}

fn check_reopened_refit(root: &Path) -> anyhow::Result<()> {
    // Reopen the CLI-written journal. Undo just the patch, leaving the
    // earlier split and request intact, then redo the exact same fit.
    use sorrel_data::CurationCommand;
    use sorrel_io::{GenerativeProvider, SampleIndex};
    let mut session = sorrel_data::diff::load_janus(&root.join("data"), None)?;
    let target = session.janus_cluster(0).unwrap();
    let split = session.janus_cluster(1_500_000_000).unwrap();
    let fit = session.provider.reconstruct_window(0, 4090, 4110, None)?;
    let residual = session.provider.residual_l2(0)?;
    assert_eq!(session.provider.event(1).unwrap().event_id, REPLACEMENT);
    assert!(session.spike_times(target).contains(&SampleIndex(4100)));
    assert!(session.spike_times(split).is_empty());
    session.dispatch(CurationCommand::Undo)?;
    assert_eq!(
        session.pending_refits().last().unwrap().payload["event_id"],
        EVENT
    );
    assert_eq!(session.provider.event(1).unwrap().event_id, EVENT);
    assert_eq!(session.spike_times(split), [SampleIndex(4096)]);
    assert!(!session.spike_times(target).contains(&SampleIndex(4100)));
    assert_ne!(
        session.provider.reconstruct_window(0, 4090, 4110, None)?,
        fit
    );
    assert_ne!(session.provider.residual_l2(0)?, residual);
    session.dispatch(CurationCommand::Redo)?;
    assert_eq!(session.pending_refits().len(), 2);
    assert_eq!(session.provider.event(1).unwrap().event_id, REPLACEMENT);
    assert!(session.spike_times(target).contains(&SampleIndex(4100)));
    assert_eq!(
        session.provider.reconstruct_window(0, 4090, 4110, None)?,
        fit
    );
    assert_eq!(session.provider.residual_l2(0)?, residual);
    Ok(())
}

#[test]
fn spike_scoring_replays_labels_and_refuses_equal_count_event_substitutions() {
    let tmp = fixture();
    let root = tmp.path();
    let base = root.join("base");
    fs::create_dir(&base).unwrap();
    janus::write_bundle(&base);
    let score = ["diff", "base", "data", "--root", "base", "--json"];
    assert_eq!(doc(root, &score)["exact_match"], true);
    let edits = root.join("edits.jsonl");
    let save = ["apply", "data", "--curation", "edits.jsonl", "--save"];
    fs::write(
        &edits,
        jsonl(&[record(3, "LabelUnit", json!({"unit_idx":0,"label":"good"}))]),
    )
    .unwrap();
    run(root, &save);
    assert_eq!(doc(root, &score)["exact_match"], false);
    // Same tick, same number of events and same-length component record, but
    // a signed replacement ID. A positional comparison would score it anyway.
    let components = root.join("data/components.jsonl");
    let input = fs::read_to_string(&components).unwrap();
    let edited = input
        .replacen("\"event_id\":101", "\"event_id\":-99", 1)
        .replacen("\"amplitude_rel\":0.75", "\"amplitude_rel\":1.48", 1);
    fs::write(&components, edited).unwrap();
    fs::write(
        &edits,
        jsonl(&[record(
            4,
            "SelectAlternative",
            json!({"component_id":0,"alt_idx":0}),
        )]),
    )
    .unwrap();
    run(root, &save);
    assert!(fail(root, &score).contains("missing Janus event 101"));
    // The oversized second contribution now offers little incremental
    // variance reduction. Suggestions must use the live fit and its new ID.
    let live = doc(root, &["suggest", "data", "--json"]);
    assert!(live["generative"].as_array().unwrap().iter().any(|r| {
        r["kind"] == "cross_group_duplicate" && r["evidence"]["event_ids"] == json!([-99, 102])
    }));
    let diff = doc(root, &["diff", "base", "data", "--json"]);
    assert_eq!(
        diff["state"]["assignments"],
        json!([
            {"event_id":-99,"before":null,"after":1}, {"event_id":101,"before":1,"after":null}
        ])
    );
}

#[test]
fn call_without_a_host_refuses_janus_edits_and_leaves_sidecars_unchanged() {
    let tmp = fixture();
    let root = tmp.path();
    let journal = fs::read(root.join(JOURNAL)).unwrap();
    let notes = fs::read(root.join(NOTES)).unwrap();
    let note =
        r#"{"kind":"SetNote","payload":{"target_kind":"component","target_id":0,"text":"review"}}"#;
    for (name, args) in [
        ("apply_command", note),
        ("undo", "{}"),
        ("redo", "{}"),
        ("save_journal", "{}"),
    ] {
        let error = fail(root, &["call", "data", name, args]);
        for hint in [
            "running host",
            "sorrel mcp DIR",
            "save_journal",
            "sorrel apply DIR --curation FILE --save",
        ] {
            assert!(error.contains(hint), "{name}: {error}");
        }
        assert_eq!(fs::read(root.join(JOURNAL)).unwrap(), journal, "{name}");
        assert_eq!(fs::read(root.join(NOTES)).unwrap(), notes, "{name}");
    }
}

#[test]
fn mcp_discovers_bundle_tools_and_saves_edits_visible_to_call() {
    let tmp = fixture();
    let root = tmp.path();
    // Move only alt 1 outside [1016, 1033), keeping the JSONL index offsets valid.
    let components = root.join("data/components.jsonl");
    let input = fs::read_to_string(&components).unwrap();
    let (head, event) = input.split_at(input.find(r#""event_id":1001"#).unwrap());
    let moved = event.replacen(r#""sample_index":1024"#, r#""sample_index":1034"#, 1);
    fs::write(&components, format!("{head}{moved}")).unwrap();
    fs::copy(root.join(JOURNAL), root.join("before.jsonl")).unwrap();
    let list = doc(root, &["mcp", "tools", "data", "--json"]);
    let tools = list["tools"].as_array().unwrap();
    for name in [
        "components",
        "alternatives",
        "notes",
        "apply_command",
        "save_journal",
    ] {
        assert!(tools.iter().any(|t| t["name"] == name));
    }
    assert!(!tools.iter().any(|t| t["name"] == "rules_apply"));
    let mut server = sorrel(root)
        .args(["mcp", "data"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = server.stdin.take().unwrap();
    for request in [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"apply_command","arguments":{
            "kind":"SelectAlternative","payload":{"component_id":0,"alt_idx":1}}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"alternatives","arguments":{"component_id":0}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"save_journal","arguments":{}}}),
    ] {
        writeln!(stdin, "{request}").unwrap();
    }
    drop(stdin);
    let replies = stdout(server.wait_with_output().unwrap());
    let mut replies = replies
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap());
    assert_eq!(replies.next().unwrap()["result"], list);
    let mut result = |id: u32| {
        let reply = replies.next().unwrap();
        assert_eq!(reply["id"], id);
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        serde_json::from_str::<Value>(reply["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()
    };
    assert_eq!(result(2)["ok"], true);
    let model = result(3);
    assert_eq!(result(4)["ok"], true);
    assert_eq!(model["selected_alternative_idx"], 1);
    assert_eq!(model["active_events"][0]["event_id"], 1001);
    assert_eq!(model["active_events"][0]["sample_index"], 1034);
    assert_eq!(
        model,
        doc(
            root,
            &["call", "data", "alternatives", r#"{"component_id":0}"#]
        )
    );
    let diff = doc(root, &["diff", "before.jsonl", "data", "--json"]);
    assert_eq!(diff["only_b"][0]["kind"], "SelectAlternative");
    let component = &diff["state"]["components"][0];
    assert_eq!(component["before"]["active_event_ids"], json!([101, 102]));
    assert_eq!(component["after"]["active_event_ids"], json!([1001]));
}
