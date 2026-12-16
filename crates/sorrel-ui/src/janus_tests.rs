use super::*;
use crate::waveform_view::janus_fixture;
use egui::{Key, Modifiers};
use egui_kittest::{
    kittest::{NodeT, Queryable},
    Harness,
};
use sorrel_data::{open_janus, seed_janus, DuplicateMode, NoteTarget};
use sorrel_io::{GenerativeProvider, JanusBundleProvider};
use tempfile::TempDir;

type App = SorrelApp<JanusBundleProvider>;

fn bundle() -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    janus_fixture::write_bundle(dir.path());
    dir
}

fn fixture() -> (TempDir, App) {
    open_fixture(bundle())
}

fn component_fixture(edit: impl FnOnce(&mut serde_json::Value)) -> (TempDir, App) {
    let dir = bundle();
    let path = dir.path().join("components.jsonl");
    let records = std::fs::read_to_string(&path).unwrap();
    let (first, rest) = records.split_once('\n').unwrap();
    let mut component = serde_json::from_str(first).unwrap();
    edit(&mut component);
    // Keep the remaining JSONL records at their original indexed offsets.
    let line = serde_json::to_string(&component).unwrap();
    assert!(line.len() <= first.len());
    std::fs::write(path, format!("{line:width$}\n{rest}", width = first.len())).unwrap();
    open_fixture(dir)
}

fn open_fixture(dir: TempDir) -> (TempDir, App) {
    let mut session = open_janus(dir.path()).unwrap();
    seed_janus(&mut session).unwrap();
    let mut app = SorrelApp::new(session, |_| "unsorted");
    let mut tiles = egui_tiles::Tiles::default();
    let root = tiles.insert_pane(Pane::Trace);
    app.tree = egui_tiles::Tree::new("janus-test", root, tiles);
    (dir, app)
}

// Exercise the real read/draw/commit boundary, without creating a GPU surface.
fn trace_frames(app: &mut App) -> Harness<'_, ()> {
    let mut h = Harness::new_ui(move |ui| {
        let ctx = ui.ctx().clone();
        app.poll_host();
        for intent in layout::configured_key_intents(&ctx) {
            app.dispatch_intent(intent);
        }
        app.tiles_and_popouts(&ctx, Some(ui));
        app.trace_cache.janus.as_ref().unwrap().settle_test_job();
    });
    h.set_size(egui::vec2(1600.0, 1300.0));
    h
}

fn trace(app: &mut App) -> Harness<'_, ()> {
    let mut h = trace_frames(app);
    h.run_ok();
    h
}

fn primary() -> Modifiers {
    Modifiers {
        ctrl: !cfg!(target_os = "macos"),
        command: true,
        ..Default::default()
    }
}

fn click(h: &mut Harness<'_, ()>, label: &str) {
    h.get_by_label(label).click();
    h.run_ok();
}

fn inspect(h: &mut Harness<'_, ()>, row: &str) {
    click(h, "Components");
    h.get_by_label_contains(row).click();
    h.run_ok();
}

fn agent() -> Actor {
    Actor::Agent {
        client: "reviewer".into(),
    }
}

#[test]
fn janus_preview_commit_undo_redo_and_remapped_shortcut_use_live_rows() {
    let (_dir, mut app) = fixture();
    let host = Arc::clone(&app.host);
    let mut h = trace(&mut app);
    inspect(&mut h, "#0 · ambiguous");
    let energy = |h: &Harness<'_, ()>| {
        let energy = h.get_by_label_contains("Residual energy:");
        let node = energy.accesskit_node();
        node.value().or_else(|| node.label()).unwrap().to_owned()
    };
    let baseline = energy(&h);
    h.get_all_by_label("Preview").nth(1).unwrap().click();
    h.run_ok();
    let preview = energy(&h);
    assert_ne!(preview, baseline);
    assert_eq!(host.read().provider.n_events(), 8);
    click(&mut h, "Commit Alternative");
    assert!(h.query_by_label("Clear preview").is_none());
    h.get_by_label("Alternative 1 · fitted");
    h.get_by_label("Note event 1001");
    assert_eq!(energy(&h), preview);
    assert_eq!(host.read().provider.n_events(), 7);
    h.key_press_modifiers(primary(), Key::Z);
    h.run_ok();
    assert_eq!(energy(&h), baseline);
    h.get_by_label("Alternative 0 · fitted");
    h.key_press_modifiers(primary(), Key::Y);
    h.run_ok();
    assert_eq!(energy(&h), preview);
    crate::settings::shared(&h.ctx).lock().unwrap().keymap = crate::shortcuts::Keymap::compile(
        &std::collections::BTreeMap::from([("janus.commit_alternative".into(), vec!["F8".into()])]),
    )
    .unwrap();
    h.get_all_by_label("Preview").next().unwrap().click();
    h.run_ok();
    click(&mut h, "Components");
    h.get_by_label("Commit Alternative");
    h.key_press(Key::F8);
    h.run_ok();
    assert_eq!(energy(&h), baseline);
    assert_eq!(
        host.read().provider.event_for_spike(0).unwrap().event_id,
        102
    );
    assert!(h.query_by_label("Clear preview").is_none());
}

#[test]
fn janus_duplicate_controls_partition_the_tied_events_and_follow_external_edits() {
    let (_dir, mut app) = component_fixture(|c| {
        // Move the alternative beyond the evidence span onto component 1's last spike.
        c["alternatives"][1]["events"][0]["sample_index"] = 8191.into();
    });
    let host = Arc::clone(&app.host);
    let mut h = trace(&mut app);
    inspect(&mut h, "#0 · ambiguous");
    assert!(h.get_by_label("Keep Single").accesskit_node().is_disabled());
    click(&mut h, "Keep Superposition");
    assert!(
        matches!(host.read().history_commands().last(), Some(CurationCommand::ResolveDuplicate {
        keep_event_ids, drop_event_ids, mode: DuplicateMode::Superposition, ..
    }) if keep_event_ids == &[102, 101] && drop_event_ids.is_empty())
    );
    click(&mut h, "Event 102 · unit 0 · segment 0 · tick 1024");
    assert!(h
        .get_by_label("Keep Superposition")
        .accesskit_node()
        .is_disabled());
    click(&mut h, "Event 101 · unit 1 · segment 0 · tick 1024");
    assert!(h.get_by_label("Keep Single").accesskit_node().is_disabled());
    h.key_press_modifiers(Modifiers::SHIFT, Key::S);
    h.run_ok();
    assert_eq!(host.read().provider.n_events(), 8);
    click(&mut h, "Event 101 · unit 1 · segment 0 · tick 1024");
    h.key_press_modifiers(Modifiers::SHIFT, Key::S);
    h.run_ok();
    assert!(
        matches!(host.read().history_commands().last(), Some(CurationCommand::ResolveDuplicate {
        keep_event_ids, drop_event_ids, mode: DuplicateMode::SingleUnit, ..
    }) if keep_event_ids == &[101] && drop_event_ids == &[102])
    );
    assert_eq!(
        host.read().provider.event_for_spike(0).unwrap().event_id,
        101
    );
    h.get_by_label("Note event 101");
    assert!(h.query_by_label("Note event 102").is_none());
    host.apply(agent(), CurationCommand::Undo).unwrap();
    h.run_ok();
    h.get_by_label("Note event 102");
    host.apply(
        agent(),
        CurationCommand::SelectAlternative {
            component_id: 0,
            alt_idx: 1,
        },
    )
    .unwrap();
    h.run_ok();
    h.get_by_label("Event 1001 · unit 0 · segment 0 · tick 8191");
    h.get_by_label("Note event 1001");
    assert!(h.query_by_label("Note event 302").is_none());
    assert!(h.query_by_label("Keep Single").is_none());
}

#[test]
fn janus_truncated_component_offers_only_abstained_seeds_for_promotion() {
    use serde_json::json;
    let (_dir, mut app) = component_fixture(|c| {
        let seed = |id: i64, reason: &str, unit: i32| {
            json!({
                "seed_id": id, "reason": reason, "unit_idx": unit, "template_version_idx": unit,
                "sample_index": 1024, "fractional_offset": 0.0, "amplitude_rel": 1.0,
            })
        };
        c["status"] = "truncated".into();
        c["n_primary_seeds"] = 3.into();
        c["selected_alternative_idx"] = json!(null);
        c["alternatives"] = json!([]);
        c["rejected"] = json!([
            seed(11, "overlap", 0),
            seed(12, "abstained", 1),
            seed(13, "abstained", 0),
        ]);
    });
    let host = Arc::clone(&app.host);
    let mut h = trace(&mut app);
    inspect(&mut h, "#0 · truncated");
    h.get_by_label_contains("Seed 11 · overlap");
    assert!(h.query_by_label("Select seed 11").is_none());
    h.get_by_label("Seed 12 →");
    click(&mut h, "Promote Rejected Seed");
    h.get_by_label("Seed 12 · rescued_pending_refit");
    click(&mut h, "Select seed 13");
    h.key_press_modifiers(Modifiers::SHIFT, Key::P);
    h.run_ok();
    assert!(matches!(
        host.read().history_commands().last(),
        Some(CurationCommand::PromoteAbstention {
            component_id: 0,
            rejected_seed_id: 13,
            target_unit_idx: 0,
        })
    ));
    h.get_by_label("rescued_pending_refit ×2");
    h.get_by_label("Seed 12 · rescued_pending_refit");
    h.get_by_label("Seed 13 · rescued_pending_refit");
    assert_eq!(host.read().provider.n_events(), 8);
}

#[test]
fn janus_promotion_is_pending_not_a_spike_and_save_publishes_only_to_the_bundle() {
    let (dir, mut app) = fixture();
    let prefs_dir = tempfile::tempdir().unwrap();
    app.set_save_dir(prefs_dir.path().to_owned(), false);
    let journal = dir.path().join("curation_journal.jsonl");
    let before = std::fs::read(&journal).unwrap();
    let host = Arc::clone(&app.host);
    let mut h = trace(&mut app);
    inspect(&mut h, "#3 · abstained");
    click(&mut h, "Promote Rejected Seed");
    h.get_by_label("Seed 41 · rescued_pending_refit");
    assert_eq!(host.read().provider.n_events(), 8);
    h.key_press_modifiers(primary(), Key::Z);
    h.run_ok();
    assert!(h.query_by_label_contains("rescued_pending_refit").is_none());
    h.key_press_modifiers(Modifiers::SHIFT, Key::P);
    h.run_ok();
    h.get_by_label("Seed 41 · rescued_pending_refit");
    assert_eq!(host.read().pending_refits().len(), 1);
    host.apply(agent(), CurationCommand::Undo).unwrap();
    h.run_ok();
    assert!(h.query_by_label_contains("rescued_pending_refit").is_none());
    host.apply(agent(), CurationCommand::Redo).unwrap();
    h.run_ok();
    h.get_by_label("Seed 41 · rescued_pending_refit");
    assert_eq!(std::fs::read(&journal).unwrap(), before);
    h.key_press_modifiers(primary(), Key::S);
    h.run_ok();
    drop(h);
    assert!(app.error.is_none(), "{:?}", app.error);
    assert!(!app.dirty());
    assert!(app
        .last_save
        .as_deref()
        .unwrap()
        .contains("curation_journal.jsonl"));
    assert!(UiPrefs::load(prefs_dir.path()).tree.is_some());
    assert!(!prefs_dir.path().join("curation_journal.jsonl").exists());
    assert!(!prefs_dir.path().join("spike_clusters.npy").exists());
    let shot = egui::ColorImage::filled([1, 1], egui::Color32::RED);
    let path = app.save_screenshot(Pane::Trace, &shot).unwrap();
    assert!(path.starts_with(prefs_dir.path()));
    assert!(!dir.path().join(".sorrel").exists());
    let mut reopened = open_janus(dir.path()).unwrap();
    seed_janus(&mut reopened).unwrap();
    assert!(matches!(
        reopened.history_commands().last(),
        Some(CurationCommand::PromoteAbstention {
            component_id: 3,
            rejected_seed_id: 41,
            target_unit_idx: 1,
        })
    ));
    assert_eq!(reopened.provider.n_events(), 8);
}

#[test]
fn janus_rescue_uses_the_cursor_segment_optional_flipped_channel_and_sparse_unit() {
    let (_dir, mut app) = fixture();
    app.commit(CurationCommand::SplitUnit {
        source_unit_idx: 0,
        event_ids: vec![502],
        new_unit_idx: 800_001,
    });
    app.window_start = 8192 + 4096; // tick 4096 also exists in segment 0
    app.window_len = 1;
    app.trace_display.flip = true;
    let host = Arc::clone(&app.host);
    let mut h = trace(&mut app);
    h.get_by_value("Unit 0").click();
    h.run_ok();
    click(&mut h, "Unit 800001");
    let pos = egui::pos2(350.0, 225.0);
    h.event(egui::Event::PointerMoved(pos));
    h.key_press_modifiers(Modifiers::ALT, Key::R);
    h.run_ok();
    assert!(matches!(
        host.read().history_commands().last(),
        Some(CurationCommand::RequestRescueSpike {
            segment_id: 1,
            sample_index: 4096,
            channel_hint: Some(2),
            target_unit_idx: 800_001,
        })
    ));
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        h.step();
    }
    h.run_ok();
    click(&mut h, "Channel 2");
    click(&mut h, "Mark Rescue Spike at Cursor");
    assert!(matches!(
        host.read().history_commands().last(),
        Some(CurationCommand::RequestRescueSpike {
            segment_id: 1,
            sample_index: 4096,
            channel_hint: None,
            target_unit_idx: 800_001,
        })
    ));
    assert_eq!(host.read().provider.n_events(), 8);
    h.get_by_label("rescued_pending_refit ×2");
    assert_eq!(host.read().pending_refits().len(), 2);
    host.apply(agent(), CurationCommand::Undo).unwrap();
    h.run_ok();
    h.get_by_label("rescued_pending_refit ×1");
    host.apply(agent(), CurationCommand::Undo).unwrap();
    h.run_ok();
    assert!(h.query_by_label_contains("rescued_pending_refit").is_none());
}

fn assert_text(h: &Harness<'_, ()>, value: &str) {
    let text = h.get_by_label("Note text");
    assert_eq!(text.accesskit_node().value().unwrap_or_default(), value);
}

fn replace_text(h: &mut Harness<'_, ()>, value: &str) {
    h.get_by_label("Note text").focus();
    h.run_ok();
    h.key_press_modifiers(primary(), Key::A);
    h.run_ok();
    h.event(egui::Event::Text(value.into()));
    h.run_ok();
}

#[test]
fn janus_notes_preserve_whitespace_and_track_active_history_and_external_edits() {
    let (_dir, mut app) = fixture();
    let host = Arc::clone(&app.host);
    let mut h = trace(&mut app);
    inspect(&mut h, "#0 · ambiguous");
    click(&mut h, "Unit note");
    assert_text(&h, "Keep both versions.");
    h.get_by_label("#1");
    h.get_by_label("#2");
    let value = "  not trimmed\nµV  ";
    replace_text(&mut h, value);
    h.key_press_modifiers(primary(), Key::Enter);
    h.run_ok();
    assert_eq!(host.read().note(ClusterId(0)), value);
    h.key_press_modifiers(primary(), Key::Z);
    h.run_ok();
    assert_text(&h, "Keep both versions.");
    assert!(h.get_by_label("Apply note").accesskit_node().is_disabled());
    h.key_press_modifiers(primary(), Key::Y);
    h.run_ok();
    assert_text(&h, value);
    click(&mut h, "Back");
    click(&mut h, "Component note");
    assert_text(&h, "  Check overlap.\nBoth groups.  ");
    replace_text(&mut h, value);
    click(&mut h, "Apply note");
    assert!(
        matches!(host.read().history_commands().last(), Some(CurationCommand::SetNote {
        target: NoteTarget::Component(0), text,
    }) if text == value)
    );
    click(&mut h, "Back");
    click(&mut h, "Note event 101");
    replace_text(&mut h, "  event\nnote  ");
    click(&mut h, "Apply note");
    let target = NoteTarget::Event(101);
    assert!(
        matches!(host.read().history_commands().last(), Some(CurationCommand::SetNote {
        target: NoteTarget::Event(101), text,
    }) if text == "  event\nnote  ")
    );
    host.apply(agent(), CurationCommand::Undo).unwrap();
    h.run_ok();
    assert_text(&h, "");
    host.apply(agent(), CurationCommand::Redo).unwrap();
    h.run_ok();
    assert_text(&h, "  event\nnote  ");
    host.apply(
        agent(),
        CurationCommand::SetNote {
            target,
            text: "external".into(),
        },
    )
    .unwrap();
    h.run_ok();
    assert_text(&h, "external");
    replace_text(&mut h, "draft");
    host.apply(
        agent(),
        CurationCommand::SetNote {
            target,
            text: "new external".into(),
        },
    )
    .unwrap();
    h.run_ok();
    assert_text(&h, "draft");
    assert!(h.get_by_label("Apply note").accesskit_node().is_disabled());
    click(&mut h, "Reload note");
    assert_text(&h, "new external");
    host.apply(
        agent(),
        CurationCommand::SelectAlternative {
            component_id: 0,
            alt_idx: 1,
        },
    )
    .unwrap();
    h.run_ok();
    h.get_by_label("Target no longer active.");
}

#[test]
fn janus_isolated_event_note_keeps_large_id_and_stale_action_cannot_commit() {
    let (dir, mut app) = fixture();
    let notes = dir.path().join("notes.jsonl");
    let original = std::fs::read(&notes).unwrap();
    app.window_start = 4096;
    app.window_len = 1;
    let mut h = trace(&mut app);
    click(&mut h, "Components");
    click(&mut h, "Event note");
    click(
        &mut h,
        "Event 9007199254740993 · unit 0 · segment 0 · tick 4096",
    );
    replace_text(&mut h, "isolated");
    click(&mut h, "Apply note");
    assert_eq!(std::fs::read(&notes).unwrap(), original);
    h.key_press_modifiers(primary(), Key::S);
    h.run_ok();
    drop(h);
    assert!(!app.dirty(), "{:?}", app.error);
    assert!(!dir.path().join(".sorrel").exists());
    assert!(std::fs::read(notes).unwrap().starts_with(&original));
    let mut reopened = open_janus(dir.path()).unwrap();
    seed_janus(&mut reopened).unwrap();
    let note = reopened.bundle_notes().last().unwrap();
    assert_eq!(note.target_id.as_i64(), Some(9_007_199_254_740_993));
    assert_eq!(note.text, "isolated");
    let expected_version = app.host.read().version();
    assert_eq!(
        app.host
            .read()
            .bundle_notes()
            .last()
            .unwrap()
            .target_id
            .as_i64(),
        Some(9_007_199_254_740_993)
    );
    app.host.apply(agent(), CurationCommand::Undo).unwrap();
    let current = app.host.read().version();
    app.apply_view_action(ViewAction::Janus {
        expected_version,
        command: CurationCommand::SelectAlternative {
            component_id: 0,
            alt_idx: 1,
        },
    });
    assert_eq!(app.host.read().version(), current);
    assert!(app.error.as_deref().unwrap().contains("session changed"));
}

#[test]
fn offline_delete_is_deferred_and_window_requires_a_service() {
    let (_dir, mut app) = fixture();
    let host = Arc::clone(&app.host);
    let mut h = trace(&mut app);
    inspect(&mut h, "#2 · truncated");
    assert!(h
        .get_by_label("Refit Window")
        .accesskit_node()
        .is_disabled());
    click(&mut h, "Delete event 501");
    h.get_by_label("delete_pending_refit ×1");
    h.get_by_label("Note event 501");
    assert_eq!(host.read().provider.n_events(), 8);
    assert!(matches!(
        host.read().history_commands().last(),
        Some(CurationCommand::RequestDeleteEvent { event_id: 501 })
    ));
}

#[cfg(unix)]
mod refit {
    use super::*;
    use serde_json::{json, Value};
    use sorrel_io::RefitConfig;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::time::Duration;

    fn wait(h: &mut Harness<'_, ()>, text: &str) {
        let start = Instant::now();
        while h.query_by_label_contains(text).is_none() {
            assert!(start.elapsed() < Duration::from_secs(3), "missing {text}");
            h.step();
        }
    }

    // Keep responses under the test's control so the UI must draw and process
    // other edits while a real janus-refit/v1 request is outstanding.
    struct Peer(BufReader<UnixStream>);

    impl Peer {
        fn accept(listener: &UnixListener, h: &mut Harness<'_, ()>) -> Self {
            wait(h, "Checking refit service");
            listener.set_nonblocking(true).unwrap();
            let start = Instant::now();
            let socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(start.elapsed() < Duration::from_secs(3));
                        std::thread::yield_now();
                    }
                    Err(err) => panic!("{err}"),
                }
            };
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut peer = Self(BufReader::new(socket));
            let health = peer.read("janus.health");
            peer.reply(
                &health,
                json!({
                    "protocol": "janus-refit/v1", "bundle_schema": "janus-bundle/v1",
                    "single_thread_deterministic": true
                }),
            );
            wait(h, "Refit connected");
            h.run_ok();
            peer
        }

        fn read(&mut self, method: &str) -> Value {
            let mut line = String::new();
            self.0.read_line(&mut line).unwrap();
            let request: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(request["method"], method);
            request
        }

        fn reply(&mut self, req: &Value, result: Value) {
            let line = json!({"jsonrpc":"2.0", "id":req["id"], "result":result});
            writeln!(self.0.get_mut(), "{line}").unwrap();
        }

        fn request(&mut self, h: &mut Harness<'_, ()>, label: &str) -> Value {
            h.get_by_label(label).click();
            wait(h, "Refitting window");
            assert!(h
                .get_by_label("Refit Window")
                .accesskit_node()
                .is_disabled());
            self.read("janus.refit_window")
        }

        fn shutdown(mut self) {
            // Unix socket clients disconnect without shutting down a shared daemon.
            let mut line = String::new();
            assert_eq!(self.0.read_line(&mut line).unwrap(), 0);
        }
    }

    fn socket(dir: &TempDir) -> (UnixListener, RefitConfig) {
        let path = dir.path().join("refit.sock");
        let listener = UnixListener::bind(&path).unwrap();
        (
            listener,
            RefitConfig {
                socket: Some(path),
                cmd: None,
            },
        )
    }

    fn patch() -> Value {
        json!({
            "refit_id": "fit-1", "replaced_event_ids": [501], "new_events": [],
            "residual_l2_before": 5.25, "residual_l2_after": 3.75, "patch_sha256": "ab".repeat(32)
        })
    }

    #[test]
    fn connected_delete_updates_trace_index_delta_and_pending_across_undo() {
        let (dir, mut app) = fixture();
        let (listener, cli) = socket(&dir);
        app.set_refit_config(cli);
        let host = Arc::clone(&app.host);
        let mut h = trace_frames(&mut app);
        crate::settings::shared(&h.ctx)
            .lock()
            .unwrap()
            .settings
            .refit
            .cmd = Some("unused-settings-command".into());
        let mut peer = Peer::accept(&listener, &mut h);
        inspect(&mut h, "#2 · truncated");
        let energy = |h: &Harness<'_, ()>| {
            let node = h.get_by_label_contains("Residual energy:");
            let n = node.accesskit_node();
            n.value().or_else(|| n.label()).unwrap().to_owned()
        };
        let baseline = energy(&h);
        let req = peer.request(&mut h, "Delete event 501");
        assert_eq!(req["params"]["forbidden_event_ids"], json!([501]));
        assert_eq!(host.read().pending_refits().len(), 1);
        h.get_by_label("delete_pending_refit ×1");
        assert_eq!(energy(&h), baseline);
        peer.reply(&req, patch());
        wait(&mut h, "Δ L2 = -1.500000");
        assert_ne!(energy(&h), baseline);
        assert!(h.query_by_label_contains("delete_pending_refit").is_none());
        assert!(h.query_by_label("Note event 501").is_none());
        {
            let s = host.read();
            assert_eq!(s.provider.n_events(), 7);
            assert_eq!(s.cluster_index().all_spike_times().len(), 7);
            assert!(s.pending_refits().is_empty());
            assert_eq!(s.bundle_records().last().unwrap().author, "janus-refit/v1");
        }
        host.apply(agent(), CurationCommand::Undo).unwrap();
        h.run_ok();
        h.get_by_label("delete_pending_refit ×1");
        assert_eq!(energy(&h), baseline);
        host.apply(agent(), CurationCommand::Redo).unwrap();
        h.run_ok();
        assert!(h.query_by_label_contains("delete_pending_refit").is_none());
        drop(h);
        drop(app);
        peer.shutdown();
    }

    #[test]
    fn truncated_window_is_segment_local_and_an_intervening_edit_wins() {
        let (dir, mut app) = fixture();
        let (listener, settings) = socket(&dir);
        let host = Arc::clone(&app.host);
        let mut h = trace(&mut app);
        crate::settings::shared(&h.ctx)
            .lock()
            .unwrap()
            .settings
            .refit = settings;
        let mut peer = Peer::accept(&listener, &mut h);
        inspect(&mut h, "#2 · truncated");
        let req = peer.request(&mut h, "Refit Window");
        let p = &req["params"];
        assert_eq!(p["segment_id"], 1);
        assert_eq!(p["component_id"], 2);
        assert_eq!(p["t_start"], 0);
        assert_eq!(p["t_stop"], 9);
        assert_eq!(p["current_events"][0]["event_id"], 501);
        assert!(p["min_next_event_id"].as_i64().unwrap() > 9_007_199_254_740_993);
        let event = host
            .apply(
                agent(),
                CurationCommand::SetNote {
                    target: NoteTarget::Component(2),
                    text: "intervening edit".into(),
                },
            )
            .unwrap();
        peer.reply(&req, patch());
        wait(&mut h, "ignored stale refit");
        assert_eq!(host.read().version(), event.version);
        h.get_by_label("Note event 501");
        let req = peer.request(&mut h, "Refit Window");
        crate::settings::shared(&h.ctx)
            .lock()
            .unwrap()
            .settings
            .refit = Default::default();
        h.step();
        peer.reply(&req, patch());
        peer.shutdown();
        h.run_ok();
        assert_eq!(host.read().version(), event.version);
        assert!(h
            .get_by_label("Refit Window")
            .accesskit_node()
            .is_disabled());
    }

    #[test]
    fn rpc_error_keeps_the_promotion_and_retry_does_not_duplicate_it() {
        let (dir, mut app) = fixture();
        let (listener, cli) = socket(&dir);
        app.set_refit_config(cli);
        let host = Arc::clone(&app.host);
        let mut h = trace_frames(&mut app);
        let mut peer = Peer::accept(&listener, &mut h);
        inspect(&mut h, "#3 · abstained");
        let req = peer.request(&mut h, "Promote Rejected Seed");
        let p = &req["params"];
        assert_eq!(p["rescue_hints"][0]["sample_index"], 2048);
        assert_eq!(p["rescue_hints"][0]["unit_idx"], 1);
        let err = json!({"jsonrpc":"2.0", "id":req["id"], "error":{"code":-32000,"message":"fit failed"}});
        writeln!(peer.0.get_mut(), "{err}").unwrap();
        wait(&mut h, "fit failed");
        h.get_by_label("Seed 41 · rescued_pending_refit");
        assert_eq!(host.read().provider.n_events(), 8);
        let cmd = host.read().pending_refits()[0].command().unwrap();
        let before = host.read().history_len();
        click(&mut h, "Refit pending request");
        let req = peer.request(&mut h, &describe_command(&cmd));
        let mut fit = patch();
        fit["replaced_event_ids"] = json!([]);
        fit["new_events"] = json!([{
            "event_id":p["min_next_event_id"], "unit_idx":1, "template_version_idx":1,
            "segment_id":1, "component_id":3, "sample_index":2048,
            "fractional_offset":0.0, "amplitude_rel":0.25
        }]);
        peer.reply(&req, fit);
        wait(&mut h, "Δ L2 = -1.500000");
        assert!(h.query_by_label_contains("rescued_pending_refit").is_none());
        assert_eq!(host.read().history_len(), before + 1);
        assert_eq!(host.read().provider.n_events(), 9);
        drop(h);
        drop(app);
        peer.shutdown();
    }

    #[test]
    fn changing_dataset_discards_outstanding_reply_even_at_the_same_version() {
        let (dir, mut app) = fixture();
        let (listener, cli) = socket(&dir);
        app.set_session_key("first".into());
        app.set_refit_config(cli);
        let before = app.host.read().version();
        let mut h = trace_frames(&mut app);
        let mut peer = Peer::accept(&listener, &mut h);
        inspect(&mut h, "#2 · truncated");
        let req = peer.request(&mut h, "Refit Window");
        drop(h);
        app.set_session_key("second".into());
        peer.reply(&req, patch());
        peer.shutdown();
        app.set_refit_config(Default::default());
        drop(trace(&mut app));
        assert_eq!(app.host.read().version(), before);
        assert_eq!(app.host.read().provider.n_events(), 8);
    }

    #[test]
    fn connected_rescue_invalid_patch_preserves_the_request() {
        let (dir, mut app) = fixture();
        let (listener, cli) = socket(&dir);
        app.set_refit_config(cli);
        app.window_start = 8192 + 4096;
        app.window_len = 1;
        let host = Arc::clone(&app.host);
        let mut h = trace_frames(&mut app);
        let mut peer = Peer::accept(&listener, &mut h);
        h.event(egui::Event::PointerMoved(egui::pos2(350.0, 225.0)));
        h.key_press_modifiers(Modifiers::ALT, Key::R);
        wait(&mut h, "Refitting window");
        let req = peer.read("janus.refit_window");
        assert_eq!(req["params"]["segment_id"], 1);
        assert_eq!(req["params"]["rescue_hints"][0]["sample_index"], 4096);
        let version = host.read().version();
        peer.reply(&req, patch()); // 501 is outside this window.
        wait(&mut h, "outside refit window");
        assert_eq!(host.read().version(), version);
        assert_eq!(host.read().provider.n_events(), 8);
        h.get_by_label("rescued_pending_refit ×1");
        drop(h);
        drop(app);
        peer.shutdown();
    }

    #[test]
    fn manifest_requires_consent_for_both_transports_and_settings_override_it() {
        for use_socket in [false, true] {
            let dir = bundle();
            let (listener, config) = socket(&dir);
            let path = dir.path().join("manifest.json");
            let mut manifest: Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            manifest["refit"] = if use_socket {
                json!(config)
            } else {
                json!({"cmd": dir.path().join("not-a-command")})
            };
            std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            let (_dir, mut app) = open_fixture(dir);
            let mut h = trace(&mut app);
            click(&mut h, "Components");
            click(&mut h, "Untrusted refit suggestion");
            assert!(h
                .query_by_label_contains("Checking refit service")
                .is_none());
            if use_socket {
                h.get_by_label("Connect to this socket for this tab")
                    .click();
            } else {
                h.get_by_label("Run this command for this tab");
                crate::settings::shared(&h.ctx)
                    .lock()
                    .unwrap()
                    .settings
                    .refit = config;
            }
            let peer = Peer::accept(&listener, &mut h);
            assert!(h.query_by_label("Untrusted refit suggestion").is_none());
            drop(h);
            drop(app);
            peer.shutdown();
        }
    }
}
