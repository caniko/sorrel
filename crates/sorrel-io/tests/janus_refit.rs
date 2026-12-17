#![cfg(feature = "native-io")]

#[path = "support/janus.rs"]
mod fixture;

use anyhow::Result;
use serde_json::{json, Value};
use sorrel_io::janus::{PinnedEvent, RescueHint};
use sorrel_io::{
    GenerativeProvider, JanusBundleProvider, RefitClient, RefitPatch, RefitWindowRequest,
};

fn event() -> Value {
    json!({
        "event_id": 9, "segment_id": 1, "sample_index": 42, "unit_idx": 2,
        "template_version_idx": 3, "fractional_offset": -0.25, "amplitude_rel": 1.5,
        "producer_detail": {"seed": 13}
    })
}

fn request() -> RefitWindowRequest {
    RefitWindowRequest {
        segment_id: 1,
        t_start: 40,
        t_stop: 4040,
        pinned_events: vec![PinnedEvent {
            event_id: 9,
            unit_idx: 2,
        }],
        forbidden_event_ids: vec![10],
        rescue_hints: vec![RescueHint {
            sample_index: 40,
            unit_idx: 2,
            channel_hint: Some(5),
            template_version_idx: None,
        }],
        active_unit_idxs: Some(vec![2]),
        current_events: Some(vec![serde_json::from_value(event()).unwrap()]),
        min_next_event_id: Some(11),
        component_id: Some(4),
    }
}

fn patch() -> Value {
    json!({
        "refit_id": "refit-1", "replaced_event_ids": [9], "new_events": [event()],
        "residual_l2_before": 3.25, "residual_l2_after": 0.0, "patch_sha256": "aF".repeat(32)
    })
}

#[test]
fn component_uses_relabelled_refit_evidence_until_restored() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture::write_bundle(dir.path());
    let mut provider = JanusBundleProvider::open(dir.path())?;
    let mut trial = provider.component(0)?.alternatives.remove(1);
    trial.events[0].unit_idx = 1;
    provider.swap_refit_alternatives(0, Some(vec![trial]));
    provider.swap_selection(0, Some(Some(1)));

    let active = provider.component(0)?;
    assert_eq!(active.selected_alternative_idx, Some(1));
    assert_eq!(active.alternatives.len(), 1);
    assert_eq!(active.alternatives[0].alt_idx, 1);
    assert_eq!(active.alternatives[0].events[0].unit_idx, 1);

    provider.swap_refit_alternatives(0, None);
    provider.swap_selection(0, None);
    let baseline = provider.component(0)?;
    assert_eq!(baseline.selected_alternative_idx, Some(0));
    assert_eq!(baseline.alternatives[1].events[0].unit_idx, 0);
    Ok(())
}

#[test]
fn window_limits_are_segment_local_and_half_open() -> Result<()> {
    let mut req = request();
    req.validate(20_000.0)?;
    for rate in [f64::NAN, f64::INFINITY, 0.0, -1.0, 19_999.9] {
        assert!(req.validate(rate).is_err());
    }
    req.t_stop += 1;
    assert!(req.validate(20_004.9).is_err());
    req.t_stop = 41;
    req.validate(20_000.0)?;
    req.rescue_hints[0].sample_index = req.t_stop;
    assert!(req.validate(20_000.0).is_err());
    req.rescue_hints.clear();
    for (start, stop) in [(0, 0), (5, 4), (-1, 1), (i64::MIN, i64::MAX)] {
        req.t_start = start;
        req.t_stop = stop;
        assert!(req.validate(20_000.0).is_err());
    }
    Ok(())
}

#[test]
fn reject_invalid_patch_metadata_and_nonfinite_fits() -> Result<()> {
    let mut valid: RefitPatch = serde_json::from_value(patch())?;
    valid.alternatives.push(serde_json::from_value(json!({
        "alt_idx": 1, "seed_ids": [], "events": [event()]
    }))?);
    valid.validate()?;
    for hash in ["a".repeat(63), "0".repeat(65), "z".repeat(64)] {
        let mut bad = valid.clone();
        bad.patch_sha256 = hash;
        assert!(bad.validate().is_err());
    }
    let mut bad = valid.clone();
    bad.refit_id.clear();
    assert!(bad.validate().is_err());
    for value in [-1.0, f64::NAN, f64::INFINITY] {
        let mut bad = valid.clone();
        bad.residual_l2_after = value;
        assert!(bad.validate().is_err());
        bad.residual_l2_after = 0.0;
        bad.residual_l2_before = value;
        assert!(bad.validate().is_err());
    }
    let mut bad = valid.clone();
    bad.new_events[0].fractional_offset = f64::NAN;
    assert!(bad.validate().is_err());
    let mut bad = valid.clone();
    bad.alternatives[0].score = Some(f64::INFINITY);
    assert!(bad.validate().is_err());
    valid.alternatives[0].events[0].amplitude_rel = f64::NEG_INFINITY;
    assert!(valid.validate().is_err());
    Ok(())
}

#[test]
fn reject_bad_command_lines() {
    for input in [
        "",
        "   ",
        "'' arg",
        "'unclosed",
        "unterminated\"",
        "trailing\\",
    ] {
        assert!(RefitClient::spawn(input).is_err());
    }
}

#[cfg(not(unix))]
#[test]
fn unsupported_socket() {
    assert!(RefitClient::connect_unix(std::path::Path::new("unix:///test.sock")).is_err());
}

#[cfg(unix)]
mod transport {
    use super::*;
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;
    use std::thread::{self, JoinHandle};

    fn health() -> Value {
        json!({"protocol":"janus-refit/v1", "bundle_schema":"janus-bundle/v1",
               "single_thread_deterministic":true, "extra":"ignored"})
    }

    fn result(id: u64, value: Value) -> String {
        json!({"jsonrpc":"2.0", "id":id, "result":value}).to_string()
    }

    fn replies() -> Vec<String> {
        vec![
            result(1, health()),
            result(2, patch()),
            result(3, json!({"ok":true})),
        ]
    }

    fn roundtrip(client: &mut RefitClient) -> Result<()> {
        assert_eq!(client.health()?.protocol, "janus-refit/v1");
        let mut bad = request();
        bad.current_events.as_mut().unwrap()[0].amplitude_rel = f64::NAN;
        assert!(bad.validate(20_000.0).is_err());
        assert!(client.refit_window(&bad).is_err());
        let mut req = request();
        req.rescue_hints.push(RescueHint {
            sample_index: 41,
            unit_idx: 2,
            channel_hint: None,
            template_version_idx: None,
        });
        let patch = client.refit_window(&req)?;
        assert_eq!(patch.replaced_event_ids, [9]);
        assert_eq!(serde_json::to_value(&patch.new_events[0])?, event());
        assert!(patch.alternatives.is_empty());
        Ok(())
    }

    fn check_requests(sent: &[Value]) {
        assert_eq!(sent.len(), 3);
        for (i, method) in ["janus.health", "janus.refit_window", "janus.shutdown"]
            .iter()
            .enumerate()
        {
            assert_eq!(sent[i]["jsonrpc"], "2.0");
            assert_eq!(sent[i]["id"], i + 1);
            assert_eq!(sent[i]["method"], *method);
        }
        assert_eq!(sent[0]["params"], json!({}));
        let params = &sent[1]["params"];
        assert_eq!(params["segment_id"], 1);
        assert_eq!(params["pinned_events"][0]["event_id"], 9);
        assert_eq!(params["rescue_hints"][0]["channel_hint"], 5);
        assert_eq!(
            params["rescue_hints"][1].get("channel_hint"),
            Some(&Value::Null)
        );
        assert_eq!(params["current_events"][0]["fractional_offset"], -0.25);
        assert_eq!(params["min_next_event_id"], 11);
        assert_eq!(sent[2]["params"], json!({}));
    }

    #[test]
    fn stdio_quoted_argv_and_shutdown_on_drop() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let script = dir.path().join("mock server");
        let log = dir.path().join("request log");
        fs::write(
            &script,
            r#"set -eu
[ "$2" = 'two words' ] && [ "$3" = '$HOME' ] && [ "$4" = '' ] || exit 1
echo 'server diagnostic' >&2
log=$1
shift 4
for reply do
    IFS= read -r request
    printf '%s\n' "$request" >> "$log"
    printf '%s\n' "$reply"
done
"#,
        )?;
        let cmd = format!(
            "sh '{}' \"{}\" two\\ words \"$HOME\" '' '{}'",
            script.display(),
            log.display(),
            replies().join("' '")
        );
        let mut client = RefitClient::spawn(&cmd)?;
        roundtrip(&mut client)?;
        drop(client);
        let sent = fs::read_to_string(log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<serde_json::Result<Vec<Value>>>()?;
        check_requests(&sent);
        Ok(())
    }

    fn mock(replies: Vec<String>, uri: bool) -> Result<(RefitClient, JoinHandle<Vec<Value>>)> {
        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("refit.sock");
        let listener = UnixListener::bind(&socket)?;
        let path = if uri {
            format!("unix://{}", socket.display()).into()
        } else {
            socket
        };
        let client = RefitClient::connect_unix(&path)?;
        let mut peer = BufReader::new(listener.accept()?.0);
        let worker = thread::spawn(move || {
            let mut sent = Vec::new();
            for reply in replies {
                let mut line = String::new();
                peer.read_line(&mut line).unwrap();
                sent.push(serde_json::from_str(&line).unwrap());
                writeln!(peer.get_mut(), "{reply}").unwrap();
            }
            sent
        });
        Ok((client, worker))
    }

    #[test]
    fn unix_socket_roundtrip() -> Result<()> {
        for uri in [false, true] {
            let (mut client, worker) = mock(replies(), uri)?;
            roundtrip(&mut client)?;
            client.shutdown()?;
            check_requests(&worker.join().unwrap());
        }
        Ok(())
    }

    #[test]
    fn json_rpc_errors_preserve_code_and_message() -> Result<()> {
        let codes = [-32700, -32600, -32601, -32602, -32603];
        let replies = codes.iter().enumerate().map(|(i, code)| {
            let id = (i != 0).then_some(i + 1);
            json!({"jsonrpc":"2.0", "id":id, "error":{"code":code,"message":"server detail"}})
                .to_string()
        });
        let (mut client, worker) = mock(replies.collect(), false)?;
        for code in codes {
            let error = client.health().unwrap_err().to_string();
            assert!(error.contains(&code.to_string()) && error.contains("server detail"));
        }
        worker.join().unwrap();
        Ok(())
    }

    #[test]
    fn reject_invalid_responses() -> Result<()> {
        let mut bad_protocol = health();
        bad_protocol["protocol"] = json!("janus-refit/v2");
        let mut bad_schema = health();
        bad_schema["bundle_schema"] = json!("janus-bundle/v2");
        let mut nondeterministic = health();
        nondeterministic["single_thread_deterministic"] = json!(false);
        let mut bad_patch = patch();
        bad_patch["residual_l2_after"] = json!(-1);
        let replies = vec![
            "{bad json".into(),
            result(99, health()),
            result(3, health()).replace("2.0", "1.0"),
            result(4, bad_protocol),
            result(5, bad_schema),
            result(6, nondeterministic),
            result(7, bad_patch),
            result(8, patch()).replace("3.25", "1e999"),
            result(9, json!({"ok":false})),
        ];
        let (mut client, worker) = mock(replies, false)?;
        for _ in 0..6 {
            assert!(client.health().is_err());
        }
        assert!(client.refit_window(&request()).is_err());
        assert!(client.refit_window(&request()).is_err());
        assert!(client.shutdown().is_err());
        worker.join().unwrap();
        Ok(())
    }
}
