#![cfg(feature = "native")]

use flate2::{read::ZlibDecoder, Crc};
use serde_json::{json, Value};
use sorrel_data::{
    serve::{handle_line, Env},
    session::ApplyPhyLabel,
    Actor, CurationCommand, Journal, PhyLabelOp, Session, SessionHost,
};
use sorrel_io::{
    ChannelId, ClusterId, DataProvider, HasAmplitudes, HasGeometry, RawFile, SampleIndex,
    SessionSpan, TraceDtype, TraceSamples, TraceSlice,
};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

struct Recording {
    path: PathBuf,
    times: [Vec<SampleIndex>; 2],
    amps: [Vec<f32>; 2],
    samples: Vec<f32>,
}
impl DataProvider for Recording {
    type Label = u8;
    fn sample_rate(&self) -> f32 {
        1000.
    }
    fn n_samples(&self) -> SampleIndex {
        SampleIndex(20000)
    }
    fn n_channels(&self) -> u32 {
        4
    }
    fn n_clusters(&self) -> u32 {
        2
    }
    fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
        &self.times[c.idx()]
    }
    fn initial_labels(&self) -> Vec<u8> {
        vec![0, 0]
    }
    fn has_trace(&self) -> bool {
        true
    }
    fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
        let at = start.0 as usize * 4;
        TraceSlice {
            start,
            n_channels: 4,
            samples: TraceSamples::F32(&self.samples[at..at + len as usize * 4]),
        }
    }
    fn raw_file(&self) -> Option<RawFile> {
        Some(RawFile {
            path: self.path.clone(),
            dtype: TraceDtype::F32,
            offset: 0,
            hp_filtered: true,
        })
    }
    fn phy_dir(&self) -> Option<&Path> {
        self.path.parent()
    }
    fn session_span(&self) -> SessionSpan {
        20000u64.into()
    }
}
impl HasGeometry for Recording {
    fn channel_positions(&self) -> &[[f32; 2]] {
        &[[0., 0.], [0., 20.], [0., 40.], [0., 60.]]
    }
    fn channel_shanks(&self) -> &[u32] {
        &[1, 1, 1, 1]
    }
    fn channel_map(&self) -> &[ChannelId] {
        &[ChannelId(0), ChannelId(1), ChannelId(2), ChannelId(3)]
    }
}
impl HasAmplitudes for Recording {
    fn spike_amplitudes(&self, c: ClusterId) -> &[f32] {
        &self.amps[c.idx()]
    }
}
impl ApplyPhyLabel for Recording {
    fn label_from_op(op: PhyLabelOp) -> u8 {
        op as u8
    }
}
fn host(dir: &Path) -> SessionHost<Recording> {
    let path = dir.join("raw.bin");
    let mut samples = vec![0f32; 80000];
    let mut times = [Vec::new(), Vec::new()];
    let mut amps = [Vec::new(), Vec::new()];
    for i in 0..80 {
        for c in 0..2 {
            let t = 6000 + 100 * i + 25 * c;
            let a = (40 + i % 7 + 15 * c + 20 * (i % 2)) as f32;
            times[c].push(SampleIndex(t as u64));
            amps[c].push(a);
            for k in 0..4 {
                samples[4 * t + k] = -a / (k + 1) as f32;
            }
        }
    }
    fs::write(
        &path,
        samples
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut s = Session::new(
        Recording {
            path,
            times,
            amps,
            samples,
        },
        Journal::in_memory(42, 2),
    );
    s.seed_amplitudes();
    SessionHost::new(s)
}
type Client<'a> = Env<'a, fn(&u8) -> &'static str>;
fn client(dir: &Path) -> Client<'_> {
    Env::new(dir, false, |_| "unsorted")
}
fn call(h: &SessionHost<Recording>, env: &mut Client<'_>, name: &str, args: Value) -> Value {
    let line = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
    let mut reply = handle_line(h, env, &line.to_string()).unwrap();
    assert!(reply.get("error").is_none(), "{reply}");
    reply["result"].take()
}
fn payload(reply: &Value) -> Value {
    assert_eq!(reply["isError"], false, "{reply}");
    serde_json::from_str(reply["content"][0]["text"].as_str().unwrap()).unwrap()
}
fn error(reply: &Value) -> &str {
    assert_eq!(reply["isError"], true, "{reply}");
    assert_eq!(reply["content"].as_array().unwrap().len(), 1);
    reply["structuredContent"]["error"]["message"]
        .as_str()
        .unwrap()
}
fn tag(h: &SessionHost<Recording>, id: u32, t: &str) {
    h.apply(
        Actor::Human,
        CurationCommand::Tag {
            cluster: ClusterId(id),
            tags: vec![t.into()],
        },
    )
    .unwrap();
}
fn check_png(image: &Value) {
    assert_eq!(image["type"], "image");
    assert_eq!(image["mimeType"], "image/png");
    let mut bytes = Vec::new();
    let (mut bits, mut buf) = (0, 0u32);
    for b in image["data"]
        .as_str()
        .unwrap()
        .trim_end_matches('=')
        .bytes()
    {
        let d = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
            .iter()
            .position(|&x| x == b)
            .unwrap();
        buf = (buf << 6) | d as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buf >> bits) as u8);
        }
    }
    assert!(bytes.len() < 25000);
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let mut rest = &bytes[8..];
    for tag in [b"IHDR", b"PLTE", b"IDAT", b"IEND"] {
        let n = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        assert_eq!(&rest[4..8], tag);
        let mut crc = Crc::new();
        crc.update(&rest[4..8 + n]);
        assert_eq!(&rest[8 + n..12 + n], crc.sum().to_be_bytes());
        let data = &rest[8..8 + n];
        match tag {
            b"IHDR" => assert_eq!(data, [0, 0, 2, 128, 0, 0, 1, 224, 8, 3, 0, 0, 0]),
            b"IDAT" => {
                let mut raster = Vec::new();
                ZlibDecoder::new(data).read_to_end(&mut raster).unwrap();
                assert_eq!(raster.len(), 641 * 480);
                for y in [50, 280] {
                    for x in [50, 369] {
                        assert!(
                            (y..y + 165).any(|j| raster[j * 641 + x..j * 641 + x + 246]
                                .iter()
                                .any(|&v| matches!(v, 4 | 5 | 10..=12))),
                            "blank panel {x},{y}"
                        );
                    }
                }
            }
            b"IEND" => assert_eq!(n, 0),
            _ => assert!(!data.is_empty()),
        }
        rest = &rest[12 + n..];
    }
    assert!(rest.is_empty());
}

#[test]
fn guarded_plots_have_four_panels_and_are_bound_to_the_issuing_head() {
    let d = tempfile::tempdir().unwrap();
    let h = host(d.path());
    let mut e = client(d.path()).with_plots(false);
    let mut probe = |s: &str| call(&h, &mut e, "probe", json!({"q":s}));
    assert!(error(&probe("plot 0")).contains("text-only"));
    assert_eq!(probe("acg 0")["isError"], false);
    let mut e = e.with_plots(true).with_plot_calibration(Some(0.5), 0.2);
    let mut probe = |s: &str| call(&h, &mut e, "probe", json!({"q":s}));
    let r = probe("split 0 by=time at=10");
    assert!(
        r["content"][0]["text"].as_str().unwrap().contains("s0.1"),
        "{r}"
    );
    for q in ["plot 0", "plot-split s0.1", "plot-merge 0 1"] {
        let reply = probe(q);
        let meta = payload(&reply);
        assert_eq!(meta["D"]["unit"], "µV");
        assert_eq!(
            meta["A"]["raw_dc_only_channels"].as_array().unwrap().len(),
            4
        );
        if q.contains("split") {
            assert_eq!(meta["C"]["cut"], 10.);
            assert_eq!(meta["split_handle"], "s0.1");
        }
        if q.contains("merge") {
            let centers = meta["C"]["centroids"].as_array().unwrap();
            assert!((centers[0][1].as_f64().unwrap() - 9.95).abs() < 1e-8);
            assert!((centers[1][1].as_f64().unwrap() - 9.975).abs() < 1e-8);
        }
        check_png(&reply["content"][1]);
        assert_eq!(probe(q), reply);
    }
    tag(&h, 1, "review:x");
    h.apply(Actor::Human, CurationCommand::Undo).unwrap();
    assert!(error(&probe("plot-split s0.1")).contains("stale"));
    tag(&h, 1, "review:y");
    assert!(error(&probe("plot-split s0.1")).contains("stale"));
}

#[test]
fn decoder_contracts_and_compression_measurements() {
    fn inspect(v: &Value) {
        for key in ["oneOf", "anyOf", "allOf"] {
            assert!(v.get(key).is_none());
        }
        match v["type"].as_str().unwrap() {
            "object" => {
                assert_eq!(v["additionalProperties"], false);
                let props = v["properties"].as_object().unwrap();
                for k in v["required"].as_array().unwrap() {
                    assert!(props.contains_key(k.as_str().unwrap()));
                }
                for sub in props.values() {
                    inspect(sub);
                }
            }
            "array" => inspect(&v["items"]),
            t => assert!(matches!(t, "number" | "integer" | "string" | "boolean")),
        }
    }
    for tool in sorrel_data::serve::tool_list().as_array().unwrap() {
        inspect(&tool["inputSchema"]);
    }
    let d = tempfile::tempdir().unwrap();
    let h = host(d.path());
    let mut e = client(d.path());
    for a in [
        json!({"level":"3"}),
        json!({"budegt":10}),
        json!({"level":4}),
        json!([]),
    ] {
        assert!(error(&call(&h, &mut e, "brief", a)).contains("brief"));
    }
    let baseline = payload(&call(&h, &mut e, "brief_stats", json!({})));
    let snr = sorrel_compute::amplitude_snr(h.read().spike_amplitudes(ClusterId(0)));
    assert_ne!(sorrel_data::quantise(snr, &[]).parse::<f32>().unwrap(), snr);
    let rules=format!("default = \"good\"\n[[rule]]\nmetric=\"n_spikes\"\nop=\">=\"\nvalue=80\nlabel=\"mua\"\nall=[{{metric=\"amplitude_snr\",op=\"==\",value={snr}}}]");
    let r = call(&h, &mut e, "rules_eval", json!({"rules":rules}));
    assert_eq!(r["isError"], false, "{r}");
    let stats = payload(&call(&h, &mut e, "brief_stats", json!({})));
    assert_eq!(
        stats["predicates_checked"].as_u64().unwrap(),
        baseline["predicates_checked"].as_u64().unwrap() + 4
    );
    assert_eq!(stats["threshold_flips"], 0);
    for level in 0..4 {
        let r = call(&h, &mut e, "brief", json!({"level":level}));
        let bytes = r["content"][0]["text"].as_str().unwrap().len();
        assert_eq!(stats["brief_bytes"][level], bytes);
        assert_eq!(stats["brief_tokens"][level], (bytes * 2).div_ceil(7));
        assert_eq!(
            stats["compression_ratio"][level],
            stats["raw_json_bytes"].as_f64().unwrap() / bytes as f64
        );
    }
    for budget in [0, 1, 10, 50, 175, 500] {
        let r = call(&h, &mut e, "brief", json!({"level":3,"budget":budget}));
        assert!(r["content"][0]["text"].as_str().unwrap().len() * 2 <= 7 * budget);
    }
}

fn crop() -> Value {
    json!({"donor":0,"sorter":"simple","start_s":5,"duration_s":10,"max_channels":4,"radius_um":65})
}

#[test]
fn malformed_crops_never_reach_a_sorter() {
    let d = tempfile::tempdir().unwrap();
    let h = host(d.path());
    let mut e = client(d.path());
    for (field, bad) in [
        ("sorter", json!("kilosort2")),
        ("sorter", json!("../../simple")),
        ("python", json!("/bin/sh")),
        ("timeout_ms", json!(120001)),
        ("timeout_ms", json!(0)),
        ("start_s", json!(-1)),
        ("start_s", json!(11)),
        ("duration_s", json!(9)),
        ("duration_s", json!(61)),
        ("radius_um", json!(201)),
        ("radius_um", json!(20)),
        ("max_channels", json!(17)),
        ("max_channels", json!(3)),
        ("donor", json!(99)),
    ] {
        let mut args = crop();
        args[field] = bad;
        let r = call(&h, &mut e, "rerun_crop", args);
        assert!(error(&r).contains(field), "{field}: {r}");
    }
    assert!(h.read().head().is_none());
    let _writer = h.write();
    assert!(error(&call(&h, &mut e, "rerun_crop", crop())).contains("busy"));
}

#[cfg(unix)]
mod subprocess {
    use super::*;
    use sorrel_data::{proposals, rerun::accept_rerun, AgentPolicy};
    use std::{
        os::unix::fs::PermissionsExt,
        thread,
        time::{Duration, Instant},
    };

    fn interpreter(d: &Path, script: &str) -> PathBuf {
        let path = d.join("interpreter");
        fs::write(&path, script).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    // Independent wire-format fixture, launched through the actual process
    // supervisor. Only sorter detections are prescribed, not correspondence.
    const OUTPUT: &str = r#"#!/bin/sh
exec python3 - "$@" <<'PY'
import json, sys
plan = json.load(open(sys.argv[sys.argv.index('--plan') + 1]))
p = plan['provenance']
q = {k:p[k] for k in ('dataset_identity','raw_path','sample_rate_hz','pad_start','pad_end','segment_index','sorter','requested_device','preprocessing_owner')}
q.update(plan_id=plan['plan_id'],channel_raw_cols=[c['raw_col'] for c in p['channels']],sorter_version='fixture',resolved_device='cpu',effective_params_json=p['effective_sorter_params_json'])
def unit(k, frames):
    return dict(unit_id=k, crop_frames=sorted(t-p['pad_start'] for t in frames), peak_raw_col=0)
units = [unit(7, list(range(6000,14000,200))+list(range(6025,14000,100))),unit(8,range(6100,14000,200))]
json.dump(dict(provenance=q,units=units),open(sys.argv[sys.argv.index('--out')+1],'w'))
PY
"#;

    #[test]
    fn human_gate_rechecks_the_head_and_commits_the_exact_core_move_once() {
        let d = tempfile::tempdir().unwrap();
        let h = host(d.path());
        h.set_policy(AgentPolicy::ProposeOnly);
        let mut e = client(d.path()).with_sorter_python(interpreter(d.path(), OUTPUT));
        let report = payload(&call(&h, &mut e, "rerun_crop", crop()));
        assert_eq!(report["applied"], false);
        assert_eq!(
            report["one_to_one_matches"],
            json!([{"cluster":1,"rerun_unit":7,"matched":80}])
        );
        assert_eq!(report["split_subclusters"]["0"], json!([7, 8]), "{report}");
        let c = &report["candidates"][0];
        assert_eq!(c["rescued_core_spikes"], 40, "{report}");
        assert!(c["delta"]["destination_amplitude_snr"].is_number());
        assert_eq!(c["delta"]["destination_isi_violations"], 0);
        let args = json!({"candidate":c["candidate"]});
        let queued = payload(&call(&h, &mut e, "propose_rerun", args.clone()));
        let id = queued["id"].as_u64().unwrap();
        let p = &h.proposals()[0];
        assert_eq!(p.id, id);
        assert_eq!(proposals::read_log(d.path())[0].args, p.args);
        assert!(p.args["provenance"][0]
            .as_str()
            .unwrap()
            .starts_with("Sorrel[LLM:"));
        assert_eq!(p.args["provenance"][1], "Sorrel[Algo:rerun+rehome]");
        assert!(h.read().head().is_none());
        assert_eq!(h.read().spike_times(ClusterId(0)).len(), 80);
        accept_rerun(&h, d.path(), id).unwrap();
        assert_eq!(h.read().spike_times(ClusterId(1)).len(), 120);
        for id in [0, 1] {
            for tag in ["src:human", "src:agent"] {
                assert!(h.read().tags(ClusterId(id)).iter().any(|t| t == tag));
            }
        }
        assert!(h
            .read()
            .spike_times(ClusterId(0))
            .iter()
            .all(|t| t.0 % 200 == 100));
        assert!(accept_rerun(&h, d.path(), id).is_err());
        h.apply(Actor::Human, CurationCommand::Undo).unwrap();
        assert_eq!(h.read().spike_times(ClusterId(0)).len(), 80);
        assert!(error(&call(&h, &mut e, "propose_rerun", args)).contains("stale"));
    }

    #[test]
    fn vetoes_and_branch_changes_invalidate_rerun_moves() {
        let d = tempfile::tempdir().unwrap();
        let h = host(d.path());
        let mut e = client(d.path()).with_sorter_python(interpreter(d.path(), OUTPUT));
        let r = payload(&call(&h, &mut e, "rerun_crop", crop()));
        let args = json!({"candidate":r["candidates"][0]["candidate"]});
        let queued = payload(&call(&h, &mut e, "propose_rerun", args.clone()));
        for (c, veto) in [(0, "notsplit"), (1, "notmerge:0"), (0, "notmerge:1")] {
            tag(&h, c, veto);
            assert!(error(&call(&h, &mut e, "propose_rerun", args.clone())).contains("stale"));
            assert!(accept_rerun(&h, d.path(), queued["id"].as_u64().unwrap())
                .unwrap_err()
                .to_string()
                .contains("stale"));
            assert!(error(&call(&h, &mut e, "tag", json!({"cluster":c,"tags":[]}))).contains(veto));
            let r = payload(&call(&h, &mut e, "rerun_crop", crop()));
            assert_eq!(r["candidates"], json!([]));
            h.apply(Actor::Human, CurationCommand::Undo).unwrap();
        }
    }

    #[test]
    fn timeout_kills_workers_and_releases_host_and_private_crop() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();
        let h = host(dir);
        let path = interpreter(
            dir,
            "#!/bin/sh\npwd > \"$0.cwd\"\nsleep 30 & echo $! > \"$0.pid\"\nwait\n",
        );
        let start = Instant::now();
        thread::scope(|scope| {
            let run = scope.spawn(|| {
                let mut e = client(dir).with_sorter_python(&path);
                let mut args = crop();
                args["timeout_ms"] = json!(850);
                call(&h, &mut e, "rerun_crop", args)
            });
            while !path.with_extension("pid").exists()
                && !run.is_finished()
                && start.elapsed() < Duration::from_secs(2)
            {
                thread::sleep(Duration::from_millis(5));
            }
            if !run.is_finished() {
                let other = call(&h, &mut client(dir), "rerun_crop", crop());
                assert!(error(&other).contains("already active"), "{other}");
            }
            let reply = run.join().unwrap();
            assert!(error(&reply).contains("timed out"), "{reply}");
        });
        assert!(start.elapsed() < Duration::from_secs(4));
        let cleaned = || {
            !Path::new(
                fs::read_to_string(path.with_extension("cwd"))
                    .unwrap()
                    .trim(),
            )
            .exists()
        };
        assert!(cleaned());
        #[cfg(target_os = "linux")]
        {
            let pid = fs::read_to_string(path.with_extension("pid")).unwrap();
            let status = format!("/proc/{}/status", pid.trim());
            for _ in 0..50 {
                if fs::read_to_string(&status)
                    .ok()
                    .is_none_or(|s| s.contains("State:\tZ"))
                {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            assert!(fs::read_to_string(status)
                .ok()
                .is_none_or(|s| s.contains("State:\tZ")));
        }
        let bad = interpreter(dir, "#!/bin/sh\npwd > \"$0.cwd\"\nexit 42\n");
        let r = call(
            &h,
            &mut client(dir).with_sorter_python(bad),
            "rerun_crop",
            crop(),
        );
        assert!(error(&r).contains("42"), "{r}");
        assert!(cleaned());
    }
}
