use super::*;
use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
    Router,
};
use clap::Parser;
use serde_json::{json, Value};
use sorrel_data::{
    curation_json::import_commands, synthetic::build_demo_sandbox, CurationCommand, Session,
};
use std::fs;
use tower::ServiceExt;

#[test]
fn cli_review_flags() -> anyhow::Result<()> {
    let cli = crate::Cli::try_parse_from(["sorrel", "review", "dataset", "--open"])?;
    let Some(crate::Cmd::Review {
        open,
        bind,
        open_browser,
    }) = cli.cmd
    else {
        anyhow::bail!("expected review");
    };
    assert_eq!(open.root(), Path::new("dataset"));
    assert_eq!(bind, "127.0.0.1:0".parse::<SocketAddr>()?);
    assert!(open_browser);
    Ok(())
}

async fn request(app: &Router, method: &str, uri: &str, expected: StatusCode) -> String {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), expected, "{method} {uri}");
    String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}

#[test]
fn review_http_shows_only_public_read_only_results() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let sidecars = dir.path().join("sorrel_auto");
    fs::create_dir(&sidecars)?;
    let curation = sidecars.join("curation.json");
    let merged = [
        "src:unitrefine",
        "src:bombcell",
        "src:llm",
        "merged:slay",
        "bc:noise",
        "conf:high",
    ];
    fs::write(&curation, json!({
        "format_version": "2",
        "unit_ids": [14, 19, 27, 31],
        "manual_labels": [
            {"unit_id": 14, "labels": {"quality": ["good"], "tags": merged}},
            {"unit_id": 19, "labels": {"quality": ["good"], "tags": merged}},
            {"unit_id": 27, "labels": {"quality": ["mua"], "tags": ["src:llm", "review:llm-unsure"]}},
            {"unit_id": 31, "labels": {"quality": ["noise"], "tags": ["redundant", "src:spikeinterface"]}}
        ],
        "merges": [{"unit_ids": [14, 19]}],
        "splits": [], "removed": [],
    }).to_string())?;
    let evidence = sidecars.join("evidence.json");
    fs::write(&evidence, json!({
        "spikeinterface": "0.104.0", "prompt_rev": "abc123",
        "geometry_ok": true, "amplitudes_in_uv": false, "redundant": [31],
        "llm_header": "PRIVATE_HEADER",
        "units": {
            "41": {"members": [14, 19], "bombcell": "good", "unitrefine": "good", "unitrefine_probability": 0.94},
            "27": {"members": [27], "llm_input": "PRIVATE_UNIT_PROMPT",
                   "llm": {"label": "mua", "confidence": 0.62, "reasons": ["drift", "12.5 spikes/s and clean peak/trough ratio", "PRIVATE_UNIT_PROMPT", format!("source: {}", dir.path().display()), "see recordings/private.npy"]}},
        },
        "merges": [
            {"units": [14, 19], "llm_input": "PRIVATE_MERGE_PROMPT", "verdict": {"merge": true, "confidence": 0.9, "reasons": ["ISI/ACG supports merge", "PRIVATE_MERGE_PROMPT"]}},
        ],
    }).to_string())?;

    use sorrel_io::HasGeometry;
    let mut session = Session::in_memory(build_demo_sandbox());
    session.seed_amplitudes();
    session.seed_templates();
    session.seed_template_waveforms();
    let doc = sorrel_io::curation_json::read_curation(&curation)?;
    let commands = import_commands(&session, &doc, |c| session.label(c).unwrap().as_str())?;
    session.dispatch(CurationCommand::batch(commands).unwrap())?;
    let adapter = build_review_adapter(
        &session,
        Some(session.provider.channel_positions()),
        crate::phy_label_str,
        Some(dir.path()),
    );
    let overview = adapter.overview()?;
    assert_eq!(overview.advisories[0].title, "Evidence matched");
    assert!(
        overview.tabs.iter().all(|tab| tab.id != "all"),
        "overview template already renders the built-in All tab"
    );
    let app = nexus_review::router(Arc::new(adapter));

    let before = [fs::read(&curation)?, fs::read(&evidence)?];
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let public = |body: &str| {
                for secret in [
                    "llm_input",
                    "llm_header",
                    "PRIVATE_",
                    dir.path().to_str().unwrap(),
                    "recordings/private.npy",
                ] {
                    assert!(!body.contains(secret), "response leaked {secret}");
                }
            };
            let get = |uri| request(&app, "GET", uri, StatusCode::OK);
            let home = get("/").await;
            public(&home);
            for expected in [
                "Read-only",
                "3 clusters",
                "Total clusters",
                "Review queue",
                "Cluster 0",
                "Cluster 2",
                "Cluster 3",
            ] {
                assert!(home.contains(expected), "overview is missing {expected}");
            }
            let queue = get("/?tab=review").await;
            assert!(queue.contains("Cluster 2"));
            assert!(!queue.contains("Cluster 0") && !queue.contains("Cluster 3"));
            let merged = get("/items/0").await;
            public(&merged);
            for expected in [
                "Key metrics",
                "Bombcell",
                "UnitRefine",
                "Merge Provenance",
                "data:image/svg+xml",
                "Current replayed-session metrics",
                "rel=\"next\"",
            ] {
                assert!(
                    merged.contains(expected),
                    "merged cluster is missing {expected}"
                );
            }
            let mua = get("/items/2?tab=all&sort=id&dir=desc").await;
            public(&mua);
            for expected in [
                "LLM Adjudication",
                "Review Flags",
                "12.5 spikes/s and clean peak/trough ratio",
                "[path redacted]",
                "rel=\"prev\"",
                "rel=\"next\"",
            ] {
                assert!(mua.contains(expected), "MUA cluster is missing {expected}");
            }
            assert!(mua.contains("/items/3?tab=all"));
            assert!(mua.contains("/items/0?tab=all"));
            let groups = get("/groups").await;
            public(&groups);
            for expected in [
                "/items/0",
                "14",
                "19",
                "Accepted in auto curation",
                "Preset: slay",
                "ISI/ACG supports merge",
            ] {
                assert!(
                    groups.contains(expected),
                    "groups page is missing {expected}"
                );
            }
            for (uri, field) in [
                ("/api/overview", "summary_cards"),
                ("/api/items", "items"),
                ("/api/items/0", "metric_groups"),
                ("/api/items/2", "evidence_sections"),
                ("/api/groups", ""),
            ] {
                let body = get(uri).await;
                public(&body);
                let json: Value = serde_json::from_str(&body).unwrap();
                if field.is_empty() {
                    assert_eq!(json[0]["member_ids"], json!(["14", "19"]));
                } else {
                    assert!(json[field].is_array(), "{uri}: missing {field}");
                }
                if uri == "/api/items/0" {
                    let count: usize = json[field]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|group| group["rows"].as_array().unwrap().len())
                        .sum();
                    assert_eq!(count, QcRow::METRICS.len());
                    let active = json[field]
                        .as_array()
                        .unwrap()
                        .iter()
                        .flat_map(|group| group["rows"].as_array().unwrap())
                        .find(|row| row[0] == "n_active_channels")
                        .unwrap();
                    assert_ne!(active[1], "–", "geometry metrics should populate");
                }
            }
            for (method, uri) in [("POST", "/"), ("PUT", "/items/0"), ("DELETE", "/items/0")] {
                request(&app, method, uri, StatusCode::METHOD_NOT_ALLOWED).await;
            }
        });
    assert_eq!(before, [fs::read(&curation)?, fs::read(&evidence)?]);
    Ok(())
}

#[test]
fn review_http_renders_vetoed_merge_proposal_on_eligible_unmerged_units() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let sidecars = dir.path().join("sorrel_auto");
    fs::create_dir(&sidecars)?;
    let curation = sidecars.join("curation.json");
    fs::write(
        &curation,
        json!({
            "format_version": "2",
            "unit_ids": [14, 19, 27, 31],
            "manual_labels": [
                {"unit_id": 14, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                {"unit_id": 19, "labels": {"quality": ["good"], "tags": ["src:bombcell", "src:llm", "review:merge"]}},
                {"unit_id": 27, "labels": {"quality": ["good"], "tags": ["src:bombcell"]}},
                {"unit_id": 31, "labels": {"quality": ["noise"], "tags": ["redundant", "src:spikeinterface"]}}
            ],
            "merges": [],
            "splits": [],
            "removed": [],
        })
        .to_string(),
    )?;
    let evidence = sidecars.join("evidence.json");
    fs::write(
        &evidence,
        json!({
            "geometry_ok": true,
            "redundant": [31],
            "llm_header": "PRIVATE_HEADER",
            "units": {
                "14": {"members": [14], "bombcell": "good"},
                "19": {"members": [19], "bombcell": "good"},
                "27": {"members": [27], "bombcell": "good"}
            },
            "merges": [
                {"units": [14, 19], "llm_input": "PRIVATE_VETO_PROMPT", "verdict": {"merge": false, "confidence": 0.97, "reasons": ["separate neurons", "PRIVATE_VETO_PROMPT"]}}
            ]
        })
        .to_string(),
    )?;

    use sorrel_io::HasGeometry;
    let mut session = Session::in_memory(build_demo_sandbox());
    let doc = sorrel_io::curation_json::read_curation(&curation)?;
    let commands = import_commands(&session, &doc, |c| session.label(c).unwrap().as_str())?;
    session.dispatch(CurationCommand::batch(commands).unwrap())?;
    let adapter = build_review_adapter(
        &session,
        Some(session.provider.channel_positions()),
        crate::phy_label_str,
        Some(dir.path()),
    );
    let overview = adapter.overview()?;
    assert_eq!(overview.advisories[0].title, "Evidence matched");
    let app = nexus_review::router(Arc::new(adapter));
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            for uri in ["/items/0", "/api/items/0", "/items/1", "/api/items/1"] {
                let body = request(&app, "GET", uri, StatusCode::OK).await;
                assert!(
                    body.contains("Merge Proposals") && body.contains("separate neurons"),
                    "{uri}: vetoed merge proposal and reason should render on eligible unmerged unit"
                );
                assert!(
                    !body.contains("PRIVATE_"),
                    "{uri}: leaked private prompt text"
                );
            }
        });
    Ok(())
}

#[test]
fn cli_snapshot_replays_phy_without_writing() -> anyhow::Result<()> {
    use crate::{with_session, OpenArgs};
    use sorrel_io::kilosort::REWRITE_PENDING;

    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../release/fixtures/tiny-phy");
    let dir = tempfile::tempdir()?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        fs::copy(entry.path(), dir.path().join(entry.file_name()))?;
    }
    let list_files = || -> anyhow::Result<BTreeMap<_, _>> {
        let mut files = BTreeMap::new();
        let mut dirs = vec![dir.path().to_path_buf()];
        while let Some(path) = dirs.pop() {
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    dirs.push(path.clone());
                    files.insert(path, None);
                } else if path.extension().and_then(|ext| ext.to_str()) == Some("lock") {
                    // Windows mandatory file locks reject reading `sorrel.journal.lock`
                    // while `writer` holds it open; still track its presence.
                    files.insert(path, None);
                } else {
                    files.insert(path.clone(), Some(fs::read(path)?));
                }
            }
        }
        Ok(files)
    };
    let mut open = OpenArgs {
        root: Some(dir.path().into()),
        ..Default::default()
    };
    let snapshot = |open: &OpenArgs| -> anyhow::Result<SnapshotReviewAdapter> {
        let mut adapter = None;
        with_session(
            open,
            ReviewVisitor {
                adapter: &mut adapter,
                root: open.root(),
            },
        )?;
        Ok(adapter.unwrap())
    };
    let original = list_files()?;
    assert_eq!(
        snapshot(&open)?.overview()?.advisories[0].title,
        "Evidence missing"
    );
    assert_eq!(original, list_files()?);
    open.discard_journal = true;
    assert!(matches!(snapshot(&open), Err(e) if e.to_string().contains("--discard-journal")));
    open.discard_journal = false;
    assert_eq!(original, list_files()?);

    let mut writer = sorrel_data::open_phy(dir.path(), Default::default(), &Default::default())?;
    sorrel_data::seed_phy(&mut writer)?;
    writer.dispatch(CurationCommand::Relabel {
        cluster: ClusterId(0),
        op: sorrel_data::PhyLabelOp::SetNoise,
    })?;
    let after_write = list_files()?;
    let detail = snapshot(&open)?
        .item_detail("0", &ItemQuery::default())?
        .unwrap();
    assert_eq!(detail.status.label, "noise");
    assert_eq!(after_write, list_files()?);
    drop(writer);

    fs::write(
        dir.path().join(REWRITE_PENDING),
        "tmp\tspike_clusters.npy\n",
    )?;
    let before_pending = list_files()?;
    assert!(matches!(snapshot(&open), Err(e) if e.to_string().contains("rewrite is pending")));
    assert_eq!(before_pending, list_files()?);
    Ok(())
}

#[test]
fn stale_freshness_note_is_scoped_per_cluster() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let sidecar = dir.path().join("sorrel_auto");
    fs::create_dir_all(&sidecar)?;
    let curation = sidecar.join("curation.json");
    fs::write(
        &curation,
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
        })
        .to_string(),
    )?;
    fs::write(
        sidecar.join("evidence.json"),
        json!({
            "units": {
                "14": {"members": [14], "bombcell": "good"},
                "19": {"members": [19], "bombcell": "good"},
                "27": {"members": [27], "bombcell": "good"},
                "31": {"members": [31], "bombcell": "good"}
            }
        })
        .to_string(),
    )?;
    let mut session = Session::in_memory(build_demo_sandbox());
    let doc = sorrel_io::curation_json::read_curation(&curation)?;
    let cmds = import_commands(&session, &doc, |c| session.label(c).unwrap().as_str())?;
    session.dispatch(CurationCommand::batch(cmds).unwrap())?;
    // Mutate only cluster 0 after auto.
    session.dispatch(CurationCommand::Relabel {
        cluster: ClusterId(0),
        op: sorrel_data::PhyLabelOp::SetNoise,
    })?;
    let adapter = build_review_adapter(&session, None, crate::phy_label_str, Some(dir.path()));
    let c0 = adapter.item_detail("0", &ItemQuery::default())?.unwrap();
    let c1 = adapter.item_detail("1", &ItemQuery::default())?.unwrap();
    let note0 = c0.evidence_sections[0].note.as_deref().unwrap();
    let note1 = c1.evidence_sections[0].note.as_deref().unwrap();
    assert!(
        note0.contains("Cluster 0"),
        "cluster 0 note should cite Cluster 0: {note0}"
    );
    assert!(
        !note1.contains("Cluster 0"),
        "cluster 1 note should not dump Cluster 0 reasons: {note1}"
    );
    Ok(())
}

#[test]
fn browser_url_maps_unspecified_bind_to_loopback() -> anyhow::Result<()> {
    assert_eq!(
        browser_url("0.0.0.0:8080".parse()?),
        "http://127.0.0.1:8080"
    );
    assert_eq!(browser_url("[::]:8080".parse()?), "http://[::1]:8080");
    assert_eq!(
        browser_url("127.0.0.1:4123".parse()?),
        "http://127.0.0.1:4123"
    );
    assert_eq!(
        browser_url("192.0.2.10:9000".parse()?),
        "http://192.0.2.10:9000"
    );
    Ok(())
}
