#![cfg(feature = "native")]

use anyhow::Result;
use sorrel_data::proposals::{self, Action, Outcome, Proposal, Source};
use sorrel_data::synthetic::{build_ground_truth, build_ground_truth_with_burst, InMemoryProvider};
use sorrel_data::telemetry::{AuditTrail, CurationAuditCard, DEFAULT_IDLE_CAP_MS};
use sorrel_data::{Actor, CurationCommand as Cmd, Journal, Method, PhyLabelOp, Record, Session};
use sorrel_io::{ClusterId as C, DataProvider};

type TestSession = Session<InMemoryProvider>;

fn card(s: &TestSession) -> Result<CurationAuditCard> {
    CurationAuditCard::from_session(s, DEFAULT_IDLE_CAP_MS)
}

fn label(c: u32) -> Cmd {
    Cmd::Relabel {
        cluster: C(c),
        op: PhyLabelOp::SetGood,
    }
}

fn node(id: u64, parent: Option<u64>, actor: Actor, ts_ms: u64, cmd: Cmd) -> Record {
    Record::Node {
        id,
        parent,
        actor,
        ts_ms,
        cmd,
    }
}

fn replay(records: &[Record]) -> Result<TestSession> {
    let mut journal = Journal::in_memory(123, 4);
    for r in records {
        journal.append(r)?;
    }
    let mut s = Session::new(build_ground_truth(), journal);
    s.replay_journal()?;
    Ok(s)
}

#[test]
fn empty_journal_preserves_baseline_and_exposure() -> Result<()> {
    let s = replay(&[])?;
    let a = card(&s)?;
    a.validate()?;
    assert_eq!(a.telemetry.node_count, 0);
    assert_eq!(a.telemetry.branch_count, 0);
    assert_eq!(a.telemetry.head_hash, "000000000000007b");
    assert_eq!(a.telemetry.active_path.active_ms, 0);
    assert_eq!(a.telemetry.propose_only.acceptance_precision, None);
    assert_eq!(a.telemetry.propose_only.human_override_rate, None);
    assert_eq!(a.dataset.initial_root_units, 4);
    assert_eq!(a.dataset.final_units_by_label.unsorted, 4);
    assert_eq!(a.dataset.duration_seconds, 30.0);
    assert_eq!(a.dataset.duration_samples, 900_000);
    assert_eq!(a.dataset.channel_count, 1);
    assert_eq!(a.lineage.final_units_by_origin["Auto[synthetic]"], 4);
    assert_eq!(a.lineage.parent_depth["p95"], Some(0));
    let json: serde_json::Value = serde_json::from_str(&a.pretty_json()?)?;
    assert_eq!(json["schema"], "sorrel.curation_audit/v1");
    assert_eq!(
        json["software"]["sorrel_version"],
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(
        json["telemetry"]["active_path"]["sensitivity_ms"]["180000"],
        0
    );
    assert_eq!(json["dataset"]["spike_conservation"], true);
    Ok(())
}

#[test]
fn linear_manual_idle_curve_cap_boundary_and_clock_skew() -> Result<()> {
    let times = [1_000, 181_000, 180_000, 7_380_000, 7_380_001];
    let records = times
        .into_iter()
        .enumerate()
        .map(|(i, ts)| {
            node(
                i as u64,
                (i as u64).checked_sub(1),
                Actor::Human,
                ts,
                label((i % 2) as u32),
            )
        })
        .collect::<Vec<_>>();
    let s = replay(&records)?;
    let a = card(&s)?;
    let t = &a.telemetry.active_path;
    assert_eq!(t.active_ms, 360_001);
    assert_eq!(t.clock_skew_events, 1);
    assert_eq!(t.uncapped_ms, 7_380_001);
    assert_eq!(
        t.sensitivity_ms.values().copied().collect::<Vec<_>>(),
        [60_001, 120_001, 240_001, 360_001, 480_001, 780_001]
    );
    let human = &a.telemetry.actors["Manual"];
    assert_eq!(human.active_path.commands["Label"], 5);
    assert_eq!(human.survival_rate, 1.0);
    assert_eq!(human.active_seconds_per_curated_root, Some(180.0005));
    assert_eq!(a.dataset.final_units_by_label.good, 2);
    assert_eq!(
        CurationAuditCard::from_session(&s, 0)?
            .telemetry
            .full_dag
            .active_ms,
        0
    );
    assert_eq!(
        CurationAuditCard::from_session(&s, 1)?
            .telemetry
            .active_path
            .active_ms,
        3
    );
    Ok(())
}

#[test]
fn redo_and_checkout_follow_parents_not_the_latest_node() -> Result<()> {
    let mut s = replay(&[
        node(0, None, Actor::Human, 100, label(0)),
        node(
            1,
            Some(0),
            Actor::Agent {
                client: "lab".into(),
            },
            500,
            label(1),
        ),
        Record::Head { node: Some(0) },
        node(
            2,
            Some(0),
            Actor::Remote {
                peer: "guest".into(),
            },
            300,
            label(2),
        ),
        Record::Head { node: Some(0) },
        Record::Head { node: Some(1) },
    ])?;
    let a = card(&s)?;
    a.validate()?;
    let t = &a.telemetry;
    assert_eq!((t.branch_count, t.head_moves, t.node_count), (2, 3, 3));
    assert_eq!(t.head_hash, format!("{:016x}", s.node_key(1).unwrap()));
    assert_eq!(
        (t.active_path.node_count, t.active_path.active_ms),
        (2, 400)
    );
    assert_eq!(
        (
            t.active_path.clock_skew_events,
            t.full_dag.clock_skew_events
        ),
        (0, 1)
    );
    assert_eq!(t.actors["Remote:guest"].survival_rate, 0.0);
    assert_eq!(t.actors["LLM:lab"].survival_rate, 1.0);
    assert_eq!(
        t.propose_only.accepted_proposals, 0,
        "direct agent edit is not a GUI decision"
    );
    s.dispatch(Cmd::Undo)?;
    s.dispatch(Cmd::Redo)?;
    assert_eq!(card(&s)?.telemetry.head_hash, t.head_hash);
    s.checkout(None)?;
    let root = card(&s)?;
    assert_eq!(root.telemetry.active_path.node_count, 0);
    assert_eq!(root.telemetry.full_dag.node_count, 3);
    assert_eq!(root.dataset.final_units_by_label.good, 0);
    Ok(())
}

fn proposal(action: Action) -> Proposal {
    let mut p = Proposal::new(Source::Agent, action, 0.9, vec![], serde_json::Value::Null);
    p.proposer = Some("lab_1&2%|".into());
    p
}

fn decide(s: &mut TestSession, p: &Proposal, accept: bool) -> Result<()> {
    let cmds = if accept {
        p.to_commands(s)
    } else {
        p.reject_commands(s)
    };
    s.dispatch(s.with_human_review(Cmd::batch(cmds).unwrap()))
}

#[test]
fn propose_only_accept_modify_reject_and_revert() -> Result<()> {
    let mut s = Session::in_memory(build_ground_truth());
    let split = |c| {
        proposal(Action::Split {
            cluster: C(c),
            spike_idx: vec![0, 2],
        })
    };
    decide(&mut s, &split(0), true)?;
    s.dispatch(label(4))?;
    s.dispatch(label(4))?;
    decide(
        &mut s,
        &proposal(Action::Merge {
            clusters: vec![C(1), C(2)],
        }),
        false,
    )?;
    decide(&mut s, &split(1), false)?;
    s.dispatch(s.with_human_review(label(1)))?;
    decide(&mut s, &split(3), true)?;
    s.dispatch(Cmd::Undo)?;
    let a = card(&s)?;
    let m = &a.telemetry.propose_only;
    assert_eq!(
        (m.accepted_proposals, m.active_accepts, m.branch_reverts),
        (2, 1, 1)
    );
    assert_eq!(m.modified_after_accept_units, 1);
    assert_eq!(
        m.explicit_rejections, 2,
        "reciprocal tags and carried tags are not new votes"
    );
    assert_eq!(m.acceptance_precision, Some(0.5));
    assert_eq!(m.human_override_rate, Some(1.0));
    assert_eq!(a.lineage.final_units_by_origin["Sorrel[LLM:lab_1&2%|]"], 1);
    assert!(a.markdown().contains(r"lab\_1&2%\|"));
    assert!(a.latex().contains(r"lab\_1\&2\%"));
    assert!(a.latex().ends_with("\\end{tabular}\n"));
    assert_eq!(a.pretty_json()?, card(&s)?.pretty_json()?);
    s.dispatch(Cmd::Redo)?;
    assert_eq!(
        card(&s)?.telemetry.propose_only.human_override_rate,
        Some(0.5)
    );
    Ok(())
}

#[test]
fn proposal_log_covers_unjournaled_decisions_without_double_counting() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut s = Session::in_memory(build_ground_truth());
    for outcome in [
        Outcome::Accepted,
        Outcome::Rejected,
        Outcome::Superseded,
        Outcome::Pending,
    ] {
        let p = proposal(Action::Relabel {
            cluster: C(2),
            label: "good".into(),
        });
        proposals::append(dir.path(), &p)?;
        proposals::record_outcome(dir.path(), p.id, outcome)?;
        if outcome == Outcome::Accepted {
            decide(&mut s, &p, true)?;
        }
    }
    let a = CurationAuditCard::from_trail(
        &s,
        AuditTrail::read(s.journal(), None)?,
        10,
        Some(dir.path()),
    )?;
    let m = a.telemetry.propose_only;
    assert_eq!(
        (
            m.accepted_proposals,
            m.explicit_rejections,
            m.superseded,
            m.pending
        ),
        (1, 1, 1, 1)
    );
    assert_eq!(m.active_accepts, 1);
    assert_eq!(m.acceptance_precision, Some(0.5));
    Ok(())
}

#[test]
fn rehome_batches_partition_every_global_spike_and_track_real_child_ids() -> Result<()> {
    let mut s = Session::in_memory(build_ground_truth());
    let initial: usize = (0..4).map(|c| s.provider.spike_times(C(c)).len()).sum();
    for (i, source, target) in [(0, 0, 1), (1, 1, 2), (2, 2, 2)] {
        let batch = Cmd::batch(vec![
            Cmd::Split {
                cluster: C(source),
                spike_idx: vec![0, 2, 3],
                new_cluster: C(u32::MAX),
                by: Method::Algo("rehome".into()),
            },
            Cmd::Merge {
                sources: vec![C(4 + i)],
                target: C(target),
            },
        ])
        .unwrap();
        s.dispatch_as(
            Actor::Algo {
                name: "rehome".into(),
            },
            batch,
        )?;
    }
    let a = card(&s)?;
    a.validate()?;
    assert_eq!(
        (a.dataset.initial_spikes, a.dataset.final_spikes),
        (initial, initial)
    );
    assert_eq!(a.dataset.final_units, 4);
    assert_eq!(a.lineage.parent_depth["p95"], Some(6));
    let stats = &a.telemetry.actors["Algo:rehome"];
    assert_eq!(stats.active_path.edits, 3);
    assert_eq!(stats.curated_root_units, 3);
    for op in ["Split", "Merge", "Batch"] {
        assert_eq!(stats.active_path.commands[op], 3);
    }
    s.dispatch(Cmd::Undo)?;
    assert_eq!(card(&s)?.lineage.parent_depth["max"], Some(4));
    Ok(())
}

#[test]
fn inconsistent_spike_population_and_broken_dead_branch_fail_closed() -> Result<()> {
    let mut s = replay(&[])?;
    s.provider = build_ground_truth_with_burst();
    let a = card(&s)?;
    assert!(!a.dataset.spike_conservation);
    assert!(a.validate().is_err());
    let broken = replay(&[
        node(0, None, Actor::Human, 100, label(0)),
        node(1, None, Actor::Human, 200, label(1)),
        Record::Head { node: Some(0) },
    ])?;
    assert!(card(&broken)
        .unwrap_err()
        .to_string()
        .contains("broken journal chain"));
    Ok(())
}

#[test]
fn recomputes_keys_even_for_a_changed_abandoned_record() -> Result<()> {
    let mut s = replay(&[
        node(0, None, Actor::Human, 10, label(0)),
        Record::Head { node: None },
    ])?;
    let other = replay(&[
        node(0, None, Actor::Human, 11, label(0)),
        Record::Head { node: None },
    ])?;
    let trail = AuditTrail::read(other.journal(), None)?;
    assert_eq!(s.version(), other.version());
    let a = CurationAuditCard::from_trail(&s, trail, DEFAULT_IDLE_CAP_MS, None)?;
    assert!(!a.telemetry.chain_valid);
    assert!(a.validate().is_err());
    s.dispatch(Cmd::Redo)?;
    card(&s)?.validate()
}
