#[path = "../../sorrel-io/tests/support/janus.rs"]
mod fixture;

use sorrel_data::{open_janus, seed_janus, CurationCommand, DuplicateMode, Session};
use sorrel_io::{ClusterId, DataProvider, GenerativeProvider, JanusBundleProvider, SampleIndex};
use sorrel_render::{
    apply_preproc_cpu, build_janus_trace, extract_snippet, JanusTraceRequest, TracePreproc,
    TraceVertex,
};

fn bundle() -> (tempfile::TempDir, Session<JanusBundleProvider>) {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_bundle(dir.path());
    let provider = JanusBundleProvider::open(dir.path()).unwrap();
    (dir, Session::in_memory(provider))
}

#[test]
fn janus_snippets_require_one_segment_and_settle_hp_only_within_it() {
    let (_dir, session) = bundle();
    let p = &session.provider;
    let t = session.spike_times(ClusterId(0))[2]; // event 301
    assert_eq!(t, SampleIndex(8189));
    // The global trace still includes the first sample of segment 1.
    assert_eq!(p.trace(t, 4).samples.to_f32_centred()[9], -55.25);
    let off = TracePreproc::Off;
    assert!(extract_snippet(p, t, 20, 20, off, &[]).is_none());
    assert!(extract_snippet(p, t, 20, 3, off, &[]).is_none());
    let end = extract_snippet(p, t, 20, 2, off, &[]).unwrap();
    assert_eq!(end[19 * 3], -15.25);
    assert_eq!(end.len(), 23 * 3);

    let hp = TracePreproc::Hp(300.0);
    assert!(extract_snippet(p, SampleIndex(8192), 1, 20, hp, &[]).is_none());
    // Only three settling samples exist before this otherwise complete window.
    let mut expected = p.trace(SampleIndex(8192), 44).samples.to_f32_centred();
    apply_preproc_cpu(&mut expected, 3, hp, p.sample_rate(), &[]);
    let filtered = extract_snippet(p, SampleIndex(8215), 20, 20, hp, &[]).unwrap();
    assert_eq!(filtered, &expected[3 * 3..]);
}

fn request(start: u64, len: u32) -> JanusTraceRequest<'static> {
    JanusTraceRequest {
        start: SampleIndex(start),
        len,
        target_points: len as usize,
        cmr: false,
        shanks: &[],
        gpu: None,
        preview: None,
        model: true,
        residual: true,
        footprints: true,
    }
}

fn check_strips(layer: &[TraceVertex], ticks: std::ops::Range<usize>) {
    assert_eq!(layer.len(), 3 * ticks.len());
    for (ch, strip) in layer.chunks_exact(ticks.len()).enumerate() {
        for (v, t) in strip.iter().zip(ticks.clone()) {
            assert_eq!(v.channel, ch as u32);
            assert_eq!(v.pos[0], t as f32);
        }
    }
}

#[test]
fn spike_band_preview_replaces_only_the_selected_events_including_the_halo() {
    let (_dir, session) = bundle();
    let req = request(1020, 9);
    let tile = build_janus_trace(&session, req).unwrap();
    for layer in [&tile.signal, &tile.model, &tile.residual] {
        check_strips(layer, 0..9);
    }
    let center = 2 * 9 + 4;
    assert_eq!(tile.signal[center].pos, [4., -42.25]);
    assert_eq!(tile.model[center].pos, [4., -41.921875]);
    assert_eq!(tile.residual[center].pos, [4., -0.328125]);
    assert_eq!(tile.footprints.len(), 2);
    assert_eq!(tile.footprints[0].0, ClusterId(0));
    assert_eq!(tile.footprints[1].0, ClusterId(1));

    let mut alt = session
        .provider
        .component(0)
        .unwrap()
        .alternatives
        .remove(1);
    let preview = build_janus_trace(
        &session,
        JanusTraceRequest {
            preview: Some(&alt),
            ..req
        },
    )
    .unwrap();
    assert_eq!(preview.model[center].pos, [4., 1175. / 256.]);
    assert_eq!(preview.residual[center].pos, [4., -42.25 - 1175. / 256.]);
    assert!(preview.residual_energy > tile.residual_energy);
    assert_eq!(preview.footprints.len(), 1);
    assert_eq!(preview.footprints[0].0, ClusterId(0));
    assert_eq!(
        preview.footprints[0].1[center].pos,
        preview.model[center].pos
    );

    // No event centers in either window. Only the fractional spline halo contributes.
    let left = build_janus_trace(
        &session,
        JanusTraceRequest {
            preview: Some(&alt),
            ..request(1020, 1)
        },
    )
    .unwrap();
    assert_eq!(left.model[0].pos, [0., 5. / 256.]);
    assert_eq!(left.footprints[0].1[0].pos, left.model[0].pos);
    let right = build_janus_trace(&session, request(1028, 1)).unwrap();
    assert_eq!(right.model[2].pos, [0., 3. / 128.]);
    assert_eq!(right.footprints[1].1[2].pos, right.model[2].pos);

    alt.events.clear();
    alt.replayable = false;
    let result = build_janus_trace(
        &session,
        JanusTraceRequest {
            preview: Some(&alt),
            ..req
        },
    );
    assert!(
        result.is_err(),
        "score-only alternative rendered as silence"
    );
}

#[test]
fn segment_boundary_clips_footprints_and_keeps_neighbors_and_unit_colors() {
    let (_dir, session) = bundle();
    let req = request(4096, 4102);
    let tile = build_janus_trace(&session, req).unwrap();
    check_strips(&tile.signal, 0..4102);
    assert_eq!(tile.signal[4095].pos, [4095., 2.]);
    assert_eq!(tile.signal[4096].pos, [4096., -55.25]);
    check_strips(&tile.model, 0..4102);
    assert_eq!(tile.footprints.len(), 4);
    let expected = [(0, 0..5), (0, 4089..4096), (1, 4091..4096), (0, 4096..4101)];
    for ((id, strip), (unit, ticks)) in tile.footprints.iter().zip(expected) {
        assert_eq!(*id, ClusterId(unit));
        check_strips(strip, ticks);
    }

    // Keep unit B only in the truncated pair at the end of segment 0.
    let mut alt = session
        .provider
        .component(1)
        .unwrap()
        .alternatives
        .remove(0);
    alt.events.remove(0);
    let preview = build_janus_trace(
        &session,
        JanusTraceRequest {
            preview: Some(&alt),
            ..req
        },
    )
    .unwrap();
    assert_eq!(preview.footprints.len(), 3);
    assert_eq!(preview.footprints[0].0, ClusterId(0));
    assert_eq!(preview.footprints[1].0, ClusterId(1));
    assert_eq!(preview.footprints[2].0, ClusterId(0));
    check_strips(&preview.footprints[0].1, 0..5);
    check_strips(&preview.footprints[1].1, 4091..4096);
    check_strips(&preview.footprints[2].1, 4096..4101);
    for ch in 0..3 {
        let idx = ch * 4102;
        for t in 0..5 {
            assert_eq!(preview.model[idx + t].pos, tile.model[idx + t].pos);
            assert_eq!(
                preview.model[idx + 4091 + t].pos,
                tile.footprints[2].1[ch * 5 + t].pos
            );
        }
        for t in 4096..4102 {
            assert_eq!(preview.model[idx + t].pos, tile.model[idx + t].pos);
        }
    }
    assert_ne!(preview.model[4095].pos, tile.model[4095].pos);
    // Segment 1 starts with version A.1, with no tail from segment 0.
    assert_eq!(tile.model[4096].pos[1], -28_227. / 512.);

    // On the two-channel shank the two residuals are ±half the difference.
    // The singleton shank contributes zero, even across the segment seam.
    let expected_energy: f64 = (0..4102)
        .map(|t| {
            let a = preview.residual[t].pos[1];
            let b = preview.residual[4102 + t].pos[1];
            0.5 * f64::from(a - b).powi(2)
        })
        .sum();
    let hidden = build_janus_trace(
        &session,
        JanusTraceRequest {
            cmr: true,
            preview: Some(&alt),
            target_points: 17,
            model: false,
            residual: false,
            footprints: false,
            ..req
        },
    )
    .unwrap();
    assert_eq!(hidden.residual_energy, expected_energy);

    // The retained neighbor follows its spike row, the preview its fitted unit.
    let mut assignments = session.spike_clusters_global().to_vec();
    assignments[2] = ClusterId(7);
    assignments[4] = ClusterId(8);
    let mut colors = Vec::new();
    session
        .provider
        .visit_footprints(0, 4096..8192, &assignments, None, Some(&alt), &mut |fp| {
            colors.push((fp.spike_row, fp.cluster));
        })
        .unwrap();
    assert_eq!(colors, [(Some(2), ClusterId(7)), (None, ClusterId(1))]);
}

#[test]
fn hidden_layers_and_lttb_do_not_change_full_window_energy() {
    let (_dir, session) = bundle();
    let req = JanusTraceRequest {
        model: false,
        residual: false,
        footprints: false,
        target_points: 17,
        ..request(0, 18_432)
    };
    let tile = build_janus_trace(&session, req).unwrap();
    assert!(tile.model.is_empty() && tile.residual.is_empty() && tile.footprints.is_empty());
    assert_eq!(tile.signal.len(), 3 * 17);
    for (ch, strip) in tile.signal.as_chunks::<17>().0.iter().enumerate() {
        assert!(strip.iter().all(|v| v.channel == ch as u32));
        assert_eq!(strip[0].pos[0], 0.);
        assert_eq!(strip[16].pos[0], 18_431.);
    }
    let expected = (1_615_089_141. + 2_028_170_597.) / 1_048_576.;
    assert!((tile.residual_energy - expected).abs() < 1e-8);

    let tail = build_janus_trace(&session, request(18_430, 10)).unwrap();
    check_strips(&tail.signal, 0..2);
    check_strips(&tail.residual, 0..2);
    for req in [request(1024, 0), request(u64::MAX, 10)] {
        let empty = build_janus_trace(&session, req).unwrap();
        assert!(empty.signal.is_empty());
        assert_eq!(empty.residual_energy, 0.);
    }
}

#[test]
fn cmr_uses_full_shanks_and_references_the_sum_not_the_footprints() {
    let (_dir, session) = bundle();
    let req = JanusTraceRequest {
        cmr: true,
        ..request(1024, 1)
    };
    let grouped = build_janus_trace(&session, req).unwrap();
    // Manifest groups are [left, left, right], so channel 2 is a singleton.
    for layer in [&grouped.signal, &grouped.model, &grouped.residual] {
        assert_eq!(layer[0].pos[1], -layer[1].pos[1]);
        assert_eq!(layer[2].pos[1], 0.);
    }
    assert_eq!(grouped.signal[0].pos[1], -12.625);
    let req = JanusTraceRequest {
        shanks: &[7, 7, 7],
        ..req
    };
    let tile = build_janus_trace(&session, req).unwrap();
    assert_eq!(tile.signal[0].pos[1], -16.375);
    assert_eq!(tile.model[2].pos[1], 0.);
    assert_ne!(
        tile.model[2].pos[1],
        tile.footprints[0].1[2].pos[1] + tile.footprints[1].1[2].pos[1]
    );
    let mut expected = 0.;
    for ch in 0..3 {
        let r = tile.signal[ch].pos[1] - tile.model[ch].pos[1];
        assert_eq!(tile.residual[ch].pos[1], r);
        expected += f64::from(r).powi(2);
    }
    assert_eq!(tile.residual_energy, expected);
    let hidden = build_janus_trace(
        &session,
        JanusTraceRequest {
            model: false,
            footprints: false,
            ..req
        },
    )
    .unwrap();
    assert!(hidden.model.is_empty() && hidden.footprints.is_empty());
    assert_eq!(hidden.residual_energy, expected);
    assert_eq!(hidden.residual[0].pos, tile.residual[0].pos);
}

#[test]
fn committed_alternative_becomes_the_live_model_including_halo_and_undo() {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_bundle(dir.path());
    let mut session = open_janus(dir.path()).unwrap();
    seed_janus(&mut session).unwrap();
    let req = request(1020, 9);
    let before = build_janus_trace(&session, req).unwrap();
    let alt = session
        .provider
        .component(0)
        .unwrap()
        .alternatives
        .remove(1);
    let expected = build_janus_trace(
        &session,
        JanusTraceRequest {
            preview: Some(&alt),
            ..req
        },
    )
    .unwrap();
    let assert_live = |s: &Session<JanusBundleProvider>, reference: &sorrel_render::JanusTrace| {
        let live = build_janus_trace(s, req).unwrap();
        assert_eq!(live.residual_energy, reference.residual_energy);
        for (layer, expected) in [
            (&live.model, &reference.model),
            (&live.residual, &reference.residual),
            (&live.signal, &before.signal),
        ] {
            assert!(layer
                .iter()
                .map(|v| v.pos)
                .eq(expected.iter().map(|v| v.pos)));
        }
        assert_eq!(live.footprints.len(), reference.footprints.len());
        // No visible centers; the old right-hand spline tail must disappear.
        let tail = build_janus_trace(s, request(1028, 1)).unwrap();
        assert_eq!(tail.model[2].pos[1], reference.model[26].pos[1]);
        assert_eq!(tail.residual[2].pos[1], reference.residual[26].pos[1]);
    };
    let select = CurationCommand::SelectAlternative {
        component_id: 0,
        alt_idx: alt.alt_idx as usize,
    };
    session.dispatch(select).unwrap();
    assert_live(&session, &expected);
    assert_eq!(session.provider.event_for_spike(0).unwrap().event_id, 1001);
    session.dispatch(CurationCommand::Undo).unwrap();
    assert_live(&session, &before);
    assert_eq!(session.provider.event_for_spike(0).unwrap().event_id, 102);
    session.dispatch(CurationCommand::Redo).unwrap();
    assert_live(&session, &expected);
}

#[test]
fn refit_preview_uses_dense_split_cluster_for_footprint_colour() {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_bundle(dir.path());
    let mut session = open_janus(dir.path()).unwrap();
    let mut alt = session
        .provider
        .component(0)
        .unwrap()
        .alternatives
        .remove(1);
    alt.events[0].unit_idx = 70;
    let req = request(1020, 9);
    let preview = JanusTraceRequest {
        preview: Some(&alt),
        ..req
    };
    let unseeded = build_janus_trace(&session, preview).unwrap();
    assert_eq!(unseeded.footprints[0].0, ClusterId(70));

    seed_janus(&mut session).unwrap();
    session
        .dispatch(CurationCommand::SplitUnit {
            source_unit_idx: 0,
            event_ids: vec![102],
            new_unit_idx: 70,
        })
        .unwrap();
    let active = build_janus_trace(&session, req).unwrap();
    assert_eq!(active.footprints[0].0, ClusterId(2));
    let trial = build_janus_trace(&session, preview).unwrap();
    assert_eq!(trial.footprints[0].0, active.footprints[0].0);
}

#[test]
fn resolved_pair_keeps_sparse_assignment_and_adjacent_segment_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_bundle(dir.path());
    let mut session = open_janus(dir.path()).unwrap();
    seed_janus(&mut session).unwrap();
    session
        .dispatch(CurationCommand::SplitUnit {
            source_unit_idx: 1,
            event_ids: vec![302],
            new_unit_idx: 900_001,
        })
        .unwrap();
    let req = request(8185, 12);
    let before = build_janus_trace(&session, req).unwrap();
    session
        .dispatch(CurationCommand::ResolveDuplicate {
            component_id: 1,
            keep_event_ids: vec![302],
            drop_event_ids: vec![301],
            mode: DuplicateMode::SingleUnit,
        })
        .unwrap();
    let live = build_janus_trace(&session, req).unwrap();
    assert_eq!(live.footprints.len(), 2);
    assert_eq!(
        live.footprints[0].0,
        session.janus_cluster(900_001).unwrap()
    );
    assert_eq!(live.footprints[1].0, ClusterId(0));
    assert_ne!(live.residual_energy, before.residual_energy);
    for ch in 0..3 {
        let start = ch * 12;
        // Segment zero ends just after the retained event's center.
        for tick in 0..7 {
            let expected = if tick < 2 {
                0.
            } else {
                before.footprints[1].1[ch * 5 + tick - 2].pos[1]
            };
            assert_eq!(live.model[start + tick].pos[1], expected);
        }
        for i in start + 7..start + 12 {
            assert_eq!(live.model[i].pos, before.model[i].pos);
            assert_eq!(live.residual[i].pos, before.residual[i].pos);
        }
    }
    session.dispatch(CurationCommand::Undo).unwrap();
    let restored = build_janus_trace(&session, req).unwrap();
    assert_eq!(restored.residual_energy, before.residual_energy);
    assert_eq!(restored.footprints.len(), 3);
}
