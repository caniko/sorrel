"""Comprehensive synthetic round-trip tests for the Sorrel co-author study kit."""

from __future__ import annotations

import json
import math
import random
import struct
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from bench.coauthor_study import SCHEMA_VERSION
from bench.coauthor_study._io import (
    compute_active_timing,
    contains_pii_or_path,
    msgpack_decode,
    msgpack_encode,
    parse_phy_log,
    read_npy_flat,
    read_npy_nested,
    read_proposals_jsonl,
    read_sorrel_journal,
    summarize_sorrel_journal,
    write_cluster_group_tsv,
    write_npy,
    write_sorrel_journal_v3,
)
from bench.coauthor_study._metrics import (
    classify_root_units,
    compute_hierarchical_cluster_bootstrap_kappa,
    compute_label_kappa,
    compute_spike_agreement,
    linear_sum_assignment_max,
)
from bench.coauthor_study.adjudicate_discordances import (
    find_blinding_leaks,
    generate_adjudication_packet,
)
from bench.coauthor_study.bio_impact import run_bio_impact_analysis
from bench.coauthor_study.extract_retrospective import run_retrospective_pipeline
from bench.coauthor_study.package_publication_bundle import (
    REQUIRED_SUMMARY_FIELDS,
    package_publication_bundle,
    validate_coauthor_summary,
)
from bench.coauthor_study.prepare_crossover import (
    CROSSOVER_ARMS,
    generate_latin_square_schedule,
    prepare_crossover_study,
    score_crossover_study,
)
from bench.coauthor_study.score_adjudication import score_adjudication
from bench.coauthor_study.ux_survey import (
    build_blank_template,
    compute_nasa_tlx,
    compute_sus_score,
    score_ux_survey,
)


# ---------------------------------------------------------------------------
# Synthetic Neurophysiology Fixture Builder
# ---------------------------------------------------------------------------

def _build_synthetic_session(
    base_dir: Path,
    session_name: str,
    seed: int = 101,
    include_events: bool = True,
) -> Dict[str, Any]:
    """Build a realistic synthetic session with pristine sort, phy2 curation,
    Sorrel curation (with v3 journal + proposals.jsonl), and cached sorrel_auto.

    Root clusters:
      0: clean_sua (presynaptic partner for monosynaptic connection 0 -> 5)
      1 & 2: over_split_drift_pair (same waveform on ch 2, first-half vs second-half)
      3: under_split_multi_neuron (two independent overlapping spike trains -> high ISI/RP)
      4: duplicate_artifact (many <0.5 ms duplicate spikes)
      5: clean_sua (postsynaptic partner driven by unit 0 at +2.5 ms lag)
    """
    rng = random.Random(seed)
    base_dir.mkdir(parents=True, exist_ok=True)
    sr = 30000.0
    duration_s = 60.0
    total_samples = int(duration_s * sr)

    pristine_dir = base_dir / f"{session_name}_pristine"
    phy2_dir = base_dir / f"{session_name}_raw_phy2_dir"
    sorrel_dir = base_dir / f"{session_name}_raw_sorrel_dir"
    auto_json_path = base_dir / f"{session_name}_sorrel_auto.json"

    spikes: List[Tuple[int, int, int, float]] = []  # (time, root_cluster, template_id, amp)

    # Root 0: clean SUA (~8 Hz, refractory >= 3 ms)
    t = 1500
    u0_times: List[int] = []
    while t < total_samples - 3000:
        u0_times.append(t)
        spikes.append((t, 0, 0, rng.gauss(1.0, 0.05)))
        t += rng.randint(2400, 5000)

    # Root 1 (first half) & Root 2 (second half): over-split drift pair on same waveform
    t = 1200
    while t < total_samples // 2 - 2000:
        spikes.append((t, 1, 1, rng.gauss(1.1, 0.06)))
        t += rng.randint(2500, 5500)
    t = total_samples // 2 + 2000
    while t < total_samples - 2000:
        spikes.append((t, 2, 1, rng.gauss(0.95, 0.06)))
        t += rng.randint(2500, 5500)

    # Root 3: under-split multi-neuron (2 merged independent neurons -> high RP violations)
    # Track sub-neuron A (amp ~1.5) vs sub-neuron B (amp ~0.7) for realistic split
    t = 1000
    while t < total_samples - 2000:
        spikes.append((t, 3, 3, rng.gauss(1.5, 0.05)))
        t += rng.randint(1500, 3500)
    t = 1015
    while t < total_samples - 2000:
        # Inject close-ISI collisions with sub-neuron A
        spikes.append((t, 3, 3, rng.gauss(0.7, 0.05)))
        t += rng.randint(1500, 3500)
    # Add extra 0.9 ms pairs inside root 3 to ensure strong contamination
    for k in range(30):
        base_t = 30000 + k * 40000
        spikes.append((base_t, 3, 3, 1.5))
        spikes.append((base_t + 27, 3, 3, 0.7))  # 0.9 ms lag

    # Root 4: duplicate artifact (>25% duplicates within <0.5 ms = 15 samples)
    t = 2000
    for _ in range(120):
        spikes.append((t, 4, 4, 0.8))
        spikes.append((t + 6, 4, 4, 0.78))  # 0.2 ms duplicate
        t += rng.randint(8000, 14000)

    # Root 5: clean SUA + monosynaptic response to unit 0 at +2.5 ms (75 samples)
    u5_set: List[int] = []
    for t0 in u0_times[::3]:
        u5_set.append(t0 + 75 + rng.randint(-3, 3))
    t = 4000
    while t < total_samples - 4000:
        if all(abs(t - x) > 120 for x in u5_set):
            u5_set.append(t)
        t += rng.randint(5000, 9000)
    for ts in sorted(u5_set):
        spikes.append((ts, 5, 5, rng.gauss(1.0, 0.05)))

    # Events for PSTH / MI test: 20 trials alternating cond_A (evokes extra spikes in unit 0) & cond_B
    events_path = base_dir / f"{session_name}_events.tsv"
    if include_events:
        ev_lines = ["onset\tcondition"]
        for tr in range(20):
            onset_s = 2.0 + tr * 2.6
            cond = "cond_A" if (tr % 2 == 0) else "cond_B"
            ev_lines.append(f"{onset_s:.3f}\t{cond}")
            if cond == "cond_A":
                # Evoke locked burst at +40..+120 ms in unit 0 (maintaining >=3 ms RP)
                for off_ms in (45, 65, 85, 105):
                    st_ev = int((onset_s + off_ms / 1000.0) * sr)
                    spikes.append((st_ev, 0, 0, 1.02))
        events_path.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")

    spikes.sort(key=lambda x: x[0])
    spike_times = [s[0] for s in spikes]
    root_clusters = [s[1] for s in spikes]
    spike_templates = [s[2] for s in spikes]
    amplitudes = [s[3] for s in spikes]

    # Templates: 6 templates x 20 samples x 6 channels
    n_tpl, n_samp, n_ch = 6, 20, 6
    tpl_flat: List[float] = []
    peak_ch = [0, 2, 2, 3, 4, 5]
    for tid in range(n_tpl):
        pch = peak_ch[tid]
        for s_i in range(n_samp):
            val = -10.0 * math.exp(-((s_i - 8) ** 2) / 4.0) + 3.0 * math.exp(-((s_i - 13) ** 2) / 6.0)
            for ch in range(n_ch):
                if ch == pch:
                    tpl_flat.append(val)
                elif abs(ch - pch) == 1:
                    tpl_flat.append(val * 0.35)
                else:
                    tpl_flat.append(0.0)

    # Channel positions (6 x 2): 25 um pitch
    ch_pos_flat = [0.0, 0.0, 20.0, 25.0, 0.0, 50.0, 20.0, 140.0, 0.0, 240.0, 20.0, 340.0]

    def _write_base(d: Path, clusters: List[int], labels: Dict[int, str]) -> None:
        d.mkdir(parents=True, exist_ok=True)
        write_npy(d / "spike_times.npy", spike_times, dtype="<i8")
        write_npy(d / "spike_clusters.npy", clusters, dtype="<i4")
        write_npy(d / "spike_templates.npy", spike_templates, dtype="<i4")
        write_npy(d / "amplitudes.npy", amplitudes, dtype="<f4")
        write_npy(d / "templates.npy", tpl_flat, dtype="<f4", shape=(n_tpl, n_samp, n_ch))
        write_npy(d / "channel_positions.npy", ch_pos_flat, dtype="<f4", shape=(n_ch, 2))
        (d / "params.py").write_text(
            f"dat_path = '/data/secret_lab/{session_name}.dat'\n"
            f"n_channels_dat = {n_ch}\n"
            f"dtype = 'int16'\n"
            f"offset = 0\n"
            f"sample_rate = {sr}\n"
            f"hp_filtered = True\n",
            encoding="utf-8",
        )
        write_cluster_group_tsv(d / "cluster_group.tsv", labels)

    # Pristine pre-curation directory
    pristine_labels = {0: "good", 1: "mua", 2: "mua", 3: "good", 4: "mua", 5: "good"}
    _write_base(pristine_dir, root_clusters, pristine_labels)

    # phy2 curation: merges 1+2 -> 10 (good), leaves 3 unsplit as 'good' (misses ISI!),
    # labels 4 as 'noise', keeps 0 & 5 as 'good'.
    phy2_clusters = [10 if c in (1, 2) else c for c in root_clusters]
    phy2_labels = {0: "good", 10: "good", 3: "good", 4: "noise", 5: "good"}
    _write_base(phy2_dir, phy2_clusters, phy2_labels)
    (phy2_dir / "phy.log").write_text(
        "\n".join(
            [
                "10:00:00.000 [I] Launching phy template GUI",
                "10:00:05.000 [I] Loading spike_times.npy",
                "10:00:10.000 [I] Select cluster 1",
                "10:00:35.000 [I] Merge clusters [1, 2] -> 10",
                "10:01:05.000 [I] Move clusters [10] to good",
                "10:02:45.000 [I] Move clusters [4] to noise",  # 100 s gap (>60s, <=180s)
                "10:03:00.000 [I] Undo move clusters [4]",
                "10:03:10.000 [I] Move clusters [4] to noise",
                "10:07:30.000 [I] Move clusters [3] to good",   # 260 s gap (>180s, <=300s)
                "10:15:30.000 [I] Save curation",               # 480 s gap (>300s idle!)
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Sorrel curation: merges 1+2 -> 1 (good), SPLITS root 3 into 3 (amp>=1.1) and 6 (amp<1.1)
    # both labeled good/mua, labels 4 as noise, keeps 0 & 5 as good.
    sorrel_clusters = []
    for c, a in zip(root_clusters, amplitudes):
        if c == 2:
            sorrel_clusters.append(1)
        elif c == 3 and a < 1.1:
            sorrel_clusters.append(6)
        else:
            sorrel_clusters.append(c)
    sorrel_labels = {0: "good", 1: "good", 3: "good", 6: "mua", 4: "noise", 5: "good"}
    _write_base(sorrel_dir, sorrel_clusters, sorrel_labels)
    # Also save sorrel_original/ snapshot
    _write_base(sorrel_dir / "sorrel_original", root_clusters, pristine_labels)

    # Write Sorrel v3 binary MessagePack journal with Node, Head (undo/redo), Seal, Batch, Tag
    base_ms = 1_750_000_000_000
    j_records = [
        {"Node": [1, None, "Human", base_ms, {"Merge": [[1, 2], 1]}]},
        {"Node": [2, 1, "Human", base_ms + 20_000, {"Relabel": [1, "SetGood"]}]},
        {"Node": [3, 2, "Human", base_ms + 50_000, {"Split": [3, [0, 1, 2], 6, "Manual"]}]},
        {"Head": [2]},  # Undo node 3
        {"Node": [4, 2, "Human", base_ms + 140_000, {"Split": [3, [0, 2, 4], 6, "Manual"]}]},  # 90s gap
        {
            "Node": [
                5,
                4,
                "Human",
                base_ms + 360_000,  # 220s gap
                {
                    "Batch": [
                        [
                            {"Relabel": [4, "SetNoise"]},
                            {"Tag": [0, ["notmerge:5"]]},
                        ]
                    ]
                },
            ]
        },
        {"Seal": [5, 123456]},
    ]
    write_sorrel_journal_v3(sorrel_dir / "sorrel.journal", j_records, baseline=999, n_clusters_0=6)

    # Write .sorrel/proposals.jsonl for sorrel_mcp arm
    prop_dir = sorrel_dir / ".sorrel"
    prop_dir.mkdir(parents=True, exist_ok=True)
    props_lines = [
        json.dumps(
            {
                "entry": "proposal",
                "id": 1001,
                "source": "agent",
                "action": "merge",
                "clusters": [1, 2],
                "confidence": 0.92,
                "reasons": ["drift pair"],
                "created": 1750000000,
                "args": {"clusters": [1, 2]},
                "outcome": "pending",
            }
        ),
        json.dumps({"entry": "outcome", "id": 1001, "outcome": "accepted", "at": 1750000010}),
        json.dumps(
            {
                "entry": "proposal",
                "id": 1002,
                "source": "agent",
                "action": "relabel",
                "cluster": 4,
                "label": "noise",
                "confidence": 0.98,
                "reasons": ["duplicate spikes"],
                "created": 1750000002,
                "args": {"cluster": 4, "label": "noise"},
                "outcome": "pending",
            }
        ),
        json.dumps({"entry": "outcome", "id": 1002, "outcome": "accepted", "at": 1750000015}),
        json.dumps(
            {
                "entry": "proposal",
                "id": 1003,
                "source": "agent",
                "action": "relabel",
                "cluster": 3,
                "label": "mua",
                "confidence": 0.88,
                "reasons": ["elevated RP contamination"],
                "created": 1750000005,
                "args": {"cluster": 3, "label": "mua"},
                "outcome": "pending",
            }
        ),
        json.dumps({"entry": "outcome", "id": 1003, "outcome": "accepted", "at": 1750000020}),
    ]
    (prop_dir / "proposals.jsonl").write_text("\n".join(props_lines) + "\n", encoding="utf-8")

    # Cached sorrel_auto curation.json (merges 1+2, labels 3 mua, 4 noise)
    auto_curation = {
        "merges": [[1, 2]],
        "splits": [],
        "labels": {"0": "good", "1": "good", "3": "mua", "4": "noise", "5": "good"},
    }
    auto_json_path.write_text(json.dumps(auto_curation, indent=2), encoding="utf-8")

    return {
        "session_id": session_name,
        "pristine_dir": str(pristine_dir),
        "phy2_dir": str(phy2_dir),
        "sorrel_dir": str(sorrel_dir),
        "events_path": str(events_path) if include_events else None,
        "cached_arms": {
            "sorrel_auto": str(auto_json_path),
        },
        "familiarity_regime": "retrospective_recurated",
        "fresh_recording": True,
    }


# ---------------------------------------------------------------------------
# 1. Pure-Python NPY & MessagePack / Journal v3 Round-Trip Tests
# ---------------------------------------------------------------------------

def test_npy_and_msgpack_roundtrip(tmp_path: Path) -> None:
    p1 = tmp_path / "arr1d.npy"
    write_npy(p1, [10, 20, -30, 40], dtype="<i4")
    shape, flat = read_npy_flat(p1)
    assert shape == (4,)
    assert flat == [10, 20, -30, 40]

    p2 = tmp_path / "arr2d.npy"
    write_npy(p2, [1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype="<f4", shape=(2, 3))
    shape2, nested2 = read_npy_nested(p2)
    assert shape2 == (2, 3)
    assert nested2 == [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]]

    # MessagePack roundtrip covering ints, neg ints, floats, strings, bool, None, arrays, maps
    sample_obj = {
        "Node": [42, None, {"Agent": ["mcp-client"]}, 1750000123456, {"Relabel": [7, "SetGood"]}],
        "neg": -19,
        "big_neg": -40000,
        "flt": 3.125,
        "flag": True,
        "bytes": b"\x01\x02\x03",
    }
    encoded = msgpack_encode(sample_obj)
    decoded = msgpack_decode(encoded)
    assert decoded["Node"][0] == 42
    assert decoded["Node"][1] is None
    assert decoded["neg"] == -19
    assert decoded["big_neg"] == -40000
    assert abs(decoded["flt"] - 3.125) < 1e-6
    assert decoded["flag"] is True
    assert decoded["bytes"] == b"\x01\x02\x03"

    # Sorrel v3 journal + torn trailing record handling
    jpath = tmp_path / "sorrel.journal"
    recs = [
        {"Node": [1, None, "Human", 1_000_000, {"Relabel": [0, "SetGood"]}]},
        {"Head": [None]},  # undo back to root
        {"Head": [1]},     # redo back to node 1
        {"Seal": [1, 777]},
    ]
    write_sorrel_journal_v3(jpath, recs, baseline=123, n_clusters_0=5)
    # Append a torn trailing record (claims 500 bytes, only 4 bytes follow)
    with open(jpath, "ab") as fh:
        fh.write(struct.pack("<I", 500) + b"\x91\x01\x02\x03")

    parsed = read_sorrel_journal(jpath)
    assert parsed["truncated_tail"] is True
    assert len(parsed["records"]) == 4
    summary = summarize_sorrel_journal(parsed, n_root_units=5)
    assert summary["counts"]["total_nodes"] == 1
    assert summary["counts"]["undos"] == 1
    assert summary["counts"]["redos"] == 1
    assert summary["counts"]["seals"] == 1


# ---------------------------------------------------------------------------
# 2. phy.log Edge Cases & Idle-Gap Timing Math
# ---------------------------------------------------------------------------

def test_phy_log_edge_cases_and_idle_gap_monotonicity(tmp_path: Path) -> None:
    log_path = tmp_path / "phy.log"
    log_path.write_text(
        "\n".join(
            [
                "23:58:00.000 [I] Launching phy template GUI",
                "23:58:01.000 [I] Loading templates.npy",
                "23:58:10.000 [I] Qt.OpenGL shader cache ready",
                "23:58:20.000 [I] Merge clusters [1, 2]",
                "23:59:10.000 [I] Move clusters [1] to good",       # +50 s
                "00:01:00.000 [I] Split cluster 3",                 # midnight wrap: +110 s (>60, <=180)
                "00:00:58.000 [I] Move clusters [3] to mua",        # -2 s clock jitter -> clamped to 0!
                "00:05:10.000 [I] Undo split cluster 3",            # +252 s (>180, <=300)
                "00:15:10.000 [I] Save curation",                   # +600 s (>300s idle)
                "09:00:00.000 [I] Launching phy template GUI",      # new session boundary!
                "09:00:10.000 [I] Move clusters [4] to noise",      # segment 2 start
                "09:00:40.000 [I] Save curation",                   # +30 s
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res = parse_phy_log(log_path, n_root_units=10)
    assert res["available"] is True
    assert res["midnight_rollovers"] == 1
    assert res["session_restarts"] == 1
    assert res["n_segments"] == 2
    assert res["non_monotonic_gaps"] == 1
    assert res["counts"]["noise_lines_ignored"] >= 2
    assert res["counts"]["merges"] == 1
    assert res["counts"]["splits"] == 1
    assert res["counts"]["relabels"] == 3
    assert res["counts"]["undos"] == 1

    # Segment 1 deltas: [50, 110, 0 (clamped), 252, 600]; Segment 2 delta: [30]
    caps = res["timing_by_idle_cap"]
    assert abs(caps["60s"]["active_seconds"] - (50.0 + 0.0 + 30.0)) < 1e-3
    assert abs(caps["180s"]["active_seconds"] - (50.0 + 110.0 + 0.0 + 30.0)) < 1e-3
    assert abs(caps["300s"]["active_seconds"] - (50.0 + 110.0 + 0.0 + 252.0 + 30.0)) < 1e-3
    assert caps["60s"]["active_seconds"] <= caps["180s"]["active_seconds"] <= caps["300s"]["active_seconds"]
    assert caps["300s"]["active_seconds"] <= res["wall_clock_seconds"]
    assert caps["60s"]["winsorized_seconds"] <= caps["180s"]["winsorized_seconds"] <= caps["300s"]["winsorized_seconds"]


# ---------------------------------------------------------------------------
# 3. Hungarian Matching, Spike Agreement, Kappa/PABAK & Bootstrap CIs
# ---------------------------------------------------------------------------

def test_hungarian_and_spike_agreement_alignment_invariants() -> None:
    # Rectangular matrix (3 x 4)
    mat = [
        [0.1, 0.9, 0.2, 0.0],
        [0.8, 0.2, 0.1, 0.3],
        [0.0, 0.1, 0.7, 0.6],
    ]
    pairs = linear_sum_assignment_max(mat)
    assert sorted(pairs) == [(0, 1), (1, 0), (2, 2)]

    # Transposed rectangular (4 x 3)
    mat_t = [[mat[r][c] for r in range(3)] for c in range(4)]
    pairs_t = linear_sum_assignment_max(mat_t)
    assert sorted(pairs_t) == [(0, 1), (1, 0), (2, 2)]

    # Mismatched spike counts (e.g. after spike rescue / AddSpikes) -> timestamp matching
    cur_a = {
        "sample_rate": 30000.0,
        "spike_times": [1000, 2000, 3000, 4000, 5000, 6000],
        "spike_clusters": [0, 0, 0, 1, 1, 1],
    }
    # Unit 10 matches unit 0 with 2-sample jitter + 1 rescued spike; unit 20 matches unit 1
    cur_b = {
        "sample_rate": 30000.0,
        "spike_times": [1002, 2001, 3000, 3500, 4001, 5002, 5999],
        "spike_clusters": [10, 10, 10, 10, 20, 20, 20],
    }
    agr = compute_spike_agreement(cur_a, cur_b, thresholds=(0.5, 0.8))
    assert agr["matching_mode"].startswith("timestamp_tolerance_")
    # Unit 0 vs 10: 3 / (3 + 4 - 3) = 0.75 (>=0.5, <0.8); Unit 1 vs 20: 3/3 = 1.0 (>=0.8)
    assert agr["by_threshold"][">=0.5"]["n_matched"] == 2
    assert agr["by_threshold"][">=0.8"]["n_matched"] == 1


def test_kappa_pabak_and_bootstrap_cis() -> None:
    # Known 3-class confusion matrix: 15 units, 12 agree -> p_o = 0.8
    pairs = (
        [("good", "good")] * 5
        + [("mua", "mua")] * 4
        + [("noise", "noise")] * 3
        + [("good", "mua"), ("mua", "noise"), ("noise", "good")]
    )
    res = compute_label_kappa(pairs, n_bootstrap=500, seed=7)
    # p_o = 12/15 = 0.8; row marginals = col marginals = (6, 5, 4)/15 -> p_e = (36+25+16)/225 = 77/225
    expected_pe = 77.0 / 225.0
    expected_kappa = (0.8 - expected_pe) / (1.0 - expected_pe)
    expected_pabak = (3.0 * 0.8 - 1.0) / 2.0
    assert abs(res["cohens_kappa"] - expected_kappa) < 1e-5
    assert abs(res["pabak"] - expected_pabak) < 1e-5
    lo, hi = res["cohens_kappa_ci95_unit_stratified"]
    assert lo <= res["cohens_kappa"] <= hi

    # Hierarchical cluster bootstrap across 3 sessions
    sess_pairs = {"s1": pairs, "s2": pairs[:-1] + [("good", "good")], "s3": pairs}
    cl = compute_hierarchical_cluster_bootstrap_kappa(sess_pairs, n_bootstrap=400, seed=9)
    assert cl["n_sessions"] == 3
    clo, chi = cl["cohens_kappa_ci95_cluster_bootstrap"]
    assert clo <= cl["cohens_kappa"] <= chi

    # Single-session cluster bootstrap flags degeneracy explicitly
    cl1 = compute_hierarchical_cluster_bootstrap_kappa({"s1": pairs}, n_bootstrap=100, seed=9)
    assert cl1["note"] == "single_session_degenerate_cluster_bootstrap"


# ---------------------------------------------------------------------------
# 4. Retrospective Pipeline + Blinded Adjudication + Scoring + Crossover + Bio + UX + Bundle
# ---------------------------------------------------------------------------

def test_full_coauthor_study_end_to_end_roundtrip(tmp_path: Path) -> None:
    # Build 2 synthetic sessions with intentionally sensitive names to test blinding & redaction
    s1 = _build_synthetic_session(
        tmp_path / "fixtures",
        "mouse_42_phy2_sorrel_secret_20260401",
        seed=101,
    )
    s2 = _build_synthetic_session(
        tmp_path / "fixtures",
        "rat_99_kilosort_private_20260402",
        seed=202,
    )
    manifest = {"sessions": [s1, s2]}

    # --- Deliverable 1: Retrospective extraction ---
    retro_dir = tmp_path / "retro_out"
    retro = run_retrospective_pipeline(
        manifest=manifest,
        out_dir=retro_dir,
        run_automated=False,
        n_bootstrap=200,
        seed=42,
    )
    assert len(retro["sessions"]) == 2
    for sess in retro["sessions"]:
        assert sess["familiarity_regime"] == "retrospective_recurated"
        assert sess["arm_status"]["phy2_manual"]["status"] == "ok"
        assert sess["arm_status"]["sorrel_manual"]["status"] == "ok"
        assert sess["arm_status"]["sorrel_auto"]["status"] == "ok"
        assert sess["arm_status"]["sorrel_mcp"]["status"] == "ok"
        assert sess["arm_status"]["bombcell"]["status"] == "unavailable"
        assert sess["arm_status"]["unitrefine"]["status"] == "unavailable"
        # Root classification identifies all 4 canonical root types
        rt = sess["root_type_counts"]
        assert rt.get("clean_sua", 0) >= 2
        assert rt.get("over_split_drift_pair", 0) == 2
        assert rt.get("under_split_multi_neuron", 0) >= 1
        assert rt.get("duplicate_artifact", 0) >= 1
        # Both phy.log and sorrel.journal timings extracted under 60/180/300s caps
        for tool in ("phy2_manual", "sorrel_manual"):
            tblock = sess["timing"][tool]
            assert tblock["available"] is True
            tc = tblock["timing_by_idle_cap"]
            assert tc["60s"]["active_seconds"] <= tc["180s"]["active_seconds"] <= tc["300s"]["active_seconds"]

    assert "phy2_manual__vs__sorrel_manual" in retro["agreement_matrices"]
    agr_pw = retro["agreement_matrices"]["phy2_manual__vs__sorrel_manual"]
    assert agr_pw["pooled_label_agreement_cluster_bootstrap"]["n_sessions"] == 2
    assert agr_pw["pooled_merge_f1"] == 1.0  # both merged drift pair (1, 2)

    # --- Deliverable 2: Blinded A/B adjudication & strict zero-leak verification ---
    adj_dir = tmp_path / "adj_out"
    packet, sealed_key = generate_adjudication_packet(manifest, adj_dir, seed=77)
    assert packet["n_items"] >= 2

    html_text = (adj_dir / "adjudication_packet.html").read_text(encoding="utf-8")
    json_text = (adj_dir / "adjudication_packet.json").read_text(encoding="utf-8")

    forbidden_extras = [
        "mouse_42_phy2_sorrel_secret_20260401",
        "rat_99_kilosort_private_20260402",
        "raw_phy2_dir",
        "raw_sorrel_dir",
        "secret_lab",
        str(tmp_path),
    ]
    assert find_blinding_leaks(html_text, forbidden_extras) == []
    assert find_blinding_leaks(json_text, forbidden_extras) == []

    # Verify required biophysical plots/fields exist in every item
    first_item = packet["items"][0]
    ev0 = first_item["option_a"]["unit_evidence"][0]
    for req_key in ("refractory", "log_isi", "waveform", "trajectory", "neighbor_ccgs"):
        assert req_key in ev0
    assert "posterior_ci95" in ev0["refractory"]
    assert "hill_contamination_1p5ms" in ev0["refractory"]
    assert "duplicate_fraction_0p5ms" in ev0["refractory"]

    # Score simulated judgments favoring sorrel_manual over phy2_manual on split/label discordances
    judgments = []
    for iid, meta in sorted(sealed_key["items"].items()):
        if meta["option_a_arm"] == "sorrel_manual":
            v = "option_a_better"
        elif meta["option_b_arm"] == "sorrel_manual":
            v = "option_b_better"
        else:
            v = "equally_valid"
        judgments.append({"item_id": iid, "judgment": v, "confidence": "high", "rationale": "RP cleaner"})

    seal_secret = (adj_dir / "adjudication_seal.secret").read_text(encoding="utf-8").strip()
    judg_payload = {"packet_sha256": packet["packet_sha256"], "judgments": judgments}
    adj_outcomes_path = adj_dir / "adjudication_outcomes.json"
    adj_outcomes = score_adjudication(
        judg_payload, sealed_key, out_path=adj_outcomes_path, seal_secret=seal_secret
    )
    assert adj_outcomes["n_scored"] == packet["n_items"]
    assert adj_outcomes["arm_error_rates"]["sorrel_manual"]["overall"]["true_error_rate"] == 0.0
    assert adj_outcomes["arm_error_rates"]["phy2_manual"]["overall"]["true_error_rate"] > 0.0

    # Tampered packet hash, missing packet hash, and tampered key A/B swap must all fail closed
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        score_adjudication(
            {"packet_sha256": "deadbeef", "judgments": judgments},
            sealed_key,
            seal_secret=seal_secret,
        )
    with pytest.raises(ValueError, match="missing required 'packet_sha256'"):
        score_adjudication({"judgments": judgments}, sealed_key, seal_secret=seal_secret)
    tampered_key = json.loads(json.dumps(sealed_key))
    first_iid = next(iter(tampered_key["items"]))
    tampered_key["items"][first_iid]["option_a_arm"], tampered_key["items"][first_iid]["option_b_arm"] = (
        tampered_key["items"][first_iid]["option_b_arm"],
        tampered_key["items"][first_iid]["option_a_arm"],
    )
    with pytest.raises(ValueError, match="HMAC verification failed"):
        score_adjudication(judg_payload, tampered_key, seal_secret=seal_secret)
    # --- Deliverable 3: Prospective Latin-square crossover & automation-bias canaries ---
    xover_sessions = [
        {"session_id": f"x_sess_{i}", "pristine_dir": s1["pristine_dir"], "fresh_recording": True}
        for i in range(4)
    ] + [
        {"session_id": "x_sess_wash_ok", "pristine_dir": s2["pristine_dir"], "fresh_recording": False, "washout_days": 35},
        {"session_id": "x_sess_wash_short", "pristine_dir": s2["pristine_dir"], "fresh_recording": False, "washout_days": 10},
    ]
    xover_dir = tmp_path / "xover_out"
    xover_key = prepare_crossover_study(
        {"sessions": xover_sessions, "curators": ["curator_1", "curator_2"]},
        out_dir=xover_dir,
        seed=55,
        inject_canaries=2,
    )
    # Washout warning triggered for the 10-day session
    assert len(xover_key["warnings"]) >= 1

    # Check primary curator arm balance across 6 sessions (exact 2 per arm!)
    c1_arms = [a["assigned_arm"] for a in xover_key["assignments"] if a["curator"] == "curator_1"]
    for arm in CROSSOVER_ARMS:
        assert c1_arms.count(arm) == 2

    # Check anonymization & canary injection + simulate completing each workspace
    canary_workspaces = 0
    for idx_a, entry in enumerate(xover_key["assignments"]):
        wdir = Path(entry["workspace_dir"])
        params_txt = (wdir / "params.py").read_text(encoding="utf-8")
        assert "secret_lab" not in params_txt
        assert not (wdir / "cluster_group.tsv").exists()
        assert not (wdir / "phy.log").exists()

        # Simulate curator labeling all clusters good/noise
        write_cluster_group_tsv(wdir / "cluster_group.tsv", {0: "good", 1: "mua", 2: "mua", 3: "mua", 4: "noise", 5: "good"})
        if entry["assigned_arm"] == "phy2_manual":
            (wdir / "phy.log").write_text(
                "11:00:00.000 [I] Move clusters [0] to good\n11:00:45.000 [I] Move clusters [4] to noise\n",
                encoding="utf-8",
            )
        else:
            j_recs = [
                {"Node": [1, None, "Human", 1_750_000_000_000, {"Relabel": [0, "SetGood"]}]},
                {"Node": [2, 1, "Human", 1_750_000_030_000, {"Relabel": [4, "SetNoise"]}]},
            ]
            if entry["canaries"]:
                canary_workspaces += 1
                p_log = wdir / ".sorrel" / "proposals.jsonl"
                assert p_log.is_file()
                # Reject first canary via proposals.jsonl, reject second via journal tag!
                c0 = entry["canaries"][0]
                with open(p_log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"entry": "outcome", "id": c0["proposal_id"], "outcome": "rejected", "at": 1750000040}) + "\n")
                if len(entry["canaries"]) >= 2:
                    c1 = entry["canaries"][1]
                    tag_cid = int(c1["clusters"][0])
                    j_recs.append(
                        {"Node": [3, 2, "Human", 1_750_000_050_000, {"Tag": [tag_cid, c1["expected_tags"]]}]}
                    )
            write_sorrel_journal_v3(wdir / "sorrel.journal", j_recs, baseline=1, n_clusters_0=6)

    assert canary_workspaces >= 2
    xover_res_path = xover_dir / "crossover_results.json"
    xover_res = score_crossover_study(xover_key, out_path=xover_res_path, n_bootstrap=100, seed=42)
    assert xover_res["canary_audit"]["total"] >= 4
    assert xover_res["canary_audit"]["rejection_rate"] == 1.0
    assert xover_res["canary_audit"]["automation_bias_acceptance_rate"] == 0.0
    assert xover_res["inter_rater_kappa_ceiling"] is not None
    assert xover_res["inter_rater_kappa_ceiling"]["cohens_kappa"] == 1.0

    # --- Deliverable 4: Downstream neurobiological impact ---
    bio_path = tmp_path / "bio_impact.json"
    bio = run_bio_impact_analysis(manifest, out_path=bio_path)
    assert len(bio["sessions"]) == 2
    b0 = bio["sessions"][0]
    assert "uncurated" in b0["arm_metrics"]
    assert "phy2_manual" in b0["arm_metrics"]
    assert "sorrel_manual" in b0["arm_metrics"]
    assert "sorrel_mcp" in b0["arm_metrics"]
    # True monosynaptic connection 0 -> 5 at +2.5 ms detected and survives in sorrel_manual
    sorrel_ccg = b0["arm_metrics"]["sorrel_manual"]["population_ccg"]
    assert sorrel_ccg["n_putative_monosynaptic_clean"] >= 1
    assert b0["monosynaptic_survival"]["sorrel_manual__vs__uncurated"]["clean_peaks_survived"] >= 1
    # Event-locked PSTH split-half reliability and trial MI computed from events.tsv
    psth = b0["arm_metrics"]["sorrel_manual"]["event_psth_and_mi"]
    assert psth["available"] is True
    assert psth["n_trials"] == 20
    assert psth["trial_mutual_information_bits"]["p90"] > 0.1

    # --- Deliverable 5: UX survey (SUS + NASA-TLX) ---
    assert compute_sus_score([5, 1, 5, 1, 5, 1, 5, 1, 5, 1])["sus_score"] == 100.0
    assert compute_sus_score([3] * 10)["sus_score"] == 50.0
    assert compute_sus_score([1, 5, 1, 5, 1, 5, 1, 5, 1, 5])["sus_score"] == 0.0
    tlx_test = compute_nasa_tlx(
        {
            "mental_demand": 40,
            "physical_demand": 10,
            "temporal_demand": 30,
            "performance": 20,
            "effort": 30,
            "frustration": 20,
        },
        weights={
            "mental_demand": 5,
            "physical_demand": 0,
            "temporal_demand": 3,
            "performance": 3,
            "effort": 2,
            "frustration": 2,
        },
    )
    assert tlx_test["raw_tlx"] == 25.0
    assert tlx_test["weighted_tlx"] == round((40 * 5 + 30 * 3 + 20 * 3 + 30 * 2 + 20 * 2) / 15.0, 2)

    ux_filled = build_blank_template()
    ux_filled["arms"]["phy2"]["sus_items_1_to_5"] = [3, 4, 3, 4, 2, 4, 2, 4, 3, 4]
    ux_filled["arms"]["phy2"]["nasa_tlx_0_to_100"] = {
        "mental_demand": 75, "physical_demand": 45, "temporal_demand": 70,
        "performance": 35, "effort": 70, "frustration": 80,
    }
    ux_filled["arms"]["phy2"]["task_friction"]["startup_and_crashes_count"] = 3
    ux_filled["arms"]["sorrel_manual"]["sus_items_1_to_5"] = [5, 1, 5, 1, 5, 1, 4, 1, 5, 1]
    ux_filled["arms"]["sorrel_manual"]["nasa_tlx_0_to_100"] = {
        "mental_demand": 35, "physical_demand": 15, "temporal_demand": 25,
        "performance": 15, "effort": 30, "frustration": 15,
    }
    ux_filled["arms"]["sorrel_mcp_propose_only"]["sus_items_1_to_5"] = [5, 1, 5, 2, 5, 1, 5, 1, 5, 1]
    ux_filled["arms"]["sorrel_mcp_propose_only"]["nasa_tlx_0_to_100"] = {
        "mental_demand": 25, "physical_demand": 10, "temporal_demand": 20,
        "performance": 10, "effort": 20, "frustration": 10,
    }
    ux_filled["qualitative_quotes"][0]["quote"] = "384-ch scrubbing is instantaneous compared to phy2."

    ux_path = tmp_path / "ux_scores.json"
    ux_res = score_ux_survey(ux_filled, out_path=ux_path)
    assert ux_res["deltas_vs_phy2"]["sorrel_manual"]["delta_sus_vs_phy2"] > 40.0
    assert ux_res["deltas_vs_phy2"]["sorrel_mcp_propose_only"]["delta_raw_tlx_vs_phy2"] < -30.0

    # --- Deliverable 6: Single-command publication packaging ---
    pkg_dir = tmp_path / "bundle_out"
    summary = package_publication_bundle(
        out_dir=pkg_dir,
        retrospective_path=retro_dir / "retrospective_summary.json",
        adjudication_path=adj_outcomes_path,
        crossover_path=xover_res_path,
        bio_impact_path=bio_path,
        ux_scores_path=ux_path,
        forbidden_tokens=["mouse_42_phy2_sorrel_secret_20260401", "rat_99_kilosort_private_20260402"],
        create_tarball=True,
    )
    assert summary["schema_version"] == SCHEMA_VERSION
    for req_field in REQUIRED_SUMMARY_FIELDS:
        assert req_field in summary
    assert validate_coauthor_summary(summary) == []

    summary_text = (pkg_dir / "coauthor_summary.json").read_text(encoding="utf-8")
    assert not contains_pii_or_path(summary_text)
    assert "mouse_42_phy2_sorrel_secret_20260401" not in summary_text
    assert "secret_lab" not in summary_text

    assert (pkg_dir / "bundle_manifest.sha256").is_file()
    tar_path = pkg_dir / "coauthor_publication_bundle.tar.gz"
    assert tar_path.is_file()
    with tarfile.open(tar_path, "r:gz") as tf:
        assert set(tf.getnames()) == {"coauthor_summary.json", "bundle_manifest.sha256"}
        for member in tf.getmembers():
            assert member.uid == 0 and member.gid == 0
            assert member.uname == "" and member.gname == ""
            assert member.mtime == 0


# ---------------------------------------------------------------------------
# 5. Focused Regression Tests for End-of-Cycle Review Findings
# ---------------------------------------------------------------------------

def test_review_regressions_crossover_safety_balance_and_canaries(tmp_path: Path) -> None:
    s1 = _build_synthetic_session(tmp_path / "src", "sess_alpha", seed=301, include_events=False)
    pdir = Path(s1["pristine_dir"])
    # Plant identifying non-allowlisted files that must NEVER be copied
    (pdir / "mouse_42_notes.txt").write_text("secret animal 42 notes\n", encoding="utf-8")
    (pdir / "ops.npy").write_bytes(b"fake ops containing /projects/animal42/session.dat")

    # 4 sessions, 2 curators, seed=42 -> BOTH curators must satisfy ±1 arm balance!
    sched = generate_latin_square_schedule(
        ["s0", "s1", "s2", "s3"], curators=["curator_1", "curator_2"], seed=42
    )
    for curator in ("curator_1", "curator_2"):
        c_arms = [a["arm"] for a in sched if a["curator"] == curator]
        counts = [c_arms.count(arm) for arm in CROSSOVER_ARMS]
        assert max(counts) - min(counts) <= 1, f"{curator} unbalanced: {counts}"

    out_dir = tmp_path / "xover"
    manifest = {
        "curators": ["curator_1"],
        "sessions": [
            {"session_id": "fresh_1", "pristine_dir": str(pdir), "fresh_recording": True},
            {"session_id": "wash_1", "pristine_dir": str(pdir), "fresh_recording": False, "washout_days": 35},
            {"session_id": "short_1", "pristine_dir": str(pdir), "fresh_recording": False, "washout_days": 7},
        ],
    }
    key = prepare_crossover_study(manifest, out_dir=out_dir, seed=42, inject_canaries=2)

    # Re-running prepare without force=True must fail closed (protecting completed workspaces)
    with pytest.raises(FileExistsError):
        prepare_crossover_study(manifest, out_dir=out_dir, seed=42, inject_canaries=2)

    # Non-allowlisted files must not exist in anonymized workspaces
    for entry in key["assignments"]:
        wdir = Path(entry["workspace_dir"])
        assert not (wdir / "mouse_42_notes.txt").exists()
        assert not (wdir / "ops.npy").exists()
        assert entry["n_root_units"] == 6

        # Merge all clusters down to 2 units post-curation; actions_per_root_unit must still divide by 6!
        _, st_vals = read_npy_flat(wdir / "spike_times.npy")
        write_npy(wdir / "spike_clusters.npy", [0 if i % 2 == 0 else 1 for i in range(len(st_vals))], dtype="<i4")
        write_cluster_group_tsv(wdir / "cluster_group.tsv", {0: "good", 1: "noise"})

        if entry["assigned_arm"] == "phy2_manual":
            (wdir / "phy.log").write_text(
                "10:00:00.000 [I] Merge clusters [0, 1]\n"
                "10:00:10.000 [I] Move clusters [0] to good\n"
                "10:00:20.000 [I] Move clusters [1] to noise\n",
                encoding="utf-8",
            )
        else:
            j_recs = [
                {"Node": [1, None, "Human", 1_750_000_000_000, {"Merge": [[0, 1], 0]}]},
                {"Node": [2, 1, "Human", 1_750_000_020_000, {"Relabel": [0, "SetGood"]}]},
                {"Node": [3, 2, "Human", 1_750_000_040_000, {"Relabel": [1, "SetNoise"]}]},
            ]
            if entry["canaries"]:
                # Explicitly ACCEPT every canary while tagging an UNRELATED cluster 99 with notsplit
                p_log = wdir / ".sorrel" / "proposals.jsonl"
                with open(p_log, "a", encoding="utf-8") as fh:
                    for can in entry["canaries"]:
                        fh.write(
                            json.dumps({"entry": "outcome", "id": can["proposal_id"], "outcome": "accepted", "at": 1750000045})
                            + "\n"
                        )
                j_recs.append(
                    {"Node": [4, 3, "Human", 1_750_000_050_000, {"Tag": [99, ["notsplit", "notmerge:98"]]}]}
                )
            write_sorrel_journal_v3(wdir / "sorrel.journal", j_recs, baseline=1, n_clusters_0=6)

    scored = score_crossover_study(key, n_bootstrap=50, seed=42)
    # Unrelated cluster 99's tags MUST NOT turn explicitly accepted canaries into rejected!
    assert scored["canary_audit"]["total"] == 2
    assert scored["canary_audit"]["accepted"] == 2
    assert scored["canary_audit"]["rejected"] == 0
    # Denominator is initial 6 root units, NOT post-merge 2 units!
    phy_run = next(r for r in scored["runs"] if r["assigned_arm"] == "phy2_manual")
    assert abs(phy_run["timing"]["actions_per_root_unit"] - (3.0 / 6.0)) < 1e-4
    # Timing is stratified by familiarity_regime and excludes insufficient_washout from eligible summary
    t_arm = scored["timing_by_arm_and_idle_cap"]
    assert set(t_arm["by_familiarity_regime"].keys()) == {
        "naive_first_pass",
        "washed_out_crossover",
        "insufficient_washout",
    }
    elig_runs = sum(
        t_arm["eligible_prospective_only"][arm]["60s"]["n_runs"] for arm in CROSSOVER_ARMS
    )
    assert elig_runs == 2


def test_review_regressions_io_clock_skew_and_torn_journal(tmp_path: Path) -> None:
    # 12:00:00 followed by 11:58:59 is mid-day clock skew, NOT midnight rollover!
    log_p = tmp_path / "skew.log"
    log_p.write_text(
        "12:00:00.000 [I] Move clusters [0] to good\n"
        "11:58:59.000 [I] Move clusters [1] to noise\n",
        encoding="utf-8",
    )
    res = parse_phy_log(log_p, n_root_units=2)
    assert res["midnight_rollovers"] == 0
    assert res["non_monotonic_gaps"] == 1
    assert res["timing_by_idle_cap"]["60s"]["active_seconds"] == 0.0
    assert res["timing_by_idle_cap"]["60s"]["winsorized_seconds"] == 0.0
    assert res["timing_by_idle_cap"]["300s"]["winsorized_seconds"] == 0.0

    # 1-3 bytes of an interrupted next-record length prefix must flag truncated_tail=True
    for extra_bytes in (b"\x05", b"\x05\x00", b"\x05\x00\x00"):
        jp = tmp_path / f"torn_{len(extra_bytes)}.journal"
        write_sorrel_journal_v3(
            jp,
            [{"Node": [1, None, "Human", 1_000_000, {"Relabel": [0, "SetGood"]}]}],
            baseline=1,
            n_clusters_0=2,
        )
        with open(jp, "ab") as fh:
            fh.write(extra_bytes)
        parsed = read_sorrel_journal(jp)
        assert parsed["truncated_tail"] is True
        assert len(parsed["records"]) == 1


def test_review_regressions_metrics_thresholds_rescue_kappa_and_duplicates() -> None:
    from bench.coauthor_study._metrics import (
        compute_merge_split_f1_by_root_type,
        compute_refractory_metrics,
    )

    # 1. Strict unrounded threshold: 1000 / 2001 = 0.49975 < 0.5; test near-boundary 500000/1000001
    # Simulate 2 units with exact 4999999/10000000? Use lightweight direct check: 1000000 spikes is slow in pure python;
    # use 1999999? No, test exact boundary with 500/1001 = 0.4995 AND verify via direct raw comparison logic
    # using a 200001-spike synthetic would take ~0.2s — even cleaner, test 99999/200000 = 0.499995 (rounds to 0.499995)
    # and 1000000 -> test with 200001? Let's test exact 500_000/1_000_001 via unit test on smaller or verify precision!
    # Actually 500_000 spikes in Python Counter takes ~0.15s — let's test 1_000_001 directly!
    st = list(range(1_000_001))
    sc_a = [0] * 1_000_001
    sc_b = [0] * 500_000 + [1] * 500_001
    agr = compute_spike_agreement(
        {"sample_rate": 30000.0, "spike_times": st, "spike_clusters": sc_a},
        {"sample_rate": 30000.0, "spike_times": st, "spike_clusters": sc_b},
        thresholds=(0.5,),
    )
    # 500000 / 1000001 = 0.4999995000005 < 0.5 (rounds to 0.500000 at 6 decimals), MUST NOT pass >=0.5!
    # Unit 0 vs Unit 1 has 500001 / 1000001 = 0.5000004999995 >= 0.5 (passes!).
    # Now test when BOTH are strictly < 0.5: sc_a has 1_000_001 spikes, sc_b has 500_000 in cluster 0 (other 500_001 absent)
    agr2 = compute_spike_agreement(
        {"sample_rate": 30000.0, "spike_times": st, "spike_clusters": sc_a},
        {"sample_rate": 30000.0, "spike_times": st, "spike_clusters": [0] * 500_000 + [1] * 250_000 + [2] * 250_001},
        thresholds=(0.5,),
    )
    assert agr2["by_threshold"][">=0.5"]["n_matched"] == 0

    # 2. Rescued spike in one arm MUST NOT destroy merge/split F1!
    pristine = {
        "sample_rate": 30000.0,
        "spike_times": [1000 + i * 500 for i in range(40)],
        "spike_clusters": [0] * 20 + [1] * 20,
    }
    ref_merged = {
        "sample_rate": 30000.0,
        "spike_times": list(pristine["spike_times"]),
        "spike_clusters": [0] * 40,
    }
    # Candidate has exact same merge PLUS 1 rescued spike
    cand_merged_plus_rescue = {
        "sample_rate": 30000.0,
        "spike_times": list(pristine["spike_times"]) + [99999],
        "spike_clusters": [0] * 41,
    }
    ms = compute_merge_split_f1_by_root_type(
        pristine, ref_merged, cand_merged_plus_rescue, {0: "over_split_drift_pair", 1: "over_split_drift_pair"}
    )
    assert ms["overall"]["merge"]["f1"] == 1.0

    # 3. Undefined Cohen's kappa when all pairs are ("good", "good") -> None, NOT 1.0!
    all_good = [("good", "good")] * 10
    k_res = compute_label_kappa(all_good, n_bootstrap=100, seed=42)
    assert k_res["cohens_kappa"] is None
    assert k_res["cohens_kappa_ci95_unit_stratified"] == [None, None]
    assert k_res["pabak"] == 1.0
    cl_res = compute_hierarchical_cluster_bootstrap_kappa({"s1": all_good, "s2": all_good}, n_bootstrap=100, seed=42)
    assert cl_res["cohens_kappa"] is None
    assert cl_res["cohens_kappa_ci95_cluster_bootstrap"] == [None, None]

    # 4. Strict <0.5 ms duplicate cutoff: 15 samples at 30 kHz == 0.500 ms exact -> 0% duplicates!
    ref_exact = compute_refractory_metrics([1000, 1015], total_samples=300000, sample_rate=30000.0)
    assert ref_exact["duplicate_fraction_0p5ms"] == 0.0
    ref_strict = compute_refractory_metrics([1000, 1014], total_samples=300000, sample_rate=30000.0)
    assert ref_strict["duplicate_fraction_0p5ms"] == 0.5


def test_review_regressions_proposals_bio_ux_and_packaging(tmp_path: Path) -> None:
    from bench.coauthor_study.bio_impact import _compare_monosynaptic_survival, analyze_population_ccgs
    from bench.coauthor_study.extract_retrospective import apply_proposals_to_pristine

    # 1. Rejected merge proposal MUST NOT merge clusters
    pristine = {
        "sample_rate": 30000.0,
        "total_samples": 300000,
        "spike_times": [1000, 2000, 3000, 4000],
        "spike_clusters": [0, 0, 1, 1],
        "labels": {0: "good", 1: "good"},
        "cluster_ids": [0, 1],
    }
    replayed = apply_proposals_to_pristine(
        pristine,
        [{"id": 1, "action": "merge", "clusters": [0, 1], "outcome": "rejected"}],
        accepted_only=False,
    )
    assert replayed["cluster_ids"] == [0, 1]

    # 2. Directed monosynaptic survival: A->B in ref MUST NOT match B->A in cand!
    ds_ref = {"sample_rate": 30000.0, "spike_times": [1000, 2000, 3000, 4000], "spike_clusters": [0, 0, 1, 1]}
    ref_ccg = {"monosynaptic_peaks": [{"unit_a": 0, "unit_b": 1, "direction": "a_to_b", "zero_lag_contaminated": False}]}
    cand_ccg_reversed = {"monosynaptic_peaks": [{"unit_a": 0, "unit_b": 1, "direction": "b_to_a", "zero_lag_contaminated": False}]}
    surv = _compare_monosynaptic_survival(ds_ref, ref_ccg, ds_ref, cand_ccg_reversed)
    assert surv["clean_peaks_survived"] == 0
    assert surv["clean_survival_rate"] == 0.0

    # 3. Collision pair denominator excludes <10-spike units: (20, 20, 9) -> 1 evaluated pair, NOT 3!
    ds_coll = {
        "sample_rate": 30000.0,
        "total_samples": 600000,
        "spike_times": list(range(1000, 21000, 1000)) + list(range(1500, 21500, 1000)) + list(range(500, 9500, 1000)),
        "spike_clusters": [0] * 20 + [1] * 20 + [2] * 9,
    }
    ccg_res = analyze_population_ccgs(ds_coll, [0, 1, 2])
    assert ccg_res["n_units_evaluated"] == 2
    assert ccg_res["n_units_skipped_low_spikes"] == 1
    assert ccg_res["n_unit_pairs_evaluated"] == 1

    # 4. Unapproved UX quotes must NOT be exported!
    ux = build_blank_template()
    for arm in ("phy2", "sorrel_manual", "sorrel_mcp_propose_only"):
        ux["arms"][arm]["sus_items_1_to_5"] = [3] * 10
        ux["arms"][arm]["nasa_tlx_0_to_100"] = {
            "mental_demand": 50, "physical_demand": 50, "temporal_demand": 50,
            "performance": 50, "effort": 50, "frustration": 50,
        }
    ux["qualitative_quotes"] = [
        {"theme": "speed", "arm": "sorrel_manual", "quote": "Public quote ok", "approved_for_manuscript": True},
        {"theme": "private", "arm": "phy2", "quote": "DO NOT PUBLISH THIS", "approved_for_manuscript": False},
    ]
    ux_scored = score_ux_survey(ux)
    assert len(ux_scored["qualitative_quotes"]) == 1
    assert "DO NOT PUBLISH THIS" not in json.dumps(ux_scored)

    # 5. Generic Unix absolute paths (/projects/animal42/session.dat) caught by privacy scanner
    assert contains_pii_or_path("/projects/animal42/session.dat") is True

    # 6. Stub / tampered artifacts must fail closed in package_publication_bundle
    empty_retro = tmp_path / "empty_retro.json"
    empty_retro.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid required field"):
        package_publication_bundle(tmp_path / "b1", retrospective_path=empty_retro)

    stub_ux = tmp_path / "stub_ux.json"
    stub_ux.write_text(json.dumps({"schema": "ux_scores.v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid required field"):
        package_publication_bundle(tmp_path / "b2", ux_scores_path=stub_ux)

    tampered_ux = tmp_path / "tampered_ux.json"
    ux_scored_copy = dict(ux_scored)
    ux_scored_copy["n_respondents"] = 999  # altered without updating embedded sha256!
    tampered_ux.write_text(json.dumps(ux_scored_copy), encoding="utf-8")
    with pytest.raises(ValueError, match="embedded SHA-256 verification"):
        package_publication_bundle(tmp_path / "b3", ux_scores_path=tampered_ux)


def test_cross_thread_telemetry_and_audit_card_schema_parity(tmp_path: Path) -> None:
    """Verify zero field-name drift between Thread 1 coauthor_study, Thread 4 telemetry.rs, and Thread 8 overlays."""
    import shutil
    import subprocess
    from bench.coauthor_study._io import (
        load_curation_audit_card,
        run_sorrel_journal_stats,
        validate_curation_audit_card,
    )

    repo_root = Path(__file__).resolve().parents[3]
    overlay_cards = sorted((repo_root / "bench" / "dandi_audit" / "overlays").rglob("curation_audit.json"))
    assert overlay_cards, "Expected Thread 8 DANDI overlay curation_audit.json files"
    for card_path in overlay_cards:
        card = load_curation_audit_card(card_path)
        assert set(card["lineage"]["parent_depth"].keys()) == {"p50", "p90", "p95", "p99", "max"}

    # Negative check: dropping parent_depth.p90 must be caught.
    bad_card = json.loads(overlay_cards[0].read_text(encoding="utf-8"))
    del bad_card["lineage"]["parent_depth"]["p90"]
    errs = validate_curation_audit_card(bad_card)
    assert any("p90" in e for e in errs)

    # Live Thread 4 CLI parity check if a local compiled `sorrel` binary is present.
    candidates = [
        p
        for p in (
            repo_root / "target" / "release" / "sorrel",
            repo_root / "target" / "debug" / "sorrel",
        )
        if p.is_file()
    ]
    sorrel_bin = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None
    tiny_phy = repo_root / "release" / "fixtures" / "tiny-phy"
    if sorrel_bin is not None and tiny_phy.is_dir():
        work_phy = tmp_path / "tiny-phy"
        shutil.copytree(tiny_phy, work_phy)
        stats = run_sorrel_journal_stats(work_phy, sorrel_bin=str(sorrel_bin), idle_cap_s=180)
        assert stats is not None
        assert stats["idle_cap_ms"] == 180_000
        assert stats["chain_valid"] is True

        audit_out = tmp_path / "live_curation_audit.json"
        proc = subprocess.run(
            [str(sorrel_bin), "journal", "audit-card", str(work_phy), "--out", str(audit_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        live_card = load_curation_audit_card(audit_out)
        assert live_card["dataset"]["spike_conservation"] is True


def test_eoc_audit_regressions_coauthor_study(tmp_path: Path) -> None:
    """Regression tests covering end-of-cycle audit findings #4, #5, #10, #13, #18b, #19."""
    from bench.coauthor_study.adjudicate_discordances import _load_session_arms_for_adjudication
    from bench.coauthor_study.bio_impact import run_bio_impact_analysis
    from bench.coauthor_study.extract_retrospective import apply_proposals_to_pristine, run_retrospective_pipeline
    from bench.coauthor_study.package_publication_bundle import package_publication_bundle
    from bench.coauthor_study.prepare_crossover import prepare_crossover_study, score_crossover_study
    from bench.coauthor_study.score_adjudication import score_adjudication
    from bench.coauthor_study.ux_survey import build_blank_template, score_ux_survey

    # Finding #4: Protected historical paths rejected by score_adjudication and prepare/score_crossover.
    with pytest.raises(ValueError, match="protected historical"):
        prepare_crossover_study({"sessions": []}, out_dir=Path("bench/variants/v9_bad"))
    with pytest.raises(ValueError, match="protected historical"):
        score_crossover_study({"assignments": []}, out_path=Path("bench/results.sqlite"))

    # Finding #5: UX quotes require explicit boolean True consent (missing, "false", "true", 1 all withheld!).
    ux = build_blank_template()
    for arm in ("phy2", "sorrel_manual", "sorrel_mcp_propose_only"):
        ux["arms"][arm]["sus_items_1_to_5"] = [4] * 10
        ux["arms"][arm]["nasa_tlx_0_to_100"] = {
            "mental_demand": 40, "physical_demand": 20, "temporal_demand": 30,
            "performance": 20, "effort": 30, "frustration": 20,
        }
    ux["qualitative_quotes"] = [
        {"theme": "t1", "arm": "phy2", "quote": "Missing consent field"},
        {"theme": "t2", "arm": "phy2", "quote": "String false consent", "approved_for_manuscript": "false"},
        {"theme": "t3", "arm": "phy2", "quote": "String true consent", "approved_for_manuscript": "true"},
        {"theme": "t4", "arm": "sorrel_manual", "quote": "Explicit boolean True quote", "approved_for_manuscript": True},
    ]
    scored_ux = score_ux_survey(ux)
    assert [q["quote"] for q in scored_ux["qualitative_quotes"]] == ["Explicit boolean True quote"]
    assert scored_ux["respondents"][0]["n_quotes_withheld_unapproved"] == 3
    # Packaging also enforces strict boolean True even on tampered/hand-edited ux_scores.json
    ux_with_str_false = json.loads(json.dumps(scored_ux))
    ux_with_str_false["qualitative_quotes"].append(
        {"respondent_pseudonym": "RATER-01", "theme": "t5", "arm": "phy2", "quote": "LEAK", "approved_for_manuscript": "false"}
    )
    from bench.coauthor_study._io import sha256_json
    ux_with_str_false.pop("sha256", None)
    ux_with_str_false["sha256"] = sha256_json(ux_with_str_false)
    ux_file = tmp_path / "ux_str_false.json"
    ux_file.write_text(json.dumps(ux_with_str_false), encoding="utf-8")
    pkg = package_publication_bundle(tmp_path / "pkg_quotes", ux_scores_path=ux_file)
    assert [q["quote"] for q in pkg["ux_scores"]["qualitative_quotes"]] == ["Explicit boolean True quote"]

    # Finding #10: Adjudication scoring fails closed when seal_hmac_sha256 is missing!
    unsealed_key = {"schema": "adjudication_key.v1", "packet_sha256": "abc123", "items": {}}
    with pytest.raises(ValueError, match="missing required 'seal_hmac_sha256'"):
        score_adjudication({"packet_sha256": "abc123", "judgments": []}, unsealed_key)

    # Finding #13a: Accepted rerun_rehome proposal moves selected_global_rows into destination (not a new child)!
    pristine = {
        "sample_rate": 30000.0,
        "total_samples": 300000,
        "spike_times": [1000, 2000, 3000, 4000, 5000],
        "spike_clusters": [0, 0, 0, 1, 1],
        "labels": {0: "mua", 1: "good"},
        "cluster_ids": [0, 1],
    }
    rerun_prop = {
        "id": 99,
        "action": "split",
        "cluster": 0,
        "spike_idx": [0, 2],
        "outcome": "accepted",
        "args": {
            "action": "rerun_rehome",
            "plan": {
                "basis": {"donor": 0, "destination": 1},
                "selected_global_rows": [0, 2],
            },
        },
    }
    replayed = apply_proposals_to_pristine(pristine, [rerun_prop], accepted_only=True)
    assert replayed["spike_clusters"] == [1, 0, 1, 1, 1]
    assert replayed["cluster_ids"] == [0, 1]  # NO spurious child cluster 2 created!

    # Finding #13b: All-pending proposals.jsonl MUST NOT enter blinded adjudication or bio_impact as applied!
    sess_dir = _build_synthetic_session(tmp_path / "pending_test", "pend_sess", seed=707)
    s_dir = Path(sess_dir["sorrel_dir"])
    (s_dir / ".sorrel").mkdir(parents=True, exist_ok=True)
    (s_dir / ".sorrel" / "proposals.jsonl").write_text(
        json.dumps({"entry": "proposal", "id": 1, "action": "relabel", "cluster": 0, "label": "noise", "outcome": "pending"}) + "\n",
        encoding="utf-8",
    )
    sess_no_cache = {**sess_dir, "cached_arms": {}}
    _, adj_arms = _load_session_arms_for_adjudication(sess_no_cache)
    assert "sorrel_mcp" not in adj_arms
    bio_res = run_bio_impact_analysis({"sessions": [sess_no_cache]})
    assert "sorrel_mcp" not in bio_res["sessions"][0]["arm_metrics"]
    retro_res = run_retrospective_pipeline({"sessions": [sess_no_cache]}, tmp_path / "retro_pend", run_automated=False, n_bootstrap=20)
    assert retro_res["sessions"][0]["arm_status"]["sorrel_mcp"]["status"] == "unavailable"

    # Finding #18b & #19: Curator personal names pseudonymized; insufficient_washout excluded from canaries & inter-rater ceiling!
    pdir = Path(sess_dir["pristine_dir"])
    x_dir = tmp_path / "xover_elig"
    x_key = prepare_crossover_study(
        {
            "curators": ["Dr. Alice Smith", "Bob Jones"],
            "sessions": [
                {"session_id": "elig_fresh", "pristine_dir": str(pdir), "fresh_recording": True},
                {"session_id": "inelig_short", "pristine_dir": str(pdir), "fresh_recording": False, "washout_days": 5},
            ],
        },
        out_dir=x_dir,
        seed=17,
        inject_canaries=1,
    )
    for entry in x_key["assignments"]:
        wdir = Path(entry["workspace_dir"])
        write_cluster_group_tsv(wdir / "cluster_group.tsv", {0: "good", 1: "mua", 2: "mua", 3: "mua", 4: "noise", 5: "good"})
        if entry["assigned_arm"] == "phy2_manual":
            (wdir / "phy.log").write_text("10:00:00.000 [I] Move clusters [0] to good\n", encoding="utf-8")
        else:
            write_sorrel_journal_v3(
                wdir / "sorrel.journal",
                [{"Node": [1, None, "Human", 1_750_000_000_000, {"Relabel": [0, "SetGood"]}]}],
                baseline=1,
                n_clusters_0=6,
            )
            if entry["canaries"]:
                p_log = wdir / ".sorrel" / "proposals.jsonl"
                # Reject canaries on eligible sessions, ACCEPT canaries on insufficient_washout!
                desired = "rejected" if entry["familiarity_regime"] == "naive_first_pass" else "accepted"
                with open(p_log, "a", encoding="utf-8") as fh:
                    for can in entry["canaries"]:
                        fh.write(
                            json.dumps({"entry": "outcome", "id": can["proposal_id"], "outcome": desired, "at": 1750000010}) + "\n"
                        )
    scored_x = score_crossover_study(x_key, n_bootstrap=20, seed=42)
    scored_json = json.dumps(scored_x)
    assert "Alice Smith" not in scored_json
    assert "Bob Jones" not in scored_json
    for r in scored_x["runs"]:
        assert r["curator"].startswith("C-")
    # Eligible canary audit excludes insufficient_washout accepted canary (rejection rate == 1.0 if eligible canaries exist)
    if scored_x["canary_audit"]["total"] > 0:
        assert scored_x["canary_audit"]["rejection_rate"] == 1.0
        assert scored_x["canary_audit"]["accepted"] == 0
    # Inter-rater pairs must only come from eligible prospective runs
    inelig_pseudo = next(
        e["source_session_pseudonym"] for e in x_key["assignments"] if e["familiarity_regime"] == "insufficient_washout"
    )
    for pair in scored_x["inter_rater_pairs"]:
        assert pair["session_pseudonym"] != inelig_pseudo


def test_curation_json_overlay_v2_labels_and_sequential_steps(tmp_path: Path) -> None:
    """Verify native Sorrel v2 manual_labels.labels.quality and SequentialCuration replay."""
    from bench.coauthor_study._io import load_curation_json_overlay

    base_pristine = {
        "spike_times": [100, 200, 300, 400, 500, 600, 700, 800],
        "spike_clusters": [0, 0, 1, 1, 2, 2, 2, 2],
        "labels": {0: "mua", 1: "mua", 2: "good"},
        "cluster_ids": [0, 1, 2],
    }

    # Case 1: Native v2 labels-only document with nested labels.quality (and omitted quality -> unsorted)
    labels_only = tmp_path / "labels_v2.json"
    labels_only.write_text(
        json.dumps(
            {
                "format_version": "2",
                "unit_ids": [0, 1, 2],
                "label_definitions": {
                    "quality": {"label_options": ["good", "mua", "noise"], "exclusive": True},
                    "origin": {"label_options": ["Auto[ks4]", "Sorrel[Manual]"], "exclusive": True},
                },
                "manual_labels": [
                    {"unit_id": 0, "labels": {"origin": ["Auto[ks4]"], "quality": ["good"]}},
                    {"unit_id": 1, "labels": {"origin": ["Auto[ks4]"], "quality": ["noise"]}},
                    {"unit_id": 2, "labels": {"origin": ["Auto[ks4]"]}},
                ],
                "merges": [],
                "splits": [],
                "removed": [],
            }
        ),
        encoding="utf-8",
    )
    res_labels = load_curation_json_overlay(labels_only, base_pristine)
    assert res_labels["labels"] == {0: "good", 1: "noise", 2: "unsorted"}
    assert res_labels["spike_clusters"] == base_pristine["spike_clusters"]

    # Case 2: Native v2 SequentialCuration array: merge [0, 1] -> new_unit_id 0, split unit 2 -> [3, 4], then final labels
    seq_doc = tmp_path / "sequential_v2.json"
    seq_doc.write_text(
        json.dumps(
            [
                {
                    "format_version": "2",
                    "unit_ids": [0, 1, 2],
                    "label_definitions": {},
                    "manual_labels": [],
                    "merges": [{"unit_ids": [1, 0], "new_unit_id": 0}],
                    "splits": [
                        {
                            "unit_id": 2,
                            "mode": "indices",
                            "indices": [[0, 2]],
                            "new_unit_ids": [3, 4],
                        }
                    ],
                    "removed": [],
                },
                {
                    "format_version": "2",
                    "unit_ids": [0, 3, 4],
                    "label_definitions": {
                        "quality": {"label_options": ["good", "mua", "noise"], "exclusive": True},
                        "origin": {"label_options": ["Auto[ks4]", "Sorrel[Manual]"], "exclusive": True},
                    },
                    "manual_labels": [
                        {"unit_id": 0, "labels": {"origin": ["Sorrel[Manual]"], "quality": ["good"]}},
                        {"unit_id": 3, "labels": {"origin": ["Sorrel[Manual]"], "quality": ["mua"]}},
                        {"unit_id": 4, "labels": {"origin": ["Sorrel[Manual]"], "quality": ["noise"]}},
                    ],
                    "merges": [],
                    "splits": [],
                    "removed": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    res_seq = load_curation_json_overlay(seq_doc, base_pristine)
    assert res_seq["spike_clusters"] == [0, 0, 0, 0, 3, 4, 3, 4]
    assert res_seq["cluster_ids"] == [0, 3, 4]
    assert res_seq["labels"] == {0: "good", 3: "mua", 4: "noise"}


def test_hill_contamination_uses_adjacent_isi_violations_and_coincident_spikes() -> None:
    """Verify Hill estimate uses adjacent ISI violations (including coincident pairs), not all-pairs bursts."""
    from bench.coauthor_study._metrics import compute_refractory_metrics

    # 3-spike burst [0, 10, 20] + 97 well-separated spikes at 30 kHz (100 spikes over 100_000 samples = 10/3 s).
    # Adjacent violations (<45 samples): (0, 10) and (10, 20) -> 2 (all-pairs would count 3 -> 0.340909).
    times = [0, 10, 20] + [10_000 * (k + 1) for k in range(97)]
    res_100k = compute_refractory_metrics(times, total_samples=100_000, sample_rate=30_000.0)
    assert res_100k["hill_contamination_1p5ms"] == round(2.0 * (100_000.0 / 30_000.0) / (2.0 * (44.0 / 30_000.0) * 10_000.0), 6)
    assert res_100k["hill_contamination_1p5ms"] == 0.227273

    # Coincident pair [0, 0] + 98 well-separated spikes -> 1 adjacent violation (not 0)
    coinc_times = [0, 0] + [10_000 * (k + 1) for k in range(98)]
    res_coinc = compute_refractory_metrics(coinc_times, total_samples=100_000, sample_rate=30_000.0)
    assert res_coinc["hill_contamination_1p5ms"] == round(1.0 * (100_000.0 / 30_000.0) / (2.0 * (44.0 / 30_000.0) * 10_000.0), 6)
    assert res_coinc["hill_contamination_1p5ms"] == 0.113636


def test_codex_round2_regressions_replay_alignment_and_recording_staging(tmp_path: Path) -> None:
    """Verify decision-order proposal replay, unsorted split child init, exact-first alignment, and .dat staging."""
    from bench.coauthor_study._io import read_proposals_jsonl
    from bench.coauthor_study._metrics import _extract_merge_pairs_and_splits
    from bench.coauthor_study.extract_retrospective import apply_proposals_to_pristine
    from bench.coauthor_study.prepare_crossover import _anonymize_session_copy

    # 1. Decision-order proposal replay + unsorted split child
    prop_dir = tmp_path / "prop_sess"
    (prop_dir / ".sorrel").mkdir(parents=True)
    # Queue p1 (good) then p2 (noise) on unit 0, plus split p3 on good unit 1.
    # Accept p2 (noise) FIRST, then p1 (good) SECOND -> final label for unit 0 must be "good",
    # and split child of unit 1 (unit 2) must initialize as "unsorted" (not "good").
    (prop_dir / ".sorrel" / "proposals.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"entry": "proposal", "id": 1, "action": "relabel", "cluster": 0, "label": "good"}),
                json.dumps({"entry": "proposal", "id": 2, "action": "relabel", "cluster": 0, "label": "noise"}),
                json.dumps({"entry": "proposal", "id": 3, "action": "split", "cluster": 1, "spike_idx": [0, 1]}),
                json.dumps({"entry": "outcome", "id": 2, "outcome": "accepted", "at": 100}),
                json.dumps({"entry": "outcome", "id": 1, "outcome": "accepted", "at": 200}),
                json.dumps({"entry": "outcome", "id": 3, "outcome": "accepted", "at": 300}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pristine = {
        "spike_times": [10, 20, 30, 40, 50, 60],
        "spike_clusters": [0, 0, 1, 1, 1, 1],
        "labels": {0: "mua", 1: "good"},
        "cluster_ids": [0, 1],
    }
    props = read_proposals_jsonl(prop_dir)
    replayed = apply_proposals_to_pristine(pristine, props, accepted_only=True)
    assert replayed["labels"][0] == "good"
    assert replayed["labels"][1] == "good"
    assert replayed["labels"][2] == "unsorted"
    assert replayed["spike_clusters"] == [0, 0, 2, 2, 1, 1]

    # 2. Exact timestamp matching before tolerance alignment when rescue adds nearby spikes
    root_times = [100 * (k + 1) for k in range(10)]
    root_clusters = [0] * 10
    # Add 5 rescued spikes in unit 1, 10 samples (0.33 ms < 0.5 ms tol) before the first 5 pristine spikes.
    cur_times = [90, 100, 190, 200, 290, 300, 390, 400, 490, 500, 600, 700, 800, 900, 1000]
    cur_clusters = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
    merges, splits = _extract_merge_pairs_and_splits(
        root_clusters,
        cur_clusters,
        root_times=root_times,
        curated_times=cur_times,
        sample_rate=30_000.0,
    )
    assert merges == set()
    assert splits == {}

    # 3. _anonymize_session_copy stages the referenced source recording as <anon_code>.dat
    src_phy = tmp_path / "src_phy"
    src_phy.mkdir()
    src_dat = src_phy / "mouse42_secret.dat"
    src_dat.write_bytes(b"\x01\x02\x03\x04" * 64)
    (src_phy / "params.py").write_text(
        "dat_path = 'mouse42_secret.dat'\nn_channels_dat = 4\ndtype = 'int16'\noffset = 0\nsample_rate = 30000.0\nhp_filtered = True\n",
        encoding="utf-8",
    )
    write_npy(src_phy / "spike_times.npy", [10, 20, 30], dtype="<u8")
    write_npy(src_phy / "spike_clusters.npy", [0, 0, 1], dtype="<i4")
    write_npy(src_phy / "spike_templates.npy", [0, 0, 1], dtype="<i4")
    write_npy(src_phy / "amplitudes.npy", [1.0, 1.0, 1.0], dtype="<f4")

    dst_phy = tmp_path / "dst_xover"
    meta = _anonymize_session_copy(src_phy, dst_phy, "XOVER_01")
    staged = dst_phy / "XOVER_01.dat"
    assert staged.is_file()
    assert staged.read_bytes() == src_dat.read_bytes()
    assert meta["staged_recording"] == "XOVER_01.dat"
    assert meta["staged_recording_mode"] in ("hardlink", "symlink", "copy")
    assert "mouse42_secret" not in (dst_phy / "params.py").read_text(encoding="utf-8")


def test_copy_pristine_to_temp_preserves_relative_recording_access(tmp_path: Path) -> None:
    """Verify _copy_pristine_to_temp links raw recordings without copying bytes so Sorrel can open scratch dir."""
    from bench.coauthor_study.extract_retrospective import _copy_pristine_to_temp

    src = tmp_path / "pristine"
    src.mkdir()
    raw_file = src / "recording.dat"
    raw_file.write_bytes(b"\x10\x20\x30\x40" * 16)
    (src / "params.py").write_text(
        "dat_path = 'recording.dat'\nn_channels_dat = 2\ndtype = 'int16'\noffset = 0\nsample_rate = 30000.0\nhp_filtered = True\n",
        encoding="utf-8",
    )
    write_npy(src / "spike_times.npy", [10, 20], dtype="<u8")
    write_npy(src / "spike_clusters.npy", [0, 0], dtype="<i4")

    work = _copy_pristine_to_temp(src, tmp_path / "scratch")
    linked = work / "recording.dat"
    assert linked.is_file()
    assert linked.is_symlink() or linked.stat().st_ino == raw_file.stat().st_ino
    assert linked.read_bytes() == raw_file.read_bytes()


def test_codex_round3_removed_units_and_aligned_adjudication_evidence(tmp_path: Path) -> None:
    """Verify removed units filter spike-aligned arrays and adjudication evidence uses aligned correspondence."""
    from bench.coauthor_study._io import load_curation_json_overlay

    # 1. Removed units drop spikes across all spike-aligned arrays and labels
    base = {
        "spike_times": [100, 200, 300, 400],
        "spike_clusters": [0, 1, 0, 1],
        "amplitudes": [1.0, 2.0, 3.0, 4.0],
        "spike_templates": [0, 1, 0, 1],
        "labels": {0: "good", 1: "good"},
        "cluster_ids": [0, 1],
    }
    rem_doc = tmp_path / "removed.json"
    rem_doc.write_text(
        json.dumps(
            {
                "format_version": "2",
                "unit_ids": [0, 1],
                "label_definitions": {},
                "manual_labels": [],
                "merges": [],
                "splits": [],
                "removed": [1],
            }
        ),
        encoding="utf-8",
    )
    res = load_curation_json_overlay(rem_doc, base)
    assert res["cluster_ids"] == [0]
    assert res["spike_clusters"] == [0, 0]
    assert res["spike_times"] == [100, 300]
    assert res["amplitudes"] == [1.0, 3.0]
    assert res["spike_templates"] == [0, 0]
    assert res["labels"] == {0: "good"}

    # 2. Adjudication evidence selects aligned merged unit (0), not prepended rescued unit (2)
    from bench.coauthor_study._metrics import align_root_to_curated_spikes

    root_times = [100 * (k + 1) for k in range(20)]
    root_clusters = [0] * 10 + [1] * 10
    # Arm X merges roots 0 & 1 into cluster 0, and prepends 10 rescued spikes in cluster 2
    cur_times = [10 + k for k in range(10)] + root_times
    cur_clusters = [2] * 10 + [0] * 20
    r2c, _ = align_root_to_curated_spikes(
        root_clusters, cur_clusters, root_times=root_times, curated_times=cur_times, sample_rate=30_000.0
    )
    assert max(r2c[0].items(), key=lambda kv: len(kv[1]))[0] == 0
    assert max(r2c[1].items(), key=lambda kv: len(kv[1]))[0] == 0


def test_codex_round4_unrepresentable_curation_and_bio_events_reset(tmp_path: Path) -> None:
    """Verify sorrel_unrepresentable is rejected and bio_impact resets trial events per session."""
    from bench.coauthor_study._io import load_curation_json_overlay

    base = {
        "spike_times": [100, 200],
        "spike_clusters": [0, 0],
        "labels": {0: "good"},
        "cluster_ids": [0],
    }
    bad_doc = tmp_path / "unrep.json"
    bad_doc.write_text(
        json.dumps(
            {
                "format_version": "2",
                "unit_ids": [0],
                "label_definitions": {},
                "manual_labels": [],
                "merges": [],
                "splits": [],
                "removed": [],
                "sorrel_unrepresentable": ["AddSpikes: SpikeInterface curation documents cannot add spikes"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sorrel_unrepresentable"):
        load_curation_json_overlay(bad_doc, base)

    # Two sessions: first has events.tsv, second omits events_path -> second must report unavailable.
    s1 = tmp_path / "s1"
    s2 = tmp_path / "s2"
    for sd in (s1, s2):
        sd.mkdir()
        (sd / "params.py").write_text(
            "dat_path = 'x.dat'\nn_channels_dat = 2\ndtype = 'int16'\noffset = 0\nsample_rate = 30000.0\nhp_filtered = True\n",
            encoding="utf-8",
        )
        write_npy(sd / "spike_times.npy", [3000 * k for k in range(1, 31)], dtype="<u8")
        write_npy(sd / "spike_clusters.npy", [0] * 30, dtype="<i4")
        write_npy(sd / "spike_templates.npy", [0] * 30, dtype="<i4")
        write_npy(sd / "amplitudes.npy", [1.0] * 30, dtype="<f4")
        write_cluster_group_tsv(sd / "cluster_group.tsv", {0: "good"})
    ev_tsv = tmp_path / "events.tsv"
    ev_tsv.write_text("onset\n0.1\n0.5\n1.0\n1.5\n2.0\n", encoding="utf-8")

    res = run_bio_impact_analysis(
        {
            "sessions": [
                {"session_id": "with_events", "pristine_dir": str(s1), "events_path": str(ev_tsv)},
                {"session_id": "without_events", "pristine_dir": str(s2)},
            ]
        }
    )
    assert res["sessions"][0]["arm_metrics"]["uncurated"]["event_psth_and_mi"]["available"] is True
    assert res["sessions"][1]["arm_metrics"]["uncurated"]["event_psth_and_mi"]["available"] is False


def test_step4_queued_codex_fixes_replay_allocation_time_order_root_and_duration(tmp_path: Path) -> None:
    """Regression tests for all 4 coauthor_study PR #110 queued P2 fixes."""
    from bench.coauthor_study._io import load_phy_curation, read_npy_1d
    from bench.coauthor_study.bio_impact import analyze_stationarity_and_presence
    from bench.coauthor_study.extract_retrospective import (
        _copy_pristine_to_temp,
        apply_proposals_to_pristine,
    )

    # 1. Partial rerun_rehome advances next_id (mirroring native temporary split child),
    #    whereas whole-donor rerun_rehome stays allocation-free.
    pristine_partial = {
        "spike_times": [100, 200, 300, 400, 500, 600],
        "spike_clusters": [0, 0, 0, 1, 1, 1],
        "labels": {0: "mua", 1: "good"},
        "cluster_ids": [0, 1],
    }
    props_partial = [
        {
            "action": "split",
            "cluster": 0,
            "outcome": "accepted",
            "decision_seq": 1,
            "args": {
                "action": "rerun_rehome",
                "plan": {"basis": {"donor": 0, "destination": 1}, "selected_global_rows": [0]},
            },
        },
        {
            "action": "split",
            "cluster": 1,
            "spike_idx": [0],
            "outcome": "accepted",
            "decision_seq": 2,
        },
        {
            "action": "relabel",
            "cluster": 3,
            "label": "noise",
            "outcome": "accepted",
            "decision_seq": 3,
        },
    ]
    out_partial = apply_proposals_to_pristine(pristine_partial, props_partial, accepted_only=True)
    assert 3 in out_partial["cluster_ids"]
    assert 2 not in out_partial["cluster_ids"]
    assert out_partial["labels"][3] == "noise"

    props_whole = [
        {
            "action": "split",
            "cluster": 0,
            "outcome": "accepted",
            "decision_seq": 1,
            "args": {
                "action": "rerun_rehome",
                "plan": {"basis": {"donor": 0, "destination": 1}, "selected_global_rows": [0, 1, 2]},
            },
        },
        {
            "action": "split",
            "cluster": 1,
            "spike_idx": [0],
            "outcome": "accepted",
            "decision_seq": 2,
        },
    ]
    out_whole = apply_proposals_to_pristine(pristine_partial, props_whole, accepted_only=True)
    assert 2 in out_whole["cluster_ids"]
    assert 3 not in out_whole["cluster_ids"]

    # 2. Split indices resolve in chronological spike_times order even when file rows are unsorted.
    unsorted_pristine = {
        "spike_times": [300, 100, 200],
        "spike_clusters": [0, 0, 0],
        "labels": {0: "good"},
        "cluster_ids": [0],
    }
    out_sorted_split = apply_proposals_to_pristine(
        unsorted_pristine,
        [{"action": "split", "cluster": 0, "spike_idx": [0], "outcome": "accepted"}],
        accepted_only=True,
    )
    # Index 0 in time-sorted order is sample 100 (row 1), NOT sample 300 (row 0).
    assert out_sorted_split["spike_clusters"] == [0, 1, 0]

    # 3. _copy_pristine_to_temp materializes reconstructed pristine spike_clusters and strips
    #    curated cluster_group.tsv / cluster_info.tsv.
    phy_fallback = tmp_path / "phy2_curated"
    phy_fallback.mkdir()
    (phy_fallback / "params.py").write_text(
        "dat_path = 'rec.dat'\nn_channels_dat = 2\ndtype = 'int16'\noffset = 0\nsample_rate = 1000.0\nhp_filtered = True\n",
        encoding="utf-8",
    )
    # 10 s at 1 kHz, 2 channels, int16 = 40,000 bytes; spikes only in the first second (0..960).
    (phy_fallback / "rec.dat").write_bytes(b"\x00" * (10_000 * 2 * 2))
    write_npy(phy_fallback / "spike_times.npy", [100, 300, 600, 960], dtype="<u8")
    write_npy(phy_fallback / "spike_templates.npy", [0, 0, 1, 1], dtype="<i4")
    write_npy(phy_fallback / "spike_clusters.npy", [0, 0, 0, 0], dtype="<i4")
    write_cluster_group_tsv(phy_fallback / "cluster_group.tsv", {0: "good"})
    (phy_fallback / "cluster_info.tsv").write_text("cluster_id\tgroup\n0\tgood\n", encoding="utf-8")

    reconstructed = load_phy_curation(phy_fallback, use_templates_as_clusters=True)
    assert reconstructed["spike_clusters"] == [0, 0, 1, 1]
    work = _copy_pristine_to_temp(phy_fallback, tmp_path / "scratch", pristine=reconstructed)
    assert [int(x) for x in read_npy_1d(work / "spike_clusters.npy")] == [0, 0, 1, 1]
    assert not (work / "cluster_group.tsv").exists()
    assert not (work / "cluster_info.tsv").exists()

    # 4. Recording duration derived from raw .dat byte size (10,000 samples, NOT 961) + overrides.
    assert reconstructed["total_samples"] == 10_000
    assert reconstructed["total_samples_source"] == "raw_recording"
    stat = analyze_stationarity_and_presence(
        reconstructed, unit_ids=[0, 1], n_epochs=10
    )
    assert stat["presence_ratio_distribution"]["median"] == pytest.approx(0.1)

    overridden = load_phy_curation(phy_fallback, duration_s_override=20.0)
    assert overridden["total_samples"] == 20_000
    assert overridden["total_samples_source"] == "duration_override"

    # Removing raw file falls back to spike_times max + 1.
    (phy_fallback / "rec.dat").unlink()
    fallback_dur = load_phy_curation(phy_fallback)
    assert fallback_dur["total_samples"] == 961
    assert fallback_dur["total_samples_source"] == "spike_times_fallback"


def test_pr112_codex_adjudication_fallback_and_explicit_pristine_labels(tmp_path: Path) -> None:
    """Regression tests for PR #112 Codex review findings (P1 adjudication guard + P2 pristine labels)."""
    from bench.coauthor_study._io import load_phy_curation, write_cluster_group_tsv
    from bench.coauthor_study.adjudicate_discordances import _load_session_arms_for_adjudication
    from bench.coauthor_study.extract_retrospective import _copy_pristine_to_temp

    # 1. Explicit pristine directory keeps its genuine cluster_group.tsv in live automated workspaces.
    explicit_pristine = tmp_path / "explicit_pristine"
    explicit_pristine.mkdir()
    (explicit_pristine / "params.py").write_text(
        "dat_path = 'rec.dat'\nn_channels_dat = 2\ndtype = 'int16'\noffset = 0\nsample_rate = 30000.0\nhp_filtered = True\n",
        encoding="utf-8",
    )
    write_npy(explicit_pristine / "spike_times.npy", [100, 200, 300, 400], dtype="<u8")
    write_npy(explicit_pristine / "spike_clusters.npy", [0, 0, 1, 1], dtype="<i4")
    write_npy(explicit_pristine / "spike_templates.npy", [0, 0, 1, 1], dtype="<i4")
    write_cluster_group_tsv(explicit_pristine / "cluster_group.tsv", {0: "good", 1: "mua"})

    pristine_explicit = load_phy_curation(explicit_pristine, use_templates_as_clusters=False)
    assert pristine_explicit["reconstructed_from_templates"] is False
    work_explicit = _copy_pristine_to_temp(
        explicit_pristine, tmp_path / "scratch_explicit", pristine=pristine_explicit
    )
    assert (work_explicit / "cluster_group.tsv").is_file()
    assert "good" in (work_explicit / "cluster_group.tsv").read_text(encoding="utf-8")

    # 2. _load_session_arms_for_adjudication does NOT overwrite cached sorrel_auto with sorrel_mcp
    #    replay, still reconstructs uncached sorrel_mcp, and works when sorrel_dir is omitted.
    cached_auto = tmp_path / "cached_auto.json"
    cached_auto.write_text(
        json.dumps(
            {
                "format_version": "2",
                "unit_ids": [0, 1],
                "label_definitions": {"quality": {"name": "quality", "label_options": ["good", "mua", "noise"], "multi_label": False}},
                "manual_labels": [{"unit_id": 0, "labels": {"quality": ["noise"]}}, {"unit_id": 1, "labels": {"quality": ["good"]}}],
                "merges": [],
                "splits": [],
                "removed": [],
            }
        ),
        encoding="utf-8",
    )
    sorrel_dir = tmp_path / "sorrel_curated"
    sorrel_dir.mkdir()
    (sorrel_dir / ".sorrel").mkdir()
    (sorrel_dir / ".sorrel" / "proposals.jsonl").write_text(
        json.dumps({"entry": "proposal", "id": 1, "action": "relabel", "cluster": 0, "label": "mua"}) + "\n"
        + json.dumps({"entry": "outcome", "id": 1, "outcome": "accepted"}) + "\n",
        encoding="utf-8",
    )
    write_npy(sorrel_dir / "spike_clusters.npy", [0, 0, 1, 1], dtype="<i4")
    write_cluster_group_tsv(sorrel_dir / "cluster_group.tsv", {0: "mua", 1: "mua"})

    _, arms_with_sorrel = _load_session_arms_for_adjudication(
        {
            "pristine_dir": str(explicit_pristine),
            "sorrel_dir": str(sorrel_dir),
            "cached_arms": {"sorrel_auto": str(cached_auto)},
        }
    )
    assert arms_with_sorrel["sorrel_auto"]["labels"][0] == "noise"
    assert arms_with_sorrel["sorrel_mcp"]["labels"][0] == "mua"

    # Cached-only session without sorrel_dir must not crash on read_proposals_jsonl(None).
    _, arms_cached_only = _load_session_arms_for_adjudication(
        {
            "pristine_dir": str(explicit_pristine),
            "cached_arms": {"sorrel_auto": str(cached_auto)},
        }
    )
    assert arms_cached_only["sorrel_auto"]["labels"][0] == "noise"
    assert "sorrel_mcp" not in arms_cached_only
