"""Comprehensive test suite for Regimes 1-3, Ablations, Holdout Hygiene, and DANDI Audit Gates."""

from __future__ import annotations

import http.server
import itertools
import json
import random
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from bench.ablations.encodings import (
    audit_predicate_flips,
    encode_brief_mdl_sax,
    encode_raw_json,
    encode_text_table,
    quantise_decision_lossless,
    thresholds_for_metric,
)
from bench.ablations.model_clients import (
    DEFAULT_MODEL_CATALOG,
    ModelSpec,
    OpenAICompatibleClient,
    PrivacyBoundaryError,
    assert_offline_local_endpoint,
    is_private_local_endpoint,
    simulate_model_curation,
)
from bench.ablations.run_ablations import build_ablation_fixtures, run_ablation_suite
from bench.ablations.visual_probe import (
    extract_png_visual_features,
    render_offscreen_plot_png,
    verify_png_bytes,
)
from bench.dandi_audit.gates import (
    compute_multisegment_refractory_metrics,
    detect_intra_epoch_silent_dropout,
    lag_pair_samples_exact,
    verify_duplicate_vs_multishank,
    verify_sample_clock_scaling,
)
from bench.dandi_audit.manifest import CURATED_DANDI_MANIFEST
from bench.dandi_audit.overlay import (
    verify_overlay_journal_chain,
    write_non_destructive_overlay,
)
from bench.dandi_audit.run_dandi_showcase import (
    run_dandi_showcase,
    validate_dandi_audit_summary,
    wilson_ci,
)
from bench.regimes.arms import (
    ALL_SEVEN_ARMS,
    BOMBCELL_PUBLISHED_DEFAULTS,
    UnitRefineModel,
    run_arm,
)
from bench.regimes.ground_truth import (
    build_regime1_fixture_cases,
    evaluate_regime1,
)
from bench.regimes.hygiene import (
    BenchmarkHygieneError,
    HoldoutGuard,
    HoldoutLockedError,
    IsolationViolationError,
    RegimeStore,
    RunReceipt,
    SplitLeakageError,
    assert_isolated_write_path,
    assert_no_holdout_leak_in_payload,
    compute_scorer_provenance,
    utc_now_iso,
)
from bench.regimes.multirater_np import (
    build_regime2_fixture_cases,
    evaluate_regime2,
    ingest_multicurator_manifests,
    ingest_multirater_table,
)
from bench.regimes.run_regimes import run_all_regimes, validate_regime_eval_summary
from bench.regimes.scorer import (
    AlignmentError,
    StatisticalValidityError,
    cohens_kappa,
    compute_consensus_labels,
    compute_human_inter_rater_ceiling,
    count_matching_spikes,
    fleiss_kappa,
    holm_bonferroni_adjust,
    hungarian_max_weight_matching,
    paired_permutation_test,
    score_ground_truth_curation,
    score_rescue,
    stratified_bootstrap_ci,
    validate_spike_alignment,
    validate_unit_id_bijection,
)
from bench.regimes.tetrode_recovery import (
    _propose_v7_robust_cleanup,
    _propose_v9_axis_mixture,
    build_regime3_fixture_cases,
    evaluate_regime3,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ===========================================================================
# 1. Isolation, 3-Blind Hygiene, Holdout Lock & Immutability Triggers
# ===========================================================================


class TestHygieneAndHoldoutGuard:
    def test_refuses_mutating_historical_bench_artifacts(self) -> None:
        with pytest.raises(IsolationViolationError):
            assert_isolated_write_path(REPO_ROOT / "bench" / "results.sqlite")
        with pytest.raises(IsolationViolationError):
            assert_isolated_write_path(REPO_ROOT / "bench" / "variants" / "v9-axis-mixture" / "new.md")

    def test_holdout_guard_aborts_before_reading_holdout_truth(self, tmp_path: Path, isolated_guard: HoldoutGuard) -> None:
        sealed_file = tmp_path / ".sealed" / "holdout_session.json"
        sealed_file.parent.mkdir(parents=True, exist_ok=True)
        sealed_file.write_text('{"gt_units": {"1": [100, 200]}}', encoding="utf-8")

        loader_calls = 0

        def spy_loader() -> dict:
            nonlocal loader_calls
            loader_calls += 1
            return json.loads(sealed_file.read_text(encoding="utf-8"))

        # 1. Attempting holdout without unlock=True MUST abort before touching loader/file!
        with pytest.raises(HoldoutLockedError):
            isolated_guard.load_truth("holdout", spy_loader, unlock=False, reason="valid reason text")
        assert loader_calls == 0
        assert isolated_guard.truth_reads_blocked == 1
        assert isolated_guard.store.holdout_query_count() == 0

        # 2. Attempting holdout with unlock=True but missing/short reason MUST ALSO abort before reading!
        with pytest.raises(HoldoutLockedError):
            isolated_guard.load_truth("holdout", spy_loader, unlock=True, reason="   ")
        with pytest.raises(HoldoutLockedError):
            isolated_guard.load_truth("holdout", spy_loader, unlock=True, reason="short")
        assert loader_calls == 0
        assert isolated_guard.truth_reads_blocked == 3
        assert isolated_guard.store.holdout_query_count() == 0

        # 3. Valid unlock + reason reads holdout truth & records immutable audit row!
        loaded = isolated_guard.load_truth(
            "holdout", spy_loader, unlock=True, reason="Pre-publication sealed holdout check #1"
        )
        assert loader_calls == 1
        assert loaded["gt_units"]["1"] == [100, 200]

        entry = isolated_guard.record_holdout_evaluation(
            regime="regime1_ground_truth",
            unlock=True,
            reason="Pre-publication sealed holdout check #1",
            baseline_arm="bombcell",
            candidate_arm="sorrel_mcp",
            n_sessions=3,
            aggregate={"delta_sua_recall_08": 0.25},
            sealed_session_ids=["r1-holdout-secret-01"],
        )
        assert entry["query_seq"] == 1
        assert isolated_guard.store.holdout_query_count() == 1
        chain_ok, errs = isolated_guard.store.verify_holdout_audit_chain()
        assert chain_ok and errs == []

    def test_holdout_evaluation_aborts_before_reading_sealed_files_end_to_end(self, tmp_path: Path) -> None:
        store = RegimeStore(tmp_path / "regimes_results.sqlite")
        guard = HoldoutGuard(store)
        sealed_dir = tmp_path / ".sealed"
        raw_cases = build_regime1_fixture_cases(split="holdout", sorters=("kilosort4",), benchmarks=("mearec_static_384",), sealed_dir=sealed_dir)

        read_count = 0

        def make_spy(orig_loader):
            def _wrapped():
                nonlocal read_count
                read_count += 1
                return orig_loader()
            return _wrapped

        from dataclasses import replace

        spied_cases = [replace(c, truth_loader=make_spy(c.truth_loader)) for c in raw_cases]

        with pytest.raises(HoldoutLockedError):
            evaluate_regime1(
                split="holdout",
                unlock_holdout=False,
                reason="",
                guard=guard,
                cases=spied_cases,
            )
        assert read_count == 0
        assert store.holdout_query_count() == 0

        # Valid unlock reads holdout, appends immutable ledger row, and leaks zero session IDs.
        res = evaluate_regime1(
            split="holdout",
            unlock_holdout=True,
            reason="Verified holdout evaluation for publication Figure 3",
            guard=guard,
            cases=spied_cases,
            n_boot=200,
            n_perm=400,
        )
        assert read_count == len(spied_cases)
        assert store.holdout_query_count() == 1
        assert res["holdout_audit_entry"] is not None
        assert_no_holdout_leak_in_payload(res, [c.session.session_id for c in spied_cases])

    def test_sqlite_immutability_triggers_block_tampering(self, isolated_guard: HoldoutGuard) -> None:
        store = isolated_guard.store
        isolated_guard.record_holdout_evaluation(
            regime="regime1_ground_truth",
            unlock=True,
            reason="Immutable ledger test entry",
            baseline_arm="bombcell",
            candidate_arm="sorrel_mcp",
            n_sessions=2,
            aggregate={"delta": 0.12},
        )
        prov = compute_scorer_provenance()
        store.record_receipt(
            RunReceipt(
                receipt_id="rcpt-001",
                timestamp_utc=utc_now_iso(),
                regime="regime1_ground_truth",
                split="dev",
                arm="bombcell",
                session_id="dev-s01",
                recording_fingerprint="fp-abc",
                root_state_hash="rh-123",
                scorer_version=prov["scorer_version"],
                scorer_sha256=prov["scorer_sha256"],
                sorrel_rev=prov["sorrel_rev"],
                calibrated_on_split="published_default",
                metrics={"sua_discovery_recall_08": 0.75},
            )
        )

        con = sqlite3.connect(str(store.db_path))
        try:
            with pytest.raises(sqlite3.DatabaseError, match="immutable"):
                con.execute("UPDATE holdout_audit_ledger SET reason = 'tampered'")
            with pytest.raises(sqlite3.DatabaseError, match="immutable"):
                con.execute("DELETE FROM holdout_audit_ledger")
            with pytest.raises(sqlite3.DatabaseError, match="immutable"):
                con.execute("UPDATE run_receipts SET arm = 'tampered'")
            with pytest.raises(sqlite3.DatabaseError, match="immutable"):
                con.execute("DELETE FROM run_receipts")
        finally:
            con.close()

    def test_cross_split_fingerprint_and_subject_leakage_blocked(self, isolated_store: RegimeStore) -> None:
        isolated_store.register_session(
            session_id="dev-01",
            regime="regime1_ground_truth",
            split="dev",
            recording_fingerprint="dup-fp-999",
            subject_id="mouse-A",
            n_spikes=1000,
            n_roots=10,
            n_channels=384,
            truth_hash="th-1",
        )
        # Same recording fingerprint in holdout -> MUST raise SplitLeakageError
        with pytest.raises(SplitLeakageError, match="fingerprint"):
            isolated_store.register_session(
                session_id="hold-01",
                regime="regime1_ground_truth",
                split="holdout",
                recording_fingerprint="dup-fp-999",
                subject_id="mouse-B",
                n_spikes=1000,
                n_roots=10,
                n_channels=384,
                truth_hash="th-2",
            )
        # Different fingerprint but same subject in holdout -> MUST raise SplitLeakageError
        with pytest.raises(SplitLeakageError, match="Subject"):
            isolated_store.register_session(
                session_id="hold-02",
                regime="regime1_ground_truth",
                split="holdout",
                recording_fingerprint="distinct-fp-888",
                subject_id="mouse-A",
                n_spikes=1000,
                n_roots=10,
                n_channels=384,
                truth_hash="th-3",
            )

    def test_calibration_on_holdout_forbidden(self) -> None:
        with pytest.raises(SplitLeakageError):
            UnitRefineModel(calibrated_on_split="holdout")
        model = UnitRefineModel(calibrated_on_split="published_default")
        with pytest.raises(SplitLeakageError):
            model.fit([({"n_spikes": 500}, "good")], source_split="holdout")


# ===========================================================================
# 2. Row-Alignment (v7 Guard), Unit-ID Bijection & Scorer Mathematics
# ===========================================================================


class TestScorerAndAlignment:
    def test_v7_simultaneous_spike_row_swap_detected(self) -> None:
        # Rows 1 and 2 are simultaneous spikes at sample_index=5000 on different channels/amplitudes.
        gt_rows = [0, 1, 2, 3]
        gt_times = [1000, 5000, 5000, 9000]
        gt_fps = [(10, 100), (12, 140), (88, 65), (10, 95)]

        # Valid re-ordering that preserves explicit row_ids passes!
        perm_rows = [0, 2, 1, 3]
        perm_times = [1000, 5000, 5000, 9000]
        perm_fps = [(10, 100), (88, 65), (12, 140), (10, 95)]
        mapping = validate_spike_alignment(
            pred_row_ids=perm_rows,
            pred_times=perm_times,
            gt_row_ids=gt_rows,
            gt_times=gt_times,
            pred_fingerprints=perm_fps,
            gt_fingerprints=gt_fps,
        )
        assert mapping[1] == 2 and mapping[2] == 1

        # v7-class bug: timestamps match (both 5000!) after sorting, sequential row_ids reassigned,
        # but the two simultaneous spikes silently swapped rows -> fingerprints catch it immediately!
        swapped_fps = [(10, 100), (88, 65), (12, 140), (10, 95)]
        with pytest.raises(AlignmentError, match="Simultaneous-spike row misalignment"):
            validate_spike_alignment(
                pred_row_ids=[0, 1, 2, 3],
                pred_times=[1000, 5000, 5000, 9000],
                gt_row_ids=gt_rows,
                gt_times=gt_times,
                pred_fingerprints=swapped_fps,
                gt_fingerprints=gt_fps,
            )

    def test_sparse_unit_id_bijection_and_orphan_detection(self) -> None:
        # Sparse non-contiguous si_unit_ids must work cleanly.
        clusters = [17, 17, 42, 109, 42]
        labels = {17: "good", 42: "mua", 109: "noise"}
        uid_map = {17: 1001, 42: 2005, 109: 3099}
        counts = validate_unit_id_bijection(clusters, labels, uid_map)
        assert counts == {17: 2, 42: 2, 109: 1}

        # Non-bijective map (two clusters collide onto same external ID) raises AlignmentError.
        with pytest.raises(AlignmentError, match="Non-bijective"):
            validate_unit_id_bijection(clusters, labels, {17: 999, 42: 999, 109: 3099})

        # Orphan cluster ID in spike_clusters missing from unit_labels raises AlignmentError.
        with pytest.raises(AlignmentError, match="Orphan cluster IDs"):
            validate_unit_id_bijection([17, 777], labels)

    def test_hungarian_matches_bruteforce_optimum_on_rectangular_matrices(self) -> None:
        rng = random.Random(42)
        for rows, cols in ((3, 5), (5, 3), (4, 4), (1, 4), (4, 1)):
            mat = [[round(rng.random(), 4) for _ in range(cols)] for _ in range(rows)]
            h_pairs = hungarian_max_weight_matching(mat)
            h_total = sum(w for _, _, w in h_pairs)

            # Brute force over all injective assignments of min(rows, cols)
            best_bf = 0.0
            if rows <= cols:
                for perm in itertools.permutations(range(cols), rows):
                    best_bf = max(best_bf, sum(mat[r][perm[r]] for r in range(rows)))
            else:
                for perm in itertools.permutations(range(rows), cols):
                    best_bf = max(best_bf, sum(mat[perm[c]][c] for c in range(cols)))
            assert abs(h_total - best_bf) < 1e-9

    def test_ground_truth_metrics_false_merge_oversplit_and_rescue(self) -> None:
        # 3 GT units:
        #   GT 10: matched cleanly by Pred 100 (accuracy = 1.0)
        #   GT 20 & GT 30: falsely merged together into Pred 200 -> false_merge!
        #   GT 40: over-split into Pred 300 & Pred 301 -> oversplit_fragmentation_index > 0!
        gt = {
            10: [1000 * k for k in range(1, 51)],
            20: [1000 * k + 100 for k in range(1, 51)],
            30: [1000 * k + 300 for k in range(1, 51)],
            40: [1000 * k + 600 for k in range(1, 51)],
        }
        pred = {
            100: [1000 * k + 1 for k in range(1, 51)],  # 100% match to GT 10
            200: sorted(gt[20] + gt[30]),               # false merge of GT 20 + GT 30
            300: gt[40][:25],                           # over-split half 1 of GT 40
            301: gt[40][25:],                           # over-split half 2 of GT 40
            999: [500000 + 200 * k for k in range(40)], # pure FP noise unit labeled "good"
        }
        labels = {100: "good", 200: "good", 300: "good", 301: "good", 999: "good"}
        sc = score_ground_truth_curation(gt_units=gt, pred_units=pred, pred_labels=labels, delta_samples=12)

        assert sc.n_gt_units == 4
        assert sc.n_gt_discovered_08 == 1
        assert sc.sua_discovery_recall_08 == pytest.approx(0.25)
        assert sc.n_false_merge_units == 1
        assert sc.false_merge_rate == pytest.approx(1 / 5)
        assert sc.oversplit_fragmentation_index > 0.0
        # False-positive unit 999 must penalize macro precision!
        assert sc.spike_precision_macro < 0.85

        # Rescue scoring test: unit 50 has 30/50 spikes pre-rescue (acc=0.60), rescue adds 18 TP + 2 FP.
        gt_r = {50: [1000 * k for k in range(1, 51)]}
        pre_r = {500: gt_r[50][:30]}
        rescued = gt_r[50][30:48] + [999111, 999222]
        post_r = {500: sorted(pre_r[500] + rescued)}
        r_metrics = score_rescue(
            gt_units=gt_r,
            pre_rescue_units=pre_r,
            post_rescue_units=post_r,
            rescued_spikes_by_unit={500: rescued},
            pred_labels_post={500: "good"},
            delta_samples=12,
        )
        assert r_metrics["n_dropped_gt_spikes"] == 20
        assert r_metrics["n_rescued_tp"] == 18
        assert r_metrics["n_rescued_fp"] == 2
        assert r_metrics["rescue_recall"] == pytest.approx(18 / 20)
        assert r_metrics["rescue_fdr"] == pytest.approx(2 / 20)
        assert r_metrics["units_promoted_above_08"] == 1


# ===========================================================================
# 3. Statistical Test Validity
# ===========================================================================


class TestStatisticalValidity:
    def test_stratified_bootstrap_ci_and_edge_cases(self) -> None:
        # n=1 MUST report ci_valid=False with warning rather than fabricating a CI.
        ci1 = stratified_bootstrap_ci([0.85], ["s1"], n_boot=300)
        assert ci1["ci_valid"] is False
        assert ci1["warning"] == "insufficient_n_for_ci"

        # All-singleton strata have zero within-stratum degrees of freedom -> ci_valid=False!
        ci_sing = stratified_bootstrap_ci([0.7, 0.8, 0.9], ["s1", "s2", "s3"], n_boot=300)
        assert ci_sing["ci_valid"] is False
        assert ci_sing["warning"] == "all_strata_singletons_zero_df"

        vals = [0.70, 0.74, 0.72, 0.76, 0.88, 0.90, 0.86, 0.92]
        strata = ["a", "a", "a", "a", "b", "b", "b", "b"]
        ci = stratified_bootstrap_ci(vals, strata, n_boot=1000, seed=123)
        assert ci["ci_valid"] is True
        assert ci["ci_lo"] <= ci["point_estimate"] <= ci["ci_hi"]
        assert ci["strata_counts"] == {"a": 4, "b": 4}
        # Deterministic replay
        ci_rep = stratified_bootstrap_ci(vals, strata, n_boot=1000, seed=123)
        assert ci == ci_rep

    def test_paired_permutation_exact_and_monte_carlo_and_id_guard(self) -> None:
        # Exact mode (n=8 <= 14): strictly positive constant shift gives exact two-sided p = 2 / 2^8.
        a = [0.50] * 8
        b = [0.70] * 8
        ids = [f"s{i}" for i in range(8)]
        res = paired_permutation_test(a, b, pair_ids_a=ids, pair_ids_b=ids)
        assert res["method"] == "exact"
        assert res["n_permutations"] == 256
        assert res["p_value"] == pytest.approx(2.0 / 256.0, abs=1e-6)
        assert res["observed_delta"] == pytest.approx(0.20)

        # Identical values -> p_value == 1.0
        res_zero = paired_permutation_test(a, a, pair_ids_a=ids, pair_ids_b=ids)
        assert res_zero["p_value"] == 1.0
        assert res_zero["observed_delta"] == 0.0

        # Misaligned pair IDs MUST raise AlignmentError!
        with pytest.raises(AlignmentError, match="misaligned"):
            paired_permutation_test(a, b, pair_ids_a=ids, pair_ids_b=list(reversed(ids)))

        # Monte Carlo mode (n=18 > 14): Phipson-Smyth valid p >= 1/(n_perm + 1) > 0
        a_mc = [0.40 + 0.01 * i for i in range(18)]
        b_mc = [x + 0.15 for x in a_mc]
        res_mc = paired_permutation_test(a_mc, b_mc, n_perm=999, seed=7)
        assert res_mc["method"] == "monte_carlo"
        assert res_mc["p_value"] == pytest.approx(1.0 / 1000.0, abs=1e-6)

        # Holm-Bonferroni adjustment
        adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.50])
        assert adj == [0.004, 0.06, 0.08, 0.5]

    def test_kappa_and_loro_ceiling_edge_cases(self) -> None:
        # Degenerate all-same-class marginals must NOT divide by zero!
        k_deg = cohens_kappa(["good"] * 5, ["good"] * 5)
        assert k_deg["kappa"] == 1.0
        assert k_deg["degenerate_marginals"] is True

        # Multi-rater ceiling & disputed tie handling (2 vs 2 tie excluded from majority!).
        raters = {
            "r1": {1: "good", 2: "good", 3: "mua", 4: "noise", 5: "good"},
            "r2": {1: "good", 2: "good", 3: "mua", 4: "noise", 5: "good"},
            "r3": {1: "good", 2: "mua", 3: "mua", 4: "noise", 5: "mua"},
            "r4": {1: "good", 2: "mua", 3: "mua", 4: "noise", 5: "good"},
        }
        cons = compute_consensus_labels(raters, [1, 2, 3, 4, 5])
        assert 2 in cons["disputed_unit_ids"]
        assert 2 not in cons["majority"]
        assert set(cons["intersection"].keys()) == {1, 3, 4}

        ceil = compute_human_inter_rater_ceiling(raters, [1, 2, 3, 4, 5])
        assert 0.0 < ceil["pairwise_cohens_kappa_mean"] <= 1.0
        assert 0.0 < ceil["fleiss_kappa"] <= 1.0
        assert len(ceil["loro_details"]) == 4


# ===========================================================================
# 4. Regimes 1, 2, 3 End-to-End Verification
# ===========================================================================


class TestThreeRegimes:
    def test_regime1_seven_arms_and_rescue_on_identical_roots(self, isolated_guard: HoldoutGuard) -> None:
        cases = build_regime1_fixture_cases(
            split="dev",
            sorters=("kilosort4", "dartsort", "lupin"),
            benchmarks=("mearec_static_384", "mearec_drifting_384", "hybrid_injected_np"),
        )
        res = evaluate_regime1(split="dev", guard=isolated_guard, cases=cases, n_boot=300, n_perm=1000)

        for arm in ALL_SEVEN_ARMS:
            assert arm in res["arms"]
        assert "sorrel_mcp_propose_only" in res["arms"]
        assert "sorrel_mcp_direct" in res["arms"]

        # Fairness check: published Bombcell & UnitRefine baselines recover clean units strongly (>0.30 recall)
        bc_rec = res["arms"]["bombcell"]["metrics"]["sua_discovery_recall_08"]["point_estimate"]
        ur_rec = res["arms"]["unitrefine"]["metrics"]["sua_discovery_recall_08"]["point_estimate"]
        mcp_rec = res["arms"]["sorrel_mcp"]["metrics"]["sua_discovery_recall_08"]["point_estimate"]
        rerun_rec = res["arms"]["sorrel_mcp_rehome_rerun"]["metrics"]["sua_discovery_recall_08"]["point_estimate"]

        assert bc_rec >= 0.30
        assert ur_rec >= 0.30
        # Sorrel MCP beats static labelers by resolving drift merges & separable splits!
        assert mcp_rec > bc_rec
        assert mcp_rec > ur_rec
        # Rehome + rerun + rescue unlocks entangled under-splits & dropped collision units!
        assert rerun_rec > mcp_rec

        # Rescue metrics present with high recall and bounded FDR.
        rescue = res["arms"]["sorrel_mcp_rehome_rerun"]["rescue"]
        assert rescue is not None
        assert rescue["rescue_recall"]["point_estimate"] > 0.65
        assert rescue["rescue_fdr"]["point_estimate"] < 0.20
        assert rescue["total_units_promoted_above_08"] >= 1

        # Verify unassessable_no_anchors rerun root was strictly rejected!
        sample_out = run_arm("sorrel_mcp_rehome_rerun", cases[0].session, enable_rescue=True)
        rejected_reruns = [a for a in sample_out.actions if a["op"] == "rehome_rerun_rejected"]
        assert len(rejected_reruns) >= 1
        assert "unassessable_no_anchors" in rejected_reruns[0]["reasons"]

    def test_regime2_multirater_ingestion_and_human_ceiling(self, tmp_path: Path, isolated_guard: HoldoutGuard) -> None:
        # Test CSV/TSV ingestion & multi-curator JSON manifest ingestion.
        tsv_path = tmp_path / "unitrefine_labels.tsv"
        tsv_path.write_text(
            "unit_id\tcurator_a\tcurator_b\tcurator_c\n"
            "10\tgood\tsua\tgood\n"
            "25\tmua\tmua\tgood\n"
            "41\tnoise\tartifact\tnoise\n",
            encoding="utf-8",
        )
        ingested = ingest_multirater_table(tsv_path)
        assert ingested["curator_a"][10] == "good"
        assert ingested["curator_b"][10] == "good"
        assert ingested["curator_b"][41] == "noise"

        m1 = tmp_path / "c1.json"
        m2 = tmp_path / "c2.json"
        m1.write_text(json.dumps({"unit_labels": {"10": "good", "25": "mua"}}), encoding="utf-8")
        m2.write_text(json.dumps({"unit_labels": {"10": "good", "25": "noise"}}), encoding="utf-8")
        jm = ingest_multicurator_manifests({"c1": m1, "c2": m2})
        assert jm["c1"][10] == "good" and jm["c2"][25] == "noise"

        # Full Regime 2 evaluation relative to inter-human ceiling.
        res = evaluate_regime2(split="dev", guard=isolated_guard, n_boot=300, n_perm=1000)
        ceil = res["human_inter_rater_ceiling"]
        assert 0.55 <= ceil["pairwise_cohens_kappa"]["point_estimate"] <= 0.99
        assert 0.55 <= ceil["fleiss_kappa"]["point_estimate"] <= 0.99
        assert 0.65 <= ceil["loro_sua_f1"]["point_estimate"] <= 0.99

        # Every arm has explicit ceiling-normalized metrics!
        for arm in ALL_SEVEN_ARMS:
            m = res["arms"][arm]["metrics"]
            assert m["vs_individual_humans_kappa"]["point_estimate"] is not None
            assert m["vs_majority_sua_f1"]["point_estimate"] is not None
            assert m["vs_intersection_sua_f1"]["point_estimate"] is not None
            assert m["kappa_ratio_to_human_pairwise"]["point_estimate"] is not None

    def test_regime3_tetrode_geometric_ceiling_and_rehome_rerun_unlock(self, tmp_path: Path) -> None:
        store = RegimeStore(tmp_path / "r3.sqlite")
        guard = HoldoutGuard(store)

        res_dev = evaluate_regime3(split="dev", guard=guard, n_boot=300, n_perm=1000)
        c = res_dev["ceilings"]
        whole = c["whole_root_oracle_recall"]["point_estimate"]
        v7 = c["v7_robust_cleanup_ceiling"]["point_estimate"]
        v9 = c["v9_axis_mixture_ceiling"]["point_estimate"]
        static_u = c["static_1d_pca_union_ceiling"]["point_estimate"]
        rerun = c["rehome_rerun_recall"]["point_estimate"]

        # Reproduces the exact v4-v9 scientific hierarchy:
        # whole_root (~0.375) == v7 radial cleanup < v9 1D axis mixture (~0.625) < rehome+rerun (~0.95-1.0)!
        assert whole < v9
        assert v7 == pytest.approx(whole, abs=0.05)
        assert rerun > static_u
        assert c["unlocked_over_static_1d_pca"]["point_estimate"] > 0.25
        # Dev-only feature-oracle present on dev...
        assert c["dev_only_feature_oracle_1d"] is not None

        # ...and strictly DISABLED (`None`) on holdout!
        res_hold = evaluate_regime3(
            split="holdout",
            unlock_holdout=True,
            reason="Confirming tetrode recovery holdout ceiling without feature oracle",
            guard=guard,
            n_boot=200,
            n_perm=500,
            sealed_dir=tmp_path / ".sealed",
        )
        assert res_hold["ceilings"]["dev_only_feature_oracle_1d"] is None
        assert res_hold["ceilings"]["rehome_rerun_recall"]["point_estimate"] > res_hold["ceilings"]["static_1d_pca_union_ceiling"]["point_estimate"]


# ===========================================================================
# 5. Representation, Modality & Open-Weight Model Ablation Suite
# ===========================================================================


class TestAblations:
    def test_brief_mdl_sax_is_decision_lossless_and_compresses_tokens(self) -> None:
        # Edge values sitting immediately adjacent to RPV=0.10 threshold!
        assert float(quantise_decision_lossless(0.0985, thresholds_for_metric("rp_contamination"))) < 0.10
        assert float(quantise_decision_lossless(0.1015, thresholds_for_metric("rp_contamination"))) > 0.10

        fixtures = build_ablation_fixtures(split="dev", n_sessions=2, units_per_session=50)
        qc = fixtures[0].unit_qc
        e_json = encode_raw_json(qc)
        e_tsv = encode_text_table(qc)
        e_brief = encode_brief_mdl_sax(qc)

        # Decision-lossless guarantee: ZERO predicate flips on brief_mdl_sax!
        assert e_json.predicate_flip_count == 0
        assert e_tsv.predicate_flip_count == 0
        assert e_brief.predicate_flip_count == 0

        # Substantial token compression over raw JSON and unquantised TSV!
        assert e_brief.estimated_tokens < e_tsv.estimated_tokens < e_json.estimated_tokens
        assert e_json.estimated_tokens / e_brief.estimated_tokens >= 3.0

        # Negative control: naive 2-sigfig rounding FLIPS predicates near thresholds!
        e_lossy = encode_brief_mdl_sax(qc, lossy_fixed_sigfigs=2)
        assert e_lossy.predicate_flip_count > 0

    def test_visual_probe_png_validity_and_modality_ablation(self) -> None:
        fixtures = build_ablation_fixtures(split="dev", n_sessions=2, units_per_session=40)
        uid = fixtures[0].borderline_unit_ids[0]
        vp = render_offscreen_plot_png(uid, fixtures[0].unit_qc[uid])
        ok, w, h = verify_png_bytes(vp.png_bytes)
        assert ok is True
        assert (w, h) == (640, 480)
        assert vp.vision_tokens == 425
        assert vp.base64_data_uri().startswith("data:image/png;base64,")

    def test_local_open_weight_privacy_boundary_and_mock_openai_endpoint(self) -> None:
        assert is_private_local_endpoint("http://127.0.0.1:8000/v1/chat/completions") is True
        assert is_private_local_endpoint("http://localhost:11434/v1/chat/completions") is True
        assert is_private_local_endpoint("http://10.0.0.5:8080/v1/chat/completions") is True
        assert is_private_local_endpoint("https://api.openai.com/v1/chat/completions") is False

        with pytest.raises(PrivacyBoundaryError):
            assert_offline_local_endpoint("https://api.openai.com/v1/chat/completions")

        # Spin up a real localhost OpenAI-compatible HTTP server to test OpenAICompatibleClient end-to-end.
        class _MockHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                resp = {
                    "id": "chatcmpl-local-test",
                    "usage": {"prompt_tokens": 310, "completion_tokens": 42},
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"unit_labels": {"10": "good", "11": "mua"}, "merges": []}),
                            }
                        }
                    ],
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = http.server.HTTPServer(("127.0.0.1", 0), _MockHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            local_spec = next(m for m in DEFAULT_MODEL_CATALOG if m.model_tier == "local_open_weight")
            client = OpenAICompatibleClient(
                local_spec, endpoint_url=f"http://127.0.0.1:{port}/v1/chat/completions"
            )
            enc = encode_brief_mdl_sax({10: {"n_spikes": 500, "rp_contamination": 0.01, "composite_quality": 0.9}, 11: {"n_spikes": 500, "rp_contamination": 0.25, "composite_quality": 0.4}})
            res = client.curate(enc)
            assert res.cost_usd == 0.0
            assert res.privacy_mode == "offline_local"
            assert res.input_tokens == 310
            assert res.output_tokens == 42
            assert res.predicted_labels == {10: "good", 11: "mua"}
        finally:
            server.shutdown()
            server.server_close()

    def test_full_ablation_suite_logs_all_three_orthogonal_factors(self, isolated_guard: HoldoutGuard) -> None:
        res = run_ablation_suite(split="dev", guard=isolated_guard, n_boot=200)
        assert res["encoding_ablation"]["compression_ratio_raw_json_vs_brief"] >= 3.0
        assert res["encoding_ablation"]["variants"]["brief_mdl_sax"]["total_predicate_flips"] == 0
        assert "text_only" in res["modality_ablation"]["variants"]
        assert "multimodal_png_probe" in res["modality_ablation"]["variants"]
        # Multimodal adds vision tokens & improves or preserves F1 on visually borderline units.
        mod_text = res["modality_ablation"]["variants"]["text_only"]
        mod_vis = res["modality_ablation"]["variants"]["multimodal_png_probe"]
        assert mod_vis["mean_vision_tokens"] > 0
        assert mod_vis["curation_f1"]["point_estimate"] >= mod_text["curation_f1"]["point_estimate"]

        # Every local open-weight model logs exact $0.00 cost & offline_local privacy!
        locals_list = res["model_tier_privacy_ablation"]["local_open_weight"]
        assert len(locals_list) >= 4
        for entry in locals_list:
            assert entry["mean_cost_usd"] == 0.0
            assert entry["privacy_mode"] == "offline_local"
            assert entry["offline_viable"] is True
            assert entry["curation_f1"]["point_estimate"] >= 0.80


# ===========================================================================
# 6. Public DANDI Archive Audit & Double-Verification Gates
# ===========================================================================


class TestDandiAudit:
    def test_gate1_blocks_lfp_clock_trap_and_sample_scale_errors(self) -> None:
        # 1. LFP clock (1250 Hz) with 20 kHz empirical sub-0.2ms ISIs -> MUST block!
        g1_lfp = verify_sample_clock_scaling(
            inferred_rate_hz=1250.0,
            declared_ap_rate_hz=None,
            declared_lfp_rate_hz=1250.0,
            units_resolution_hz=None,
            declared_duration_s=180.0,
            unit_spike_times_s={1: [1.0, 1.0001, 1.5, 2.0]},
        )
        assert g1_lfp.passed is False
        assert g1_lfp.status == "clock_scaling_mismatch_blocked"

        # 2. Samples mistaken for seconds (max_ts = 6,000,000 >> 200 s duration) -> MUST block!
        g1_samples = verify_sample_clock_scaling(
            inferred_rate_hz=30000.0,
            declared_ap_rate_hz=30000.0,
            declared_lfp_rate_hz=2500.0,
            units_resolution_hz=30000.0,
            declared_duration_s=200.0,
            unit_spike_times_s={1: [30000.0, 60000.0, 6000000.0]},
        )
        assert g1_samples.passed is False

        # 3. Clean verified 30 kHz AP clock -> PASSES!
        g1_ok = verify_sample_clock_scaling(
            inferred_rate_hz=30000.0,
            declared_ap_rate_hz=30000.0,
            declared_lfp_rate_hz=2500.0,
            units_resolution_hz=30000.0,
            declared_duration_s=200.0,
            unit_spike_times_s={1: [0.1, 0.25, 0.40, 0.65]},
        )
        assert g1_ok.passed is True
        assert g1_ok.verified_sample_rate_hz == 30000.0

    def test_gate2_exact_multisegment_lag_exposure_and_inter_epoch_gap_exclusion(self) -> None:
        # 1. Exact discrete lag_pair_samples_exact matches brute-force pair counting!
        intervals = [(10, 25), (30, 42), (45, 50)]
        edge = 8
        exact = lag_pair_samples_exact(intervals, edge)
        samples = sorted(s for lo, hi in intervals for s in range(lo, hi))
        bf = sum(
            1
            for i in range(len(samples))
            for j in range(i + 1, len(samples))
            if 1 <= samples[j] - samples[i] < edge
        )
        assert exact == bf

        # 2. Multi-segment exposure: two 120s epochs separated by a 900s unrecorded sleep break!
        epochs = [(0.0, 120.0), (1020.0, 1140.0)]
        # Regular 5 Hz train in both epochs -> 900s unrecorded break MUST NOT flag silent dropout!
        clean_ts = [i * 0.2 for i in range(1, 599)] + [1020.0 + i * 0.2 for i in range(1, 599)]
        drop_clean = detect_intra_epoch_silent_dropout(clean_ts, epochs)
        assert drop_clean["has_silent_dropout"] is False
        assert drop_clean["longest_inter_epoch_unrecorded_gap_s"] == pytest.approx(900.0)
        assert drop_clean["longest_intra_epoch_gap_s"] < 1.0

        # Boundary spikes at 119.9995s and 120.0002s across adjacent disjoint epochs MUST NOT count as RPV!
        adj_epochs = [(0.0, 120.0), (120.0, 240.0)]
        boundary_ts = [i * 0.5 for i in range(1, 239)] + [119.9995, 120.0002] + [120.0 + i * 0.5 for i in range(2, 239)]
        ref_b = compute_multisegment_refractory_metrics(boundary_ts, adj_epochs, tau_r_s=0.0015)
        assert ref_b["within_epoch_adjacent_viols"] == 0
        assert ref_b["cross_boundary_pairs_excluded"] == 1

        # Multi-segment exposure physics check:
        # Under Hill/Llobet x = v * T / (N^2 * tau_r), naive single-span T_naive = 1140s
        # OVERESTIMATES contamination by 4.75x compared to true recorded T_rec = 240s!
        # With 1 mild violation on 1196 spikes across 240s, true multi-segment RPV is
        # clean (~0.058 <= 0.10), whereas naive 1140s span falsely inflates it to > 0.30!
        mild_viol = sorted(clean_ts + [clean_ts[100] + 0.0010])
        ref_c = compute_multisegment_refractory_metrics(mild_viol, epochs, tau_r_s=0.0015)
        assert ref_c["recorded_duration_s"] == pytest.approx(240.0)
        assert ref_c["naive_span_s"] == pytest.approx(1140.0)
        assert ref_c["rp_contamination_multisegment"] < 0.10
        assert ref_c["rp_contamination_naive_span"] > 0.25
        assert ref_c["rp_contamination_naive_span"] > 2.5 * ref_c["rp_contamination_multisegment"]

        # Genuine intra-epoch 60s silent dropout IS caught!
        dropout_ts = [t for t in clean_ts if not (30.0 <= t <= 90.0)]
        drop_real = detect_intra_epoch_silent_dropout(dropout_ts, epochs)
        assert drop_real["has_silent_dropout"] is True
        assert drop_real["longest_intra_epoch_gap_s"] >= 59.0

    def test_gate3_distinguishes_multishank_concatenation_from_genuine_duplicates(self) -> None:
        epochs = [(0.0, 240.0)]
        base = [0.5 + i * 0.25 for i in range(800)]
        echoes = [t + 0.00015 for t in base[::5]]

        # Case A: Cross-probe / cross-shank concatenation -> MUST suppress false duplicate flag!
        events_cross = sorted([(t, "probeA", 0) for t in base] + [(t, "probeB", 1) for t in echoes])
        g3_cross = verify_duplicate_vs_multishank(
            spike_times_s=[e[0] for e in events_cross],
            epochs_s=epochs,
            spike_probe_ids=[e[1] for e in events_cross],
            spike_shank_ids=[e[2] for e in events_cross],
            declared_probe_ids=["probeA", "probeB"],
            declared_shank_ids=[0, 1],
            footprint_span_um=2000.0,
        )
        assert g3_cross["is_multishank_concatenation"] is True
        assert g3_cross["verified_duplicate_artifact"] is False
        assert g3_cross["false_positive_suppressed"] is True

        # Case B: Same-probe, same-shank <0.5 ms sorting duplicates -> MUST verify!
        events_same = sorted([(t, "probeA", 0) for t in base] + [(t, "probeA", 0) for t in echoes])
        g3_same = verify_duplicate_vs_multishank(
            spike_times_s=[e[0] for e in events_same],
            epochs_s=epochs,
            spike_probe_ids=[e[1] for e in events_same],
            spike_shank_ids=[e[2] for e in events_same],
            declared_probe_ids=["probeA"],
            declared_shank_ids=[0],
            footprint_span_um=55.0,
        )
        assert g3_same["is_multishank_concatenation"] is False
        assert g3_same["verified_duplicate_artifact"] is True
        assert g3_same["same_shank_dup_pairs"] == len(echoes)

    def test_dandi_showcase_end_to_end_and_figure5_schema(self, tmp_path: Path) -> None:
        summary = run_dandi_showcase(overlay_root=tmp_path / "overlays")
        ok, errs = validate_dandi_audit_summary(summary)
        assert ok and errs == []

        # Gate 1 blocked DANDI:000067 (LFP clock trap) with ZERO unit flags!
        blocked = [a for a in summary["assets"] if a["dandiset_id"] == "000067"]
        assert len(blocked) == 1
        assert blocked[0]["audit_status"] == "gate1_clock_mismatch_blocked"
        assert sum(blocked[0]["issue_counts"].values()) == 0

        # Gate 2 corrected multi-segment exposure on DANDI:000939 A3711 (no bogus inter-epoch dropout!)
        a3711 = next(a for a in summary["assets"] if "A3711" in a["asset_id"])
        assert a3711["issue_counts"]["silent_dropout_epochs"] == 0
        assert a3711["issue_counts"]["refractory_contaminated_good"] >= 1
        assert a3711["multisegment_exposure_corrected_units"] >= 1

        # Gate 3 suppressed false-positive multi-probe concatenation on DANDI:000021
        # while still catching the genuine same-shank duplicate unit!
        allen = next(a for a in summary["assets"] if a["dandiset_id"] == "000021")
        assert allen["multishank_false_positives_suppressed"] >= 1
        assert allen["issue_counts"]["duplicate_spikes"] == 1
        assert allen["issue_counts"]["oversplit_drift_pairs"] == 0  # bogus cross-probe pair rejected!

        # Verify non-destructive local .sorrel overlay journals + curation_audit.json exist, are pinned,
        # and never expose local absolute filesystem paths in the serialized receipt!
        ov_root = tmp_path / "overlays"
        for asset in summary["assets"]:
            assert not Path(asset["overlay_journal_path"]).is_absolute()
            assert not Path(asset["curation_audit_path"]).is_absolute()
            jpath = ov_root / asset["overlay_journal_path"]
            apath = ov_root / asset["curation_audit_path"]
            assert jpath.is_file()
            assert apath.is_file()
            card = json.loads(apath.read_text(encoding="utf-8"))
            assert card["schema"] == "sorrel.curation_audit/v1"
            assert card["dandi_asset_pin"]["asset_sha256"] == asset["asset_sha256"]
            assert card["dandi_asset_pin"]["asset_etag"] == asset["asset_etag"]
            assert card["dandi_asset_pin"]["non_destructive"] is True
        # All 4 prevalence categories detected across the curated manifest!
        prev = summary["prevalence_summary"]
        assert prev["duplicate_spikes"]["count"] >= 3
        assert prev["refractory_contaminated_good"]["count"] >= 4
        assert prev["silent_dropout_epochs"]["count"] >= 2
        assert prev["oversplit_drift_pairs"]["count"] >= 2


# ===========================================================================
# 7. Unified Figure 3 Schema & CLI Holdout Guard Smoke Tests
# ===========================================================================


class TestSchemasAndCli:
    def test_run_all_regimes_emits_valid_figure3_summary(self, tmp_path: Path) -> None:
        db_path = tmp_path / "regimes_results.sqlite"
        summary = run_all_regimes(split="dev", db_path=db_path, n_boot=200, n_perm=500)
        ok, errs = validate_regime_eval_summary(summary)
        assert ok and errs == []
        assert summary["provenance"]["holdout_query_count"] == 0
        assert summary["provenance"]["holdout_audit_chain_valid"] is True

    def test_cli_holdout_guard_rejects_locked_and_logs_valid_unlock(self, tmp_path: Path) -> None:
        db_path = tmp_path / "cli_regimes.sqlite"
        out_path = tmp_path / "summary.json"

        # Locked holdout CLI invocation MUST fail non-zero!
        locked = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "bench" / "regimes" / "ground_truth.py"),
                "--split",
                "holdout",
                "--db",
                str(db_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert locked.returncode != 0
        assert "HoldoutLockedError" in (locked.stderr + locked.stdout)

        # Valid holdout unlock CLI invocation succeeds & appends immutable audit row!
        unlocked = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "bench" / "regimes" / "ground_truth.py"),
                "--split",
                "holdout",
                "--unlock-holdout",
                "--reason",
                "CLI acceptance test audited holdout query",
                "--db",
                str(db_path),
                "--n-boot",
                "200",
                "--n-perm",
                "400",
                "--out",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert unlocked.returncode == 0, unlocked.stderr
        assert out_path.is_file()
        store = RegimeStore(db_path)
        assert store.holdout_query_count() == 1
        chain_ok, errs = store.verify_holdout_audit_chain()
        assert chain_ok and errs == []

        # CLI smoke test for DANDI audit showcase
        dandi_out = tmp_path / "dandi_audit.json"
        dandi_run = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "bench" / "dandi_audit" / "run_dandi_showcase.py"),
                "--overlay-dir",
                str(tmp_path / "dandi_overlays"),
                "--out",
                str(dandi_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dandi_run.returncode == 0, dandi_run.stderr
        ok, errs = validate_dandi_audit_summary(json.loads(dandi_out.read_text(encoding="utf-8")))
        assert ok and errs == []


# ===========================================================================
# 6. Adversarial Review Regression Guards (All 29 EOC Review Findings)
# ===========================================================================


class TestAdversarialReviewRegressions:
    def test_split_mismatch_and_holdout_ablation_guards(self, tmp_path: Path) -> None:
        store = RegimeStore(tmp_path / "reg.sqlite")
        guard = HoldoutGuard(store)
        r1_ho = build_regime1_fixture_cases(
            split="holdout",
            sorters=("kilosort4",),
            benchmarks=("mearec_static_384",),
            sealed_dir=tmp_path / ".sealed_r1",
        )
        with pytest.raises(SplitLeakageError):
            evaluate_regime1(split="dev", guard=guard, cases=r1_ho)

        r2_ho = build_regime2_fixture_cases(split="holdout", sealed_dir=tmp_path / ".sealed_r2")
        with pytest.raises(SplitLeakageError):
            evaluate_regime2(split="dev", guard=guard, cases=r2_ho)

        r3_ho = build_regime3_fixture_cases(split="holdout", sealed_dir=tmp_path / ".sealed_r3")
        with pytest.raises(SplitLeakageError):
            evaluate_regime3(split="dev", guard=guard, cases=r3_ho)

        # Ablations MUST reject holdout even when store/guard are None!
        ab_ho = build_ablation_fixtures(split="holdout", n_sessions=2)
        with pytest.raises(HoldoutLockedError):
            run_ablation_suite(split="holdout", unlock_holdout=False, reason="", fixtures=ab_ho)
        with pytest.raises(SplitLeakageError):
            run_ablation_suite(split="dev", fixtures=ab_ho, n_boot=200)

        # Authorized holdout ablation appends an immutable holdout audit ledger row!
        ab_res = run_ablation_suite(
            split="holdout",
            unlock_holdout=True,
            reason="Audited holdout ablation regression check",
            store=store,
            guard=guard,
            fixtures=ab_ho,
            models=DEFAULT_MODEL_CATALOG[:2],
            encodings=("brief_mdl_sax",),
            modalities=("text_only",),
            n_boot=200,
        )
        assert ab_res["split"] == "holdout"
        assert store.holdout_query_count() == 1
        ok, errs = store.verify_holdout_audit_chain()
        assert ok and errs == []

    def test_cross_regime_subject_and_calibration_fingerprint_leakage_blocked(self, tmp_path: Path) -> None:
        store = RegimeStore(tmp_path / "leak.sqlite")
        guard = HoldoutGuard(store)
        # Cross-regime subject straddling dev & holdout MUST raise SplitLeakageError!
        store.register_session(
            session_id="r1_dev_s1",
            regime="regime1_ground_truth",
            split="dev",
            recording_fingerprint="fp_r1_dev_1",
            subject_id="shared_mouse_99",
            sorter="kilosort4",
            n_spikes=100,
            n_roots=2,
            n_channels=384,
            truth_hash="th_r1_dev_1",
        )
        with pytest.raises(SplitLeakageError):
            store.register_session(
                session_id="r2_ho_s1",
                regime="regime2_multirater_np",
                split="holdout",
                recording_fingerprint="fp_r2_ho_1",
                subject_id="shared_mouse_99",
                sorter="kilosort4",
                n_spikes=100,
                n_roots=2,
                n_channels=384,
                truth_hash="th_r2_ho_1",
            )

        # Calibration dev case sharing subject_id with holdout case MUST raise SplitLeakageError!
        from dataclasses import replace

        r1_ho = build_regime1_fixture_cases(
            split="holdout",
            sorters=("kilosort4",),
            benchmarks=("mearec_static_384",),
            sealed_dir=tmp_path / ".sealed_ho",
        )
        r1_dev = build_regime1_fixture_cases(
            split="dev",
            sorters=("kilosort4",),
            benchmarks=("mearec_static_384",),
            sealed_dir=tmp_path / ".sealed_dev",
        )
        leaky_dev = [
            replace(
                r1_dev[0],
                session=replace(r1_dev[0].session, subject_id=r1_ho[0].session.subject_id),
            )
        ]
        store2 = RegimeStore(tmp_path / "leak2.sqlite")
        guard2 = HoldoutGuard(store2)
        with pytest.raises(SplitLeakageError):
            evaluate_regime1(
                split="holdout",
                unlock_holdout=True,
                reason="Testing calibration subject leakage",
                guard=guard2,
                cases=r1_ho,
                dev_cases_for_calibration=leaky_dev,
                n_boot=200,
                n_perm=400,
            )

    def test_holdout_ledger_immutability_reason_scrub_and_failed_read_logging(self, tmp_path: Path) -> None:
        db_path = tmp_path / "audit.sqlite"
        store = RegimeStore(db_path)
        guard = HoldoutGuard(store)
        r1_ho = build_regime1_fixture_cases(
            split="holdout",
            sorters=("kilosort4",),
            benchmarks=("mearec_static_384",),
            sealed_dir=tmp_path / ".sealed",
        )
        sealed_sid = r1_ho[0].session.session_id

        # Unlock reason leaking a sealed session ID MUST be rejected!
        with pytest.raises(SplitLeakageError):
            evaluate_regime1(
                split="holdout",
                unlock_holdout=True,
                reason=f"Checking {sealed_sid} holdout",
                guard=guard,
                cases=r1_ho,
                n_boot=200,
                n_perm=400,
            )
        assert store.holdout_query_count() == 0

        # Authorized holdout run that crashes AFTER reading truth (n_boot=1) MUST still log audit row!
        with pytest.raises(StatisticalValidityError):
            evaluate_regime1(
                split="holdout",
                unlock_holdout=True,
                reason="Intentional post-read failure test",
                guard=guard,
                cases=r1_ho,
                n_boot=1,
                n_perm=400,
            )
        assert store.holdout_query_count() == 1
        ok, errs = store.verify_holdout_audit_chain()
        assert ok and errs == []

        # INSERT OR REPLACE into holdout_audit_ledger MUST be blocked by recursive_triggers + triggers!
        conn = store._connect()
        try:
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO holdout_audit_ledger (
                        query_seq, query_id, timestamp_utc, regime, split, reason,
                        scorer_version, scorer_sha256, n_sessions, prev_hash, entry_hash
                    ) VALUES (1, 'fake', '2026-01-01T00:00:00Z', 'r1', 'holdout', 'tamper', 'v', 'h', 1, 'GENESIS', 'bad')
                    """
                )
        finally:
            conn.close()

    def test_sealed_truth_tampering_detected_on_load(self, tmp_path: Path) -> None:
        store = RegimeStore(tmp_path / "tamper.sqlite")
        guard = HoldoutGuard(store)
        sealed_dir = tmp_path / ".sealed"
        cases = build_regime1_fixture_cases(
            split="holdout",
            sorters=("kilosort4",),
            benchmarks=("mearec_static_384",),
            sealed_dir=sealed_dir,
        )
        # Tamper with the sealed truth JSON file on disk without updating expected hash!
        sealed_files = list(sealed_dir.rglob("*.json"))
        assert sealed_files
        data = json.loads(sealed_files[0].read_text(encoding="utf-8"))
        data["gt_units"]["99999"] = [100, 200, 300]
        sealed_files[0].write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(BenchmarkHygieneError):
            evaluate_regime1(
                split="holdout",
                unlock_holdout=True,
                reason="Testing tampered sealed truth hash check",
                guard=guard,
                cases=cases,
                n_boot=200,
                n_perm=400,
            )

    def test_isolation_guard_blocks_cli_and_overlay_protected_writes(self) -> None:
        # Direct overlay write into bench/variants MUST raise IsolationViolationError.
        with pytest.raises(IsolationViolationError):
            write_non_destructive_overlay(
                overlay_root=REPO_ROOT / "bench" / "variants" / "v9-axis-mixture",
                asset=CURATED_DANDI_MANIFEST[0],
                verified_sample_rate_hz=30000.0,
                recorded_duration_s=100.0,
                n_channels=384,
                n_units=1,
                n_spikes=100,
                label_counts={"good": 1, "mua": 0, "noise": 0},
                verified_findings=[],
                gates_summary={"gate1_sample_clock": {"passed": True}},
            )
        # CLI --out targeting bench/results.sqlite MUST fail with IsolationViolationError.
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "bench" / "dandi_audit" / "run_dandi_showcase.py"),
                "--out",
                str(REPO_ROOT / "bench" / "results.sqlite"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "IsolationViolationError" in (proc.stderr + proc.stdout)

    def test_v7_end_to_end_alignment_catch_and_regime2_external_map_merge(self, tmp_path: Path) -> None:
        # 1. End-to-end v7 bug: swapping two simultaneous-timestamp spike rows in Regime 3!
        store3 = RegimeStore(tmp_path / "r3_v7.sqlite")
        guard3 = HoldoutGuard(store3)
        r3_cases = build_regime3_fixture_cases(split="dev", sealed_dir=tmp_path / ".sealed_r3")
        sess = r3_cases[0].session
        # Find two rows with identical spike_time or swap two distinct rows while matching timestamps.
        from dataclasses import replace

        swapped_ids = list(sess.spike_row_ids)
        swapped_fps = list(sess.spike_fingerprints)
        swapped_times = list(sess.spike_times)
        # Inject a simultaneous pair at indices 0 and 1 in session only (keeping times sorted!).
        swapped_ids[0], swapped_ids[1] = swapped_ids[1], swapped_ids[0]
        swapped_fps[0], swapped_fps[1] = swapped_fps[1], swapped_fps[0]
        corrupted_case = replace(
            r3_cases[0],
            session=replace(
                sess,
                spike_row_ids=swapped_ids,
                spike_fingerprints=swapped_fps,
                spike_times=swapped_times,
            ),
        )
        with pytest.raises(AlignmentError):
            evaluate_regime3(split="dev", guard=guard3, cases=[corrupted_case], n_boot=200, n_perm=400)

        # 2. Regime 2 with external unit_id_map AND a valid merge candidate!
        store2 = RegimeStore(tmp_path / "r2_map.sqlite")
        guard2 = HoldoutGuard(store2)
        r2_cases = build_regime2_fixture_cases(split="dev", sealed_dir=tmp_path / ".sealed_r2")
        c0 = r2_cases[0]
        truth0 = c0.truth_loader()
        uids = sorted(c0.session.unit_qc.keys())
        # Construct a valid bijective external unit_id_map (shifted +1000) and a qualifying merge!
        ext_map = {u: u + 1000 for u in uids}
        remapped_raters = {
            r: {ext_map[u]: lbl for u, lbl in rmap.items()}
            for r, rmap in truth0.rater_labels.items()
        }
        from bench.regimes.multirater_np import MultiRaterTruthBundle
        from bench.regimes.hygiene import sha256_json

        # Pick two clear_good units (majority == "good") to merge via a synthetic valid merge candidate.
        maj_map = compute_consensus_labels(truth0.rater_labels, uids)["majority"]
        good_uids = [u for u in uids if maj_map.get(u) == "good"][:2]
        merge_cand = {
            "unit_a": good_uids[0],
            "unit_b": good_uids[1],
            "template_cosine": 0.94,
            "ccg_dip_z": -3.1,
            "ccg_sync_z": 0.4,
            "merged_rp_contamination": 0.02,
            "merged_presence_ratio": 0.96,
            "merged_amp_cutoff": 0.02,
            "merged_longest_silent_gap": 0.04,
            "merged_qc": dict(c0.session.unit_qc[good_uids[0]]),
        }
        remapped_truth = MultiRaterTruthBundle(
            session_id=truth0.session_id,
            split="dev",
            rater_labels=remapped_raters,
            truth_hash=sha256_json({"session_id": truth0.session_id, "rater_labels": remapped_raters}),
        )
        patched_c0 = replace(
            c0,
            session=replace(c0.session, unit_id_map=ext_map, merge_candidates=[merge_cand]),
            truth_loader=lambda t=remapped_truth: t,
        )
        res2 = evaluate_regime2(
            split="dev",
            guard=guard2,
            cases=[patched_c0] + list(r2_cases[1:]),
            n_boot=200,
            n_perm=400,
        )
        mcp_metrics = res2["arms"]["sorrel_mcp"]["metrics"]
        assert "vs_loro_folds_sua_f1" in mcp_metrics
        assert mcp_metrics["vs_majority_sua_f1"]["point_estimate"] > 0.5

    def test_scorer_duplicates_macro_f1_rescue_and_permutation_guards(self) -> None:
        # 1. Duplicate row_ids inside a unit OR across units raise AlignmentError!
        with pytest.raises(AlignmentError):
            score_ground_truth_curation(
                gt_units={1: [10, 20]},
                pred_units={1: [10, 10]},
                pred_labels={1: "good"},
                match_mode="exact_row_id",
            )
        with pytest.raises(AlignmentError):
            score_ground_truth_curation(
                gt_units={1: [10, 20]},
                pred_units={1: [10, 20], 2: [20, 30]},
                pred_labels={1: "good", 2: "mua"},
                match_mode="exact_row_id",
            )
        # Extra noise unit prevents exact_match=True!
        sc_extra = score_ground_truth_curation(
            gt_units={1: [10, 20]},
            pred_units={1: [10, 20], 2: [30, 40]},
            pred_labels={1: "good", 2: "noise"},
            match_mode="exact_row_id",
            gt_all_units_for_exact={1: [10, 20]},
            gt_all_labels_for_exact={1: "good"},
        )
        assert sc_extra.exact_match is False

        # 2. spike_f1_macro MUST equal true arithmetic mean of per-unit F1s (0.2, not 0.55)!
        # Unit 1: tp=1, fn=9, fp=0 -> P=1.0, R=0.1, F1=2/11 (~0.181818)
        # Unit 2: tp=1, fn=0, fp=9 -> P=0.1, R=1.0, F1=2/11 (~0.181818)
        # Mean P = 0.55, Mean R = 0.55 -> wrong harmonic mean would be 0.55! True macro F1 = 2/11 = 0.181818!
        sc_f1 = score_ground_truth_curation(
            gt_units={
                1: [100 * k for k in range(1, 11)],
                2: [50000],
            },
            pred_units={
                10: [100],
                20: [50000] + [60000 + 100 * k for k in range(9)],
            },
            pred_labels={10: "good", 20: "good"},
            delta_samples=5,
        )
        assert sc_f1.spike_f1_macro == pytest.approx(2.0 / 11.0, abs=1e-4)

        # 3. score_rescue honors pred_labels_pre AND excludes already-present pre-rescue spikes!
        r_sc = score_rescue(
            gt_units={1: [1000 * k for k in range(1, 21)]},
            pre_rescue_units={10: [1000 * k for k in range(1, 13)]},   # 12 present, 8 dropped
            post_rescue_units={10: [1000 * k for k in range(1, 20)]},  # 7 of 8 dropped rescued
            rescued_spikes_by_unit={10: [1000 * k for k in range(13, 20)]},
            pred_labels_pre={10: "mua"},
            pred_labels_post={10: "good"},
            delta_samples=5,
        )
        assert r_sc["n_dropped_target_gt_spikes"] == 8
        assert r_sc["rescue_recall"] == pytest.approx(7.0 / 8.0, abs=1e-4)
        assert r_sc["pre_rescue_sua_recall_08"] == 0.0
        assert r_sc["post_rescue_sua_recall_08"] == 1.0
        assert r_sc["units_promoted_above_08"] == 1

        # 4. paired_permutation_test rejects duplicate pair_ids & computes min_achievable_p from n_nonzero!
        with pytest.raises(StatisticalValidityError):
            paired_permutation_test(
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                pair_ids_a=["s1", "s1", "s2"],
                pair_ids_b=["s1", "s1", "s2"],
            )
        perm_nz = paired_permutation_test([0.1, 0.2, 0.3, 0.4], [0.6, 0.2, 0.3, 0.4])
        assert perm_nz["n_nonzero_diffs"] == 1
        assert perm_nz["min_achievable_p"] == 1.0
        assert perm_nz["p_value"] == 1.0

    def test_ablation_quantisation_l3_pixel_only_vision_and_live_tokens(self) -> None:
        # 1. Threshold-hugging float MUST print > 0.1!
        q = quantise_decision_lossless(0.1000001, thresholds_for_metric("rp_contamination"))
        assert float(q) > 0.1

        # 2. L3 merge cosine 0.849 MUST NOT flip across 0.85!
        uqc = {
            1: {"n_spikes": 400, "rp_contamination": 0.03, "presence_ratio": 0.95, "amplitude_cutoff": 0.03, "waveform_snr": 5.0, "amplitude_uv": 90.0, "trough_to_peak_ms": 0.45, "n_extrema": 2, "amplitude_dip": 0.01, "l_ratio": 0.02, "d_prime": 5.0, "footprint_r80_um": 40.0, "propagation_ms_per_100um": 0.04, "waveform_baseline_flatness": 0.04, "drift_correlation": 0.05},
            2: {"n_spikes": 380, "rp_contamination": 0.04, "presence_ratio": 0.94, "amplitude_cutoff": 0.03, "waveform_snr": 4.8, "amplitude_uv": 85.0, "trough_to_peak_ms": 0.46, "n_extrema": 2, "amplitude_dip": 0.01, "l_ratio": 0.02, "d_prime": 4.9, "footprint_r80_um": 42.0, "propagation_ms_per_100um": 0.04, "waveform_baseline_flatness": 0.04, "drift_correlation": 0.05},
        }
        mc = [{"unit_a": 1, "unit_b": 2, "template_cosine": 0.849, "ccg_dip_z": -2.1, "ccg_sync_z": 1.99, "merged_rp_contamination": 0.101}]
        enc = encode_brief_mdl_sax(uqc, merge_candidates=mc)
        assert enc.predicate_flip_count == 0
        assert "cos=0.849" in enc.text
        # Compare against a lossy 2-sig-fig encoding which DOES flip cos=0.849 -> 0.85!
        enc_lossy = encode_brief_mdl_sax(uqc, merge_candidates=mc, lossy_fixed_sigfigs=2)
        assert enc_lossy.predicate_flip_count >= 1
        flips, _ = audit_predicate_flips(uqc, enc.reconstructed_flags)
        assert flips == 0

        # 3. Multimodal simulator MUST read ONLY decoded PNG pixels (never raw unit_qc baseline)!
        borderline_qc = {
            5: {
                "n_spikes": 350, "rp_contamination": 0.08, "presence_ratio": 0.85,
                "amplitude_cutoff": 0.08, "waveform_snr": 3.5, "amplitude_uv": 65.0,
                "trough_to_peak_ms": 0.45, "n_extrema": 2, "amplitude_dip": 0.03,
                "l_ratio": 0.05, "d_prime": 3.2, "footprint_r80_um": 45.0,
                "propagation_ms_per_100um": 0.04, "waveform_baseline_flatness": 0.04,
                "drift_correlation": 0.1,
            }
        }
        enc_b = encode_brief_mdl_sax(borderline_qc)
        vp_clean = render_offscreen_plot_png(5, borderline_qc[5])
        assert extract_png_visual_features(vp_clean.png_bytes)["has_baseline_oscillation_artifact"] is False
        mutated_qc = {5: dict(borderline_qc[5], waveform_baseline_flatness=0.45)}
        vp_noisy = render_offscreen_plot_png(5, mutated_qc[5])
        assert extract_png_visual_features(vp_noisy.png_bytes)["has_baseline_oscillation_artifact"] is True

        vspec = [m for m in DEFAULT_MODEL_CATALOG if m.supports_vision][0]
        res_with_clean_png_and_mutated_raw = simulate_model_curation(vspec, enc_b, mutated_qc, visual_probes=[vp_clean])
        res_with_clean_png_and_clean_raw = simulate_model_curation(vspec, enc_b, borderline_qc, visual_probes=[vp_clean])
        res_with_noisy_png = simulate_model_curation(vspec, enc_b, borderline_qc, visual_probes=[vp_noisy])
        assert res_with_clean_png_and_mutated_raw.predicted_labels == res_with_clean_png_and_clean_raw.predicted_labels
        assert res_with_noisy_png.predicted_labels[5] == "noise"

        # 4. Live OpenAICompatibleClient does NOT double-count vision tokens when prompt_tokens includes them!
        class _UsageHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({
                    "choices": [{"message": {"content": '{"unit_labels": {"5": "good"}, "merges": []}'}}],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 30},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = http.server.HTTPServer(("127.0.0.1", 0), _UsageHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            local_vspec = ModelSpec(
                model_id="local-vlm-test",
                model_tier="local_open_weight",
                backend="vllm",
                privacy_mode="offline_local",
                input_usd_per_1m=0.0,
                output_usd_per_1m=0.0,
                supports_vision=True,
                default_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            )
            cli = OpenAICompatibleClient(local_vspec)
            inf = cli.curate(enc_b, visual_probes=[vp_clean])
            assert inf.predicted_labels == {5: "good"}
            assert inf.input_tokens + inf.vision_tokens == 1200  # no vision double-counting!
            assert inf.output_tokens == 30
            assert inf.cost_usd == 0.0
        finally:
            srv.shutdown()
            srv.server_close()

    def test_dandi_gates_overlay_wilson_and_strict_figure_validators(self, tmp_path: Path) -> None:
        # 1. Gate 1 catches short-recording sample-index timestamps & missing-AP resolution mismatch!
        g1_short = verify_sample_clock_scaling(
            inferred_rate_hz=30000.0,
            declared_ap_rate_hz=30000.0,
            declared_lfp_rate_hz=None,
            units_resolution_hz=30000.0,
            unit_spike_times_s={1: [15000.0, 45000.0]},
            declared_duration_s=2.0,
        )
        assert g1_short.passed is False
        assert any("exceed_declared_duration" in r for r in g1_short.reasons)

        g1_res = verify_sample_clock_scaling(
            inferred_rate_hz=30000.0,
            declared_ap_rate_hz=None,
            declared_lfp_rate_hz=None,
            units_resolution_hz=1000.0,
            unit_spike_times_s={1: [0.5, 1.5]},
            declared_duration_s=10.0,
        )
        assert g1_res.passed is False
        assert any("units_resolution" in r for r in g1_res.reasons)

        # 2. Gate 2 & Gate 3 enforce half-open [lo, hi) epochs on touching segments [(0, 1), (1, 2)]!
        g2_touch = compute_multisegment_refractory_metrics([0.9999, 1.0], [(0.0, 1.0), (1.0, 2.0)])
        assert g2_touch["n_spikes_out_of_epochs"] == 0
        assert g2_touch["within_epoch_adjacent_viols"] == 0
        assert g2_touch["cross_boundary_pairs_excluded"] == 1
        g3_touch = verify_duplicate_vs_multishank(
            spike_times_s=[0.9999, 1.0],
            epochs_s=[(0.0, 1.0), (1.0, 2.0)],
            declared_shank_ids=(0,),
            declared_probe_ids=("probe0",),
        )
        assert g3_touch["total_sub_05ms_pairs"] == 0

        # 3. Gate 2 returns None when effective duration <= 0 (dead-time parity with refractory.rs)!
        g2_short = compute_multisegment_refractory_metrics(
            [0.0002, 0.0007],
            [(0.0, 0.001)],
            tau_c_s=0.0003,
            tau_r_s=0.0015,
        )
        assert g2_short["rp_contamination_multisegment"] is None
        # 4. Gate 3 refuses to fabricate single-probe provenance when multi-probe spike IDs are omitted!
        g3_unres = verify_duplicate_vs_multishank(
            spike_times_s=[1.0000, 1.0001, 2.0000, 2.0001, 3.0000, 3.0001],
            epochs_s=[(0.0, 10.0)],
            spike_probe_ids=None,
            declared_probe_ids=("probe0", "probe1"),
            declared_shank_ids=(0,),
        )
        assert g3_unres["provenance_unresolved"] is True
        assert g3_unres["verified_duplicate_artifact"] is False

        # 5. Overlay journal is strictly append-only across reruns & includes full CurationAuditCard telemetry!
        ov1 = write_non_destructive_overlay(
            overlay_root=tmp_path / "ov",
            asset=CURATED_DANDI_MANIFEST[0],
            verified_sample_rate_hz=30000.0,
            recorded_duration_s=100.0,
            n_channels=384,
            n_units=2,
            n_spikes=400,
            label_counts={"good": 1, "mua": 1, "noise": 0},
            verified_findings=[{"issue_kind": "duplicate_spike_artifact", "unit_id": 1, "summary": "dup"}],
            gates_summary={"gate1_sample_clock": {"passed": True}},
        )
        ov2 = write_non_destructive_overlay(
            overlay_root=tmp_path / "ov",
            asset=CURATED_DANDI_MANIFEST[0],
            verified_sample_rate_hz=30000.0,
            recorded_duration_s=100.0,
            n_channels=384,
            n_units=2,
            n_spikes=400,
            label_counts={"good": 1, "mua": 1, "noise": 0},
            verified_findings=[{"issue_kind": "silent_dropout_epoch", "unit_id": 2, "summary": "drop"}],
            gates_summary={"gate1_sample_clock": {"passed": True}},
        )
        assert ov2["n_overlay_records"] == ov1["n_overlay_records"] + 1
        assert not Path(ov2["overlay_journal_path"]).is_absolute()
        assert not Path(ov2["curation_audit_path"]).is_absolute()
        jpath = (tmp_path / "ov") / ov2["overlay_journal_path"]
        recs = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert verify_overlay_journal_chain(recs, ov2["baseline_hash"]) is True
        card = json.loads(((tmp_path / "ov") / ov2["curation_audit_path"]).read_text(encoding="utf-8"))
        for field in ("schema", "software", "dandi_asset_pin", "dataset", "lineage", "telemetry"):
            assert field in card
        assert card["telemetry"]["chain_valid"] is True
        assert "sensitivity_ms" in card["telemetry"]["active_path"]
        assert "propose_only" in card["telemetry"]
        assert "actors" in card["telemetry"]
        # 6. wilson_ci bounds & n=0 guard!
        with pytest.raises(ValueError):
            wilson_ci(6, 4)
        assert wilson_ci(0, 0) == (None, None)

        # 7. Strict Figure 3 & Figure 5 validators reject incomplete placeholders!
        ok3, errs3 = validate_regime_eval_summary({"schema_version": "1", "figure3_summary": []})
        assert not ok3 and len(errs3) > 0
        ok5, errs5 = validate_dandi_audit_summary({"schema_version": "1", "figure5_summary": []})
        assert not ok5 and len(errs5) > 0

    def test_live_sorrel_call_plot_probe_jsonrpc_envelope(self, tmp_path: Path) -> None:
        """Verify Thread 8 visual_probe invokes Thread 3 `sorrel call DIR probe '{\"q\": ...}' --raw`
        and decodes the JSON-RPC `result.content` PNG block without falling back silently."""
        import base64
        import shutil
        from unittest.mock import patch
        from bench.ablations.visual_probe import invoke_sorrel_plot_probe, render_offscreen_plot_png

        qc = {"rp_contamination": 0.02, "presence_ratio": 0.98, "amplitude_cutoff": 0.01}
        synth = render_offscreen_plot_png(unit_id=0, qc=qc)
        rpc_stdout = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [
                        {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": base64.b64encode(synth.png_bytes).decode("ascii"),
                        }
                    ]
                },
            }
        ).encode("utf-8")

        seen_cmd: list[str] = []

        class _FakeProc:
            returncode = 0
            stdout = rpc_stdout
            stderr = b""

        def _fake_run(cmd, **kwargs):
            seen_cmd.extend(cmd)
            assert kwargs["env"]["SORREL_MCP_PLOTS"] == "1"
            assert "SORREL_MCP_TEXT_ONLY" not in kwargs["env"]
            return _FakeProc()

        with patch("bench.ablations.visual_probe.subprocess.run", side_effect=_fake_run):
            art = invoke_sorrel_plot_probe(
                tmp_path,
                "plot 0",
                unit_id=0,
                qc=qc,
                sorrel_bin="/usr/bin/env",
            )
        assert art.backend == "sorrel_live_probe_plot"
        assert seen_cmd[1:4] == ["call", str(tmp_path), "probe"]
        assert json.loads(seen_cmd[4]) == {"q": "plot 0"}
        assert "--raw" in seen_cmd

        # Also exercise the real compiled `sorrel` binary when available.
        repo_root = Path(__file__).resolve().parents[3]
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
            work_phy = tmp_path / "tiny-phy-live"
            shutil.copytree(tiny_phy, work_phy)
            live_art = invoke_sorrel_plot_probe(
                work_phy,
                "plot 0",
                unit_id=0,
                qc=qc,
                sorrel_bin=str(sorrel_bin),
            )
            assert live_art.backend == "sorrel_live_probe_plot"
            assert live_art.width == 640 and live_art.height == 480

    def test_eoc_audit_regressions_holdout_blinding_dandi_sysbench_and_paper(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression tests covering all end-of-cycle audit findings across regimes, ablations, DANDI, sysbench & paper."""
        from dataclasses import replace
        from unittest.mock import patch
        from bench.ablations.visual_probe import extract_png_visual_features, invoke_sorrel_plot_probe, render_offscreen_plot_png
        from bench.dandi_audit.gates import compute_multisegment_refractory_metrics
        from bench.dandi_audit.overlay import write_non_destructive_overlay
        from bench.regimes.hygiene import HoldoutUnlockRequest
        from bench.dandi_audit.run_dandi_showcase import CURATED_DANDI_MANIFEST, run_dandi_showcase
        from paper.figures.build_figures import _get as fig_get, load_json_optional
        from paper.scripts.resolve_metrics import (
            check_artifact_eligibility,
            parse_bindings,
            resolve_pointer_value,
            validate_pointer,
        )
        from scripts.sysbench.run_head_to_head import _assert_safe_output_path, _ingest_sorrel_gui_profile

        # Finding #1: Simulated/fixture regime_eval_summary.json rejected by default in resolve_metrics & build_figures.
        sim_regime = {
            "schema_version": "sorrel.regime_eval/v1",
            "provenance": {"mode": "fixture"},
            "ablations": {
                "modality_ablation": {
                    "variants": {"multimodal_png_probe": {"backend": "anthropic:fixture_sim"}}
                }
            },
        }
        assert check_artifact_eligibility("regime_eval_summary.json", sim_regime) is not None
        assert check_artifact_eligibility("regime_eval_summary.json", sim_regime, allow_fixture=True) is None
        # Even without provenance.mode, backend="anthropic:fixture_sim" is rejected!
        sim_regime_untagged = {"ablations": sim_regime["ablations"]}
        assert check_artifact_eligibility("regime_eval_summary.json", sim_regime_untagged) is not None
        reg_path = tmp_path / "regime_eval_summary.json"
        reg_path.write_text(json.dumps(sim_regime_untagged), encoding="utf-8")
        assert load_json_optional(tmp_path, "regime_eval_summary.json") is None
        assert load_json_optional(tmp_path, "regime_eval_summary.json", allow_fixture=True) is not None

        # Finding #2: Holdout ablations REQUIRE store/guard AND log failed_after_truth_read on bootstrap failure.
        with pytest.raises(HoldoutLockedError):
            run_ablation_suite(split="holdout", unlock_holdout=True, reason="Substantive publication holdout review")
        store2 = RegimeStore(tmp_path / "abl_fail.sqlite")
        guard2 = HoldoutGuard(store2)
        with pytest.raises(ValueError):
            run_ablation_suite(
                split="holdout",
                unlock_holdout=True,
                reason="Substantive publication holdout review",
                guard=guard2,
                n_boot=1,
            )
        assert store2.holdout_query_count() == 1
        audit_rows = store2.list_holdout_audit()
        assert "failed_after_truth_read" in audit_rows[0]["aggregate_json"]

        # Finding #3: Blinded-input contract — no `is_collision` or pre-baked `recovered_units` in fixtures!
        r1_cases = build_regime1_fixture_cases(split="dev", sorters=("kilosort4",), benchmarks=("mearec_static_384",))
        r3_cases = build_regime3_fixture_cases(split="dev")
        for sess in (r1_cases[0].session, r3_cases[0].session):
            for cands in sess.rescue_candidates.values():
                for c in cands:
                    assert "is_collision" not in c
            for plan in sess.rerun_candidates.values():
                assert "recovered_units" not in plan
        # Injecting `is_collision` or pre-baked `recovered_units` must fail closed!
        leaked_rescue = replace(
            r1_cases[0].session,
            rescue_candidates={0: [{"spike_time": 100, "template_corr": 0.9, "snr": 3.0, "is_collision": True}]},
        )
        with pytest.raises(BenchmarkHygieneError, match="is_collision"):
            run_arm("sorrel_mcp", leaked_rescue)
        leaked_rerun = replace(
            r3_cases[0].session,
            rerun_candidates={0: {"anchor_status": "assessable", "core_anchor_count": 3, "recovered_units": []}},
        )
        with pytest.raises(BenchmarkHygieneError, match="recovered_units"):
            run_arm("sorrel_mcp_rehome_rerun", leaked_rerun)

        # Finding #4: Protected historical artifact paths rejected by sealed_dir and sysbench.
        with pytest.raises(IsolationViolationError):
            build_regime1_fixture_cases(
                split="holdout",
                sorters=("kilosort4",),
                benchmarks=("mearec_static_384",),
                sealed_dir=Path("bench/variants/v9"),
            )
        with pytest.raises(ValueError, match="protected historical"):
            _assert_safe_output_path(Path("bench/results.sqlite"))
        with pytest.raises(ValueError, match="protected historical"):
            _assert_safe_output_path(Path("bench/variants/v7/out.json"))

        # Finding #9: SORREL_MCP_TEXT_ONLY=1 must never be stripped or bypassed by visual_probe.
        monkeypatch.setenv("SORREL_MCP_TEXT_ONLY", "1")
        with pytest.raises(PermissionError, match="SORREL_MCP_TEXT_ONLY"):
            invoke_sorrel_plot_probe(tmp_path, "plot 0", unit_id=0, qc={}, sorrel_bin="/usr/bin/env")
        abl_text_only = run_ablation_suite(split="dev", n_boot=200)
        assert "multimodal_png_probe" not in abl_text_only["modality_ablation"]["variants"]
        monkeypatch.delenv("SORREL_MCP_TEXT_ONLY", raising=False)

        # Finding #11 & #18a: DANDI overlay keys by baseline_hash, validates before append, rejects corrupted chains.
        ov_dir = tmp_path / "dandi_ov"
        m0 = CURATED_DANDI_MANIFEST[0]
        ov_ok = write_non_destructive_overlay(
            overlay_root=ov_dir,
            asset=m0,
            verified_sample_rate_hz=30000.0,
            recorded_duration_s=100.0,
            n_channels=384,
            n_units=2,
            n_spikes=400,
            label_counts={"good": 1, "mua": 1, "noise": 0},
            verified_findings=[{"issue_kind": "duplicate_spike_artifact", "unit_id": 1, "summary": "dup"}],
            gates_summary={"gate1_sample_clock": {"passed": True}},
        )
        assert ov_ok["overlay_chain_valid"] is True
        assert not Path(ov_ok["overlay_journal_path"]).is_absolute()
        # Corrupt existing journal on disk -> subsequent write MUST refuse to append and report invalid!
        j_abs = ov_dir / ov_ok["overlay_journal_path"]
        orig_corrupted = j_abs.read_text(encoding="utf-8").replace("dup", "TAMPERED")
        j_abs.write_text(orig_corrupted, encoding="utf-8")
        ov_bad = write_non_destructive_overlay(
            overlay_root=ov_dir,
            asset=m0,
            verified_sample_rate_hz=30000.0,
            recorded_duration_s=100.0,
            n_channels=384,
            n_units=2,
            n_spikes=400,
            label_counts={"good": 1, "mua": 1, "noise": 0},
            verified_findings=[{"issue_kind": "silent_dropout_epoch", "unit_id": 2, "summary": "drop"}],
            gates_summary={"gate1_sample_clock": {"passed": True}},
        )
        assert ov_bad["overlay_chain_valid"] is False
        assert j_abs.read_text(encoding="utf-8") == orig_corrupted  # untouched on disk!

        # Finding #12: Live DANDI metadata lookup on fixture payloads must NOT substitute remote digest or claim dandi_api_verified!
        fake_remote = {"sha256": "a" * 64, "etag": '"remote-etag"', "asset_id": "remote-id"}
        with patch("bench.dandi_audit.run_dandi_showcase.fetch_dandi_asset_metadata_live", return_value=fake_remote):
            d_res = run_dandi_showcase(overlay_root=tmp_path / "dandi_live_check", verify_live_api=True)
        for a in d_res["assets"]:
            assert a["asset_sha256"] != "a" * 64
            assert a["live_api_verification"]["status"] == "fixture_payload_not_verified_against_live_asset"
            card = json.loads(((tmp_path / "dandi_live_check") / a["curation_audit_path"]).read_text(encoding="utf-8"))
            assert card["dandi_asset_pin"].get("pin_provenance") != "dandi_api_verified"

        # Finding #14: Simulated ProposeOnly recovery arm must NOT auto-apply rerun or rescue without human_approver!
        po_out = run_arm("sorrel_mcp_rehome_rerun", r1_cases[0].session, mcp_policy="ProposeOnly", enable_rescue=True)
        assert po_out.rescued_spikes_by_unit == {}
        rerun_acts = [a for a in po_out.actions if a["op"] == "rehome_rerun"]
        rescue_acts = [a for a in po_out.actions if a["op"] == "rescue"]
        assert rerun_acts and all(not a["applied"] and a["proposal_outcome"] == "pending" for a in rerun_acts)
        assert rescue_acts and all(not a["applied"] and a["proposal_outcome"] == "pending" for a in rescue_acts)
        # With explicit human_approver approving, recovery applies cleanly:
        po_approved = run_arm(
            "sorrel_mcp_rehome_rerun",
            r1_cases[0].session,
            mcp_policy="ProposeOnly",
            enable_rescue=True,
            human_approver=lambda _p: True,
        )
        assert len(po_approved.rescued_spikes_by_unit) >= 1
        assert any(a["op"] == "rehome_rerun" and a["applied"] for a in po_approved.actions)

        # Finding #15: Panel B ISI bars use BLUE (not red) inside ZONE=8, and Panel A reads top-left waveform!
        vp_rpv = render_offscreen_plot_png(0, {"acg_bins": [12, 10, 15, 16, 15, 14, 15, 14]})
        vp_clean_isi = render_offscreen_plot_png(0, {"acg_bins": [0, 0, 15, 16, 15, 14, 15, 14]})
        assert extract_png_visual_features(vp_rpv.png_bytes)["has_refractory_violation_bar"] is True
        assert extract_png_visual_features(vp_clean_isi.png_bytes)["has_refractory_violation_bar"] is False

        # Finding #20: Single GUI profile cannot qualify across mismatched scales!
        prof_np1 = tmp_path / "frame_profile_np1.json"
        prof_np1.write_text(json.dumps({"schema_version": 1, "spikes": 10_000_000, "channels": 384, "frames": []}), encoding="utf-8")
        res_ok = _ingest_sorrel_gui_profile(
            prof_np1, sorrel_bin="sorrel", phy_dir=tmp_path, run_gui_profile=False,
            expected_scale="NP1", expected_spikes=10_000_000, expected_channels=384, multi_scale_run=True,
        )
        res_mismatch = _ingest_sorrel_gui_profile(
            prof_np1, sorrel_bin="sorrel", phy_dir=tmp_path, run_gui_profile=False,
            expected_scale="NP2", expected_spikes=40_000_000, expected_channels=384, multi_scale_run=True,
        )
        assert res_ok["status"] == "ok"
        assert res_mismatch["status"] == "skipped"

        # Finding #21: .ntt Sorrel lasso metric pointer matches `lasso_split_commit_summary/median_ms`!
        repo_root = Path(__file__).resolve().parents[3]
        bindings, b_errs = parse_bindings(repo_root / "paper" / "metrics_pending.tex")
        assert not b_errs
        lasso_b = next(b for b in bindings if b.macro == "TOneScaleTNttSorrelLassoMs")
        assert lasso_b.json_pointer == "/benchmarks/T/sorrel/ntt_workflow/lasso_split_commit_summary/median_ms"
        assert validate_pointer(lasso_b.json_file, lasso_b.json_pointer) == []

        # Finding #22: Valid zero-event prevalence (`count=0, denominator=100`) resolves cleanly as 0.0!
        zero_prev = {"prevalence_summary": {"duplicate_spikes": {"count": 0, "denominator": 100, "rate": 0.0}}}
        assert resolve_pointer_value(zero_prev, "/prevalence_summary/duplicate_spikes/rate") == 0.0
        assert fig_get(zero_prev, "prevalence_summary", "duplicate_spikes", "rate") == 0.0
        empty_prev = {"prevalence_summary": {"duplicate_spikes": {"count": 0, "denominator": 0, "rate": 0.0}}}
        assert resolve_pointer_value(empty_prev, "/prevalence_summary/duplicate_spikes/rate") is None
        assert fig_get(empty_prev, "prevalence_summary", "duplicate_spikes", "rate") is None

        # Finding #23: Discrete sample boundary parity at 30 kHz ([1.0, 1.0015] -> 45 samples == t_r_samples included!).
        ref = compute_multisegment_refractory_metrics(
            [1.0, 1.0015], [(0.0, 10.0)], tau_r_s=0.0015, tau_c_s=0.0, sample_rate_hz=30000.0
        )
        assert ref["within_epoch_adjacent_viols"] == 1
        assert ref["within_epoch_rp_pairs"] == 1
        # Finding #25: Holdout reasons with arbitrary non-home absolute paths (e.g. /mnt/lab/animal42/session) rejected!
        with pytest.raises(BenchmarkHygieneError, match="filesystem paths"):
            HoldoutUnlockRequest(unlock=True, reason="Audit /mnt/lab/animal42/session for release").validate()
        with pytest.raises(BenchmarkHygieneError, match="filesystem path"):
            assert_no_holdout_leak_in_payload({"reason": "Read /mnt/lab/animal42/session"}, [])

    def test_review_regressions_dandi_mode_overlay_and_fig5_gates(self, tmp_path: Path) -> None:
        """Regression tests for DANDI fixture mode guard, overlay sealed_original/LF-hash, and Fig 5 gate counts."""
        from dataclasses import replace
        import hashlib
        from bench.dandi_audit.run_dandi_showcase import (
            build_curated_dandi_fixtures,
            run_dandi_showcase,
        )
        from paper.figures.build_figures import load_json_optional
        from paper.scripts.resolve_metrics import check_artifact_eligibility

        # Finding 2: Synthetic fixtures (payloads=None) MUST force provenance.mode="fixture"
        # even if caller passes mode="live", so publication guards reject them.
        spoofed = run_dandi_showcase(overlay_root=tmp_path / "ov_spoofed", mode="live")
        assert spoofed["provenance"]["mode"] == "fixture"
        assert check_artifact_eligibility("dandi_audit.json", spoofed) is not None
        assert check_artifact_eligibility("dandi_audit.json", spoofed, allow_fixture=True) is None
        out_dir = tmp_path / "fig_check"
        out_dir.mkdir()
        (out_dir / "dandi_audit.json").write_bytes((json.dumps(spoofed) + "\n").encode("utf-8"))
        assert load_json_optional(out_dir, "dandi_audit.json") is None
        assert load_json_optional(out_dir, "dandi_audit.json", allow_fixture=True) is not None

        # Findings 3 & 4: Non-destructive DANDI overlays without sorrel_original/ROOT+spike_clusters.npy
        # must report sealed_original_present=False, and curation_audit_sha256 must match written LF bytes.
        ov_root = tmp_path / "ov_spoofed"
        for asset in spoofed["assets"]:
            audit_file = ov_root / asset["curation_audit_path"]
            raw = audit_file.read_bytes()
            assert b"\r\n" not in raw
            assert hashlib.sha256(raw).hexdigest() == asset["curation_audit_sha256"]
            card = json.loads(raw.decode("utf-8"))
            assert card["telemetry"]["sealed_original_present"] is False

        # Finding 5: Asset passing Gate 1 but blocked by Gate 2 epoch containment must NOT increment
        # figure5_summary gate1_clock_mismatch_blocked_assets.
        fixtures = build_curated_dandi_fixtures()
        clean_asset = fixtures[0]
        # Truncate declared epochs so spikes fall outside recorded epochs (triggers Gate 2 block, passes Gate 1).
        epoch_blocked = replace(
            clean_asset,
            manifest=replace(
                clean_asset.manifest,
                asset_id="dandi-epoch-blocked-test",
                extra={"pin_provenance": "dandi_api_verified"},
            ),
            epochs_s=[(0.0, 10.0)],
        )
        res = run_dandi_showcase(
            overlay_root=tmp_path / "ov_epoch",
            payloads=[epoch_blocked],
            mode="live",
        )
        assert res["provenance"]["mode"] == "live"
        assert res["assets"][0]["audit_status"] == "gate2_epoch_containment_blocked"
        assert res["gate_verification_summary"]["clock_scaling_blocked_assets"] == 0
        assert res["gate_verification_summary"]["epoch_containment_blocked_assets"] == 1
        gate1_row = next(
            r
            for r in res["figure5_summary"]
            if r["panel"] == "C_double_verification_gates"
            and r["category"] == "gate1_clock_mismatch_blocked_assets"
        )
        assert gate1_row["count"] == 0
        assert gate1_row["rate"] == 0.0


def test_gate1_respects_nonzero_recording_origin_and_still_blocks_sample_indices() -> None:
    """Verify Gate 1 accepts nonzero session-relative origins while still rejecting sample-index timestamps."""
    g_offset_ok = verify_sample_clock_scaling(
        inferred_rate_hz=30000.0,
        declared_ap_rate_hz=30000.0,
        declared_lfp_rate_hz=None,
        units_resolution_hz=30000.0,
        declared_duration_s=10.0,
        epochs_s=[(100.0, 110.0)],
        unit_spike_times_s={1: [100.0, 102.5, 105.0, 109.9]},
    )
    assert g_offset_ok.passed is True, g_offset_ok.reasons

    g_offset_bad = verify_sample_clock_scaling(
        inferred_rate_hz=30000.0,
        declared_ap_rate_hz=30000.0,
        declared_lfp_rate_hz=None,
        units_resolution_hz=30000.0,
        declared_duration_s=10.0,
        epochs_s=[(100.0, 110.0)],
        unit_spike_times_s={1: [3000000.0, 3297000.0]},
    )
    assert g_offset_bad.passed is False
    assert any("exceed_declared_duration_scale" in r for r in g_offset_bad.reasons)
