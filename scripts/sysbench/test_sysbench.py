#!/usr/bin/env python3
"""Unit and integration tests for the `sorrel.sysbench/v1` systems benchmark suite."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sysbench.cache_control import aggregate_cold_cache_states, evict_dataset_page_cache
from scripts.sysbench.competitors import ingest_mclust_results
from scripts.sysbench.generate_scales import generate_all_scales
from scripts.sysbench.mem_monitor import (
    MemSample,
    parse_proc_status_mem,
    parse_smaps_rollup,
    snapshot_process_memory,
    summarize_memory_samples,
)
from scripts.sysbench.schema import (
    SCHEMA_VERSION,
    build_figure2_summary,
    summarize_trials,
    validate_sysbench_receipt,
)


def test_smaps_rollup_separates_heap_from_mmap_clean() -> None:
    sample_text = (
        "00400000-7fff00000000 ---p 00000000 00:00 0 [rollup]\n"
        "Rss:              250000 kB\n"
        "Pss:              210000 kB\n"
        "Pss_Anon:          30000 kB\n"
        "Pss_File:         180000 kB\n"
        "Shared_Clean:      50000 kB\n"
        "Shared_Dirty:        100 kB\n"
        "Private_Clean:    170000 kB\n"
        "Private_Dirty:     29900 kB\n"
        "Anonymous:         30000 kB\n"
        "Swap:                  0 kB\n"
    )
    parsed = parse_smaps_rollup(sample_text)
    assert parsed["Rss"] == 250000
    assert parsed["Private_Dirty"] == 29900
    assert parsed["Private_Clean"] + parsed["Shared_Clean"] == 220000
    assert parsed["Private_Dirty"] + parsed["Shared_Dirty"] + parsed["Private_Clean"] + parsed["Shared_Clean"] == parsed["Rss"]

    status_text = "VmHWM:\t  260000 kB\nVmRSS:\t  250000 kB\nRssAnon:\t   30000 kB\nRssFile:\t  220000 kB\nRssShmem:\t       0 kB\n"
    st = parse_proc_status_mem(status_text)
    assert st["RssAnon"] == 30000
    assert st["RssFile"] == 220000


def test_multiprocess_rss_uses_simultaneous_sum_not_nonconcurrent_vmhwm() -> None:
    # Two processes that each peaked at 1 GiB at different times (sum_vm_hwm = 2 GiB)
    # while simultaneous RSS never exceeded 1.1 GiB.
    s1 = MemSample(timestamp_s=0.1, n_processes=2, rss_total_kib=1_100_000, root_vm_hwm_kib=1_000_000, sum_vm_hwm_kib=2_000_000)
    s2 = MemSample(timestamp_s=0.2, n_processes=2, rss_total_kib=950_000, root_vm_hwm_kib=1_000_000, sum_vm_hwm_kib=2_000_000)
    prof = summarize_memory_samples([s1, s2])
    assert prof["rss_total_peak_kib"] == 1_100_000
    assert prof["sum_vm_hwm_upper_bound_kib"] == 2_000_000
    assert prof["vm_hwm_peak_kib"] == 1_000_000


def test_unsampled_fork_floor_does_not_expose_polluted_rss() -> None:
    prof = summarize_memory_samples([], ru_maxrss_kib=80_000, parent_rss_at_spawn_kib=80_000)
    assert prof["ru_maxrss_fork_floor_suspected"] is True
    assert prof["rss_total_peak_kib"] is None
    assert prof["ru_maxrss_kib"] == 80_000


def test_live_self_snapshot_reports_separated_fields() -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux /proc smaps_rollup only")
    snap = snapshot_process_memory(os.getpid(), include_children=False)
    assert snap is not None
    assert snap.rss_total_kib > 0
    assert snap.private_dirty_kib > 0
    assert snap.file_clean_mmap_kib >= 0
    prof = summarize_memory_samples([snap], ru_maxrss_kib=snap.rss_total_kib)
    assert prof["private_dirty_peak_kib"] == snap.private_dirty_kib
    assert prof["file_clean_mmap_peak_kib"] == snap.file_clean_mmap_kib
    assert prof["peak_rss_snapshot"]["rss_total_kib"] == snap.rss_total_kib


def test_fadvise_cold_cache_eviction_and_all_trial_aggregation() -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux posix_fadvise/mincore only")
    with tempfile.TemporaryDirectory(prefix="sysbench_evict_") as td:
        p = Path(td) / "blob.bin"
        p.write_bytes(b"\x5a" * (512 * 1024))
        state = evict_dataset_page_cache([Path(td)], clear_sorrel_cache=False, verify_mincore=True)
        assert state["mode"] == "cold"
        assert state["eviction_method"] == "posix_fadvise_dontneed"
        assert state["files_evicted"] == 1
        assert state["total_pages_checked"] >= 128
        if not state["warnings"]:
            assert state["resident_pages_after_evict"] == 0
            assert state["eviction_verified"] is True

        # Aggregation must require ALL trials verified (never letting final trial hide earlier failure).
        failed_trial = dict(state, eviction_verified=False, resident_pages_after_evict=10, warnings=["fail"])
        agg = aggregate_cold_cache_states([failed_trial, state])
        assert agg["eviction_verified"] is False
        assert agg["verified_trials"] == 1
        assert len(agg["per_trial"]) == 2


def test_mclust_empty_matlab_arrays_normalize_cleanly() -> None:
    with tempfile.TemporaryDirectory(prefix="sysbench_mclust_") as td:
        p = Path(td) / "mclust.json"
        p.write_text(
            json.dumps(
                {
                    "schema": "sorrel.sysbench.mclust/v1",
                    "matlab_or_octave_version": "MATLAB R2025b",
                    "load_warm_trials_ms": [100.0] * 7,
                    "lasso_cut_trials_ms": [25.0] * 7,
                    "memory": {
                        "measurement_mode": "post_run_snapshot",
                        "sampling_hz": 0,
                        "samples_collected": 1,
                        "ru_maxrss_kib": [],
                        "rss_total_peak_kib": 512000,
                        "pss_peak_kib": [],
                        "private_dirty_peak_kib": 512000,
                        "anonymous_peak_kib": [],
                        "file_clean_mmap_peak_kib": [],
                        "shared_clean_peak_kib": [],
                        "private_clean_peak_kib": [],
                    },
                }
            ),
            encoding="utf-8",
        )
        entry = ingest_mclust_results(p)
        assert entry["status"] == "ok"
        mem = entry["ntt_workflow"]["memory"]
        assert mem["sampling_hz"] == 0
        assert mem["pss_peak_kib"] is None
        assert mem["ru_maxrss_kib"] is None
        assert mem["private_dirty_peak_kib"] == 512000
        rows = build_figure2_summary({"benchmarks": {"T": {"mclust": entry}}})
        assert any(r["metric"] == "ntt_load_warm" and r["pss_peak_mib"] is None and r["private_dirty_peak_mib"] == 500.0 for r in rows)


def test_deterministic_scale_generation_byte_identical() -> None:
    with tempfile.TemporaryDirectory(prefix="sysbench_det_a_") as ta, tempfile.TemporaryDirectory(
        prefix="sysbench_det_b_"
    ) as tb:
        generate_all_scales(Path(ta), scales=["T"], quick_smoke=True, seed=12345)
        generate_all_scales(Path(tb), scales=["T"], quick_smoke=True, seed=12345)
        for rel in (
            "scale_T/TT1.ntt",
            "scale_T/phy/spike_times.npy",
            "scale_T/phy/spike_clusters.npy",
            "scale_T/phy/amplitudes.npy",
            "scale_T/phy/templates.npy",
            "scale_T/mclust/TT1.fet.1",
            "scale_T/mclust/TT1.clu.1",
        ):
            ha = hashlib.sha256((Path(ta) / rel).read_bytes()).hexdigest()
            hb = hashlib.sha256((Path(tb) / rel).read_bytes()).hexdigest()
            assert ha == hb, f"Non-deterministic output for {rel}"


def test_dense_raw_conflicts_with_smaller_max_raw_gib() -> None:
    with tempfile.TemporaryDirectory(prefix="sysbench_dense_") as td:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "sysbench" / "generate_scales.py"),
                "--out-dir",
                td,
                "--scales",
                "NP1",
                "--dense-raw",
                "--max-raw-gib",
                "1.0",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "conflicts" in proc.stderr


def test_schema_validator_rejects_missing_memory_separation_and_empty_ok_rows() -> None:
    bad = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": "2026-12-17T00:00:00+00:00",
        "mode": "quick_smoke",
        "hardware": {
            "cpu_model": "x",
            "cpu_cores_logical": 4,
            "ram_total_mib": 1024,
            "filesystem_type": "btrfs",
            "gpu_adapters": [],
            "os_name": "Linux",
            "kernel_release": "6.x",
        },
        "software": {"git_sha": "abc", "sorrel_version": "0.6.0", "python_version": "3.14", "competitors": {}},
        "methodology": {
            "trials_requested": 7,
            "cache_eviction_method": "posix_fadvise_dontneed",
            "fadvise_available": True,
            "memory_sampling_hz": 50,
            "memory_accounting_note": "ok",
            "fsync_parity_note": "ok",
        },
        "scales": {
            "T": {
                "n_channels": 4,
                "sample_rate_hz": 30000.0,
                "duration_s": 30.0,
                "n_units": 8,
                "n_spikes": 12000,
                "raw_dat_logical_bytes": 7200000,
                "raw_dat_allocated_bytes": 7200000,
            }
        },
        "benchmarks": {
            "T": {
                "sorrel": {
                    "status": "ok",
                    "startup": {
                        "cold_cache": {
                            "status": "ok",
                            "trials_ms": [1.0] * 7,
                            "summary": summarize_trials([1.0] * 7),
                            "cache_state": {"mode": "cold"},
                            "memory": {"ru_maxrss_kib": 1000},
                        }
                    },
                }
            }
        },
        "figure2_summary": [
            {
                "scale": "T",
                "tool": "spikeinterface",
                "metric": "pc_extraction_full_spikes",
                "status": "ok",
                "n_trials": 0,
                "median_ms": None,
                "iqr_ms": None,
                "p95_ms": None,
                "rss_peak_mib": None,
                "private_dirty_peak_mib": None,
                "file_clean_mmap_peak_mib": None,
            }
        ],
    }
    ok, errors = validate_sysbench_receipt(bad)
    assert not ok
    assert any("private_dirty_peak_kib" in e for e in errors)
    assert any("file_clean_mmap_peak_kib" in e for e in errors)
    assert any("status='ok' with n_trials=0" in e for e in errors)


def test_quick_smoke_end_to_end() -> None:
    with tempfile.TemporaryDirectory(prefix="sysbench_smoke_test_") as td:
        out = Path(td) / "smoke.json"
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "sysbench" / "run_head_to_head.py"), "--quick-smoke", "--out", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        data = json.loads(out.read_text(encoding="utf-8"))
        ok, errors = validate_sysbench_receipt(data)
        assert ok, f"schema errors: {errors}"
        assert set(data["scales"].keys()) == {"T", "NP1", "NP2"}
        assert data["benchmarks"]["T"]["sorrel"]["status"] == "ok"
        assert data["benchmarks"]["T"]["sorrel"]["ntt_workflow"]["status"] == "ok"
        assert data["benchmarks"]["T"]["ntt_direct_python"]["status"] == "ok"
        # Identical lasso selection cardinality between Sorrel and Python
        assert (
            data["benchmarks"]["T"]["sorrel"]["ntt_workflow"]["lasso_n_selected_spikes"]
            == data["benchmarks"]["T"]["ntt_direct_python"]["ntt_workflow"]["lasso_n_selected_spikes"]
        )
        # All cold-cache trial states preserved
        cs = data["benchmarks"]["NP1"]["sorrel"]["startup"]["cold_cache"]["cache_state"]
        assert len(cs["per_trial"]) == 7
        # Cluster switch must exercise waveform+ACG probe plus QC fetch, not bare cached QC lookup
        csw = data["benchmarks"]["NP1"]["sorrel"]["cluster_switch"]
        assert csw["operation"] == "probe(waveform,acg)+metrics"
        assert csw["cached_qc_lookup"]["sequential_summary"]["n"] == csw["sequential"]["n_switches"] == 100
        assert csw["cached_qc_lookup"]["random_summary"]["n"] == csw["random"]["n_switches"] == 100
        # Trial count >= 7 honored across save, brief, qc, and NWB streaming
        assert len(data["benchmarks"]["NP1"]["sorrel"]["curation_edits"]["save_export"]["trials_ms"]) == 7
        assert len(data["benchmarks"]["NP1"]["sorrel"]["brief_encoding"]["levels"]["L1"]["trials_ms"]) == 7
        assert len(data["benchmarks"]["NP1"]["sorrel"]["qc_table"]["wall_ms_trials"]) == 7
        assert len(data["benchmarks"]["NP1"]["sorrel"]["nwb_io"]["zarr"]["trace_1s_windows"]["trials_ms"]) == 7
        # Startup post-load steady-state memory explicitly separated from describe memory
        assert data["benchmarks"]["NP1"]["sorrel"]["startup"]["cold_cache"]["post_load_steady_state_memory"]["private_dirty_peak_kib"] is not None
        assert data["benchmarks"]["NP1"]["sorrel"]["startup"]["cold_cache"]["post_load_steady_state_memory"]["file_clean_mmap_peak_kib"] is not None

def test_ingest_sorrel_gui_profile_preserves_full_profile_v1_schema() -> None:
    """Verify Thread 7 sysbench preserves all Thread 6 `profile.rs` schema v1 fields including `trace_by_backend`."""
    from scripts.sysbench.run_head_to_head import _ingest_sorrel_gui_profile

    sample_profile = {
        "schema_version": 1,
        "scenario": "scaling:2",
        "capacity": 4096,
        "dropped": 0,
        "backend_mode": "wgpu",
        "adapter": {"name": "llvmpipe", "backend": "Vulkan"},
        "spikes": 250000,
        "channels": 384,
        "frames": [{"total_frame_us": 4200}],
        "stages": {
            "total_frame_us": {"count": 1, "min_us": 4200, "p50_us": 4200, "p95_us": 4200, "p99_us": 4200, "max_us": 4200, "mean_us": 4200.0},
            "cluster_switch_us": {"count": 1, "min_us": 1200, "p50_us": 1200, "p95_us": 1200, "p99_us": 1200, "max_us": 1200, "mean_us": 1200.0},
            "scatter_build_and_draw_us": {"count": 1, "min_us": 800, "p50_us": 800, "p95_us": 800, "p99_us": 800, "max_us": 800, "mean_us": 800.0},
            "trace_filter_and_draw_us": {"count": 1, "min_us": 1500, "p50_us": 1500, "p95_us": 1500, "p99_us": 1500, "max_us": 1500, "mean_us": 1500.0},
            "lasso_hit_test_us": {"count": 1, "min_us": 300, "p50_us": 300, "p95_us": 300, "p99_us": 300, "max_us": 300, "mean_us": 300.0},
            "scene3d_orbit_draw_us": {"count": 1, "min_us": 900, "p50_us": 900, "p95_us": 900, "p99_us": 900, "max_us": 900, "mean_us": 900.0},
            "raster_draw_us": {"count": 1, "min_us": 500, "p50_us": 500, "p95_us": 500, "p99_us": 500, "max_us": 500, "mean_us": 500.0},
        },
        "trace_by_backend": {
            "wgpu": {"count": 1, "min_us": 1500, "p50_us": 1500, "p95_us": 1500, "p99_us": 1500, "max_us": 1500, "mean_us": 1500.0},
            "cpu_fallback": {"count": 1, "min_us": 6200, "p50_us": 6200, "p95_us": 6200, "p99_us": 6200, "max_us": 6200, "mean_us": 6200.0},
        },
    }
    with tempfile.TemporaryDirectory(prefix="sysbench_prof_test_") as td:
        p = Path(td) / "frame_profile.json"
        p.write_text(json.dumps(sample_profile), encoding="utf-8")
        ingested = _ingest_sorrel_gui_profile(
            p,
            sorrel_bin="sorrel",
            phy_dir=Path(td),
            run_gui_profile=False,
        )
    assert ingested["status"] == "ok"
    assert ingested["schema_version"] == 1
    assert ingested["capacity"] == 4096
    assert ingested["dropped"] == 0 and ingested["dropped_frames"] == 0
    assert ingested["spikes"] == 250000 and ingested["channels"] == 384
    assert ingested["trace_by_backend"]["wgpu"]["p95_us"] == 1500
    assert ingested["trace_by_backend"]["cpu_fallback"]["p95_us"] == 6200
    assert ingested["stages"]["lasso_hit_test_us"]["p95_us"] == 300
