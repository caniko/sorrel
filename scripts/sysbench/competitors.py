#!/usr/bin/env python3
"""Competitor benchmark harnesses (`phy2`, `SpikeInterface`, pure-Python `.ntt`, and `MClust` ingestion).

All subprocess competitors are executed in fresh processes monitored at 50 Hz via
`mem_monitor.run_monitored_command` (separating `Private_Dirty` anonymous heap from
clean file-backed mmap pages) and follow strict `fsync` durability parity labeling.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from .cache_control import (
    aggregate_cold_cache_states,
    evict_dataset_page_cache,
    warm_dataset_page_cache,
)
from .mem_monitor import aggregate_trial_memory_profiles, run_monitored_command
from .schema import summarize_trials

INSTALL_HINT = "scripts/sysbench/env_competitors.yml (or scripts/sysbench/setup_competitors_uv.sh)"


def probe_python_competitors(python_exe: str) -> dict[str, dict[str, Any]]:
    """Probe whether `phy2`, `spikeinterface`, `h5py`, `zarr`, `vispy` are installed in `python_exe`."""
    probe_code = textwrap.dedent(
        """
        import json
        out = {}
        for key, mod in [
            ("phy2", "phy"),
            ("spikeinterface", "spikeinterface"),
            ("h5py", "h5py"),
            ("zarr", "zarr"),
            ("vispy", "vispy"),
            ("numpy", "numpy"),
        ]:
            try:
                m = __import__(mod)
                out[key] = {"installed": True, "version": str(getattr(m, "__version__", "unknown"))}
            except Exception as exc:
                out[key] = {"installed": False, "version": None, "reason": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out))
        """
    )
    proc = subprocess.run([python_exe, "-c", probe_code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"probe exited {proc.returncode}"
        return {
            k: {"installed": False, "version": None, "reason": err}
            for k in ("phy2", "spikeinterface", "h5py", "zarr", "vispy", "numpy")
        }
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            k: {"installed": False, "version": None, "reason": f"probe parse error: {exc}"}
            for k in ("phy2", "spikeinterface", "h5py", "zarr", "vispy", "numpy")
        }


def _not_installed_entry(name: str, reason: str) -> dict[str, Any]:
    return {
        "status": "not_installed",
        "reason": reason,
        "install_hint": INSTALL_HINT,
    }


def _copy_phy_workspace(phy_dir: Path, dst_dir: Path) -> Path:
    """Create a lightweight isolated workspace (symlinking large read-only `recording.dat`, copying mutable metadata)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in phy_dir.iterdir():
        target = dst_dir / item.name
        if item.name == "recording.dat":
            os.symlink(item.resolve(), target)
        elif item.is_file():
            shutil.copy2(item, target)
    return dst_dir


# ---------------------------------------------------------------------------
# 1. Pure-Python (MATLAB-free) direct `.ntt` loader + 2D polygon lasso + split
# ---------------------------------------------------------------------------

def compute_ntt_lasso_selection(ntt_path: Path) -> list[int]:
    """Compute the canonical deterministic 2D polygon lasso selection over ALL records in `ntt_path`.

    Shared between Sorrel and Python `.ntt` benchmarks so split-commit latency is
    measured on the EXACT same selected spike subset (eliminating apples-to-oranges drift).
    """
    import array
    import struct

    header_size = 16_384
    record_size = 304
    sample_offset = 48
    file_size = ntt_path.stat().st_size
    n_records = max(0, (file_size - header_size) // record_size)
    if n_records == 0:
        return []

    with open(ntt_path, "rb") as f:
        f.seek(header_size)
        raw = f.read(n_records * record_size)
    mv = memoryview(raw)
    peaks_0 = array.array("h")
    peaks_1 = array.array("h")
    for off in range(0, len(raw), record_size):
        wf = struct.unpack_from("<128h", mv, off + sample_offset)
        peaks_0.append(max(wf[0::4]))
        peaks_1.append(max(wf[1::4]))

    s0 = sorted(peaks_0)
    s1 = sorted(peaks_1)
    mx = float(s0[len(s0) // 2])
    my = float(s1[len(s1) // 2])
    # Deterministic polygon around the central quartile of (Peak_ch0, Peak_ch1)
    q1_0, q3_0 = float(s0[len(s0) // 4]), float(s0[(3 * len(s0)) // 4])
    q1_1, q3_1 = float(s1[len(s1) // 4]), float(s1[(3 * len(s1)) // 4])
    half_x = max(15.0, (q3_0 - q1_0) * 0.6)
    half_y = max(15.0, (q3_1 - q1_1) * 0.6)
    poly = [
        (mx - half_x, my - half_y),
        (mx + half_x, my - half_y),
        (mx + 0.5 * half_x, my + half_y),
        (mx - 0.5 * half_x, my + half_y),
    ]
    n_poly = len(poly)
    selected: list[int] = []
    for idx in range(n_records):
        x = float(peaks_0[idx])
        y = float(peaks_1[idx])
        inside = False
        j = n_poly - 1
        for i in range(n_poly):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / ((yj - yi) if yj != yi else 1e-12) + xi
            ):
                inside = not inside
            j = i
        if inside:
            selected.append(idx)
    # Guarantee a non-empty, strictly proper subset of spikes for split commit parity
    if not selected:
        selected = list(range(0, max(1, n_records // 3)))
    elif len(selected) >= n_records:
        selected = selected[: max(1, n_records - 1)]
    return selected


_NTT_PYTHON_WORKER = textwrap.dedent(
    """
    import array, json, os, struct, sys, time

    mode = sys.argv[1]
    ntt_path = sys.argv[2]
    t0 = time.perf_counter()

    HEADER_SIZE = 16384
    RECORD_SIZE = 304
    SAMPLE_OFFSET = 48

    try:
        import numpy as np
        has_np = True
    except ImportError:
        has_np = False

    file_size = os.path.getsize(ntt_path)
    n_records = max(0, (file_size - HEADER_SIZE) // RECORD_SIZE)

    if has_np:
        dtype = np.dtype([
            ("ts_us", "<u8"),
            ("pad", "V40"),
            ("wf", "<i2", (32, 4)),
        ])
        mm = np.memmap(ntt_path, dtype=dtype, mode="r", offset=HEADER_SIZE, shape=(n_records,))
        ts = np.array(mm["ts_us"], copy=True)
        wf = np.array(mm["wf"], copy=True)
        peaks = wf.max(axis=1)
        load_ms = (time.perf_counter() - t0) * 1000.0
        if mode == "load":
            print(json.dumps({"n_records": int(n_records), "load_ms": load_ms, "backend": "numpy_memmap"}))
            raise SystemExit(0)

        # Stage 1: 2D polygon lasso selection over ALL records
        t_sel0 = time.perf_counter()
        px = peaks[:, 0].astype(np.float64)
        py = peaks[:, 1].astype(np.float64)
        mx, my = float(np.median(px)), float(np.median(py))
        q1x, q3x = float(np.percentile(px, 25)), float(np.percentile(px, 75))
        q1y, q3y = float(np.percentile(py, 25)), float(np.percentile(py, 75))
        hx, hy = max(15.0, (q3x - q1x) * 0.6), max(15.0, (q3y - q1y) * 0.6)
        poly = [(mx - hx, my - hy), (mx + hx, my - hy), (mx + 0.5 * hx, my + hy), (mx - 0.5 * hx, my + hy)]
        inside = np.zeros(n_records, dtype=bool)
        j = len(poly) - 1
        for i in range(len(poly)):
            xi, yi = poly[i]
            xj, yj = poly[j]
            cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / ((yj - yi) if yj != yi else 1e-12) + xi)
            inside ^= cond
            j = i
        sel_idx = np.flatnonzero(inside)
        if len(sel_idx) == 0:
            sel_idx = np.arange(max(1, n_records // 3), dtype=np.int64)
        elif len(sel_idx) >= n_records:
            sel_idx = sel_idx[: max(1, n_records - 1)]
        select_ms = (time.perf_counter() - t_sel0) * 1000.0

        # Stage 2: Split commit (in-memory cluster reassignment of selected indices)
        t_split0 = time.perf_counter()
        labels = np.zeros(n_records, dtype=np.uint32)
        labels[sel_idx] = 1
        _c0 = ts[labels == 0]
        _c1 = ts[labels == 1]
        split_commit_ms = (time.perf_counter() - t_split0) * 1000.0
        print(json.dumps({
            "n_records": int(n_records),
            "load_ms": load_ms,
            "lasso_polygon_select_ms": select_ms,
            "lasso_split_commit_ms": split_commit_ms,
            "n_selected_spikes": int(len(sel_idx)),
            "backend": "numpy_memmap",
        }))
    else:
        with open(ntt_path, "rb") as f:
            f.seek(HEADER_SIZE)
            raw = f.read(n_records * RECORD_SIZE)
        mv = memoryview(raw)
        timestamps = array.array("Q")
        peaks_0 = array.array("h")
        peaks_1 = array.array("h")
        for off in range(0, len(raw), RECORD_SIZE):
            timestamps.append(struct.unpack_from("<Q", mv, off)[0])
            wf = struct.unpack_from("<128h", mv, off + SAMPLE_OFFSET)
            peaks_0.append(max(wf[0::4]))
            peaks_1.append(max(wf[1::4]))
        load_ms = (time.perf_counter() - t0) * 1000.0
        if mode == "load":
            print(json.dumps({"n_records": len(timestamps), "load_ms": load_ms, "backend": "pure_python_stdlib"}))
            raise SystemExit(0)

        t_sel0 = time.perf_counter()
        s0 = sorted(peaks_0)
        s1 = sorted(peaks_1)
        mx = float(s0[len(s0) // 2]) if s0 else 0.0
        my = float(s1[len(s1) // 2]) if s1 else 0.0
        hx = max(15.0, (float(s0[(3 * len(s0)) // 4]) - float(s0[len(s0) // 4])) * 0.6) if s0 else 15.0
        hy = max(15.0, (float(s1[(3 * len(s1)) // 4]) - float(s1[len(s1) // 4])) * 0.6) if s1 else 15.0
        poly = [(mx - hx, my - hy), (mx + hx, my - hy), (mx + 0.5 * hx, my + hy), (mx - 0.5 * hx, my + hy)]
        sel_idx = []
        n_poly = len(poly)
        for idx in range(len(peaks_0)):
            x = float(peaks_0[idx])
            y = float(peaks_1[idx])
            inside = False
            j = n_poly - 1
            for i in range(n_poly):
                xi, yi = poly[i]
                xj, yj = poly[j]
                if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) if yj != yi else 1e-12) + xi):
                    inside = not inside
                j = i
            if inside:
                sel_idx.append(idx)
        if not sel_idx:
            sel_idx = list(range(max(1, n_records // 3)))
        elif len(sel_idx) >= n_records:
            sel_idx = sel_idx[: max(1, n_records - 1)]
        select_ms = (time.perf_counter() - t_sel0) * 1000.0

        t_split0 = time.perf_counter()
        sel_set = set(sel_idx)
        _c0 = [timestamps[i] for i in range(len(timestamps)) if i not in sel_set]
        _c1 = [timestamps[i] for i in sel_idx]
        split_commit_ms = (time.perf_counter() - t_split0) * 1000.0
        print(json.dumps({
            "n_records": len(timestamps),
            "load_ms": load_ms,
            "lasso_polygon_select_ms": select_ms,
            "lasso_split_commit_ms": split_commit_ms,
            "n_selected_spikes": len(sel_idx),
            "backend": "pure_python_stdlib",
        }))
    """
)


def benchmark_ntt_direct_python(
    ntt_path: Path,
    *,
    python_exe: str,
    trials: int,
    drop_caches_cmd: str | None = None,
) -> dict[str, Any]:
    """Benchmark MATLAB-free direct `.ntt` load (cold/warm), 2D polygon lasso select, and split commit in Python."""
    if not ntt_path.exists():
        return {"status": "skipped", "reason": f"missing {ntt_path}"}

    cold_trials: list[float] = []
    cold_mems: list[dict[str, Any]] = []
    cold_cache_states: list[dict[str, Any]] = []

    for _ in range(trials):
        cs = evict_dataset_page_cache([ntt_path], drop_caches_cmd=drop_caches_cmd, clear_sorrel_cache=False)
        cold_cache_states.append(cs)
        res = run_monitored_command([python_exe, "-c", _NTT_PYTHON_WORKER, "load", str(ntt_path)])
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        cold_trials.append(res["wall_ms"])
        cold_mems.append(res["memory"])

    warm_state = warm_dataset_page_cache([ntt_path])
    run_monitored_command([python_exe, "-c", _NTT_PYTHON_WORKER, "load", str(ntt_path)])

    warm_trials: list[float] = []
    warm_in_process_trials: list[float] = []
    warm_mems: list[dict[str, Any]] = []
    select_trials: list[float] = []
    split_commit_trials: list[float] = []
    lasso_mems: list[dict[str, Any]] = []
    backend_used = "pure_python_stdlib"
    n_selected_spikes = 0

    for _ in range(trials):
        res_load = run_monitored_command([python_exe, "-c", _NTT_PYTHON_WORKER, "load", str(ntt_path)])
        if res_load["exit_code"] != 0:
            return {"status": "error", "error": res_load["stderr"].strip()}
        p_load = json.loads(res_load["stdout"].strip().splitlines()[-1])
        backend_used = p_load.get("backend", backend_used)
        warm_trials.append(res_load["wall_ms"])
        warm_in_process_trials.append(float(p_load["load_ms"]))
        warm_mems.append(res_load["memory"])

        res_cut = run_monitored_command([python_exe, "-c", _NTT_PYTHON_WORKER, "load_and_cut", str(ntt_path)])
        if res_cut["exit_code"] != 0:
            return {"status": "error", "error": res_cut["stderr"].strip()}
        p_cut = json.loads(res_cut["stdout"].strip().splitlines()[-1])
        select_trials.append(float(p_cut["lasso_polygon_select_ms"]))
        split_commit_trials.append(float(p_cut["lasso_split_commit_ms"]))
        n_selected_spikes = int(p_cut.get("n_selected_spikes", 0))
        lasso_mems.append(res_cut["memory"])

    return {
        "status": "ok",
        "backend": backend_used,
        "startup": {
            "cold_cache": {
                "status": "ok",
                "trials_ms": cold_trials,
                "summary": summarize_trials(cold_trials),
                "cache_state": aggregate_cold_cache_states(cold_cache_states),
                "memory": aggregate_trial_memory_profiles(cold_mems),
            },
            "warm_cache": {
                "status": "ok",
                "trials_ms": warm_trials,
                "summary": summarize_trials(warm_trials),
                "cache_state": warm_state,
                "memory": aggregate_trial_memory_profiles(warm_mems),
            },
        },
        "ntt_workflow": {
            "status": "ok",
            "load_cold_trials_ms": cold_trials,
            "load_cold_summary": summarize_trials(cold_trials),
            "load_cold_cache_state": aggregate_cold_cache_states(cold_cache_states),
            "load_cold_memory": aggregate_trial_memory_profiles(cold_mems),
            "load_warm_trials_ms": warm_trials,
            "load_warm_summary": summarize_trials(warm_trials),
            "load_warm_in_process_trials_ms": warm_in_process_trials,
            "load_warm_in_process_summary": summarize_trials(warm_in_process_trials),
            "load_warm_memory": aggregate_trial_memory_profiles(warm_mems),
            "lasso_n_selected_spikes": n_selected_spikes,
            "lasso_polygon_select_trials_ms": select_trials,
            "lasso_polygon_select_summary": summarize_trials(select_trials),
            "lasso_split_commit_trials_ms": split_commit_trials,
            "lasso_split_commit_summary": summarize_trials(split_commit_trials),
            "durable_fsync": False,
            "durability_mechanism": "in-memory Python cluster partition (no durable journal fsync)",
            "memory": aggregate_trial_memory_profiles(lasso_mems),
        },
    }


# ---------------------------------------------------------------------------
# 2. `phy2` (TemplateController headless / Qt offscreen) benchmark
# ---------------------------------------------------------------------------

_PHY2_WORKER = textwrap.dedent(
    """
    import json, os, random, sys, time
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    mode = sys.argv[1]
    phy_dir = sys.argv[2]
    n_switches = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    n_edit_trials = int(sys.argv[4]) if len(sys.argv) > 4 else 7

    t0 = time.perf_counter()
    from phy.apps.template import TemplateController
    controller = TemplateController(dir_path=phy_dir, clear_state=True, enable_threading=False)
    open_ms = (time.perf_counter() - t0) * 1000.0

    if mode == "open":
        print(json.dumps({"open_ms": open_ms, "n_clusters": len(controller.supervisor.clustering.cluster_ids)}))
        raise SystemExit(0)

    cids = list(controller.supervisor.clustering.cluster_ids)
    seq_ms = []
    for i in range(n_switches):
        cid = int(cids[i % len(cids)])
        ts = time.perf_counter()
        controller.supervisor.select([cid])
        _wf = controller.get_waveforms(cid)
        _feat = controller.get_features(cid) if controller.model.pc_features is not None else None
        seq_ms.append((time.perf_counter() - ts) * 1000.0)

    rng = random.Random(20261217)
    rand_ms = []
    for _ in range(n_switches):
        cid = int(cids[rng.randrange(len(cids))])
        ts = time.perf_counter()
        controller.supervisor.select([cid])
        _wf = controller.get_waveforms(cid)
        _feat = controller.get_features(cid) if controller.model.pc_features is not None else None
        rand_ms.append((time.perf_counter() - ts) * 1000.0)

    split_ms, merge_ms, undo_ms, save_ms, save_fsync_ms, rerank_ms = [], [], [], [], [], []
    for idx in range(n_edit_trials):
        live = list(controller.supervisor.clustering.cluster_ids)
        if len(live) < 3:
            break
        c_split = int(live[idx % len(live)])
        spike_ids = controller.supervisor.clustering.spikes_per_cluster[c_split]
        half = spike_ids[: max(1, len(spike_ids) // 2)]

        ts = time.perf_counter()
        controller.supervisor.actions.split(half)
        split_ms.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        controller.supervisor.actions.undo()
        undo_ms.append((time.perf_counter() - ts) * 1000.0)

        live2 = list(controller.supervisor.clustering.cluster_ids)
        a, b = int(live2[0]), int(live2[1])
        ts = time.perf_counter()
        controller.supervisor.actions.merge([a, b])
        merge_ms.append((time.perf_counter() - ts) * 1000.0)

        merged_id = int(controller.supervisor.clustering.cluster_ids[-1])
        ts = time.perf_counter()
        _sim = controller.get_best_clusters(merged_id)
        rerank_ms.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        controller.supervisor.actions.undo()
        undo_ms.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        controller.supervisor.save()
        native_save_elapsed = (time.perf_counter() - ts) * 1000.0
        save_ms.append(native_save_elapsed)

        ts_fs = time.perf_counter()
        for fn in ("spike_clusters.npy", "cluster_group.tsv"):
            fp = os.path.join(phy_dir, fn)
            if os.path.exists(fp):
                fd = -1
                try:
                    fd = os.open(fp, os.O_RDWR)
                except OSError:
                    fd = os.open(fp, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        dfd = os.open(phy_dir, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        fsync_extra = (time.perf_counter() - ts_fs) * 1000.0
        save_fsync_ms.append(native_save_elapsed + fsync_extra)

    vispy_info = {"status": "skipped_no_display"}
    try:
        import vispy
        from vispy import app
        canvas = app.Canvas(show=False, size=(800, 600))
        t_v = time.perf_counter()
        canvas.update()
        canvas.close()
        vispy_info = {"status": "ok", "canvas_update_ms": (time.perf_counter() - t_v) * 1000.0}
    except Exception as exc:
        vispy_info = {"status": "skipped_no_display", "reason": f"{type(exc).__name__}: {exc}"}

    print(json.dumps({
        "open_ms": open_ms,
        "seq_ms": seq_ms,
        "rand_ms": rand_ms,
        "split_ms": split_ms,
        "merge_ms": merge_ms,
        "undo_ms": undo_ms,
        "save_ms": save_ms,
        "save_fsync_ms": save_fsync_ms,
        "rerank_ms": rerank_ms,
        "vispy": vispy_info,
    }))
    """
)


def benchmark_phy2(
    phy_dir: Path,
    *,
    python_exe: str,
    probe: dict[str, Any],
    trials: int,
    n_switches: int = 100,
    drop_caches_cmd: str | None = None,
) -> dict[str, Any]:
    if not probe.get("installed"):
        return _not_installed_entry("phy2", str(probe.get("reason", "phy not installed")))

    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"

    cold_trials: list[float] = []
    cold_mems: list[dict[str, Any]] = []
    cold_states: list[dict[str, Any]] = []
    for _ in range(trials):
        cs = evict_dataset_page_cache([phy_dir], drop_caches_cmd=drop_caches_cmd, clear_sorrel_cache=False)
        cold_states.append(cs)
        res = run_monitored_command([python_exe, "-c", _PHY2_WORKER, "open", str(phy_dir)], env=env)
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        cold_trials.append(res["wall_ms"])
        cold_mems.append(res["memory"])

    warm_state = warm_dataset_page_cache([phy_dir])
    run_monitored_command([python_exe, "-c", _PHY2_WORKER, "open", str(phy_dir)], env=env)
    warm_trials: list[float] = []
    warm_mems: list[dict[str, Any]] = []
    for _ in range(trials):
        res = run_monitored_command([python_exe, "-c", _PHY2_WORKER, "open", str(phy_dir)], env=env)
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        warm_trials.append(res["wall_ms"])
        warm_mems.append(res["memory"])

    with tempfile.TemporaryDirectory(prefix="sysbench_phy2_") as td:
        ws = _copy_phy_workspace(phy_dir, Path(td) / "phy")
        res = run_monitored_command(
            [python_exe, "-c", _PHY2_WORKER, "interactive", str(ws), str(n_switches), str(trials)],
            env=env,
        )
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        payload = json.loads(res["stdout"].strip().splitlines()[-1])
        interactive_mem = res["memory"]

    return {
        "status": "ok",
        "version": probe.get("version"),
        "startup": {
            "cold_cache": {
                "status": "ok",
                "trials_ms": cold_trials,
                "summary": summarize_trials(cold_trials),
                "cache_state": aggregate_cold_cache_states(cold_states),
                "memory": aggregate_trial_memory_profiles(cold_mems),
            },
            "warm_cache": {
                "status": "ok",
                "trials_ms": warm_trials,
                "summary": summarize_trials(warm_trials),
                "cache_state": warm_state,
                "memory": aggregate_trial_memory_profiles(warm_mems),
            },
        },
        "cluster_switch": {
            "status": "ok",
            "sequential": {
                "n_switches": len(payload["seq_ms"]),
                "trials_ms": payload["seq_ms"],
                "summary": summarize_trials(payload["seq_ms"]),
            },
            "random": {
                "n_switches": len(payload["rand_ms"]),
                "trials_ms": payload["rand_ms"],
                "summary": summarize_trials(payload["rand_ms"]),
            },
            "memory": interactive_mem,
        },
        "curation_edits": {
            "status": "ok",
            "split": {
                "trials_ms": payload["split_ms"],
                "summary": summarize_trials(payload["split_ms"]),
                "durable_fsync": False,
                "durability_mechanism": "in-memory phy2 Clustering mutation (no journal fsync until save)",
            },
            "merge": {
                "trials_ms": payload["merge_ms"],
                "summary": summarize_trials(payload["merge_ms"]),
                "durable_fsync": False,
                "durability_mechanism": "in-memory phy2 Clustering mutation (no journal fsync until save)",
            },
            "undo": {
                "trials_ms": payload["undo_ms"],
                "summary": summarize_trials(payload["undo_ms"]),
                "durable_fsync": False,
                "durability_mechanism": "in-memory phy2 undo stack",
            },
            "save_export": {
                "trials_ms": payload["save_ms"],
                "summary": summarize_trials(payload["save_ms"]),
                "durable_fsync": False,
                "durability_mechanism": "phy2 supervisor.save() (np.save + tsv write, no fsync)",
            },
            "save_export_fsync_parity": {
                "trials_ms": payload["save_fsync_ms"],
                "summary": summarize_trials(payload["save_fsync_ms"]),
                "durable_fsync": True,
                "durability_mechanism": "phy2 supervisor.save() + benchmark-added os.fsync(files + dir) parity",
            },
            "memory": interactive_mem,
        },
        "suggest_rerank": {
            "status": "ok",
            "post_edit_trials_ms": payload["rerank_ms"],
            "post_edit_summary": summarize_trials(payload["rerank_ms"]),
            "memory": interactive_mem,
        },
        "gui_render_lasso": payload.get("vispy", {"status": "skipped_no_display"}),
    }


# ---------------------------------------------------------------------------
# 3. `SpikeInterface` SortingAnalyzer / SortingView precomputation benchmark
# ---------------------------------------------------------------------------

_SI_WORKER = textwrap.dedent(
    """
    import json, os, sys, time
    import spikeinterface.extractors as se
    import spikeinterface.core as sc

    mode = sys.argv[1]
    phy_dir = sys.argv[2]

    t0 = time.perf_counter()
    sorting = se.read_kilosort(phy_dir)
    ns = {}
    with open(os.path.join(phy_dir, "params.py"), "r", encoding="utf-8") as f:
        exec(compile(f.read(), "params.py", "exec"), {}, ns)
    dat_path = os.path.join(phy_dir, ns["dat_path"])
    recording = se.read_binary(
        dat_path,
        sampling_frequency=float(ns["sample_rate"]),
        dtype=str(ns["dtype"]),
        num_channels=int(ns["n_channels_dat"]),
    )
    analyzer = sc.create_sorting_analyzer(sorting=sorting, recording=recording, format="memory", sparse=True)
    open_ms = (time.perf_counter() - t0) * 1000.0
    n_units = len(sorting.unit_ids)

    if mode == "open":
        print(json.dumps({"open_ms": open_ms, "n_units": int(n_units)}))
        raise SystemExit(0)

    if mode == "qc":
        t_qc = time.perf_counter()
        analyzer.compute("random_spikes", max_spikes_per_unit=500, seed=20261217)
        analyzer.compute("waveforms")
        analyzer.compute("templates")
        analyzer.compute("noise_levels")
        analyzer.compute("quality_metrics")
        qc_ms = (time.perf_counter() - t_qc) * 1000.0
        print(json.dumps({"qc_ms": qc_ms, "n_units": int(n_units)}))
        raise SystemExit(0)

    if mode == "pc_500":
        t_pc = time.perf_counter()
        analyzer.compute("random_spikes", max_spikes_per_unit=500, seed=20261217)
        analyzer.compute("waveforms")
        analyzer.compute("templates")
        analyzer.compute("principal_components", n_components=3, mode="by_channel_local")
        pc_ms = (time.perf_counter() - t_pc) * 1000.0
        print(json.dumps({"pc_ms": pc_ms, "n_units": int(n_units)}))
        raise SystemExit(0)

    if mode == "pc_full":
        t_pc = time.perf_counter()
        analyzer.compute("random_spikes", method="all")
        analyzer.compute("waveforms")
        analyzer.compute("templates")
        analyzer.compute("principal_components", n_components=3, mode="by_channel_local")
        pc_ms = (time.perf_counter() - t_pc) * 1000.0
        print(json.dumps({"pc_ms": pc_ms, "n_units": int(n_units)}))
        raise SystemExit(0)
    """
)


def benchmark_spikeinterface(
    phy_dir: Path,
    *,
    python_exe: str,
    probe: dict[str, Any],
    trials: int,
    drop_caches_cmd: str | None = None,
) -> dict[str, Any]:
    if not probe.get("installed"):
        return _not_installed_entry("spikeinterface", str(probe.get("reason", "spikeinterface not installed")))

    cold_trials: list[float] = []
    cold_mems: list[dict[str, Any]] = []
    cold_states: list[dict[str, Any]] = []
    n_units = 0
    for _ in range(trials):
        cs = evict_dataset_page_cache([phy_dir], drop_caches_cmd=drop_caches_cmd, clear_sorrel_cache=False)
        cold_states.append(cs)
        res = run_monitored_command([python_exe, "-c", _SI_WORKER, "open", str(phy_dir)])
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        payload = json.loads(res["stdout"].strip().splitlines()[-1])
        n_units = int(payload.get("n_units", n_units))
        cold_trials.append(res["wall_ms"])
        cold_mems.append(res["memory"])

    warm_state = warm_dataset_page_cache([phy_dir])
    run_monitored_command([python_exe, "-c", _SI_WORKER, "open", str(phy_dir)])
    warm_trials: list[float] = []
    warm_mems: list[dict[str, Any]] = []
    for _ in range(trials):
        res = run_monitored_command([python_exe, "-c", _SI_WORKER, "open", str(phy_dir)])
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        warm_trials.append(res["wall_ms"])
        warm_mems.append(res["memory"])

    qc_trials, qc_mems, qc_errors = [], [], []
    pc500_trials, pc500_mems, pc500_errors = [], [], []
    pcfull_trials, pcfull_mems, pcfull_errors = [], [], []

    for _ in range(trials):
        r_qc = run_monitored_command([python_exe, "-c", _SI_WORKER, "qc", str(phy_dir)])
        if r_qc["exit_code"] == 0:
            p = json.loads(r_qc["stdout"].strip().splitlines()[-1])
            qc_trials.append(float(p["qc_ms"]))
            qc_mems.append(r_qc["memory"])
        else:
            qc_errors.append(r_qc["stderr"].strip()[:240])

        r_500 = run_monitored_command([python_exe, "-c", _SI_WORKER, "pc_500", str(phy_dir)])
        if r_500["exit_code"] == 0:
            p = json.loads(r_500["stdout"].strip().splitlines()[-1])
            pc500_trials.append(float(p["pc_ms"]))
            pc500_mems.append(r_500["memory"])
        else:
            pc500_errors.append(r_500["stderr"].strip()[:240])

        r_full = run_monitored_command([python_exe, "-c", _SI_WORKER, "pc_full", str(phy_dir)])
        if r_full["exit_code"] == 0:
            p = json.loads(r_full["stdout"].strip().splitlines()[-1])
            pcfull_trials.append(float(p["pc_ms"]))
            pcfull_mems.append(r_full["memory"])
        else:
            pcfull_errors.append(r_full["stderr"].strip()[:240])

    qc_ok = len(qc_trials) == trials
    pc500_ok = len(pc500_trials) == trials
    pcfull_ok = len(pcfull_trials) == trials

    qc_summary = summarize_trials(qc_trials)
    units_per_sec = (
        (n_units / (qc_summary["median_ms"] / 1000.0))
        if (qc_ok and qc_summary["median_ms"] and qc_summary["median_ms"] > 0)
        else None
    )

    pc_overall = "ok" if (pc500_ok and pcfull_ok) else ("partial" if (pc500_ok or pcfull_ok) else "error")

    return {
        "status": "ok" if (qc_ok and pc500_ok and pcfull_ok) else "partial",
        "version": probe.get("version"),
        "startup": {
            "cold_cache": {
                "status": "ok",
                "trials_ms": cold_trials,
                "summary": summarize_trials(cold_trials),
                "cache_state": aggregate_cold_cache_states(cold_states),
                "memory": aggregate_trial_memory_profiles(cold_mems),
            },
            "warm_cache": {
                "status": "ok",
                "trials_ms": warm_trials,
                "summary": summarize_trials(warm_trials),
                "cache_state": warm_state,
                "memory": aggregate_trial_memory_profiles(warm_mems),
            },
        },
        "qc_table": {
            "status": "ok" if qc_ok else "error",
            "wall_ms_trials": qc_trials,
            "summary": qc_summary,
            "n_units": n_units,
            "units_per_sec": units_per_sec,
            "errors": qc_errors,
            "memory": aggregate_trial_memory_profiles(qc_mems),
        },
        "pc_extraction": {
            "status": pc_overall,
            "subsample_500": {
                "status": "ok" if pc500_ok else "error",
                "trials_ms": pc500_trials,
                "summary": summarize_trials(pc500_trials),
                "errors": pc500_errors,
                "memory": aggregate_trial_memory_profiles(pc500_mems),
            },
            "full_spikes": {
                "status": "ok" if pcfull_ok else "error",
                "trials_ms": pcfull_trials,
                "summary": summarize_trials(pcfull_trials),
                "errors": pcfull_errors,
                "memory": aggregate_trial_memory_profiles(pcfull_mems),
            },
        },
    }


# ---------------------------------------------------------------------------
# 4. MClust (MATLAB / Octave) external receipt ingestion
# ---------------------------------------------------------------------------

def _normalize_matlab_memory(mem: Any) -> dict[str, Any] | None:
    """Normalize MATLAB `jsonencode` memory structs (`[]` -> `None`) while preserving snapshot semantics."""
    if not isinstance(mem, dict):
        return None

    def _opt_int(val: Any) -> int | None:
        if val is None or isinstance(val, (bool, list, dict, tuple)):
            return None
        try:
            return int(round(float(val)))
        except (TypeError, ValueError):
            return None

    return {
        "measurement_mode": str(mem.get("measurement_mode", "post_run_snapshot")),
        "sampling_hz": _opt_int(mem.get("sampling_hz")) or 0,
        "samples_collected": _opt_int(mem.get("samples_collected")) or 0,
        "ru_maxrss_kib": _opt_int(mem.get("ru_maxrss_kib")),
        "rss_total_peak_kib": _opt_int(mem.get("rss_total_peak_kib")),
        "vm_hwm_peak_kib": _opt_int(mem.get("vm_hwm_peak_kib")),
        "pss_peak_kib": _opt_int(mem.get("pss_peak_kib")),
        "private_dirty_peak_kib": _opt_int(mem.get("private_dirty_peak_kib")),
        "anonymous_peak_kib": _opt_int(mem.get("anonymous_peak_kib")),
        "file_clean_mmap_peak_kib": _opt_int(mem.get("file_clean_mmap_peak_kib")),
        "shared_clean_peak_kib": _opt_int(mem.get("shared_clean_peak_kib")),
        "private_clean_peak_kib": _opt_int(mem.get("private_clean_peak_kib")),
        "accounting_note": str(
            mem.get(
                "accounting_note",
                "Post-run MATLAB/Octave snapshot (not 50 Hz continuous monitoring)",
            )
        ),
    }


def ingest_mclust_results(mclust_json_path: Path | None) -> dict[str, Any]:
    """Ingest results emitted by `scripts/sysbench/mclust_bench.m`, or mark `not_installed`."""
    if mclust_json_path is None:
        return {
            "status": "not_installed",
            "reason": (
                "MATLAB/MClust not present on this host. Run `scripts/sysbench/mclust_bench.m` "
                "on a licensed MATLAB (or GNU Octave) workstation and pass `--mclust-results <file.json>`."
            ),
            "install_hint": "scripts/sysbench/mclust_bench.m",
        }
    if not mclust_json_path.exists():
        return {"status": "error", "error": f"--mclust-results file not found: {mclust_json_path}"}
    data = json.loads(mclust_json_path.read_text(encoding="utf-8"))
    load_cold = [float(x) for x in data.get("load_cold_trials_ms", []) if not isinstance(x, list)]
    raw_warm = data.get("load_warm_trials_ms", data.get("load_trials_ms", []))
    load_warm = [float(x) for x in (raw_warm if isinstance(raw_warm, list) else [raw_warm])]
    raw_cut = data.get("lasso_cut_trials_ms", [])
    lasso_cut = [float(x) for x in (raw_cut if isinstance(raw_cut, list) else [raw_cut])]
    mem = _normalize_matlab_memory(data.get("memory"))
    return {
        "status": "ok",
        "version": data.get("matlab_or_octave_version", "unknown"),
        "source_file": str(mclust_json_path),
        "ntt_workflow": {
            "status": "ok",
            "load_cold_trials_ms": load_cold,
            "load_cold_summary": summarize_trials(load_cold) if load_cold else None,
            "load_warm_trials_ms": load_warm,
            "load_warm_summary": summarize_trials(load_warm) if load_warm else None,
            "lasso_polygon_select_trials_ms": lasso_cut,
            "lasso_polygon_select_summary": summarize_trials(lasso_cut) if lasso_cut else None,
            "durable_fsync": False,
            "durability_mechanism": data.get("durability_mechanism", "MATLAB MClust in-memory cut / .t save"),
            "memory": mem,
        },
    }
