#!/usr/bin/env python3
"""Fair head-to-head systems efficiency benchmark runner (`sorrel.sysbench/v1`).

Benchmarks `Sorrel 0.6.0` (release binary) against:
  - `phy2` (`TemplateController` headless / Qt offscreen)
  - `SpikeInterface` (`SortingAnalyzer` / `SortingView` precomputation)
  - Pure-Python (MATLAB-free) direct `.ntt` load & lasso cut
  - Optional `MClust` (MATLAB / Octave) external receipt ingestion (`--mclust-results`)

Key methodological guarantees:
  1. Explicit cold-cache vs. warm-cache separation (`fsync` + `posix_fadvise(POSIX_FADV_DONTNEED)`
     verified by Linux `mincore()`, or optional privileged `--drop-caches-cmd`), `N >= 7` trials,
     reporting median, IQR, p95, p99, and raw per-trial timings.
  2. Honest Linux `/proc/<pid>/smaps_rollup` memory accounting sampled at 50 Hz (+ `wait4`
     `ru_maxrss` + synchronous pre-exit snapshots) separating anonymous heap (`Private_Dirty`)
     from reclaimable memory-mapped clean file pages (`Private_Clean + Shared_Clean`).
  3. Transparent `fsync` durability parity: Sorrel's `DiskJournal::append` calls `File::sync_all`
     on every split/merge/undo; `phy2` edits are in-memory until `save()` (un-fsynced) and are
     benchmarked both natively (`durable_fsync: false`) and with explicit `os.fsync` parity
     (`durable_fsync: true`).
  4. Tidy `figure2_summary` table embedded in `sysbench_results.json` for manuscript Figure 2 plots.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# Support both `python3 scripts/sysbench/run_head_to_head.py` and `python3 -m scripts.sysbench.run_head_to_head`
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.sysbench.cache_control import (
    aggregate_cold_cache_states,
    evict_dataset_page_cache,
    fadvise_available,
    warm_dataset_page_cache,
)
from scripts.sysbench.competitors import (
    benchmark_ntt_direct_python,
    benchmark_phy2,
    benchmark_spikeinterface,
    compute_ntt_lasso_selection,
    ingest_mclust_results,
    probe_python_competitors,
)
from scripts.sysbench.generate_scales import DEFAULT_SEED, generate_all_scales, get_scale_configs
from scripts.sysbench.mem_monitor import (
    SAMPLING_HZ,
    ProcessMemorySampler,
    aggregate_trial_memory_profiles,
    run_monitored_command,
    summarize_memory_samples,
)
from scripts.sysbench.schema import (
    CANONICAL_SCALES,
    SCHEMA_VERSION,
    build_figure2_summary,
    summarize_trials,
    validate_sysbench_receipt,
)


def _find_sorrel_binary(explicit: str | None) -> str:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"--sorrel-bin not found: {p}")
        return str(p)
    env_bin = os.environ.get("SORREL_BIN")
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    release_candidate = _REPO_ROOT / "target" / "release" / "sorrel"
    if release_candidate.exists() and os.access(release_candidate, os.X_OK):
        return str(release_candidate)
    which = shutil.which("sorrel")
    if which:
        return which
    debug_candidate = _REPO_ROOT / "target" / "debug" / "sorrel"
    if debug_candidate.exists() and os.access(debug_candidate, os.X_OK):
        return str(debug_candidate)
    raise FileNotFoundError(
        "Could not locate `sorrel` binary (checked target/release/sorrel, PATH, target/debug/sorrel). "
        "Pass --sorrel-bin /path/to/sorrel."
    )


def _collect_hardware_info(work_dir: Path, sorrel_bin: str) -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    physical_cores: set[tuple[str, str]] = set()
    if Path("/proc/cpuinfo").exists():
        phys_id = "0"
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name") and cpu_model in ("", "unknown", "x86_64", "aarch64"):
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                physical_cores.add((phys_id, line.split(":", 1)[1].strip()))

    ram_total_mib: float | None = None
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    ram_total_mib = round(int(parts[1]) / 1024.0, 2)
                break

    fs_type = "unknown"
    mount_point = "unknown"
    nvme_device = "unknown"
    df_proc = subprocess.run(["df", "-T", str(work_dir)], capture_output=True, text=True, check=False)
    if df_proc.returncode == 0:
        lines = [ln for ln in df_proc.stdout.splitlines() if ln.strip()]
        if len(lines) >= 2:
            cols = lines[-1].split()
            if len(cols) >= 7:
                nvme_device = cols[0]
                fs_type = cols[1]
                mount_point = cols[6]

    gpu_adapters: list[str] = []
    gpu_proc = subprocess.run([sorrel_bin, "gpu-check"], capture_output=True, text=True, check=False, timeout=20)
    if gpu_proc.returncode == 0:
        for ln in gpu_proc.stdout.splitlines():
            s = ln.strip()
            if s and not s.startswith("kernels:") and not s.startswith("GUI device:") and not s.startswith("["):
                gpu_adapters.append(s)

    uname = platform.uname()
    return {
        "cpu_model": cpu_model,
        "cpu_cores_logical": os.cpu_count() or 1,
        "cpu_cores_physical": len(physical_cores) if physical_cores else None,
        "ram_total_mib": ram_total_mib,
        "filesystem_type": fs_type,
        "mount_point": mount_point,
        "nvme_device": nvme_device,
        "gpu_adapters": gpu_adapters,
        "os_name": uname.system,
        "kernel_release": uname.release,
        "architecture": uname.machine,
        "hostname": uname.node,
    }


def _collect_software_info(sorrel_bin: str, comp_probe: dict[str, dict[str, Any]], mclust_info: dict[str, Any]) -> dict[str, Any]:
    git_sha = "unknown"
    git_dirty: bool | None = None
    g1 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), capture_output=True, text=True, check=False)
    if g1.returncode == 0:
        git_sha = g1.stdout.strip()
    g2 = subprocess.run(["git", "status", "--porcelain"], cwd=str(_REPO_ROOT), capture_output=True, text=True, check=False)
    if g2.returncode == 0:
        git_dirty = bool(g2.stdout.strip())

    sorrel_ver = "unknown"
    sv = subprocess.run([sorrel_bin, "--version"], capture_output=True, text=True, check=False)
    if sv.returncode == 0:
        sorrel_ver = sv.stdout.strip()

    return {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "sorrel_version": sorrel_ver,
        "sorrel_binary": sorrel_bin,
        "python_version": platform.python_version(),
        "competitors": {
            "phy2": comp_probe.get("phy2", {"installed": False, "version": None}),
            "spikeinterface": comp_probe.get("spikeinterface", {"installed": False, "version": None}),
            "h5py": comp_probe.get("h5py", {"installed": False, "version": None}),
            "zarr": comp_probe.get("zarr", {"installed": False, "version": None}),
            "vispy": comp_probe.get("vispy", {"installed": False, "version": None}),
            "mclust": {
                "installed": mclust_info.get("status") == "ok",
                "version": mclust_info.get("version"),
            },
        },
    }


class SorrelMcpClient:
    """Persistent stdio JSON-RPC client for `sorrel mcp` with 50 Hz `smaps_rollup` monitoring."""

    def __init__(self, sorrel_bin: str, dataset_path: Path, extra_args: list[str] | None = None) -> None:
        self.cmd = [sorrel_bin, "mcp", *(extra_args or []), str(dataset_path)]
        self.proc: subprocess.Popen[bytes] | None = None
        self.sampler: ProcessMemorySampler | None = None
        self._next_id = 1
        self.ru_maxrss_kib: int | None = None
        self.parent_rss_at_spawn_kib: int | None = None
        self.startup_ms: float = 0.0
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread: threading.Thread | None = None

    def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        try:
            while True:
                chunk = self.proc.stderr.read(4096)
                if not chunk:
                    break
                if len(self._stderr_chunks) < 32:
                    self._stderr_chunks.append(chunk)
        except OSError:
            pass

    def __enter__(self) -> "SorrelMcpClient":
        try:
            parent_exe = os.readlink("/proc/self/exe") if sys.platform.startswith("linux") else None
        except OSError:
            parent_exe = None
        try:
            if sys.platform.startswith("linux"):
                for line in Path("/proc/self/status").read_text(encoding="ascii", errors="ignore").splitlines():
                    if line.startswith("VmRSS:"):
                        self.parent_rss_at_spawn_kib = int(line.split()[1])
                        break
        except (OSError, ValueError):
            pass
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self.sampler = ProcessMemorySampler(
            self.proc.pid,
            sampling_hz=SAMPLING_HZ,
            skip_if_exe_equals=parent_exe,
        )
        self.sampler.start()
        resp = self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "sorrel-sysbench", "version": "1.0"},
            },
        )
        if "error" in resp:
            raise RuntimeError(f"sorrel mcp initialize failed: {resp['error']}")
        self.startup_ms = (time.perf_counter() - t0) * 1000.0
        self.sampler.capture_sync()
        return self

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n"
        self.proc.stdin.write(line.encode("utf-8"))
        self.proc.stdin.flush()
        raw = self.proc.stdout.readline()
        if not raw:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
            err = b"".join(self._stderr_chunks).decode("utf-8", errors="replace")
            raise RuntimeError(f"sorrel mcp EOF on {method}: {err.strip()}")
        return json.loads(raw.decode("utf-8"))
    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> tuple[float, dict[str, Any]]:
        t0 = time.perf_counter()
        resp = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if "error" in resp:
            raise RuntimeError(f"MCP tool {name} JSON-RPC error: {resp['error']}")
        result = resp.get("result", {})
        if result.get("isError"):
            text = ""
            for c in result.get("content", []):
                if isinstance(c, dict) and c.get("type") == "text":
                    text += c.get("text", "")
            raise RuntimeError(f"MCP tool {name} returned isError=true: {text}")
        return elapsed_ms, result

    def capture_memory_sync(self) -> None:
        if self.sampler is not None:
            self.sampler.capture_sync()

    def close_and_profile(self) -> dict[str, Any]:
        if self.proc is None:
            return summarize_memory_samples([])
        if self.sampler is not None:
            self.sampler.capture_sync()
        try:
            if self.proc.stdin is not None and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            _, status, rusage = os.wait4(self.proc.pid, 0)
            self.ru_maxrss_kib = int(rusage.ru_maxrss // 1024) if sys.platform == "darwin" else int(rusage.ru_maxrss)
            if os.WIFEXITED(status):
                self.proc.returncode = os.WEXITSTATUS(status)
            elif os.WIFSIGNALED(status):
                self.proc.returncode = -os.WTERMSIG(status)
        except ChildProcessError:
            pass
        finally:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
            if self.proc.stdout:
                self.proc.stdout.close()
            if self.proc.stderr:
                self.proc.stderr.close()
        profile = (
            self.sampler.build_profile(
                ru_maxrss_kib=self.ru_maxrss_kib,
                parent_rss_at_spawn_kib=self.parent_rss_at_spawn_kib,
            )
            if self.sampler is not None
            else summarize_memory_samples(
                [],
                ru_maxrss_kib=self.ru_maxrss_kib,
                parent_rss_at_spawn_kib=self.parent_rss_at_spawn_kib,
            )
        )
        if self.sampler is not None:
            self.sampler.stop()
        self.proc = None
        return profile

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            self.close_and_profile()


def _copy_phy_isolated(phy_dir: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for item in phy_dir.iterdir():
        if item.name in (".sorrel", "sorrel.journal", "sorrel.journal.lock"):
            continue
        target = dst / item.name
        if item.name == "recording.dat":
            os.symlink(item.resolve(), target)
        elif item.is_file():
            shutil.copy2(item, target)
    return dst


def _parse_list_clusters_tsv(result: dict[str, Any]) -> list[tuple[int, int]]:
    """Return list of `(cluster_id, n_spikes)` from `list_clusters` MCP response."""
    text = ""
    for item in result.get("content", []):
        if isinstance(item, dict) and item.get("type") == "text":
            text += item.get("text", "")
    out: list[tuple[int, int]] = []
    for line in text.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 2:
            try:
                out.append((int(parts[0]), int(parts[1])))
            except ValueError:
                pass
    return out


def _measure_sorrel_startup(
    sorrel_bin: str,
    target_path: Path,
    *,
    trials: int,
    drop_caches_cmd: str | None,
) -> dict[str, Any]:
    """Measure cold-cache and warm-cache `sorrel describe --json` startup latency + honest heap/mmap memory."""
    cold_trials: list[float] = []
    cold_mems: list[dict[str, Any]] = []
    cold_states: list[dict[str, Any]] = []

    for _ in range(trials):
        cs = evict_dataset_page_cache([target_path], drop_caches_cmd=drop_caches_cmd, clear_sorrel_cache=True)
        cold_states.append(cs)
        res = run_monitored_command([sorrel_bin, "describe", "--json", str(target_path)])
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        cold_trials.append(res["wall_ms"])
        cold_mems.append(res["memory"])

    # Keep `describe` memory separate from post-load steady-state `sorrel mcp` probe
    # memory so unrelated operations never contaminate measured-command peaks.
    cold_mem = aggregate_trial_memory_profiles(cold_mems)
    evict_dataset_page_cache([target_path], drop_caches_cmd=drop_caches_cmd, clear_sorrel_cache=True)
    with SorrelMcpClient(sorrel_bin, target_path) as cli:
        cli.call_tool("list_clusters", {})
        cli.capture_memory_sync()
        cold_probe_mem = cli.close_and_profile()

    warm_state = warm_dataset_page_cache([target_path])
    # 1 unmeasured warmup
    run_monitored_command([sorrel_bin, "describe", "--json", str(target_path)])

    warm_trials: list[float] = []
    warm_mems: list[dict[str, Any]] = []
    for _ in range(trials):
        res = run_monitored_command([sorrel_bin, "describe", "--json", str(target_path)])
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        warm_trials.append(res["wall_ms"])
        warm_mems.append(res["memory"])

    warm_mem = aggregate_trial_memory_profiles(warm_mems)
    with SorrelMcpClient(sorrel_bin, target_path) as cli:
        cli.call_tool("list_clusters", {})
        cli.capture_memory_sync()
        warm_probe_mem = cli.close_and_profile()

    return {
        "cold_cache": {
            "status": "ok",
            "trials_ms": cold_trials,
            "summary": summarize_trials(cold_trials),
            "cache_state": aggregate_cold_cache_states(cold_states),
            "memory": cold_mem,
            "post_load_steady_state_memory": cold_probe_mem,
        },
        "warm_cache": {
            "status": "ok",
            "trials_ms": warm_trials,
            "summary": summarize_trials(warm_trials),
            "cache_state": warm_state,
            "memory": warm_mem,
            "post_load_steady_state_memory": warm_probe_mem,
        },
    }


def _benchmark_sorrel_nwb_asset(
    sorrel_bin: str,
    asset_path: Path | None,
    *,
    fmt_label: str,
    has_trace: bool,
    trace_frames: int,
    n_channels: int,
    sample_rate_hz: float,
    trials: int,
    n_windows: int,
) -> dict[str, Any]:
    if asset_path is None or not asset_path.exists():
        return {"status": "skipped", "reason": f"NWB-{fmt_label} fixture not generated"}

    # Warmup + N open trials
    warm_res = run_monitored_command([sorrel_bin, "describe", "--json", str(asset_path)])
    rec_dur_s = (trace_frames / sample_rate_hz) if (trace_frames > 0 and sample_rate_hz > 0) else 4.0
    if warm_res["exit_code"] == 0 and warm_res["stdout"].strip():
        try:
            desc = json.loads(warm_res["stdout"])
            if isinstance(desc.get("duration_s"), (int, float)) and desc["duration_s"] > 0:
                rec_dur_s = float(desc["duration_s"])
            elif (
                isinstance(desc.get("n_samples"), (int, float))
                and isinstance(desc.get("sample_rate"), (int, float))
                and desc["sample_rate"] > 0
                and desc["n_samples"] > 0
            ):
                rec_dur_s = float(desc["n_samples"]) / float(desc["sample_rate"])
        except ValueError:
            pass
    win_len_s = min(1.0, max(0.1, rec_dur_s))
    n_win_slots = max(1, min(4, int(max(0.0, rec_dur_s - win_len_s)) + 1))
    open_trials: list[float] = []
    open_mems: list[dict[str, Any]] = []
    for _ in range(trials):
        res = run_monitored_command([sorrel_bin, "describe", "--json", str(asset_path)])
        if res["exit_code"] != 0:
            return {"status": "error", "error": res["stderr"].strip()}
        open_trials.append(res["wall_ms"])
        open_mems.append(res["memory"])

    # Interactive spike-window & raw-waveform snippet reads via `sorrel mcp`
    spike_window_trials: list[float] = []
    waveform_trials: list[float] = []
    mcp_mem: dict[str, Any]
    with SorrelMcpClient(sorrel_bin, asset_path) as cli:
        _, lc = cli.call_tool("list_clusters", {})
        units = _parse_list_clusters_tsv(lc)
        cid0 = units[0][0] if units else 0
        cli.call_tool("probe", {"q": f"window {cid0} 0 {win_len_s:.1f}"})
        for w in range(n_windows):
            t0_s = float(w % n_win_slots)
            t1_s = min(rec_dur_s, t0_s + win_len_s)
            ms, _ = cli.call_tool("probe", {"q": f"window {cid0} {t0_s:.1f} {t1_s:.1f}"})
            spike_window_trials.append(ms)
        if has_trace:
            for _ in range(trials):
                try:
                    ms_wf, _ = cli.call_tool("probe", {"q": f"waveform {cid0}"})
                    waveform_trials.append(ms_wf)
                except RuntimeError:
                    break
        cli.capture_memory_sync()
        mcp_mem = cli.close_and_profile()

    # Real Sorrel Rust NWB raw trace window streaming (`sorrel export-phy --copy-raw`
    # executes `NwbProvider::read_trace` over every sample of the NWB ElectricalSeries
    # plus durable write+fsync, providing an authentic Sorrel binary lower-bound on
    # raw 1-s trace window throughput with zero Python mock reads).
    stream_per_1s_trials: list[float] = []
    stream_mems: list[dict[str, Any]] = []
    raw_1s_bytes_per_window = int(round(sample_rate_hz)) * n_channels * 2
    raw_1s_status = "skipped_no_electrical_series"
    raw_1s_method = "none"
    trace_seconds = (trace_frames / sample_rate_hz) if (trace_frames > 0 and sample_rate_hz > 0) else 0.0

    if has_trace and trace_seconds > 0:
        for _ in range(trials):
            with tempfile.TemporaryDirectory(prefix=f"sysbench_nwb_{fmt_label.lower()}_") as td:
                out_dir = Path(td) / "phy_out"
                res = run_monitored_command(
                    [sorrel_bin, "export-phy", "--copy-raw", "--out", str(out_dir), str(asset_path)]
                )
                if res["exit_code"] == 0:
                    stream_per_1s_trials.append(res["wall_ms"] / trace_seconds)
                    stream_mems.append(res["memory"])
        if len(stream_per_1s_trials) == trials:
            raw_1s_status = "ok"
            raw_1s_method = (
                f"sorrel export-phy --copy-raw (real Rust NwbProvider::read_trace over "
                f"{trace_seconds:.1f}s ElectricalSeries + write/fsync, normalized per 1s window)"
            )
        elif stream_per_1s_trials:
            raw_1s_status = "error"

    # Keep open, interactive MCP probe, and export-phy streaming memory strictly separated.
    open_mem = aggregate_trial_memory_profiles(open_mems)
    stream_mem = aggregate_trial_memory_profiles(stream_mems) if stream_mems else None
    raw_1s_summary = summarize_trials(stream_per_1s_trials) if stream_per_1s_trials else None
    med_ms = raw_1s_summary.get("median_ms") if raw_1s_summary else None
    windows_per_sec = (1000.0 / med_ms) if (med_ms and med_ms > 0) else None
    throughput_mb_s = (
        (windows_per_sec * raw_1s_bytes_per_window / 1_000_000.0)
        if (windows_per_sec is not None and raw_1s_status == "ok")
        else None
    )

    return {
        "status": "ok",
        "path": str(asset_path),
        "has_electrical_series_trace": has_trace,
        "open_trials_ms": open_trials,
        "open_summary": summarize_trials(open_trials),
        "open_memory": open_mem,
        "mcp_memory": mcp_mem,
        "spike_window_1s_probe": {
            "n_windows": len(spike_window_trials),
            "trials_ms": spike_window_trials,
            "summary": summarize_trials(spike_window_trials),
            "measurement_path": "sorrel mcp probe window (spike-train stats over 1s slice)",
        },
        "raw_waveform_probe": {
            "n_probes": len(waveform_trials),
            "trials_ms": waveform_trials,
            "summary": summarize_trials(waveform_trials) if waveform_trials else None,
            "measurement_path": "sorrel mcp probe waveform (NwbProvider raw snippet reads)",
        },
        "trace_1s_windows": {
            "status": raw_1s_status,
            "n_windows": int(round(trace_seconds)) if raw_1s_status == "ok" else 0,
            "bytes_per_window": raw_1s_bytes_per_window if raw_1s_status == "ok" else 0,
            "trials_ms": stream_per_1s_trials,
            "summary": raw_1s_summary,
            "windows_per_sec": windows_per_sec,
            "throughput_mb_s": throughput_mb_s,
            "includes_export_write_and_fsync": raw_1s_status == "ok",
            "measurement_path": raw_1s_method,
            "memory": stream_mem,
        },
    }


def _assert_safe_output_path(path: Path) -> Path:
    """Refuse writes targeting protected historical benchmark artifacts."""
    resolved = path.expanduser().resolve()
    posix = resolved.as_posix()
    if posix.endswith("/bench/results.sqlite") or posix == "bench/results.sqlite":
        raise ValueError(f"Refusing to overwrite protected historical artifact: {path}")
    if "/bench/variants/" in posix or posix.endswith("/bench/variants"):
        raise ValueError(f"Refusing to write inside protected historical directory bench/variants: {path}")
    return resolved


def _parse_profile_frames_args(
    raw_entries: list[str] | None,
) -> tuple[dict[str, Path], Path | None]:
    """Parse `--sorrel-profile-frames-json` entries accepting `SCALE=PATH` or a single bare `PATH`."""
    by_scale: dict[str, Path] = {}
    bare_path: Path | None = None
    for raw in raw_entries or []:
        if "=" in raw:
            scale_tok, p_str = raw.split("=", 1)
            scale_key = scale_tok.strip().upper()
            if scale_key not in CANONICAL_SCALES:
                raise ValueError(
                    f"Invalid scale prefix {scale_tok!r} in --sorrel-profile-frames-json; "
                    f"expected one of {CANONICAL_SCALES}"
                )
            by_scale[scale_key] = Path(p_str).expanduser()
        else:
            if bare_path is not None:
                raise ValueError(
                    "Multiple bare --sorrel-profile-frames-json paths provided; use SCALE=PATH (e.g. NP1=..., NP2=...)"
                )
            bare_path = Path(raw).expanduser()
    return by_scale, bare_path


def _ingest_sorrel_gui_profile(
    profile_json_path: Path | None,
    *,
    sorrel_bin: str,
    phy_dir: Path,
    run_gui_profile: bool,
    expected_scale: str | None = None,
    expected_spikes: int | None = None,
    expected_channels: int | None = None,
    explicit_for_scale: bool = False,
    multi_scale_run: bool = False,
) -> dict[str, Any]:
    """Ingest `SORREL_PROFILE_FRAMES_JSON` (schema_version=1 from `crates/sorrel-ui/src/profile.rs`)."""
    if profile_json_path is not None:
        if not profile_json_path.exists():
            return {"status": "error", "error": f"--sorrel-profile-frames-json not found: {profile_json_path}"}
        data = json.loads(profile_json_path.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            return {
                "status": "error",
                "error": f"Unsupported frame profile schema_version={data.get('schema_version')!r} (expected 1)",
            }
        prof_scale = data.get("scale")
        prof_spikes = data.get("spikes")
        prof_channels = data.get("channels")
        mismatch_reasons: list[str] = []
        if expected_scale is not None and prof_scale is not None and str(prof_scale).upper() != expected_scale.upper():
            mismatch_reasons.append(f"scale={prof_scale!r} != expected {expected_scale!r}")
        if expected_spikes is not None and prof_spikes is not None and int(prof_spikes) != int(expected_spikes):
            mismatch_reasons.append(f"spikes={prof_spikes} != expected {expected_spikes}")
        if expected_channels is not None and prof_channels is not None and int(prof_channels) != int(expected_channels):
            mismatch_reasons.append(f"channels={prof_channels} != expected {expected_channels}")
        if multi_scale_run and not explicit_for_scale and prof_scale is None and (prof_spikes is None or prof_channels is None):
            mismatch_reasons.append(
                "ambiguous single profile missing spikes/channels metadata across a multi-scale run; pass SCALE=PATH"
            )
        if mismatch_reasons:
            msg = (
                f"Frame profile {profile_json_path.name} does not match scale {expected_scale}: "
                + "; ".join(mismatch_reasons)
            )
            if explicit_for_scale:
                return {"status": "error", "error": msg}
            return {"status": "skipped", "reason": msg}
        return {
            "status": "ok",
            "source": profile_json_path.name,
            "schema_version": data.get("schema_version"),
            "scenario": data.get("scenario"),
            "capacity": data.get("capacity"),
            "dropped": data.get("dropped"),
            "dropped_frames": data.get("dropped"),
            "backend_mode": data.get("backend_mode"),
            "adapter": data.get("adapter"),
            "spikes": prof_spikes,
            "channels": prof_channels,
            "n_frames": len(data.get("frames", [])),
            "stages": data.get("stages"),
            "trace_by_backend": data.get("trace_by_backend"),
        }

    if not run_gui_profile:
        return {
            "status": "skipped_no_display",
            "reason": (
                "GUI profiling not enabled in headless mode. Pass --run-gui-profile on a host "
                "with a Vulkan/GL display, or pass --sorrel-profile-frames-json SCALE=<frame_profile.json>."
            ),
        }

    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return {
            "status": "skipped_no_display",
            "reason": "Neither DISPLAY nor WAYLAND_DISPLAY is set; skipping GUI frame capture.",
        }

    with tempfile.TemporaryDirectory(prefix="sysbench_gui_") as td:
        out_prof = Path(td) / "frame_profile.json"
        env = dict(os.environ)
        env["SORREL_PROFILE_FRAMES_JSON"] = str(out_prof)
        env["SORREL_PROFILE_BENCH_SCRIPT"] = "scaling:20"
        res = run_monitored_command(
            [sorrel_bin, "run", "--standalone", str(phy_dir)],
            env=env,
            timeout_s=45.0,
        )
        if out_prof.exists():
            data = json.loads(out_prof.read_text(encoding="utf-8"))
            return {
                "status": "ok",
                "source": "live_SORREL_PROFILE_FRAMES_JSON",
                "schema_version": data.get("schema_version"),
                "scenario": data.get("scenario"),
                "capacity": data.get("capacity"),
                "dropped": data.get("dropped"),
                "dropped_frames": data.get("dropped"),
                "backend_mode": data.get("backend_mode"),
                "adapter": data.get("adapter"),
                "spikes": data.get("spikes"),
                "channels": data.get("channels"),
                "n_frames": len(data.get("frames", [])),
                "stages": data.get("stages"),
                "trace_by_backend": data.get("trace_by_backend"),
                "memory": res["memory"],
            }
        return {
            "status": "skipped_no_display",
            "reason": f"GUI run exited {res['exit_code']} without writing profile: {res['stderr'][:240]}",
        }


def benchmark_sorrel_scale(
    scale_manifest: dict[str, Any],
    *,
    sorrel_bin: str,
    trials: int,
    n_switches: int,
    drop_caches_cmd: str | None,
    profile_frames_json: Path | None,
    run_gui_profile: bool,
    profile_explicit_for_scale: bool = False,
    multi_scale_run: bool = False,
) -> dict[str, Any]:
    """Run the full Sorrel systems benchmark suite on one scale fixture."""
    artifacts = scale_manifest["artifacts"]
    phy_dir = Path(artifacts["phy_dir"])
    n_channels = int(scale_manifest["n_channels"])
    sample_rate_hz = float(scale_manifest["sample_rate_hz"])

    # 1. Cold-cache vs. Warm-cache Startup Latency
    startup = _measure_sorrel_startup(
        sorrel_bin,
        phy_dir,
        trials=trials,
        drop_caches_cmd=drop_caches_cmd,
    )

    # 2. Interactive operations over persistent `sorrel mcp` (isolated copy so fixture stays pristine)
    with tempfile.TemporaryDirectory(prefix=f"sysbench_sorrel_{scale_manifest['scale']}_") as td:
        iso_phy = _copy_phy_isolated(phy_dir, Path(td) / "phy")

        seq_ms: list[float] = []
        rand_ms: list[float] = []
        seq_qc_ms: list[float] = []
        rand_qc_ms: list[float] = []
        switch_operation = "probe(waveform,acg)+metrics"
        split_ms: list[float] = []
        merge_ms: list[float] = []
        undo_ms: list[float] = []
        save_ms: list[float] = []
        rerank_cold_ms: float = 0.0
        rerank_post_edit_ms: list[float] = []
        brief_levels: dict[str, Any] = {}

        with SorrelMcpClient(sorrel_bin, iso_phy) as cli:
            _, lc_res = cli.call_tool("list_clusters", {})
            clusters = _parse_list_clusters_tsv(lc_res)
            live_ids = sorted(cid for cid, cnt in clusters if cnt > 10)
            if len(live_ids) < 3:
                live_ids = sorted(cid for cid, _ in clusters)

            def _probe_has_error_line(res: dict[str, Any]) -> bool:
                txt = "\n".join(
                    c.get("text", "") for c in res.get("content", []) if isinstance(c, dict)
                )
                return any(line.lstrip().startswith("error:") for line in txt.splitlines())

            # Warmup one metrics + probe inspection call and verify raw waveform support using
            # a single-query probe (multi-query probes report per-query failures as `error:` text
            # rather than `isError: true`).
            cli.call_tool("metrics", {"cluster": live_ids[0]})
            use_raw_waveform = True
            try:
                _, wf_res = cli.call_tool("probe", {"q": f"waveform {live_ids[0]}"})
                if _probe_has_error_line(wf_res):
                    raise RuntimeError("waveform probe returned error line")
                _, acg_res = cli.call_tool("probe", {"q": f"acg {live_ids[0]}"})
                if _probe_has_error_line(acg_res):
                    raise RuntimeError("acg probe returned error line")
            except RuntimeError:
                use_raw_waveform = False
                switch_operation = "probe(acg,epochs)+metrics"
                cli.call_tool("probe", {"q": [f"acg {live_ids[0]}", f"epochs {live_ids[0]}"]})

            def _switch_queries(cid: int) -> list[str]:
                if use_raw_waveform:
                    return [f"waveform {cid}", f"acg {cid}"]
                return [f"acg {cid}", f"epochs {cid}"]

            # 2a. 100 sequential & 100 random cluster switches exercising raw waveform + ACG
            # inspection plus QC row fetch (equivalent to phy2 select + get_waveforms + get_features).
            for i in range(n_switches):
                cid = live_ids[i % len(live_ids)]
                ms_probe, p_res = cli.call_tool("probe", {"q": _switch_queries(cid)})
                if _probe_has_error_line(p_res):
                    raise RuntimeError(f"cluster_switch probe failed for cluster {cid}: {p_res}")
                ms_qc, _ = cli.call_tool("metrics", {"cluster": cid})
                seq_ms.append(ms_probe + ms_qc)
                seq_qc_ms.append(ms_qc)

            rng = random.Random(DEFAULT_SEED)
            for _ in range(n_switches):
                cid = live_ids[rng.randrange(len(live_ids))]
                ms_probe, p_res = cli.call_tool("probe", {"q": _switch_queries(cid)})
                if _probe_has_error_line(p_res):
                    raise RuntimeError(f"cluster_switch probe failed for cluster {cid}: {p_res}")
                ms_qc, _ = cli.call_tool("metrics", {"cluster": cid})
                rand_ms.append(ms_probe + ms_qc)
                rand_qc_ms.append(ms_qc)
            # 2b. Cold suggest baseline before edits
            rerank_cold_ms, _ = cli.call_tool("suggest", {})

            # 2c. Split + Merge + Undo + Post-edit Suggest Rerank + Save (N >= 7 trials, real DiskJournal fsync!)
            n_edit_trials = max(7, trials)
            for idx in range(n_edit_trials):
                c_split = live_ids[idx % len(live_ids)]
                # Match phy2's exact half-cluster split (`competitors.py`: `max(1, len(spike_ids) // 2)`).
                cnt_map = dict(clusters)
                n_sp = max(2, cnt_map.get(c_split, 20))
                half_idx = list(range(0, max(1, n_sp // 2)))

                ms_sp, _ = cli.call_tool("split", {"cluster": c_split, "spike_idx": half_idx})
                split_ms.append(ms_sp)

                ms_u1, _ = cli.call_tool("undo", {})
                undo_ms.append(ms_u1)

                src = live_ids[idx % len(live_ids)]
                dst = live_ids[(idx + 1) % len(live_ids)]
                ms_mg, _ = cli.call_tool("merge", {"sources": [src], "target": dst})
                merge_ms.append(ms_mg)

                ms_rr, _ = cli.call_tool("suggest", {})
                rerank_post_edit_ms.append(ms_rr)

                ms_u2, _ = cli.call_tool("undo", {})
                undo_ms.append(ms_u2)

            # 2d. Save export (honoring requested `trials >= 7`)
            for _ in range(trials):
                ms_sv, _ = cli.call_tool("save", {})
                save_ms.append(ms_sv)

            # 2e. Brief L1, L2, L3 encoding via MCP (honoring requested `trials >= 7` + raw timings)
            for lvl in (1, 2, 3):
                lvl_times: list[float] = []
                last_bytes = 0
                for _ in range(trials):
                    ms_b, b_res = cli.call_tool("brief", {"level": lvl})
                    lvl_times.append(ms_b)
                    txt = "".join(
                        c.get("text", "") for c in b_res.get("content", []) if isinstance(c, dict)
                    )
                    last_bytes = len(txt.encode("utf-8"))
                brief_levels[f"L{lvl}"] = {
                    "trials_ms": lvl_times,
                    "summary": summarize_trials(lvl_times),
                    "output_bytes": last_bytes,
                    "estimated_tokens": round(last_bytes / 3.5, 1),
                }

            cli.capture_memory_sync()
            interactive_mem = cli.close_and_profile()

    # 3. Full QC table computation (`sorrel qc`, honoring requested `trials >= 7`, pure `sorrel qc` memory only).
    # Each trial runs against a fresh symlink-isolated workspace without `.sorrel/cache` so Sorrel
    # recomputes all QC metrics (including isolation/PC caches) from scratch, matching SpikeInterface.
    qc_trials: list[float] = []
    qc_mems: list[dict[str, Any]] = []
    for _ in range(trials):
        with tempfile.TemporaryDirectory(prefix="sysbench_qc_") as qd:
            qd_path = Path(qd)
            qc_in = qd_path / "phy_in"
            qc_out = qd_path / "out"
            qc_in.mkdir(parents=True, exist_ok=True)
            qc_out.mkdir(parents=True, exist_ok=True)
            for item in phy_dir.iterdir():
                if item.name in (".sorrel", "sorrel.journal", "sorrel.journal.lock"):
                    continue
                os.symlink(item.resolve(), qc_in / item.name)
            res = run_monitored_command([sorrel_bin, "qc", "--out", str(qc_out), str(qc_in)])
            if res["exit_code"] != 0:
                return {"status": "error", "error": f"sorrel qc failed: {res['stderr'].strip()}"}
            qc_trials.append(res["wall_ms"])
            qc_mems.append(res["memory"])

    qc_mem = aggregate_trial_memory_profiles(qc_mems)
    qc_summary = summarize_trials(qc_trials)
    n_units = int(scale_manifest["n_units"])
    qc_ups = (
        (n_units / (qc_summary["median_ms"] / 1000.0))
        if (qc_summary["median_ms"] and qc_summary["median_ms"] > 0)
        else None
    )

    # 4. Local NWB-Zarr and NWB-HDF5 open + 1-s trace window throughput
    zarr_path = Path(artifacts["nwb_zarr_path"]) if artifacts.get("nwb_zarr_path") else None
    h5_path = Path(artifacts["nwb_hdf5_path"]) if artifacts.get("nwb_hdf5_path") else None
    h5_has_trace = bool(artifacts.get("nwb_hdf5_has_trace", False))

    # If h5py was absent during generation, also verify trace-bearing NWB-HDF5 if repo fixture exists
    nwb_io = {
        "zarr": _benchmark_sorrel_nwb_asset(
            sorrel_bin,
            zarr_path,
            fmt_label="Zarr",
            has_trace=True,
            trace_frames=int(artifacts.get("nwb_zarr_trace_frames", 0)),
            n_channels=n_channels,
            sample_rate_hz=sample_rate_hz,
            trials=trials,
            n_windows=min(20, max(7, trials)),
        ),
        "hdf5": _benchmark_sorrel_nwb_asset(
            sorrel_bin,
            h5_path,
            fmt_label="HDF5",
            has_trace=h5_has_trace,
            trace_frames=int(artifacts.get("nwb_hdf5_trace_frames", 0)),
            n_channels=n_channels,
            sample_rate_hz=sample_rate_hz,
            trials=trials,
            n_windows=min(20, max(7, trials)),
        ),
    }

    # 5. Scale T: Zero-MATLAB Direct `.ntt` load + identical-selection lasso split commit
    ntt_workflow: dict[str, Any] | None = None
    if artifacts.get("ntt_path"):
        ntt_src = Path(artifacts["ntt_path"])
        ntt_startup = _measure_sorrel_startup(
            sorrel_bin,
            ntt_src,
            trials=trials,
            drop_caches_cmd=drop_caches_cmd,
        )
        # Compute the EXACT same 2D polygon lasso selection over ALL TT1.ntt records
        # that the Python competitor evaluates so split-commit latency is strictly
        # apples-to-apples on identical spike indices.
        shared_lasso_indices = compute_ntt_lasso_selection(ntt_src)
        ntt_split_commit_trials: list[float] = []
        with tempfile.TemporaryDirectory(prefix="sysbench_ntt_") as nd:
            ntt_copy = Path(nd) / "TT1.ntt"
            shutil.copy2(ntt_src, ntt_copy)
            with SorrelMcpClient(sorrel_bin, ntt_copy) as cli:
                _, ntt_lc = cli.call_tool("list_clusters", {})
                ntt_clusters = _parse_list_clusters_tsv(ntt_lc)
                ntt_cid = ntt_clusters[0][0] if ntt_clusters else 0
                for _ in range(trials):
                    ms_cut, _ = cli.call_tool(
                        "split",
                        {"cluster": ntt_cid, "spike_idx": shared_lasso_indices},
                    )
                    ntt_split_commit_trials.append(ms_cut)
                    cli.call_tool("undo", {})
                cli.capture_memory_sync()
                ntt_mcp_mem = cli.close_and_profile()

        ntt_workflow = {
            "status": "ok",
            "load_cold_trials_ms": ntt_startup["cold_cache"]["trials_ms"],
            "load_cold_summary": ntt_startup["cold_cache"]["summary"],
            "load_cold_cache_state": ntt_startup["cold_cache"]["cache_state"],
            "load_cold_memory": ntt_startup["cold_cache"]["memory"],
            "load_cold_steady_state_memory": ntt_startup["cold_cache"]["post_load_steady_state_memory"],
            "load_warm_trials_ms": ntt_startup["warm_cache"]["trials_ms"],
            "load_warm_summary": ntt_startup["warm_cache"]["summary"],
            "load_warm_memory": ntt_startup["warm_cache"]["memory"],
            "load_warm_steady_state_memory": ntt_startup["warm_cache"]["post_load_steady_state_memory"],
            "lasso_n_selected_spikes": len(shared_lasso_indices),
            "lasso_split_commit_trials_ms": ntt_split_commit_trials,
            "lasso_split_commit_summary": summarize_trials(ntt_split_commit_trials),
            "lasso_polygon_select_note": (
                "Headless sorrel mcp commits the exact shared 2D polygon selection; "
                "interactive GPU/CPU polygon hit-test latency (`lasso_hit_test_us`) is "
                "captured via SORREL_PROFILE_FRAMES_JSON."
            ),
            "durable_fsync": True,
            "durability_mechanism": "Direct NttProvider + DiskJournal::append write_all + File::sync_all (zero MATLAB)",
            "memory": ntt_mcp_mem,
        }
    # 6. GUI Render & Lasso Scaling (`SORREL_PROFILE_FRAMES_JSON`)
    gui_profile = _ingest_sorrel_gui_profile(
        profile_frames_json,
        sorrel_bin=sorrel_bin,
        phy_dir=phy_dir,
        run_gui_profile=run_gui_profile,
        expected_scale=str(scale_manifest["scale"]),
        expected_spikes=int(scale_manifest["n_spikes"]),
        expected_channels=int(scale_manifest["n_channels"]),
        explicit_for_scale=profile_explicit_for_scale,
        multi_scale_run=multi_scale_run,
    )

    out: dict[str, Any] = {
        "status": "ok",
        "startup": startup,
        "cluster_switch": {
            "status": "ok",
            "operation": switch_operation,
            "sequential": {
                "n_switches": len(seq_ms),
                "trials_ms": seq_ms,
                "summary": summarize_trials(seq_ms),
            },
            "random": {
                "n_switches": len(rand_ms),
                "trials_ms": rand_ms,
                "summary": summarize_trials(rand_ms),
            },
            "cached_qc_lookup": {
                "sequential_summary": summarize_trials(seq_qc_ms),
                "random_summary": summarize_trials(rand_qc_ms),
            },
            "memory": interactive_mem,
        },
        "curation_edits": {
            "status": "ok",
            "split": {
                "trials_ms": split_ms,
                "summary": summarize_trials(split_ms),
                "durable_fsync": True,
                "durability_mechanism": "DiskJournal::append write_all + File::sync_all (fsync)",
            },
            "merge": {
                "trials_ms": merge_ms,
                "summary": summarize_trials(merge_ms),
                "durable_fsync": True,
                "durability_mechanism": "DiskJournal::append write_all + File::sync_all (fsync)",
            },
            "undo": {
                "trials_ms": undo_ms,
                "summary": summarize_trials(undo_ms),
                "durable_fsync": True,
                "durability_mechanism": "DiskJournal::append Record::Head + File::sync_all (fsync)",
            },
            "save_export": {
                "trials_ms": save_ms,
                "summary": summarize_trials(save_ms),
                "durable_fsync": True,
                "durability_mechanism": "save_to_phy atomic write + Record::Seal fsync",
            },
            "memory": interactive_mem,
        },
        "suggest_rerank": {
            "status": "ok",
            "cold_ms": rerank_cold_ms,
            "post_edit_trials_ms": rerank_post_edit_ms,
            "post_edit_summary": summarize_trials(rerank_post_edit_ms),
            "memory": interactive_mem,
        },
        "qc_table": {
            "status": "ok",
            "wall_ms_trials": qc_trials,
            "summary": qc_summary,
            "n_units": n_units,
            "units_per_sec": qc_ups,
            "memory": qc_mem,
        },
        "brief_encoding": {
            "status": "ok",
            "levels": brief_levels,
        },
        "nwb_io": nwb_io,
        "gui_render_lasso": gui_profile,
    }
    if ntt_workflow is not None:
        out["ntt_workflow"] = ntt_workflow
    return out


_EXPECTED_RUST_BENCHMARKS = (
    "session_open_scale",
    "curation_journal_commits",
    "acg_ccg_cache_scaling",
    "brief_l1_l3_throughput",
)


def _run_optional_rust_microbench(scale_name: str) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix="sorrel_rust_bench_", suffix=".jsonl", delete=False) as tf:
        jsonl_path = Path(tf.name)
    try:
        env = dict(os.environ)
        env["SORREL_BENCH_SCALE"] = scale_name
        env["SORREL_BENCH_OUT_JSONL"] = str(jsonl_path)
        proc = subprocess.run(
            ["cargo", "bench", "-p", "sorrel-data", "--bench", "curation_ops_scale", "--", "--test", "--nocapture"],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        records: dict[str, Any] = {}
        if jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    records[rec["benchmark"]] = rec["result"]
        missing = [name for name in _EXPECTED_RUST_BENCHMARKS if name not in records]
        ok = proc.returncode == 0 and not missing
        return {
            "status": "ok" if ok else "error",
            "exit_code": proc.returncode,
            "benchmarks": records,
            "missing_benchmarks": missing,
            "stderr_tail": proc.stderr[-500:] if not ok else "",
        }
    finally:
        if jsonl_path.exists():
            jsonl_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run head-to-head systems efficiency benchmarks (`sorrel.sysbench/v1`)."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output path for `sysbench_results.json`.")
    parser.add_argument(
        "--quick-smoke",
        action="store_true",
        help="Run scaled-down T/NP1/NP2 fixtures end-to-end in <60 s and self-validate schema.",
    )
    parser.add_argument(
        "--scales",
        type=str,
        default="T,NP1,NP2",
        help="Comma-separated scales to benchmark (T, NP1, NP2).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=7,
        help="Measured trials per latency metric (must be >= 7; default: 7).",
    )
    parser.add_argument(
        "--switches",
        type=int,
        default=100,
        help="Number of sequential and random cluster switches (default: 100).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic dataset seed.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory for generated fixtures (default: temporary directory cleaned up on exit).",
    )
    parser.add_argument("--keep-workdir", action="store_true", help="Keep generated fixture workdir after exit.")
    parser.add_argument("--sorrel-bin", type=str, default=None, help="Path to Sorrel release binary.")
    parser.add_argument(
        "--competitor-python",
        type=str,
        default=sys.executable,
        help="Python interpreter with optional competitors (`phy2`, `spikeinterface`) installed.",
    )
    parser.add_argument(
        "--drop-caches-cmd",
        type=str,
        default=None,
        help="Optional privileged command to drop OS caches (e.g. `sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'`).",
    )
    parser.add_argument(
        "--mclust-results",
        type=Path,
        default=None,
        help="Optional JSON receipt produced by `scripts/sysbench/mclust_bench.m`.",
    )
    parser.add_argument(
        "--sorrel-profile-frames-json",
        action="append",
        default=[],
        help=(
            "Optional pre-captured `SORREL_PROFILE_FRAMES_JSON` file to embed. "
            "Use `SCALE=PATH` (e.g. `NP1=frame_profile_np1.json`, repeatable) or a single `PATH` "
            "matched strictly by its `spikes` and `channels` metadata."
        ),
    )
    parser.add_argument(
        "--run-gui-profile",
        action="store_true",
        help="Attempt live `SORREL_PROFILE_FRAMES_JSON` capture via `sorrel run --standalone`.",
    )
    parser.add_argument(
        "--run-rust-microbench",
        action="store_true",
        help="Also run `cargo bench -p sorrel-data --bench curation_ops_scale` and attach receipt.",
    )
    parser.add_argument(
        "--dense-raw",
        action="store_true",
        help="Materialize full dense `.dat` files instead of sparse logical `.dat` files.",
    )
    parser.add_argument(
        "--max-raw-gib",
        type=float,
        default=None,
        help="Max sparse allocation per `.dat` file in GiB (default: 0.0625 GiB = 64 MiB). Conflicts with --dense-raw if smaller than the scale's raw .dat.",
    )
    parser.add_argument(
        "--np2-channels",
        type=int,
        choices=(384, 768),
        default=384,
        help="Channel count for full-scale NP2 (384 or 768).",
    )
    args = parser.parse_args(argv)

    if args.trials < 7:
        parser.error("--trials must be >= 7 per sorrel.sysbench/v1 statistical protocol")
    _assert_safe_output_path(args.out)
    if args.work_dir is not None:
        _assert_safe_output_path(args.work_dir)

    t_suite_start = time.perf_counter()
    sorrel_bin = _find_sorrel_binary(args.sorrel_bin)
    scales = [s.strip().upper() for s in args.scales.split(",") if s.strip()]
    if args.dense_raw and args.max_raw_gib is not None:
        cfgs = get_scale_configs(quick_smoke=args.quick_smoke, np2_channels=args.np2_channels)
        max_b = int(max(0.0, args.max_raw_gib) * (1024**3))
        for sname in scales:
            if sname in cfgs and cfgs[sname].raw_dat_logical_bytes > max_b:
                parser.error(
                    f"--dense-raw conflicts with --max-raw-gib={args.max_raw_gib} for scale {sname} "
                    f"(requires {cfgs[sname].raw_dat_logical_bytes / (1024**3):.2f} GiB)."
                )
    effective_max_raw_gib = args.max_raw_gib if args.max_raw_gib is not None else 0.0625
    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.work_dir is not None:
        work_dir = args.work_dir.expanduser().resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="sorrel_sysbench_")
        work_dir = Path(temp_ctx.name)

    try:
        comp_probe = probe_python_competitors(args.competitor_python)
        mclust_entry = ingest_mclust_results(args.mclust_results)
        hw_info = _collect_hardware_info(work_dir, sorrel_bin)
        sw_info = _collect_software_info(sorrel_bin, comp_probe, mclust_entry)

        fixtures_summary = generate_all_scales(
            work_dir,
            scales=scales,
            quick_smoke=args.quick_smoke,
            seed=args.seed,
            sparse_raw=not args.dense_raw,
            max_raw_gib=effective_max_raw_gib,
            np2_channels=args.np2_channels,
            sorrel_bin=sorrel_bin,
        )

        out_path = _assert_safe_output_path(args.out)
        profile_by_scale, bare_profile = _parse_profile_frames_args(args.sorrel_profile_frames_json)
        multi_scale = len(scales) > 1

        benchmarks_out: dict[str, dict[str, Any]] = {}
        for sname in scales:
            smanifest = fixtures_summary["scales"][sname]
            phy_dir = Path(smanifest["artifacts"]["phy_dir"])
            scale_results: dict[str, Any] = {}
            explicit_prof = sname in profile_by_scale
            chosen_prof = profile_by_scale[sname] if explicit_prof else bare_profile

            # Sorrel
            scale_results["sorrel"] = benchmark_sorrel_scale(
                smanifest,
                sorrel_bin=sorrel_bin,
                trials=args.trials,
                n_switches=args.switches,
                drop_caches_cmd=args.drop_caches_cmd,
                profile_frames_json=chosen_prof,
                run_gui_profile=args.run_gui_profile,
                profile_explicit_for_scale=explicit_prof,
                multi_scale_run=multi_scale,
            )
            # phy2
            scale_results["phy2"] = benchmark_phy2(
                phy_dir,
                python_exe=args.competitor_python,
                probe=comp_probe.get("phy2", {"installed": False}),
                trials=args.trials,
                n_switches=args.switches,
                drop_caches_cmd=args.drop_caches_cmd,
            )

            # SpikeInterface
            scale_results["spikeinterface"] = benchmark_spikeinterface(
                phy_dir,
                python_exe=args.competitor_python,
                probe=comp_probe.get("spikeinterface", {"installed": False}),
                trials=args.trials,
                drop_caches_cmd=args.drop_caches_cmd,
            )

            # Scale T tetrode-specific baselines: pure-Python `.ntt` + MClust
            if sname == "T":
                ntt_path = Path(smanifest["artifacts"]["ntt_path"])
                scale_results["ntt_direct_python"] = benchmark_ntt_direct_python(
                    ntt_path,
                    python_exe=args.competitor_python,
                    trials=args.trials,
                    drop_caches_cmd=args.drop_caches_cmd,
                )
                scale_results["mclust"] = mclust_entry

            benchmarks_out[sname] = scale_results

        rust_microbench = (
            _run_optional_rust_microbench("quick" if args.quick_smoke else "np1")
            if args.run_rust_microbench
            else {"status": "skipped", "reason": "Pass --run-rust-microbench to attach Rust bench receipt."}
        )

        receipt: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "mode": "quick_smoke" if args.quick_smoke else "full",
            "suite_wall_s": round(time.perf_counter() - t_suite_start, 3),
            "hardware": hw_info,
            "software": sw_info,
            "methodology": {
                "trials_requested": args.trials,
                "cluster_switches_per_order": args.switches,
                "cache_eviction_method": (
                    "privileged_drop_caches"
                    if args.drop_caches_cmd
                    else ("posix_fadvise_dontneed" if fadvise_available() else "none")
                ),
                "fadvise_available": fadvise_available(),
                "drop_caches_available": bool(args.drop_caches_cmd),
                "memory_sampling_hz": SAMPLING_HZ,
                "memory_accounting_note": (
                    "Linux /proc/<pid>/smaps_rollup sampled at 50 Hz across the process tree "
                    "(plus wait4 ru_maxrss and synchronous pre-exit snapshots) separates "
                    "anonymous heap/stack allocations (private_dirty_peak_kib, anonymous_peak_kib) "
                    "from reclaimable memory-mapped clean file pages (file_clean_mmap_peak_kib = "
                    "Private_Clean + Shared_Clean) and proportional set size (pss_peak_kib)."
                ),
                "fsync_parity_note": (
                    "Sorrel DiskJournal::append calls write_all + File::sync_all (fsync) on every "
                    "split/merge/undo commit (durable_fsync=true). phy2 edits are in-memory until "
                    "supervisor.save() (no fsync); phy2 is reported both natively (durable_fsync=false) "
                    "and with explicit os.fsync parity on saved artifacts + directory (durable_fsync=true)."
                ),
            },
            "scales": fixtures_summary["scales"],
            "benchmarks": benchmarks_out,
            "rust_microbench": rust_microbench,
            "figure2_summary": [],
        }

        receipt["figure2_summary"] = build_figure2_summary(receipt)
        ok, errors = validate_sysbench_receipt(receipt)
        receipt["verification"] = {
            "schema_valid": ok,
            "self_test_passed": ok,
            "errors": errors,
        }

        # Atomic write (tmp + fsync + os.replace)
        out_path = _assert_safe_output_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)

        if not ok:
            print(f"[sysbench] Schema validation FAILED ({len(errors)} errors):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 2

        print(
            f"[sysbench] Wrote validated {SCHEMA_VERSION} receipt to {out_path} "
            f"(mode={receipt['mode']}, scales={scales}, wall={receipt['suite_wall_s']:.2f}s, "
            f"figure2_rows={len(receipt['figure2_summary'])})"
        )
        return 0
    finally:
        if temp_ctx is not None and not args.keep_workdir:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
