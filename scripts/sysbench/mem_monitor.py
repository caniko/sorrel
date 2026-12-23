#!/usr/bin/env python3
"""50 Hz Linux `/proc/<pid>/smaps_rollup` + `/proc/<pid>/status` + `wait4(ru_maxrss)` memory monitor.

Explicitly separates anonymous heap allocations (`Private_Dirty` / `Anonymous` / `RssAnon`)
from clean memory-mapped file pages (`Private_Clean + Shared_Clean` / `RssFile`) so
mmap-backed tools (e.g., Sorrel mapping an 82.9 GB `.dat` file) are compared honestly
against heap-allocating tools under systems-reviewer scrutiny.

Linux `fork()` `ru_maxrss` caveat handled explicitly:
  On Linux, `wait4(pid)` returns `rusage.ru_maxrss` initialized to the parent process's
  `mm->hiwater_rss` at `fork()`/`vfork()` time, whereas `/proc/<pid>/status` `VmHWM`
  and `/proc/<pid>/smaps_rollup` reflect the child's post-`execve()` `mm_struct` only.
  We therefore:
    1. Filter out pre-`execve()` samples where `/proc/<pid>/exe` still points to the
       parent benchmark runner (for non-Python children).
    2. Compute `rss_total_peak_kib` from post-`execve()` `smaps_rollup` `Rss` and
       `/proc/<pid>/status` `VmHWM` whenever samples are collected (immune to parent
       `fork()` RSS floor), while still reporting raw `ru_maxrss_kib` and
       `parent_rss_at_spawn_kib` transparently.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

SAMPLING_HZ = 50
SAMPLE_INTERVAL_S = 1.0 / SAMPLING_HZ


def parse_smaps_rollup(text: str) -> dict[str, int]:
    """Parse `/proc/<pid>/smaps_rollup` text into KiB integers."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            val = int(parts[0])
        except ValueError:
            continue
        out[key.strip()] = val
    return out


def parse_proc_status_mem(text: str) -> dict[str, int]:
    """Parse memory fields (VmHWM, VmRSS, RssAnon, RssFile, RssShmem) from `/proc/<pid>/status`."""
    wanted = {"VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem"}
    out: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        if key not in wanted:
            continue
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            out[key] = int(parts[0])
        except ValueError:
            continue
    return out


def _read_exe(pid: int) -> str | None:
    try:
        return os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return None


def _self_rss_kib() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        st = parse_proc_status_mem(open("/proc/self/status", "r", encoding="ascii", errors="ignore").read())
        return st.get("VmRSS")
    except OSError:
        return None


def _collect_process_tree(root_pid: int) -> list[int]:
    """Return `root_pid` and all currently live descendant PIDs on Linux."""
    pids: list[int] = []
    seen: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        pids.append(pid)
        task_dir = f"/proc/{pid}/task"
        try:
            tids = os.listdir(task_dir)
        except OSError:
            continue
        for tid in tids:
            children_path = f"{task_dir}/{tid}/children"
            try:
                with open(children_path, "r", encoding="ascii", errors="ignore") as f:
                    for tok in f.read().split():
                        try:
                            cpid = int(tok)
                            if cpid not in seen:
                                stack.append(cpid)
                        except ValueError:
                            pass
            except OSError:
                continue
    return pids


@dataclass
class MemSample:
    """Single point-in-time memory snapshot summed across a process tree (all values in KiB)."""

    timestamp_s: float
    n_processes: int = 1
    rss_total_kib: int = 0
    pss_kib: int = 0
    pss_anon_kib: int = 0
    pss_file_kib: int = 0
    private_dirty_kib: int = 0
    shared_dirty_kib: int = 0
    private_clean_kib: int = 0
    shared_clean_kib: int = 0
    anonymous_kib: int = 0
    rss_anon_kib: int = 0
    rss_file_kib: int = 0
    rss_shmem_kib: int = 0
    root_vm_hwm_kib: int = 0
    sum_vm_hwm_kib: int = 0
    swap_kib: int = 0

    @property
    def file_clean_mmap_kib(self) -> int:
        return self.private_clean_kib + self.shared_clean_kib

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_processes": self.n_processes,
            "rss_total_kib": self.rss_total_kib,
            "pss_kib": self.pss_kib,
            "pss_anon_kib": self.pss_anon_kib,
            "pss_file_kib": self.pss_file_kib,
            "private_dirty_kib": self.private_dirty_kib,
            "shared_dirty_kib": self.shared_dirty_kib,
            "private_clean_kib": self.private_clean_kib,
            "shared_clean_kib": self.shared_clean_kib,
            "file_clean_mmap_kib": self.file_clean_mmap_kib,
            "anonymous_kib": self.anonymous_kib,
            "rss_anon_kib": self.rss_anon_kib,
            "rss_file_kib": self.rss_file_kib,
            "rss_shmem_kib": self.rss_shmem_kib,
            "root_vm_hwm_kib": self.root_vm_hwm_kib,
            "sum_vm_hwm_upper_bound_kib": self.sum_vm_hwm_kib,
            "swap_kib": self.swap_kib,
        }


def snapshot_process_memory(
    pid: int,
    include_children: bool = True,
    *,
    skip_if_exe_equals: str | None = None,
) -> MemSample | None:
    """Read `/proc/<pid>/smaps_rollup` and `/proc/<pid>/status` synchronously.

    Returns `None` if the process has exited, `/proc` is unavailable, or the child
    has not yet completed `execve()` (`exe == skip_if_exe_equals`).
    """
    if not sys.platform.startswith("linux"):
        return None
    if skip_if_exe_equals is not None:
        child_exe = _read_exe(pid)
        if child_exe is None or child_exe == skip_if_exe_equals:
            return None

    pids = _collect_process_tree(pid) if include_children else [pid]
    sample = MemSample(timestamp_s=time.perf_counter(), n_processes=0)
    any_read = False

    for p in pids:
        rollup_data: dict[str, int] | None = None
        status_data: dict[str, int] | None = None
        try:
            with open(f"/proc/{p}/smaps_rollup", "r", encoding="ascii", errors="ignore") as f:
                rollup_data = parse_smaps_rollup(f.read())
        except OSError:
            rollup_data = None

        try:
            with open(f"/proc/{p}/status", "r", encoding="ascii", errors="ignore") as f:
                status_data = parse_proc_status_mem(f.read())
        except OSError:
            status_data = None

        if rollup_data is None and status_data is None:
            continue

        any_read = True
        sample.n_processes += 1
        if rollup_data:
            sample.rss_total_kib += rollup_data.get("Rss", 0)
            sample.pss_kib += rollup_data.get("Pss", 0)
            sample.pss_anon_kib += rollup_data.get("Pss_Anon", 0)
            sample.pss_file_kib += rollup_data.get("Pss_File", 0)
            sample.private_dirty_kib += rollup_data.get("Private_Dirty", 0)
            sample.shared_dirty_kib += rollup_data.get("Shared_Dirty", 0)
            sample.private_clean_kib += rollup_data.get("Private_Clean", 0)
            sample.shared_clean_kib += rollup_data.get("Shared_Clean", 0)
            sample.anonymous_kib += rollup_data.get("Anonymous", 0)
            sample.swap_kib += rollup_data.get("Swap", 0)
        elif status_data:
            sample.rss_total_kib += status_data.get("VmRSS", 0)
            sample.anonymous_kib += status_data.get("RssAnon", 0)

        if status_data:
            sample.rss_anon_kib += status_data.get("RssAnon", 0)
            sample.rss_file_kib += status_data.get("RssFile", 0)
            sample.rss_shmem_kib += status_data.get("RssShmem", 0)
            hwm = status_data.get("VmHWM", 0)
            sample.sum_vm_hwm_kib += hwm
            if p == pid:
                sample.root_vm_hwm_kib = hwm
    return sample if any_read else None


@dataclass
class ProcessMemorySampler:
    """Background 50 Hz sampler for a live process PID."""

    pid: int
    sampling_hz: int = SAMPLING_HZ
    include_children: bool = True
    skip_if_exe_equals: str | None = None
    _samples: list[MemSample] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"memmon-{self.pid}", daemon=True)
        self._thread.start()

    def _sample_once(self) -> bool:
        if not os.path.exists(f"/proc/{self.pid}"):
            return False
        snap = snapshot_process_memory(
            self.pid,
            include_children=self.include_children,
            skip_if_exe_equals=self.skip_if_exe_equals,
        )
        if snap is not None:
            with self._lock:
                self._samples.append(snap)
        return True

    def _run(self) -> None:
        interval = 1.0 / max(1, self.sampling_hz)
        # Brief initial settle so child execve() finishes before first poll
        self._stop.wait(0.002)
        next_t = time.perf_counter()
        while not self._stop.is_set():
            if not self._sample_once():
                break
            next_t += interval
            sleep_for = next_t - time.perf_counter()
            if sleep_for > 0:
                self._stop.wait(sleep_for)

    def capture_sync(self) -> MemSample | None:
        """Take an explicit synchronous post-exec snapshot."""
        snap = snapshot_process_memory(
            self.pid,
            include_children=self.include_children,
            skip_if_exe_equals=self.skip_if_exe_equals,
        )
        if snap is not None:
            with self._lock:
                self._samples.append(snap)
        return snap

    def stop(self) -> list[MemSample]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            return list(self._samples)

    def build_profile(
        self,
        *,
        ru_maxrss_kib: int | None = None,
        parent_rss_at_spawn_kib: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
        return summarize_memory_samples(
            samples,
            ru_maxrss_kib=ru_maxrss_kib,
            parent_rss_at_spawn_kib=parent_rss_at_spawn_kib,
            sampling_hz=self.sampling_hz,
        )


def _rusage_maxrss_to_kib(ru_maxrss: int) -> int:
    if sys.platform == "darwin":
        return int(ru_maxrss // 1024)
    return int(ru_maxrss)


def summarize_memory_samples(
    samples: list[MemSample],
    *,
    ru_maxrss_kib: int | None = None,
    parent_rss_at_spawn_kib: int | None = None,
    sampling_hz: int = SAMPLING_HZ,
) -> dict[str, Any]:
    """Summarize 50 Hz `smaps_rollup` + `VmHWM` samples and `wait4` `ru_maxrss`."""
    if not samples:
        fork_floor_suspected = (
            ru_maxrss_kib is not None
            and parent_rss_at_spawn_kib is not None
            and ru_maxrss_kib <= int(parent_rss_at_spawn_kib * 1.15)
        )
        return {
            "sampling_hz": sampling_hz,
            "samples_collected": 0,
            "ru_maxrss_kib": ru_maxrss_kib,
            "parent_rss_at_spawn_kib": parent_rss_at_spawn_kib,
            "ru_maxrss_fork_floor_suspected": fork_floor_suspected,
            # Never expose a suspected parent-fork RSS floor as measured child RSS.
            "rss_total_peak_kib": None if fork_floor_suspected else ru_maxrss_kib,
            "pss_peak_kib": None,
            "pss_anon_peak_kib": None,
            "pss_file_peak_kib": None,
            "private_dirty_peak_kib": None,
            "shared_dirty_peak_kib": None,
            "private_clean_peak_kib": None,
            "shared_clean_peak_kib": None,
            "file_clean_mmap_peak_kib": None,
            "anonymous_peak_kib": None,
            "rss_anon_peak_kib": None,
            "rss_file_peak_kib": None,
            "vm_hwm_peak_kib": None,
            "sum_vm_hwm_upper_bound_kib": None,
            "swap_peak_kib": None,
            "peak_rss_snapshot": None,
            "final_snapshot": None,
            "accounting_note": (
                "Process exited before first post-exec 50 Hz smaps_rollup tick; "
                + (
                    "wait4 ru_maxrss_kib appears to reflect the parent Linux fork() RSS floor, "
                    "so rss_total_peak_kib is left null rather than reporting an inflated floor."
                    if fork_floor_suspected
                    else "only kernel wait4 ru_maxrss_kib (combined anon + file-mmap RSS) was observed."
                )
            ),
        }

    peak_rss_snap = max(samples, key=lambda s: s.rss_total_kib)
    max_procs = max(s.n_processes for s in samples)
    root_vm_hwm_peak = max(s.root_vm_hwm_kib for s in samples)
    sum_vm_hwm_upper = max(s.sum_vm_hwm_kib for s in samples)
    # Single-process: root VmHWM is exact kernel high-water RSS.
    # Multi-process tree: summing individual VmHWM values can overcount non-concurrent
    # peaks, so rss_total_peak_kib uses the maximum simultaneous tree RSS sum only!
    if max_procs <= 1:
        rss_peak = max(peak_rss_snap.rss_total_kib, root_vm_hwm_peak)
    else:
        rss_peak = peak_rss_snap.rss_total_kib
    fork_floor_suspected = (
        ru_maxrss_kib is not None
        and parent_rss_at_spawn_kib is not None
        and ru_maxrss_kib > rss_peak
        and ru_maxrss_kib <= int(parent_rss_at_spawn_kib * 1.15)
    )

    return {
        "sampling_hz": sampling_hz,
        "samples_collected": len(samples),
        "max_concurrent_processes": max_procs,
        "ru_maxrss_kib": ru_maxrss_kib,
        "parent_rss_at_spawn_kib": parent_rss_at_spawn_kib,
        "ru_maxrss_fork_floor_suspected": fork_floor_suspected,
        "rss_total_peak_kib": rss_peak,
        "pss_peak_kib": max(s.pss_kib for s in samples),
        "pss_anon_peak_kib": max(s.pss_anon_kib for s in samples),
        "pss_file_peak_kib": max(s.pss_file_kib for s in samples),
        "private_dirty_peak_kib": max(s.private_dirty_kib for s in samples),
        "shared_dirty_peak_kib": max(s.shared_dirty_kib for s in samples),
        "private_clean_peak_kib": max(s.private_clean_kib for s in samples),
        "shared_clean_peak_kib": max(s.shared_clean_kib for s in samples),
        "file_clean_mmap_peak_kib": max(s.file_clean_mmap_kib for s in samples),
        "anonymous_peak_kib": max(s.anonymous_kib for s in samples),
        "rss_anon_peak_kib": max(s.rss_anon_kib for s in samples),
        "rss_file_peak_kib": max(s.rss_file_kib for s in samples),
        "vm_hwm_peak_kib": root_vm_hwm_peak,
        "sum_vm_hwm_upper_bound_kib": sum_vm_hwm_upper,
        "swap_peak_kib": max(s.swap_kib for s in samples),
        "peak_rss_snapshot": peak_rss_snap.to_dict(),
        "final_snapshot": samples[-1].to_dict(),
        "accounting_note": (
            "Post-exec smaps_rollup sampled at 50 Hz across process tree: "
            + (
                "single-process rss_total_peak_kib = max(Rss, root VmHWM); "
                if max_procs <= 1
                else "multi-process tree rss_total_peak_kib uses simultaneous RSS sum (never summing non-concurrent child VmHWM); "
            )
            + "private_dirty_peak_kib tracks anonymous heap/stack/COW allocation; "
            "file_clean_mmap_peak_kib (Private_Clean + Shared_Clean) tracks reclaimable file-backed mmap pages."
        ),
    }


def aggregate_trial_memory_profiles(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multiple per-trial memory profiles, preferring post-exec smaps_rollup profiles."""
    valid = [p for p in profiles if isinstance(p, dict)]
    if not valid:
        return summarize_memory_samples([], ru_maxrss_kib=None)

    with_smaps = [p for p in valid if int(p.get("samples_collected", 0)) > 0]
    source_set = with_smaps if with_smaps else valid

    def _max_opt(key: str, subset: list[dict[str, Any]] | None = None) -> int | None:
        pool = subset if subset is not None else source_set
        vals = [int(p[key]) for p in pool if p.get(key) is not None]
        return max(vals) if vals else None

    total_samples = sum(int(p.get("samples_collected", 0)) for p in valid)
    best_with_snap = max(
        source_set,
        key=lambda p: (
            1 if p.get("peak_rss_snapshot") is not None else 0,
            int(p.get("rss_total_peak_kib") or 0),
        ),
    )

    return {
        "sampling_hz": SAMPLING_HZ,
        "samples_collected": total_samples,
        "trials_aggregated": len(valid),
        "ru_maxrss_kib": _max_opt("ru_maxrss_kib", valid),
        "parent_rss_at_spawn_kib": _max_opt("parent_rss_at_spawn_kib", valid),
        "ru_maxrss_fork_floor_suspected": any(
            bool(p.get("ru_maxrss_fork_floor_suspected")) for p in valid
        ),
        "rss_total_peak_kib": _max_opt("rss_total_peak_kib"),
        "pss_peak_kib": _max_opt("pss_peak_kib"),
        "pss_anon_peak_kib": _max_opt("pss_anon_peak_kib"),
        "pss_file_peak_kib": _max_opt("pss_file_peak_kib"),
        "private_dirty_peak_kib": _max_opt("private_dirty_peak_kib"),
        "shared_dirty_peak_kib": _max_opt("shared_dirty_peak_kib"),
        "private_clean_peak_kib": _max_opt("private_clean_peak_kib"),
        "shared_clean_peak_kib": _max_opt("shared_clean_peak_kib"),
        "file_clean_mmap_peak_kib": _max_opt("file_clean_mmap_peak_kib"),
        "anonymous_peak_kib": _max_opt("anonymous_peak_kib"),
        "rss_anon_peak_kib": _max_opt("rss_anon_peak_kib"),
        "rss_file_peak_kib": _max_opt("rss_file_peak_kib"),
        "vm_hwm_peak_kib": _max_opt("vm_hwm_peak_kib"),
        "swap_peak_kib": _max_opt("swap_peak_kib"),
        "peak_rss_snapshot": best_with_snap.get("peak_rss_snapshot"),
        "final_snapshot": best_with_snap.get("final_snapshot"),
        "accounting_note": (
            "Peak across trials with post-exec 50 Hz smaps_rollup + VmHWM sampling; "
            "private_dirty_peak_kib explicitly separates anonymous heap from "
            "file_clean_mmap_peak_kib (reclaimable clean mmap pages)."
        ),
    }


def run_monitored_command(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    timeout_s: float | None = None,
    sampling_hz: int = SAMPLING_HZ,
) -> dict[str, Any]:
    """Run a command, capturing wall time (`perf_counter`), stdout/stderr, `wait4` `ru_maxrss`, and 50 Hz post-exec `smaps_rollup`."""
    parent_rss_kib = _self_rss_kib()
    parent_exe = _read_exe(os.getpid())
    cmd0_resolved = os.path.realpath(cmd[0]) if cmd and os.path.exists(cmd[0]) else (cmd[0] if cmd else "")
    skip_exe = parent_exe if (parent_exe and cmd0_resolved != parent_exe and "python" not in os.path.basename(cmd0_resolved)) else None

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=cwd,
    )
    sampler = ProcessMemorySampler(
        proc.pid,
        sampling_hz=sampling_hz,
        skip_if_exe_equals=skip_exe,
    )
    sampler.start()

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream: Any, sink: list[bytes]) -> None:
        if stream is None:
            return
        try:
            sink.append(stream.read())
        finally:
            stream.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    ru_maxrss_kib: int | None = None
    timed_out = False
    exit_code: int = -1

    deadline = (t0 + timeout_s) if timeout_s is not None else None
    try:
        while True:
            flags = os.WNOHANG if deadline is not None else 0
            wpid, status, rusage = os.wait4(proc.pid, flags)
            if wpid == proc.pid:
                ru_maxrss_kib = _rusage_maxrss_to_kib(rusage.ru_maxrss)
                if os.WIFEXITED(status):
                    exit_code = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    exit_code = -os.WTERMSIG(status)
                else:
                    exit_code = status
                proc.returncode = exit_code
                break
            if deadline is not None and time.perf_counter() >= deadline:
                timed_out = True
                proc.kill()
                _, status, rusage = os.wait4(proc.pid, 0)
                ru_maxrss_kib = _rusage_maxrss_to_kib(rusage.ru_maxrss)
                exit_code = -9
                proc.returncode = exit_code
                break
            time.sleep(0.002)
    finally:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        sampler.stop()
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    mem_profile = sampler.build_profile(
        ru_maxrss_kib=ru_maxrss_kib,
        parent_rss_at_spawn_kib=parent_rss_kib,
    )
    return {
        "cmd": cmd,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_ms": wall_ms,
        "stdout": b"".join(stdout_chunks).decode("utf-8", errors="replace"),
        "stderr": b"".join(stderr_chunks).decode("utf-8", errors="replace"),
        "memory": mem_profile,
    }
