#!/usr/bin/env python3
"""OS page-cache eviction & complete residency verification for cold-cache vs. warm-cache benchmarks.

Implements two transparent eviction regimes:
1. Privileged `drop_caches` hook (e.g., `sync && echo 3 > /proc/sys/vm/drop_caches`)
   when explicitly provided by `--drop-caches-cmd` (evicts data pages + dentries + inodes).
2. Unprivileged POSIX `os.fsync(fd)` + `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`
   across every dataset file, paired with Linux `libc.mincore()` post-eviction verification
   across the **entire** file in bounded 64 MiB chunks (using `SEEK_DATA`/`SEEK_HOLE` on
   sparse files so every allocated extent is checked without mapping gigabyte holes).

Any cache-clear failure, unexpected `fsync` error, `fadvise` failure, or `mincore` error
invalidates `eviction_verified` (`False`) and is recorded explicitly.
"""

from __future__ import annotations

import ctypes
import errno
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

MINCORE_CHUNK_BYTES = 64 * 1024 * 1024  # Bounded 64 MiB mmap window per iteration
_PROT_READ = 1
_MAP_SHARED = 1
_MAP_FAILED = ctypes.c_void_p(-1).value


def _load_libc() -> Any | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
        ]
        libc.mmap.restype = ctypes.c_void_p
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munmap.restype = ctypes.c_int
        libc.mincore.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_ubyte),
        ]
        libc.mincore.restype = ctypes.c_int
        return libc
    except OSError:
        return None


_LIBC = _load_libc()


def fadvise_available() -> bool:
    return hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")


def _iter_data_extents(fd: int, file_size: int) -> list[tuple[int, int]]:
    """Return list of `(start_byte, end_byte)` allocated data extents using `SEEK_DATA`/`SEEK_HOLE`.

    Falls back to `[(0, file_size)]` when the OS/filesystem does not support hole seeking.
    """
    if file_size <= 0:
        return []
    if not (hasattr(os, "SEEK_DATA") and hasattr(os, "SEEK_HOLE")):
        return [(0, file_size)]
    extents: list[tuple[int, int]] = []
    pos = 0
    try:
        while pos < file_size:
            try:
                data_start = os.lseek(fd, pos, os.SEEK_DATA)
            except OSError as exc:
                if exc.errno == errno.ENXIO:
                    break
                return [(0, file_size)]
            if data_start >= file_size:
                break
            try:
                hole_start = os.lseek(fd, data_start, os.SEEK_HOLE)
            except OSError:
                hole_start = file_size
            end = min(file_size, max(data_start, hole_start))
            if end > data_start:
                extents.append((data_start, end))
            pos = max(end, data_start + 1)
    except OSError:
        return [(0, file_size)]
    return extents


def check_file_resident_pages(
    path: Path,
    chunk_bytes: int = MINCORE_CHUNK_BYTES,
) -> tuple[int, int] | None:
    """Verify page residency across the ENTIRE file in bounded `chunk_bytes` windows.

    Returns `(resident_pages, total_pages_checked)`, or `None` if `mincore` fails on any chunk.
    """
    if _LIBC is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    if st.st_size <= 0:
        return (0, 0)

    pagesize = os.sysconf("SC_PAGE_SIZE")
    aligned_chunk = max(pagesize, (chunk_bytes // pagesize) * pagesize)
    fd = -1
    try:
        fd = os.open(str(path), os.O_RDONLY)
        # Check every allocated extent for sparse files, or full [0, st_size) for dense files.
        is_sparse = getattr(st, "st_blocks", 0) * 512 < st.st_size
        extents = _iter_data_extents(fd, st.st_size) if is_sparse else [(0, st.st_size)]
        if not extents:
            return (0, 0)

        resident_total = 0
        pages_total = 0
        for ext_start, ext_end in extents:
            # Align start down to page boundary for mmap offset requirement
            cur = (ext_start // pagesize) * pagesize
            while cur < ext_end:
                map_len = min(aligned_chunk, st.st_size - cur, max(pagesize, ext_end - cur))
                n_pages = (map_len + pagesize - 1) // pagesize
                ptr = _LIBC.mmap(None, map_len, _PROT_READ, _MAP_SHARED, fd, cur)
                if ptr == _MAP_FAILED or ptr is None:
                    return None
                try:
                    vec = (ctypes.c_ubyte * n_pages)()
                    rc = _LIBC.mincore(ptr, map_len, vec)
                    if rc != 0:
                        return None
                    resident_total += sum(1 for b in vec if b & 1)
                    pages_total += n_pages
                finally:
                    _LIBC.munmap(ptr, map_len)
                cur += n_pages * pagesize
        return (resident_total, pages_total)
    except OSError:
        return None
    finally:
        if fd >= 0:
            os.close(fd)


def _iter_regular_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for root in paths:
        if not root.exists():
            continue
        if root.is_file() and not root.is_symlink():
            r = root.resolve()
            if r not in seen:
                seen.add(r)
                files.append(root)
        elif root.is_dir():
            for dirpath, _dirnames, filenames in os.walk(root):
                for fn in filenames:
                    p = Path(dirpath) / fn
                    if p.is_symlink():
                        continue
                    try:
                        if not p.is_file():
                            continue
                    except OSError:
                        continue
                    r = p.resolve()
                    if r not in seen:
                        seen.add(r)
                        files.append(p)
    return files


def clear_sorrel_app_caches(paths: list[Path]) -> tuple[int, list[str]]:
    """Remove `.sorrel/cache` directories inside dataset roots. Returns `(removed_count, errors)`."""
    removed = 0
    errors: list[str] = []
    dirs_to_check: set[Path] = set()
    for p in paths:
        if p.is_dir():
            dirs_to_check.add(p)
        elif p.is_file():
            dirs_to_check.add(p.parent)
    for d in sorted(dirs_to_check):
        cache_dir = d / ".sorrel" / "cache"
        if cache_dir.exists():
            try:
                shutil.rmtree(cache_dir)
                removed += 1
            except OSError as exc:
                errors.append(f"failed to remove {cache_dir}: {exc}")
    return removed, errors


def evict_dataset_page_cache(
    paths: list[Path],
    *,
    drop_caches_cmd: str | None = None,
    clear_sorrel_cache: bool = True,
    verify_mincore: bool = True,
) -> dict[str, Any]:
    """Evict OS page cache for all files under `paths` and return an auditable `cache_state` receipt."""
    warnings: list[str] = []
    app_caches_removed = 0
    cache_clear_errors: list[str] = []
    if clear_sorrel_cache:
        app_caches_removed, cache_clear_errors = clear_sorrel_app_caches(paths)
        warnings.extend(cache_clear_errors)

    files = _iter_regular_files(paths)
    logical_bytes = 0
    allocated_bytes = 0
    for f in files:
        try:
            st = f.stat()
            logical_bytes += st.st_size
            allocated_bytes += getattr(st, "st_blocks", 0) * 512
        except OSError as exc:
            warnings.append(f"stat failed on {f}: {exc}")

    eviction_method = "none"
    executable_and_dentries_evicted = False
    fsync_fallback_sync_called = False
    files_advised = 0
    fsync_failed_files = 0
    fadvise_failed_files = 0

    if drop_caches_cmd:
        os.sync()
        proc = subprocess.run(
            shlex.split(drop_caches_cmd),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            eviction_method = "privileged_drop_caches"
            executable_and_dentries_evicted = True
            files_advised = len(files)
        else:
            warnings.append(
                f"drop_caches_cmd exited {proc.returncode}: {proc.stderr.strip()}; "
                "falling back to fsync + posix_fadvise(POSIX_FADV_DONTNEED)."
            )

    if eviction_method == "none" and fadvise_available():
        eviction_method = "posix_fadvise_dontneed"
        # Flush dirty pages to backing storage BEFORE POSIX_FADV_DONTNEED
        # (Linux silently ignores DONTNEED on dirty pages).
        for f in files:
            fd = -1
            try:
                fd = os.open(str(f), os.O_RDONLY)
                try:
                    os.fsync(fd)
                except OSError as exc:
                    if exc.errno in (errno.EBADF, errno.EINVAL, errno.EROFS):
                        if not fsync_fallback_sync_called:
                            os.sync()
                            fsync_fallback_sync_called = True
                    else:
                        fsync_failed_files += 1
                        warnings.append(f"fsync failed on {f.name}: {exc}")
                        continue
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                files_advised += 1
            except OSError as exc:
                fadvise_failed_files += 1
                warnings.append(f"fadvise failed on {f.name}: {exc}")
            finally:
                if fd >= 0:
                    os.close(fd)
    elif eviction_method == "none":
        warnings.append("Neither drop_caches_cmd nor os.posix_fadvise(POSIX_FADV_DONTNEED) is available.")

    resident_pages_after = 0
    total_pages_checked = 0
    mincore_failed_files = 0
    mincore_available = False
    if verify_mincore and _LIBC is not None:
        mincore_available = True
        for f in files:
            res = check_file_resident_pages(f)
            if res is None:
                mincore_failed_files += 1
                warnings.append(f"mincore verification failed on {f.name}")
            else:
                resident_pages_after += res[0]
                total_pages_checked += res[1]
        if total_pages_checked > 0 and resident_pages_after > 0:
            frac = resident_pages_after / total_pages_checked
            warnings.append(
                f"mincore detected {resident_pages_after}/{total_pages_checked} pages "
                f"({frac:.1%}) still resident after eviction (possible tmpfs or active external mmap)."
            )

    eviction_verified = (
        eviction_method != "none"
        and mincore_available
        and len(cache_clear_errors) == 0
        and fsync_failed_files == 0
        and fadvise_failed_files == 0
        and mincore_failed_files == 0
        and files_advised == len(files)
        and total_pages_checked > 0
        and resident_pages_after == 0
    )

    return {
        "mode": "cold",
        "eviction_method": eviction_method,
        "files_total": len(files),
        "files_evicted": files_advised,
        "fsync_failed_files": fsync_failed_files,
        "fadvise_failed_files": fadvise_failed_files,
        "mincore_failed_files": mincore_failed_files,
        "logical_bytes_evicted": logical_bytes,
        "allocated_bytes_evicted": allocated_bytes,
        "app_disk_cache_cleared": clear_sorrel_cache and len(cache_clear_errors) == 0,
        "app_cache_dirs_removed": app_caches_removed,
        "app_cache_clear_errors": cache_clear_errors,
        "executable_and_dentries_evicted": executable_and_dentries_evicted,
        "mincore_available": mincore_available,
        "resident_pages_after_evict": resident_pages_after,
        "total_pages_checked": total_pages_checked,
        "eviction_verified": eviction_verified,
        "warnings": warnings,
    }


def aggregate_cold_cache_states(states: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-trial cold-cache eviction receipts without discarding any trial evidence.

    `eviction_verified` is True ONLY if EVERY single trial achieved verified eviction.
    """
    if not states:
        return {
            "mode": "cold",
            "n_trials": 0,
            "eviction_method": "none",
            "eviction_verified": False,
            "verified_trials": 0,
            "resident_pages_after_evict": 0,
            "total_pages_checked": 0,
            "warnings": ["no cold-cache trials recorded"],
            "per_trial": [],
        }
    all_warnings: list[str] = []
    for idx, st in enumerate(states):
        for w in st.get("warnings", []):
            all_warnings.append(f"trial[{idx}]: {w}")
    verified_count = sum(1 for st in states if bool(st.get("eviction_verified")))
    methods = sorted({str(st.get("eviction_method", "none")) for st in states})
    return {
        "mode": "cold",
        "n_trials": len(states),
        "eviction_method": methods[0] if len(methods) == 1 else ",".join(methods),
        "eviction_verified": verified_count == len(states),
        "verified_trials": verified_count,
        "resident_pages_after_evict": sum(int(st.get("resident_pages_after_evict", 0)) for st in states),
        "total_pages_checked": sum(int(st.get("total_pages_checked", 0)) for st in states),
        "app_disk_cache_cleared": all(bool(st.get("app_disk_cache_cleared")) for st in states),
        "executable_and_dentries_evicted": all(bool(st.get("executable_and_dentries_evicted")) for st in states),
        "warnings": all_warnings,
        "per_trial": states,
    }


def warm_dataset_page_cache(paths: list[Path], *, max_willneed_bytes: int = 256 * 1024 * 1024) -> dict[str, Any]:
    """Hint `POSIX_FADV_WILLNEED` on non-huge dataset files prior to warm-cache warmup."""
    files = _iter_regular_files(paths)
    advised = 0
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
        for f in files:
            try:
                sz = f.stat().st_size
                if sz <= 0 or sz > max_willneed_bytes:
                    continue
                fd = os.open(str(f), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_WILLNEED)
                    advised += 1
                finally:
                    os.close(fd)
            except OSError:
                pass
    return {
        "mode": "warm",
        "willneed_files_advised": advised,
        "warmup_trials": 1,
        "app_disk_cache_cleared": False,
        "executable_and_dentries_evicted": False,
        "warnings": [],
    }
