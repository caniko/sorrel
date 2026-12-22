#!/usr/bin/env python3
"""Schema definition, statistical summaries, and Figure 2 tidy-table builder for `sorrel.sysbench/v1`."""

from __future__ import annotations

import math
from typing import Any

SCHEMA_VERSION = "sorrel.sysbench/v1"
CANONICAL_SCALES = ("T", "NP1", "NP2")
VALID_STATUSES = frozenset({"ok", "partial", "not_installed", "skipped", "skipped_no_display", "error"})


def percentile_linear(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile (Type 7, matching NumPy/R default)."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    q_clamped = max(0.0, min(1.0, float(q)))
    pos = q_clamped * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_trials(values_ms: list[float]) -> dict[str, Any]:
    """Compute distribution summary statistics for a sequence of millisecond timings."""
    finite = sorted(float(v) for v in values_ms if v is not None and math.isfinite(float(v)))
    if not finite:
        return {
            "n": 0,
            "min_ms": None,
            "p25_ms": None,
            "median_ms": None,
            "p75_ms": None,
            "iqr_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
            "mean_ms": None,
        }
    p25 = percentile_linear(finite, 0.25)
    p75 = percentile_linear(finite, 0.75)
    return {
        "n": len(finite),
        "min_ms": finite[0],
        "p25_ms": p25,
        "median_ms": percentile_linear(finite, 0.50),
        "p75_ms": p75,
        "iqr_ms": p75 - p25,
        "p95_ms": percentile_linear(finite, 0.95),
        "p99_ms": percentile_linear(finite, 0.99),
        "max_ms": finite[-1],
        "mean_ms": sum(finite) / len(finite),
    }


def _check_memory_profile(mem: Any, ctx: str, errors: list[str]) -> None:
    if mem is None:
        return
    if not isinstance(mem, dict):
        errors.append(f"{ctx}: memory profile must be an object")
        return
    required_keys = (
        "sampling_hz",
        "samples_collected",
        "ru_maxrss_kib",
        "rss_total_peak_kib",
        "pss_peak_kib",
        "private_dirty_peak_kib",
        "anonymous_peak_kib",
        "file_clean_mmap_peak_kib",
        "shared_clean_peak_kib",
        "private_clean_peak_kib",
    )
    for k in required_keys:
        if k not in mem:
            errors.append(f"{ctx}: missing memory accounting key {k!r}")


def _check_summary(summary: Any, ctx: str, errors: list[str]) -> None:
    if not isinstance(summary, dict):
        errors.append(f"{ctx}: summary must be an object")
        return
    for key in ("n", "min_ms", "p25_ms", "median_ms", "p75_ms", "iqr_ms", "p95_ms", "p99_ms", "max_ms", "mean_ms"):
        if key not in summary:
            errors.append(f"{ctx}: summary missing {key!r}")


def _kib_to_mib(val: Any) -> float | None:
    """Safely convert numeric KiB to MiB; treats None, empty lists (MATLAB `[]`), bools, and NaN as None."""
    if val is None or isinstance(val, (bool, list, dict, tuple)):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval / 1024.0, 4)


def _select_startup_memory(block: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Use the measured command's own post-exec profile when sampled; else explicitly report the steady-state probe."""
    direct = block.get("memory")
    if isinstance(direct, dict) and int(direct.get("samples_collected", 0)) > 0:
        return direct, "measured_command"
    steady = block.get("post_load_steady_state_memory")
    if isinstance(steady, dict) and int(steady.get("samples_collected", 0)) > 0:
        return steady, "post_load_steady_state_probe"
    return direct if isinstance(direct, dict) else None, "measured_command"


def build_figure2_summary(receipt: dict[str, Any]) -> list[dict[str, Any]]:
    """Build tidy rows directly consumable by manuscript Figure 2 plotting scripts.

    Each row carries explicit latency percentiles (median/IQR/p95/p99), separated
    heap (`private_dirty_peak_mib`) vs. clean file-mmap (`file_clean_mmap_peak_mib`)
    vs. PSS/RSS memory figures, cache state, memory source provenance, and fsync durability status.
    """
    rows: list[dict[str, Any]] = []
    benchmarks = receipt.get("benchmarks", {})

    def _mem_fields(mem: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(mem, dict):
            return {
                "ru_maxrss_mib": None,
                "rss_peak_mib": None,
                "pss_peak_mib": None,
                "private_dirty_peak_mib": None,
                "anonymous_peak_mib": None,
                "file_clean_mmap_peak_mib": None,
            }
        return {
            "ru_maxrss_mib": _kib_to_mib(mem.get("ru_maxrss_kib")),
            "rss_peak_mib": _kib_to_mib(mem.get("rss_total_peak_kib")),
            "pss_peak_mib": _kib_to_mib(mem.get("pss_peak_kib")),
            "private_dirty_peak_mib": _kib_to_mib(mem.get("private_dirty_peak_kib")),
            "anonymous_peak_mib": _kib_to_mib(mem.get("anonymous_peak_kib")),
            "file_clean_mmap_peak_mib": _kib_to_mib(mem.get("file_clean_mmap_peak_kib")),
        }

    def _emit(
        scale: str,
        tool: str,
        metric: str,
        summary: dict[str, Any] | None,
        *,
        cache_state: str = "n/a",
        mem: dict[str, Any] | None = None,
        memory_source: str = "measured_command",
        durable_fsync: bool | None = None,
        status: str = "ok",
        extra: dict[str, Any] | None = None,
    ) -> None:
        has_samples = isinstance(summary, dict) and int(summary.get("n", 0)) > 0
        eff_status = status if (status != "ok" or has_samples) else "error"
        row: dict[str, Any] = {
            "scale": scale,
            "tool": tool,
            "metric": metric,
            "status": eff_status,
            "cache_state": cache_state,
            "n_trials": summary.get("n") if isinstance(summary, dict) else 0,
            "median_ms": summary.get("median_ms") if has_samples else None,
            "iqr_ms": summary.get("iqr_ms") if has_samples else None,
            "p95_ms": summary.get("p95_ms") if has_samples else None,
            "p99_ms": summary.get("p99_ms") if has_samples else None,
            "durable_fsync": durable_fsync,
            "memory_source": memory_source if mem is not None else "none",
            **_mem_fields(mem),
        }
        if extra:
            row.update(extra)
        rows.append(row)

    for scale, tools in benchmarks.items():
        if not isinstance(tools, dict):
            continue
        for tool, entry in tools.items():
            if not isinstance(entry, dict):
                continue
            status = entry.get("status", "error")
            if status not in ("ok", "partial"):
                _emit(scale, tool, "overall", None, status=status)
                continue

            startup = entry.get("startup")
            if isinstance(startup, dict):
                for mode in ("cold_cache", "warm_cache"):
                    block = startup.get(mode)
                    if isinstance(block, dict):
                        bst = block.get("status", "ok")
                        mem, msrc = _select_startup_memory(block)
                        _emit(
                            scale,
                            tool,
                            f"startup_{mode}",
                            block.get("summary") if bst == "ok" else None,
                            cache_state="cold" if mode == "cold_cache" else "warm",
                            mem=mem,
                            memory_source=msrc,
                            status=bst,
                        )

            cswitch = entry.get("cluster_switch")
            if isinstance(cswitch, dict) and cswitch.get("status", "ok") == "ok":
                for order in ("sequential", "random"):
                    block = cswitch.get(order)
                    if isinstance(block, dict):
                        _emit(
                            scale,
                            tool,
                            f"cluster_switch_{order}",
                            block.get("summary"),
                            cache_state="warm",
                            mem=cswitch.get("memory"),
                        )

            edits = entry.get("curation_edits")
            if isinstance(edits, dict) and edits.get("status", "ok") == "ok":
                for op in ("split", "merge", "undo", "save_export", "save_export_fsync_parity"):
                    block = edits.get(op)
                    if isinstance(block, dict) and block.get("summary"):
                        _emit(
                            scale,
                            tool,
                            f"edit_{op}",
                            block.get("summary"),
                            cache_state="warm",
                            mem=block.get("memory") or edits.get("memory"),
                            durable_fsync=block.get("durable_fsync"),
                        )

            rerank = entry.get("suggest_rerank")
            if isinstance(rerank, dict) and rerank.get("status", "ok") == "ok":
                _emit(
                    scale,
                    tool,
                    "suggest_rerank_post_edit",
                    rerank.get("post_edit_summary"),
                    cache_state="warm",
                    mem=rerank.get("memory"),
                )

            qc = entry.get("qc_table")
            if isinstance(qc, dict):
                qst = qc.get("status", "ok")
                _emit(
                    scale,
                    tool,
                    "qc_table_wall",
                    qc.get("summary") if qst == "ok" else None,
                    cache_state="warm",
                    mem=qc.get("memory"),
                    status=qst,
                    extra={"units_per_sec": qc.get("units_per_sec") if qst == "ok" else None},
                )

            nwb = entry.get("nwb_io")
            if isinstance(nwb, dict):
                for fmt in ("hdf5", "zarr"):
                    block = nwb.get(fmt)
                    if isinstance(block, dict) and block.get("status") == "ok":
                        # Strictly use open_memory for open row (never export-phy peak!)
                        open_mem = block.get("open_memory") or block.get("memory")
                        _emit(
                            scale,
                            tool,
                            f"nwb_{fmt}_open",
                            block.get("open_summary"),
                            cache_state="warm",
                            mem=open_mem,
                        )
                        tw = block.get("trace_1s_windows")
                        if isinstance(tw, dict) and tw.get("status") == "ok" and tw.get("summary"):
                            _emit(
                                scale,
                                tool,
                                f"nwb_{fmt}_trace_1s_window",
                                tw.get("summary"),
                                cache_state="warm",
                                mem=tw.get("memory"),
                                extra={
                                    "windows_per_sec": tw.get("windows_per_sec"),
                                    "throughput_mb_s": tw.get("throughput_mb_s"),
                                },
                            )

            ntt = entry.get("ntt_workflow")
            if isinstance(ntt, dict) and ntt.get("status", "ok") == "ok":
                if ntt.get("load_cold_summary"):
                    mem_c, src_c = _select_startup_memory(
                        {
                            "memory": ntt.get("load_cold_memory"),
                            "post_load_steady_state_memory": ntt.get("load_cold_steady_state_memory"),
                        }
                    )
                    _emit(
                        scale,
                        tool,
                        "ntt_load_cold",
                        ntt.get("load_cold_summary"),
                        cache_state="cold",
                        mem=mem_c or ntt.get("memory"),
                        memory_source=src_c,
                    )
                if ntt.get("load_warm_summary"):
                    mem_w, src_w = _select_startup_memory(
                        {
                            "memory": ntt.get("load_warm_memory"),
                            "post_load_steady_state_memory": ntt.get("load_warm_steady_state_memory"),
                        }
                    )
                    _emit(
                        scale,
                        tool,
                        "ntt_load_warm",
                        ntt.get("load_warm_summary"),
                        cache_state="warm",
                        mem=mem_w or ntt.get("memory"),
                        memory_source=src_w,
                    )
                if ntt.get("lasso_polygon_select_summary"):
                    _emit(
                        scale,
                        tool,
                        "ntt_lasso_polygon_select",
                        ntt.get("lasso_polygon_select_summary"),
                        cache_state="warm",
                        mem=ntt.get("memory"),
                        durable_fsync=False,
                        extra={"n_selected_spikes": ntt.get("lasso_n_selected_spikes")},
                    )
                if ntt.get("lasso_split_commit_summary"):
                    _emit(
                        scale,
                        tool,
                        "ntt_lasso_split_commit",
                        ntt.get("lasso_split_commit_summary"),
                        cache_state="warm",
                        mem=ntt.get("memory"),
                        durable_fsync=ntt.get("durable_fsync"),
                        extra={"n_selected_spikes": ntt.get("lasso_n_selected_spikes")},
                    )

            pc = entry.get("pc_extraction")
            if isinstance(pc, dict):
                for mode in ("subsample_500", "full_spikes"):
                    block = pc.get(mode)
                    if isinstance(block, dict):
                        pst = block.get("status", "error")
                        _emit(
                            scale,
                            tool,
                            f"pc_extraction_{mode}",
                            block.get("summary") if pst == "ok" else None,
                            cache_state="warm",
                            mem=block.get("memory"),
                            status=pst,
                        )

    return rows


def validate_sysbench_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate a benchmark receipt against the `sorrel.sysbench/v1` contract."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["root payload must be a JSON object"]

    if receipt.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema must be {SCHEMA_VERSION!r}, got {receipt.get('schema')!r}")

    for top_key in (
        "generated_at_utc",
        "mode",
        "hardware",
        "software",
        "methodology",
        "scales",
        "benchmarks",
        "figure2_summary",
    ):
        if top_key not in receipt:
            errors.append(f"missing required top-level key {top_key!r}")

    hw = receipt.get("hardware")
    if isinstance(hw, dict):
        for k in (
            "cpu_model",
            "cpu_cores_logical",
            "ram_total_mib",
            "filesystem_type",
            "gpu_adapters",
            "os_name",
            "kernel_release",
        ):
            if k not in hw:
                errors.append(f"hardware missing key {k!r}")
    else:
        errors.append("hardware must be an object")

    sw = receipt.get("software")
    if isinstance(sw, dict):
        for k in ("git_sha", "sorrel_version", "python_version", "competitors"):
            if k not in sw:
                errors.append(f"software missing key {k!r}")
    else:
        errors.append("software must be an object")

    meth = receipt.get("methodology")
    if isinstance(meth, dict):
        for k in (
            "trials_requested",
            "cache_eviction_method",
            "fadvise_available",
            "memory_sampling_hz",
            "memory_accounting_note",
            "fsync_parity_note",
        ):
            if k not in meth:
                errors.append(f"methodology missing key {k!r}")
        if isinstance(meth.get("trials_requested"), int) and meth["trials_requested"] < 7:
            errors.append(f"methodology.trials_requested must be >= 7, got {meth['trials_requested']}")
        if meth.get("memory_sampling_hz") != 50:
            errors.append(f"methodology.memory_sampling_hz must be 50, got {meth.get('memory_sampling_hz')}")
    else:
        errors.append("methodology must be an object")

    scales = receipt.get("scales")
    if not isinstance(scales, dict) or not scales:
        errors.append("scales must be a non-empty object")
    else:
        for sname, sinfo in scales.items():
            if not isinstance(sinfo, dict):
                errors.append(f"scales.{sname} must be an object")
                continue
            for k in (
                "n_channels",
                "sample_rate_hz",
                "duration_s",
                "n_units",
                "n_spikes",
                "raw_dat_logical_bytes",
                "raw_dat_allocated_bytes",
            ):
                if k not in sinfo:
                    errors.append(f"scales.{sname} missing {k!r}")

    benchmarks = receipt.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        errors.append("benchmarks must be a non-empty object")
    else:
        for sname, tools in benchmarks.items():
            if not isinstance(tools, dict):
                errors.append(f"benchmarks.{sname} must be an object")
                continue
            if "sorrel" not in tools:
                errors.append(f"benchmarks.{sname} missing 'sorrel' results")
            for tname, entry in tools.items():
                ctx = f"benchmarks.{sname}.{tname}"
                if not isinstance(entry, dict):
                    errors.append(f"{ctx} must be an object")
                    continue
                st = entry.get("status")
                if st not in VALID_STATUSES:
                    errors.append(f"{ctx}.status invalid: {st!r}")
                    continue
                if st not in ("ok", "partial"):
                    continue
                startup = entry.get("startup")
                if isinstance(startup, dict):
                    for mode in ("cold_cache", "warm_cache"):
                        blk = startup.get(mode)
                        if isinstance(blk, dict) and blk.get("status", "ok") == "ok":
                            if "trials_ms" not in blk or not isinstance(blk["trials_ms"], list):
                                errors.append(f"{ctx}.startup.{mode}.trials_ms must be a list")
                            _check_summary(blk.get("summary"), f"{ctx}.startup.{mode}", errors)
                            _check_memory_profile(blk.get("memory"), f"{ctx}.startup.{mode}", errors)
                            if "post_load_steady_state_memory" in blk:
                                _check_memory_profile(
                                    blk.get("post_load_steady_state_memory"),
                                    f"{ctx}.startup.{mode}.post_load_steady_state_memory",
                                    errors,
                                )
                            if "cache_state" not in blk:
                                errors.append(f"{ctx}.startup.{mode} missing cache_state")
                edits = entry.get("curation_edits")
                if isinstance(edits, dict) and edits.get("status", "ok") == "ok":
                    for op in ("split", "merge", "undo"):
                        blk = edits.get(op)
                        if isinstance(blk, dict):
                            if "durable_fsync" not in blk or not isinstance(blk["durable_fsync"], bool):
                                errors.append(f"{ctx}.curation_edits.{op} must declare boolean durable_fsync")
                            _check_summary(blk.get("summary"), f"{ctx}.curation_edits.{op}", errors)
                    _check_memory_profile(edits.get("memory"), f"{ctx}.curation_edits", errors)
                qc = entry.get("qc_table")
                if isinstance(qc, dict) and qc.get("status", "ok") == "ok":
                    _check_summary(qc.get("summary"), f"{ctx}.qc_table", errors)
                    _check_memory_profile(qc.get("memory"), f"{ctx}.qc_table", errors)

    fig2 = receipt.get("figure2_summary")
    if not isinstance(fig2, list) or not fig2:
        errors.append("figure2_summary must be a non-empty list of tidy rows")
    else:
        for i, row in enumerate(fig2):
            if not isinstance(row, dict):
                errors.append(f"figure2_summary[{i}] must be an object")
                continue
            for k in (
                "scale",
                "tool",
                "metric",
                "status",
                "median_ms",
                "iqr_ms",
                "p95_ms",
                "rss_peak_mib",
                "private_dirty_peak_mib",
                "file_clean_mmap_peak_mib",
            ):
                if k not in row:
                    errors.append(f"figure2_summary[{i}] missing {k!r}")
            if row.get("status") == "ok" and int(row.get("n_trials") or 0) <= 0:
                errors.append(f"figure2_summary[{i}] status='ok' with n_trials={row.get('n_trials')}")

    return len(errors) == 0, errors
