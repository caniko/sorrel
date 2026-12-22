#!/usr/bin/env python3
"""Schema-validated resolver and status auditor for Sorrel manuscript metrics.

Manages every typed `\\PendingMetric{<json_file>:<json_pointer>}{<human_label>}`
binding declared in `paper/metrics_pending.tex` against the exact output schemas
of the repository's benchmark producers:
  - `sysbench_receipt.json`     <- `scripts/sysbench/run_head_to_head.py` (`sorrel.sysbench/v1`)
  - `frame_profile_np1.json`    <- `SORREL_PROFILE_FRAMES_JSON` (`crates/sorrel-ui/src/profile.rs`)
  - `frame_profile_np2.json`    <- `SORREL_PROFILE_FRAMES_JSON` (`crates/sorrel-ui/src/profile.rs`)
  - `regime_eval_summary.json`  <- `bench/regimes/run_regimes.py` (Regimes 1--3 + Ablations)
  - `dandi_audit.json`          <- `bench/dandi_audit/run_dandi_showcase.py` (`sorrel.dandi_audit/v1`)
  - `coauthor_summary.json`     <- `bench/coauthor_study/package_publication_bundle.py` (`coauthor_summary.v1`)

Scientific-integrity guards enforced during `--apply`:
  1. Rejects `sysbench_receipt.json` with `mode == "quick_smoke"` (40k spikes, not 10M)
     unless `--allow-smoke` is explicitly requested.
  2. Rejects `dandi_audit.json` with `provenance.mode == "fixture"` unless
     `--allow-fixture` is explicitly requested.
  3. Rejects zero-sample blocks (`n == 0`, `n_runs == 0`, `n_sessions == 0`,
     `count == 0`, `total == 0`, `denominator == 0`, `n_respondents == 0`) so
     empty arms never publish fabricated zeros.
  4. When an artifact is loaded and a pointer resolves to missing/null/zero-sample,
     reverts any previously `\\ResolvedMetric` entry back to `\\PendingMetric` so
     stale numbers can never persist silently.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import signal
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PAPER_DIR = Path(__file__).resolve().parents[1]
PENDING_TEX = PAPER_DIR / "metrics_pending.tex"

REGIME_ARMS = r"(uncurated|bombcell|unitrefine|bombcell_unitrefine|sorrel_auto|sorrel_mcp|sorrel_mcp_propose_only|sorrel_mcp_direct|sorrel_mcp_rehome_rerun)"

ARTIFACT_SCHEMAS: dict[str, dict[str, Any]] = {
    "sysbench_receipt.json": {
        "thread": "Thread 1 — Systems Performance & Memory",
        "schema": "sorrel.sysbench/v1",
        "producer": "python3 scripts/sysbench/run_head_to_head.py --out <DATA_DIR>/sysbench_receipt.json",
        "allowed_re": [
            r"^/benchmarks/(T|NP1|NP2)/(sorrel|phy2|spikeinterface|mclust|ntt_direct_python)/startup/(cold_cache|warm_cache)/summary/(n|min_ms|p25_ms|median_ms|p75_ms|iqr_ms|p95_ms|p99_ms|max_ms|mean_ms)$",
            r"^/benchmarks/(T|NP1|NP2)/(sorrel|phy2|spikeinterface|mclust|ntt_direct_python)/startup/(cold_cache|warm_cache)/memory/(ru_maxrss_kib|rss_total_peak_kib|pss_peak_kib|private_dirty_peak_kib|anonymous_peak_kib|file_clean_mmap_peak_kib|shared_clean_peak_kib|private_clean_peak_kib)$",
            r"^/benchmarks/(T|NP1|NP2)/(sorrel|phy2|spikeinterface)/cluster_switch/(sequential|random)/summary/(n|min_ms|p25_ms|median_ms|p75_ms|iqr_ms|p95_ms|p99_ms|max_ms|mean_ms)$",
            r"^/benchmarks/(T|NP1|NP2)/sorrel/curation_edits/(split|merge|undo|save_export)/summary/(n|min_ms|p25_ms|median_ms|p75_ms|iqr_ms|p95_ms|p99_ms|max_ms|mean_ms)$",
            r"^/benchmarks/(T|NP1|NP2)/(phy2|spikeinterface)/curation_edits/(split|merge|undo|save_export|save_export_fsync_parity)/summary/(n|min_ms|p25_ms|median_ms|p75_ms|iqr_ms|p95_ms|p99_ms|max_ms|mean_ms)$",
            r"^/benchmarks/(T|NP1|NP2)/(sorrel|phy2|spikeinterface)/qc_table/(units_per_sec|summary/(median_ms|p95_ms|mean_ms))$",
            r"^/benchmarks/T/(sorrel|mclust|ntt_direct_python)/ntt_workflow/(load_cold_summary|load_warm_summary|lasso_split_commit_summary|lasso_polygon_select_summary)/(median_ms|p95_ms|mean_ms)$",
            r"^/benchmarks/(T|NP1|NP2)/(sorrel|spikeinterface)/nwb_io/(hdf5|zarr)/(open_summary|trace_1s_windows/summary)/(median_ms|p95_ms)$",
        ],
    },
    "frame_profile_np1.json": {
        "thread": "Thread 1 — GPU/CPU End-to-End Frame Profiling (NP1)",
        "schema": "sorrel.frame_profile/v1",
        "producer": "SORREL_PROFILE_FRAMES_JSON=<DATA_DIR>/frame_profile_np1.json SORREL_PROFILE_BENCH_SCRIPT=scaling:100 sorrel run --standalone <NP1_DIR>",
        "allowed_re": [
            r"^/stages/(total_frame_us|cluster_switch_us|scatter_build_and_draw_us|trace_filter_and_draw_us|lasso_hit_test_us|scene3d_orbit_draw_us|raster_draw_us)/(count|min_us|p50_us|p95_us|p99_us|max_us|mean_us)$",
            r"^/trace_by_backend/(wgpu|cpu_fallback)/(count|min_us|p50_us|p95_us|p99_us|max_us|mean_us)$",
        ],
    },
    "frame_profile_np2.json": {
        "thread": "Thread 1 — GPU/CPU End-to-End Frame Profiling (NP2)",
        "schema": "sorrel.frame_profile/v1",
        "producer": "SORREL_PROFILE_FRAMES_JSON=<DATA_DIR>/frame_profile_np2.json SORREL_PROFILE_BENCH_SCRIPT=scaling:100 sorrel run --standalone <NP2_DIR>",
        "allowed_re": [
            r"^/stages/(total_frame_us|cluster_switch_us|scatter_build_and_draw_us|trace_filter_and_draw_us|lasso_hit_test_us|scene3d_orbit_draw_us|raster_draw_us)/(count|min_us|p50_us|p95_us|p99_us|max_us|mean_us)$",
            r"^/trace_by_backend/(wgpu|cpu_fallback)/(count|min_us|p50_us|p95_us|p99_us|max_us|mean_us)$",
        ],
    },
    "regime_eval_summary.json": {
        "thread": "Thread 2 & 6 — Agentic Ablations, 3-Regime Benchmarks & Tetrode Recovery",
        "schema": "sorrel.regime_eval/v1 + sorrel.ablations/v1",
        "producer": "python3 bench/regimes/run_regimes.py --out <DATA_DIR>/regime_eval_summary.json",
        "allowed_re": [
            r"^/ablations/encoding_ablation/compression_ratio_raw_json_vs_brief$",
            r"^/ablations/encoding_ablation/variants/(raw_json|text_table|brief_mdl_sax)/(mean_input_tokens|mean_output_tokens|mean_total_tokens|mean_cost_usd|total_predicate_flips|(curation_f1|sua_f1)/(point_estimate|ci_lo|ci_hi))$",
            r"^/ablations/modality_ablation/variants/(text_only|multimodal_png_probe)/(mean_input_tokens|mean_vision_tokens|mean_total_tokens|mean_cost_usd|(curation_f1|sua_f1)/(point_estimate|ci_lo|ci_hi))$",
            r"^/ablations/model_tier_privacy_ablation/(frontier_cloud|local_open_weight)/\d+/(model_name|mean_wall_latency_s|mean_cost_usd|(curation_f1|sua_f1)/(point_estimate|ci_lo|ci_hi))$",
            rf"^/regimes/regime1_ground_truth/arms/{REGIME_ARMS}/metrics/(sua_discovery_recall_08|sua_discovery_precision_08|sua_discovery_f1_08|spike_precision_macro|spike_recall_macro|spike_f1_macro|false_merge_rate|oversplit_fragmentation_index)/(point_estimate|ci_lo|ci_hi)$",
            rf"^/regimes/regime1_ground_truth/arms/{REGIME_ARMS}/rescue/(rescue_recall|rescue_fdr)/(point_estimate|ci_lo|ci_hi)$",
            r"^/regimes/regime2_multirater_np/human_inter_rater_ceiling/(pairwise_cohens_kappa|pairwise_sua_f1|fleiss_kappa|loro_cohens_kappa)/(point_estimate|ci_lo|ci_hi)$",
            rf"^/regimes/regime2_multirater_np/arms/{REGIME_ARMS}/metrics/(vs_individual_humans_kappa|vs_majority_sua_f1|vs_intersection_sua_f1|kappa_ratio_to_human_pairwise|sua_f1_ratio_to_human_loro)/(point_estimate|ci_lo|ci_hi)$",
            r"^/regimes/regime3_tetrode_recovery/ceilings/(whole_root_oracle_recall|v7_robust_cleanup_ceiling|v8_density_tree_ceiling|v9_axis_mixture_ceiling|static_1d_pca_union_ceiling|static_mcp_recall|rehome_rerun_recall|unlocked_over_whole_root|unlocked_over_static_1d_pca)/(point_estimate|ci_lo|ci_hi)$",
            rf"^/regimes/regime3_tetrode_recovery/arms/{REGIME_ARMS}/metrics/(sua_discovery_recall_08|sua_discovery_precision_08|sua_discovery_f1_08|spike_f1_macro|false_merge_rate)/(point_estimate|ci_lo|ci_hi)$",
        ],
    },
    "dandi_audit.json": {
        "thread": "Thread 7 — Non-Destructive Public DANDI Archive Audit & Verification Gates",
        "schema": "sorrel.dandi_audit/v1",
        "producer": "python3 bench/dandi_audit/run_dandi_showcase.py --out <DATA_DIR>/dandi_audit.json",
        "allowed_re": [
            r"^/manifest_summary/(n_dandisets|n_assets_attempted|n_assets_verified|n_assets_gate_blocked|n_total_units_verified|n_good_labeled_units_verified)$",
            r"^/gate_verification_summary/(clock_scaling_checked_assets|clock_scaling_blocked_assets|multisegment_checked_assets|multisegment_exposure_corrected_units|multishank_checked_assets|multishank_false_positives_suppressed)$",
            r"^/prevalence_summary/(duplicate_spikes|refractory_contaminated_good|silent_dropout_epochs|oversplit_drift_pairs)/(count|denominator|rate|ci_lo|ci_hi)$",
        ],
    },
    "coauthor_summary.json": {
        "thread": "Thread 8 — Wet-Lab Co-Author Study (Retrospective, Adjudication, Crossover, UX & Bio-Impact)",
        "schema": "coauthor_summary.v1",
        "producer": "python3 bench/coauthor_study/package_publication_bundle.py --out <DATA_DIR> (emits coauthor_summary.json)",
        "allowed_re": [
            r"^/timing_by_idle_cap/(retrospective_recurated|naive_first_pass|washed_out_crossover)/(phy2_manual|sorrel_manual)/(60s|180s|300s)/(n_sessions|total_active_seconds|mean_active_seconds|total_winsorized_seconds|mean_winsorized_seconds)$",
            r"^/agreement_matrices/[a-z0-9_]+__vs__[a-z0-9_]+/(n_sessions|mean_spike_f1_0p5|mean_spike_f1_0p8|pooled_merge_f1|pooled_split_f1|pooled_label_agreement_unit_bootstrap/(cohens_kappa|pabak|cohens_kappa_ci95_unit_stratified|pabak_ci95_unit_stratified)|pooled_label_agreement_cluster_bootstrap/(cohens_kappa|pabak|cohens_kappa_ci95_cluster_bootstrap|pabak_ci95_cluster_bootstrap))$",
            r"^/adjudication_outcomes/(n_scored|n_key_items|arm_error_rates/[a-z0-9_]+/overall/(true_error_rate|true_error_rate_ci95|strict_loss_rate|strict_loss_rate_ci95)|pairwise_outcomes/[a-z0-9_]+__vs__[a-z0-9_]+/(n_items|arm_x_better|arm_y_better|equally_valid|both_flawed|sign_test_p_two_sided))$",
            r"^/crossover_results/(timing_by_arm_and_idle_cap/(eligible_prospective_only|by_familiarity_regime/[a-z0-9_]+)/(phy2_manual|sorrel_manual|sorrel_mcp_propose_only)/(60s|180s|300s)/(n_runs|mean_active_seconds|total_active_seconds)|canary_audit/(total|rejected|accepted|rejection_rate|rejection_rate_ci95|automation_bias_acceptance_rate)|inter_rater_kappa_ceiling/(cohens_kappa|pabak|cohens_kappa_ci95_unit_stratified))$",
            r"^/ux_scores/(n_respondents|arm_aggregates/(phy2|sorrel_manual|sorrel_mcp_propose_only)/(n_respondents|mean_sus|sus_band|mean_raw_nasa_tlx|total_startup_and_crash_incidents)|deltas_vs_phy2/(sorrel_manual|sorrel_mcp_propose_only)/(delta_sus_vs_phy2|delta_raw_tlx_vs_phy2))$",
            r"^/bio_impact/sessions/\*/(arm_metrics/(uncurated|phy2_manual|sorrel_manual|sorrel_mcp)/(population_ccg/(fraction_colliding_pairs|n_colliding_unit_pairs|n_putative_monosynaptic_clean|n_putative_monosynaptic_zero_lag_contaminated)|event_psth_and_mi/(split_half_pearson_r|spearman_brown_reliability|trial_mutual_information_bits)/(mean|median))|monosynaptic_survival/[a-z0-9_]+__vs__[a-z0-9_]+/(clean_survival_rate|fp_elimination_rate))@(mean|median)$",
        ],
    },
}

BIND_PENDING_RE = re.compile(
    r"^\\BindMetric\{([A-Za-z]+)\}\{\\PendingMetric\{([^}]+)\}\{([^}]+)\}\}\s*$"
)
BIND_RESOLVED_RE = re.compile(
    r"^\\BindMetric\{([A-Za-z]+)\}\{\\ResolvedMetric\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}\}\s*$"
)
INLINE_PENDING_RE = re.compile(r"\\PendingMetric\{([^}]+)\}\{([^}]+)\}")

SAMPLE_COUNT_KEYS = ("n", "n_runs", "n_sessions", "count", "total", "denominator", "n_respondents", "n_units", "n_items")


@dataclass
class MetricBinding:
    macro: str
    key: str
    json_file: str
    json_pointer: str
    label: str
    resolved: bool
    value: str | None
    source_file: Path
    line_no: int


def split_key(key: str) -> tuple[str, str]:
    if ":" not in key:
        raise ValueError(f"Metric key missing '<json_file>:<json_pointer>' separator: {key!r}")
    json_file, pointer = key.split(":", 1)
    if not json_file.endswith(".json"):
        raise ValueError(f"Artifact name must end with .json: {json_file!r}")
    if not pointer.startswith("/"):
        raise ValueError(f"JSON pointer must start with '/': {pointer!r}")
    return json_file, pointer


def validate_pointer(json_file: str, pointer: str) -> list[str]:
    spec = ARTIFACT_SCHEMAS.get(json_file)
    if spec is None:
        return [f"Unknown artifact file {json_file!r} (expected one of {sorted(ARTIFACT_SCHEMAS)})"]
    if not any(re.match(pat, pointer) for pat in spec["allowed_re"]):
        return [
            f"Pointer {pointer!r} does not conform to documented schema {spec['schema']} for {json_file}"
        ]
    return []


def parse_bindings(pending_tex: Path) -> tuple[list[MetricBinding], list[str]]:
    bindings: list[MetricBinding] = []
    errors: list[str] = []
    seen_macros: set[str] = set()
    if not pending_tex.exists():
        return bindings, [f"Missing metrics registry file: {pending_tex}"]

    for line_no, raw in enumerate(pending_tex.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("%"):
            continue
        m_pend = BIND_PENDING_RE.match(stripped)
        m_res = BIND_RESOLVED_RE.match(stripped)
        if m_pend:
            macro, key, label = m_pend.groups()
            resolved, value = False, None
        elif m_res:
            macro, key, label, value = m_res.groups()
            resolved = True
        else:
            errors.append(f"{pending_tex.name}:{line_no}: unrecognized binding line: {stripped}")
            continue

        if macro in seen_macros:
            errors.append(f"{pending_tex.name}:{line_no}: duplicate macro name {macro!r}")
        seen_macros.add(macro)

        try:
            json_file, pointer = split_key(key)
        except ValueError as exc:
            errors.append(f"{pending_tex.name}:{line_no}: {exc}")
            continue

        for err in validate_pointer(json_file, pointer):
            errors.append(f"{pending_tex.name}:{line_no} ({macro}): {err}")

        bindings.append(
            MetricBinding(
                macro=macro,
                key=key,
                json_file=json_file,
                json_pointer=pointer,
                label=label,
                resolved=resolved,
                value=value,
                source_file=pending_tex,
                line_no=line_no,
            )
        )
    return bindings, errors


def scan_tex_usage(paper_dir: Path, bindings: list[MetricBinding]) -> list[str]:
    errors: list[str] = []
    used_macros: set[str] = set()
    defined_macros = {b.macro for b in bindings}
    macro_re = re.compile(r"\\(T(?:One|Two|Six|Seven|Eight)[A-Za-z]+)\b")

    for tex_path in sorted(paper_dir.rglob("*.tex")):
        if tex_path.name in ("metrics_pending.tex", "metrics_bindings.tex"):
            continue
        text = tex_path.read_text(encoding="utf-8")
        clean_lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.splitlines()]
        clean = "\n".join(clean_lines)
        for m in macro_re.finditer(clean):
            name = m.group(1)
            if name not in defined_macros:
                errors.append(f"{tex_path.relative_to(paper_dir)}: references undefined metric macro \\{name}")
            used_macros.add(name)
        for m in INLINE_PENDING_RE.finditer(clean):
            key, _label = m.groups()
            try:
                jf, ptr = split_key(key)
                for err in validate_pointer(jf, ptr):
                    errors.append(f"{tex_path.relative_to(paper_dir)}: inline \\PendingMetric {err}")
            except ValueError as exc:
                errors.append(f"{tex_path.relative_to(paper_dir)}: inline \\PendingMetric {exc}")

    unused = sorted(defined_macros - used_macros)
    if unused:
        errors.append(
            f"Defined in metrics_pending.tex but never referenced in manuscript/supplement ({len(unused)}): "
            + ", ".join(unused[:12])
            + (" ..." if len(unused) > 12 else "")
        )
    return errors


def _find_simulated_provenance_marker(node: Any, path: str = "") -> str | None:
    """Detect simulated/fixture backend or mode markers anywhere in an artifact."""
    if isinstance(node, dict):
        for k, v in node.items():
            kl = str(k).lower()
            sub = f"{path}/{k}"
            if isinstance(v, str):
                vl = v.strip().lower()
                if kl in {"mode", "backend", "backend_used", "decision_source", "pin_provenance"}:
                    if any(tok in vl for tok in ("fixture", "simulated", "synthetic", "quick_smoke")):
                        return f"{sub}={v!r}"
            elif isinstance(v, (dict, list)):
                hit = _find_simulated_provenance_marker(v, sub)
                if hit is not None:
                    return hit
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            hit = _find_simulated_provenance_marker(item, f"{path}/{idx}")
            if hit is not None:
                return hit
    return None


def check_artifact_eligibility(
    json_file: str,
    doc: dict[str, Any],
    *,
    allow_smoke: bool = False,
    allow_fixture: bool = False,
) -> str | None:
    """Return an error/skip reason if an artifact is a non-publication smoke or fixture run."""
    if json_file == "sysbench_receipt.json":
        mode = doc.get("mode")
        if mode == "quick_smoke" and not allow_smoke:
            return "sysbench_receipt.json has mode='quick_smoke' (40k-spike smoke test, not full 10M/40M scale; pass --allow-smoke to override)"
    if json_file == "dandi_audit.json":
        prov = doc.get("provenance")
        if isinstance(prov, dict) and prov.get("mode") == "fixture" and not allow_fixture:
            return "dandi_audit.json has provenance.mode='fixture' (offline synthetic fixture, not live DANDI audit; pass --allow-fixture to override)"
    if json_file == "regime_eval_summary.json" and not allow_fixture:
        prov = doc.get("provenance")
        if isinstance(prov, dict) and str(prov.get("mode", "")).lower() in {"fixture", "simulated", "synthetic", "smoke", "quick_smoke"}:
            return f"regime_eval_summary.json has provenance.mode={prov.get('mode')!r} (synthetic/fixture evaluation, not live measurements; pass --allow-fixture to override)"
        marker = _find_simulated_provenance_marker(doc)
        if marker is not None:
            return f"regime_eval_summary.json contains non-publication simulated/fixture provenance ({marker}; pass --allow-fixture to override)"
    if json_file == "coauthor_summary.json" and not allow_fixture:
        prov = doc.get("provenance")
        if isinstance(prov, dict) and str(prov.get("mode", "")).lower() in {"fixture", "simulated", "synthetic", "smoke"}:
            return f"coauthor_summary.json has provenance.mode={prov.get('mode')!r} (pass --allow-fixture to override)"
    return None


def _unescape_rfc6901(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _parent_has_zero_samples(parent: Any, leaf_key: str) -> bool:
    """Prevent publishing 0.0 / synthetic defaults from empty arms (`n_runs=0`, `n=0`, etc.)."""
    if not isinstance(parent, dict):
        return False
    # If the requested field itself is a count key (e.g. n_assets_gate_blocked, total_predicate_flips), 0 is valid!
    if leaf_key in SAMPLE_COUNT_KEYS or leaf_key.startswith("n_") or leaf_key.startswith("total_") or "blocked" in leaf_key or "corrected" in leaf_key or "suppressed" in leaf_key:
        return False
    # In prevalence/ratio objects carrying an explicit denominator or total (e.g. `{count: 0, denominator: 100, rate: 0.0}`),
    # `count` is the event numerator (zero events out of 100 units is a valid measurement!), whereas `denominator`/`total` is the sample size.
    has_explicit_denom = ("denominator" in parent) or ("total" in parent)
    for ck in SAMPLE_COUNT_KEYS:
        if ck == "count" and has_explicit_denom:
            continue
        if ck in parent:
            v = parent[ck]
            if isinstance(v, (int, float)) and v <= 0:
                return True
    if parent.get("status") not in (None, "ok"):
        return True
    if parent.get("available") is False:
        return True
    return False

def resolve_pointer_value(doc: Any, pointer: str) -> Any:
    reducer: str | None = None
    path = pointer
    if "@" in pointer:
        path, reducer = pointer.rsplit("@", 1)
    tokens = [_unescape_rfc6901(t) for t in path.lstrip("/").split("/") if t != ""]
    if not tokens:
        return None
    leaf_key = tokens[-1]

    def _walk(node: Any, idx: int, ancestor_zero: bool) -> list[Any]:
        if ancestor_zero:
            return []
        if idx == len(tokens):
            return [node]
        tok = tokens[idx]
        if tok == "*":
            if not isinstance(node, list):
                return []
            out: list[Any] = []
            for elem in node:
                out.extend(_walk(elem, idx + 1, False))
            return out
        if isinstance(node, dict) and tok in node:
            # Check intermediate container status/availability and leaf container sample count
            is_bad = False
            if node.get("status") not in (None, "ok"):
                is_bad = True
            if node.get("available") is False:
                is_bad = True
            if idx == len(tokens) - 1 and _parent_has_zero_samples(node, leaf_key):
                is_bad = True
            return _walk(node[tok], idx + 1, is_bad)
        if isinstance(node, list):
            try:
                i = int(tok)
                if 0 <= i < len(node):
                    return _walk(node[i], idx + 1, False)
            except ValueError:
                return []
        return []

    matches = [v for v in _walk(doc, 0, False) if v is not None]
    if not matches:
        return None
    if reducer is None:
        val = matches[0]
        if isinstance(val, list) and any(x is None for x in val):
            return None
        return val
    nums = [float(v) for v in matches if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not nums:
        return None
    if reducer == "mean":
        return sum(nums) / len(nums)
    if reducer == "median":
        nums.sort()
        mid = len(nums) // 2
        return nums[mid] if len(nums) % 2 == 1 else 0.5 * (nums[mid - 1] + nums[mid])
    raise ValueError(f"Unsupported pointer reducer: {reducer!r}")


def format_latex_value(val: Any, pointer: str) -> str:
    if isinstance(val, list) and len(val) == 2 and all(isinstance(x, (int, float)) for x in val):
        return f"[{val[0]:.3f},\\,{val[1]:.3f}]"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval):
            return "NaN"
        if pointer.endswith("_kib"):
            return f"{fval / 1024.0:.1f}\\,MiB"
        if pointer.endswith("_us"):
            return f"{fval / 1000.0:.2f}\\,ms"
        if pointer.endswith("_ms"):
            if abs(fval) >= 100.0:
                return f"{fval:,.1f}\\,ms"
            if abs(fval) >= 10.0:
                return f"{fval:.2f}\\,ms"
            return f"{fval:.3f}\\,ms"
        if isinstance(val, int):
            return f"{val:,}"
        if pointer.endswith("_p_two_sided") or "relative_error" in pointer or "absolute_error" in pointer:
            return f"{fval:.2e}" if 0 < fval < 1e-3 else f"{fval:.4f}"
        if abs(fval) >= 100.0:
            return f"{fval:,.1f}"
        if abs(fval) >= 10.0:
            return f"{fval:.2f}"
        return f"{fval:.3f}"
    escaped = str(val).replace("_", r"\_").replace("%", r"\%")
    return escaped


def apply_resolution(
    pending_tex: Path,
    bindings: list[MetricBinding],
    data_dir: Path,
    *,
    dry_run: bool = False,
    allow_smoke: bool = False,
    allow_fixture: bool = False,
) -> tuple[int, int, int, list[str]]:
    loaded: dict[str, Any] = {}
    warnings: list[str] = []
    for jf in sorted({b.json_file for b in bindings}):
        candidate = data_dir / jf
        if not candidate.exists():
            matches = list(data_dir.rglob(jf))
            candidate = matches[0] if matches else candidate
        if candidate.exists():
            doc = json.loads(candidate.read_text(encoding="utf-8"))
            ineligible = check_artifact_eligibility(
                jf, doc, allow_smoke=allow_smoke, allow_fixture=allow_fixture
            )
            if ineligible is not None:
                warnings.append(f"REJECTED {jf}: {ineligible}")
                loaded[jf] = None  # Explicitly mark loaded-but-rejected so stale resolved values revert
            else:
                loaded[jf] = doc

    lines = pending_tex.read_text(encoding="utf-8").splitlines()
    by_line = {b.line_no: b for b in bindings}
    n_updated = 0
    n_reverted = 0
    n_still_pending = 0

    new_lines: list[str] = []
    for line_no, raw in enumerate(lines, start=1):
        b = by_line.get(line_no)
        if b is None:
            new_lines.append(raw)
            continue
        if b.json_file not in loaded:
            if not b.resolved:
                n_still_pending += 1
            new_lines.append(raw)
            continue
        doc = loaded[b.json_file]
        val = None if doc is None else resolve_pointer_value(doc, b.json_pointer)
        if val is None:
            reverted_line = f"\\BindMetric{{{b.macro}}}{{\\PendingMetric{{{b.key}}}{{{b.label}}}}}"
            if b.resolved:
                n_reverted += 1
                if dry_run:
                    print(f"[DRY-RUN REVERT] {b.macro}: {b.key} -> PendingMetric (missing/null/zero-sample/rejected)")
            n_still_pending += 1
            new_lines.append(reverted_line)
            continue
        fmt = format_latex_value(val, b.json_pointer)
        replacement = f"\\BindMetric{{{b.macro}}}{{\\ResolvedMetric{{{b.key}}}{{{b.label}}}{{{fmt}}}}}"
        if replacement != raw.strip():
            n_updated += 1
            if dry_run:
                print(f"[DRY-RUN] {b.macro}: {b.key} -> {fmt}")
        new_lines.append(replacement)

    if not dry_run and (n_updated > 0 or n_reverted > 0):
        pending_tex.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return n_updated, n_reverted, n_still_pending, warnings


def print_status(bindings: list[MetricBinding], *, as_json: bool = False) -> None:
    grouped: dict[str, list[MetricBinding]] = defaultdict(list)
    for b in bindings:
        grouped[b.json_file].append(b)

    total = len(bindings)
    resolved = sum(1 for b in bindings if b.resolved)
    pending = total - resolved

    if as_json:
        report = {
            "total_bindings": total,
            "resolved": resolved,
            "pending": pending,
            "by_artifact": {
                jf: {
                    "thread": ARTIFACT_SCHEMAS[jf]["thread"],
                    "schema": ARTIFACT_SCHEMAS[jf]["schema"],
                    "producer": ARTIFACT_SCHEMAS[jf]["producer"],
                    "total": len(items),
                    "resolved": sum(1 for i in items if i.resolved),
                    "pending_keys": [
                        {"macro": i.macro, "key": i.key, "label": i.label}
                        for i in items
                        if not i.resolved
                    ],
                }
                for jf, items in sorted(grouped.items())
            },
        }
        print(json.dumps(report, indent=2))
        return

    print("=" * 78)
    print("SORREL MANUSCRIPT METRIC RESOLUTION STATUS")
    print("=" * 78)
    print(f"Total typed bindings : {total}")
    print(f"Resolved from JSON   : {resolved}")
    print(f"Remaining pending    : {pending}")
    print("-" * 78)
    for jf, items in sorted(grouped.items()):
        spec = ARTIFACT_SCHEMAS[jf]
        rem = [i for i in items if not i.resolved]
        print(f"\n[{spec['thread']}]")
        print(f"  Artifact : {jf}  (schema: {spec['schema']})")
        print(f"  Producer : {spec['producer']}")
        print(f"  Progress : {len(items) - len(rem)}/{len(items)} resolved ({len(rem)} pending)")
        for item in rem:
            print(f"    [ ] \\{item.macro:<30s} <- {item.json_pointer}  ({item.label})")
    print("\n" + "=" * 78)


def _install_sigpipe() -> None:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)


def main(argv: list[str] | None = None) -> int:
    _install_sigpipe()
    parser = argparse.ArgumentParser(
        description="Audit and populate \\PendingMetric bindings in paper/metrics_pending.tex."
    )
    parser.add_argument("--check", action="store_true", help="Validate all metric pointers against schemas and usage.")
    parser.add_argument("--status", action="store_true", help="Print checklist of pending metrics and producers.")
    parser.add_argument("--apply", action="store_true", help="Resolve pending metrics from JSON files in --data-dir.")
    parser.add_argument("--data-dir", type=Path, help="Directory containing Thread 1/2/6/7/8 JSON artifacts.")
    parser.add_argument("--dry-run", action="store_true", help="Preview --apply updates without writing.")
    parser.add_argument("--allow-smoke", action="store_true", help="Permit resolving quick_smoke sysbench receipts (for testing only).")
    parser.add_argument("--allow-fixture", action="store_true", help="Permit resolving fixture-mode DANDI receipts (for testing only).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output for --status.")
    parser.add_argument(
        "--pending-tex",
        type=Path,
        default=PENDING_TEX,
        help="Path to metrics_pending.tex (default: paper/metrics_pending.tex).",
    )
    args = parser.parse_args(argv)

    if not (args.check or args.status or args.apply):
        args.status = True

    bindings, parse_errors = parse_bindings(args.pending_tex)

    if args.check:
        scan_dir = args.pending_tex.parent if (args.pending_tex.parent / "sections").is_dir() else PAPER_DIR
        usage_errors = scan_tex_usage(scan_dir, bindings)
        all_errors = parse_errors + usage_errors
        if all_errors:
            print(f"Metric schema/usage check FAILED ({len(all_errors)} issue(s)):", file=sys.stderr)
            for err in all_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        by_artifact = defaultdict(int)
        for b in bindings:
            by_artifact[b.json_file] += 1
        print(
            f"OK: {len(bindings)} typed \\PendingMetric/\\ResolvedMetric bindings validated "
            f"across {len(by_artifact)} documented Thread 1/2/6/7/8 JSON artifacts (0 errors)."
        )
        for jf, count in sorted(by_artifact.items()):
            print(f"  - {jf:<32s}: {count:3d} bindings ({ARTIFACT_SCHEMAS[jf]['schema']})")

    if args.apply:
        if args.data_dir is None:
            print("ERROR: --apply requires --data-dir <DIR>", file=sys.stderr)
            return 2
        if parse_errors:
            print("Refusing --apply while metrics_pending.tex has parse errors.", file=sys.stderr)
            return 1
        n_updated, n_reverted, n_rem, warnings = apply_resolution(
            args.pending_tex,
            bindings,
            args.data_dir,
            dry_run=args.dry_run,
            allow_smoke=args.allow_smoke,
            allow_fixture=args.allow_fixture,
        )
        for w in warnings:
            print(f"WARNING: {w}", file=sys.stderr)
        mode = "Dry-run" if args.dry_run else "Applied"
        print(
            f"{mode}: {n_updated} binding(s) updated, {n_reverted} reverted to pending; "
            f"{n_rem} binding(s) remain pending."
        )
        bindings, _ = parse_bindings(args.pending_tex)

    if args.status:
        print_status(bindings, as_json=args.json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
