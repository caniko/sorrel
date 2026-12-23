#!/usr/bin/env python3
"""Downstream Neurobiological Impact Analyzer.

Quantifies concrete biological differences across uncurated, `phy2_manual`,
`sorrel_manual`, and `sorrel_mcp` unit sets on the same recording:
  (a) Zero-lag (<0.5 ms) cross-unit collision / duplicate artifact counts
  (b) Putative monosynaptic CCG peak survival & zero-lag false-positive elimination
  (c) Epoch firing-rate stationarity & presence ratio distribution
  (d) Optional event-locked PSTH split-half reliability & trial mutual information
      (when an optional `events.tsv` or `trials.npy` file is provided)
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.coauthor_study"

from . import TOOLKIT_VERSION
from ._io import (
    assert_safe_coauthor_write_path,
    load_curation_json_overlay,
    load_phy_curation,
    pseudonymize_id,
    read_npy_flat,
    read_proposals_jsonl,
    resolve_pristine_dir,
    sanitize_obj,
    sha256_json,
)
from ._metrics import _poisson_log_cdf, compute_ccg, compute_spike_agreement
from .extract_retrospective import apply_proposals_to_pristine


def _quantiles(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p25": None, "p75": None, "p90": None}
    s = sorted(float(v) for v in vals)

    def _q(p: float) -> float:
        pos = p * (len(s) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return s[lo]
        return s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo)

    return {
        "n": len(s),
        "mean": round(sum(s) / len(s), 6),
        "median": round(_q(0.5), 6),
        "p10": round(_q(0.1), 6),
        "p25": round(_q(0.25), 6),
        "p75": round(_q(0.75), 6),
        "p90": round(_q(0.9), 6),
    }


def _sorted_times_by_unit(dataset: Dict[str, Any], unit_ids: Sequence[int]) -> Dict[int, List[int]]:
    wanted = set(unit_ids)
    out: Dict[int, List[int]] = {u: [] for u in unit_ids}
    for t, c in zip(dataset["spike_times"], dataset["spike_clusters"]):
        ci = int(c)
        if ci in wanted:
            out[ci].append(int(t))
    for u in out:
        out[u].sort()
    return out


# ---------------------------------------------------------------------------
# (a) Zero-lag (<0.5 ms) cross-unit collisions & (b) Putative monosynaptic CCGs
# ---------------------------------------------------------------------------

def _poisson_upper_tail_p(obs: int, lam: float) -> float:
    """P(X >= obs | X ~ Poisson(lam))."""
    if obs <= 0:
        return 1.0
    if lam <= 0.0:
        return 0.0
    log_cdf = _poisson_log_cdf(obs - 1, lam)
    return max(0.0, min(1.0, -math.expm1(log_cdf)))


def _count_zero_lag_pairs(
    times_a: Sequence[int],
    times_b: Sequence[int],
    zero_lag_ms: float,
    sample_rate: float,
) -> int:
    """Count all spike pairs `(ta, tb)` with strict `|ta - tb| < zero_lag_ms`."""
    if not times_a or not times_b or zero_lag_ms <= 0.0 or sample_rate <= 0.0:
        return 0
    cutoff_sample_ms = zero_lag_ms * sample_rate
    # Strict integer sample upper bound: max |dt| such that |dt| * 1000 < zero_lag_ms * sr
    tol_strict = int(math.ceil(cutoff_sample_ms / 1000.0))
    if tol_strict <= 0:
        return 0
    lo = 0
    nb = len(times_b)
    total = 0
    for ta in times_a:
        while lo < nb and (ta - times_b[lo]) * 1000.0 >= cutoff_sample_ms:
            lo += 1
        j = lo
        while j < nb and (times_b[j] - ta) * 1000.0 < cutoff_sample_ms:
            if abs(times_b[j] - ta) * 1000.0 < cutoff_sample_ms:
                total += 1
            j += 1
    return total


def analyze_population_ccgs(
    dataset: Dict[str, Any],
    unit_ids: Sequence[int],
    zero_lag_ms: float = 0.5,
    mono_lo_ms: float = 1.0,
    mono_hi_ms: float = 4.5,
    p_threshold: float = 1e-3,
) -> Dict[str, Any]:
    """Analyze zero-lag duplicate collisions and putative monosynaptic CCG peaks."""
    sr = float(dataset["sample_rate"])
    total_samples = max(int(dataset["total_samples"]), 1)
    duration_s = total_samples / sr
    all_units = sorted(unit_ids)
    times_by_u = _sorted_times_by_unit(dataset, all_units)

    eligible_units = [u for u in all_units if len(times_by_u[u]) >= 10]
    n_skipped_low_spikes = len(all_units) - len(eligible_units)
    n_pairs = len(eligible_units) * (len(eligible_units) - 1) // 2
    total_zero_lag_spikes = 0
    colliding_pairs: List[Dict[str, Any]] = []
    monosynaptic_peaks: List[Dict[str, Any]] = []

    for i, u1 in enumerate(eligible_units):
        t1 = times_by_u[u1]
        for u2 in eligible_units[i + 1 :]:
            t2 = times_by_u[u2]

            # (a) Zero-lag (< 0.5 ms) collision count vs Poisson chance baseline
            zl_count = _count_zero_lag_pairs(t1, t2, zero_lag_ms, sr)
            total_zero_lag_spikes += zl_count
            expected_zl = (len(t1) * len(t2) * (2.0 * zero_lag_ms / 1000.0)) / max(duration_s, 1e-6)
            zl_p = _poisson_upper_tail_p(zl_count, expected_zl)
            is_colliding = zl_count >= 3 and zl_count >= max(3.0, 5.0 * expected_zl) and zl_p < 1e-3
            if is_colliding:
                colliding_pairs.append(
                    {
                        "unit_a": u1,
                        "unit_b": u2,
                        "zero_lag_count": zl_count,
                        "expected_chance": round(expected_zl, 4),
                        "p_value": round(zl_p, 8),
                    }
                )

            # (b) Fine-binned CCG (0.5 ms bins, [-25, +25] ms) for monosynaptic peaks
            ccg = compute_ccg(t1, t2, sr, half_window_ms=25.0, bin_ms=0.5)
            centers = ccg["bin_centers_ms"]
            counts = ccg["counts"]

            # Estimate slow baseline outside [-5, +5] ms (flanks [-25, -6] U [+6, +25])
            flank_vals = [
                c for ctr, c in zip(centers, counts) if 6.0 <= abs(ctr) <= 24.0
            ]
            baseline = (sum(flank_vals) / float(len(flank_vals))) if flank_vals else 0.0
            eff_lam = max(baseline, 0.25)

            # Zero-lag bin peak (|lag| < 0.5 ms)
            zl_bin_max = max(
                (c for ctr, c in zip(centers, counts) if abs(ctr) < 0.75),
                default=0,
            )

            for direction, lo_ms, hi_ms in (
                ("a_to_b", mono_lo_ms, mono_hi_ms),
                ("b_to_a", -mono_hi_ms, -mono_lo_ms),
            ):
                win = [
                    (c, ctr)
                    for ctr, c in zip(centers, counts)
                    if lo_ms <= ctr <= hi_ms
                ]
                if not win:
                    continue
                peak_count, peak_ms = max(win, key=lambda x: x[0])
                p_val = _poisson_upper_tail_p(peak_count, eff_lam)
                if peak_count >= 5 and peak_count >= 2.5 * eff_lam and p_val < p_threshold:
                    contaminated = bool(is_colliding or zl_bin_max >= 0.5 * peak_count)
                    monosynaptic_peaks.append(
                        {
                            "unit_a": u1,
                            "unit_b": u2,
                            "direction": direction,
                            "peak_lag_ms": peak_ms,
                            "peak_count": peak_count,
                            "baseline_per_bin": round(baseline, 4),
                            "p_value": round(p_val, 8),
                            "zero_lag_contaminated": contaminated,
                        }
                    )

    n_clean_mono = sum(1 for m in monosynaptic_peaks if not m["zero_lag_contaminated"])
    n_contam_mono = sum(1 for m in monosynaptic_peaks if m["zero_lag_contaminated"])

    return {
        "n_units_evaluated": len(eligible_units),
        "n_units_skipped_low_spikes": n_skipped_low_spikes,
        "n_unit_pairs_evaluated": n_pairs,
        "zero_lag_threshold_ms": zero_lag_ms,
        "total_zero_lag_collision_spikes": total_zero_lag_spikes,
        "n_colliding_unit_pairs": len(colliding_pairs),
        "fraction_colliding_pairs": round(len(colliding_pairs) / float(n_pairs), 6) if n_pairs else 0.0,
        "colliding_pairs": colliding_pairs,
        "n_putative_monosynaptic_total": len(monosynaptic_peaks),
        "n_putative_monosynaptic_clean": n_clean_mono,
        "n_putative_monosynaptic_zero_lag_contaminated": n_contam_mono,
        "monosynaptic_peaks": monosynaptic_peaks,
    }


def _directed_peak_pair(peak: Dict[str, Any]) -> Tuple[int, int]:
    ua, ub = int(peak["unit_a"]), int(peak["unit_b"])
    return (ua, ub) if peak.get("direction") == "a_to_b" else (ub, ua)


def _compare_monosynaptic_survival(
    ref_dataset: Dict[str, Any],
    ref_ccg: Dict[str, Any],
    cand_dataset: Dict[str, Any],
    cand_ccg: Dict[str, Any],
) -> Dict[str, Any]:
    """Track directed `(pre -> post)` survival of clean monosynaptic peaks and
    elimination of zero-lag-contaminated false positives.
    """
    agr = compute_spike_agreement(ref_dataset, cand_dataset, thresholds=(0.5,))
    ref_to_cand = {
        int(m["unit_a"]): int(m["unit_b"])
        for m in agr["by_threshold"][">=0.5"]["matched_pairs"]
    }

    cand_clean_directed = {
        _directed_peak_pair(m)
        for m in cand_ccg["monosynaptic_peaks"]
        if not m["zero_lag_contaminated"]
    }
    cand_contam_directed = {
        _directed_peak_pair(m)
        for m in cand_ccg["monosynaptic_peaks"]
        if m["zero_lag_contaminated"]
    }

    clean_total = 0
    clean_survived = 0
    fp_total = 0
    fp_eliminated = 0
    matched_cand_clean = set()

    for m in ref_ccg["monosynaptic_peaks"]:
        pre_u, post_u = _directed_peak_pair(m)
        c_pre = ref_to_cand.get(pre_u)
        c_post = ref_to_cand.get(post_u)
        mapped_directed = (c_pre, c_post) if (c_pre is not None and c_post is not None and c_pre != c_post) else None

        if m["zero_lag_contaminated"]:
            fp_total += 1
            if mapped_directed is None or mapped_directed not in cand_contam_directed:
                fp_eliminated += 1
        else:
            clean_total += 1
            if mapped_directed is not None and mapped_directed in cand_clean_directed:
                clean_survived += 1
                matched_cand_clean.add(mapped_directed)

    newly_recovered_clean = len(cand_clean_directed - matched_cand_clean)
    return {
        "ref_clean_peaks": clean_total,
        "clean_peaks_survived": clean_survived,
        "clean_survival_rate": round(clean_survived / float(clean_total), 6) if clean_total else None,
        "ref_contaminated_fp_peaks": fp_total,
        "contaminated_fp_eliminated": fp_eliminated,
        "fp_elimination_rate": round(fp_eliminated / float(fp_total), 6) if fp_total else None,
        "newly_recovered_clean_peaks": newly_recovered_clean,
    }

# ---------------------------------------------------------------------------
# (c) Epoch Firing-Rate Stationarity & Presence Ratio Distribution
# ---------------------------------------------------------------------------

def analyze_stationarity_and_presence(
    dataset: Dict[str, Any],
    unit_ids: Sequence[int],
    n_epochs: int = 20,
) -> Dict[str, Any]:
    sr = float(dataset["sample_rate"])
    total_samples = max(int(dataset["total_samples"]), 1)
    duration_s = total_samples / sr
    epoch_s = duration_s / float(n_epochs)
    times_by_u = _sorted_times_by_unit(dataset, unit_ids)

    presence_vals: List[float] = []
    fr_cv_vals: List[float] = []
    half_ratio_vals: List[float] = []

    for u in sorted(unit_ids):
        ts = times_by_u[u]
        if not ts:
            continue
        bins = [0] * n_epochs
        for t in ts:
            b = min(n_epochs - 1, max(0, int((t / float(total_samples)) * n_epochs)))
            bins[b] += 1
        pres = sum(1 for c in bins if c > 0) / float(n_epochs)
        presence_vals.append(pres)

        rates = [c / max(epoch_s, 1e-6) for c in bins]
        mean_r = sum(rates) / float(n_epochs)
        if mean_r > 0:
            var_r = sum((r - mean_r) ** 2 for r in rates) / float(n_epochs)
            fr_cv_vals.append(math.sqrt(var_r) / mean_r)
        else:
            fr_cv_vals.append(0.0)

        mid = n_epochs // 2
        h1 = sum(bins[:mid])
        h2 = sum(bins[mid:])
        hi = max(h1, h2)
        lo = min(h1, h2)
        half_ratio_vals.append((lo / float(hi)) if hi > 0 else 0.0)

    n_high_pres = sum(1 for p in presence_vals if p >= 0.9)
    return {
        "n_epochs": n_epochs,
        "n_units": len(presence_vals),
        "presence_ratio_distribution": _quantiles(presence_vals),
        "fraction_presence_ge_0p9": round(n_high_pres / float(len(presence_vals)), 6) if presence_vals else 0.0,
        "epoch_firing_rate_cv_distribution": _quantiles(fr_cv_vals),
        "half_session_stationarity_ratio_distribution": _quantiles(half_ratio_vals),
    }


# ---------------------------------------------------------------------------
# (d) Optional Event-Locked PSTH Split-Half Reliability & Trial Mutual Info
# ---------------------------------------------------------------------------

def load_events_or_trials(path: Path) -> List[Tuple[float, str]]:
    """Load `(onset_seconds, condition_label)` from `events.tsv` or `trials.npy`."""
    if path.suffix.lower() == ".npy":
        shape, flat = read_npy_flat(path)
        events: List[Tuple[float, str]] = []
        if len(shape) == 1:
            for val in flat:
                events.append((float(val), "default"))
        elif len(shape) == 2 and shape[1] >= 2:
            cols = shape[1]
            for r in range(shape[0]):
                onset = float(flat[r * cols])
                cond = str(int(flat[r * cols + 1]))
                events.append((onset, cond))
        return events

    events = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            return events
        cmap = {c.strip().lower(): c for c in reader.fieldnames if c}
        onset_col = cmap.get("onset") or cmap.get("time_s") or cmap.get("time") or cmap.get("trial_start")
        cond_col = cmap.get("condition") or cmap.get("trial_type") or cmap.get("stimulus")
        if not onset_col:
            return events
        for row in reader:
            raw_t = row.get(onset_col)
            if raw_t is None or str(raw_t).strip() == "":
                continue
            try:
                t_s = float(str(raw_t).strip())
            except ValueError:
                continue
            cond = str(row.get(cond_col, "default")).strip() if cond_col else "default"
            events.append((t_s, cond or "default"))
    return events


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return num / math.sqrt(dx * dy)


def _miller_madow_mi_bits(conditions: Sequence[str], counts: Sequence[int]) -> float:
    """Estimate `I(Condition; QuantileBinnedCount)` in bits with Miller-Madow correction."""
    n = len(conditions)
    if n < 4 or len(set(conditions)) < 2:
        return 0.0
    # Discretize counts into up to 4 quantile bins
    sc = sorted(counts)
    edges = sorted({sc[int(q * (n - 1))] for q in (0.25, 0.5, 0.75)})

    def _bin(c: int) -> int:
        b = 0
        for e in edges:
            if c > e:
                b += 1
        return b

    r_bins = [_bin(c) for c in counts]
    if len(set(r_bins)) < 2:
        return 0.0

    joint = Counter(zip(conditions, r_bins))
    p_cond = Counter(conditions)
    p_resp = Counter(r_bins)

    mi_nats = 0.0
    for (cond, rb), cnt in joint.items():
        p_xy = cnt / float(n)
        p_x = p_cond[cond] / float(n)
        p_y = p_resp[rb] / float(n)
        if p_xy > 0 and p_x > 0 and p_y > 0:
            mi_nats += p_xy * math.log(p_xy / (p_x * p_y))

    # Miller-Madow finite-sample bias correction:
    # bias = (K_joint_nonzero - K_x - K_y + 1) / (2 * N)
    dof = max(0, len(joint) - len(p_cond) - len(p_resp) + 1)
    bias_nats = dof / float(2 * n)
    mi_bits = max(0.0, (mi_nats - bias_nats) / math.log(2.0))
    return mi_bits


def analyze_event_psth_and_mi(
    dataset: Dict[str, Any],
    unit_ids: Sequence[int],
    events: Sequence[Tuple[float, str]],
    pre_s: float = 0.2,
    post_s: float = 0.5,
    bin_s: float = 0.02,
    mi_win_s: Tuple[float, float] = (0.0, 0.3),
) -> Dict[str, Any]:
    """Compute event-locked PSTH even/odd split-half reliability and trial mutual info."""
    if len(events) < 4:
        return {"available": False, "reason": "Fewer than 4 trials provided."}
    sr = float(dataset["sample_rate"])
    times_by_u = _sorted_times_by_unit(dataset, unit_ids)
    n_bins = max(2, int(round((pre_s + post_s) / bin_s)))

    split_half_rs: List[float] = []
    sb_reliabilities: List[float] = []
    mi_bits_vals: List[float] = []
    conds = [c for _, c in events]

    for u in sorted(unit_ids):
        ts_sec = [t / sr for t in times_by_u[u]]
        if len(ts_sec) < 10:
            continue
        even_psth = [0.0] * n_bins
        odd_psth = [0.0] * n_bins
        resp_counts: List[int] = []

        for t_idx, (onset, _) in enumerate(events):
            lo_i = bisect.bisect_left(ts_sec, onset - pre_s)
            hi_i = bisect.bisect_left(ts_sec, onset + post_s)
            target = even_psth if (t_idx % 2 == 0) else odd_psth
            rc = 0
            for k in range(lo_i, hi_i):
                rel = ts_sec[k] - onset
                b = int(math.floor((rel + pre_s) / bin_s))
                if 0 <= b < n_bins:
                    target[b] += 1.0
                if mi_win_s[0] <= rel < mi_win_s[1]:
                    rc += 1
            resp_counts.append(rc)

        r = _pearson_r(even_psth, odd_psth)
        if r is not None:
            split_half_rs.append(r)
            sb = (2.0 * r / (1.0 + r)) if (1.0 + r) > 1e-9 else 0.0
            sb_reliabilities.append(max(-1.0, min(1.0, sb)))

        mi_bits_vals.append(_miller_madow_mi_bits(conds, resp_counts))

    return {
        "available": True,
        "n_trials": len(events),
        "n_conditions": len(set(conds)),
        "psth_window_s": [-pre_s, post_s],
        "psth_bin_s": bin_s,
        "split_half_pearson_r": _quantiles(split_half_rs),
        "spearman_brown_reliability": _quantiles(sb_reliabilities),
        "trial_mutual_information_bits": _quantiles(mi_bits_vals),
    }


# ---------------------------------------------------------------------------
# End-to-End Bio-Impact Pipeline
# ---------------------------------------------------------------------------

def run_bio_impact_analysis(
    manifest: Dict[str, Any],
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute downstream neurobiological impact across all sessions in `manifest`."""
    sessions_out: List[Dict[str, Any]] = []
    raw_tokens: List[str] = []

    for entry in manifest.get("sessions", []):
        raw_sid = str(entry["session_id"])
        raw_tokens.append(raw_sid)
        sess_pseudo = str(entry.get("pseudonym") or pseudonymize_id(raw_sid))

        phy2_dir = Path(entry["phy2_dir"]) if entry.get("phy2_dir") else None
        sorrel_dir = Path(entry["sorrel_dir"]) if entry.get("sorrel_dir") else None
        explicit_pristine = Path(entry["pristine_dir"]) if entry.get("pristine_dir") else None
        pristine_dir = resolve_pristine_dir(explicit_pristine, sorrel_dir, phy2_dir)
        sr_override = entry.get("sample_rate")
        use_tpl = (
            explicit_pristine is None
            and (sorrel_dir is None or not (sorrel_dir / "sorrel_original").is_dir())
            and phy2_dir is not None
            and pristine_dir == phy2_dir
        )

        pristine = load_phy_curation(
            pristine_dir,
            use_templates_as_clusters=use_tpl,
            sample_rate_override=sr_override,
            total_samples_override=entry.get("total_samples"),
            duration_s_override=entry.get("duration_s"),
        )
        sr = pristine["sample_rate"]
        total_samples = pristine["total_samples"]

        arms: Dict[str, Dict[str, Any]] = {"uncurated": pristine}
        if phy2_dir and phy2_dir.is_dir():
            arms["phy2_manual"] = load_phy_curation(
                phy2_dir,
                fallback_dir=pristine_dir,
                sample_rate_override=sr,
                total_samples_override=total_samples,
            )
        if sorrel_dir and sorrel_dir.is_dir():
            arms["sorrel_manual"] = load_phy_curation(
                sorrel_dir,
                fallback_dir=pristine_dir,
                sample_rate_override=sr,
                total_samples_override=total_samples,
            )
        cached = entry.get("cached_arms") or {}
        if cached.get("sorrel_mcp"):
            p = Path(cached["sorrel_mcp"])
            arms["sorrel_mcp"] = (
                load_curation_json_overlay(p, pristine)
                if p.is_file() and p.suffix == ".json"
                else load_phy_curation(
                    p,
                    fallback_dir=pristine_dir,
                    sample_rate_override=sr,
                    total_samples_override=total_samples,
                )
            )
        elif sorrel_dir is not None:
            props = read_proposals_jsonl(sorrel_dir)
            accepted_props = [
                pr for pr in props if str(pr.get("outcome", "pending")).lower() == "accepted"
            ]
            # Never apply unreviewed all-pending proposal logs into biological-impact analysis!
            if accepted_props:
                arms["sorrel_mcp"] = apply_proposals_to_pristine(
                    pristine, props, accepted_only=True
                )
        events: List[float] = []
        ev_path_raw = entry.get("events_path") or entry.get("trials_path")
        if ev_path_raw and Path(ev_path_raw).is_file():
            events = load_events_or_trials(Path(ev_path_raw))

        arm_metrics: Dict[str, Any] = {}
        ccg_cache: Dict[str, Dict[str, Any]] = {}
        for arm_name, ds in arms.items():
            # For curated arms evaluate `good` units; for `uncurated` evaluate all non-noise units
            if arm_name == "uncurated":
                eval_units = [u for u in ds["cluster_ids"] if ds["labels"].get(u, "unsorted") != "noise"]
            else:
                eval_units = [u for u in ds["cluster_ids"] if ds["labels"].get(u) == "good"]
                if not eval_units:
                    eval_units = [u for u in ds["cluster_ids"] if ds["labels"].get(u) != "noise"]

            ccg_res = analyze_population_ccgs(ds, eval_units)
            ccg_cache[arm_name] = ccg_res
            stat_res = analyze_stationarity_and_presence(ds, eval_units)
            psth_res = (
                analyze_event_psth_and_mi(ds, eval_units, events)
                if events
                else {"available": False, "reason": "No events.tsv or trials.npy provided."}
            )
            arm_metrics[arm_name] = {
                "n_evaluated_units": len(eval_units),
                "population_ccg": ccg_res,
                "stationarity_and_presence": stat_res,
                "event_psth_and_mi": psth_res,
            }

        # Monosynaptic survival comparisons against uncurated and phy2_manual
        survival: Dict[str, Any] = {}
        for cand_arm in ("phy2_manual", "sorrel_manual", "sorrel_mcp"):
            if cand_arm not in arms:
                continue
            survival[f"{cand_arm}__vs__uncurated"] = _compare_monosynaptic_survival(
                arms["uncurated"], ccg_cache["uncurated"], arms[cand_arm], ccg_cache[cand_arm]
            )
            if cand_arm != "phy2_manual" and "phy2_manual" in arms:
                survival[f"{cand_arm}__vs__phy2_manual"] = _compare_monosynaptic_survival(
                    arms["phy2_manual"], ccg_cache["phy2_manual"], arms[cand_arm], ccg_cache[cand_arm]
                )

        sessions_out.append(
            {
                "session_id": sess_pseudo,
                "arm_metrics": arm_metrics,
                "monosynaptic_survival": survival,
            }
        )

    result = sanitize_obj(
        {
            "schema": "bio_impact.v1",
            "toolkit_version": TOOLKIT_VERSION,
            "sessions": sessions_out,
        },
        forbidden_tokens=raw_tokens,
    )
    result["sha256"] = sha256_json(result)

    if out_path is not None:
        safe_out = assert_safe_coauthor_write_path(out_path)
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Downstream neurobiological impact analyzer across curation arms."
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Sessions manifest JSON")
    parser.add_argument("--out", required=True, type=Path, help="Output JSON path (e.g. bio_impact.json)")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    run_bio_impact_analysis(manifest, out_path=args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
