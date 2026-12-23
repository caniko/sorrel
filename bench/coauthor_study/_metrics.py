"""Statistical, spike-train matching, and biophysical metrics for the Sorrel
co-author study.

Implements exact Hungarian assignment, SpikeInterface agreement matrices,
Cohen's kappa & PABAK with unit-stratified and hierarchical session cluster
bootstraps, Merge/Split F1 by pre-curation root type, IBL sliding-RP
contamination & Bayesian posterior 95% HPD credible intervals (matching
`crates/sorrel-compute/src/refractory.rs`), Hill contamination, duplicate-spike
fractions, multi-channel waveforms, trajectories, and CCGs.
"""

from __future__ import annotations

import bisect
import math
import random
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa  # type: ignore
except ImportError:  # pragma: no cover
    _scipy_lsa = None


CLASSES_3 = ("good", "mua", "noise")
ROOT_TYPES = (
    "clean_sua",
    "over_split_drift_pair",
    "under_split_multi_neuron",
    "duplicate_artifact",
)


# ---------------------------------------------------------------------------
# Exact Hungarian Algorithm (Kuhn-Munkres O(n^3), rectangular matrices)
# ---------------------------------------------------------------------------

def linear_sum_assignment_min(cost_matrix: Sequence[Sequence[float]]) -> List[Tuple[int, int]]:
    """Return `(row, col)` pairs minimizing total cost on an `m x n` matrix."""
    n_rows = len(cost_matrix)
    if n_rows == 0:
        return []
    n_cols = len(cost_matrix[0])
    if n_cols == 0:
        return []

    if _scipy_lsa is not None:
        r_idx, c_idx = _scipy_lsa(cost_matrix)
        return [(int(r), int(c)) for r, c in zip(r_idx, c_idx)]

    transposed = False
    if n_rows > n_cols:
        mat = [[float(cost_matrix[r][c]) for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True
    else:
        mat = [[float(cost_matrix[r][c]) for c in range(n_cols)] for r in range(n_rows)]

    # 1-indexed Kuhn-Munkres with potentials (requires n_rows <= n_cols)
    inf = float("inf")
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    result: List[Tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r = p[j] - 1
            c = j - 1
            result.append((c, r) if transposed else (r, c))
    result.sort()
    return result


def linear_sum_assignment_max(score_matrix: Sequence[Sequence[float]]) -> List[Tuple[int, int]]:
    """Return `(row, col)` pairs maximizing total score."""
    if not score_matrix or not score_matrix[0]:
        return []
    cost = [[-float(val) for val in row] for row in score_matrix]
    return linear_sum_assignment_min(cost)


# ---------------------------------------------------------------------------
# Spike-Train Agreement & Optimal Matching
# ---------------------------------------------------------------------------

def _group_spike_indices(spike_clusters: Sequence[int]) -> Dict[int, List[int]]:
    grouped: Dict[int, List[int]] = defaultdict(list)
    for idx, cid in enumerate(spike_clusters):
        grouped[int(cid)].append(idx)
    return dict(grouped)


def _group_sorted_times(
    spike_times: Sequence[int], spike_clusters: Sequence[int]
) -> Dict[int, List[int]]:
    grouped: Dict[int, List[int]] = defaultdict(list)
    for t, cid in zip(spike_times, spike_clusters):
        grouped[int(cid)].append(int(t))
    for cid in grouped:
        grouped[cid].sort()
    return dict(grouped)


def _count_time_matches(times_a: Sequence[int], times_b: Sequence[int], tol_samples: int) -> int:
    """Greedy one-to-one sorted two-pointer spike match within ±tol_samples."""
    i = 0
    j = 0
    na = len(times_a)
    nb = len(times_b)
    matches = 0
    while i < na and j < nb:
        diff = times_a[i] - times_b[j]
        if abs(diff) <= tol_samples:
            matches += 1
            i += 1
            j += 1
        elif diff < -tol_samples:
            i += 1
        else:
            j += 1
    return matches


def compute_spike_agreement(
    curation_a: Dict[str, Any],
    curation_b: Dict[str, Any],
    delta_time_ms: float = 0.4,
    thresholds: Sequence[float] = (0.5, 0.8),
) -> Dict[str, Any]:
    """Compute SpikeInterface agreement matrix and optimal Hungarian matching.

    Agreement score between unit `i` (size `n_i`) and unit `j` (size `n_j`) is
    `n_matches / (n_i + n_j - n_matches)` (SpikeInterface / Jaccard definition).
    When both curations share identical `spike_times`, exact spike-index
    identity is used; otherwise ±`delta_time_ms` one-to-one timestamp matching is
    used so rescued or duplicate-filtered sorts align cleanly.
    """
    st_a = curation_a["spike_times"]
    sc_a = curation_a["spike_clusters"]
    st_b = curation_b["spike_times"]
    sc_b = curation_b["spike_clusters"]
    sr = float(curation_a.get("sample_rate") or curation_b.get("sample_rate") or 30000.0)

    units_a = sorted(set(sc_a))
    units_b = sorted(set(sc_b))
    idx_a = {u: i for i, u in enumerate(units_a)}
    idx_b = {u: j for j, u in enumerate(units_b)}
    counts_a = Counter(sc_a)
    counts_b = Counter(sc_b)

    n_a = len(units_a)
    n_b = len(units_b)
    if n_a == 0 or n_b == 0:
        return {
            "matching_mode": "empty",
            "n_units_a": n_a,
            "n_units_b": n_b,
            "unit_ids_a": units_a,
            "unit_ids_b": units_b,
            "agreement_sparse": [],
            "hungarian_pairs": [],
            "by_threshold": {
                f">={thr:.1f}": {
                    "threshold": thr,
                    "n_matched": 0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "spike_weighted_overlap": 0.0,
                    "matched_pairs": [],
                    "unmatched_a": units_a,
                    "unmatched_b": units_b,
                }
                for thr in thresholds
            },
        }

    same_spikes = len(st_a) == len(st_b) and st_a == st_b
    match_counts: List[List[int]] = [[0] * n_b for _ in range(n_a)]

    if same_spikes:
        mode = "exact_spike_index"
        for ca, cb in zip(sc_a, sc_b):
            match_counts[idx_a[ca]][idx_b[cb]] += 1
    else:
        mode = f"timestamp_tolerance_{delta_time_ms}ms"
        tol_samples = max(1, int(round(delta_time_ms * sr / 1000.0)))
        times_a_by_u = _group_sorted_times(st_a, sc_a)
        times_b_by_u = _group_sorted_times(st_b, sc_b)
        for i, ua in enumerate(units_a):
            ta = times_a_by_u[ua]
            for j, ub in enumerate(units_b):
                tb = times_b_by_u[ub]
                # Quick bounding-box reject
                if ta[-1] + tol_samples < tb[0] or tb[-1] + tol_samples < ta[0]:
                    continue
                match_counts[i][j] = _count_time_matches(ta, tb, tol_samples)

    score_mat: List[List[float]] = [[0.0] * n_b for _ in range(n_a)]
    sparse_entries: List[Dict[str, Any]] = []
    for i, ua in enumerate(units_a):
        ca = counts_a[ua]
        for j, ub in enumerate(units_b):
            m = match_counts[i][j]
            if m > 0:
                cb = counts_b[ub]
                denom = ca + cb - m
                score = (m / float(denom)) if denom > 0 else 0.0
                score_mat[i][j] = score
                if score >= 0.05:
                    sparse_entries.append(
                        {
                            "unit_a": ua,
                            "unit_b": ub,
                            "n_matches": m,
                            "n_a": ca,
                            "n_b": cb,
                            "agreement": round(score, 6),
                        }
                    )

    assigned = linear_sum_assignment_max(score_mat)
    hungarian_raw: List[Tuple[float, Dict[str, Any]]] = []
    for r, c in assigned:
        sc = score_mat[r][c]
        if sc > 0.0:
            hungarian_raw.append(
                (
                    sc,
                    {
                        "unit_a": units_a[r],
                        "unit_b": units_b[c],
                        "agreement": round(sc, 6),
                        "n_matches": match_counts[r][c],
                        "n_a": counts_a[units_a[r]],
                        "n_b": counts_b[units_b[c]],
                    },
                )
            )
    hungarian_raw.sort(key=lambda x: (-x[0], x[1]["unit_a"], x[1]["unit_b"]))
    hungarian_pairs: List[Dict[str, Any]] = [item for _, item in hungarian_raw]

    total_spikes_ref = max(len(st_a), 1)
    by_threshold: Dict[str, Any] = {}
    for thr in thresholds:
        # Compare exact unrounded Jaccard/SI agreement against threshold.
        matched = [item for raw_sc, item in hungarian_raw if raw_sc >= thr]
        matched_a = {p["unit_a"] for p in matched}
        matched_b = {p["unit_b"] for p in matched}
        k = len(matched)
        recall = k / float(n_a) if n_a else 0.0
        precision = k / float(n_b) if n_b else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        weighted_overlap = (
            sum(p["n_matches"] for p in matched) / float(total_spikes_ref)
        )
        by_threshold[f">={thr:.1f}"] = {
            "threshold": thr,
            "n_matched": k,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "spike_weighted_overlap": round(weighted_overlap, 6),
            "matched_pairs": matched,
            "unmatched_a": [u for u in units_a if u not in matched_a],
            "unmatched_b": [u for u in units_b if u not in matched_b],
        }
    return {
        "matching_mode": mode,
        "n_units_a": n_a,
        "n_units_b": n_b,
        "unit_ids_a": units_a,
        "unit_ids_b": units_b,
        "agreement_sparse": sparse_entries,
        "hungarian_pairs": hungarian_pairs,
        "by_threshold": by_threshold,
    }


# ---------------------------------------------------------------------------
# Cohen's Kappa, PABAK, Stratified & Hierarchical Cluster Bootstraps
# ---------------------------------------------------------------------------

def _kappa_pabak_from_pairs(
    pairs: Sequence[Tuple[str, str]],
    classes: Sequence[str] = CLASSES_3,
) -> Tuple[Optional[float], float, float, float, Dict[str, Dict[str, int]]]:
    """Compute `(kappa, pabak, p_o, p_e, confusion_matrix)`.

    When `p_e == 1.0` (all observations fall in a single marginal class for both
    raters), Cohen's kappa is mathematically undefined (0/0) and returns `None`,
    while PABAK remains well-defined.
    """
    n = len(pairs)
    conf: Dict[str, Dict[str, int]] = {
        c1: {c2: 0 for c2 in classes} for c1 in classes
    }
    if n == 0:
        return None, 0.0, 0.0, 0.0, conf
    for a, b in pairs:
        if a in conf and b in conf[a]:
            conf[a][b] += 1

    total = sum(conf[c1][c2] for c1 in classes for c2 in classes)
    if total == 0:
        return None, 0.0, 0.0, 0.0, conf

    agree = sum(conf[c][c] for c in classes)
    p_o = agree / float(total)
    row_sums = {c: sum(conf[c][c2] for c2 in classes) for c in classes}
    col_sums = {c: sum(conf[c1][c] for c1 in classes) for c in classes}
    p_e = sum((row_sums[c] / float(total)) * (col_sums[c] / float(total)) for c in classes)

    if abs(1.0 - p_e) < 1e-12:
        kappa: Optional[float] = None
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    k = len(classes)
    pabak = ((k * p_o) - 1.0) / float(k - 1) if k > 1 else p_o
    return kappa, pabak, p_o, p_e, conf

def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_label_kappa(
    label_pairs: Sequence[Tuple[str, str]],
    n_bootstrap: int = 1000,
    seed: int = 42,
    classes: Sequence[str] = CLASSES_3,
) -> Dict[str, Any]:
    """Compute unweighted Cohen's kappa, PABAK, and unit-stratified bootstrap 95% CIs."""
    filtered = [(a, b) for a, b in label_pairs if a in classes and b in classes]
    n_excluded_unsorted = len(label_pairs) - len(filtered)
    kappa, pabak, p_o, p_e, conf = _kappa_pabak_from_pairs(filtered, classes)

    if not filtered:
        return {
            "n_units": 0,
            "n_excluded_non_3class": n_excluded_unsorted,
            "observed_agreement": 0.0,
            "chance_agreement": 0.0,
            "cohens_kappa": None,
            "pabak": 0.0,
            "cohens_kappa_ci95_unit_stratified": [None, None],
            "pabak_ci95_unit_stratified": [0.0, 0.0],
            "n_bootstrap": n_bootstrap,
            "n_undefined_bootstrap_kappas": 0,
            "confusion_matrix": conf,
        }

    # Group by reference label stratum so every stratified bootstrap resample
    # preserves exact stratum sizes.
    strata: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for pair in filtered:
        strata[pair[0]].append(pair)

    rng = random.Random(seed)
    boot_kappas: List[float] = []
    boot_pabaks: List[float] = []
    n_undef = 0
    for _ in range(n_bootstrap):
        sample: List[Tuple[str, str]] = []
        for s_items in strata.values():
            m = len(s_items)
            sample.extend(s_items[rng.randrange(m)] for _ in range(m))
        bk, bp, _, _, _ = _kappa_pabak_from_pairs(sample, classes)
        if bk is None:
            n_undef += 1
        else:
            boot_kappas.append(bk)
        boot_pabaks.append(bp)

    boot_kappas.sort()
    boot_pabaks.sort()
    kappa_ci = (
        [round(_percentile(boot_kappas, 0.025), 6), round(_percentile(boot_kappas, 0.975), 6)]
        if (kappa is not None and boot_kappas)
        else [None, None]
    )
    return {
        "n_units": len(filtered),
        "n_excluded_non_3class": n_excluded_unsorted,
        "observed_agreement": round(p_o, 6),
        "chance_agreement": round(p_e, 6),
        "cohens_kappa": round(kappa, 6) if kappa is not None else None,
        "pabak": round(pabak, 6),
        "cohens_kappa_ci95_unit_stratified": kappa_ci,
        "pabak_ci95_unit_stratified": [
            round(_percentile(boot_pabaks, 0.025), 6),
            round(_percentile(boot_pabaks, 0.975), 6),
        ],
        "n_bootstrap": n_bootstrap,
        "n_undefined_bootstrap_kappas": n_undef,
        "confusion_matrix": conf,
    }

def compute_hierarchical_cluster_bootstrap_kappa(
    session_label_pairs: Dict[str, Sequence[Tuple[str, str]]],
    n_bootstrap: int = 1000,
    seed: int = 42,
    classes: Sequence[str] = CLASSES_3,
) -> Dict[str, Any]:
    """Two-stage hierarchical cluster bootstrap across sessions (sessions -> stratified units)."""
    valid_sessions: List[Tuple[str, Dict[str, List[Tuple[str, str]]]]] = []
    pooled: List[Tuple[str, str]] = []
    for sid in sorted(session_label_pairs):
        pairs = [(a, b) for a, b in session_label_pairs[sid] if a in classes and b in classes]
        if not pairs:
            continue
        pooled.extend(pairs)
        strata: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for p in pairs:
            strata[p[0]].append(p)
        valid_sessions.append((sid, dict(strata)))

    point_k, point_p, p_o, p_e, conf = _kappa_pabak_from_pairs(pooled, classes)
    n_sessions = len(valid_sessions)
    if n_sessions == 0 or not pooled:
        return {
            "n_sessions": 0,
            "n_units": 0,
            "cohens_kappa": None,
            "pabak": 0.0,
            "cohens_kappa_ci95_cluster_bootstrap": [None, None],
            "pabak_ci95_cluster_bootstrap": [0.0, 0.0],
            "n_bootstrap": n_bootstrap,
            "n_undefined_bootstrap_kappas": 0,
            "note": "no_labeled_units",
            "confusion_matrix": conf,
        }

    rng = random.Random(seed)
    boot_k: List[float] = []
    boot_p: List[float] = []
    n_undef = 0
    for _ in range(n_bootstrap):
        drawn: List[Tuple[str, str]] = []
        for _s in range(n_sessions):
            _, strata = valid_sessions[rng.randrange(n_sessions)]
            for s_items in strata.values():
                m = len(s_items)
                drawn.extend(s_items[rng.randrange(m)] for _ in range(m))
        bk, bp, _, _, _ = _kappa_pabak_from_pairs(drawn, classes)
        if bk is None:
            n_undef += 1
        else:
            boot_k.append(bk)
        boot_p.append(bp)

    boot_k.sort()
    boot_p.sort()
    note = (
        "single_session_degenerate_cluster_bootstrap"
        if n_sessions == 1
        else "two_stage_session_then_stratified_unit_bootstrap"
    )
    if point_k is None:
        note = f"{note}:undefined_kappa_single_class"
    kappa_ci = (
        [round(_percentile(boot_k, 0.025), 6), round(_percentile(boot_k, 0.975), 6)]
        if (point_k is not None and boot_k)
        else [None, None]
    )
    return {
        "n_sessions": n_sessions,
        "n_units": len(pooled),
        "observed_agreement": round(p_o, 6),
        "chance_agreement": round(p_e, 6),
        "cohens_kappa": round(point_k, 6) if point_k is not None else None,
        "pabak": round(point_p, 6),
        "cohens_kappa_ci95_cluster_bootstrap": kappa_ci,
        "pabak_ci95_cluster_bootstrap": [
            round(_percentile(boot_p, 0.025), 6),
            round(_percentile(boot_p, 0.975), 6),
        ],
        "n_bootstrap": n_bootstrap,
        "n_undefined_bootstrap_kappas": n_undef,
        "note": note,
        "confusion_matrix": conf,
    }

# ---------------------------------------------------------------------------
# Biophysical Metrics: IBL Sliding-RP, Contamination Posterior, Hill, CCG, Waveforms
# ---------------------------------------------------------------------------

def _expected_violations_llobet(n: float, tau_over_duration: float, c: float) -> float:
    """Llobet et al. (2022) expected RP violations (matches sorrel-compute)."""
    nc = c * n
    nb = (1.0 - c) * n
    return max(0.0, 2.0 * tau_over_duration * nc * (nb + (nc - 1.0) / 2.0))


def _poisson_log_pmf(k: float, mean: float) -> float:
    if mean <= 0.0:
        return 0.0 if k == 0.0 else float("-inf")
    if k == 0.0:
        return -mean
    return k * math.log(mean) - mean - math.lgamma(k + 1.0)


def _poisson_log_cdf(v: int, mean: float) -> float:
    """Numerically stable ln P(X <= v) for X ~ Poisson(mean)."""
    if mean <= 0.0:
        return 0.0
    if v == 0:
        return -mean
    k = float(v)
    term = 1.0
    total = 1.0
    if mean > k:
        for j in range(v, 0, -1):
            term *= j / mean
            total += term
            if term <= 1e-15 * total:
                break
        return min(0.0, _poisson_log_pmf(k, mean) + math.log(total))
    else:
        j = v + 2
        while True:
            term *= mean / float(j)
            total += term
            if term <= 1e-15 * total or j > v + 10000:
                break
            j += 1
        upper_log = min(0.0, _poisson_log_pmf(k + 1.0, mean) + math.log(total))
        upper = math.exp(upper_log)
        if upper >= 1.0:
            return -1e-16
        return math.log1p(-upper)


def compute_refractory_metrics(
    sorted_times: Sequence[int],
    total_samples: int,
    sample_rate: float,
    fixed_rp_ms: float = 1.5,
    duplicate_tol_ms: float = 0.5,
) -> Dict[str, Any]:
    """Compute IBL sliding-RP, Bayesian contamination posterior & 95% HPD CI,
    Hill (2011) contamination, ISI violation rate, and duplicate-spike fraction.
    """
    n_spikes = len(sorted_times)
    if n_spikes < 2 or total_samples <= 0 or sample_rate <= 0:
        return {
            "n_spikes": n_spikes,
            "firing_rate_hz": 0.0,
            "duplicate_fraction_0p5ms": 0.0,
            "isi_violation_rate_1p5ms": 0.0,
            "hill_contamination_1p5ms": 0.0,
            "sliding_rp_min_contamination": None,
            "sliding_rp_best_window_ms": None,
            "sliding_rp_tested": False,
            "posterior_mean": None,
            "posterior_ci95": [None, None],
            "posterior_curve": [],
        }

    duration_s = total_samples / float(sample_rate)
    firing_rate_hz = n_spikes / duration_s if duration_s > 0 else 0.0

    # Sweep windows: 0.5 ms to 10.0 ms in 0.25 ms steps (matching IBL / Sorrel)
    edges_ms = [0.5 + 0.25 * i for i in range(39)]
    edges_samples = sorted(
        {
            max(2, int(round(ms * sample_rate / 1000.0)))
            for ms in edges_ms
            if int(round(ms * sample_rate / 1000.0)) * 2 < total_samples
        }
    )
    fixed_edge = max(2, int(round(fixed_rp_ms * sample_rate / 1000.0)))
    dup_cutoff_sample_ms = duplicate_tol_ms * sample_rate
    max_lag = max(edges_samples[-1] if edges_samples else 0, fixed_edge)

    bins = [0] * len(edges_samples)
    fixed_count = 0
    adjacent_isi_viol = 0
    dup_spikes = 0

    for idx in range(1, n_spikes):
        dt_s = sorted_times[idx] - sorted_times[idx - 1]
        if dt_s < fixed_edge:
            adjacent_isi_viol += 1
        # Strict < 0.5 ms duplicate cutoff (e.g., at 30 kHz: 14 samples < 0.5 ms, 15 samples == 0.5 ms is excluded).
        if dt_s * 1000.0 < dup_cutoff_sample_ms:
            dup_spikes += 1
    # All-pairs positive lags < max_lag (matching sorrel-compute violation_counts)
    i = 0
    while i < n_spikes:
        t = sorted_times[i]
        j = i + 1
        while j < n_spikes and sorted_times[j] == t:
            j += 1
        mult = j - i
        k = j
        while k < n_spikes:
            lag = sorted_times[k] - t
            if lag >= max_lag:
                break
            if lag < fixed_edge:
                fixed_count += mult
            if edges_samples and lag < edges_samples[-1]:
                b_idx = bisect.bisect_right(edges_samples, lag)
                if b_idx < len(bins):
                    bins[b_idx] += mult
            k += 1
        i = j

    cum = 0
    for idx in range(len(bins)):
        cum += bins[idx]
        bins[idx] = cum

    # Hill (2011) contamination linearisation (adjacent ISI violations, matching
    # crates/sorrel-compute/src/refractory.rs::hill_estimate):
    # adjacent_violations * T / (2 * rp * N^2) clamped to [0, 1]
    rp_s = (fixed_edge - 1) / float(sample_rate)
    denom = 2.0 * rp_s * (n_spikes ** 2)
    hill_c = min(1.0, (adjacent_isi_viol * duration_s) / denom) if denom > 0 else 0.0

    # IBL sliding-RP sweep across c in {0.005, 0.010, ..., 0.350}
    srp_min_c: Optional[float] = None
    srp_best_ms: Optional[float] = None
    srp_tested = bool(edges_samples)
    if edges_samples:
        ratios = [(e - 1) / float(total_samples) for e in edges_samples]
        grid = [(idx + 1) / 200.0 for idx in range(70)]
        for c in grid:
            best_log_cdf = None
            best_edge = None
            for edge, v, r in zip(edges_samples, bins, ratios):
                mean = _expected_violations_llobet(float(n_spikes), r, c)
                log_cdf = _poisson_log_cdf(v, mean)
                conf = -math.expm1(log_cdf)
                if conf > 0.9:
                    if best_log_cdf is None or log_cdf < best_log_cdf:
                        best_log_cdf = log_cdf
                        best_edge = edge
            if best_edge is not None:
                srp_min_c = round(c, 4)
                srp_best_ms = round(best_edge * 1000.0 / float(sample_rate), 3)
                break

    # Fixed-window Bayesian contamination posterior (uniform prior on [0, 1])
    fixed_ratio = (fixed_edge - 1) / float(total_samples)
    n_grid = 200
    dc = 1.0 / n_grid
    cs = [(idx + 0.5) * dc for idx in range(n_grid)]
    log_likes = []
    for c in cs:
        mean = _expected_violations_llobet(float(n_spikes), fixed_ratio, c)
        if fixed_count == 0:
            ll = -mean
        elif mean <= 0.0:
            ll = -1e300
        else:
            ll = fixed_count * math.log(mean) - mean
        log_likes.append(ll)
    max_ll = max(log_likes)
    weights = [math.exp(ll - max_ll) for ll in log_likes]
    w_sum = sum(weights)
    probs = [w / w_sum for w in weights] if w_sum > 0 else [1.0 / n_grid] * n_grid
    post_mean = sum(c * p for c, p in zip(cs, probs))

    # Shortest 95% HPD credible interval on the grid
    cum_p = [0.0]
    for p in probs:
        cum_p.append(cum_p[-1] + p)
    best_lo = 0.0
    best_hi = 1.0
    best_width = 2.0
    right = 0
    for left in range(n_grid):
        while right < n_grid and (cum_p[right] - cum_p[left]) < 0.95:
            right += 1
        if (cum_p[right] - cum_p[left]) >= 0.95:
            width = (right - left) * dc
            if width < best_width:
                best_width = width
                best_lo = left * dc
                best_hi = right * dc

    # Downsampled 25-point curve for compact JSON/SVG serialization
    curve = [
        {"c": round(cs[idx], 3), "density": round(probs[idx] / dc, 4)}
        for idx in range(0, n_grid, 8)
    ]

    return {
        "n_spikes": n_spikes,
        "firing_rate_hz": round(firing_rate_hz, 4),
        "duplicate_fraction_0p5ms": round(dup_spikes / float(n_spikes), 6),
        "isi_violation_rate_1p5ms": round(adjacent_isi_viol / float(max(n_spikes - 1, 1)), 6),
        "hill_contamination_1p5ms": round(hill_c, 6),
        "sliding_rp_min_contamination": srp_min_c,
        "sliding_rp_best_window_ms": srp_best_ms,
        "sliding_rp_tested": srp_tested,
        "posterior_mean": round(post_mean, 4),
        "posterior_ci95": [round(best_lo, 4), round(best_hi, 4)],
        "posterior_curve": curve,
    }


def compute_log_isi_histogram(
    sorted_times: Sequence[int],
    sample_rate: float,
    n_bins: int = 40,
    min_ms: float = 0.1,
    max_ms: float = 10000.0,
) -> Dict[str, Any]:
    """Compute log-spaced ISI histogram plus counts inside the <1.5 ms refractory zone."""
    log_min = math.log10(min_ms)
    log_max = math.log10(max_ms)
    step = (log_max - log_min) / float(n_bins)
    edges_ms = [round(10.0 ** (log_min + i * step), 4) for i in range(n_bins + 1)]
    counts = [0] * n_bins
    refractory_count = 0
    total_isis = max(len(sorted_times) - 1, 0)
    for i in range(1, len(sorted_times)):
        isi_ms = (sorted_times[i] - sorted_times[i - 1]) * 1000.0 / float(sample_rate)
        if isi_ms < 1.5:
            refractory_count += 1
        if isi_ms <= 0.0:
            counts[0] += 1
            continue
        b = int((math.log10(max(isi_ms, min_ms)) - log_min) / step)
        if 0 <= b < n_bins:
            counts[b] += 1
        elif b >= n_bins:
            counts[-1] += 1
    return {
        "edges_ms": edges_ms,
        "counts": counts,
        "refractory_zone_ms": 1.5,
        "refractory_count": refractory_count,
        "total_isis": total_isis,
    }


def compute_ccg(
    times_a: Sequence[int],
    times_b: Sequence[int],
    sample_rate: float,
    half_window_ms: float = 25.0,
    bin_ms: float = 1.0,
    exclude_zero_self: bool = False,
) -> Dict[str, Any]:
    """Exact cross-correlogram (or ACG when `times_a is times_b`) over `[-W, +W]`."""
    n_half = int(round(half_window_ms / bin_ms))
    n_bins = 2 * n_half
    counts = [0] * n_bins
    half_samples = int(round(half_window_ms * sample_rate / 1000.0))
    bin_samples = bin_ms * sample_rate / 1000.0
    if not times_a or not times_b or half_samples <= 0:
        centers = [round((-n_half + i + 0.5) * bin_ms, 3) for i in range(n_bins)]
        return {"bin_centers_ms": centers, "counts": counts, "bin_ms": bin_ms}

    lo = 0
    nb = len(times_b)
    for ta in times_a:
        while lo < nb and times_b[lo] < ta - half_samples:
            lo += 1
        j = lo
        while j < nb and times_b[j] < ta + half_samples:
            diff = times_b[j] - ta
            if exclude_zero_self and diff == 0:
                j += 1
                continue
            b = int(math.floor((diff + half_samples) / bin_samples))
            if 0 <= b < n_bins:
                counts[b] += 1
            j += 1

    centers = [round((-n_half + i + 0.5) * bin_ms, 3) for i in range(n_bins)]
    return {"bin_centers_ms": centers, "counts": counts, "bin_ms": bin_ms}


def compute_unit_waveform_summary(
    dataset: Dict[str, Any],
    spike_indices: Sequence[int],
    n_top_channels: int = 4,
) -> Dict[str, Any]:
    """Compute multi-channel mean ± SD waveform overlay for a unit's spikes."""
    templates = dataset.get("templates")
    spike_templates = dataset.get("spike_templates")
    amplitudes = dataset.get("amplitudes")
    if not templates or not spike_indices:
        return {"available": False, "peak_channel": None, "channels": []}

    # Weight templates by spike occurrences and amplitudes
    tpl_counts: Dict[int, List[float]] = defaultdict(list)
    for idx in spike_indices:
        tid = spike_templates[idx] if spike_templates is not None else 0
        if 0 <= tid < len(templates):
            amp = amplitudes[idx] if amplitudes is not None else 1.0
            tpl_counts[tid].append(amp)

    if not tpl_counts:
        return {"available": False, "peak_channel": None, "channels": []}

    n_samples = len(templates[0])
    n_channels = len(templates[0][0]) if n_samples > 0 else 0
    if n_samples == 0 or n_channels == 0:
        return {"available": False, "peak_channel": None, "channels": []}

    # Compute per-channel mean and SD across spikes
    total_n = sum(len(v) for v in tpl_counts.values())
    mean_wf = [[0.0] * n_samples for _ in range(n_channels)]
    sq_wf = [[0.0] * n_samples for _ in range(n_channels)]

    for tid, amps in tpl_counts.items():
        tpl = templates[tid]
        sum_a = sum(amps)
        sum_a2 = sum(a * a for a in amps)
        for t in range(n_samples):
            row = tpl[t]
            for ch in range(n_channels):
                val = float(row[ch])
                mean_wf[ch][t] += val * sum_a
                sq_wf[ch][t] += (val * val) * sum_a2

    for ch in range(n_channels):
        for t in range(n_samples):
            m = mean_wf[ch][t] / float(total_n)
            var = max(0.0, (sq_wf[ch][t] / float(total_n)) - m * m)
            mean_wf[ch][t] = m
            sq_wf[ch][t] = math.sqrt(var)

    # Pick channels with highest peak-to-peak amplitude
    p2p = [
        (max(mean_wf[ch]) - min(mean_wf[ch]), ch)
        for ch in range(n_channels)
    ]
    p2p.sort(reverse=True)
    peak_channel = p2p[0][1]
    top_chs = [ch for _, ch in p2p[:n_top_channels]]

    return {
        "available": True,
        "peak_channel": peak_channel,
        "peak_to_peak": round(p2p[0][0], 4),
        "n_samples": n_samples,
        "channels": [
            {
                "channel": ch,
                "mean": [round(x, 4) for x in mean_wf[ch]],
                "sd": [round(x, 4) for x in sq_wf[ch]],
            }
            for ch in top_chs
        ],
    }


def compute_unit_trajectory(
    sorted_times: Sequence[int],
    spike_amps: Optional[Sequence[float]],
    total_samples: int,
    sample_rate: float,
    n_bins: int = 20,
) -> Dict[str, Any]:
    """Compute binned firing-rate and amplitude trajectory across the recording."""
    if total_samples <= 0 or sample_rate <= 0:
        return {"time_centers_s": [], "firing_rate_hz": [], "mean_amplitude": [], "presence_ratio": 0.0}
    duration_s = total_samples / float(sample_rate)
    bin_s = duration_s / float(n_bins)
    counts = [0] * n_bins
    amp_sums = [0.0] * n_bins
    for idx, t in enumerate(sorted_times):
        b = min(n_bins - 1, max(0, int((t / float(total_samples)) * n_bins)))
        counts[b] += 1
        if spike_amps is not None:
            amp_sums[b] += float(spike_amps[idx])

    centers = [round((i + 0.5) * bin_s, 3) for i in range(n_bins)]
    fr = [round(c / bin_s, 4) if bin_s > 0 else 0.0 for c in counts]
    amps = [
        round(amp_sums[i] / float(counts[i]), 4) if (counts[i] > 0 and spike_amps is not None) else None
        for i in range(n_bins)
    ]
    presence = sum(1 for c in counts if c > 0) / float(n_bins)
    return {
        "time_centers_s": centers,
        "firing_rate_hz": fr,
        "mean_amplitude": amps,
        "presence_ratio": round(presence, 4),
    }


def compute_unit_biophysics(
    dataset: Dict[str, Any],
    unit_id: int,
    n_neighbors: int = 2,
) -> Dict[str, Any]:
    """Compute full objective biophysical evidence card for a single unit."""
    sr = float(dataset["sample_rate"])
    total_samples = int(dataset["total_samples"])
    sc = dataset["spike_clusters"]
    st = dataset["spike_times"]
    amps_all = dataset.get("amplitudes")

    unit_indices = [i for i, c in enumerate(sc) if c == unit_id]
    unit_indices.sort(key=lambda i: st[i])
    sorted_times = [st[i] for i in unit_indices]
    unit_amps = [amps_all[i] for i in unit_indices] if amps_all is not None else None

    ref = compute_refractory_metrics(sorted_times, total_samples, sr)
    log_isi = compute_log_isi_histogram(sorted_times, sr)
    waveform = compute_unit_waveform_summary(dataset, unit_indices)
    trajectory = compute_unit_trajectory(sorted_times, unit_amps, total_samples, sr)

    # Nearest spatial neighbors for CCG display
    ch_pos = dataset.get("channel_positions")
    peak_ch_by_unit: Dict[int, int] = {}
    if waveform.get("peak_channel") is not None:
        peak_ch_by_unit[unit_id] = int(waveform["peak_channel"])

    # Determine peak channels for other units quickly
    by_unit_indices = _group_spike_indices(sc)
    other_units = [u for u in sorted(by_unit_indices) if u != unit_id]
    neighbor_rank: List[Tuple[float, int]] = []
    for ou in other_units:
        owf = compute_unit_waveform_summary(dataset, by_unit_indices[ou], n_top_channels=1)
        och = owf.get("peak_channel")
        if (
            ch_pos is not None
            and unit_id in peak_ch_by_unit
            and och is not None
            and peak_ch_by_unit[unit_id] < len(ch_pos)
            and och < len(ch_pos)
        ):
            p1 = ch_pos[peak_ch_by_unit[unit_id]]
            p2 = ch_pos[och]
            dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        elif unit_id in peak_ch_by_unit and och is not None:
            dist = float(abs(peak_ch_by_unit[unit_id] - och))
        else:
            dist = float(abs(ou - unit_id))
        neighbor_rank.append((dist, ou))
    neighbor_rank.sort()

    neighbor_ccgs: List[Dict[str, Any]] = []
    for idx_n, (dist, nu) in enumerate(neighbor_rank[:n_neighbors]):
        ntimes = sorted(st[i] for i in by_unit_indices[nu])
        ccg = compute_ccg(sorted_times, ntimes, sr, half_window_ms=25.0, bin_ms=1.0)
        neighbor_ccgs.append(
            {
                "neighbor_rank": idx_n + 1,
                "spatial_distance_um": round(dist, 2),
                "n_neighbor_spikes": len(ntimes),
                "ccg": ccg,
            }
        )

    return {
        "refractory": ref,
        "log_isi": log_isi,
        "waveform": waveform,
        "trajectory": trajectory,
        "neighbor_ccgs": neighbor_ccgs,
    }


# ---------------------------------------------------------------------------
# Pre-curation Root Classification & Merge/Split F1 Decomposition
# ---------------------------------------------------------------------------

def _waveform_cosine(wf_a: Dict[str, Any], wf_b: Dict[str, Any]) -> float:
    if not wf_a.get("available") or not wf_b.get("available"):
        return 0.0
    map_a = {c["channel"]: c["mean"] for c in wf_a.get("channels", [])}
    map_b = {c["channel"]: c["mean"] for c in wf_b.get("channels", [])}
    union_chs = sorted(set(map_a) | set(map_b))
    if not union_chs:
        return 0.0
    n_samp = max(
        max((len(v) for v in map_a.values()), default=0),
        max((len(v) for v in map_b.values()), default=0),
    )
    if n_samp == 0:
        return 0.0
    zeros = [0.0] * n_samp
    dot = 0.0
    na = 0.0
    nb = 0.0
    for ch in union_chs:
        va = map_a.get(ch, zeros)
        vb = map_b.get(ch, zeros)
        for xa, xb in zip(va, vb):
            dot += xa * xb
            na += xa * xa
            nb += xb * xb
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / math.sqrt(na * nb)


def classify_root_units(
    pristine: Dict[str, Any],
    overrides: Optional[Dict[int, str]] = None,
) -> Dict[int, str]:
    """Classify each pre-curation root cluster into one of the 4 canonical root types:
    `clean_sua`, `over_split_drift_pair`, `under_split_multi_neuron`, `duplicate_artifact`.
    """
    sr = float(pristine["sample_rate"])
    total_samples = int(pristine["total_samples"])
    st = pristine["spike_times"]
    sc = pristine["spike_clusters"]
    ch_pos = pristine.get("channel_positions")
    by_root = _group_spike_indices(sc)

    ref_by_root: Dict[int, Dict[str, Any]] = {}
    wf_by_root: Dict[int, Dict[str, Any]] = {}
    times_by_root: Dict[int, List[int]] = {}
    for r, idxs in by_root.items():
        ts = sorted(st[i] for i in idxs)
        times_by_root[r] = ts
        ref_by_root[r] = compute_refractory_metrics(ts, total_samples, sr)
        wf_by_root[r] = compute_unit_waveform_summary(pristine, idxs, n_top_channels=4)

    root_types: Dict[int, str] = {}
    override_map = {int(k): str(v) for k, v in (overrides or {}).items()}

    # First pass: duplicate/artifact and under-split multi-neuron
    for r in sorted(by_root):
        if r in override_map and override_map[r] in ROOT_TYPES:
            root_types[r] = override_map[r]
            continue
        ref = ref_by_root[r]
        if ref["duplicate_fraction_0p5ms"] >= 0.05:
            root_types[r] = "duplicate_artifact"
        elif ref["hill_contamination_1p5ms"] >= 0.15 or ref["isi_violation_rate_1p5ms"] >= 0.02:
            root_types[r] = "under_split_multi_neuron"
        else:
            root_types[r] = "clean_sua"

    # Second pass: detect over-split drift pairs among currently clean_sua units
    clean_roots = [r for r, t in root_types.items() if t == "clean_sua" and r not in override_map]
    for i, r1 in enumerate(clean_roots):
        for r2 in clean_roots[i + 1 :]:
            wf1, wf2 = wf_by_root[r1], wf_by_root[r2]
            cos = _waveform_cosine(wf1, wf2)
            # Check spatial proximity if available
            close_spatial = True
            if (
                ch_pos is not None
                and wf1.get("peak_channel") is not None
                and wf2.get("peak_channel") is not None
            ):
                p1 = ch_pos[wf1["peak_channel"]]
                p2 = ch_pos[wf2["peak_channel"]]
                close_spatial = math.hypot(p1[0] - p2[0], p1[1] - p2[1]) <= 60.0
            # Check complementary temporal activity (drift signature)
            t1, t2 = times_by_root[r1], times_by_root[r2]
            if not t1 or not t2:
                continue
            med1 = t1[len(t1) // 2]
            med2 = t2[len(t2) // 2]
            temporal_shift = abs(med1 - med2) >= 0.20 * max(total_samples, 1)
            if close_spatial and (cos >= 0.85 or (cos >= 0.7 and temporal_shift)):
                combined = sorted(t1 + t2)
                comb_ref = compute_refractory_metrics(combined, total_samples, sr)
                if comb_ref["hill_contamination_1p5ms"] < 0.12 and comb_ref["duplicate_fraction_0p5ms"] < 0.05:
                    root_types[r1] = "over_split_drift_pair"
                    root_types[r2] = "over_split_drift_pair"

    return root_types


def align_root_to_curated_spikes(
    root_clusters: Sequence[int],
    curated_clusters: Sequence[int],
    root_times: Optional[Sequence[int]] = None,
    curated_times: Optional[Sequence[int]] = None,
    sample_rate: float = 30000.0,
    delta_time_ms: float = 0.4,
) -> Tuple[Dict[int, Dict[int, set[int]]], Counter[int]]:
    """Map pristine root units to curated cluster assignments via exact-first timestamp alignment.

    Uses positional correspondence when spike arrays match; otherwise preserves
    exact timestamp matches (preferring identical cluster IDs on ties) before
    tolerance-based matching (±`delta_time_ms`) for remaining unmatched events.
    """
    root_to_cur: Dict[int, Dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    root_totals: Counter[int] = Counter()

    same_index = len(root_clusters) == len(curated_clusters) and (
        root_times is None or curated_times is None or root_times == curated_times
    )
    if same_index:
        for idx, (r, c) in enumerate(zip(root_clusters, curated_clusters)):
            r_i, c_i = int(r), int(c)
            root_to_cur[r_i][c_i].add(idx)
            root_totals[r_i] += 1
    elif root_times is not None and curated_times is not None:
        tol_samples = max(1, int(round(delta_time_ms * sample_rate / 1000.0)))
        for r in root_clusters:
            root_totals[int(r)] += 1

        # Pass 1: preserve exact timestamp matches first so nearby rescued spikes
        # cannot steal preserved pristine spikes during tolerance alignment.
        root_by_time: Dict[int, List[int]] = defaultdict(list)
        cur_by_time: Dict[int, List[int]] = defaultdict(list)
        for idx, t in enumerate(root_times):
            root_by_time[int(t)].append(idx)
        for idx, t in enumerate(curated_times):
            cur_by_time[int(t)].append(idx)

        matched_r: set[int] = set()
        matched_c: set[int] = set()
        for t, r_list in root_by_time.items():
            c_list = cur_by_time.get(t)
            if not c_list:
                continue
            c_by_cluster: Dict[int, List[int]] = defaultdict(list)
            for c_idx in c_list:
                c_by_cluster[int(curated_clusters[c_idx])].append(c_idx)
            leftover_r: List[int] = []
            for r_idx in r_list:
                r_cid = int(root_clusters[r_idx])
                same_c = c_by_cluster.get(r_cid)
                if same_c:
                    c_idx = same_c.pop(0)
                    root_to_cur[r_cid][int(curated_clusters[c_idx])].add(r_idx)
                    matched_r.add(r_idx)
                    matched_c.add(c_idx)
                else:
                    leftover_r.append(r_idx)
            leftover_c = [c_idx for c_idx in c_list if c_idx not in matched_c]
            for r_idx, c_idx in zip(leftover_r, leftover_c):
                root_to_cur[int(root_clusters[r_idx])][int(curated_clusters[c_idx])].add(r_idx)
                matched_r.add(r_idx)
                matched_c.add(c_idx)

        # Pass 2: tolerance-based alignment only for genuinely unmatched events.
        r_order = sorted(
            (i for i in range(len(root_times)) if i not in matched_r),
            key=lambda i: root_times[i],
        )
        c_order = sorted(
            (i for i in range(len(curated_times)) if i not in matched_c),
            key=lambda i: curated_times[i],
        )
        ri = 0
        ci = 0
        nr = len(r_order)
        nc = len(c_order)
        while ri < nr and ci < nc:
            r_idx = r_order[ri]
            c_idx = c_order[ci]
            diff = int(root_times[r_idx]) - int(curated_times[c_idx])
            if abs(diff) <= tol_samples:
                root_to_cur[int(root_clusters[r_idx])][int(curated_clusters[c_idx])].add(r_idx)
                ri += 1
                ci += 1
            elif diff < -tol_samples:
                ri += 1
            else:
                ci += 1
    return root_to_cur, root_totals


def _extract_merge_pairs_and_splits(
    root_clusters: Sequence[int],
    curated_clusters: Sequence[int],
    root_times: Optional[Sequence[int]] = None,
    curated_times: Optional[Sequence[int]] = None,
    sample_rate: float = 30000.0,
    delta_time_ms: float = 0.4,
) -> Tuple[set[Tuple[int, int]], Dict[int, List[set[int]]]]:
    """Extract merged root pairs and split root partitions from root -> curated mapping."""
    root_to_cur, root_totals = align_root_to_curated_spikes(
        root_clusters,
        curated_clusters,
        root_times=root_times,
        curated_times=curated_times,
        sample_rate=sample_rate,
        delta_time_ms=delta_time_ms,
    )
    if not root_to_cur:
        return set(), {}

    # Majority curated cluster per root
    cur_to_majority_roots: Dict[int, List[int]] = defaultdict(list)
    splits: Dict[int, List[set[int]]] = {}

    for r, cur_map in root_to_cur.items():
        tot = root_totals[r]
        if tot == 0 or not cur_map:
            continue
        sorted_parts = sorted(cur_map.items(), key=lambda kv: -len(kv[1]))
        top_c, top_idxs = sorted_parts[0]
        if len(top_idxs) / float(tot) >= 0.5:
            cur_to_majority_roots[top_c].append(r)

        # Split criterion: >=2 non-trivial fragments (>=10% of root spikes and >=5 spikes)
        sig_parts = [
            idxs for _, idxs in sorted_parts
            if len(idxs) >= max(5, int(math.ceil(0.10 * tot)))
        ]
        if len(sig_parts) >= 2:
            splits[r] = sig_parts

    merge_pairs: set[Tuple[int, int]] = set()
    for roots in cur_to_majority_roots.values():
        if len(roots) >= 2:
            rs = sorted(roots)
            for i in range(len(rs)):
                for j in range(i + 1, len(rs)):
                    merge_pairs.add((rs[i], rs[j]))

    return merge_pairs, splits

def _split_partition_matches(
    parts_ref: Sequence[set[int]],
    parts_cand: Sequence[set[int]],
    overlap_thr: float = 0.5,
) -> bool:
    """True when at least two split fragments match via Hungarian Jaccard >= overlap_thr."""
    if len(parts_ref) < 2 or len(parts_cand) < 2:
        return False
    score = []
    for pr in parts_ref:
        row = []
        for pc in parts_cand:
            inter = len(pr & pc)
            union = len(pr | pc)
            row.append(inter / float(union) if union > 0 else 0.0)
        score.append(row)
    assigned = linear_sum_assignment_max(score)
    n_good = sum(1 for r, c in assigned if score[r][c] >= overlap_thr)
    return n_good >= 2


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
    }


def compute_merge_split_f1_by_root_type(
    pristine: Dict[str, Any],
    ref_curation: Dict[str, Any],
    cand_curation: Dict[str, Any],
    root_types: Dict[int, str],
) -> Dict[str, Any]:
    """Compute Merge F1 and Split F1 overall and decomposed by pre-curation root type."""
    root_sc = pristine["spike_clusters"]
    root_st = pristine["spike_times"]
    sr = float(pristine.get("sample_rate") or 30000.0)
    ref_merges, ref_splits = _extract_merge_pairs_and_splits(
        root_sc,
        ref_curation["spike_clusters"],
        root_times=root_st,
        curated_times=ref_curation["spike_times"],
        sample_rate=sr,
    )
    cand_merges, cand_splits = _extract_merge_pairs_and_splits(
        root_sc,
        cand_curation["spike_clusters"],
        root_times=root_st,
        curated_times=cand_curation["spike_times"],
        sample_rate=sr,
    )
    # Overall merge metrics
    m_tp = len(ref_merges & cand_merges)
    m_fp = len(cand_merges - ref_merges)
    m_fn = len(ref_merges - cand_merges)

    # Overall split metrics (with partition overlap verification)
    s_tp = 0
    s_fp = 0
    s_fn = 0
    all_split_roots = sorted(set(ref_splits) | set(cand_splits))
    split_match_by_root: Dict[int, str] = {}
    for r in all_split_roots:
        in_ref = r in ref_splits
        in_cand = r in cand_splits
        if in_ref and in_cand and _split_partition_matches(ref_splits[r], cand_splits[r]):
            s_tp += 1
            split_match_by_root[r] = "tp"
        elif in_ref and in_cand:
            # Both split the root, but partitions disagree: counts as FP and FN
            s_fp += 1
            s_fn += 1
            split_match_by_root[r] = "mismatch"
        elif in_cand:
            s_fp += 1
            split_match_by_root[r] = "fp"
        else:
            s_fn += 1
            split_match_by_root[r] = "fn"

    by_type: Dict[str, Any] = {}
    for rtype in ROOT_TYPES:
        roots_of_type = {r for r, t in root_types.items() if t == rtype}
        # A merge pair belongs to `rtype` if either constituent root has `rtype`
        rm_t = {p for p in ref_merges if p[0] in roots_of_type or p[1] in roots_of_type}
        cm_t = {p for p in cand_merges if p[0] in roots_of_type or p[1] in roots_of_type}
        mt_tp = len(rm_t & cm_t)
        mt_fp = len(cm_t - rm_t)
        mt_fn = len(rm_t - cm_t)

        st_tp = sum(1 for r in roots_of_type if split_match_by_root.get(r) == "tp")
        st_fp = sum(1 for r in roots_of_type if split_match_by_root.get(r) in ("fp", "mismatch"))
        st_fn = sum(1 for r in roots_of_type if split_match_by_root.get(r) in ("fn", "mismatch"))

        by_type[rtype] = {
            "n_root_units": len(roots_of_type),
            "merge": _prf(mt_tp, mt_fp, mt_fn),
            "split": _prf(st_tp, st_fp, st_fn),
        }

    return {
        "overall": {
            "merge": _prf(m_tp, m_fp, m_fn),
            "split": _prf(s_tp, s_fp, s_fn),
        },
        "by_root_type": by_type,
        "root_type_counts": {rt: sum(1 for t in root_types.values() if t == rt) for rt in ROOT_TYPES},
    }


# ---------------------------------------------------------------------------
# Statistical Helper: Wilson 95% Binomial CI & Exact Binomial Sign Test
# ---------------------------------------------------------------------------

def wilson_ci95(successes: int, trials: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if trials <= 0:
        return (0.0, 0.0)
    p = successes / float(trials)
    z2 = z * z
    denom = 1.0 + z2 / float(trials)
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / float(trials))
    return (max(0.0, round(center - half, 6)), min(1.0, round(center + half, 6)))


def exact_binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for H0: p = 0.5."""
    if n <= 0:
        return 1.0
    tail_k = min(k, n - k)
    # Sum P(X <= tail_k) in log space to avoid overflow for large n
    log2n = n * math.log(2.0)
    probs = [
        math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2n)
        for i in range(tail_k + 1)
    ]
    return min(1.0, round(2.0 * sum(probs), 8))
