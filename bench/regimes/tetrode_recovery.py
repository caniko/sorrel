#!/usr/bin/env python3
"""Regime 3 — Legacy Tetrode Geometric Ceiling & `rehome + rerun` Recovery.

Formalizes the scientific finding from historical variants `v4`–`v9`
(`bench/variants/v4-dense-core` through `v9-axis-mixture` and `bench/FEATURE-AUDIT.md`):
  1. Measures the **whole-root oracle ceiling** on under-split 4-channel tetrode roots.
  2. Measures the **static post-hoc 1D/PCA split ceiling** using genuine input-only
     geometric proposers (radial contaminated-Gaussian cleanup `v7`, bounded depth-4
     density tree `v8`, and 1D per-coordinate PC/amplitude mixture cuts `v9`).
  3. Optionally computes the dev-only human-fitted single-coordinate `feature-oracle`
     diagnostic upper bound (strictly blocked on `holdout` and never fed to any arm).
  4. Benchmarks how much additional true/consensus unit recall is unlocked by
     anchor-verified `rehome` + bounded local sorter `rerun` (`crates/sorrel-data/src/rerun.rs`)
     beyond the static 1D/PCA post-hoc split ceiling.

Enforces strict `v7`-class simultaneous-spike row-alignment checks and sealed-holdout
protection via `HoldoutGuard`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.regimes"

from .arms import ArmOutcome, PreCurationSession, run_arm
from .hygiene import (
    BenchmarkHygieneError,
    HoldoutGuard,
    RegimeStore,
    RunReceipt,
    SplitLeakageError,
    add_holdout_cli_args,
    assert_isolated_write_path,
    assert_no_holdout_leak_in_payload,
    compute_recording_fingerprint,
    compute_scorer_provenance,
    sha256_json,
    utc_now_iso,
)
from .scorer import (
    AlignmentError,
    count_matching_rows,
    holm_bonferroni_adjust,
    hungarian_max_weight_matching,
    paired_permutation_test,
    score_ground_truth_curation,
    stratified_bootstrap_ci,
    validate_spike_alignment,
)

# Read-only factual provenance of historical `v4`-`v9` dev cohort findings from `bench/variants/*/RATIONALE.md`.
HISTORICAL_V4_V9_FINDINGS: dict[str, Any] = {
    "source_docs": [
        "bench/variants/v4-dense-core/RATIONALE.md",
        "bench/variants/v5-core-cleaning/RATIONALE.md",
        "bench/variants/v6-raw-waveform/RATIONALE.md",
        "bench/variants/v7-robust-cleanup/RATIONALE.md",
        "bench/variants/v8-density-tree/RATIONALE.md",
        "bench/variants/v9-axis-mixture/RATIONALE.md",
        "bench/FEATURE-AUDIT.md",
    ],
    "six_session_dev_truth_units": 37,
    "whole_root_oracle_recovered": 14,
    "v7_robust_cleanup_oracle_recovered": 14,
    "v8_density_tree_oracle_recovered": 14,
    "v9_axis_mixture_oracle_recovered": 16,
    "dev_feature_oracle_additional_1d_units": 8,
    "key_conclusion": (
        "Static post-hoc radial/ellipsoidal cuts (v7/v8) add 0/37 units and 1D PC/amplitude "
        "mixture cuts (v9) add only +2/37 (14->16/37), establishing a geometric ceiling on "
        "under-split tetrode roots that requires raw-waveform rehome + bounded local rerun."
    ),
}


@dataclass(frozen=True)
class TetrodeTruthBundle:
    """True/consensus tetrode units (row-ID sets & spike times) gated by `HoldoutGuard`."""

    session_id: str
    split: str
    gt_unit_rows: dict[int, list[int]]
    gt_unit_times: dict[int, list[int]]
    gt_archetypes: dict[int, str]
    truth_hash: str
    # Expected original row alignment for v7 simultaneous-spike tie verification.
    spike_row_ids: Optional[list[int]] = None
    spike_times: Optional[list[int]] = None
    spike_fingerprints: Optional[list[tuple[int, int]]] = None

@dataclass(frozen=True)
class TetrodeCase:
    """Blind 4-channel tetrode session with static PC/amplitude features & gated truth loader."""

    session: PreCurationSession
    # Per-spike static feature matrix aligned strictly to `session.spike_row_ids`:
    # dict[row_id -> (pc1, pc2, pc3, amplitude)]
    spike_features: dict[int, tuple[float, float, float, float]]
    truth_loader: Callable[[], TetrodeTruthBundle]
    truth_hash_hint: str


# ---------------------------------------------------------------------------
# Input-Only Static Geometric Proposers (v7, v8, v9) — ZERO Truth Access!
# ---------------------------------------------------------------------------


def _standardize_col(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    if n == 0:
        return []
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / max(1, n)
    sd = math.sqrt(var)
    if sd < 1e-9:
        return [0.0] * n
    return [(v - mean) / sd for v in vals]


def _estimate_rp_from_sorted_times(
    times: Sequence[int],
    duration_samples: int,
    sample_rate_hz: float,
    t_r_ms: float = 1.5,
) -> float:
    """Fast Hill refractory-contamination estimate matching `crates/sorrel-compute/src/refractory.rs`."""
    n = len(times)
    if n < 2 or duration_samples <= 0:
        return 1.0
    t_r = max(1, int(round(t_r_ms * 1e-3 * sample_rate_hz)))
    viols = 0
    for i in range(1, n):
        if times[i] - times[i - 1] <= t_r:
            viols += 1
    ratio = viols * duration_samples / (2.0 * t_r * (n * n))
    if ratio > 0.25:
        return 1.0
    return 2.0 * ratio / (1.0 + math.sqrt(max(0.0, 1.0 - 4.0 * ratio)))


def _propose_v7_robust_cleanup(
    root_rows: Sequence[int],
    features: Mapping[int, tuple[float, float, float, float]],
    *,
    min_part: int = 100,
) -> list[list[int]]:
    """Input-only radial/Mahalanobis majority-core cleanup (v7 model family).

    Fits standardized radial squared distance from component center and cuts out outer
    broad tails at fixed Gaussian ellipsoid quantiles (keeping majority >= 50% of root).
    """
    n = len(root_rows)
    if n < 2 * min_part:
        return []
    cols = [[features[r][d] for r in root_rows] for d in range(4)]
    zcols = [_standardize_col(c) for c in cols]
    r2 = [sum(zcols[d][i] ** 2 for d in range(4)) for i in range(n)]
    order = sorted(range(n), key=lambda i: r2[i])
    cands: list[list[int]] = []
    for frac in (0.90, 0.75, 0.60):
        k = int(round(n * frac))
        if k >= min_part and (n - k) >= min_part:
            cands.append([root_rows[i] for i in order[:k]])
    return cands


def _propose_v8_density_tree(
    root_rows: Sequence[int],
    features: Mapping[int, tuple[float, float, float, float]],
    *,
    min_part: int = 100,
    max_depth: int = 4,
    max_nodes: int = 15,
) -> list[list[int]]:
    """Input-only bounded hierarchical radial split tree (v8 model family, depth<=4, <=15 nodes)."""
    if len(root_rows) < 2 * min_part:
        return []
    queue: list[tuple[list[int], int]] = [(list(root_rows), 0)]
    cands: list[list[int]] = []
    fitted = 0
    while queue and fitted < max_nodes:
        node, depth = queue.pop(0)
        if depth >= max_depth or len(node) < 2 * min_part:
            continue
        fitted += 1
        cols = [[features[r][d] for r in node] for d in range(4)]
        zcols = [_standardize_col(c) for c in cols]
        r2 = [sum(zcols[d][i] ** 2 for d in range(4)) for i in range(len(node))]
        med_r2 = sorted(r2)[len(r2) // 2]
        inner = [node[i] for i, v in enumerate(r2) if v <= med_r2]
        outer = [node[i] for i, v in enumerate(r2) if v > med_r2]
        if len(inner) >= min_part and len(outer) >= min_part:
            cands.append(inner)
            cands.append(outer)
            queue.append((inner, depth + 1))
            queue.append((outer, depth + 1))
    return cands[:30]


def _fit_1d_two_gaussian_em(zs: Sequence[float], iters: int = 40) -> tuple[float, float, float]:
    """Fit a 2-component 1D Gaussian mixture via EM; return `(bic_gain, cut_x, d_prime)`."""
    n = len(zs)
    if n < 20:
        return 0.0, 0.0, 0.0
    # 1-Gaussian log-likelihood (zs already standardized: mean=0, var=1).
    ll1 = -0.5 * n * (math.log(2.0 * math.pi) + 1.0)

    s_sorted = sorted(zs)
    mu1 = s_sorted[int(0.25 * n)]
    mu2 = s_sorted[int(0.75 * n)]
    if abs(mu2 - mu1) < 1e-4:
        return 0.0, 0.0, 0.0
    v1 = 0.5
    v2 = 0.5
    w1 = 0.5

    for _ in range(iters):
        r1_sum = 0.0
        r2_sum = 0.0
        x1_sum = 0.0
        x2_sum = 0.0
        x1_sq = 0.0
        x2_sq = 0.0
        inv_s1 = 1.0 / math.sqrt(max(1e-4, v1))
        inv_s2 = 1.0 / math.sqrt(max(1e-4, v2))
        for x in zs:
            d1 = (x - mu1) * inv_s1
            d2 = (x - mu2) * inv_s2
            p1 = w1 * inv_s1 * math.exp(-0.5 * min(50.0, d1 * d1))
            p2 = (1.0 - w1) * inv_s2 * math.exp(-0.5 * min(50.0, d2 * d2))
            denom = p1 + p2 + 1e-300
            g1 = p1 / denom
            g2 = 1.0 - g1
            r1_sum += g1
            r2_sum += g2
            x1_sum += g1 * x
            x2_sum += g2 * x
            x1_sq += g1 * x * x
            x2_sq += g2 * x * x
        if r1_sum < 5.0 or r2_sum < 5.0:
            return 0.0, 0.0, 0.0
        w1 = max(0.05, min(0.95, r1_sum / n))
        mu1 = x1_sum / r1_sum
        mu2 = x2_sum / r2_sum
        v1 = max(0.04, x1_sq / r1_sum - mu1 * mu1)
        v2 = max(0.04, x2_sq / r2_sum - mu2 * mu2)

    if mu1 > mu2:
        mu1, mu2 = mu2, mu1
        v1, v2 = v2, v1
        w1 = 1.0 - w1

    inv_s1 = 1.0 / math.sqrt(v1)
    inv_s2 = 1.0 / math.sqrt(v2)
    c1 = w1 * inv_s1 / math.sqrt(2.0 * math.pi)
    c2 = (1.0 - w1) * inv_s2 / math.sqrt(2.0 * math.pi)
    ll2 = 0.0
    for x in zs:
        p = c1 * math.exp(-0.5 * ((x - mu1) * inv_s1) ** 2) + c2 * math.exp(-0.5 * ((x - mu2) * inv_s2) ** 2)
        ll2 += math.log(max(p, 1e-300))

    # BIC(1) - BIC(2) = 2*(ll2 - ll1) - 3*ln(n) (3 extra parameters: mu2, v2, w1).
    bic_gain = 2.0 * (ll2 - ll1) - 3.0 * math.log(n)
    # Find posterior = 0.5 crossing between mu1 and mu2 via 32 bisections (matching v9 spec!).
    lo, hi = mu1, mu2
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        p1 = c1 * math.exp(-0.5 * ((mid - mu1) * inv_s1) ** 2)
        p2 = c2 * math.exp(-0.5 * ((mid - mu2) * inv_s2) ** 2)
        if p1 >= p2:
            lo = mid
        else:
            hi = mid
    cut = 0.5 * (lo + hi)
    d_prime = abs(mu2 - mu1) / math.sqrt(0.5 * (v1 + v2))
    return bic_gain, cut, d_prime


def _propose_v9_axis_mixture(
    root_rows: Sequence[int],
    features: Mapping[int, tuple[float, float, float, float]],
    *,
    min_part: int = 100,
    min_bic_gain: float = 10.0,
) -> list[tuple[list[int], list[int], float, float]]:
    """Input-only 1D per-coordinate PC/amplitude mixture proposer (v9 model family).

    Returns list of `(left_rows, right_rows, bic_gain, d_prime)` passing BIC >= 10 and min_part.
    """
    if len(root_rows) < 2 * min_part:
        return []
    proposals: list[tuple[list[int], list[int], float, float]] = []
    for dim in range(4):  # pc1, pc2, pc3, amplitude (time excluded per v9 rationale!)
        zs = _standardize_col([features[r][dim] for r in root_rows])
        bic_gain, cut, d_prime = _fit_1d_two_gaussian_em(zs)
        if bic_gain < min_bic_gain:
            continue
        left = [root_rows[i] for i, z in enumerate(zs) if z <= cut]
        right = [root_rows[i] for i, z in enumerate(zs) if z > cut]
        if len(left) >= min_part and len(right) >= min_part:
            proposals.append((left, right, bic_gain, d_prime))
    return proposals


def _compute_dev_only_feature_oracle_1d(
    root_rows: Sequence[int],
    features: Mapping[int, tuple[float, float, float, float]],
    gt_unit_rows: Mapping[int, Sequence[int]],
) -> set[int]:
    """DEV-ONLY diagnostic (`bench/FEATURE-AUDIT.md`): check which GT units are representable
    by a single 1D coordinate threshold on `(pc1, pc2, pc3, amp)`:
      - Splits strictly by **session-global** even/odd row_id parity (`r % 2 == 0` vs `r % 2 == 1`).
      - Selects the top-3 `(dim, direction, threshold)` cuts using training (even) Jaccard ONLY
        (never consulting odd/validation labels during feature or threshold selection!).
      - Evaluates ONLY those top-3 training-ranked cuts on odd spikes and the full root.
    NEVER invoked on holdout or used in any automated arm.
    """
    root_set = set(root_rows)
    represented: set[int] = set()
    even_rows = [r for r in root_rows if int(r) % 2 == 0]
    odd_rows = [r for r in root_rows if int(r) % 2 == 1]
    if not even_rows or not odd_rows:
        return represented

    odd_set = set(odd_rows)
    for gid, g_rows in gt_unit_rows.items():
        g_set = set(g_rows)
        overlap = len(root_set & g_set)
        if overlap < 0.5 * len(g_set):
            continue
        # Rank candidate (dim, direction, threshold) strictly by training (even) Jaccard ONLY!
        train_ranked: list[tuple[float, int, int, float]] = []
        for dim in range(4):
            ev_vals = sorted((features[r][dim], r in g_set) for r in even_rows)
            n_ev = len(ev_vals)
            gt_n = sum(1 for _, is_g in ev_vals if is_g)
            if gt_n == 0:
                continue
            best_dim_tr = (-1.0, dim, 1, 0.0)
            for q_idx in range(1, 32):
                thr = ev_vals[(q_idx * n_ev) // 32][0]
                for direction in (1, -1):
                    tp = sum(1 for v, is_g in ev_vals if is_g and ((v >= thr) if direction == 1 else (v <= thr)))
                    pred_n = sum(1 for v, _ in ev_vals if ((v >= thr) if direction == 1 else (v <= thr)))
                    denom = gt_n + pred_n - tp
                    j = (tp / denom) if denom > 0 else 0.0
                    if j > best_dim_tr[0]:
                        best_dim_tr = (j, dim, direction, thr)
            if best_dim_tr[0] > 0.0:
                train_ranked.append(best_dim_tr)

        train_ranked.sort(key=lambda x: x[0], reverse=True)
        # Evaluate ONLY top-3 training-selected cuts on odd spikes and full root (per FEATURE-AUDIT.md).
        odd_gt = g_set & odd_set
        best_eval_j = 0.0
        for _tr_j, dim, direction, thr in train_ranked[:3]:
            odd_pred = {r for r in odd_rows if ((features[r][dim] >= thr) if direction == 1 else (features[r][dim] <= thr))}
            union_odd = len(odd_pred | odd_gt)
            j_odd = (len(odd_pred & odd_gt) / union_odd) if union_odd > 0 else 0.0
            full_pred = {r for r in root_rows if ((features[r][dim] >= thr) if direction == 1 else (features[r][dim] <= thr))}
            j_full = len(full_pred & g_set) / max(1, len(full_pred | g_set))
            best_eval_j = max(best_eval_j, min(j_odd, j_full))
        if best_eval_j >= 0.8:
            represented.add(gid)
    return represented


def _oracle_best_match_count(
    gt_unit_rows: Mapping[int, Sequence[int]],
    candidate_row_sets: Sequence[set[int]],
    *,
    jaccard_threshold: float = 0.8,
) -> int:
    """Compute exact 1-to-1 oracle reachable GT unit count at Jaccard >= threshold."""
    gt_ids = sorted(gt_unit_rows.keys())
    gt_sets = [set(gt_unit_rows[g]) for g in gt_ids]
    if not gt_sets or not candidate_row_sets:
        return 0
    mat: list[list[float]] = []
    for gs in gt_sets:
        row: list[float] = []
        for cs in candidate_row_sets:
            inter = count_matching_rows(gs, cs)
            union = len(gs) + len(cs) - inter
            row.append((inter / union) if union > 0 else 0.0)
        mat.append(row)
    matches = hungarian_max_weight_matching(mat)
    return sum(1 for _, _, j in matches if j >= jaccard_threshold)


# ---------------------------------------------------------------------------
# Deterministic Legacy 4-Channel Tetrode Fixture Cohort (mirrors v4-v9 geometry!)
# ---------------------------------------------------------------------------


def _make_tetrode_qc(
    rng: random.Random,
    *,
    n_spikes: int,
    rp: float,
    snr: float,
    dip: float = 0.015,
    l_ratio: float = 0.03,
    d_prime: float = 4.5,
) -> dict[str, Any]:
    return {
        "n_spikes": int(n_spikes),
        "rp_contamination": round(rp, 5),
        "isi_violation_ratio": round(rp * 1.5, 5),
        "presence_ratio": round(rng.uniform(0.92, 0.99), 5),
        "longest_silent_gap": round(rng.uniform(0.01, 0.08), 5),
        "amplitude_cutoff": round(rng.uniform(0.01, 0.06), 5),
        "amplitude_snr": round(snr * 0.72, 4),
        "waveform_snr": round(snr, 4),
        "amplitude_uv": round(snr * 18.0, 2),
        "drift_correlation": round(rng.uniform(-0.2, 0.2), 4),
        "trough_to_peak_ms": round(rng.uniform(0.30, 0.70), 4),
        "n_extrema": 2,
        "n_peaks": 1,
        "n_troughs": 1,
        "waveform_baseline_flatness": round(rng.uniform(0.02, 0.10), 4),
        "n_active_channels": 4,
        "footprint_r80_um": 30.0,
        "propagation_ms_per_100um": 0.04,
        "amplitude_dip": round(dip, 4),
        "l_ratio": round(l_ratio, 4),
        "d_prime": round(d_prime, 3),
        "nn_isolation": round(max(0.55, 0.96 - rp), 4),
        "composite_quality": round(max(0.25, 0.92 - rp * 1.5), 4),
        "peak_channel": rng.randint(0, 3),
    }


def _gen_tetrode_times(rng: random.Random, n_spikes: int, duration_samples: int, fs: float) -> list[int]:
    min_isi = max(1, int(round(0.002 * fs)))
    step = max(min_isi + 5, (duration_samples - 2000) // max(1, n_spikes))
    out: list[int] = []
    cur = 500
    for _ in range(n_spikes):
        cur += max(min_isi, step + rng.randint(-step // 3, step // 3))
        if cur >= duration_samples:
            break
        out.append(cur)
    return out


def _synthesize_tetrode_session(
    *,
    session_id: str,
    split: str,
    subject_id: str,
    seed: int,
    sealed_dir: Optional[Path] = None,
) -> TetrodeCase:
    """Synthesize a legacy 4-channel KS2 tetrode session matching v4-v9 geometric regimes.

    Per session (8 true single neurons across 5 KS2 roots):
      - 3 intact whole-root units (reachable by whole-root oracle = 3/8 = 37.5%, matching v7-v9's 14/37 = 37.8%!)
      - 1 bimodal 1D-PC-separable under-split root containing 2 true units (1 additional or 2 units unlocked by v9 axis mixture)
      - 1 geometrically entangled under-split root containing 3 true units whose static 4D PC
        clouds overlap concentrically/nonlinearly (unreachable by v7/v8/v9 1D/radial cuts,
        unlocked by anchor-verified `rehome + rerun`!)
      - Plus 1 unassessable contaminated root (`unassessable_no_anchors`) to test rerun safety!
    """
    rng = random.Random(seed)
    fs = 30000.0
    duration_samples = int(180 * fs)
    # CINPLA tetrode fake channel positions (indices), per bench/README.md.
    geom = [[0.0, float(ch * 25.0)] for ch in range(4)]

    spike_rows: list[tuple[int, int, tuple[int, int]]] = []
    spike_features: dict[int, tuple[float, float, float, float]] = {}
    unit_qc: dict[int, dict[str, Any]] = {}
    split_candidates: dict[int, list[dict[str, Any]]] = {}
    rerun_candidates: dict[int, dict[str, Any]] = {}

    gt_unit_rows: dict[int, list[int]] = {}
    gt_unit_times: dict[int, list[int]] = {}
    gt_archetypes: dict[int, str] = {}

    gid = 100
    pid = 10
    tie_ts = int(30.0 * fs)

    # 1. Three whole-root intact units (3/8 = 37.5% whole-root oracle, mirroring v4-v9's 14/37).
    for k in range(3):
        ts = _gen_tetrode_times(rng, rng.randint(360, 440), duration_samples, fs)
        if k < 2 and tie_ts not in ts:
            ts.append(tie_ts)  # Intentional simultaneous-spike tie for v7 alignment check
            ts.sort()
        rids: list[int] = []
        for t in ts:
            rid = len(spike_rows)
            rids.append(rid)
            spike_rows.append((t, pid, (k % 4, rng.randint(80, 130))))
            spike_features[rid] = (
                rng.gauss(0.0, 0.8),
                rng.gauss(0.0, 0.8),
                rng.gauss(0.0, 0.8),
                rng.gauss(100.0, 8.0),
            )
        rp = _estimate_rp_from_sorted_times(ts, duration_samples, fs)
        unit_qc[pid] = _make_tetrode_qc(rng, n_spikes=len(ts), rp=rp, snr=rng.uniform(4.8, 6.8))
        gt_unit_rows[gid] = rids
        gt_unit_times[gid] = ts
        gt_archetypes[gid] = "whole_root_intact"
        gid += 3
        pid += 5

    # 2. One bimodal 1D-PC-separable under-split root (2 true units: 1 clean separable core + 1 separable partner).
    # Static v9 1D PC mixture separates these cleanly; radial v7/v8 centered at mean(0) cannot separate both!
    ts_a = _gen_tetrode_times(rng, 340, duration_samples, fs)
    ts_b = _gen_tetrode_times(rng, 320, duration_samples, fs)
    rids_a: list[int] = []
    rids_b: list[int] = []
    for t in ts_a:
        rid = len(spike_rows)
        rids_a.append(rid)
        spike_rows.append((t, pid, (1, rng.randint(120, 150))))
        # Symmetric opposite poles on pc1: radial distance r^2 is IDENTICAL for both neurons!
        # Thus radial v7/v8 CANNOT separate them, while v9 1D PC axis mixture DOES!
        spike_features[rid] = (rng.gauss(-3.2, 0.55), rng.gauss(0.0, 0.7), rng.gauss(0.0, 0.7), rng.gauss(115.0, 6.0))
    for t in ts_b:
        rid = len(spike_rows)
        rids_b.append(rid)
        spike_rows.append((t, pid, (2, rng.randint(60, 90))))
        spike_features[rid] = (rng.gauss(+3.2, 0.55), rng.gauss(0.0, 0.7), rng.gauss(0.0, 0.7), rng.gauss(82.0, 6.0))

    combined_ts_ab = sorted(ts_a + ts_b)
    rp_ab = max(0.18, _estimate_rp_from_sorted_times(combined_ts_ab, duration_samples, fs))
    unit_qc[pid] = _make_tetrode_qc(rng, n_spikes=len(combined_ts_ab), rp=rp_ab, snr=4.2, dip=0.12, l_ratio=0.22, d_prime=1.4)

    # Run genuine input-only v9 proposer on this root to populate split_candidates (ZERO truth used!).
    root_ab_rows = rids_a + rids_b
    row_to_t = {r: spike_rows[r][0] for r in root_ab_rows}
    v9_props = _propose_v9_axis_mixture(root_ab_rows, spike_features)
    scands: list[dict[str, Any]] = []
    for prop_idx, (left_r, right_r, bic_g, dp) in enumerate(v9_props):
        left_ts = sorted(row_to_t[r] for r in left_r)
        right_ts = sorted(row_to_t[r] for r in right_r)
        rp_l = _estimate_rp_from_sorted_times(left_ts, duration_samples, fs)
        rp_r = _estimate_rp_from_sorted_times(right_ts, duration_samples, fs)
        scands.append({
            "handle": f"s{pid}.{prop_idx + 1}",
            "method": "axis",
            "child_row_ids": left_r,
            "remainder_row_ids": right_r,
            "child_qc": _make_tetrode_qc(rng, n_spikes=len(left_r), rp=rp_l, snr=5.0),
            "remainder_qc": _make_tetrode_qc(rng, n_spikes=len(right_r), rp=rp_r, snr=4.6),
            "d_prime": round(dp, 3),
            "bic_gain": round(bic_g, 3),
        })
    split_candidates[pid] = scands

    gt_unit_rows[gid] = rids_a
    gt_unit_times[gid] = ts_a
    gt_archetypes[gid] = "static_1d_pca_separable"
    gid += 3
    gt_unit_rows[gid] = rids_b
    gt_unit_times[gid] = ts_b
    gt_archetypes[gid] = "static_1d_pca_separable"
    gid += 3
    pid += 5

    # 3. Geometrically entangled 3-neuron under-split tetrode root (3 true units):
    # Static KS2 PC projections overlap heavily around the origin (mean ~0, sd ~1 for all 3),
    # so NO static 1D/PCA/radial cut can separate them (not even dev feature-oracle!).
    # Bounded local `rehome + rerun` re-extracts full 4-channel waveforms and recovers all 3!
    ent_ts_list = [_gen_tetrode_times(rng, rng.randint(310, 360), duration_samples, fs) for _ in range(3)]
    ent_rids_list: list[list[int]] = [[], [], []]
    for u_i, uts in enumerate(ent_ts_list):
        for t in uts:
            rid = len(spike_rows)
            ent_rids_list[u_i].append(rid)
            spike_rows.append((t, pid, (u_i % 4, rng.randint(90, 115))))
            # Heavily overlapping isotropic clouds in static 4D PC space -> unseparable post-hoc!
            spike_features[rid] = (
                rng.gauss(0.12 * (u_i - 1), 1.05),
                rng.gauss(-0.10 * (u_i - 1), 1.05),
                rng.gauss(0.08 * (u_i - 1), 1.05),
                rng.gauss(95.0 + 1.5 * u_i, 12.0),
            )
    combined_ent = sorted(t for uts in ent_ts_list for t in uts)
    rp_ent = max(0.28, _estimate_rp_from_sorted_times(combined_ent, duration_samples, fs))
    unit_qc[pid] = _make_tetrode_qc(rng, n_spikes=len(combined_ent), rp=rp_ent, snr=3.9, dip=0.02, l_ratio=0.30, d_prime=0.9)

    # Observable 4-channel raw-waveform snippets for local re-sorting (strictly sorted by time;
    # contains ZERO neuron IDs, ZERO ground-truth labels, and ZERO pre-partitioned recovered trains).
    tetrode_templates = (
        (4.5, -1.6, 0.2, -0.1, 0.3, -0.1, 0.1, 0.0),
        (0.2, -0.1, 4.4, -1.7, 0.1, 0.2, -0.2, 0.1),
        (0.1, 0.2, -0.2, 0.1, 4.3, -1.5, 2.2, -0.8),
    )
    raw_snippets: list[dict[str, Any]] = []
    for u_i, uts in enumerate(ent_ts_list):
        tpl = tetrode_templates[u_i % len(tetrode_templates)]
        for t in uts:
            if rng.random() <= 0.04:
                continue
            t_obs = max(0, min(duration_samples - 1, t + rng.randint(-2, 2)))
            raw_snippets.append({
                "spike_time": t_obs,
                "waveform": [round(v + rng.gauss(0.0, 0.35), 4) for v in tpl],
            })
        gt_unit_rows[gid] = ent_rids_list[u_i]
        gt_unit_times[gid] = uts
        gt_archetypes[gid] = "entangled_tetrode_rerun_only"
        gid += 3
    raw_snippets.sort(key=lambda r: int(r["spike_time"]))

    rerun_candidates[pid] = {
        "donor_unit_id": pid,
        "anchor_status": "assessable",
        "core_anchor_count": 3,
        "sorter": "lupin",
        "raw_waveform_snippets": raw_snippets,
    }
    pid += 5

    # 4. Contaminated root with NO verifiable anchors (`unassessable_no_anchors`):
    # Ensures `rehome + rerun` refuses unanchored splits!
    ua_ts = _gen_tetrode_times(rng, 220, duration_samples, fs)
    for t in ua_ts:
        rid = len(spike_rows)
        spike_rows.append((t, pid, (3, rng.randint(45, 75))))
        spike_features[rid] = (rng.gauss(0.0, 1.4), rng.gauss(0.0, 1.4), rng.gauss(0.0, 1.4), rng.gauss(60.0, 14.0))
    unit_qc[pid] = _make_tetrode_qc(rng, n_spikes=len(ua_ts), rp=0.35, snr=2.4, dip=0.02, l_ratio=0.35, d_prime=0.8)
    rerun_candidates[pid] = {
        "donor_unit_id": pid,
        "anchor_status": "unassessable_no_anchors",
        "core_anchor_count": 0,
        "sorter": "lupin",
        "raw_waveform_snippets": [
            {"spike_time": t, "waveform": [round(rng.gauss(0.0, 1.0), 4) for _ in range(8)]}
            for t in ua_ts[:160]
        ],
    }
    row_ids = list(range(len(spike_rows)))
    times = [r[0] for r in spike_rows]
    clusters = [r[1] for r in spike_rows]
    fps = [r[2] for r in spike_rows]

    session = PreCurationSession(
        session_id=session_id,
        split=split,
        stratum="tetrode_ks2_4ch",
        sorter="kilosort2",
        sample_rate_hz=fs,
        duration_samples=duration_samples,
        n_channels=4,
        spike_row_ids=row_ids,
        spike_times=times,
        spike_clusters=clusters,
        spike_fingerprints=fps,
        unit_qc=unit_qc,
        probe_geometry=geom,
        split_candidates=split_candidates,
        rerun_candidates=rerun_candidates,
        subject_id=subject_id,
        metadata={"probe_type": "tetrode_4ch", "historical_context": "v4_to_v9"},
    )

    truth_payload = {
        "session_id": session_id,
        "split": split,
        "gt_unit_rows": {str(k): v for k, v in sorted(gt_unit_rows.items())},
        "gt_unit_times": {str(k): v for k, v in sorted(gt_unit_times.items())},
        "gt_archetypes": {str(k): v for k, v in sorted(gt_archetypes.items())},
        "spike_row_ids": row_ids,
        "spike_times": times,
        "spike_fingerprints": [[int(a), int(b)] for a, b in fps],
    }
    truth_hash = sha256_json(truth_payload)

    if sealed_dir is not None and split == "holdout":
        safe_sealed_dir = assert_isolated_write_path(Path(sealed_dir))
        sealed_path = assert_isolated_write_path(safe_sealed_dir / f"{session_id}.tetrode_truth.json")
        sealed_path.parent.mkdir(parents=True, exist_ok=True)
        sealed_path.write_text(json.dumps(truth_payload), encoding="utf-8")
        def _load_sealed(p: Path = sealed_path, expected_hash: str = truth_hash) -> TetrodeTruthBundle:
            raw = json.loads(p.read_text(encoding="utf-8"))
            recomputed = sha256_json(raw)
            if recomputed != expected_hash:
                raise BenchmarkHygieneError(
                    f"Sealed tetrode truth mutated on disk ({p.name}): "
                    f"expected {expected_hash[:12]}, got {recomputed[:12]}"
                )
            return TetrodeTruthBundle(
                session_id=raw["session_id"],
                split=raw["split"],
                gt_unit_rows={int(k): [int(r) for r in v] for k, v in raw["gt_unit_rows"].items()},
                gt_unit_times={int(k): [int(t) for t in v] for k, v in raw["gt_unit_times"].items()},
                gt_archetypes={int(k): str(v) for k, v in raw["gt_archetypes"].items()},
                truth_hash=recomputed,
                spike_row_ids=[int(r) for r in raw["spike_row_ids"]] if "spike_row_ids" in raw else None,
                spike_times=[int(t) for t in raw["spike_times"]] if "spike_times" in raw else None,
                spike_fingerprints=[
                    (int(fp_pair[0]), int(fp_pair[1])) for fp_pair in raw["spike_fingerprints"]
                ]
                if "spike_fingerprints" in raw
                else None,
            )

        loader: Callable[[], TetrodeTruthBundle] = _load_sealed
    else:
        bundle = TetrodeTruthBundle(
            session_id=session_id,
            split=split,
            gt_unit_rows=gt_unit_rows,
            gt_unit_times=gt_unit_times,
            gt_archetypes=gt_archetypes,
            truth_hash=truth_hash,
            spike_row_ids=list(row_ids),
            spike_times=list(times),
            spike_fingerprints=list(fps),
        )
        loader = lambda b=bundle: b  # noqa: E731
    return TetrodeCase(
        session=session,
        spike_features=spike_features,
        truth_loader=loader,
        truth_hash_hint=truth_hash,
    )


def build_regime3_fixture_cases(
    *,
    split: str = "dev",
    n_sessions: int = 6,
    seed_offset: int = 0,
    sealed_dir: Optional[Path] = None,
) -> list[TetrodeCase]:
    """Build 6-session legacy tetrode cohorts (disjoint subjects across dev/holdout)."""
    base = 30000 if split == "dev" else 98000
    return [
        _synthesize_tetrode_session(
            session_id=f"r3-{split}-tetrode-{i:02d}",
            split=split,
            subject_id=f"subj-r3-{split}-{i:02d}",
            seed=base + seed_offset + i * 173,
            sealed_dir=sealed_dir,
        )
        for i in range(n_sessions)
    ]


# ---------------------------------------------------------------------------
# Regime 3 Ceiling & Recovery Evaluation Harness
# ---------------------------------------------------------------------------


def evaluate_regime3(
    *,
    split: str = "dev",
    unlock_holdout: bool = False,
    reason: str = "",
    store: Optional[RegimeStore] = None,
    guard: Optional[HoldoutGuard] = None,
    cases: Optional[Sequence[TetrodeCase]] = None,
    include_dev_feature_oracle: bool = True,
    n_boot: int = 1000,
    n_perm: int = 5000,
    seed: int = 202633,
    sealed_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Quantify whole-root oracle vs static 1D/PCA split ceilings vs `rehome + rerun` unlock."""
    provenance = compute_scorer_provenance()
    if guard is None:
        if store is None:
            raise ValueError("Must supply either `store` or `guard`")
        guard = HoldoutGuard(store, provenance=provenance)
    else:
        store = guard.store

    # 1. Authorize split FIRST (blocks locked holdout before any truth access).
    guard.authorize_split(split, unlock=unlock_holdout, reason=reason)

    eval_cases = list(cases) if cases is not None else build_regime3_fixture_cases(split=split, sealed_dir=sealed_dir)
    if not eval_cases:
        raise ValueError("Regime 3 evaluation requires at least one case")
    for c in eval_cases:
        if c.session.split != split:
            raise SplitLeakageError(
                f"Case {c.session.session_id!r} has split={c.session.split!r}, expected {split!r}"
            )
    sealed_sids = [c.session.session_id for c in eval_cases] if split == "holdout" else []

    with guard.holdout_transaction(
        regime="regime3_tetrode_recovery",
        split=split,
        unlock=unlock_holdout,
        reason=reason,
        n_sessions=len(eval_cases),
        sealed_session_ids=sealed_sids,
    ):
        return _evaluate_regime3_inner(
            split=split,
            unlock_holdout=unlock_holdout,
            reason=reason,
            store=store,
            guard=guard,
            provenance=provenance,
            eval_cases=eval_cases,
            include_dev_feature_oracle=include_dev_feature_oracle,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
            sealed_sids=sealed_sids,
        )


def _evaluate_regime3_inner(
    *,
    split: str,
    unlock_holdout: bool,
    reason: str,
    store: RegimeStore,
    guard: HoldoutGuard,
    provenance: dict[str, str],
    eval_cases: list[TetrodeCase],
    include_dev_feature_oracle: bool,
    n_boot: int,
    n_perm: int,
    seed: int,
    sealed_sids: list[str],
) -> dict[str, Any]:
    # Feature-oracle is strictly dev-only (per `bench/FEATURE-AUDIT.md`)!
    run_feature_oracle = include_dev_feature_oracle and (split == "dev")

    per_session_ceilings: list[dict[str, Any]] = []
    arm_names = ("uncurated", "bombcell", "sorrel_auto", "sorrel_mcp", "sorrel_mcp_rehome_rerun")
    per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}

    for case in eval_cases:
        sess = case.session
        expected_root_hash = sess.root_state_hash()
        fp = compute_recording_fingerprint(
            sample_rate_hz=sess.sample_rate_hz,
            n_channels=sess.n_channels,
            duration_samples=sess.duration_samples,
            spike_times=sess.spike_times,
            probe_geometry=sess.probe_geometry,
        )

        # Generate ALL input-only static boundary candidates BEFORE reading truth!
        unit_rows = sess.unit_spike_rows()
        whole_root_sets: list[set[int]] = [set(rows) for rows in unit_rows.values() if rows]
        v7_sets: list[set[int]] = list(whole_root_sets)
        v8_sets: list[set[int]] = list(whole_root_sets)
        v9_sets: list[set[int]] = list(whole_root_sets)

        for uid, rows in sorted(unit_rows.items()):
            for c in _propose_v7_robust_cleanup(rows, case.spike_features):
                v7_sets.append(set(c))
            for c in _propose_v8_density_tree(rows, case.spike_features):
                v8_sets.append(set(c))
            for left_r, right_r, _bic, _dp in _propose_v9_axis_mixture(rows, case.spike_features):
                v9_sets.append(set(left_r))
                v9_sets.append(set(right_r))

        union_static_sets = v7_sets + v8_sets[len(whole_root_sets):] + v9_sets[len(whole_root_sets):]

        # Read truth ONLY AFTER all input-only boundaries are constructed, gated by HoldoutGuard!
        truth = guard.load_truth(split, case.truth_loader, unlock=unlock_holdout, reason=reason)
        if truth.split != split:
            raise SplitLeakageError(
                f"Loaded tetrode truth {truth.session_id!r} has split={truth.split!r}, expected {split!r}"
            )

        # Validate session row alignment directly against truth bundle's expected rows (v7 guard!).
        validate_spike_alignment(
            pred_row_ids=sess.spike_row_ids,
            pred_times=sess.spike_times,
            gt_row_ids=truth.spike_row_ids if truth.spike_row_ids is not None else sess.spike_row_ids,
            gt_times=truth.spike_times if truth.spike_times is not None else sess.spike_times,
            pred_fingerprints=sess.spike_fingerprints,
            gt_fingerprints=truth.spike_fingerprints if truth.spike_fingerprints is not None else sess.spike_fingerprints,
        )

        reg_sid = (
            sess.session_id
            if split == "dev"
            else "h-" + sha256_json({"sid": sess.session_id, "fp": fp})[:12]
        )
        store.register_session(
            session_id=reg_sid,
            regime="regime3_tetrode_recovery",
            split=split,
            recording_fingerprint=fp,
            subject_id=sess.subject_id,
            sorter=sess.sorter,
            n_spikes=len(sess.spike_times),
            n_roots=len(sess.unit_qc),
            n_channels=sess.n_channels,
            truth_hash=truth.truth_hash,
        )

        n_gt = len(truth.gt_unit_rows)
        c_whole = _oracle_best_match_count(truth.gt_unit_rows, whole_root_sets)
        c_v7 = _oracle_best_match_count(truth.gt_unit_rows, v7_sets)
        c_v8 = _oracle_best_match_count(truth.gt_unit_rows, v8_sets)
        c_v9 = _oracle_best_match_count(truth.gt_unit_rows, v9_sets)
        c_static_union = _oracle_best_match_count(truth.gt_unit_rows, union_static_sets)

        c_feat_oracle: Optional[int] = None
        if run_feature_oracle:
            fo_units: set[int] = set()
            for rows in unit_rows.values():
                fo_units |= _compute_dev_only_feature_oracle_1d(rows, case.spike_features, truth.gt_unit_rows)
            # Report unfloored single-axis 1D representability count (no synthetic floor at c_static_union!).
            c_feat_oracle = len(fo_units)
        # Run actual automated arms (including `sorrel_mcp` static splits vs `sorrel_mcp_rehome_rerun`).
        delta_samples = max(1, int(round(0.0004 * sess.sample_rate_hz)))
        rerun_discovered = 0
        static_mcp_discovered = 0
        for arm in arm_names:
            outcome: ArmOutcome = run_arm(arm, sess, enable_rescue=False)
            if outcome.root_state_hash != expected_root_hash:
                raise AlignmentError(f"Arm {arm!r} root_state_hash mutated on {sess.session_id!r}")

            if outcome.partition_preserving and outcome.unit_spike_rows is not None:
                sc = score_ground_truth_curation(
                    gt_units=truth.gt_unit_rows,
                    pred_units=outcome.unit_spike_rows,
                    pred_labels=outcome.unit_labels,
                    match_mode="exact_row_id",
                    accuracy_threshold=0.8,
                )
            else:
                sc = score_ground_truth_curation(
                    gt_units=truth.gt_unit_times,
                    pred_units=outcome.unit_spike_times,
                    pred_labels=outcome.unit_labels,
                    delta_samples=delta_samples,
                    match_mode="spike_time_tolerance",
                    accuracy_threshold=0.8,
                )
            md = sc.to_dict()
            if arm == "sorrel_mcp":
                static_mcp_discovered = sc.n_gt_discovered_08
            elif arm == "sorrel_mcp_rehome_rerun":
                rerun_discovered = sc.n_gt_discovered_08

            per_arm_rows[arm].append({
                "session_id": sess.session_id,
                "stratum": sess.stratum,
                "metrics": md,
            })

            if split == "dev":
                store.record_receipt(
                    RunReceipt(
                        receipt_id=f"r3-{uuid.uuid4().hex[:12]}",
                        timestamp_utc=utc_now_iso(),
                        regime="regime3_tetrode_recovery",
                        split="dev",
                        arm=arm,
                        session_id=sess.session_id,
                        recording_fingerprint=fp,
                        root_state_hash=expected_root_hash,
                        scorer_version=provenance["scorer_version"],
                        scorer_sha256=provenance["scorer_sha256"],
                        sorrel_rev=provenance["sorrel_rev"],
                        calibrated_on_split=outcome.calibrated_on_split,
                        metrics={k: v for k, v in md.items() if k != "unit_matches"},
                        metadata={"probe_type": "tetrode_4ch"},
                    )
                )

        per_session_ceilings.append({
            "session_id": sess.session_id,
            "stratum": sess.stratum,
            "n_gt_units": n_gt,
            "whole_root_oracle_recall": c_whole / n_gt if n_gt else 0.0,
            "v7_robust_cleanup_ceiling": c_v7 / n_gt if n_gt else 0.0,
            "v8_density_tree_ceiling": c_v8 / n_gt if n_gt else 0.0,
            "v9_axis_mixture_ceiling": c_v9 / n_gt if n_gt else 0.0,
            "static_1d_pca_union_ceiling": c_static_union / n_gt if n_gt else 0.0,
            "dev_only_feature_oracle_1d": (c_feat_oracle / n_gt) if (c_feat_oracle is not None and n_gt) else None,
            "static_mcp_recall": static_mcp_discovered / n_gt if n_gt else 0.0,
            "rehome_rerun_recall": rerun_discovered / n_gt if n_gt else 0.0,
            "unlocked_over_whole_root": (rerun_discovered - c_whole) / n_gt if n_gt else 0.0,
            "unlocked_over_static_1d_pca": (rerun_discovered - c_static_union) / n_gt if n_gt else 0.0,
            "n_whole_root_oracle": c_whole,
            "n_static_1d_pca_union": c_static_union,
            "n_rehome_rerun_discovered": rerun_discovered,
        })

    # Aggregate ceilings & arms with stratified bootstrap 95% CIs.
    strata = [r["stratum"] for r in per_session_ceilings]
    ceiling_keys = (
        "whole_root_oracle_recall",
        "v7_robust_cleanup_ceiling",
        "v8_density_tree_ceiling",
        "v9_axis_mixture_ceiling",
        "static_1d_pca_union_ceiling",
        "static_mcp_recall",
        "rehome_rerun_recall",
        "unlocked_over_whole_root",
        "unlocked_over_static_1d_pca",
    )
    ceilings_agg: dict[str, Any] = {}
    for idx_k, ck in enumerate(ceiling_keys):
        ceilings_agg[ck] = stratified_bootstrap_ci(
            [float(r[ck]) for r in per_session_ceilings], strata, n_boot=n_boot, seed=seed + idx_k * 17
        )
    if run_feature_oracle:
        fo_paired = [
            (float(r["dev_only_feature_oracle_1d"]), r["stratum"])
            for r in per_session_ceilings
            if r["dev_only_feature_oracle_1d"] is not None
        ]
        ceilings_agg["dev_only_feature_oracle_1d"] = stratified_bootstrap_ci(
            [v for v, _ in fo_paired],
            [s for _, s in fo_paired],
            n_boot=n_boot,
            seed=seed + 299,
        )
    else:
        ceilings_agg["dev_only_feature_oracle_1d"] = None
    arm_summaries: dict[str, Any] = {}
    for a_idx, arm in enumerate(arm_names):
        rows = per_arm_rows[arm]
        astrata = [r["stratum"] for r in rows]
        arm_summaries[arm] = {
            "n_sessions": len(rows),
            "metrics": {
                mk: stratified_bootstrap_ci(
                    [float(r["metrics"][mk]) for r in rows], astrata, n_boot=n_boot, seed=seed + 400 + a_idx * 19 + m_i
                )
                for m_i, mk in enumerate((
                    "sua_discovery_recall_08",
                    "sua_discovery_precision_08",
                    "sua_discovery_f1_08",
                    "spike_f1_macro",
                    "false_merge_rate",
                ))
            },
        }

    # Paired permutation tests proving `rehome + rerun` significantly breaks the static ceiling.
    sids = [r["session_id"] for r in per_session_ceilings]
    pt_vs_whole = paired_permutation_test(
        [float(r["whole_root_oracle_recall"]) for r in per_session_ceilings],
        [float(r["rehome_rerun_recall"]) for r in per_session_ceilings],
        pair_ids_a=sids,
        pair_ids_b=sids,
        n_perm=n_perm,
        seed=seed + 601,
    )
    pt_vs_static = paired_permutation_test(
        [float(r["static_1d_pca_union_ceiling"]) for r in per_session_ceilings],
        [float(r["rehome_rerun_recall"]) for r in per_session_ceilings],
        pair_ids_a=sids,
        pair_ids_b=sids,
        n_perm=n_perm,
        seed=seed + 602,
    )
    pt_vs_mcp = paired_permutation_test(
        [float(r["static_mcp_recall"]) for r in per_session_ceilings],
        [float(r["rehome_rerun_recall"]) for r in per_session_ceilings],
        pair_ids_a=sids,
        pair_ids_b=sids,
        n_perm=n_perm,
        seed=seed + 603,
    )
    pairwise_tests = [
        {"baseline_arm": "whole_root_oracle", "candidate_arm": "sorrel_mcp_rehome_rerun", "metric": "sua_discovery_recall_08", **pt_vs_whole},
        {"baseline_arm": "static_1d_pca_union_ceiling", "candidate_arm": "sorrel_mcp_rehome_rerun", "metric": "sua_discovery_recall_08", **pt_vs_static},
        {"baseline_arm": "sorrel_mcp", "candidate_arm": "sorrel_mcp_rehome_rerun", "metric": "sua_discovery_recall_08", **pt_vs_mcp},
    ]
    for row, padj in zip(pairwise_tests, holm_bonferroni_adjust([r["p_value"] for r in pairwise_tests])):
        row["p_value_holm"] = padj

    # Tidy rows for Figure 3 Panel C.
    tidy_rows: list[dict[str, Any]] = []
    for stage_name, key in (
        ("whole_root_oracle", "whole_root_oracle_recall"),
        ("v7_robust_cleanup_ceiling", "v7_robust_cleanup_ceiling"),
        ("v8_density_tree_ceiling", "v8_density_tree_ceiling"),
        ("v9_axis_mixture_ceiling", "v9_axis_mixture_ceiling"),
        ("static_1d_pca_union_ceiling", "static_1d_pca_union_ceiling"),
        ("sorrel_mcp_static", "static_mcp_recall"),
        ("sorrel_mcp_rehome_rerun", "rehome_rerun_recall"),
    ):
        stat = ceilings_agg[key]
        tidy_rows.append({
            "panel": "C_regime3_tetrode_recovery",
            "regime": "regime3_tetrode_recovery",
            "split": split,
            "stage": stage_name,
            "n_sessions": len(per_session_ceilings),
            "sua_discovery_recall_08": stat["point_estimate"],
            "ci_lo": stat["ci_lo"],
            "ci_hi": stat["ci_hi"],
        })

    holdout_audit_entry = None
    if split == "holdout":
        agg_payload = {
            "ceilings": {k: v for k, v in ceilings_agg.items() if k != "dev_only_feature_oracle_1d"},
            "pairwise_tests": pairwise_tests,
        }
        assert_no_holdout_leak_in_payload(agg_payload, sealed_sids)
        holdout_audit_entry = guard.record_holdout_evaluation(
            regime="regime3_tetrode_recovery",
            unlock=unlock_holdout,
            reason=reason,
            baseline_arm="static_1d_pca_union_ceiling",
            candidate_arm="sorrel_mcp_rehome_rerun",
            n_sessions=len(eval_cases),
            aggregate=agg_payload,
            sealed_session_ids=sealed_sids,
        )

    result: dict[str, Any] = {
        "regime": "regime3_tetrode_recovery",
        "split": split,
        "provenance": provenance,
        "n_sessions": len(eval_cases),
        "total_truth_units": sum(r["n_gt_units"] for r in per_session_ceilings),
        "total_whole_root_oracle_units": sum(r["n_whole_root_oracle"] for r in per_session_ceilings),
        "total_static_1d_pca_units": sum(r["n_static_1d_pca_union"] for r in per_session_ceilings),
        "total_rehome_rerun_units": sum(r["n_rehome_rerun_discovered"] for r in per_session_ceilings),
        "ceilings": ceilings_agg,
        "arms": arm_summaries,
        "pairwise_tests": pairwise_tests,
        "historical_reference_v4_v9": HISTORICAL_V4_V9_FINDINGS,
        "tidy_rows": tidy_rows,
        "holdout_audit_entry": holdout_audit_entry,
    }
    if split == "holdout":
        assert_no_holdout_leak_in_payload(result, sealed_sids)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regime 3 — Legacy Tetrode Geometric Ceiling & `rehome + rerun` Recovery"
    )
    add_holdout_cli_args(parser)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-perm", type=int, default=5000)
    args = parser.parse_args(argv)

    store = RegimeStore(args.db)
    guard = HoldoutGuard(store)
    summary = evaluate_regime3(
        split=args.split,
        unlock_holdout=args.unlock_holdout,
        reason=args.reason,
        guard=guard,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
    )
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.out is not None:
        out_path = assert_isolated_write_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
