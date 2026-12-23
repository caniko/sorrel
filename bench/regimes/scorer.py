"""Unified scorer, strict alignment/bijection assertions, and statistical test engine.

Prevents v7-class simultaneous-spike index misalignment bugs and sparse `si_unit_id`
indexing errors, computes exact spike-level and unit-level curation metrics across all
three regimes, and provides statistically rigorous stratified bootstrap 95% CIs and
exact/Monte-Carlo paired permutation tests with Holm-Bonferroni correction.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

CANONICAL_LABELS = ("good", "mua", "noise")


class AlignmentError(ValueError):
    """Raised on spike row-alignment, simultaneous-spike permutation, or unit-ID bijection errors."""


class StatisticalValidityError(ValueError):
    """Raised when statistical test preconditions (pairing, ID alignment, domain) are violated."""


# ---------------------------------------------------------------------------
# Strict Row-Alignment & Unit-ID Bijection Verification (v7 bug guard)
# ---------------------------------------------------------------------------


def validate_spike_alignment(
    *,
    pred_row_ids: Sequence[int],
    pred_times: Sequence[int],
    gt_row_ids: Sequence[int],
    gt_times: Sequence[int],
    pred_fingerprints: Optional[Sequence[Any]] = None,
    gt_fingerprints: Optional[Sequence[Any]] = None,
) -> dict[int, int]:
    """Validate exact row-ID permutation bijection and simultaneous-spike correspondence.

    Detects v7-class bugs where sorting spikes by timestamp alone permutes simultaneous
    spikes (ties at equal `sample_index`), or where rows are dropped/duplicated.

    Returns a mapping `row_id -> pred_index` aligning every ground-truth row to its exact
    predicted index. Raises `AlignmentError` on any violation.
    """
    n_pred = len(pred_row_ids)
    n_gt = len(gt_row_ids)
    if n_pred != len(pred_times):
        raise AlignmentError(
            f"Predicted row_ids/times length mismatch: {n_pred} != {len(pred_times)}"
        )
    if n_gt != len(gt_times):
        raise AlignmentError(
            f"Ground-truth row_ids/times length mismatch: {n_gt} != {len(gt_times)}"
        )
    if n_pred != n_gt:
        raise AlignmentError(
            f"Spike count mismatch between predicted ({n_pred}) and ground truth ({n_gt})"
        )
    if pred_fingerprints is not None and len(pred_fingerprints) != n_pred:
        raise AlignmentError(
            f"pred_fingerprints length ({len(pred_fingerprints)}) != n_pred ({n_pred})"
        )
    if gt_fingerprints is not None and len(gt_fingerprints) != n_gt:
        raise AlignmentError(
            f"gt_fingerprints length ({len(gt_fingerprints)}) != n_gt ({n_gt})"
        )

    pred_pos: dict[int, int] = {}
    for idx, rid in enumerate(pred_row_ids):
        r = int(rid)
        if r < 0 or r >= n_pred:
            raise AlignmentError(f"Predicted row_id {r} out of valid range [0, {n_pred - 1}]")
        if r in pred_pos:
            raise AlignmentError(f"Duplicate predicted row_id {r} at indices {pred_pos[r]} and {idx}")
        pred_pos[r] = idx

    gt_pos: dict[int, int] = {}
    for idx, rid in enumerate(gt_row_ids):
        r = int(rid)
        if r < 0 or r >= n_gt:
            raise AlignmentError(f"Ground-truth row_id {r} out of valid range [0, {n_gt - 1}]")
        if r in gt_pos:
            raise AlignmentError(f"Duplicate ground-truth row_id {r} at indices {gt_pos[r]} and {idx}")
        gt_pos[r] = idx

    # Verify exact timestamp and optional per-spike provenance fingerprint at every row_id.
    # Checking spike fingerprints catches v7-class simultaneous-spike swaps where
    # pred_times[p_idx] == gt_times[g_idx] yet two concurrent spikes swapped rows!
    for r, g_idx in gt_pos.items():
        p_idx = pred_pos[r]
        if int(pred_times[p_idx]) != int(gt_times[g_idx]):
            raise AlignmentError(
                f"Timestamp mismatch at row_id={r}: pred={pred_times[p_idx]} != gt={gt_times[g_idx]}"
            )
        if pred_fingerprints is not None and gt_fingerprints is not None:
            if pred_fingerprints[p_idx] != gt_fingerprints[g_idx]:
                raise AlignmentError(
                    f"Simultaneous-spike row misalignment detected at row_id={r} "
                    f"(t={gt_times[g_idx]}): pred_fp={pred_fingerprints[p_idx]!r} != "
                    f"gt_fp={gt_fingerprints[g_idx]!r}"
                )

    return pred_pos


def validate_unit_id_bijection(
    spike_clusters: Sequence[int],
    unit_labels: Mapping[int, str],
    unit_id_map: Optional[Mapping[int, int]] = None,
    *,
    allow_empty_labeled_units: bool = True,
) -> dict[int, int]:
    """Validate explicit unit-ID integrity without assuming contiguous `0..K-1` IDs.

    Checks:
      1. Every cluster ID appearing in `spike_clusters` exists in `unit_labels`.
      2. All labels in `unit_labels` are valid canonical labels (`good`, `mua`, `noise`, `unsorted`).
      3. If `unit_id_map` (`internal_idx -> external_si_unit_id`) is supplied, verifies it is
         a strict bijection (injective & surjective on active unit IDs).

    Returns a dictionary `unit_id -> spike_count` for active units.
    """
    valid_labels = {"good", "mua", "noise", "unsorted"}
    counts: dict[int, int] = {}
    for cid_raw in spike_clusters:
        cid = int(cid_raw)
        counts[cid] = counts.get(cid, 0) + 1

    label_keys: set[int] = set()
    for uid_raw, lbl in unit_labels.items():
        uid = int(uid_raw)
        if uid in label_keys:
            raise AlignmentError(f"Duplicate unit ID {uid} in unit_labels")
        label_keys.add(uid)
        if str(lbl).lower() not in valid_labels:
            raise AlignmentError(f"Invalid label {lbl!r} for unit {uid}; expected one of {sorted(valid_labels)}")

    missing = sorted(set(counts.keys()) - label_keys)
    if missing:
        raise AlignmentError(
            f"Orphan cluster IDs present in spike_clusters but missing from unit_labels: {missing[:10]}"
        )
    if not allow_empty_labeled_units:
        empty = sorted(label_keys - set(counts.keys()))
        if empty:
            raise AlignmentError(f"Empty labeled units present with allow_empty_labeled_units=False: {empty[:10]}")

    if unit_id_map is not None:
        ext_seen: dict[int, int] = {}
        for internal_id_raw, ext_id_raw in unit_id_map.items():
            internal_id = int(internal_id_raw)
            ext_id = int(ext_id_raw)
            if ext_id in ext_seen:
                raise AlignmentError(
                    f"Non-bijective unit_id_map: internal IDs {ext_seen[ext_id]} and {internal_id} "
                    f"both map to external unit ID {ext_id}"
                )
            ext_seen[ext_id] = internal_id
        unmapped = sorted(set(counts.keys()) - set(unit_id_map.keys()))
        if unmapped:
            raise AlignmentError(
                f"Active cluster IDs missing from unit_id_map bijection: {unmapped[:10]}"
            )

    return counts


def assert_partition_conservation(
    initial_row_ids: Sequence[int],
    curated_unit_rows: Mapping[int, Sequence[int]],
) -> None:
    """Assert partition-preserving curation neither drops nor duplicates any original spike row."""
    expected = set(int(r) for r in initial_row_ids)
    if len(expected) != len(initial_row_ids):
        raise AlignmentError("initial_row_ids contains duplicate row IDs")
    seen: set[int] = set()
    for uid, rows in curated_unit_rows.items():
        for r_raw in rows:
            r = int(r_raw)
            if r in seen:
                raise AlignmentError(f"Spike row {r} duplicated across curated units (found again in unit {uid})")
            seen.add(r)
    if seen != expected:
        missing = len(expected - seen)
        extra = len(seen - expected)
        raise AlignmentError(
            f"Spike conservation violated: missing={missing}, unexpected_extra={extra} "
            f"(expected {len(expected)}, got {len(seen)})"
        )


# ---------------------------------------------------------------------------
# Spike-Level Matching & Exact Hungarian Assignment
# ---------------------------------------------------------------------------


def count_matching_spikes(
    gt_times: Sequence[int],
    pred_times: Sequence[int],
    delta_samples: int,
) -> int:
    """Exact maximum 1-to-1 matching between two sorted spike trains within `±delta_samples`.

    Matches SpikeInterface's `count_matching_events`: on equal-width 1D intervals
    `[t - delta, t + delta]`, monotone two-pointer greedy matching is provably optimal.
    """
    if delta_samples < 0:
        raise ValueError(f"delta_samples must be >= 0, got {delta_samples}")
    if not gt_times or not pred_times:
        return 0
    # Ensure sorted without mutating caller inputs.
    t_gt = sorted(int(x) for x in gt_times)
    t_pr = sorted(int(x) for x in pred_times)

    i = 0
    j = 0
    n_gt = len(t_gt)
    n_pr = len(t_pr)
    matched = 0
    while i < n_gt and j < n_pr:
        diff = t_pr[j] - t_gt[i]
        if abs(diff) <= delta_samples:
            matched += 1
            i += 1
            j += 1
        elif diff < -delta_samples:
            j += 1
        else:
            i += 1
    return matched


def count_matching_rows(gt_rows: set[int], pred_rows: set[int]) -> int:
    """Exact row-ID intersection cardinality for partition-preserving curation."""
    if not gt_rows or not pred_rows:
        return 0
    if len(gt_rows) <= len(pred_rows):
        return sum(1 for r in gt_rows if r in pred_rows)
    return sum(1 for r in pred_rows if r in gt_rows)


def hungarian_max_weight_matching(
    weights: Sequence[Sequence[float]],
) -> list[tuple[int, int, float]]:
    """Exact maximum-weight 1-to-1 bipartite matching on a non-negative `R x C` weight matrix.

    Uses the 1-indexed Kuhn-Munkres dual-potential algorithm in `O(min(R, C)^2 * max(R, C))`.
    Returns sorted `(row_idx, col_idx, weight)` tuples with strictly positive weight.
    """
    n_rows = len(weights)
    if n_rows == 0:
        return []
    n_cols = len(weights[0])
    if n_cols == 0:
        return []
    for row in weights:
        if len(row) != n_cols:
            raise ValueError("Weight matrix must be rectangular")
        for val in row:
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Weight matrix entries must be finite and >= 0, got {val!r}")

    transposed = False
    if n_rows > n_cols:
        mat = [[float(weights[r][c]) for r in range(n_rows)] for c in range(n_cols)]
        r_dim, c_dim = n_cols, n_rows
        transposed = True
    else:
        mat = [[float(weights[r][c]) for c in range(n_cols)] for r in range(n_rows)]
        r_dim, c_dim = n_rows, n_cols

    max_w = max((w for row in mat for w in row), default=0.0)
    if max_w == 0.0:
        return []

    u = [0.0] * (r_dim + 1)
    v = [0.0] * (c_dim + 1)
    p = [0] * (c_dim + 1)
    way = [0] * (c_dim + 1)

    for i in range(1, r_dim + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (c_dim + 1)
        used = [False] * (c_dim + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, c_dim + 1):
                if not used[j]:
                    cur = (max_w - row_i0[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(c_dim + 1):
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

    pairs: list[tuple[int, int, float]] = []
    for j in range(1, c_dim + 1):
        if p[j] != 0:
            rr, cc = p[j] - 1, j - 1
            w = mat[rr][cc]
            if w > 0.0:
                if transposed:
                    pairs.append((cc, rr, w))
                else:
                    pairs.append((rr, cc, w))
    pairs.sort()
    return pairs


# ---------------------------------------------------------------------------
# Regime 1 & Regime 3 Ground-Truth Curation Scorer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundTruthScore:
    """Comprehensive ground-truth curation metrics for one session and arm."""

    n_gt_units: int
    n_pred_units_total: int
    n_pred_good_units: int
    n_gt_discovered_08: int
    sua_discovery_recall_08: float
    sua_discovery_precision_08: float
    sua_discovery_f1_08: float
    spike_precision_macro: float
    spike_recall_macro: float
    spike_f1_macro: float
    spike_precision_micro: float
    spike_recall_micro: float
    spike_f1_micro: float
    mean_matched_accuracy: float
    n_false_merge_units: int
    false_merge_rate: float
    oversplit_fragmentation_index: float
    oversplit_gt_fraction: float
    exact_match: bool
    vacuous_precision: bool
    unit_matches: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_gt_units": self.n_gt_units,
            "n_pred_units_total": self.n_pred_units_total,
            "n_pred_good_units": self.n_pred_good_units,
            "n_gt_discovered_08": self.n_gt_discovered_08,
            "sua_discovery_recall_08": round(self.sua_discovery_recall_08, 6),
            "sua_discovery_precision_08": round(self.sua_discovery_precision_08, 6),
            "sua_discovery_f1_08": round(self.sua_discovery_f1_08, 6),
            "spike_precision_macro": round(self.spike_precision_macro, 6),
            "spike_recall_macro": round(self.spike_recall_macro, 6),
            "spike_f1_macro": round(self.spike_f1_macro, 6),
            "spike_precision_micro": round(self.spike_precision_micro, 6),
            "spike_recall_micro": round(self.spike_recall_micro, 6),
            "spike_f1_micro": round(self.spike_f1_micro, 6),
            "mean_matched_accuracy": round(self.mean_matched_accuracy, 6),
            "n_false_merge_units": self.n_false_merge_units,
            "false_merge_rate": round(self.false_merge_rate, 6),
            "oversplit_fragmentation_index": round(self.oversplit_fragmentation_index, 6),
            "oversplit_gt_fraction": round(self.oversplit_gt_fraction, 6),
            "exact_match": self.exact_match,
            "vacuous_precision": self.vacuous_precision,
            "unit_matches": self.unit_matches,
        }


def score_ground_truth_curation(
    *,
    gt_units: Mapping[int, Sequence[int]],
    pred_units: Mapping[int, Sequence[int]],
    pred_labels: Mapping[int, str],
    delta_samples: int = 12,
    match_mode: str = "spike_time_tolerance",
    accuracy_threshold: float = 0.8,
    false_merge_min_share: float = 0.15,
    oversplit_min_recall: float = 0.10,
    oversplit_min_purity: float = 0.50,
    gt_all_units_for_exact: Optional[Mapping[int, Sequence[int]]] = None,
    gt_all_labels_for_exact: Optional[Mapping[int, str]] = None,
) -> GroundTruthScore:
    """Score curated predictions against ground-truth units using exact 1-to-1 matching.

    Parameters
    ----------
    gt_units:
        Mapping `gt_unit_id -> sorted spike_times` (when `match_mode="spike_time_tolerance"`)
        OR `gt_unit_id -> spike_row_ids` (when `match_mode="exact_row_id"`).
        Only positive/true single-neuron units should be in `gt_units`.
    pred_units:
        Mapping `pred_unit_id -> sorted spike_times` (or `spike_row_ids` in `exact_row_id` mode).
    pred_labels:
        Mapping `pred_unit_id -> label` (`"good"`, `"mua"`, `"noise"`, `"unsorted"`).
    delta_samples:
        Spike matching tolerance in samples (default 12 = 0.4 ms at 30 kHz).
    match_mode:
        `"spike_time_tolerance"` (for sorter/rerun/rescue outputs) or `"exact_row_id"`
        (strict global-row intersection for partition-preserving edits).
    """
    if match_mode not in {"spike_time_tolerance", "exact_row_id"}:
        raise ValueError(f"Unsupported match_mode: {match_mode!r}")

    # Validate explicit unit-ID bijection on predicted units.
    for uid in pred_units:
        if uid not in pred_labels:
            raise AlignmentError(f"Predicted unit {uid} present in pred_units but missing in pred_labels")
        lbl = str(pred_labels[uid]).lower()
        if lbl not in {"good", "mua", "noise", "unsorted"}:
            raise AlignmentError(f"Invalid predicted label {lbl!r} for unit {uid}")

    gt_ids = sorted(int(g) for g in gt_units if len(gt_units[g]) > 0)
    pred_good_ids = sorted(
        int(p)
        for p, seq in pred_units.items()
        if len(seq) > 0 and str(pred_labels[p]).lower() == "good"
    )
    n_pred_total = sum(1 for seq in pred_units.values() if len(seq) > 0)

    n_gt = len(gt_ids)
    n_pg = len(pred_good_ids)

    if match_mode == "exact_row_id":
        gt_sets = {}
        seen_gt_rows: set[int] = set()
        for g in gt_ids:
            raw_g = [int(x) for x in gt_units[g]]
            s_g = set(raw_g)
            if len(s_g) != len(raw_g):
                raise AlignmentError(f"Duplicate spike row_ids detected inside GT unit {g}")
            overlap = seen_gt_rows & s_g
            if overlap:
                raise AlignmentError(f"Duplicate spike row_ids across GT units (unit {g}, e.g. {min(overlap)})")
            seen_gt_rows.update(s_g)
            gt_sets[g] = s_g
        pg_sets = {}
        seen_pred_rows: set[int] = set()
        for p, seq in pred_units.items():
            raw_p = [int(x) for x in seq]
            s_p = set(raw_p)
            if len(s_p) != len(raw_p):
                raise AlignmentError(f"Duplicate spike row_ids detected inside predicted unit {p}")
            overlap = seen_pred_rows & s_p
            if overlap:
                raise AlignmentError(f"Duplicate spike row_ids across predicted units (unit {p}, e.g. {min(overlap)})")
            seen_pred_rows.update(s_p)
            if p in pred_good_ids:
                pg_sets[p] = s_p
        gt_sizes = {g: len(gt_sets[g]) for g in gt_ids}
        pg_sizes = {p: len(pg_sets[p]) for p in pred_good_ids}
    else:
        gt_sorted = {g: sorted(int(x) for x in gt_units[g]) for g in gt_ids}
        pg_sorted = {p: sorted(int(x) for x in pred_units[p]) for p in pred_good_ids}
        gt_sizes = {g: len(gt_sorted[g]) for g in gt_ids}
        pg_sizes = {p: len(pg_sorted[p]) for p in pred_good_ids}
    tp_mat: list[list[int]] = [[0] * n_pg for _ in range(n_gt)]
    acc_mat: list[list[float]] = [[0.0] * n_pg for _ in range(n_gt)]

    for gi, g in enumerate(gt_ids):
        ng = gt_sizes[g]
        for pi, p in enumerate(pred_good_ids):
            np_ = pg_sizes[p]
            if match_mode == "exact_row_id":
                tp = count_matching_rows(gt_sets[g], pg_sets[p])
            else:
                tp = count_matching_spikes(gt_sorted[g], pg_sorted[p], delta_samples)
            tp_mat[gi][pi] = tp
            union = ng + np_ - tp
            acc_mat[gi][pi] = (tp / union) if union > 0 else 0.0

    # Optimal 1-to-1 Hungarian assignment maximizing spike accuracy.
    matched_pairs = hungarian_max_weight_matching(acc_mat)
    gt_to_match: dict[int, tuple[int, float, int]] = {}
    pg_to_match: dict[int, tuple[int, float, int]] = {}
    for gi, pi, acc in matched_pairs:
        tp = tp_mat[gi][pi]
        gt_to_match[gi] = (pi, acc, tp)
        pg_to_match[pi] = (gi, acc, tp)

    # SUA discovery at accuracy >= accuracy_threshold.
    n_discovered_08 = sum(1 for _, (_, acc, _) in gt_to_match.items() if acc >= accuracy_threshold)
    sua_recall_08 = (n_discovered_08 / n_gt) if n_gt > 0 else 0.0
    vacuous_precision = n_pg == 0
    sua_precision_08 = (n_discovered_08 / n_pg) if n_pg > 0 else 0.0
    sua_f1_08 = (
        (2.0 * sua_precision_08 * sua_recall_08 / (sua_precision_08 + sua_recall_08))
        if (sua_precision_08 + sua_recall_08) > 0.0
        else 0.0
    )

    # Spike-level precision, recall, F1:
    # - Macro recall averages over ALL GT units (unmatched GT contributes 0.0).
    # - Macro precision averages over ALL predicted "good" units (unmatched FP contributes 0.0).
    # - Macro F1 averages over ALL GT units (unmatched GT contributes 0.0), while micro F1
    #   pools TP over all GT spikes and all predicted "good" spikes (penalizing both FN and FP!).
    recall_vals: list[float] = []
    f1_vals: list[float] = []
    acc_vals: list[float] = []
    unit_matches: list[dict[str, Any]] = []

    total_tp_matched = 0
    total_gt_spikes = sum(gt_sizes.values())
    total_pg_spikes = sum(pg_sizes.values())

    for gi, g in enumerate(gt_ids):
        ng = gt_sizes[g]
        if gi in gt_to_match:
            pi, acc, tp = gt_to_match[gi]
            p = pred_good_ids[pi]
            np_ = pg_sizes[p]
            prec = tp / np_ if np_ > 0 else 0.0
            rec = tp / ng if ng > 0 else 0.0
            f1 = (2.0 * tp / (ng + np_)) if (ng + np_) > 0 else 0.0
            total_tp_matched += tp
            recall_vals.append(rec)
            f1_vals.append(f1)
            acc_vals.append(acc)
            unit_matches.append({
                "gt_unit_id": g,
                "pred_unit_id": p,
                "n_gt_spikes": ng,
                "n_pred_spikes": np_,
                "tp": tp,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "discovered_08": acc >= accuracy_threshold,
            })
        else:
            recall_vals.append(0.0)
            f1_vals.append(0.0)
            acc_vals.append(0.0)
            unit_matches.append({
                "gt_unit_id": g,
                "pred_unit_id": None,
                "n_gt_spikes": ng,
                "n_pred_spikes": 0,
                "tp": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "accuracy": 0.0,
                "discovered_08": False,
            })

    prec_vals: list[float] = []
    for pi, p in enumerate(pred_good_ids):
        np_ = pg_sizes[p]
        if pi in pg_to_match:
            _, _, tp = pg_to_match[pi]
            prec_vals.append(tp / np_ if np_ > 0 else 0.0)
        else:
            # Unmatched false-positive predicted "good" unit explicitly penalizes precision.
            prec_vals.append(0.0)

    spike_recall_macro = (sum(recall_vals) / n_gt) if n_gt > 0 else 0.0
    spike_precision_macro = (sum(prec_vals) / n_pg) if n_pg > 0 else 0.0
    # True arithmetic mean of per-GT-unit F1s (unmatched GT units contribute 0.0).
    spike_f1_macro = (sum(f1_vals) / n_gt) if n_gt > 0 else 0.0
    mean_matched_acc = (sum(acc_vals) / n_gt) if n_gt > 0 else 0.0

    spike_precision_micro = (total_tp_matched / total_pg_spikes) if total_pg_spikes > 0 else 0.0
    spike_recall_micro = (total_tp_matched / total_gt_spikes) if total_gt_spikes > 0 else 0.0
    spike_f1_micro = (
        (2.0 * total_tp_matched / (total_gt_spikes + total_pg_spikes))
        if (total_gt_spikes + total_pg_spikes) > 0
        else 0.0
    )

    # False-merge rate: predicted "good" unit containing >=2 distinct GT units each
    # contributing >= false_merge_min_share of the predicted unit AND >= false_merge_min_share
    # recall of that GT unit.
    n_false_merge = 0
    for pi, p in enumerate(pred_good_ids):
        np_ = pg_sizes[p]
        if np_ == 0:
            continue
        contributors = 0
        for gi, g in enumerate(gt_ids):
            tp = tp_mat[gi][pi]
            if tp == 0:
                continue
            share_of_pred = tp / np_
            recall_of_gt = tp / gt_sizes[g]
            if share_of_pred >= false_merge_min_share and recall_of_gt >= false_merge_min_share:
                contributors += 1
        if contributors >= 2:
            n_false_merge += 1
    false_merge_rate = (n_false_merge / n_pg) if n_pg > 0 else 0.0

    # Over-split fragmentation index: excess predominantly-pure fragments per detected GT unit.
    n_detected_gt = 0
    n_oversplit_gt = 0
    excess_fragments = 0
    for gi, g in enumerate(gt_ids):
        ng = gt_sizes[g]
        fragments = 0
        for pi, p in enumerate(pred_good_ids):
            tp = tp_mat[gi][pi]
            if tp == 0:
                continue
            rec = tp / ng
            pur = tp / pg_sizes[p]
            if rec >= oversplit_min_recall and pur >= oversplit_min_purity:
                fragments += 1
        if fragments >= 1:
            n_detected_gt += 1
        if fragments >= 2:
            n_oversplit_gt += 1
            excess_fragments += fragments - 1

    oversplit_frag_idx = (excess_fragments / n_detected_gt) if n_detected_gt > 0 else 0.0
    oversplit_gt_frac = (n_oversplit_gt / n_detected_gt) if n_detected_gt > 0 else 0.0

    # Strict exact_match check (all memberships & labels bijectively identical).
    exact_match = False
    if gt_all_units_for_exact is not None and gt_all_labels_for_exact is not None:
        exact_match = check_exact_match(
            gt_all_units_for_exact,
            gt_all_labels_for_exact,
            pred_units,
            pred_labels,
            match_mode=match_mode,
        )
    elif match_mode == "exact_row_id" and n_pred_total == n_gt == n_pg and n_gt > 0:
        exact_match = all(
            gi in gt_to_match and gt_to_match[gi][1] == 1.0
            for gi in range(n_gt)
        )

    return GroundTruthScore(
        n_gt_units=n_gt,
        n_pred_units_total=n_pred_total,
        n_pred_good_units=n_pg,
        n_gt_discovered_08=n_discovered_08,
        sua_discovery_recall_08=sua_recall_08,
        sua_discovery_precision_08=sua_precision_08,
        sua_discovery_f1_08=sua_f1_08,
        spike_precision_macro=spike_precision_macro,
        spike_recall_macro=spike_recall_macro,
        spike_f1_macro=spike_f1_macro,
        spike_precision_micro=spike_precision_micro,
        spike_recall_micro=spike_recall_micro,
        spike_f1_micro=spike_f1_micro,
        mean_matched_accuracy=mean_matched_acc,
        n_false_merge_units=n_false_merge,
        false_merge_rate=false_merge_rate,
        oversplit_fragmentation_index=oversplit_frag_idx,
        oversplit_gt_fraction=oversplit_gt_frac,
        exact_match=exact_match,
        vacuous_precision=vacuous_precision,
        unit_matches=unit_matches,
    )


def check_exact_match(
    gt_units: Mapping[int, Sequence[int]],
    gt_labels: Mapping[int, str],
    pred_units: Mapping[int, Sequence[int]],
    pred_labels: Mapping[int, str],
    *,
    match_mode: str = "exact_row_id",
) -> bool:
    """Certify strict bijective unit rename + exact spike membership + original label equality."""
    gt_sigs: Counter[tuple[str, tuple[int, ...]]] = Counter()
    for uid, items in gt_units.items():
        if not items:
            continue
        lbl = str(gt_labels[uid]).lower()
        key = tuple(sorted(int(x) for x in items))
        gt_sigs[(lbl, key)] += 1

    pred_sigs: Counter[tuple[str, tuple[int, ...]]] = Counter()
    for uid, items in pred_units.items():
        if not items:
            continue
        lbl = str(pred_labels[uid]).lower()
        key = tuple(sorted(int(x) for x in items))
        pred_sigs[(lbl, key)] += 1

    return gt_sigs == pred_sigs and len(gt_sigs) > 0


def score_rescue(
    *,
    gt_units: Mapping[int, Sequence[int]],
    pre_rescue_units: Mapping[int, Sequence[int]],
    post_rescue_units: Mapping[int, Sequence[int]],
    rescued_spikes_by_unit: Mapping[int, Sequence[int]],
    pred_labels_post: Mapping[int, str],
    pred_labels_pre: Optional[Mapping[int, str]] = None,
    delta_samples: int = 12,
    accuracy_threshold: float = 0.8,
    target_gt_ids: Optional[Sequence[int]] = None,
    dropped_unit_pre_recall_cutoff: float = 0.85,
) -> dict[str, Any]:
    """Evaluate `sorrel rescue` recall and False Discovery Rate (FDR) on dropped GT spikes."""
    if pred_labels_pre is not None:
        pre_labels = {u: pred_labels_pre[u] for u in pre_rescue_units}
    else:
        pre_labels = {u: pred_labels_post.get(u, "good") for u in pre_rescue_units}
    pre_score = score_ground_truth_curation(
        gt_units=gt_units,
        pred_units=pre_rescue_units,
        pred_labels=pre_labels,
        delta_samples=delta_samples,
        accuracy_threshold=accuracy_threshold,
    )
    post_score = score_ground_truth_curation(
        gt_units=gt_units,
        pred_units=post_rescue_units,
        pred_labels=pred_labels_post,
        delta_samples=delta_samples,
        accuracy_threshold=accuracy_threshold,
    )
    # Label-agnostic physical match on pre_rescue_units identifies spikes ALREADY
    # physically present in a cluster (even if labeled "mua" pre-rescue) so
    # `dropped_by_gt` counts ONLY spikes genuinely missing prior to rescue, while
    # `pre_score` (above) strictly honors `pred_labels_pre` for SUA promotion!
    pre_physical_score = score_ground_truth_curation(
        gt_units=gt_units,
        pred_units=pre_rescue_units,
        pred_labels={u: "good" for u in pre_rescue_units},
        delta_samples=delta_samples,
        accuracy_threshold=accuracy_threshold,
    )

    pred_to_gt: dict[int, int] = {}
    post_pred_by_gt: dict[int, Optional[int]] = {}
    pre_acc_by_gt: dict[int, float] = {}
    pre_rec_by_gt: dict[int, float] = {}
    pre_phys_rec_by_gt: dict[int, float] = {}
    pre_phys_pred_by_gt: dict[int, Optional[int]] = {}
    post_acc_by_gt: dict[int, float] = {}
    for m in pre_score.unit_matches:
        pre_acc_by_gt[m["gt_unit_id"]] = float(m["accuracy"])
        pre_rec_by_gt[m["gt_unit_id"]] = float(m["recall"])
    for m in pre_physical_score.unit_matches:
        pre_phys_rec_by_gt[m["gt_unit_id"]] = float(m["recall"])
        pre_phys_pred_by_gt[m["gt_unit_id"]] = m["pred_unit_id"]
    for m in post_score.unit_matches:
        post_acc_by_gt[m["gt_unit_id"]] = float(m["accuracy"])
        post_pred_by_gt[m["gt_unit_id"]] = m["pred_unit_id"]
        if m["pred_unit_id"] is not None:
            pred_to_gt[int(m["pred_unit_id"])] = int(m["gt_unit_id"])

    if target_gt_ids is not None:
        target_set = {int(g) for g in target_gt_ids}
    else:
        target_set = {
            int(g)
            for g in gt_units
            if pre_phys_rec_by_gt.get(int(g), 0.0) < dropped_unit_pre_recall_cutoff
        }
        if not target_set:
            target_set = {int(g) for g in gt_units}

    dropped_by_gt: dict[int, list[int]] = {}
    n_dropped_total = 0
    n_dropped_target = 0
    pre_pred_by_gt = {
        m["gt_unit_id"]: m["pred_unit_id"] for m in pre_score.unit_matches
    }
    for g, g_times in gt_units.items():
        g_sorted = sorted(int(t) for t in g_times)
        post_pid = post_pred_by_gt.get(g)
        if post_pid is not None and post_pid in pre_rescue_units:
            pre_pid = post_pid
        elif pre_pred_by_gt.get(g) is not None:
            pre_pid = pre_pred_by_gt.get(g)
        else:
            pre_pid = pre_phys_pred_by_gt.get(g)
        pre_times = sorted(int(t) for t in pre_rescue_units.get(pre_pid, ())) if pre_pid is not None else []
        unmatched: list[int] = []
        i, j = 0, 0
        while i < len(g_sorted) and j < len(pre_times):
            diff = pre_times[j] - g_sorted[i]
            if abs(diff) <= delta_samples:
                i += 1
                j += 1
            elif diff < -delta_samples:
                j += 1
            else:
                unmatched.append(g_sorted[i])
                i += 1
        while i < len(g_sorted):
            unmatched.append(g_sorted[i])
            i += 1
        dropped_by_gt[g] = unmatched
        n_dropped_total += len(unmatched)
        if int(g) in target_set:
            n_dropped_target += len(unmatched)
    n_rescued_total = 0
    n_rescued_tp = 0
    n_rescued_tp_target = 0
    for pid, added_times in rescued_spikes_by_unit.items():
        added = sorted(int(t) for t in added_times)
        n_rescued_total += len(added)
        gt_id = pred_to_gt.get(int(pid))
        if gt_id is None or not added:
            continue
        tp = count_matching_spikes(dropped_by_gt.get(gt_id, ()), added, delta_samples)
        n_rescued_tp += tp
        if gt_id in target_set:
            n_rescued_tp_target += tp

    n_rescued_fp = n_rescued_total - n_rescued_tp
    rescue_recall = (n_rescued_tp_target / n_dropped_target) if n_dropped_target > 0 else 0.0
    global_rescue_recall = (n_rescued_tp / n_dropped_total) if n_dropped_total > 0 else 0.0
    rescue_fdr = (n_rescued_fp / n_rescued_total) if n_rescued_total > 0 else 0.0
    rescue_precision = (n_rescued_tp / n_rescued_total) if n_rescued_total > 0 else 0.0

    units_promoted = sum(
        1
        for g in gt_units
        if pre_acc_by_gt.get(g, 0.0) < accuracy_threshold
        and post_acc_by_gt.get(g, 0.0) >= accuracy_threshold
    )

    return {
        "n_target_gt_units": len(target_set),
        "n_dropped_target_gt_spikes": n_dropped_target,
        "n_dropped_gt_spikes": n_dropped_total,
        "n_rescued_spikes": n_rescued_total,
        "n_rescued_tp": n_rescued_tp,
        "n_rescued_fp": n_rescued_fp,
        "rescue_recall": round(rescue_recall, 6),
        "global_rescue_recall": round(global_rescue_recall, 6),
        "rescue_fdr": round(rescue_fdr, 6),
        "rescue_precision": round(rescue_precision, 6),
        "units_promoted_above_08": units_promoted,
        "pre_rescue_sua_recall_08": round(pre_score.sua_discovery_recall_08, 6),
        "post_rescue_sua_recall_08": round(post_score.sua_discovery_recall_08, 6),
    }


# ---------------------------------------------------------------------------
# Multi-Rater Human Inter-Rater Ceiling & Agreement (Regime 2)
# ---------------------------------------------------------------------------


def cohens_kappa(
    y1: Sequence[str],
    y2: Sequence[str],
    labels: Sequence[str] = CANONICAL_LABELS,
) -> dict[str, Any]:
    """Compute Cohen's kappa between two aligned categorical label sequences."""
    if len(y1) != len(y2):
        raise AlignmentError(f"Cohen's kappa length mismatch: {len(y1)} != {len(y2)}")
    n = len(y1)
    if n == 0:
        return {"kappa": 0.0, "observed_agreement": 0.0, "expected_agreement": 0.0, "n": 0, "degenerate_marginals": True}

    norm1 = [str(x).lower() for x in y1]
    norm2 = [str(x).lower() for x in y2]
    all_labels = list(dict.fromkeys([*labels, *norm1, *norm2]))

    agree = sum(1 for a, b in zip(norm1, norm2) if a == b)
    p_o = agree / n
    c1 = Counter(norm1)
    c2 = Counter(norm2)
    p_e = sum((c1[k] / n) * (c2[k] / n) for k in all_labels)

    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
        return {
            "kappa": kappa,
            "observed_agreement": p_o,
            "expected_agreement": p_e,
            "n": n,
            "degenerate_marginals": True,
        }
    return {
        "kappa": (p_o - p_e) / denom,
        "observed_agreement": p_o,
        "expected_agreement": p_e,
        "n": n,
        "degenerate_marginals": False,
    }


def fleiss_kappa(
    rater_labels: Mapping[str, Mapping[int, str]],
    unit_ids: Sequence[int],
    labels: Sequence[str] = CANONICAL_LABELS,
) -> dict[str, Any]:
    """Compute Fleiss' kappa across M >= 2 raters rating the exact same `unit_ids`."""
    raters = sorted(rater_labels.keys())
    m = len(raters)
    n = len(unit_ids)
    if m < 2 or n == 0:
        return {"kappa": 0.0, "n_raters": m, "n_units": n, "degenerate_marginals": True}

    cat_totals: Counter[str] = Counter()
    p_i_sum = 0.0
    for uid in unit_ids:
        row_counts: Counter[str] = Counter()
        for r in raters:
            if uid not in rater_labels[r]:
                raise AlignmentError(f"Rater {r!r} missing label for unit {uid}")
            lbl = str(rater_labels[r][uid]).lower()
            row_counts[lbl] += 1
            cat_totals[lbl] += 1
        sum_sq = sum(c * c for c in row_counts.values())
        p_i_sum += (sum_sq - m) / (m * (m - 1))

    p_bar = p_i_sum / n
    total_ratings = n * m
    p_e = sum((cnt / total_ratings) ** 2 for cnt in cat_totals.values())
    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        kappa = 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
        return {"kappa": kappa, "n_raters": m, "n_units": n, "degenerate_marginals": True}
    return {
        "kappa": (p_bar - p_e) / denom,
        "n_raters": m,
        "n_units": n,
        "degenerate_marginals": False,
    }


def unit_label_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    positive_label: str = "good",
    labels: Sequence[str] = CANONICAL_LABELS,
) -> dict[str, float]:
    """Compute binary SUA (`good`) precision/recall/F1 and 3-class macro F1."""
    if len(y_true) != len(y_pred):
        raise AlignmentError(f"Label sequence length mismatch: {len(y_true)} != {len(y_pred)}")
    t_norm = [str(x).lower() for x in y_true]
    p_norm = [str(x).lower() for x in y_pred]
    pos = positive_label.lower()

    def _binary(cls: str) -> tuple[float, float, float]:
        tp = sum(1 for t, p in zip(t_norm, p_norm) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(t_norm, p_norm) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(t_norm, p_norm) if t == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    sua_p, sua_r, sua_f1 = _binary(pos)
    present_labels = [c for c in labels if any(t == c or p == c for t, p in zip(t_norm, p_norm))]
    macro_f1 = (
        sum(_binary(c)[2] for c in present_labels) / len(present_labels)
        if present_labels
        else 0.0
    )
    accuracy = (sum(1 for t, p in zip(t_norm, p_norm) if t == p) / len(t_norm)) if t_norm else 0.0
    return {
        "sua_precision": sua_p,
        "sua_recall": sua_r,
        "sua_f1": sua_f1,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
    }


def compute_consensus_labels(
    rater_labels: Mapping[str, Mapping[int, str]],
    unit_ids: Sequence[int],
) -> dict[str, Any]:
    """Compute strict majority consensus (ties excluded as `disputed`) and unanimous intersection."""
    raters = sorted(rater_labels.keys())
    m = len(raters)
    if m < 2:
        raise ValueError(f"Consensus requires at least 2 raters, got {m}")

    majority: dict[int, str] = {}
    intersection: dict[int, str] = {}
    disputed_ids: list[int] = []

    for uid in unit_ids:
        votes = [str(rater_labels[r][uid]).lower() for r in raters]
        counts = Counter(votes)
        top_label, top_count = counts.most_common(1)[0]
        # Strict majority (> M / 2) avoids arbitrary tie-breaking bias.
        if top_count * 2 > m:
            majority[uid] = top_label
        else:
            disputed_ids.append(uid)
        if top_count == m:
            intersection[uid] = top_label

    return {
        "majority": majority,
        "intersection": intersection,
        "disputed_unit_ids": disputed_ids,
        "n_units_total": len(unit_ids),
        "n_majority_resolved": len(majority),
        "n_intersection_unanimous": len(intersection),
        "majority_coverage": (len(majority) / len(unit_ids)) if unit_ids else 0.0,
        "intersection_coverage": (len(intersection) / len(unit_ids)) if unit_ids else 0.0,
    }


def compute_human_inter_rater_ceiling(
    rater_labels: Mapping[str, Mapping[int, str]],
    unit_ids: Sequence[int],
) -> dict[str, Any]:
    """Compute pairwise human-vs-human ceiling, Fleiss' kappa, and unbiased LORO ceiling.

    Leave-one-rater-out (LORO) compares each rater `r` ONLY against the strict majority
    consensus of the OTHER `M - 1` raters, eliminating self-inclusion inflation!
    """
    raters = sorted(rater_labels.keys())
    if len(raters) < 2:
        raise ValueError(f"Need >= 2 human raters to compute inter-rater ceiling, got {len(raters)}")
    for r in raters:
        missing = [uid for uid in unit_ids if uid not in rater_labels[r]]
        if missing:
            raise AlignmentError(f"Rater {r!r} missing units: {missing[:5]}")

    pair_records: list[dict[str, Any]] = []
    for r1, r2 in itertools.combinations(raters, 2):
        y1 = [str(rater_labels[r1][uid]).lower() for uid in unit_ids]
        y2 = [str(rater_labels[r2][uid]).lower() for uid in unit_ids]
        kap = cohens_kappa(y1, y2)
        f1s = unit_label_f1(y1, y2)
        pair_records.append({
            "rater_a": r1,
            "rater_b": r2,
            "cohens_kappa": round(kap["kappa"], 6),
            "sua_f1": round(f1s["sua_f1"], 6),
            "macro_f1": round(f1s["macro_f1"], 6),
            "agreement": round(kap["observed_agreement"], 6),
        })

    mean_pair_kappa = sum(p["cohens_kappa"] for p in pair_records) / len(pair_records)
    mean_pair_sua_f1 = sum(p["sua_f1"] for p in pair_records) / len(pair_records)
    mean_pair_macro_f1 = sum(p["macro_f1"] for p in pair_records) / len(pair_records)
    fk = fleiss_kappa(rater_labels, unit_ids)
    consensus = compute_consensus_labels(rater_labels, unit_ids)

    # Unbiased leave-one-rater-out (LORO) ceiling when M >= 3 (for M == 2, LORO == pairwise).
    # Empty LORO folds are recorded as None (not numeric zero) and excluded from mean!
    loro_records: list[dict[str, Any]] = []
    loro_folds: list[dict[str, Any]] = []
    for held_out in raters:
        others = {r: rater_labels[r] for r in raters if r != held_out}
        if len(others) >= 2:
            other_cons = compute_consensus_labels(others, unit_ids)["majority"]
            eval_uids = sorted(other_cons.keys())
            y_ref = [other_cons[u] for u in eval_uids]
        else:
            only_other = next(iter(others.values()))
            eval_uids = list(unit_ids)
            other_cons = {u: str(only_other[u]).lower() for u in eval_uids}
            y_ref = [other_cons[u] for u in eval_uids]
        loro_folds.append({"held_out_rater": held_out, "consensus": other_cons})
        if not eval_uids:
            loro_records.append({
                "held_out_rater": held_out,
                "n_evaluated_units": 0,
                "cohens_kappa": None,
                "sua_f1": None,
                "macro_f1": None,
            })
            continue
        y_held = [str(rater_labels[held_out][u]).lower() for u in eval_uids]
        kap = cohens_kappa(y_ref, y_held)
        f1s = unit_label_f1(y_ref, y_held)
        loro_records.append({
            "held_out_rater": held_out,
            "n_evaluated_units": len(eval_uids),
            "cohens_kappa": round(kap["kappa"], 6),
            "sua_f1": round(f1s["sua_f1"], 6),
            "macro_f1": round(f1s["macro_f1"], 6),
        })

    valid_loro = [x for x in loro_records if x["cohens_kappa"] is not None]
    mean_loro_kappa = (
        sum(float(x["cohens_kappa"]) for x in valid_loro) / len(valid_loro)
        if valid_loro
        else None
    )
    mean_loro_sua_f1 = (
        sum(float(x["sua_f1"]) for x in valid_loro) / len(valid_loro)
        if valid_loro
        else None
    )
    mean_loro_macro_f1 = (
        sum(float(x["macro_f1"]) for x in valid_loro) / len(valid_loro)
        if valid_loro
        else None
    )

    return {
        "n_raters": len(raters),
        "raters": raters,
        "n_units": len(unit_ids),
        "pairwise_cohens_kappa_mean": round(mean_pair_kappa, 6),
        "pairwise_sua_f1_mean": round(mean_pair_sua_f1, 6),
        "pairwise_macro_f1_mean": round(mean_pair_macro_f1, 6),
        "fleiss_kappa": round(fk["kappa"], 6),
        "loro_cohens_kappa_mean": round(mean_loro_kappa, 6) if mean_loro_kappa is not None else None,
        "loro_sua_f1_mean": round(mean_loro_sua_f1, 6) if mean_loro_sua_f1 is not None else None,
        "loro_macro_f1_mean": round(mean_loro_macro_f1, 6) if mean_loro_macro_f1 is not None else None,
        "majority_coverage": round(consensus["majority_coverage"], 6),
        "intersection_coverage": round(consensus["intersection_coverage"], 6),
        "pairwise_details": pair_records,
        "loro_details": loro_records,
        "loro_folds": loro_folds,
        "consensus": consensus,
    }


# ---------------------------------------------------------------------------
# Rigorous Statistical Inference: Stratified Bootstrap CIs & Paired Permutation Tests
# ---------------------------------------------------------------------------


def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Type-7 linear-interpolated percentile matching NumPy/R defaults."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    qc = max(0.0, min(1.0, float(q)))
    pos = qc * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def stratified_bootstrap_ci(
    values: Sequence[float],
    strata: Optional[Sequence[str]] = None,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 202601,
    stat_fn: Optional[Callable[[Sequence[float]], float]] = None,
) -> dict[str, Any]:
    """Compute a stratified percentile bootstrap `(1 - alpha)` confidence interval.

    Resampling is performed *within* each stratum at the independent cluster/session level
    (never at the spike level) to avoid pseudoreplication.
    """
    if not (0.0 < alpha < 1.0):
        raise StatisticalValidityError(f"alpha must be in (0, 1), got {alpha}")
    if n_boot < 100:
        raise StatisticalValidityError(f"n_boot must be >= 100, got {n_boot}")

    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {
            "point_estimate": None,
            "ci_lo": None,
            "ci_hi": None,
            "se": None,
            "n_clusters": 0,
            "strata_counts": {},
            "n_boot": n_boot,
            "alpha": alpha,
            "ci_valid": False,
            "warning": "empty_sample",
        }
    if any(not math.isfinite(v) for v in vals):
        raise StatisticalValidityError("stratified_bootstrap_ci received non-finite value")

    if strata is None:
        strata_list = ["all"] * n
    else:
        if len(strata) != n:
            raise AlignmentError(f"strata length ({len(strata)}) != values length ({n})")
        strata_list = [str(s) for s in strata]

    fn = stat_fn or (lambda xs: sum(xs) / len(xs))
    point = float(fn(vals))

    groups: dict[str, list[float]] = defaultdict(list)
    for v, s in zip(vals, strata_list):
        groups[s].append(v)
    strata_counts = {k: len(v) for k, v in sorted(groups.items())}

    if n < 2 or all(cnt < 2 for cnt in strata_counts.values()):
        return {
            "point_estimate": round(point, 6),
            "ci_lo": round(point, 6),
            "ci_hi": round(point, 6),
            "se": 0.0,
            "n_clusters": n,
            "strata_counts": strata_counts,
            "n_boot": n_boot,
            "alpha": alpha,
            "ci_valid": False,
            "warning": "insufficient_n_for_ci" if n < 2 else "all_strata_singletons_zero_df",
        }

    rng = random.Random(seed)
    ordered_strata = sorted(groups.keys())
    boot_stats: list[float] = []
    for _ in range(n_boot):
        sample: list[float] = []
        for s in ordered_strata:
            gvals = groups[s]
            k = len(gvals)
            for _ in range(k):
                sample.append(gvals[rng.randrange(k)])
        boot_stats.append(float(fn(sample)))

    boot_stats.sort()
    ci_lo = percentile_linear(boot_stats, alpha / 2.0)
    ci_hi = percentile_linear(boot_stats, 1.0 - alpha / 2.0)
    mean_b = sum(boot_stats) / len(boot_stats)
    var_b = sum((x - mean_b) ** 2 for x in boot_stats) / max(1, len(boot_stats) - 1)
    se = math.sqrt(var_b)

    warning = None
    if any(cnt < 2 for cnt in strata_counts.values()):
        warning = "singleton_stratum_present"

    return {
        "point_estimate": round(point, 6),
        "ci_lo": round(ci_lo, 6),
        "ci_hi": round(ci_hi, 6),
        "se": round(se, 6),
        "n_clusters": n,
        "strata_counts": strata_counts,
        "n_boot": n_boot,
        "alpha": alpha,
        "ci_valid": True,
        "warning": warning,
    }


def paired_permutation_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    pair_ids_a: Optional[Sequence[str]] = None,
    pair_ids_b: Optional[Sequence[str]] = None,
    n_perm: int = 10000,
    seed: int = 202602,
    exact_threshold: int = 14,
) -> dict[str, Any]:
    """Two-sided paired sign-flip permutation test for `delta = mean(B - A)`.

    - Enforces exact paired ID alignment when `pair_ids_a` / `pair_ids_b` are supplied.
    - Uses EXACT complete `2^n` sign-flip enumeration whenever `n <= exact_threshold`.
    - Uses Phipson & Smyth (2010) valid unbiased Monte Carlo `(1 + k) / (n_perm + 1)`
      whenever `n > exact_threshold` (never returns invalid `p = 0.0`).
    """
    if len(values_a) != len(values_b):
        raise AlignmentError(
            f"Paired permutation test requires equal lengths: {len(values_a)} != {len(values_b)}"
        )
    if pair_ids_a is not None or pair_ids_b is not None:
        if pair_ids_a is None or pair_ids_b is None:
            raise AlignmentError("Must provide both pair_ids_a and pair_ids_b when validating pair alignment")
        la = list(pair_ids_a)
        lb = list(pair_ids_b)
        if len(la) != len(values_a) or len(lb) != len(values_b):
            raise AlignmentError(
                f"pair_ids length ({len(la)}, {len(lb)}) must match values length ({len(values_a)})"
            )
        if la != lb:
            raise AlignmentError("Paired observation IDs are misaligned between baseline and candidate arms")
        if len(set(la)) != len(la):
            raise StatisticalValidityError(
                "Duplicate pair IDs detected in paired_permutation_test (pseudoreplication is forbidden)"
            )
    a = [float(x) for x in values_a]
    b = [float(x) for x in values_b]
    n = len(a)
    if n == 0:
        raise StatisticalValidityError("Paired permutation test requires at least 1 pair")
    if any(not math.isfinite(x) for x in a) or any(not math.isfinite(x) for x in b):
        raise StatisticalValidityError("Paired permutation test received non-finite values")

    diffs = [bi - ai for ai, bi in zip(a, b)]
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    obs_sum = sum(diffs)
    obs_delta = obs_sum / n
    obs_abs = abs(obs_sum)
    n_nonzero = sum(1 for d in diffs if abs(d) > 1e-12)

    if n_nonzero == 0:
        return {
            "n_pairs": n,
            "n_nonzero_diffs": 0,
            "mean_a": round(mean_a, 6),
            "mean_b": round(mean_b, 6),
            "observed_delta": 0.0,
            "p_value": 1.0,
            "method": "exact" if n <= exact_threshold else "monte_carlo",
            "n_permutations": (1 << n) if n <= exact_threshold else n_perm,
            "min_achievable_p": 1.0,
        }

    tol = 1e-12 * max(1.0, obs_abs)
    nonzero_diffs = [d for d in diffs if abs(d) > 1e-12]
    if n_nonzero <= exact_threshold:
        total = 1 << n_nonzero
        extreme = 0
        # Exact enumeration over all 2^n_nonzero sign flips (zero diffs are invariant).
        # Half-space symmetry: flipping all signs negates sum, preserving |sum|.
        # Fix sign of nonzero_diffs[0] to +1 and double the count to halve runtime cleanly!
        half = 1 << (n_nonzero - 1)
        d0 = nonzero_diffs[0]
        rest = nonzero_diffs[1:]
        for mask in range(half):
            s = d0
            for bit, dv in enumerate(rest):
                if (mask >> bit) & 1:
                    s -= dv
                else:
                    s += dv
            if abs(s) >= obs_abs - tol:
                extreme += 2
        p_val = extreme / total
        min_p = min(1.0, 2.0 / total)
        return {
            "n_pairs": n,
            "n_nonzero_diffs": n_nonzero,
            "mean_a": round(mean_a, 6),
            "mean_b": round(mean_b, 6),
            "observed_delta": round(obs_delta, 6),
            "p_value": round(p_val, 6),
            "method": "exact",
            "n_permutations": total,
            "min_achievable_p": round(min_p, 6),
        }
    if n_perm < 200:
        raise StatisticalValidityError(f"n_perm must be >= 200 for Monte Carlo test, got {n_perm}")
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = 0.0
        for dv in diffs:
            if rng.getrandbits(1):
                s += dv
            else:
                s -= dv
        if abs(s) >= obs_abs - tol:
            extreme += 1
    p_val = (1 + extreme) / (n_perm + 1)
    return {
        "n_pairs": n,
        "n_nonzero_diffs": n_nonzero,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "observed_delta": round(obs_delta, 6),
        "p_value": round(p_val, 6),
        "method": "monte_carlo",
        "n_permutations": n_perm,
        "min_achievable_p": round(1.0 / (n_perm + 1), 6),
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down multiplicity adjustment preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted
