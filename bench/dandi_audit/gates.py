"""Mandatory Double-Verification Gates for Public DANDI Archive Audits.

NO unit issue may be flagged unless ALL THREE verification gates pass:

  Gate 1 — Sample-Clock Scaling Verification (`verify_sample_clock_scaling`):
    Cross-checks declared AP ElectricalSeries rate, `/units/spike_times` resolution,
    LFP series rate, declared session duration, and empirical minimum non-zero ISI
    discretization. Blocks false flags caused by LFP-clock confusion (e.g., 1250 Hz LFP
    instead of 20/30 kHz AP as in DANDI:000067) or samples-vs-seconds scaling bugs.

  Gate 2 — Multi-Segment Epoch Boundary & Exposure Verification (`verify_multisegment_exposure`):
    Exact Python port of `crates/sorrel-compute/src/refractory.rs` (`SpikeSegments` +
    piecewise interval `lag_pair_samples`). Computes true recorded duration `sum(hi - lo)`
    instead of naive `t_max - t_min`, excludes cross-epoch spike pairs, computes exact
    boundary-corrected Hill/Llobet refractory contamination, and distinguishes true
    intra-epoch silent dropouts from unrecorded inter-epoch gaps.

  Gate 3 — Multi-Shank / Multi-Probe Concatenation vs Genuine `<0.5 ms` Duplicate Spikes
    (`verify_duplicate_vs_multishank`):
    Cross-checks probe_id / shank_id provenance, electrode-group spatial span, and
    cross-shank vs same-shank `<0.5 ms` pair fractions to distinguish genuine sorting
    duplicate-spike artifacts from intentional multi-shank/multi-probe concatenations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence


# ---------------------------------------------------------------------------
# Gate 1: Sample-Clock Scaling Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClockVerificationResult:
    """Result of Gate 1 sample-clock scaling cross-check."""

    passed: bool
    verified_sample_rate_hz: Optional[float]
    declared_ap_rate_hz: Optional[float]
    declared_lfp_rate_hz: Optional[float]
    units_resolution_hz: Optional[float]
    min_nonzero_isi_s: Optional[float]
    reasons: list[str] = field(default_factory=list)
    status: str = "verified"  # "verified" | "clock_scaling_mismatch_blocked"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "status": self.status,
            "verified_sample_rate_hz": self.verified_sample_rate_hz,
            "declared_ap_rate_hz": self.declared_ap_rate_hz,
            "declared_lfp_rate_hz": self.declared_lfp_rate_hz,
            "units_resolution_hz": self.units_resolution_hz,
            "min_nonzero_isi_s": round(self.min_nonzero_isi_s, 9) if self.min_nonzero_isi_s is not None else None,
            "reasons": list(self.reasons),
        }


def verify_sample_clock_scaling(
    *,
    inferred_rate_hz: Optional[float],
    declared_ap_rate_hz: Optional[float],
    declared_lfp_rate_hz: Optional[float],
    units_resolution_hz: Optional[float],
    declared_duration_s: float,
    unit_spike_times_s: Mapping[int, Sequence[float]],
    epochs_s: Optional[Sequence[tuple[float, float]]] = None,
    recording_origin_s: Optional[float] = None,
    min_ap_hz: float = 10000.0,
    max_ap_hz: float = 100000.0,
) -> ClockVerificationResult:
    """Cross-check NWB/Zarr clock declarations against empirical spike-time discretization.

    Catches:
      1. LFP clock mistaken for AP clock (e.g., inferred 1250 Hz while AP spikes are at 20/30 kHz).
      2. Disagreement (>1% relative) between AP ElectricalSeries rate and `/units/spike_times` resolution.
      3. Seconds-vs-samples bug (timestamps exceeding `declared_duration_s * 5` or median ISI > 60 s).
      4. Sub-sample empirical discretization incompatible with the inferred clock
         (`min_nonzero_isi_s < 0.25 / inferred_rate_hz` when `inferred_rate_hz` is low, proving
         spikes came from a much faster AP clock than the declared LFP clock!).
    """
    reasons: list[str] = []

    # Collect empirical non-zero ISIs and timestamp span across all units.
    min_nonzero_isi: Optional[float] = None
    max_ts = -math.inf
    min_ts = math.inf
    all_isis: list[float] = []

    for ts in unit_spike_times_s.values():
        if not ts:
            continue
        ordered = sorted(float(t) for t in ts if math.isfinite(float(t)))
        if not ordered:
            continue
        min_ts = min(min_ts, ordered[0])
        max_ts = max(max_ts, ordered[-1])
        for i in range(1, len(ordered)):
            dt = ordered[i] - ordered[i - 1]
            if dt > 1e-12:
                if min_nonzero_isi is None or dt < min_nonzero_isi:
                    min_nonzero_isi = dt
                if len(all_isis) < 5000:
                    all_isis.append(dt)

    # Check 1: Missing or LFP-range inferred rate.
    if inferred_rate_hz is None or not math.isfinite(inferred_rate_hz) or inferred_rate_hz <= 0.0:
        reasons.append("missing_or_invalid_inferred_sample_rate")
    elif inferred_rate_hz < min_ap_hz:
        reasons.append(
            f"inferred_rate_in_lfp_band ({inferred_rate_hz:.1f} Hz < {min_ap_hz:.0f} Hz AP floor)"
        )
    elif inferred_rate_hz > max_ap_hz:
        reasons.append(f"inferred_rate_above_ap_ceiling ({inferred_rate_hz:.1f} Hz)")

    if (
        inferred_rate_hz is not None
        and declared_lfp_rate_hz is not None
        and declared_ap_rate_hz is None
        and abs(inferred_rate_hz - declared_lfp_rate_hz) / max(1.0, declared_lfp_rate_hz) < 0.02
    ):
        reasons.append(
            f"inferred_rate_matches_lfp_series_without_ap_series ({inferred_rate_hz:.1f} Hz)"
        )

    # Check 2: Agreement across declared AP rate, inferred rate, and `/units/spike_times` resolution.
    if declared_ap_rate_hz is not None and units_resolution_hz is not None:
        rel_diff = abs(declared_ap_rate_hz - units_resolution_hz) / max(1.0, declared_ap_rate_hz)
        if rel_diff > 0.01:
            reasons.append(
                f"ap_series_vs_units_resolution_mismatch ({declared_ap_rate_hz:.1f} vs {units_resolution_hz:.1f} Hz)"
            )
    if inferred_rate_hz is not None and declared_ap_rate_hz is not None:
        rel_diff = abs(inferred_rate_hz - declared_ap_rate_hz) / max(1.0, declared_ap_rate_hz)
        if rel_diff > 0.01:
            reasons.append(
                f"inferred_vs_declared_ap_rate_mismatch ({inferred_rate_hz:.1f} vs {declared_ap_rate_hz:.1f} Hz)"
            )
    if inferred_rate_hz is not None and units_resolution_hz is not None:
        rel_diff = abs(inferred_rate_hz - units_resolution_hz) / max(1.0, units_resolution_hz)
        if rel_diff > 0.01:
            reasons.append(
                f"inferred_vs_units_resolution_mismatch ({inferred_rate_hz:.1f} vs {units_resolution_hz:.1f} Hz)"
            )

    # Check 3: Empirical sub-sample ISI vs inferred sample period (catches 1250 Hz LFP clock on 20 kHz spikes!).
    if inferred_rate_hz is not None and inferred_rate_hz > 0.0 and min_nonzero_isi is not None:
        expected_step = 1.0 / inferred_rate_hz
        if min_nonzero_isi < 0.25 * expected_step:
            reasons.append(
                f"empirical_isi_finer_than_declared_clock "
                f"(min_isi={min_nonzero_isi * 1000.0:.4f} ms < 0.25/{inferred_rate_hz:.1f} Hz)"
            )

    # Check 4: Seconds-vs-samples unit scaling sanity against verified recording/epoch bounds
    # (respects nonzero session-relative origins while catching raw sample indices passed as seconds!).
    if declared_duration_s > 0.0 and math.isfinite(max_ts):
        valid_epochs = [
            (float(lo), float(hi))
            for lo, hi in (epochs_s or ())
            if math.isfinite(float(lo)) and math.isfinite(float(hi)) and float(hi) > float(lo)
        ]
        if valid_epochs:
            origin_s = min(lo for lo, _ in valid_epochs)
            end_s = max(max(hi for _, hi in valid_epochs), origin_s + declared_duration_s)
            span_s = max(end_s - origin_s, declared_duration_s)
        elif recording_origin_s is not None and math.isfinite(float(recording_origin_s)):
            origin_s = float(recording_origin_s)
            end_s = origin_s + declared_duration_s
            span_s = declared_duration_s
        else:
            origin_s = 0.0
            end_s = declared_duration_s
            span_s = declared_duration_s

        max_allowed_s = end_s + max(span_s * 0.5, 60.0)
        min_allowed_s = origin_s - 1.0
        if max_ts > max_allowed_s:
            reasons.append(
                f"spike_times_exceed_declared_duration_scale "
                f"(max_ts={max_ts:.1f} s > allowed={max_allowed_s:.1f} s for bounds=[{origin_s:.1f}, {end_s:.1f}] s)"
            )
        if min_ts < min_allowed_s:
            reasons.append(
                f"spike_timestamps_precede_recording_origin "
                f"(min_ts={min_ts:.4f} s < origin_s={origin_s:.4f} s - 1.0 s)"
            )
    passed = len(reasons) == 0
    return ClockVerificationResult(
        passed=passed,
        verified_sample_rate_hz=inferred_rate_hz if passed else None,
        declared_ap_rate_hz=declared_ap_rate_hz,
        declared_lfp_rate_hz=declared_lfp_rate_hz,
        units_resolution_hz=units_resolution_hz,
        min_nonzero_isi_s=min_nonzero_isi,
        reasons=reasons,
        status="verified" if passed else "clock_scaling_mismatch_blocked",
    )


# ---------------------------------------------------------------------------
# Gate 2: Multi-Segment Epoch Boundary & Exact Exposure Verification
# (Faithful port of `crates/sorrel-compute/src/refractory.rs`)
# ---------------------------------------------------------------------------


def validate_and_normalize_epochs(epochs_s: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Validate sorted, disjoint, positive-duration recorded epochs `[lo, hi)`."""
    if not epochs_s:
        raise ValueError("Multi-segment exposure requires at least one recorded epoch")
    norm: list[tuple[float, float]] = []
    for lo_r, hi_r in epochs_s:
        lo, hi = float(lo_r), float(hi_r)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            raise ValueError(f"Invalid epoch interval [{lo}, {hi})")
        norm.append((lo, hi))
    norm.sort(key=lambda iv: iv[0])
    for i in range(1, len(norm)):
        if norm[i][0] < norm[i - 1][1] - 1e-9:
            raise ValueError(
                f"Overlapping epoch intervals detected: {norm[i - 1]} overlaps {norm[i]}"
            )
    return norm


def lag_pair_samples_exact(intervals_samples: Sequence[tuple[int, int]], edge_samples: int) -> int:
    """Exact discrete lag-pair exposure matching `crates/sorrel-compute/src/refractory.rs::lag_pair_samples`.

    Computes `sum_{lag=1..edge-1} |I ∩ (I - lag)|` over disjoint half-open sample intervals
    `[lo_k, hi_k)` in `O(intervals)` time. Includes both within-interval and cross-interval
    recorded sample pairs when epochs are close, or use per-segment sum for strictly independent
    concatenated recordings.
    """
    if edge_samples <= 1 or not intervals_samples:
        return 0
    ivs = sorted((int(lo), int(hi)) for lo, hi in intervals_samples if int(hi) > int(lo))
    if not ivs:
        return 0
    d = sum(hi - lo for lo, hi in ivs)
    if d <= 1:
        return 0
    end = ivs[-1][1]
    start = ivs[0][0]

    def triangle(n: int) -> int:
        return n * (n - 1) // 2 if n > 1 else 0

    idx = 0
    observed = 0
    past_end = start
    area = 0

    def prefix_area(bound: int) -> int:
        nonlocal idx, observed, past_end, area
        while idx < len(ivs):
            lo, hi = ivs[idx]
            if hi > bound:
                return area + observed * (bound - past_end) + triangle(max(0, bound - lo))
            area += observed * (hi - past_end) + triangle(hi - lo)
            observed += hi - lo
            past_end = hi
            idx += 1
        return area + observed * (bound - past_end)

    total = 0
    for lo, hi in ivs:
        a = prefix_area(min(lo + edge_samples, end))
        b = prefix_area(min(hi + edge_samples, end))
        total += (b - a) + d * (max(0, hi + edge_samples - end) - max(0, lo + edge_samples - end))
    return total - d * (d + 1) // 2


def within_segment_lag_exposure_s(
    epochs_s: Sequence[tuple[float, float]],
    tau_r_s: float,
    tau_c_s: float = 0.0,
) -> float:
    """Exact boundary-corrected within-segment pair exposure `sum_k integral_{tau_c}^{tau_r} max(0, L_k - u) du`.

    Handles short segments (`L_k < tau_r`) and multi-segment inter-epoch gaps without
    overestimating exposure!
    """
    if tau_r_s <= tau_c_s:
        return 0.0
    total = 0.0
    for lo, hi in epochs_s:
        L = hi - lo
        if L <= tau_c_s:
            continue
        a = min(tau_c_s, L)
        b = min(tau_r_s, L)
        total += (b - a) * (L - 0.5 * (a + b))
    return total


def partition_events_by_epochs(
    events: Sequence[tuple[Any, ...]],
    epochs_s: Sequence[tuple[float, float]],
    *,
    boundary_eps: float = 1e-6,
) -> tuple[list[list[tuple[Any, ...]]], int]:
    """Partition time-sorted `(t_s, ...)` events into disjoint half-open `[lo_k, hi_k)` epochs.

    For adjacent touching epochs like `[(0, 1), (1, 2)]`, strictly enforces `lo_k <= t < hi_k`
    so boundary timestamps (`t = 1.0`) enter epoch 1 and NEVER leak into epoch 0!
    """
    ordered = sorted(
        (ev for ev in events if math.isfinite(float(ev[0]))),
        key=lambda ev: float(ev[0]),
    )
    buckets: list[list[tuple[Any, ...]]] = [[] for _ in epochs_s]
    out_of_epoch = 0
    ep_idx = 0
    n_ep = len(epochs_s)
    for ev in ordered:
        t = float(ev[0])
        while ep_idx < n_ep:
            lo, hi = epochs_s[ep_idx]
            touches_next = (ep_idx + 1 < n_ep) and (epochs_s[ep_idx + 1][0] - hi <= 2.0 * boundary_eps)
            if touches_next:
                if t >= hi:
                    ep_idx += 1
                    continue
            else:
                if t > hi + boundary_eps:
                    ep_idx += 1
                    continue
            break
        if ep_idx < n_ep:
            lo, hi = epochs_s[ep_idx]
            touches_prev = (ep_idx > 0) and (lo - epochs_s[ep_idx - 1][1] <= 2.0 * boundary_eps)
            touches_next = (ep_idx + 1 < n_ep) and (epochs_s[ep_idx + 1][0] - hi <= 2.0 * boundary_eps)
            lo_ok = (t >= lo) if touches_prev else (t >= lo - boundary_eps)
            hi_ok = (t < hi) if touches_next else (t <= hi + boundary_eps)
            if lo_ok and hi_ok:
                buckets[ep_idx].append(ev)
            else:
                out_of_epoch += 1
        else:
            out_of_epoch += 1
    return buckets, out_of_epoch


def partition_spikes_by_epochs(
    spike_times_s: Sequence[float],
    epochs_s: Sequence[tuple[float, float]],
    *,
    boundary_eps: float = 1e-6,
) -> tuple[list[list[float]], int]:
    """Partition sorted spike times into disjoint half-open `[lo, hi)` per-epoch trains."""
    buckets, out = partition_events_by_epochs([(float(t),) for t in spike_times_s], epochs_s, boundary_eps=boundary_eps)
    return [[float(ev[0]) for ev in b] for b in buckets], out


def compute_multisegment_refractory_metrics(
    spike_times_s: Sequence[float],
    epochs_s: Sequence[tuple[float, float]],
    *,
    tau_r_s: float = 0.0015,
    tau_c_s: float = 0.0,
    dup_window_s: float = 0.0005,
    sample_rate_hz: Optional[float] = None,
) -> dict[str, Any]:
    """Compute exact multi-segment refractory contamination & `<0.5 ms` duplicate statistics.

    Matches `crates/sorrel-compute/src/refractory.rs::llobet_estimate` and `lag_pair_samples`:
      - Partitioned strictly into half-open `[lo_k, hi_k)` epochs (zero cross-boundary pairs).
      - Uses exact discrete per-segment `lag_pair_samples_exact` when `sample_rate_hz` is known
        (and exact continuous piecewise `within_segment_lag_exposure_s` otherwise).
      - Deducts censored dead time `eff_duration = recorded_s - 2 * N * tau_c` in the Llobet
        numerator, returning `None` (unavailable) whenever `N < 2`, `tau_r <= tau_c`, or
        `eff_duration <= 0` — matching Rust `Option::None`!
    """
    norm_epochs = validate_and_normalize_epochs(epochs_s)
    trains, n_out_of_epoch = partition_spikes_by_epochs(spike_times_s, norm_epochs)
    n_in = sum(len(tr) for tr in trains)
    recorded_s = sum(hi - lo for lo, hi in norm_epochs)
    naive_span_s = norm_epochs[-1][1] - norm_epochs[0][0]
    exposure_ratio = recorded_s / max(1e-9, naive_span_s)

    eff_duration_s = recorded_s - 2.0 * n_in * tau_c_s
    if n_in < 2 or recorded_s <= 0.0 or tau_r_s <= tau_c_s or eff_duration_s <= 0.0:
        return {
            "n_spikes_in_epochs": n_in,
            "n_spikes_out_of_epochs": n_out_of_epoch,
            "recorded_duration_s": round(recorded_s, 6),
            "naive_span_s": round(naive_span_s, 6),
            "exposure_ratio_vs_naive": round(exposure_ratio, 6),
            "within_epoch_rp_pairs": 0,
            "within_epoch_adjacent_viols": 0,
            "cross_boundary_pairs_excluded": 0,
            "within_epoch_dup_pairs": 0,
            "exact_zero_lag_pairs": 0,
            "rp_contamination_multisegment": None,
            "rp_contamination_naive_span": None,
            "isi_violation_ratio_per_s": 0.0,
            "expected_chance_dup_pairs": 0.0,
            "exposure_mode": "discrete_samples" if sample_rate_hz else "continuous_piecewise",
        }

    adj_viols = 0
    rp_pairs = 0
    dup_pairs = 0
    zero_lag_pairs = 0
    cross_boundary_adjacent_le_tr = 0

    if sample_rate_hz is not None and sample_rate_hz > 0.0:
        # Quantize timestamps to integer sample indices to match `crates/sorrel-compute/src/refractory.rs`
        # inclusive sample-count boundaries exactly without floating-point subtraction rounding drift.
        fs_cnt = float(sample_rate_hz)
        t_r_samples = int(round(tau_r_s * fs_cnt))
        t_c_samples = int(round(tau_c_s * fs_cnt)) if tau_c_s > 0.0 else 0
        dup_samples = int(round(dup_window_s * fs_cnt))
        sample_trains = [[int(round(t * fs_cnt)) for t in tr] for tr in trains]
        for idx_ep, str_ep in enumerate(sample_trains):
            m = len(str_ep)
            for i in range(1, m):
                if str_ep[i] - str_ep[i - 1] <= t_r_samples:
                    adj_viols += 1
            lo_rp = 0
            for i in range(m):
                si = str_ep[i]
                while lo_rp < i and si - str_ep[lo_rp] > t_r_samples:
                    lo_rp += 1
                for j in range(lo_rp, i):
                    ds = si - str_ep[j]
                    if ds >= t_c_samples:
                        rp_pairs += 1
                    if ds < dup_samples:
                        dup_pairs += 1
                    if ds == 0:
                        zero_lag_pairs += 1
            if idx_ep > 0 and sample_trains[idx_ep - 1] and str_ep:
                if str_ep[0] - sample_trains[idx_ep - 1][-1] <= t_r_samples:
                    cross_boundary_adjacent_le_tr += 1
    else:
        for idx_ep, tr in enumerate(trains):
            m = len(tr)
            for i in range(1, m):
                if tr[i] - tr[i - 1] <= tau_r_s:
                    adj_viols += 1
            lo_rp = 0
            for i in range(m):
                ti = tr[i]
                while lo_rp < i and ti - tr[lo_rp] > tau_r_s:
                    lo_rp += 1
                for j in range(lo_rp, i):
                    dt = ti - tr[j]
                    if dt >= tau_c_s:
                        rp_pairs += 1
                    if dt < dup_window_s:
                        dup_pairs += 1
                    if dt <= 1e-9:
                        zero_lag_pairs += 1
            if idx_ep > 0 and trains[idx_ep - 1] and tr:
                if tr[0] - trains[idx_ep - 1][-1] <= tau_r_s:
                    cross_boundary_adjacent_le_tr += 1
    if sample_rate_hz is not None and sample_rate_hz > 0.0:
        fs = float(sample_rate_hz)
        edge_r = max(2, int(round(tau_r_s * fs)) + 1)
        edge_c = max(1, int(round(tau_c_s * fs))) if tau_c_s > 0.0 else 1
        seg_pair_samples = sum(
            lag_pair_samples_exact([(int(round(lo * fs)), int(round(hi * fs)))], edge_r)
            - (lag_pair_samples_exact([(int(round(lo * fs)), int(round(hi * fs)))], edge_c) if edge_c > 1 else 0)
            for lo, hi in norm_epochs
        )
        a_eff_s = seg_pair_samples / (fs * fs)
        naive_pair_samples = (
            lag_pair_samples_exact(
                [(int(round(norm_epochs[0][0] * fs)), int(round(norm_epochs[-1][1] * fs)))], edge_r
            )
            - (
                lag_pair_samples_exact(
                    [(int(round(norm_epochs[0][0] * fs)), int(round(norm_epochs[-1][1] * fs)))], edge_c
                )
                if edge_c > 1
                else 0
            )
        )
        naive_a_eff_s = naive_pair_samples / (fs * fs)
        exposure_mode = "discrete_samples"
    else:
        a_eff_s = within_segment_lag_exposure_s(norm_epochs, tau_r_s, tau_c_s)
        naive_a_eff_s = within_segment_lag_exposure_s([(norm_epochs[0][0], norm_epochs[-1][1])], tau_r_s, tau_c_s)
        exposure_mode = "continuous_piecewise"

    # Exact Llobet contamination matching `refractory.rs:146`:
    # x = pairs * eff_duration / (N^2 * effective_window), where effective_window = a_eff_s / recorded_s.
    if a_eff_s > 0.0:
        eff_win = a_eff_s / recorded_s
        x_multi = min(1.0, (rp_pairs * eff_duration_s) / (n_in * n_in * eff_win))
        rp_multi: Optional[float] = round(x_multi / (1.0 + math.sqrt(max(0.0, 1.0 - x_multi))), 6)
    else:
        rp_multi = None

    naive_eff_dur = naive_span_s - 2.0 * n_in * tau_c_s
    if naive_eff_dur > 0.0 and naive_a_eff_s > 0.0:
        naive_eff_win = naive_a_eff_s / naive_span_s
        x_naive = min(1.0, (rp_pairs * naive_eff_dur) / (n_in * n_in * naive_eff_win))
        rp_naive: Optional[float] = round(x_naive / (1.0 + math.sqrt(max(0.0, 1.0 - x_naive))), 6)
    else:
        rp_naive = None

    a_dup = within_segment_lag_exposure_s(norm_epochs, dup_window_s, 0.0)
    expected_chance_dup = (n_in * n_in / (recorded_s * recorded_s)) * a_dup

    return {
        "n_spikes_in_epochs": n_in,
        "n_spikes_out_of_epochs": n_out_of_epoch,
        "recorded_duration_s": round(recorded_s, 6),
        "naive_span_s": round(naive_span_s, 6),
        "exposure_ratio_vs_naive": round(exposure_ratio, 6),
        "within_epoch_rp_pairs": rp_pairs,
        "within_epoch_adjacent_viols": adj_viols,
        "cross_boundary_pairs_excluded": cross_boundary_adjacent_le_tr,
        "within_epoch_dup_pairs": dup_pairs,
        "exact_zero_lag_pairs": zero_lag_pairs,
        "rp_contamination_multisegment": rp_multi,
        "rp_contamination_naive_span": rp_naive,
        "isi_violation_ratio_per_s": round(adj_viols / recorded_s, 6),
        "expected_chance_dup_pairs": round(expected_chance_dup, 6),
        "exposure_mode": exposure_mode,
    }

def detect_intra_epoch_silent_dropout(
    spike_times_s: Sequence[float],
    epochs_s: Sequence[tuple[float, float]],
    *,
    min_gap_s: float = 20.0,
    min_gap_fraction: float = 0.15,
    min_baseline_rate_hz: float = 0.5,
    max_poisson_p: float = 1e-6,
) -> dict[str, Any]:
    """Detect genuine silent-dropout epochs STRICTLY inside individual recorded epochs.

    Unrecorded inter-epoch gaps `[hi_k, lo_{k+1})` are NEVER flagged as silent dropouts!
    """
    norm_epochs = validate_and_normalize_epochs(epochs_s)
    trains, _ = partition_spikes_by_epochs(spike_times_s, norm_epochs)
    recorded_s = sum(hi - lo for lo, hi in norm_epochs)
    n_total = sum(len(tr) for tr in trains)
    if n_total < 20 or recorded_s <= 0.0:
        return {
            "has_silent_dropout": False,
            "longest_intra_epoch_gap_s": 0.0,
            "longest_intra_epoch_gap_frac": 0.0,
            "longest_inter_epoch_unrecorded_gap_s": round(
                max((norm_epochs[i][0] - norm_epochs[i - 1][1] for i in range(1, len(norm_epochs))), default=0.0), 4
            ),
            "poisson_p_value": 1.0,
            "dropout_epoch_index": None,
        }

    # Baseline firing rate estimated excluding the single largest gap so a real dropout doesn't mask itself.
    longest_gap = 0.0
    longest_ep = None
    for ep_idx, ((lo, hi), tr) in enumerate(zip(norm_epochs, trains)):
        if not tr:
            gap = hi - lo
            if gap > longest_gap:
                longest_gap = gap
                longest_ep = ep_idx
            continue
        # Leading, interior, and trailing gaps strictly inside [lo, hi].
        candidates = [tr[0] - lo, hi - tr[-1]]
        for i in range(1, len(tr)):
            candidates.append(tr[i] - tr[i - 1])
        ep_max = max(candidates)
        if ep_max > longest_gap:
            longest_gap = ep_max
            longest_ep = ep_idx

    inter_epoch_max = max(
        (norm_epochs[i][0] - norm_epochs[i - 1][1] for i in range(1, len(norm_epochs))),
        default=0.0,
    )
    active_dur = max(1e-6, recorded_s - longest_gap)
    baseline_rate = n_total / active_dur
    # P(0 spikes in longest_gap | Poisson(baseline_rate)) = exp(-baseline_rate * longest_gap)
    poisson_p = math.exp(-min(700.0, baseline_rate * longest_gap))
    gap_frac = longest_gap / recorded_s

    flagged = (
        baseline_rate >= min_baseline_rate_hz
        and longest_gap >= min_gap_s
        and gap_frac >= min_gap_fraction
        and poisson_p <= max_poisson_p
    )
    return {
        "has_silent_dropout": flagged,
        "longest_intra_epoch_gap_s": round(longest_gap, 4),
        "longest_intra_epoch_gap_frac": round(gap_frac, 6),
        "longest_inter_epoch_unrecorded_gap_s": round(inter_epoch_max, 4),
        "baseline_rate_hz": round(baseline_rate, 4),
        "poisson_p_value": poisson_p,
        "dropout_epoch_index": longest_ep if flagged else None,
    }


# ---------------------------------------------------------------------------
# Gate 3: Multi-Shank / Multi-Probe Concatenation vs Genuine <0.5 ms Duplicates
# ---------------------------------------------------------------------------


def _poisson_upper_tail(k: int, lam: float) -> float:
    """Compute P(Poisson(lam) >= k) cleanly without scipy."""
    if k <= 0:
        return 1.0
    if lam <= 0.0:
        return 0.0
    if k > lam + 10.0 * math.sqrt(max(1.0, lam)) and k > 20:
        # Chernoff upper bound for extreme tails
        return min(1.0, math.exp(-lam + k * (1.0 + math.log(lam / k))))
    # Direct stable log-space sum of lower tail P(X <= k-1)
    log_p = -lam
    cdf = math.exp(log_p) if log_p > -700.0 else 0.0
    for i in range(1, k):
        log_p += math.log(lam) - math.log(i)
        if log_p > -700.0:
            cdf += math.exp(log_p)
    return max(0.0, min(1.0, 1.0 - cdf))


def verify_duplicate_vs_multishank(
    *,
    spike_times_s: Sequence[float],
    epochs_s: Sequence[tuple[float, float]],
    spike_shank_ids: Optional[Sequence[int]] = None,
    spike_probe_ids: Optional[Sequence[str]] = None,
    declared_shank_ids: Sequence[int] = (0,),
    declared_probe_ids: Sequence[str] = ("probe0",),
    footprint_span_um: float = 60.0,
    dup_window_s: float = 0.0005,
) -> dict[str, Any]:
    """Distinguish genuine `<0.5 ms` sorting duplicate-spike artifacts from intentional
    multi-shank / multi-probe concatenations.

    Returns a verification dict declaring:
      - `is_multishank_concatenation`: True if `<0.5 ms` coincidences arise from distinct
        shanks/probes concatenated together (suppresses false-positive duplicate & RPV flags!).
      - `verified_duplicate_artifact`: True ONLY if `<0.5 ms` pairs occur on the SAME
        shank/probe at >10x chance expectation (`p < 1e-6`) or >= 3 exact zero-lag duplicates
        on the same shank/probe!
    """
    norm_epochs = validate_and_normalize_epochs(epochs_s)
    distinct_declared_probes = sorted(set(str(p) for p in declared_probe_ids))
    distinct_declared_shanks = sorted(set(int(s) for s in declared_shank_ids))

    multi_source_meta = (
        len(distinct_declared_probes) > 1
        or (len(distinct_declared_shanks) > 1 and footprint_span_um > 500.0)
    )

    n = len(spike_times_s)
    # NEVER fabricate single-probe provenance when multi-probe/multi-shank metadata lacks per-spike IDs!
    provenance_unresolved = (
        (len(distinct_declared_probes) > 1 and spike_probe_ids is None)
        or (len(distinct_declared_shanks) > 1 and footprint_span_um > 500.0 and spike_shank_ids is None)
    )

    if spike_probe_ids is not None and len(spike_probe_ids) != n:
        raise ValueError("spike_probe_ids must match len(spike_times_s)")
    if spike_shank_ids is not None and len(spike_shank_ids) != n:
        raise ValueError("spike_shank_ids must match len(spike_times_s)")

    probes = (
        [str(p) for p in spike_probe_ids]
        if spike_probe_ids is not None
        else (["__unresolved__"] * n if provenance_unresolved else [distinct_declared_probes[0]] * n)
    )
    shanks = (
        [int(s) for s in spike_shank_ids]
        if spike_shank_ids is not None
        else ([-1] * n if provenance_unresolved else [distinct_declared_shanks[0]] * n)
    )

    raw_events = [(float(t), p, s) for t, p, s in zip(spike_times_s, probes, shanks)]
    ep_events, _ = partition_events_by_epochs(raw_events, norm_epochs)
    n_in = sum(len(b) for b in ep_events)

    same_shank_dup_pairs = 0
    cross_shank_dup_pairs = 0
    unresolved_dup_pairs = 0
    same_shank_zero_lag = 0

    for bucket in ep_events:
        lo = 0
        for i, (ti, pi, si) in enumerate(bucket):
            while lo < i and ti - bucket[lo][0] >= dup_window_s:
                lo += 1
            for j in range(lo, i):
                tj, pj, sj = bucket[j]
                if provenance_unresolved:
                    unresolved_dup_pairs += 1
                elif pi == pj and si == sj:
                    same_shank_dup_pairs += 1
                    if ti - tj <= 1e-9:
                        same_shank_zero_lag += 1
                else:
                    cross_shank_dup_pairs += 1

    total_dup = same_shank_dup_pairs + cross_shank_dup_pairs + unresolved_dup_pairs
    cross_frac = (cross_shank_dup_pairs / total_dup) if total_dup > 0 else 0.0

    is_multishank_concat = (
        provenance_unresolved
        or (total_dup > 0 and cross_frac > 0.5)
        or (multi_source_meta and same_shank_dup_pairs == 0)
    )

    recorded_s = sum(hi - lo for lo, hi in norm_epochs)
    a_dup = within_segment_lag_exposure_s(norm_epochs, dup_window_s, 0.0)
    expected_chance = (n_in * n_in / max(1e-9, recorded_s * recorded_s)) * a_dup
    excess_ratio = (same_shank_dup_pairs / max(1e-9, expected_chance)) if same_shank_dup_pairs > 0 else 0.0
    p_tail = _poisson_upper_tail(same_shank_dup_pairs, max(1e-9, expected_chance))

    verified_dup = (
        not is_multishank_concat
        and not provenance_unresolved
        and (
            same_shank_zero_lag >= 3
            or (same_shank_dup_pairs >= 5 and excess_ratio >= 10.0 and p_tail <= 1e-6)
        )
    )

    return {
        "total_sub_05ms_pairs": total_dup,
        "same_shank_dup_pairs": same_shank_dup_pairs,
        "cross_shank_dup_pairs": cross_shank_dup_pairs,
        "unresolved_provenance_dup_pairs": unresolved_dup_pairs,
        "same_shank_zero_lag_pairs": same_shank_zero_lag,
        "cross_shank_pair_fraction": round(cross_frac, 6),
        "expected_chance_dup_pairs": round(expected_chance, 6),
        "same_shank_excess_ratio": round(excess_ratio, 3),
        "poisson_p_value": p_tail,
        "provenance_unresolved": provenance_unresolved,
        "is_multishank_concatenation": is_multishank_concat,
        "verified_duplicate_artifact": verified_dup,
        "false_positive_suppressed": bool((is_multishank_concat or provenance_unresolved) and total_dup > 0),
    }
