#!/usr/bin/env python3
"""Regime 1 — Biophysical (384-ch MEArec) & Hybrid-Injected Neuropixels Ground Truth.

Automates evaluation on objective true spike trains across:
  (a) 384-ch MEArec static & drifting Neuropixels simulations
  (b) Hybrid-injected Neuropixels recordings (known GT templates injected at
      controlled SNR, drift, and collision rates)

Supports live SpikeInterface sorter wrappers (`kilosort4`, `dartsort`, `lupin`)
when installed, and deterministic synthetic-corruption sorter fixtures for offline
CI qualification when GPU sorters are absent.

Evaluates all 7 arms on identical pre-curation roots (asserting identical
`root_state_hash`), logs immutable receipts under `bench/regimes/regimes_results.sqlite`,
and enforces strict sealed-holdout access control via `HoldoutGuard`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.regimes"

from .arms import (
    ALL_SEVEN_ARMS,
    ArmOutcome,
    PreCurationSession,
    UnitRefineModel,
    run_arm,
)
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
    GroundTruthScore,
    holm_bonferroni_adjust,
    paired_permutation_test,
    score_ground_truth_curation,
    score_rescue,
    stratified_bootstrap_ci,
    validate_spike_alignment,
)

SUPPORTED_SORTERS = ("kilosort4", "dartsort", "lupin")
REGIME1_BENCHMARKS = ("mearec_static_384", "mearec_drifting_384", "hybrid_injected_np")


@dataclass(frozen=True)
class GroundTruthTruthBundle:
    """Ground-truth spike trains & unit classes kept strictly separated from blind inputs."""

    session_id: str
    split: str
    gt_units: dict[int, list[int]]
    unit_archetypes: dict[int, str]
    # Unit-level labels for dev-only supervised calibration (e.g., UnitRefine LOSO on dev).
    root_unit_labels: dict[int, str]
    truth_hash: str
    # Expected original row alignment for v7 simultaneous-spike tie verification.
    spike_row_ids: Optional[list[int]] = None
    spike_times: Optional[list[int]] = None
    spike_fingerprints: Optional[list[tuple[int, int]]] = None


@dataclass(frozen=True)
class GroundTruthCase:
    """Blind pre-curation session paired with a gated lazy ground-truth loader."""

    session: PreCurationSession
    benchmark_type: str
    snr_db: float
    drift_um_per_min: float
    collision_rate: float
    truth_loader: Callable[[], GroundTruthTruthBundle]
    truth_hash_hint: str


# ---------------------------------------------------------------------------
# Live SpikeInterface / MEArec / Hybrid Wrappers (graceful optional deps)
# ---------------------------------------------------------------------------


def probe_spikeinterface_capabilities() -> dict[str, bool]:
    """Detect installed live biophysical simulation & SpikeInterface sorter packages."""
    return {
        "spikeinterface": importlib.util.find_spec("spikeinterface") is not None,
        "mearec": importlib.util.find_spec("MEArec") is not None,
        "kilosort": importlib.util.find_spec("kilosort") is not None,
        "dartsort": importlib.util.find_spec("dartsort") is not None,
        "lupin": importlib.util.find_spec("lupin") is not None,
        "numpy": importlib.util.find_spec("numpy") is not None,
    }


def run_spikeinterface_sorter(
    recording: Any,
    sorter_name: str,
    output_folder: Path,
    *,
    sorter_params: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Thin SpikeInterface wrapper supporting `kilosort4`, `dartsort`, and `lupin`.

    Raises `RuntimeError` with clear installation instructions if SpikeInterface
    or the requested sorter backend is unavailable (CI falls back to deterministic
    synthetic-corruption fixtures).
    """
    if sorter_name not in SUPPORTED_SORTERS:
        raise ValueError(f"Unsupported sorter {sorter_name!r}; expected one of {SUPPORTED_SORTERS}")
    caps = probe_spikeinterface_capabilities()
    if not caps["spikeinterface"]:
        raise RuntimeError(
            f"SpikeInterface is not installed in this environment; cannot execute live sorter {sorter_name!r}. "
            "Use deterministic fixture mode (`--mode fixture`) for offline CI."
        )
    import spikeinterface.sorters as ss  # type: ignore[import-not-found]

    params = dict(sorter_params or {})
    if sorter_name == "lupin" and not caps["lupin"]:
        raise RuntimeError("Sorter 'lupin' is not installed in this Python environment.")
    return ss.run_sorter(
        sorter_name=sorter_name,
        recording=recording,
        folder=str(output_folder),
        remove_existing_folder=True,
        verbose=False,
        **params,
    )


def generate_mearec_neuropixels_recording(
    output_path: Path,
    *,
    drifting: bool = False,
    duration_s: float = 300.0,
    n_exc: int = 32,
    n_inh: int = 8,
    seed: int = 42,
) -> Path:
    """Generate a 384-ch Neuropixels MEArec simulation when `MEArec` is installed."""
    if not probe_spikeinterface_capabilities()["mearec"]:
        raise RuntimeError(
            "MEArec is not installed; use `build_regime1_fixture_cases()` for offline CI evaluation."
        )
    import MEArec as mr  # type: ignore[import-not-found]

    params = mr.get_default_recordings_params()
    params["spiketrains"]["n_exc"] = int(n_exc)
    params["spiketrains"]["n_inh"] = int(n_inh)
    params["spiketrains"]["duration"] = float(duration_s)
    params["recordings"]["drifting"] = bool(drifting)
    params["recordings"]["fs"] = 30000.0
    params["seeds"]["spiketrains"] = int(seed)
    params["seeds"]["templates"] = int(seed + 1)
    params["seeds"]["noise"] = int(seed + 2)
    recgen = mr.gen_recordings(params=params, verbose=False)
    mr.save_recording_generator(recgen, filename=str(output_path))
    return output_path


def build_hybrid_injected_recording(
    base_recording: Any,
    gt_templates: Any,
    *,
    snr_db: float = 12.0,
    drift_um_per_min: float = 8.0,
    collision_rate: float = 0.08,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct a hybrid-injected Neuropixels recording metadata + SpikeInterface plan."""
    if not probe_spikeinterface_capabilities()["spikeinterface"]:
        raise RuntimeError(
            "SpikeInterface is not installed; cannot execute live hybrid injection. "
            "Use `build_regime1_fixture_cases()` for offline CI evaluation."
        )
    return {
        "mode": "spikeinterface_hybrid_injection",
        "snr_db": float(snr_db),
        "drift_um_per_min": float(drift_um_per_min),
        "collision_rate": float(collision_rate),
        "seed": int(seed),
        "n_templates": len(gt_templates),
        "base_sampling_frequency": float(base_recording.get_sampling_frequency()),
    }


# ---------------------------------------------------------------------------
# Deterministic Biophysical & Hybrid Synthetic-Corruption Fixtures (Offline CI)
# ---------------------------------------------------------------------------


def _neuropixels_384_geometry() -> list[list[float]]:
    """Standard 384-channel Neuropixels 1.0 staggered 2-column geometry (um)."""
    geom: list[list[float]] = []
    for ch in range(384):
        row = ch // 2
        col = ch % 2
        x = (16.0 if (row % 2 == 0) else 0.0) + col * 32.0
        y = row * 20.0
        geom.append([x, y])
    return geom


def _gen_refractory_spike_train(
    rng: random.Random,
    *,
    n_spikes: int,
    duration_samples: int,
    sample_rate_hz: float,
    min_isi_ms: float = 2.0,
    t_start_frac: float = 0.0,
    t_end_frac: float = 1.0,
) -> list[int]:
    """Generate a sorted spike train obeying a strict refractory period inside `[t_start, t_end]`."""
    lo = int(duration_samples * t_start_frac)
    hi = int(duration_samples * t_end_frac) - 100
    min_isi = max(1, int(round(min_isi_ms * 1e-3 * sample_rate_hz)))
    span = max(min_isi * (n_spikes + 2), hi - lo)
    # Draw spacings using shifted exponential intervals scaled cleanly to [lo, hi].
    raw = [rng.expovariate(1.0) for _ in range(n_spikes + 1)]
    total = sum(raw)
    free_span = max(1, (hi - lo) - n_spikes * min_isi)
    times: list[int] = []
    cursor = lo
    for k in range(n_spikes):
        step = min_isi + int(round((raw[k] / total) * free_span))
        cursor += step
        if cursor >= hi:
            cursor = hi - (n_spikes - k) * min_isi
        times.append(max(lo, cursor))
    times.sort()
    # Deduplicate any rounding collision strictly preserving min_isi.
    out: list[int] = []
    last = -min_isi - 1
    for t in times:
        if t - last < min_isi:
            t = last + min_isi
        if t < duration_samples:
            out.append(t)
            last = t
    return out


def _make_clean_qc(
    rng: random.Random,
    *,
    n_spikes: int,
    snr: float,
    peak_channel: int,
    pos_um: Sequence[float],
    rp: Optional[float] = None,
    presence: Optional[float] = None,
    amp_cutoff: Optional[float] = None,
    drift_corr: float = 0.08,
    dip: float = 0.012,
    l_ratio: float = 0.02,
    d_prime: float = 5.5,
) -> dict[str, Any]:
    rp_v = rng.uniform(0.005, 0.045) if rp is None else rp
    pres_v = rng.uniform(0.90, 0.99) if presence is None else presence
    acut_v = rng.uniform(0.005, 0.045) if amp_cutoff is None else amp_cutoff
    return {
        "n_spikes": int(n_spikes),
        "rp_contamination": round(rp_v, 5),
        "isi_violation_ratio": round(rp_v * 1.4, 5),
        "presence_ratio": round(pres_v, 5),
        "longest_silent_gap": round(max(0.01, (1.0 - pres_v) * 0.5), 5),
        "amplitude_cutoff": round(acut_v, 5),
        "amplitude_snr": round(max(2.3, snr * 0.65), 4),
        "waveform_snr": round(snr, 4),
        "amplitude_uv": round(snr * 18.0, 2),
        "drift_correlation": round(drift_corr, 4),
        "trough_to_peak_ms": round(rng.uniform(0.32, 0.68), 4),
        "half_width_ms": round(rng.uniform(0.18, 0.34), 4),
        "n_extrema": 2,
        "n_peaks": 1,
        "n_troughs": 1,
        "waveform_baseline_flatness": round(rng.uniform(0.02, 0.09), 4),
        "n_active_channels": rng.randint(4, 10),
        "footprint_r80_um": round(rng.uniform(28.0, 62.0), 2),
        "propagation_ms_per_100um": round(rng.uniform(0.01, 0.09), 4),
        "amplitude_dip": round(dip, 4),
        "l_ratio": round(l_ratio, 4),
        "d_prime": round(d_prime, 3),
        "nn_isolation": round(rng.uniform(0.92, 0.99), 4),
        "composite_quality": round(min(0.99, max(0.75, 0.95 - rp_v - acut_v)), 4),
        "peak_channel": int(peak_channel),
        "pos_um": [float(pos_um[0]), float(pos_um[1])],
        "acg_bins": [0, 0, 2, 7, 14, 18, 20, 19, 18, 17, 16, 16],
        "amp_t_bins": [1.0, 0.99, 1.01, 0.98, 1.0, 1.02, 0.99, 1.0, 0.98, 1.0],
    }


def _make_noise_qc(rng: random.Random, *, n_spikes: int, peak_channel: int, pos_um: Sequence[float]) -> dict[str, Any]:
    return {
        "n_spikes": int(n_spikes),
        "rp_contamination": round(rng.uniform(0.35, 0.85), 5),
        "isi_violation_ratio": round(rng.uniform(1.5, 4.0), 5),
        "presence_ratio": round(rng.uniform(0.25, 0.65), 5),
        "longest_silent_gap": round(rng.uniform(0.30, 0.65), 5),
        "amplitude_cutoff": round(rng.uniform(0.22, 0.45), 5),
        "amplitude_snr": round(rng.uniform(0.6, 1.3), 4),
        "waveform_snr": round(rng.uniform(0.7, 1.35), 4),
        "amplitude_uv": round(rng.uniform(6.0, 14.0), 2),
        "drift_correlation": round(rng.uniform(0.05, 0.40), 4),
        "trough_to_peak_ms": round(rng.choice([0.06, 0.08, 1.65, 1.85]), 4),
        "half_width_ms": round(rng.uniform(0.04, 0.08), 4),
        "n_extrema": rng.choice([4, 5]),
        "n_peaks": 3,
        "n_troughs": 2,
        "waveform_baseline_flatness": round(rng.uniform(0.38, 0.72), 4),
        "n_active_channels": rng.choice([1, 24]),
        "footprint_r80_um": round(rng.uniform(185.0, 260.0), 2),
        "propagation_ms_per_100um": round(rng.uniform(0.30, 0.55), 4),
        "amplitude_dip": round(rng.uniform(0.01, 0.04), 4),
        "l_ratio": round(rng.uniform(0.30, 0.80), 4),
        "d_prime": round(rng.uniform(0.6, 1.5), 3),
        "nn_isolation": round(rng.uniform(0.35, 0.65), 4),
        "composite_quality": round(rng.uniform(0.05, 0.25), 4),
        "peak_channel": int(peak_channel),
        "pos_um": [float(pos_um[0]), float(pos_um[1])],
        "acg_bins": [22, 19, 18, 17, 16, 17, 16, 15, 16, 15, 15, 16],
        "amp_t_bins": [0.4, 1.3, 0.5, 1.4, 0.6, 1.2, 0.3, 1.5, 0.5, 0.8],
    }


def _synthesize_regime1_case(
    *,
    session_id: str,
    split: str,
    subject_id: str,
    benchmark_type: str,
    sorter: str,
    seed: int,
    sealed_dir: Optional[Path] = None,
) -> GroundTruthCase:
    """Synthesize a realistic 384-ch Neuropixels GT session with controlled sorter corruptions.

    Includes:
      - Clean isolated SUA units (baselines Bombcell & UnitRefine recover these cleanly)
      - Over-split drift pairs (higher rate on drifting MEArec / hybrid sessions)
      - Separable under-split 2-neuron roots (bimodal PC/amp, clean split candidate)
      - Geometrically entangled under-split 2-neuron roots (requires anchor-verified `rehome+rerun`)
      - Collision-dropped low-SNR GT unit (accuracy < 0.8 pre-rescue, crosses >= 0.8 via `rescue`)
      - Non-neural noise/artifact clusters
      - Sparse non-contiguous `si_unit_id`s + simultaneous-spike ties to stress row-alignment checks
    """
    rng = random.Random(seed)
    fs = 30000.0
    duration_samples = int(180 * fs)  # 3-minute synthetic recording at 30 kHz
    geom = _neuropixels_384_geometry()

    # Realistic scenario parameters per benchmark type & sorter.
    drift_rate = {"mearec_static_384": 0.5, "mearec_drifting_384": 18.0, "hybrid_injected_np": 12.0}[benchmark_type]
    snr_db = {"mearec_static_384": 14.0, "mearec_drifting_384": 11.5, "hybrid_injected_np": 10.5}[benchmark_type]
    collision_rate = {"mearec_static_384": 0.05, "mearec_drifting_384": 0.09, "hybrid_injected_np": 0.14}[benchmark_type]
    jitter_max = {"kilosort4": 3, "dartsort": 2, "lupin": 2}[sorter]

    gt_units: dict[int, list[int]] = {}
    unit_archetypes: dict[int, str] = {}
    root_unit_labels: dict[int, str] = {}

    spike_rows: list[tuple[int, int, tuple[int, int]]] = []  # (time, cluster_id, fingerprint)
    unit_qc: dict[int, dict[str, Any]] = {}
    merge_candidates: list[dict[str, Any]] = []
    split_candidates: dict[int, list[dict[str, Any]]] = {}
    rerun_candidates: dict[int, dict[str, Any]] = {}
    rescue_candidates: dict[int, list[dict[str, Any]]] = {}

    # Use sparse non-contiguous external unit IDs (e.g., 10, 17, 29, ...) to guarantee bijection safety.
    gt_uid = 100
    pred_uid = 10

    def _alloc_pred_uid() -> int:
        nonlocal pred_uid
        uid = pred_uid
        pred_uid += rng.randint(3, 9)
        return uid

    def _alloc_gt_uid() -> int:
        nonlocal gt_uid
        uid = gt_uid
        gt_uid += rng.randint(2, 5)
        return uid

    def _jittered(ts: Sequence[int], drop_frac: float = 0.02) -> list[int]:
        out: list[int] = []
        for t in ts:
            if rng.random() < drop_frac:
                continue
            jt = max(0, min(duration_samples - 1, t + rng.randint(-jitter_max, jitter_max)))
            out.append(jt)
        out.sort()
        return out

    # Track simultaneous spike timestamps explicitly to inject realistic tie events.
    shared_tie_time = int(42.5 * fs)

    # 1. Clean isolated single units (4 units): ALL curation arms recover these cleanly.
    for k in range(4):
        gid = _alloc_gt_uid()
        pid = _alloc_pred_uid()
        ch = 20 + k * 24
        n_spk = rng.randint(420, 620)
        gt_ts = _gen_refractory_spike_train(rng, n_spikes=n_spk, duration_samples=duration_samples, sample_rate_hz=fs)
        if k < 2 and shared_tie_time not in gt_ts:
            gt_ts.append(shared_tie_time)
            gt_ts.sort()
        gt_units[gid] = gt_ts
        unit_archetypes[gid] = "clean_sua"
        pred_ts = _jittered(gt_ts, drop_frac=0.02)
        for t in pred_ts:
            spike_rows.append((t, pid, (ch, rng.randint(80, 140))))
        unit_qc[pid] = _make_clean_qc(
            rng, n_spikes=len(pred_ts), snr=rng.uniform(4.8, 7.5), peak_channel=ch, pos_um=geom[ch]
        )
        root_unit_labels[pid] = "good"

    # 2. Over-split drifting units (2 on drifting/hybrid, 1 on static):
    # Sorter fragments one true neuron across early/late drift epochs.
    n_oversplit = 2 if benchmark_type != "mearec_static_384" else 1
    for k in range(n_oversplit):
        gid = _alloc_gt_uid()
        pid_a = _alloc_pred_uid()
        pid_b = _alloc_pred_uid()
        ch_a = 140 + k * 30
        ch_b = ch_a + 2  # ~20 um drift along Neuropixels shank
        n_spk = rng.randint(520, 720)
        gt_ts = _gen_refractory_spike_train(rng, n_spikes=n_spk, duration_samples=duration_samples, sample_rate_hz=fs)
        gt_units[gid] = gt_ts
        unit_archetypes[gid] = "oversplit_drift"
        split_t = int(duration_samples * rng.uniform(0.45, 0.55))
        early_ts = _jittered([t for t in gt_ts if t < split_t], drop_frac=0.02)
        late_ts = _jittered([t for t in gt_ts if t >= split_t], drop_frac=0.02)
        for t in early_ts:
            spike_rows.append((t, pid_a, (ch_a, rng.randint(70, 110))))
        for t in late_ts:
            spike_rows.append((t, pid_b, (ch_b, rng.randint(65, 105))))
        # Each fragment has low presence (~0.48) so static arms either reject as MUA or leave over-split!
        unit_qc[pid_a] = _make_clean_qc(
            rng,
            n_spikes=len(early_ts),
            snr=rng.uniform(4.2, 6.0),
            peak_channel=ch_a,
            pos_um=geom[ch_a],
            presence=0.50,
            drift_corr=-0.62,
        )
        unit_qc[pid_b] = _make_clean_qc(
            rng,
            n_spikes=len(late_ts),
            snr=rng.uniform(4.0, 5.8),
            peak_channel=ch_b,
            pos_um=geom[ch_b],
            presence=0.50,
            drift_corr=0.60,
        )
        root_unit_labels[pid_a] = "mua"
        root_unit_labels[pid_b] = "mua"
        merged_qc = _make_clean_qc(
            rng,
            n_spikes=len(early_ts) + len(late_ts),
            snr=5.0,
            peak_channel=ch_a,
            pos_um=geom[ch_a],
            rp=0.022,
            presence=0.96,
            amp_cutoff=0.025,
            drift_corr=0.22,
        )
        merge_candidates.append({
            "unit_a": pid_a,
            "unit_b": pid_b,
            "template_cosine": round(rng.uniform(0.91, 0.97), 4),
            "dist_um": round(math.hypot(geom[ch_b][0] - geom[ch_a][0], geom[ch_b][1] - geom[ch_a][1]), 2),
            "presence_complement": round(rng.uniform(0.78, 0.94), 4),
            "drift_linked": True,
            "merged_rp_contamination": merged_qc["rp_contamination"],
            "merged_presence_ratio": merged_qc["presence_ratio"],
            "merged_amp_cutoff": merged_qc["amplitude_cutoff"],
            "ccg_dip_z": round(rng.uniform(-3.6, -2.2), 3),
            "ccg_sync_z": round(rng.uniform(-0.8, 0.4), 3),
            "merged_qc": merged_qc,
        })

    # 3. Separable under-split 2-neuron cluster (1 pair -> 2 GT units merged into 1 bimodal root):
    # Static labelers mark as MUA (false merge if left good); `sorrel_mcp` splits cleanly!
    gid_s1 = _alloc_gt_uid()
    gid_s2 = _alloc_gt_uid()
    pid_under = _alloc_pred_uid()
    ch_u = 220
    gt_s1 = _gen_refractory_spike_train(rng, n_spikes=420, duration_samples=duration_samples, sample_rate_hz=fs)
    gt_s2 = _gen_refractory_spike_train(rng, n_spikes=390, duration_samples=duration_samples, sample_rate_hz=fs)
    gt_units[gid_s1] = gt_s1
    gt_units[gid_s2] = gt_s2
    unit_archetypes[gid_s1] = "separable_undersplit"
    unit_archetypes[gid_s2] = "separable_undersplit"
    p_s1 = _jittered(gt_s1, drop_frac=0.02)
    p_s2 = _jittered(gt_s2, drop_frac=0.02)
    under_rows: list[int] = []
    under_amps: dict[int, float] = {}
    for t in p_s1:
        rid = len(spike_rows)
        under_rows.append(rid)
        amp = rng.gauss(140.0, 10.0)
        under_amps[rid] = amp
        spike_rows.append((t, pid_under, (ch_u, int(round(amp)))))
    for t in p_s2:
        rid = len(spike_rows)
        under_rows.append(rid)
        amp = rng.gauss(70.0, 9.0)
        under_amps[rid] = amp
        spike_rows.append((t, pid_under, (ch_u + 1, int(round(amp)))))
    # Combined root has high RPV & high Hartigan amplitude dip (MUA).
    unit_qc[pid_under] = _make_clean_qc(
        rng,
        n_spikes=len(under_rows),
        snr=4.2,
        peak_channel=ch_u,
        pos_um=geom[ch_u],
        rp=0.28,
        presence=0.97,
        amp_cutoff=0.06,
        dip=0.11,
        l_ratio=0.19,
        d_prime=1.6,
    )
    root_unit_labels[pid_under] = "mua"
    # Input-only 1D amplitude threshold split (midpoint between empirical Q25 & Q75 — ZERO truth used!).
    sorted_amps = sorted(under_amps[r] for r in under_rows)
    amp_cut = 0.5 * (sorted_amps[len(sorted_amps) // 4] + sorted_amps[(3 * len(sorted_amps)) // 4])
    hi_rows = [r for r in under_rows if under_amps[r] > amp_cut]
    lo_rows = [r for r in under_rows if under_amps[r] <= amp_cut]
    mean_hi = sum(under_amps[r] for r in hi_rows) / max(1, len(hi_rows))
    mean_lo = sum(under_amps[r] for r in lo_rows) / max(1, len(lo_rows))
    var_hi = sum((under_amps[r] - mean_hi) ** 2 for r in hi_rows) / max(1, len(hi_rows))
    var_lo = sum((under_amps[r] - mean_lo) ** 2 for r in lo_rows) / max(1, len(lo_rows))
    est_d_prime = abs(mean_hi - mean_lo) / max(1e-6, math.sqrt(0.5 * (var_hi + var_lo)))
    hi_ts = sorted(spike_rows[r][0] for r in hi_rows)
    lo_ts = sorted(spike_rows[r][0] for r in lo_rows)
    t_r_s = max(1, int(round(0.0015 * fs)))

    def _hill_rp(ts_seq: Sequence[int]) -> float:
        n_ = len(ts_seq)
        if n_ < 2:
            return 1.0
        v_ = sum(1 for i in range(1, n_) if ts_seq[i] - ts_seq[i - 1] <= t_r_s)
        rat = v_ * duration_samples / (2.0 * t_r_s * n_ * n_)
        return 1.0 if rat > 0.25 else 2.0 * rat / (1.0 + math.sqrt(max(0.0, 1.0 - 4.0 * rat)))

    child_qc = _make_clean_qc(rng, n_spikes=len(hi_rows), snr=5.2, peak_channel=ch_u, pos_um=geom[ch_u], rp=_hill_rp(hi_ts))
    rem_qc = _make_clean_qc(rng, n_spikes=len(lo_rows), snr=4.4, peak_channel=ch_u + 1, pos_um=geom[ch_u + 1], rp=_hill_rp(lo_ts))
    split_candidates[pid_under] = [{
        "handle": f"s{pid_under}.1",
        "method": "amp_input_only",
        "child_row_ids": hi_rows,
        "remainder_row_ids": lo_rows,
        "child_qc": child_qc,
        "remainder_qc": rem_qc,
        "d_prime": round(est_d_prime, 3),
        "bic_gain": round(12.0 * est_d_prime, 2),
    }]
    # 4. Geometrically entangled under-split cluster (2 GT units; no clean 1D/PCA split):
    # Unlocked ONLY by `sorrel_mcp_rehome_rerun` with `anchor_status="assessable"`.
    gid_e1 = _alloc_gt_uid()
    gid_e2 = _alloc_gt_uid()
    pid_ent = _alloc_pred_uid()
    ch_e = 260
    gt_e1 = _gen_refractory_spike_train(rng, n_spikes=380, duration_samples=duration_samples, sample_rate_hz=fs)
    gt_e2 = _gen_refractory_spike_train(rng, n_spikes=360, duration_samples=duration_samples, sample_rate_hz=fs)
    gt_units[gid_e1] = gt_e1
    gt_units[gid_e2] = gt_e2
    unit_archetypes[gid_e1] = "entangled_undersplit_rerun"
    unit_archetypes[gid_e2] = "entangled_undersplit_rerun"
    p_e1 = _jittered(gt_e1, drop_frac=0.04)
    p_e2 = _jittered(gt_e2, drop_frac=0.04)
    for t in p_e1:
        spike_rows.append((t, pid_ent, (ch_e, rng.randint(90, 125))))
    for t in p_e2:
        spike_rows.append((t, pid_ent, (ch_e, rng.randint(88, 122))))
    unit_qc[pid_ent] = _make_clean_qc(
        rng,
        n_spikes=len(p_e1) + len(p_e2),
        snr=3.8,
        peak_channel=ch_e,
        pos_um=geom[ch_e],
        rp=0.31,
        presence=0.95,
        amp_cutoff=0.08,
        dip=0.028,
        l_ratio=0.22,
        d_prime=1.2,
    )
    root_unit_labels[pid_ent] = "mua"
    # Observable local raw-waveform snippets (shuffled by time, ZERO neuron IDs or pre-baked trains).
    ent_templates = (
        (4.2, -1.5, 2.8, -0.8, 0.4, 0.2, -0.3, 0.1),
        (-0.4, 0.3, -0.2, 0.5, 4.1, -1.6, 2.7, -0.9),
    )
    ent_snippets: list[dict[str, Any]] = []
    for tpl, train_src in zip(ent_templates, (gt_e1, gt_e2)):
        for t in train_src:
            if rng.random() < 0.03:
                continue
            t_obs = max(0, min(duration_samples - 1, t + rng.randint(-2, 2)))
            ent_snippets.append({
                "spike_time": t_obs,
                "waveform": [round(v + rng.gauss(0.0, 0.32), 4) for v in tpl],
            })
    ent_snippets.sort(key=lambda r: int(r["spike_time"]))
    rerun_candidates[pid_ent] = {
        "donor_unit_id": pid_ent,
        "anchor_status": "assessable",
        "core_anchor_count": 3,
        "sorter": "lupin",
        "peak_channel": ch_e,
        "pos_um": geom[ch_e],
        "raw_waveform_snippets": ent_snippets,
    }

    # 4b. Unassessable rerun root (noise/MUA with zero core anchors — MUST be rejected by rerun gate!).
    pid_no_anchor = _alloc_pred_uid()
    ch_na = 290
    na_ts = _gen_refractory_spike_train(rng, n_spikes=260, duration_samples=duration_samples, sample_rate_hz=fs, min_isi_ms=0.3)
    for t in na_ts:
        spike_rows.append((t, pid_no_anchor, (ch_na, rng.randint(40, 80))))
    unit_qc[pid_no_anchor] = _make_clean_qc(
        rng, n_spikes=len(na_ts), snr=2.5, peak_channel=ch_na, pos_um=geom[ch_na], rp=0.36, presence=0.72, amp_cutoff=0.18
    )
    root_unit_labels[pid_no_anchor] = "mua"
    rerun_candidates[pid_no_anchor] = {
        "donor_unit_id": pid_no_anchor,
        "anchor_status": "unassessable_no_anchors",
        "core_anchor_count": 0,
        "sorter": "lupin",
        "peak_channel": ch_na,
        "pos_um": geom[ch_na],
        "raw_waveform_snippets": [
            {"spike_time": t, "waveform": [round(rng.gauss(0.0, 1.0), 4) for _ in range(8)]}
            for t in na_ts[:180]
        ],
    }
    # 5. Collision-dropped / low-SNR GT unit (pre-rescue recall ~0.72 -> accuracy < 0.80;
    # `sorrel rescue` recovers dropped spikes while rejecting noisy false-positive candidates!).
    gid_res = _alloc_gt_uid()
    pid_res = _alloc_pred_uid()
    ch_r = 315
    gt_res = _gen_refractory_spike_train(rng, n_spikes=460, duration_samples=duration_samples, sample_rate_hz=fs)
    gt_units[gid_res] = gt_res
    unit_archetypes[gid_res] = "collision_dropped_rescue"
    kept_res: list[int] = []
    dropped_res: list[int] = []
    drop_prob = 0.28 + 0.15 * collision_rate
    for t in gt_res:
        if rng.random() < drop_prob:
            dropped_res.append(t)
        else:
            kept_res.append(max(0, min(duration_samples - 1, t + rng.randint(-jitter_max, jitter_max))))
    kept_res.sort()
    for t in kept_res:
        spike_rows.append((t, pid_res, (ch_r, rng.randint(60, 95))))
    unit_qc[pid_res] = _make_clean_qc(
        rng,
        n_spikes=len(kept_res),
        snr=3.1,
        peak_channel=ch_r,
        pos_um=geom[ch_r],
        rp=0.025,
        presence=0.86,
        amp_cutoff=0.09,
    )
    root_unit_labels[pid_res] = "good"
    # Build rescue candidates: ~85% of dropped true spikes have high template_corr/SNR,
    # ~15% are too weak, PLUS injected false-positive noise spikes (some blocked by gate, a few borderline).
    rcands: list[dict[str, Any]] = []
    for t in dropped_res:
        if rng.random() < 0.85:
            rcands.append({
                "spike_time": max(0, min(duration_samples - 1, t + rng.randint(-2, 2))),
                "template_corr": round(rng.uniform(0.84, 0.96), 4),
                "snr": round(rng.uniform(2.5, 4.2), 3),
            })
        else:
            rcands.append({
                "spike_time": t,
                "template_corr": round(rng.uniform(0.55, 0.76), 4),
                "snr": round(rng.uniform(1.4, 2.0), 3),
            })
    # Add false-positive candidates (mostly rejected by correlation/SNR gate; a small realistic FDR ~3-5%).
    n_fp_noise = max(8, len(dropped_res) // 6)
    for idx_fp in range(n_fp_noise):
        fp_t = rng.randint(1000, duration_samples - 1000)
        if idx_fp < max(2, len(dropped_res) // 25):
            # Borderline FP that passes gate -> gives honest non-zero FDR!
            rcands.append({
                "spike_time": fp_t,
                "template_corr": round(rng.uniform(0.83, 0.86), 4),
                "snr": round(rng.uniform(2.25, 2.55), 3),
            })
        else:
            rcands.append({
                "spike_time": fp_t,
                "template_corr": round(rng.uniform(0.45, 0.78), 4),
                "snr": round(rng.uniform(1.2, 2.1), 3),
            })
    rcands.sort(key=lambda c: int(c["spike_time"]))
    rescue_candidates[pid_res] = rcands
    # 6. Pure noise / artifact clusters (2 units)
    for k in range(2):
        pid_n = _alloc_pred_uid()
        ch_n = 350 + k * 10
        n_ts = _gen_refractory_spike_train(rng, n_spikes=rng.randint(160, 320), duration_samples=duration_samples, sample_rate_hz=fs, min_isi_ms=0.2)
        for t in n_ts:
            spike_rows.append((t, pid_n, (ch_n, rng.randint(10, 30))))
        unit_qc[pid_n] = _make_noise_qc(rng, n_spikes=len(n_ts), peak_channel=ch_n, pos_um=geom[ch_n])
        root_unit_labels[pid_n] = "noise"

    # Build final aligned arrays preserving exact original row indices 0..N-1.
    row_ids = list(range(len(spike_rows)))
    times = [r[0] for r in spike_rows]
    clusters = [r[1] for r in spike_rows]
    fps = [r[2] for r in spike_rows]
    unit_id_map = {uid: uid * 3 + 1 for uid in sorted(unit_qc.keys())}

    session = PreCurationSession(
        session_id=session_id,
        split=split,
        stratum=benchmark_type,
        sorter=sorter,
        sample_rate_hz=fs,
        duration_samples=duration_samples,
        n_channels=384,
        spike_row_ids=row_ids,
        spike_times=times,
        spike_clusters=clusters,
        spike_fingerprints=fps,
        unit_qc=unit_qc,
        probe_geometry=geom,
        unit_id_map=unit_id_map,
        merge_candidates=merge_candidates,
        split_candidates=split_candidates,
        rerun_candidates=rerun_candidates,
        rescue_candidates=rescue_candidates,
        subject_id=subject_id,
        metadata={
            "benchmark_type": benchmark_type,
            "snr_db": snr_db,
            "drift_um_per_min": drift_rate,
            "collision_rate": collision_rate,
            "mode": "synthetic_corruption_fixture",
        },
    )

    truth_payload = {
        "session_id": session_id,
        "split": split,
        "gt_units": {str(k): v for k, v in sorted(gt_units.items())},
        "unit_archetypes": {str(k): v for k, v in sorted(unit_archetypes.items())},
        "root_unit_labels": {str(k): v for k, v in sorted(root_unit_labels.items())},
        "spike_row_ids": row_ids,
        "spike_times": times,
        "spike_fingerprints": [[int(a), int(b)] for a, b in fps],
    }
    truth_hash = sha256_json(truth_payload)

    if sealed_dir is not None and split == "holdout":
        safe_sealed_dir = assert_isolated_write_path(Path(sealed_dir))
        sealed_path = assert_isolated_write_path(safe_sealed_dir / f"{session_id}.truth.json")
        sealed_path.parent.mkdir(parents=True, exist_ok=True)
        sealed_path.write_text(json.dumps(truth_payload), encoding="utf-8")
        def _load_from_sealed(p: Path = sealed_path, expected_hash: str = truth_hash) -> GroundTruthTruthBundle:
            raw = json.loads(p.read_text(encoding="utf-8"))
            recomputed = sha256_json(raw)
            if recomputed != expected_hash:
                raise BenchmarkHygieneError(
                    f"Sealed truth file mutated on disk ({p.name}): expected {expected_hash[:12]}, got {recomputed[:12]}"
                )
            return GroundTruthTruthBundle(
                session_id=raw["session_id"],
                split=raw["split"],
                gt_units={int(k): [int(t) for t in v] for k, v in raw["gt_units"].items()},
                unit_archetypes={int(k): str(v) for k, v in raw["unit_archetypes"].items()},
                root_unit_labels={int(k): str(v) for k, v in raw["root_unit_labels"].items()},
                truth_hash=recomputed,
                spike_row_ids=[int(r) for r in raw["spike_row_ids"]] if "spike_row_ids" in raw else None,
                spike_times=[int(t) for t in raw["spike_times"]] if "spike_times" in raw else None,
                spike_fingerprints=[
                    (int(fp_pair[0]), int(fp_pair[1])) for fp_pair in raw["spike_fingerprints"]
                ]
                if "spike_fingerprints" in raw
                else None,
            )

        loader: Callable[[], GroundTruthTruthBundle] = _load_from_sealed
    else:
        bundle = GroundTruthTruthBundle(
            session_id=session_id,
            split=split,
            gt_units=gt_units,
            unit_archetypes=unit_archetypes,
            root_unit_labels=root_unit_labels,
            truth_hash=truth_hash,
            spike_row_ids=list(row_ids),
            spike_times=list(times),
            spike_fingerprints=list(fps),
        )
        loader = lambda b=bundle: b  # noqa: E731
    return GroundTruthCase(
        session=session,
        benchmark_type=benchmark_type,
        snr_db=snr_db,
        drift_um_per_min=drift_rate,
        collision_rate=collision_rate,
        truth_loader=loader,
        truth_hash_hint=truth_hash,
    )


def build_regime1_fixture_cases(
    *,
    split: str = "dev",
    sorters: Sequence[str] = SUPPORTED_SORTERS,
    benchmarks: Sequence[str] = REGIME1_BENCHMARKS,
    seed_offset: int = 0,
    sealed_dir: Optional[Path] = None,
) -> list[GroundTruthCase]:
    """Build deterministic 384-ch MEArec + hybrid Neuropixels fixture cohorts for `dev` or `holdout`.

    Uses strictly disjoint subjects and seeds between `dev` and `holdout` so zero
    recording fingerprints or subjects can straddle splits.
    """
    split_seed_base = 10000 if split == "dev" else 90000
    cases: list[GroundTruthCase] = []
    idx = 0
    for btype in benchmarks:
        for sorter in sorters:
            sid = f"r1-{split}-{btype}-{sorter}-{idx:02d}"
            subj = f"subj-r1-{split}-{idx:02d}"
            cases.append(
                _synthesize_regime1_case(
                    session_id=sid,
                    split=split,
                    subject_id=subj,
                    benchmark_type=btype,
                    sorter=sorter,
                    seed=split_seed_base + seed_offset + idx * 97,
                    sealed_dir=sealed_dir,
                )
            )
            idx += 1
    return cases


# ---------------------------------------------------------------------------
# Regime 1 Evaluation Harness
# ---------------------------------------------------------------------------


def _fit_unitrefine_for_session(
    *,
    target_session_id: str,
    target_split: str,
    target_fingerprint: str,
    target_subject_id: Optional[str],
    dev_cases: Sequence[GroundTruthCase],
    dev_truths: Mapping[str, GroundTruthTruthBundle],
    dev_fingerprints: Mapping[str, str],
) -> UnitRefineModel:
    """Train UnitRefine strictly without target-session, fingerprint, subject, or holdout leakage."""
    train_samples: list[tuple[Mapping[str, Any], str]] = []
    for case in dev_cases:
        if case.session.split != "dev":
            raise SplitLeakageError(f"Non-dev session {case.session.session_id!r} passed into calibration")
        cfp = dev_fingerprints[case.session.session_id]
        same_fp = cfp == target_fingerprint
        same_subj = bool(target_subject_id and case.session.subject_id == target_subject_id)
        if target_split == "holdout" and (same_fp or same_subj):
            raise SplitLeakageError(
                f"Calibration dev session {case.session.session_id!r} shares "
                f"{'fingerprint' if same_fp else 'subject_id'} with holdout target!"
            )
        if target_split == "dev" and (case.session.session_id == target_session_id or same_fp or same_subj):
            continue
        truth = dev_truths[case.session.session_id]
        for uid, qc in case.session.unit_qc.items():
            lbl = truth.root_unit_labels.get(uid)
            if lbl in ("good", "mua", "noise"):
                train_samples.append((qc, lbl))
    model = UnitRefineModel(calibrated_on_split="dev")
    if train_samples:
        model.fit(train_samples, source_split="dev")
    return model

def evaluate_regime1(
    *,
    split: str = "dev",
    unlock_holdout: bool = False,
    reason: str = "",
    store: Optional[RegimeStore] = None,
    guard: Optional[HoldoutGuard] = None,
    cases: Optional[Sequence[GroundTruthCase]] = None,
    dev_cases_for_calibration: Optional[Sequence[GroundTruthCase]] = None,
    arms: Sequence[str] = ALL_SEVEN_ARMS,
    include_mcp_policy_breakdown: bool = True,
    n_boot: int = 1000,
    n_perm: int = 5000,
    seed: int = 202611,
    sealed_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run full Regime 1 ground-truth evaluation under strict 3-blind holdout hygiene.

    CRITICAL HYGIENE INVARIANT:
      `guard.authorize_split(split, unlock=unlock_holdout, reason=reason)` is invoked
      *before* any holdout truth loader is ever called.
    """
    provenance = compute_scorer_provenance()
    if guard is None:
        if store is None:
            raise ValueError("Must supply either `store` or `guard`")
        guard = HoldoutGuard(store, provenance=provenance)
    else:
        store = guard.store

    # 1. Authorize split FIRST — aborts immediately if holdout is locked, BEFORE reading truth!
    guard.authorize_split(split, unlock=unlock_holdout, reason=reason)

    # 2. Construct or receive cases and validate strict split isolation.
    eval_cases = list(cases) if cases is not None else build_regime1_fixture_cases(split=split, sealed_dir=sealed_dir)
    if not eval_cases:
        raise ValueError("Regime 1 evaluation requires at least one case")
    for c in eval_cases:
        if c.session.split != split:
            raise SplitLeakageError(
                f"Case {c.session.session_id!r} has split={c.session.split!r}, expected {split!r}"
            )
    sealed_sids = [c.session.session_id for c in eval_cases] if split == "holdout" else []

    with guard.holdout_transaction(
        regime="regime1_ground_truth",
        split=split,
        unlock=unlock_holdout,
        reason=reason,
        n_sessions=len(eval_cases),
        sealed_session_ids=sealed_sids,
    ):
        return _evaluate_regime1_inner(
            split=split,
            unlock_holdout=unlock_holdout,
            reason=reason,
            store=store,
            guard=guard,
            provenance=provenance,
            eval_cases=eval_cases,
            dev_cases_for_calibration=dev_cases_for_calibration,
            arms=arms,
            include_mcp_policy_breakdown=include_mcp_policy_breakdown,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
            sealed_sids=sealed_sids,
        )


def _evaluate_regime1_inner(
    *,
    split: str,
    unlock_holdout: bool,
    reason: str,
    store: RegimeStore,
    guard: HoldoutGuard,
    provenance: dict[str, str],
    eval_cases: list[GroundTruthCase],
    dev_cases_for_calibration: Optional[Sequence[GroundTruthCase]],
    arms: Sequence[str],
    include_mcp_policy_breakdown: bool,
    n_boot: int,
    n_perm: int,
    seed: int,
    sealed_sids: list[str],
) -> dict[str, Any]:
    # Load & register dev calibration sessions strictly from dev split.
    if dev_cases_for_calibration is not None:
        for c in dev_cases_for_calibration:
            if c.session.split != "dev":
                raise SplitLeakageError(
                    f"Non-dev case {c.session.session_id!r} supplied in dev_cases_for_calibration"
                )
        cal_dev_cases = list(dev_cases_for_calibration)
    elif split == "dev":
        cal_dev_cases = list(eval_cases)
    else:
        cal_dev_cases = build_regime1_fixture_cases(split="dev")

    dev_truths: dict[str, GroundTruthTruthBundle] = {}
    dev_fingerprints: dict[str, str] = {}
    for c in cal_dev_cases:
        cfp = compute_recording_fingerprint(
            sample_rate_hz=c.session.sample_rate_hz,
            n_channels=c.session.n_channels,
            duration_samples=c.session.duration_samples,
            spike_times=c.session.spike_times,
            probe_geometry=c.session.probe_geometry,
        )
        dev_fingerprints[c.session.session_id] = cfp
        dt_bundle = guard.load_truth("dev", c.truth_loader)
        if dt_bundle.split != "dev":
            raise SplitLeakageError(f"Calibration truth {dt_bundle.session_id!r} has split={dt_bundle.split!r}")
        dev_truths[c.session.session_id] = dt_bundle
        store.register_session(
            session_id=c.session.session_id,
            regime="regime1_ground_truth",
            split="dev",
            recording_fingerprint=cfp,
            subject_id=c.session.subject_id,
            sorter=c.session.sorter,
            n_spikes=len(c.session.spike_times),
            n_roots=len(c.session.unit_qc),
            n_channels=c.session.n_channels,
            truth_hash=dt_bundle.truth_hash,
        )

    # 3. Register evaluation sessions in DB (enforcing zero cross-split fingerprint/subject leakage).
    eval_truths: dict[str, GroundTruthTruthBundle] = {}
    fingerprints: dict[str, str] = {}
    for c in eval_cases:
        fp = compute_recording_fingerprint(
            sample_rate_hz=c.session.sample_rate_hz,
            n_channels=c.session.n_channels,
            duration_samples=c.session.duration_samples,
            spike_times=c.session.spike_times,
            probe_geometry=c.session.probe_geometry,
        )
        fingerprints[c.session.session_id] = fp
        truth = guard.load_truth(split, c.truth_loader, unlock=unlock_holdout, reason=reason)
        if truth.split != split:
            raise SplitLeakageError(
                f"Loaded truth {truth.session_id!r} has split={truth.split!r}, expected {split!r}"
            )
        eval_truths[c.session.session_id] = truth
        reg_sid = (
            c.session.session_id
            if split == "dev"
            else "h-" + sha256_json({"sid": c.session.session_id, "fp": fp})[:12]
        )
        store.register_session(
            session_id=reg_sid,
            regime="regime1_ground_truth",
            split=split,
            recording_fingerprint=fp,
            subject_id=c.session.subject_id,
            sorter=c.session.sorter,
            n_spikes=len(c.session.spike_times),
            n_roots=len(c.session.unit_qc),
            n_channels=c.session.n_channels,
            truth_hash=truth.truth_hash,
        )

    arm_list = list(arms)
    if include_mcp_policy_breakdown and "sorrel_mcp" in arm_list:
        for extra in ("sorrel_mcp_propose_only", "sorrel_mcp_direct"):
            if extra not in arm_list:
                arm_list.append(extra)

    # 4. Evaluate all arms on identical pre-curation roots.
    per_arm_session_scores: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_list}
    per_arm_rescue: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_list}

    for case in eval_cases:
        sess = case.session
        truth = eval_truths[sess.session_id]
        expected_root_hash = sess.root_state_hash()
        delta_samples = max(1, int(round(0.0004 * sess.sample_rate_hz)))  # 0.4 ms standard tolerance

        # Validate session spike row alignment against truth bundle's expected row order (v7 guard!).
        validate_spike_alignment(
            pred_row_ids=sess.spike_row_ids,
            pred_times=sess.spike_times,
            gt_row_ids=truth.spike_row_ids if truth.spike_row_ids is not None else sess.spike_row_ids,
            gt_times=truth.spike_times if truth.spike_times is not None else sess.spike_times,
            pred_fingerprints=sess.spike_fingerprints,
            gt_fingerprints=truth.spike_fingerprints if truth.spike_fingerprints is not None else sess.spike_fingerprints,
        )

        # Fit UnitRefine strictly without session, fingerprint, subject, or holdout leakage.
        ur_model = _fit_unitrefine_for_session(
            target_session_id=sess.session_id,
            target_split=split,
            target_fingerprint=fingerprints[sess.session_id],
            target_subject_id=sess.subject_id,
            dev_cases=cal_dev_cases,
            dev_truths=dev_truths,
            dev_fingerprints=dev_fingerprints,
        )
        for arm in arm_list:
            outcome: ArmOutcome = run_arm(
                arm,
                sess,
                unitrefine_model=ur_model,
                mcp_policy="ProposeOnly" if arm == "sorrel_mcp_propose_only" else "Direct",
                enable_rescue=(arm == "sorrel_mcp_rehome_rerun"),
            )
            if outcome.root_state_hash != expected_root_hash:
                raise AlignmentError(
                    f"Arm {arm!r} saw mutated root_state_hash on {sess.session_id!r}"
                )

            sc: GroundTruthScore = score_ground_truth_curation(
                gt_units=truth.gt_units,
                pred_units=outcome.unit_spike_times,
                pred_labels=outcome.unit_labels,
                delta_samples=delta_samples,
                match_mode="spike_time_tolerance",
                accuracy_threshold=0.8,
            )
            metrics_dict = sc.to_dict()
            rescue_dict = None
            if outcome.pre_rescue_unit_times is not None:
                rescue_dict = score_rescue(
                    gt_units=truth.gt_units,
                    pre_rescue_units=outcome.pre_rescue_unit_times,
                    post_rescue_units=outcome.unit_spike_times,
                    rescued_spikes_by_unit=outcome.rescued_spikes_by_unit,
                    pred_labels_post=outcome.unit_labels,
                    pred_labels_pre=outcome.pre_rescue_unit_labels,
                    delta_samples=delta_samples,
                    accuracy_threshold=0.8,
                )
                per_arm_rescue[arm].append({
                    "session_id": sess.session_id,
                    "stratum": sess.stratum,
                    **rescue_dict,
                })
            per_arm_session_scores[arm].append({
                "session_id": sess.session_id,
                "stratum": sess.stratum,
                "benchmark_type": case.benchmark_type,
                "sorter": sess.sorter,
                "calibrated_on_split": outcome.calibrated_on_split,
                "policy": outcome.policy,
                "proposals_telemetry": outcome.proposals_telemetry,
                "metrics": metrics_dict,
                "rescue": rescue_dict,
            })

            if split == "dev":
                receipt = RunReceipt(
                    receipt_id=f"r1-{uuid.uuid4().hex[:12]}",
                    timestamp_utc=utc_now_iso(),
                    regime="regime1_ground_truth",
                    split="dev",
                    arm=arm,
                    session_id=sess.session_id,
                    recording_fingerprint=fingerprints[sess.session_id],
                    root_state_hash=expected_root_hash,
                    scorer_version=provenance["scorer_version"],
                    scorer_sha256=provenance["scorer_sha256"],
                    sorrel_rev=provenance["sorrel_rev"],
                    calibrated_on_split=outcome.calibrated_on_split,
                    metrics={k: v for k, v in metrics_dict.items() if k != "unit_matches"},
                    metadata={
                        "benchmark_type": case.benchmark_type,
                        "sorter": sess.sorter,
                        "policy": outcome.policy,
                        "rescue": rescue_dict,
                        "config_provenance": outcome.config_provenance,
                    },
                )
                store.record_receipt(receipt)

    # 5. Aggregate metrics with stratified bootstrap 95% CIs across sessions.
    key_metrics = (
        "sua_discovery_recall_08",
        "sua_discovery_precision_08",
        "sua_discovery_f1_08",
        "spike_precision_macro",
        "spike_recall_macro",
        "spike_f1_macro",
        "spike_precision_micro",
        "spike_recall_micro",
        "spike_f1_micro",
        "false_merge_rate",
        "oversplit_fragmentation_index",
    )

    arm_summaries: dict[str, Any] = {}
    tidy_rows: list[dict[str, Any]] = []
    for arm_idx, arm in enumerate(arm_list):
        rows = per_arm_session_scores[arm]
        strata = [r["stratum"] for r in rows]
        agg_metrics: dict[str, Any] = {}
        for m_idx, mname in enumerate(key_metrics):
            vals = [float(r["metrics"][mname]) for r in rows]
            agg_metrics[mname] = stratified_bootstrap_ci(
                vals, strata, n_boot=n_boot, seed=seed + arm_idx * 31 + m_idx
            )

        rescue_summary = None
        if per_arm_rescue[arm]:
            rrows = per_arm_rescue[arm]
            rstrata = [r["stratum"] for r in rrows]
            rescue_summary = {
                "rescue_recall": stratified_bootstrap_ci(
                    [float(r["rescue_recall"]) for r in rrows], rstrata, n_boot=n_boot, seed=seed + 701
                ),
                "rescue_fdr": stratified_bootstrap_ci(
                    [float(r["rescue_fdr"]) for r in rrows], rstrata, n_boot=n_boot, seed=seed + 702
                ),
                "total_units_promoted_above_08": sum(int(r["units_promoted_above_08"]) for r in rrows),
                "total_rescued_tp": sum(int(r["n_rescued_tp"]) for r in rrows),
                "total_rescued_fp": sum(int(r["n_rescued_fp"]) for r in rrows),
                "total_dropped_gt_spikes": sum(int(r["n_dropped_gt_spikes"]) for r in rrows),
            }

        arm_summaries[arm] = {
            "n_sessions": len(rows),
            "calibrated_on_split": rows[0]["calibrated_on_split"],
            "policy": rows[0]["policy"],
            "metrics": agg_metrics,
            "rescue": rescue_summary,
        }

        tidy_rows.append({
            "panel": "A_regime1_ground_truth",
            "regime": "regime1_ground_truth",
            "execution_mode": eval_cases[0].session.metadata.get("mode", "synthetic_corruption_fixture"),
            "split": split,
            "arm": arm,
            "n_sessions": len(rows),
            "sua_discovery_recall_08": agg_metrics["sua_discovery_recall_08"]["point_estimate"],
            "sua_discovery_recall_08_ci_lo": agg_metrics["sua_discovery_recall_08"]["ci_lo"],
            "sua_discovery_recall_08_ci_hi": agg_metrics["sua_discovery_recall_08"]["ci_hi"],
            "spike_f1_macro": agg_metrics["spike_f1_macro"]["point_estimate"],
            "spike_f1_macro_ci_lo": agg_metrics["spike_f1_macro"]["ci_lo"],
            "spike_f1_macro_ci_hi": agg_metrics["spike_f1_macro"]["ci_hi"],
            "spike_precision_macro": agg_metrics["spike_precision_macro"]["point_estimate"],
            "spike_recall_macro": agg_metrics["spike_recall_macro"]["point_estimate"],
            "false_merge_rate": agg_metrics["false_merge_rate"]["point_estimate"],
            "oversplit_fragmentation_index": agg_metrics["oversplit_fragmentation_index"]["point_estimate"],
            "rescue_recall": rescue_summary["rescue_recall"]["point_estimate"] if rescue_summary else None,
            "rescue_fdr": rescue_summary["rescue_fdr"]["point_estimate"] if rescue_summary else None,
        })

    # 6. Paired permutation tests (comparing candidate arms against baselines on exact paired sessions).
    pairwise_tests: list[dict[str, Any]] = []
    comparisons = [
        ("bombcell", "sorrel_mcp"),
        ("unitrefine", "sorrel_mcp"),
        ("bombcell_unitrefine", "sorrel_mcp"),
        ("sorrel_auto", "sorrel_mcp"),
        ("sorrel_mcp", "sorrel_mcp_rehome_rerun"),
        ("bombcell_unitrefine", "sorrel_mcp_rehome_rerun"),
    ]
    raw_pvals: list[float] = []
    for c_idx, (base_arm, cand_arm) in enumerate(comparisons):
        if base_arm not in per_arm_session_scores or cand_arm not in per_arm_session_scores:
            continue
        base_rows = per_arm_session_scores[base_arm]
        cand_rows = per_arm_session_scores[cand_arm]
        ids_a = [r["session_id"] for r in base_rows]
        ids_b = [r["session_id"] for r in cand_rows]
        for metric_name in ("sua_discovery_recall_08", "spike_f1_macro"):
            va = [float(r["metrics"][metric_name]) for r in base_rows]
            vb = [float(r["metrics"][metric_name]) for r in cand_rows]
            pt = paired_permutation_test(
                va, vb, pair_ids_a=ids_a, pair_ids_b=ids_b, n_perm=n_perm, seed=seed + 900 + c_idx
            )
            raw_pvals.append(float(pt["p_value"]))
            pairwise_tests.append({
                "baseline_arm": base_arm,
                "candidate_arm": cand_arm,
                "metric": metric_name,
                **pt,
            })

    adj_pvals = holm_bonferroni_adjust(raw_pvals)
    for row, p_adj in zip(pairwise_tests, adj_pvals):
        row["p_value_holm"] = p_adj

    # 7. If holdout, append immutable audit ledger entry with paired aggregates ONLY (no session IDs!).
    holdout_audit_entry = None
    if split == "holdout":
        agg_payload = {
            "arms": {
                arm: {
                    "sua_discovery_recall_08": arm_summaries[arm]["metrics"]["sua_discovery_recall_08"],
                    "spike_f1_macro": arm_summaries[arm]["metrics"]["spike_f1_macro"],
                    "false_merge_rate": arm_summaries[arm]["metrics"]["false_merge_rate"],
                    "oversplit_fragmentation_index": arm_summaries[arm]["metrics"]["oversplit_fragmentation_index"],
                }
                for arm in arm_list
            },
            "pairwise_tests": pairwise_tests,
        }
        assert_no_holdout_leak_in_payload(agg_payload, sealed_sids)
        holdout_audit_entry = guard.record_holdout_evaluation(
            regime="regime1_ground_truth",
            unlock=unlock_holdout,
            reason=reason,
            baseline_arm="bombcell_unitrefine" if "bombcell_unitrefine" in arm_summaries else arm_list[0],
            candidate_arm="sorrel_mcp_rehome_rerun" if "sorrel_mcp_rehome_rerun" in arm_summaries else arm_list[-1],
            n_sessions=len(eval_cases),
            aggregate=agg_payload,
            sealed_session_ids=sealed_sids,
        )

    result: dict[str, Any] = {
        "regime": "regime1_ground_truth",
        "execution_mode": eval_cases[0].session.metadata.get("mode", "synthetic_corruption_fixture"),
        "split": split,
        "provenance": provenance,
        "spikeinterface_capabilities": probe_spikeinterface_capabilities(),
        "n_sessions": len(eval_cases),
        "sorters": sorted({c.session.sorter for c in eval_cases}),
        "benchmarks": sorted({c.benchmark_type for c in eval_cases}),
        "arms": arm_summaries,
        "pairwise_tests": pairwise_tests,
        "tidy_rows": tidy_rows,
        "holdout_audit_entry": holdout_audit_entry,
    }
    if split == "holdout":
        assert_no_holdout_leak_in_payload(result, sealed_sids)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regime 1 — Biophysical (384-ch MEArec) & Hybrid-Injected Neuropixels Ground Truth"
    )
    add_holdout_cli_args(parser)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--n-boot", type=int, default=1000, help="Stratified bootstrap replicates")
    parser.add_argument("--n-perm", type=int, default=5000, help="Paired permutation replicates")
    args = parser.parse_args(argv)

    store = RegimeStore(args.db)
    guard = HoldoutGuard(store)
    summary = evaluate_regime1(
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
