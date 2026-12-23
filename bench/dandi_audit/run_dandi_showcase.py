#!/usr/bin/env python3
"""Non-Destructive Public DANDI Archive Audit Showcase Runner.

Audits a curated manifest of well-chunked public extracellular Dandisets
(units-accessible NWB/Zarr assets), enforcing all three mandatory double-verification
gates BEFORE flagging any unit issue:
  - Gate 1: Sample-clock scaling verification (blocks LFP-clock traps like 1250 Hz vs 20 kHz)
  - Gate 2: Multi-segment epoch boundary & exact exposure verification (prevents naive
            span under/over-estimation and false silent-dropout flags on inter-epoch gaps)
  - Gate 3: Multi-shank / multi-probe concatenation vs genuine `<0.5 ms` duplicate-spike
            sorting artifact discrimination

Emits:
  - Per-asset non-destructive local `.sorrel` overlay journals
  - Per-asset `curation_audit.json` cards pinned to exact DANDI asset SHA-256 / ETag
  - `dandi_audit.json` prevalence summary matching Figure 5 inputs (duplicate spikes,
    refractory-contaminated `"good"` units, silent-dropout epochs, high-similarity
    over-split drift pairs, plus gate-suppression funnel & Wilson 95% CIs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.dandi_audit"

from bench.regimes.hygiene import assert_isolated_write_path, sha256_file, utc_now_iso

from . import AUDITOR_VERSION, DANDI_AUDIT_SCHEMA_VERSION
from .gates import (
    compute_multisegment_refractory_metrics,
    detect_intra_epoch_silent_dropout,
    verify_duplicate_vs_multishank,
    verify_sample_clock_scaling,
)
from .manifest import CURATED_DANDI_MANIFEST, DandiAssetManifestEntry, fetch_dandi_asset_metadata_live

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
from .overlay import write_non_destructive_overlay


@dataclass
class DandiAssetPayload:
    """In-memory units-accessible extracellular NWB/Zarr payload ready for gated audit."""

    manifest: DandiAssetManifestEntry
    inferred_rate_hz: Optional[float]
    declared_ap_rate_hz: Optional[float]
    declared_lfp_rate_hz: Optional[float]
    units_resolution_hz: Optional[float]
    declared_duration_s: float
    n_channels: int
    epochs_s: list[tuple[float, float]]
    unit_spike_times_s: dict[int, list[float]]
    unit_labels: dict[int, str]
    unit_probe_ids: dict[int, list[str]]
    unit_shank_ids: dict[int, list[int]]
    unit_spike_probe_ids: dict[int, Optional[list[str]]] = field(default_factory=dict)
    unit_spike_shank_ids: dict[int, Optional[list[int]]] = field(default_factory=dict)
    unit_footprint_span_um: dict[int, float] = field(default_factory=dict)
    drift_pair_candidates: list[dict[str, Any]] = field(default_factory=list)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[Optional[float], Optional[float]]:
    """Exact Wilson score 95% confidence interval for a binomial proportion `k / n`.

    Returns `(None, None)` when `n == 0` (unavailable interval) and raises `ValueError`
    if `k < 0` or `k > n`!
    """
    if n < 0:
        raise ValueError(f"wilson_ci requires n >= 0, got n={n}")
    if n == 0:
        return None, None
    if k < 0 or k > n:
        raise ValueError(f"wilson_ci requires 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)

def _compute_auditor_sha256() -> str:
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(AUDITOR_VERSION.encode("utf-8"))
    for name in ("manifest.py", "gates.py", "overlay.py", "run_dandi_showcase.py"):
        p = here / name
        if p.is_file():
            h.update(b"\0")
            h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Deterministic Self-Contained DANDI Archive Audit Fixtures (Offline CI)
# ---------------------------------------------------------------------------


def _gen_epoch_spikes(
    rng: random.Random,
    epochs_s: Sequence[tuple[float, float]],
    rate_hz: float,
    fs_hz: float,
    *,
    min_isi_s: float = 0.002,
    dropout_epoch: Optional[int] = None,
    dropout_window_frac: Optional[tuple[float, float]] = None,
) -> list[float]:
    """Generate discretized spike timestamps strictly inside recorded epochs."""
    dt_step = 1.0 / fs_hz
    times: list[float] = []
    for ep_idx, (lo, hi) in enumerate(epochs_s):
        dur = hi - lo
        n_est = max(10, int(round(rate_hz * dur)))
        step = max(min_isi_s, dur / max(1, n_est))
        cur = lo + rng.uniform(0.01, min(0.2, step))
        drop_lo = drop_hi = None
        if dropout_epoch == ep_idx and dropout_window_frac is not None:
            drop_lo = lo + dur * dropout_window_frac[0]
            drop_hi = lo + dur * dropout_window_frac[1]
        while cur < hi - dt_step:
            cur += max(min_isi_s, rng.expovariate(max(0.1, rate_hz)))
            # Snap strictly onto sample grid 1 / fs_hz!
            snapped = round(cur * fs_hz) / fs_hz
            if snapped >= hi:
                break
            if drop_lo is not None and drop_lo <= snapped <= drop_hi:
                continue
            times.append(snapped)
            cur = snapped
    times.sort()
    return times


def build_curated_dandi_fixtures(seed: int = 202699) -> list[DandiAssetPayload]:
    """Build deterministic extracellular DANDI fixtures exercising every gate & issue class.

    Specifically covers:
      1. `000939 / sub-A5801`: Clean 20 kHz recording with genuine <0.5 ms duplicate spikes,
         1 refractory-contaminated `"good"` unit, and 1 over-split drift pair.
      2. `000939 / sub-A3711`: Multi-segment recording (two 120 s epochs separated by a
         900 s unrecorded sleep gap!) verifying Gate 2:
           - Inter-epoch unrecorded 900 s gap is NOT falsely flagged as silent dropout!
           - True multi-segment exposure exposes a refractory-contaminated `"good"` unit
             whose contamination would be underestimated by 4.75x under naive `t_max - t_min`!
      3. `000067 / sub-EE`: LFP-vs-AP sample-clock trap (`inferred_rate_hz=1250 Hz` from LFP
         series while spikes have 20 kHz discretization!) -> Gate 1 BLOCKS flagging cleanly!
      4. `000409 / IBL NP1 Zarr`: 30 kHz Neuropixels Zarr with genuine duplicate spikes,
         refractory-contaminated `"good"` units, intra-epoch silent dropout, and drift pairs.
      5. `000021 / Allen 6-probe NP1`: Intentional multi-probe / multi-shank concatenated unit
         with `<0.5 ms` cross-probe coincidences -> Gate 3 SUPPRESSES false-positive duplicate flag,
         while STILL catching a genuine same-shank duplicate unit in the same recording!
      6. `000576 / Human intracranial Zarr`: 32 kHz microwire recording with intra-epoch
         electrode-dropout silent gap + refractory-contaminated `"good"` unit.
    """
    rng = random.Random(seed)
    payloads: list[DandiAssetPayload] = []

    for entry in CURATED_DANDI_MANIFEST:
        did = entry.dandiset_id
        aid = entry.asset_id

        if did == "000939" and "A5801" in aid:
            fs = 20000.0
            epochs = [(0.0, 240.0)]
            units: dict[int, list[float]] = {}
            labels: dict[int, str] = {}
            u_probes: dict[int, list[str]] = {}
            u_shanks: dict[int, list[int]] = {}
            # 12 clean good units
            for u in range(1, 13):
                units[u] = _gen_epoch_spikes(rng, epochs, rate_hz=rng.uniform(3.0, 8.0), fs_hz=fs)
                labels[u] = "good"
                u_probes[u] = ["probe0"]
                u_shanks[u] = [u % 4]
            # Unit 13: genuine <0.5 ms sorting duplicate-spike artifact (same shank, +0.15 ms echoes)
            base_ts = _gen_epoch_spikes(rng, epochs, rate_hz=4.0, fs_hz=fs)
            dup_echoes = [round((t + 0.00015) * fs) / fs for t in base_ts[::12] if t + 0.00015 < 240.0]
            units[13] = sorted(base_ts + dup_echoes)
            labels[13] = "good"
            u_probes[13] = ["probe0"]
            u_shanks[13] = [1]
            # Unit 14: refractory-contaminated "good" unit (two merged neurons -> high RPV)
            u14_a = _gen_epoch_spikes(rng, epochs, rate_hz=7.0, fs_hz=fs)
            u14_b = _gen_epoch_spikes(rng, epochs, rate_hz=6.5, fs_hz=fs)
            units[14] = sorted(u14_a + u14_b)
            labels[14] = "good"
            u_probes[14] = ["probe0"]
            u_shanks[14] = [2]
            # Units 15 & 16: over-split drift pair (early vs late halves, same shank)
            full_drift = _gen_epoch_spikes(rng, epochs, rate_hz=5.0, fs_hz=fs)
            units[15] = [t for t in full_drift if t < 120.0]
            units[16] = [t for t in full_drift if t >= 120.0]
            labels[15] = "good"
            labels[16] = "good"
            u_probes[15] = u_probes[16] = ["probe0"]
            u_shanks[15] = u_shanks[16] = [3]

            payloads.append(DandiAssetPayload(
                manifest=entry,
                inferred_rate_hz=fs,
                declared_ap_rate_hz=fs,
                declared_lfp_rate_hz=1250.0,
                units_resolution_hz=fs,
                declared_duration_s=240.0,
                n_channels=64,
                epochs_s=epochs,
                unit_spike_times_s=units,
                unit_labels=labels,
                unit_probe_ids=u_probes,
                unit_shank_ids=u_shanks,
                drift_pair_candidates=[{
                    "unit_a": 15,
                    "unit_b": 16,
                    "same_probe_and_shank": True,
                    "dist_um": 24.0,
                    "template_cosine": 0.94,
                    "presence_complement": 0.88,
                    "ccg_dip_z": -2.8,
                    "ccg_sync_z": 0.2,
                }],
            ))

        elif did == "000939" and "A3711" in aid:
            # Multi-segment recording: two 120s epochs separated by a 900s unrecorded break!
            # Naive span = 1140s vs true recorded exposure = 240s (4.75x exposure inflation!).
            # Because Hill/Llobet contamination scales as x = v * T / (N^2 * tau_r), naive T=1140s
            # OVERESTIMATES contamination by 4.75x and falsely flags clean multi-segment units!
            fs = 20000.0
            epochs = [(0.0, 120.0), (1020.0, 1140.0)]
            units = {}
            labels = {}
            u_probes = {}
            u_shanks = {}
            # 9 clean good units active in BOTH epochs (900s unrecorded gap MUST NOT flag silent dropout!)
            for u in range(1, 10):
                units[u] = _gen_epoch_spikes(rng, epochs, rate_hz=rng.uniform(4.0, 7.0), fs_hz=fs)
                labels[u] = "good"
                u_probes[u] = ["probe0"]
                u_shanks[u] = [u % 4]
            # Unit 10: CLEAN good unit with 2 minor 1.0 ms violations (~2000 spikes across 240s):
            # True multi-segment RPV is ~0.045 (CLEAN <= 0.10), whereas naive 1140s span falsely
            # inflates RPV by 4.75x to ~0.25 (> 0.10)! Gate 2 SAVES this unit from a false positive!
            clean10 = _gen_epoch_spikes(rng, epochs, rate_hz=8.5, fs_hz=fs)
            minor_viols = [round((clean10[k] + 0.0010) * fs) / fs for k in (20, 80)]
            units[10] = sorted(clean10 + minor_viols)
            labels[10] = "good"
            u_probes[10] = ["probe0"]
            u_shanks[10] = [1]
            # Unit 11: GENUINELY contaminated "good" unit whose true multi-segment RPV is > 0.20!
            c_a = _gen_epoch_spikes(rng, epochs, rate_hz=8.0, fs_hz=fs)
            c_b = _gen_epoch_spikes(rng, epochs, rate_hz=6.5, fs_hz=fs)
            units[11] = sorted(c_a + c_b)
            labels[11] = "good"
            u_probes[11] = ["probe0"]
            u_shanks[11] = [0]

            payloads.append(DandiAssetPayload(
                manifest=entry,
                inferred_rate_hz=fs,
                declared_ap_rate_hz=fs,
                declared_lfp_rate_hz=1250.0,
                units_resolution_hz=fs,
                declared_duration_s=1140.0,
                n_channels=64,
                epochs_s=epochs,
                unit_spike_times_s=units,
                unit_labels=labels,
                unit_probe_ids=u_probes,
                unit_shank_ids=u_shanks,
            ))

        elif did == "000067":
            # Known LFP-vs-AP sample-clock trap: inferred 1250 Hz LFP series while spikes are 20 kHz!
            # Gate 1 MUST block all issue flags on this asset!
            true_fs = 20000.0
            epochs = [(0.0, 180.0)]
            units = {}
            labels = {}
            u_probes = {}
            u_shanks = {}
            for u in range(1, 9):
                ts = _gen_epoch_spikes(rng, epochs, rate_hz=5.0, fs_hz=true_fs)
                # Include sub-0.2ms step that proves true clock >> 1250 Hz (0.8 ms period)
                ts.append(round((ts[10] + 0.0001) * true_fs) / true_fs)
                ts.sort()
                units[u] = ts
                labels[u] = "good"
                u_probes[u] = ["probe0"]
                u_shanks[u] = [0]
            payloads.append(DandiAssetPayload(
                manifest=entry,
                inferred_rate_hz=1250.0,
                declared_ap_rate_hz=None,
                declared_lfp_rate_hz=1250.0,
                units_resolution_hz=None,
                declared_duration_s=180.0,
                n_channels=64,
                epochs_s=epochs,
                unit_spike_times_s=units,
                unit_labels=labels,
                unit_probe_ids=u_probes,
                unit_shank_ids=u_shanks,
            ))

        elif did == "000409":
            fs = 30000.0
            epochs = [(0.0, 300.0)]
            units = {}
            labels = {}
            u_probes = {}
            u_shanks = {}
            for u in range(1, 17):
                units[u] = _gen_epoch_spikes(rng, epochs, rate_hz=rng.uniform(3.0, 9.0), fs_hz=fs)
                labels[u] = "good" if u <= 14 else "mua"
                u_probes[u] = ["probe0"]
                u_shanks[u] = [0]
            # Unit 17: genuine intra-epoch silent dropout (65 s dead silence inside 300 s epoch!)
            units[17] = _gen_epoch_spikes(
                rng, epochs, rate_hz=6.0, fs_hz=fs, dropout_epoch=0, dropout_window_frac=(0.40, 0.65)
            )
            labels[17] = "good"
            u_probes[17] = ["probe0"]
            u_shanks[17] = [0]
            # Unit 18: genuine zero-lag duplicate spikes
            base18 = _gen_epoch_spikes(rng, epochs, rate_hz=4.5, fs_hz=fs)
            units[18] = sorted(base18 + base18[::15])
            labels[18] = "good"
            u_probes[18] = ["probe0"]
            u_shanks[18] = [0]
            # Unit 19: refractory-contaminated "good" unit
            u19a = _gen_epoch_spikes(rng, epochs, rate_hz=8.0, fs_hz=fs)
            u19b = _gen_epoch_spikes(rng, epochs, rate_hz=7.5, fs_hz=fs)
            units[19] = sorted(u19a + u19b)
            labels[19] = "good"
            u_probes[19] = ["probe0"]
            u_shanks[19] = [0]
            # Units 20 & 21: high-similarity over-split drift pair
            drift20 = _gen_epoch_spikes(rng, epochs, rate_hz=5.5, fs_hz=fs)
            units[20] = [t for t in drift20 if t < 155.0]
            units[21] = [t for t in drift20 if t >= 155.0]
            labels[20] = labels[21] = "good"
            u_probes[20] = u_probes[21] = ["probe0"]
            u_shanks[20] = u_shanks[21] = [0]

            payloads.append(DandiAssetPayload(
                manifest=entry,
                inferred_rate_hz=fs,
                declared_ap_rate_hz=fs,
                declared_lfp_rate_hz=2500.0,
                units_resolution_hz=fs,
                declared_duration_s=300.0,
                n_channels=384,
                epochs_s=epochs,
                unit_spike_times_s=units,
                unit_labels=labels,
                unit_probe_ids=u_probes,
                unit_shank_ids=u_shanks,
                drift_pair_candidates=[{
                    "unit_a": 20,
                    "unit_b": 21,
                    "same_probe_and_shank": True,
                    "dist_um": 32.0,
                    "template_cosine": 0.92,
                    "presence_complement": 0.91,
                    "ccg_dip_z": -3.1,
                    "ccg_sync_z": -0.3,
                }],
            ))

        elif did == "000021":
            # Multi-probe Allen Neuropixels session exercising Gate 3!
            fs = 30000.0
            epochs = [(0.0, 240.0)]
            units = {}
            labels = {}
            u_probes = {}
            u_shanks = {}
            u_spk_probes: dict[int, Optional[list[str]]] = {}
            u_spk_shanks: dict[int, Optional[list[int]]] = {}
            u_span: dict[int, float] = {}
            for u in range(1, 13):
                units[u] = _gen_epoch_spikes(rng, epochs, rate_hz=rng.uniform(3.0, 7.0), fs_hz=fs)
                labels[u] = "good"
                u_probes[u] = [f"probe{u % 6}"]
                u_shanks[u] = [0]
                u_span[u] = 60.0
            # Unit 13: INTENTIONAL multi-probe concatenated population event table (probeA + probeB
            # have exact simultaneous/sub-0.5ms spikes across distinct probes!)
            # Gate 3 MUST recognize this as multi-probe concatenation and SUPPRESS false duplicate flag!
            pa_ts = _gen_epoch_spikes(rng, epochs, rate_hz=4.0, fs_hz=fs)
            pb_ts = [round((t + 0.0001) * fs) / fs for t in pa_ts[::4] if t + 0.0001 < 240.0]
            combined_13 = [(t, "probeA", 0) for t in pa_ts] + [(t, "probeB", 1) for t in pb_ts]
            combined_13.sort(key=lambda x: x[0])
            units[13] = [x[0] for x in combined_13]
            u_spk_probes[13] = [x[1] for x in combined_13]
            u_spk_shanks[13] = [x[2] for x in combined_13]
            labels[13] = "good"
            u_probes[13] = ["probeA", "probeB"]
            u_shanks[13] = [0, 1]
            u_span[13] = 2400.0

            # Unit 14: Genuine same-probe, same-shank <0.5 ms sorting duplicate artifact!
            p14 = _gen_epoch_spikes(rng, epochs, rate_hz=4.5, fs_hz=fs)
            d14 = [round((t + 0.0002) * fs) / fs for t in p14[::10] if t + 0.0002 < 240.0]
            units[14] = sorted(p14 + d14)
            labels[14] = "good"
            u_probes[14] = ["probeC"]
            u_shanks[14] = [0]
            u_span[14] = 55.0

            payloads.append(DandiAssetPayload(
                manifest=entry,
                inferred_rate_hz=fs,
                declared_ap_rate_hz=fs,
                declared_lfp_rate_hz=2500.0,
                units_resolution_hz=fs,
                declared_duration_s=240.0,
                n_channels=384,
                epochs_s=epochs,
                unit_spike_times_s=units,
                unit_labels=labels,
                unit_probe_ids=u_probes,
                unit_shank_ids=u_shanks,
                unit_spike_probe_ids=u_spk_probes,
                unit_spike_shank_ids=u_spk_shanks,
                unit_footprint_span_um=u_span,
                # Also include a bogus cross-probe drift pair candidate -> MUST be rejected!
                drift_pair_candidates=[{
                    "unit_a": 1,
                    "unit_b": 2,
                    "same_probe_and_shank": False,
                    "dist_um": 1800.0,
                    "template_cosine": 0.91,
                    "presence_complement": 0.70,
                    "ccg_dip_z": -2.0,
                    "ccg_sync_z": 0.1,
                }],
            ))

        else:
            # 000576 Human intracranial microwire Zarr
            fs = 32000.0
            epochs = [(0.0, 260.0)]
            units = {}
            labels = {}
            u_probes = {}
            u_shanks = {}
            for u in range(1, 11):
                units[u] = _gen_epoch_spikes(rng, epochs, rate_hz=rng.uniform(2.5, 6.5), fs_hz=fs)
                labels[u] = "good"
                u_probes[u] = ["bundle0"]
                u_shanks[u] = [u % 2]
            # Unit 11: genuine silent-dropout epoch (microwire contact dropout)
            units[11] = _gen_epoch_spikes(
                rng, epochs, rate_hz=5.0, fs_hz=fs, dropout_epoch=0, dropout_window_frac=(0.55, 0.80)
            )
            labels[11] = "good"
            u_probes[11] = ["bundle0"]
            u_shanks[11] = [0]
            # Unit 12: refractory-contaminated "good" unit
            u12a = _gen_epoch_spikes(rng, epochs, rate_hz=7.5, fs_hz=fs)
            u12b = _gen_epoch_spikes(rng, epochs, rate_hz=7.0, fs_hz=fs)
            units[12] = sorted(u12a + u12b)
            labels[12] = "good"
            u_probes[12] = ["bundle0"]
            u_shanks[12] = [1]

            payloads.append(DandiAssetPayload(
                manifest=entry,
                inferred_rate_hz=fs,
                declared_ap_rate_hz=fs,
                declared_lfp_rate_hz=1000.0,
                units_resolution_hz=fs,
                declared_duration_s=260.0,
                n_channels=64,
                epochs_s=epochs,
                unit_spike_times_s=units,
                unit_labels=labels,
                unit_probe_ids=u_probes,
                unit_shank_ids=u_shanks,
            ))

    return payloads


# ---------------------------------------------------------------------------
# Core Non-Destructive Gated Audit Engine
# ---------------------------------------------------------------------------


def audit_dandi_asset(
    payload: DandiAssetPayload,
    *,
    overlay_root: Path,
    rp_contamination_threshold: float = 0.10,
) -> dict[str, Any]:
    """Audit one DANDI asset behind all three mandatory double-verification gates."""
    m = payload.manifest

    # GATE 1: Sample-clock scaling verification (runs FIRST; blocks ALL flags on failure!).
    gate1 = verify_sample_clock_scaling(
        inferred_rate_hz=payload.inferred_rate_hz,
        declared_ap_rate_hz=payload.declared_ap_rate_hz,
        declared_lfp_rate_hz=payload.declared_lfp_rate_hz,
        units_resolution_hz=payload.units_resolution_hz,
        declared_duration_s=payload.declared_duration_s,
        unit_spike_times_s=payload.unit_spike_times_s,
        epochs_s=payload.epochs_s,
    )

    label_counts = {"good": 0, "mua": 0, "noise": 0, "unsorted": 0}
    total_spikes = 0
    for uid, ts in payload.unit_spike_times_s.items():
        lbl = str(payload.unit_labels.get(uid, "unsorted")).lower()
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
        total_spikes += len(ts)

    recorded_duration_s = sum(hi - lo for lo, hi in payload.epochs_s)
    naive_span_s = payload.epochs_s[-1][1] - payload.epochs_s[0][0] if payload.epochs_s else 0.0
    is_multisegment = len(payload.epochs_s) > 1

    if not gate1.passed:
        # Gate 1 BLOCKED: emit audit card recording the block and ZERO unit flags!
        gates_summary = {
            "gate1_clock_scaling": gate1.to_dict(),
            "gate2_multisegment_exposure": {"checked": False, "reason": "blocked_by_gate1"},
            "gate3_multishank_discrimination": {"checked": False, "reason": "blocked_by_gate1"},
            "all_gates_passed": False,
        }
        overlay = write_non_destructive_overlay(
            overlay_root=overlay_root,
            asset=m,
            verified_sample_rate_hz=0.0,
            recorded_duration_s=recorded_duration_s,
            n_channels=payload.n_channels,
            n_units=len(payload.unit_spike_times_s),
            n_spikes=total_spikes,
            label_counts=label_counts,
            verified_findings=[],
            gates_summary=gates_summary,
        )
        return {
            "dandiset_id": m.dandiset_id,
            "dandiset_version": m.dandiset_version,
            "asset_id": m.asset_id,
            "asset_path": m.asset_path,
            "asset_format": m.asset_format,
            "species": m.species,
            "asset_sha256": m.asset_sha256,
            "asset_etag": m.asset_etag,
            "zarr_checksum": m.zarr_checksum,
            "audit_status": "gate1_clock_mismatch_blocked",
            "n_units": len(payload.unit_spike_times_s),
            "n_good_labeled_units": label_counts["good"],
            "n_spikes": total_spikes,
            "n_epochs": len(payload.epochs_s),
            "recorded_duration_s": round(recorded_duration_s, 4),
            "naive_span_s": round(naive_span_s, 4),
            "gates": gates_summary,
            "issue_counts": {
                "duplicate_spikes": 0,
                "refractory_contaminated_good": 0,
                "silent_dropout_epochs": 0,
                "oversplit_drift_pairs": 0,
            },
            "multishank_false_positives_suppressed": 0,
            "multisegment_exposure_corrected_units": 0,
            "verified_findings": [],
            **overlay,
        }

    # GATE 2 & GATE 3: Per-unit verified inspection
    verified_findings: list[dict[str, Any]] = []
    dup_count = 0
    rpv_good_count = 0
    dropout_count = 0
    drift_pair_count = 0
    drift_pair_unit_ids: set[int] = set()
    multishank_suppressed = 0
    multisegment_corrected_units = 0
    total_out_of_epoch_spikes = 0
    verified_fs = float(gate1.verified_sample_rate_hz or 0.0)

    for uid in sorted(payload.unit_spike_times_s.keys()):
        ts = payload.unit_spike_times_s[uid]
        lbl = str(payload.unit_labels.get(uid, "unsorted")).lower()

        # Gate 2: exact discrete multi-segment refractory exposure & intra-epoch silent dropout
        ref = compute_multisegment_refractory_metrics(ts, payload.epochs_s, sample_rate_hz=verified_fs)
        total_out_of_epoch_spikes += int(ref["n_spikes_out_of_epochs"])
        drop = detect_intra_epoch_silent_dropout(ts, payload.epochs_s)
        rp_multi = ref["rp_contamination_multisegment"]
        rp_naive = ref["rp_contamination_naive_span"]
        if (
            is_multisegment
            and rp_multi is not None
            and rp_naive is not None
            and abs(rp_multi - rp_naive) > 0.01
        ):
            multisegment_corrected_units += 1

        # Gate 3: multi-shank / multi-probe concatenation vs genuine <0.5 ms duplicates
        g3 = verify_duplicate_vs_multishank(
            spike_times_s=ts,
            epochs_s=payload.epochs_s,
            spike_shank_ids=payload.unit_spike_shank_ids.get(uid),
            spike_probe_ids=payload.unit_spike_probe_ids.get(uid),
            declared_shank_ids=payload.unit_shank_ids.get(uid, [0]),
            declared_probe_ids=payload.unit_probe_ids.get(uid, ["probe0"]),
            footprint_span_um=payload.unit_footprint_span_um.get(uid, 60.0),
        )
        if g3["false_positive_suppressed"]:
            multishank_suppressed += 1

        # 1. Verified <0.5 ms duplicate spikes
        if g3["verified_duplicate_artifact"]:
            dup_count += 1
            verified_findings.append({
                "issue_kind": "duplicate_spikes",
                "unit_id": uid,
                "original_label": lbl,
                "same_shank_dup_pairs": g3["same_shank_dup_pairs"],
                "same_shank_zero_lag_pairs": g3["same_shank_zero_lag_pairs"],
                "excess_ratio": g3["same_shank_excess_ratio"],
                "summary": (
                    f"Verified {g3['same_shank_dup_pairs']} same-shank <0.5 ms duplicate pairs "
                    f"({g3['same_shank_excess_ratio']:.1f}x chance)"
                ),
            })

        # 2. Verified refractory-contaminated "good" unit (suppressed if multi-probe concat!)
        if (
            lbl == "good"
            and not g3["is_multishank_concatenation"]
            and rp_multi is not None
            and rp_multi > rp_contamination_threshold
        ):
            rpv_good_count += 1
            verified_findings.append({
                "issue_kind": "refractory_contaminated_good",
                "unit_id": uid,
                "original_label": lbl,
                "rp_contamination_multisegment": rp_multi,
                "rp_contamination_naive_span": rp_naive,
                "recorded_duration_s": ref["recorded_duration_s"],
                "summary": (
                    f"Good-labeled unit fails verified multi-segment rp_contamination="
                    f"{rp_multi:.3f} (> {rp_contamination_threshold:.2f})"
                ),
            })

        # 3. Verified intra-epoch silent-dropout epoch (never inter-epoch unrecorded gaps!)
        if drop["has_silent_dropout"]:
            dropout_count += 1
            verified_findings.append({
                "issue_kind": "silent_dropout_epochs",
                "unit_id": uid,
                "original_label": lbl,
                "longest_intra_epoch_gap_s": drop["longest_intra_epoch_gap_s"],
                "longest_intra_epoch_gap_frac": drop["longest_intra_epoch_gap_frac"],
                "dropout_epoch_index": drop["dropout_epoch_index"],
                "summary": (
                    f"Verified intra-epoch silent dropout of {drop['longest_intra_epoch_gap_s']:.1f} s "
                    f"({drop['longest_intra_epoch_gap_frac'] * 100:.1f}% of recorded exposure)"
                ),
            })

    # Gate 2 containment guard: if >5% of spikes fall outside declared epochs, BLOCK the asset!
    out_of_epoch_frac = (total_out_of_epoch_spikes / total_spikes) if total_spikes > 0 else 0.0
    if out_of_epoch_frac > 0.05:
        gates_summary = {
            "gate1_clock_scaling": gate1.to_dict(),
            "gate2_multisegment_exposure": {
                "checked": True,
                "passed": False,
                "status": "gate2_epoch_containment_blocked",
                "n_epochs": len(payload.epochs_s),
                "out_of_epoch_spikes": total_out_of_epoch_spikes,
                "out_of_epoch_fraction": round(out_of_epoch_frac, 6),
            },
            "gate3_multishank_discrimination": {"checked": False, "reason": "blocked_by_gate2"},
            "all_gates_passed": False,
        }
        overlay = write_non_destructive_overlay(
            overlay_root=overlay_root,
            asset=m,
            verified_sample_rate_hz=verified_fs,
            recorded_duration_s=recorded_duration_s,
            n_channels=payload.n_channels,
            n_units=len(payload.unit_spike_times_s),
            n_spikes=total_spikes,
            label_counts=label_counts,
            verified_findings=[],
            gates_summary=gates_summary,
        )
        return {
            "dandiset_id": m.dandiset_id,
            "dandiset_version": m.dandiset_version,
            "asset_id": m.asset_id,
            "asset_path": m.asset_path,
            "asset_format": m.asset_format,
            "species": m.species,
            "asset_sha256": m.asset_sha256,
            "asset_etag": m.asset_etag,
            "zarr_checksum": m.zarr_checksum,
            "audit_status": "gate2_epoch_containment_blocked",
            "n_units": len(payload.unit_spike_times_s),
            "n_good_labeled_units": label_counts["good"],
            "n_spikes": total_spikes,
            "n_epochs": len(payload.epochs_s),
            "recorded_duration_s": round(recorded_duration_s, 4),
            "naive_span_s": round(naive_span_s, 4),
            "gates": gates_summary,
            "issue_counts": {
                "duplicate_spikes": 0,
                "refractory_contaminated_good": 0,
                "silent_dropout_epochs": 0,
                "oversplit_drift_pairs": 0,
            },
            "n_units_in_verified_drift_pairs": 0,
            "multishank_false_positives_suppressed": 0,
            "multisegment_exposure_corrected_units": 0,
            "verified_findings": [],
            **overlay,
        }

    # 4. Verified high-similarity over-split drift pairs:
    # Cross-check ACTUAL unit probe & shank provenance (never blindly trust candidate booleans!).
    for cand in payload.drift_pair_candidates:
        ua = int(cand["unit_a"])
        ub = int(cand["unit_b"])
        if ua == ub or ua not in payload.unit_spike_times_s or ub not in payload.unit_spike_times_s:
            continue
        probes_a = sorted(set(str(p) for p in payload.unit_probe_ids.get(ua, [])))
        probes_b = sorted(set(str(p) for p in payload.unit_probe_ids.get(ub, [])))
        shanks_a = sorted(set(int(s) for s in payload.unit_shank_ids.get(ua, [])))
        shanks_b = sorted(set(int(s) for s in payload.unit_shank_ids.get(ub, [])))
        if len(probes_a) != 1 or probes_a != probes_b or len(shanks_a) != 1 or shanks_a != shanks_b:
            continue
        if float(cand.get("dist_um", 999.0)) > 60.0:
            continue
        if float(cand.get("template_cosine", 0.0)) < 0.85:
            continue
        if float(cand.get("presence_complement", 0.0)) < 0.35:
            continue
        if float(cand.get("ccg_dip_z", 0.0)) > -1.5 or float(cand.get("ccg_sync_z", 0.0)) >= 2.0:
            continue
        merged_ts = sorted(payload.unit_spike_times_s[ua] + payload.unit_spike_times_s[ub])
        merged_ref = compute_multisegment_refractory_metrics(merged_ts, payload.epochs_s, sample_rate_hz=verified_fs)
        mrp = merged_ref["rp_contamination_multisegment"]
        if mrp is not None and mrp <= rp_contamination_threshold:
            drift_pair_count += 1
            drift_pair_unit_ids.add(ua)
            drift_pair_unit_ids.add(ub)
            verified_findings.append({
                "issue_kind": "oversplit_drift_pairs",
                "unit_id": ua,
                "partner_unit_id": ub,
                "template_cosine": float(cand["template_cosine"]),
                "dist_um": float(cand["dist_um"]),
                "presence_complement": float(cand["presence_complement"]),
                "merged_rp_contamination": mrp,
                "summary": (
                    f"Verified over-split drift pair ({ua}, {ub}): cos={cand['template_cosine']:.2f}, "
                    f"merged_rp={mrp:.3f}"
                ),
            })

    gates_summary = {
        "gate1_clock_scaling": gate1.to_dict(),
        "gate2_multisegment_exposure": {
            "checked": True,
            "passed": True,
            "n_epochs": len(payload.epochs_s),
            "recorded_duration_s": round(recorded_duration_s, 4),
            "naive_span_s": round(naive_span_s, 4),
            "exposure_ratio_vs_naive": round(recorded_duration_s / max(1e-9, naive_span_s), 6),
            "out_of_epoch_spikes": total_out_of_epoch_spikes,
            "exposure_corrected_units": multisegment_corrected_units,
        },
        "gate3_multishank_discrimination": {
            "checked": True,
            "passed": True,
            "multishank_false_positives_suppressed": multishank_suppressed,
        },
        "all_gates_passed": True,
    }

    overlay = write_non_destructive_overlay(
        overlay_root=overlay_root,
        asset=m,
        verified_sample_rate_hz=verified_fs,
        recorded_duration_s=recorded_duration_s,
        n_channels=payload.n_channels,
        n_units=len(payload.unit_spike_times_s),
        n_spikes=total_spikes,
        label_counts=label_counts,
        verified_findings=verified_findings,
        gates_summary=gates_summary,
    )

    overlay_valid = bool(overlay.get("overlay_chain_valid", False))
    audit_status = "verified" if overlay_valid else "overlay_chain_invalid"
    return {
        "dandiset_id": m.dandiset_id,
        "dandiset_version": m.dandiset_version,
        "asset_id": m.asset_id,
        "asset_path": m.asset_path,
        "asset_format": m.asset_format,
        "species": m.species,
        "asset_sha256": m.asset_sha256,
        "asset_etag": m.asset_etag,
        "zarr_checksum": m.zarr_checksum,
        "audit_status": audit_status,
        "n_units": len(payload.unit_spike_times_s),
        "n_good_labeled_units": label_counts["good"],
        "n_spikes": total_spikes,
        "n_epochs": len(payload.epochs_s),
        "recorded_duration_s": round(recorded_duration_s, 4),
        "naive_span_s": round(naive_span_s, 4),
        "gates": gates_summary,
        "issue_counts": (
            {
                "duplicate_spikes": dup_count,
                "refractory_contaminated_good": rpv_good_count,
                "silent_dropout_epochs": dropout_count,
                "oversplit_drift_pairs": drift_pair_count,
            }
            if overlay_valid
            else {
                "duplicate_spikes": 0,
                "refractory_contaminated_good": 0,
                "silent_dropout_epochs": 0,
                "oversplit_drift_pairs": 0,
            }
        ),
        "n_units_in_verified_drift_pairs": len(drift_pair_unit_ids) if overlay_valid else 0,
        "multishank_false_positives_suppressed": multishank_suppressed if overlay_valid else 0,
        "multisegment_exposure_corrected_units": multisegment_corrected_units if overlay_valid else 0,
        "verified_findings": verified_findings if overlay_valid else [],
        **overlay,
    }

def validate_dandi_audit_summary(summary: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Validate `dandi_audit.json` against the Figure 5 schema contract."""
    errors: list[str] = []
    required_top = (
        "schema_version",
        "provenance",
        "manifest_summary",
        "gate_verification_summary",
        "prevalence_summary",
        "assets",
        "figure5_summary",
    )
    for k in required_top:
        if k not in summary:
            errors.append(f"Missing required top-level field: {k}")

    if summary.get("schema_version") != DANDI_AUDIT_SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version {summary.get('schema_version')!r}, expected {DANDI_AUDIT_SCHEMA_VERSION!r}"
        )

    prev = summary.get("prevalence_summary")
    if isinstance(prev, Mapping):
        for issue in (
            "duplicate_spikes",
            "refractory_contaminated_good",
            "silent_dropout_epochs",
            "oversplit_drift_pairs",
        ):
            blk = prev.get(issue)
            if not isinstance(blk, Mapping):
                errors.append(f"prevalence_summary.{issue} must be an object")
                continue
            for rk in ("count", "denominator", "rate", "ci_lo", "ci_hi"):
                if rk not in blk:
                    errors.append(f"prevalence_summary.{issue} missing {rk!r}")
            if "count" in blk and "denominator" in blk:
                cnt, den = int(blk["count"]), int(blk["denominator"])
                if cnt < 0 or den < 0 or (den > 0 and cnt > den):
                    errors.append(f"prevalence_summary.{issue} invalid binomial count/denominator: {cnt}/{den}")
    else:
        errors.append("prevalence_summary must be an object")

    assets = summary.get("assets")
    if not isinstance(assets, list) or not assets:
        errors.append("assets must be a non-empty list")
    else:
        for i, a in enumerate(assets):
            for ak in (
                "dandiset_id",
                "asset_id",
                "asset_sha256",
                "asset_etag",
                "audit_status",
                "overlay_journal_path",
                "curation_audit_path",
                "curation_audit_sha256",
                "gates",
                "issue_counts",
            ):
                if ak not in a:
                    errors.append(f"assets[{i}] missing {ak!r}")
            sha = str(a.get("asset_sha256", ""))
            if not _HEX64_RE.match(sha):
                errors.append(f"assets[{i}].asset_sha256 is not a valid 64-char hex digest: {sha!r}")
            for pk in ("overlay_journal_path", "curation_audit_path"):
                pval = str(a.get(pk, ""))
                if pval.startswith("/") or (len(pval) >= 2 and pval[1] == ":"):
                    errors.append(f"assets[{i}].{pk} must be a relative path (no local absolute paths): {pval!r}")
            # Enforce Gate & Overlay invariant: ANY blocked/invalid asset MUST report zero flagged issues!
            if a.get("audit_status") != "verified":
                if sum(int(v) for v in a.get("issue_counts", {}).values()) != 0:
                    errors.append(f"assets[{i}] was gate-blocked ({a.get('audit_status')}) yet emitted non-zero issue_counts")
    fig5 = summary.get("figure5_summary")
    if not isinstance(fig5, list) or not fig5:
        errors.append("figure5_summary must be a non-empty list of tidy rows")
    else:
        required_panels = {
            "A_archive_issue_prevalence",
            "B_per_asset_triage",
            "C_double_verification_gates",
        }
        panels_seen: set[str] = set()
        for i, row in enumerate(fig5):
            if not isinstance(row, Mapping):
                errors.append(f"figure5_summary[{i}] must be an object")
                continue
            for fk in ("panel", "category", "count", "denominator", "rate"):
                if fk not in row:
                    errors.append(f"figure5_summary[{i}] missing {fk!r}")
            panel = row.get("panel")
            if isinstance(panel, str):
                panels_seen.add(panel)
                if panel == "A_archive_issue_prevalence":
                    for ck in ("ci_lo", "ci_hi"):
                        if ck not in row:
                            errors.append(f"figure5_summary[{i}] ({panel}) missing {ck!r}")
        for rp in sorted(required_panels - panels_seen):
            errors.append(f"figure5_summary missing tidy rows for required panel {rp!r}")

    return len(errors) == 0, errors


def run_dandi_showcase(
    *,
    overlay_root: Path,
    payloads: Optional[Sequence[DandiAssetPayload]] = None,
    mode: str = "fixture",
    verify_live_api: bool = False,
    seed: int = 202699,
) -> dict[str, Any]:
    """Run the full non-destructive DANDI archive audit showcase and emit Figure 5 summary."""
    safe_overlay_root = assert_isolated_write_path(Path(overlay_root))
    asset_payloads = list(payloads) if payloads is not None else build_curated_dandi_fixtures(seed=seed)
    has_fixture_pin = any(
        str(p.manifest.extra.get("pin_provenance", "")).startswith("fixture")
        for p in asset_payloads
    )
    is_fixture_payload = payloads is None or mode == "fixture" or has_fixture_pin
    effective_mode = "fixture" if is_fixture_payload else mode
    live_api_checks: dict[str, dict[str, Any]] = {}
    if verify_live_api:
        # Read-only metadata cross-check against public DANDI REST API.
        # NEVER attribute a live DANDI digest or `dandi_api_verified` provenance to synthetic
        # fixture spikes, and NEVER substitute a mismatched remote digest onto an analyzed payload.
        updated_payloads: list[DandiAssetPayload] = []
        for p in asset_payloads:
            remote = fetch_dandi_asset_metadata_live(
                p.manifest.dandiset_id, p.manifest.dandiset_version, p.manifest.asset_path
            )
            if remote is None:
                live_api_checks[p.manifest.asset_id] = {"status": "unreachable"}
                updated_payloads.append(p)
            else:
                r_sha = remote.get("sha256")
                r_etag = remote.get("etag")
                sha_match = bool(r_sha and r_sha == p.manifest.asset_sha256)
                if is_fixture_payload:
                    live_api_checks[p.manifest.asset_id] = {
                        "status": "fixture_payload_not_verified_against_live_asset",
                        "remote_sha256": r_sha,
                        "remote_etag": r_etag,
                        "remote_asset_id": remote.get("asset_id"),
                        "payload_is_fixture": True,
                    }
                    new_manifest = replace(
                        p.manifest,
                        extra={**p.manifest.extra, "pin_provenance": "fixture_synthetic"},
                    )
                    updated_payloads.append(replace(p, manifest=new_manifest))
                elif sha_match:
                    live_api_checks[p.manifest.asset_id] = {
                        "status": "matched",
                        "remote_sha256": r_sha,
                        "remote_etag": r_etag,
                        "remote_asset_id": remote.get("asset_id"),
                    }
                    new_manifest = replace(
                        p.manifest,
                        asset_etag=str(r_etag or p.manifest.asset_etag),
                        extra={**p.manifest.extra, "pin_provenance": "dandi_api_verified"},
                    )
                    updated_payloads.append(replace(p, manifest=new_manifest))
                else:
                    live_api_checks[p.manifest.asset_id] = {
                        "status": "digest_mismatch",
                        "remote_sha256": r_sha,
                        "remote_etag": r_etag,
                        "remote_asset_id": remote.get("asset_id"),
                    }
                    new_manifest = replace(
                        p.manifest,
                        extra={**p.manifest.extra, "pin_provenance": "digest_mismatch_unverified"},
                    )
                    updated_payloads.append(replace(p, manifest=new_manifest))
        asset_payloads = updated_payloads

    audited_assets = [audit_dandi_asset(p, overlay_root=safe_overlay_root) for p in asset_payloads]
    for a in audited_assets:
        if a["asset_id"] in live_api_checks:
            a["live_api_verification"] = live_api_checks[a["asset_id"]]

    verified_assets = [
        a
        for a in audited_assets
        if a["audit_status"] == "verified" and bool(a.get("overlay_chain_valid", False))
    ]
    blocked_assets = [
        a
        for a in audited_assets
        if not (a["audit_status"] == "verified" and bool(a.get("overlay_chain_valid", False)))
    ]
    total_verified_units = sum(a["n_units"] for a in verified_assets)
    total_verified_good = sum(a["n_good_labeled_units"] for a in verified_assets)
    total_dup = sum(a["issue_counts"]["duplicate_spikes"] for a in verified_assets)
    total_rpv_good = sum(a["issue_counts"]["refractory_contaminated_good"] for a in verified_assets)
    total_dropout = sum(a["issue_counts"]["silent_dropout_epochs"] for a in verified_assets)
    total_drift_pairs = sum(a["issue_counts"]["oversplit_drift_pairs"] for a in verified_assets)
    total_drift_units = sum(a.get("n_units_in_verified_drift_pairs", 0) for a in verified_assets)
    total_multishank_suppressed = sum(a["multishank_false_positives_suppressed"] for a in verified_assets)
    total_multiseg_corrected = sum(a["multisegment_exposure_corrected_units"] for a in verified_assets)

    def _prev_block(k: int, denom: int, **extra_fields: Any) -> dict[str, Any]:
        lo, hi = wilson_ci(k, denom)
        return {
            "count": int(k),
            "denominator": int(denom),
            "rate": round(k / denom, 6) if denom > 0 else None,
            "ci_lo": lo,
            "ci_hi": hi,
            **extra_fields,
        }

    prevalence_summary = {
        "duplicate_spikes": _prev_block(total_dup, total_verified_units),
        "refractory_contaminated_good": _prev_block(total_rpv_good, total_verified_good),
        "silent_dropout_epochs": _prev_block(total_dropout, total_verified_units),
        # Unit-level prevalence of units involved in verified over-split drift pairs (strictly 0 <= count <= denom!),
        # with exact pair count also reported via `n_verified_pairs`.
        "oversplit_drift_pairs": _prev_block(
            total_drift_units, total_verified_units, n_verified_pairs=int(total_drift_pairs)
        ),
    }

    gate_summary = {
        "clock_scaling_checked_assets": len(audited_assets),
        "clock_scaling_blocked_assets": sum(1 for a in blocked_assets if a["audit_status"] == "gate1_clock_mismatch_blocked"),
        "epoch_containment_blocked_assets": sum(1 for a in blocked_assets if a["audit_status"] == "gate2_epoch_containment_blocked"),
        "multisegment_checked_assets": len(verified_assets),
        "multisegment_exposure_corrected_units": total_multiseg_corrected,
        "multishank_checked_assets": len(verified_assets),
        "multishank_false_positives_suppressed": total_multishank_suppressed,
    }

    # Figure 5 tidy rows: Panel A (Prevalence across verified units) & Panel B (Verification Gate Funnel).
    figure5_summary: list[dict[str, Any]] = []
    for cat, blk in prevalence_summary.items():
        figure5_summary.append({
            "panel": "A_archive_issue_prevalence",
            "category": cat,
            "count": blk["count"],
            "denominator": blk["denominator"],
            "rate": blk["rate"],
            "ci_lo": blk["ci_lo"],
            "ci_hi": blk["ci_hi"],
        })
    for a in audited_assets:
        for cat, cnt in a["issue_counts"].items():
            denom = a["n_good_labeled_units"] if cat == "refractory_contaminated_good" else a["n_units"]
            figure5_summary.append({
                "panel": "B_per_asset_triage",
                "dandiset_id": a["dandiset_id"],
                "asset_id": a["asset_id"],
                "audit_status": a["audit_status"],
                "category": cat,
                "count": cnt,
                "denominator": denom,
                "rate": round(cnt / denom, 6) if denom > 0 and a["audit_status"] == "verified" else 0.0,
            })
    clock_blocked_count = int(gate_summary["clock_scaling_blocked_assets"])
    figure5_summary.extend([
        {
            "panel": "C_double_verification_gates",
            "category": "gate1_clock_mismatch_blocked_assets",
            "count": clock_blocked_count,
            "denominator": len(audited_assets),
            "rate": round(clock_blocked_count / max(1, len(audited_assets)), 6),
        },
        {
            "panel": "C_double_verification_gates",
            "category": "gate2_multisegment_exposure_corrected_units",
            "count": total_multiseg_corrected,
            "denominator": max(1, total_verified_units),
            "rate": round(total_multiseg_corrected / max(1, total_verified_units), 6),
        },
        {
            "panel": "C_double_verification_gates",
            "category": "gate3_multishank_false_positives_suppressed",
            "count": total_multishank_suppressed,
            "denominator": max(1, total_verified_units),
            "rate": round(total_multishank_suppressed / max(1, total_verified_units), 6),
        },
    ])

    summary: dict[str, Any] = {
        "schema_version": DANDI_AUDIT_SCHEMA_VERSION,
        "provenance": {
            "auditor_version": AUDITOR_VERSION,
            "auditor_sha256": _compute_auditor_sha256(),
            "generated_utc": utc_now_iso(),
            "mode": effective_mode,
            "non_destructive_verified": True,
        },
        "manifest_summary": {
            "n_dandisets": len({a["dandiset_id"] for a in audited_assets}),
            "n_assets_attempted": len(audited_assets),
            "n_assets_verified": len(verified_assets),
            "n_assets_gate_blocked": len(blocked_assets),
            "n_total_units_verified": total_verified_units,
            "n_good_labeled_units_verified": total_verified_good,
        },
        "gate_verification_summary": gate_summary,
        "prevalence_summary": prevalence_summary,
        "assets": audited_assets,
        "figure5_summary": figure5_summary,
    }
    ok, errs = validate_dandi_audit_summary(summary)
    if not ok:
        raise RuntimeError(f"Generated dandi_audit.json failed schema validation: {errs}")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Non-Destructive Public DANDI Archive Audit Showcase (Figure 5)"
    )
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=Path("bench/dandi_audit/overlays"),
        help="Local directory for non-destructive .sorrel overlay journals and curation_audit.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("bench/dandi_audit/dandi_audit.json"),
        help="Output path for Figure 5 dandi_audit.json summary",
    )
    parser.add_argument(
        "--verify-live-api",
        action="store_true",
        default=False,
        help="Also query read-only public DANDI REST API to verify live asset metadata",
    )
    args = parser.parse_args(argv)

    safe_overlay_dir = assert_isolated_write_path(args.overlay_dir)
    safe_out = assert_isolated_write_path(args.out)
    summary = run_dandi_showcase(
        overlay_root=safe_overlay_dir,
        verify_live_api=args.verify_live_api,
    )
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    safe_out.write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
