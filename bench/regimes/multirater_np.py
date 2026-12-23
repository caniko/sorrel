#!/usr/bin/env python3
"""Regime 2 — Multi-Rater Silicon Probes / Neuropixels 1.0 & 2.0 Evaluation Harness.

Ingests and evaluates multi-rater Neuropixels cohorts (IBL, Allen Brain Observatory,
UnitRefine public labeled benchmarks, and multi-curator Sorrel journals), explicitly
computing the **human inter-rater ceiling**:
  - Pairwise human-vs-human Cohen's kappa and unit F1 (SUA & 3-class macro)
  - Fleiss' kappa across >= 3 human curators
  - Unbiased leave-one-rater-out (LORO) human-vs-consensus ceiling
  - Consensus strict-majority labels (ties marked `disputed`) & unanimous intersection

Evaluates every automated/MCP arm on strictly apples-to-apples footing relative to
that inter-human ceiling (arm-vs-individual-humans vs human-vs-human pairwise,
arm-vs-majority vs human-LORO, and arm-vs-unanimous-intersection), under full
3-blind `HoldoutGuard` protection.
"""

from __future__ import annotations

import argparse
import csv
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
    cohens_kappa,
    compute_human_inter_rater_ceiling,
    holm_bonferroni_adjust,
    paired_permutation_test,
    stratified_bootstrap_ci,
    unit_label_f1,
    validate_unit_id_bijection,
)

COHORT_SOURCES = (
    ("ibl_np1", "Neuropixels 1.0", 384),
    ("allen_np1", "Neuropixels 1.0", 384),
    ("unitrefine_np2", "Neuropixels 2.0", 384),
    ("multicurator_journal_np2", "Neuropixels 2.0", 384),
)

_LABEL_ALIASES = {
    "good": "good",
    "sua": "good",
    "single": "good",
    "single_unit": "good",
    "1": "good",
    "mua": "mua",
    "multi": "mua",
    "multi_unit": "mua",
    "unsorted": "mua",
    "2": "mua",
    "noise": "noise",
    "artifact": "noise",
    "artefact": "noise",
    "non-somatic": "noise",
    "0": "noise",
}


@dataclass(frozen=True)
class MultiRaterTruthBundle:
    """Multi-curator human labels kept separated behind `HoldoutGuard`."""

    session_id: str
    split: str
    rater_labels: dict[str, dict[int, str]]
    truth_hash: str


@dataclass(frozen=True)
class MultiRaterCase:
    """Blind Neuropixels session paired with a gated lazy multi-rater truth loader."""

    session: PreCurationSession
    cohort: str
    probe_type: str
    truth_loader: Callable[[], MultiRaterTruthBundle]
    truth_hash_hint: str


def canonicalize_curator_label(raw: Any) -> str:
    """Map IBL/Allen/UnitRefine/Phy/Sorrel curator labels into `{good, mua, noise}`."""
    key = str(raw).strip().lower()
    if key not in _LABEL_ALIASES:
        raise ValueError(f"Unrecognized curator label {raw!r}; expected good/sua, mua, or noise")
    return _LABEL_ALIASES[key]


def ingest_multirater_table(
    table_path: Path,
    *,
    unit_id_col: str = "unit_id",
    rater_cols: Optional[Sequence[str]] = None,
    delimiter: Optional[str] = None,
) -> dict[str, dict[int, str]]:
    """Ingest a public multi-rater CSV/TSV (e.g., IBL / Allen / UnitRefine benchmark table).

    Enforces explicit integer `unit_id` uniqueness and canonical label normalization.
    """
    path = Path(table_path)
    if delimiter is None:
        delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Empty multi-rater table: {path}")
        if unit_id_col not in reader.fieldnames:
            raise AlignmentError(f"Missing unit ID column {unit_id_col!r} in {path}")
        cols = list(rater_cols) if rater_cols is not None else [
            c for c in reader.fieldnames if c != unit_id_col and c.strip()
        ]
        if len(cols) < 2:
            raise ValueError(f"Multi-rater table requires >= 2 rater columns, got {cols}")

        out: dict[str, dict[int, str]] = {c: {} for c in cols}
        seen_uids: set[int] = set()
        for row_num, row in enumerate(reader, start=2):
            uid = int(row[unit_id_col])
            if uid in seen_uids:
                raise AlignmentError(f"Duplicate unit_id {uid} at row {row_num} of {path}")
            seen_uids.add(uid)
            for c in cols:
                val = row.get(c, "")
                if val is None or str(val).strip() == "":
                    raise AlignmentError(f"Missing rating for rater {c!r}, unit_id={uid} in {path}")
                out[c][uid] = canonicalize_curator_label(val)
    return out


def ingest_multicurator_manifests(
    curator_files: Mapping[str, Path],
) -> dict[str, dict[int, str]]:
    """Ingest per-curator JSON label exports (e.g., extracted from independent Sorrel journals)."""
    if len(curator_files) < 2:
        raise ValueError("Need at least 2 curator manifest files")
    out: dict[str, dict[int, str]] = {}
    uid_sets: list[set[int]] = []
    for curator_id, path in sorted(curator_files.items()):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_labels = payload.get("unit_labels", payload)
        if not isinstance(raw_labels, Mapping):
            raise AlignmentError(f"Curator manifest {path} must map unit_id -> label")
        parsed: dict[int, str] = {}
        for k, v in raw_labels.items():
            uid = int(k)
            if uid in parsed:
                raise AlignmentError(f"Duplicate unit_id {uid} in {path}")
            parsed[uid] = canonicalize_curator_label(v)
        out[curator_id] = parsed
        uid_sets.append(set(parsed.keys()))

    # Verify identical unit-ID domain across all curators.
    ref_uids = uid_sets[0]
    for curator_id, uset in zip(sorted(curator_files.keys()), uid_sets):
        if uset != ref_uids:
            raise AlignmentError(
                f"Curator {curator_id!r} unit_id set disagrees with cohort unit_id bijection "
                f"(missing={len(ref_uids - uset)}, extra={len(uset - ref_uids)})"
            )
    return out


# ---------------------------------------------------------------------------
# Deterministic Multi-Rater Neuropixels 1.0 & 2.0 Fixture Generator (Offline CI)
# ---------------------------------------------------------------------------


def _synthesize_multirater_session(
    *,
    session_id: str,
    split: str,
    subject_id: str,
    cohort: str,
    probe_type: str,
    n_channels: int,
    seed: int,
    n_units: int = 42,
    n_raters: int = 4,
    sealed_dir: Optional[Path] = None,
) -> MultiRaterCase:
    """Synthesize a realistic multi-rater Neuropixels 1.0/2.0 cohort session.

    Models clear SUA, borderline SUA/MUA, clear MUA, over-split drift pairs,
    and noise units, with 4 independent human curators exhibiting realistic
    rater-specific conservativeness and borderline disagreement (~0.75-0.88 kappa).
    """
    rng = random.Random(seed)
    fs = 30000.0
    duration_samples = int(300 * fs)

    unit_qc: dict[int, dict[str, Any]] = {}
    latent_archetype: dict[int, str] = {}
    spike_rows: list[tuple[int, int, tuple[int, int]]] = []
    merge_candidates: list[dict[str, Any]] = []
    split_candidates: dict[int, list[dict[str, Any]]] = {}

    uid_cursor = 100
    unit_ids: list[int] = []

    def _next_uid() -> int:
        nonlocal uid_cursor
        u = uid_cursor
        uid_cursor += rng.randint(2, 7)
        return u

    def _add_unit_spikes(uid: int, n_spk: int, ch: int, t0_frac: float = 0.0, t1_frac: float = 1.0) -> list[int]:
        row_idxs: list[int] = []
        lo = int(duration_samples * t0_frac)
        hi = int(duration_samples * t1_frac)
        span = max(n_spk * 60, hi - lo)
        step = max(60, span // max(1, n_spk))
        for k in range(n_spk):
            t = min(duration_samples - 1, lo + k * step + rng.randint(0, max(1, step // 3)))
            row_idxs.append(len(spike_rows))
            spike_rows.append((t, uid, (ch, rng.randint(40, 150))))
        return row_idxs

    # Archetype distribution reflecting real Neuropixels IBL/Allen cohorts:
    # 40% clear good, 16% borderline good/mua, 24% clear mua, 20% noise.
    n_clear_good = int(round(n_units * 0.40))
    n_borderline = int(round(n_units * 0.16))
    n_clear_mua = int(round(n_units * 0.24))
    n_noise = max(4, n_units - n_clear_good - n_borderline - n_clear_mua)

    for idx in range(n_clear_good):
        uid = _next_uid()
        unit_ids.append(uid)
        ch = (idx * 9) % n_channels
        n_spk = rng.randint(420, 900)
        _add_unit_spikes(uid, min(n_spk, 120), ch)
        rp = rng.uniform(0.004, 0.055)
        pres = rng.uniform(0.91, 0.99)
        acut = rng.uniform(0.005, 0.055)
        snr = rng.uniform(4.2, 8.0)
        unit_qc[uid] = {
            "n_spikes": n_spk,
            "rp_contamination": round(rp, 5),
            "isi_violation_ratio": round(rp * 1.3, 5),
            "presence_ratio": round(pres, 5),
            "longest_silent_gap": round(rng.uniform(0.01, 0.08), 5),
            "amplitude_cutoff": round(acut, 5),
            "amplitude_snr": round(snr * 0.72, 4),
            "waveform_snr": round(snr, 4),
            "amplitude_uv": round(snr * 20.0, 2),
            "drift_correlation": round(rng.uniform(-0.2, 0.2), 4),
            "trough_to_peak_ms": round(rng.uniform(0.30, 0.75), 4),
            "n_extrema": 2,
            "n_peaks": 1,
            "n_troughs": 1,
            "waveform_baseline_flatness": round(rng.uniform(0.02, 0.10), 4),
            "n_active_channels": rng.randint(4, 12),
            "footprint_r80_um": round(rng.uniform(25.0, 68.0), 2),
            "propagation_ms_per_100um": round(rng.uniform(0.01, 0.10), 4),
            "amplitude_dip": round(rng.uniform(0.005, 0.022), 4),
            "l_ratio": round(rng.uniform(0.005, 0.045), 4),
            "d_prime": round(rng.uniform(4.2, 8.0), 3),
            "nn_isolation": round(rng.uniform(0.92, 0.99), 4),
            "composite_quality": round(rng.uniform(0.82, 0.97), 4),
            "peak_channel": ch,
        }
        latent_archetype[uid] = "clear_good"

    for idx in range(n_borderline):
        uid = _next_uid()
        unit_ids.append(uid)
        ch = (120 + idx * 11) % n_channels
        n_spk = rng.randint(310, 560)
        _add_unit_spikes(uid, min(n_spk, 100), ch)
        # Borderline units hover right around RPV 0.07-0.13, presence 0.74-0.86, cutoff 0.07-0.13.
        leans_good = (idx % 2 == 0)
        rp = rng.uniform(0.065, 0.098) if leans_good else rng.uniform(0.102, 0.145)
        pres = rng.uniform(0.80, 0.89) if leans_good else rng.uniform(0.71, 0.81)
        acut = rng.uniform(0.06, 0.095) if leans_good else rng.uniform(0.098, 0.14)
        snr = rng.uniform(2.8, 4.1) if leans_good else rng.uniform(2.1, 3.0)
        unit_qc[uid] = {
            "n_spikes": n_spk,
            "rp_contamination": round(rp, 5),
            "isi_violation_ratio": round(rp * 2.2, 5),
            "presence_ratio": round(pres, 5),
            "longest_silent_gap": round(rng.uniform(0.10, 0.22), 5),
            "amplitude_cutoff": round(acut, 5),
            "amplitude_snr": round(snr * 0.75, 4),
            "waveform_snr": round(snr, 4),
            "amplitude_uv": round(snr * 16.0, 2),
            "drift_correlation": round(rng.uniform(-0.45, 0.45), 4),
            "trough_to_peak_ms": round(rng.uniform(0.24, 0.82), 4),
            "n_extrema": 2,
            "n_peaks": 1,
            "n_troughs": 1,
            "waveform_baseline_flatness": round(rng.uniform(0.06, 0.16), 4),
            "n_active_channels": rng.randint(3, 10),
            "footprint_r80_um": round(rng.uniform(45.0, 95.0), 2),
            "propagation_ms_per_100um": round(rng.uniform(0.03, 0.14), 4),
            "amplitude_dip": round(rng.uniform(0.025, 0.055), 4),
            "l_ratio": round(rng.uniform(0.06, 0.13), 4),
            "d_prime": round(rng.uniform(2.2, 3.6), 3),
            "nn_isolation": round(rng.uniform(0.78, 0.90), 4),
            "composite_quality": round(rng.uniform(0.55, 0.76), 4),
            "peak_channel": ch,
        }
        latent_archetype[uid] = "borderline_good" if leans_good else "borderline_mua"

    for idx in range(n_clear_mua):
        uid = _next_uid()
        unit_ids.append(uid)
        ch = (200 + idx * 7) % n_channels
        n_spk = rng.randint(350, 950)
        _add_unit_spikes(uid, min(n_spk, 100), ch)
        rp = rng.uniform(0.18, 0.45)
        unit_qc[uid] = {
            "n_spikes": n_spk,
            "rp_contamination": round(rp, 5),
            "isi_violation_ratio": round(rng.uniform(0.8, 2.5), 5),
            "presence_ratio": round(rng.uniform(0.65, 0.95), 5),
            "longest_silent_gap": round(rng.uniform(0.05, 0.30), 5),
            "amplitude_cutoff": round(rng.uniform(0.14, 0.32), 5),
            "amplitude_snr": round(rng.uniform(1.8, 3.1), 4),
            "waveform_snr": round(rng.uniform(2.2, 3.8), 4),
            "amplitude_uv": round(rng.uniform(24.0, 52.0), 2),
            "drift_correlation": round(rng.uniform(-0.35, 0.35), 4),
            "trough_to_peak_ms": round(rng.uniform(0.28, 0.85), 4),
            "n_extrema": 2,
            "n_peaks": 1,
            "n_troughs": 1,
            "waveform_baseline_flatness": round(rng.uniform(0.04, 0.14), 4),
            "n_active_channels": rng.randint(4, 12),
            "footprint_r80_um": round(rng.uniform(45.0, 105.0), 2),
            "propagation_ms_per_100um": round(rng.uniform(0.02, 0.16), 4),
            "amplitude_dip": round(rng.uniform(0.04, 0.12), 4),
            "l_ratio": round(rng.uniform(0.15, 0.45), 4),
            "d_prime": round(rng.uniform(1.2, 2.3), 3),
            "nn_isolation": round(rng.uniform(0.62, 0.82), 4),
            "composite_quality": round(rng.uniform(0.32, 0.56), 4),
            "peak_channel": ch,
        }
        latent_archetype[uid] = "clear_mua"

    for idx in range(n_noise):
        uid = _next_uid()
        unit_ids.append(uid)
        ch = (300 + idx * 5) % n_channels
        n_spk = rng.randint(80, 290)
        _add_unit_spikes(uid, min(n_spk, 60), ch)
        unit_qc[uid] = {
            "n_spikes": n_spk,
            "rp_contamination": round(rng.uniform(0.40, 0.90), 5),
            "isi_violation_ratio": round(rng.uniform(1.5, 4.5), 5),
            "presence_ratio": round(rng.uniform(0.20, 0.60), 5),
            "longest_silent_gap": round(rng.uniform(0.30, 0.70), 5),
            "amplitude_cutoff": round(rng.uniform(0.22, 0.48), 5),
            "amplitude_snr": round(rng.uniform(0.5, 1.3), 4),
            "waveform_snr": round(rng.uniform(0.6, 1.35), 4),
            "amplitude_uv": round(rng.uniform(5.0, 14.0), 2),
            "drift_correlation": round(rng.uniform(-0.3, 0.3), 4),
            "trough_to_peak_ms": round(rng.choice([0.07, 0.09, 1.65, 1.90]), 4),
            "n_extrema": rng.choice([4, 5]),
            "n_peaks": 3,
            "n_troughs": 2,
            "waveform_baseline_flatness": round(rng.uniform(0.38, 0.72), 4),
            "n_active_channels": rng.choice([1, 28]),
            "footprint_r80_um": round(rng.uniform(190.0, 270.0), 2),
            "propagation_ms_per_100um": round(rng.uniform(0.30, 0.55), 4),
            "amplitude_dip": round(rng.uniform(0.01, 0.04), 4),
            "l_ratio": round(rng.uniform(0.30, 0.75), 4),
            "d_prime": round(rng.uniform(0.5, 1.4), 3),
            "nn_isolation": round(rng.uniform(0.30, 0.60), 4),
            "composite_quality": round(rng.uniform(0.05, 0.25), 4),
            "peak_channel": ch,
        }
        latent_archetype[uid] = "noise"

    # Simulate M independent human curators with realistic rater-specific thresholds
    # (strict vs lenient curators disagree predominantly on borderline units!).
    rater_names = [f"curator_{k + 1}" for k in range(n_raters)]
    rater_biases = [-0.018, -0.004, 0.008, 0.022][:n_raters]
    rater_labels: dict[str, dict[int, str]] = {r: {} for r in rater_names}

    for r_idx, rname in enumerate(rater_names):
        bias = rater_biases[r_idx]
        for uid in unit_ids:
            arch = latent_archetype[uid]
            if arch == "clear_good":
                # 96% good, 4% strict-rater mua
                rater_labels[rname][uid] = "mua" if rng.random() < max(0.01, 0.04 - bias) else "good"
            elif arch == "borderline_good":
                # Lenient raters call good (~82%), strict raters (~60%)
                p_good = min(0.92, max(0.48, 0.74 + bias * 6.0))
                rater_labels[rname][uid] = "good" if rng.random() < p_good else "mua"
            elif arch == "borderline_mua":
                # Lenient raters occasionally call good (~35%), strict raters call mua (~85%)
                p_good = min(0.45, max(0.10, 0.24 + bias * 5.0))
                rater_labels[rname][uid] = "good" if rng.random() < p_good else "mua"
            elif arch == "clear_mua":
                draw = rng.random()
                if draw < 0.04:
                    rater_labels[rname][uid] = "noise"
                elif draw < 0.07:
                    rater_labels[rname][uid] = "good"
                else:
                    rater_labels[rname][uid] = "mua"
            else:
                rater_labels[rname][uid] = "mua" if rng.random() < 0.04 else "noise"

    row_ids = list(range(len(spike_rows)))
    times = [r[0] for r in spike_rows]
    clusters = [r[1] for r in spike_rows]
    fps = [r[2] for r in spike_rows]

    session = PreCurationSession(
        session_id=session_id,
        split=split,
        stratum=f"{cohort}__{probe_type.replace(' ', '_')}",
        sorter="kilosort4",
        sample_rate_hz=fs,
        duration_samples=duration_samples,
        n_channels=n_channels,
        spike_row_ids=row_ids,
        spike_times=times,
        spike_clusters=clusters,
        spike_fingerprints=fps,
        unit_qc=unit_qc,
        merge_candidates=merge_candidates,
        split_candidates=split_candidates,
        subject_id=subject_id,
        metadata={"cohort": cohort, "probe_type": probe_type, "n_raters": n_raters},
    )

    truth_payload = {
        "session_id": session_id,
        "split": split,
        "rater_labels": {r: {str(u): lbl for u, lbl in sorted(m.items())} for r, m in sorted(rater_labels.items())},
    }
    truth_hash = sha256_json(truth_payload)

    if sealed_dir is not None and split == "holdout":
        safe_sealed_dir = assert_isolated_write_path(Path(sealed_dir))
        sealed_path = assert_isolated_write_path(safe_sealed_dir / f"{session_id}.multirater_truth.json")
        sealed_path.parent.mkdir(parents=True, exist_ok=True)
        sealed_path.write_text(json.dumps(truth_payload), encoding="utf-8")
        def _load_sealed(p: Path = sealed_path, expected_hash: str = truth_hash) -> MultiRaterTruthBundle:
            raw = json.loads(p.read_text(encoding="utf-8"))
            recomputed = sha256_json(raw)
            if recomputed != expected_hash:
                raise BenchmarkHygieneError(
                    f"Sealed multi-rater truth mutated on disk ({p.name}): "
                    f"expected {expected_hash[:12]}, got {recomputed[:12]}"
                )
            return MultiRaterTruthBundle(
                session_id=raw["session_id"],
                split=raw["split"],
                rater_labels={
                    r: {int(u): str(lbl) for u, lbl in m.items()}
                    for r, m in raw["rater_labels"].items()
                },
                truth_hash=recomputed,
            )

        loader: Callable[[], MultiRaterTruthBundle] = _load_sealed
    else:
        bundle = MultiRaterTruthBundle(
            session_id=session_id,
            split=split,
            rater_labels=rater_labels,
            truth_hash=truth_hash,
        )
        loader = lambda b=bundle: b  # noqa: E731

    return MultiRaterCase(
        session=session,
        cohort=cohort,
        probe_type=probe_type,
        truth_loader=loader,
        truth_hash_hint=truth_hash,
    )


def build_regime2_fixture_cases(
    *,
    split: str = "dev",
    sessions_per_cohort: int = 2,
    seed_offset: int = 0,
    sealed_dir: Optional[Path] = None,
) -> list[MultiRaterCase]:
    """Build multi-rater Neuropixels 1.0/2.0 cohorts with disjoint subjects across dev/holdout."""
    base = 20000 if split == "dev" else 95000
    cases: list[MultiRaterCase] = []
    idx = 0
    for cohort, probe_type, n_ch in COHORT_SOURCES:
        for rep in range(sessions_per_cohort):
            sid = f"r2-{split}-{cohort}-{rep:02d}"
            subj = f"subj-r2-{split}-{idx:02d}"
            cases.append(
                _synthesize_multirater_session(
                    session_id=sid,
                    split=split,
                    subject_id=subj,
                    cohort=cohort,
                    probe_type=probe_type,
                    n_channels=n_ch,
                    seed=base + seed_offset + idx * 131,
                    sealed_dir=sealed_dir,
                )
            )
            idx += 1
    return cases


# ---------------------------------------------------------------------------
# Regime 2 Evaluation Harness (Arm Performance vs Human Inter-Rater Ceiling)
# ---------------------------------------------------------------------------


def _resolve_rater_labels_to_internal(
    rater_labels: Mapping[str, Mapping[int, str]],
    session: PreCurationSession,
) -> tuple[dict[str, dict[int, str]], list[int]]:
    """Normalize curator ratings to internal cluster IDs via explicit `unit_id_map` bijection if needed."""
    internal_uids = sorted(session.unit_qc.keys())
    internal_set = set(internal_uids)
    sample_rater = next(iter(rater_labels.values()))
    sample_keys = set(int(k) for k in sample_rater.keys())

    if sample_keys == internal_set:
        return (
            {r: {int(u): str(lbl).lower() for u, lbl in m.items()} for r, m in rater_labels.items()},
            internal_uids,
        )

    if session.unit_id_map is not None:
        # Verify strict bijection internal -> external and invert external -> internal.
        ext_to_int: dict[int, int] = {}
        for int_id, ext_id in session.unit_id_map.items():
            e = int(ext_id)
            if e in ext_to_int:
                raise AlignmentError(f"Non-bijective unit_id_map: duplicate external ID {e}")
            ext_to_int[e] = int(int_id)
        expected_ext = {int(session.unit_id_map[u]) for u in internal_uids if u in session.unit_id_map}
        if sample_keys == expected_ext and len(expected_ext) == len(internal_uids):
            mapped: dict[str, dict[int, str]] = {}
            for r, m in rater_labels.items():
                if set(int(k) for k in m.keys()) != expected_ext:
                    raise AlignmentError(f"Rater {r!r} external unit IDs do not match unit_id_map bijection")
                mapped[r] = {ext_to_int[int(ext_u)]: str(lbl).lower() for ext_u, lbl in m.items()}
            return mapped, internal_uids

    raise AlignmentError(
        "Curator rater_labels unit IDs match neither internal unit_qc keys nor unit_id_map external IDs"
    )


def _score_arm_against_multirater(
    arm_labels: Mapping[int, str],
    rater_labels: Mapping[str, Mapping[int, str]],
    ceiling: Mapping[str, Any],
    unit_ids: Sequence[int],
    *,
    root_to_final_unit: Optional[Mapping[int, int]] = None,
) -> dict[str, Any]:
    """Score an arm on strictly apples-to-apples footing against the human inter-rater ceiling.

    - `vs_individual_humans` compares against every individual human rater (apples-to-apples
      with `human_pairwise_*`).
    - `vs_loro_folds` evaluates the arm on the EXACT SAME per-fold LORO consensus unit sets
      as `human_loro_*`, preventing disputed-unit selection bias!
    - `vs_majority` & `vs_intersection` evaluate against full majority & unanimous consensus.
    """
    resolved_arm: dict[int, str] = {}
    for u in unit_ids:
        final_u = int(root_to_final_unit.get(u, u)) if root_to_final_unit is not None else u
        if final_u not in arm_labels:
            raise AlignmentError(f"Arm output missing label for cohort unit {u} (resolved to {final_u})")
        resolved_arm[u] = str(arm_labels[final_u]).lower()

    y_arm_all = [resolved_arm[u] for u in unit_ids]
    indiv_kappas: list[float] = []
    indiv_sua_f1s: list[float] = []
    indiv_macro_f1s: list[float] = []
    for r in sorted(rater_labels.keys()):
        y_h = [str(rater_labels[r][u]).lower() for u in unit_ids]
        indiv_kappas.append(cohens_kappa(y_h, y_arm_all)["kappa"])
        f1s = unit_label_f1(y_h, y_arm_all)
        indiv_sua_f1s.append(f1s["sua_f1"])
        indiv_macro_f1s.append(f1s["macro_f1"])

    mean_indiv_kappa = sum(indiv_kappas) / len(indiv_kappas)
    mean_indiv_sua_f1 = sum(indiv_sua_f1s) / len(indiv_sua_f1s)
    mean_indiv_macro_f1 = sum(indiv_macro_f1s) / len(indiv_macro_f1s)

    # Apples-to-apples LORO-fold evaluation on the EXACT SAME unit sets as human LORO folds!
    fold_kappas: list[float] = []
    fold_sua_f1s: list[float] = []
    for fold in ceiling.get("loro_folds", []):
        f_cons = fold.get("consensus", {})
        f_uids = sorted(f_cons.keys())
        if not f_uids:
            continue
        y_ref = [f_cons[u] for u in f_uids]
        y_arm = [resolved_arm[u] for u in f_uids]
        fold_kappas.append(cohens_kappa(y_ref, y_arm)["kappa"])
        fold_sua_f1s.append(unit_label_f1(y_ref, y_arm)["sua_f1"])
    arm_loro_kap = (sum(fold_kappas) / len(fold_kappas)) if fold_kappas else None
    arm_loro_f1 = (sum(fold_sua_f1s) / len(fold_sua_f1s)) if fold_sua_f1s else None

    consensus = ceiling["consensus"]
    maj_uids = sorted(consensus["majority"].keys())
    y_maj = [consensus["majority"][u] for u in maj_uids]
    y_arm_maj = [resolved_arm[u] for u in maj_uids]
    maj_kap = cohens_kappa(y_maj, y_arm_maj)["kappa"] if maj_uids else None
    maj_f1 = unit_label_f1(y_maj, y_arm_maj) if maj_uids else None

    inter_uids = sorted(consensus["intersection"].keys())
    y_inter = [consensus["intersection"][u] for u in inter_uids]
    y_arm_inter = [resolved_arm[u] for u in inter_uids]
    inter_kap = cohens_kappa(y_inter, y_arm_inter)["kappa"] if inter_uids else None
    inter_f1 = unit_label_f1(y_inter, y_arm_inter) if inter_uids else None

    h_pair_kap = float(ceiling["pairwise_cohens_kappa_mean"])
    h_pair_f1 = float(ceiling["pairwise_sua_f1_mean"])
    h_loro_kap = ceiling["loro_cohens_kappa_mean"]
    h_loro_f1 = ceiling["loro_sua_f1_mean"]

    return {
        "vs_individual_humans_kappa": round(mean_indiv_kappa, 6),
        "vs_individual_humans_sua_f1": round(mean_indiv_sua_f1, 6),
        "vs_individual_humans_macro_f1": round(mean_indiv_macro_f1, 6),
        "vs_loro_folds_kappa": round(arm_loro_kap, 6) if arm_loro_kap is not None else None,
        "vs_loro_folds_sua_f1": round(arm_loro_f1, 6) if arm_loro_f1 is not None else None,
        "vs_majority_kappa": round(maj_kap, 6) if maj_kap is not None else None,
        "vs_majority_sua_f1": round(maj_f1["sua_f1"], 6) if maj_f1 is not None else None,
        "vs_majority_macro_f1": round(maj_f1["macro_f1"], 6) if maj_f1 is not None else None,
        "vs_intersection_kappa": round(inter_kap, 6) if inter_kap is not None else None,
        "vs_intersection_sua_f1": round(inter_f1["sua_f1"], 6) if inter_f1 is not None else None,
        "vs_intersection_macro_f1": round(inter_f1["macro_f1"], 6) if inter_f1 is not None else None,
        "kappa_ratio_to_human_pairwise": round(mean_indiv_kappa / h_pair_kap, 6) if h_pair_kap > 1e-6 else None,
        "sua_f1_ratio_to_human_pairwise": round(mean_indiv_sua_f1 / h_pair_f1, 6) if h_pair_f1 > 1e-6 else None,
        "kappa_ratio_to_human_loro": (
            round(arm_loro_kap / float(h_loro_kap), 6)
            if (arm_loro_kap is not None and h_loro_kap is not None and float(h_loro_kap) > 1e-6)
            else None
        ),
        "sua_f1_ratio_to_human_loro": (
            round(arm_loro_f1 / float(h_loro_f1), 6)
            if (arm_loro_f1 is not None and h_loro_f1 is not None and float(h_loro_f1) > 1e-6)
            else None
        ),
        "delta_vs_human_pairwise_kappa": round(mean_indiv_kappa - h_pair_kap, 6),
        "delta_vs_human_loro_sua_f1": (
            round(arm_loro_f1 - float(h_loro_f1), 6)
            if (arm_loro_f1 is not None and h_loro_f1 is not None)
            else None
        ),
    }


def _fit_unitrefine_multirater(
    *,
    target_session_id: str,
    target_split: str,
    target_fingerprint: str,
    target_subject_id: Optional[str],
    dev_cases: Sequence[MultiRaterCase],
    dev_truths: Mapping[str, MultiRaterTruthBundle],
    dev_fingerprints: Mapping[str, str],
) -> UnitRefineModel:
    """Fit UnitRefine strictly on dev majority consensus with zero cross-split/fingerprint/subject leakage."""
    samples: list[tuple[Mapping[str, Any], str]] = []
    for case in dev_cases:
        if case.session.split != "dev":
            raise SplitLeakageError(f"Non-dev case {case.session.session_id!r} passed to calibration")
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
        norm_raters, uids = _resolve_rater_labels_to_internal(truth.rater_labels, case.session)
        ceil = compute_human_inter_rater_ceiling(norm_raters, uids)
        maj = ceil["consensus"]["majority"]
        for uid, lbl in maj.items():
            samples.append((case.session.unit_qc[uid], lbl))
    model = UnitRefineModel(calibrated_on_split="dev")
    if samples:
        model.fit(samples, source_split="dev")
    return model

def evaluate_regime2(
    *,
    split: str = "dev",
    unlock_holdout: bool = False,
    reason: str = "",
    store: Optional[RegimeStore] = None,
    guard: Optional[HoldoutGuard] = None,
    cases: Optional[Sequence[MultiRaterCase]] = None,
    dev_cases_for_calibration: Optional[Sequence[MultiRaterCase]] = None,
    arms: Sequence[str] = ALL_SEVEN_ARMS,
    n_boot: int = 1000,
    n_perm: int = 5000,
    seed: int = 202622,
    sealed_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run Regime 2 multi-rater Neuropixels evaluation relative to the human inter-rater ceiling."""
    provenance = compute_scorer_provenance()
    if guard is None:
        if store is None:
            raise ValueError("Must supply either `store` or `guard`")
        guard = HoldoutGuard(store, provenance=provenance)
    else:
        store = guard.store

    # 1. Authorize split BEFORE touching any holdout truth.
    guard.authorize_split(split, unlock=unlock_holdout, reason=reason)

    eval_cases = list(cases) if cases is not None else build_regime2_fixture_cases(split=split, sealed_dir=sealed_dir)
    if not eval_cases:
        raise ValueError("Regime 2 evaluation requires at least one case")
    for c in eval_cases:
        if c.session.split != split:
            raise SplitLeakageError(
                f"Case {c.session.session_id!r} has split={c.session.split!r}, expected {split!r}"
            )
    sealed_sids = [c.session.session_id for c in eval_cases] if split == "holdout" else []

    with guard.holdout_transaction(
        regime="regime2_multirater_np",
        split=split,
        unlock=unlock_holdout,
        reason=reason,
        n_sessions=len(eval_cases),
        sealed_session_ids=sealed_sids,
    ):
        return _evaluate_regime2_inner(
            split=split,
            unlock_holdout=unlock_holdout,
            reason=reason,
            store=store,
            guard=guard,
            provenance=provenance,
            eval_cases=eval_cases,
            dev_cases_for_calibration=dev_cases_for_calibration,
            arms=arms,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
            sealed_sids=sealed_sids,
        )


def _evaluate_regime2_inner(
    *,
    split: str,
    unlock_holdout: bool,
    reason: str,
    store: RegimeStore,
    guard: HoldoutGuard,
    provenance: dict[str, str],
    eval_cases: list[MultiRaterCase],
    dev_cases_for_calibration: Optional[Sequence[MultiRaterCase]],
    arms: Sequence[str],
    n_boot: int,
    n_perm: int,
    seed: int,
    sealed_sids: list[str],
) -> dict[str, Any]:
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
        cal_dev_cases = build_regime2_fixture_cases(split="dev")

    dev_truths: dict[str, MultiRaterTruthBundle] = {}
    dev_fingerprints: dict[str, str] = {}
    for c in cal_dev_cases:
        cfp = compute_recording_fingerprint(
            sample_rate_hz=c.session.sample_rate_hz,
            n_channels=c.session.n_channels,
            duration_samples=c.session.duration_samples,
            spike_times=c.session.spike_times,
        )
        dev_fingerprints[c.session.session_id] = cfp
        dt_bundle = guard.load_truth("dev", c.truth_loader)
        if dt_bundle.split != "dev":
            raise SplitLeakageError(f"Calibration truth {dt_bundle.session_id!r} has split={dt_bundle.split!r}")
        dev_truths[c.session.session_id] = dt_bundle
        store.register_session(
            session_id=c.session.session_id,
            regime="regime2_multirater_np",
            split="dev",
            recording_fingerprint=cfp,
            subject_id=c.session.subject_id,
            sorter=c.session.sorter,
            n_spikes=len(c.session.spike_times),
            n_roots=len(c.session.unit_qc),
            n_channels=c.session.n_channels,
            truth_hash=dt_bundle.truth_hash,
        )

    eval_truths: dict[str, MultiRaterTruthBundle] = {}
    norm_raters_by_sid: dict[str, dict[str, dict[int, str]]] = {}
    uids_by_sid: dict[str, list[int]] = {}
    ceilings: dict[str, dict[str, Any]] = {}
    fingerprints: dict[str, str] = {}

    for c in eval_cases:
        fp = compute_recording_fingerprint(
            sample_rate_hz=c.session.sample_rate_hz,
            n_channels=c.session.n_channels,
            duration_samples=c.session.duration_samples,
            spike_times=c.session.spike_times,
        )
        fingerprints[c.session.session_id] = fp
        truth = guard.load_truth(split, c.truth_loader, unlock=unlock_holdout, reason=reason)
        if truth.split != split:
            raise SplitLeakageError(
                f"Loaded truth {truth.session_id!r} has split={truth.split!r}, expected {split!r}"
            )
        eval_truths[c.session.session_id] = truth
        norm_raters, uids = _resolve_rater_labels_to_internal(truth.rater_labels, c.session)
        norm_raters_by_sid[c.session.session_id] = norm_raters
        uids_by_sid[c.session.session_id] = uids
        ceilings[c.session.session_id] = compute_human_inter_rater_ceiling(norm_raters, uids)

        reg_sid = (
            c.session.session_id
            if split == "dev"
            else "h-" + sha256_json({"sid": c.session.session_id, "fp": fp})[:12]
        )
        store.register_session(
            session_id=reg_sid,
            regime="regime2_multirater_np",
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
    per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_list}
    human_rows: list[dict[str, Any]] = []

    for c in eval_cases:
        sess = c.session
        norm_raters = norm_raters_by_sid[sess.session_id]
        ceil = ceilings[sess.session_id]
        uids = uids_by_sid[sess.session_id]
        expected_root_hash = sess.root_state_hash()

        human_rows.append({
            "session_id": sess.session_id,
            "stratum": sess.stratum,
            "pairwise_cohens_kappa": ceil["pairwise_cohens_kappa_mean"],
            "pairwise_sua_f1": ceil["pairwise_sua_f1_mean"],
            "pairwise_macro_f1": ceil["pairwise_macro_f1_mean"],
            "fleiss_kappa": ceil["fleiss_kappa"],
            "loro_cohens_kappa": ceil["loro_cohens_kappa_mean"],
            "loro_sua_f1": ceil["loro_sua_f1_mean"],
            "majority_coverage": ceil["majority_coverage"],
            "intersection_coverage": ceil["intersection_coverage"],
        })

        ur_model = _fit_unitrefine_multirater(
            target_session_id=sess.session_id,
            target_split=split,
            target_fingerprint=fingerprints[sess.session_id],
            target_subject_id=sess.subject_id,
            dev_cases=cal_dev_cases,
            dev_truths=dev_truths,
            dev_fingerprints=dev_fingerprints,
        )

        for arm in arm_list:
            outcome: ArmOutcome = run_arm(arm, sess, unitrefine_model=ur_model, enable_rescue=False)
            if outcome.root_state_hash != expected_root_hash:
                raise AlignmentError(f"Arm {arm!r} root_state_hash mutated on {sess.session_id!r}")
            # Validate post-edit active clusters against outcome.unit_labels (handles merges cleanly!).
            post_clusters = [
                outcome.root_to_final_unit.get(int(cid), int(cid)) for cid in sess.spike_clusters
            ]
            post_uid_map = (
                {u: sess.unit_id_map[u] for u in outcome.unit_labels if u in sess.unit_id_map}
                if sess.unit_id_map is not None
                and all(u in sess.unit_id_map for u in outcome.unit_labels)
                else None
            )
            validate_unit_id_bijection(post_clusters, outcome.unit_labels, post_uid_map)
            metrics = _score_arm_against_multirater(
                outcome.unit_labels,
                norm_raters,
                ceil,
                uids,
                root_to_final_unit=outcome.root_to_final_unit,
            )
            per_arm_rows[arm].append({
                "session_id": sess.session_id,
                "stratum": sess.stratum,
                "cohort": c.cohort,
                "probe_type": c.probe_type,
                "calibrated_on_split": outcome.calibrated_on_split,
                "metrics": metrics,
            })

            if split == "dev":
                store.record_receipt(
                    RunReceipt(
                        receipt_id=f"r2-{uuid.uuid4().hex[:12]}",
                        timestamp_utc=utc_now_iso(),
                        regime="regime2_multirater_np",
                        split="dev",
                        arm=arm,
                        session_id=sess.session_id,
                        recording_fingerprint=fingerprints[sess.session_id],
                        root_state_hash=expected_root_hash,
                        scorer_version=provenance["scorer_version"],
                        scorer_sha256=provenance["scorer_sha256"],
                        sorrel_rev=provenance["sorrel_rev"],
                        calibrated_on_split=outcome.calibrated_on_split,
                        metrics=metrics,
                        metadata={"cohort": c.cohort, "probe_type": c.probe_type},
                    )
                )

    def _boot_human(key: str, s_off: int) -> dict[str, Any]:
        paired_vs = [(float(r[key]), r["stratum"]) for r in human_rows if r[key] is not None]
        return stratified_bootstrap_ci(
            [v for v, _ in paired_vs],
            [s for _, s in paired_vs],
            n_boot=n_boot,
            seed=seed + s_off,
        )

    human_ceiling_summary = {
        "n_sessions": len(human_rows),
        "pairwise_cohens_kappa": _boot_human("pairwise_cohens_kappa", 1),
        "pairwise_sua_f1": _boot_human("pairwise_sua_f1", 2),
        "fleiss_kappa": _boot_human("fleiss_kappa", 3),
        "loro_cohens_kappa": _boot_human("loro_cohens_kappa", 4),
        "loro_sua_f1": _boot_human("loro_sua_f1", 5),
        "majority_coverage_mean": round(sum(r["majority_coverage"] for r in human_rows) / len(human_rows), 6),
        "intersection_coverage_mean": round(sum(r["intersection_coverage"] for r in human_rows) / len(human_rows), 6),
    }

    arm_summaries: dict[str, Any] = {}
    tidy_rows: list[dict[str, Any]] = [
        {
            "panel": "B_regime2_multirater_np",
            "regime": "regime2_multirater_np",
            "split": split,
            "arm": "human_inter_rater_ceiling",
            "n_sessions": len(human_rows),
            "cohens_kappa_vs_human": human_ceiling_summary["pairwise_cohens_kappa"]["point_estimate"],
            "cohens_kappa_ci_lo": human_ceiling_summary["pairwise_cohens_kappa"]["ci_lo"],
            "cohens_kappa_ci_hi": human_ceiling_summary["pairwise_cohens_kappa"]["ci_hi"],
            "sua_f1_vs_majority": human_ceiling_summary["loro_sua_f1"]["point_estimate"],
            "sua_f1_vs_majority_ci_lo": human_ceiling_summary["loro_sua_f1"]["ci_lo"],
            "sua_f1_vs_majority_ci_hi": human_ceiling_summary["loro_sua_f1"]["ci_hi"],
            "sua_f1_vs_intersection": 1.0,
            "ratio_to_human_ceiling_kappa": 1.0,
            "ratio_to_human_ceiling_sua_f1": 1.0,
        }
    ]

    metric_keys = (
        "vs_individual_humans_kappa",
        "vs_individual_humans_sua_f1",
        "vs_loro_folds_kappa",
        "vs_loro_folds_sua_f1",
        "vs_majority_kappa",
        "vs_majority_sua_f1",
        "vs_intersection_kappa",
        "vs_intersection_sua_f1",
        "kappa_ratio_to_human_pairwise",
        "kappa_ratio_to_human_loro",
        "sua_f1_ratio_to_human_loro",
    )

    for a_idx, arm in enumerate(arm_list):
        rows = per_arm_rows[arm]
        agg: dict[str, Any] = {}
        for m_idx, mk in enumerate(metric_keys):
            paired_vs = [
                (float(r["metrics"][mk]), r["stratum"])
                for r in rows
                if r["metrics"][mk] is not None
            ]
            vals = [v for v, _ in paired_vs]
            strata = [s for _, s in paired_vs]
            agg[mk] = stratified_bootstrap_ci(vals, strata, n_boot=n_boot, seed=seed + 100 + a_idx * 23 + m_idx)
        arm_summaries[arm] = {
            "n_sessions": len(rows),
            "calibrated_on_split": rows[0]["calibrated_on_split"],
            "metrics": agg,
        }
        tidy_rows.append({
            "panel": "B_regime2_multirater_np",
            "regime": "regime2_multirater_np",
            "split": split,
            "arm": arm,
            "n_sessions": len(rows),
            "cohens_kappa_vs_human": agg["vs_individual_humans_kappa"]["point_estimate"],
            "cohens_kappa_ci_lo": agg["vs_individual_humans_kappa"]["ci_lo"],
            "cohens_kappa_ci_hi": agg["vs_individual_humans_kappa"]["ci_hi"],
            "sua_f1_vs_majority": agg["vs_majority_sua_f1"]["point_estimate"],
            "sua_f1_vs_majority_ci_lo": agg["vs_majority_sua_f1"]["ci_lo"],
            "sua_f1_vs_majority_ci_hi": agg["vs_majority_sua_f1"]["ci_hi"],
            "sua_f1_vs_intersection": agg["vs_intersection_sua_f1"]["point_estimate"],
            "ratio_to_human_ceiling_kappa": agg["kappa_ratio_to_human_pairwise"]["point_estimate"],
            "ratio_to_human_ceiling_sua_f1": agg["sua_f1_ratio_to_human_loro"]["point_estimate"],
        })

    # Paired permutation tests against human ceiling & baseline arms.
    pairwise_tests: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    h_ids = [r["session_id"] for r in human_rows]
    h_kap_vals = [float(r["pairwise_cohens_kappa"]) for r in human_rows]
    for a_idx, arm in enumerate(("bombcell", "unitrefine", "bombcell_unitrefine", "sorrel_auto", "sorrel_mcp")):
        if arm not in per_arm_rows:
            continue
        arows = per_arm_rows[arm]
        pt = paired_permutation_test(
            h_kap_vals,
            [float(r["metrics"]["vs_individual_humans_kappa"]) for r in arows],
            pair_ids_a=h_ids,
            pair_ids_b=[r["session_id"] for r in arows],
            n_perm=n_perm,
            seed=seed + 500 + a_idx,
        )
        raw_ps.append(float(pt["p_value"]))
        pairwise_tests.append({
            "baseline_arm": "human_inter_rater_ceiling",
            "candidate_arm": arm,
            "metric": "cohens_kappa_vs_individual_humans",
            **pt,
        })
    for row, padj in zip(pairwise_tests, holm_bonferroni_adjust(raw_ps)):
        row["p_value_holm"] = padj

    holdout_audit_entry = None
    if split == "holdout":
        agg_payload = {
            "human_inter_rater_ceiling": human_ceiling_summary,
            "arms": {
                a: {
                    "vs_individual_humans_kappa": arm_summaries[a]["metrics"]["vs_individual_humans_kappa"],
                    "vs_majority_sua_f1": arm_summaries[a]["metrics"]["vs_majority_sua_f1"],
                }
                for a in arm_list
            },
            "pairwise_tests": pairwise_tests,
        }
        assert_no_holdout_leak_in_payload(agg_payload, sealed_sids)
        holdout_audit_entry = guard.record_holdout_evaluation(
            regime="regime2_multirater_np",
            unlock=unlock_holdout,
            reason=reason,
            baseline_arm="human_inter_rater_ceiling",
            candidate_arm="sorrel_mcp" if "sorrel_mcp" in arm_summaries else arm_list[-1],
            n_sessions=len(eval_cases),
            aggregate=agg_payload,
            sealed_session_ids=sealed_sids,
        )

    result: dict[str, Any] = {
        "regime": "regime2_multirater_np",
        "split": split,
        "provenance": provenance,
        "n_sessions": len(eval_cases),
        "cohorts": sorted({c.cohort for c in eval_cases}),
        "probe_types": sorted({c.probe_type for c in eval_cases}),
        "human_inter_rater_ceiling": human_ceiling_summary,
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
        description="Regime 2 — Multi-Rater Silicon Probes / Neuropixels 1.0 & 2.0 Evaluation"
    )
    add_holdout_cli_args(parser)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-perm", type=int, default=5000)
    args = parser.parse_args(argv)

    store = RegimeStore(args.db)
    guard = HoldoutGuard(store)
    summary = evaluate_regime2(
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
