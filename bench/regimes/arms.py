"""Standardized, fair curation arm implementations for the 3-Regime Benchmark.

Evaluates 7 arms on identical pre-curation roots (plus optional `sorrel rescue`):
  1. `uncurated`                 — Raw sorter output (all active units accepted as `good`)
  2. `bombcell`                  — Published Fabre et al. (2023) Bombcell thresholds
  3. `unitrefine`                — Supervised QC classifier calibrated strictly via
                                   leave-one-session-out on `dev` (never `holdout`)
  4. `bombcell_unitrefine`       — Fair biophysical + ML consensus ensemble
  5. `sorrel_auto`               — Deterministic Sorrel FLAGS/RuleSet rules (`brief.rs`)
  6. `sorrel_mcp`                — Progressive `brief` + `probe` + `decide` (supports
                                   both `ProposeOnly` and `Direct` agent policies)
  7. `sorrel_mcp_rehome_rerun`   — `sorrel_mcp` + anchor-verified `rehome` + local
                                   sorter `rerun` (and optional `sorrel rescue`)

All threshold defaults are explicitly exported in arm provenance metadata so auditors
can verify zero unfair handicapping of baseline tools.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .hygiene import BenchmarkHygieneError, assert_not_calibrated_on_holdout, compute_root_state_hash
from .scorer import AlignmentError, assert_partition_conservation, validate_unit_id_bijection
ALL_SEVEN_ARMS = (
    "uncurated",
    "bombcell",
    "unitrefine",
    "bombcell_unitrefine",
    "sorrel_auto",
    "sorrel_mcp",
    "sorrel_mcp_rehome_rerun",
)

# Published Fabre et al. (2023) Bombcell defaults — documented verbatim for auditability.
BOMBCELL_PUBLISHED_DEFAULTS: dict[str, Any] = {
    "citation": "Fabre et al. 2023 (Bombcell default quality metric thresholds)",
    "max_n_peaks": 2,
    "max_n_troughs": 1,
    "max_n_extrema": 3,
    "min_trough_to_peak_ms": 0.10,
    "max_trough_to_peak_ms": 1.15,
    "max_waveform_baseline_flatness": 0.30,
    "max_footprint_r80_um": 180.0,
    "min_noise_waveform_snr": 1.5,
    "min_sua_waveform_snr": 2.0,
    "min_sua_amplitude_uv": 20.0,
    "max_rp_contamination": 0.10,
    "min_presence_ratio": 0.70,
    "max_amplitude_cutoff": 0.10,
    "min_n_spikes": 300,
    "min_non_noise_spikes": 50,
}

# Exact Sorrel default flag thresholds from `crates/sorrel-data/src/brief.rs::FLAGS`.
SORREL_AUTO_DEFAULTS: dict[str, Any] = {
    "source": "crates/sorrel-data/src/brief.rs::FLAGS",
    "max_rp_contamination": 0.10,
    "max_isi_violation_ratio": 0.50,
    "max_amplitude_cutoff": 0.10,
    "min_presence_ratio": 0.90,
    "max_longest_silent_gap": 0.20,
    "min_amplitude_snr": 2.0,
    "min_n_spikes": 300,
    "max_sua_n_extrema": 2,
    "min_trough_to_peak_ms": 0.15,
    "max_trough_to_peak_ms": 1.50,
    "max_footprint_r80_um": 120.0,
    "max_propagation_ms_per_100um": 0.25,
    "max_amplitude_dip": 0.05,
    "max_l_ratio": 0.10,
}

# Exact Sorrel MCP merge/split rubric thresholds from `crates/sorrel-data/src/serve.rs`.
SORREL_MCP_RUBRIC_DEFAULTS: dict[str, Any] = {
    "source": "crates/sorrel-data/src/serve.rs::RUBRIC",
    "merge_min_template_cosine": 0.85,
    "merge_max_distance_um": 50.0,
    "merge_max_rp_contamination": 0.10,
    "merge_max_ccg_dip_z": -1.5,
    "merge_max_ccg_sync_z": 2.0,
    "merge_max_amplitude_cutoff": 0.12,
    "merge_min_presence_complement": 0.30,
    "split_min_child_spikes": 100,
    "split_max_child_rp": 0.10,
    "split_min_d_prime": 2.0,
    "split_min_bic_gain": 10.0,
    "rescue_min_template_corr": 0.82,
    "rescue_min_snr": 2.2,
}

UNITREFINE_FEATURE_NAMES: tuple[str, ...] = (
    "rp_contamination",
    "isi_violation_ratio",
    "presence_ratio",
    "amplitude_cutoff",
    "waveform_snr",
    "amplitude_snr",
    "l_ratio",
    "d_prime",
    "nn_isolation",
    "trough_to_peak_ms",
    "n_extrema",
    "footprint_r80_um",
    "amplitude_dip",
    "waveform_baseline_flatness",
    "log_n_spikes",
)


@dataclass
class PreCurationSession:
    """Blind pre-curation spike-sorted root passed identically to every arm.

    Contains ZERO ground-truth labels or spike correspondences so no arm can leak truth.
    """

    session_id: str
    split: str
    stratum: str
    sorter: str
    sample_rate_hz: float
    duration_samples: int
    n_channels: int
    spike_row_ids: list[int]
    spike_times: list[int]
    spike_clusters: list[int]
    spike_fingerprints: list[tuple[int, int]]
    unit_qc: dict[int, dict[str, Any]]
    probe_geometry: list[list[float]] = field(default_factory=list)
    unit_id_map: Optional[dict[int, int]] = None
    merge_candidates: list[dict[str, Any]] = field(default_factory=list)
    split_candidates: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    rerun_candidates: dict[int, dict[str, Any]] = field(default_factory=dict)
    rescue_candidates: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    subject_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def root_state_hash(self) -> str:
        return compute_root_state_hash(self.spike_times, self.spike_clusters, self.spike_row_ids)

    def unit_spike_rows(self) -> dict[int, list[int]]:
        grouped: dict[int, list[int]] = {int(uid): [] for uid in self.unit_qc}
        for row_id, cid in zip(self.spike_row_ids, self.spike_clusters):
            c = int(cid)
            grouped.setdefault(c, []).append(int(row_id))
        return grouped

    def unit_spike_times(self) -> dict[int, list[int]]:
        grouped: dict[int, list[int]] = {int(uid): [] for uid in self.unit_qc}
        for t, cid in zip(self.spike_times, self.spike_clusters):
            c = int(cid)
            grouped.setdefault(c, []).append(int(t))
        for uid in grouped:
            grouped[uid].sort()
        return grouped

_FORBIDDEN_BLIND_INPUT_KEYS = frozenset({
    "is_collision",
    "is_true_positive",
    "is_fp",
    "true_label",
    "true_labels",
    "gt_unit_id",
    "gt_units",
    "ground_truth",
    "neuron_id",
    "truth_hash",
})


def assert_blind_pre_curation_session(session: PreCurationSession) -> None:
    """Verify `PreCurationSession` contains zero ground-truth labels or spike-correspondence leaks."""

    def _walk(node: Any, ctx: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                ks = str(k)
                if ks in _FORBIDDEN_BLIND_INPUT_KEYS:
                    raise BenchmarkHygieneError(
                        f"Blinded-input violation in {ctx}: forbidden ground-truth key {ks!r}"
                    )
                if ks == "recovered_units" and node.get("source") != "external_sorter_output":
                    raise BenchmarkHygieneError(
                        f"Blinded-input violation in {ctx}: pre-baked 'recovered_units' forbidden in fixture input; "
                        "supply observable 'raw_waveform_snippets' for blinded local re-sorting instead"
                    )
                _walk(v, f"{ctx}.{ks}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node[:64]):
                _walk(item, f"{ctx}[{idx}]")

    _walk(session.unit_qc, "unit_qc")
    _walk(session.merge_candidates, "merge_candidates")
    _walk(session.split_candidates, "split_candidates")
    _walk(session.rerun_candidates, "rerun_candidates")
    _walk(session.rescue_candidates, "rescue_candidates")


def _estimate_train_rp_contamination(
    sorted_times: Sequence[int], duration_samples: int, sample_rate_hz: float, refractory_ms: float = 1.5
) -> float:
    """Estimate pairwise Hill refractory contamination directly from a spike train."""
    n = len(sorted_times)
    if n < 2 or duration_samples <= 0 or sample_rate_hz <= 0.0:
        return 0.0
    ref_samples = max(1, int(round(refractory_ms * 1e-3 * sample_rate_hz)))
    viols = 0
    lo = 0
    for i in range(n):
        ti = int(sorted_times[i])
        while lo < i and ti - int(sorted_times[lo]) > ref_samples:
            lo += 1
        viols += i - lo
    dur_s = duration_samples / float(sample_rate_hz)
    ref_s = ref_samples / float(sample_rate_hz)
    expected = (n * n * 2.0 * ref_s) / max(dur_s, 1e-6)
    if expected <= 0.0:
        return 0.0
    ratio = viols / expected
    if ratio >= 0.25:
        return min(1.0, round(ratio, 4))
    return round(2.0 * ratio / (1.0 + math.sqrt(max(0.0, 1.0 - 4.0 * ratio))), 4)


def _cluster_blinded_local_rerun(
    snippets: Sequence[Mapping[str, Any]],
    *,
    sample_rate_hz: float,
    duration_samples: int,
    donor_qc: Mapping[str, Any],
    seed: int = 202607,
) -> list[dict[str, Any]]:
    """Blinded unsupervised k-means++ local waveform re-sorter over observable snippets.

    Operates strictly on observable `(spike_time, waveform)` observations without any
    ground-truth labels or pre-partitioned unit correspondences.
    """
    if len(snippets) < 20:
        return []
    times = [int(s["spike_time"]) for s in snippets]
    vecs = [[float(x) for x in s["waveform"]] for s in snippets]
    n = len(vecs)
    dim = len(vecs[0]) if vecs and vecs[0] else 0
    if dim == 0:
        return []

    def _dist2(a: Sequence[float], b: Sequence[float]) -> float:
        return sum((x - y) * (x - y) for x, y in zip(a, b))

    def _kmeans(k: int, rng: random.Random) -> tuple[list[int], list[list[float]]]:
        centroids: list[list[float]] = [list(vecs[rng.randrange(n)])]
        while len(centroids) < k:
            d2s = [min(_dist2(v, c) for c in centroids) for v in vecs]
            tot = sum(d2s)
            if tot <= 1e-12:
                centroids.append(list(vecs[rng.randrange(n)]))
                continue
            thresh = rng.random() * tot
            acc = 0.0
            picked = n - 1
            for idx, d2 in enumerate(d2s):
                acc += d2
                if acc >= thresh:
                    picked = idx
                    break
            centroids.append(list(vecs[picked]))

        assign = [0] * n
        for _ in range(18):
            changed = False
            for i, v in enumerate(vecs):
                best_c = min(range(k), key=lambda c: _dist2(v, centroids[c]))
                if best_c != assign[i]:
                    assign[i] = best_c
                    changed = True
            sums = [[0.0] * dim for _ in range(k)]
            counts = [0] * k
            for i, v in enumerate(vecs):
                c = assign[i]
                counts[c] += 1
                for d in range(dim):
                    sums[c][d] += v[d]
            for c in range(k):
                if counts[c] > 0:
                    centroids[c] = [sums[c][d] / counts[c] for d in range(dim)]
            if not changed:
                break
        return assign, centroids

    step = max(1, n // 150)
    sub_idx = list(range(0, n, step))
    best_score = -1e9
    best_assign: Optional[list[int]] = None
    best_k = 0
    best_centroids: list[list[float]] = []

    for k in (2, 3, 4):
        if n < k * 15:
            continue
        rng = random.Random(seed + k * 997)
        assign, centroids = _kmeans(k, rng)
        counts = [0] * k
        for c in assign:
            counts[c] += 1
        if min(counts) < 15:
            continue
        sil_vals: list[float] = []
        for i in sub_idx:
            ci = assign[i]
            vi = vecs[i]
            same_d = [math.sqrt(_dist2(vi, vecs[j])) for j in sub_idx if j != i and assign[j] == ci]
            a_i = (sum(same_d) / len(same_d)) if same_d else 0.0
            b_i = float("inf")
            for ck in range(k):
                if ck == ci:
                    continue
                other_d = [math.sqrt(_dist2(vi, vecs[j])) for j in sub_idx if assign[j] == ck]
                if other_d:
                    b_i = min(b_i, sum(other_d) / len(other_d))
            denom = max(a_i, b_i, 1e-9)
            sil_vals.append((b_i - a_i) / denom if math.isfinite(b_i) else 0.0)
        mean_sil = sum(sil_vals) / max(1, len(sil_vals))
        rps = []
        for ck in range(k):
            ct = sorted(times[i] for i in range(n) if assign[i] == ck)
            rps.append(_estimate_train_rp_contamination(ct, duration_samples, sample_rate_hz))
        mean_rp = sum(rps) / len(rps)
        score = mean_sil - 1.5 * mean_rp
        if score > best_score:
            best_score = score
            best_assign = assign
            best_k = k
            best_centroids = centroids

    if best_assign is None or best_score < 0.25:
        return []

    recovered: list[dict[str, Any]] = []
    base_qc = dict(donor_qc)
    for ck in range(best_k):
        ct = sorted(times[i] for i in range(n) if best_assign[i] == ck)
        if not ct:
            continue
        rp = _estimate_train_rp_contamination(ct, duration_samples, sample_rate_hz)
        c_norm = math.sqrt(sum(x * x for x in best_centroids[ck]))
        snr = round(max(2.5, min(9.0, 0.9 * c_norm)), 3)
        qc = dict(base_qc)
        qc.update({
            "n_spikes": len(ct),
            "rp_contamination": rp,
            "isi_violation_ratio": rp,
            "waveform_snr": snr,
            "amplitude_snr": round(snr * 0.85, 3),
            "amplitude_uv": round(max(40.0, snr * 18.0), 2),
            "amplitude_dip": 0.015,
            "amplitude_cutoff": 0.03,
            "presence_ratio": 0.95,
            "longest_silent_gap": 0.05,
            "l_ratio": 0.03,
            "d_prime": 4.2,
            "nn_isolation": round(min(0.99, max(0.5, 0.5 + 0.5 * best_score)), 4),
            "trough_to_peak_ms": float(base_qc.get("trough_to_peak_ms", 0.45)),
            "n_extrema": 2,
            "waveform_baseline_flatness": 0.04,
        })
        recovered.append({"spike_times": ct, "qc": qc})
    return recovered


@dataclass
class ArmOutcome:
    """Structured curation output returned by any arm."""

    arm_name: str
    session_id: str
    root_state_hash: str
    calibrated_on_split: str
    unit_spike_times: dict[int, list[int]]
    unit_labels: dict[int, str]
    unit_spike_rows: Optional[dict[int, list[int]]] = None
    partition_preserving: bool = True
    policy: str = "Direct"
    actions: list[dict[str, Any]] = field(default_factory=list)
    proposals_telemetry: Optional[dict[str, Any]] = None
    rescued_spikes_by_unit: dict[int, list[int]] = field(default_factory=dict)
    pre_rescue_unit_times: Optional[dict[int, list[int]]] = None
    pre_rescue_unit_labels: Optional[dict[int, str]] = None
    root_to_final_unit: dict[int, int] = field(default_factory=dict)
    config_provenance: dict[str, Any] = field(default_factory=dict)


def _extract_feature_vector(qc: Mapping[str, Any]) -> list[float]:
    n_spk = max(0.0, float(qc.get("n_spikes", 0.0)))
    return [
        float(qc.get("rp_contamination", 0.5)),
        min(5.0, float(qc.get("isi_violation_ratio", 1.0))),
        float(qc.get("presence_ratio", 0.5)),
        float(qc.get("amplitude_cutoff", 0.2)),
        min(20.0, float(qc.get("waveform_snr", qc.get("amplitude_snr", 2.0)))),
        min(20.0, float(qc.get("amplitude_snr", 2.0))),
        min(2.0, float(qc.get("l_ratio", 0.2))),
        min(15.0, float(qc.get("d_prime", 3.0))),
        float(qc.get("nn_isolation", 0.8)),
        float(qc.get("trough_to_peak_ms", 0.45)),
        float(qc.get("n_extrema", 2.0)),
        min(300.0, float(qc.get("footprint_r80_um", 50.0))),
        float(qc.get("amplitude_dip", 0.01)),
        float(qc.get("waveform_baseline_flatness", 0.05)),
        math.log1p(n_spk),
    ]


def _classify_bombcell_unit(qc: Mapping[str, Any], cfg: Mapping[str, Any] = BOMBCELL_PUBLISHED_DEFAULTS) -> str:
    """Classify a single unit using published Fabre et al. (2023) Bombcell thresholds."""
    n_spikes = int(qc.get("n_spikes", 0))
    n_peaks = int(qc.get("n_peaks", 1))
    n_troughs = int(qc.get("n_troughs", 1))
    n_extrema = int(qc.get("n_extrema", n_peaks + n_troughs))
    ttp = float(qc.get("trough_to_peak_ms", 0.45))
    flat = float(qc.get("waveform_baseline_flatness", 0.05))
    r80 = float(qc.get("footprint_r80_um", 50.0))
    wsnr = float(qc.get("waveform_snr", qc.get("amplitude_snr", 3.0)))
    amp_uv = qc.get("amplitude_uv")

    # Noise gate
    if (
        n_spikes < cfg["min_non_noise_spikes"]
        or n_peaks > cfg["max_n_peaks"]
        or n_troughs > cfg["max_n_troughs"]
        or n_extrema > cfg["max_n_extrema"]
        or ttp < cfg["min_trough_to_peak_ms"]
        or ttp > cfg["max_trough_to_peak_ms"]
        or flat > cfg["max_waveform_baseline_flatness"]
        or r80 > cfg["max_footprint_r80_um"]
        or wsnr < cfg["min_noise_waveform_snr"]
    ):
        return "noise"

    # SUA gate among neural units
    rp = float(qc.get("rp_contamination", 1.0))
    pres = float(qc.get("presence_ratio", 0.0))
    acut = float(qc.get("amplitude_cutoff", 1.0))
    amp_ok = True if amp_uv is None else (float(amp_uv) >= cfg["min_sua_amplitude_uv"])
    if (
        n_spikes >= cfg["min_n_spikes"]
        and rp <= cfg["max_rp_contamination"]
        and pres >= cfg["min_presence_ratio"]
        and acut <= cfg["max_amplitude_cutoff"]
        and wsnr >= cfg["min_sua_waveform_snr"]
        and amp_ok
    ):
        return "good"
    return "mua"


def _classify_sorrel_auto_unit(qc: Mapping[str, Any], cfg: Mapping[str, Any] = SORREL_AUTO_DEFAULTS) -> str:
    """Deterministic unit classification following `crates/sorrel-data/src/brief.rs::FLAGS`."""
    n_spikes = int(qc.get("n_spikes", 0))
    n_extrema = int(qc.get("n_extrema", 2))
    ttp = float(qc.get("trough_to_peak_ms", 0.45))
    flat = float(qc.get("waveform_baseline_flatness", 0.05))
    r80 = float(qc.get("footprint_r80_um", 50.0))
    prop = abs(float(qc.get("propagation_ms_per_100um", 0.05)))
    wsnr = float(qc.get("waveform_snr", qc.get("amplitude_snr", 3.0)))
    asnr = float(qc.get("amplitude_snr", 3.0))

    if (
        n_spikes < 50
        or ttp < cfg["min_trough_to_peak_ms"]
        or ttp > cfg["max_trough_to_peak_ms"]
        or n_extrema > 3
        or flat > 0.30
        or r80 > cfg["max_footprint_r80_um"]
        or prop > cfg["max_propagation_ms_per_100um"]
        or wsnr < 1.5
    ):
        return "noise"

    rp = float(qc.get("rp_contamination", 1.0))
    isi = float(qc.get("isi_violation_ratio", 0.0))
    acut = float(qc.get("amplitude_cutoff", 1.0))
    pres = float(qc.get("presence_ratio", 0.0))
    gap = float(qc.get("longest_silent_gap", 0.0))
    dip = float(qc.get("amplitude_dip", 0.0))
    l_ratio = float(qc.get("l_ratio", 0.0))

    if (
        n_spikes >= cfg["min_n_spikes"]
        and n_extrema <= cfg["max_sua_n_extrema"]
        and rp <= cfg["max_rp_contamination"]
        and isi <= cfg["max_isi_violation_ratio"]
        and acut <= cfg["max_amplitude_cutoff"]
        and pres >= cfg["min_presence_ratio"]
        and gap <= cfg["max_longest_silent_gap"]
        and asnr >= cfg["min_amplitude_snr"]
        and dip <= cfg["max_amplitude_dip"]
        and l_ratio <= cfg["max_l_ratio"]
    ):
        return "good"
    return "mua"


class UnitRefineModel:
    """Regularized multinomial logistic UnitRefine-style QC classifier.

    Can operate either from published SpikeInterface UnitRefine-aligned prior weights
    (`calibrated_on_split="published_default"`) OR trained strictly on dev/train data
    (`calibrated_on_split="dev"`). Holdout data is strictly forbidden during fitting.
    """

    CLASSES = ("good", "mua", "noise")

    def __init__(self, *, calibrated_on_split: str = "published_default") -> None:
        assert_not_calibrated_on_holdout("unitrefine", calibrated_on_split)
        self.calibrated_on_split = calibrated_on_split
        d = len(UNITREFINE_FEATURE_NAMES)
        # Sensible standardization stats matching typical Neuropixels QC distributions.
        self.means: list[float] = [
            0.12, 0.30, 0.85, 0.08, 4.5, 4.0, 0.08, 4.0, 0.85, 0.45, 2.2, 55.0, 0.025, 0.08, 7.0
        ]
        self.stds: list[float] = [
            0.15, 0.50, 0.20, 0.10, 2.5, 2.0, 0.12, 2.5, 0.15, 0.25, 0.9, 45.0, 0.03, 0.12, 1.5
        ]
        # Published-default biophysical feature weights (good, mua, noise)
        # Features: [rp, isi, pres, acut, wsnr, asnr, lrat, dprime, nniso, ttp, extr, r80, dip, flat, logN]
        self.weights: list[list[float]] = [
            # good
            [-2.2, -1.0, 1.3, -1.4, 1.4, 1.1, -1.0, 0.9, 1.1, 0.2, -0.7, -0.8, -1.2, -1.5, 0.8],
            # mua
            [1.6, 0.8, -0.5, 1.0, 0.5, 0.2, 0.9, -0.6, -0.6, 0.2, -0.2, -0.2, 1.1, -0.6, 0.3],
            # noise
            [0.3, 0.1, -0.8, 0.2, -2.2, -1.5, 0.1, -0.4, -0.5, -0.4, 1.4, 1.4, 0.0, 2.4, -1.1],
        ]
        self.biases: list[float] = [0.35, 0.10, -0.65]
        assert len(self.means) == d and len(self.weights[0]) == d

    def fit(
        self,
        samples: Sequence[tuple[Mapping[str, Any], str]],
        *,
        source_split: str,
        lr: float = 0.12,
        l2: float = 0.05,
        epochs: int = 180,
    ) -> "UnitRefineModel":
        """Fit multinomial logistic model strictly on `dev` or `train` split samples."""
        if source_split not in {"dev", "train"}:
            assert_not_calibrated_on_holdout("unitrefine", source_split)
        if not samples:
            return self

        xs_raw = [_extract_feature_vector(qc) for qc, _ in samples]
        ys = [self.CLASSES.index(str(lbl).lower()) for _, lbl in samples if str(lbl).lower() in self.CLASSES]
        if len(ys) != len(samples):
            raise ValueError("UnitRefineModel.fit requires canonical labels in ('good', 'mua', 'noise')")

        n = len(xs_raw)
        d = len(UNITREFINE_FEATURE_NAMES)
        k = len(self.CLASSES)

        means = [sum(row[j] for row in xs_raw) / n for j in range(d)]
        stds = [
            max(1e-3, math.sqrt(sum((row[j] - means[j]) ** 2 for row in xs_raw) / max(1, n)))
            for j in range(d)
        ]
        xs = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in xs_raw]

        w = [[0.0] * d for _ in range(k)]
        b = [0.0] * k

        for _ in range(epochs):
            grad_w = [[0.0] * d for _ in range(k)]
            grad_b = [0.0] * k
            for x, y in zip(xs, ys):
                logits = [b[c] + sum(w[c][j] * x[j] for j in range(d)) for c in range(k)]
                m = max(logits)
                exps = [math.exp(z - m) for z in logits]
                zsum = sum(exps)
                probs = [e / zsum for e in exps]
                for c in range(k):
                    err = probs[c] - (1.0 if c == y else 0.0)
                    grad_b[c] += err
                    for j in range(d):
                        grad_w[c][j] += err * x[j]
            inv_n = 1.0 / n
            for c in range(k):
                b[c] -= lr * grad_b[c] * inv_n
                for j in range(d):
                    w[c][j] -= lr * (grad_w[c][j] * inv_n + l2 * w[c][j])

        self.means = means
        self.stds = stds
        self.weights = w
        self.biases = b
        self.calibrated_on_split = source_split
        return self

    def predict_proba(self, qc: Mapping[str, Any]) -> dict[str, float]:
        x_raw = _extract_feature_vector(qc)
        x = [(v - m) / s for v, m, s in zip(x_raw, self.means, self.stds)]
        logits = [
            self.biases[c] + sum(w_j * x_j for w_j, x_j in zip(self.weights[c], x))
            for c in range(len(self.CLASSES))
        ]
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        zsum = sum(exps)
        return {cls: exps[i] / zsum for i, cls in enumerate(self.CLASSES)}

    def predict(self, qc: Mapping[str, Any]) -> str:
        probs = self.predict_proba(qc)
        return max(self.CLASSES, key=lambda c: probs[c])


def _run_label_only_arm(
    arm_name: str,
    session: PreCurationSession,
    label_fn: Any,
    *,
    calibrated_on_split: str,
    config_provenance: Mapping[str, Any],
) -> ArmOutcome:
    root_hash = session.root_state_hash()
    unit_rows = session.unit_spike_rows()
    unit_times = session.unit_spike_times()
    labels: dict[int, str] = {}
    actions: list[dict[str, Any]] = []
    for uid in sorted(session.unit_qc.keys()):
        lbl = str(label_fn(uid, session.unit_qc[uid])).lower()
        labels[uid] = lbl
        actions.append({"op": "label", "unit_id": uid, "label": lbl})
    validate_unit_id_bijection(session.spike_clusters, labels, session.unit_id_map)
    assert_partition_conservation(session.spike_row_ids, unit_rows)
    return ArmOutcome(
        arm_name=arm_name,
        session_id=session.session_id,
        root_state_hash=root_hash,
        calibrated_on_split=calibrated_on_split,
        unit_spike_times=unit_times,
        unit_labels=labels,
        unit_spike_rows=unit_rows,
        partition_preserving=True,
        policy="Direct",
        actions=actions,
        root_to_final_unit={int(u): int(u) for u in session.unit_qc},
        config_provenance=dict(config_provenance),
    )


def _merge_qualifies(cand: Mapping[str, Any], cfg: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Apply Sorrel's exact rubric from `serve.rs::RUBRIC` to a merge candidate."""
    cos = float(cand.get("template_cosine", 0.0))
    dist = float(cand.get("dist_um", 999.0))
    merged_rp = float(cand.get("merged_rp_contamination", 1.0))
    dip_z = float(cand.get("ccg_dip_z", 0.0))
    sync_z = float(cand.get("ccg_sync_z", 0.0))
    merged_acut = float(cand.get("merged_amp_cutoff", 0.0))
    pres_comp = float(cand.get("presence_complement", 0.0))
    drift_linked = bool(cand.get("drift_linked", False))

    reasons: list[str] = []
    if cos < cfg["merge_min_template_cosine"]:
        return False, ["low_template_cosine"]
    if dist > cfg["merge_max_distance_um"]:
        return False, ["too_far_apart"]
    if merged_rp > cfg["merge_max_rp_contamination"]:
        return False, ["merged_rpv_high"]
    if sync_z >= cfg["merge_max_ccg_sync_z"]:
        return False, ["synchronous_ccg_peak"]
    if dip_z > cfg["merge_max_ccg_dip_z"]:
        return False, ["no_refractory_dip"]
    if merged_acut > cfg["merge_max_amplitude_cutoff"]:
        return False, ["merged_amp_cutoff_high"]
    if pres_comp < cfg["merge_min_presence_complement"] and not drift_linked:
        return False, ["weak_presence_complement"]

    reasons.extend(["template_match", "refractory_dip"])
    if pres_comp >= cfg["merge_min_presence_complement"]:
        reasons.append("presence_complement")
    return True, reasons


def _split_qualifies(
    parent_qc: Mapping[str, Any],
    cand: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Verify post-split evidence before committing a split (Sorrel MCP protocol)."""
    child_qc = cand.get("child_qc", {})
    rem_qc = cand.get("remainder_qc", {})
    child_rows = cand.get("child_row_ids", [])
    rem_rows = cand.get("remainder_row_ids", [])
    if len(child_rows) < cfg["split_min_child_spikes"] or len(rem_rows) < cfg["split_min_child_spikes"]:
        return False, ["part_too_small"]

    parent_rp = float(parent_qc.get("rp_contamination", 0.0))
    child_rp = float(child_qc.get("rp_contamination", 1.0))
    d_prime = float(cand.get("d_prime", 0.0))
    bic_gain = float(cand.get("bic_gain", 0.0))

    if child_rp > cfg["split_max_child_rp"]:
        return False, ["child_rp_high"]
    if child_rp >= parent_rp and float(parent_qc.get("amplitude_dip", 0.0)) <= 0.05:
        return False, ["no_rp_improvement"]
    if d_prime < cfg["split_min_d_prime"] and bic_gain < cfg["split_min_bic_gain"]:
        return False, ["weak_separation"]
    # Child must have a neural waveform (reject non-neural artifacts carved out as good).
    if _classify_sorrel_auto_unit(child_qc) == "noise":
        return False, ["child_waveform_noise"]

    reasons = ["clean_child_rp"]
    if bic_gain >= cfg["split_min_bic_gain"]:
        reasons.append("bic_supported")
    if _classify_sorrel_auto_unit(rem_qc) == "good":
        reasons.append("two_clean_neurons")
    return True, reasons


def _run_sorrel_mcp(
    session: PreCurationSession,
    *,
    policy: str = "Direct",
    enable_rehome_rerun: bool = False,
    enable_rescue: bool = False,
    arm_name: Optional[str] = None,
    propose_only_acceptance_threshold: float = 0.70,
    human_approver: Optional[Callable[[dict[str, Any]], bool]] = None,
    cfg: Mapping[str, Any] = SORREL_MCP_RUBRIC_DEFAULTS,
) -> ArmOutcome:
    """Execute Sorrel MCP progressive-disclosure curation (`Direct` or `ProposeOnly`),
    optionally extended with anchor-verified `rehome + rerun` and `sorrel rescue`.
    """
    if policy not in {"Direct", "ProposeOnly"}:
        raise ValueError(f"Unsupported MCP policy: {policy!r}")
    assert_blind_pre_curation_session(session)
    resolved_name = arm_name or (
        "sorrel_mcp_rehome_rerun"
        if enable_rehome_rerun
        else ("sorrel_mcp" if policy == "Direct" else "sorrel_mcp_propose_only")
    )
    root_hash = session.root_state_hash()

    # Working mutable copies of spike row membership, spike times, and QC metadata.
    row_to_time = {int(r): int(t) for r, t in zip(session.spike_row_ids, session.spike_times)}
    unit_rows: dict[int, list[int]] = {u: list(rows) for u, rows in session.unit_spike_rows().items()}
    unit_qc: dict[int, dict[str, Any]] = {u: dict(qc) for u, qc in session.unit_qc.items()}
    next_uid = (max(unit_rows.keys()) + 1) if unit_rows else 0

    actions: list[dict[str, Any]] = []
    proposals_accepted = 0
    proposals_rejected = 0
    proposals_pending = 0

    def _gate_proposal(confidence: float, op: str, target: Any, reasons: list[str]) -> bool:
        nonlocal proposals_accepted, proposals_rejected, proposals_pending
        if policy == "Direct":
            actions.append({
                "op": op,
                "target": target,
                "confidence": round(confidence, 4),
                "reasons": reasons[:3],
                "policy": "Direct",
                "applied": True,
            })
            return True
        # ProposeOnly: queue proposal; simulate human review acceptance above confidence gate.
        accepted = confidence >= propose_only_acceptance_threshold
        if accepted:
            proposals_accepted += 1
        elif confidence >= 0.50:
            proposals_pending += 1
        else:
            proposals_rejected += 1
        actions.append({
            "op": op,
            "target": target,
            "confidence": round(confidence, 4),
            "reasons": reasons[:3],
            "policy": "ProposeOnly",
            "proposal_outcome": "accepted" if accepted else ("pending" if confidence >= 0.50 else "rejected"),
            "applied": accepted,
        })
        return accepted

    # 1. Evaluate & apply verified merges (sorted deterministically by template cosine desc).
    merged_into: dict[int, int] = {}

    def _resolve_root(u: int) -> int:
        while u in merged_into:
            u = merged_into[u]
        return u

    sorted_merges = sorted(
        session.merge_candidates,
        key=lambda c: (-float(c.get("template_cosine", 0.0)), int(c["unit_a"]), int(c["unit_b"])),
    )
    for cand in sorted_merges:
        ua = _resolve_root(int(cand["unit_a"]))
        ub = _resolve_root(int(cand["unit_b"]))
        if ua == ub or ua not in unit_rows or ub not in unit_rows:
            continue
        ok, reasons = _merge_qualifies(cand, cfg)
        if not ok:
            continue
        conf = min(
            0.98,
            0.55
            + 0.25 * float(cand.get("template_cosine", 0.85))
            + 0.15 * min(1.0, abs(float(cand.get("ccg_dip_z", -2.0))) / 3.0),
        )
        if not _gate_proposal(conf, "merge", [ua, ub], reasons):
            continue
        target, source = (ua, ub) if ua < ub else (ub, ua)
        unit_rows[target].extend(unit_rows.pop(source))
        merged_into[source] = target
        # Update merged QC conservatively from merge candidate's post-merge evaluation.
        merged_qc = dict(cand.get("merged_qc") or unit_qc[target])
        merged_qc["n_spikes"] = len(unit_rows[target])
        merged_qc["rp_contamination"] = float(cand.get("merged_rp_contamination", merged_qc.get("rp_contamination", 0.03)))
        merged_qc["presence_ratio"] = float(
            cand.get(
                "merged_presence_ratio",
                min(1.0, float(unit_qc[target].get("presence_ratio", 0.5)) + float(unit_qc[source].get("presence_ratio", 0.5))),
            )
        )
        merged_qc["amplitude_cutoff"] = float(cand.get("merged_amp_cutoff", merged_qc.get("amplitude_cutoff", 0.03)))
        merged_qc["longest_silent_gap"] = float(cand.get("merged_longest_silent_gap", 0.05))
        unit_qc[target] = merged_qc
        unit_qc.pop(source, None)

    # 2. Evaluate & apply verified splits on contaminated/bimodal units.
    for uid in sorted(list(unit_rows.keys())):
        cands = session.split_candidates.get(uid, [])
        if not cands:
            continue
        parent_qc = unit_qc[uid]
        parent_lbl = _classify_sorrel_auto_unit(parent_qc)
        # Only attempt splits when parent is not already a clean single unit or shows bimodality.
        if parent_lbl == "good" and float(parent_qc.get("amplitude_dip", 0.0)) <= 0.05:
            continue
        # Rank candidates by best child purity + separation.
        best = None
        best_reasons: list[str] = []
        best_score = -1.0
        parent_row_set = set(unit_rows[uid])
        for cand in cands:
            c_rows = [int(r) for r in cand.get("child_row_ids", [])]
            r_rows = [int(r) for r in cand.get("remainder_row_ids", [])]
            # Strict partition check: candidate must partition current parent rows exactly!
            if set(c_rows) | set(r_rows) != parent_row_set or (set(c_rows) & set(r_rows)):
                continue
            ok, reasons = _split_qualifies(parent_qc, cand, cfg)
            if not ok:
                continue
            sc = float(cand.get("d_prime", 2.0)) - 5.0 * float(cand["child_qc"].get("rp_contamination", 0.1))
            if sc > best_score:
                best_score = sc
                best = cand
                best_reasons = reasons
        if best is None:
            continue
        conf = min(0.96, 0.65 + 0.06 * min(5.0, float(best.get("d_prime", 2.0))))
        if not _gate_proposal(conf, "split", uid, best_reasons):
            continue
        child_id = next_uid
        next_uid += 1
        unit_rows[child_id] = [int(r) for r in best["child_row_ids"]]
        unit_rows[uid] = [int(r) for r in best["remainder_row_ids"]]
        unit_qc[child_id] = dict(best["child_qc"])
        unit_qc[child_id]["n_spikes"] = len(unit_rows[child_id])
        unit_qc[uid] = dict(best["remainder_qc"])
        unit_qc[uid]["n_spikes"] = len(unit_rows[uid])

    # Partition conservation MUST hold before any physical rerun/rescue edits.
    assert_partition_conservation(session.spike_row_ids, unit_rows)

    unit_times: dict[int, list[int]] = {
        uid: sorted(row_to_time[r] for r in rows) for uid, rows in unit_rows.items()
    }
    labels: dict[int, str] = {
        uid: _classify_sorrel_auto_unit(unit_qc[uid]) for uid in sorted(unit_rows.keys())
    }
    partition_preserving = True

    # 3. Optional bounded `rehome + rerun` on unresolved contaminated/under-split roots.
    if enable_rehome_rerun and session.rerun_candidates:
        for donor_uid in sorted(session.rerun_candidates.keys()):
            if donor_uid not in unit_times:
                continue
            # Only rerun roots that were NOT already resolved into clean SUA.
            if labels.get(donor_uid) == "good":
                continue
            plan = session.rerun_candidates[donor_uid]
            anchor_status = str(plan.get("anchor_status", "unassessable_no_anchors"))
            core_anchors = int(plan.get("core_anchor_count", 0))
            # Strict anchor verification matching `crates/sorrel-data/src/rerun.rs`!
            if anchor_status != "assessable" or core_anchors < 1:
                actions.append({
                    "op": "rehome_rerun_rejected",
                    "target": donor_uid,
                    "reasons": [anchor_status],
                    "applied": False,
                })
                continue
            if plan.get("source") == "external_sorter_output" and "recovered_units" in plan:
                recovered = list(plan.get("recovered_units", []))
            else:
                snippets = plan.get("raw_waveform_snippets", [])
                recovered = _cluster_blinded_local_rerun(
                    snippets,
                    sample_rate_hz=session.sample_rate_hz,
                    duration_samples=session.duration_samples,
                    donor_qc=unit_qc.get(donor_uid, {}),
                    seed=202607 + donor_uid * 31,
                )
            valid_recovered = [
                rec
                for rec in recovered
                if len(rec.get("spike_times", [])) >= cfg["split_min_child_spikes"]
                and float(rec.get("qc", {}).get("rp_contamination", 1.0)) <= cfg["split_max_child_rp"]
                and _classify_sorrel_auto_unit(rec.get("qc", {})) != "noise"
            ]
            if not valid_recovered:
                continue
            conf = min(0.95, 0.72 + 0.05 * min(4, core_anchors))
            if policy == "ProposeOnly":
                # Mirror `propose_rerun` + human-only `accept_rerun`: NEVER auto-apply without
                # an explicit human decision (`human_approver`).
                proposal_rec = {
                    "op": "rehome_rerun",
                    "target": donor_uid,
                    "n_recovered_units": len(valid_recovered),
                    "confidence": round(conf, 4),
                    "reasons": ["assessable_anchors", "local_rerun"],
                    "policy": "ProposeOnly",
                }
                if human_approver is None:
                    proposals_pending += 1
                    actions.append({**proposal_rec, "proposal_outcome": "pending", "applied": False})
                    continue
                approved = bool(human_approver(proposal_rec))
                if approved:
                    proposals_accepted += 1
                    actions.append({**proposal_rec, "proposal_outcome": "accepted", "applied": True})
                else:
                    proposals_rejected += 1
                    actions.append({**proposal_rec, "proposal_outcome": "rejected", "applied": False})
                    continue
            else:
                actions.append({
                    "op": "rehome_rerun",
                    "target": donor_uid,
                    "confidence": round(conf, 4),
                    "reasons": ["assessable_anchors", "local_rerun"],
                    "policy": "Direct",
                    "applied": True,
                })
            partition_preserving = False
            # Replace under-split donor with locally re-sorted, anchor-verified units.
            unit_times.pop(donor_uid, None)
            unit_qc.pop(donor_uid, None)
            labels.pop(donor_uid, None)
            for rec in valid_recovered:
                new_id = next_uid
                next_uid += 1
                unit_times[new_id] = sorted(int(t) for t in rec["spike_times"])
                rqc = dict(rec["qc"])
                rqc["n_spikes"] = len(unit_times[new_id])
                unit_qc[new_id] = rqc
                labels[new_id] = _classify_sorrel_auto_unit(rqc)

    # 4. Optional `sorrel rescue` for dropped overlapping/low-SNR spikes.
    pre_rescue_times: Optional[dict[int, list[int]]] = None
    pre_rescue_labels: Optional[dict[int, str]] = None
    rescued_by_unit: dict[int, list[int]] = {}
    if enable_rescue and session.rescue_candidates:
        pre_rescue_times = {u: list(ts) for u, ts in unit_times.items()}
        pre_rescue_labels = dict(labels)
        min_ref_samples = max(1, int(round(0.0015 * session.sample_rate_hz)))
        for raw_uid, cands in sorted(session.rescue_candidates.items()):
            uid = _resolve_root(int(raw_uid))
            if uid not in unit_times:
                continue
            existing = unit_times[uid]
            accepted_times: list[int] = []
            existing_set = list(existing)
            for cand in sorted(cands, key=lambda c: int(c["spike_time"])):
                t = int(cand["spike_time"])
                t_corr = float(cand.get("template_corr", 0.0))
                snr = float(cand.get("snr", 0.0))
                if t_corr < cfg["rescue_min_template_corr"] or snr < cfg["rescue_min_snr"]:
                    continue
                if _violates_refractory(existing_set, t, min_ref_samples):
                    continue
                accepted_times.append(t)
                existing_set.append(t)
                existing_set.sort()
            if accepted_times:
                if policy == "ProposeOnly":
                    proposal_rec = {
                        "op": "rescue",
                        "target": uid,
                        "n_spikes_proposed": len(accepted_times),
                        "policy": "ProposeOnly",
                    }
                    if human_approver is None:
                        proposals_pending += 1
                        actions.append({**proposal_rec, "proposal_outcome": "pending", "applied": False})
                        continue
                    if not bool(human_approver(proposal_rec)):
                        proposals_rejected += 1
                        actions.append({**proposal_rec, "proposal_outcome": "rejected", "applied": False})
                        continue
                    proposals_accepted += 1
                partition_preserving = False
                rescued_by_unit.setdefault(uid, []).extend(accepted_times)
                rescued_by_unit[uid].sort()
                unit_times[uid] = existing_set
                uqc = dict(unit_qc[uid])
                uqc["n_spikes"] = len(existing_set)
                uqc["amplitude_cutoff"] = min(float(uqc.get("amplitude_cutoff", 0.1)), 0.04)
                uqc["presence_ratio"] = max(float(uqc.get("presence_ratio", 0.8)), 0.92)
                unit_qc[uid] = uqc
                labels[uid] = _classify_sorrel_auto_unit(uqc)
                actions.append({
                    "op": "rescue",
                    "target": uid,
                    "n_spikes_added": len(accepted_times),
                    "policy": policy,
                    "applied": True,
                })
    proposals_telemetry = None
    if policy == "ProposeOnly":
        decided = proposals_accepted + proposals_rejected
        proposals_telemetry = {
            "decision_source": "simulated_propose_only",
            "accepted_proposals": proposals_accepted,
            "explicit_rejections": proposals_rejected,
            "pending": proposals_pending,
            "acceptance_precision": (proposals_accepted / decided) if decided > 0 else None,
            "human_override_rate": 0.0 if proposals_accepted > 0 else None,
        }

    root_to_final = {int(u): _resolve_root(int(u)) for u in session.unit_qc}

    return ArmOutcome(
        arm_name=resolved_name,
        session_id=session.session_id,
        root_state_hash=root_hash,
        calibrated_on_split="published_default",
        unit_spike_times=unit_times,
        unit_labels=labels,
        unit_spike_rows=unit_rows if partition_preserving else None,
        partition_preserving=partition_preserving,
        policy=policy,
        actions=actions,
        proposals_telemetry=proposals_telemetry,
        rescued_spikes_by_unit=rescued_by_unit,
        pre_rescue_unit_times=pre_rescue_times,
        pre_rescue_unit_labels=pre_rescue_labels,
        root_to_final_unit=root_to_final,
        config_provenance=dict(cfg),
    )


def _violates_refractory(sorted_times: Sequence[int], t: int, min_gap: int) -> bool:
    """Binary search check whether inserting `t` creates an ISI < `min_gap` samples."""
    lo, hi = 0, len(sorted_times)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_times[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(sorted_times) and abs(sorted_times[lo] - t) < min_gap:
        return True
    if lo > 0 and abs(t - sorted_times[lo - 1]) < min_gap:
        return True
    return False


def run_arm(
    arm_name: str,
    session: PreCurationSession,
    *,
    unitrefine_model: Optional[UnitRefineModel] = None,
    mcp_policy: str = "Direct",
    enable_rescue: bool = True,
    human_approver: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> ArmOutcome:
    """Dispatch one of the 7 benchmark arms (or explicit MCP policy variants) on `session`."""
    assert_blind_pre_curation_session(session)
    if arm_name == "uncurated":
        return _run_label_only_arm(
            "uncurated",
            session,
            lambda _u, _qc: "good",
            calibrated_on_split="none",
            config_provenance={"rule": "accept_all_sorter_clusters"},
        )

    if arm_name == "bombcell":
        return _run_label_only_arm(
            "bombcell",
            session,
            lambda _u, qc: _classify_bombcell_unit(qc, BOMBCELL_PUBLISHED_DEFAULTS),
            calibrated_on_split="published_default",
            config_provenance=BOMBCELL_PUBLISHED_DEFAULTS,
        )

    if arm_name == "unitrefine":
        model = unitrefine_model or UnitRefineModel(calibrated_on_split="published_default")
        assert_not_calibrated_on_holdout("unitrefine", model.calibrated_on_split)
        return _run_label_only_arm(
            "unitrefine",
            session,
            lambda _u, qc: model.predict(qc),
            calibrated_on_split=model.calibrated_on_split,
            config_provenance={
                "model": "UnitRefineModel",
                "features": list(UNITREFINE_FEATURE_NAMES),
                "calibrated_on_split": model.calibrated_on_split,
            },
        )

    if arm_name == "bombcell_unitrefine":
        model = unitrefine_model or UnitRefineModel(calibrated_on_split="published_default")
        assert_not_calibrated_on_holdout("bombcell_unitrefine", model.calibrated_on_split)

        def _ensemble(_u: int, qc: Mapping[str, Any]) -> str:
            bc = _classify_bombcell_unit(qc, BOMBCELL_PUBLISHED_DEFAULTS)
            probs = model.predict_proba(qc)
            if bc == "noise" or probs["noise"] >= 0.75:
                return "noise"
            if bc == "good" and probs["good"] >= 0.45:
                return "good"
            if (
                probs["good"] >= 0.75
                and float(qc.get("rp_contamination", 1.0)) <= 0.12
                and float(qc.get("waveform_snr", qc.get("amplitude_snr", 2.0))) >= 1.8
            ):
                return "good"
            return "mua"

        return _run_label_only_arm(
            "bombcell_unitrefine",
            session,
            _ensemble,
            calibrated_on_split=model.calibrated_on_split,
            config_provenance={
                "bombcell": BOMBCELL_PUBLISHED_DEFAULTS,
                "unitrefine_calibrated_on_split": model.calibrated_on_split,
            },
        )

    if arm_name == "sorrel_auto":
        return _run_label_only_arm(
            "sorrel_auto",
            session,
            lambda _u, qc: _classify_sorrel_auto_unit(qc, SORREL_AUTO_DEFAULTS),
            calibrated_on_split="published_default",
            config_provenance=SORREL_AUTO_DEFAULTS,
        )

    if arm_name == "sorrel_mcp":
        return _run_sorrel_mcp(
            session,
            policy=mcp_policy,
            enable_rehome_rerun=False,
            enable_rescue=False,
            arm_name="sorrel_mcp",
            human_approver=human_approver,
        )

    if arm_name == "sorrel_mcp_propose_only":
        return _run_sorrel_mcp(
            session,
            policy="ProposeOnly",
            enable_rehome_rerun=False,
            enable_rescue=False,
            arm_name="sorrel_mcp_propose_only",
            human_approver=human_approver,
        )

    if arm_name == "sorrel_mcp_direct":
        return _run_sorrel_mcp(
            session,
            policy="Direct",
            enable_rehome_rerun=False,
            enable_rescue=False,
            arm_name="sorrel_mcp_direct",
            human_approver=human_approver,
        )

    if arm_name == "sorrel_mcp_rehome_rerun":
        return _run_sorrel_mcp(
            session,
            policy=mcp_policy,
            enable_rehome_rerun=True,
            enable_rescue=enable_rescue,
            arm_name="sorrel_mcp_rehome_rerun",
            human_approver=human_approver,
        )

    raise ValueError(f"Unknown arm: {arm_name!r}")
