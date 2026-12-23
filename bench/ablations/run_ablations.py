#!/usr/bin/env python3
"""Agentic Representation, Modality & Open-Weight Model Ablation Runner.

Varies three orthogonal factors while logging exact input/output/vision tokens,
wall latency, USD API cost (exact `$0.00` for local GPU open-weight inference),
predicate-flip count, and curation F1:

  1. Encoding ablation:
       - `raw_json`      (verbose JSON QC dump)
       - `text_table`    (unquantised TSV text table)
       - `brief_mdl_sax` (decision-lossless L1->L3 + MDL mode-delta + RLE + SAX)
  2. Modality ablation:
       - `text_only`            (`brief` + text `probe`)
       - `multimodal_png_probe` (`brief` + `probe` + Thread 3 640x480 PNG plot probe)
  3. Model-tier & Privacy ablation:
       - Frontier cloud models (`claude-opus-4-6`, `gpt-5.4`)
       - Local open-weight models via OpenAI-compatible HTTP endpoints
         (`vllm`, `ollama`, `llama.cpp`: Qwen, Llama, Gemma, DeepSeek -> `$0.00`,
         `privacy_mode="offline_local"` for clinical human intracranial labs)

All runs record provenance-pinned receipts in `bench/regimes/regimes_results.sqlite`
and respect sealed holdout isolation via `HoldoutGuard`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.ablations"

from bench.regimes.hygiene import (
    HoldoutGuard,
    HoldoutLockedError,
    HoldoutUnlockRequest,
    RegimeStore,
    SplitLeakageError,
    add_holdout_cli_args,
    assert_isolated_write_path,
    assert_no_holdout_leak_in_payload,
    compute_scorer_provenance,
    utc_now_iso,
)
from bench.regimes.scorer import (
    stratified_bootstrap_ci,
    unit_label_f1,
)

from . import ABLATION_SCHEMA_VERSION
from .encodings import ENCODINGS, encode_session
from .model_clients import (
    DEFAULT_MODEL_CATALOG,
    ModelSpec,
    OpenAICompatibleClient,
    simulate_model_curation,
)
from .visual_probe import VisualProbeArtifact, invoke_sorrel_plot_probe, verify_png_bytes

MODALITIES = ("text_only", "multimodal_png_probe")


@dataclass(frozen=True)
class AblationSessionFixture:
    """Self-contained session with QC metrics, relations, and reference labels."""

    session_id: str
    split: str
    stratum: str
    unit_qc: dict[int, dict[str, Any]]
    merge_candidates: list[dict[str, Any]]
    split_candidates: dict[int, list[dict[str, Any]]]
    true_labels: dict[int, str]
    borderline_unit_ids: list[int]


def build_ablation_fixtures(
    *,
    split: str = "dev",
    n_sessions: int = 4,
    units_per_session: int = 60,
    seed: int = 202655,
) -> list[AblationSessionFixture]:
    """Build deterministic multi-unit ablation sessions including clear & visually borderline units."""
    base_seed = seed if split == "dev" else seed + 77777
    fixtures: list[AblationSessionFixture] = []

    for s_idx in range(n_sessions):
        rng = random.Random(base_seed + s_idx * 101)
        unit_qc: dict[int, dict[str, Any]] = {}
        true_labels: dict[int, str] = {}
        borderline_ids: list[int] = []
        merge_cands: list[dict[str, Any]] = []
        split_cands: dict[int, list[dict[str, Any]]] = {}

        uid = 10
        n_clean = int(units_per_session * 0.50)
        n_border = int(units_per_session * 0.18)
        n_mua = int(units_per_session * 0.18)
        n_noise = max(4, units_per_session - n_clean - n_border - n_mua)

        # Clean single units (should compress into RLE CLEAN(...) in brief_mdl_sax!)
        for _ in range(n_clean):
            rp = rng.uniform(0.005, 0.055)
            pres = rng.uniform(0.92, 0.99)
            acut = rng.uniform(0.005, 0.045)
            unit_qc[uid] = {
                "n_spikes": rng.randint(450, 1200),
                "rp_contamination": round(rp, 5),
                "isi_violation_ratio": round(rp * 1.1, 5),
                "presence_ratio": round(pres, 5),
                "longest_silent_gap": round(rng.uniform(0.01, 0.08), 5),
                "amplitude_cutoff": round(acut, 5),
                "drift_correlation": round(rng.uniform(-0.22, 0.22), 4),
                "amplitude_snr": round(rng.uniform(3.2, 6.8), 4),
                "waveform_snr": round(rng.uniform(4.5, 8.5), 4),
                "n_extrema": 2,
                "trough_to_peak_ms": round(rng.uniform(0.32, 0.68), 4),
                "n_active_channels": rng.randint(4, 10),
                "footprint_r80_um": round(rng.uniform(25.0, 65.0), 2),
                "propagation_ms_per_100um": round(rng.uniform(0.01, 0.09), 4),
                "amplitude_dip": round(rng.uniform(0.006, 0.022), 4),
                "l_ratio": round(rng.uniform(0.008, 0.04), 4),
                "composite_quality": round(rng.uniform(0.82, 0.98), 4),
                "waveform_baseline_flatness": round(rng.uniform(0.02, 0.09), 4),
                "acg_bins": [0, 0, 3, 9, 15, 19, 20, 19, 18, 17, 17, 16],
                "amp_t_bins": [1.0, 0.99, 1.01, 1.0, 0.98, 1.01, 1.0, 0.99, 1.0, 1.0],
            }
            true_labels[uid] = "good"
            uid += 1

        # Visually borderline units (hover near flag thresholds; PNG ACG/waveform resolves ambiguity!)
        for b_idx in range(n_border):
            borderline_ids.append(uid)
            kind = b_idx % 3
            if kind == 0:
                # True good unit with mild drift/presence flag (clean ACG refractory dip in PNG!)
                unit_qc[uid] = {
                    "n_spikes": rng.randint(360, 620),
                    "rp_contamination": 0.0985,  # Right below 0.10 threshold -> tests decision-lossless quantise!
                    "isi_violation_ratio": 0.28,
                    "presence_ratio": 0.84,      # Triggers PRES (<0.9) -> expanded in L2 card
                    "longest_silent_gap": 0.14,
                    "amplitude_cutoff": 0.088,
                    "drift_correlation": 0.48,
                    "amplitude_snr": 2.45,
                    "waveform_snr": 3.4,
                    "n_extrema": 2,
                    "trough_to_peak_ms": 0.44,
                    "n_active_channels": 6,
                    "footprint_r80_um": 58.0,
                    "propagation_ms_per_100um": 0.08,
                    "amplitude_dip": 0.032,
                    "l_ratio": 0.085,
                    "composite_quality": 0.68,
                    "waveform_baseline_flatness": 0.07,
                    "acg_bins": [0, 0, 4, 11, 16, 19, 19, 18, 18, 17, 17, 17],
                    "amp_t_bins": [1.08, 1.04, 1.01, 0.99, 0.97, 0.95, 0.94, 0.93, 0.92, 0.91],
                }
                true_labels[uid] = "good"
            elif kind == 1:
                # Subtle contaminated MUA hovering right above RPV=0.10 (filled ACG refractory bins in PNG!)
                unit_qc[uid] = {
                    "n_spikes": rng.randint(380, 680),
                    "rp_contamination": 0.1015,  # Right above 0.10 -> lossy 2-sigfig rounding FLIPS this!
                    "isi_violation_ratio": 0.49,
                    "presence_ratio": 0.87,
                    "longest_silent_gap": 0.12,
                    "amplitude_cutoff": 0.095,
                    "drift_correlation": 0.22,
                    "amplitude_snr": 2.6,
                    "waveform_snr": 3.3,
                    "n_extrema": 2,
                    "trough_to_peak_ms": 0.48,
                    "n_active_channels": 6,
                    "footprint_r80_um": 65.0,
                    "propagation_ms_per_100um": 0.09,
                    "amplitude_dip": 0.049,
                    "l_ratio": 0.095,
                    "composite_quality": 0.62,
                    "waveform_baseline_flatness": 0.09,
                    "acg_bins": [7, 9, 14, 17, 18, 18, 17, 17, 16, 16, 16, 16],
                    "amp_t_bins": [1.0, 0.92, 1.06, 0.88, 1.04, 0.90, 1.02, 0.89, 1.01, 0.93],
                }
                true_labels[uid] = "mua"
            else:
                # Subtle baseline-oscillation artifact (passes rough scalar checks, caught by visual waveform PNG!)
                unit_qc[uid] = {
                    "n_spikes": rng.randint(320, 500),
                    "rp_contamination": 0.085,
                    "isi_violation_ratio": 0.35,
                    "presence_ratio": 0.83,
                    "longest_silent_gap": 0.15,
                    "amplitude_cutoff": 0.09,
                    "drift_correlation": 0.30,
                    "amplitude_snr": 2.15,
                    "waveform_snr": 2.2,
                    "n_extrema": 3,
                    "trough_to_peak_ms": 0.38,
                    "n_active_channels": 8,
                    "footprint_r80_um": 108.0,
                    "propagation_ms_per_100um": 0.18,
                    "amplitude_dip": 0.038,
                    "l_ratio": 0.092,
                    "composite_quality": 0.58,
                    "waveform_baseline_flatness": 0.36,
                    "acg_bins": [5, 6, 10, 12, 13, 13, 12, 13, 12, 12, 12, 12],
                    "amp_t_bins": [0.7, 1.2, 0.8, 1.1, 0.7, 1.3, 0.8, 1.1, 0.7, 1.2],
                }
                true_labels[uid] = "noise"
            uid += 2

        # Clear MUA units
        for _ in range(n_mua):
            rp = rng.uniform(0.20, 0.48)
            unit_qc[uid] = {
                "n_spikes": rng.randint(400, 900),
                "rp_contamination": round(rp, 5),
                "isi_violation_ratio": round(rng.uniform(0.9, 2.4), 5),
                "presence_ratio": round(rng.uniform(0.75, 0.96), 5),
                "longest_silent_gap": round(rng.uniform(0.05, 0.25), 5),
                "amplitude_cutoff": round(rng.uniform(0.15, 0.32), 5),
                "drift_correlation": round(rng.uniform(-0.3, 0.3), 4),
                "amplitude_snr": round(rng.uniform(2.0, 3.3), 4),
                "waveform_snr": round(rng.uniform(2.3, 3.8), 4),
                "n_extrema": 2,
                "trough_to_peak_ms": round(rng.uniform(0.30, 0.75), 4),
                "n_active_channels": rng.randint(4, 10),
                "footprint_r80_um": round(rng.uniform(45.0, 98.0), 2),
                "propagation_ms_per_100um": round(rng.uniform(0.02, 0.14), 4),
                "amplitude_dip": round(rng.uniform(0.06, 0.13), 4),
                "l_ratio": round(rng.uniform(0.16, 0.42), 4),
                "composite_quality": round(rng.uniform(0.30, 0.55), 4),
                "waveform_baseline_flatness": round(rng.uniform(0.04, 0.12), 4),
                "acg_bins": [11, 13, 15, 16, 16, 16, 15, 16, 15, 15, 15, 15],
                "amp_t_bins": [1.0, 0.9, 1.1, 0.88, 1.08, 0.92, 1.05, 0.9, 1.0, 0.95],
            }
            true_labels[uid] = "mua"
            uid += 2

        # Clear noise units
        for _ in range(n_noise):
            unit_qc[uid] = {
                "n_spikes": rng.randint(90, 260),
                "rp_contamination": round(rng.uniform(0.45, 0.90), 5),
                "isi_violation_ratio": round(rng.uniform(1.8, 4.5), 5),
                "presence_ratio": round(rng.uniform(0.25, 0.65), 5),
                "longest_silent_gap": round(rng.uniform(0.30, 0.65), 5),
                "amplitude_cutoff": round(rng.uniform(0.22, 0.45), 5),
                "drift_correlation": round(rng.uniform(-0.3, 0.3), 4),
                "amplitude_snr": round(rng.uniform(0.6, 1.3), 4),
                "waveform_snr": round(rng.uniform(0.7, 1.3), 4),
                "n_extrema": 5,
                "trough_to_peak_ms": round(rng.choice([0.07, 1.75]), 4),
                "n_active_channels": 22,
                "footprint_r80_um": round(rng.uniform(180.0, 250.0), 2),
                "propagation_ms_per_100um": round(rng.uniform(0.32, 0.55), 4),
                "amplitude_dip": round(rng.uniform(0.01, 0.04), 4),
                "l_ratio": round(rng.uniform(0.35, 0.80), 4),
                "composite_quality": round(rng.uniform(0.05, 0.22), 4),
                "waveform_baseline_flatness": round(rng.uniform(0.42, 0.72), 4),
                "acg_bins": [20, 19, 18, 17, 17, 16, 17, 16, 16, 16, 15, 16],
                "amp_t_bins": [0.4, 1.4, 0.5, 1.3, 0.6, 1.2, 0.4, 1.5, 0.5, 1.1],
            }
            true_labels[uid] = "noise"
            uid += 2

        fixtures.append(
            AblationSessionFixture(
                session_id=f"abl-{split}-np-{s_idx:02d}",
                split=split,
                stratum="np_384_ablation",
                unit_qc=unit_qc,
                merge_candidates=merge_cands,
                split_candidates=split_cands,
                true_labels=true_labels,
                borderline_unit_ids=borderline_ids,
            )
        )
    return fixtures


def run_ablation_suite(
    *,
    split: str = "dev",
    unlock_holdout: bool = False,
    reason: str = "",
    store: Optional[RegimeStore] = None,
    guard: Optional[HoldoutGuard] = None,
    fixtures: Optional[Sequence[AblationSessionFixture]] = None,
    models: Sequence[ModelSpec] = DEFAULT_MODEL_CATALOG,
    encodings: Sequence[str] = ENCODINGS,
    modalities: Sequence[str] = MODALITIES,
    live_endpoint_overrides: Optional[Mapping[str, str]] = None,
    dataset_dir: Optional[Path] = None,
    n_boot: int = 800,
    seed: int = 202655,
) -> dict[str, Any]:
    """Execute the 3-factor orthogonal ablation suite (`Encoding x Modality x Model-Tier`).

    Logs every run into `ablation_runs` in `regimes_results.sqlite` (when `store`/`guard`
    provided) and produces Figure 3 ablation panels + Pareto frontier data.
    """
    provenance = compute_scorer_provenance()
    # ALWAYS enforce holdout authorization AND require an audit-backed store/guard on holdout!
    if guard is not None:
        store = guard.store
        guard.authorize_split(split, unlock=unlock_holdout, reason=reason)
    elif store is not None:
        guard = HoldoutGuard(store, provenance=provenance)
        guard.authorize_split(split, unlock=unlock_holdout, reason=reason)
    elif split == "holdout":
        raise HoldoutLockedError(
            "Holdout ablation evaluation requires a HoldoutGuard or RegimeStore so every truth read is audit-logged."
        )

    sessions = list(fixtures) if fixtures is not None else build_ablation_fixtures(split=split, seed=seed)
    if not sessions:
        raise ValueError("Ablation suite requires at least one session fixture")
    for sess in sessions:
        if sess.split != split:
            raise SplitLeakageError(
                f"Ablation fixture {sess.session_id!r} has split={sess.split!r}, expected {split!r}"
            )
    sealed_sids = [s.session_id for s in sessions] if split == "holdout" else []
    if split == "holdout":
        assert_no_holdout_leak_in_payload({"reason": reason}, sealed_sids)
    overrides = dict(live_endpoint_overrides or {})
    from .visual_probe import _text_only_restriction_active

    text_only_enforced = _text_only_restriction_active()
    # Pre-render PNG visual probes for borderline units once per session (unless SORREL_MCP_TEXT_ONLY=1).
    session_visual_probes: dict[str, list[VisualProbeArtifact]] = {}
    for sess in sessions:
        probes: list[VisualProbeArtifact] = []
        if not text_only_enforced and "multimodal_png_probe" in modalities:
            for uid in sess.borderline_unit_ids:
                vp = invoke_sorrel_plot_probe(dataset_dir, f"plot {uid}", unit_id=uid, qc=sess.unit_qc[uid])
                ok, w, h = verify_png_bytes(vp.png_bytes)
                if not ok:
                    raise RuntimeError(f"Generated visual probe PNG failed integrity verification for unit {uid}")
                probes.append(vp)
        session_visual_probes[sess.session_id] = probes

    # Factor 1: Encoding ablation (held at anchor frontier model + text_only)
    anchor_model = next((m for m in models if m.model_tier == "frontier_cloud"), models[0])

    # Run complete structured orthogonal grid:
    # - All Encodings x anchor_model x text_only
    # - All Modalities x brief_mdl_sax x vision-capable models (cloud + local)
    # - All Models x brief_mdl_sax x (text_only + multimodal if vision-capable)
    cells_to_run: list[tuple[str, str, ModelSpec]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add_cell(enc: str, mod: str, spec: ModelSpec) -> None:
        key = (enc, mod, spec.model_id)
        if key not in seen_keys:
            seen_keys.add(key)
            cells_to_run.append((enc, mod, spec))

    # 1. Encoding sweep on anchor cloud + strongest local open-weight model
    anchor_local = next((m for m in models if m.model_tier == "local_open_weight"), models[-1])
    for enc in encodings:
        _add_cell(enc, "text_only", anchor_model)
        _add_cell(enc, "text_only", anchor_local)

    # 2. Modality sweep on brief_mdl_sax for every vision-capable model
    for spec in models:
        for mod in modalities:
            if mod == "multimodal_png_probe" and (not spec.supports_vision or text_only_enforced):
                continue
            _add_cell("brief_mdl_sax", mod, spec)

    all_cell_summaries: list[dict[str, Any]] = []
    tidy_rows: list[dict[str, Any]] = []
    holdout_audit_entry = None
    encoding_slice: dict[str, Any] = {}
    encoding_compression_ratio = 1.0
    modality_slice: dict[str, Any] = {}
    model_tier_slice: dict[str, Any] = {}

    def _run_scoring_body(tx: Optional[dict[str, Any]]) -> None:
        nonlocal holdout_audit_entry, encoding_slice, encoding_compression_ratio, modality_slice, model_tier_slice
        for c_idx, (enc, mod, spec) in enumerate(cells_to_run):
            per_sess: list[dict[str, Any]] = []
            for sess in sessions:
                encoded = encode_session(enc, sess.unit_qc, sess.merge_candidates, sess.split_candidates)
                vps = session_visual_probes[sess.session_id] if mod == "multimodal_png_probe" else ()

                if spec.model_id in overrides:
                    client = OpenAICompatibleClient(spec, endpoint_url=overrides[spec.model_id])
                    inf = client.curate(encoded, visual_probes=vps)
                else:
                    inf = simulate_model_curation(
                        spec, encoded, sess.unit_qc, visual_probes=vps, merge_candidates=sess.merge_candidates
                    )

                if tx is not None:
                    tx["truth_read"] = True
                uids = sorted(sess.true_labels.keys())
                y_true = [sess.true_labels[u] for u in uids]
                y_pred = [inf.predicted_labels.get(u, "mua") for u in uids]
                f1s = unit_label_f1(y_true, y_pred)

                row_rec = {
                    "session_id": sess.session_id,
                    "stratum": sess.stratum,
                    "encoding": enc,
                    "modality": mod,
                    "model_tier": spec.model_tier,
                    "model_name": spec.model_id,
                    "backend": inf.backend_used,
                    "privacy_mode": inf.privacy_mode,
                    "split": split,
                    "input_tokens": inf.input_tokens,
                    "output_tokens": inf.output_tokens,
                    "vision_tokens": inf.vision_tokens,
                    "total_tokens": inf.input_tokens + inf.output_tokens + inf.vision_tokens,
                    "wall_latency_s": inf.wall_latency_s,
                    "cost_usd": inf.cost_usd,
                    "predicate_flip_count": encoded.predicate_flip_count,
                    "curation_f1": round(f1s["macro_f1"], 6),
                    "sua_f1": round(f1s["sua_f1"], 6),
                    "sua_precision": round(f1s["sua_precision"], 6),
                    "sua_recall": round(f1s["sua_recall"], 6),
                    "n_units_total": encoded.n_units_total,
                    "n_units_expanded": encoded.n_units_expanded,
                    "n_visual_probes": len(vps),
                    "scorer_sha256": provenance["scorer_sha256"],
                }
                per_sess.append(row_rec)
                if store is not None and split == "dev":
                    store.record_ablation(row_rec)

            strata = [r["stratum"] for r in per_sess]
            mean_in = sum(r["input_tokens"] for r in per_sess) / len(per_sess)
            mean_out = sum(r["output_tokens"] for r in per_sess) / len(per_sess)
            mean_vis = sum(r["vision_tokens"] for r in per_sess) / len(per_sess)
            mean_lat = sum(r["wall_latency_s"] for r in per_sess) / len(per_sess)
            mean_cost = sum(r["cost_usd"] for r in per_sess) / len(per_sess)
            total_flips = sum(r["predicate_flip_count"] for r in per_sess)
            f1_ci = stratified_bootstrap_ci([r["curation_f1"] for r in per_sess], strata, n_boot=n_boot, seed=seed + c_idx)
            sua_f1_ci = stratified_bootstrap_ci([r["sua_f1"] for r in per_sess], strata, n_boot=n_boot, seed=seed + 200 + c_idx)

            cell = {
                "encoding": enc,
                "modality": mod,
                "model_tier": spec.model_tier,
                "model_name": spec.model_id,
                "backend": per_sess[0]["backend"],
                "privacy_mode": spec.privacy_mode,
                "offline_viable": spec.privacy_mode == "offline_local" and mean_cost == 0.0,
                "n_sessions": len(per_sess),
                "mean_input_tokens": round(mean_in, 1),
                "mean_output_tokens": round(mean_out, 1),
                "mean_vision_tokens": round(mean_vis, 1),
                "mean_total_tokens": round(mean_in + mean_out + mean_vis, 1),
                "mean_wall_latency_s": round(mean_lat, 4),
                "mean_cost_usd": round(mean_cost, 6),
                "total_predicate_flips": total_flips,
                "curation_f1": f1_ci,
                "sua_f1": sua_f1_ci,
            }
            all_cell_summaries.append(cell)
            tidy_rows.append({
                "panel": "D_ablation_pareto",
                "regime": "ablations",
                "split": split,
                "encoding": enc,
                "modality": mod,
                "model_tier": spec.model_tier,
                "model_name": spec.model_id,
                "backend": cell["backend"],
                "privacy_mode": spec.privacy_mode,
                "mean_input_tokens": cell["mean_input_tokens"],
                "mean_output_tokens": cell["mean_output_tokens"],
                "mean_vision_tokens": cell["mean_vision_tokens"],
                "mean_wall_latency_s": cell["mean_wall_latency_s"],
                "mean_cost_usd": cell["mean_cost_usd"],
                "total_predicate_flips": total_flips,
                "curation_f1": f1_ci["point_estimate"],
                "curation_f1_ci_lo": f1_ci["ci_lo"],
                "curation_f1_ci_hi": f1_ci["ci_hi"],
                "sua_f1": sua_f1_ci["point_estimate"],
            })
        # Organize clean factor slices for Figure 3 & manuscript reporting.
        encoding_slice = {
            c["encoding"]: c
            for c in all_cell_summaries
            if c["modality"] == "text_only" and c["model_name"] == anchor_model.model_id
        }
        raw_tok = encoding_slice.get("raw_json", {}).get("mean_input_tokens", 1.0)
        brief_tok = encoding_slice.get("brief_mdl_sax", {}).get("mean_input_tokens", 1.0)
        encoding_compression_ratio = round(raw_tok / max(1.0, brief_tok), 3)

        modality_slice = {
            c["modality"]: c
            for c in all_cell_summaries
            if c["encoding"] == "brief_mdl_sax" and c["model_name"] == anchor_model.model_id
        }

        model_tier_slice = {
            "frontier_cloud": [
                c for c in all_cell_summaries
                if c["encoding"] == "brief_mdl_sax" and c["modality"] == "text_only" and c["model_tier"] == "frontier_cloud"
            ],
            "local_open_weight": [
                c for c in all_cell_summaries
                if c["encoding"] == "brief_mdl_sax" and c["modality"] == "text_only" and c["model_tier"] == "local_open_weight"
            ],
        }

        if split == "holdout" and guard is not None:
            agg_payload = {
                "encoding_compression_ratio": encoding_compression_ratio,
                "n_cells": len(all_cell_summaries),
                "brief_text_f1": encoding_slice.get("brief_mdl_sax", {}).get("curation_f1"),
                "brief_multimodal_f1": modality_slice.get("multimodal_png_probe", {}).get("curation_f1"),
            }
            assert_no_holdout_leak_in_payload(agg_payload, sealed_sids)
            holdout_audit_entry = guard.record_holdout_evaluation(
                regime="ablations",
                unlock=unlock_holdout,
                reason=reason,
                baseline_arm="raw_json_text_only",
                candidate_arm="brief_mdl_sax_multimodal",
                n_sessions=len(sessions),
                aggregate=agg_payload,
                sealed_session_ids=sealed_sids,
            )

    if guard is not None:
        with guard.holdout_transaction(
            regime="ablations",
            split=split,
            unlock=unlock_holdout,
            reason=reason,
            n_sessions=len(sessions),
            sealed_session_ids=sealed_sids,
        ) as tx:
            _run_scoring_body(tx)
    else:
        _run_scoring_body(None)
    result_payload: dict[str, Any] = {
        "schema_version": ABLATION_SCHEMA_VERSION,
        "split": split,
        "provenance": provenance,
        "n_sessions": len(sessions),
        "encoding_ablation": {
            "anchor_model": anchor_model.model_id,
            "compression_ratio_raw_json_vs_brief": encoding_compression_ratio,
            "variants": encoding_slice,
        },
        "modality_ablation": {
            "anchor_model": anchor_model.model_id,
            "variants": modality_slice,
        },
        "model_tier_privacy_ablation": model_tier_slice,
        "all_cells": all_cell_summaries,
        "tidy_rows": tidy_rows,
        "holdout_audit_entry": holdout_audit_entry,
    }
    if split == "holdout":
        assert_no_holdout_leak_in_payload(result_payload, sealed_sids)
    return result_payload

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sorrel Agentic Representation, Modality & Open-Weight Model Ablation Suite"
    )
    add_holdout_cli_args(parser)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--n-boot", type=int, default=800)
    parser.add_argument(
        "--local-endpoint",
        action="append",
        default=[],
        help="Optional live local endpoint override as MODEL_ID=http://127.0.0.1:PORT/v1/chat/completions",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, str] = {}
    for item in args.local_endpoint:
        if "=" not in item:
            raise SystemExit(f"Invalid --local-endpoint {item!r}; expected MODEL_ID=URL")
        mid, url = item.split("=", 1)
        overrides[mid.strip()] = url.strip()

    store = RegimeStore(args.db)
    guard = HoldoutGuard(store)
    result = run_ablation_suite(
        split=args.split,
        unlock_holdout=args.unlock_holdout,
        reason=args.reason,
        guard=guard,
        live_endpoint_overrides=overrides,
        n_boot=args.n_boot,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out is not None:
        out_path = assert_isolated_write_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
