#!/usr/bin/env python3
"""Retrospective Extraction & Cross-Tool Comparison Pipeline.

Ingests a session manifest mapping pristine pre-curation sorts, phy2-curated
directories, Sorrel-curated directories, and optional cached/live outputs of
five automated arms (`sorrel_auto`, `sorrel_auto_llm`, `sorrel_mcp`,
`bombcell`, `unitrefine`).

Emits privacy-safe summary JSON (with SHA-256 provenance digests) containing:
- Active curation duration under 60 s, 180 s, and 300 s idle-gap caps
- Actions per root unit, merge/split counts, undo rates, and explicit
  `"familiarity_regime": "retrospective_recurated"` tagging
- All-pairs SpikeInterface agreement matrices + optimal Hungarian matching
  (>= 0.5 and >= 0.8 overlap thresholds)
- Unweighted Cohen's kappa & PABAK across good/mua/noise with 1,000-resample
  unit-stratified and hierarchical session cluster-bootstrap 95% CIs
- Merge F1 and Split F1 decomposed by pre-curation root type
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.coauthor_study"

from . import IDLE_GAP_CAPS_S, TOOLKIT_VERSION
from ._io import (
    assert_safe_coauthor_write_path,
    discover_sorrel_journal,
    load_curation_json_overlay,
    load_phy_curation,
    normalize_label,
    parse_params_py,
    parse_phy_log,
    pseudonymize_id,
    read_proposals_jsonl,
    read_sorrel_journal,
    resolve_pristine_dir,
    sanitize_obj,
    sha256_json,
    summarize_sorrel_journal,
    write_npy,
)
from ._metrics import (
    classify_root_units,
    compute_hierarchical_cluster_bootstrap_kappa,
    compute_label_kappa,
    compute_merge_split_f1_by_root_type,
    compute_spike_agreement,
)

AUTOMATED_ARMS = (
    "sorrel_auto",
    "sorrel_auto_llm",
    "sorrel_mcp",
    "bombcell",
    "unitrefine",
)
ALL_ARM_ORDER = (
    "phy2_manual",
    "sorrel_manual",
    "sorrel_auto",
    "sorrel_auto_llm",
    "sorrel_mcp",
    "bombcell",
    "unitrefine",
)


# ---------------------------------------------------------------------------
# Arm Ingestion & Optional Automated Execution
# ---------------------------------------------------------------------------

def _load_arm_from_path(
    arm_path: Path,
    pristine: Dict[str, Any],
    pristine_dir: Path,
    sample_rate: float,
) -> Dict[str, Any]:
    if arm_path.is_file() and arm_path.suffix == ".json":
        return load_curation_json_overlay(arm_path, pristine)
    if arm_path.is_dir():
        curation_json = arm_path / "sorrel_auto" / "curation.json"
        if not (arm_path / "spike_clusters.npy").is_file() and curation_json.is_file():
            return load_curation_json_overlay(curation_json, pristine)
        return load_phy_curation(
            arm_path,
            fallback_dir=pristine_dir,
            sample_rate_override=sample_rate,
            total_samples_override=pristine.get("total_samples"),
        )
    raise FileNotFoundError(f"Arm path does not exist: {arm_path}")


def apply_proposals_to_pristine(
    pristine: Dict[str, Any],
    proposals: Sequence[Dict[str, Any]],
    accepted_only: bool = True,
) -> Dict[str, Any]:
    """Replay a recorded `.sorrel/proposals.jsonl` log onto a pristine sort.

    Rejected and superseded proposals are NEVER applied. When `accepted_only`
    is True (the default for reviewed logs), only proposals with
    `outcome == "accepted"` are applied. When `accepted_only` is False (for
    unreviewed raw agent proposal batches), `accepted` and `pending` proposals
    are applied while `rejected` and `superseded` remain excluded.
    """
    spike_clusters = list(pristine["spike_clusters"])
    spike_times = pristine.get("spike_times")
    labels = dict(pristine["labels"])
    next_id = (max(spike_clusters) + 1) if spike_clusters else 1

    def _sorted_cluster_positions(cid: int) -> List[int]:
        positions = [i for i, c in enumerate(spike_clusters) if c == cid]
        if isinstance(spike_times, (list, tuple)) and len(spike_times) == len(spike_clusters):
            positions.sort(key=lambda pos: (spike_times[pos], pos))
        return positions
    ordered_props: List[Tuple[Tuple[int, float, int], Dict[str, Any]]] = []
    for orig_idx, prop in enumerate(proposals):
        outcome = str(prop.get("outcome", "pending")).lower()
        if outcome in ("rejected", "superseded"):
            continue
        if accepted_only and outcome != "accepted":
            continue
        d_seq = prop.get("decision_seq")
        d_at = prop.get("decided_at")
        if d_seq is not None:
            sort_key = (0, float(d_seq), orig_idx)
        elif d_at is not None:
            sort_key = (1, float(d_at), orig_idx)
        else:
            sort_key = (2, float(orig_idx), orig_idx)
        ordered_props.append((sort_key, prop))
    ordered_props.sort(key=lambda item: item[0])

    for _, prop in ordered_props:
        action = str(prop.get("action", "")).lower()
        if action == "relabel":
            cid = int(prop["cluster"])
            labels[cid] = normalize_label(prop.get("label"))
        elif action == "merge":
            clusters = [int(c) for c in prop.get("clusters", [])]
            if len(clusters) >= 2:
                target = clusters[0]
                cset = set(clusters)
                spike_clusters = [target if c in cset else c for c in spike_clusters]
                for c in clusters[1:]:
                    labels.pop(c, None)
        elif action == "split":
            args_obj = prop.get("args") if isinstance(prop.get("args"), dict) else {}
            if args_obj.get("action") == "rerun_rehome":
                # Mirror `crates/sorrel-data/src/rerun.rs::apply_rerun_proposal`:
                # move the selected donor rows into `plan.basis.destination` (not an independent child).
                plan = args_obj.get("plan") if isinstance(args_obj.get("plan"), dict) else {}
                basis = plan.get("basis") if isinstance(plan.get("basis"), dict) else {}
                donor = int(basis.get("donor", prop["cluster"]))
                dest = basis.get("destination")
                if dest is not None:
                    dest_cid = int(dest)
                    donor_before = sum(1 for c in spike_clusters if c == donor)
                    moved_count = 0
                    selected_rows = plan.get("selected_global_rows")
                    if isinstance(selected_rows, list) and selected_rows:
                        for row in selected_rows:
                            r_idx = int(row)
                            if 0 <= r_idx < len(spike_clusters) and spike_clusters[r_idx] == donor:
                                spike_clusters[r_idx] = dest_cid
                                moved_count += 1
                    else:
                        sidx = [int(i) for i in prop.get("spike_idx", [])]
                        local_pos = _sorted_cluster_positions(donor)
                        for loc in sidx:
                            if 0 <= loc < len(local_pos) and spike_clusters[local_pos[loc]] == donor:
                                spike_clusters[local_pos[loc]] = dest_cid
                                moved_count += 1
                    # Mirror `apply_rerun_proposal`: partial donor moves allocate a temporary split
                    # child before merging it into `dest_cid`, advancing `next_id`, while whole-donor
                    # moves merge `donor` directly without consuming an ID.
                    if 0 < moved_count < donor_before:
                        next_id += 1
                    next_id = max(next_id, dest_cid + 1)
                    if not any(c == donor for c in spike_clusters):
                        labels.pop(donor, None)
                    labels.setdefault(dest_cid, labels.get(donor, "unsorted"))
                continue
            cid = int(prop["cluster"])
            sidx = [int(i) for i in prop.get("spike_idx", [])]
            local_pos = _sorted_cluster_positions(cid)
            if sidx and local_pos:
                new_cid = next_id
                next_id += 1
                for loc in sidx:
                    if 0 <= loc < len(local_pos):
                        spike_clusters[local_pos[loc]] = new_cid
                # Native Session::apply_forward initializes split children with P::Label::default() ("unsorted").
                labels[new_cid] = "unsorted"
    cluster_ids = sorted(set(spike_clusters))
    for cid in cluster_ids:
        labels.setdefault(cid, "unsorted")

    out = dict(pristine)
    out["spike_clusters"] = spike_clusters
    out["labels"] = labels
    out["cluster_ids"] = cluster_ids
    return out


def _copy_pristine_to_temp(
    pristine_dir: Path,
    tmp_dir: Path,
    pristine: Optional[Dict[str, Any]] = None,
    strip_curated_labels: Optional[bool] = None,
) -> Path:
    """Copy phy metadata into an isolated scratch workspace while symlinking raw recordings.

    When `pristine` is supplied, its `spike_clusters` memberships are materialized to
    `spike_clusters.npy`. Stale curated `cluster_group.tsv` / `cluster_info.tsv` files are
    omitted only for reconstructed fallback roots (`strip_curated_labels=True` or
    `pristine["reconstructed_from_templates"]`), preserving genuine pristine labels when an
    explicit pristine directory is supplied.
    """
    work = tmp_dir / "sort"
    work.mkdir(parents=True, exist_ok=True)
    should_strip = (
        bool(strip_curated_labels)
        if strip_curated_labels is not None
        else bool(pristine is not None and pristine.get("reconstructed_from_templates"))
    )
    skip_curated = {"cluster_group.tsv", "cluster_info.tsv"} if should_strip else set()
    for item in pristine_dir.iterdir():
        if not item.is_file():
            continue
        if item.name in skip_curated:
            continue
        if item.suffix.lower() in (".dat", ".bin", ".nwb", ".raw"):
            dst = work / item.name
            try:
                os.symlink(item.resolve(), dst)
            except OSError:
                try:
                    os.link(item.resolve(), dst)
                except OSError:
                    shutil.copy2(item, dst)
            continue
        shutil.copy2(item, work / item.name)

    # Also ensure any relative dat_path in params.py (e.g. in a subdirectory) resolves in `work`.
    params_path = work / "params.py"
    if params_path.is_file():
        params = parse_params_py(params_path)
        raw_dat_val = params.get("dat_path")
        if isinstance(raw_dat_val, (list, tuple)):
            raw_dat_val = raw_dat_val[0] if raw_dat_val else None
        if isinstance(raw_dat_val, str) and raw_dat_val.strip():
            raw_p = Path(raw_dat_val.strip())
            if not raw_p.is_absolute():
                src_dat = (pristine_dir / raw_p).resolve()
                dst_dat = work / raw_p
                if src_dat.is_file() and not dst_dat.exists():
                    try:
                        dst_dat.resolve().relative_to(work.resolve())
                        dst_dat.parent.mkdir(parents=True, exist_ok=True)
                        os.symlink(src_dat, dst_dat)
                    except (ValueError, OSError):
                        # Outside workspace (e.g. ../recording.dat): rewrite dat_path to absolute resolved path.
                        sanitized_lines = [
                            f"dat_path = {str(src_dat)!r}",
                            f"n_channels_dat = {int(params.get('n_channels_dat', 384))}",
                            f"dtype = {params.get('dtype', 'int16')!r}",
                            f"offset = {int(params.get('offset', 0))}",
                            f"sample_rate = {float(params.get('sample_rate', 30000.0))}",
                            f"hp_filtered = {bool(params.get('hp_filtered', True))}",
                        ]
                        params_path.write_text("\n".join(sanitized_lines) + "\n", encoding="utf-8")
    if pristine is not None and "spike_clusters" in pristine:
        sc_vals = [int(c) for c in pristine["spike_clusters"]]
        write_npy(work / "spike_clusters.npy", sc_vals, dtype="<u4")
    return work


def _run_sorrel_cli_arm(
    arm_name: str,
    pristine_dir: Path,
    pristine: Dict[str, Any],
    sorrel_bin: str,
    rules_path: Optional[Path] = None,
    llm_backend: str = "claude",
    strip_curated_labels: Optional[bool] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    exe = shutil.which(sorrel_bin)
    if exe is None:
        return None, {
            "status": "unavailable",
            "reason": f"sorrel binary '{sorrel_bin}' not found on PATH",
            "install_hint": "Install sorrel CLI or supply cached_arms in the session manifest.",
        }

    with tempfile.TemporaryDirectory(prefix=f"sorrel_{arm_name}_") as td:
        work = _copy_pristine_to_temp(
            pristine_dir,
            Path(td),
            pristine=pristine,
            strip_curated_labels=strip_curated_labels,
        )
        if arm_name == "sorrel_auto":
            if rules_path is not None and rules_path.is_file():
                cmd = [exe, "apply", "--rules", str(rules_path), "--save", str(work)]
            else:
                cmd = [exe, "auto", "--no-unitrefine", "--save", str(work)]
        elif arm_name == "sorrel_auto_llm":
            cmd = [exe, "auto", f"--llm={llm_backend}", "--save", str(work)]
        else:
            return None, {
                "status": "unavailable",
                "reason": f"Headless execution for '{arm_name}' requires a recorded proposals.jsonl or cached output.",
            }

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        except Exception as exc:
            return None, {"status": "unavailable", "reason": f"execution failed: {exc}"}

        if proc.returncode != 0:
            return None, {
                "status": "unavailable",
                "reason": f"sorrel exited with code {proc.returncode}",
            }

        curation = _load_arm_from_path(work, pristine, pristine_dir, pristine["sample_rate"])
        return curation, {"status": "ok", "source": "cli_live"}


def _check_optional_python_classifier(
    arm_name: str,
    pristine_dir: Path,
    pristine: Dict[str, Any],
    run_live: bool,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Gracefully check/run optional SpikeInterface Bombcell or UnitRefine."""
    si_spec = importlib.util.find_spec("spikeinterface")
    if arm_name == "bombcell":
        bc_spec = importlib.util.find_spec("bombcell")
        if si_spec is None and bc_spec is None:
            return None, {
                "status": "unavailable",
                "reason": "Neither `spikeinterface` nor `bombcell` is installed in this Python environment.",
                "install_hint": "uv pip install 'spikeinterface[full]==0.102.2' bombcell==1.4.0",
            }
        if not run_live:
            return None, {
                "status": "unavailable",
                "reason": "No cached Bombcell output supplied and --run-automated was not enabled.",
                "install_hint": "Supply cached_arms.bombcell in manifest or re-run with --run-automated.",
            }
        return None, {
            "status": "unavailable",
            "reason": "Live Bombcell invocation requires WaveformExtractor/SortingAnalyzer cache; export curation.json via SpikeInterface and register under cached_arms.bombcell.",
            "install_hint": "See docs/src/project/coauthor-study-protocol.md for the pinned SpikeInterface Bombcell snippet.",
        }

    if arm_name == "unitrefine":
        if si_spec is None:
            return None, {
                "status": "unavailable",
                "reason": "`spikeinterface` (with UnitRefine / huggingface_hub) is not installed in this Python environment.",
                "install_hint": "uv pip install 'spikeinterface[full]==0.102.2' huggingface-hub==0.27.1 scikit-learn==1.6.1",
            }
        if not run_live:
            return None, {
                "status": "unavailable",
                "reason": "No cached UnitRefine output supplied and --run-automated was not enabled.",
                "install_hint": "Supply cached_arms.unitrefine in manifest or re-run with --run-automated.",
            }
        return None, {
            "status": "unavailable",
            "reason": "Live UnitRefine invocation requires SortingAnalyzer quality metrics; export curation.json and register under cached_arms.unitrefine.",
            "install_hint": "See docs/src/project/coauthor-study-protocol.md for the pinned SpikeInterface UnitRefine snippet.",
        }

    return None, {"status": "unavailable", "reason": f"Unknown classifier arm: {arm_name}"}


# ---------------------------------------------------------------------------
# Session Extraction & Cross-Session Aggregation
# ---------------------------------------------------------------------------

def extract_session(
    entry: Dict[str, Any],
    run_automated: bool = False,
    sorrel_bin: str = "sorrel",
    n_bootstrap: int = 1000,
    seed: int = 42,
    idle_caps_s: Sequence[int] = IDLE_GAP_CAPS_S,
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[str, str]]]]:
    """Extract all quantitative metrics for a single retrospective session.

    Returns `(session_report, pairwise_label_pairs_for_cluster_bootstrap)`.
    """
    raw_sid = str(entry["session_id"])
    session_pseudo = str(entry.get("pseudonym") or pseudonymize_id(raw_sid))
    familiarity_regime = str(entry.get("familiarity_regime") or "retrospective_recurated")
    sample_rate_override = entry.get("sample_rate")

    phy2_dir = Path(entry["phy2_dir"]) if entry.get("phy2_dir") else None
    sorrel_dir = Path(entry["sorrel_dir"]) if entry.get("sorrel_dir") else None
    explicit_pristine = Path(entry["pristine_dir"]) if entry.get("pristine_dir") else None
    pristine_dir = resolve_pristine_dir(explicit_pristine, sorrel_dir, phy2_dir)

    use_templates_root = (
        explicit_pristine is None
        and (sorrel_dir is None or not (sorrel_dir / "sorrel_original").is_dir())
        and phy2_dir is not None
        and pristine_dir == phy2_dir
    )
    pristine = load_phy_curation(
        pristine_dir,
        use_templates_as_clusters=use_templates_root,
        sample_rate_override=sample_rate_override,
        total_samples_override=entry.get("total_samples"),
        duration_s_override=entry.get("duration_s"),
    )
    sr = pristine["sample_rate"]
    total_samples = pristine["total_samples"]
    n_root_units = len(pristine["cluster_ids"])
    root_types = classify_root_units(pristine, overrides=entry.get("root_type_overrides"))

    arms: Dict[str, Dict[str, Any]] = {}
    arm_status: Dict[str, Dict[str, Any]] = {}

    # Manual arms
    if phy2_dir is not None and phy2_dir.is_dir():
        arms["phy2_manual"] = load_phy_curation(
            phy2_dir,
            fallback_dir=pristine_dir,
            sample_rate_override=sr,
            total_samples_override=total_samples,
        )
        arm_status["phy2_manual"] = {"status": "ok", "source": "phy2_dir"}
    else:
        arm_status["phy2_manual"] = {"status": "unavailable", "reason": "phy2_dir not provided"}

    if sorrel_dir is not None and sorrel_dir.is_dir():
        arms["sorrel_manual"] = load_phy_curation(
            sorrel_dir,
            fallback_dir=pristine_dir,
            sample_rate_override=sr,
            total_samples_override=total_samples,
        )
        arm_status["sorrel_manual"] = {"status": "ok", "source": "sorrel_dir"}
    else:
        arm_status["sorrel_manual"] = {"status": "unavailable", "reason": "sorrel_dir not provided"}

    # Automated arms (cached outputs take priority; else proposals.jsonl or optional live run)
    cached = entry.get("cached_arms") or {}
    rules_path = Path(entry["sorrel_rules_path"]) if entry.get("sorrel_rules_path") else None
    llm_backend = str(entry.get("llm_backend") or "claude")

    for arm_name in AUTOMATED_ARMS:
        if arm_name in cached and cached[arm_name]:
            p = Path(cached[arm_name])
            try:
                arms[arm_name] = _load_arm_from_path(p, pristine, pristine_dir, sr)
                arm_status[arm_name] = {"status": "ok", "source": "cached"}
            except Exception as exc:
                arm_status[arm_name] = {"status": "unavailable", "reason": f"failed to load cached arm: {exc}"}
            continue

        if arm_name == "sorrel_mcp" and sorrel_dir is not None:
            proposals = read_proposals_jsonl(sorrel_dir)
            if proposals:
                n_accepted = sum(1 for p in proposals if str(p.get("outcome", "")).lower() == "accepted")
                n_rejected = sum(1 for p in proposals if str(p.get("outcome", "")).lower() == "rejected")
                if n_accepted > 0:
                    arms["sorrel_mcp"] = apply_proposals_to_pristine(
                        pristine, proposals, accepted_only=True
                    )
                    arm_status["sorrel_mcp"] = {
                        "status": "ok",
                        "source": "proposals_jsonl",
                        "replay_mode": "accepted_proposals_only",
                        "n_proposals": len(proposals),
                        "n_accepted": n_accepted,
                        "n_rejected": n_rejected,
                    }
                else:
                    arm_status["sorrel_mcp"] = {
                        "status": "unavailable",
                        "source": "proposals_jsonl",
                        "replay_mode": "no_accepted_proposals",
                        "reason": "proposals.jsonl contains zero human-accepted proposals; unreviewed pending proposals are not applied",
                        "n_proposals": len(proposals),
                        "n_accepted": 0,
                        "n_rejected": n_rejected,
                    }
                continue
        if arm_name in ("sorrel_auto", "sorrel_auto_llm"):
            if run_automated:
                cur, st = _run_sorrel_cli_arm(
                    arm_name,
                    pristine_dir,
                    pristine,
                    sorrel_bin,
                    rules_path,
                    llm_backend,
                    strip_curated_labels=use_templates_root,
                )
                if cur is not None:
                    arms[arm_name] = cur
                arm_status[arm_name] = st
            else:
                arm_status[arm_name] = {
                    "status": "unavailable",
                    "reason": "No cached output provided and --run-automated not enabled.",
                }
        elif arm_name == "sorrel_mcp":
            arm_status[arm_name] = {
                "status": "unavailable",
                "reason": "No .sorrel/proposals.jsonl or cached_arms.sorrel_mcp found.",
            }
        else:
            cur, st = _check_optional_python_classifier(arm_name, pristine_dir, pristine, run_automated)
            if cur is not None:
                arms[arm_name] = cur
            arm_status[arm_name] = st

    # Timing & action parsing: phy.log and Sorrel v3 journal
    phy_log_summary: Dict[str, Any] = {"available": False}
    if phy2_dir is not None:
        phy_log_path = Path(entry["phy_log_path"]) if entry.get("phy_log_path") else (phy2_dir / "phy.log")
        phy_log_summary = parse_phy_log(phy_log_path, n_root_units=n_root_units, idle_caps_s=idle_caps_s)

    sorrel_journal_summary: Dict[str, Any] = {"available": False}
    if sorrel_dir is not None:
        explicit_j = Path(entry["sorrel_journal_path"]) if entry.get("sorrel_journal_path") else None
        j_path = discover_sorrel_journal(sorrel_dir, explicit_j)
        if j_path is not None:
            j_data = read_sorrel_journal(j_path)
            sorrel_journal_summary = summarize_sorrel_journal(
                j_data, n_root_units=n_root_units, idle_caps_s=idle_caps_s
            )
            sorrel_journal_summary["available"] = True

    # Pairwise comparisons across all available arms
    present_arms = [a for a in ALL_ARM_ORDER if a in arms]
    pairwise: Dict[str, Any] = {}
    pair_label_pairs: Dict[str, List[Tuple[str, str]]] = {}

    for i, arm_a in enumerate(present_arms):
        for arm_b in present_arms[i + 1 :]:
            pair_key = f"{arm_a}__vs__{arm_b}"
            cur_a = arms[arm_a]
            cur_b = arms[arm_b]
            spike_agr = compute_spike_agreement(cur_a, cur_b, thresholds=(0.5, 0.8))

            # Collect matched label pairs at >=0.5 overlap for kappa/PABAK
            matched_05 = spike_agr["by_threshold"][">=0.5"]["matched_pairs"]
            lbl_pairs = [
                (cur_a["labels"].get(p["unit_a"], "unsorted"), cur_b["labels"].get(p["unit_b"], "unsorted"))
                for p in matched_05
            ]
            pair_label_pairs[pair_key] = lbl_pairs
            kappa_stats = compute_label_kappa(
                lbl_pairs, n_bootstrap=n_bootstrap, seed=seed
            )
            merge_split = compute_merge_split_f1_by_root_type(
                pristine, cur_a, cur_b, root_types
            )
            pairwise[pair_key] = {
                "arm_a": arm_a,
                "arm_b": arm_b,
                "spike_agreement": spike_agr,
                "label_agreement": kappa_stats,
                "merge_split_f1": merge_split,
            }

    # Per-arm unit label distribution summary
    arm_unit_counts: Dict[str, Dict[str, int]] = {}
    for arm_name, cur in arms.items():
        dist = {"good": 0, "mua": 0, "noise": 0, "unsorted": 0, "total": len(cur["cluster_ids"])}
        for cid in cur["cluster_ids"]:
            lbl = cur["labels"].get(cid, "unsorted")
            dist[lbl] = dist.get(lbl, 0) + 1
        arm_unit_counts[arm_name] = dist

    session_report = {
        "session_id": session_pseudo,
        "familiarity_regime": familiarity_regime,
        "sample_rate_hz": sr,
        "duration_seconds": round(pristine["total_samples"] / float(sr), 3) if sr > 0 else 0.0,
        "n_spikes": len(pristine["spike_times"]),
        "n_root_units": n_root_units,
        "root_type_counts": {
            rt: sum(1 for v in root_types.values() if v == rt)
            for rt in sorted(set(root_types.values()))
        },
        "arm_status": arm_status,
        "arm_unit_counts": arm_unit_counts,
        "timing": {
            "familiarity_regime": familiarity_regime,
            "phy2_manual": phy_log_summary,
            "sorrel_manual": sorrel_journal_summary,
        },
        "pairwise": pairwise,
    }
    return session_report, pair_label_pairs


def run_retrospective_pipeline(
    manifest: Dict[str, Any],
    out_dir: Path,
    run_automated: bool = False,
    sorrel_bin: str = "sorrel",
    n_bootstrap: int = 1000,
    seed: int = 42,
    idle_caps_s: Sequence[int] = IDLE_GAP_CAPS_S,
) -> Dict[str, Any]:
    """Execute retrospective extraction across all sessions in `manifest`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions_out: List[Dict[str, Any]] = []
    pooled_labels_by_pair: Dict[str, Dict[str, List[Tuple[str, str]]]] = defaultdict(dict)
    timing_aggregate: Dict[str, Dict[str, Any]] = {
        "phy2_manual": {},
        "sorrel_manual": {},
    }

    raw_tokens_to_scrub: List[str] = []
    for idx, entry in enumerate(manifest.get("sessions", [])):
        raw_sid = str(entry["session_id"])
        raw_tokens_to_scrub.append(raw_sid)
        sess_report, pair_lbls = extract_session(
            entry,
            run_automated=run_automated,
            sorrel_bin=sorrel_bin,
            n_bootstrap=n_bootstrap,
            seed=seed + idx,
            idle_caps_s=idle_caps_s,
        )
        sessions_out.append(sess_report)
        pseudo_id = sess_report["session_id"]
        for pair_key, pairs in pair_lbls.items():
            pooled_labels_by_pair[pair_key][pseudo_id] = pairs

    # Aggregate timing by idle-gap cap, stratified by familiarity_regime
    timing_by_regime_and_cap: Dict[str, Any] = {}
    for regime in sorted({s["familiarity_regime"] for s in sessions_out}):
        reg_sessions = [s for s in sessions_out if s["familiarity_regime"] == regime]
        tool_block: Dict[str, Any] = {}
        for tool in ("phy2_manual", "sorrel_manual"):
            cap_summary: Dict[str, Any] = {}
            for cap in sorted(int(c) for c in idle_caps_s):
                ckey = f"{cap}s"
                actives = [
                    s["timing"][tool]["timing_by_idle_cap"][ckey]["active_seconds"]
                    for s in reg_sessions
                    if s["timing"][tool].get("available")
                    and ckey in s["timing"][tool].get("timing_by_idle_cap", {})
                ]
                winsors = [
                    s["timing"][tool]["timing_by_idle_cap"][ckey]["winsorized_seconds"]
                    for s in reg_sessions
                    if s["timing"][tool].get("available")
                    and ckey in s["timing"][tool].get("timing_by_idle_cap", {})
                ]
                cap_summary[ckey] = {
                    "n_sessions": len(actives),
                    "total_active_seconds": round(sum(actives), 3),
                    "mean_active_seconds": round(sum(actives) / len(actives), 3) if actives else 0.0,
                    "total_winsorized_seconds": round(sum(winsors), 3),
                    "mean_winsorized_seconds": round(sum(winsors) / len(winsors), 3) if winsors else 0.0,
                }
            tool_block[tool] = cap_summary
        timing_by_regime_and_cap[regime] = tool_block

    # Cross-session pooled & hierarchical cluster-bootstrap agreement matrices
    agreement_matrices: Dict[str, Any] = {}
    for pair_key, sess_map in sorted(pooled_labels_by_pair.items()):
        arm_a, arm_b = pair_key.split("__vs__", 1)
        pooled_pairs = [p for pairs in sess_map.values() for p in pairs]
        unit_boot = compute_label_kappa(pooled_pairs, n_bootstrap=n_bootstrap, seed=seed)
        cluster_boot = compute_hierarchical_cluster_bootstrap_kappa(
            sess_map, n_bootstrap=n_bootstrap, seed=seed
        )
        # Pool spike agreement F1s and merge/split counts across sessions
        f1_05 = []
        f1_08 = []
        m_tp = m_fp = m_fn = s_tp = s_fp = s_fn = 0
        for s in sessions_out:
            pw = s["pairwise"].get(pair_key)
            if not pw:
                continue
            f1_05.append(pw["spike_agreement"]["by_threshold"][">=0.5"]["f1"])
            f1_08.append(pw["spike_agreement"]["by_threshold"][">=0.8"]["f1"])
            ms = pw["merge_split_f1"]["overall"]
            m_tp += ms["merge"]["tp"]
            m_fp += ms["merge"]["fp"]
            m_fn += ms["merge"]["fn"]
            s_tp += ms["split"]["tp"]
            s_fp += ms["split"]["fp"]
            s_fn += ms["split"]["fn"]

        def _f1(tp: int, fp: int, fn: int) -> float:
            p = tp / float(tp + fp) if (tp + fp) else 0.0
            r = tp / float(tp + fn) if (tp + fn) else 0.0
            return round((2 * p * r / (p + r)) if (p + r) else 0.0, 6)

        agreement_matrices[pair_key] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_sessions": len(sess_map),
            "mean_spike_f1_0p5": round(sum(f1_05) / len(f1_05), 6) if f1_05 else 0.0,
            "mean_spike_f1_0p8": round(sum(f1_08) / len(f1_08), 6) if f1_08 else 0.0,
            "pooled_label_agreement_unit_bootstrap": unit_boot,
            "pooled_label_agreement_cluster_bootstrap": cluster_boot,
            "pooled_merge_f1": _f1(m_tp, m_fp, m_fn),
            "pooled_split_f1": _f1(s_tp, s_fp, s_fn),
        }

    summary = sanitize_obj(
        {
            "toolkit_version": TOOLKIT_VERSION,
            "idle_gap_caps_s": list(idle_caps_s),
            "sessions": sessions_out,
            "timing_by_idle_cap": timing_by_regime_and_cap,
            "agreement_matrices": agreement_matrices,
        },
        forbidden_tokens=raw_tokens_to_scrub,
    )
    summary["sha256"] = sha256_json(summary)

    safe_out_dir = assert_safe_coauthor_write_path(out_dir)
    safe_out_dir.mkdir(parents=True, exist_ok=True)
    out_path = assert_safe_coauthor_write_path(safe_out_dir / "retrospective_summary.json")
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrospective extraction & cross-tool comparison for the Sorrel co-author study."
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Path to sessions manifest JSON")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for summary JSON")
    parser.add_argument(
        "--run-automated",
        action="store_true",
        help="Invoke installed sorrel CLI for uncached automated arms (default: ingest cached/log outputs only)",
    )
    parser.add_argument("--sorrel-bin", default="sorrel", help="Sorrel CLI executable name or path")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    run_retrospective_pipeline(
        manifest=manifest,
        out_dir=args.out,
        run_automated=args.run_automated,
        sorrel_bin=args.sorrel_bin,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
