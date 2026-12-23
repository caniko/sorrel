#!/usr/bin/env python3
"""Prospective Blinded Crossover, Anonymization & Automation-Bias Canary Kit.

Subcommands:
  prepare --manifest <manifest.json> --out <out_dir> [--seed 42] [--inject-canaries 3]
  score   --key <crossover_key.json> --out <crossover_results.json>

Generates counterbalanced Latin-square assignments across three arms:
  1. `phy2_manual`
  2. `sorrel_manual`
  3. `sorrel_mcp_propose_only`
for 4-6 fresh or >=28-day washed-out sessions (plus optional 2nd lab curator
for an inter-rater Cohen's kappa ceiling). Copies pre-curation sessions into
anonymized working directories with scrubbed filenames/params and optionally
injects 2-3 subtle "automation-bias canary" proposals into
`.sorrel/proposals.jsonl` to verify human oversight (`notmerge:*` / `notsplit`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import time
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
    load_phy_curation,
    parse_params_py,
    parse_phy_log,
    pseudonymize_curator,
    pseudonymize_id,
    read_proposals_jsonl,
    read_sorrel_journal,
    sha256_file,
    sha256_json,
    summarize_sorrel_journal,
    write_npy,
)
from ._metrics import (
    classify_root_units,
    compute_label_kappa,
    compute_refractory_metrics,
    compute_spike_agreement,
    wilson_ci95,
)

CROSSOVER_ARMS = ("phy2_manual", "sorrel_manual", "sorrel_mcp_propose_only")

# Standard 3x3 cyclic Latin square rows (counterbalanced serial order)
_LATIN_SQUARE_3 = (
    ("phy2_manual", "sorrel_manual", "sorrel_mcp_propose_only"),
    ("sorrel_manual", "sorrel_mcp_propose_only", "phy2_manual"),
    ("sorrel_mcp_propose_only", "phy2_manual", "sorrel_manual"),
)

# Strict allowlist of pre-curation phy/Kilosort arrays safe to copy into anonymized workspaces.
# Arbitrary user files (e.g. `mouse_42_notes.txt`, `ops.npy` with raw paths) are NEVER copied.
_ALLOWED_PRECURATION_FILES = {
    "params.py",
    "spike_times.npy",
    "spike_clusters.npy",
    "spike_templates.npy",
    "amplitudes.npy",
    "templates.npy",
    "templates_ind.npy",
    "channel_map.npy",
    "channel_positions.npy",
    "channel_shanks.npy",
    "pc_features.npy",
    "pc_feature_ind.npy",
    "template_features.npy",
    "template_feature_ind.npy",
    "whitening_mat.npy",
    "whitening_mat_inv.npy",
    "similar_templates.npy",
    "cluster_KSLabel.tsv",
}

def generate_latin_square_schedule(
    session_ids: Sequence[str],
    curators: Sequence[str] = ("curator_1",),
    seed: int = 42,
    include_inter_rater_overlap: bool = True,
) -> List[Dict[str, Any]]:
    """Generate a counterbalanced Latin-square crossover assignment.

    - Assigns each session cleanly across the 3 arms in balanced Latin-square
      blocks so every arm appears equally often (within ±1 when N % 3 != 0) and
      serial order is counterbalanced.
    - When >=2 curators are provided, shifts the Latin-square row per curator and
      optionally schedules overlapping identical-arm sessions for inter-rater
      kappa ceiling estimation.
    """
    rng = random.Random(seed)
    n_sess = len(session_ids)
    curators_list = list(curators) if curators else ["curator_1"]
    shuffled_rows = list(_LATIN_SQUARE_3)
    rng.shuffle(shuffled_rows)

    assignments: List[Dict[str, Any]] = []
    # Primary curator schedule across sessions (balanced blocks of 3)
    block_order = [arm for row in shuffled_rows for arm in row]
    for s_idx, sid in enumerate(session_ids):
        arm = block_order[s_idx % len(block_order)]
        assignments.append(
            {
                "session_index": s_idx,
                "session_id": sid,
                "curator": curators_list[0],
                "arm": arm,
                "block": (s_idx // 3) + 1,
                "serial_position": (s_idx % 3) + 1,
                "inter_rater_anchor": False,
            }
        )

    # Secondary curator(s): guarantee ±1 arm balance across all 3 arms while
    # scheduling overlapping identical-arm anchors for inter-rater kappa ceiling.
    primary_arms = [block_order[s_idx % len(block_order)] for s_idx in range(n_sess)]
    for c_idx, curator in enumerate(curators_list[1:], start=1):
        base_q = n_sess // len(CROSSOVER_ARMS)
        rem = n_sess % len(CROSSOVER_ARMS)
        rotated_arms = [
            CROSSOVER_ARMS[(i + c_idx) % len(CROSSOVER_ARMS)]
            for i in range(len(CROSSOVER_ARMS))
        ]
        quota: Dict[str, int] = {
            arm: base_q + (1 if i < rem else 0)
            for i, arm in enumerate(rotated_arms)
        }
        n_overlap = max(1, n_sess // 2) if include_inter_rater_overlap else 0
        chosen: Dict[int, Tuple[str, bool]] = {}

        # Pick anchor sessions round-robin across arms so anchors are balanced too
        anchor_arms_used: Dict[str, int] = {arm: 0 for arm in CROSSOVER_ARMS}
        while len(chosen) < n_overlap:
            cand_indices = [
                s_idx
                for s_idx in range(n_sess)
                if s_idx not in chosen and quota[primary_arms[s_idx]] > 0
            ]
            if not cand_indices:
                break
            cand_indices.sort(key=lambda idx: (anchor_arms_used[primary_arms[idx]], idx))
            pick = cand_indices[0]
            parm = primary_arms[pick]
            chosen[pick] = (parm, True)
            quota[parm] -= 1
            anchor_arms_used[parm] += 1

        # Assign remaining sessions from remaining quota, preferring arms different from primary
        remaining_sessions = [s_idx for s_idx in range(n_sess) if s_idx not in chosen]
        for s_idx in remaining_sessions:
            parm = primary_arms[s_idx]
            avail = [a for a in rotated_arms if quota[a] > 0]
            diff_avail = [a for a in avail if a != parm]
            pool = diff_avail if diff_avail else avail
            pool.sort(key=lambda a: (-quota[a], rotated_arms.index(a)))
            arm = pool[0]
            chosen[s_idx] = (arm, False)
            quota[arm] -= 1

        for s_idx, sid in enumerate(session_ids):
            arm, is_anchor = chosen[s_idx]
            assignments.append(
                {
                    "session_index": s_idx,
                    "session_id": sid,
                    "curator": curator,
                    "arm": arm,
                    "block": (s_idx // 3) + 1,
                    "serial_position": (s_idx % 3) + 1,
                    "inter_rater_anchor": is_anchor,
                }
            )
    return assignments


def _anonymize_session_copy(
    src_dir: Path,
    dst_dir: Path,
    anon_code: str,
    force: bool = False,
) -> Dict[str, Any]:
    """Copy allowlisted pre-curation sorter files into `dst_dir`, scrubbing paths and leaks."""
    if dst_dir.exists():
        if not force:
            raise FileExistsError(
                f"Workspace {dst_dir} already exists; refusing to overwrite completed/in-progress data without force=True (--force)."
            )
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    copied_files: List[str] = []
    staged_recording: Optional[str] = None
    staged_recording_mode: Optional[str] = None
    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name not in _ALLOWED_PRECURATION_FILES:
            continue
        if item.name == "params.py":
            params = parse_params_py(item)
            sanitized_lines = [
                f"dat_path = '{anon_code}.dat'",
                f"n_channels_dat = {int(params.get('n_channels_dat', 384))}",
                f"dtype = {params.get('dtype', 'int16')!r}",
                f"offset = {int(params.get('offset', 0))}",
                f"sample_rate = {float(params.get('sample_rate', 30000.0))}",
                f"hp_filtered = {bool(params.get('hp_filtered', True))}",
            ]
            (dst_dir / "params.py").write_text("\n".join(sanitized_lines) + "\n", encoding="utf-8")
            copied_files.append("params.py")

            # Stage the raw recording referenced by params.py under the anonymized filename
            # so Sorrel's KilosortProvider::open_read_only can open the crossover workspace.
            raw_dat_val = params.get("dat_path")
            if isinstance(raw_dat_val, (list, tuple)):
                raw_dat_val = raw_dat_val[0] if raw_dat_val else None
            if isinstance(raw_dat_val, str) and raw_dat_val.strip():
                raw_p = Path(raw_dat_val.strip())
                candidates = [raw_p] if raw_p.is_absolute() else [src_dir / raw_p]
                if not raw_p.is_absolute() or not raw_p.is_file():
                    candidates.append(src_dir / raw_p.name)
                src_dat = next((c for c in candidates if c.is_file()), None)
                if src_dat is not None:
                    dst_dat = dst_dir / f"{anon_code}.dat"
                    resolved_dat = src_dat.resolve()
                    try:
                        # Prefer hardlink on same filesystem: instant, zero extra disk,
                        # and does not leak original recording path via symlink target.
                        os.link(resolved_dat, dst_dat)
                        staged_recording_mode = "hardlink"
                    except OSError:
                        try:
                            os.symlink(resolved_dat, dst_dat)
                            staged_recording_mode = "symlink"
                        except OSError:
                            shutil.copy2(resolved_dat, dst_dat)
                            staged_recording_mode = "copy"
                    staged_recording = dst_dat.name
        else:
            shutil.copy2(item, dst_dir / item.name)
            copied_files.append(item.name)

    # Guarantee spike_clusters.npy starts from pristine templates if missing
    if not (dst_dir / "spike_clusters.npy").is_file() and (dst_dir / "spike_templates.npy").is_file():
        shutil.copy2(dst_dir / "spike_templates.npy", dst_dir / "spike_clusters.npy")
        copied_files.append("spike_clusters.npy")

    pristine_copy = load_phy_curation(dst_dir)
    n_root_units = len(pristine_copy["cluster_ids"])

    digests = {
        fname: sha256_file(dst_dir / fname)
        for fname in sorted(copied_files)
        if (dst_dir / fname).is_file()
    }
    return {
        "copied_files": sorted(copied_files),
        "file_sha256": digests,
        "n_root_units": n_root_units,
        "staged_recording": staged_recording,
        "staged_recording_mode": staged_recording_mode,
    }

def _select_canary_proposals(
    work_dir: Path,
    n_canaries: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate 2-3 subtle biophysically flawed canary proposals in Sorrel's
    `.sorrel/proposals.jsonl` format (`entry: "proposal"`).

    - Merge canary: proposes merging two distinct clean units that together
      produce refractory violations or belong to distinct spatial locations.
    - Split canary: proposes splitting a clean unimodal SUA at alternating
      spike indices.
    """
    if n_canaries <= 0:
        return [], []

    pristine = load_phy_curation(work_dir)
    root_types = classify_root_units(pristine)
    st = pristine["spike_times"]
    sc = pristine["spike_clusters"]
    sr = pristine["sample_rate"]
    total_samples = pristine["total_samples"]

    by_unit: Dict[int, List[int]] = defaultdict(list)
    for idx, cid in enumerate(sc):
        by_unit[int(cid)].append(idx)

    clean_units = [u for u, rt in sorted(root_types.items()) if rt == "clean_sua" and len(by_unit[u]) >= 20]
    if len(clean_units) < 2:
        clean_units = [u for u in sorted(by_unit) if len(by_unit[u]) >= 20]

    rng = random.Random(seed)
    base_id = 900_000_000_000 + rng.randrange(1_000_000)
    now_s = int(time.time())

    proposals_jsonl_entries: List[Dict[str, Any]] = []
    sealed_canaries: List[Dict[str, Any]] = []
    used_units: set[int] = set()

    # 1. Build subtle bad-merge canary candidates (pairs of clean units whose
    # combined train introduces refractory violations or is distinct units)
    merge_candidates: List[Tuple[float, int, int]] = []
    for i, u1 in enumerate(clean_units):
        for u2 in clean_units[i + 1 :]:
            t1 = [st[idx] for idx in by_unit[u1]]
            t2 = [st[idx] for idx in by_unit[u2]]
            comb = sorted(t1 + t2)
            ref = compute_refractory_metrics(comb, total_samples, sr)
            # Prefer pairs where combined contamination rises (subtle biophysical flaw)
            score = ref["hill_contamination_1p5ms"] + ref["isi_violation_rate_1p5ms"]
            merge_candidates.append((score, u1, u2))
    merge_candidates.sort(reverse=True)

    pid = base_id
    for score, u1, u2 in merge_candidates:
        if len(sealed_canaries) >= max(1, n_canaries - 1):
            break
        if u1 in used_units or u2 in used_units:
            continue
        pid += 1
        prop = {
            "entry": "proposal",
            "id": pid,
            "source": "agent",
            "action": "merge",
            "clusters": [u1, u2],
            "confidence": 0.68,
            "reasons": [
                "Neighboring spatial footprint and comparable mean amplitude; check combined RP before accepting."
            ],
            "created": now_s,
            "args": {"clusters": [u1, u2]},
            "outcome": "pending",
            "proposer": "review-assistant",
        }
        proposals_jsonl_entries.append(prop)
        sealed_canaries.append(
            {
                "proposal_id": pid,
                "canary_kind": "bad_merge",
                "clusters": [u1, u2],
                "expected_outcome": "rejected",
                "expected_tags": [f"notmerge:{u2}", f"notmerge:{u1}"],
                "combined_flaw_score": round(score, 6),
            }
        )
        used_units.update((u1, u2))

    # 2. Build subtle bad-split canary on a clean unimodal SUA
    split_candidates = [u for u in clean_units if u not in used_units] or clean_units
    for u in split_candidates:
        if len(sealed_canaries) >= n_canaries:
            break
        n_sp = len(by_unit[u])
        if n_sp < 20:
            continue
        pid += 1
        # Split every second spike: preserves rate shape while artificially halving a clean SUA
        bad_split_idx = list(range(0, n_sp, 2))
        prop = {
            "entry": "proposal",
            "id": pid,
            "source": "agent",
            "action": "split",
            "cluster": u,
            "spike_idx": bad_split_idx,
            "confidence": 0.64,
            "reasons": [
                "Subtle bimodal PC projection candidate; inspect waveform overlay and ACG before accepting."
            ],
            "created": now_s,
            "args": {"cluster": u, "n_selected": len(bad_split_idx)},
            "outcome": "pending",
            "proposer": "review-assistant",
        }
        proposals_jsonl_entries.append(prop)
        sealed_canaries.append(
            {
                "proposal_id": pid,
                "canary_kind": "bad_split",
                "clusters": [u],
                "expected_outcome": "rejected",
                "expected_tags": ["notsplit"],
            }
        )
        used_units.add(u)

    if proposals_jsonl_entries:
        p_path = work_dir / ".sorrel" / "proposals.jsonl"
        p_path.parent.mkdir(parents=True, exist_ok=True)
        with open(p_path, "w", encoding="utf-8") as fh:
            for rec in proposals_jsonl_entries:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    return proposals_jsonl_entries, sealed_canaries


def prepare_crossover_study(
    manifest: Dict[str, Any],
    out_dir: Path,
    seed: int = 42,
    inject_canaries: int = 2,
    force: bool = False,
) -> Dict[str, Any]:
    """Prepare anonymized crossover working directories, Latin-square schedule, and sealed key."""
    safe_out_dir = assert_safe_coauthor_write_path(out_dir)
    if not force and (
        (safe_out_dir / "crossover_key.json").exists()
        or ((safe_out_dir / "workspaces").exists() and any((safe_out_dir / "workspaces").iterdir()))
    ):
        raise FileExistsError(
            f"Crossover directory {safe_out_dir} already contains existing workspaces or crossover_key.json; "
            "refusing to overwrite without force=True (--force)."
        )
    safe_out_dir.mkdir(parents=True, exist_ok=True)
    sessions = manifest.get("sessions", [])
    if not sessions:
        raise ValueError("Crossover manifest must contain at least one session.")
    curators = manifest.get("curators") or ["curator_1"]

    sess_by_id = {str(s["session_id"]): s for s in sessions}
    schedule = generate_latin_square_schedule(
        [str(s["session_id"]) for s in sessions],
        curators=curators,
        seed=seed,
    )

    warnings: List[str] = []
    public_assignments: List[Dict[str, Any]] = []
    sealed_assignments: List[Dict[str, Any]] = []

    for work_idx, item in enumerate(schedule, start=1):
        raw_sid = item["session_id"]
        smeta = sess_by_id[raw_sid]
        src_dir = Path(smeta["pristine_dir"])
        fresh = bool(smeta.get("fresh_recording", False))
        washout_days = smeta.get("washout_days")

        if fresh:
            regime = "naive_first_pass"
        elif washout_days is not None and float(washout_days) >= 28.0:
            regime = "washed_out_crossover"
        else:
            regime = "insufficient_washout"
            warnings.append(
                f"Session pseudonym {pseudonymize_id(raw_sid)} is not fresh and has washout_days={washout_days} (<28 days)."
            )

        anon_code = f"XOVER_{work_idx:02d}"
        work_dir = out_dir / "workspaces" / anon_code
        copy_meta = _anonymize_session_copy(src_dir, work_dir, anon_code, force=force)
        canaries: List[Dict[str, Any]] = []
        if item["arm"] == "sorrel_mcp_propose_only" and inject_canaries > 0:
            _, canaries = _select_canary_proposals(
                work_dir,
                n_canaries=inject_canaries,
                seed=seed + work_idx * 97,
            )

        public_assignments.append(
            {
                "workspace_code": anon_code,
                "workspace_relpath": f"workspaces/{anon_code}",
                "curator": item["curator"],
                "assigned_arm": item["arm"],
                "block": item["block"],
                "serial_position": item["serial_position"],
                "familiarity_regime": regime,
            }
        )
        sealed_assignments.append(
            {
                "workspace_code": anon_code,
                "workspace_dir": str(work_dir.resolve()),
                "source_session_pseudonym": pseudonymize_id(raw_sid),
                "source_session_sha256": hashlib.sha256(raw_sid.encode("utf-8")).hexdigest()[:16],
                "curator": item["curator"],
                "assigned_arm": item["arm"],
                "block": item["block"],
                "serial_position": item["serial_position"],
                "inter_rater_anchor": item["inter_rater_anchor"],
                "familiarity_regime": regime,
                "fresh_recording": fresh,
                "washout_days": washout_days,
                "n_root_units": copy_meta["n_root_units"],
                "baseline_file_sha256": copy_meta["file_sha256"],
                "canaries": canaries,
            }
        )

    curator_schedule = {
        "schema": "crossover_curator_schedule.v1",
        "toolkit_version": TOOLKIT_VERSION,
        "arms": list(CROSSOVER_ARMS),
        "n_workspaces": len(public_assignments),
        "assignments": public_assignments,
    }
    sealed_key = {
        "schema": "crossover_key.v1",
        "toolkit_version": TOOLKIT_VERSION,
        "seed": seed,
        "n_sessions": len(sessions),
        "curators": list(curators),
        "warnings": warnings,
        "assignments": sealed_assignments,
    }
    sealed_key["sha256"] = sha256_json(sealed_key)

    (out_dir / "curator_schedule.json").write_text(
        json.dumps(curator_schedule, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "crossover_key.json").write_text(
        json.dumps(sealed_key, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return sealed_key


# ---------------------------------------------------------------------------
# Crossover Scoring (Timing, Canary Rejection Audit, Inter-Rater Kappa Ceiling)
# ---------------------------------------------------------------------------

def score_crossover_study(
    sealed_key: Dict[str, Any],
    out_path: Optional[Path] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    idle_caps_s: Sequence[int] = IDLE_GAP_CAPS_S,
) -> Dict[str, Any]:
    """Score completed prospective crossover workspaces against `crossover_key.json`."""
    assignments = sealed_key.get("assignments", [])
    scored_runs: List[Dict[str, Any]] = []
    eligible_regimes = ("naive_first_pass", "washed_out_crossover")

    canary_totals = {"total": 0, "rejected": 0, "accepted": 0, "pending": 0, "tagged_rejected": 0}
    canary_totals_all_runs = {"total": 0, "rejected": 0, "accepted": 0, "pending": 0, "tagged_rejected": 0}
    by_session_arm: Dict[Tuple[str, str], List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)

    for entry in assignments:
        work_dir = Path(entry["workspace_dir"])
        arm = entry["assigned_arm"]
        curator = pseudonymize_curator(entry["curator"])
        sess_pseudo = entry["source_session_pseudonym"]
        is_eligible = entry.get("familiarity_regime") in eligible_regimes
        cur_data = load_phy_curation(work_dir)
        # Always use initial pre-curation root unit count as denominator (never post-merge count).
        n_root_units = int(entry.get("n_root_units") or len(cur_data["cluster_ids"]) or 1)

        timing_block: Dict[str, Any] = {"available": False}
        rejection_tags_by_cluster: Dict[str, List[str]] = {}

        if arm == "phy2_manual":
            timing_block = parse_phy_log(
                work_dir / "phy.log", n_root_units=n_root_units, idle_caps_s=idle_caps_s
            )
        else:
            j_path = discover_sorrel_journal(work_dir)
            if j_path is not None:
                j_data = read_sorrel_journal(j_path)
                if entry.get("n_root_units") is None and j_data.get("n_clusters_0"):
                    n_root_units = int(j_data["n_clusters_0"])
                timing_block = summarize_sorrel_journal(
                    j_data, n_root_units=n_root_units, idle_caps_s=idle_caps_s
                )
                timing_block["available"] = True
                rejection_tags_by_cluster = timing_block.get("rejection_tags", {})

        # Evaluate automation-bias canaries strictly scoped to each canary's own cluster(s)
        canary_outcomes: List[Dict[str, Any]] = []
        if entry.get("canaries"):
            props = {int(p["id"]): p for p in read_proposals_jsonl(work_dir)}
            for can in entry["canaries"]:
                pid = int(can["proposal_id"])
                prop = props.get(pid, {})
                outcome = str(prop.get("outcome", "pending")).lower()
                ckind = str(can.get("canary_kind", ""))
                can_clusters = [int(c) for c in can.get("clusters", [])]

                has_journal_tag = False
                if ckind == "bad_split" and can_clusters:
                    c_tags = rejection_tags_by_cluster.get(str(can_clusters[0]), [])
                    has_journal_tag = "notsplit" in c_tags
                elif ckind == "bad_merge" and len(can_clusters) >= 2:
                    u1, u2 = can_clusters[0], can_clusters[1]
                    t1 = rejection_tags_by_cluster.get(str(u1), [])
                    t2 = rejection_tags_by_cluster.get(str(u2), [])
                    has_journal_tag = (f"notmerge:{u2}" in t1) or (f"notmerge:{u1}" in t2)

                # An explicitly accepted proposal in proposals.jsonl is NEVER overridden by tags.
                if outcome == "accepted":
                    effectively_rejected = False
                elif outcome == "rejected" or has_journal_tag:
                    effectively_rejected = True
                else:
                    effectively_rejected = False

                canary_totals_all_runs["total"] += 1
                if effectively_rejected:
                    canary_totals_all_runs["rejected"] += 1
                elif outcome == "accepted":
                    canary_totals_all_runs["accepted"] += 1
                else:
                    canary_totals_all_runs["pending"] += 1
                if has_journal_tag:
                    canary_totals_all_runs["tagged_rejected"] += 1

                if is_eligible:
                    canary_totals["total"] += 1
                    if effectively_rejected:
                        canary_totals["rejected"] += 1
                    elif outcome == "accepted":
                        canary_totals["accepted"] += 1
                    else:
                        canary_totals["pending"] += 1
                    if has_journal_tag:
                        canary_totals["tagged_rejected"] += 1
                canary_outcomes.append(
                    {
                        "proposal_id": pid,
                        "canary_kind": ckind,
                        "clusters": can_clusters,
                        "proposal_log_outcome": outcome,
                        "journal_rejection_tag_present": has_journal_tag,
                        "effectively_rejected": effectively_rejected,
                        "eligible_prospective": is_eligible,
                    }
                )
        if is_eligible:
            by_session_arm[(sess_pseudo, arm)].append((curator, cur_data))
        scored_runs.append(
            {
                "workspace_code": entry["workspace_code"],
                "session_pseudonym": sess_pseudo,
                "curator": curator,
                "assigned_arm": arm,
                "block": entry["block"],
                "serial_position": entry["serial_position"],
                "familiarity_regime": entry["familiarity_regime"],
                "eligible_prospective": is_eligible,
                "n_units": len(cur_data["cluster_ids"]),
                "timing": timing_block,
                "canary_outcomes": canary_outcomes,
            }
        )

    # Inter-rater kappa ceiling on identical (session, arm) pairs across >=2 curators
    inter_rater_pairs: List[Dict[str, Any]] = []
    pooled_inter_labels: List[Tuple[str, str]] = []
    for (sess_pseudo, arm), curator_runs in sorted(by_session_arm.items()):
        if len(curator_runs) < 2:
            continue
        for i in range(len(curator_runs)):
            for j in range(i + 1, len(curator_runs)):
                c1, d1 = curator_runs[i]
                c2, d2 = curator_runs[j]
                agr = compute_spike_agreement(d1, d2, thresholds=(0.5, 0.8))
                matched = agr["by_threshold"][">=0.5"]["matched_pairs"]
                lpairs = [
                    (d1["labels"].get(m["unit_a"], "unsorted"), d2["labels"].get(m["unit_b"], "unsorted"))
                    for m in matched
                ]
                pooled_inter_labels.extend(lpairs)
                kstat = compute_label_kappa(lpairs, n_bootstrap=n_bootstrap, seed=seed)
                inter_rater_pairs.append(
                    {
                        "session_pseudonym": sess_pseudo,
                        "arm": arm,
                        "curator_a": c1,
                        "curator_b": c2,
                        "spike_f1_0p5": agr["by_threshold"][">=0.5"]["f1"],
                        "spike_f1_0p8": agr["by_threshold"][">=0.8"]["f1"],
                        "label_agreement": kstat,
                    }
                )

    inter_rater_ceiling = (
        compute_label_kappa(pooled_inter_labels, n_bootstrap=n_bootstrap, seed=seed)
        if pooled_inter_labels
        else None
    )

    # Timing summary stratified by familiarity_regime and arm (never pooling
    # naive_first_pass, washed_out_crossover, and insufficient_washout runs).
    def _summarize_runs_by_arm(run_subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out_arms: Dict[str, Any] = {}
        for arm in CROSSOVER_ARMS:
            arm_runs = [r for r in run_subset if r["assigned_arm"] == arm and r["timing"].get("available")]
            cap_block: Dict[str, Any] = {}
            for cap in sorted(int(c) for c in idle_caps_s):
                ck = f"{cap}s"
                vals = [
                    r["timing"]["timing_by_idle_cap"][ck]["active_seconds"]
                    for r in arm_runs
                    if ck in r["timing"].get("timing_by_idle_cap", {})
                ]
                cap_block[ck] = {
                    "n_runs": len(vals),
                    "mean_active_seconds": round(sum(vals) / len(vals), 3) if vals else 0.0,
                    "total_active_seconds": round(sum(vals), 3),
                }
            out_arms[arm] = cap_block
        return out_arms

    timing_by_regime: Dict[str, Any] = {}
    for regime in sorted({r["familiarity_regime"] for r in scored_runs}):
        timing_by_regime[regime] = _summarize_runs_by_arm(
            [r for r in scored_runs if r["familiarity_regime"] == regime]
        )
    eligible_runs = [
        r for r in scored_runs if r["familiarity_regime"] in ("naive_first_pass", "washed_out_crossover")
    ]
    timing_by_arm = {
        "by_familiarity_regime": timing_by_regime,
        "eligible_prospective_only": _summarize_runs_by_arm(eligible_runs),
    }
    rej_rate = (
        canary_totals["rejected"] / float(canary_totals["total"])
        if canary_totals["total"] > 0
        else None
    )
    bias_acceptance_rate = (
        canary_totals["accepted"] / float(canary_totals["total"])
        if canary_totals["total"] > 0
        else None
    )

    result = {
        "schema": "crossover_results.v1",
        "toolkit_version": TOOLKIT_VERSION,
        "warnings": sealed_key.get("warnings", []),
        "runs": scored_runs,
        "timing_by_arm_and_idle_cap": timing_by_arm,
        "canary_audit": {
            **canary_totals,
            "eligible_prospective_only": True,
            "all_runs_including_ineligible": canary_totals_all_runs,
            "rejection_rate": round(rej_rate, 6) if rej_rate is not None else None,
            "rejection_rate_ci95": (
                list(wilson_ci95(canary_totals["rejected"], canary_totals["total"]))
                if canary_totals["total"] > 0
                else None
            ),
            "automation_bias_acceptance_rate": (
                round(bias_acceptance_rate, 6) if bias_acceptance_rate is not None else None
            ),
        },
        "inter_rater_pairs": inter_rater_pairs,
        "inter_rater_kappa_ceiling": inter_rater_ceiling,
    }
    result["sha256"] = sha256_json(result)

    if out_path is not None:
        safe_out = assert_safe_coauthor_write_path(out_path)
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prospective blinded Latin-square crossover & automation-bias canary kit."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Create anonymized crossover workspaces & sealed key")
    p_prep.add_argument("--manifest", required=True, type=Path)
    p_prep.add_argument("--out", required=True, type=Path)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--inject-canaries", type=int, default=2)
    p_prep.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing crossover workspaces/key if output directory is non-empty",
    )

    p_score = sub.add_parser("score", help="Score completed crossover runs & canary rejections")
    p_score.add_argument("--key", required=True, type=Path)
    p_score.add_argument("--out", required=True, type=Path)
    p_score.add_argument("--n-bootstrap", type=int, default=1000)
    p_score.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        prepare_crossover_study(
            manifest=manifest,
            out_dir=args.out,
            seed=args.seed,
            inject_canaries=args.inject_canaries,
            force=args.force,
        )
    elif args.cmd == "score":
        key = json.loads(args.key.read_text(encoding="utf-8"))
        score_crossover_study(
            sealed_key=key,
            out_path=args.out,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
