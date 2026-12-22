"""Non-destructive local `.sorrel` overlay journal & `curation_audit.json` emitter.

Matches the `CurationAuditCard` schema from `crates/sorrel-data/src/telemetry.rs`
while pinning every overlay strictly to the source DANDI asset's SHA-256 / ETag /
zarr_checksum. Never modifies or writes inside any source NWB/Zarr asset!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.regimes.hygiene import (
    assert_isolated_write_path,
    canonical_json,
    sha256_json,
    utc_now_iso,
)

from . import AUDITOR_VERSION
from .manifest import DandiAssetManifestEntry

SENSITIVITY_CAPS_MS = (30000, 60000, 120000, 180000, 300000, 600000)


def verify_overlay_journal_chain(records: Sequence[Mapping[str, Any]], baseline_hash: str) -> bool:
    """Verify every `node_id`, `parent`, `prev_hash`, and `node_hash` in an overlay journal."""
    prev_hash = baseline_hash
    for expected_id, rec in enumerate(records):
        if int(rec.get("node_id", -1)) != expected_id:
            return False
        expected_parent = expected_id - 1 if expected_id > 0 else None
        if rec.get("parent") != expected_parent:
            return False
        if rec.get("prev_hash") != prev_hash:
            return False
        body = {k: v for k, v in rec.items() if k != "node_hash"}
        if sha256_json(body) != rec.get("node_hash"):
            return False
        prev_hash = str(rec["node_hash"])
    return True


def write_non_destructive_overlay(
    *,
    overlay_root: Path,
    asset: DandiAssetManifestEntry,
    verified_sample_rate_hz: float,
    recorded_duration_s: float,
    n_channels: int,
    n_units: int,
    n_spikes: int,
    label_counts: Mapping[str, int],
    verified_findings: Sequence[Mapping[str, Any]],
    gates_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Append to a local `.sorrel` overlay journal and emit a `curation_audit.json` sidecar.

    - Protects historical `bench/results.sqlite` and `bench/variants/**` via `assert_isolated_write_path`.
    - Strictly APPEND-ONLY on existing `overlay.journal.jsonl` (never erases prior audit nodes on rerun!).
    - Emits full `CurationAuditCard` telemetry matching `crates/sorrel-data/src/telemetry.rs`.
    """
    safe_root = assert_isolated_write_path(Path(overlay_root))
    baseline_hash = sha256_json({
        "dandiset_id": asset.dandiset_id,
        "dandiset_version": asset.dandiset_version,
        "asset_id": asset.asset_id,
        "asset_path": asset.asset_path,
        "asset_sha256": asset.asset_sha256,
        "asset_etag": asset.asset_etag,
        "zarr_checksum": asset.zarr_checksum,
    })
    # Key overlay directory by baseline_hash so different versions/digests of the same
    # Dandiset/asset_id never mix incompatible histories on disk.
    asset_dir = assert_isolated_write_path(
        safe_root / asset.dandiset_id / asset.asset_id / baseline_hash[:16] / ".sorrel"
    )
    asset_dir.mkdir(parents=True, exist_ok=True)

    journal_path = asset_dir / "overlay.journal.jsonl"
    audit_path = asset_dir / "curation_audit.json"
    rel_journal_path = journal_path.relative_to(safe_root).as_posix()
    rel_audit_path = audit_path.relative_to(safe_root).as_posix()

    # Append-only: validate ANY existing journal chain & baseline_hash BEFORE modifying disk!
    existing_records: list[dict[str, Any]] = []
    if journal_path.is_file():
        existing_text = journal_path.read_text(encoding="utf-8")
        try:
            for line in existing_text.splitlines():
                if line.strip():
                    existing_records.append(json.loads(line))
        except json.JSONDecodeError:
            existing_bytes = journal_path.read_bytes()
            return {
                "overlay_journal_path": rel_journal_path,
                "overlay_journal_sha256": hashlib.sha256(existing_bytes).hexdigest(),
                "curation_audit_path": rel_audit_path,
                "curation_audit_sha256": (
                    hashlib.sha256(audit_path.read_bytes()).hexdigest() if audit_path.is_file() else ""
                ),
                "baseline_hash": baseline_hash,
                "n_overlay_records": 0,
                "overlay_chain_valid": False,
                "overlay_error": "corrupted existing overlay journal JSON; refused to append",
            }
        if existing_records and not verify_overlay_journal_chain(existing_records, baseline_hash):
            existing_bytes = journal_path.read_bytes()
            return {
                "overlay_journal_path": rel_journal_path,
                "overlay_journal_sha256": hashlib.sha256(existing_bytes).hexdigest(),
                "curation_audit_path": rel_audit_path,
                "curation_audit_sha256": (
                    hashlib.sha256(audit_path.read_bytes()).hexdigest() if audit_path.is_file() else ""
                ),
                "baseline_hash": baseline_hash,
                "n_overlay_records": len(existing_records),
                "overlay_chain_valid": False,
                "overlay_error": "existing overlay journal chain or baseline_hash invalid; refused to append",
            }

    prev_hash = str(existing_records[-1]["node_hash"]) if existing_records else baseline_hash
    next_node_id = len(existing_records)
    ts = utc_now_iso()
    new_records: list[dict[str, Any]] = []
    for offset, finding in enumerate(verified_findings):
        nid = next_node_id + offset
        rec_body = {
            "node_id": nid,
            "parent": nid - 1 if nid > 0 else None,
            "actor": f"Algo:{AUDITOR_VERSION}",
            "timestamp_utc": ts,
            "op": "TagAndNote",
            "unit_id": finding.get("unit_id"),
            "issue_kind": finding["issue_kind"],
            "tags": [f"audit:{finding['issue_kind']}", "src:dandi_audit", "non_destructive"],
            "note": finding.get("summary", ""),
            "prev_hash": prev_hash,
        }
        node_hash = sha256_json(rec_body)
        rec = {**rec_body, "node_hash": node_hash}
        new_records.append(rec)
        prev_hash = node_hash

    all_records = existing_records + new_records
    chain_valid = verify_overlay_journal_chain(all_records, baseline_hash)
    if not chain_valid:
        existing_bytes = journal_path.read_bytes() if journal_path.is_file() else b""
        return {
            "overlay_journal_path": rel_journal_path,
            "overlay_journal_sha256": hashlib.sha256(existing_bytes).hexdigest(),
            "curation_audit_path": rel_audit_path,
            "curation_audit_sha256": (
                hashlib.sha256(audit_path.read_bytes()).hexdigest() if audit_path.is_file() else ""
            ),
            "baseline_hash": baseline_hash,
            "n_overlay_records": len(existing_records),
            "overlay_chain_valid": False,
            "overlay_error": "constructed overlay chain failed verification; refused to write",
        }

    if new_records:
        with journal_path.open("a", encoding="utf-8", newline="\n") as fh:
            for r in new_records:
                fh.write(canonical_json(r) + "\n")
    elif not journal_path.exists():
        journal_path.write_bytes(b"")

    journal_bytes = journal_path.read_bytes()
    journal_sha256 = hashlib.sha256(journal_bytes).hexdigest()
    duration_samples = int(round(recorded_duration_s * verified_sample_rate_hz)) if verified_sample_rate_hz > 0 else 0
    n_nodes = len(all_records)
    touched_units = {r.get("unit_id") for r in all_records if r.get("unit_id") is not None}
    timing_block = {
        "node_count": n_nodes,
        "active_ms": 0,
        "clock_skew_events": 0,
        "uncapped_ms": 0,
        "sensitivity_ms": {str(cap): 0 for cap in SENSITIVITY_CAPS_MS},
    }
    work_block = {
        "edits": n_nodes,
        "commands": {"Tag": n_nodes, "Note": n_nodes} if n_nodes > 0 else {},
        "active_ms": 0,
    }
    original_dir = asset_dir.parent / "sorrel_original"
    sealed_original_present = (
        (original_dir / "ROOT").is_file()
        and (original_dir / "spike_clusters.npy").is_file()
    )

    # Complete `CurationAuditCard` matching `crates/sorrel-data/src/telemetry.rs` + DANDI asset pin.
    audit_card: dict[str, Any] = {
        "schema": "sorrel.curation_audit/v1",
        "software": {
            "sorrel_version": AUDITOR_VERSION,
            "backend": "dandi_zarr" if asset.asset_format == "nwb_zarr" else "dandi_nwb_hdf5",
            "feature_flags": ["dandi", "non_destructive_overlay"],
        },
        "dandi_asset_pin": {
            "dandiset_id": asset.dandiset_id,
            "dandiset_version": asset.dandiset_version,
            "asset_id": asset.asset_id,
            "asset_path": asset.asset_path,
            "asset_format": asset.asset_format,
            "asset_sha256": asset.asset_sha256,
            "asset_etag": asset.asset_etag,
            "zarr_checksum": asset.zarr_checksum,
            "pin_provenance": asset.extra.get("pin_provenance", "fixture_synthetic_pin"),
            "non_destructive": True,
        },
        "dataset": {
            "baseline_hash": baseline_hash,
            "channel_count": int(n_channels),
            "sample_rate_hz": float(verified_sample_rate_hz),
            "duration_samples": duration_samples,
            "duration_seconds": round(float(recorded_duration_s), 4),
            "duration_source": "verified_multisegment_epochs",
            "initial_root_units": int(n_units),
            "final_units": int(n_units),
            "final_units_by_label": {
                "good": int(label_counts.get("good", 0)),
                "mua": int(label_counts.get("mua", 0)),
                "noise": int(label_counts.get("noise", 0)),
                "unsorted": int(label_counts.get("unsorted", 0)),
            },
            "initial_spikes": int(n_spikes),
            "expected_spikes": int(n_spikes),
            "final_spikes": int(n_spikes),
            "spike_conservation": True,
        },
        "lineage": {
            "final_units_by_origin": {"root": int(n_units)},
            "parent_depth": {"p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0},
        },
        "telemetry": {
            "idle_cap_ms": 180000,
            "active_path": timing_block,
            "full_dag": dict(timing_block),
            "actors": {
                f"Algo:{AUDITOR_VERSION}": {
                    "full_dag": work_block,
                    "active_path": dict(work_block),
                    "survival_rate": 1.0 if n_nodes > 0 else 0.0,
                    "curated_root_units": len(touched_units),
                    "active_seconds_per_curated_root": 0.0 if touched_units else None,
                }
            },
            "propose_only": {
                "accepted_proposals": 0,
                "explicit_rejections": 0,
                "superseded": 0,
                "pending": 0,
                "decision_source": "journal_evidence",
                "active_accepts": 0,
                "branch_reverts": 0,
                "negative_feedback_edits": 0,
                "modified_after_accept_units": 0,
                "modified_accepts": 0,
                "acceptance_precision": None,
                "human_override_rate": None,
            },
            "chain_valid": chain_valid,
            "node_count": n_nodes,
            "branch_count": 1 if n_nodes else 0,
            "head_moves": 0,
            "head": (n_nodes - 1) if n_nodes else None,
            "head_hash": prev_hash[:16],
            "journal_hash": journal_sha256,
            "sealed_original_present": sealed_original_present,
        },
        "double_verification_gates": dict(gates_summary),
        "verified_findings_count": len(verified_findings),
    }

    audit_bytes = (json.dumps(audit_card, indent=2, sort_keys=True) + "\n").encode("utf-8")
    audit_path.write_bytes(audit_bytes)
    audit_sha256 = hashlib.sha256(audit_bytes).hexdigest()

    return {
        "overlay_journal_path": rel_journal_path,
        "overlay_journal_sha256": journal_sha256,
        "curation_audit_path": rel_audit_path,
        "curation_audit_sha256": audit_sha256,
        "baseline_hash": baseline_hash,
        "n_overlay_records": n_nodes,
        "overlay_chain_valid": chain_valid,
    }
