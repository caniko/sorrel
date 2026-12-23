#!/usr/bin/env python3
"""Single-Command Privacy-Safe Publication Bundle Packager.

Validates component artifact schemas, strips raw file paths and PII, computes
SHA-256 provenance digests, and emits `coauthor_summary.json` conforming to the
documented `coauthor_summary.v1` schema:
  - `schema_version`
  - `provenance`
  - `sessions`
  - `timing_by_idle_cap`
  - `agreement_matrices`
  - `adjudication_outcomes`
  - `crossover_results`
  - `bio_impact`
  - `ux_scores`
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.coauthor_study"

from . import SCHEMA_VERSION, TOOLKIT_VERSION
from ._io import (
    assert_safe_coauthor_write_path,
    contains_pii_or_path,
    pseudonymize_curator,
    sanitize_obj,
    sha256_file,
    sha256_json,
)
REQUIRED_SUMMARY_FIELDS = (
    "schema_version",
    "provenance",
    "sessions",
    "timing_by_idle_cap",
    "agreement_matrices",
    "adjudication_outcomes",
    "crossover_results",
    "bio_impact",
    "ux_scores",
)


def validate_coauthor_summary(summary: Dict[str, Any]) -> List[str]:
    """Validate `coauthor_summary.json` schema and privacy invariants.

    Returns a list of error strings (empty list == valid).
    """
    errors: List[str] = []
    for field in REQUIRED_SUMMARY_FIELDS:
        if field not in summary:
            errors.append(f"Missing required top-level field: {field}")

    if summary.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version {summary.get('schema_version')!r}, expected {SCHEMA_VERSION!r}"
        )

    if not isinstance(summary.get("sessions"), list):
        errors.append("'sessions' must be a list")
    else:
        for idx, sess in enumerate(summary["sessions"]):
            if not isinstance(sess, dict):
                errors.append(f"sessions[{idx}] must be an object")
                continue
            for req in ("session_id", "familiarity_regime", "n_root_units", "timing"):
                if req not in sess:
                    errors.append(f"sessions[{idx}] missing required field '{req}'")

    if not isinstance(summary.get("timing_by_idle_cap"), dict):
        errors.append("'timing_by_idle_cap' must be an object")
    if not isinstance(summary.get("agreement_matrices"), dict):
        errors.append("'agreement_matrices' must be an object")

    prov = summary.get("provenance")
    if not isinstance(prov, dict) or not prov.get("artifact_sha256"):
        errors.append("'provenance.artifact_sha256' must be a non-empty mapping")

    serialized = json.dumps(summary, sort_keys=True)
    if contains_pii_or_path(serialized):
        errors.append("Privacy violation: raw filesystem path or email address detected in bundle")

    return errors


_ARTIFACT_REQUIRED_FIELDS: Dict[str, Sequence[Tuple[str, type]]] = {
    "retrospective_summary": (
        ("sessions", list),
        ("timing_by_idle_cap", dict),
        ("agreement_matrices", dict),
    ),
    "adjudication_outcomes": (
        ("arm_error_rates", dict),
        ("pairwise_outcomes", dict),
        ("n_scored", int),
    ),
    "crossover_results": (
        ("runs", list),
        ("timing_by_arm_and_idle_cap", dict),
        ("canary_audit", dict),
    ),
    "bio_impact": (("sessions", list),),
    "ux_scores": (
        ("arm_aggregates", dict),
        ("n_respondents", int),
        ("respondents", list),
    ),
}


def _strip_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    """Strip workstation uid/gid/uname/gname/mtime metadata from tar archive headers."""
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    ti.mtime = 0
    return ti


def _load_optional_json(
    path: Optional[Path],
    expected_schema: Optional[str],
    artifact_key: str,
    digests: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Expected artifact '{artifact_key}' not found: {path}")
    digests[artifact_key] = sha256_file(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Artifact '{artifact_key}' must be a JSON object")
    if expected_schema is not None and data.get("schema") != expected_schema:
        raise ValueError(
            f"Artifact '{artifact_key}' has schema {data.get('schema')!r}, expected {expected_schema!r}"
        )
    # Verify embedded sha256 integrity whenever present (fail closed on tampered artifacts)
    if "sha256" in data:
        embedded = str(data["sha256"])
        body_without_hash = {k: v for k, v in data.items() if k != "sha256"}
        recomputed = sha256_json(body_without_hash)
        if embedded != recomputed:
            raise ValueError(
                f"Artifact '{artifact_key}' failed embedded SHA-256 verification "
                f"(expected {embedded}, recomputed {recomputed})"
            )
    # Validate required structural fields for this artifact type
    for req_key, req_type in _ARTIFACT_REQUIRED_FIELDS.get(artifact_key, ()):
        if req_key not in data or not isinstance(data[req_key], req_type):
            raise ValueError(
                f"Artifact '{artifact_key}' missing or invalid required field '{req_key}' "
                f"(expected {req_type.__name__})"
            )
    if artifact_key == "retrospective_summary" and not data["sessions"]:
        raise ValueError("Artifact 'retrospective_summary' must contain at least one session")
    return data

def package_publication_bundle(
    out_dir: Path,
    retrospective_path: Optional[Path] = None,
    adjudication_path: Optional[Path] = None,
    crossover_path: Optional[Path] = None,
    bio_impact_path: Optional[Path] = None,
    ux_scores_path: Optional[Path] = None,
    forbidden_tokens: Sequence[str] = (),
    create_tarball: bool = False,
) -> Dict[str, Any]:
    """Validate, sanitize, hash, and package all co-author study outputs."""
    out_dir = assert_safe_coauthor_write_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_sha256: Dict[str, str] = {}

    retro = _load_optional_json(
        retrospective_path, None, "retrospective_summary", artifact_sha256
    )
    adjud = _load_optional_json(
        adjudication_path, "adjudication_outcomes.v1", "adjudication_outcomes", artifact_sha256
    )
    xover = _load_optional_json(
        crossover_path, "crossover_results.v1", "crossover_results", artifact_sha256
    )
    bio = _load_optional_json(
        bio_impact_path, "bio_impact.v1", "bio_impact", artifact_sha256
    )
    ux = _load_optional_json(
        ux_scores_path, "ux_scores.v1", "ux_scores", artifact_sha256
    )

    if not artifact_sha256:
        raise ValueError("At least one input artifact must be provided to package.")

    sessions = retro.get("sessions", []) if retro else []
    timing_by_idle_cap = retro.get("timing_by_idle_cap", {}) if retro else {}
    agreement_matrices = retro.get("agreement_matrices", {}) if retro else {}

    bundle_body: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "toolkit_version": TOOLKIT_VERSION,
            "packaged_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python_version": platform.python_version(),
            "raw_traces_included": False,
            "artifact_sha256": artifact_sha256,
        },
        "sessions": sessions,
        "timing_by_idle_cap": timing_by_idle_cap,
        "agreement_matrices": agreement_matrices,
        "adjudication_outcomes": adjud,
        "crossover_results": (
            {
                **xover,
                "runs": [
                    {**r, "curator": pseudonymize_curator(r["curator"])}
                    if isinstance(r, dict) and "curator" in r
                    else r
                    for r in xover.get("runs", [])
                ],
                "inter_rater_pairs": [
                    {
                        **p,
                        **(
                            {"curator_a": pseudonymize_curator(p["curator_a"])}
                            if "curator_a" in p
                            else {}
                        ),
                        **(
                            {"curator_b": pseudonymize_curator(p["curator_b"])}
                            if "curator_b" in p
                            else {}
                        ),
                    }
                    if isinstance(p, dict)
                    else p
                    for p in xover.get("inter_rater_pairs", [])
                ],
            }
            if isinstance(xover, dict)
            else xover
        ),
        "bio_impact": bio,
        "ux_scores": (
            {
                **ux,
                "qualitative_quotes": [
                    q
                    for q in ux.get("qualitative_quotes", [])
                    if isinstance(q, dict) and q.get("approved_for_manuscript") is True
                ],
            }
            if ux is not None
            else None
        ),
    }
    sanitized = sanitize_obj(bundle_body, forbidden_tokens=forbidden_tokens)
    sanitized["bundle_sha256"] = sha256_json(sanitized)

    errors = validate_coauthor_summary(sanitized)
    if errors:
        raise ValueError("Publication bundle validation failed: " + "; ".join(errors))

    summary_path = out_dir / "coauthor_summary.json"
    summary_path.write_text(
        json.dumps(sanitized, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    manifest_lines = [
        f"{sha256_file(summary_path)}  coauthor_summary.json",
    ]
    for art_key, digest in sorted(artifact_sha256.items()):
        manifest_lines.append(f"{digest}  source:{art_key}")
    manifest_path = out_dir / "bundle_manifest.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    if create_tarball:
        tar_path = out_dir / "coauthor_publication_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(summary_path, arcname="coauthor_summary.json", filter=_strip_tarinfo)
            tf.add(manifest_path, arcname="bundle_manifest.sha256", filter=_strip_tarinfo)
    return sanitized


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, sanitize, hash, and package coauthor_summary.json for publication."
    )
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--retrospective", type=Path, default=None)
    parser.add_argument("--adjudication", type=Path, default=None)
    parser.add_argument("--crossover", type=Path, default=None)
    parser.add_argument("--bio-impact", type=Path, default=None)
    parser.add_argument("--ux-scores", type=Path, default=None)
    parser.add_argument(
        "--redact-token",
        action="append",
        default=[],
        help="Additional raw identifier/animal/project token to redact from the bundle (repeatable)",
    )
    parser.add_argument("--tarball", action="store_true", help="Also emit coauthor_publication_bundle.tar.gz")
    args = parser.parse_args(argv)

    package_publication_bundle(
        out_dir=args.out,
        retrospective_path=args.retrospective,
        adjudication_path=args.adjudication,
        crossover_path=args.crossover,
        bio_impact_path=args.bio_impact,
        ux_scores_path=args.ux_scores,
        forbidden_tokens=args.redact_token,
        create_tarball=args.tarball,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
