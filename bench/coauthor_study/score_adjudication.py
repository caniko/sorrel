#!/usr/bin/env python3
"""Unseal and score blinded A/B discordance adjudication judgments.

Reads completed `adjudication_judgments.json` (exported from
`adjudication_packet.html`) and the sealed `adjudication_key.json`, verifies
SHA-256 packet integrity, and computes:
- Pairwise win/loss/equally_valid/both_flawed tallies & exact two-sided sign test
- Per-arm post-adjudication true error rates `(losses + both_flawed) / n_items`
  and strict error rates `losses / n_items` with Wilson 95% CIs
- Breakdown by discordance type (`label_disagreement`, `merge_disagreement`,
  `split_disagreement`)
"""

from __future__ import annotations

import argparse
import json
import hashlib
import hmac
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.coauthor_study"

from . import TOOLKIT_VERSION
from ._io import assert_safe_coauthor_write_path, sha256_json
from ._metrics import exact_binomial_two_sided_p, wilson_ci95
VALID_JUDGMENTS = ("option_a_better", "option_b_better", "equally_valid", "both_flawed")


def verify_adjudication_key_seal(sealed_key: Dict[str, Any], seal_secret: str) -> None:
    """Verify the HMAC-SHA256 seal on `adjudication_key.json`."""
    expected_hmac = sealed_key.get("seal_hmac_sha256")
    if not expected_hmac:
        raise ValueError("Adjudication key is missing required 'seal_hmac_sha256'")
    if not seal_secret or not seal_secret.strip():
        raise ValueError("Missing HMAC seal secret required to verify adjudication_key.json")
    key_body = {k: v for k, v in sealed_key.items() if k != "seal_hmac_sha256"}
    computed = hmac.new(
        seal_secret.strip().encode("utf-8"),
        json.dumps(key_body, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(computed, str(expected_hmac)):
        raise ValueError("Adjudication key HMAC verification failed (key file was modified or wrong seal secret)")


def score_adjudication(
    judgments_payload: Dict[str, Any],
    sealed_key: Dict[str, Any],
    out_path: Optional[Path] = None,
    seal_secret: Optional[str] = None,
) -> Dict[str, Any]:
    """Unseal blinded judgments and compute post-adjudication arm error rates."""
    key_packet_hash = sealed_key.get("packet_sha256")
    judg_packet_hash = judgments_payload.get("packet_sha256")
    if not key_packet_hash:
        raise ValueError("Adjudication key is missing required 'packet_sha256'")
    if not judg_packet_hash:
        raise ValueError("Judgments payload is missing required 'packet_sha256'")
    if key_packet_hash != judg_packet_hash:
        raise ValueError(
            f"Packet SHA-256 mismatch: key expects {key_packet_hash}, judgments carry {judg_packet_hash}"
        )

    if not sealed_key.get("seal_hmac_sha256"):
        raise ValueError(
            "Adjudication key is missing required 'seal_hmac_sha256'; refusing to score unsealed key"
        )
    if seal_secret is None or not str(seal_secret).strip():
        raise ValueError(
            "Adjudication key is HMAC-sealed; supply seal_secret (from adjudication_seal.secret) to verify integrity"
        )
    verify_adjudication_key_seal(sealed_key, seal_secret)
    key_items: Dict[str, Dict[str, Any]] = sealed_key.get("items", {})
    raw_judgments: List[Dict[str, Any]] = judgments_payload.get("judgments", [])

    per_arm: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "wins": 0, "losses": 0, "equally_valid": 0, "both_flawed": 0}
    )
    per_arm_by_kind: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(
        lambda: defaultdict(
            lambda: {"total": 0, "wins": 0, "losses": 0, "equally_valid": 0, "both_flawed": 0}
        )
    )
    pairwise: Dict[str, Dict[str, Any]] = {}

    n_unanswered = 0
    n_unknown_items = 0
    n_scored = 0
    unsealed_items: List[Dict[str, Any]] = []

    seen_ids = set()
    for j in raw_judgments:
        iid = str(j.get("item_id", ""))
        if iid in seen_ids:
            continue
        seen_ids.add(iid)
        if iid not in key_items:
            n_unknown_items += 1
            continue
        verdict = j.get("judgment")
        if verdict is None or str(verdict).strip() == "":
            n_unanswered += 1
            continue
        verdict = str(verdict).strip().lower()
        if verdict not in VALID_JUDGMENTS:
            raise ValueError(f"Invalid judgment {verdict!r} for item {iid}")

        meta = key_items[iid]
        arm_a = str(meta["option_a_arm"])
        arm_b = str(meta["option_b_arm"])
        dkind = str(meta["discordance_kind"])

        # Canonical alphabetical pair key
        canon_x, canon_y = sorted((arm_a, arm_b))
        pkey = f"{canon_x}__vs__{canon_y}"
        if pkey not in pairwise:
            pairwise[pkey] = {
                "arm_x": canon_x,
                "arm_y": canon_y,
                "n_items": 0,
                "arm_x_better": 0,
                "arm_y_better": 0,
                "equally_valid": 0,
                "both_flawed": 0,
            }
        pw = pairwise[pkey]
        pw["n_items"] += 1
        per_arm[arm_a]["total"] += 1
        per_arm[arm_b]["total"] += 1
        per_arm_by_kind[arm_a][dkind]["total"] += 1
        per_arm_by_kind[arm_b][dkind]["total"] += 1

        winner: Optional[str] = None
        if verdict == "option_a_better":
            winner = arm_a
            per_arm[arm_a]["wins"] += 1
            per_arm[arm_b]["losses"] += 1
            per_arm_by_kind[arm_a][dkind]["wins"] += 1
            per_arm_by_kind[arm_b][dkind]["losses"] += 1
            if arm_a == canon_x:
                pw["arm_x_better"] += 1
            else:
                pw["arm_y_better"] += 1
        elif verdict == "option_b_better":
            winner = arm_b
            per_arm[arm_b]["wins"] += 1
            per_arm[arm_a]["losses"] += 1
            per_arm_by_kind[arm_b][dkind]["wins"] += 1
            per_arm_by_kind[arm_a][dkind]["losses"] += 1
            if arm_b == canon_x:
                pw["arm_x_better"] += 1
            else:
                pw["arm_y_better"] += 1
        elif verdict == "equally_valid":
            per_arm[arm_a]["equally_valid"] += 1
            per_arm[arm_b]["equally_valid"] += 1
            per_arm_by_kind[arm_a][dkind]["equally_valid"] += 1
            per_arm_by_kind[arm_b][dkind]["equally_valid"] += 1
            pw["equally_valid"] += 1
        elif verdict == "both_flawed":
            per_arm[arm_a]["both_flawed"] += 1
            per_arm[arm_b]["both_flawed"] += 1
            per_arm_by_kind[arm_a][dkind]["both_flawed"] += 1
            per_arm_by_kind[arm_b][dkind]["both_flawed"] += 1
            pw["both_flawed"] += 1

        n_scored += 1
        unsealed_items.append(
            {
                "item_id": iid,
                "session_pseudonym": meta.get("session_pseudonym"),
                "discordance_kind": dkind,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "verdict": verdict,
                "preferred_arm": winner,
                "confidence": j.get("confidence", "medium"),
            }
        )

    # Finalize pairwise sign tests
    for pw in pairwise.values():
        decisive = pw["arm_x_better"] + pw["arm_y_better"]
        pw["n_decisive"] = decisive
        pw["sign_test_p_two_sided"] = exact_binomial_two_sided_p(pw["arm_x_better"], decisive)

    # Compute post-adjudication true error rates with Wilson 95% CIs
    def _error_block(stats: Dict[str, int]) -> Dict[str, Any]:
        tot = stats["total"]
        true_errors = stats["losses"] + stats["both_flawed"]
        strict_errors = stats["losses"]
        true_rate = (true_errors / float(tot)) if tot else 0.0
        strict_rate = (strict_errors / float(tot)) if tot else 0.0
        return {
            **stats,
            "true_error_count": true_errors,
            "true_error_rate": round(true_rate, 6),
            "true_error_rate_ci95": list(wilson_ci95(true_errors, tot)),
            "strict_loss_rate": round(strict_rate, 6),
            "strict_loss_rate_ci95": list(wilson_ci95(strict_errors, tot)),
        }

    arm_summary: Dict[str, Any] = {}
    for arm in sorted(per_arm):
        arm_summary[arm] = {
            "overall": _error_block(per_arm[arm]),
            "by_discordance_kind": {
                dk: _error_block(st) for dk, st in sorted(per_arm_by_kind[arm].items())
            },
        }

    result = {
        "schema": "adjudication_outcomes.v1",
        "toolkit_version": TOOLKIT_VERSION,
        "packet_sha256": key_packet_hash,
        "n_key_items": len(key_items),
        "n_scored": n_scored,
        "n_unanswered": n_unanswered + max(0, len(key_items) - n_scored - n_unanswered),
        "n_unknown_items": n_unknown_items,
        "arm_error_rates": arm_summary,
        "pairwise_outcomes": dict(sorted(pairwise.items())),
        "unsealed_items": unsealed_items,
    }
    result["sha256"] = sha256_json(result)

    if out_path is not None:
        safe_out = assert_safe_coauthor_write_path(out_path)
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unseal blinded adjudication judgments and compute post-adjudication arm error rates."
    )
    parser.add_argument("--judgments", required=True, type=Path, help="Completed adjudication_judgments.json")
    parser.add_argument("--key", required=True, type=Path, help="Sealed adjudication_key.json")
    parser.add_argument(
        "--seal-secret",
        type=Path,
        default=None,
        help="Path to adjudication_seal.secret (defaults to sibling of --key)",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output JSON path for adjudication outcomes")
    args = parser.parse_args(argv)

    judgments = json.loads(args.judgments.read_text(encoding="utf-8"))
    key = json.loads(args.key.read_text(encoding="utf-8"))
    secret_path = args.seal_secret if args.seal_secret is not None else (args.key.parent / "adjudication_seal.secret")
    secret_val = secret_path.read_text(encoding="utf-8").strip() if secret_path.is_file() else None
    score_adjudication(judgments, key, out_path=args.out, seal_secret=secret_val)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
