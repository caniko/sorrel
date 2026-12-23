#!/usr/bin/env python3
"""Unified 3-Regime + Ablations Benchmark Orchestrator & Figure 3 Schema Emitter.

Runs Regimes 1, 2, 3 and the 3-factor Representation/Modality/Model-Tier Ablation Suite
under a shared `RegimeStore` (`bench/regimes/regimes_results.sqlite`) and `HoldoutGuard`,
validates the output contract, and emits `regime_eval_summary.json` matching the
figure-builder inputs for Figure 3.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.regimes"

from bench.ablations.run_ablations import run_ablation_suite

from . import SCHEMA_VERSION
from .ground_truth import evaluate_regime1
from .hygiene import (
    HoldoutGuard,
    RegimeStore,
    add_holdout_cli_args,
    assert_isolated_write_path,
    compute_scorer_provenance,
    utc_now_iso,
)
from .multirater_np import evaluate_regime2
from .tetrode_recovery import evaluate_regime3


def validate_regime_eval_summary(summary: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Validate `regime_eval_summary.json` against the Figure 3 figure-builder contract."""
    errors: list[str] = []

    for key in ("schema_version", "provenance", "regimes", "ablations", "figure3_summary"):
        if key not in summary:
            errors.append(f"Missing required top-level key: {key!r}")

    if summary.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version {summary.get('schema_version')!r}, expected {SCHEMA_VERSION!r}"
        )

    prov = summary.get("provenance")
    if isinstance(prov, Mapping):
        for pk in ("scorer_version", "scorer_sha256", "sorrel_rev", "generated_utc", "split", "holdout_query_count", "hygiene_verified"):
            if pk not in prov:
                errors.append(f"provenance missing {pk!r}")
    else:
        errors.append("provenance must be an object")

    regimes = summary.get("regimes")
    if isinstance(regimes, Mapping):
        for rk in ("regime1_ground_truth", "regime2_multirater_np", "regime3_tetrode_recovery"):
            if rk not in regimes:
                errors.append(f"regimes missing {rk!r}")
        r1 = regimes.get("regime1_ground_truth", {})
        if isinstance(r1, Mapping):
            arms = r1.get("arms", {})
            for req_arm in (
                "uncurated",
                "bombcell",
                "unitrefine",
                "bombcell_unitrefine",
                "sorrel_auto",
                "sorrel_mcp",
                "sorrel_mcp_rehome_rerun",
            ):
                if req_arm not in arms:
                    errors.append(f"regime1_ground_truth.arms missing required arm {req_arm!r}")
        r2 = regimes.get("regime2_multirater_np", {})
        if isinstance(r2, Mapping) and "human_inter_rater_ceiling" not in r2:
            errors.append("regime2_multirater_np missing human_inter_rater_ceiling")
        r3 = regimes.get("regime3_tetrode_recovery", {})
        if isinstance(r3, Mapping) and "ceilings" not in r3:
            errors.append("regime3_tetrode_recovery missing ceilings")
    else:
        errors.append("regimes must be an object")

    abl = summary.get("ablations")
    if isinstance(abl, Mapping):
        for ak in ("encoding_ablation", "modality_ablation", "model_tier_privacy_ablation", "tidy_rows"):
            if ak not in abl:
                errors.append(f"ablations missing {ak!r}")
    else:
        errors.append("ablations must be an object")

    fig3 = summary.get("figure3_summary")
    if not isinstance(fig3, list) or not fig3:
        errors.append("figure3_summary must be a non-empty list of tidy rows")
    else:
        panel_required_fields: dict[str, tuple[str, ...]] = {
            "A_regime1_ground_truth": (
                "arm",
                "sua_discovery_recall_08",
                "spike_f1_macro",
                "false_merge_rate",
                "oversplit_fragmentation_index",
            ),
            "B_regime2_multirater_np": (
                "arm",
                "cohens_kappa_vs_human",
                "sua_f1_vs_majority",
            ),
            "C_regime3_tetrode_recovery": (
                "stage",
                "sua_discovery_recall_08",
            ),
            "D_ablation_pareto": (
                "encoding",
                "modality",
                "model_name",
                "backend",
                "mean_input_tokens",
                "mean_cost_usd",
                "total_predicate_flips",
                "curation_f1",
            ),
        }
        panels_seen: set[str] = set()
        for idx, row in enumerate(fig3):
            if not isinstance(row, Mapping):
                errors.append(f"figure3_summary[{idx}] must be an object")
                continue
            panel = row.get("panel")
            if isinstance(panel, str):
                panels_seen.add(panel)
                req_fields = panel_required_fields.get(panel)
                if req_fields is not None:
                    for rf in req_fields:
                        if rf not in row or row[rf] is None:
                            errors.append(f"figure3_summary[{idx}] ({panel}) missing non-null measurement {rf!r}")
        for req_panel in panel_required_fields:
            if req_panel not in panels_seen:
                errors.append(f"figure3_summary missing tidy rows for panel {req_panel!r}")

    return len(errors) == 0, errors


def run_all_regimes(
    *,
    split: str = "dev",
    unlock_holdout: bool = False,
    reason: str = "",
    db_path: Path = Path("bench/regimes/regimes_results.sqlite"),
    n_boot: int = 800,
    n_perm: int = 4000,
    sealed_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute Regimes 1-3 + Ablation Suite under shared `HoldoutGuard` and emit Figure 3 JSON."""
    store = RegimeStore(db_path)
    provenance = compute_scorer_provenance()
    guard = HoldoutGuard(store, provenance=provenance)

    # Authorize upfront before running any regime or opening any holdout truth!
    guard.authorize_split(split, unlock=unlock_holdout, reason=reason)

    r1 = evaluate_regime1(
        split=split,
        unlock_holdout=unlock_holdout,
        reason=reason,
        guard=guard,
        n_boot=n_boot,
        n_perm=n_perm,
        sealed_dir=sealed_dir,
    )
    r2 = evaluate_regime2(
        split=split,
        unlock_holdout=unlock_holdout,
        reason=reason,
        guard=guard,
        n_boot=n_boot,
        n_perm=n_perm,
        sealed_dir=sealed_dir,
    )
    r3 = evaluate_regime3(
        split=split,
        unlock_holdout=unlock_holdout,
        reason=reason,
        guard=guard,
        n_boot=n_boot,
        n_perm=n_perm,
        sealed_dir=sealed_dir,
    )
    abl = run_ablation_suite(
        split=split,
        unlock_holdout=unlock_holdout,
        reason=reason,
        guard=guard,
        n_boot=n_boot,
    )

    chain_ok, chain_errors = store.verify_holdout_audit_chain()
    if not chain_ok:
        raise RuntimeError(f"Holdout audit chain verification failed: {chain_errors}")

    figure3_summary = [
        *r1["tidy_rows"],
        *r2["tidy_rows"],
        *r3["tidy_rows"],
        *abl["tidy_rows"],
    ]

    # Explicitly mark fixture/simulated provenance so paper/scripts/resolve_metrics.py
    # and paper/figures/build_figures.py never confuse simulated fixtures with live results.
    abl_backends = sorted({str(c.get("backend", "")) for c in abl.get("all_cells", [])})
    uses_simulated = any("fixture" in b.lower() or "sim" in b.lower() for b in abl_backends)
    summary_mode = "fixture" if uses_simulated else "live"
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            **provenance,
            "mode": summary_mode,
            "ablation_backends": abl_backends,
            "generated_utc": utc_now_iso(),
            "split": split,
            "holdout_unlocked": bool(split == "holdout" and unlock_holdout),
            "holdout_query_count": store.holdout_query_count(),
            "holdout_audit_chain_valid": chain_ok,
            "hygiene_verified": True,
        },
        "regimes": {
            "regime1_ground_truth": r1,
            "regime2_multirater_np": r2,
            "regime3_tetrode_recovery": r3,
        },
        "ablations": abl,
        "figure3_summary": figure3_summary,
    }

    ok, errs = validate_regime_eval_summary(summary)
    if not ok:
        raise RuntimeError(f"Generated regime_eval_summary.json failed schema validation: {errs}")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Sorrel 3-Regime Curation Benchmark + Ablations (Figure 3)"
    )
    add_holdout_cli_args(parser)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("bench/regimes/regime_eval_summary.json"),
        help="Output path for Figure 3 regime_eval_summary.json",
    )
    parser.add_argument("--n-boot", type=int, default=800)
    parser.add_argument("--n-perm", type=int, default=4000)
    args = parser.parse_args(argv)

    summary = run_all_regimes(
        split=args.split,
        unlock_holdout=args.unlock_holdout,
        reason=args.reason,
        db_path=args.db,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
    )
    out_path = assert_isolated_write_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
