#!/usr/bin/env python3
"""Validated UX & Cognitive Workload Instrument (SUS + NASA-TLX + Friction + Quotes).

Modes:
  --emit-template <dir>         Write fillable JSON + Markdown templates
  --interactive --out <file>    Collect responses interactively in the terminal
  --score <in.json> --out <out> Validate and score a completed survey JSON
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.coauthor_study"

from . import TOOLKIT_VERSION
from ._io import assert_safe_coauthor_write_path, sanitize_obj, sha256_json
UX_ARMS = ("phy2", "sorrel_manual", "sorrel_mcp_propose_only")

SUS_ITEMS: Sequence[str] = (
    "1. I think that I would like to use this system frequently.",
    "2. I found the system unnecessarily complex.",
    "3. I thought the system was easy to use.",
    "4. I think that I would need the support of a technical person to be able to use this system.",
    "5. I found the various functions in this system were well integrated.",
    "6. I thought there was too much inconsistency in this system.",
    "7. I would imagine that most people would learn to use this system very quickly.",
    "8. I found the system very cumbersome to use.",
    "9. I felt very confident using the system.",
    "10. I needed to learn a lot of things before I could get going with this system.",
)

NASA_TLX_SUBSCALES = (
    ("mental_demand", "Mental Demand (0=Very Low, 100=Very High)"),
    ("physical_demand", "Physical Demand (0=Very Low, 100=Very High)"),
    ("temporal_demand", "Temporal Demand (0=Very Low, 100=Very High)"),
    ("performance", "Performance Failure/Effort (0=Perfect, 100=Failure)"),
    ("effort", "Effort (0=Very Low, 100=Very High)"),
    ("frustration", "Frustration (0=Very Low, 100=Very High)"),
)

FRICTION_DOMAINS = (
    ("startup_and_crashes_count", "Number of startup failures, hangs, or crashes encountered", "count"),
    ("trace_scrubbing_384ch", "384-channel trace scrubbing responsiveness (1=Very poor, 5=Excellent)", "likert5"),
    ("multi_projection_lasso", "Multi-projection lasso splitting usability (1=Very poor, 5=Excellent)", "likert5"),
    ("merge_verification", "Merge verification clarity & speed (1=Very poor, 5=Excellent)", "likert5"),
    ("propose_only_evidence_trust", "Trust in ProposeOnly evidence & rejection workflow (1=None, 5=High; N/A for non-MCP)", "likert5_optional"),
)


def sus_adjective_band(score: float) -> str:
    if score >= 85.0:
        return "Best Imaginable"
    if score >= 73.0:
        return "Excellent"
    if score >= 52.0:
        return "Good / OK"
    if score >= 39.0:
        return "Poor"
    return "Awful / Worst Imaginable"


def compute_sus_score(responses: Sequence[int]) -> Dict[str, Any]:
    """Compute standardized 10-item System Usability Scale score (Brooke 1996, 0-100)."""
    if len(responses) != 10:
        raise ValueError(f"SUS requires exactly 10 responses (1..5), got {len(responses)}")
    total = 0.0
    for idx, raw in enumerate(responses, start=1):
        val = int(raw)
        if not (1 <= val <= 5):
            raise ValueError(f"SUS item {idx} out of range [1, 5]: {val}")
        if idx % 2 == 1:
            total += val - 1
        else:
            total += 5 - val
    score = round(total * 2.5, 2)
    return {
        "sus_score": score,
        "adjective_band": sus_adjective_band(score),
        "raw_items": [int(x) for x in responses],
    }


def compute_nasa_tlx(
    subscales: Dict[str, Any],
    weights: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Compute Raw NASA-TLX (mean of 6 subscales, 0-100) and optional Weighted TLX."""
    parsed: Dict[str, float] = {}
    for key, _ in NASA_TLX_SUBSCALES:
        if key not in subscales or subscales[key] is None:
            raise ValueError(f"Missing NASA-TLX subscale: {key}")
        val = float(subscales[key])
        if not (0.0 <= val <= 100.0):
            raise ValueError(f"NASA-TLX subscale {key} out of range [0, 100]: {val}")
        parsed[key] = round(val, 2)

    raw_tlx = round(sum(parsed.values()) / 6.0, 2)
    weighted_tlx: Optional[float] = None
    if weights:
        w_sum = sum(int(weights.get(k, 0)) for k, _ in NASA_TLX_SUBSCALES)
        if w_sum == 15:
            weighted_tlx = round(
                sum(parsed[k] * int(weights.get(k, 0)) for k, _ in NASA_TLX_SUBSCALES) / 15.0,
                2,
            )

    return {
        "raw_tlx": raw_tlx,
        "weighted_tlx": weighted_tlx,
        "subscales": parsed,
        "weights": weights if weights else None,
    }


def build_blank_template() -> Dict[str, Any]:
    """Construct a fillable JSON template covering SUS, NASA-TLX, friction, and quotes."""
    return {
        "schema": "ux_survey_response.v1",
        "respondent_role": "wet_lab_curator",
        "respondent_pseudonym": "RATER-01",
        "years_ephys_curation_experience": None,
        "primary_probe_types": ["Neuropixels 1.0", "Neuropixels 2.0"],
        "arms": {
            arm: {
                "completed": True,
                "sus_items_1_to_5": [None] * 10,
                "nasa_tlx_0_to_100": {k: None for k, _ in NASA_TLX_SUBSCALES},
                "nasa_tlx_weights_optional_sum_15": None,
                "task_friction": {
                    "startup_and_crashes_count": 0,
                    "trace_scrubbing_384ch": None,
                    "multi_projection_lasso": None,
                    "merge_verification": None,
                    "propose_only_evidence_trust": None,
                },
            }
            for arm in UX_ARMS
        },
        "qualitative_quotes": [
            {
                "theme": "workflow_speed",
                "arm": "sorrel_manual",
                "quote": "",
                "approved_for_manuscript": False,
            },
            {
                "theme": "trust_and_oversight",
                "arm": "sorrel_mcp_propose_only",
                "quote": "",
                "approved_for_manuscript": False,
            },
            {
                "theme": "friction_and_crashes",
                "arm": "phy2",
                "quote": "",
                "approved_for_manuscript": False,
            },
        ],
    }


def render_markdown_form() -> str:
    lines = [
        "# Co-Author UX & Cognitive Workload Instrument",
        "",
        "Complete this instrument (or fill `ux_survey_template.json` / run `python -m bench.coauthor_study.ux_survey --interactive`) after finishing the curation blocks.",
        "",
        "## 1. System Usability Scale (SUS: 1 = Strongly Disagree .. 5 = Strongly Agree)",
        "",
        "| Item | phy2 | Sorrel Manual | Sorrel + MCP ProposeOnly |",
        "| --- | :---: | :---: | :---: |",
    ]
    for item in SUS_ITEMS:
        lines.append(f"| {item} | | | |")
    lines += [
        "",
        "## 2. NASA-TLX Cognitive Workload (0 = Very Low / Perfect .. 100 = Very High / Failure)",
        "",
        "| Subscale | phy2 | Sorrel Manual | Sorrel + MCP ProposeOnly |",
        "| --- | :---: | :---: | :---: |",
    ]
    for _, label in NASA_TLX_SUBSCALES:
        lines.append(f"| {label} | | | |")
    lines += [
        "",
        "## 3. Task-Specific Friction Comparison",
        "",
        "| Task Domain | phy2 | Sorrel Manual | Sorrel + MCP ProposeOnly |",
        "| --- | :---: | :---: | :---: |",
    ]
    for _, label, _ in FRICTION_DOMAINS:
        lines.append(f"| {label} | | | |")
    lines += [
        "",
        "## 4. Structured Qualitative Quotes (for Methods / Supplement)",
        "",
        "- **Workflow speed & startup stability:**",
        "- **384-channel trace scrubbing & multi-projection lasso cutting:**",
        "- **Merge verification & trust in ProposeOnly evidence:**",
        "- **Remaining pain points / feature requests:**",
        "",
    ]
    return "\n".join(lines)


def score_ux_survey(
    survey_payload: Dict[str, Any],
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and score a single respondent (or multi-respondent list) UX survey."""
    respondents = survey_payload.get("respondents")
    if respondents is None:
        respondents = [survey_payload]

    scored_respondents: List[Dict[str, Any]] = []
    arm_sus_vals: Dict[str, List[float]] = {a: [] for a in UX_ARMS}
    arm_tlx_vals: Dict[str, List[float]] = {a: [] for a in UX_ARMS}
    arm_crashes: Dict[str, int] = {a: 0 for a in UX_ARMS}
    collected_quotes: List[Dict[str, Any]] = []

    for r_idx, resp in enumerate(respondents, start=1):
        pseudo = str(resp.get("respondent_pseudonym") or f"RATER-{r_idx:02d}")
        arms_raw = resp.get("arms") or {}
        scored_arms: Dict[str, Any] = {}

        for arm in UX_ARMS:
            adata = arms_raw.get(arm)
            if not adata or not adata.get("completed", True):
                scored_arms[arm] = {"completed": False}
                continue
            sus_res = compute_sus_score(adata["sus_items_1_to_5"])
            tlx_res = compute_nasa_tlx(
                adata["nasa_tlx_0_to_100"],
                weights=adata.get("nasa_tlx_weights_optional_sum_15"),
            )
            friction = dict(adata.get("task_friction") or {})
            crashes = int(friction.get("startup_and_crashes_count") or 0)
            arm_crashes[arm] += crashes
            arm_sus_vals[arm].append(sus_res["sus_score"])
            arm_tlx_vals[arm].append(tlx_res["raw_tlx"])

            scored_arms[arm] = {
                "completed": True,
                "sus": sus_res,
                "nasa_tlx": tlx_res,
                "task_friction": friction,
            }

        n_quotes_withheld = 0
        for q in resp.get("qualitative_quotes", []):
            txt = str(q.get("quote", "")).strip()
            if not txt:
                continue
            # Fail closed: require explicit boolean True consent (reject missing, False, "false", etc.).
            if q.get("approved_for_manuscript") is not True:
                n_quotes_withheld += 1
                continue
            collected_quotes.append(
                {
                    "respondent_pseudonym": pseudo,
                    "theme": str(q.get("theme", "general")),
                    "arm": str(q.get("arm", "general")),
                    "quote": txt,
                    "approved_for_manuscript": True,
                }
            )
        scored_respondents.append(
            {
                "respondent_pseudonym": pseudo,
                "respondent_role": str(resp.get("respondent_role", "wet_lab_curator")),
                "years_ephys_curation_experience": resp.get("years_ephys_curation_experience"),
                "arms": scored_arms,
                "n_quotes_withheld_unapproved": n_quotes_withheld,
            }
        )

    arm_aggregates: Dict[str, Any] = {}
    for arm in UX_ARMS:
        s_vals = arm_sus_vals[arm]
        t_vals = arm_tlx_vals[arm]
        arm_aggregates[arm] = {
            "n_respondents": len(s_vals),
            "mean_sus": round(sum(s_vals) / len(s_vals), 2) if s_vals else None,
            "sus_band": sus_adjective_band(sum(s_vals) / len(s_vals)) if s_vals else None,
            "mean_raw_nasa_tlx": round(sum(t_vals) / len(t_vals), 2) if t_vals else None,
            "total_startup_and_crash_incidents": arm_crashes[arm],
        }

    # Deltas relative to phy2 baseline
    deltas_vs_phy2: Dict[str, Any] = {}
    phy_sus = arm_aggregates["phy2"]["mean_sus"]
    phy_tlx = arm_aggregates["phy2"]["mean_raw_nasa_tlx"]
    for arm in ("sorrel_manual", "sorrel_mcp_propose_only"):
        a_sus = arm_aggregates[arm]["mean_sus"]
        a_tlx = arm_aggregates[arm]["mean_raw_nasa_tlx"]
        deltas_vs_phy2[arm] = {
            "delta_sus_vs_phy2": round(a_sus - phy_sus, 2) if (a_sus is not None and phy_sus is not None) else None,
            "delta_raw_tlx_vs_phy2": round(a_tlx - phy_tlx, 2) if (a_tlx is not None and phy_tlx is not None) else None,
        }

    result = sanitize_obj(
        {
            "schema": "ux_scores.v1",
            "toolkit_version": TOOLKIT_VERSION,
            "n_respondents": len(scored_respondents),
            "arm_aggregates": arm_aggregates,
            "deltas_vs_phy2": deltas_vs_phy2,
            "respondents": scored_respondents,
            "qualitative_quotes": collected_quotes,
        }
    )
    result["sha256"] = sha256_json(result)

    if out_path is not None:
        safe_out = assert_safe_coauthor_write_path(out_path)
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def run_interactive_cli(out_path: Path) -> Dict[str, Any]:  # pragma: no cover
    print("=== Sorrel Co-Author UX & Cognitive Workload Survey ===")
    tmpl = build_blank_template()
    tmpl["respondent_pseudonym"] = input("Respondent pseudonym [RATER-01]: ").strip() or "RATER-01"
    exp_raw = input("Years of electrophysiology spike-curation experience: ").strip()
    tmpl["years_ephys_curation_experience"] = float(exp_raw) if exp_raw else None

    for arm in UX_ARMS:
        print(f"\n--- Arm: {arm} ---")
        done = input(f"Did you complete arm '{arm}'? [Y/n]: ").strip().lower()
        if done == "n":
            tmpl["arms"][arm]["completed"] = False
            continue
        sus_vals: List[int] = []
        for item in SUS_ITEMS:
            while True:
                raw = input(f"  {item} (1-5): ").strip()
                if raw.isdigit() and 1 <= int(raw) <= 5:
                    sus_vals.append(int(raw))
                    break
                print("    Enter an integer from 1 to 5.")
        tmpl["arms"][arm]["sus_items_1_to_5"] = sus_vals

        for key, label in NASA_TLX_SUBSCALES:
            while True:
                raw = input(f"  NASA-TLX {label} (0-100): ").strip()
                try:
                    val = float(raw)
                    if 0 <= val <= 100:
                        tmpl["arms"][arm]["nasa_tlx_0_to_100"][key] = val
                        break
                except ValueError:
                    pass
                print("    Enter a number from 0 to 100.")

        for key, label, kind in FRICTION_DOMAINS:
            raw = input(f"  {label}: ").strip()
            if kind == "count":
                tmpl["arms"][arm]["task_friction"][key] = int(raw) if raw.isdigit() else 0
            elif raw:
                tmpl["arms"][arm]["task_friction"][key] = int(raw)

    print("\n--- Qualitative Quotes (press Enter to skip) ---")
    for q in tmpl["qualitative_quotes"]:
        q["quote"] = input(f"  [{q['arm']} / {q['theme']}]: ").strip()

    raw_out = out_path.with_suffix(".raw.json")
    raw_out.write_text(json.dumps(tmpl, indent=2) + "\n", encoding="utf-8")
    return score_ux_survey(tmpl, out_path=out_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SUS + NASA-TLX + task friction UX survey generator and scorer."
    )
    parser.add_argument("--emit-template", type=Path, help="Emit blank JSON & Markdown templates into directory")
    parser.add_argument("--interactive", action="store_true", help="Run interactive terminal questionnaire")
    parser.add_argument("--score", type=Path, help="Score an existing filled UX survey JSON file")
    parser.add_argument("--out", type=Path, help="Output path for scored ux_scores.json")
    args = parser.parse_args(argv)

    if args.emit_template:
        args.emit_template.mkdir(parents=True, exist_ok=True)
        (args.emit_template / "ux_survey_template.json").write_text(
            json.dumps(build_blank_template(), indent=2) + "\n", encoding="utf-8"
        )
        (args.emit_template / "ux_survey_form.md").write_text(
            render_markdown_form(), encoding="utf-8"
        )
        return 0

    if args.interactive:
        if not args.out:
            parser.error("--interactive requires --out <ux_scores.json>")
        run_interactive_cli(args.out)
        return 0

    if args.score:
        if not args.out:
            parser.error("--score requires --out <ux_scores.json>")
        payload = json.loads(args.score.read_text(encoding="utf-8"))
        score_ux_survey(payload, out_path=args.out)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
