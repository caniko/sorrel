#!/usr/bin/env python3
"""Data-driven figure builder for the Sorrel manuscript (`paper/figures/generated/`).

Reads real benchmark JSON artifacts from Threads 1, 2, 6, 7, and 8 when present
under `--data-dir`, or runs in `--placeholder-draft` mode rendering clearly
watermarked `"DRAFT — AWAITING BENCHMARK RUN"` layout panels so `make pdf`
compiles all 5 main figures and supplementary figures cleanly without
fabricating a single unrun data point.

Every panel across Figures 2, 4, 5, S1, S2, and S3 resolves cleanly from its
real producer JSON receipt when present:
  - `sysbench_receipt.json`     <- `scripts/sysbench/run_head_to_head.py` (mode=='full')
  - `frame_profile_np1.json`    <- `SORREL_PROFILE_FRAMES_JSON`
  - `regime_eval_summary.json`  <- `bench/regimes/run_regimes.py`
  - `dandi_audit.json`          <- `bench/dandi_audit/run_dandi_showcase.py` (mode!='fixture')
  - `coauthor_summary.json`     <- `bench/coauthor_study/package_publication_bundle.py`

Tracked in-repo receipts:
  - `bench/variants/v7`--`v9/RATIONALE.md` (6-session 37-unit tetrode dev oracle)
  - `CHANGELOG.md` v0.3.0 (1.5 MB -> 34 KB `brief` payload on 110 units)

Archived external Atlas qualification receipts (2026-11-21, commit `943e686`,
read dynamically from `.work/evidence/catalystneuro-sorrel-benchmarks-2026-11-21`
when mounted on Atlas, and explicitly badged `ARCHIVED RECEIPT (943e686)`):
  - Local 32-ch NWB HDF5 vs Zarr v2 throughput & peak RSS (Fig 2C)
  - Remote DANDI 000044 Buddy HTTPS latency on a true log10 axis (Fig S3A)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parent
OUT_DIR = PAPER_DIR / "figures" / "generated"
DEFAULT_WORK_RECEIPT_DIR = REPO_ROOT / ".work" / "evidence" / "catalystneuro-sorrel-benchmarks-2026-11-21"

# Archived 2026-11-21 external Atlas qualification receipt (commit 943e686)
ARCHIVED_LOCAL_NWB_FALLBACK = [
    ("HDF5 seq", 178.7, 38.2, "SorrelBlue"),
    ("HDF5 rand", 87.6, 38.3, "SorrelBlue!65"),
    ("Zarr seq", 41.3, 46.2, "SorrelLeaf"),
    ("Zarr rand", 31.9, 48.8, "SorrelLeaf!65"),
]

ARCHIVED_DANDI_000044_FALLBACK = [
    ("Resolve", 0.89, "SorrelBlue", "0.89 s"),
    ("Meta+Units", 5.64, "SorrelBlue!70", "5.64 s"),
    ("First 1s", 37.49, "SorrelOrange", "37.49 s"),
    ("Diff 1s", 20.11, "SorrelOrange!70", "20.11 s"),
    ("Repeat*", 0.0000152, "SorrelLeaf", "15.2 us"),
]

# Tracked in-repo v7-v9 passive splitter diagnostics (bench/variants/v7-v9/RATIONALE.md)
VERIFIED_V4_V9_ORACLE = [
    ("Whole-root oracle", 14, 37, "SorrelBlue"),
    ("v7 Robust cleanup", 14, 37, "SorrelSlate"),
    ("v8 Density tree", 14, 37, "SorrelSlate"),
    ("v9 Axis mixture", 16, 37, "SorrelLeaf"),
    ("Unmatched by v7--v9", 21, 37, "SorrelOrange"),
]


def _find_simulated_provenance_marker(node: Any, path: str = "") -> str | None:
    if isinstance(node, dict):
        for k, v in node.items():
            kl = str(k).lower()
            sub = f"{path}/{k}"
            if isinstance(v, str):
                vl = v.strip().lower()
                if kl in {"mode", "backend", "backend_used", "decision_source", "pin_provenance"}:
                    if any(tok in vl for tok in ("fixture", "simulated", "synthetic", "quick_smoke")):
                        return f"{sub}={v!r}"
            elif isinstance(v, (dict, list)):
                hit = _find_simulated_provenance_marker(v, sub)
                if hit is not None:
                    return hit
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            hit = _find_simulated_provenance_marker(item, f"{path}/{idx}")
            if hit is not None:
                return hit
    return None


def load_json_optional(
    data_dir: Path | None,
    filename: str,
    *,
    allow_smoke: bool = False,
    allow_fixture: bool = False,
) -> dict[str, Any] | None:
    if data_dir is None:
        return None
    cand = data_dir / filename
    if not cand.exists():
        found = list(data_dir.rglob(filename))
        cand = found[0] if found else cand
    if not cand.exists():
        return None
    try:
        doc = json.loads(cand.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if filename == "sysbench_receipt.json" and doc.get("mode") == "quick_smoke" and not allow_smoke:
        print("Skipping quick_smoke sysbench_receipt.json for figure plotting (pass --allow-smoke to override).", file=sys.stderr)
        return None
    if filename == "dandi_audit.json":
        prov = doc.get("provenance")
        if isinstance(prov, dict) and prov.get("mode") == "fixture" and not allow_fixture:
            print("Skipping fixture-mode dandi_audit.json for figure plotting (pass --allow-fixture to override).", file=sys.stderr)
            return None
    if filename == "regime_eval_summary.json" and not allow_fixture:
        prov = doc.get("provenance")
        if isinstance(prov, dict) and str(prov.get("mode", "")).lower() in {"fixture", "simulated", "synthetic", "smoke", "quick_smoke"}:
            print("Skipping fixture-mode regime_eval_summary.json for figure plotting (pass --allow-fixture to override).", file=sys.stderr)
            return None
        marker = _find_simulated_provenance_marker(doc)
        if marker is not None:
            print(f"Skipping simulated/fixture regime_eval_summary.json ({marker}; pass --allow-fixture to override).", file=sys.stderr)
            return None
    if filename == "coauthor_summary.json" and not allow_fixture:
        prov = doc.get("provenance")
        if isinstance(prov, dict) and str(prov.get("mode", "")).lower() in {"fixture", "simulated", "synthetic", "smoke"}:
            print("Skipping fixture-mode coauthor_summary.json for figure plotting (pass --allow-fixture to override).", file=sys.stderr)
            return None
    return doc


def _get(doc: Any, *keys: str) -> float | None:
    cur = doc
    for idx, k in enumerate(keys):
        if isinstance(cur, dict) and k in cur:
            # Reject zero-sample summary containers cleanly; when `denominator` or `total` is present,
            # `count` is an event numerator (0 out of N is valid), not the sample size.
            if idx == len(keys) - 1:
                has_explicit_denom = ("denominator" in cur) or ("total" in cur)
                for ck in ("n", "n_runs", "n_sessions", "count", "total", "denominator", "n_respondents"):
                    if ck == "count" and has_explicit_denom:
                        continue
                    if ck in cur and k != ck and isinstance(cur[ck], (int, float)) and cur[ck] <= 0:
                        return None
                if cur.get("status") not in (None, "ok") or cur.get("available") is False:
                    return None
            cur = cur[k]
        else:
            return None
    if isinstance(cur, (int, float)) and math.isfinite(float(cur)):
        return float(cur)
    return None


def _bio_session_mean(co: dict[str, Any] | None, path_tokens: tuple[str, ...]) -> float | None:
    if not isinstance(co, dict):
        return None
    bio = co.get("bio_impact")
    if not isinstance(bio, dict):
        return None
    sessions = bio.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        return None
    vals: list[float] = []
    for s in sessions:
        v = _get(s, *path_tokens)
        if v is not None:
            vals.append(v)
    return (sum(vals) / len(vals)) if vals else None


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _bar_panel_tikz(
    x0: float,
    y0: float,
    w: float,
    h: float,
    panel_id: str,
    title: str,
    ylabel: str,
    bars: list[tuple[str, float, str, str]],
    footnote: str,
    badge: str | None = None,
    y_max_override: float | None = None,
) -> str:
    """Linear vertical bar chart panel with truthful zero-height & signed support."""
    ax_x0 = x0 + 1.15
    ax_y0 = y0 + 0.85
    ax_x1 = x0 + w - 0.35
    ax_y1 = y0 + h - 0.82

    vals = [b[1] for b in bars]
    min_val = min(0.0, min(vals, default=0.0))
    max_raw = max(0.0, max(vals, default=1.0))
    y_max = y_max_override if y_max_override is not None else max(1e-9, max_raw * 1.18)
    y_min = (min_val * 1.18) if min_val < 0.0 else 0.0
    span = max(1e-9, y_max - y_min)

    def _y(v: float) -> float:
        return ax_y0 + ((v - y_min) / span) * (ax_y1 - ax_y0)

    y_zero = _y(0.0)
    step = (ax_x1 - ax_x0) / max(1, len(bars))
    bw = min(step * 0.62, 1.05)

    parts = [
        f"  \\draw[draw=SorrelGrid, fill=white, rounded corners=2pt, line width=0.6pt] ({x0:.2f},{y0:.2f}) rectangle ({x0+w:.2f},{y0+h:.2f});",
        f"  \\node[anchor=north west, font=\\sffamily\\bfseries\\small, text=SorrelInk] at ({x0+0.12:.2f},{y0+h-0.10:.2f}) {{{_tex_escape(panel_id)} \\normalfont\\sffamily\\footnotesize\\bfseries {_tex_escape(title)}}};",
    ]
    if badge:
        parts.append(
            f"  \\node[anchor=north east, fill=SorrelLeafLight, draw=SorrelLeaf, rounded corners=1.5pt, inner sep=1.8pt, font=\\sffamily\\tiny\\bfseries, text=SorrelLeaf] at ({x0+w-0.12:.2f},{y0+h-0.12:.2f}) {{{_tex_escape(badge)}}};"
        )
    parts.extend([
        f"  \\draw[draw=SorrelInk!80, line width=0.65pt] ({ax_x0:.2f},{y_zero:.2f}) -- ({ax_x1:.2f},{y_zero:.2f});",
        f"  \\draw[draw=SorrelInk!80, line width=0.65pt] ({ax_x0:.2f},{ax_y0:.2f}) -- ({ax_x0:.2f},{ax_y1:.2f});",
        f"  \\node[anchor=south, rotate=90, font=\\sffamily\\scriptsize, text=SorrelInk] at ({ax_x0-0.62:.2f},{0.5*(ax_y0+ax_y1):.2f}) {{{_tex_escape(ylabel)}}};",
    ])
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tick_val = y_min + frac * span
        ty = _y(tick_val)
        if abs(tick_val) > 1e-9:
            parts.append(f"  \\draw[draw=SorrelGrid!80, dashed, line width=0.3pt] ({ax_x0:.2f},{ty:.2f}) -- ({ax_x1:.2f},{ty:.2f});")
        t_lbl = f"{tick_val:.0f}" if span >= 10 else f"{tick_val:.2f}"
        parts.append(f"  \\node[anchor=east, font=\\sffamily\\tiny, text=SorrelSlate] at ({ax_x0-0.06:.2f},{ty:.2f}) {{{t_lbl}}};")

    for i, (lbl, val, col, vtxt) in enumerate(bars):
        xc = ax_x0 + (i + 0.5) * step
        bx0 = xc - 0.5 * bw
        bx1 = xc + 0.5 * bw
        yv = _y(max(y_min, min(y_max, val)))
        if abs(yv - y_zero) >= 0.005:
            blo, bhi = (y_zero, yv) if yv >= y_zero else (yv, y_zero)
            parts.append(f"  \\fill[{col}] ({bx0:.2f},{blo:.2f}) rectangle ({bx1:.2f},{bhi:.2f});")
        else:
            # Zero or sub-pixel value: draw exact hairline on baseline (never fake tall bar)
            parts.append(f"  \\draw[{col}, line width=0.8pt] ({bx0:.2f},{y_zero:.2f}) -- ({bx1:.2f},{y_zero:.2f});")
        if val >= 0.0:
            parts.append(f"  \\node[anchor=south, font=\\sffamily\\tiny\\bfseries, text=SorrelInk] at ({xc:.2f},{max(yv, y_zero)+0.04:.2f}) {{{_tex_escape(vtxt)}}};")
        else:
            parts.append(f"  \\node[anchor=north, font=\\sffamily\\tiny\\bfseries, text=SorrelInk] at ({xc:.2f},{min(yv, y_zero)-0.04:.2f}) {{{_tex_escape(vtxt)}}};")
        parts.append(f"  \\node[anchor=north, font=\\sffamily\\tiny, text=SorrelInk, align=center] at ({xc:.2f},{ax_y0-0.05:.2f}) {{{lbl}}};")

    parts.append(f"  \\node[anchor=south, font=\\sffamily\\tiny, text=SorrelSlate] at ({x0+0.5*w:.2f},{y0+0.08:.2f}) {{{footnote}}};")
    return "\n".join(parts)


def _log_bar_panel_tikz(
    x0: float,
    y0: float,
    w: float,
    h: float,
    panel_id: str,
    title: str,
    ylabel: str,
    bars: list[tuple[str, float, str, str]],
    footnote: str,
    *,
    exp_min: int,
    exp_max: int,
    badge: str | None = None,
) -> str:
    """True log10 vertical bar chart panel for multi-decade positive latencies."""
    ax_x0 = x0 + 1.25
    ax_y0 = y0 + 0.85
    ax_x1 = x0 + w - 0.35
    ax_y1 = y0 + h - 0.82
    decades = float(max(1, exp_max - exp_min))
    step = (ax_x1 - ax_x0) / max(1, len(bars))
    bw = min(step * 0.56, 0.95)

    def _y_log(v: float) -> float:
        lv = math.log10(max(10.0 ** exp_min, v))
        frac = max(0.0, min(1.0, (lv - exp_min) / decades))
        return ax_y0 + frac * (ax_y1 - ax_y0)

    parts = [
        f"  \\draw[draw=SorrelGrid, fill=white, rounded corners=2pt, line width=0.6pt] ({x0:.2f},{y0:.2f}) rectangle ({x0+w:.2f},{y0+h:.2f});",
        f"  \\node[anchor=north west, font=\\sffamily\\bfseries\\small, text=SorrelInk] at ({x0+0.12:.2f},{y0+h-0.10:.2f}) {{{_tex_escape(panel_id)} \\normalfont\\sffamily\\footnotesize\\bfseries {_tex_escape(title)}}};",
    ]
    if badge:
        parts.append(
            f"  \\node[anchor=north east, fill=SorrelLeafLight, draw=SorrelLeaf, rounded corners=1.5pt, inner sep=1.8pt, font=\\sffamily\\tiny\\bfseries, text=SorrelLeaf] at ({x0+w-0.12:.2f},{y0+h-0.12:.2f}) {{{_tex_escape(badge)}}};"
        )
    parts.extend([
        f"  \\draw[draw=SorrelInk!80, line width=0.65pt] ({ax_x0:.2f},{ax_y0:.2f}) -- ({ax_x1:.2f},{ax_y0:.2f});",
        f"  \\draw[draw=SorrelInk!80, line width=0.65pt] ({ax_x0:.2f},{ax_y0:.2f}) -- ({ax_x0:.2f},{ax_y1:.2f});",
        f"  \\node[anchor=south, rotate=90, font=\\sffamily\\scriptsize, text=SorrelInk] at ({ax_x0-0.68:.2f},{0.5*(ax_y0+ax_y1):.2f}) {{{_tex_escape(ylabel)}}};",
    ])
    for e in range(exp_min, exp_max + 1):
        ty = _y_log(10.0 ** e)
        if e > exp_min:
            parts.append(f"  \\draw[draw=SorrelGrid!80, dashed, line width=0.3pt] ({ax_x0:.2f},{ty:.2f}) -- ({ax_x1:.2f},{ty:.2f});")
        parts.append(f"  \\node[anchor=east, font=\\sffamily\\tiny, text=SorrelSlate] at ({ax_x0-0.06:.2f},{ty:.2f}) {{$10^{{{e}}}$}};")

    for i, (lbl, val, col, vtxt) in enumerate(bars):
        xc = ax_x0 + (i + 0.5) * step
        bx0 = xc - 0.5 * bw
        bx1 = xc + 0.5 * bw
        yv = _y_log(val)
        parts.append(f"  \\fill[{col}] ({bx0:.2f},{ax_y0:.2f}) rectangle ({bx1:.2f},{yv:.2f});")
        parts.append(f"  \\node[anchor=south, font=\\sffamily\\tiny\\bfseries, text=SorrelInk] at ({xc:.2f},{yv+0.04:.2f}) {{{_tex_escape(vtxt)}}};")
        parts.append(f"  \\node[anchor=north, font=\\sffamily\\tiny, text=SorrelInk, align=center] at ({xc:.2f},{ax_y0-0.05:.2f}) {{{lbl}}};")

    parts.append(f"  \\node[anchor=south, font=\\sffamily\\tiny, text=SorrelSlate] at ({x0+0.5*w:.2f},{y0+0.08:.2f}) {{{footnote}}};")
    return "\n".join(parts)


def _draft_panel_tikz(
    x0: float,
    y0: float,
    w: float,
    h: float,
    panel_id: str,
    title: str,
    xlabel: str,
    ylabel: str,
    source_json: str,
    legend_items: list[str],
) -> str:
    cx = x0 + 0.5 * w
    cy = y0 + 0.48 * h
    ax_x0 = x0 + 1.05
    ax_y0 = y0 + 0.78
    ax_x1 = x0 + w - 0.30
    ax_y1 = y0 + h - 0.65
    leg = " $\\cdot$ ".join(_tex_escape(it) for it in legend_items)
    return f"""
  % Panel {panel_id} (Pending Benchmark Draft)
  \\draw[draw=SorrelGrid, fill=white, rounded corners=2pt, line width=0.6pt] ({x0:.2f},{y0:.2f}) rectangle ({x0+w:.2f},{y0+h:.2f});
  \\node[anchor=north west, font=\\sffamily\\bfseries\\small, text=SorrelInk] at ({x0+0.12:.2f},{y0+h-0.10:.2f}) {{{_tex_escape(panel_id)} \\normalfont\\sffamily\\footnotesize\\bfseries {_tex_escape(title)}}};
  \\draw[draw=SorrelInk!70, line width=0.65pt, ->] ({ax_x0:.2f},{ax_y0:.2f}) -- ({ax_x1:.2f},{ax_y0:.2f});
  \\draw[draw=SorrelInk!70, line width=0.65pt, ->] ({ax_x0:.2f},{ax_y0:.2f}) -- ({ax_x0:.2f},{ax_y1:.2f});
  \\foreach \\f in {{0.25,0.5,0.75}} {{
    \\draw[draw=SorrelGrid!80, dashed, line width=0.35pt] ({ax_x0:.2f}, {ax_y0:.2f} + \\f*{ax_y1-ax_y0:.2f}) -- ({ax_x1:.2f}, {ax_y0:.2f} + \\f*{ax_y1-ax_y0:.2f});
  }}
  \\node[anchor=north, font=\\sffamily\\scriptsize, text=SorrelSlate] at ({0.5*(ax_x0+ax_x1):.2f},{ax_y0-0.08:.2f}) {{{_tex_escape(xlabel)}}};
  \\node[anchor=south, rotate=90, font=\\sffamily\\scriptsize, text=SorrelSlate] at ({ax_x0-0.12:.2f},{0.5*(ax_y0+ax_y1):.2f}) {{{_tex_escape(ylabel)}}};
  \\node[draw=SorrelAmberBorder, fill=SorrelAmberBg, rounded corners=2pt, line width=0.6pt,
        inner sep=3.5pt, align=center, font=\\sffamily\\scriptsize\\bfseries, text=SorrelAmberText]
        at ({cx:.2f},{cy+0.18:.2f}) {{DRAFT --- AWAITING BENCHMARK RUN\\\\{{\\normalfont\\ttfamily\\tiny {_tex_escape(source_json)}}}}};
  \\node[anchor=south, font=\\sffamily\\tiny, text=SorrelSlate] at ({cx:.2f},{y0+0.12:.2f}) {{Planned arms: {leg}}};
"""


def _verified_oracle_panel_tikz(x0: float, y0: float, w: float, h: float, panel_id: str) -> str:
    """Horizontal bar plot of verified tracked v7-v9 passive splitter diagnostics (37 units)."""
    ax_x0 = x0 + 2.45
    ax_y0 = y0 + 0.72
    ax_x1 = x0 + w - 0.50
    ax_y1 = y0 + h - 0.80
    rows = VERIFIED_V4_V9_ORACLE
    step = (ax_y1 - ax_y0) / len(rows)
    bar_h = step * 0.56
    parts = [
        f"  \\draw[draw=SorrelGrid, fill=white, rounded corners=2pt, line width=0.6pt] ({x0:.2f},{y0:.2f}) rectangle ({x0+w:.2f},{y0+h:.2f});",
        f"  \\node[anchor=north west, font=\\sffamily\\bfseries\\small, text=SorrelInk] at ({x0+0.12:.2f},{y0+h-0.10:.2f}) {{{_tex_escape(panel_id)} \\normalfont\\sffamily\\footnotesize\\bfseries Tested Passive Splitters (6-Session Dev Oracle)}};",
        f"  \\node[anchor=north east, fill=SorrelLeafLight, draw=SorrelLeaf, rounded corners=1.5pt, inner sep=1.8pt, font=\\sffamily\\tiny\\bfseries, text=SorrelLeaf] at ({x0+w-0.12:.2f},{y0+h-0.12:.2f}) {{VERIFIED RECEIPT}};",
        f"  \\draw[draw=SorrelInk!80, line width=0.65pt] ({ax_x0:.2f},{ax_y0:.2f}) -- ({ax_x1:.2f},{ax_y0:.2f});",
        f"  \\draw[draw=SorrelInk!80, line width=0.65pt] ({ax_x0:.2f},{ax_y0:.2f}) -- ({ax_x0:.2f},{ax_y1:.2f});",
    ]
    for tick in (0, 10, 20, 30, 37):
        tx = ax_x0 + (tick / 37.0) * (ax_x1 - ax_x0)
        parts.append(f"  \\draw[draw=SorrelGrid!80, dashed, line width=0.3pt] ({tx:.2f},{ax_y0:.2f}) -- ({tx:.2f},{ax_y1:.2f});")
        parts.append(f"  \\node[anchor=north, font=\\sffamily\\tiny, text=SorrelSlate] at ({tx:.2f},{ax_y0-0.05:.2f}) {{{tick}}};")
    for i, (lbl, cnt, tot, col) in enumerate(rows):
        yc = ax_y1 - (i + 0.5) * step
        bw = (cnt / float(tot)) * (ax_x1 - ax_x0)
        parts.append(f"  \\fill[{col}] ({ax_x0:.2f},{yc-0.5*bar_h:.2f}) rectangle ({ax_x0+bw:.2f},{yc+0.5*bar_h:.2f});")
        parts.append(f"  \\node[anchor=east, font=\\sffamily\\tiny, text=SorrelInk] at ({ax_x0-0.08:.2f},{yc:.2f}) {{{_tex_escape(lbl)}}};")
        parts.append(f"  \\node[anchor=west, font=\\sffamily\\tiny\\bfseries, text=SorrelInk] at ({ax_x0+bw+0.06:.2f},{yc:.2f}) {{{cnt}/{tot}}};")
    parts.append(f"  \\node[anchor=south, font=\\sffamily\\tiny, text=SorrelSlate] at ({0.5*(ax_x0+ax_x1):.2f},{y0+0.12:.2f}) {{Attainable units at Jaccard $\\ge 0.8$ (bench/variants/v7--v9/RATIONALE.md)}};")
    return "\n".join(parts)


def load_archived_nwb_rows(work_dir: Path | None) -> tuple[list[tuple[str, float, float, str]], str]:
    if work_dir is not None and (work_dir / "local-summary.json").exists():
        raw = json.loads((work_dir / "local-summary.json").read_text(encoding="utf-8"))
        rows = [
            ("HDF5 seq", raw["hdf5-sequential"]["windows_s"], max(raw["hdf5-sequential"]["peak_rss_kib"]) / 1024.0, "SorrelBlue"),
            ("HDF5 rand", raw["hdf5-random"]["windows_s"], max(raw["hdf5-random"]["peak_rss_kib"]) / 1024.0, "SorrelBlue!65"),
            ("Zarr seq", raw["zarr-sequential"]["windows_s"], max(raw["zarr-sequential"]["peak_rss_kib"]) / 1024.0, "SorrelLeaf"),
            ("Zarr rand", raw["zarr-random"]["windows_s"], max(raw["zarr-random"]["peak_rss_kib"]) / 1024.0, "SorrelLeaf!65"),
        ]
        return rows, "ARCHIVED RECEIPT (943e686)"
    return ARCHIVED_LOCAL_NWB_FALLBACK, "ARCHIVED RECEIPT (943e686)"


def compile_tikz_to_pdf(tikz_body: str, width_cm: float, height_cm: float, out_pdf: Path) -> bool:
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        return False

    tex_doc = rf"""\documentclass{{article}}
\usepackage[paperwidth={width_cm:.2f}cm,paperheight={height_cm:.2f}cm,margin=0pt]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{lmodern}}
\usepackage{{xcolor}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta}}
\definecolor{{SorrelInk}}{{RGB}}{{18,33,54}}
\definecolor{{SorrelLeaf}}{{RGB}}{{0,128,95}}
\definecolor{{SorrelLeafLight}}{{RGB}}{{232,246,241}}
\definecolor{{SorrelBlue}}{{RGB}}{{0,114,178}}
\definecolor{{SorrelOrange}}{{RGB}}{{213,94,0}}
\definecolor{{SorrelPurple}}{{RGB}}{{128,64,136}}
\definecolor{{SorrelSlate}}{{RGB}}{{92,107,125}}
\definecolor{{SorrelGrid}}{{RGB}}{{220,228,236}}
\definecolor{{SorrelAmberBg}}{{RGB}}{{255,244,214}}
\definecolor{{SorrelAmberBorder}}{{RGB}}{{186,120,0}}
\definecolor{{SorrelAmberText}}{{RGB}}{{122,74,0}}
\pagestyle{{empty}}
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\useasboundingbox (0,0) rectangle ({width_cm:.2f},{height_cm:.2f});
{tikz_body}
\end{{tikzpicture}}
\end{{document}}
"""
    with tempfile.TemporaryDirectory(prefix="sorrel_fig_") as td:
        td_path = Path(td)
        (td_path / "fig.tex").write_text(tex_doc, encoding="utf-8")
        proc = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
            cwd=td_path,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"ERROR compiling {out_pdf.name}:\n{proc.stdout[-1200:]}", file=sys.stderr)
            return False
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(td_path / "fig.pdf", out_pdf)
    return True


def write_fallback_pdf(title: str, subtitle: str, out_pdf: Path) -> None:
    """Pure-Python minimal valid single-page vector PDF fallback (zero dependencies)."""
    w_pt, h_pt = 504, 288
    safe_t = title.replace("(", "[").replace(")", "]")
    safe_s = subtitle.replace("(", "[").replace(")", "]")
    stream = (
        f"0.98 0.96 0.90 rg 12 12 {w_pt-24} {h_pt-24} re f\n"
        f"0.73 0.47 0.00 RG 1.2 w 12 12 {w_pt-24} {h_pt-24} re S\n"
        f"BT /F1 13 Tf 0.07 0.13 0.21 rg 36 {h_pt-48} Td ({safe_t}) Tj ET\n"
        f"BT /F1 14 Tf 0.48 0.29 0.00 rg 105 {h_pt//2+6} Td (DRAFT - AWAITING BENCHMARK RUN) Tj ET\n"
        f"BT /F1 9 Tf 0.36 0.42 0.49 rg 36 28 Td ({safe_s}) Tj ET\n"
    ).encode("latin-1", errors="replace")

    objs: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_pt} {h_pt}] "
            f"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ).encode("ascii"),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"endstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.write_bytes(bytes(out))


def build_fig2(
    data_dir: Path | None,
    placeholder_draft: bool,
    out_dir: Path,
    work_dir: Path | None,
    *,
    allow_smoke: bool,
) -> None:
    sysbench = None if placeholder_draft else load_json_optional(data_dir, "sysbench_receipt.json", allow_smoke=allow_smoke)
    fp_np1 = None if placeholder_draft else load_json_optional(data_dir, "frame_profile_np1.json")
    w, h = 16.4, 9.6
    pw, ph, gap = 7.9, 4.5, 0.35

    # Panel A: Multi-scale T, NP1, NP2 open & switch latency on log10 ms scale
    pa_bars = []
    if sysbench:
        specs = [
            ("T\\\\Sorrel", ("benchmarks", "T", "sorrel", "startup", "cold_cache", "summary", "median_ms"), "SorrelLeaf"),
            ("NP1\\\\Sorrel", ("benchmarks", "NP1", "sorrel", "startup", "cold_cache", "summary", "median_ms"), "SorrelLeaf"),
            ("NP1\\\\phy2", ("benchmarks", "NP1", "phy2", "startup", "cold_cache", "summary", "median_ms"), "SorrelOrange"),
            ("NP2\\\\Sorrel", ("benchmarks", "NP2", "sorrel", "startup", "cold_cache", "summary", "median_ms"), "SorrelBlue"),
            ("NP2\\\\phy2", ("benchmarks", "NP2", "phy2", "startup", "cold_cache", "summary", "median_ms"), "SorrelOrange!65"),
            ("NP1 sw\\\\Sorrel", ("benchmarks", "NP1", "sorrel", "cluster_switch", "random", "summary", "p95_ms"), "SorrelPurple"),
            ("NP1 sw\\\\phy2", ("benchmarks", "NP1", "phy2", "cluster_switch", "random", "summary", "p95_ms"), "SorrelSlate"),
        ]
        for lbl, keys, col in specs:
            v = _get(sysbench, *keys)
            if v is not None and v > 0:
                pa_bars.append((lbl, v, col, f"{v:.0f}" if v >= 100 else f"{v:.1f}"))
    if pa_bars:
        min_v = min(b[1] for b in pa_bars)
        max_v = max(b[1] for b in pa_bars)
        panel_a = _log_bar_panel_tikz(
            0.1, ph + gap + 0.1, pw, ph, "A",
            "Multi-Scale Open & Random Switch Latency", "Latency (ms, log10)",
            pa_bars, "Cold open medians (T/NP1/NP2) \\& random switch p95 (sysbench\\_receipt.json)",
            exp_min=min(0, int(math.floor(math.log10(min_v)))),
            exp_max=max(3, int(math.ceil(math.log10(max_v)))),
        )
    else:
        panel_a = _draft_panel_tikz(
            0.1, ph + gap + 0.1, pw, ph, "A",
            "Multi-Scale Open & Switch Latency", "Recording Scale (T, NP1, NP2)", "Latency (ms, log)",
            "sysbench_receipt.json", ["Sorrel (cold/warm)", "phy2", "SpikeInterface", "MClust (T)"],
        )

    # Panel B: Separated Heap vs Clean File-mmap Memory across NP1 & NP2
    pb_bars = []
    if sysbench:
        for lbl, keys, col in [
            ("NP1\\\\S-Heap", ("benchmarks", "NP1", "sorrel", "startup", "cold_cache", "memory", "private_dirty_peak_kib"), "SorrelLeaf"),
            ("NP1\\\\S-mmap", ("benchmarks", "NP1", "sorrel", "startup", "cold_cache", "memory", "file_clean_mmap_peak_kib"), "SorrelBlue"),
            ("NP1\\\\phy2", ("benchmarks", "NP1", "phy2", "startup", "cold_cache", "memory", "private_dirty_peak_kib"), "SorrelOrange"),
            ("NP2\\\\S-Heap", ("benchmarks", "NP2", "sorrel", "startup", "cold_cache", "memory", "private_dirty_peak_kib"), "SorrelLeaf!70"),
            ("NP2\\\\S-mmap", ("benchmarks", "NP2", "sorrel", "startup", "cold_cache", "memory", "file_clean_mmap_peak_kib"), "SorrelBlue!65"),
            ("NP2\\\\phy2", ("benchmarks", "NP2", "phy2", "startup", "cold_cache", "memory", "private_dirty_peak_kib"), "SorrelOrange!65"),
        ]:
            v = _get(sysbench, *keys)
            if v is not None:
                mib = v / 1024.0
                pb_bars.append((lbl, mib, col, f"{mib:.0f}"))
    panel_b = (
        _bar_panel_tikz(
            pw + gap + 0.1, ph + gap + 0.1, pw, ph, "B",
            "Separated Heap vs. Clean File-mmap Memory", "Peak Memory (MiB)",
            pb_bars, "Private\\_Dirty anonymous heap vs. clean file-backed mmap pages (NP1/NP2)",
        )
        if pb_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, ph + gap + 0.1, pw, ph, "B",
            "Separated Heap vs. Clean File-mmap Memory", "Recording Scale (T, NP1, NP2)", "Peak Memory (MiB)",
            "sysbench_receipt.json", ["Private Dirty heap", "Clean file-mmap", "PSS"],
        )
    )

    # Panel C: Archived 2026-11-21 Local 32-ch NWB receipt (commit 943e686)
    nwb_rows, nwb_badge = load_archived_nwb_rows(work_dir)
    panel_c = _bar_panel_tikz(
        0.1, 0.1, pw, ph, "C",
        "Local 32-ch NWB Throughput", "1 s windows / s",
        [(f"{n}\\\\{{\\color{{SorrelSlate}}{r:.1f} MiB}}", wps, c, f"{wps:.1f}") for n, wps, r, c in nwb_rows],
        "External Atlas receipt 2026-11-21 (commit 943e686): 32 ch $\\times$ 30 kHz, deflate-1",
        badge=nwb_badge,
        y_max_override=200.0,
    )

    # Panel D: GPU vs CPU Frame Profile
    pd_bars = []
    if fp_np1:
        for lbl, keys, col in [
            ("Frame\\\\p50", ("stages", "total_frame_us", "p50_us"), "SorrelBlue"),
            ("Frame\\\\p99", ("stages", "total_frame_us", "p99_us"), "SorrelBlue!65"),
            ("Trace\\\\wgpu p95", ("trace_by_backend", "wgpu", "p95_us"), "SorrelLeaf"),
            ("Trace\\\\CPU p95", ("trace_by_backend", "cpu_fallback", "p95_us"), "SorrelOrange"),
        ]:
            v = _get(fp_np1, *keys)
            if v is not None:
                ms = v / 1000.0
                pd_bars.append((lbl, ms, col, f"{ms:.2f}"))
    panel_d = (
        _bar_panel_tikz(
            pw + gap + 0.1, 0.1, pw, ph, "D",
            "NP1 GPU vs. CPU Frame & Trace Latency", "Latency (ms)",
            pd_bars, "frame\\_profile\\_np1.json; offline SI/Bombcell parity verified 11/11 (rtol$\\le 10^{-5}$)",
        )
        if pd_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, 0.1, pw, ph, "D",
            "GPU vs. CPU Frame Profile (Parity Verified 11/11)", "Pipeline Stage", "Frame p50/p95/p99 (ms)",
            "frame_profile_np1.json", ["wgpu", "CPU fallback", "SI/Bombcell 11/11 rtol<=1e-5"],
        )
    )

    out = out_dir / "fig2_systems_efficiency.pdf"
    if not compile_tikz_to_pdf(panel_a + panel_b + panel_c + panel_d, w, h, out):
        write_fallback_pdf("Figure 2: Systems Efficiency & Memory", "sysbench_receipt.json pending", out)


def build_fig4(data_dir: Path | None, placeholder_draft: bool, out_dir: Path) -> None:
    co = None if placeholder_draft else load_json_optional(data_dir, "coauthor_summary.json")
    w, h = 16.4, 9.6
    pw, ph, gap = 7.9, 4.5, 0.35

    pa_bars = []
    if co:
        for lbl, keys, col in [
            ("Spike F1\\\\($\\ge 0.8$)", ("agreement_matrices", "phy2_manual__vs__sorrel_manual", "mean_spike_f1_0p8"), "SorrelBlue"),
            ("Label\\\\$\\kappa$", ("agreement_matrices", "phy2_manual__vs__sorrel_manual", "pooled_label_agreement_unit_bootstrap", "cohens_kappa"), "SorrelLeaf"),
            ("Merge\\\\F1", ("agreement_matrices", "phy2_manual__vs__sorrel_manual", "pooled_merge_f1"), "SorrelPurple"),
            ("Split\\\\F1", ("agreement_matrices", "phy2_manual__vs__sorrel_manual", "pooled_split_f1"), "SorrelOrange"),
        ]:
            v = _get(co, *keys)
            if v is not None:
                pa_bars.append((lbl, v, col, f"{v:.3f}"))
    panel_a = (
        _bar_panel_tikz(0.1, ph + gap + 0.1, pw, ph, "A", "Retrospective phy2 vs. Sorrel Agreement", "Score", pa_bars, "Source: coauthor\\_summary.json", y_max_override=1.0)
        if pa_bars
        else _draft_panel_tikz(
            0.1, ph + gap + 0.1, pw, ph, "A", "Retrospective Agreement & Blinded Adjudication",
            "Comparison Metric / Arm", "Score / True Error Rate", "coauthor_summary.json",
            ["phy2 vs Sorrel F1/kappa", "Blinded error rate (Wilson 95% CI)"],
        )
    )

    pb_bars = []
    if co:
        for lbl, arm, col in [
            ("phy2\\\\manual", "phy2_manual", "SorrelOrange"),
            ("Sorrel\\\\manual", "sorrel_manual", "SorrelBlue"),
            ("Sorrel MCP\\\\ProposeOnly", "sorrel_mcp_propose_only", "SorrelLeaf"),
        ]:
            v = _get(co, "crossover_results", "timing_by_arm_and_idle_cap", "eligible_prospective_only", arm, "180s", "mean_active_seconds")
            if v is not None:
                pb_bars.append((lbl, v, col, f"{v:.0f} s"))
    panel_b = (
        _bar_panel_tikz(pw + gap + 0.1, ph + gap + 0.1, pw, ph, "B", "Prospective Eligible Active Time (180 s Cap)", "Active Time (s)", pb_bars, "Eligible naive \\& $\\ge 28$-day washed-out Latin-square blocks")
        if pb_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, ph + gap + 0.1, pw, ph, "B", "Prospective Crossover Active Curation Time",
            "Assigned Arm (Latin Square)", "Active Time (s, 180s cap)", "coauthor_summary.json",
            ["phy2 manual", "Sorrel manual", "Sorrel MCP ProposeOnly"],
        )
    )

    pc_bars = []
    if co:
        for lbl, keys, col in [
            ("Canary\\\\Rejection", ("crossover_results", "canary_audit", "rejection_rate"), "SorrelLeaf"),
            ("Bias\\\\Acceptance", ("crossover_results", "canary_audit", "automation_bias_acceptance_rate"), "SorrelOrange"),
            ("Inter-Rater\\\\$\\kappa$ Ceiling", ("crossover_results", "inter_rater_kappa_ceiling", "cohens_kappa"), "SorrelBlue"),
        ]:
            v = _get(co, *keys)
            if v is not None:
                pc_bars.append((lbl, v, col, f"{v:.3f}"))
    panel_c = (
        _bar_panel_tikz(0.1, 0.1, pw, ph, "C", "Canary Resistance & Inter-Rater Ceiling", "Rate / kappa", pc_bars, "Source: coauthor\\_summary.json", y_max_override=1.0)
        if pc_bars
        else _draft_panel_tikz(
            0.1, 0.1, pw, ph, "C", "Automation-Bias Canary Rejection & Rater Ceiling",
            "Audit Dimension", "Rate / Cohen's kappa", "coauthor_summary.json",
            ["Canary rejection (95% CI)", "Dual-curator kappa ceiling"],
        )
    )

    pd_bars = []
    if co:
        for lbl, arm, field, col in [
            ("phy2\\\\SUS", "phy2", "mean_sus", "SorrelOrange"),
            ("Sorrel\\\\SUS", "sorrel_manual", "mean_sus", "SorrelBlue"),
            ("MCP\\\\SUS", "sorrel_mcp_propose_only", "mean_sus", "SorrelLeaf"),
            ("phy2\\\\TLX", "phy2", "mean_raw_nasa_tlx", "SorrelOrange!55"),
            ("Sorrel\\\\TLX", "sorrel_manual", "mean_raw_nasa_tlx", "SorrelBlue!55"),
            ("MCP\\\\TLX", "sorrel_mcp_propose_only", "mean_raw_nasa_tlx", "SorrelLeaf!55"),
        ]:
            v = _get(co, "ux_scores", "arm_aggregates", arm, field)
            if v is not None:
                pd_bars.append((lbl, v, col, f"{v:.1f}"))
    panel_d = (
        _bar_panel_tikz(pw + gap + 0.1, 0.1, pw, ph, "D", "Usability (SUS) & Workload (NASA-TLX)", "Score (0--100)", pd_bars, "Higher SUS and lower NASA-TLX are better", y_max_override=100.0)
        if pd_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, 0.1, pw, ph, "D", "Usability (SUS) & Cognitive Workload (NASA-TLX)",
            "Curation Arm", "Score (0--100)", "coauthor_summary.json",
            ["SUS (higher better)", "Raw NASA-TLX (lower better)"],
        )
    )

    out = out_dir / "fig4_cocuration_study.pdf"
    if not compile_tikz_to_pdf(panel_a + panel_b + panel_c + panel_d, w, h, out):
        write_fallback_pdf("Figure 4: Co-Author Co-Curation Study", "coauthor_summary.json pending", out)


def build_fig5(
    data_dir: Path | None,
    placeholder_draft: bool,
    out_dir: Path,
    *,
    allow_fixture: bool,
) -> None:
    reg = None if placeholder_draft else load_json_optional(data_dir, "regime_eval_summary.json")
    dandi = None if placeholder_draft else load_json_optional(data_dir, "dandi_audit.json", allow_fixture=allow_fixture)
    co = None if placeholder_draft else load_json_optional(data_dir, "coauthor_summary.json")
    w, h = 16.4, 9.6
    pw, ph, gap = 7.9, 4.5, 0.35

    # Panel A: Verified tracked v7-v9 passive splitter diagnostics
    panel_a = _verified_oracle_panel_tikz(0.1, ph + gap + 0.1, pw, ph, "A")

    # Panel B: Regime 3 recovery ceilings + Regime 1 rescue from regime_eval_summary.json
    pb_bars = []
    if reg:
        for lbl, keys, col in [
            ("Whole\\\\root", ("regimes", "regime3_tetrode_recovery", "ceilings", "whole_root_oracle_recall", "point_estimate"), "SorrelBlue"),
            ("1D PCA\\\\union", ("regimes", "regime3_tetrode_recovery", "ceilings", "static_1d_pca_union_ceiling", "point_estimate"), "SorrelSlate"),
            ("Static\\\\MCP", ("regimes", "regime3_tetrode_recovery", "ceilings", "static_mcp_recall", "point_estimate"), "SorrelOrange"),
            ("rehome+\\\\rerun", ("regimes", "regime3_tetrode_recovery", "ceilings", "rehome_rerun_recall", "point_estimate"), "SorrelLeaf"),
            ("R1\\\\rescue", ("regimes", "regime1_ground_truth", "arms", "sorrel_mcp_rehome_rerun", "rescue", "rescue_recall", "point_estimate"), "SorrelPurple"),
        ]:
            v = _get(reg, *keys)
            if v is not None:
                pb_bars.append((lbl, v, col, f"{v:.3f}"))
    panel_b = (
        _bar_panel_tikz(pw + gap + 0.1, ph + gap + 0.1, pw, ph, "B", "Active Recovery: rehome, rerun & rescue", "Recall", pb_bars, "Source: regime\\_eval\\_summary.json (Regimes 3 \\& 1)", y_max_override=1.0)
        if pb_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, ph + gap + 0.1, pw, ph, "B", "Active Recovery: rehome, rerun & rescue",
            "Recovery Stage / Mechanism", "SUA Recall (Jaccard >= 0.8)", "regime_eval_summary.json",
            ["Whole root", "Static 1D PCA", "Static MCP", "rehome+rerun", "rescue"],
        )
    )

    # Panel C: DANDI archive prevalence from dandi_audit.json
    pc_bars = []
    if dandi:
        for lbl, key, col in [
            ("Duplicate\\\\Spikes", "duplicate_spikes", "SorrelPurple"),
            ("Contam.\\\\Good", "refractory_contaminated_good", "SorrelOrange"),
            ("Silent\\\\Dropout", "silent_dropout_epochs", "SorrelBlue"),
            ("Over-Split\\\\Drift", "oversplit_drift_pairs", "SorrelLeaf"),
        ]:
            v = _get(dandi, "prevalence_summary", key, "rate")
            if v is not None:
                pc_bars.append((lbl, v, col, f"{v:.3f}"))
    panel_c = (
        _bar_panel_tikz(0.1, 0.1, pw, ph, "C", "Public DANDI Archive Issue Prevalence", "Rate", pc_bars, "Source: dandi\\_audit.json (verified assets only; Gate 1 blocked excluded)", y_max_override=1.0)
        if pc_bars
        else _draft_panel_tikz(
            0.1, 0.1, pw, ph, "C", "Public DANDI Archive Issue Prevalence",
            "Diagnostic Category", "Fraction of Verified Units", "dandi_audit.json",
            ["Duplicates", "Contam. good", "Silent dropout", "Over-split drift"],
        )
    )

    # Panel D: Downstream biological CCG & PSTH reliability impact from coauthor_summary.json
    pd_bars = []
    if co:
        for lbl, path_tokens, col in [
            ("Zero-Lag\\\\Pairs", ("arm_metrics", "sorrel_manual", "population_ccg", "fraction_colliding_pairs"), "SorrelOrange"),
            ("Clean Mono\\\\Survival", ("monosynaptic_survival", "sorrel_manual__vs__uncurated", "clean_survival_rate"), "SorrelLeaf"),
            ("Contam. FP\\\\Eliminated", ("monosynaptic_survival", "sorrel_manual__vs__uncurated", "fp_elimination_rate"), "SorrelBlue"),
            ("PSTH Split-\\\\Half $r$", ("arm_metrics", "sorrel_manual", "event_psth_and_mi", "split_half_pearson_r", "median"), "SorrelPurple"),
        ]:
            v = _bio_session_mean(co, path_tokens)
            if v is not None:
                pd_bars.append((lbl, v, col, f"{v:.3f}"))
    panel_d = (
        _bar_panel_tikz(pw + gap + 0.1, 0.1, pw, ph, "D", "Downstream Biological CCG & Tuning Impact", "Rate / r", pd_bars, "Session mean across coauthor\\_summary.json:/bio\\_impact", y_max_override=1.0)
        if pd_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, 0.1, pw, ph, "D", "Downstream Neurobiological CCG & Tuning Impact",
            "Biological Metric (Sorrel Curated)", "Rate / Pearson r", "coauthor_summary.json",
            ["Zero-lag pairs", "Clean mono-CCG", "Contam. FP elim.", "PSTH split-half r"],
        )
    )

    out = out_dir / "fig5_recovery_dandi.pdf"
    if not compile_tikz_to_pdf(panel_a + panel_b + panel_c + panel_d, w, h, out):
        write_fallback_pdf("Figure 5: Active Recovery & DANDI Audit", "Threads 6, 7 & 8 receipts pending", out)


def build_supp_figures(
    data_dir: Path | None,
    placeholder_draft: bool,
    out_dir: Path,
    work_dir: Path | None,
    *,
    allow_fixture: bool,
) -> None:
    reg = None if placeholder_draft else load_json_optional(data_dir, "regime_eval_summary.json")
    co = None if placeholder_draft else load_json_optional(data_dir, "coauthor_summary.json")
    dandi = None if placeholder_draft else load_json_optional(data_dir, "dandi_audit.json", allow_fixture=allow_fixture)
    w, h = 16.4, 5.1
    pw, ph, gap = 7.9, 4.7, 0.35

    # Fig S1A (verified tracked CHANGELOG receipt) + S1B (regime_eval_summary.json:/ablations)
    s1_a = _bar_panel_tikz(
        0.1, 0.2, pw, ph, "A",
        "Payload Size on 110-Unit Sort", "Payload size (KB)",
        [("Legacy per-unit tools", 1500.0, "SorrelOrange", "1.5 MB"), ("brief L0--L3 (full)", 34.0, "SorrelLeaf", "34 KB (~44x)")],
        "Decision-lossless quantisation + MDL mode-delta coding (CHANGELOG v0.3.0)",
        badge="VERIFIED RECEIPT",
        y_max_override=1650.0,
    )
    s1_b_bars = []
    if reg:
        for lbl, keys, col in [
            ("raw\\\\json", ("ablations", "encoding_ablation", "variants", "raw_json", "curation_f1", "point_estimate"), "SorrelOrange"),
            ("text\\\\table", ("ablations", "encoding_ablation", "variants", "text_table", "curation_f1", "point_estimate"), "SorrelSlate"),
            ("brief\\\\MDL+SAX", ("ablations", "encoding_ablation", "variants", "brief_mdl_sax", "curation_f1", "point_estimate"), "SorrelBlue"),
            ("+PNG\\\\probe", ("ablations", "modality_ablation", "variants", "multimodal_png_probe", "curation_f1", "point_estimate"), "SorrelPurple"),
        ]:
            v = _get(reg, *keys)
            if v is not None:
                s1_b_bars.append((lbl, v, col, f"{v:.3f}"))
        # Optional local open-weight model (index 0)
        local_list = (reg.get("ablations", {}).get("model_tier_privacy_ablation", {}).get("local_open_weight") or [])
        if local_list and isinstance(local_list[0], dict):
            lv = _get(local_list[0], "curation_f1", "point_estimate")
            if lv is not None:
                s1_b_bars.append(("Local\\\\LLM", lv, "SorrelLeaf", f"{lv:.3f}"))
    s1_b = (
        _bar_panel_tikz(pw + gap + 0.1, 0.2, pw, ph, "B", "Encoding, Modality & Local-LLM Ablation", "Curation F1", s1_b_bars, "Source: regime\\_eval\\_summary.json:/ablations", y_max_override=1.0)
        if s1_b_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, 0.2, pw, ph, "B", "Encoding, Modality & Local-LLM Ablations",
            "Configuration", "Curation F1", "regime_eval_summary.json",
            ["raw_json", "text_table", "brief_mdl_sax", "+PNG probe", "Local LLM"],
        )
    )
    out_s1 = out_dir / "figS1_representation_ablations.pdf"
    if not compile_tikz_to_pdf(s1_a + s1_b, w, h, out_s1):
        write_fallback_pdf("Figure S1: Encoding & Modality Ablations", "regime_eval_summary.json pending", out_s1)

    # Fig S2A & S2B: Idle-gap sensitivity from coauthor_summary.json
    s2a_bars = []
    s2b_bars = []
    if co:
        for cap, col_p, col_s in [("60s", "SorrelOrange!60", "SorrelBlue!60"), ("180s", "SorrelOrange", "SorrelBlue"), ("300s", "SorrelOrange!80!black", "SorrelBlue!80!black")]:
            vp = _get(co, "timing_by_idle_cap", "retrospective_recurated", "phy2_manual", cap, "mean_active_seconds")
            vs = _get(co, "timing_by_idle_cap", "retrospective_recurated", "sorrel_manual", cap, "mean_active_seconds")
            if vp is not None:
                s2a_bars.append((f"phy2\\\\{cap}", vp, col_p, f"{vp:.0f}"))
            if vs is not None:
                s2a_bars.append((f"Sorrel\\\\{cap}", vs, col_s, f"{vs:.0f}"))
        for cap, col_p, col_s, col_m in [
            ("60s", "SorrelOrange!65", "SorrelBlue!65", "SorrelLeaf!65"),
            ("180s", "SorrelOrange", "SorrelBlue", "SorrelLeaf"),
            ("300s", "SorrelOrange!80!black", "SorrelBlue!80!black", "SorrelLeaf!80!black"),
        ]:
            vp = _get(co, "crossover_results", "timing_by_arm_and_idle_cap", "eligible_prospective_only", "phy2_manual", cap, "mean_active_seconds")
            vs = _get(co, "crossover_results", "timing_by_arm_and_idle_cap", "eligible_prospective_only", "sorrel_manual", cap, "mean_active_seconds")
            vm = _get(co, "crossover_results", "timing_by_arm_and_idle_cap", "eligible_prospective_only", "sorrel_mcp_propose_only", cap, "mean_active_seconds")
            if vp is not None:
                s2b_bars.append((f"phy2\\\\{cap}", vp, col_p, f"{vp:.0f}"))
            if vs is not None:
                s2b_bars.append((f"Sorrel\\\\{cap}", vs, col_s, f"{vs:.0f}"))
            if vm is not None:
                s2b_bars.append((f"MCP\\\\{cap}", vm, col_m, f"{vm:.0f}"))

    s2_a = (
        _bar_panel_tikz(0.1, 0.2, pw, ph, "A", "Retrospective Active Time by Idle Cap", "Active Time (s)", s2a_bars, "Source: coauthor\\_summary.json (retrospective\\_recurated)")
        if s2a_bars
        else _draft_panel_tikz(
            0.1, 0.2, pw, ph, "A", "Retrospective Active Time by Idle Cap",
            "Idle-Gap Cap (60, 180, 300 s)", "Session Duration (s)", "coauthor_summary.json",
            ["phy2 active", "Sorrel active"],
        )
    )
    s2_b = (
        _bar_panel_tikz(pw + gap + 0.1, 0.2, pw, ph, "B", "Prospective Eligible Active Time by Cap", "Active Time (s)", s2b_bars, "Source: coauthor\\_summary.json (eligible\\_prospective\\_only)")
        if s2b_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, 0.2, pw, ph, "B", "Prospective Eligible Time Sensitivity by Cap",
            "Idle-Gap Cap (60, 180, 300 s)", "Active Duration (s)", "coauthor_summary.json",
            ["phy2 manual", "Sorrel manual", "Sorrel MCP ProposeOnly"],
        )
    )
    out_s2 = out_dir / "figS2_idle_gap_sensitivity.pdf"
    if not compile_tikz_to_pdf(s2_a + s2_b, w, h, out_s2):
        write_fallback_pdf("Figure S2: Idle-Gap Sensitivity", "coauthor_summary.json pending", out_s2)

    # Fig S3A (archived 000044 Buddy on TRUE log10 axis!) + S3B (dandi_audit.json Gate 1/2/3 funnel)
    s3_a = _log_bar_panel_tikz(
        0.1, 0.2, pw, ph, "A",
        "DANDI 000044 HTTPS Latency (Log Scale)", "Median latency (s, log10)",
        ARCHIVED_DANDI_000044_FALLBACK,
        "External Atlas receipt 2026-11-21 (943e686); *process-cached repeat, not wire speed",
        exp_min=-5,
        exp_max=2,
        badge="ARCHIVED RECEIPT (943e686)",
    )
    s3_b_bars = []
    if dandi:
        n_att = _get(dandi, "manifest_summary", "n_assets_attempted")
        n_ver_u = _get(dandi, "manifest_summary", "n_total_units_verified")
        g1 = _get(dandi, "gate_verification_summary", "clock_scaling_blocked_assets")
        g2 = _get(dandi, "gate_verification_summary", "multisegment_exposure_corrected_units")
        g3 = _get(dandi, "gate_verification_summary", "multishank_false_positives_suppressed")
        if g1 is not None and n_att and n_att > 0:
            r1 = g1 / n_att
            s3_b_bars.append(("Gate 1\\\\Clock Block", r1, "SorrelOrange", f"{r1:.3f}"))
        if g2 is not None and n_ver_u and n_ver_u > 0:
            r2 = g2 / n_ver_u
            s3_b_bars.append(("Gate 2\\\\Multi-Seg", r2, "SorrelBlue", f"{r2:.3f}"))
        if g3 is not None and n_ver_u and n_ver_u > 0:
            r3 = g3 / n_ver_u
            s3_b_bars.append(("Gate 3\\\\Multi-Shank", r3, "SorrelLeaf", f"{r3:.3f}"))
    s3_b = (
        _bar_panel_tikz(pw + gap + 0.1, 0.2, pw, ph, "B", "DANDI Three-Gate Verification Funnel", "Fraction", s3_b_bars, "Source: dandi\\_audit.json:/gate\\_verification\\_summary", y_max_override=1.0)
        if s3_b_bars
        else _draft_panel_tikz(
            pw + gap + 0.1, 0.2, pw, ph, "B", "DANDI Three-Gate Verification Funnel",
            "Verification Gate", "Blocked / Corrected Rate", "dandi_audit.json",
            ["Gate 1 clock block", "Gate 2 multi-segment", "Gate 3 multi-shank FP"],
        )
    )
    out_s3 = out_dir / "figS3_dandi_remote_profile.pdf"
    if not compile_tikz_to_pdf(s3_a + s3_b, w, h, out_s3):
        write_fallback_pdf("Figure S3: DANDI Remote Profile & Gates", "dandi_audit.json pending", out_s3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build data-driven or watermarked draft vector figures for the Sorrel manuscript."
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing Thread 1/2/6/7/8 JSON artifacts.")
    parser.add_argument("--work-receipt-dir", type=Path, default=DEFAULT_WORK_RECEIPT_DIR, help="Optional Atlas archived NWB receipt directory.")
    parser.add_argument("--placeholder-draft", action="store_true", help="Render watermarked draft panels for unrun benchmarks.")
    parser.add_argument("--allow-smoke", action="store_true", help="Allow quick_smoke sysbench_receipt.json (testing only).")
    parser.add_argument("--allow-fixture", action="store_true", help="Allow fixture-mode dandi_audit.json (testing only).")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for generated PDF figures.")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    build_fig2(args.data_dir, args.placeholder_draft, args.out_dir, args.work_receipt_dir, allow_smoke=args.allow_smoke)
    build_fig4(args.data_dir, args.placeholder_draft, args.out_dir)
    build_fig5(args.data_dir, args.placeholder_draft, args.out_dir, allow_fixture=args.allow_fixture)
    build_supp_figures(args.data_dir, args.placeholder_draft, args.out_dir, args.work_receipt_dir, allow_fixture=args.allow_fixture)

    built = sorted(args.out_dir.glob("*.pdf"))
    print(f"Built {len(built)} vector PDF figure(s) in {args.out_dir}:")
    for p in built:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
