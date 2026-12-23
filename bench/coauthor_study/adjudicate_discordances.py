#!/usr/bin/env python3
"""Blinded A/B Discordance Adjudication Packet Generator.

Identifies every discordant unit (label disagreement) and discordant merge/split
pair across manual and automated curations, strips ALL tool identities, raw
cluster IDs, session names, and file paths, cryptographically randomizes
Option A vs Option B per item, and emits:
  - `adjudication_packet.html` (self-contained offline HTML5 + inline SVG app)
  - `adjudication_packet.json` (blinded machine-readable biophysical evidence)
  - `adjudication_key.json`    (sealed cryptographic key — keep away from rater!)
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import html
import json
import math
import random
import re
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bench.coauthor_study"

from ._io import (
    assert_safe_coauthor_write_path,
    load_curation_json_overlay,
    load_phy_curation,
    pseudonymize_id,
    read_proposals_jsonl,
    resolve_pristine_dir,
    sha256_bytes,
    sha256_json,
)
from ._metrics import (
    _extract_merge_pairs_and_splits,
    align_root_to_curated_spikes,
    _split_partition_matches,
    compute_ccg,
    compute_spike_agreement,
    compute_unit_biophysics,
)
from .extract_retrospective import apply_proposals_to_pristine

# Strict forbidden token patterns that must NEVER appear in blinded packets.
FORBIDDEN_BLINDING_PATTERNS: Tuple[str, ...] = (
    r"\bphy2?\b",
    r"\bsorrel\b",
    r"\bbombcell\b",
    r"\bunitrefine\b",
    r"\bkilosort\b",
    r"\bmcp\b",
    r"\bllm\b",
    r"\bclaude\b",
    r"\bcodex\b",
    r"\bproposeonly\b",
    r"\bpropose_only\b",
    r"\bmanual\b",
    r"\bautomated\b",
    r"\bauto\b",
    r"\bspikeinterface\b",
    r"(?:(?:[A-Za-z]:\\|\\\\)[^\s\"']+)|(?:(?<![A-Za-z0-9_:])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]*)",
)


def find_blinding_leaks(
    text: str,
    extra_forbidden_tokens: Sequence[str] = (),
) -> List[str]:
    """Return any blinding leak matches found in `text` (empty list = clean)."""
    leaks: List[str] = []
    for pat in FORBIDDEN_BLINDING_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            leaks.append(f"pattern:{pat} -> {m.group(0)!r}")
    for tok in extra_forbidden_tokens:
        if tok and len(tok) >= 3:
            m = re.search(re.escape(tok), text, flags=re.IGNORECASE)
            if m:
                leaks.append(f"token:{tok!r} -> {m.group(0)!r}")
    return leaks


def assert_no_blinding_leaks(
    text: str,
    extra_forbidden_tokens: Sequence[str] = (),
    context: str = "blinded packet",
) -> None:
    leaks = find_blinding_leaks(text, extra_forbidden_tokens)
    if leaks:
        raise ValueError(f"Blinding leak detected in {context}: {'; '.join(leaks[:5])}")


# ---------------------------------------------------------------------------
# Inline SVG Plot Renderers (Zero External Dependencies, Offline-Safe)
# ---------------------------------------------------------------------------

def _svg_bar_chart(
    xs: Sequence[float],
    ys: Sequence[float],
    width: int = 300,
    height: int = 110,
    title: str = "",
    highlight_mask: Optional[Sequence[bool]] = None,
    bar_color: str = "#2b6cb0",
    highlight_color: str = "#c53030",
    x_label: str = "",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 28, 10, 18, 22
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    n = len(ys)
    max_y = max(ys) if ys else 1.0
    if max_y <= 0:
        max_y = 1.0
    bar_w = pw / float(max(n, 1))

    rects: List[str] = []
    for i, y in enumerate(ys):
        bh = (float(y) / float(max_y)) * ph
        x0 = pad_l + i * bar_w
        y0 = pad_t + ph - bh
        color = (
            highlight_color
            if (highlight_mask is not None and i < len(highlight_mask) and highlight_mask[i])
            else bar_color
        )
        rects.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{max(bar_w - 0.6, 1.0):.1f}" '
            f'height="{bh:.1f}" fill="{color}" />'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{html.escape(title)}">'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fafafa" stroke="#e2e8f0"/>'
        f'<text x="{pad_l}" y="13" font-size="10" font-weight="600" fill="#2d3748">{html.escape(title)}</text>'
        f'{"".join(rects)}'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" y2="{pad_t + ph}" stroke="#718096" stroke-width="1"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 4}" text-anchor="middle" font-size="9" fill="#4a5568">{html.escape(x_label)}</text>'
        f"</svg>"
    )


def _svg_line_chart(
    series: Sequence[Tuple[str, Sequence[Optional[float]], str]],
    width: int = 300,
    height: int = 110,
    title: str = "",
    x_label: str = "",
    band: Optional[Tuple[Sequence[float], Sequence[float], str]] = None,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 28, 10, 18, 22
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_vals: List[float] = []
    for _, vals, _ in series:
        all_vals.extend(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if band is not None:
        all_vals.extend(float(v) for v in band[0] if math.isfinite(float(v)))
        all_vals.extend(float(v) for v in band[1] if math.isfinite(float(v)))
    if not all_vals:
        return (
            f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fafafa" stroke="#e2e8f0"/>'
            f'<text x="14" y="{height // 2}" font-size="10" fill="#718096">{html.escape(title)}: unavailable</text>'
            f"</svg>"
        )

    ymin = min(all_vals)
    ymax = max(all_vals)
    if abs(ymax - ymin) < 1e-9:
        ymin -= 1.0
        ymax += 1.0

    def _xy(idx: int, n_pts: int, val: float) -> Tuple[float, float]:
        x = pad_l + (idx / float(max(n_pts - 1, 1))) * pw
        y = pad_t + ph - ((val - ymin) / (ymax - ymin)) * ph
        return x, y

    elems: List[str] = []
    if band is not None:
        lo_s, hi_s, bcolor = band
        n_b = len(lo_s)
        if n_b >= 2:
            top_pts = [_xy(i, n_b, hi_s[i]) for i in range(n_b)]
            bot_pts = [_xy(i, n_b, lo_s[i]) for i in range(n_b - 1, -1, -1)]
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in top_pts + bot_pts)
            elems.append(f'<polygon points="{poly}" fill="{bcolor}" fill-opacity="0.20" />')

    for _, vals, color in series:
        n_v = len(vals)
        pts = []
        for i, v in enumerate(vals):
            if v is None or not math.isfinite(float(v)):
                continue
            x, y = _xy(i, n_v, float(v))
            pts.append(f"{x:.1f},{y:.1f}")
        if len(pts) >= 2:
            elems.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.6" points="{" ".join(pts)}" />'
            )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{html.escape(title)}">'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fafafa" stroke="#e2e8f0"/>'
        f'<text x="{pad_l}" y="13" font-size="10" font-weight="600" fill="#2d3748">{html.escape(title)}</text>'
        f'{"".join(elems)}'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" y2="{pad_t + ph}" stroke="#718096" stroke-width="1"/>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 4}" text-anchor="middle" font-size="9" fill="#4a5568">{html.escape(x_label)}</text>'
        f"</svg>"
    )


def _render_unit_panel_html(unit_ev: Dict[str, Any], heading: str) -> str:
    ref = unit_ev["refractory"]
    isi = unit_ev["log_isi"]
    wf = unit_ev["waveform"]
    traj = unit_ev["trajectory"]
    ccgs = unit_ev.get("neighbor_ccgs", [])

    # Log-ISI bar chart with <1.5 ms refractory highlight
    edges = isi["edges_ms"]
    hl = [edges[i + 1] <= 1.5 for i in range(len(isi["counts"]))]
    isi_svg = _svg_bar_chart(
        edges[:-1],
        isi["counts"],
        title="Log-ISI Histogram (red < 1.5 ms)",
        highlight_mask=hl,
        x_label="0.1 ms -> 10 s (log10)",
    )

    # Contamination posterior curve
    curve = ref.get("posterior_curve", [])
    post_svg = _svg_line_chart(
        [("posterior", [pt["density"] for pt in curve], "#6b46c1")],
        title=f"RP Posterior (mean={ref['posterior_mean']}, CI95={ref['posterior_ci95']})",
        x_label="Contamination fraction [0, 1]",
    )

    # Multi-channel mean +/- SD waveform overlay
    wf_series = []
    wf_band = None
    palette = ("#2b6cb0", "#2f855a", "#d69e2e", "#b83280")
    for idx_c, ch_info in enumerate(wf.get("channels", [])[:4]):
        mean = ch_info["mean"]
        sd = ch_info["sd"]
        color = palette[idx_c % len(palette)]
        wf_series.append((f"ch{idx_c}", mean, color))
        if idx_c == 0 and sd:
            lo = [m - s for m, s in zip(mean, sd)]
            hi = [m + s for m, s in zip(mean, sd)]
            wf_band = (lo, hi, color)
    wf_svg = _svg_line_chart(
        wf_series,
        title="Multi-Channel Mean +/- SD Waveform",
        x_label="Samples across waveform window",
        band=wf_band,
    )

    # Firing rate + amplitude trajectory
    fr = traj.get("firing_rate_hz", [])
    amps = traj.get("mean_amplitude", [])
    # Normalize amplitude to FR scale purely for overlaid visual trend if present
    traj_series: List[Tuple[str, Sequence[Optional[float]], str]] = [("FR", fr, "#2b6cb0")]
    valid_amps = [a for a in amps if a is not None]
    if valid_amps and fr:
        scale = (max(fr) or 1.0) / (max(valid_amps) or 1.0)
        traj_series.append(("Amp", [a * scale if a is not None else None for a in amps], "#dd6b20"))
    traj_svg = _svg_line_chart(
        traj_series,
        title=f"Rate (blue) & Amp (orange) | Presence={traj.get('presence_ratio', 0.0):.2f}",
        x_label="Recording epoch",
    )

    # Nearest-neighbor CCG
    if ccgs:
        ccg0 = ccgs[0]["ccg"]
        centers = ccg0["bin_centers_ms"]
        zero_hl = [abs(c) <= 1.0 for c in centers]
        ccg_svg = _svg_bar_chart(
            centers,
            ccg0["counts"],
            title=f"Nearest-Neighbor CCG (dist={ccgs[0]['spatial_distance_um']} um)",
            highlight_mask=zero_hl,
            bar_color="#319795",
            x_label="-25 ms to +25 ms",
        )
    else:
        ccg_svg = _svg_bar_chart([], [], title="Nearest-Neighbor CCG (none)", x_label="-25 to +25 ms")

    srp_val = (
        f"{ref['sliding_rp_min_contamination']:.3f} @ {ref['sliding_rp_best_window_ms']} ms"
        if ref["sliding_rp_min_contamination"] is not None
        else "n/a"
    )
    ci = ref["posterior_ci95"]
    ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else "n/a"

    return f"""
    <div class="unit-block">
      <div class="unit-head">{html.escape(heading)}</div>
      <div class="badges">
        <span>Spikes: <b>{ref['n_spikes']}</b></span>
        <span>Rate: <b>{ref['firing_rate_hz']:.2f} Hz</b></span>
        <span>Sliding-RP: <b>{srp_val}</b></span>
        <span>Posterior 95% CI: <b>{ci_str}</b></span>
        <span>Hill: <b>{ref['hill_contamination_1p5ms']:.4f}</b></span>
        <span>Dup (&lt;0.5 ms): <b>{ref['duplicate_fraction_0p5ms']*100:.2f}%</b></span>
      </div>
      <div class="plot-grid">
        {isi_svg}
        {post_svg}
        {wf_svg}
        {traj_svg}
        {ccg_svg}
      </div>
    </div>
    """


def _render_packet_html(packet: Dict[str, Any]) -> str:
    """Render a completely self-contained offline HTML5 adjudication app.

    Note: Zero tool names, file paths, or external CDN URLs appear anywhere.
    """
    cards_html: List[str] = []
    for idx, item in enumerate(packet["items"], start=1):
        iid = html.escape(item["item_id"])
        kind = html.escape(item["discordance_kind"])
        sess_code = html.escape(item["recording_code"])

        def _render_side(side_label: str, side_obj: Dict[str, Any]) -> str:
            prop_text = html.escape(side_obj["decision_summary"])
            blocks = "".join(
                _render_unit_panel_html(ev, f"{side_label} - Cluster {u_i + 1}")
                for u_i, ev in enumerate(side_obj["unit_evidence"])
            )
            cross = side_obj.get("pair_ccg")
            cross_html = ""
            if cross is not None:
                centers = cross["bin_centers_ms"]
                hl = [abs(c) <= 1.5 for c in centers]
                cross_html = (
                    '<div class="pair-ccg">'
                    + _svg_bar_chart(
                        centers,
                        cross["counts"],
                        width=320,
                        height=110,
                        title="Pairwise Cross-Correlogram (red <= 1.5 ms)",
                        highlight_mask=hl,
                        bar_color="#805ad5",
                        x_label="-25 ms to +25 ms",
                    )
                    + "</div>"
                )
            return f"""
            <div class="option-col">
              <h4>{html.escape(side_label)}: {prop_text}</h4>
              {blocks}
              {cross_html}
            </div>
            """

        opt_a_html = _render_side("Option A", item["option_a"])
        opt_b_html = _render_side("Option B", item["option_b"])

        cards_html.append(
            f"""
            <section class="card" data-item-id="{iid}">
              <header class="card-header">
                <span class="card-idx">Item {idx} of {len(packet['items'])}</span>
                <span class="card-id">{iid}</span>
                <span class="card-kind">Case: {kind}</span>
                <span class="card-sess">Recording: {sess_code}</span>
              </header>
              <div class="options-row">
                {opt_a_html}
                {opt_b_html}
              </div>
              <div class="verdict-bar">
                <fieldset>
                  <legend>Blinded Judgment</legend>
                  <label><input type="radio" name="verdict_{iid}" value="option_a_better" /> Option A better</label>
                  <label><input type="radio" name="verdict_{iid}" value="option_b_better" /> Option B better</label>
                  <label><input type="radio" name="verdict_{iid}" value="equally_valid" /> Equally valid</label>
                  <label><input type="radio" name="verdict_{iid}" value="both_flawed" /> Both flawed</label>
                </fieldset>
                <label class="conf-box">Confidence:
                  <select class="conf-select" data-item-id="{iid}">
                    <option value="high">High</option>
                    <option value="medium" selected>Medium</option>
                    <option value="low">Low</option>
                  </select>
                </label>
                <input type="text" class="note-input" data-item-id="{iid}" placeholder="Optional biophysical rationale..." />
              </div>
            </section>
            """
        )

    packet_hash = html.escape(packet["packet_sha256"])
    n_items = len(packet["items"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Blinded A/B Spike Curation Adjudication Packet</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f7fafc; color: #1a202c; }}
  .topbar {{ position: sticky; top: 0; z-index: 10; background: #1a202c; color: #fff; padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  .topbar button {{ background: #3182ce; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; font-weight: 600; cursor: pointer; }}
  .topbar button:hover {{ background: #2b6cb0; }}
  main {{ max-width: 1440px; margin: 20px 24px 60px; padding: 0 16px; }}
  .instructions {{ background: #edf2f7; border-left: 4px solid #3182ce; padding: 12px 16px; border-radius: 4px; margin-bottom: 18px; font-size: 14px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e0; border-radius: 8px; margin-bottom: 22px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  .card-header {{ display: flex; flex-wrap: wrap; gap: 14px; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; margin-bottom: 12px; font-size: 13px; color: #4a5568; }}
  .card-id {{ font-weight: 700; color: #1a202c; }}
  .options-row {{ display: grid; grid-template-columns: minmax(420px, 1fr) minmax(420px, 1fr); gap: 16px; }}
  .option-col {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px; background: #fcfcfd; }}
  .option-col h4 {{ margin: 0 0 8px 0; font-size: 14px; color: #2b6cb0; }}
  .unit-block {{ margin-bottom: 10px; }}
  .unit-head {{ font-weight: 600; font-size: 12px; margin-bottom: 4px; color: #2d3748; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; font-size: 11px; margin-bottom: 8px; }}
  .badges span {{ background: #edf2f7; padding: 2px 6px; border-radius: 4px; }}
  .plot-grid {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .pair-ccg {{ margin-top: 8px; }}
  .verdict-bar {{ margin-top: 12px; padding-top: 10px; border-top: 1px solid #e2e8f0; display: flex; flex-wrap: wrap; align-items: center; gap: 14px; }}
  .verdict-bar fieldset {{ border: 1px solid #cbd5e0; border-radius: 6px; padding: 6px 12px; display: flex; gap: 14px; font-size: 13px; }}
  .note-input {{ flex: 1; min-width: 220px; padding: 6px 8px; border: 1px solid #cbd5e0; border-radius: 4px; }}
  .conf-box {{ font-size: 13px; }}
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <strong>Blinded A/B Adjudication Packet</strong>
      &nbsp;|&nbsp; Progress: <span id="progressCount">0</span> / {n_items}
      &nbsp;|&nbsp; Digest: <code>{packet_hash[:12]}</code>
    </div>
    <div>
      <button type="button" id="exportBtn">Export Judgments JSON</button>
    </div>
  </div>
  <main>
    <div class="instructions">
      Evaluate each discordant pair strictly from the objective biophysical evidence below.
      Option A and Option B are independently randomized per item. When finished, click
      <strong>Export Judgments JSON</strong> and send the saved JSON file to the unsealing script.
    </div>
    {"".join(cards_html)}
  </main>
<script>
(function() {{
  const PACKET_SHA256 = "{packet_hash}";
  const cards = Array.from(document.querySelectorAll(".card"));
  function updateProgress() {{
    let done = 0;
    for (const card of cards) {{
      const id = card.getAttribute("data-item-id");
      if (document.querySelector('input[name="verdict_' + id + '"]:checked')) done += 1;
    }}
    document.getElementById("progressCount").textContent = String(done);
  }}
  document.addEventListener("change", updateProgress);
  document.getElementById("exportBtn").addEventListener("click", function() {{
    const judgments = [];
    for (const card of cards) {{
      const id = card.getAttribute("data-item-id");
      const checked = document.querySelector('input[name="verdict_' + id + '"]:checked');
      const conf = card.querySelector(".conf-select").value;
      const note = card.querySelector(".note-input").value.trim();
      judgments.push({{
        item_id: id,
        judgment: checked ? checked.value : null,
        confidence: conf,
        rationale: note
      }});
    }}
    const payload = {{
      packet_sha256: PACKET_SHA256,
      exported_utc: new Date().toISOString(),
      judgments: judgments
    }};
    const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "adjudication_judgments.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }});
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Discordance Extraction & Packet Generation
# ---------------------------------------------------------------------------

def _load_session_arms_for_adjudication(entry: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    phy2_dir = Path(entry["phy2_dir"]) if entry.get("phy2_dir") else None
    sorrel_dir = Path(entry["sorrel_dir"]) if entry.get("sorrel_dir") else None
    explicit_pristine = Path(entry["pristine_dir"]) if entry.get("pristine_dir") else None
    pristine_dir = resolve_pristine_dir(explicit_pristine, sorrel_dir, phy2_dir)
    sr_override = entry.get("sample_rate")
    use_tpl = (
        explicit_pristine is None
        and (sorrel_dir is None or not (sorrel_dir / "sorrel_original").is_dir())
        and phy2_dir is not None
        and pristine_dir == phy2_dir
    )
    pristine = load_phy_curation(
        pristine_dir,
        use_templates_as_clusters=use_tpl,
        sample_rate_override=sr_override,
        total_samples_override=entry.get("total_samples"),
        duration_s_override=entry.get("duration_s"),
    )
    sr = pristine["sample_rate"]
    total_samples = pristine["total_samples"]
    arms: Dict[str, Dict[str, Any]] = {}
    if phy2_dir and phy2_dir.is_dir():
        arms["phy2_manual"] = load_phy_curation(
            phy2_dir,
            fallback_dir=pristine_dir,
            sample_rate_override=sr,
            total_samples_override=total_samples,
        )
    if sorrel_dir and sorrel_dir.is_dir():
        arms["sorrel_manual"] = load_phy_curation(
            sorrel_dir,
            fallback_dir=pristine_dir,
            sample_rate_override=sr,
            total_samples_override=total_samples,
        )

    cached = entry.get("cached_arms") or {}
    for arm_name in ("sorrel_auto", "sorrel_auto_llm", "sorrel_mcp", "bombcell", "unitrefine"):
        if arm_name in cached and cached[arm_name]:
            p = Path(cached[arm_name])
            if p.is_file() and p.suffix == ".json":
                arms[arm_name] = load_curation_json_overlay(p, pristine)
            elif p.is_dir():
                arms[arm_name] = load_phy_curation(
                    p,
                    fallback_dir=pristine_dir,
                    sample_rate_override=sr,
                    total_samples_override=total_samples,
                )
        elif arm_name == "sorrel_mcp" and sorrel_dir is not None:
            props = read_proposals_jsonl(sorrel_dir)
            accepted_props = [
                pr for pr in props if str(pr.get("outcome", "pending")).lower() == "accepted"
            ]
            # Never treat unreviewed all-pending proposal logs as applied curations in blinded adjudication!
            if accepted_props:
                arms[arm_name] = apply_proposals_to_pristine(
                    pristine, props, accepted_only=True
                )
    return pristine, arms

def _summarize_discordances_for_pair(
    recording_code: str,
    pristine: Dict[str, Any],
    arm_x_name: str,
    cur_x: Dict[str, Any],
    arm_y_name: str,
    cur_y: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Collect every label, merge, and split discordance between two curations."""
    raw_items: List[Dict[str, Any]] = []
    sr = float(pristine["sample_rate"])

    # 1. Label discordances among matched units (>= 0.5 overlap)
    agr = compute_spike_agreement(cur_x, cur_y, thresholds=(0.5,))
    for match in agr["by_threshold"][">=0.5"]["matched_pairs"]:
        ux = int(match["unit_a"])
        uy = int(match["unit_b"])
        lx = cur_x["labels"].get(ux, "unsorted")
        ly = cur_y["labels"].get(uy, "unsorted")
        if lx != ly:
            ev_x = compute_unit_biophysics(cur_x, ux)
            ev_y = compute_unit_biophysics(cur_y, uy)
            raw_items.append(
                {
                    "recording_code": recording_code,
                    "discordance_kind": "label_disagreement",
                    "side_x": {
                        "arm": arm_x_name,
                        "unit_ids": [ux],
                        "decision_summary": f"Classified as '{lx}'",
                        "unit_evidence": [ev_x],
                        "pair_ccg": None,
                    },
                    "side_y": {
                        "arm": arm_y_name,
                        "unit_ids": [uy],
                        "decision_summary": f"Classified as '{ly}'",
                        "unit_evidence": [ev_y],
                        "pair_ccg": None,
                    },
                }
            )

    # 2. Merge discordances on pre-curation root pairs
    root_sc = pristine["spike_clusters"]
    root_st = pristine["spike_times"]
    merges_x, splits_x = _extract_merge_pairs_and_splits(
        root_sc,
        cur_x["spike_clusters"],
        root_times=root_st,
        curated_times=cur_x["spike_times"],
        sample_rate=sr,
    )
    merges_y, splits_y = _extract_merge_pairs_and_splits(
        root_sc,
        cur_y["spike_clusters"],
        root_times=root_st,
        curated_times=cur_y["spike_times"],
        sample_rate=sr,
    )
    r2c_x, rtot_x = align_root_to_curated_spikes(
        root_sc,
        cur_x["spike_clusters"],
        root_times=root_st,
        curated_times=cur_x["spike_times"],
        sample_rate=sr,
    )
    r2c_y, rtot_y = align_root_to_curated_spikes(
        root_sc,
        cur_y["spike_clusters"],
        root_times=root_st,
        curated_times=cur_y["spike_times"],
        sample_rate=sr,
    )

    def _majority_cur_unit(r2c: Dict[int, Dict[int, set[int]]], root_id: int) -> Optional[int]:
        cur_map = r2c.get(root_id)
        if not cur_map:
            return None
        return max(cur_map.items(), key=lambda kv: (len(kv[1]), -kv[0]))[0]

    def _unit_times(cur: Dict[str, Any], uid: int) -> List[int]:
        return sorted(t for t, c in zip(cur["spike_times"], cur["spike_clusters"]) if c == uid)

    for r1, r2 in sorted(merges_x ^ merges_y):
        x_merged = (r1, r2) in merges_x
        ux1 = _majority_cur_unit(r2c_x, r1)
        ux2 = _majority_cur_unit(r2c_x, r2)
        uy1 = _majority_cur_unit(r2c_y, r1)
        uy2 = _majority_cur_unit(r2c_y, r2)
        if ux1 is None or ux2 is None or uy1 is None or uy2 is None:
            continue

        if x_merged:
            ev_x = [compute_unit_biophysics(cur_x, ux1)]
            ev_y = [compute_unit_biophysics(cur_y, uy1), compute_unit_biophysics(cur_y, uy2)]
            ccg_sep = compute_ccg(_unit_times(cur_y, uy1), _unit_times(cur_y, uy2), sr)
            side_x = {
                "arm": arm_x_name,
                "unit_ids": [ux1],
                "decision_summary": f"Merged into single cluster ('{cur_x['labels'].get(ux1, 'unsorted')}')",
                "unit_evidence": ev_x,
                "pair_ccg": None,
            }
            side_y = {
                "arm": arm_y_name,
                "unit_ids": [uy1, uy2],
                "decision_summary": (
                    f"Kept separate ('{cur_y['labels'].get(uy1, 'unsorted')}' & "
                    f"'{cur_y['labels'].get(uy2, 'unsorted')}')"
                ),
                "unit_evidence": ev_y,
                "pair_ccg": ccg_sep,
            }
        else:
            ev_x = [compute_unit_biophysics(cur_x, ux1), compute_unit_biophysics(cur_x, ux2)]
            ev_y = [compute_unit_biophysics(cur_y, uy1)]
            ccg_sep = compute_ccg(_unit_times(cur_x, ux1), _unit_times(cur_x, ux2), sr)
            side_x = {
                "arm": arm_x_name,
                "unit_ids": [ux1, ux2],
                "decision_summary": (
                    f"Kept separate ('{cur_x['labels'].get(ux1, 'unsorted')}' & "
                    f"'{cur_x['labels'].get(ux2, 'unsorted')}')"
                ),
                "unit_evidence": ev_x,
                "pair_ccg": ccg_sep,
            }
            side_y = {
                "arm": arm_y_name,
                "unit_ids": [uy1],
                "decision_summary": f"Merged into single cluster ('{cur_y['labels'].get(uy1, 'unsorted')}')",
                "unit_evidence": ev_y,
                "pair_ccg": None,
            }

        raw_items.append(
            {
                "recording_code": recording_code,
                "discordance_kind": "merge_disagreement",
                "side_x": side_x,
                "side_y": side_y,
            }
        )

    # 3. Split discordances on pre-curation roots
    def _split_child_units(
        r2c: Dict[int, Dict[int, set[int]]],
        rtot: Dict[int, int],
        root_id: int,
    ) -> List[int]:
        cur_map = r2c.get(root_id)
        tot = int(rtot.get(root_id, 0))
        if not cur_map or tot == 0:
            return []
        return [
            cid
            for cid, idxs in sorted(cur_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            if len(idxs) >= max(5, int(math.ceil(0.10 * tot)))
        ]

    for r in sorted(set(splits_x) | set(splits_y)):
        in_x = r in splits_x
        in_y = r in splits_y
        if in_x and in_y and _split_partition_matches(splits_x[r], splits_y[r]):
            continue
        x_units = _split_child_units(r2c_x, rtot_x, r) if in_x else [u for u in [_majority_cur_unit(r2c_x, r)] if u is not None]
        y_units = _split_child_units(r2c_y, rtot_y, r) if in_y else [u for u in [_majority_cur_unit(r2c_y, r)] if u is not None]
        if not x_units or not y_units:
            continue

        x_ev = [compute_unit_biophysics(cur_x, u) for u in x_units[:2]]
        y_ev = [compute_unit_biophysics(cur_y, u) for u in y_units[:2]]
        ccg_x = (
            compute_ccg(_unit_times(cur_x, x_units[0]), _unit_times(cur_x, x_units[1]), sr)
            if len(x_units) >= 2
            else None
        )
        ccg_y = (
            compute_ccg(_unit_times(cur_y, y_units[0]), _unit_times(cur_y, y_units[1]), sr)
            if len(y_units) >= 2
            else None
        )
        raw_items.append(
            {
                "recording_code": recording_code,
                "discordance_kind": "split_disagreement",
                "side_x": {
                    "arm": arm_x_name,
                    "unit_ids": x_units[:2],
                    "decision_summary": (
                        f"Split into {len(x_units)} clusters"
                        if in_x
                        else f"Kept unsplit ('{cur_x['labels'].get(x_units[0], 'unsorted')}')"
                    ),
                    "unit_evidence": x_ev,
                    "pair_ccg": ccg_x,
                },
                "side_y": {
                    "arm": arm_y_name,
                    "unit_ids": y_units[:2],
                    "decision_summary": (
                        f"Split into {len(y_units)} clusters"
                        if in_y
                        else f"Kept unsplit ('{cur_y['labels'].get(y_units[0], 'unsorted')}')"
                    ),
                    "unit_evidence": y_ev,
                    "pair_ccg": ccg_y,
                },
            }
        )

    return raw_items


def generate_adjudication_packet(
    manifest: Dict[str, Any],
    out_dir: Path,
    seed: Optional[int] = None,
    max_items_per_pair: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate blinded HTML/JSON adjudication packet and sealed cryptographic key."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
    hmac_secret = (
        hashlib.sha256(f"adjudication-secret-{seed}".encode("utf-8")).hexdigest()
        if seed is not None
        else secrets.token_hex(32)
    )

    raw_discordances: List[Dict[str, Any]] = []
    extra_forbidden: List[str] = []

    sessions_list = list(manifest.get("sessions", []))
    rec_codes = [f"REC-{i:02d}" for i in range(1, len(sessions_list) + 1)]
    rng.shuffle(rec_codes)

    for entry, recording_code in zip(sessions_list, rec_codes):
        raw_sid = str(entry["session_id"])
        extra_forbidden.append(raw_sid)
        for pkey in ("pristine_dir", "phy2_dir", "sorrel_dir"):
            if entry.get(pkey):
                p = Path(entry[pkey])
                extra_forbidden.append(p.name)
        session_pseudo = str(entry.get("pseudonym") or pseudonymize_id(raw_sid))
        pristine, arms = _load_session_arms_for_adjudication(entry)

        arm_names = sorted(arms.keys())
        for i, ax in enumerate(arm_names):
            for ay in arm_names[i + 1 :]:
                pair_items = _summarize_discordances_for_pair(
                    recording_code, pristine, ax, arms[ax], ay, arms[ay]
                )
                for it in pair_items:
                    it["session_pseudonym"] = session_pseudo
                if max_items_per_pair is not None and len(pair_items) > max_items_per_pair:
                    rng.shuffle(pair_items)
                    pair_items = pair_items[:max_items_per_pair]
                raw_discordances.extend(pair_items)

    # Cryptographically shuffle item order so arm pairs and sessions are interleaved
    rng.shuffle(raw_discordances)

    blinded_items: List[Dict[str, Any]] = []
    key_entries: Dict[str, Dict[str, Any]] = {}

    for idx, raw in enumerate(raw_discordances, start=1):
        item_id = f"ADJ-{idx:04d}"
        swap = bool(rng.randrange(2))
        sx = raw["side_x"]
        sy = raw["side_y"]
        opt_a, opt_b = (sy, sx) if swap else (sx, sy)

        blinded_items.append(
            {
                "item_id": item_id,
                "recording_code": raw["recording_code"],
                "discordance_kind": raw["discordance_kind"],
                "option_a": {
                    "decision_summary": opt_a["decision_summary"],
                    "unit_evidence": opt_a["unit_evidence"],
                    "pair_ccg": opt_a["pair_ccg"],
                },
                "option_b": {
                    "decision_summary": opt_b["decision_summary"],
                    "unit_evidence": opt_b["unit_evidence"],
                    "pair_ccg": opt_b["pair_ccg"],
                },
            }
        )

        key_entries[item_id] = {
            "recording_code": raw["recording_code"],
            "session_pseudonym": raw["session_pseudonym"],
            "discordance_kind": raw["discordance_kind"],
            "option_a_arm": opt_a["arm"],
            "option_b_arm": opt_b["arm"],
            "option_a_unit_ids": opt_a["unit_ids"],
            "option_b_unit_ids": opt_b["unit_ids"],
        }

    packet_body = {
        "schema": "blinded_adjudication_packet.v1",
        "n_items": len(blinded_items),
        "items": blinded_items,
    }
    packet_sha256 = sha256_json(packet_body)
    packet = dict(packet_body)
    packet["packet_sha256"] = packet_sha256

    packet_json_str = json.dumps(packet, indent=2, sort_keys=True) + "\n"
    assert_no_blinding_leaks(packet_json_str, extra_forbidden, context="adjudication_packet.json")

    packet_html_str = _render_packet_html(packet)
    assert_no_blinding_leaks(packet_html_str, extra_forbidden, context="adjudication_packet.html")

    key_body = {
        "schema": "adjudication_key.v1",
        "packet_sha256": packet_sha256,
        "html_sha256": sha256_bytes(packet_html_str.encode("utf-8")),
        "n_items": len(key_entries),
        "items": key_entries,
    }
    key_hmac = hmac.new(
        hmac_secret.encode("utf-8"),
        json.dumps(key_body, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    sealed_key = dict(key_body)
    sealed_key["seal_hmac_sha256"] = key_hmac

    safe_out_dir = assert_safe_coauthor_write_path(out_dir)
    safe_out_dir.mkdir(parents=True, exist_ok=True)
    (safe_out_dir / "adjudication_packet.json").write_text(packet_json_str, encoding="utf-8")
    (safe_out_dir / "adjudication_packet.html").write_text(packet_html_str, encoding="utf-8")
    (safe_out_dir / "adjudication_key.json").write_text(
        json.dumps(sealed_key, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    seal_secret_path = safe_out_dir / "adjudication_seal.secret"
    seal_secret_path.write_text(hmac_secret + "\n", encoding="utf-8")
    try:
        seal_secret_path.chmod(0o600)
    except OSError:
        pass
    return packet, sealed_key

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate blinded A/B discordance adjudication HTML/JSON packets."
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Sessions manifest JSON")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic seed (default: OS cryptographic randomness)",
    )
    parser.add_argument(
        "--max-items-per-pair",
        type=int,
        default=None,
        help="Optional cap on discordant items sampled per session arm pair",
    )
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    generate_adjudication_packet(
        manifest=manifest,
        out_dir=args.out,
        seed=args.seed,
        max_items_per_pair=args.max_items_per_pair,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
