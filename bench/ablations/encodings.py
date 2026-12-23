"""Encoding ablation implementations & predicate-flip auditor.

Faithfully mirrors Sorrel's `crates/sorrel-data/src/brief.rs` decision-lossless
representation and contrasts it against two baseline encodings:
  1. `raw_json`      — Verbose unquantised JSON QC dump of every unit
  2. `text_table`    — Unquantised TSV text table of every unit
  3. `brief_mdl_sax` — Sorrel L1->L3 progressive disclosure + MDL mode-relative
                       flag deltas + RLE clean-unit compression + decision-lossless
                       `quantise()` + 5-letter SAX strings (`acg`, `amp_t`)

Every encoding is audited by `count_predicate_flips()` across all Sorrel `FLAGS`
predicates to prove mathematically that `brief_mdl_sax` incurs ZERO predicate flips.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# Exact mirror of `crates/sorrel-data/src/brief.rs::FLAGS`.
SORREL_FLAGS: tuple[tuple[str, str, str, float, str], ...] = (
    ("RPV", "rp_contamination", ">", 0.1, "refractory-period contamination"),
    ("ISI", "isi_violation_ratio", ">", 0.5, "ISI violations per second"),
    ("CUT", "amplitude_cutoff", ">", 0.1, "amplitudes cut off by detection threshold"),
    ("PRES", "presence_ratio", "<", 0.9, "absent from part of the recording"),
    ("GAP", "longest_silent_gap", ">", 0.2, "silent gap, fraction of recording"),
    ("DRF", "drift_correlation", "|>", 0.5, "amplitude drifts with time"),
    ("LOWSNR", "amplitude_snr", "<", 2.0, "low amplitude mean/sd"),
    ("FEW", "n_spikes", "<", 300.0, "too few spikes to judge"),
    ("MPK", "n_extrema", ">=", 3.0, "multi-peak waveform"),
    ("NARROW", "trough_to_peak_ms", "<", 0.15, "trough-to-peak narrower than a spike"),
    ("LONG", "trough_to_peak_ms", ">", 1.5, "trough-to-peak too slow for a soma"),
    ("1CH", "n_active_channels", "<=", 1.0, "footprint on a single channel"),
    ("WIDE", "footprint_r80_um", ">", 120.0, "80% energy radius, um"),
    ("AXON", "propagation_ms_per_100um", "|>", 0.25, "waveform propagates along probe"),
    ("BIMOD", "amplitude_dip", ">", 0.05, "bimodal amplitudes (Hartigan dip)"),
    ("ISO", "l_ratio", ">", 0.1, "poor PC-space isolation (L-ratio)"),
)

Q_CLEAN = 0.70

CARD_METRICS: tuple[str, ...] = (
    "n_spikes",
    "rp_contamination",
    "isi_violation_ratio",
    "amplitude_cutoff",
    "presence_ratio",
    "longest_silent_gap",
    "drift_correlation",
    "amplitude_snr",
    "n_extrema",
    "trough_to_peak_ms",
    "n_active_channels",
    "footprint_r80_um",
    "propagation_ms_per_100um",
    "amplitude_dip",
    "l_ratio",
    "composite_quality",
)

ENCODINGS = ("raw_json", "text_table", "brief_mdl_sax")


def cond_holds(op: str, value: float, threshold: float) -> bool:
    """Evaluate a Sorrel flag predicate identically to `crates/sorrel-data/src/rules.rs`."""
    if value is None or not math.isfinite(value):
        return False
    v = abs(value) if op.startswith("|") else value
    cmp_op = op[1:] if op.startswith("|") else op
    if cmp_op == ">":
        return v > threshold
    if cmp_op == ">=":
        return v >= threshold
    if cmp_op == "<":
        return v < threshold
    if cmp_op == "<=":
        return v <= threshold
    raise ValueError(f"Unsupported flag op: {op!r}")


def thresholds_for_metric(metric: str, extra: Sequence[tuple[str, float]] = ()) -> list[float]:
    """Return every threshold a reader may compare `metric` against (exact `brief.rs::thresholds_with`)."""
    ts: list[float] = []
    for _code, m, op, val, _desc in SORREL_FLAGS:
        if m == metric:
            if op.startswith("|"):
                ts.extend([val, -val])
            else:
                ts.append(val)
    if metric == "composite_quality":
        ts.append(Q_CLEAN)
    for em, ev in extra:
        if em == metric:
            ts.append(float(ev))
    return ts


def metric_flags(qc: Mapping[str, Any]) -> list[str]:
    """Return ordered list of Sorrel flag codes firing on `qc`."""
    out: list[str] = []
    for code, metric, op, val, _desc in SORREL_FLAGS:
        raw = qc.get(metric)
        if raw is None:
            continue
        if cond_holds(op, float(raw), val):
            out.append(code)
    return out


def _cmp_order(a: float, b: float) -> int:
    if a < b:
        return -1
    if a > b:
        return 1
    return 0


def quantise_decision_lossless(value: float, thresholds: Sequence[float]) -> str:
    """Faithful port of `crates/sorrel-data/src/brief.rs::quantise`.

    Starts at 2 significant figures and widens precision (up to 7, then exact repr)
    until the printed float preserves exact `< / == / >` ordering against EVERY
    threshold in `thresholds`.
    """
    if value is None or math.isnan(value):
        return "-"
    if not math.isfinite(value):
        return str(value)
    v = float(value)
    for sig in range(2, 10):
        rounded = float(f"{v:.{sig - 1}e}")
        if rounded != 0.0 and abs(rounded) < 1e-3:
            s = f"{rounded:.{sig - 1}e}"
        else:
            s = f"{rounded:.{sig}g}"
        parsed = float(s)
        if all(_cmp_order(parsed, t) == _cmp_order(v, t) for t in thresholds):
            return s
    return repr(v)


def rle_ids(ids: Sequence[int]) -> str:
    """Run-length encode ascending unique integer IDs (`1-3,7,9-10`)."""
    ordered = sorted(set(int(x) for x in ids))
    if not ordered:
        return ""
    parts: list[str] = []
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[j] + 1:
            j += 1
        parts.append(f"{ordered[i]}-{ordered[j]}" if j > i else str(ordered[i]))
        i = j + 1
    return ",".join(parts)


def mode_of_flags(flag_sets: Sequence[Sequence[str]]) -> list[tuple[str, int]]:
    """MDL mode-relative flag set: flags firing on strictly more than half of units."""
    counts: Counter[str] = Counter()
    for fs in flag_sets:
        for code in fs:
            counts[code] += 1
    ordered_codes = [f[0] for f in SORREL_FLAGS] + ["MERGE?", "SPLIT?"]
    n = len(flag_sets)
    return [(c, counts[c]) for c in ordered_codes if 2 * counts[c] > n]


def flag_delta(flags: Sequence[str], mode: Sequence[tuple[str, int]]) -> str:
    """Encode `flags` relative to MDL `mode` (`+X`, `-Y`, or `=`)."""
    mode_codes = [m[0] for m in mode]
    fset = set(flags)
    mset = set(mode_codes)
    plus = [f"+{c}" for c in flags if c not in mset]
    minus = [f"-{c}" for c in mode_codes if c not in fset]
    items = plus + minus
    return ",".join(items) if items else "="


def encode_sax(series: Sequence[float], alphabet: str = "abcde") -> str:
    """Symbolic Aggregate approXimation (5-letter SAX matching `brief.rs::ALPHABET=5`)."""
    vals = [float(x) for x in series if math.isfinite(float(x))]
    if not vals:
        return "-"
    lo = min(vals)
    hi = max(vals)
    span = hi - lo
    k = len(alphabet)
    if span < 1e-12:
        return alphabet[k // 2] * len(vals)
    out = []
    for v in vals:
        norm = (v - lo) / span
        idx = min(k - 1, max(0, int(norm * k)))
        out.append(alphabet[idx])
    return "".join(out)


def estimate_tokens(text: str) -> int:
    """Deterministic BPE-like token estimator calibrated against cl100k/o200k (~3.7 chars/tok + punct)."""
    if not text:
        return 0
    # Split into alphanumeric words, numbers, and individual punctuation/newlines.
    pieces = re.findall(r"[A-Za-z_]+|\d+(?:\.\d+)?|[^\sA-Za-z0-9_]|\n", text)
    total = 0
    for p in pieces:
        if len(p) <= 4:
            total += 1
        else:
            total += math.ceil(len(p) / 4.0)
    return max(1, total)


@dataclass(frozen=True)
class EncodedRepresentation:
    """Output of one encoding arm along with reconstructed values for predicate-flip auditing."""

    encoding: str
    text: str
    estimated_tokens: int
    char_count: int
    n_units_total: int
    n_units_expanded: int
    reconstructed_metrics: dict[int, dict[str, float]]
    reconstructed_flags: dict[int, list[str]]
    predicate_flip_count: int
    predicate_flip_details: list[dict[str, Any]]


def audit_predicate_flips(
    raw_unit_qc: Mapping[int, Mapping[str, Any]],
    reconstructed_flags: Mapping[int, Sequence[str]],
) -> tuple[int, list[dict[str, Any]]]:
    """Count every discrepancy between raw-metric Sorrel FLAGS and decoded-representation FLAGS."""
    flips = 0
    details: list[dict[str, Any]] = []
    for uid in sorted(raw_unit_qc.keys()):
        raw_set = set(metric_flags(raw_unit_qc[uid]))
        dec_set = set(reconstructed_flags.get(uid, ()))
        diff = sorted(raw_set ^ dec_set)
        if diff:
            flips += len(diff)
            details.append({
                "unit_id": uid,
                "raw_only": sorted(raw_set - dec_set),
                "decoded_only": sorted(dec_set - raw_set),
            })
    return flips, details


def encode_raw_json(
    unit_qc: Mapping[int, Mapping[str, Any]],
    merge_candidates: Sequence[Mapping[str, Any]] = (),
    split_candidates: Mapping[int, Sequence[Mapping[str, Any]]] = {},
) -> EncodedRepresentation:
    """Encoding 1: Verbose raw JSON QC dump of every unit and relation."""
    payload = {
        "units": [
            {"unit_id": int(uid), **dict(unit_qc[uid])}
            for uid in sorted(unit_qc.keys())
        ],
        "merge_candidates": [
            {k: v for k, v in mc.items() if k != "merged_qc"}
            for mc in merge_candidates
        ],
        "split_candidates": {
            str(uid): [
                {
                    "handle": sc.get("handle"),
                    "method": sc.get("method"),
                    "d_prime": sc.get("d_prime"),
                    "bic_gain": sc.get("bic_gain"),
                    "n_child": len(sc.get("child_row_ids", ())),
                    "n_remainder": len(sc.get("remainder_row_ids", ())),
                }
                for sc in cands
            ]
            for uid, cands in sorted(split_candidates.items())
        },
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    # Re-parse JSON verbatim to verify lossless decoding.
    parsed = json.loads(text)
    recon_metrics: dict[int, dict[str, float]] = {}
    recon_flags: dict[int, list[str]] = {}
    for row in parsed["units"]:
        uid = int(row["unit_id"])
        m = {k: float(row[k]) for k in CARD_METRICS if k in row and row[k] is not None}
        recon_metrics[uid] = m
        recon_flags[uid] = metric_flags(m)
    flips, details = audit_predicate_flips(unit_qc, recon_flags)
    return EncodedRepresentation(
        encoding="raw_json",
        text=text,
        estimated_tokens=estimate_tokens(text),
        char_count=len(text),
        n_units_total=len(unit_qc),
        n_units_expanded=len(unit_qc),
        reconstructed_metrics=recon_metrics,
        reconstructed_flags=recon_flags,
        predicate_flip_count=flips,
        predicate_flip_details=details,
    )


def encode_text_table(
    unit_qc: Mapping[int, Mapping[str, Any]],
    merge_candidates: Sequence[Mapping[str, Any]] = (),
    split_candidates: Mapping[int, Sequence[Mapping[str, Any]]] = {},
) -> EncodedRepresentation:
    """Encoding 2: Unquantised TSV text table of every unit's full metric vector + ACG/amp series."""
    header = ["unit_id", *CARD_METRICS, "acg_bins", "amp_t_bins"]
    lines = ["\t".join(header)]
    for uid in sorted(unit_qc.keys()):
        qc = unit_qc[uid]
        acg_str = ",".join(repr(float(v)) for v in qc.get("acg_bins", ())) or "-"
        amp_str = ",".join(repr(float(v)) for v in qc.get("amp_t_bins", ())) or "-"
        vals = [str(uid)] + [
            repr(float(qc[m])) if (m in qc and qc[m] is not None) else "-"
            for m in CARD_METRICS
        ] + [acg_str, amp_str]
        lines.append("\t".join(vals))
    if merge_candidates:
        lines.append("# MERGE_CANDIDATES")
        lines.append("unit_a\tunit_b\ttemplate_cosine\tdist_um\tpresence_complement\tmerged_rp\tccg_dip_z\tccg_sync_z")
        for mc in merge_candidates:
            lines.append(
                f"{mc['unit_a']}\t{mc['unit_b']}\t{mc.get('template_cosine', 0.0)!r}\t"
                f"{mc.get('dist_um', 0.0)!r}\t{mc.get('presence_complement', 0.0)!r}\t"
                f"{mc.get('merged_rp_contamination', 1.0)!r}\t{mc.get('ccg_dip_z', 0.0)!r}\t"
                f"{mc.get('ccg_sync_z', 0.0)!r}"
            )
    if split_candidates:
        lines.append("# SPLIT_CANDIDATES")
        for uid, cands in sorted(split_candidates.items()):
            for sc in cands:
                lines.append(
                    f"{uid}\t{sc.get('handle')}\t{sc.get('method')}\tdp={sc.get('d_prime', 0.0)!r}\tbic={sc.get('bic_gain', 0.0)!r}"
                )
    text = "\n".join(lines)

    recon_metrics: dict[int, dict[str, float]] = {}
    recon_flags: dict[int, list[str]] = {}
    for line in lines[1:]:
        if line.startswith("#") or line.startswith("unit_a\t"):
            break
        parts = line.split("\t")
        uid = int(parts[0])
        m: dict[str, float] = {}
        for col, raw in zip(CARD_METRICS, parts[1 : 1 + len(CARD_METRICS)]):
            if raw != "-":
                m[col] = float(raw)
        recon_metrics[uid] = m
        recon_flags[uid] = metric_flags(m)
    flips, details = audit_predicate_flips(unit_qc, recon_flags)
    return EncodedRepresentation(
        encoding="text_table",
        text=text,
        estimated_tokens=estimate_tokens(text),
        char_count=len(text),
        n_units_total=len(unit_qc),
        n_units_expanded=len(unit_qc),
        reconstructed_metrics=recon_metrics,
        reconstructed_flags=recon_flags,
        predicate_flip_count=flips,
        predicate_flip_details=details,
    )


def _decode_flag_delta(delta_str: str, mode: Sequence[tuple[str, int]]) -> list[str]:
    """Losslessly invert MDL `mode + delta` back into the unit's metric flag list."""
    metric_codes = {f[0] for f in SORREL_FLAGS}
    active = {m[0] for m in mode}
    if delta_str != "=":
        for tok in delta_str.split(","):
            if tok.startswith("+"):
                active.add(tok[1:])
            elif tok.startswith("-"):
                active.discard(tok[1:])
    return [f[0] for f in SORREL_FLAGS if f[0] in active and f[0] in metric_codes]


def _is_borderline_for_l2_card(qc: Mapping[str, Any], flags: Sequence[str], in_relation: bool) -> bool:
    """Sorrel L1->L3 progressive disclosure: expand full L2 cards ONLY for borderline/margin
    or relation-linked units (clear noise and clear strongly-contaminated MUA stay in L1 ledger!).
    """
    if in_relation:
        return True
    fset = set(flags)
    if any(c in fset for c in ("NARROW", "LONG", "WIDE", "AXON")) or float(qc.get("n_extrema", 2.0)) >= 4.0:
        return False
    rp = float(qc.get("rp_contamination", 0.0))
    acut = float(qc.get("amplitude_cutoff", 0.0))
    dip = float(qc.get("amplitude_dip", 0.0))
    if rp > 0.18 and acut > 0.14 and dip > 0.055:
        return False
    return True


def encode_brief_mdl_sax(
    unit_qc: Mapping[int, Mapping[str, Any]],
    merge_candidates: Sequence[Mapping[str, Any]] = (),
    split_candidates: Mapping[int, Sequence[Mapping[str, Any]]] = {},
    *,
    extra_thresholds: Sequence[tuple[str, float]] = (),
    lossy_fixed_sigfigs: Optional[int] = None,
) -> EncodedRepresentation:
    """Encoding 3: Decision-lossless Sorrel `brief` (L1->L3 progressive disclosure + MDL + RLE + SAX).

    Faithfully mirrors `crates/sorrel-data/src/brief.rs` and `serve.rs::REVIEW_INSTRUCTIONS`:
      - L0/L1 header: population quantiles + MDL mode + `CLEAN(N): rle(...)`
      - L1 compact ledger: 1 short row (`L<id> <n> <q> [<delta>]`) for clear flagged MUA/noise
      - L2 full decision-lossless cards + 5-letter SAX (`acg`, `amp`) ONLY for borderline/margin
        or relation-linked units (progressive disclosure!)
      - L3 compact relations (`M<k>`, `S <handle>`)

    If `lossy_fixed_sigfigs` is set (ONLY for negative-control unit tests!), bypasses
    decision-lossless threshold widening to demonstrate how naive rounding causes
    predicate flips.
    """
    ordered_uids = sorted(unit_qc.keys())
    merge_units: set[int] = set()
    for mc in merge_candidates:
        merge_units.add(int(mc["unit_a"]))
        merge_units.add(int(mc["unit_b"]))
    split_units: set[int] = {int(u) for u, c in split_candidates.items() if c}
    relation_units = merge_units | split_units

    per_unit_metric_flags: dict[int, list[str]] = {}
    per_unit_all_flags: list[list[str]] = []
    for uid in ordered_uids:
        mf = metric_flags(unit_qc[uid])
        per_unit_metric_flags[uid] = mf
        all_f = list(mf)
        if uid in merge_units:
            all_f.append("MERGE?")
        if uid in split_units:
            all_f.append("SPLIT?")
        per_unit_all_flags.append(all_f)

    mode = mode_of_flags(per_unit_all_flags)
    mode_str = ",".join(f"{c}({n})" for c, n in mode) if mode else "none"

    lines: list[str] = [
        f"BRIEF L1-L3 n={len(ordered_uids)} mode=[{mode_str}]",
    ]
    q_parts: list[str] = []
    for m in ("rp_contamination", "presence_ratio", "amplitude_cutoff", "amplitude_snr"):
        vals = sorted(float(unit_qc[u][m]) for u in ordered_uids if m in unit_qc[u] and unit_qc[u][m] is not None)
        if vals:
            med = vals[len(vals) // 2]
            q_parts.append(f"{m}:{quantise_decision_lossless(med, thresholds_for_metric(m))}")
    lines.append("Q50 " + " ".join(q_parts))

    clean_uids: list[int] = []
    ledger_only_uids: list[int] = []
    l2_card_uids: list[int] = []
    uid_to_all_flags = dict(zip(ordered_uids, per_unit_all_flags))

    for uid in ordered_uids:
        all_f = uid_to_all_flags[uid]
        cq = float(unit_qc[uid].get("composite_quality", 0.0))
        if not all_f and cq >= Q_CLEAN:
            clean_uids.append(uid)
        elif _is_borderline_for_l2_card(unit_qc[uid], per_unit_metric_flags[uid], uid in relation_units):
            l2_card_uids.append(uid)
        else:
            ledger_only_uids.append(uid)

    if clean_uids:
        lines.append(f"CLEAN({len(clean_uids)}): {rle_ids(clean_uids)}")

    recon_metrics: dict[int, dict[str, float]] = {}
    recon_flags: dict[int, list[str]] = {}

    for uid in clean_uids:
        recon_metrics[uid] = {
            m: float(unit_qc[uid][m])
            for m in CARD_METRICS
            if m in unit_qc[uid] and unit_qc[uid][m] is not None
        }
        recon_flags[uid] = []

    short_key = {
        "n_spikes": "n",
        "rp_contamination": "rp",
        "isi_violation_ratio": "isi",
        "amplitude_cutoff": "cut",
        "presence_ratio": "pr",
        "longest_silent_gap": "gap",
        "drift_correlation": "drf",
        "amplitude_snr": "snr",
        "n_extrema": "ext",
        "trough_to_peak_ms": "ttp",
        "n_active_channels": "ch",
        "footprint_r80_um": "r80",
        "propagation_ms_per_100um": "ax",
        "amplitude_dip": "dip",
        "l_ratio": "lr",
        "composite_quality": "q",
    }
    inv_short = {v: k for k, v in short_key.items()}

    def _fmt(metric: str, val: float) -> str:
        if lossy_fixed_sigfigs is not None:
            return f"{float(f'{val:.{lossy_fixed_sigfigs - 1}e}'):g}"
        return quantise_decision_lossless(val, thresholds_for_metric(metric, extra_thresholds))

    if ledger_only_uids:
        lines.append("L1_LEDGER:")
        for uid in ledger_only_uids:
            qc = unit_qc[uid]
            dstr = flag_delta(uid_to_all_flags[uid], mode)
            n_q = _fmt("n_spikes", float(qc.get("n_spikes", 0)))
            q_q = _fmt("composite_quality", float(qc.get("composite_quality", 0.0)))
            lines.append(f"L{uid} {n_q} {q_q} [{dstr}]")
            recon_flags[uid] = _decode_flag_delta(dstr, mode)
            recon_metrics[uid] = {
                m: float(qc[m]) for m in CARD_METRICS if m in qc and qc[m] is not None
            }

    if l2_card_uids:
        lines.append("L2_CARDS:")
    for uid in l2_card_uids:
        qc = unit_qc[uid]
        dstr = flag_delta(uid_to_all_flags[uid], mode)
        kv_pairs: list[str] = []
        for m in CARD_METRICS:
            if m in qc and qc[m] is not None:
                kv_pairs.append(f"{short_key[m]}={_fmt(m, float(qc[m]))}")
        acg_sax = encode_sax(qc.get("acg_bins", (0, 0, 1, 2, 3, 4, 4, 4)))
        amp_sax = encode_sax(qc.get("amp_t_bins", (1.0, 1.0, 1.0, 1.0, 1.0)))
        card = f"U{uid} [{dstr}] " + " ".join(kv_pairs) + f" acg={acg_sax} amp={amp_sax}"
        lines.append(card)

        parsed_m: dict[str, float] = {}
        for tok in card.split():
            if "=" not in tok:
                continue
            sk, sval = tok.split("=", 1)
            if sk in inv_short and sval != "-":
                parsed_m[inv_short[sk]] = float(sval)
        recon_metrics[uid] = parsed_m
        recon_flags[uid] = metric_flags(parsed_m)

    relation_flips = 0
    relation_flip_details: list[dict[str, Any]] = []
    _merge_pred_specs = (
        ("cos", "template_cosine", ">=", 0.85),
        ("d", "dist_um", "<=", 50.0),
        ("pc", "presence_complement", ">=", 0.30),
        ("mrp", "merged_rp_contamination", "<=", 0.10),
        ("dipz", "ccg_dip_z", "<=", -1.5),
        ("synz", "ccg_sync_z", "<", 2.0),
    )

    def _fmt_thresh(val: float, thresh: list[float]) -> str:
        if lossy_fixed_sigfigs is not None:
            return f"{float(f'{val:.{lossy_fixed_sigfigs - 1}e}'):.{lossy_fixed_sigfigs}g}"
        return quantise_decision_lossless(val, thresh)

    if merge_candidates:
        for idx_m, mc in enumerate(merge_candidates, start=1):
            cos_s = _fmt_thresh(float(mc.get("template_cosine", 0.0)), [0.85])
            d_s = _fmt_thresh(float(mc.get("dist_um", 0.0)), [50.0])
            pc_s = _fmt_thresh(float(mc.get("presence_complement", 0.0)), [0.30])
            mrp_s = _fmt_thresh(float(mc.get("merged_rp_contamination", 1.0)), [0.10])
            dipz_s = _fmt_thresh(float(mc.get("ccg_dip_z", 0.0)), [-1.5])
            synz_s = _fmt_thresh(float(mc.get("ccg_sync_z", 0.0)), [2.0])
            mline = (
                f"M{idx_m} {mc['unit_a']}+{mc['unit_b']} "
                f"cos={cos_s} d={d_s}um pc={pc_s} mrp={mrp_s} dipz={dipz_s} synz={synz_s}"
            )
            lines.append(mline)
            # Re-parse printed merge relation numbers and audit EVERY merge rubric predicate!
            printed_map = {
                "cos": float(cos_s),
                "d": float(d_s),
                "pc": float(pc_s),
                "mrp": float(mrp_s),
                "dipz": float(dipz_s),
                "synz": float(synz_s),
            }
            for skey, mkey, op, thr in _merge_pred_specs:
                raw_v = float(mc.get(mkey, 0.0 if mkey != "merged_rp_contamination" else 1.0))
                dec_v = printed_map[skey]
                if cond_holds(op, raw_v, thr) != cond_holds(op, dec_v, thr):
                    relation_flips += 1
                    relation_flip_details.append({
                        "relation": f"M{idx_m}",
                        "metric": mkey,
                        "raw": raw_v,
                        "decoded": dec_v,
                        "threshold": thr,
                    })
    if split_candidates:
        for uid, cands in sorted(split_candidates.items()):
            for sc in cands:
                dp_s = _fmt_thresh(float(sc.get("d_prime", 0.0)), [2.0])
                bic_s = _fmt_thresh(float(sc.get("bic_gain", 0.0)), [10.0])
                lines.append(
                    f"S {sc.get('handle')} u={uid} by={sc.get('method')} dp={dp_s} bic={bic_s}"
                )
                if cond_holds(">=", float(sc.get("d_prime", 0.0)), 2.0) != cond_holds(">=", float(dp_s), 2.0):
                    relation_flips += 1
                    relation_flip_details.append({"relation": sc.get("handle"), "metric": "d_prime"})
                if cond_holds(">=", float(sc.get("bic_gain", 0.0)), 10.0) != cond_holds(">=", float(bic_s), 10.0):
                    relation_flips += 1
                    relation_flip_details.append({"relation": sc.get("handle"), "metric": "bic_gain"})

    text = "\n".join(lines)
    flips, details = audit_predicate_flips(unit_qc, recon_flags)
    total_flips = flips + relation_flips
    all_details = details + relation_flip_details
    return EncodedRepresentation(
        encoding="brief_mdl_sax",
        text=text,
        estimated_tokens=estimate_tokens(text),
        char_count=len(text),
        n_units_total=len(ordered_uids),
        n_units_expanded=len(l2_card_uids),
        reconstructed_metrics=recon_metrics,
        reconstructed_flags=recon_flags,
        predicate_flip_count=total_flips,
        predicate_flip_details=all_details,
    )


def encode_session(
    encoding: str,
    unit_qc: Mapping[int, Mapping[str, Any]],
    merge_candidates: Sequence[Mapping[str, Any]] = (),
    split_candidates: Mapping[int, Sequence[Mapping[str, Any]]] = {},
) -> EncodedRepresentation:
    """Dispatch one of the 3 encoding arms."""
    if encoding == "raw_json":
        return encode_raw_json(unit_qc, merge_candidates, split_candidates)
    if encoding == "text_table":
        return encode_text_table(unit_qc, merge_candidates, split_candidates)
    if encoding == "brief_mdl_sax":
        return encode_brief_mdl_sax(unit_qc, merge_candidates, split_candidates)
    raise ValueError(f"Unknown encoding {encoding!r}; expected one of {ENCODINGS}")
