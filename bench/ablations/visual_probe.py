"""Visual plot probe integration consuming Thread 3's offscreen PNG capability.

Supports two backends:
  1. Live Sorrel MCP / CLI offscreen plot (`sorrel call DIR probe "plot C"` with
     `SORREL_MCP_PLOTS=1`, invoking `crates/sorrel-data/src/probe_plot.rs`).
  2. Deterministic pure-Python indexed 640x480 PNG renderer faithfully matching
     `probe_plot.rs`'s exact 11-color palette and PNG chunk layout (`IHDR`/`PLTE`/`IDAT`/`IEND`),
     enabling reproducible offline CI verification without requiring a live GUI or GPU.
"""

from __future__ import annotations

import base64
import hashlib
import os
import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

PLOT_WIDTH = 640
PLOT_HEIGHT = 480

# Exact 13-color palette from `crates/sorrel-data/src/probe_plot.rs::PALETTE`.
PROBE_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 255, 255),  # 0 background
    (18, 33, 54),     # 1 ink
    (220, 228, 236),  # 2 grid
    (147, 161, 178),  # 3 grey
    (0, 114, 178),    # 4 blue (group 0)
    (213, 94, 0),     # 5 vermilion/red (group 1)
    (175, 217, 240),  # 6 light blue (group 0 SD band)
    (255, 210, 165),  # 7 light orange (group 1 SD band)
    (255, 240, 198),  # 8 zone (ISI refractory zone)
    (0, 128, 95),     # 9 green (censor line TC)
    (160, 68, 128),   # 10 purple
    (0, 60, 110),     # 11 dark blue
    (143, 49, 0),     # 12 dark red
)

@dataclass(frozen=True)
class VisualProbeArtifact:
    """Rendered PNG probe image with exact byte and vision-token accounting."""

    query: str
    backend: str
    width: int
    height: int
    png_bytes: bytes
    sha256: str
    vision_tokens: int

    def base64_data_uri(self) -> str:
        return "data:image/png;base64," + base64.b64encode(self.png_bytes).decode("ascii")


def estimate_vision_tokens(width: int = PLOT_WIDTH, height: int = PLOT_HEIGHT) -> int:
    """Estimate standard multimodal tile-based vision token cost for a PNG probe image.

    Follows standard 512x512 high-detail tile accounting: base 85 + 170 * ceil(w/512) * ceil(h/512).
    For 640x480: ceil(640/512)=2, ceil(480/512)=1 -> 85 + 170*2 = 425 vision tokens per plot.
    """
    tiles_x = max(1, (width + 511) // 512)
    tiles_y = max(1, (height + 511) // 512)
    return 85 + 170 * tiles_x * tiles_y


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def render_offscreen_plot_png(
    unit_id: int,
    qc: Mapping[str, Any],
    *,
    kind: str = "unit",
) -> VisualProbeArtifact:
    """Deterministic indexed 640x480 PNG plot mirroring `crates/sorrel-data/src/probe_plot.rs`."""
    w, h = PLOT_WIDTH, PLOT_HEIGHT
    # Each scanline starts with filter byte 0 + W palette indices.
    stride = w + 1
    buf = bytearray(stride * h)

    def dot(x: int, y: int, color: int) -> None:
        if 0 <= x < w and 0 <= y < h:
            buf[y * stride + 1 + x] = color

    def hline(x0: int, x1: int, y: int, color: int) -> None:
        if 0 <= y < h:
            lo = max(0, min(x0, x1))
            hi = min(w - 1, max(x0, x1))
            row_off = y * stride + 1
            for x in range(lo, hi + 1):
                buf[row_off + x] = color

    def vline(x: int, y0: int, y1: int, color: int) -> None:
        if 0 <= x < w:
            lo = max(0, min(y0, y1))
            hi = min(h - 1, max(y0, y1))
            for y in range(lo, hi + 1):
                buf[y * stride + 1 + x] = color

    def rect_fill(x0: int, y0: int, x1: int, y1: int, color: int) -> None:
        for y in range(max(0, y0), min(h, y1)):
            hline(x0, x1 - 1, y, color)

    # Panel A (top-left, matching `probe_plot.rs::waveforms`):
    # Peak channel centered at y=77, x in [54, 298], vertical amplitude scale +/- 19 px,
    # mean curve in BLUE (4), SD envelope in LIGHT_BLUE (6), midline/alignment in GRID (2).
    hline(54, 298, 77, 2)
    vline(139, 57, 97, 2)
    ttp = float(qc.get("trough_to_peak_ms", 0.45))
    n_ext = int(qc.get("n_extrema", 2))
    flat = float(qc.get("waveform_baseline_flatness", 0.05))
    prev_xy: Optional[tuple[int, int]] = None
    for k in range(120):
        t = k / 119.0
        if n_ext >= 4:
            amp = 0.85 * (1.0 if (k // 7) % 2 == 0 else -1.0) * (1.0 - 0.5 * abs(t - 0.5))
        else:
            trough_t = 0.35
            peak_t = min(0.85, trough_t + ttp * 0.25)
            amp = -1.0 * (2.71828 ** (-((t - trough_t) / 0.06) ** 2)) + 0.55 * (
                2.71828 ** (-((t - peak_t) / 0.09) ** 2)
            )
            # Pre-trough baseline oscillation artifact visibly rendered on Panel A when flatness > 0.25.
            if t < 0.22 and flat > 0.25:
                amp += flat * 0.95 * (1.0 if (k // 3) % 2 == 0 else -1.0)
        x = 54 + int(round(t * 244))
        y = 77 - int(round(max(-1.0, min(1.0, amp)) * 19))
        # Draw light-blue +/- SD envelope first, then blue mean curve on top (exact probe_plot.rs order).
        vline(x, max(56, y - 2), min(98, y + 2), 6)
        if prev_xy is not None:
            px, py = prev_xy
            steps = max(1, abs(x - px), abs(y - py))
            for s in range(steps + 1):
                dot(px + (x - px) * s // steps, py + (y - py) * s // steps, 4)
        else:
            dot(x, y, 4)
        prev_xy = (x, y)

    # Panel B (top-right, matching `probe_plot.rs::histogram`):
    # b.x = 369, b.y = 221, DX = 248, DY = 160, log10(ms) in [-1, 3].
    # Refractory zone (ZONE = 8) spans x in [369, x_rp] (default rp = 1.5 ms -> x_rp = 442).
    # Histogram bars use group color BLUE (4) — NEVER red-for-violations!
    bx, by, dx, dy = 369, 221, 248, 160
    x_rp = 442  # round(369 + ((log10(1.5) - (-1.0)) / 4.0) * 248)
    rect_fill(bx, by - dy, x_rp + 1, by, 8)
    hline(bx, bx + dx, by, 1)
    vline(bx, by - dy, by, 1)
    vline(385, by - dy, by, 9)   # TC censor line (GREEN)
    vline(x_rp, by - dy, by, 1)  # TR refractory line (INK)
    acg = list(qc.get("acg_bins", [0, 0, 3, 8, 12, 16, 17, 16, 15, 15, 14, 15]))
    max_acg = max(1.0, max(float(v) for v in acg))
    n_bins = max(1, len(acg))
    for i, val in enumerate(acg):
        bh = int(round((float(val) / max_acg) * (dy - 8)))
        if bh <= 0:
            continue
        if i < 2:
            # First 2 bins map inside [0.1 ms, 1.5 ms] refractory zone (`x in [372, 438]`).
            x0 = bx + 8 + i * 28
            bar_w = 18
        else:
            # Remaining bins span [1.5 ms, 1000 ms] outside the refractory zone.
            rem_idx = i - 2
            rem_cnt = max(1, n_bins - 2)
            slot = max(6, (dx - (x_rp - bx) - 10) // rem_cnt)
            x0 = x_rp + 6 + rem_idx * slot
            bar_w = max(4, slot - 2)
        rect_fill(x0, by - bh, min(bx + dx, x0 + bar_w), by, 4)

    # Panel C (bottom-left, matching `probe_plot.rs` PC scatter): x in [54, 302], y in [296, 456]
    hline(54, 302, 456, 1)
    vline(54, 296, 456, 1)
    dip = float(qc.get("amplitude_dip", 0.01))
    for k in range(24):
        offset = -24 if (dip > 0.05 and k % 2 == 0) else (24 if dip > 0.05 else 0)
        cx = 178 + offset + ((k * 37) % 19) - 9
        cy = 376 + ((k * 53) % 23) - 11
        dot(cx, cy, 4)

    # Panel D (bottom-right, matching `probe_plot.rs` amplitude over time): x in [369, 617], y in [296, 456]
    hline(369, 617, 456, 1)
    vline(369, 296, 456, 1)
    amp_t = list(qc.get("amp_t_bins", [1.0, 0.99, 1.01, 0.98, 1.0, 1.01, 0.99, 1.0, 0.98, 1.0]))
    amp_max = max(1.5, max(float(v) for v in amp_t))
    for i, v in enumerate(amp_t):
        x = 378 + int(i * (230 / max(1, len(amp_t) - 1)))
        y = 450 - int(round((float(v) / amp_max) * 145))
        for ddx in (-1, 0, 1):
            for ddy in (-1, 0, 1):
                dot(x + ddx, y + ddy, 4)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0)
    plte = b"".join(bytes(rgb) for rgb in PROBE_PALETTE)
    idat = zlib.compress(bytes(buf), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"PLTE", plte) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    return VisualProbeArtifact(
        query=f"plot {unit_id}" if kind == "unit" else f"plot-{kind} {unit_id}",
        backend="python_probe_plot_compat",
        width=w,
        height=h,
        png_bytes=png,
        sha256=hashlib.sha256(png).hexdigest(),
        vision_tokens=estimate_vision_tokens(w, h),
    )


def verify_png_bytes(png_bytes: bytes) -> tuple[bool, int, int]:
    """Validate PNG signature, IHDR width/height, and zlib-decompressible IDAT payload."""
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return False, 0, 0
    pos = 8
    width = 0
    height = 0
    idat_parts: list[bytes] = []
    saw_iend = False
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        crc_stored = struct.unpack(">I", png_bytes[pos + 8 + length : pos + 12 + length])[0]
        crc_calc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if crc_calc != crc_stored:
            return False, 0, 0
        if ctype == b"IHDR" and length == 13:
            width, height = struct.unpack(">II", cdata[:8])
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            saw_iend = True
            break
        pos += 12 + length
    if not saw_iend or width <= 0 or height <= 0 or not idat_parts:
        return False, 0, 0
    raw = zlib.decompress(b"".join(idat_parts))
    return len(raw) >= height * (width + 1), width, height


def _text_only_restriction_active(env: Optional[Mapping[str, str]] = None) -> bool:
    """Honor `SORREL_MCP_TEXT_ONLY` opt-out precedence (matching `crates/sorrel-data/src/serve.rs`)."""
    src = os.environ if env is None else env
    val = str(src.get("SORREL_MCP_TEXT_ONLY", "")).strip().lower()
    return val in {"1", "true", "yes", "on"}


def extract_png_visual_features(png_bytes: bytes) -> dict[str, Any]:
    """Decode actual indexed PNG pixels matching `crates/sorrel-data/src/probe_plot.rs`:

    - Panel A (top-left, `x in [54, 298]`, peak channel `y in [55, 99]`): raw waveform mean curve
      (`BLUE=4` / `RED=5`). Pre-trough baseline oscillation/multi-extrema artifact is detected from
      vertical excursion and direction reversals in `x in [54, 108]`.
    - Panel B (top-right, `x in [369, 617]`, `y in [61, 221]`): log-ISI histogram with shaded
      refractory zone (`ZONE=8`) and group-colored bars (`BLUE=4` / `RED=5`). Refractory violations
      are detected by group-bar pixels present INSIDE the shaded `ZONE=8` columns (NOT red color).
    """
    ok, w, h = verify_png_bytes(png_bytes)
    if not ok:
        raise ValueError("Invalid PNG bytes passed to extract_png_visual_features")
    pos = 8
    idat_parts: list[bytes] = []
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        if ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break
        pos += 12 + length
    raw = zlib.decompress(b"".join(idat_parts))
    stride = w + 1

    # 1. Panel B (top-right): locate shaded refractory zone (`ZONE=8`) dynamically, then count
    # group-colored histogram bar pixels (`BLUE=4` or `RED=5`) inside vs outside the refractory zone.
    bx0, bx1 = 369, min(617, w - 1)
    by0, by1 = 61, min(221, h - 1)
    zone_xs: list[int] = []
    for x in range(bx0, bx1 + 1):
        for y in range(by0, by1):
            if raw[y * stride + 1 + x] == 8:
                zone_xs.append(x)
                break
    zone_x_lo = min(zone_xs) if zone_xs else bx0
    zone_x_hi = max(zone_xs) if zone_xs else min(bx0 + 73, bx1)

    ref_bar_pixels = 0
    ref_max_bar_h = 0
    panel_b_max_bar_h = 0
    for x in range(bx0 + 1, bx1 + 1):
        col_top: Optional[int] = None
        col_cnt = 0
        for y in range(by0 + 1, by1):
            c = raw[y * stride + 1 + x]
            if c in (4, 5):
                col_cnt += 1
                if col_top is None:
                    col_top = y
        col_h = (by1 - col_top) if col_top is not None else 0
        if col_h > panel_b_max_bar_h:
            panel_b_max_bar_h = col_h
        if zone_x_lo <= x <= zone_x_hi:
            ref_bar_pixels += col_cnt
            if col_h > ref_max_bar_h:
                ref_max_bar_h = col_h

    has_ref_bar = ref_bar_pixels >= 12 and (
        ref_max_bar_h >= max(10, int(0.10 * max(1, panel_b_max_bar_h)))
    )

    # 2. Panel A (top-left): inspect peak channel (`y in [55, 99]`) curve pixels (`BLUE=4` / `RED=5`).
    ax0, ax_pre_end, ax1 = 54, min(108, w - 1), min(298, w - 1)
    ay0, ay1 = 55, min(99, h - 1)
    pre_col_ys: list[float] = []
    all_col_ys: list[float] = []
    for x in range(ax0, ax1 + 1):
        ys = [y for y in range(ay0, ay1 + 1) if raw[y * stride + 1 + x] in (4, 5)]
        if ys:
            ym = sum(ys) / len(ys)
            all_col_ys.append(ym)
            if x <= ax_pre_end:
                pre_col_ys.append(ym)

    pre_spread = (max(pre_col_ys) - min(pre_col_ys)) if len(pre_col_ys) >= 2 else 0.0
    total_spread = (max(all_col_ys) - min(all_col_ys)) if len(all_col_ys) >= 2 else 0.0
    reversals = 0
    prev_dir = 0
    for i in range(1, len(pre_col_ys)):
        dy_step = pre_col_ys[i] - pre_col_ys[i - 1]
        if abs(dy_step) < 1.5:
            continue
        cur_dir = 1 if dy_step > 0 else -1
        if prev_dir != 0 and cur_dir != prev_dir:
            reversals += 1
        prev_dir = cur_dir

    has_baseline_osc = (pre_spread >= 8.0) and (
        reversals >= 2 or (total_spread > 0.0 and pre_spread / total_spread >= 0.35)
    )

    return {
        "width": w,
        "height": h,
        "refractory_bar_pixels": ref_bar_pixels,
        "refractory_max_bar_height_px": ref_max_bar_h,
        "panel_b_max_bar_height_px": panel_b_max_bar_h,
        "pre_trough_spread_px": round(pre_spread, 2),
        "pre_trough_reversals": reversals,
        "has_refractory_violation_bar": has_ref_bar,
        "has_baseline_oscillation_artifact": has_baseline_osc,
    }


def invoke_sorrel_plot_probe(
    dataset_dir: Optional[Path],
    query: str,
    *,
    unit_id: int,
    qc: Mapping[str, Any],
    sorrel_bin: Optional[str] = None,
    timeout_s: float = 15.0,
) -> VisualProbeArtifact:
    """Invoke live Thread 3 `sorrel call DIR probe '{"q":"plot ..."}' --raw` when
    dataset_dir & binary exist, otherwise fall back cleanly to the deterministic
    `probe_plot.rs`-compatible renderer.

    Strictly honors `SORREL_MCP_TEXT_ONLY=1` (matching `crates/sorrel-data/src/serve.rs`):
    never strips an inherited text-only opt-out or emits PNGs while restricted.
    """
    if _text_only_restriction_active():
        raise PermissionError(
            "Visual plot probing is disabled because SORREL_MCP_TEXT_ONLY is enabled in the environment"
        )
    exe = sorrel_bin or os.environ.get("SORREL_BIN")
    if dataset_dir is not None and exe and Path(dataset_dir).exists():
        env = {**os.environ, "SORREL_MCP_PLOTS": "1"}
        try:
            import json

            proc = subprocess.run(
                [exe, "call", str(dataset_dir), "probe", json.dumps({"q": query}), "--raw"],
                env=env,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                # Extract base64 PNG from MCP JSON-RPC (--raw) or bare tool response.
                payload = json.loads(proc.stdout.decode("utf-8", errors="replace"))
                result = payload.get("result") if isinstance(payload, dict) else None
                content = (
                    result.get("content", [])
                    if isinstance(result, dict)
                    else payload.get("content", []) if isinstance(payload, dict) else []
                )
                for item in content:
                    if item.get("type") == "image" and item.get("mimeType") == "image/png":
                        raw_png = base64.b64decode(item["data"])
                        ok, w, h = verify_png_bytes(raw_png)
                        if ok:
                            return VisualProbeArtifact(
                                query=query,
                                backend="sorrel_live_probe_plot",
                                width=w,
                                height=h,
                                png_bytes=raw_png,
                                sha256=hashlib.sha256(raw_png).hexdigest(),
                                vision_tokens=estimate_vision_tokens(w, h),
                            )
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return render_offscreen_plot_png(unit_id=unit_id, qc=qc)
