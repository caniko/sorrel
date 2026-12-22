#!/usr/bin/env python3
"""Deterministic multi-scale electrophysiology fixture generator for `sorrel.sysbench/v1`.

Generates reproducible benchmark fixtures at three canonical recording scales
(plus a `--quick-smoke` scaled-down CI mode completing in <60 s):

  - Scale T   (Tetrode `.ntt` & Kilosort tetrode):
      Full: 4 ch, 30 kHz, 1 h (3600 s), 12 units, 750,000 spikes
      Generates `TT1.ntt`, equivalent `phy/` directory, `mclust/TT1.fet.1` &
      `mclust/TT1.clu.1`, optional MATLAB v7.3 `rez.mat` (when `h5py` is available),
      plus local NWB-Zarr v2 and NWB-HDF5 fixtures.
  - Scale NP1 (Neuropixels 1.0 Acute):
      Full: 384 ch, 30 kHz, 1 h (~82.94 GB logical raw `.dat`), 500 units, 10M spikes
      Configurable sparse/dense `.dat` so full-scale logical size is preserved while
      disk allocation can be capped (`--sparse-raw` / `--max-raw-gib`).
  - Scale NP2 (Neuropixels 2.0 Chronic/Long):
      Full: 384 or 768 ch (`--np2-channels`), 30 kHz, 3.5 h, 1,500 units, 40M spikes

Works with pure Python 3 standard library (automatically accelerated when `numpy` is
installed) and streams large `.npy`/`.ntt`/`.dat` outputs in bounded chunks so
40M-spike generation uses O(1) RAM.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - pure stdlib fallback
    np = None  # type: ignore

try:
    import h5py  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    h5py = None  # type: ignore


DEFAULT_SEED = 20261217
NTT_HEADER_SIZE = 16_384
NTT_RECORD_SIZE = 304
NTT_SAMPLE_OFFSET = 48
NTT_WAVEFORM_LEN = 32
NTT_CHANNELS = 4
TEMPLATE_LEN = 61
N_PCS = 3


@dataclass(frozen=True)
class ScaleConfig:
    name: str
    label: str
    n_channels: int
    sample_rate_hz: float
    duration_s: float
    n_units: int
    n_spikes: int
    n_pc_channels: int
    nwb_trace_s: float
    include_ntt_and_mclust: bool

    @property
    def n_samples(self) -> int:
        return int(round(self.duration_s * self.sample_rate_hz))

    @property
    def raw_dat_logical_bytes(self) -> int:
        return self.n_samples * self.n_channels * 2  # int16


def get_scale_configs(*, quick_smoke: bool, np2_channels: int = 384) -> dict[str, ScaleConfig]:
    if np2_channels not in (384, 768):
        raise ValueError(f"--np2-channels must be 384 or 768, got {np2_channels}")
    if quick_smoke:
        return {
            "T": ScaleConfig(
                name="T",
                label="Tetrode (.ntt & KS-tetrode) [quick-smoke]",
                n_channels=4,
                sample_rate_hz=30_000.0,
                duration_s=30.0,
                n_units=8,
                n_spikes=12_000,
                n_pc_channels=4,
                nwb_trace_s=2.0,
                include_ntt_and_mclust=True,
            ),
            "NP1": ScaleConfig(
                name="NP1",
                label="Neuropixels 1.0 Acute [quick-smoke]",
                n_channels=64,
                sample_rate_hz=30_000.0,
                duration_s=12.0,
                n_units=32,
                n_spikes=40_000,
                n_pc_channels=12,
                nwb_trace_s=2.0,
                include_ntt_and_mclust=False,
            ),
            "NP2": ScaleConfig(
                name="NP2",
                label="Neuropixels 2.0 Chronic [quick-smoke]",
                n_channels=64,
                sample_rate_hz=30_000.0,
                duration_s=20.0,
                n_units=64,
                n_spikes=80_000,
                n_pc_channels=12,
                nwb_trace_s=2.0,
                include_ntt_and_mclust=False,
            ),
        }

    return {
        "T": ScaleConfig(
            name="T",
            label="Tetrode (.ntt & KS-tetrode) 4 ch, 30 kHz, 1 h, 750k spikes",
            n_channels=4,
            sample_rate_hz=30_000.0,
            duration_s=3_600.0,
            n_units=12,
            n_spikes=750_000,
            n_pc_channels=4,
            nwb_trace_s=30.0,
            include_ntt_and_mclust=True,
        ),
        "NP1": ScaleConfig(
            name="NP1",
            label="Neuropixels 1.0 Acute 384 ch, 30 kHz, 1 h (~82.9 GB .dat), 500 units, 10M spikes",
            n_channels=384,
            sample_rate_hz=30_000.0,
            duration_s=3_600.0,
            n_units=500,
            n_spikes=10_000_000,
            n_pc_channels=12,
            nwb_trace_s=15.0,
            include_ntt_and_mclust=False,
        ),
        "NP2": ScaleConfig(
            name="NP2",
            label=(
                f"Neuropixels 2.0 Chronic {np2_channels} ch, 30 kHz, 3.5 h, "
                "1,500 units, 40M spikes"
            ),
            n_channels=np2_channels,
            sample_rate_hz=30_000.0,
            duration_s=12_600.0,
            n_units=1_500,
            n_spikes=40_000_000,
            n_pc_channels=12,
            nwb_trace_s=15.0,
            include_ntt_and_mclust=False,
        ),
    }


def _npy_header(descr: str, shape: tuple[int, ...]) -> bytes:
    """Build a NumPy `.npy` v1.0 header padded to 64-byte alignment."""
    shape_str = f"({shape[0]},)" if len(shape) == 1 else str(shape)
    header_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    header_bytes = header_dict.encode("latin1")
    # 10 bytes preamble: 6 magic + 2 version + 2 header_len
    pad_len = 64 - ((10 + len(header_bytes) + 1) % 64)
    if pad_len == 64:
        pad_len = 0
    padded = header_bytes + (b" " * pad_len) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded)) + padded


def _write_npy_bytes(path: Path, descr: str, shape: tuple[int, ...], raw: bytes) -> None:
    with open(path, "wb") as f:
        f.write(_npy_header(descr, shape))
        f.write(raw)


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _unit_waveform_shape(unit: int, n_samples: int) -> list[float]:
    """Deterministic biphasic extracellular action-potential waveform for a unit."""
    phase = 0.25 + (unit % 7) * 0.03
    width = 5.5 + (unit % 5) * 0.7
    peak_idx = int(n_samples * phase)
    out: list[float] = []
    for t in range(n_samples):
        dt = (t - peak_idx) / width
        # Negative trough followed by positive rebound (standard extracellular AP)
        val = -math.exp(-0.5 * dt * dt) + 0.42 * math.exp(-0.5 * ((dt - 1.55) / 1.35) ** 2)
        out.append(val)
    return out


def _generate_probe_geometry(n_channels: int) -> list[tuple[float, float]]:
    """Generate realistic Neuropixels / tetrode 2D electrode coordinates (um)."""
    if n_channels == 4:
        return [(0.0, 0.0), (25.0, 0.0), (0.0, 25.0), (25.0, 25.0)]
    # Neuropixels staggered two-column geometry (4 shanks for 768 ch)
    coords: list[tuple[float, float]] = []
    per_shank = 384
    for ch in range(n_channels):
        shank = ch // per_shank
        local = ch % per_shank
        row = local // 2
        col = local % 2
        x = shank * 250.0 + (col * 32.0 + (16.0 if (row % 2) == 1 else 0.0))
        y = row * 20.0
        coords.append((x, y))
    return coords


def _write_raw_dat(
    path: Path,
    cfg: ScaleConfig,
    seed: int,
    *,
    sparse_raw: bool,
    max_raw_gib: float,
) -> tuple[int, int, bool]:
    """Create `recording.dat` (headerless interleaved int16).

    In sparse mode, truncates to the exact logical size (`n_samples * n_channels * 2`)
    and populates deterministic non-zero signal blocks across the start, middle, and
    sampled time windows (bounded by `max_raw_gib`) so trace window reads and raw
    waveform extraction observe realistic non-zero int16 signal while keeping NVMe
    allocation bounded on multi-hundred-GB scales.
    """
    logical_bytes = cfg.raw_dat_logical_bytes
    max_alloc_bytes = int(max(0.01, max_raw_gib) * (1024**3))
    if not sparse_raw:
        use_sparse = False
    else:
        use_sparse = True
    # Precompute a 1-second deterministic synthetic noise+spike tile (capped at 8 MiB)
    frame_bytes = cfg.n_channels * 2
    tile_frames = min(cfg.n_samples, max(1024, min(int(cfg.sample_rate_hz), (8 * 1024 * 1024) // max(1, frame_bytes))))
    tile_vals = array.array("h")
    st = _splitmix64(seed ^ (cfg.n_channels << 16))
    # Fast deterministic LCG noise (-120..+120 ADC counts) with periodic synthetic spikes
    n_elems = tile_frames * cfg.n_channels
    if np is not None:
        rng = np.random.default_rng(seed ^ cfg.n_channels)
        arr = rng.integers(-90, 91, size=(tile_frames, cfg.n_channels), dtype=np.int16)
        # Inject subtle deterministic spike deflections every 150 frames
        for s_idx in range(50, tile_frames - 20, 150):
            ch0 = (s_idx // 150) % cfg.n_channels
            arr[s_idx, ch0] = -420
            arr[s_idx + 1, ch0] = -260
            arr[s_idx + 2, ch0] = 180
        tile_bytes = arr.tobytes()
    else:
        buf = [0] * n_elems
        for i in range(n_elems):
            st = (st * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            buf[i] = int(((st >> 48) % 181)) - 90
        for s_idx in range(50, tile_frames - 20, 150):
            ch0 = (s_idx // 150) % cfg.n_channels
            base = s_idx * cfg.n_channels + ch0
            buf[base] = -420
            buf[base + cfg.n_channels] = -260
            buf[base + 2 * cfg.n_channels] = 180
        tile_vals.fromlist(buf)
        if sys.byteorder != "little":
            tile_vals.byteswap()
        tile_bytes = tile_vals.tobytes()

    with open(path, "wb") as f:
        if not use_sparse:
            written = 0
            while written < logical_bytes:
                chunk = tile_bytes if (logical_bytes - written) >= len(tile_bytes) else tile_bytes[: logical_bytes - written]
                f.write(chunk)
                written += len(chunk)
        else:
            f.truncate(logical_bytes)
            # Populate evenly spaced windows across the recording bounded by max_raw_gib.
            budget = min(logical_bytes, max_alloc_bytes)
            n_windows = max(1, min(32, budget // max(1, len(tile_bytes))))
            window_bytes = min(len(tile_bytes), max(frame_bytes, budget // n_windows))
            # Align window_bytes to frame_bytes
            window_bytes = (window_bytes // frame_bytes) * frame_bytes
            if window_bytes > 0:
                for w in range(n_windows):
                    if n_windows == 1:
                        off = 0
                    else:
                        max_off = max(0, logical_bytes - window_bytes)
                        raw_off = (max_off * w) // (n_windows - 1)
                        off = (raw_off // frame_bytes) * frame_bytes
                    f.seek(off)
                    f.write(tile_bytes[:window_bytes])

    st_file = path.stat()
    allocated_bytes = getattr(st_file, "st_blocks", 0) * 512
    return st_file.st_size, allocated_bytes, use_sparse


def _write_phy_and_collect_summary(
    phy_dir: Path,
    cfg: ScaleConfig,
    seed: int,
    *,
    sparse_raw: bool,
    max_raw_gib: float,
    skip_pc_features: bool,
) -> dict[str, Any]:
    """Write a complete Kilosort/Phy directory streaming spike arrays in bounded chunks."""
    phy_dir.mkdir(parents=True, exist_ok=True)
    n_ch = cfg.n_channels
    k = cfg.n_units
    n_spikes = cfg.n_spikes
    n_samples = cfg.n_samples
    n_pc_ch = min(cfg.n_pc_channels, n_ch)

    # 1. params.py
    params_text = (
        "dat_path = 'recording.dat'\n"
        f"n_channels_dat = {n_ch}\n"
        "dtype = 'int16'\n"
        "offset = 0\n"
        f"sample_rate = {cfg.sample_rate_hz:.1f}\n"
        "hp_filtered = False\n"
    )
    (phy_dir / "params.py").write_text(params_text, encoding="utf-8")

    # 2. recording.dat
    raw_logical, raw_alloc, is_sparse = _write_raw_dat(
        phy_dir / "recording.dat",
        cfg,
        seed,
        sparse_raw=sparse_raw,
        max_raw_gib=max_raw_gib,
    )

    # 3. Probe geometry, channel map, whitening matrices
    coords = _generate_probe_geometry(n_ch)
    ch_map = array.array("i", range(n_ch))
    ch_pos = array.array("f")
    for x, y in coords:
        ch_pos.append(x)
        ch_pos.append(y)
    if sys.byteorder != "little":
        ch_map.byteswap()
        ch_pos.byteswap()
    _write_npy_bytes(phy_dir / "channel_map.npy", "<i4", (n_ch,), ch_map.tobytes())
    _write_npy_bytes(phy_dir / "channel_positions.npy", "<f4", (n_ch, 2), ch_pos.tobytes())

    w_mat = array.array("d", [0.0] * (n_ch * n_ch))
    for i in range(n_ch):
        w_mat[i * n_ch + i] = 1.0
    if sys.byteorder != "little":
        w_mat.byteswap()
    w_bytes = w_mat.tobytes()
    _write_npy_bytes(phy_dir / "whitening_mat.npy", "<f8", (n_ch, n_ch), w_bytes)
    _write_npy_bytes(phy_dir / "whitening_mat_inv.npy", "<f8", (n_ch, n_ch), w_bytes)

    # 4. Templates (K, 61, n_ch) float32 + similar_templates (K, K) float32 + pc_feature_ind (K, n_pc_ch) uint32
    peak_channels = [(u * max(1, n_ch // max(1, min(k, n_ch)))) % n_ch for u in range(k)]
    pc_ind = array.array("I")
    for u in range(k):
        pk = peak_channels[u]
        start_ch = max(0, min(n_ch - n_pc_ch, pk - n_pc_ch // 2))
        for offset in range(n_pc_ch):
            pc_ind.append(start_ch + offset)
    if sys.byteorder != "little":
        pc_ind.byteswap()
    _write_npy_bytes(phy_dir / "pc_feature_ind.npy", "<u4", (k, n_pc_ch), pc_ind.tobytes())

    # Write templates.npy in per-unit slices so even 1500 x 61 x 768 stays low-RAM.
    with open(phy_dir / "templates.npy", "wb") as ft:
        ft.write(_npy_header("<f4", (k, TEMPLATE_LEN, n_ch)))
        for u in range(k):
            wf = _unit_waveform_shape(u, TEMPLATE_LEN)
            pk = peak_channels[u]
            amp_scale = 8.0 + (u % 11) * 1.2
            # Spatial decay across neighboring channels
            spatial = [0.0] * n_ch
            for ch in range(max(0, pk - 4), min(n_ch, pk + 5)):
                dist = abs(ch - pk)
                spatial[ch] = amp_scale * math.exp(-0.45 * dist * dist)
            unit_arr = array.array("f", [0.0] * (TEMPLATE_LEN * n_ch))
            for t_idx in range(TEMPLATE_LEN):
                wval = wf[t_idx]
                row_off = t_idx * n_ch
                for ch in range(max(0, pk - 4), min(n_ch, pk + 5)):
                    unit_arr[row_off + ch] = wval * spatial[ch]
            if sys.byteorder != "little":
                unit_arr.byteswap()
            ft.write(unit_arr.tobytes())

    # similar_templates.npy (K, K) float32
    with open(phy_dir / "similar_templates.npy", "wb") as fs:
        fs.write(_npy_header("<f4", (k, k)))
        for u in range(k):
            row = array.array("f", [0.0] * k)
            pku = peak_channels[u]
            for v in range(k):
                if u == v:
                    row[v] = 1.0
                else:
                    d = abs(pku - peak_channels[v])
                    if d <= 6:
                        row[v] = max(0.0, 0.92 * math.exp(-0.25 * d * d))
            if sys.byteorder != "little":
                row.byteswap()
            fs.write(row.tobytes())

    # 5. Stream spike_times.npy, spike_clusters.npy, spike_templates.npy, amplitudes.npy, pc_features.npy
    # Ensure spike times are monotonically non-decreasing across the full recording span,
    # with realistic per-unit refractory spacing (by stepping global time uniformly + jitter).
    chunk_size = 100_000
    usable_samples = max(n_spikes + 128, n_samples - 128)
    step = usable_samples / max(1, n_spikes)

    # Track per-unit spike times (only for small/medium NWB export) or sample for NWB
    nwb_max_sample = int(round(cfg.nwb_trace_s * cfg.sample_rate_hz))
    nwb_unit_spikes: list[list[float]] = [[] for _ in range(k)]
    unit_counts = [0] * k

    st_file = open(phy_dir / "spike_times.npy", "wb")
    sc_file = open(phy_dir / "spike_clusters.npy", "wb")
    sp_file = open(phy_dir / "spike_templates.npy", "wb")
    am_file = open(phy_dir / "amplitudes.npy", "wb")
    pc_file = None if skip_pc_features else open(phy_dir / "pc_features.npy", "wb")

    try:
        st_file.write(_npy_header("<i8", (n_spikes,)))
        sc_file.write(_npy_header("<u4", (n_spikes,)))
        sp_file.write(_npy_header("<u4", (n_spikes,)))
        am_file.write(_npy_header("<f4", (n_spikes,)))
        if pc_file is not None:
            pc_file.write(_npy_header("<f4", (n_spikes, N_PCS, n_pc_ch)))

        # Precompute per-unit base amplitude and bimodal flag
        base_amps = [10.0 + (u % 19) * 0.75 for u in range(k)]
        bimodal = [(u % 5 == 0) for u in range(k)]

        rng_state = _splitmix64(seed ^ (n_spikes << 8) ^ k)
        prev_t = 64

        for start in range(0, n_spikes, chunk_size):
            cnt = min(chunk_size, n_spikes - start)
            if np is not None:
                # Vectorized chunk generation with deterministic per-chunk seed
                crng = np.random.default_rng(seed + start + k * 31)
                idx = np.arange(start, start + cnt, dtype=np.float64)
                base_t = 64.0 + idx * step
                jitter = crng.uniform(0.0, max(1.0, step * 0.7), size=cnt)
                times_arr = np.maximum.accumulate(np.floor(base_t + jitter).astype(np.int64))
                if start > 0 and times_arr[0] < prev_t:
                    times_arr = np.maximum(times_arr, prev_t)
                times_arr = np.clip(times_arr, 64, n_samples - 64)
                prev_t = int(times_arr[-1])

                # Stratified deterministic unit assignment so every unit has >= ~n_spikes/k spikes
                # while maintaining realistic inter-unit interleaving & refractory gaps.
                perm = (np.arange(start, start + cnt, dtype=np.uint32) * np.uint32(2654435761)) >> np.uint32(16)
                clusters_arr = (perm % np.uint32(k)).astype(np.uint32)

                u_base = np.array(base_amps, dtype=np.float32)[clusters_arr]
                noise = crng.normal(0.0, 0.85, size=cnt).astype(np.float32)
                bi_mask = (clusters_arr % 5 == 0) & ((np.arange(start, start + cnt) & 1) == 1)
                amps_arr = np.maximum(1.0, u_base + noise + np.where(bi_mask, 4.5, 0.0)).astype(np.float32)

                st_file.write(times_arr.astype("<i8").tobytes())
                sc_file.write(clusters_arr.astype("<u4").tobytes())
                sp_file.write(clusters_arr.astype("<u4").tobytes())
                am_file.write(amps_arr.astype("<f4").tobytes())

                # Accumulate counts & NWB window spikes
                binc = np.bincount(clusters_arr, minlength=k)
                for u in range(k):
                    unit_counts[u] += int(binc[u])
                in_nwb = times_arr < nwb_max_sample
                if np.any(in_nwb):
                    t_sub = times_arr[in_nwb] / cfg.sample_rate_hz
                    c_sub = clusters_arr[in_nwb]
                    for tv, cv in zip(t_sub.tolist(), c_sub.tolist()):
                        nwb_unit_spikes[cv].append(tv)

                if pc_file is not None:
                    # (cnt, 3, n_pc_ch) float32 with unit-clustered PC centroids + Gaussian scatter
                    c_f = clusters_arr.astype(np.float32)
                    pc = crng.normal(0.0, 1.0, size=(cnt, N_PCS, n_pc_ch)).astype(np.float32)
                    pc[:, 0, 0] += (c_f % 17.0) * 1.5 - 12.0
                    pc[:, 1, 0] += ((c_f // 17.0) % 13.0) * 1.3 - 8.0
                    pc[:, 2, 0] += (amps_arr - u_base) * 0.6
                    pc_file.write(pc.astype("<f4").tobytes())
            else:
                t_arr = array.array("q")
                c_arr = array.array("I")
                a_arr = array.array("f")
                pc_arr = array.array("f") if pc_file is not None else None

                max_t = n_samples - 64
                jitter_mod = max(1, int(step * 0.7))
                for offset in range(cnt):
                    i = start + offset
                    rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
                    raw_t = 64 + int(i * step) + int((rng_state >> 40) % jitter_mod)
                    if raw_t < prev_t:
                        raw_t = prev_t
                    if raw_t > max_t:
                        raw_t = max_t
                    prev_t = raw_t
                    t_arr.append(raw_t)

                    cid = (((i * 2654435761) & 0xFFFFFFFF) >> 16) % k
                    c_arr.append(cid)
                    unit_counts[cid] += 1

                    # Deterministic pseudo-normal in [-2, 2] via sum of 3 uniforms
                    u1 = ((rng_state >> 16) & 0xFF) / 255.0
                    u2 = ((rng_state >> 24) & 0xFF) / 255.0
                    u3 = ((rng_state >> 32) & 0xFF) / 255.0
                    noise = (u1 + u2 + u3 - 1.5) * 1.4
                    shift = 4.5 if (bimodal[cid] and (i & 1) == 1) else 0.0
                    amp = max(1.0, base_amps[cid] + noise + shift)
                    a_arr.append(amp)

                    if raw_t < nwb_max_sample:
                        nwb_unit_spikes[cid].append(raw_t / cfg.sample_rate_hz)

                    if pc_arr is not None:
                        c0 = (cid % 17) * 1.5 - 12.0
                        c1 = ((cid // 17) % 13) * 1.3 - 8.0
                        c2 = (amp - base_amps[cid]) * 0.6
                        for pc_i in range(N_PCS):
                            for ch_i in range(n_pc_ch):
                                base_v = c0 if (pc_i == 0 and ch_i == 0) else (
                                    c1 if (pc_i == 1 and ch_i == 0) else (
                                        c2 if (pc_i == 2 and ch_i == 0) else 0.0
                                    )
                                )
                                jitter_v = (((rng_state >> ((pc_i * 7 + ch_i * 3) % 48)) & 0x3F) / 63.0 - 0.5) * 1.8
                                pc_arr.append(base_v + jitter_v)

                if sys.byteorder != "little":
                    t_arr.byteswap()
                    c_arr.byteswap()
                    a_arr.byteswap()
                    if pc_arr is not None:
                        pc_arr.byteswap()

                st_file.write(t_arr.tobytes())
                c_bytes = c_arr.tobytes()
                sc_file.write(c_bytes)
                sp_file.write(c_bytes)
                am_file.write(a_arr.tobytes())
                if pc_file is not None and pc_arr is not None:
                    pc_file.write(pc_arr.tobytes())
    finally:
        st_file.close()
        sc_file.close()
        sp_file.close()
        am_file.close()
        if pc_file is not None:
            pc_file.close()

    # 6. cluster_group.tsv
    lines = ["cluster_id\tgroup\n"]
    for u in range(k):
        grp = "good" if (u % 3 == 0) else ("mua" if (u % 3 == 1) else "unsorted")
        lines.append(f"{u}\t{grp}\n")
    (phy_dir / "cluster_group.tsv").write_text("".join(lines), encoding="utf-8")

    return {
        "phy_dir": str(phy_dir),
        "raw_dat_logical_bytes": raw_logical,
        "raw_dat_allocated_bytes": raw_alloc,
        "raw_dat_sparse": is_sparse,
        "pc_features_generated": not skip_pc_features,
        "unit_counts": unit_counts,
        "nwb_unit_spikes": nwb_unit_spikes,
        "coords": coords,
    }


def _write_ntt_and_mclust(
    scale_dir: Path,
    phy_dir: Path,
    cfg: ScaleConfig,
    seed: int,
) -> dict[str, Any]:
    """Generate Neuralynx `TT1.ntt`, MClust `TT1.fet.1` & `TT1.clu.1`, and optional MATLAB v7.3 `rez.mat`."""
    ntt_path = scale_dir / "TT1.ntt"
    mclust_dir = scale_dir / "mclust"
    mclust_dir.mkdir(parents=True, exist_ok=True)
    fet_path = mclust_dir / "TT1.fet.1"
    clu_path = mclust_dir / "TT1.clu.1"

    header_str = (
        "######## Neuralynx Data File Header\r\n"
        "-RecordSize 304\r\n"
        "-NumADChannels 4\r\n"
        "-WaveformLength 32\r\n"
        f"-SamplingFrequency {int(cfg.sample_rate_hz)}\r\n"
        "-ADBitVolts 0.000001\r\n"
        "-InputInverted True\r\n"
        "-AlignmentPt 8\r\n"
    ).encode("ascii")
    header_padded = header_str + b"\x00" * (NTT_HEADER_SIZE - len(header_str))

    # Precompute 32x4 int16 waveform templates per tetrode unit
    unit_wfs: list[list[list[int]]] = []
    for u in range(cfg.n_units):
        shape32 = _unit_waveform_shape(u, NTT_WAVEFORM_LEN)
        ch_gains = [
            180.0 + ((u * 47 + ch * 83) % 260) for ch in range(NTT_CHANNELS)
        ]
        mat: list[list[int]] = []
        for s in range(NTT_WAVEFORM_LEN):
            row = [max(-32000, min(32000, int(round(shape32[s] * ch_gains[ch])))) for ch in range(NTT_CHANNELS)]
            mat.append(row)
        unit_wfs.append(mat)

    # Read spike_times.npy and spike_clusters.npy from phy_dir so TT1.ntt & MClust match phy 1-for-1!
    with open(phy_dir / "spike_times.npy", "rb") as fst:
        magic = fst.read(8)
        assert magic[:6] == b"\x93NUMPY"
        hlen = struct.unpack("<H", fst.read(2))[0]
        fst.seek(10 + hlen)
        raw_times = fst.read()
    with open(phy_dir / "spike_clusters.npy", "rb") as fsc:
        fsc.read(8)
        hlen2 = struct.unpack("<H", fsc.read(2))[0]
        fsc.seek(10 + hlen2)
        raw_clusters = fsc.read()

    times_arr = array.array("q")
    times_arr.frombytes(raw_times)
    clusters_arr = array.array("I")
    clusters_arr.frombytes(raw_clusters)
    if sys.byteorder != "little":
        times_arr.byteswap()
        clusters_arr.byteswap()

    n_spikes = len(times_arr)
    us_per_sample = 1_000_000.0 / cfg.sample_rate_hz
    reserved = b"\x00" * (NTT_SAMPLE_OFFSET - 8)
    # Pre-pack base waveform bytes per unit + small deterministic jitter
    rng_state = _splitmix64(seed ^ 0x4E5454)

    with open(ntt_path, "wb") as fntt, open(fet_path, "w", encoding="ascii") as ffet, open(
        clu_path, "w", encoding="ascii"
    ) as fclu:
        fntt.write(header_padded)
        # 13 features: Peak1..4, Energy1..4, Valley1..4, Timestamp (standard MClust/KlustaKwik .fet format)
        ffet.write("13\n")
        fclu.write(f"{cfg.n_units}\n")

        # Write in buffered chunks for speed
        ntt_buf = bytearray()
        fet_lines: list[str] = []
        clu_lines: list[str] = []
        flush_every = 4096

        for i in range(n_spikes):
            ts_samples = times_arr[i]
            cid = clusters_arr[i] % cfg.n_units
            ts_us = int(round(ts_samples * us_per_sample))

            rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            scale_jitter = 0.92 + (((rng_state >> 48) & 0xFF) / 255.0) * 0.16

            ntt_buf.extend(struct.pack("<Q", ts_us))
            ntt_buf.extend(reserved)
            wf = unit_wfs[cid]
            peaks = [-32768] * 4
            valleys = [32767] * 4
            energies = [0] * 4
            sample_vals = array.array("h")
            for s in range(NTT_WAVEFORM_LEN):
                row = wf[s]
                for ch in range(4):
                    v = max(-32000, min(32000, int(row[ch] * scale_jitter)))
                    sample_vals.append(v)
                    if v > peaks[ch]:
                        peaks[ch] = v
                    if v < valleys[ch]:
                        valleys[ch] = v
                    energies[ch] += v * v
            if sys.byteorder != "little":
                sample_vals.byteswap()
            ntt_buf.extend(sample_vals.tobytes())

            e_sqrt = [int(math.isqrt(e)) for e in energies]
            fet_lines.append(
                f"{peaks[0]} {peaks[1]} {peaks[2]} {peaks[3]} "
                f"{e_sqrt[0]} {e_sqrt[1]} {e_sqrt[2]} {e_sqrt[3]} "
                f"{valleys[0]} {valleys[1]} {valleys[2]} {valleys[3]} {ts_samples}\n"
            )
            clu_lines.append(f"{cid + 1}\n")

            if len(clu_lines) >= flush_every:
                fntt.write(ntt_buf)
                ntt_buf.clear()
                ffet.writelines(fet_lines)
                fet_lines.clear()
                fclu.writelines(clu_lines)
                clu_lines.clear()

        if ntt_buf:
            fntt.write(ntt_buf)
        if fet_lines:
            ffet.writelines(fet_lines)
        if clu_lines:
            fclu.writelines(clu_lines)

    # Optional MATLAB v7.3 rez.mat (requires h5py)
    rez_path = scale_dir / "rez.mat"
    rez_status = "skipped_missing_h5py"
    if h5py is not None and np is not None:
        # MATLAB v7.3 stores st3 as column-major (n_cols, n_spikes) float64 with 1-based times & templates
        st3_mat = np.zeros((5, n_spikes), dtype=np.float64)
        st3_mat[0, :] = np.frombuffer(raw_times, dtype="<i8").astype(np.float64) + 1.0
        st3_mat[1, :] = np.frombuffer(raw_clusters, dtype="<u4").astype(np.float64) + 1.0
        coords = _generate_probe_geometry(cfg.n_channels)
        xc = np.array([c[0] for c in coords], dtype=np.float64)
        yc = np.array([c[1] for c in coords], dtype=np.float64)
        with h5py.File(rez_path, "w") as hf:
            rez_g = hf.create_group("rez")
            rez_g.create_dataset("st3", data=st3_mat)
            rez_g.create_dataset("xc", data=xc)
            rez_g.create_dataset("yc", data=yc)
            ops = rez_g.create_group("ops")
            ops.create_dataset("fs", data=np.array([[cfg.sample_rate_hz]], dtype=np.float64))
            ops.create_dataset("Nchan", data=np.array([[float(cfg.n_channels)]], dtype=np.float64))
            # MATLAB stores strings as uint16 code units
            fb = str((phy_dir / "recording.dat").resolve()).encode("utf-16-le")
            ops.create_dataset("fbinary", data=np.frombuffer(fb, dtype="<u2"))
        rez_status = "generated"

    return {
        "ntt_path": str(ntt_path),
        "ntt_bytes": ntt_path.stat().st_size,
        "mclust_fet_path": str(fet_path),
        "mclust_clu_path": str(clu_path),
        "rez_mat_path": str(rez_path) if rez_status == "generated" else None,
        "rez_mat_status": rez_status,
    }


def _write_zarr_array(
    root: Path,
    rel: str,
    zmeta: dict[str, Any],
    *,
    shape: list[int],
    chunks: list[int],
    dtype: str,
    fill_value: Any,
    attrs: dict[str, Any],
    chunk_blobs: dict[str, bytes],
) -> None:
    arr_dir = root / rel
    arr_dir.mkdir(parents=True, exist_ok=True)
    zarray = {
        "chunks": chunks,
        "compressor": None,
        "dtype": dtype,
        "fill_value": fill_value,
        "filters": None,
        "order": "C",
        "shape": shape,
        "zarr_format": 2,
    }
    (arr_dir / ".zarray").write_text(json.dumps(zarray, indent=2), encoding="utf-8")
    (arr_dir / ".zattrs").write_text(json.dumps(attrs, indent=2), encoding="utf-8")
    zmeta[f"{rel}/.zarray"] = zarray
    zmeta[f"{rel}/.zattrs"] = attrs
    for key, blob in chunk_blobs.items():
        (arr_dir / key).write_bytes(blob)


def _write_zarr_group(
    root: Path,
    rel: str,
    zmeta: dict[str, Any],
    attrs: dict[str, Any] | None = None,
) -> None:
    gdir = root if not rel else (root / rel)
    gdir.mkdir(parents=True, exist_ok=True)
    zgroup = {"zarr_format": 2}
    (gdir / ".zgroup").write_text(json.dumps(zgroup, indent=2), encoding="utf-8")
    prefix = "" if not rel else f"{rel}/"
    zmeta[f"{prefix}.zgroup"] = zgroup
    if attrs is not None:
        (gdir / ".zattrs").write_text(json.dumps(attrs, indent=2), encoding="utf-8")
        zmeta[f"{prefix}.zattrs"] = attrs


def _write_nwb_zarr(
    zarr_dir: Path,
    cfg: ScaleConfig,
    nwb_unit_spikes: list[list[float]],
    coords: list[tuple[float, float]],
    seed: int,
) -> dict[str, Any]:
    """Write a complete local NWB-Zarr v2 store in pure Python stdlib (no `zarr`/`blosc` needed).

    Includes both `/acquisition/ElectricalSeriesRaw` (1-second chunked int16 trace)
    and `/units` (`id`, `spike_times`, `spike_times_index`), plus consolidated `.zmetadata`.
    """
    if zarr_dir.exists():
        shutil.rmtree(zarr_dir)
    zarr_dir.mkdir(parents=True, exist_ok=True)

    zmeta: dict[str, Any] = {}
    root_obj_id = f"sorrel-sysbench-{cfg.name.lower()}-root"
    _write_zarr_group(
        zarr_dir,
        "",
        zmeta,
        {
            "namespace": "core",
            "neurodata_type": "NWBFile",
            "nwb_version": "2.7.0",
            "object_id": root_obj_id,
        },
    )
    _write_zarr_group(zarr_dir, "acquisition", zmeta)
    _write_zarr_group(
        zarr_dir,
        "acquisition/ElectricalSeriesRaw",
        zmeta,
        {
            "comments": "synthetic sysbench trace",
            "description": f"Scale {cfg.name} synthetic ElectricalSeries",
            "namespace": "core",
            "neurodata_type": "ElectricalSeries",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-es",
        },
    )

    n_ch = cfg.n_channels
    sr = cfg.sample_rate_hz
    chunk_frames = int(round(sr))  # 1-second chunks for clean 1-s trace window benchmarking
    n_chunks = max(2, int(round(cfg.nwb_trace_s)))
    n_trace_frames = chunk_frames * n_chunks

    # Build a deterministic 1-second int16 chunk (capped channels handled cleanly)
    st = _splitmix64(seed ^ 0x4E5742 ^ n_ch)
    if np is not None:
        rng = np.random.default_rng(seed ^ 0x4E5742)
        base_chunk = rng.integers(-80, 81, size=(chunk_frames, n_ch), dtype=np.int16)
        chunk_bytes = base_chunk.astype("<i2").tobytes()
    else:
        # Repeat a 1000-frame deterministic pattern 30 times to stay fast in pure Python
        sub_frames = min(chunk_frames, 1000)
        sub_vals = array.array("h", [0] * (sub_frames * n_ch))
        for i in range(len(sub_vals)):
            st = (st * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            sub_vals[i] = int(((st >> 48) % 161)) - 80
        if sys.byteorder != "little":
            sub_vals.byteswap()
        sub_bytes = sub_vals.tobytes()
        reps = chunk_frames // sub_frames
        rem = (chunk_frames % sub_frames) * n_ch * 2
        chunk_bytes = (sub_bytes * reps) + sub_bytes[:rem]

    data_chunks = {f"{ci}.0": chunk_bytes for ci in range(n_chunks)}
    _write_zarr_array(
        zarr_dir,
        "acquisition/ElectricalSeriesRaw/data",
        zmeta,
        shape=[n_trace_frames, n_ch],
        chunks=[chunk_frames, n_ch],
        dtype="<i2",
        fill_value=0,
        attrs={
            "_ARRAY_DIMENSIONS": ["num_times", "num_channels"],
            "conversion": 1.95e-07,
            "offset": 0.0,
            "resolution": -1.0,
            "unit": "volts",
            "zarr_dtype": "int16",
        },
        chunk_blobs=data_chunks,
    )

    _write_zarr_array(
        zarr_dir,
        "acquisition/ElectricalSeriesRaw/starting_time",
        zmeta,
        shape=[],
        chunks=[],
        dtype="<f8",
        fill_value=0.0,
        attrs={
            "rate": float(sr),
            "unit": "seconds",
            "zarr_dtype": "scalar",
        },
        chunk_blobs={"0": struct.pack("<d", 0.0)},
    )

    elec_ids = array.array("q", range(n_ch))
    if sys.byteorder != "little":
        elec_ids.byteswap()
    _write_zarr_array(
        zarr_dir,
        "acquisition/ElectricalSeriesRaw/electrodes",
        zmeta,
        shape=[n_ch],
        chunks=[n_ch],
        dtype="<i8",
        fill_value=0,
        attrs={
            "_ARRAY_DIMENSIONS": ["num_channels"],
            "description": "all electrodes",
            "namespace": "hdmf-common",
            "neurodata_type": "DynamicTableRegion",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-es-elec",
            "table": {
                "value": {
                    "object_id": None,
                    "path": "/general/extracellular_ephys/electrodes",
                    "source": ".",
                    "source_object_id": root_obj_id,
                },
                "zarr_dtype": "object",
            },
            "zarr_dtype": "int64",
        },
        chunk_blobs={"0": elec_ids.tobytes()},
    )

    # /general/extracellular_ephys/electrodes
    _write_zarr_group(zarr_dir, "general", zmeta)
    _write_zarr_group(zarr_dir, "general/extracellular_ephys", zmeta)
    _write_zarr_group(
        zarr_dir,
        "general/extracellular_ephys/electrodes",
        zmeta,
        {
            "colnames": ["x", "y"],
            "description": "synthetic electrodes",
            "namespace": "hdmf-common",
            "neurodata_type": "DynamicTable",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-elec-tbl",
        },
    )
    _write_zarr_array(
        zarr_dir,
        "general/extracellular_ephys/electrodes/id",
        zmeta,
        shape=[n_ch],
        chunks=[n_ch],
        dtype="<i8",
        fill_value=0,
        attrs={
            "_ARRAY_DIMENSIONS": ["num_rows"],
            "namespace": "hdmf-common",
            "neurodata_type": "ElementIdentifiers",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-elec-id",
            "zarr_dtype": "int64",
        },
        chunk_blobs={"0": elec_ids.tobytes()},
    )
    xs = array.array("f", [c[0] for c in coords])
    ys = array.array("f", [c[1] for c in coords])
    if sys.byteorder != "little":
        xs.byteswap()
        ys.byteswap()
    for axis_name, arr_axis in (("x", xs), ("y", ys)):
        _write_zarr_array(
            zarr_dir,
            f"general/extracellular_ephys/electrodes/{axis_name}",
            zmeta,
            shape=[n_ch],
            chunks=[n_ch],
            dtype="<f4",
            fill_value=0.0,
            attrs={
                "_ARRAY_DIMENSIONS": ["num_rows"],
                "description": f"{axis_name} coordinate (um)",
                "namespace": "hdmf-common",
                "neurodata_type": "VectorData",
                "object_id": f"sorrel-sysbench-{cfg.name.lower()}-elec-{axis_name}",
                "zarr_dtype": "float32",
            },
            chunk_blobs={"0": arr_axis.tobytes()},
        )

    # /units table (only spikes inside [0, nwb_trace_s) so times align with ElectricalSeries)
    flat_times = array.array("d")
    idx_ends = array.array("Q")
    unit_ids = array.array("q")
    running = 0
    for u, ts_list in enumerate(nwb_unit_spikes):
        unit_ids.append(u)
        if not ts_list:
            # Ensure every unit has at least one spike inside the NWB trace window
            ts_list = [min(cfg.nwb_trace_s - 0.05, 0.05 + (u % 50) * 0.02)]
        ts_sorted = sorted(ts_list)
        flat_times.extend(ts_sorted)
        running += len(ts_sorted)
        idx_ends.append(running)

    if sys.byteorder != "little":
        flat_times.byteswap()
        idx_ends.byteswap()
        unit_ids.byteswap()

    n_units = len(unit_ids)
    n_total_nwb_spikes = running

    _write_zarr_group(
        zarr_dir,
        "units",
        zmeta,
        {
            "colnames": ["spike_times"],
            "description": "synthetic units",
            "namespace": "core",
            "neurodata_type": "Units",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-units",
        },
    )
    _write_zarr_array(
        zarr_dir,
        "units/id",
        zmeta,
        shape=[n_units],
        chunks=[max(1, n_units)],
        dtype="<i8",
        fill_value=0,
        attrs={
            "_ARRAY_DIMENSIONS": ["num_rows"],
            "namespace": "hdmf-common",
            "neurodata_type": "ElementIdentifiers",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-units-id",
            "zarr_dtype": "int64",
        },
        chunk_blobs={"0": unit_ids.tobytes()},
    )
    _write_zarr_array(
        zarr_dir,
        "units/spike_times",
        zmeta,
        shape=[n_total_nwb_spikes],
        chunks=[max(1, n_total_nwb_spikes)],
        dtype="<f8",
        fill_value=0.0,
        attrs={
            "_ARRAY_DIMENSIONS": ["dim0"],
            "description": "the spike times for each unit in seconds",
            "namespace": "hdmf-common",
            "neurodata_type": "VectorData",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-units-st",
            "zarr_dtype": "float64",
        },
        chunk_blobs={"0": flat_times.tobytes()},
    )
    _write_zarr_array(
        zarr_dir,
        "units/spike_times_index",
        zmeta,
        shape=[n_units],
        chunks=[max(1, n_units)],
        dtype="<u8",
        fill_value=0,
        attrs={
            "_ARRAY_DIMENSIONS": ["num_rows"],
            "description": "Index for VectorData 'spike_times'",
            "namespace": "hdmf-common",
            "neurodata_type": "VectorIndex",
            "object_id": f"sorrel-sysbench-{cfg.name.lower()}-units-sti",
            "target": {
                "value": {
                    "object_id": None,
                    "path": "/units/spike_times",
                    "source": ".",
                    "source_object_id": root_obj_id,
                },
                "zarr_dtype": "object",
            },
            "zarr_dtype": "uint64",
        },
        chunk_blobs={"0": idx_ends.tobytes()},
    )

    # Consolidated .zmetadata (matches every on-disk metadata JSON identically)
    (zarr_dir / ".zmetadata").write_text(
        json.dumps({"zarr_consolidated_format": 1, "metadata": zmeta}, indent=2),
        encoding="utf-8",
    )

    return {
        "nwb_zarr_path": str(zarr_dir),
        "nwb_zarr_status": "generated",
        "nwb_zarr_trace_frames": n_trace_frames,
        "nwb_zarr_units_spikes": n_total_nwb_spikes,
    }


def _write_nwb_hdf5(
    h5_path: Path,
    phy_dir: Path,
    cfg: ScaleConfig,
    nwb_unit_spikes: list[list[float]],
    coords: list[tuple[float, float]],
    seed: int,
    sorrel_bin: str | None,
) -> dict[str, Any]:
    """Create local NWB-HDF5 fixture: full trace+units with `h5py`, else units-only via `sorrel export-nwb`."""
    if h5_path.exists():
        h5_path.unlink()

    if h5py is not None and np is not None:
        sr = cfg.sample_rate_hz
        n_ch = cfg.n_channels
        chunk_frames = int(round(sr))
        n_chunks = max(2, int(round(cfg.nwb_trace_s)))
        n_frames = chunk_frames * n_chunks
        rng = np.random.default_rng(seed ^ 0x4835)
        tile = rng.integers(-80, 81, size=(chunk_frames, n_ch), dtype=np.int16)

        with h5py.File(h5_path, "w") as hf:
            hf.attrs["namespace"] = "core"
            hf.attrs["neurodata_type"] = "NWBFile"
            hf.attrs["nwb_version"] = "2.7.0"
            hf.attrs["object_id"] = f"sorrel-sysbench-{cfg.name.lower()}-h5-root"
            hf.create_dataset("identifier", data=f"sorrel-sysbench-{cfg.name.lower()}")
            hf.create_dataset("session_description", data=f"Sorrel sysbench Scale {cfg.name}")
            hf.create_dataset("session_start_time", data="2026-12-17T00:00:00+00:00")

            acq = hf.create_group("acquisition")
            es = acq.create_group("ElectricalSeriesRaw")
            es.attrs["namespace"] = "core"
            es.attrs["neurodata_type"] = "ElectricalSeries"
            es.attrs["object_id"] = f"sorrel-sysbench-{cfg.name.lower()}-h5-es"
            ds = es.create_dataset(
                "data",
                shape=(n_frames, n_ch),
                chunks=(chunk_frames, n_ch),
                dtype="<i2",
            )
            for ci in range(n_chunks):
                ds[ci * chunk_frames : (ci + 1) * chunk_frames, :] = tile
            ds.attrs["conversion"] = 1.95e-07
            ds.attrs["offset"] = 0.0
            ds.attrs["unit"] = "volts"

            st_ds = es.create_dataset("starting_time", data=np.float64(0.0))
            st_ds.attrs["rate"] = float(sr)
            st_ds.attrs["unit"] = "seconds"

            gen = hf.create_group("general").create_group("extracellular_ephys")
            el_g = gen.create_group("electrodes")
            el_g.attrs["namespace"] = "hdmf-common"
            el_g.attrs["neurodata_type"] = "DynamicTable"
            el_g.attrs["colnames"] = np.array(["x", "y"], dtype=object)
            el_g.create_dataset("id", data=np.arange(n_ch, dtype=np.int64))
            el_g.create_dataset("x", data=np.array([c[0] for c in coords], dtype=np.float32))
            el_g.create_dataset("y", data=np.array([c[1] for c in coords], dtype=np.float32))

            es_el = es.create_dataset("electrodes", data=np.arange(n_ch, dtype=np.int64))
            es_el.attrs["namespace"] = "hdmf-common"
            es_el.attrs["neurodata_type"] = "DynamicTableRegion"
            es_el.attrs["table"] = el_g.ref

            units = hf.create_group("units")
            units.attrs["namespace"] = "core"
            units.attrs["neurodata_type"] = "Units"
            units.attrs["colnames"] = np.array(["spike_times"], dtype=object)
            flat_t: list[float] = []
            idx_e: list[int] = []
            for u, ts_list in enumerate(nwb_unit_spikes):
                if not ts_list:
                    ts_list = [min(cfg.nwb_trace_s - 0.05, 0.05 + (u % 50) * 0.02)]
                flat_t.extend(sorted(ts_list))
                idx_e.append(len(flat_t))
            units.create_dataset("id", data=np.arange(len(nwb_unit_spikes), dtype=np.int64))
            st_u = units.create_dataset("spike_times", data=np.array(flat_t, dtype=np.float64))
            sti_u = units.create_dataset("spike_times_index", data=np.array(idx_e, dtype=np.uint64))
            sti_u.attrs["target"] = st_u.ref

        return {
            "nwb_hdf5_path": str(h5_path),
            "nwb_hdf5_status": "generated_with_trace",
            "nwb_hdf5_has_trace": True,
            "nwb_hdf5_trace_frames": n_frames,
        }

    # Fallback without h5py: use `sorrel export-nwb` to emit a valid native NWB-HDF5 (units + electrodes)
    if sorrel_bin and Path(sorrel_bin).exists():
        cmd = [
            sorrel_bin,
            "export-nwb",
            "--out",
            str(h5_path),
            "--identifier",
            f"sorrel-sysbench-{cfg.name.lower()}",
            "--session-description",
            f"Sorrel sysbench Scale {cfg.name}",
            "--session-start-time",
            "2026-12-17T00:00:00+00:00",
            str(phy_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and h5_path.exists():
            return {
                "nwb_hdf5_path": str(h5_path),
                "nwb_hdf5_status": "generated_units_only_via_sorrel_export_nwb",
                "nwb_hdf5_has_trace": False,
                "nwb_hdf5_trace_frames": 0,
            }

    return {
        "nwb_hdf5_path": None,
        "nwb_hdf5_status": "skipped_missing_h5py",
        "nwb_hdf5_has_trace": False,
        "nwb_hdf5_trace_frames": 0,
    }


def generate_scale_fixture(
    out_root: Path,
    cfg: ScaleConfig,
    *,
    seed: int = DEFAULT_SEED,
    sparse_raw: bool = True,
    max_raw_gib: float = 1.0,
    skip_pc_features: bool = False,
    sorrel_bin: str | None = None,
) -> dict[str, Any]:
    """Generate all artifacts for one scale and return its manifest dictionary."""
    t0 = time.perf_counter()
    scale_dir = out_root / f"scale_{cfg.name}"
    phy_dir = scale_dir / "phy"
    nwb_dir = scale_dir / "nwb"
    nwb_dir.mkdir(parents=True, exist_ok=True)

    phy_info = _write_phy_and_collect_summary(
        phy_dir,
        cfg,
        seed,
        sparse_raw=sparse_raw,
        max_raw_gib=max_raw_gib,
        skip_pc_features=skip_pc_features,
    )

    ntt_info: dict[str, Any] = {}
    if cfg.include_ntt_and_mclust:
        ntt_info = _write_ntt_and_mclust(scale_dir, phy_dir, cfg, seed)

    zarr_info = _write_nwb_zarr(
        nwb_dir / f"scale_{cfg.name}.nwb.zarr",
        cfg,
        phy_info["nwb_unit_spikes"],
        phy_info["coords"],
        seed,
    )
    h5_info = _write_nwb_hdf5(
        nwb_dir / f"scale_{cfg.name}.nwb",
        phy_dir,
        cfg,
        phy_info["nwb_unit_spikes"],
        phy_info["coords"],
        seed,
        sorrel_bin,
    )

    # Compute deterministic config digest
    digest_payload = json.dumps(
        {"config": asdict(cfg), "seed": seed, "sparse_raw": sparse_raw, "skip_pc_features": skip_pc_features},
        sort_keys=True,
    ).encode("utf-8")
    config_sha256 = hashlib.sha256(digest_payload).hexdigest()

    elapsed_s = time.perf_counter() - t0
    manifest: dict[str, Any] = {
        "scale": cfg.name,
        "label": cfg.label,
        "seed": seed,
        "config_sha256": config_sha256,
        "n_channels": cfg.n_channels,
        "sample_rate_hz": cfg.sample_rate_hz,
        "duration_s": cfg.duration_s,
        "n_samples": cfg.n_samples,
        "n_units": cfg.n_units,
        "n_spikes": cfg.n_spikes,
        "raw_dat_logical_bytes": phy_info["raw_dat_logical_bytes"],
        "raw_dat_allocated_bytes": phy_info["raw_dat_allocated_bytes"],
        "raw_dat_sparse": phy_info["raw_dat_sparse"],
        "generation_wall_s": round(elapsed_s, 3),
        "generator_backend": "numpy" if np is not None else "pure_python_stdlib",
        "artifacts": {
            "scale_dir": str(scale_dir),
            "phy_dir": phy_info["phy_dir"],
            "pc_features_generated": phy_info["pc_features_generated"],
            **ntt_info,
            **zarr_info,
            **h5_info,
        },
    }
    (scale_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_all_scales(
    out_root: Path,
    *,
    scales: list[str] | None = None,
    quick_smoke: bool = False,
    seed: int = DEFAULT_SEED,
    sparse_raw: bool = True,
    max_raw_gib: float = 1.0,
    np2_channels: int = 384,
    skip_pc_features: bool = False,
    sorrel_bin: str | None = None,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    configs = get_scale_configs(quick_smoke=quick_smoke, np2_channels=np2_channels)
    selected = scales or ["T", "NP1", "NP2"]
    results: dict[str, Any] = {}
    for name in selected:
        if name not in configs:
            raise ValueError(f"Unknown scale {name!r}; expected one of {list(configs)}")
        results[name] = generate_scale_fixture(
            out_root,
            configs[name],
            seed=seed,
            sparse_raw=sparse_raw,
            max_raw_gib=max_raw_gib,
            skip_pc_features=skip_pc_features,
            sorrel_bin=sorrel_bin,
        )
    summary = {
        "schema": "sorrel.sysbench.fixtures/v1",
        "quick_smoke": quick_smoke,
        "seed": seed,
        "scales": results,
    }
    (out_root / "fixtures_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic multi-scale Sorrel sysbench datasets.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated fixtures.")
    parser.add_argument(
        "--scales",
        type=str,
        default="T,NP1,NP2",
        help="Comma-separated list of scales to generate (T, NP1, NP2).",
    )
    parser.add_argument(
        "--quick-smoke",
        action="store_true",
        help="Generate scaled-down CI fixtures so end-to-end suite completes in <60 s.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    raw_grp = parser.add_mutually_exclusive_group()
    raw_grp.add_argument(
        "--sparse-raw",
        dest="sparse_raw",
        action="store_true",
        default=True,
        help="Use sparse logical `.dat` files with populated sample windows (default).",
    )
    raw_grp.add_argument(
        "--dense-raw",
        dest="sparse_raw",
        action="store_false",
        help="Materialize full dense `.dat` bytes on disk (requires >=83 GB for NP1, >=290 GB for NP2).",
    )
    parser.add_argument(
        "--max-raw-gib",
        type=float,
        default=None,
        help="Maximum disk allocation (GiB) per `.dat` file in sparse mode (default: 0.0625 GiB = 64 MiB). Conflicts with --dense-raw if smaller than the scale's raw .dat.",
    )
    parser.add_argument(
        "--np2-channels",
        type=int,
        choices=(384, 768),
        default=384,
        help="Channel count for Scale NP2 (384 or 768; default: 384).",
    )
    parser.add_argument(
        "--skip-pc-features",
        action="store_true",
        help="Skip generating `pc_features.npy` (saves disk on 40M-spike runs).",
    )
    parser.add_argument(
        "--sorrel-bin",
        type=str,
        default=None,
        help="Optional path to `sorrel` binary for native NWB-HDF5 export fallback when h5py is absent.",
    )
    args = parser.parse_args(argv)
    scales = [s.strip().upper() for s in args.scales.split(",") if s.strip()]
    configs = get_scale_configs(quick_smoke=args.quick_smoke, np2_channels=args.np2_channels)
    if not args.sparse_raw and args.max_raw_gib is not None:
        max_bytes = int(max(0.0, args.max_raw_gib) * (1024**3))
        for sname in scales:
            if sname in configs and configs[sname].raw_dat_logical_bytes > max_bytes:
                parser.error(
                    f"--dense-raw conflicts with --max-raw-gib={args.max_raw_gib} for scale {sname} "
                    f"(requires {configs[sname].raw_dat_logical_bytes / (1024**3):.2f} GiB)."
                )
    effective_max_raw_gib = args.max_raw_gib if args.max_raw_gib is not None else 0.0625
    summary = generate_all_scales(
        args.out_dir,
        scales=scales,
        quick_smoke=args.quick_smoke,
        seed=args.seed,
        sparse_raw=args.sparse_raw,
        max_raw_gib=effective_max_raw_gib,
        np2_channels=args.np2_channels,
        skip_pc_features=args.skip_pc_features,
        sorrel_bin=args.sorrel_bin,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
