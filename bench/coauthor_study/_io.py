"""Shared pure-Python I/O, binary parsers (NPY, Sorrel v3 MessagePack journal,
phy2 logs/TSVs), active-duration timing, and privacy sanitization utilities.

All binary and numerical readers work with Python 3 stdlib only, while
transparently accelerating with `numpy` or `msgpack` when available.
"""

from __future__ import annotations

import ast
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import IDLE_GAP_CAPS_S

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback tested directly
    _np = None

try:
    import msgpack as _msgpack  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback tested directly
    _msgpack = None


# ---------------------------------------------------------------------------
# SHA-256 & Privacy Sanitization
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(canonical.encode("utf-8"))


_PSEUDONYM_CURATOR_RE = re.compile(r"^(?:RATER-\d+|C-[0-9a-f]{12})$")


def pseudonymize_id(raw_id: str, salt: str = "sorrel-coauthor-study") -> str:
    digest = hashlib.sha256(f"{salt}:{raw_id}".encode("utf-8")).hexdigest()[:12]
    return f"S-{digest}"


def pseudonymize_curator(raw_curator: str, salt: str = "sorrel-coauthor-curator") -> str:
    """Pseudonymize any curator/rater name or identifier so personal names never enter scored outputs."""
    cleaned = str(raw_curator).strip()
    if _PSEUDONYM_CURATOR_RE.match(cleaned):
        return cleaned
    digest = hashlib.sha256(f"{salt}:{cleaned}".encode("utf-8")).hexdigest()[:12]
    return f"C-{digest}"


def assert_safe_coauthor_write_path(path: Path) -> Path:
    """Refuse writes targeting protected historical bench artifacts (`bench/results.sqlite`, `bench/variants/**`)."""
    resolved = path.expanduser().resolve()
    posix = resolved.as_posix()
    if posix.endswith("/bench/results.sqlite") or posix == "bench/results.sqlite":
        raise ValueError(f"Refusing to overwrite protected historical artifact: {path}")
    if "/bench/variants/" in posix or posix.endswith("/bench/variants"):
        raise ValueError(f"Refusing to write inside protected historical directory bench/variants: {path}")
    return resolved
_ABS_PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:\\|\\\\)[^\s\"']+)|(?:(?<![A-Za-z0-9_:])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]*)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def contains_pii_or_path(text: str) -> bool:
    return bool(_ABS_PATH_RE.search(text) or _EMAIL_RE.search(text))


def sanitize_string(text: str, forbidden_tokens: Sequence[str] = ()) -> str:
    out = _ABS_PATH_RE.sub("<REDACTED_PATH>", text)
    out = _EMAIL_RE.sub("<REDACTED_EMAIL>", out)
    for tok in forbidden_tokens:
        if tok and len(tok) >= 3:
            out = re.sub(re.escape(tok), "<REDACTED>", out, flags=re.IGNORECASE)
    return out


def sanitize_obj(obj: Any, forbidden_tokens: Sequence[str] = ()) -> Any:
    """Recursively strip path-like fields, emails, and forbidden raw tokens."""
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in {
                "path",
                "raw_path",
                "abs_path",
                "pristine_dir",
                "phy2_dir",
                "sorrel_dir",
                "dat_path",
                "source_dir",
                "work_dir",
                "journal_path",
                "log_path",
                "hostname",
                "username",
                "user",
                "email",
                "original_name",
                "original_filename",
            }:
                continue
            cleaned[k] = sanitize_obj(v, forbidden_tokens)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_obj(x, forbidden_tokens) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_obj(x, forbidden_tokens) for x in obj]
    if isinstance(obj, Path):
        return "<REDACTED_PATH>"
    if isinstance(obj, str):
        return sanitize_string(obj, forbidden_tokens)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


# ---------------------------------------------------------------------------
# Pure-Python .npy Reader / Writer (v1.0, v2.0, v3.0) with optional numpy
# ---------------------------------------------------------------------------

_NPY_MAGIC = b"\x93NUMPY"
_DTYPE_TO_STRUCT = {
    "i1": ("b", 1),
    "u1": ("B", 1),
    "i2": ("h", 2),
    "u2": ("H", 2),
    "i4": ("i", 4),
    "u4": ("I", 4),
    "i8": ("q", 8),
    "u8": ("Q", 8),
    "f4": ("f", 4),
    "f8": ("d", 8),
    "b1": ("?", 1),
}


def _parse_npy_dtype(descr: str) -> Tuple[str, str, int]:
    if not descr or len(descr) < 2:
        raise ValueError(f"Unsupported .npy dtype descr: {descr!r}")
    endian_char = descr[0]
    if endian_char in ("<", ">", "=", "|"):
        kind = descr[1:]
        endian = "<" if endian_char in ("<", "|", "=") else ">"
    else:
        kind = descr
        endian = "<"
    if kind not in _DTYPE_TO_STRUCT:
        raise ValueError(f"Unsupported .npy dtype: {descr!r}")
    fmt, itemsize = _DTYPE_TO_STRUCT[kind]
    return endian, fmt, itemsize


def _fortran_to_c_flat(data: List[Any], shape: Tuple[int, ...]) -> List[Any]:
    if len(shape) <= 1:
        return data
    total = 1
    for s in shape:
        total *= s
    if total == 0:
        return []
    # Compute C-order index -> Fortran-order index
    c_strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        c_strides[i] = c_strides[i + 1] * shape[i + 1]
    f_strides = [1] * len(shape)
    for i in range(1, len(shape)):
        f_strides[i] = f_strides[i - 1] * shape[i - 1]
    out = [None] * total
    for c_idx in range(total):
        rem = c_idx
        f_idx = 0
        for dim in range(len(shape)):
            coord = rem // c_strides[dim]
            rem %= c_strides[dim]
            f_idx += coord * f_strides[dim]
        out[c_idx] = data[f_idx]
    return out


def read_npy_flat(path: Path) -> Tuple[Tuple[int, ...], List[Any]]:
    """Read a numeric `.npy` file returning `(shape, flat_c_order_list)`."""
    if _np is not None:
        arr = _np.load(path, allow_pickle=False)
        shape = tuple(int(s) for s in arr.shape)
        flat = arr.reshape(-1).tolist()
        return shape, flat

    with open(path, "rb") as fh:
        magic = fh.read(6)
        if magic != _NPY_MAGIC:
            raise ValueError(f"{path}: invalid .npy magic {magic!r}")
        major, minor = struct.unpack("<BB", fh.read(2))
        if major == 1:
            header_len = struct.unpack("<H", fh.read(2))[0]
        elif major in (2, 3):
            header_len = struct.unpack("<I", fh.read(4))[0]
        else:
            raise ValueError(f"{path}: unsupported .npy version {major}.{minor}")
        header_raw = fh.read(header_len)
        header_str = header_raw.decode("utf-8" if major == 3 else "latin1").strip()
        header = ast.literal_eval(header_str)
        descr = header["descr"]
        fortran_order = bool(header["fortran_order"])
        shape = tuple(int(s) for s in header["shape"])
        endian, fmt, itemsize = _parse_npy_dtype(descr)
        count = 1
        for s in shape:
            count *= s
        payload = fh.read(count * itemsize)
        if len(payload) < count * itemsize:
            raise ValueError(
                f"{path}: truncated .npy payload ({len(payload)} < {count * itemsize})"
            )
        if count == 0:
            return shape, []
        vals = list(struct.unpack(f"{endian}{count}{fmt}", payload))
        if fortran_order and len(shape) > 1:
            vals = _fortran_to_c_flat(vals, shape)
        return shape, vals


def read_npy_1d(path: Path) -> List[Any]:
    """Read a 1D (or singleton-trailing 2D `(N, 1)`) `.npy` array."""
    shape, flat = read_npy_flat(path)
    if len(shape) == 1:
        return flat
    if len(shape) == 2 and (shape[1] == 1 or shape[0] == 1):
        return flat
    raise ValueError(f"{path}: expected 1D array, got shape {shape}")


def read_npy_nested(path: Path) -> Tuple[Tuple[int, ...], Any]:
    """Read an N-D `.npy` array into nested Python lists."""
    shape, flat = read_npy_flat(path)
    if not shape:
        return shape, flat[0] if flat else None
    if len(shape) == 1:
        return shape, flat

    def _reshape(vals: List[Any], dims: Tuple[int, ...]) -> Any:
        if len(dims) == 1:
            return vals
        step = 1
        for d in dims[1:]:
            step *= d
        return [
            _reshape(vals[i * step : (i + 1) * step], dims[1:])
            for i in range(dims[0])
        ]

    return shape, _reshape(flat, shape)


def write_npy(
    path: Path,
    flat_data: Sequence[Any],
    dtype: str = "<i4",
    shape: Optional[Tuple[int, ...]] = None,
) -> None:
    """Write a numeric `.npy` v1.0 file (pure Python, compatible with NumPy)."""
    if shape is None:
        shape = (len(flat_data),)
    expected = 1
    for s in shape:
        expected *= s
    if expected != len(flat_data):
        raise ValueError(f"flat_data len {len(flat_data)} != shape {shape} product {expected}")
    endian, fmt, _ = _parse_npy_dtype(dtype)
    header_dict = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin1")
    # Pad total preamble (10 bytes + header_len) to multiple of 64 bytes with spaces + newline
    preamble = 10
    pad = (64 - ((preamble + len(header_bytes) + 1) % 64)) % 64
    header_bytes = header_bytes + (b" " * pad) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(_NPY_MAGIC)
        fh.write(struct.pack("<BBH", 1, 0, len(header_bytes)))
        fh.write(header_bytes)
        if expected > 0:
            fh.write(struct.pack(f"{endian}{expected}{fmt}", *flat_data))


# ---------------------------------------------------------------------------
# Pure-Python MessagePack Encoder & Decoder (rmp-serde compatible)
# ---------------------------------------------------------------------------

def msgpack_decode(data: bytes) -> Any:
    """Decode one MessagePack value from `data`."""
    if _msgpack is not None:
        return _msgpack.unpackb(data, raw=False, strict_map_key=False)
    val, pos = _mp_unpack_at(memoryview(data), 0)
    if pos != len(data):
        raise ValueError(f"Trailing bytes after MessagePack value: {len(data) - pos}")
    return val


def _mp_unpack_at(buf: memoryview, pos: int) -> Tuple[Any, int]:
    if pos >= len(buf):
        raise ValueError("Unexpected EOF in MessagePack stream")
    b = buf[pos]
    pos += 1
    # positive fixint
    if b <= 0x7F:
        return b, pos
    # fixmap
    if 0x80 <= b <= 0x8F:
        return _mp_read_map(buf, pos, b & 0x0F)
    # fixarray
    if 0x90 <= b <= 0x9F:
        return _mp_read_array(buf, pos, b & 0x0F)
    # fixstr
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return bytes(buf[pos : pos + n]).decode("utf-8", errors="replace"), pos + n
    # negative fixint
    if b >= 0xE0:
        return b - 256, pos
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]
        return bytes(buf[pos + 1 : pos + 1 + n]), pos + 1 + n
    if b == 0xC5:
        n = struct.unpack_from(">H", buf, pos)[0]
        return bytes(buf[pos + 2 : pos + 2 + n]), pos + 2 + n
    if b == 0xC6:
        n = struct.unpack_from(">I", buf, pos)[0]
        return bytes(buf[pos + 4 : pos + 4 + n]), pos + 4 + n
    if b == 0xC7:
        n, ext_type = struct.unpack_from(">Bb", buf, pos)
        return (ext_type, bytes(buf[pos + 2 : pos + 2 + n])), pos + 2 + n
    if b == 0xC8:
        n, ext_type = struct.unpack_from(">Hb", buf, pos)
        return (ext_type, bytes(buf[pos + 3 : pos + 3 + n])), pos + 3 + n
    if b == 0xC9:
        n, ext_type = struct.unpack_from(">Ib", buf, pos)
        return (ext_type, bytes(buf[pos + 5 : pos + 5 + n])), pos + 5 + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, pos)[0], pos + 8
    if 0xD4 <= b <= 0xD8:
        size = 1 << (b - 0xD4)
        ext_type = struct.unpack_from(">b", buf, pos)[0]
        return (ext_type, bytes(buf[pos + 1 : pos + 1 + size])), pos + 1 + size
    if b == 0xD9:
        n = buf[pos]
        return bytes(buf[pos + 1 : pos + 1 + n]).decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        n = struct.unpack_from(">H", buf, pos)[0]
        return bytes(buf[pos + 2 : pos + 2 + n]).decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        n = struct.unpack_from(">I", buf, pos)[0]
        return bytes(buf[pos + 4 : pos + 4 + n]).decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        n = struct.unpack_from(">H", buf, pos)[0]
        return _mp_read_array(buf, pos + 2, n)
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, pos)[0]
        return _mp_read_array(buf, pos + 4, n)
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, pos)[0]
        return _mp_read_map(buf, pos + 2, n)
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, pos)[0]
        return _mp_read_map(buf, pos + 4, n)
    raise ValueError(f"Unsupported MessagePack tag 0x{b:02x}")


def _mp_read_array(buf: memoryview, pos: int, count: int) -> Tuple[List[Any], int]:
    out: List[Any] = []
    for _ in range(count):
        v, pos = _mp_unpack_at(buf, pos)
        out.append(v)
    return out, pos


def _mp_read_map(buf: memoryview, pos: int, count: int) -> Tuple[Dict[Any, Any], int]:
    out: Dict[Any, Any] = {}
    for _ in range(count):
        k, pos = _mp_unpack_at(buf, pos)
        v, pos = _mp_unpack_at(buf, pos)
        out[k] = v
    return out, pos


def msgpack_encode(obj: Any) -> bytes:
    """Encode a Python value to MessagePack bytes."""
    if _msgpack is not None:
        return _msgpack.packb(obj, use_bin_type=True)
    out = bytearray()
    _mp_pack_into(obj, out)
    return bytes(out)


def _mp_pack_into(obj: Any, out: bytearray) -> None:
    if obj is None:
        out.append(0xC0)
    elif isinstance(obj, bool):
        out.append(0xC3 if obj else 0xC2)
    elif isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            out.append(obj)
        elif -32 <= obj < 0:
            out.append(obj & 0xFF)
        elif 0 <= obj <= 0xFF:
            out.extend((0xCC, obj))
        elif 0 <= obj <= 0xFFFF:
            out.append(0xCD)
            out.extend(struct.pack(">H", obj))
        elif 0 <= obj <= 0xFFFFFFFF:
            out.append(0xCE)
            out.extend(struct.pack(">I", obj))
        elif 0 <= obj <= 0xFFFFFFFFFFFFFFFF:
            out.append(0xCF)
            out.extend(struct.pack(">Q", obj))
        elif -128 <= obj < 0:
            out.append(0xD0)
            out.extend(struct.pack(">b", obj))
        elif -32768 <= obj < 0:
            out.append(0xD1)
            out.extend(struct.pack(">h", obj))
        elif -2147483648 <= obj < 0:
            out.append(0xD2)
            out.extend(struct.pack(">i", obj))
        else:
            out.append(0xD3)
            out.extend(struct.pack(">q", obj))
    elif isinstance(obj, float):
        out.append(0xCB)
        out.extend(struct.pack(">d", obj))
    elif isinstance(obj, str):
        b = obj.encode("utf-8")
        n = len(b)
        if n <= 31:
            out.append(0xA0 | n)
        elif n <= 0xFF:
            out.extend((0xD9, n))
        elif n <= 0xFFFF:
            out.append(0xDA)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xDB)
            out.extend(struct.pack(">I", n))
        out.extend(b)
    elif isinstance(obj, (bytes, bytearray)):
        n = len(obj)
        if n <= 0xFF:
            out.extend((0xC4, n))
        elif n <= 0xFFFF:
            out.append(0xC5)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xC6)
            out.extend(struct.pack(">I", n))
        out.extend(obj)
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            out.append(0x90 | n)
        elif n <= 0xFFFF:
            out.append(0xDC)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xDD)
            out.extend(struct.pack(">I", n))
        for item in obj:
            _mp_pack_into(item, out)
    elif isinstance(obj, dict):
        n = len(obj)
        if n <= 15:
            out.append(0x80 | n)
        elif n <= 0xFFFF:
            out.append(0xDE)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xDF)
            out.extend(struct.pack(">I", n))
        for k, v in obj.items():
            _mp_pack_into(k, out)
            _mp_pack_into(v, out)
    else:
        raise TypeError(f"Unsupported type for MessagePack encoding: {type(obj)!r}")


# ---------------------------------------------------------------------------
# Sorrel v3 Journal Parser & Writer (matches crates/sorrel-data/src/journal)
# ---------------------------------------------------------------------------

SORREL_JOURNAL_MAGIC_V3 = b"SORREL\x00\x03"
SORREL_JOURNAL_HEADER_SIZE = 32


def discover_sorrel_journal(sorrel_dir: Path, explicit_path: Optional[Path] = None) -> Optional[Path]:
    """Locate a Sorrel v3 journal in `sorrel_dir` across standard paths."""
    if explicit_path is not None and explicit_path.is_file():
        return explicit_path
    candidates = [
        sorrel_dir / "sorrel.journal",
        sorrel_dir / ".sorrel" / "journal",
        sorrel_dir / ".sorrel" / "sorrel.journal",
        sorrel_dir / "sorrel.sorrel",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _decode_actor(raw_actor: Any) -> Dict[str, Any]:
    if isinstance(raw_actor, str):
        return {"kind": raw_actor}
    if isinstance(raw_actor, dict) and len(raw_actor) == 1:
        kind, payload = next(iter(raw_actor.items()))
        if isinstance(payload, list) and payload:
            return {"kind": kind, "name": str(payload[0])}
        if isinstance(payload, dict):
            name = payload.get("client") or payload.get("name") or payload.get("peer") or ""
            return {"kind": kind, "name": str(name)}
        return {"kind": kind, "name": str(payload)}
    return {"kind": "Unknown", "raw": str(raw_actor)}


def _decode_command(raw_cmd: Any) -> Dict[str, Any]:
    """Normalize a decoded rmp-serde `CurationCommand` (positional or named)."""
    if isinstance(raw_cmd, str):
        return {"kind": raw_cmd}
    if not isinstance(raw_cmd, dict) or len(raw_cmd) != 1:
        return {"kind": "Unknown"}
    kind, payload = next(iter(raw_cmd.items()))
    if kind == "Relabel":
        if isinstance(payload, list) and len(payload) >= 2:
            return {"kind": "Relabel", "cluster": int(payload[0]), "op": str(payload[1])}
        if isinstance(payload, dict):
            return {
                "kind": "Relabel",
                "cluster": int(payload["cluster"]),
                "op": str(payload["op"]),
            }
    elif kind == "Merge":
        if isinstance(payload, list) and len(payload) >= 2:
            return {
                "kind": "Merge",
                "sources": [int(c) for c in payload[0]],
                "target": int(payload[1]),
            }
        if isinstance(payload, dict):
            return {
                "kind": "Merge",
                "sources": [int(c) for c in payload["sources"]],
                "target": int(payload["target"]),
            }
    elif kind == "Split":
        if isinstance(payload, list) and len(payload) >= 3:
            return {
                "kind": "Split",
                "cluster": int(payload[0]),
                "spike_idx_count": len(payload[1]) if isinstance(payload[1], list) else 0,
                "new_cluster": int(payload[2]),
                "by": payload[3] if len(payload) >= 4 else "Manual",
            }
        if isinstance(payload, dict):
            sidx = payload.get("spike_idx", [])
            return {
                "kind": "Split",
                "cluster": int(payload["cluster"]),
                "spike_idx_count": len(sidx) if isinstance(sidx, list) else 0,
                "new_cluster": int(payload["new_cluster"]),
                "by": payload.get("by", "Manual"),
            }
    elif kind == "Batch":
        raw_children = payload[0] if isinstance(payload, list) else payload.get("children", [])
        return {"kind": "Batch", "children": [_decode_command(c) for c in raw_children]}
    elif kind == "Tag":
        if isinstance(payload, list) and len(payload) >= 2:
            return {
                "kind": "Tag",
                "cluster": int(payload[0]),
                "tags": [str(t) for t in payload[1]],
            }
        if isinstance(payload, dict):
            return {
                "kind": "Tag",
                "cluster": int(payload["cluster"]),
                "tags": [str(t) for t in payload.get("tags", [])],
            }
    elif kind == "Note":
        if isinstance(payload, list) and len(payload) >= 2:
            return {"kind": "Note", "cluster": int(payload[0]), "text": str(payload[1])}
        if isinstance(payload, dict):
            return {
                "kind": "Note",
                "cluster": int(payload["cluster"]),
                "text": str(payload.get("text", "")),
            }
    elif kind in ("LabelUnit", "MergeUnits", "SplitUnit", "AddSpikes"):
        return {"kind": kind}
    return {"kind": kind}


def _flatten_commands(cmd: Dict[str, Any]) -> List[Dict[str, Any]]:
    if cmd.get("kind") == "Batch":
        out: List[Dict[str, Any]] = []
        for child in cmd.get("children", []):
            out.extend(_flatten_commands(child))
        return out
    return [cmd]


def read_sorrel_journal(path: Path) -> Dict[str, Any]:
    """Decode a Sorrel v3 binary MessagePack journal into structured records."""
    data = path.read_bytes()
    if len(data) < SORREL_JOURNAL_HEADER_SIZE:
        raise ValueError(f"{path}: truncated Sorrel journal header ({len(data)} bytes)")
    magic = data[:8]
    if magic != SORREL_JOURNAL_MAGIC_V3:
        raise ValueError(f"{path}: expected Sorrel v3 magic {SORREL_JOURNAL_MAGIC_V3!r}, got {magic!r}")
    version, flags, baseline, n_clusters_0, reserved = struct.unpack_from("<IIQII", data, 8)
    if version != 3:
        raise ValueError(f"{path}: expected journal version 3, got {version}")

    pos = SORREL_JOURNAL_HEADER_SIZE
    records: List[Dict[str, Any]] = []
    truncated_tail = False
    while pos + 4 <= len(data):
        (payload_len,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if pos + payload_len > len(data):
            truncated_tail = True
            break
        payload = data[pos : pos + payload_len]
        pos += payload_len
        raw_rec = msgpack_decode(payload)
        if not isinstance(raw_rec, dict) or len(raw_rec) != 1:
            truncated_tail = True
            break
        rec_kind, rec_body = next(iter(raw_rec.items()))
        if rec_kind == "Node":
            if isinstance(rec_body, list) and len(rec_body) >= 5:
                node_id, parent, raw_actor, ts_ms, raw_cmd = rec_body[:5]
            elif isinstance(rec_body, dict):
                node_id = rec_body["id"]
                parent = rec_body.get("parent")
                raw_actor = rec_body.get("actor", "Human")
                ts_ms = rec_body.get("ts_ms", 0)
                raw_cmd = rec_body["cmd"]
            else:
                truncated_tail = True
                break
            records.append(
                {
                    "record": "Node",
                    "id": int(node_id),
                    "parent": int(parent) if parent is not None else None,
                    "actor": _decode_actor(raw_actor),
                    "ts_ms": int(ts_ms),
                    "cmd": _decode_command(raw_cmd),
                }
            )
        elif rec_kind == "Head":
            node = rec_body[0] if isinstance(rec_body, list) else rec_body.get("node")
            records.append(
                {"record": "Head", "node": int(node) if node is not None else None}
            )
        elif rec_kind == "Seal":
            if isinstance(rec_body, list) and len(rec_body) >= 2:
                node, artifacts = rec_body[0], rec_body[1]
            else:
                node = rec_body.get("node")
                artifacts = rec_body.get("artifacts", 0)
            records.append(
                {
                    "record": "Seal",
                    "node": int(node) if node is not None else None,
                    "artifacts": int(artifacts),
                }
            )
        else:
            records.append({"record": rec_kind})

    if pos < len(data):
        truncated_tail = True

    return {
        "version": version,
        "flags": flags,
        "baseline": baseline,
        "n_clusters_0": n_clusters_0,
        "truncated_tail": truncated_tail,
        "records": records,
    }


def write_sorrel_journal_v3(
    path: Path,
    records: Sequence[Dict[str, Any]],
    baseline: int = 0,
    n_clusters_0: int = 0,
) -> None:
    """Write a Sorrel v3 binary MessagePack journal matching `crates/sorrel-data/src/journal`."""
    header = bytearray()
    header.extend(SORREL_JOURNAL_MAGIC_V3)
    header.extend(struct.pack("<IIQII", 3, 0, baseline & 0xFFFFFFFFFFFFFFFF, n_clusters_0, 0))
    body = bytearray()
    for rec in records:
        payload = msgpack_encode(rec)
        body.extend(struct.pack("<I", len(payload)))
        body.extend(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header) + bytes(body))


def summarize_sorrel_journal(
    journal: Dict[str, Any],
    n_root_units: Optional[int] = None,
    idle_caps_s: Sequence[int] = IDLE_GAP_CAPS_S,
) -> Dict[str, Any]:
    """Extract timing, edit counts, actors, undo rate, and rejection tags from a v3 journal."""
    nodes_by_id: Dict[int, Dict[str, Any]] = {}
    parent_of: Dict[int, Optional[int]] = {}
    current_head: Optional[int] = None

    action_timestamps_s: List[float] = []
    human_timestamps_s: List[float] = []
    counts = {
        "total_nodes": 0,
        "human_nodes": 0,
        "agent_nodes": 0,
        "algo_nodes": 0,
        "remote_nodes": 0,
        "merges": 0,
        "splits": 0,
        "relabels": 0,
        "tags": 0,
        "notes": 0,
        "add_spikes": 0,
        "undos": 0,
        "redos": 0,
        "seals": 0,
    }
    rejection_tags: Dict[int, List[str]] = {}

    def _is_ancestor(maybe_anc: Optional[int], node: Optional[int]) -> bool:
        if maybe_anc == node:
            return False
        if maybe_anc is None:
            return node is not None
        cur = node
        seen = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            p = parent_of.get(cur)
            if p == maybe_anc:
                return True
            cur = p
        return False

    for rec in journal.get("records", []):
        kind = rec.get("record")
        if kind == "Node":
            nid = rec["id"]
            parent = rec["parent"]
            nodes_by_id[nid] = rec
            parent_of[nid] = parent
            current_head = nid
            counts["total_nodes"] += 1
            actor_kind = rec.get("actor", {}).get("kind", "Human")
            if actor_kind == "Human":
                counts["human_nodes"] += 1
            elif actor_kind == "Agent":
                counts["agent_nodes"] += 1
            elif actor_kind == "Algo":
                counts["algo_nodes"] += 1
            elif actor_kind == "Remote":
                counts["remote_nodes"] += 1

            ts_ms = int(rec.get("ts_ms", 0))
            if ts_ms > 0:
                ts_s = ts_ms / 1000.0
                action_timestamps_s.append(ts_s)
                if actor_kind == "Human":
                    human_timestamps_s.append(ts_s)

            for leaf in _flatten_commands(rec.get("cmd", {})):
                ck = leaf.get("kind")
                if ck in ("Merge", "MergeUnits"):
                    counts["merges"] += 1
                elif ck in ("Split", "SplitUnit"):
                    counts["splits"] += 1
                elif ck in ("Relabel", "LabelUnit"):
                    counts["relabels"] += 1
                elif ck == "Tag":
                    counts["tags"] += 1
                    tags = [
                        t
                        for t in leaf.get("tags", [])
                        if t == "notsplit" or t.startswith("notmerge:")
                    ]
                    if tags:
                        c = int(leaf["cluster"])
                        rejection_tags.setdefault(c, [])
                        for t in tags:
                            if t not in rejection_tags[c]:
                                rejection_tags[c].append(t)
                elif ck in ("Note", "SetNote"):
                    counts["notes"] += 1
                elif ck == "AddSpikes":
                    counts["add_spikes"] += 1
                elif ck == "Undo":
                    counts["undos"] += 1
                elif ck == "Redo":
                    counts["redos"] += 1

        elif kind == "Head":
            target = rec.get("node")
            if _is_ancestor(target, current_head):
                counts["undos"] += 1
            elif _is_ancestor(current_head, target):
                counts["redos"] += 1
            current_head = target
        elif kind == "Seal":
            counts["seals"] += 1

    root_denom = n_root_units if (n_root_units and n_root_units > 0) else max(journal.get("n_clusters_0", 0), 1)
    actions_per_root_unit = counts["total_nodes"] / float(root_denom)
    undo_rate = counts["undos"] / float(max(counts["total_nodes"], 1))

    all_timing = compute_active_timing([action_timestamps_s], idle_caps_s=idle_caps_s)
    human_timing = compute_active_timing([human_timestamps_s], idle_caps_s=idle_caps_s)

    return {
        "n_clusters_0": journal.get("n_clusters_0", 0),
        "n_root_units": root_denom,
        "truncated_tail": bool(journal.get("truncated_tail", False)),
        "counts": counts,
        "actions_per_root_unit": round(actions_per_root_unit, 4),
        "undo_rate": round(undo_rate, 4),
        "timing_by_idle_cap": all_timing["by_idle_cap"],
        "human_only_timing_by_idle_cap": human_timing["by_idle_cap"],
        "wall_clock_seconds": all_timing["wall_clock_seconds"],
        "non_monotonic_gaps": all_timing["non_monotonic_gaps"],
        "rejection_tags": {str(k): v for k, v in sorted(rejection_tags.items())},
    }


# ---------------------------------------------------------------------------
# Sorrel Proposals Audit Log (.sorrel/proposals.jsonl)
# ---------------------------------------------------------------------------

def read_proposals_jsonl(save_dir: Path) -> List[Dict[str, Any]]:
    """Read `<save_dir>/.sorrel/proposals.jsonl` folding latest outcomes onto proposals."""
    path = save_dir / ".sorrel" / "proposals.jsonl"
    if not path.is_file():
        return []
    proposals: List[Dict[str, Any]] = []
    by_id: Dict[int, Dict[str, Any]] = {}
    decision_seq = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            entry = obj.get("entry")
            if entry == "proposal":
                p = dict(obj)
                p.pop("entry", None)
                pid = int(p["id"])
                p["id"] = pid
                proposals.append(p)
                by_id[pid] = p
            elif entry == "outcome":
                pid = int(obj["id"])
                if pid in by_id:
                    decision_seq += 1
                    by_id[pid]["outcome"] = obj.get("outcome", by_id[pid].get("outcome"))
                    by_id[pid]["decided_at"] = obj.get("at")
                    by_id[pid]["decision_seq"] = decision_seq
    return proposals


# ---------------------------------------------------------------------------
# Sorrel CLI Telemetry (`sorrel journal stats --format json` & `curation_audit.json`)
# ---------------------------------------------------------------------------

_JOURNAL_STATS_REQUIRED_KEYS = (
    "idle_cap_ms",
    "active_path",
    "full_dag",
    "actors",
    "propose_only",
    "chain_valid",
    "node_count",
    "branch_count",
    "head_moves",
    "head",
    "head_hash",
    "journal_hash",
    "sealed_original_present",
)
_TIMING_REQUIRED_KEYS = (
    "node_count",
    "active_ms",
    "clock_skew_events",
    "uncapped_ms",
    "sensitivity_ms",
)
_AUDIT_CARD_REQUIRED_KEYS = (
    "schema",
    "software",
    "dataset",
    "lineage",
    "telemetry",
)


def validate_sorrel_journal_stats(doc: Mapping[str, Any]) -> List[str]:
    """Validate JSON emitted by `sorrel journal stats --format json` (`telemetry.rs`)."""
    errors: List[str] = []
    for k in _JOURNAL_STATS_REQUIRED_KEYS:
        if k not in doc:
            errors.append(f"journal_stats missing required key {k!r}")
    for block in ("active_path", "full_dag"):
        sub = doc.get(block)
        if not isinstance(sub, dict):
            errors.append(f"journal_stats.{block} must be an object")
            continue
        for tk in _TIMING_REQUIRED_KEYS:
            if tk not in sub:
                errors.append(f"journal_stats.{block} missing key {tk!r}")
    po = doc.get("propose_only")
    if not isinstance(po, dict):
        errors.append("journal_stats.propose_only must be an object")
    else:
        for pk in (
            "accepted_proposals",
            "explicit_rejections",
            "superseded",
            "pending",
            "decision_source",
            "active_accepts",
            "branch_reverts",
            "negative_feedback_edits",
            "modified_after_accept_units",
            "modified_accepts",
            "acceptance_precision",
            "human_override_rate",
        ):
            if pk not in po:
                errors.append(f"journal_stats.propose_only missing key {pk!r}")
    return errors


def validate_curation_audit_card(doc: Mapping[str, Any]) -> List[str]:
    """Validate JSON emitted by `sorrel journal audit-card` (`sorrel.curation_audit/v1`)."""
    errors: List[str] = []
    for k in _AUDIT_CARD_REQUIRED_KEYS:
        if k not in doc:
            errors.append(f"curation_audit missing required key {k!r}")
    if doc.get("schema") != "sorrel.curation_audit/v1":
        errors.append(
            f"curation_audit unexpected schema {doc.get('schema')!r}, expected 'sorrel.curation_audit/v1'"
        )
    ds = doc.get("dataset")
    if isinstance(ds, dict):
        for dk in (
            "baseline_hash",
            "channel_count",
            "sample_rate_hz",
            "duration_samples",
            "duration_seconds",
            "duration_source",
            "initial_root_units",
            "final_units",
            "final_units_by_label",
            "initial_spikes",
            "expected_spikes",
            "final_spikes",
            "spike_conservation",
        ):
            if dk not in ds:
                errors.append(f"curation_audit.dataset missing key {dk!r}")
    else:
        errors.append("curation_audit.dataset must be an object")
    lin = doc.get("lineage")
    if isinstance(lin, dict):
        pd = lin.get("parent_depth")
        if not isinstance(pd, dict):
            errors.append("curation_audit.lineage.parent_depth must be an object")
        else:
            for pk in ("p50", "p90", "p95", "p99", "max"):
                if pk not in pd:
                    errors.append(f"curation_audit.lineage.parent_depth missing key {pk!r}")
    else:
        errors.append("curation_audit.lineage must be an object")
    tel = doc.get("telemetry")
    if isinstance(tel, dict):
        errors.extend(validate_sorrel_journal_stats(tel))
    else:
        errors.append("curation_audit.telemetry must be an object")
    return errors


def load_sorrel_journal_stats(path: Path) -> Dict[str, Any]:
    """Load and validate a `sorrel journal stats --format json` file."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    errs = validate_sorrel_journal_stats(doc)
    if errs:
        raise ValueError(f"{path}: invalid sorrel journal stats JSON: {'; '.join(errs)}")
    return doc


def load_curation_audit_card(path: Path) -> Dict[str, Any]:
    """Load and validate a `sorrel journal audit-card` (`curation_audit.json`) file."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    errs = validate_curation_audit_card(doc)
    if errs:
        raise ValueError(f"{path}: invalid curation_audit.json: {'; '.join(errs)}")
    return doc


def run_sorrel_journal_stats(
    session_path: Path,
    *,
    sorrel_bin: str = "sorrel",
    idle_cap_s: int = 180,
    timeout_s: float = 30.0,
) -> Optional[Dict[str, Any]]:
    """Invoke `sorrel journal stats <PATH> --idle-cap-secs <N> --format json` if available."""
    import shutil
    import subprocess

    exe = sorrel_bin if Path(sorrel_bin).is_file() else shutil.which(sorrel_bin)
    if not exe:
        return None
    proc = subprocess.run(
        [exe, "journal", "stats", str(session_path), "--idle-cap-secs", str(int(idle_cap_s)), "--format", "json"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    doc = json.loads(proc.stdout)
    errs = validate_sorrel_journal_stats(doc)
    if errs:
        raise ValueError(f"sorrel journal stats schema mismatch: {'; '.join(errs)}")
    return doc

# ---------------------------------------------------------------------------
# phy.log Parser & Active-Duration Timing Engine
# ---------------------------------------------------------------------------

_ISO_TS_RE = re.compile(
    r"^(?P<iso>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\s+(?P<rest>.*)$"
)
_HMS_TS_RE = re.compile(
    r"^(?P<hms>\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)\s+(?P<rest>.*)$"
)
_PHY_SESSION_START_RE = re.compile(
    r"(?:launching\s+phy|starting\s+phy|opening\s+.*params\.py|loaded\s+.*params\.py|template\s+gui\s+initialized|===\s*new\s+session)",
    re.IGNORECASE,
)
_PHY_NOISE_RE = re.compile(
    r"(?:loading\s+|creating\s+cache|initializing\s+|qt\.|opengl|shader|font\s+cache|closing\s+gui|shutting\s+down|traceback|deprecationwarning)",
    re.IGNORECASE,
)


def _parse_iso_seconds(raw: str) -> float:
    norm = raw.replace(",", ".")
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(norm)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


def _parse_hms_seconds(raw: str) -> float:
    norm = raw.replace(",", ".")
    parts = norm.split(":")
    hh = int(parts[0])
    mm = int(parts[1])
    ss = float(parts[2])
    return hh * 3600.0 + mm * 60.0 + ss


def _classify_phy_log_line(rest: str) -> str:
    low = rest.lower()
    if _PHY_SESSION_START_RE.search(rest):
        return "session_start"
    if _PHY_NOISE_RE.search(rest):
        return "noise"
    if re.search(r"\bundo\b", low):
        return "undo"
    if re.search(r"\bredo\b", low):
        return "redo"
    if re.search(r"\bmerge(?:d|s)?\b", low):
        return "merge"
    if re.search(r"\bsplit(?:s|ting)?\b|\blasso\b", low):
        return "split"
    if re.search(
        r"\b(?:move\s+clusters?\b.*\bto\s+(?:good|mua|noise|unsorted)|label(?:ed|s)?\b|cluster_group|change\s+label|set\s+label|mark\s+.*\b(?:good|mua|noise|unsorted))\b",
        low,
    ):
        return "label"
    if re.search(r"\bsav(?:e|ed|ing)\b", low):
        return "save"
    if re.search(r"\bselect(?:ed|ing)?\b|\bclusterview\b|\bview\b", low):
        return "select"
    return "other"


def parse_phy_log(
    log_path: Path,
    n_root_units: Optional[int] = None,
    idle_caps_s: Sequence[int] = IDLE_GAP_CAPS_S,
) -> Dict[str, Any]:
    """Parse a phy2 `phy.log` file into actions, undo rate, and idle-capped timing.

    Handles:
    - Full ISO / `YYYY-MM-DD HH:MM:SS,mmm` timestamps AND time-only `HH:MM:SS.mmm` logs
    - Midnight rollover across 23:59 -> 00:00
    - Minor backwards clock jitter (<= 60 s clamped to dt=0, no spurious day wrap)
    - Multi-session log restarts (session-start banners start a fresh timing segment)
    - Exclusion of startup/shutdown/Qt/OpenGL noise lines from action counts
    """
    if not log_path.is_file():
        return {"available": False}

    segments: List[List[float]] = []
    cur_segment: List[float] = []
    counts = {
        "merges": 0,
        "splits": 0,
        "relabels": 0,
        "undos": 0,
        "redos": 0,
        "saves": 0,
        "selects": 0,
        "total_curation_actions": 0,
        "noise_lines_ignored": 0,
        "unparsed_lines": 0,
    }

    day_offset_s = 0.0
    prev_raw_tod: Optional[float] = None
    prev_mode: Optional[str] = None
    midnight_rollovers = 0
    session_restarts = 0

    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            m_iso = _ISO_TS_RE.match(stripped)
            m_hms = None if m_iso else _HMS_TS_RE.match(stripped)
            if not m_iso and not m_hms:
                counts["unparsed_lines"] += 1
                continue

            if m_iso:
                ts_s = _parse_iso_seconds(m_iso.group("iso"))
                rest = m_iso.group("rest")
                mode = "iso"
            else:
                assert m_hms is not None
                raw_tod = _parse_hms_seconds(m_hms.group("hms"))
                rest = m_hms.group("rest")
                mode = "hms"
                if prev_mode == "hms" and prev_raw_tod is not None:
                    # Genuine midnight rollover: late evening (>= 18:00) wrapping into early morning (<= 06:00).
                    # Mid-day backwards jumps (e.g. 12:00:00 -> 11:58:59) are clock skew, not midnight wraps.
                    if prev_raw_tod >= 18.0 * 3600.0 and raw_tod <= 6.0 * 3600.0:
                        day_offset_s += 86400.0
                        midnight_rollovers += 1
                prev_raw_tod = raw_tod
                ts_s = day_offset_s + raw_tod

            if prev_mode is not None and mode != prev_mode:
                if cur_segment:
                    segments.append(cur_segment)
                    cur_segment = []
                session_restarts += 1
            prev_mode = mode

            action = _classify_phy_log_line(rest)
            if action == "session_start":
                if cur_segment:
                    segments.append(cur_segment)
                    cur_segment = []
                    session_restarts += 1
                prev_raw_tod = None
                continue
            if action == "noise":
                counts["noise_lines_ignored"] += 1
                continue

            if action == "merge":
                counts["merges"] += 1
                counts["total_curation_actions"] += 1
                cur_segment.append(ts_s)
            elif action == "split":
                counts["splits"] += 1
                counts["total_curation_actions"] += 1
                cur_segment.append(ts_s)
            elif action == "label":
                counts["relabels"] += 1
                counts["total_curation_actions"] += 1
                cur_segment.append(ts_s)
            elif action == "undo":
                counts["undos"] += 1
                counts["total_curation_actions"] += 1
                cur_segment.append(ts_s)
            elif action == "redo":
                counts["redos"] += 1
                counts["total_curation_actions"] += 1
                cur_segment.append(ts_s)
            elif action == "save":
                counts["saves"] += 1
                cur_segment.append(ts_s)
            elif action == "select":
                counts["selects"] += 1
                cur_segment.append(ts_s)

    if cur_segment:
        segments.append(cur_segment)

    timing = compute_active_timing(segments, idle_caps_s=idle_caps_s)
    root_denom = max(n_root_units or 1, 1)
    edit_actions = counts["merges"] + counts["splits"] + counts["relabels"]
    undo_denom = max(edit_actions + counts["undos"], 1)

    return {
        "available": True,
        "counts": counts,
        "n_segments": len(segments),
        "midnight_rollovers": midnight_rollovers,
        "session_restarts": session_restarts,
        "actions_per_root_unit": round(counts["total_curation_actions"] / float(root_denom), 4),
        "undo_rate": round(counts["undos"] / float(undo_denom), 4),
        "timing_by_idle_cap": timing["by_idle_cap"],
        "wall_clock_seconds": timing["wall_clock_seconds"],
        "non_monotonic_gaps": timing["non_monotonic_gaps"],
    }


def compute_active_timing(
    segments: Sequence[Sequence[float]],
    idle_caps_s: Sequence[int] = IDLE_GAP_CAPS_S,
) -> Dict[str, Any]:
    """Compute active curation duration under multiple idle-gap caps.

    For consecutive timestamps within each contiguous session segment:
    - Negative deltas (clock jitter / out-of-order log thread) are clamped to 0
      and counted in `non_monotonic_gaps`.
    - Under cap `C`, `active_seconds` sums all inter-event intervals `dt <= C`
      (idle breaks `> C` are excluded), and `winsorized_seconds` sums `min(dt, C)`.
    Both metrics are strictly monotone non-decreasing in `C` and bounded above
    by `wall_clock_seconds`.
    """
    non_empty = [list(seg) for seg in segments if seg]
    deltas: List[float] = []
    non_monotonic_gaps = 0
    wall_clock_seconds = 0.0
    n_events = sum(len(s) for s in non_empty)

    for seg in non_empty:
        if len(seg) < 2:
            continue
        seg_wall = 0.0
        for prev_t, cur_t in zip(seg[:-1], seg[1:]):
            dt_s = cur_t - prev_t
            if dt_s < 0.0:
                non_monotonic_gaps += 1
                dt_s = 0.0
            deltas.append(dt_s)
            seg_wall += dt_s
        wall_clock_seconds += seg_wall

    sorted_dts = sorted(deltas)
    median_gap = 0.0
    if sorted_dts:
        mid = len(sorted_dts) // 2
        if len(sorted_dts) % 2 == 1:
            median_gap = sorted_dts[mid]
        else:
            median_gap = 0.5 * (sorted_dts[mid - 1] + sorted_dts[mid])

    by_cap: Dict[str, Dict[str, Any]] = {}
    segment_breaks = max(len(non_empty) - 1, 0)
    for cap in sorted(int(c) for c in idle_caps_s):
        active_s = sum(d for d in deltas if d <= cap)
        winsor_s = sum(min(d, float(cap)) for d in deltas)
        n_exceeded = sum(1 for d in deltas if d > cap) + segment_breaks
        n_bouts = (1 + n_exceeded) if n_events > 0 else 0
        by_cap[f"{cap}s"] = {
            "cap_seconds": cap,
            "active_seconds": round(active_s, 3),
            "winsorized_seconds": round(winsor_s, 3),
            "n_idle_gaps_exceeded": n_exceeded,
            "n_bouts": n_bouts,
        }

    return {
        "n_events": n_events,
        "n_segments": len(non_empty),
        "wall_clock_seconds": round(wall_clock_seconds, 3),
        "median_inter_action_seconds": round(median_gap, 3),
        "non_monotonic_gaps": non_monotonic_gaps,
        "by_idle_cap": by_cap,
    }


# ---------------------------------------------------------------------------
# phy2 / Kilosort Directory Loaders
# ---------------------------------------------------------------------------

CANONICAL_LABELS = ("good", "mua", "noise", "unsorted")


def normalize_label(raw: Optional[str]) -> str:
    if raw is None:
        return "unsorted"
    val = str(raw).strip().lower()
    if val in ("good", "sua", "single", "single_unit"):
        return "good"
    if val in ("mua", "multi", "multi_unit", "multi-unit"):
        return "mua"
    if val in ("noise", "artifact", "artefact", "bad"):
        return "noise"
    return "unsorted"


def parse_params_py(params_path: Path) -> Dict[str, Any]:
    """Safely parse simple scalar assignments from a phy2 `params.py` file."""
    out: Dict[str, Any] = {}
    if not params_path.is_file():
        return out
    text = params_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            try:
                out[key] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
    return out


def read_cluster_labels(data_dir: Path) -> Dict[int, str]:
    """Load cluster labels from `cluster_group.tsv`, `cluster_info.tsv`, or `cluster_KSLabel.tsv`."""
    labels: Dict[int, str] = {}
    candidates = [
        ("cluster_group.tsv", ("group", "label")),
        ("cluster_info.tsv", ("group", "kslabel", "label")),
        ("cluster_KSLabel.tsv", ("kslabel", "group", "label")),
    ]
    for fname, preferred_cols in candidates:
        path = data_dir / fname
        if not path.is_file():
            continue
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            if not reader.fieldnames:
                continue
            col_map = {c.strip().lower(): c for c in reader.fieldnames if c}
            id_col = col_map.get("cluster_id") or col_map.get("id")
            if not id_col:
                continue
            val_col = None
            for pref in preferred_cols:
                if pref in col_map:
                    val_col = col_map[pref]
                    break
            if not val_col:
                continue
            for row in reader:
                raw_cid = row.get(id_col)
                if raw_cid is None or str(raw_cid).strip() == "":
                    continue
                try:
                    cid = int(float(str(raw_cid).strip()))
                except ValueError:
                    continue
                lbl = normalize_label(row.get(val_col))
                if cid not in labels or labels[cid] == "unsorted":
                    labels[cid] = lbl
        if labels:
            break
    return labels


def write_cluster_group_tsv(path: Path, labels: Dict[int, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["cluster_id", "group"])
        for cid in sorted(labels):
            writer.writerow([cid, normalize_label(labels[cid])])


def resolve_pristine_dir(
    explicit_pristine: Optional[Path],
    sorrel_dir: Optional[Path],
    phy2_dir: Optional[Path],
) -> Path:
    """Resolve the pristine pre-curation sorter directory."""
    if explicit_pristine is not None and explicit_pristine.is_dir():
        return explicit_pristine
    if sorrel_dir is not None:
        snap = sorrel_dir / "sorrel_original"
        if snap.is_dir() and (snap / "spike_clusters.npy").is_file():
            return snap
    if phy2_dir is not None and (phy2_dir / "spike_templates.npy").is_file():
        return phy2_dir
    raise FileNotFoundError(
        "Could not locate pristine pre-curation directory (supply pristine_dir or sorrel_dir/sorrel_original/)"
    )


def _dtype_itemsize(dtype_spec: Any) -> Optional[int]:
    """Return byte width for a phy `params.py` dtype string without requiring NumPy."""
    if dtype_spec is None:
        return 2
    s = str(dtype_spec).strip().lower().lstrip("<>=|")
    table = {
        "int8": 1, "uint8": 1, "i1": 1, "u1": 1, "b": 1,
        "int16": 2, "uint16": 2, "i2": 2, "u2": 2, "float16": 2, "f2": 2,
        "int32": 4, "uint32": 4, "i4": 4, "u4": 4, "float32": 4, "f4": 4,
        "int64": 8, "uint64": 8, "i8": 8, "u8": 8, "float64": 8, "f8": 8,
    }
    return table.get(s)


def _infer_total_samples_from_params(
    data_dir: Path,
    fallback_dir: Optional[Path],
    params_dir: Optional[Path],
    params: Dict[str, Any],
) -> Optional[int]:
    """Infer exact recording sample count from `params.py` raw binary size when available."""
    raw_dat = params.get("dat_path")
    n_ch_raw = params.get("n_channels_dat")
    if not raw_dat or n_ch_raw is None:
        return None
    try:
        n_ch = int(n_ch_raw)
        offset = max(0, int(params.get("offset", 0) or 0))
    except (TypeError, ValueError):
        return None
    itemsize = _dtype_itemsize(params.get("dtype", "int16"))
    if n_ch <= 0 or itemsize is None or itemsize <= 0:
        return None

    if isinstance(raw_dat, (list, tuple)):
        raw_items = [str(x).strip() for x in raw_dat if isinstance(x, str) and str(x).strip()]
    elif isinstance(raw_dat, str) and raw_dat.strip():
        raw_items = [raw_dat.strip()]
    else:
        return None
    if not raw_items:
        return None

    search_dirs: List[Path] = []
    for d in (params_dir, data_dir, fallback_dir):
        if d is not None and d not in search_dirs:
            search_dirs.append(d)

    stride = n_ch * itemsize
    total = 0
    for item in raw_items:
        p = Path(item)
        resolved: Optional[Path] = None
        if p.is_absolute():
            if p.is_file():
                resolved = p
        else:
            for base in search_dirs:
                cand = base / p
                if cand.is_file():
                    resolved = cand
                    break
        if resolved is None:
            return None
        try:
            size = resolved.stat().st_size
        except OSError:
            return None
        if size < offset:
            return None
        total += (size - offset) // stride
    return total if total > 0 else None


def load_phy_curation(
    data_dir: Path,
    fallback_dir: Optional[Path] = None,
    use_templates_as_clusters: bool = False,
    sample_rate_override: Optional[float] = None,
    total_samples_override: Optional[int] = None,
    duration_s_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Load spike times, cluster assignments, labels, and optional waveforms/geometry."""
    def _find(name: str) -> Optional[Path]:
        p = data_dir / name
        if p.is_file():
            return p
        if fallback_dir is not None:
            fb = fallback_dir / name
            if fb.is_file():
                return fb
        return None

    params_path = _find("params.py")
    params = parse_params_py(params_path) if params_path else {}
    sample_rate = float(sample_rate_override or params.get("sample_rate") or 30000.0)

    st_path = _find("spike_times.npy")
    if st_path is None:
        raise FileNotFoundError(f"Missing spike_times.npy in {data_dir} (or fallback)")
    spike_times = [int(t) for t in read_npy_1d(st_path)]

    if use_templates_as_clusters and (data_dir / "spike_templates.npy").is_file():
        sc_path = data_dir / "spike_templates.npy"
    else:
        sc_path = _find("spike_clusters.npy") or _find("spike_templates.npy")
    if sc_path is None:
        raise FileNotFoundError(f"Missing spike_clusters.npy in {data_dir}")
    spike_clusters = [int(c) for c in read_npy_1d(sc_path)]

    if len(spike_times) != len(spike_clusters):
        raise ValueError(
            f"Length mismatch in {data_dir}: spike_times ({len(spike_times)}) != spike_clusters ({len(spike_clusters)})"
        )

    amplitudes: Optional[List[float]] = None
    amp_path = _find("amplitudes.npy")
    if amp_path is not None:
        amplitudes = [float(a) for a in read_npy_1d(amp_path)]
        if len(amplitudes) != len(spike_times):
            amplitudes = None

    channel_positions: Optional[List[List[float]]] = None
    cp_path = _find("channel_positions.npy")
    if cp_path is not None:
        shape, nested = read_npy_nested(cp_path)
        if len(shape) == 2 and shape[1] >= 2:
            channel_positions = [[float(v) for v in row[:2]] for row in nested]

    templates: Optional[List[List[List[float]]]] = None
    tpl_path = _find("templates.npy")
    if tpl_path is not None:
        shape, nested = read_npy_nested(tpl_path)
        if len(shape) == 3:
            templates = nested

    spike_templates: Optional[List[int]] = None
    stpl_path = _find("spike_templates.npy")
    if stpl_path is not None:
        stpl_vals = [int(x) for x in read_npy_1d(stpl_path)]
        if len(stpl_vals) == len(spike_times):
            spike_templates = stpl_vals

    labels = read_cluster_labels(data_dir)
    if not labels and fallback_dir is not None and data_dir == fallback_dir:
        labels = read_cluster_labels(fallback_dir)

    cluster_ids = sorted(set(spike_clusters))
    for cid in cluster_ids:
        labels.setdefault(cid, "unsorted")

    spike_derived = max(spike_times) + 1 if spike_times else 0
    if total_samples_override is not None and int(total_samples_override) > 0:
        total_samples = max(int(total_samples_override), spike_derived)
        total_samples_source = "override"
    elif duration_s_override is not None and float(duration_s_override) > 0.0:
        total_samples = max(int(round(float(duration_s_override) * sample_rate)), spike_derived)
        total_samples_source = "duration_override"
    else:
        raw_samples = _infer_total_samples_from_params(
            data_dir,
            fallback_dir,
            params_path.parent if params_path is not None else None,
            params,
        )
        if raw_samples is not None and raw_samples > 0:
            total_samples = max(raw_samples, spike_derived)
            total_samples_source = "raw_recording"
        else:
            total_samples = spike_derived
            total_samples_source = "spike_times_fallback"

    return {
        "sample_rate": sample_rate,
        "total_samples": total_samples,
        "total_samples_source": total_samples_source,
        "reconstructed_from_templates": bool(use_templates_as_clusters),
        "spike_times": spike_times,
        "spike_clusters": spike_clusters,
        "amplitudes": amplitudes,
        "channel_positions": channel_positions,
        "templates": templates,
        "spike_templates": spike_templates,
        "labels": labels,
        "cluster_ids": cluster_ids,
        "params": params,
    }


def _apply_curation_step(
    step: Dict[str, Any],
    spike_clusters: List[int],
    aligned_arrays: Dict[str, List[Any]],
    labels: Dict[int, str],
) -> List[int]:
    """Apply one SpikeInterface / Sorrel curation step onto mutable state."""
    next_id = (max(spike_clusters) + 1) if spike_clusters else 1

    # Apply unit removals consistently across spike_clusters and all spike-aligned arrays.
    removed_raw = step.get("removed", [])
    if isinstance(removed_raw, list) and removed_raw:
        removed_set = {int(x) for x in removed_raw}
        keep_mask = [c not in removed_set for c in spike_clusters]
        spike_clusters = [c for c, keep in zip(spike_clusters, keep_mask) if keep]
        for key, arr in list(aligned_arrays.items()):
            aligned_arrays[key] = [val for val, keep in zip(arr, keep_mask) if keep]
        for rid in removed_set:
            labels.pop(rid, None)

    spike_times = aligned_arrays.get("spike_times")

    # Apply merges: each merge group folds members into new_unit_id / target_id / first id.
    for group in step.get("merges", []):
        if isinstance(group, dict):
            ids = [int(x) for x in group.get("unit_ids", [])]
            if not ids:
                continue
            if "new_unit_id" in group and group["new_unit_id"] is not None:
                target = int(group["new_unit_id"])
            elif "target_id" in group and group["target_id"] is not None:
                target = int(group["target_id"])
            else:
                target = ids[0]
        else:
            ids = [int(x) for x in group]
            target = ids[0] if ids else None
        if target is None or len(ids) < 2:
            continue
        id_set = set(ids)
        spike_clusters = [target if c in id_set else c for c in spike_clusters]
        inherited = labels.get(target)
        for cid in ids:
            if cid != target:
                old_lbl = labels.pop(cid, None)
                if inherited is None and old_lbl is not None:
                    inherited = old_lbl
        if inherited is not None:
            labels[target] = inherited
        next_id = max(next_id, target + 1)

    # Apply splits:
    # - SpikeInterface v2: {unit_id, mode: "indices", indices: [[child_idx...]], new_unit_ids: [child_id, rest_id]}
    # - Multi-part explicit: {unit_id, indices: [[...], [...]], new_unit_ids?: [...]}
    # - Legacy shorthand: {unit_id, split_spike_idx: [...], new_unit_id?: ...}
    for sp in step.get("splits", []):
        uid = int(sp["unit_id"])
        local_positions = [i for i, c in enumerate(spike_clusters) if c == uid]
        if spike_times is not None and len(local_positions) > 1:
            local_positions.sort(key=lambda pos: (spike_times[pos], pos))
        prior_label = labels.get(uid)

        if "split_spike_idx" in sp:
            new_uid = int(sp.get("new_unit_id", next_id))
            next_id = max(next_id, new_uid + 1)
            for loc_i in sp["split_spike_idx"]:
                idx_i = int(loc_i)
                if 0 <= idx_i < len(local_positions):
                    spike_clusters[local_positions[idx_i]] = new_uid
            if prior_label is not None:
                labels.setdefault(new_uid, prior_label)
        elif "indices" in sp and isinstance(sp["indices"], list):
            parts = sp["indices"]
            raw_new_ids = sp.get("new_unit_ids")
            new_unit_ids = (
                [int(x) for x in raw_new_ids]
                if isinstance(raw_new_ids, list) and raw_new_ids
                else None
            )
            if new_unit_ids is not None:
                assigned_local: set[int] = set()
                for part_idx, part in enumerate(parts):
                    if part_idx >= len(new_unit_ids):
                        break
                    part_uid = new_unit_ids[part_idx]
                    next_id = max(next_id, part_uid + 1)
                    for loc_i in part:
                        idx_i = int(loc_i)
                        if 0 <= idx_i < len(local_positions):
                            spike_clusters[local_positions[idx_i]] = part_uid
                            assigned_local.add(idx_i)
                    if prior_label is not None:
                        labels.setdefault(part_uid, prior_label)
                # SpikeInterface v2 emits indices=[child_idx] with new_unit_ids=[child_id, rest_id]
                if len(new_unit_ids) == len(parts) + 1:
                    rest_uid = new_unit_ids[-1]
                    next_id = max(next_id, rest_uid + 1)
                    for idx_i, pos in enumerate(local_positions):
                        if idx_i not in assigned_local:
                            spike_clusters[pos] = rest_uid
                    if prior_label is not None:
                        labels.setdefault(rest_uid, prior_label)
                if uid not in new_unit_ids:
                    labels.pop(uid, None)
            else:
                if len(parts) == 1:
                    new_uid = next_id
                    next_id += 1
                    for loc_i in parts[0]:
                        idx_i = int(loc_i)
                        if 0 <= idx_i < len(local_positions):
                            spike_clusters[local_positions[idx_i]] = new_uid
                    if prior_label is not None:
                        labels.setdefault(new_uid, prior_label)
                else:
                    for part_idx, part in enumerate(parts):
                        if part_idx == 0:
                            continue
                        new_uid = next_id
                        next_id += 1
                        for loc_i in part:
                            idx_i = int(loc_i)
                            if 0 <= idx_i < len(local_positions):
                                spike_clusters[local_positions[idx_i]] = new_uid
                        if prior_label is not None:
                            labels.setdefault(new_uid, prior_label)

    # Apply labels: either dict `{unit_id: label}` or SpikeInterface `manual_labels`
    if isinstance(step.get("labels"), dict):
        for k, v in step["labels"].items():
            labels[int(k)] = normalize_label(v)
    label_defs = step.get("label_definitions")
    has_quality_def = isinstance(label_defs, dict) and "quality" in label_defs
    for entry in step.get("manual_labels", []):
        if not isinstance(entry, dict) or "unit_id" not in entry:
            continue
        uid = int(entry["unit_id"])
        nested = entry.get("labels") if isinstance(entry.get("labels"), dict) else None
        lbl_vals = None
        if nested is not None:
            lbl_vals = (
                nested.get("quality")
                or nested.get("label")
                or nested.get("group")
            )
        if lbl_vals is None:
            lbl_vals = entry.get("quality") or entry.get("label") or entry.get("group")
        if isinstance(lbl_vals, list) and lbl_vals:
            labels[uid] = normalize_label(lbl_vals[0])
        elif isinstance(lbl_vals, str):
            labels[uid] = normalize_label(lbl_vals)
        elif nested is not None and has_quality_def:
            # Sorrel v2 labels_document omits "quality" for explicitly unsorted units.
            labels[uid] = "unsorted"

    return spike_clusters


def load_curation_json_overlay(
    curation_json_path: Path,
    base_pristine: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply a SpikeInterface / Sorrel `curation.json` (single or sequential) onto a pristine sort."""
    raw = json.loads(curation_json_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        steps = [s for s in raw if isinstance(s, dict)]
    elif isinstance(raw, dict):
        steps = [raw]
    else:
        raise ValueError(
            f"Unsupported curation.json top-level type {type(raw).__name__} in {curation_json_path}"
        )

    spike_clusters = list(base_pristine["spike_clusters"])
    n_orig_spikes = len(spike_clusters)
    aligned_arrays: Dict[str, List[Any]] = {}
    for arr_key in ("spike_times", "amplitudes", "spike_templates"):
        arr_val = base_pristine.get(arr_key)
        if isinstance(arr_val, (list, tuple)) and len(arr_val) == n_orig_spikes:
            aligned_arrays[arr_key] = list(arr_val)
    labels = dict(base_pristine["labels"])

    for step in steps:
        unrep = step.get("sorrel_unrepresentable")
        if isinstance(unrep, list) and unrep:
            raise ValueError(
                f"Cannot replay curation.json with sorrel_unrepresentable edits ({curation_json_path}): {unrep}"
            )
        spike_clusters = _apply_curation_step(step, spike_clusters, aligned_arrays, labels)

    cluster_ids = sorted(set(spike_clusters))
    labels = {cid: labels.get(cid, "unsorted") for cid in cluster_ids}

    out = dict(base_pristine)
    out["spike_clusters"] = spike_clusters
    for arr_key, arr_val in aligned_arrays.items():
        out[arr_key] = arr_val
    out["labels"] = labels
    out["cluster_ids"] = cluster_ids
    return out
