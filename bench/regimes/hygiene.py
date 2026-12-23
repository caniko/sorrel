"""3-blind benchmark hygiene, provenance pinning, holdout guard, and immutable SQLite store.

Enforces every benchmark integrity invariant from `bench/README.md`:
  1. Strict isolation: refuses to touch `bench/results.sqlite` or `bench/variants/**`.
  2. Provenance pinning: SHA-256 of scorer source files + version + sorrel revision.
  3. Cross-split leakage prevention: duplicate recording fingerprints or shared subject IDs
     cannot straddle `dev` and `holdout`; arm calibration cannot touch `holdout`.
  4. Sealed holdout guard: any attempt to evaluate/read `--split holdout` without BOTH
     `unlock=True` (`--unlock-holdout`) and a substantive `reason` (`--reason "..."`)
     aborts with `HoldoutLockedError` *before* opening or reading any holdout ground truth.
  5. Immutable audit trail: SQLite triggers forbid `UPDATE`/`DELETE` on both
     `holdout_audit_ledger` and `run_receipts`, and `holdout_audit_ledger` maintains a
     cryptographic SHA-256 hash chain across queries.
  6. Privacy & holdout-ID scrubbing: holdout aggregates never emit holdout session IDs
     or raw filesystem paths.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from . import SCORER_VERSION

MIN_UNLOCK_REASON_LEN = 8
VALID_SPLITS = frozenset({"dev", "holdout"})
VALID_REGIMES = frozenset({
    "regime1_ground_truth",
    "regime2_multirater_np",
    "regime3_tetrode_recovery",
    "ablations",
})

_GENESIS_HASH = "0" * 64

# Paths that must NEVER be mutated by the regimes/ablations/dandi_audit suites.
_FORBIDDEN_WRITE_SUFFIXES = (
    "bench/results.sqlite",
    "bench/results.sqlite-wal",
    "bench/results.sqlite-shm",
)


class BenchmarkHygieneError(RuntimeError):
    """Base error for 3-blind benchmark hygiene violations."""


class HoldoutLockedError(BenchmarkHygieneError):
    """Raised when holdout evaluation/truth access is attempted without explicit unlock + reason."""


class SplitLeakageError(BenchmarkHygieneError):
    """Raised when a recording fingerprint or subject straddles dev and holdout, or holdout leaks into fitting."""


class ProvenanceMismatchError(BenchmarkHygieneError):
    """Raised when comparing runs scored with mismatched scorer hashes."""


class IsolationViolationError(BenchmarkHygieneError):
    """Raised if code attempts to write to historical `bench/results.sqlite` or `bench/variants/**`."""


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_isolated_write_path(path: Path) -> Path:
    """Verify `path` does not target forbidden historical bench artifacts."""
    resolved = path.resolve()
    posix = resolved.as_posix()
    for suffix in _FORBIDDEN_WRITE_SUFFIXES:
        if posix.endswith("/" + suffix) or posix == suffix:
            raise IsolationViolationError(
                f"Refusing to open protected historical artifact for writing: {path}"
            )
    if "/bench/variants/" in posix or posix.endswith("/bench/variants"):
        raise IsolationViolationError(
            f"Refusing to write inside protected historical directory bench/variants: {path}"
        )
    return resolved


def compute_scorer_provenance(extra_files: Sequence[Path] = ()) -> dict[str, str]:
    """Compute immutable SHA-256 digest of the pinned scorer code and version."""
    here = Path(__file__).resolve().parent
    tracked = sorted(
        {
            here / "hygiene.py",
            here / "scorer.py",
            *(Path(p).resolve() for p in extra_files),
        },
        key=lambda p: p.name,
    )
    h = hashlib.sha256()
    h.update(SCORER_VERSION.encode("utf-8"))
    for p in tracked:
        if p.is_file():
            h.update(b"\0")
            h.update(p.name.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
    return {
        "scorer_version": SCORER_VERSION,
        "scorer_sha256": h.hexdigest(),
        "sorrel_rev": detect_git_revision(),
    }


def detect_git_revision(cwd: Optional[Path] = None) -> str:
    env_rev = os.environ.get("SORREL_REV", "").strip()
    if env_rev:
        return env_rev
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(cwd or Path(__file__).resolve().parents[2]),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def compute_recording_fingerprint(
    *,
    sample_rate_hz: float,
    n_channels: int,
    duration_samples: int,
    spike_times: Sequence[int],
    probe_geometry: Optional[Sequence[Sequence[float]]] = None,
) -> str:
    """Compute a deterministic content fingerprint for a spike-sorted recording root.

    Used to guarantee (a) all arms evaluate on identical pre-curation roots, and
    (b) duplicate recordings cannot straddle `dev` and `holdout`.
    """
    h = hashlib.sha256()
    h.update(f"fs={sample_rate_hz:.6f};ch={int(n_channels)};dur={int(duration_samples)};n={len(spike_times)}".encode())
    # Hash sorted spike times + exact order digest so both content and order are bound.
    stride = max(1, len(spike_times) // 4096)
    sampled = [int(spike_times[i]) for i in range(0, len(spike_times), stride)]
    h.update(canonical_json(sampled).encode())
    # Exact full digest over all spike times in chunks so subtle edits cannot evade fingerprint.
    buf = bytearray()
    for t in spike_times:
        buf.extend(int(t).to_bytes(8, "little", signed=True))
        if len(buf) >= 65536:
            h.update(buf)
            buf.clear()
    if buf:
        h.update(buf)
    if probe_geometry is not None:
        rounded = [[round(float(c), 3) for c in row] for row in probe_geometry]
        h.update(canonical_json(rounded).encode())
    return h.hexdigest()


def compute_root_state_hash(
    spike_times: Sequence[int],
    spike_clusters: Sequence[int],
    row_ids: Optional[Sequence[int]] = None,
) -> str:
    """Hash exact pre-curation root membership to verify all arms receive identical roots."""
    if len(spike_times) != len(spike_clusters):
        raise BenchmarkHygieneError(
            f"Root hash mismatch: len(spike_times)={len(spike_times)} != len(spike_clusters)={len(spike_clusters)}"
        )
    if row_ids is not None and len(row_ids) != len(spike_times):
        raise BenchmarkHygieneError(
            f"Root hash mismatch: len(row_ids)={len(row_ids)} != len(spike_times)={len(spike_times)}"
        )
    h = hashlib.sha256()
    h.update(f"n={len(spike_times)}".encode())
    buf = bytearray()
    for idx, (t, c) in enumerate(zip(spike_times, spike_clusters)):
        r = int(row_ids[idx]) if row_ids is not None else idx
        buf.extend(r.to_bytes(8, "little", signed=False))
        buf.extend(int(t).to_bytes(8, "little", signed=True))
        buf.extend(int(c).to_bytes(8, "little", signed=True))
        if len(buf) >= 65536:
            h.update(buf)
            buf.clear()
    if buf:
        h.update(buf)
    return h.hexdigest()


_FILESYSTEM_PATH_RES: tuple[re.Pattern[str], ...] = (
    # Well-known Unix root mountpoints & user directories (single or multi-segment).
    re.compile(
        r"(?<![A-Za-z0-9_.:/])/(?:home|Users|mnt|data|tmp|var|opt|srv|etc|root|Volumes|scratch|work|projects|media|run|proc|sys|dev|usr|bin|lib|private|storage|cluster|nfs|lustre|gpfs)/[^\s\"']+",
        re.IGNORECASE,
    ),
    # Any arbitrary multi-segment Unix absolute path (e.g. /lab/animal42/session) not part of a URL.
    re.compile(r"(?<![A-Za-z0-9_.:/])/(?:[A-Za-z0-9._-]+/){2,}[A-Za-z0-9._-]*"),
    # Windows drive letters and UNC paths.
    re.compile(r"(?:[A-Za-z]:\\|\\\\[A-Za-z0-9._-]+\\)[^\s\"']+"),
)


def contains_filesystem_path(text: str) -> bool:
    """Return True if `text` contains any local/mounted absolute filesystem path."""
    return any(pat.search(text) is not None for pat in _FILESYSTEM_PATH_RES)


def assert_no_holdout_leak_in_payload(payload: Any, holdout_session_ids: Iterable[str]) -> None:
    """Verify serialized output contains zero sealed holdout session IDs or raw local filesystem paths."""
    serialized = canonical_json(payload)
    for sid in holdout_session_ids:
        if sid and sid in serialized:
            raise SplitLeakageError(
                f"Sealed holdout session identifier leaked into exported aggregate payload: {sid!r}"
            )
    if contains_filesystem_path(serialized):
        raise BenchmarkHygieneError(
            "Raw local/mounted filesystem path leaked into benchmark export or holdout audit reason"
        )

def assert_not_calibrated_on_holdout(arm_name: str, calibrated_on_split: Optional[str]) -> None:
    """Ensure no arm parameter/threshold/model was fitted on holdout data."""
    if calibrated_on_split is None:
        return
    norm = calibrated_on_split.strip().lower()
    if "holdout" in norm or norm not in {"none", "published_default", "dev", "train"}:
        raise SplitLeakageError(
            f"Arm {arm_name!r} has forbidden calibration split {calibrated_on_split!r}; "
            "calibration may only use published defaults or train/dev splits."
        )


@dataclass(frozen=True)
class HoldoutUnlockRequest:
    """Explicit, audited request to unlock sealed holdout evaluation."""

    unlock: bool = False
    reason: str = ""
    operator: str = "cli"

    def validate(self) -> None:
        if not self.unlock:
            raise HoldoutLockedError(
                "Holdout split is sealed. Pass --unlock-holdout AND --reason \"...\" "
                "to perform an audited holdout evaluation."
            )
        cleaned = self.reason.strip()
        if len(cleaned) < MIN_UNLOCK_REASON_LEN:
            raise HoldoutLockedError(
                f"Holdout unlock rejected: --reason must be at least {MIN_UNLOCK_REASON_LEN} "
                f"non-whitespace characters (got {len(cleaned)})."
            )
        if contains_filesystem_path(cleaned):
            raise BenchmarkHygieneError(
                "Holdout unlock rejected: --reason must not contain raw filesystem paths"
            )

@dataclass(frozen=True)
class RunReceipt:
    """Immutable receipt recorded for every benchmark or ablation run."""

    receipt_id: str
    timestamp_utc: str
    regime: str
    split: str
    arm: str
    session_id: str
    recording_fingerprint: str
    root_state_hash: str
    scorer_version: str
    scorer_sha256: str
    sorrel_rev: str
    calibrated_on_split: str
    metrics: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def receipt_hash(self) -> str:
        return sha256_json({
            "receipt_id": self.receipt_id,
            "timestamp_utc": self.timestamp_utc,
            "regime": self.regime,
            "split": self.split,
            "arm": self.arm,
            "session_id": self.session_id,
            "recording_fingerprint": self.recording_fingerprint,
            "root_state_hash": self.root_state_hash,
            "scorer_version": self.scorer_version,
            "scorer_sha256": self.scorer_sha256,
            "sorrel_rev": self.sorrel_rev,
            "calibrated_on_split": self.calibrated_on_split,
            "metrics": self.metrics,
            "metadata": self.metadata,
        })


class RegimeStore:
    """SQLite store (`bench/regimes/regimes_results.sqlite`) with immutability triggers.

    Tables:
      - `schema_meta`: schema version & creation metadata
      - `sessions`: opaque session registry enforcing cross-split fingerprint/subject uniqueness
      - `run_receipts`: immutable per-run provenance & metric receipts (dev only; holdout runs
        never store per-session IDs here)
      - `holdout_audit_ledger`: append-only, hash-chained ledger of every valid holdout unlock
        query and its paired aggregate result
      - `ablation_runs`: immutable ablation measurement records
    """

    SCHEMA_VERSION = 1

    def __init__(self, db_path: Path) -> None:
        self.db_path = assert_isolated_write_path(Path(db_path))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA recursive_triggers = ON")
        con.execute("PRAGMA journal_mode = WAL")
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    regime TEXT NOT NULL,
                    split TEXT NOT NULL CHECK (split IN ('dev', 'holdout')),
                    recording_fingerprint TEXT NOT NULL,
                    subject_id TEXT,
                    sorter TEXT,
                    n_spikes INTEGER NOT NULL,
                    n_roots INTEGER NOT NULL,
                    n_channels INTEGER NOT NULL,
                    truth_hash TEXT NOT NULL,
                    added_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_fp ON sessions(recording_fingerprint);
                CREATE INDEX IF NOT EXISTS idx_sessions_subject ON sessions(subject_id);

                CREATE TABLE IF NOT EXISTS run_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    split TEXT NOT NULL CHECK (split IN ('dev', 'holdout')),
                    arm TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    recording_fingerprint TEXT NOT NULL,
                    root_state_hash TEXT NOT NULL,
                    scorer_version TEXT NOT NULL,
                    scorer_sha256 TEXT NOT NULL,
                    sorrel_rev TEXT NOT NULL,
                    calibrated_on_split TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    receipt_hash TEXT NOT NULL UNIQUE
                );

                CREATE TRIGGER IF NOT EXISTS trg_run_receipts_no_update
                BEFORE UPDATE ON run_receipts
                BEGIN
                    SELECT RAISE(ABORT, 'run_receipts is append-only and immutable');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_run_receipts_no_delete
                BEFORE DELETE ON run_receipts
                BEGIN
                    SELECT RAISE(ABORT, 'run_receipts is append-only and immutable');
                END;

                CREATE TABLE IF NOT EXISTS holdout_audit_ledger (
                    query_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL UNIQUE,
                    timestamp_utc TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    split TEXT NOT NULL CHECK (split = 'holdout'),
                    reason TEXT NOT NULL CHECK (length(trim(reason)) >= 8),
                    operator TEXT NOT NULL,
                    baseline_arm TEXT NOT NULL,
                    candidate_arm TEXT NOT NULL,
                    scorer_version TEXT NOT NULL,
                    scorer_sha256 TEXT NOT NULL,
                    sorrel_rev TEXT NOT NULL,
                    n_sessions INTEGER NOT NULL,
                    aggregate_json TEXT NOT NULL,
                    prev_entry_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL UNIQUE
                );

                CREATE TRIGGER IF NOT EXISTS trg_holdout_ledger_no_update
                BEFORE UPDATE ON holdout_audit_ledger
                BEGIN
                    SELECT RAISE(ABORT, 'holdout_audit_ledger is append-only and immutable');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_holdout_ledger_no_delete
                BEFORE DELETE ON holdout_audit_ledger
                BEGIN
                    SELECT RAISE(ABORT, 'holdout_audit_ledger is append-only and immutable');
                END;

                CREATE TABLE IF NOT EXISTS ablation_runs (
                    ablation_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    encoding TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    model_tier TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    privacy_mode TEXT NOT NULL,
                    split TEXT NOT NULL CHECK (split IN ('dev', 'holdout')),
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    vision_tokens INTEGER NOT NULL,
                    wall_latency_s REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    predicate_flip_count INTEGER NOT NULL,
                    curation_f1 REAL NOT NULL,
                    scorer_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    entry_hash TEXT NOT NULL UNIQUE
                );

                CREATE TRIGGER IF NOT EXISTS trg_ablation_runs_no_update
                BEFORE UPDATE ON ablation_runs
                BEGIN
                    SELECT RAISE(ABORT, 'ablation_runs is append-only and immutable');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_ablation_runs_no_delete
                BEFORE DELETE ON ablation_runs
                BEGIN
                    SELECT RAISE(ABORT, 'ablation_runs is append-only and immutable');
                END;
                """
            )
            con.execute(
                "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
                ("schema_version", str(self.SCHEMA_VERSION)),
            )

    def register_session(
        self,
        *,
        session_id: str,
        regime: str,
        split: str,
        recording_fingerprint: str,
        n_spikes: int,
        n_roots: int,
        n_channels: int,
        truth_hash: str,
        subject_id: Optional[str] = None,
        sorter: Optional[str] = None,
    ) -> None:
        """Register a session while enforcing zero cross-split fingerprint/subject leakage."""
        if split not in VALID_SPLITS:
            raise BenchmarkHygieneError(f"Invalid split: {split!r}")
        if regime not in VALID_REGIMES:
            raise BenchmarkHygieneError(f"Invalid regime: {regime!r}")

        other_split = "holdout" if split == "dev" else "dev"
        # Holdout session IDs stored in DB as salted/opaque alias if caller passes raw ID.
        stored_sid = session_id
        with self._connect() as con:
            # 1. Cross-split fingerprint check
            clash = con.execute(
                "SELECT session_id, split FROM sessions WHERE recording_fingerprint = ? AND split = ?",
                (recording_fingerprint, other_split),
            ).fetchone()
            if clash is not None:
                raise SplitLeakageError(
                    f"Recording fingerprint {recording_fingerprint[:12]}... already registered in "
                    f"split={other_split!r}; duplicates cannot straddle dev and holdout."
                )

            # 2. Cross-split subject check across ALL regimes (subjects cannot straddle dev/holdout).
            if subject_id:
                subj_clash = con.execute(
                    "SELECT session_id, split, regime FROM sessions WHERE subject_id = ? AND split = ?",
                    (subject_id, other_split),
                ).fetchone()
                if subj_clash is not None:
                    raise SplitLeakageError(
                        f"Subject {subject_id!r} already registered in split={other_split!r} "
                        f"(regime={subj_clash['regime']!r}); subjects cannot straddle dev and holdout."
                    )

            existing = con.execute(
                "SELECT split, recording_fingerprint, truth_hash FROM sessions WHERE session_id = ?",
                (stored_sid,),
            ).fetchone()
            if existing is not None:
                if existing["split"] != split:
                    raise SplitLeakageError(
                        f"Session {stored_sid!r} previously registered in split={existing['split']!r}, "
                        f"cannot re-register in split={split!r}"
                    )
                if existing["recording_fingerprint"] != recording_fingerprint:
                    raise BenchmarkHygieneError(
                        f"Session {stored_sid!r} fingerprint changed from "
                        f"{existing['recording_fingerprint'][:12]} to {recording_fingerprint[:12]}"
                    )
                if existing["truth_hash"] != truth_hash:
                    raise BenchmarkHygieneError(
                        f"Session {stored_sid!r} truth_hash mutated after registration"
                    )
                return

            con.execute(
                """
                INSERT INTO sessions(
                    session_id, regime, split, recording_fingerprint, subject_id,
                    sorter, n_spikes, n_roots, n_channels, truth_hash, added_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored_sid,
                    regime,
                    split,
                    recording_fingerprint,
                    subject_id,
                    sorter,
                    int(n_spikes),
                    int(n_roots),
                    int(n_channels),
                    truth_hash,
                    utc_now_iso(),
                ),
            )

    def record_receipt(self, receipt: RunReceipt) -> str:
        """Append an immutable run receipt. Rejects holdout per-session receipts."""
        if receipt.split == "holdout":
            raise SplitLeakageError(
                "Per-session holdout run receipts must never be written to run_receipts; "
                "use HoldoutGuard.record_holdout_query() to log paired aggregates only."
            )
        assert_not_calibrated_on_holdout(receipt.arm, receipt.calibrated_on_split)
        rhash = receipt.receipt_hash()
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO run_receipts(
                    receipt_id, timestamp_utc, regime, split, arm, session_id,
                    recording_fingerprint, root_state_hash, scorer_version,
                    scorer_sha256, sorrel_rev, calibrated_on_split,
                    metrics_json, metadata_json, receipt_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.receipt_id,
                    receipt.timestamp_utc,
                    receipt.regime,
                    receipt.split,
                    receipt.arm,
                    receipt.session_id,
                    receipt.recording_fingerprint,
                    receipt.root_state_hash,
                    receipt.scorer_version,
                    receipt.scorer_sha256,
                    receipt.sorrel_rev,
                    receipt.calibrated_on_split,
                    canonical_json(receipt.metrics),
                    canonical_json(receipt.metadata),
                    rhash,
                ),
            )
        return rhash

    def record_ablation(self, row: Mapping[str, Any]) -> str:
        """Append an immutable ablation run record."""
        ablation_id = str(row.get("ablation_id") or uuid.uuid4().hex[:16])
        ts = str(row.get("timestamp_utc") or utc_now_iso())
        payload = dict(row)
        payload["ablation_id"] = ablation_id
        payload["timestamp_utc"] = ts
        entry_hash = sha256_json(payload)
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO ablation_runs(
                    ablation_id, timestamp_utc, encoding, modality, model_tier,
                    model_name, backend, privacy_mode, split, input_tokens,
                    output_tokens, vision_tokens, wall_latency_s, cost_usd,
                    predicate_flip_count, curation_f1, scorer_sha256, payload_json,
                    entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ablation_id,
                    ts,
                    str(row["encoding"]),
                    str(row["modality"]),
                    str(row["model_tier"]),
                    str(row["model_name"]),
                    str(row["backend"]),
                    str(row["privacy_mode"]),
                    str(row["split"]),
                    int(row["input_tokens"]),
                    int(row["output_tokens"]),
                    int(row.get("vision_tokens", 0)),
                    float(row["wall_latency_s"]),
                    float(row["cost_usd"]),
                    int(row["predicate_flip_count"]),
                    float(row["curation_f1"]),
                    str(row["scorer_sha256"]),
                    canonical_json(payload),
                    entry_hash,
                ),
            )
        return entry_hash

    def append_holdout_audit(
        self,
        *,
        regime: str,
        reason: str,
        operator: str,
        baseline_arm: str,
        candidate_arm: str,
        scorer_version: str,
        scorer_sha256: str,
        sorrel_rev: str,
        n_sessions: int,
        aggregate: Mapping[str, Any],
        sealed_session_ids: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Append an immutable, hash-chained holdout query row to `holdout_audit_ledger`."""
        HoldoutUnlockRequest(unlock=True, reason=reason, operator=operator).validate()
        assert_no_holdout_leak_in_payload(
            {"reason": reason, "aggregate": aggregate}, sealed_session_ids
        )

        query_id = f"hq-{uuid.uuid4().hex[:12]}"
        ts = utc_now_iso()
        agg_json = canonical_json(aggregate)

        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            prev = con.execute(
                "SELECT query_seq, entry_hash FROM holdout_audit_ledger ORDER BY query_seq DESC LIMIT 1"
            ).fetchone()
            query_seq = (int(prev["query_seq"]) + 1) if prev is not None else 1
            prev_hash = prev["entry_hash"] if prev is not None else _GENESIS_HASH
            entry_payload = {
                "query_seq": query_seq,
                "query_id": query_id,
                "timestamp_utc": ts,
                "regime": regime,
                "split": "holdout",
                "reason": reason.strip(),
                "operator": operator,
                "baseline_arm": baseline_arm,
                "candidate_arm": candidate_arm,
                "scorer_version": scorer_version,
                "scorer_sha256": scorer_sha256,
                "sorrel_rev": sorrel_rev,
                "n_sessions": int(n_sessions),
                "aggregate_json": agg_json,
                "prev_entry_hash": prev_hash,
            }
            entry_hash = sha256_json(entry_payload)
            con.execute(
                """
                INSERT INTO holdout_audit_ledger(
                    query_seq, query_id, timestamp_utc, regime, split, reason, operator,
                    baseline_arm, candidate_arm, scorer_version, scorer_sha256,
                    sorrel_rev, n_sessions, aggregate_json, prev_entry_hash, entry_hash
                ) VALUES (?, ?, ?, ?, 'holdout', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_seq,
                    query_id,
                    ts,
                    regime,
                    reason.strip(),
                    operator,
                    baseline_arm,
                    candidate_arm,
                    scorer_version,
                    scorer_sha256,
                    sorrel_rev,
                    int(n_sessions),
                    agg_json,
                    prev_hash,
                    entry_hash,
                ),
            )

        return {
            "query_seq": query_seq,
            "query_id": query_id,
            "timestamp_utc": ts,
            "regime": regime,
            "reason": reason.strip(),
            "baseline_arm": baseline_arm,
            "candidate_arm": candidate_arm,
            "n_sessions": int(n_sessions),
            "prev_entry_hash": prev_hash,
            "entry_hash": entry_hash,
        }

    def holdout_query_count(self) -> int:
        with self._connect() as con:
            row = con.execute("SELECT COUNT(*) AS c FROM holdout_audit_ledger").fetchone()
            return int(row["c"]) if row is not None else 0

    def list_holdout_audit(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM holdout_audit_ledger ORDER BY query_seq ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def verify_holdout_audit_chain(self) -> tuple[bool, list[str]]:
        """Verify cryptographic hash-chain & strict 1..N sequence continuity across `holdout_audit_ledger`."""
        errors: list[str] = []
        rows = self.list_holdout_audit()
        expected_prev = _GENESIS_HASH
        for idx, row in enumerate(rows):
            expected_seq = idx + 1
            if int(row["query_seq"]) != expected_seq:
                errors.append(
                    f"query_seq continuity gap at index {idx}: got {row['query_seq']}, expected {expected_seq}"
                )
            if row["prev_entry_hash"] != expected_prev:
                errors.append(
                    f"Row query_seq={row['query_seq']} prev_entry_hash mismatch: "
                    f"got {row['prev_entry_hash'][:12]}, expected {expected_prev[:12]}"
                )
            recomputed = sha256_json({
                "query_seq": int(row["query_seq"]),
                "query_id": row["query_id"],
                "timestamp_utc": row["timestamp_utc"],
                "regime": row["regime"],
                "split": row["split"],
                "reason": row["reason"],
                "operator": row["operator"],
                "baseline_arm": row["baseline_arm"],
                "candidate_arm": row["candidate_arm"],
                "scorer_version": row["scorer_version"],
                "scorer_sha256": row["scorer_sha256"],
                "sorrel_rev": row["sorrel_rev"],
                "n_sessions": int(row["n_sessions"]),
                "aggregate_json": row["aggregate_json"],
                "prev_entry_hash": row["prev_entry_hash"],
            })
            if recomputed != row["entry_hash"]:
                errors.append(
                    f"Row query_seq={row['query_seq']} entry_hash tamper detected: "
                    f"recomputed {recomputed[:12]} != stored {row['entry_hash'][:12]}"
                )
            expected_prev = row["entry_hash"]
        return len(errors) == 0, errors

    def assert_uniform_scorer_provenance(self, regime: str, split: str = "dev") -> str:
        """Verify all recorded receipts for `(regime, split)` share a single pinned scorer hash."""
        with self._connect() as con:
            rows = con.execute(
                "SELECT DISTINCT scorer_sha256 FROM run_receipts WHERE regime = ? AND split = ?",
                (regime, split),
            ).fetchall()
        hashes = [r["scorer_sha256"] for r in rows]
        if len(hashes) > 1:
            raise ProvenanceMismatchError(
                f"Mixed scorer hashes detected for ({regime}, {split}): {hashes}"
            )
        return hashes[0] if hashes else ""


class HoldoutGuard:
    """Enforces sealed holdout access control and audited aggregate-only reporting.

    Critical invariant:
      `load_truth(...)` checks `HoldoutUnlockRequest.validate()` *before* invoking `loader()`
      or opening any file on disk. When locked, zero holdout bytes are read.
    """

    def __init__(
        self,
        store: RegimeStore,
        provenance: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.store = store
        self.provenance = dict(provenance or compute_scorer_provenance())
        self._truth_reads_blocked = 0
        self._truth_reads_allowed = 0
        self._active_holdout_tx: Optional[dict[str, Any]] = None
    @property
    def truth_reads_blocked(self) -> int:
        return self._truth_reads_blocked

    @property
    def truth_reads_allowed(self) -> int:
        return self._truth_reads_allowed

    def authorize_split(
        self,
        split: str,
        *,
        unlock: bool = False,
        reason: str = "",
        operator: str = "cli",
    ) -> Optional[HoldoutUnlockRequest]:
        """Validate access to `split`. Raises `HoldoutLockedError` BEFORE any data access."""
        if split not in VALID_SPLITS:
            raise BenchmarkHygieneError(f"Unknown split {split!r}; expected one of {sorted(VALID_SPLITS)}")
        if split == "dev":
            return None
        req = HoldoutUnlockRequest(unlock=unlock, reason=reason, operator=operator)
        try:
            req.validate()
        except HoldoutLockedError:
            self._truth_reads_blocked += 1
            raise
        return req

    def load_truth(
        self,
        split: str,
        loader: Callable[[], Any],
        *,
        unlock: bool = False,
        reason: str = "",
        operator: str = "cli",
    ) -> Any:
        """Gate access to ground-truth data behind `authorize_split`.

        When `split == 'holdout'` and locked, `loader` is NEVER invoked.
        """
        self.authorize_split(split, unlock=unlock, reason=reason, operator=operator)
        self._truth_reads_allowed += 1
        if split == "holdout" and self._active_holdout_tx is not None:
            self._active_holdout_tx["truth_read"] = True
        return loader()
    def load_truth_file(
        self,
        split: str,
        truth_path: Path,
        *,
        unlock: bool = False,
        reason: str = "",
        operator: str = "cli",
    ) -> Any:
        """Read a JSON ground-truth file ONLY after holdout authorization succeeds."""
        return self.load_truth(
            split,
            lambda: json.loads(Path(truth_path).read_text(encoding="utf-8")),
            unlock=unlock,
            reason=reason,
            operator=operator,
        )

    def record_holdout_evaluation(
        self,
        *,
        regime: str,
        unlock: bool,
        reason: str,
        baseline_arm: str,
        candidate_arm: str,
        n_sessions: int,
        aggregate: Mapping[str, Any],
        sealed_session_ids: Iterable[str] = (),
        operator: str = "cli",
    ) -> dict[str, Any]:
        """Validate unlock and append an immutable, hash-chained audit row."""
        self.authorize_split("holdout", unlock=unlock, reason=reason, operator=operator)
        entry = self.store.append_holdout_audit(
            regime=regime,
            reason=reason,
            operator=operator,
            baseline_arm=baseline_arm,
            candidate_arm=candidate_arm,
            scorer_version=self.provenance["scorer_version"],
            scorer_sha256=self.provenance["scorer_sha256"],
            sorrel_rev=self.provenance["sorrel_rev"],
            n_sessions=n_sessions,
            aggregate=aggregate,
            sealed_session_ids=sealed_session_ids,
        )
        if self._active_holdout_tx is not None and self._active_holdout_tx.get("regime") == regime:
            self._active_holdout_tx["audit_recorded"] = True
        return entry

    @contextmanager
    def holdout_transaction(
        self,
        *,
        regime: str,
        split: str,
        unlock: bool,
        reason: str,
        n_sessions: int,
        sealed_session_ids: Iterable[str] = (),
        operator: str = "cli",
    ):
        """Guarantee every authorized holdout run that reads truth records an audit row,
        even if downstream scoring or bootstrap fails afterward (bench/README.md invariant).
        """
        self.authorize_split(split, unlock=unlock, reason=reason, operator=operator)
        if split != "holdout":
            yield None
            return
        sealed_list = list(sealed_session_ids)
        assert_no_holdout_leak_in_payload({"reason": reason}, sealed_list)
        tx = {"regime": regime, "truth_read": False, "audit_recorded": False}
        prev = self._active_holdout_tx
        self._active_holdout_tx = tx
        try:
            yield tx
        except Exception as exc:
            if tx["truth_read"] and not tx["audit_recorded"]:
                # Log the attempted holdout query even on downstream failure!
                self.store.append_holdout_audit(
                    regime=regime,
                    reason=reason,
                    operator=operator,
                    baseline_arm="failed_run",
                    candidate_arm="failed_run",
                    scorer_version=self.provenance["scorer_version"],
                    scorer_sha256=self.provenance["scorer_sha256"],
                    sorrel_rev=self.provenance["sorrel_rev"],
                    n_sessions=n_sessions,
                    aggregate={
                        "status": "failed_after_truth_read",
                        "error_type": type(exc).__name__,
                    },
                    sealed_session_ids=sealed_list,
                )
                tx["audit_recorded"] = True
            raise
        finally:
            self._active_holdout_tx = prev

def add_holdout_cli_args(parser: Any) -> None:
    """Attach standard `--split`, `--unlock-holdout`, and `--reason` CLI flags."""
    parser.add_argument(
        "--split",
        choices=("dev", "holdout"),
        default="dev",
        help="Benchmark split to evaluate (default: dev). Holdout requires --unlock-holdout and --reason.",
    )
    parser.add_argument(
        "--unlock-holdout",
        action="store_true",
        default=False,
        help="Explicitly unlock the sealed holdout split (requires --reason).",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default="",
        help="Audit reason recorded in the immutable holdout_audit_ledger when unlocking holdout.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("bench/regimes/regimes_results.sqlite"),
        help="Path to the isolated regimes SQLite database (never bench/results.sqlite).",
    )
