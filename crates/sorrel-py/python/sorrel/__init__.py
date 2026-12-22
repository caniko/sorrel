"""Sorrel — native curation GUI for SpikeInterface sortings.

Two ways in:

In-process (no window), for notebooks and pipelines::

    s = sorrel.open_sorting_analyzer("my_run/sa")  # or a SortingAnalyzer object
    s = sorrel.Session.open("my_run/phy")          # or a phy / Kilosort directory
    s.qc()                                         # list of dicts, cluster_qc.tsv columns
    s.suggest()                                    # {"merges": [...], "splits": [...]}
    s.set_label(3, "good"); s.merge([4, 5], 6)     # journaled, undoable
    doc = sorrel.export_curation_json(s)           # SpikeInterface curation document
    s.save()                                       # phy files + curation.json

    b = sorrel.open_bundle("my_run/bundle")        # Janus v1, no GUI
    b.events()                                     # current fit, in wire order
    b.apply_command("LabelUnit", unit_idx=0, label="good")
    b.save_journal()                               # v1 JSONL journal and note mirrors

GUI (subprocess, blocks until the window closes; with a sorrel window
already open, the dataset becomes a new tab there and the call returns)::

    sorrel.open(recording, sorting)                # builds a SortingAnalyzer
    sorrel.open_analyzer(sorting_analyzer)         # launches GUI on its binary_folder
    sorrel.open_phy(path) / sorrel.launch(path)

Reading curation back into SpikeInterface or NWB::

    result_dir = sorrel.open_analyzer(analyzer)
    curated = sorrel.apply_sorrel_journal_to_sorting(analyzer, result_dir)
    units = sorrel.export_nwb_units(result_dir, nwbfile, starting_time=0.0)
"""
from __future__ import annotations

import json
import os
import shutil
import sysconfig
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from . import _native

__version__ = _native.version()
__all__ = [
    "BundleSession",
    "Session",
    "apply_sorrel_journal_to_sorting",
    "export_curation_json",
    "export_nwb_units",
    "export_phy",
    "inspect_phy",
    "launch",
    "open",
    "open_analyzer",
    "open_bundle",
    "open_phy",
    "open_sorting_analyzer",
    "read_curation",
]


class Session:
    """In-process curation session; see the module docstring.

    Thin wrapper over the native class that decodes its JSON payloads.
    """

    def __init__(
        self,
        native: _native.Session,
        path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._n: _native.Session = native
        self.path: Path | None = None if path is None else Path(path)

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        journal: str | os.PathLike[str] | None = None,
        discard_journal: bool = False,
    ) -> Session:
        return cls(
            _native.Session.open(
                os.fspath(path),
                None if journal is None else os.fspath(journal),
                discard_journal,
            ),
            path,
        )

    # -- read -------------------------------------------------------------
    @property
    def n_clusters(self) -> int:
        return self._n.n_clusters()

    @property
    def sample_rate(self) -> float:
        return self._n.sample_rate()

    @property
    def version(self) -> int:
        """Monotonic curation-state version; changes on every edit."""
        return self._n.version()

    def labels(self) -> list[str]:
        return self._n.labels()

    def spike_times(self, cluster: int) -> list[int]:
        return self._n.spike_times(cluster)

    def qc(self) -> list[dict[str, Any]]:
        """One dict per cluster with the ``cluster_qc.tsv`` columns (NaN → None)."""
        return json.loads(self._n.qc_json())

    def suggest(self) -> dict[str, list[dict[str, Any]]]:
        return json.loads(self._n.suggest_json())

    def curation(self) -> dict[str, Any] | list[dict[str, Any]]:
        """SpikeInterface curation document for the current state: one
        ``Curation`` dict for a labels-only history, or the list form
        (``SequentialCuration``) once the history has a merge or split."""
        return json.loads(self._n.curation_json())

    # -- edit (journaled, undoable) --------------------------------------
    def set_label(self, cluster: int, label: str) -> int:
        return self._n.set_label(cluster, label)

    def merge(self, sources: Sequence[int], target: int) -> int:
        return self._n.merge(list(sources), target)

    def split(
        self,
        cluster: int,
        spike_idx: Sequence[int],
        by: str = "algo:python",
    ) -> int:
        """Move ``spike_idx`` (positions in the cluster's time-sorted spikes)
        into a new cluster made by ``by`` (``manual``, ``algo:<name>`` or
        ``llm:<name>``); returns the new cluster id."""
        return self._n.split(cluster, list(spike_idx), by)

    def origin(self, cluster: int) -> str:
        """``Auto[<sorter>]`` or ``Sorrel[<method>]``."""
        return self._n.origin(cluster)

    def parents(self, cluster: int) -> list[int]:
        return self._n.parents(cluster)

    def note(self, cluster: int) -> str:
        return self._n.note(cluster)

    def unit_id(self, cluster: int) -> int:
        """The backend's id for ``cluster``, as ``curation.json`` uses it
        (phy: the cluster id; SortingAnalyzer: its ``unit_ids`` entry)."""
        return self._n.unit_id(cluster)

    def unit_name(self, cluster: int) -> str:
        """The unit id as ``curation.json`` writes it, as text. Differs from
        ``unit_id`` when SpikeInterface's ids are strings that are not
        distinct integers (``"unit_a"``): ``unit_id`` then numbers units
        densely."""
        return self._n.unit_name(cluster)

    def tags(self, cluster: int) -> list[str]:
        return self._n.tags(cluster)

    def provenance(self) -> dict[str, Any]:
        """Who made the curation on the applied path: ``by_actor``
        (human/agent/algo/remote), ``by_method`` (manual/algo/llm),
        ``journal_xxh3``, node counts and whether the head is ``sealed``."""
        return json.loads(self._n.provenance_json())

    def sorter(self) -> str:
        return self._n.sorter()

    def undo(self) -> int:
        return self._n.undo()

    def redo(self) -> int:
        return self._n.redo()

    def save(self) -> str:
        """Write ``spike_clusters.npy``, ``cluster_group.tsv`` and
        ``curation.json``; returns the directory."""
        return self._n.save()

    def export_phy(
        self, out_dir: str | os.PathLike[str], *, copy_raw: bool = False
    ) -> str:
        """Write the curated session as a complete phy directory at
        ``out_dir``; ``params.py`` points at the raw file unless ``copy_raw``.
        Needs the native module built with the default ``phy-export``
        feature. Returns the directory."""
        return self._n.export_phy(os.fspath(out_dir), copy_raw)


class BundleSession:
    """A Janus v1 bundle and its in-memory edits. Use :func:`open_bundle`."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._n: _native.BundleSession = _native.BundleSession.open(os.fspath(path))
        self._refit_handler: Callable[[str], str] | None = None

    def events(self) -> list[dict[str, Any]]:
        """Active fits in (segment_id, sample_index, event_id) order."""
        return json.loads(self._n.events_json())

    def template_versions(self) -> list[dict[str, Any]]:
        return json.loads(self._n.template_versions_json())

    def templates(self) -> list[list[list[float]]]:
        """Fitted spline coefficients indexed by version, knot, channel."""
        return self._n.templates()

    def components(self) -> list[dict[str, Any]]:
        """Component evidence, including the current selected_alternative_idx."""
        return json.loads(self._n.components_json())

    def alternatives(self, component_id: int) -> list[dict[str, Any]]:
        return json.loads(self._n.alternatives_json(component_id))

    def notes(self) -> list[dict[str, Any]]:
        return json.loads(self._n.notes_json())

    def suggest(self) -> dict[str, list[dict[str, Any]]]:
        return {"generative": json.loads(self._n.suggest_json())}

    def journal(self) -> list[dict[str, Any]]:
        """Applied v1 records, including the journal read at open."""
        return json.loads(self._n.journal_json())

    def labels(self) -> dict[int, str]:
        """Labels keyed by external unit_idx, including sparse split IDs."""
        return self._n.labels()

    def pending_requests(self) -> list[dict[str, Any]]:
        """Applied physical requests still awaiting a refit patch."""
        return json.loads(self._n.pending_requests_json())

    def set_refit_handler(
        self, fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
    ) -> None:
        """Replace the refitter with a synchronous params -> patch callback, or detach."""
        if fn is not None and not callable(fn):
            raise TypeError("refit handler must be callable or None")
        self._n.disconnect_refit()
        if fn is None:
            self._refit_handler = None
            return

        def invoke(params: str) -> str:
            patch = fn(json.loads(params))
            if not isinstance(patch, dict):
                raise TypeError("refit handler must return a patch dict")
            return json.dumps(patch, allow_nan=False)

        self._refit_handler = invoke

    def connect_refit(
        self,
        *,
        refit_cmd: str | None = None,
        refit_socket: str | os.PathLike[str] | None = None,
    ) -> None:
        """Replace the refitter after a successful command or Unix socket health check."""
        self._n.connect_refit(
            refit_cmd, None if refit_socket is None else os.fspath(refit_socket)
        )
        self._refit_handler = None

    def refit_window(
        self,
        segment_id: int,
        t_start: int,
        t_stop: int,
        *,
        pinned_events: Sequence[dict[str, int]] = (),
        forbidden_event_ids: Sequence[int] = (),
        rescue_hints: Sequence[dict[str, int | None]] = (),
        active_unit_idxs: Sequence[int] | None = None,
        component_id: int | None = None,
    ) -> dict[str, Any]:
        """Refit [t_start, t_stop) in segment-local samples (max 200 ms).

        Apply the validated patch in memory and return it as a dict.
        """
        params = {
            "segment_id": segment_id,
            "t_start": t_start,
            "t_stop": t_stop,
            "pinned_events": pinned_events,
            "forbidden_event_ids": forbidden_event_ids,
            "rescue_hints": rescue_hints,
            "active_unit_idxs": active_unit_idxs,
            "component_id": component_id,
        }
        return json.loads(self._n.refit_window_json(
            json.dumps(params, allow_nan=False), self._refit_handler
        ))

    def apply_command(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        author: str | None = None,
        **kwargs: Any,
    ) -> int:
        """Apply one v1 command in memory; return the new state version."""
        if payload is None:
            payload = kwargs
        elif kwargs:
            payload = dict(**payload, **kwargs)
        return self._n.apply_command(
            kind, json.dumps(payload, allow_nan=False), author, self._refit_handler
        )

    def undo(self) -> int:
        return self._n.undo()

    def redo(self) -> int:
        return self._n.redo()

    def save_journal(self) -> str:
        """Save the applied records and return the path to curation_journal.jsonl."""
        return os.fspath(self._n.save_journal())


def open_bundle(
    path: str | os.PathLike[str],
    *,
    refit_cmd: str | None = None,
    refit_socket: str | os.PathLike[str] | None = None,
) -> BundleSession:
    """Replay a Janus bundle. Only an explicit command or socket starts refit I/O."""
    session = BundleSession(path)
    if refit_cmd is not None or refit_socket is not None:
        session.connect_refit(refit_cmd=refit_cmd, refit_socket=refit_socket)
    return session


def open_sorting_analyzer(
    sorting_analyzer: Any,
    *,
    output_folder: str | os.PathLike[str] | None = None,
    journal: str | os.PathLike[str] | None = None,
    discard_journal: bool = False,
) -> Session:
    """Open a SpikeInterface ``SortingAnalyzer`` (or ``binary_folder`` path)
    as an in-process :class:`Session`.

    Parameters
    ----------
    sorting_analyzer
        Either a path to a ``binary_folder`` SortingAnalyzer directory or a
        SpikeInterface ``SortingAnalyzer`` object. If the analyzer is already
        on disk as ``binary_folder`` and ``output_folder`` is omitted, Sorrel
        opens it directly without copying. Otherwise, the analyzer is saved
        with ``format="binary_folder"`` into ``output_folder`` (or a temporary
        directory accessible via ``session.path``).
    output_folder
        Optional target directory when materialising an in-memory or zarr
        analyzer (must be empty or absent).
    journal
        Optional path to override the curation journal location.
    discard_journal
        If ``True``, set aside an existing journal before opening.

    Returns
    -------
    Session
        An in-process curation session ready for metrics, edits, and export.
    """
    if isinstance(sorting_analyzer, (str, os.PathLike)):
        if output_folder is not None:
            raise ValueError(
                "output_folder is only used when materialising a SortingAnalyzer object"
            )
        return Session.open(
            sorting_analyzer,
            journal=journal,
            discard_journal=discard_journal,
        )

    existing = _on_disk_binary_folder(sorting_analyzer)
    if existing is not None and output_folder is None:
        return Session.open(
            existing,
            journal=journal,
            discard_journal=discard_journal,
        )

    if not callable(getattr(sorting_analyzer, "save_as", None)):
        raise TypeError(
            "open_sorting_analyzer() expects a binary_folder path or a "
            "SpikeInterface SortingAnalyzer (install with "
            '`pip install "sorrel-ephys[spikeinterface]"`), '
            f"got {type(sorting_analyzer).__name__}"
        )

    out = (
        Path(tempfile.mkdtemp(prefix="sorrel-sa-"))
        if output_folder is None
        else Path(output_folder)
    )
    _save_as_binary_folder(sorting_analyzer, out)
    return Session.open(out, journal=journal, discard_journal=discard_journal)


def _validate_curation_representable(
    doc: dict[str, Any] | list[dict[str, Any]],
) -> None:
    steps = doc if isinstance(doc, list) else [doc]
    bad = [
        text
        for step in steps
        for text in step.get("sorrel_unrepresentable") or []
    ]
    if bad:
        raise ValueError(
            "this session's edits cannot be expressed as a SpikeInterface curation: "
            + "; ".join(bad)
        )


def export_curation_json(
    session_or_path: Session | str | os.PathLike[str],
    out_path: str | os.PathLike[str] | None = None,
    *,
    journal: str | os.PathLike[str] | None = None,
    allow_unrepresentable: bool = False,
    indent: int | None = 2,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Export a SpikeInterface ``curation.json`` document from a Sorrel
    :class:`Session` or dataset directory.

    Parameters
    ----------
    session_or_path
        An open :class:`Session`, or a path to a phy/Kilosort or
        SortingAnalyzer directory. When given a path, Sorrel opens it via
        :meth:`Session.open` (taking the single-writer journal lock and
        initializing the journal / label snapshot on a fresh dataset, and
        failing if another writer already holds the journal; pass the open
        ``Session`` directly if you already hold one).
    out_path
        Optional file path to write the formatted JSON document atomically.
    journal
        Optional journal override when ``session_or_path`` is a path.
    allow_unrepresentable
        When ``False`` (default), raises :class:`ValueError` if the curation
        contains edits SpikeInterface cannot represent (such as rescued spikes
        or equal-frame cross-unit splits).
    indent
        JSON indentation level when writing ``out_path`` (default ``2``).

    Returns
    -------
    dict | list[dict]
        A single SpikeInterface ``Curation`` dict (labels-only history) or a
        ``SequentialCuration`` list (when merges or splits are present).
    """
    opened = False
    if isinstance(session_or_path, Session):
        if journal is not None:
            raise ValueError(
                "cannot pass `journal` when `session_or_path` is already an open Session"
            )
        session = session_or_path
    else:
        session = Session.open(session_or_path, journal=journal)
        opened = True

    try:
        doc = session.curation()
    finally:
        if opened:
            del session

    if not allow_unrepresentable:
        _validate_curation_representable(doc)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(doc, indent=indent, allow_nan=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, dest)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return doc


def apply_sorrel_journal_to_sorting(
    sorting_or_analyzer: Any,
    session_or_path: Session | str | os.PathLike[str],
    *,
    journal: str | os.PathLike[str] | None = None,
    **apply_curation_kwargs: Any,
) -> Any:
    """Apply a Sorrel curation journal to a SpikeInterface ``BaseSorting`` or
    ``SortingAnalyzer`` via ``spikeinterface.curation.apply_curation``.

    Parameters
    ----------
    sorting_or_analyzer
        The SpikeInterface ``BaseSorting`` or ``SortingAnalyzer`` to curate.
    session_or_path
        An open :class:`Session`, a Sorrel dataset directory (phy/Kilosort or
        SortingAnalyzer ``binary_folder``; replays the live journal even before
        ``save()``), or a path to an exported ``curation.json`` file.
    journal
        Optional journal override when ``session_or_path`` is a dataset
        directory.
    **apply_curation_kwargs
        Forwarded to ``spikeinterface.curation.apply_curation``.

    Returns
    -------
    Any
        The curated SpikeInterface object returned by ``apply_curation``.

    Raises
    ------
    ImportError
        If ``spikeinterface`` is not installed.
    ValueError
        If the curation contains edits unrepresentable in SpikeInterface.
    """
    try:
        from spikeinterface.curation import apply_curation
    except ImportError as exc:
        raise ImportError(
            "sorrel.apply_sorrel_journal_to_sorting() requires SpikeInterface >= 0.104; "
            'install it with `pip install "sorrel-ephys[spikeinterface]"`'
        ) from exc

    if isinstance(session_or_path, Session):
        doc = export_curation_json(session_or_path, journal=journal)
    else:
        path = Path(session_or_path)
        if path.is_file():
            if journal is not None:
                raise ValueError(
                    "cannot pass `journal` when `session_or_path` is a curation.json file"
                )
            doc = read_curation(path)
        elif (
            journal is None
            and path.is_dir()
            and (path / "curation.json").is_file()
            and not _looks_like_session_dir(path)
        ):
            doc = read_curation(path)
        else:
            doc = export_curation_json(path, journal=journal)

    return apply_curation(sorting_or_analyzer, doc, **apply_curation_kwargs)


def export_nwb_units(
    session_or_path: Session | str | os.PathLike[str],
    nwbfile: Any,
    *,
    starting_time: float = 0.0,
    description: str | None = None,
    journal: str | os.PathLike[str] | None = None,
) -> Any:
    """Write curated units, lineage, QC metrics, and provenance from a Sorrel
    :class:`Session` or dataset directory into ``nwbfile.units``.

    Thin top-level wrapper around :func:`sorrel.nwb.add_units_to_nwbfile` with
    lazy PyNWB import and a helpful error message when the ``nwb`` extra is not
    installed.

    Raises
    ------
    ImportError
        If ``pynwb``, ``hdmf``, or ``numpy`` are not installed.
    """
    from .nwb import add_units_to_nwbfile

    return add_units_to_nwbfile(
        session_or_path,
        nwbfile,
        starting_time=starting_time,
        description=description,
        journal=journal,
    )

def read_curation(
    path: str | os.PathLike[str],
) -> dict[str, Any] | list[dict[str, Any]]:
    """Load ``curation.json`` from a dataset directory (or the file itself),
    ready for ``spikeinterface.curation.apply_curation``.

    A session with merges or splits is SpikeInterface's list form
    (``SequentialCuration``), one structural step per group of edits plus one
    final labels-only step; it is returned as that list. A labels-only
    session is a single ``Curation`` dict. ``apply_curation`` accepts either
    as-is.

    Raises ``ValueError`` when the file lists edits SpikeInterface has no
    curation slot for (such as rescued spikes or equal-frame cross-unit
    splits): the document cannot reproduce the session, and applying it would
    silently drop or scramble spikes.
    """
    p = Path(path)
    if p.is_dir():
        p = p / "curation.json"
    with p.open(encoding="utf-8") as f:
        doc: dict[str, Any] | list[dict[str, Any]] = json.load(f)
    _validate_curation_representable(doc)
    return doc


def inspect_phy(path: str | os.PathLike[str]) -> tuple[int, int, float]:
    return _native.inspect_phy(os.fspath(path))

def launch(
    path: str | os.PathLike[str],
    *,
    binary: str | None = None,
    extra_args: Sequence[str] | None = None,
) -> int:
    """Run `sorrel run` on `path`. Blocks until close, or returns at once when
    a sorrel window is already running (`path` opens there as a new tab)."""
    return _native.launch(
        os.fspath(path),
        binary or _bundled_binary(),
        None if extra_args is None else list(extra_args),
    )

def _bundled_binary() -> str | None:
    """The `sorrel` the wheel installed into this environment's scripts dir,
    for kernels whose PATH lacks it (e.g. a notebook started outside the
    venv). None falls back to PATH."""
    if shutil.which("sorrel"):
        return None
    scripts = Path(sysconfig.get_path("scripts"))
    exe = scripts / ("sorrel.exe" if os.name == "nt" else "sorrel")
    return str(exe) if exe.is_file() else None


def open(
    recording: Any,
    sorting: Any,
    *,
    output_folder: str | os.PathLike[str] | None = None,
    keep_temp: bool = True,
    binary: str | None = None,
    **analyzer_kwargs: Any,
) -> str:
    """Curate `(recording, sorting)` in Sorrel.

    Wraps the inputs in a SpikeInterface `SortingAnalyzer` (in-memory) and
    forwards to `open_analyzer`. `analyzer_kwargs` are passed through to
    `si.create_sorting_analyzer`.
    """
    try:
        import spikeinterface as si
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "sorrel.open() requires SpikeInterface >= 0.104; "
            'install with `pip install "sorrel-ephys[spikeinterface]"`'
        ) from e
    analyzer = si.create_sorting_analyzer(
        sorting=sorting, recording=recording, **analyzer_kwargs
    )
    return open_analyzer(
        analyzer,
        output_folder=output_folder,
        keep_temp=keep_temp,
        binary=binary,
    )


def open_analyzer(
    sorting_analyzer: Any,
    *,
    output_folder: str | os.PathLike[str] | None = None,
    keep_temp: bool = True,
    binary: str | None = None,
) -> str:
    """Curate a `SortingAnalyzer` in Sorrel — no phy dump.

    Fast path: if the analyzer is already a `binary_folder` on disk and the
    user didn't ask for a different `output_folder`, launch sorrel directly
    on the existing folder. Otherwise call `analyzer.save_as("binary_folder")`
    into either `output_folder` or a tempdir.

    Returns the directory the GUI loaded from. It holds the curation
    journal and, after a save in the GUI, ``curation.json``; feed that to
    ``read_curation`` + ``apply_curation`` to get the curated analyzer.
    The tempdir is kept by default for exactly that reason; pass
    ``keep_temp=False`` to delete it (and the curation) on exit.
    """
    existing = _on_disk_binary_folder(sorting_analyzer)
    if existing is not None and output_folder is None:
        launch(existing, binary=binary)
        return str(existing)

    if output_folder is None:
        out = Path(tempfile.mkdtemp(prefix="sorrel-sa-"))
        cleanup = not keep_temp
    else:
        out = Path(output_folder)
        cleanup = False

    _save_as_binary_folder(sorting_analyzer, out)

    try:
        launch(out, binary=binary)
    finally:
        if cleanup:
            shutil.rmtree(out, ignore_errors=True)
    return str(out)


def open_phy(
    path: str | os.PathLike[str],
    *,
    binary: str | None = None,
) -> int:
    """Open an existing phy/Kilosort directory directly."""
    return launch(path, binary=binary)


def export_phy(
    sorting_analyzer: Any,
    output_folder: str | os.PathLike[str],
    *,
    binary: str | None = None,
    launch_after: bool = True,
    **export_kwargs: Any,
) -> str:
    """Legacy escape hatch: dump a `SortingAnalyzer` via SpikeInterface's
    `export_to_phy` and (optionally) open it. Use only when you specifically
    need the phy directory layout — `open_analyzer` is faster and lighter,
    and `open_sorting_analyzer(path).export_phy(out)` writes phy natively.
    """
    try:
        from spikeinterface.exporters import export_to_phy
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "sorrel.export_phy() requires SpikeInterface exporters; "
            'install with `pip install "sorrel-ephys[spikeinterface]"`'
        ) from e
    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    export_kwargs.setdefault("copy_binary", True)
    export_kwargs.setdefault("compute_pc_features", True)
    export_to_phy(sorting_analyzer, output_folder=str(out), **export_kwargs)
    if launch_after:
        launch(out, binary=binary)
    return str(out)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _looks_like_session_dir(path: Path) -> bool:
    return (
        (path / "spike_times.npy").is_file() and (path / "spike_clusters.npy").is_file()
    ) or (
        ((path / "recording.json").is_file() or (path / "binary.json").is_file())
        and (path / "sorting").is_dir()
    )



def _on_disk_binary_folder(analyzer: Any) -> Path | None:
    """Return the on-disk `binary_folder` path for `analyzer`, or None.

    SI's `SortingAnalyzer` exposes both `format` (``'memory' | 'binary_folder'
    | 'zarr'``) and `folder`. We require both: format == 'binary_folder' and a
    real directory at `folder`. Anything else (memory, zarr, missing folder)
    means we have to materialise.
    """
    fmt = getattr(analyzer, "format", None)
    folder = getattr(analyzer, "folder", None)
    if fmt != "binary_folder" or folder is None:
        return None
    p = Path(folder)
    return p if p.is_dir() else None


def _save_as_binary_folder(analyzer: Any, out: Path) -> None:
    """Materialise an in-memory or zarr analyzer to `out` as binary_folder.

    `save_as` requires the destination not to exist; if `out` is empty we
    pass it through, else we save into a fresh subdirectory and shuffle.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(
            f"sorrel: output_folder {out} is not empty; refuse to overwrite"
        )
    if out.exists():
        out.rmdir()  # save_as wants the path absent
    analyzer.save_as(format="binary_folder", folder=str(out))
