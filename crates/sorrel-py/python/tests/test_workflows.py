"""Ergonomic workflow, unit-ID, lineage, and missing-extra tests for sorrel-py.

Runs without optional third-party dependencies (no numpy, spikeinterface,
pynwb, or neuroconv needed): synthetic SortingAnalyzer binary_folder fixtures
are written directly to disk and opened through the real native extension.
"""
from __future__ import annotations

import builtins
import importlib
import json
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import sorrel


def _write_npy(path: Path, descr: str, values: list[int], fmt: str) -> None:
    header = (
        f"{{'descr': '{descr}', 'fortran_order': False, "
        f"'shape': ({len(values)},), }}"
    ).encode("ascii")
    pad = 16 - ((10 + len(header) + 1) % 16)
    header += b" " * pad + b"\n"
    path.write_bytes(
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header))
        + header
        + struct.pack("<" + fmt * len(values), *values)
    )


def _make_binary_folder_sa(
    root: Path,
    unit_ids: list[int] | list[str],
    spikes_per_unit: list[list[int]],
    *,
    sample_rate: float = 1000.0,
    n_channels: int = 2,
    n_samples: int = 1000,
) -> Path:
    """Create a minimal valid SpikeInterface SortingAnalyzer binary_folder."""
    root.mkdir(parents=True, exist_ok=True)
    sorting_dir = root / "sorting"
    sorting_dir.mkdir(exist_ok=True)

    raw_path = root / "recording.raw"
    raw_path.write_bytes(b"\0" * (n_samples * n_channels * 2))

    rec_json = {
        "class": "spikeinterface.core.binaryrecordingextractor.BinaryRecordingExtractor",
        "module": "spikeinterface",
        "version": "0.105.0",
        "kwargs": {
            "file_paths": ["recording.raw"],
            "sampling_frequency": sample_rate,
            "num_channels": n_channels,
            "dtype": "int16",
            "file_offset": 0,
        },
    }
    (root / "recording.json").write_text(json.dumps(rec_json), encoding="utf-8")

    pairs: list[tuple[int, int]] = []
    for unit_idx, times in enumerate(spikes_per_unit):
        for t in times:
            pairs.append((t, unit_idx))
    pairs.sort()

    _write_npy(sorting_dir / "spike_times.npy", "<u8", [t for t, _ in pairs], "Q")
    _write_npy(sorting_dir / "unit_indices.npy", "<u4", [u for _, u in pairs], "I")
    (sorting_dir / "numpysorting_info.json").write_text(
        json.dumps(
            {
                "sampling_frequency": sample_rate,
                "unit_ids": unit_ids,
                "num_segments": 1,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_open_sorting_analyzer_non_contiguous_integer_ids_and_lineage(
    tmp_path: Path,
) -> None:
    sa_dir = _make_binary_folder_sa(
        tmp_path / "sa_sparse",
        [10, 42, 105, 250],
        [[10, 40, 80], [20, 60], [30, 70, 90], [15, 35, 55, 75]],
    )

    session = sorrel.open_sorting_analyzer(sa_dir)
    assert session.path == sa_dir
    assert session.n_clusters == 4
    assert [session.unit_id(c) for c in range(4)] == [10, 42, 105, 250]
    assert [session.unit_name(c) for c in range(4)] == ["10", "42", "105", "250"]

    session.set_label(0, "good")
    session.merge([1], 2)  # merge unit 42 into unit 105
    child = session.split(3, [0, 2], by="manual")  # split unit 250 -> [15, 55]

    assert child == 4
    assert session.spike_times(child) == [15, 55]
    assert session.spike_times(3) == [35, 75]
    assert session.parents(2) == [1]
    assert session.parents(child) == [3]
    assert session.origin(child) == "Sorrel[Manual]"
    assert session.unit_id(child) == 251
    assert session.unit_name(child) == "251"

    out_json = tmp_path / "exported" / "curation.json"
    doc = sorrel.export_curation_json(session, out_path=out_json)
    assert out_json.is_file()
    assert sorrel.read_curation(out_json) == doc

    assert isinstance(doc, list), "merges/splits emit SequentialCuration list"
    structural, labels_step = doc
    assert structural["unit_ids"] == [10, 42, 105, 250]
    assert structural["merges"] == [{"unit_ids": [42, 105], "new_unit_id": 105}]
    assert structural["splits"] == [
        {
            "unit_id": 250,
            "mode": "indices",
            "indices": [[0, 2]],
            "new_unit_ids": [251, 252],
        }
    ]
    by_uid = {row["unit_id"]: row["labels"] for row in labels_step["manual_labels"]}
    assert by_uid[10]["quality"] == ["good"]
    assert by_uid[251]["origin"] == ["Sorrel[Manual]"]
    assert by_uid[105]["tags"] == ["tuned"]


def test_open_sorting_analyzer_string_mapped_ids_preserve_names_and_lineage(
    tmp_path: Path,
) -> None:
    names = ["unit_a", "007", "7", "u_12"]
    sa_dir = _make_binary_folder_sa(
        tmp_path / "sa_strings",
        names,
        [[10, 50], [20, 60], [30, 70], [40, 80, 120]],
    )

    session = sorrel.open_sorting_analyzer(sa_dir)
    assert [session.unit_name(c) for c in range(4)] == names
    # Non-distinct-integer string IDs map to dense numeric ids while preserving unit_name
    assert [session.unit_id(c) for c in range(4)] == [0, 1, 2, 3]

    session.set_label(0, "good")
    session.merge([2], 1)  # "7" into "007"
    child = session.split(3, [1], by="algo:rehome")  # split "u_12" -> [80]

    assert session.parents(1) == [2]
    assert session.parents(child) == [3]
    assert session.origin(child) == "Sorrel[Algo:rehome]"
    # New unit ID clears all numeric strings ("007" / "7" -> 8)
    assert session.unit_name(child) == "8"

    doc = sorrel.export_curation_json(session)
    assert isinstance(doc, list)
    structural, labels_step = doc
    assert structural["unit_ids"] == names
    assert structural["merges"] == [{"unit_ids": ["7", "007"], "new_unit_id": "007"}]
    assert structural["splits"] == [
        {
            "unit_id": "u_12",
            "mode": "indices",
            "indices": [[1]],
            "new_unit_ids": ["8", "9"],
        }
    ]
    by_uid = {row["unit_id"]: row["labels"] for row in labels_step["manual_labels"]}
    assert by_uid["unit_a"]["quality"] == ["good"]
    assert by_uid["8"]["origin"] == ["Sorrel[Algo:rehome]"]
    assert by_uid["007"]["tags"] == ["tuned"]


def test_open_sorting_analyzer_object_fast_path_and_materialization(
    tmp_path: Path,
) -> None:
    sa_dir = _make_binary_folder_sa(
        tmp_path / "existing_sa",
        [5, 9],
        [[10, 20], [30, 40]],
    )

    class OnDiskAnalyzer:
        format = "binary_folder"
        folder = sa_dir
        save_calls = 0

        def save_as(self, *, format: str, folder: str) -> None:
            self.save_calls += 1

    on_disk = OnDiskAnalyzer()
    session = sorrel.open_sorting_analyzer(on_disk)
    assert on_disk.save_calls == 0
    assert session.path == sa_dir
    assert [session.unit_id(c) for c in range(2)] == [5, 9]
    del session

    class InMemoryAnalyzer:
        format = "memory"
        folder = None
        saved_to: Path | None = None

        def save_as(self, *, format: str, folder: str) -> None:
            assert format == "binary_folder"
            self.saved_to = Path(folder)
            _make_binary_folder_sa(
                self.saved_to,
                [100, 200],
                [[12, 24], [36, 48]],
            )

    mem = InMemoryAnalyzer()
    target = tmp_path / "materialized_sa"
    session2 = sorrel.open_sorting_analyzer(mem, output_folder=target)
    assert mem.saved_to == target
    assert session2.path == target
    assert [session2.unit_id(c) for c in range(2)] == [100, 200]
    del session2

    with pytest.raises(ValueError, match="output_folder"):
        sorrel.open_sorting_analyzer(sa_dir, output_folder=tmp_path / "unused")

    with pytest.raises(TypeError, match="sorrel-ephys\\[spikeinterface\\]"):
        sorrel.open_sorting_analyzer(object())


def test_export_curation_json_replays_unsaved_journal_and_checks_unrepresentable(
    tmp_path: Path,
) -> None:
    sa_dir = _make_binary_folder_sa(
        tmp_path / "sa_journal",
        [10, 20],
        [[10, 30, 50], [20, 40]],
    )
    custom_journal = tmp_path / "alt.journal"

    session = sorrel.open_sorting_analyzer(sa_dir, journal=custom_journal)
    session.set_label(0, "good")
    session.merge([1], 0)
    # Intentionally do NOT call session.save(): journal alone carries the edits.
    with pytest.raises(ValueError, match="already an open Session"):
        sorrel.export_curation_json(session, journal=custom_journal)
    del session

    assert not (sa_dir / "curation.json").exists()
    doc = sorrel.export_curation_json(sa_dir, journal=custom_journal)
    assert isinstance(doc, list)
    assert doc[0]["merges"] == [{"unit_ids": [20, 10], "new_unit_id": 10}]
    assert doc[1]["manual_labels"] == [
        {
            "unit_id": 10,
            "labels": {
                "quality": ["good"],
                "origin": ["Auto[spikeinterface]"],
                "tags": ["tuned"],
            },
        }
    ]

    # Unrepresentable curation guard
    class FakeSession(sorrel.Session):
        def __init__(self) -> None:
            pass

        def curation(self) -> dict[str, Any]:
            return {
                "format_version": "2",
                "unit_ids": [10],
                "sorrel_unrepresentable": ["add 2 spikes: SI cannot add spikes"],
            }

    fake = FakeSession()
    with pytest.raises(ValueError, match="add 2 spikes"):
        sorrel.export_curation_json(fake)
    unrep = sorrel.export_curation_json(fake, allow_unrepresentable=True)
    assert isinstance(unrep, dict)
    assert unrep["sorrel_unrepresentable"]


def test_apply_sorrel_journal_to_sorting_replays_and_forwards_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sa_dir = _make_binary_folder_sa(
        tmp_path / "sa_apply",
        [3, 7],
        [[10, 30], [20, 40]],
    )
    session = sorrel.open_sorting_analyzer(sa_dir)
    session.set_label(0, "good")
    session.merge([1], 0)

    calls: list[tuple[Any, Any, dict[str, Any]]] = []

    def fake_apply_curation(
        obj: Any, curation: Any, **kwargs: Any
    ) -> dict[str, Any]:
        calls.append((obj, curation, kwargs))
        return {"applied": True, "obj": obj, "curation": curation}

    si_mod = types.ModuleType("spikeinterface")
    si_cur_mod = types.ModuleType("spikeinterface.curation")
    si_cur_mod.apply_curation = fake_apply_curation  # type: ignore[attr-defined]
    si_mod.curation = si_cur_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spikeinterface", si_mod)
    monkeypatch.setitem(sys.modules, "spikeinterface.curation", si_cur_mod)

    sentinel = object()
    # 1. From an open Session
    res1 = sorrel.apply_sorrel_journal_to_sorting(
        sentinel, session, censor_ms=None
    )
    assert res1["applied"] is True
    assert calls[-1][2] == {"censor_ms": None}
    expected_doc = calls[-1][1]

    # 2. From a dataset directory with unsaved journal edits
    del session
    res2 = sorrel.apply_sorrel_journal_to_sorting(sentinel, sa_dir)
    assert res2["curation"] == expected_doc

    # 3. From a standalone curation.json file (and directory containing only curation.json)
    only_dir = tmp_path / "curation_only"
    only_dir.mkdir()
    curation_file = only_dir / "curation.json"
    curation_file.write_text(json.dumps(expected_doc), encoding="utf-8")

    res3 = sorrel.apply_sorrel_journal_to_sorting(sentinel, curation_file)
    assert res3["curation"] == expected_doc
    res4 = sorrel.apply_sorrel_journal_to_sorting(sentinel, only_dir)
    assert res4["curation"] == expected_doc

    with pytest.raises(ValueError, match="curation.json file"):
        sorrel.apply_sorrel_journal_to_sorting(
            sentinel, curation_file, journal=tmp_path / "other.journal"
        )


def test_export_nwb_units_forwards_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict[str, Any] = {}
    fake_nwb_mod = types.ModuleType("sorrel.nwb")

    def fake_add_units(
        session: Any,
        nwbfile: Any,
        *,
        starting_time: float = 0.0,
        description: str | None = None,
        journal: Any = None,
    ) -> str:
        recorded.update(
            session=session,
            nwbfile=nwbfile,
            starting_time=starting_time,
            description=description,
            journal=journal,
        )
        return "mock-units"

    fake_nwb_mod.add_units_to_nwbfile = fake_add_units  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sorrel.nwb", fake_nwb_mod)

    nwbfile = object()
    journal = tmp_path / "custom.journal"
    result = sorrel.export_nwb_units(
        tmp_path,
        nwbfile,
        starting_time=1.25,
        description="demo",
        journal=journal,
    )
    assert result == "mock-units"
    assert recorded == {
        "session": tmp_path,
        "nwbfile": nwbfile,
        "starting_time": 1.25,
        "description": "demo",
        "journal": journal,
    }


def test_missing_optional_extras_raise_helpful_import_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = {"spikeinterface", "pynwb", "hdmf", "numpy", "neuroconv", "pydantic"}
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".", 1)[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    for mod_name in list(sys.modules):
        top = mod_name.split(".", 1)[0]
        if top in blocked or mod_name in ("sorrel.nwb", "sorrel.neuroconv"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    with pytest.raises(ImportError, match='sorrel-ephys\\[spikeinterface\\]'):
        sorrel.apply_sorrel_journal_to_sorting(object(), tmp_path)

    with pytest.raises(ImportError, match='sorrel-ephys\\[spikeinterface\\]'):
        sorrel.open(object(), object())

    with pytest.raises(ImportError, match='sorrel-ephys\\[spikeinterface\\]'):
        sorrel.export_phy(object(), tmp_path / "phy")

    with pytest.raises(ImportError, match='sorrel-ephys\\[nwb\\]'):
        sorrel.export_nwb_units(tmp_path, object())

    with pytest.raises(ImportError, match='sorrel-ephys\\[nwb\\]'):
        importlib.import_module("sorrel.nwb")

    with pytest.raises(ImportError, match='sorrel-ephys\\[neuroconv\\]'):
        importlib.import_module("sorrel.neuroconv")
