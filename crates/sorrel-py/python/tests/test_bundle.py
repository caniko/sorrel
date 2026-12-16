"""Janus v1 public API round trips. No sorter, GUI, NumPy or external bundle."""

import hashlib
import json
import re
import struct
from pathlib import Path

import pytest

import sorrel


BIG = 2**53 + 1
JOURNAL = "curation_journal.jsonl"
LABEL = {
    "seq": 1, "timestamp_utc": "2026-01-03T10:00:00Z", "author": "producer",
    "class": "topological", "kind": "LabelUnit", "payload": {"unit_idx": 0, "label": "good"},
}
COEFFICIENTS = [
    [[0, 0], [-6, 0], [0, 0]],
    [[0, 0], [0, 6], [0, 0]],
    [[0, 0], [-12, 0], [0, 0]],
]


def _npy(path, dtype, values, shape=None):
    fmt = {"i8": "q", "u4": "I", "i4": "i", "u2": "H", "f4": "f"}[dtype]
    shape = shape or (len(values),)
    header = f"{{'descr': '<{dtype}', 'fortran_order': False, 'shape': {shape}, }}".encode()
    header += b" " * (-(11 + len(header)) % 64) + b"\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
                     + struct.pack(f"<{len(values)}{fmt}", *values))


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _event(event_id, tick, version, component=-1, segment=0):
    return dict(event_id=event_id, segment_id=segment, sample_index=tick,
                fractional_offset=0.0, amplitude_rel=1.0, unit_idx=int(version == 1),
                template_version_idx=version, component_id=component, flags=0)


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value) + "\n")

    segments = []
    # Each nonzero central knot of size 6 renders [1, 4, 1] at zero shift.
    for i, size in enumerate((32, 24)):
        volt = [0.0] * (size * 2)
        if i == 0:
            volt[10] = 0.5
            volt[14:20] = [-3, 1, -12, 4, -3, 1]
            volt[30:36] = [-1, 0, -4, 0, -1, 0]
        else:
            volt[17], volt[36] = 2, 1
            volt[30:36] = [-2, 0, -8, 0, -2, 0]
        path = f"trace{i}.f32"
        (tmp_path / path).write_bytes(struct.pack(f"<{len(volt)}f", *volt))
        segments.append(dict(segment_id=i, start_sample=i * 32, n_samples=size, path=path))
    write("segments.json", segments)
    write("template_versions.json", [
        dict(template_version_idx=i, unit_idx=unit, unit_id=f"cell-{unit}",
             template_version=f"v{i}", origin="refit" if i == 2 else "initial")
        for i, unit in enumerate((0, 1, 0))
    ])
    templates = tmp_path / "templates.npy"
    _npy(templates, "f4", [x for v in COEFFICIENTS for row in v for x in row], (3, 3, 2))

    # Wire order at sample 8 is 0, 1, BIG; spike order is 1, BIG, 0.
    # The last two events have the same unit and local tick in different recordings.
    events = [_event(0, 8, 1, 0), _event(1, 8, 0, 0), _event(BIG, 8, 2),
              _event(-BIG, 16, 0), _event(BIG + 2, 16, 2, 2, 1)]
    columns = tmp_path / "events"
    columns.mkdir()
    dtypes = dict(event_id="i8", segment_id="u4", sample_index="i8", fractional_offset="f4",
                  amplitude_rel="f4", unit_idx="i4", template_version_idx="i4",
                  component_id="i8", flags="u2")
    for key, dtype in dtypes.items():
        _npy(columns / f"{key}.npy", dtype, [e[key] for e in events])

    def alt(idx, score, fits, **extra):
        return dict(alt_idx=idx, score=score, loss_delta=None, seed_ids=[], events=fits, **extra)

    components = [
        dict(component_id=0, segment_id=0, t_start=4, t_stop=12, status="ambiguous",
             ambiguity_margin=0.25, unexplained_residual_energy=0.25, n_primary_seeds=2,
             selected_alternative_idx=0, rejected=[], alternatives=[
                 alt(0, 4.0, events[:2]), alt(1, 3.75, [_event(2, 7, 1, 0), events[1]]),
                 alt(7, 0.0, []), alt(9, -1.0, [], replayable=False),
             ]),
        dict(component_id=1, segment_id=1, t_start=4, t_stop=12, status="abstained",
             ambiguity_margin=None, unexplained_residual_energy=4, n_primary_seeds=1,
             selected_alternative_idx=None, alternatives=[], rejected=[
                 dict(seed_id=3, reason="abstained", unit_idx=1, template_version_idx=1,
                      sample_index=8, fractional_offset=0.25, amplitude_rel=0.5,
                      singleton_loss_delta=0.25),
             ]),
        dict(component_id=2, segment_id=1, t_start=12, t_stop=20, status="truncated",
             ambiguity_margin=None, unexplained_residual_energy=1, n_primary_seeds=1,
             selected_alternative_idx=0, rejected=[], alternatives=[alt(0, None, events[-1:])]),
    ]
    index = []
    with (tmp_path / "components.jsonl").open("wb") as f:
        for component in components:
            line = (json.dumps(component) + "\n").encode()
            index.extend((f.tell(), len(line)))
            f.write(line)
    _npy(tmp_path / "components.idx.npy", "i8", index, (len(components), 2))
    write(JOURNAL, LABEL)
    event_bytes = b"".join(p.read_bytes() for p in sorted(columns.iterdir()))
    write("manifest.json", dict(
        schema="janus-bundle/v1", producer=dict(name="pytest", version="1"),
        sampling_rate_hz=20000, n_channels=2, channel_groups=["a", "b"],
        channel_positions_um=[[0, 0, 0], [0, 20, 0]],
        views=dict(spike_band=dict(dtype="float32", scale_uv=1, available=True)),
        template_window=dict(pre_samples=1, post_samples=2, n_samples=3),
        capabilities=dict(multi_segment=True, multi_version_templates=True, sub_sample_times=True),
        invariants=dict(
            templates_sha256=hashlib.sha256(templates.read_bytes()).hexdigest(),
            events_sha256=hashlib.sha256(event_bytes).hexdigest(),
            residual_l2_by_segment=[0.5, 5**0.5],
        ),
    ))
    return tmp_path


def _ids(events):
    return [e["event_id"] for e in events]


def _units(s):
    return {e["event_id"]: e["unit_idx"] for e in s.events()}


def test_active_model_and_ranked_evidence(bundle):
    before = _snapshot(bundle)
    s = sorrel.open_bundle(bundle)
    assert isinstance(s, sorrel.BundleSession)
    assert s.journal() == [LABEL]
    assert s.labels() == {0: "good", 1: "unsorted"}
    assert s.templates() == COEFFICIENTS
    assert [(v["unit_idx"], v["template_version"]) for v in s.template_versions()] == [
        (0, "v0"), (1, "v1"), (0, "v2"),
    ]
    original = s.events()
    assert _ids(original) == [0, 1, BIG, -BIG, BIG + 2]
    assert [(e["segment_id"], e["sample_index"]) for e in original[-2:]] == [(0, 16), (1, 16)]
    assert s.components()[1]["rejected"][0]["seed_id"] == 3
    assert {a["alt_idx"]: _ids(a["events"]) for a in s.alternatives(0)} == {
        0: [0, 1], 1: [2, 1], 7: [], 9: [],
    }
    ranked = s.suggest()["generative"]
    assert [r["score"] for r in ranked] == sorted((r["score"] for r in ranked), reverse=True)
    assert [(r["kind"], r["segment_id"], r["evidence"]["component_id"]) for r in ranked
            if "component_id" in r["evidence"]] == [
        ("ambiguous_component", 0, 0), ("truncated_component", 1, 2),
    ]
    s.apply_command("select_alternative", component_id=0, alt_idx=7)
    assert s.events() == original[2:]  # scored silence keeps the isolated same-tick event
    assert s.components()[0]["selected_alternative_idx"] == 7
    s.undo()
    assert s.events() == original
    s.apply_command("resolve_duplicate", component_id=0, keep_event_ids=[0, 1],
                    drop_event_ids=[], mode="superposition")
    assert s.events() == original
    assert s.components()[0]["selected_alternative_idx"] is None
    assert _snapshot(bundle) == before


def test_identity_merge_split_and_replay(bundle):
    s = sorrel.open_bundle(str(bundle))
    baseline = _units(s)
    assert baseline == {0: 1, 1: 0, BIG: 0, -BIG: 0, BIG + 2: 0}
    version = s.apply_command("split", source_unit_idx=0, event_ids=[BIG, -BIG], new_unit_idx=73)
    split = {0: 1, 1: 0, BIG: 73, -BIG: 73, BIG + 2: 0}
    assert _units(s) == split
    s.undo()
    assert _units(s) == baseline and 73 not in s.labels()
    assert s.redo() == version
    s.apply_command("label", {"unit_idx": 73}, label="mua", author="Lin")
    s.apply_command("merge", {"source_unit_idxs": [1], "target_unit_idx": 73})
    assert _units(s) == {**split, 0: 73}
    s.undo()
    assert _units(s) == split
    s.redo()
    s.save_journal()
    reopened = sorrel.open_bundle(bundle)
    assert _units(reopened) == {**split, 0: 73}
    assert reopened.labels()[73] == "mua"
    history = reopened.journal()
    assert [r["kind"] for r in history] == ["LabelUnit", "SplitUnit", "LabelUnit", "MergeUnits"]
    ids = history[1]["payload"]["event_ids"]
    assert ids == [BIG, -BIG] and all(type(i) is int for i in ids)
    assert history[2]["author"] == "Lin"


def test_mixed_history_save_and_note_provenance(bundle):
    before = _snapshot(bundle)
    s = sorrel.open_bundle(bundle)
    s.apply_command("SelectAlternative", {"component_id": 0, "alt_idx": 1})
    assert _ids(s.events()) == [2, 1, BIG, -BIG, BIG + 2]
    s.apply_command("ResolveDuplicate", component_id=0, keep_event_ids=[1],
                    drop_event_ids=[2], mode="single_unit")
    assert _ids(s.events()) == [1, BIG, -BIG, BIG + 2]
    note = dict(target_kind="event", target_id=-BIG, text="  Check overlap.\nSame tick.  ")
    s.apply_command("SetNote", note, author="A")
    s.apply_command("request_delete_event", event_id=BIG)
    s.apply_command("set_note", note, author="B")
    path = s.journal()
    for _ in range(4):
        s.undo()
    assert s.journal() == path[:2]
    assert s.pending_requests() == [] and s.notes() == []
    assert _ids(s.events()) == [2, 1, BIG, -BIG, BIG + 2]
    for _ in range(4):
        s.redo()
    assert s.journal() == path
    assert s.pending_requests() == [path[4]]
    assert _snapshot(bundle) == before
    journal_path = Path(s.save_journal())
    assert journal_path.is_absolute() and journal_path.samefile(bundle / JOURNAL)
    saved = _snapshot(bundle)
    s.save_journal()
    assert _snapshot(bundle) == saved
    assert {k: v for k, v in saved.items() if k.name not in (JOURNAL, "notes.jsonl")} == {
        k: v for k, v in before.items() if k.name != JOURNAL
    }
    records = _lines(bundle / JOURNAL)
    assert records == path
    assert records[0] == LABEL
    assert [r["class"] for r in records] == ["topological"] * 4 + ["physical", "topological"]
    assert records[4]["kind"] == "RequestDeleteEvent" and records[4]["payload"] == {"event_id": BIG}
    prev = 0
    for record in records:
        assert set(record) == {"seq", "timestamp_utc", "author", "class", "kind", "payload"}
        assert type(record["seq"]) is int and prev < record["seq"] < 2**64
        prev = record["seq"]
        timestamp = record["timestamp_utc"]
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]00:00)", timestamp)
    reopened = sorrel.open_bundle(bundle)
    assert reopened.events() == s.events()
    assert reopened.notes() == s.notes()
    assert reopened.pending_requests() == [records[4]]
    # Both records are mirrored in notes.jsonl; equal text at distinct seqs is not a duplicate.
    seqs = [records[3]["seq"], records[5]["seq"]]
    assert [n["seq"] for n in _lines(bundle / "notes.jsonl")] == seqs
    for session in (s, reopened):
        assert [(n["seq"], n["journal"]["author"], n["target_id"], n["text"]) for n in session.notes()] == [
            (seqs[0], "A", -BIG, note["text"]), (seqs[1], "B", -BIG, note["text"]),
        ]
    reopened.undo()
    assert [n["seq"] for n in reopened.notes()] == seqs[:1]
    with pytest.raises(RuntimeError, match="saved"):
        reopened.save_journal()
    assert _snapshot(bundle) == saved


def test_physical_requests_never_change_events(bundle):
    s = sorrel.open_bundle(bundle)
    original = s.events()
    requests = [
        ("PromoteAbstention", dict(component_id=1, rejected_seed_id=3, target_unit_idx=1)),
        ("RequestRescueSpike", dict(segment_id=1, sample_index=16, channel_hint=None, target_unit_idx=0)),
        ("RequestDeleteEvent", dict(event_id=-BIG)),
        ("ApplyRefitPatch", dict(refit_id="fit-1", component_id=None, replaced_event_ids=[-BIG],
                                 new_events=[_event(42, 17, 0)], new_residual_l2=0.25,
                                 patch_sha256="af" * 32)),
    ]
    for kind, payload in requests:
        s.apply_command(kind, payload)
        assert s.events() == original
    assert [(r["kind"], r["payload"]) for r in s.pending_requests()] == requests
    s.undo()
    assert [(r["kind"], r["payload"]) for r in s.pending_requests()] == requests[:-1]
    s.redo()
    s.save_journal()
    reopened = sorrel.open_bundle(bundle)
    assert reopened.pending_requests() == s.journal()[1:]
    assert reopened.events() == original


@pytest.mark.parametrize("kind,payload", [
    ("LabelUnit", dict(unit_idx=0, label="excellent")),
    ("merge_units", dict(source_unit_idxs=[0], target_unit_idx=99)),
    ("split_unit", dict(source_unit_idx=0, event_ids=[1, 1], new_unit_idx=4)),
    ("SplitUnit", dict(source_unit_idx=0, event_ids=[0], new_unit_idx=4)),
    ("SplitUnit", dict(source_unit_idx=0, event_ids=[1], new_unit_idx=1)),
    ("SplitUnit", dict(source_unit_idx=0, event_ids=[1], new_unit_idx=-1)),
    ("SplitUnit", dict(source_unit_idx=0, event_ids=[1], new_unit_idx=2**31)),
    ("SelectAlternative", dict(component_id=2, alt_idx=0)),  # no score
    ("SelectAlternative", dict(component_id=0, alt_idx=9)),  # not replayable
    ("resolve_duplicate", dict(component_id=0, keep_event_ids=[1], drop_event_ids=[1], mode="single_unit")),
    ("ResolveDuplicate", dict(component_id=0, keep_event_ids=[0], drop_event_ids=[], mode="single_unit")),
    ("ResolveDuplicate", dict(component_id=0, keep_event_ids=[0], drop_event_ids=[BIG + 2],
                              mode="single_unit")),
    ("PromoteAbstention", dict(component_id=1, rejected_seed_id=4, target_unit_idx=1)),
    ("RequestDeleteEvent", dict(event_id=1.0)),
    ("RequestDeleteEvent", dict(event_id=2**63)),
    ("RequestDeleteEvent", dict(event_id=2)),  # inactive alternative
    ("RequestRescueSpike", dict(segment_id=0, sample_index=32, channel_hint=None, target_unit_idx=0)),
    ("RequestRescueSpike", dict(segment_id=1, sample_index=48, channel_hint=0, target_unit_idx=0)),
    ("RequestRescueSpike", dict(segment_id=2, sample_index=8, channel_hint=None, target_unit_idx=0)),
    ("apply_refit_patch", dict(refit_id="other", component_id=2, replaced_event_ids=[BIG + 2],
                               new_events=[_event(42, 16, 2, component=2, segment=0)],
                               new_residual_l2=0.25, patch_sha256="ab" * 32)),
])
def test_invalid_command_has_no_effect(bundle, kind, payload):
    s = sorrel.open_bundle(bundle)
    original = s.events()
    with pytest.raises(ValueError):
        s.apply_command(kind, **payload)
    assert s.events() == original and s.journal() == [LABEL]


@pytest.mark.parametrize("change", [
    {"seq": 1}, {"class": "physical"}, {"timestamp_utc": "2026-01-01T10:00:00+01:00"},
    {"kind": "SplitUnit", "payload": {"source_unit_idx": 0, "event_ids": [12345], "new_unit_idx": 3}},
])
def test_malformed_or_foreign_journal_refused(bundle, change):
    with (bundle / JOURNAL).open("a") as f:
        f.write(json.dumps({**LABEL, "seq": 2, **change}) + "\n")
    before = _snapshot(bundle)
    with pytest.raises(RuntimeError):
        sorrel.open_bundle(bundle)
    assert _snapshot(bundle) == before


def test_stale_session_cannot_overwrite_notes(bundle):
    (bundle / JOURNAL).unlink()
    first = sorrel.open_bundle(bundle)
    other = sorrel.open_bundle(bundle)
    first.apply_command("SetNote", target_kind="unit", target_id=0, text="confirmed")
    other.apply_command("set_note", target_kind="component", target_id=1, text="review")
    assert not (bundle / JOURNAL).exists() and not (bundle / "notes.jsonl").exists()
    first.save_journal()
    saved = _snapshot(bundle)
    with pytest.raises(RuntimeError, match="changed outside"):
        other.save_journal()
    assert _snapshot(bundle) == saved
    mirror, = _lines(bundle / "notes.jsonl")
    assert mirror["text"] == "confirmed"
    mirror["text"] = "conflicting mirror"
    (bundle / "notes.jsonl").write_text(json.dumps(mirror) + "\n")
    with pytest.raises(RuntimeError, match="conflicting SetNote"):
        sorrel.open_bundle(bundle)
