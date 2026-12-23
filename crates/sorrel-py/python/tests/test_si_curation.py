"""The round trip docs/src/usage/saving.md promises: edit a SortingAnalyzer
in sorrel.Session, save, and spikeinterface.curation.apply_curation
reproduces the units. Expected trains come from the original sorting."""
import json
import warnings
from pathlib import Path
from struct import pack

import numpy as np
import pytest
import spikeinterface.core as si
import spikeinterface.curation as sc
import spikeinterface.extractors as se

import sorrel

MOVED = [0, 1, 2, 5]


def make_analyzer(tmp_path: Path, unit_ids=None, *, sorting=None):
    warnings.simplefilter("ignore")
    # SI 0.105's generator names units "0".."4" (strings), as many extractors do.
    rec, sort = si.generate_ground_truth_recording(durations=[3.0], num_units=5, seed=0)
    if sorting is not None:
        sort = sorting(rec.sampling_frequency)
    elif unit_ids is not None:
        sort = sort.rename_units(unit_ids)
    # Sorrel maps the trace from a raw binary named in recording.json.
    si.write_binary_recording(rec, file_paths=[tmp_path / "rec.raw"], dtype="int16")
    raw = se.read_binary(tmp_path / "rec.raw", sampling_frequency=rec.sampling_frequency,
                         num_channels=rec.get_num_channels(), dtype="int16",
                         channel_ids=rec.channel_ids)
    raw.set_probe(rec.get_probe(), in_place=True)
    analyzer = si.create_sorting_analyzer(sort, raw, format="binary_folder",
                                          folder=tmp_path / "sa", sparse=False)
    return analyzer, sort


def test_apply_curation_reproduces_session(tmp_path: Path) -> None:
    analyzer, sort = make_analyzer(tmp_path)
    train = {str(u): sort.get_unit_spike_train(u) for u in sort.unit_ids}
    # Sorrel merges into the target id; SI gives both halves of a split new
    # ids, so the left-behind spikes of "3" get the next free one.
    want = {
        "0": train["0"],
        "2": np.sort(np.concatenate([train["1"], train["2"]])),
        "4": train["4"],
        "5": np.sort(train["3"])[MOVED],
        "6": np.delete(np.sort(train["3"]), MOVED),
    }

    s = sorrel.Session.open(tmp_path / "sa")
    assert [s.unit_id(c) for c in range(s.n_clusters)] == [0, 1, 2, 3, 4]
    s.set_label(0, "good")
    s.set_label(1, "noise")  # merged away: the merged unit keeps "good"
    s.set_label(2, "good")
    s.merge([1], 2)
    new = s.split(3, MOVED)
    np.testing.assert_array_equal(s.spike_times(new), want["5"])
    s.save()
    del s

    doc = sorrel.read_curation(tmp_path / "sa")
    assert isinstance(doc, list), "a history with merges/splits is SI's list form"
    curated = sc.apply_curation(analyzer, doc).sorting
    assert sorted(curated.unit_ids) == sorted(want)
    for uid, spikes in want.items():
        np.testing.assert_array_equal(np.sort(curated.get_unit_spike_train(uid)), spikes)
    quality = dict(zip(curated.unit_ids, curated.get_property("quality")))
    assert quality["0"] == "good"
    assert quality["2"] == "good"


def test_apply_curation_of_a_merge_into_an_emptied_target(tmp_path: Path) -> None:
    """A target an earlier merge emptied takes its own id back: SI creates
    that unit anew at the end of the list and the merge is representable."""
    analyzer, sort = make_analyzer(tmp_path)
    t = {str(u): np.sort(sort.get_unit_spike_train(u)) for u in sort.unit_ids}

    s = sorrel.Session.open(tmp_path / "sa")
    s.merge([1], 0)          # sorrel cluster 1 is empty now
    s.merge([2, 3], 1)       # refill it: a new unit under id 1
    s.save()
    del s

    want = {
        "0": np.concatenate([t["0"], t["1"]]),
        "1": np.concatenate([t["2"], t["3"]]),
        "4": t["4"],
    }
    doc = sorrel.read_curation(tmp_path / "sa")
    assert [m["new_unit_id"] for step in doc for m in step["merges"]] == ["0", "1"]
    curated = sc.apply_curation(analyzer, doc).sorting
    assert sorted(curated.unit_ids) == sorted(want)
    for uid, spikes in want.items():
        np.testing.assert_array_equal(np.sort(curated.get_unit_spike_train(uid)), np.sort(spikes))


def test_apply_curation_after_a_one_source_rekey(tmp_path: Path) -> None:
    """A one-source merge into an emptied unit emits no SI step (cluster 1
    takes unit 2's id); a later merge into emptied cluster 2 from cluster 1
    reuses id 2, which SI accepts because the group holds it."""
    analyzer, sort = make_analyzer(tmp_path)
    t = {str(u): np.sort(sort.get_unit_spike_train(u)) for u in sort.unit_ids}

    s = sorrel.Session.open(tmp_path / "sa")
    s.merge([1], 0)
    s.merge([2], 1)
    s.merge([1, 3], 2)
    s.save()
    del s

    want = {"0": np.concatenate([t["0"], t["1"]]), "2": np.concatenate([t["2"], t["3"]]), "4": t["4"]}
    curated = sc.apply_curation(analyzer, sorrel.read_curation(tmp_path / "sa")).sorting
    assert sorted(curated.unit_ids) == sorted(want)
    for uid, spikes in want.items():
        np.testing.assert_array_equal(np.sort(curated.get_unit_spike_train(uid)), np.sort(spikes))


def test_apply_curation_reproduces_split_labels_and_repeated_edits(tmp_path: Path) -> None:
    """A history one Curation cannot express: a label on a split child,
    merging a split child, splitting a merged unit and splitting one unit
    twice. Expected unit ids and trains come from the original sorting."""
    analyzer, sort = make_analyzer(tmp_path)
    t = {str(u): np.sort(sort.get_unit_spike_train(u)) for u in sort.unit_ids}

    s = sorrel.Session.open(tmp_path / "sa")
    a = s.split(0, [0])          # labelled child
    s.set_label(a, "good")
    b = s.split(2, [0])          # child merged into unit 1
    s.merge([b], 1)
    s.merge([4], 3)              # unit 3 absorbs unit 4, then gets split
    s.split(3, [0])
    s.split(1, [0])              # first split of (the remainder of) unit 1
    s.split(1, [0])              # second split of the same sorrel cluster
    s.save()
    del s

    u1 = np.sort(np.concatenate([t["1"], t["2"][[0]]]))
    u3 = np.sort(np.concatenate([t["3"], t["4"]]))
    # Child ids follow sorrel's allocated cluster ids ("5".."9"); the spikes
    # left behind get fresh ids above every id the history allocates
    # ("10".."14"), in split order.
    want = {
        "5": t["0"][[0]],
        "10": np.delete(t["0"], [0]),
        "11": np.delete(t["2"], [0]),
        "7": u3[[0]],
        "12": u3[1:],
        "8": u1[0:1],
        "9": u1[1:2],
        "14": u1[2:],
    }

    curated = sc.apply_curation(analyzer, sorrel.read_curation(tmp_path / "sa")).sorting
    assert sorted(curated.unit_ids) == sorted(want)
    for uid, spikes in want.items():
        np.testing.assert_array_equal(np.sort(curated.get_unit_spike_train(uid)), spikes)
    quality = dict(zip(curated.unit_ids, curated.get_property("quality")))
    assert quality["5"] == "good"
    assert [q for u, q in quality.items() if u != "5"] == [""] * (len(want) - 1)


@pytest.mark.parametrize("tie_order", [(0, 1), (1, 0)])
def test_apply_curation_merge_split_equal_frame_row_order(tmp_path: Path, tie_order) -> None:
    def sorting(sample_rate):
        spikes = np.array(
            [(100, slot, 0, slot) for slot in tie_order] + [(200, 1, 0, 2)],
            dtype=[("sample_index", "i8"), ("unit_index", "i8"),
                   ("segment_index", "i8"), ("source_row", "i8")],
        )
        return si.NumpySorting(spikes, sample_rate, ["0", "1"])

    _, original = make_analyzer(tmp_path, sorting=sorting)
    sa = tmp_path / "sa"
    s = sorrel.Session.open(sa)
    s.merge([0], 1)
    child = s.split(1, [0])
    s.save()

    # Sorrel's saved global rows break frame ties by original cluster slot.
    # Read SI's original row marker, not a train whose equal frames compare equal.
    sorrel_slots = np.load(sa / "spike_clusters.npy")[:2]
    assert sorrel_slots.tolist() == [child, 1]
    si_id = {child: str(child), 1: str(child + 1)}
    sorrel_units = {row: si_id[slot] for row, slot in enumerate(sorrel_slots)}
    with pytest.raises(ValueError, match="equal-frame spikes from different original units"):
        sorrel.read_curation(sa)

    # Bypass the guard to see which source rows SI would assign.
    doc = json.loads((sa / "curation.json").read_text())
    curated = sc.apply_curation(original, doc, censor_ms=None)
    tied = curated.to_spike_vector()[:2]
    actual = dict(zip(tied["source_row"], curated.unit_ids[tied["unit_index"]]))
    if tie_order == (0, 1):
        assert actual == sorrel_units
    else:
        assert actual == {0: sorrel_units[1], 1: sorrel_units[0]}


def test_apply_curation_after_rehome_batch_edits_donor_remainder(tmp_path: Path) -> None:
    def sorting(sample_rate):
        trains = {"0": [100, 300, 500, 700], "1": [200, 600], "2": [400]}
        return si.NumpySorting.from_unit_dict(
            {uid: np.array(spikes) for uid, spikes in trains.items()}, sample_rate,
        )

    analyzer, _ = make_analyzer(tmp_path, sorting=sorting)
    sa = tmp_path / "sa"
    journal = tmp_path / "rehome.journal"
    # The Python API has no batch method. Seed one v3 journal Node using
    # its native header and the MessagePack form of Batch([Split, Merge]).
    sorrel.Session.open(sa, journal=journal)
    batch = (
        b"\x81\xa4Node\x95\x00\xc0\xa5Human\x00"
        b"\x81\xa5Batch\x91\x92"
        b"\x81\xa5Split\x94\x00\x92\x00\x02\x03\xa6Manual"
        b"\x81\xa5Merge\x92\x91\x03\x01"
    )
    with journal.open("ab") as f:
        f.write(pack("<I", len(batch)) + batch)

    s = sorrel.Session.open(sa, journal=journal)
    assert s.spike_times(1) == [100, 200, 500, 600]
    s.undo()
    assert s.spike_times(0) == [100, 300, 500, 700]
    assert s.spike_times(1) == [200, 600]
    s.redo()
    child = s.split(0, [0])
    s.set_label(0, "noise")
    s.set_label(1, "good")
    s.set_label(child, "mua")
    s.save()

    # SI allocates "5" for the first remainder and "6" for its remainder;
    # Sorrel kept slot 0 for both. The second split has to address SI's "5".
    curated = sc.apply_curation(analyzer, sorrel.read_curation(sa)).sorting
    expected = {"1": (1, [100, 200, 500, 600], "good"),
                "2": (2, [400], "unsorted"),
                "4": (child, [300], "mua"),
                "6": (0, [700], "noise")}
    assert set(curated.unit_ids) == expected.keys()
    quality = dict(zip(curated.unit_ids, curated.get_property("quality")))
    for uid, (slot, spikes, label) in expected.items():
        assert s.spike_times(slot) == spikes
        assert s.labels()[slot] == label
        np.testing.assert_array_equal(curated.get_unit_spike_train(uid), spikes)
        assert quality[uid] == ("" if label == "unsorted" else label)


def test_reopen_undo_relabel_restores_presession_label(tmp_path: Path) -> None:
    # sorrel rewrites curation.json with the head's labels, and replaying the
    # journal onto those would make undo restore the edited label.
    make_analyzer(tmp_path)
    (tmp_path / "sa" / "curation.json").write_text(json.dumps({
        "format_version": "2",
        "unit_ids": ["0", "1", "2", "3", "4"],
        "label_definitions": {"quality": {"label_options": ["good", "mua", "noise"],
                                          "exclusive": True}},
        "manual_labels": [{"unit_id": "2", "labels": {"quality": ["mua"]}}],
    }))
    s = sorrel.Session.open(tmp_path / "sa")
    assert s.labels()[2] == "mua"
    s.set_label(2, "good")
    s.save()
    # A competing --discard-journal open fails while the session holds the
    # journal, and must leave the label snapshot alone.
    with pytest.raises(Exception):
        sorrel.Session.open(tmp_path / "sa", discard_journal=True)
    del s
    s = sorrel.Session.open(tmp_path / "sa")
    assert s.labels()[2] == "good"
    s.undo()
    assert s.labels()[2] == "mua"


def test_reopen_undo_merge_restores_source_label(tmp_path: Path) -> None:
    # The merged-away source's label is not in the final labels step (the
    # unit is gone), so it can only come from the label source the journal
    # replays onto. Unit 1's "noise" comes from an earlier curation.json.
    make_analyzer(tmp_path)
    (tmp_path / "sa" / "curation.json").write_text(json.dumps({
        "format_version": "2",
        "unit_ids": ["0", "1", "2", "3", "4"],
        "label_definitions": {"quality": {"label_options": ["good", "mua", "noise"],
                                          "exclusive": True}},
        "manual_labels": [{"unit_id": "1", "labels": {"quality": ["noise"]}}],
    }))
    s = sorrel.Session.open(tmp_path / "sa")
    assert s.labels()[1] == "noise"
    s.set_label(2, "good")
    s.merge([1], 2)
    s.save()
    del s
    s = sorrel.Session.open(tmp_path / "sa")
    assert s.labels()[2] == "good"
    s.undo()
    assert s.labels()[1] == "noise"
    assert s.labels()[2] == "good"


def test_read_curation_rejects_unrepresentable_edits(tmp_path: Path) -> None:
    # A rescue (AddSpikes) has no SI curation slot; the document records it
    # and the reader refuses instead of silently dropping spikes.
    p = tmp_path / "curation.json"
    p.write_text(json.dumps({
        "format_version": "2",
        "unit_ids": ["0"],
        "sorrel_unrepresentable": ["add 3 spikes to 1 clusters: SI cannot add spikes"],
    }))
    with pytest.raises(ValueError, match="add 3 spikes"):
        sorrel.read_curation(p)


def test_string_unit_ids_survive(tmp_path: Path) -> None:
    # Ids that are not distinct integers: written back verbatim, and the
    # NWB Units table keeps them in unit_name beside integer row ids.
    from datetime import datetime, timezone

    from pynwb import NWBFile

    from sorrel.nwb import add_units_to_nwbfile

    names = ["unit_a", "007", "7", "b", "12"]
    analyzer, sort = make_analyzer(tmp_path, names)
    t = {u: np.sort(sort.get_unit_spike_train(u)) for u in names}
    s = sorrel.Session.open(tmp_path / "sa")
    assert [s.unit_name(c) for c in range(5)] == names
    s.set_label(0, "good")
    s.merge([2], 1)  # "7" into "007"
    child = s.split(3, [0])
    s.save()

    curated = sc.apply_curation(analyzer, sorrel.read_curation(tmp_path / "sa")).sorting
    # New ids clear every id that reads as a number ("12"): child "13", remainder "14".
    want = {"unit_a": t["unit_a"], "007": np.sort(np.concatenate([t["007"], t["7"]])),
            "12": t["12"], "13": t["b"][[0]], "14": t["b"][1:]}
    assert s.unit_name(child) == "13"
    assert sorted(curated.unit_ids) == sorted(want)
    for uid, spikes in want.items():
        np.testing.assert_array_equal(np.sort(curated.get_unit_spike_train(uid)), spikes)
    assert dict(zip(curated.unit_ids, curated.get_property("quality")))["unit_a"] == "good"

    nwb = NWBFile("x", "x", datetime(2026, 1, 1, tzinfo=timezone.utc))
    df = add_units_to_nwbfile(s, nwb).to_dataframe()
    assert sorted(df["unit_name"]) == sorted(["unit_a", "007", "12", "13", "b"])


def test_non_contiguous_int_ids_and_ergonomic_roundtrip(tmp_path: Path) -> None:
    """Verify open_sorting_analyzer, export_curation_json, and
    apply_sorrel_journal_to_sorting preserve non-contiguous integer unit IDs,
    merge/split lineage, and unsaved journal edits end-to-end with SI."""
    sparse_ids = [10, 42, 105, 200, 999]
    analyzer, sort = make_analyzer(tmp_path, sparse_ids)
    t = {u: np.sort(sort.get_unit_spike_train(u)) for u in sparse_ids}

    s = sorrel.open_sorting_analyzer(analyzer)
    assert [s.unit_id(c) for c in range(5)] == sparse_ids
    s.set_label(0, "good")
    s.merge([1], 2)  # merge 42 into 105
    child = s.split(3, [0, 2], by="manual")  # split unit 200
    assert s.parents(2) == [1]
    assert s.parents(child) == [3]
    assert s.origin(child) == "Sorrel[Manual]"
    assert s.unit_id(child) == 1000

    exported = tmp_path / "out_curation.json"
    doc = sorrel.export_curation_json(s, out_path=exported)
    assert exported.is_file()
    assert sorrel.read_curation(exported) == doc
    sa_dir = s.path
    assert sa_dir is not None
    del s  # intentionally without save(): apply_sorrel_journal_to_sorting replays journal

    curated = sorrel.apply_sorrel_journal_to_sorting(analyzer, sa_dir).sorting
    want = {
        10: t[10],
        105: np.sort(np.concatenate([t[42], t[105]])),
        999: t[999],
        1000: t[200][[0, 2]],
        1001: np.delete(t[200], [0, 2]),
    }
    assert sorted(curated.unit_ids) == sorted(want)
    for uid, spikes in want.items():
        np.testing.assert_array_equal(
            np.sort(curated.get_unit_spike_train(uid)), spikes
        )
    quality = dict(zip(curated.unit_ids, curated.get_property("quality")))
    assert quality[10] == "good"
