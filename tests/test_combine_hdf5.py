"""Tests for `combine-hdf5`: the entries and the root attributes of all files are combined."""

import argparse
import logging

import h5py

from macproqc_helpers.helpers import combine_hdf5_files


def _write(path, key, attrs):
    with h5py.File(path, "w") as f:
        f.create_dataset(key, data=[1.0])
        for k, v in attrs.items():
            f.attrs[k] = v
    return str(path)


def test_entries_and_root_attributes_are_combined(tmp_path):
    a = _write(
        tmp_path / "a.hdf5", "MS:1 ! one", {"software:A": '{"name": "A"}', "obo_version": "1"}
    )
    b = _write(tmp_path / "b.hdf5", "MS:2 ! two", {"software:B": '{"name": "B"}'})
    # without root attributes (like the per-step files of the DDA metrics)
    c = _write(tmp_path / "c.hdf5", "MS:3 ! three", {})
    out = tmp_path / "out.hdf5"

    combine_hdf5_files.combine(argparse.Namespace(hdf_out_name=str(out), files=[c, b, a]))

    with h5py.File(out, "r") as f:
        assert sorted(f.keys()) == ["MS:1 ! one", "MS:2 ! two", "MS:3 ! three"]
        assert dict(f.attrs) == {
            "software:A": '{"name": "A"}',
            "software:B": '{"name": "B"}',
            "obo_version": "1",
        }


def test_conflicting_root_attribute_keeps_first(tmp_path, caplog):
    # the files are combined sorted by name: a.hdf5 comes first
    a = _write(tmp_path / "a.hdf5", "MS:1 ! one", {"obo_version": "1"})
    b = _write(tmp_path / "b.hdf5", "MS:2 ! two", {"obo_version": "2"})
    out = tmp_path / "out.hdf5"

    with caplog.at_level(logging.WARNING):
        combine_hdf5_files.combine(argparse.Namespace(hdf_out_name=str(out), files=[b, a]))

    with h5py.File(out, "r") as f:
        assert f.attrs["obo_version"] == "1"
    assert "obo_version" in caplog.text
