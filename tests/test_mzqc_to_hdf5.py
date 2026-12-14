"""
Tests for `mzqc-to-hdf5`, using the real DIAuditor (OpenMS) output of a small Thermo DIA run
(tests/data/sample_small_raw.mzQC).

The ontology download is disabled for all tests (the bundled PSI-MS OBO is used instead),
so the tests do not depend on network access. The DIAuditor output contains neither table
values nor unknown accessions: these are added to a modified copy of the fixture to test
the table conversion and the name fallbacks (and their "comment" attributes).
"""

import argparse
import json
from importlib import resources
from pathlib import Path

import h5py
import numpy as np
import pytest

from macproqc_helpers.helpers import hdf5_to_mzqc, mzqc_to_hdf5
from macproqc_helpers.utils import obo

FIXTURE = Path(__file__).parent / "data" / "sample_small_raw.mzQC"

EXPECTED_KEYS = [
    "MS:4000059 ! number_of_MS1_spectra",
    "MS:4000060 ! number_of_MS2_spectra",
    "MS:4000061 ! MS1_density_quantiles",
    "MS:4000062 ! MS2_density_quantiles",
    "MS:4000067 ! MS_run_duration",
    "MS:4000069 ! m_z_acquisition_range",
    "MS:4000070 ! retention_time_acquisition_range",
    "MS:4000190 ! MS1_TIC_quantile_RT",
    "MS:4000191 ! MS2_TIC_quantile_RT",
    "MS:4000192 ! MS1_median_cycle_time",
    "MS:4000193 ! DIA_isolation_window_median_cycle_time",
    # the same name is used by two terms in the ontology: the accession number is appended
    "MS:4000194 ! DIA_isolation_window_count_4000194",
    "MS:4000195 ! DIA_isolation_window_m_z_widths",
    "MS:4000196 ! DIA_isolation_window_count_4000196",
    "MS:4000197 ! DIA_isolation_window_half_TIC_RT",
    "MS:4000198 ! DIA_isolation_window_TIC",
    "MS:4000199 ! DIA_isolation_window_peak_count",
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Use the bundled ontology instead of downloading the current one."""

    def no_download(url):
        raise OSError("offline (test)")

    monkeypatch.setattr(obo, "_download", no_download)


def _convert(mzqc_path, tmp_path) -> Path:
    out_hdf5 = tmp_path / "out.hdf5"
    mzqc_to_hdf5.convert(argparse.Namespace(mzqc=str(mzqc_path), out_hdf5=str(out_hdf5)))
    return out_hdf5


@pytest.fixture
def hdf5(tmp_path):
    with h5py.File(_convert(FIXTURE, tmp_path), "r") as f:
        yield f


def test_all_metrics_converted(hdf5):
    assert sorted(hdf5.keys()) == sorted(EXPECTED_KEYS)


@pytest.mark.parametrize(
    "key, expected",
    [
        ("MS:4000059 ! number_of_MS1_spectra", [611]),
        ("MS:4000060 ! number_of_MS2_spectra", [4888]),
        ("MS:4000061 ! MS1_density_quantiles", [280, 636, 1018]),
        ("MS:4000194 ! DIA_isolation_window_count_4000194", [8]),
        ("MS:4000195 ! DIA_isolation_window_m_z_widths", [50.0, 50.0]),
        ("MS:4000196 ! DIA_isolation_window_count_4000196", [611, 611]),
        ("MS:4000199 ! DIA_isolation_window_peak_count", [141, 298]),
    ],
)
def test_exact_values(hdf5, key, expected):
    assert hdf5[key][:].tolist() == expected


@pytest.mark.parametrize(
    "key, expected",
    [
        ("MS:4000067 ! MS_run_duration", [1862.191978224]),
        ("MS:4000070 ! retention_time_acquisition_range", [0.0772728, 1862.269251024]),
        ("MS:4000198 ! DIA_isolation_window_TIC", [131026257.65625, 914358514.703125]),
    ],
)
def test_float_values(hdf5, key, expected):
    np.testing.assert_allclose(hdf5[key][:], expected)


def test_dtypes(hdf5):
    for key in [
        "MS:4000059 ! number_of_MS1_spectra",
        "MS:4000194 ! DIA_isolation_window_count_4000194",
    ]:
        assert np.issubdtype(hdf5[key].dtype, np.integer)
    for key in [
        "MS:4000070 ! retention_time_acquisition_range",
        "MS:4000198 ! DIA_isolation_window_TIC",
    ]:
        assert np.issubdtype(hdf5[key].dtype, np.floating)


def test_attributes(hdf5):
    # both carry the same (duplicated) name in the PSI-MS ontology, but get distinct keys
    assert (
        hdf5["MS:4000194 ! DIA_isolation_window_count_4000194"].attrs["qc_name"]
        == "DIA isolation window count"
    )
    assert (
        hdf5["MS:4000196 ! DIA_isolation_window_count_4000196"].attrs["qc_name"]
        == "DIA isolation window count"
    )

    # leading whitespace in the name is stripped
    assert hdf5["MS:4000190 ! MS1_TIC_quantile_RT"].attrs["qc_name"] == "MS1 TIC quantile RT"

    units = {
        "MS:4000067 ! MS_run_duration": ("UO:0000010", "second"),
        "MS:4000190 ! MS1_TIC_quantile_RT": ("UO:0000031", "minute"),
        "MS:4000059 ! number_of_MS1_spectra": ("UO:0000189", "count unit"),
        "MS:4000195 ! DIA_isolation_window_m_z_widths": ("MS:1000040", "m/z"),
    }
    for key, (unit_accession, unit_name) in units.items():
        assert hdf5[key].attrs["unit_accession"] == unit_accession
        assert hdf5[key].attrs["unit_name"] == unit_name
        assert hdf5[key].attrs["qc_description"]


def test_metadata(hdf5):
    assert hdf5.attrs["mzqc_label"] == "sample_small_raw"
    assert hdf5.attrs["mzqc_input_file"] == "sample_small_raw.mzML"
    assert hdf5.attrs["mzqc_instrument_model"] == "Orbitrap Eclipse"
    assert hdf5.attrs["mzqc_instrument_serial_number"] == "FSN40480"
    assert hdf5.attrs["mzqc_software_name"] == "DIAuditor"
    assert hdf5.attrs["mzqc_software_version"]
    assert hdf5.attrs["mzqc_cv_version"] == "4.2.2"
    # the ontology used for the names (here: the bundled one, as the download is disabled)
    assert hdf5.attrs["obo_source"] == "bundled:psi-ms.obo"
    assert hdf5.attrs["obo_version"]
    # the fallback to the bundled ontology is noted at the root
    assert "the bundled copy" in hdf5.attrs["comment"]
    assert obo.PSI_MS_OBO_URL in hdf5.attrs["comment"]
    # all metrics of the DIAuditor output are in the ontology: no fallback comments on them
    assert not [key for key in hdf5.keys() if "comment" in hdf5[key].attrs]


def test_mzqc_template(hdf5):
    # the complete mzQC without its metrics, to keep the original metadata for the export
    template = json.loads(hdf5.attrs["mzqc_template"])["mzQC"]
    original = json.loads(FIXTURE.read_text())["mzQC"]

    run = template["runQualities"][0]
    assert run["qualityMetrics"] == []
    assert run["metadata"] == original["runQualities"][0]["metadata"]
    assert template["controlledVocabularies"] == original["controlledVocabularies"]
    assert template["version"] == original["version"]


def test_no_comment_without_fallback(monkeypatch, tmp_path):
    # a successful "download" (of the bundled ontology): no fallback at all
    bundled = resources.files("macproqc_helpers").joinpath("data", "psi-ms.obo").read_bytes()
    monkeypatch.setattr(obo, "_download", lambda url: bundled)

    with h5py.File(_convert(FIXTURE, tmp_path), "r") as f:
        assert f.attrs["obo_source"] == obo.PSI_MS_OBO_URL
        assert "comment" not in f.attrs
        assert not [key for key in f.keys() if "comment" in f[key].attrs]


def test_round_trip(tmp_path):
    out_hdf5 = _convert(FIXTURE, tmp_path)
    out_mzqc = tmp_path / "round_trip.mzQC"
    hdf5_to_mzqc.convert(argparse.Namespace(hdf5=str(out_hdf5), mzqc_out=str(out_mzqc)))

    def metrics(path):
        run = json.loads(Path(path).read_text())["mzQC"]["runQualities"][0]
        return {m["accession"]: m for m in run["qualityMetrics"]}

    original = metrics(FIXTURE)
    round_trip = metrics(out_mzqc)

    assert round_trip.keys() == original.keys()
    for accession, metric in original.items():
        np.testing.assert_allclose(
            round_trip[accession]["value"], metric["value"], err_msg=accession
        )
        # units are mzQC CV parameters: an object with "accession" and "name"
        assert round_trip[accession]["unit"] == metric["unit"], accession


def _modified_fixture(tmp_path, modify) -> Path:
    content = json.loads(FIXTURE.read_text())
    modify(content["mzQC"]["runQualities"])
    path = tmp_path / "modified.mzQC"
    path.write_text(json.dumps(content))
    return path


def test_multiple_runs_raise(tmp_path):
    path = _modified_fixture(tmp_path, lambda runs: runs.append(runs[0]))
    with pytest.raises(ValueError, match="exactly one run"):
        _convert(path, tmp_path)


def test_duplicate_metrics_raise(tmp_path):
    def duplicate_metric(runs):
        runs[0]["qualityMetrics"].append(runs[0]["qualityMetrics"][0])

    path = _modified_fixture(tmp_path, duplicate_metric)
    with pytest.raises(ValueError, match="duplicate metrics"):
        _convert(path, tmp_path)


def test_unknown_metric_name_fallback(tmp_path):
    def add_unknown_metrics(runs):
        metrics = runs[0]["qualityMetrics"]
        metrics.append({"accession": "MS:9999999", "name": "my test metric", "value": 42})
        metrics.append({"accession": "MS:9999998", "name": "", "value": 7})

    path = _modified_fixture(tmp_path, add_unknown_metrics)
    with h5py.File(_convert(path, tmp_path), "r") as f:
        # not in the ontology: named as in the mzQC file
        entry = f["MS:9999999 ! my_test_metric"]
        assert entry[:].tolist() == [42]
        assert entry.attrs["qc_name"] == "my test metric"
        assert "MS:9999999 is not in the PSI-MS ontology" in entry.attrs["comment"]
        assert "the name of the mzQC file is used" in entry.attrs["comment"]

        # without a name in the mzQC file either: the accession is used as short name
        entry = f["MS:9999998 ! MS_9999998"]
        assert entry[:].tolist() == [7]
        assert "the accession is used as short name" in entry.attrs["comment"]

        # both are summarised at the root (after the note on the bundled ontology)
        root_comment = f.attrs["comment"].splitlines()
        assert "the bundled copy" in root_comment[0]
        assert root_comment[1].startswith("Metrics not in the PSI-MS ontology")
        assert root_comment[1].endswith("named as in the mzQC file: MS:9999999, MS:9999998.")

        # the known metrics have no comment
        assert "comment" not in f["MS:4000059 ! number_of_MS1_spectra"].attrs


def test_table_column_fallback(tmp_path):
    def add_table(runs):
        runs[0]["qualityMetrics"].append(
            {
                "accession": "MS:4000063",
                "name": "MS2 known precursor charges fractions",
                "value": {"MS:1000041": [2, 3], "XX:0000001": [0.75, 0.25]},
            }
        )

    path = _modified_fixture(tmp_path, add_table)
    with h5py.File(_convert(path, tmp_path), "r") as f:
        table = f["MS:4000063 ! MS2_known_precursor_charges_fractions"]
        assert isinstance(table, h5py.Group)
        # the unknown column is named by its accession
        assert table.attrs["column_order"] == "MS:1000041 ! charge state|XX:0000001 ! XX:0000001"
        assert table["MS:1000041 ! charge state"][:].tolist() == [2, 3]
        np.testing.assert_allclose(table["XX:0000001 ! XX:0000001"][:], [0.75, 0.25])

        assert "named by their accession: XX:0000001." in table.attrs["comment"]
        assert "MS:1000041" not in table.attrs["comment"]
        assert (
            f.attrs["comment"]
            .splitlines()[-1]
            .endswith("named by their accession: MS:4000063 (XX:0000001).")
        )
