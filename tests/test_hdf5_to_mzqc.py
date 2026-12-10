"""
Tests for `hdf5-to-mzqc`: the mzQC metadata (input file, software, CV) is taken from the HDF5
file (the root attributes written by the collectors and by `mzqc-to-hdf5`), no fixed values.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pyopenms
import pytest
from mzqc import MZQCFile as qc

from macproqc_helpers.helpers import (
    collect_metrics_from_mzml,
    combine_hdf5_files,
    hdf5_to_mzqc,
    mzqc_to_hdf5,
)
from macproqc_helpers.utils import obo
from macproqc_helpers.utils.provenance import add_software

DIAUDITOR_MZQC = Path(__file__).parent / "data" / "sample_small_raw.mzQC"

# the metrics collected from the mzML for DIA data, besides the DIAuditor metrics
DIA_MZML_ACCESSIONS = [
    "LOCAL:startTime",
    "MS:4000029",
    "MS:4000030",
    "MS:4000202",
    "MS:4000203",
    "MS:4000204",
    "MS:4000205",
    "MS:4000211",
    "MS:4000212",
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Use the bundled ontology instead of downloading the current one."""

    def no_download(url):
        raise OSError("offline (test)")

    monkeypatch.setattr(obo, "_download", no_download)


def _export(hdf5_path: Path, tmp_path: Path) -> dict:
    """Run hdf5-to-mzqc and return the "mzQC" JSON object (also checks that pymzqc reads it)."""
    out = tmp_path / "out.mzqc"
    hdf5_to_mzqc.convert(argparse.Namespace(hdf5=str(hdf5_path), mzqc_out=str(out)))
    text = out.read_text()
    assert isinstance(qc.JsonSerialisable.from_json(text), qc.MzQcFile)
    return json.loads(text)["mzQC"]


def _software(mzqc: dict) -> dict:
    """The analysis software by its tool name (the value for generic terms)."""
    software = mzqc["runQualities"][0]["metadata"]["analysisSoftware"]
    return {s.get("value") or s["name"]: s for s in software}


def _small_mzml(path: Path) -> Path:
    exp = pyopenms.MSExperiment()
    for rt in [0.0, 10.0, 20.0]:
        ms1 = pyopenms.MSSpectrum()
        ms1.setRT(rt)
        ms1.setMSLevel(1)
        ms1.set_peaks((np.array([400.0, 500.0]), np.array([10.0 + rt, 20.0])))
        exp.addSpectrum(ms1)
        ms2 = pyopenms.MSSpectrum()
        ms2.setRT(rt + 1)
        ms2.setMSLevel(2)
        ms2.set_peaks((np.array([200.0, 300.0]), np.array([5.0, 6.0])))
        exp.addSpectrum(ms2)
    start = pyopenms.DateTime()
    start.set("2024-01-02 03:04:05")
    exp.setDateTime(start)
    pyopenms.MzMLFile().store(str(path), exp)
    return path


def test_dia_metrics_keep_the_diauditor_metadata(tmp_path):
    # DIAuditor's mzQC and the restricted mzML metrics, combined like in the DIA workflow
    diauditor_hdf5 = tmp_path / "run.diauditor_metrics.hdf5"
    mzqc_to_hdf5.convert(argparse.Namespace(mzqc=str(DIAUDITOR_MZQC), out_hdf5=str(diauditor_hdf5)))
    mzml_hdf5 = tmp_path / "run.mzml_metrics.hdf5"
    collect_metrics_from_mzml.collect(
        argparse.Namespace(
            mzml=str(_small_mzml(tmp_path / "run.mzML")),
            out_hdf5=str(mzml_hdf5),
            report_up_to_charge=5,
            base_peak_tic_up_to=9999,
            ms1_map_rt_bins=10,
            ms1_map_mz_bins=10,
            accessions=DIA_MZML_ACCESSIONS,
        )
    )
    combined = tmp_path / "run.hdf5"
    combine_hdf5_files.combine(
        argparse.Namespace(hdf_out_name=str(combined), files=[str(diauditor_hdf5), str(mzml_hdf5)])
    )

    mzqc = _export(combined, tmp_path)
    original = json.loads(DIAUDITOR_MZQC.read_text())["mzQC"]
    run = mzqc["runQualities"][0]

    # the DIAuditor metrics and the PSI-MS metrics of the mzML (the start time is no metric)
    accessions = sorted(m["accession"] for m in run["qualityMetrics"])
    expected = [m["accession"] for m in original["runQualities"][0]["qualityMetrics"]]
    expected += [a for a in DIA_MZML_ACCESSIONS if a.startswith("MS:")]
    assert accessions == sorted(expected)
    tic = next(m for m in run["qualityMetrics"] if m["accession"] == "MS:4000211")
    assert sorted(tic["value"].keys()) == ["MS:1000285", "UO:0000010"]

    # the metadata of DIAuditor's mzQC is kept: input file, CV, label
    input_file = run["metadata"]["inputFiles"][0]
    original_input_file = original["runQualities"][0]["metadata"]["inputFiles"][0]
    assert input_file["name"] == original_input_file["name"]
    assert input_file["fileFormat"] == original_input_file["fileFormat"]
    properties = {p["accession"]: p for p in input_file["fileProperties"]}
    for prop in original_input_file["fileProperties"]:
        assert properties[prop["accession"]] == prop
    # ... plus the start time of the mzML
    assert properties["MS:1002435"]["value"] == "2024-01-02 03:04:05"
    assert mzqc["controlledVocabularies"] == original["controlledVocabularies"]
    assert run["metadata"]["label"] == original["runQualities"][0]["metadata"]["label"]

    # DIAuditor, OpenMS (pyOpenMS for the mzML metrics) and macproqc-helpers, no Comet
    software = _software(mzqc)
    assert sorted(software) == ["DIAuditor", "OpenMS", "macproqc-helpers"]
    assert software["OpenMS"]["accession"] == "MS:1003430"
    assert software["OpenMS"]["version"] == pyopenms.VersionInfo.getVersion()
    assert software["macproqc-helpers"]["accession"] == "MS:1000799"
    assert software["macproqc-helpers"]["name"] == "custom unreleased software tool"
    assert all(s["uri"] for s in software.values())


def _dda_like_hdf5(path: Path, with_attributes: bool) -> Path:
    with h5py.File(path, "w") as f:
        f.create_dataset("MS:4000059 ! nr_MS1", data=[42])
        f["MS:4000059 ! nr_MS1"].attrs["qc_name"] = "number of MS1 spectra"
        f.create_dataset("LOCAL:startTime ! startTime", data=[-1.0])
        if with_attributes:
            f.attrs["source_file_name"] = "my_raw_file"
            f.attrs["source_file_location"] = "file:///data/my_raw_file.d"
            f.attrs["source_file_format_accession"] = "MS:1002817"
            f.attrs["source_file_format_name"] = "Bruker TDF format"
            f.attrs["source_file_sha1"] = "abc123"
            add_software(f, "MS:1002251", "Comet", "2026.01 rev. 1")
            add_software(f, "MS:1002387", "PIA", "1.5.9")
    return path


def test_dda_metadata_from_the_root_attributes(tmp_path):
    mzqc = _export(_dda_like_hdf5(tmp_path / "run.hdf5", with_attributes=True), tmp_path)
    run = mzqc["runQualities"][0]

    # the label and location are required by mzQC
    assert run["metadata"]["label"] == "run"
    input_file = run["metadata"]["inputFiles"][0]
    assert input_file["name"] == "my_raw_file"
    assert input_file["location"] == "file:///data/my_raw_file.d"
    assert input_file["fileFormat"] == {"accession": "MS:1002817", "name": "Bruker TDF format"}
    # the SHA-1, but no start time (unknown: -1)
    assert [p["accession"] for p in input_file["fileProperties"]] == ["MS:1000569"]

    software = _software(mzqc)
    assert sorted(software) == ["Comet", "PIA", "macproqc-helpers"]
    assert software["Comet"]["version"] == "2026.01 rev. 1"
    assert software["Comet"]["uri"] == "https://uwpr.github.io/Comet/"

    # the CV of the bundled ontology (no obo_version attribute)
    cv = mzqc["controlledVocabularies"][0]
    assert cv["version"] == hdf5_to_mzqc.bundled_obo_version() != ""
    assert cv["version"] in cv["uri"]
    assert [m["accession"] for m in run["qualityMetrics"]] == ["MS:4000059"]


def test_hdf5_without_metadata_attributes(tmp_path):
    # e.g. an HDF5 file of an earlier pipeline version (given with --input_hdf5_dir)
    mzqc = _export(_dda_like_hdf5(tmp_path / "old_run.hdf5", with_attributes=False), tmp_path)

    assert mzqc["runQualities"][0]["metadata"]["label"] == "old_run"
    input_file = mzqc["runQualities"][0]["metadata"]["inputFiles"][0]
    assert input_file["name"] == input_file["location"] == "old_run"
    assert input_file["fileFormat"]["accession"] == "MS:1000560"
    # only macproqc-helpers itself (in particular no Comet)
    assert sorted(_software(mzqc)) == ["macproqc-helpers"]
