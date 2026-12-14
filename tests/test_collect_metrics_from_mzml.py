import argparse

import h5py
import numpy as np
import pyopenms
import pytest

from macproqc_helpers.helpers import collect_metrics_from_mzml
from macproqc_helpers.utils.provenance import read_software

REPORT_UP_TO_CHARGE = 3
BASE_PEAK_TIC_UP_TO = 10  # minutes


def _make_spectrum(rt, ms_level, mzs, intensities, precursor_mz=None, precursor_charge=None):
    spectrum = pyopenms.MSSpectrum()
    spectrum.setRT(rt)
    spectrum.setMSLevel(ms_level)
    spectrum.set_peaks(
        (np.asarray(mzs, dtype=np.float64), np.asarray(intensities, dtype=np.float64))
    )
    if ms_level == 2:
        assert precursor_mz is not None and precursor_charge is not None
        precursor = pyopenms.Precursor()
        precursor.setMZ(precursor_mz)
        precursor.setCharge(precursor_charge)
        spectrum.setPrecursors([precursor])
    return spectrum


@pytest.fixture
def small_mzml(tmp_path):
    """A tiny, fully deterministic run: 6 MS1 spectra (RT 0..50s) each
    followed by 2 MS2 spectra, with hand-picked peaks so every metric can be
    checked against an independently computed reference value."""
    exp = pyopenms.MSExperiment()

    rng = np.random.default_rng(0)
    ms1_rts = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    charges = [1, 2, 2, 3, 1, 2, 3, 4, 2, 1, 2, 3]
    charge_iter = iter(charges)

    for rt in ms1_rts:
        mzs = np.sort(rng.uniform(300, 1500, size=20))
        intens = rng.uniform(1, 1000, size=20)
        # guarantee a clear, reproducible base peak per spectrum
        intens[0] = 5000.0 + rt
        exp.addSpectrum(_make_spectrum(rt, 1, mzs, intens))

        for j in range(2):
            ms2_mzs = np.sort(rng.uniform(100, 1000, size=10))
            ms2_intens = rng.uniform(1, 500, size=10)
            exp.addSpectrum(
                _make_spectrum(
                    rt + 1 + j,
                    2,
                    ms2_mzs,
                    ms2_intens,
                    precursor_mz=500.0 + j,
                    precursor_charge=next(charge_iter),
                )
            )

    path = tmp_path / "small.mzML"
    pyopenms.MzMLFile().store(str(path), exp)
    return str(path), exp


def _run_collect(mzml_path, tmp_path, **overrides):
    out_hdf5 = tmp_path / "out.hdf5"
    args = argparse.Namespace(
        mzml=mzml_path,
        out_hdf5=str(out_hdf5),
        base_peak_tic_up_to=BASE_PEAK_TIC_UP_TO,
        report_up_to_charge=REPORT_UP_TO_CHARGE,
        ms1_map_rt_bins=50,
        ms1_map_mz_bins=50,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    collect_metrics_from_mzml.collect(args)
    return h5py.File(out_hdf5, "r")


def _reference_metrics(exp):
    """Straightforward, unoptimized re-derivation of the metrics used as the
    ground truth - deliberately not sharing code with collect_metrics_from_mzml
    so a bug in one is unlikely to be mirrored in the other."""
    ms1_rt, ms1_tic, ms1_peaks = [], [], []
    ms2_rt, ms2_tic = [], []
    raw_ms1_peaks = []

    all_basepeaks = []
    for spectrum in exp.getSpectra():
        mz, intens = spectrum.get_peaks()
        tic = sum(intens)
        all_basepeaks.append(max(intens) if len(intens) else 0)
        if spectrum.getMSLevel() == 1:
            ms1_rt.append(spectrum.getRT())
            ms1_tic.append(tic)
            ms1_peaks.append(len(intens))
        elif spectrum.getMSLevel() == 2:
            ms2_rt.append(spectrum.getRT())
            ms2_tic.append(tic)

    def trapezoid_area(rts, tics):
        # the area under the TIC chromatogram: sum of the trapezoids between neighbouring spectra
        return sum((rts[i + 1] - rts[i]) * (tics[i] + tics[i + 1]) / 2 for i in range(len(rts) - 1))

    base_peak_intensity_max = max(all_basepeaks)
    for spectrum in exp.getSpectra():
        if spectrum.getMSLevel() != 1:
            continue
        mz, intens = spectrum.get_peaks()
        for _mz, i in zip(mz, intens):
            raw_ms1_peaks.append(i)

    return {
        "num_ms1": len(ms1_rt),
        "num_ms2": len(ms2_rt),
        "ms1_tic_area": trapezoid_area(ms1_rt, ms1_tic),
        "ms2_tic_area": trapezoid_area(ms2_rt, ms2_tic),
        "rt_first": exp.getSpectrum(0).getRT(),
        "rt_last": exp.getSpectrum(exp.getNrSpectra() - 1).getRT(),
        "base_peak_intensity_max": base_peak_intensity_max,
        "raw_ms1_peak_sum": sum(raw_ms1_peaks),
        "ms1_num_peaks": sorted(ms1_peaks),
    }


def test_tic_area_is_integrated_over_the_retention_time():
    # trapezoids: 10 s * (1 + 3) / 2 + 30 s * (3 + 1) / 2 = 20 + 60 (not the sum of the TICs: 5)
    assert collect_metrics_from_mzml.tic_area([0.0, 10.0, 40.0], [1.0, 3.0, 1.0]) == 80.0
    # the spectra are sorted by RT first
    assert collect_metrics_from_mzml.tic_area([40.0, 0.0, 10.0], [1.0, 1.0, 3.0]) == 80.0
    # no area without at least two spectra
    assert collect_metrics_from_mzml.tic_area([], []) == 0.0
    assert collect_metrics_from_mzml.tic_area([5.0], [100.0]) == 0.0


def test_metrics_match_reference(small_mzml, tmp_path):
    mzml_path, exp = small_mzml
    ref = _reference_metrics(exp)

    with _run_collect(mzml_path, tmp_path) as out:
        assert int(out["MS:4000059 ! nr_MS1"][0]) == ref["num_ms1"]
        assert int(out["MS:4000060 ! nr_MS2"][0]) == ref["num_ms2"]

        assert out["MS:4000029 ! accumulated_MS1_TIC"][()] == pytest.approx(ref["ms1_tic_area"])
        assert out["MS:4000030 ! accumulated_MS2_TIC"][()] == pytest.approx(ref["ms2_tic_area"])

        rt_range = out["MS:4000070 ! RT_range"][()]
        assert rt_range[0] == pytest.approx(ref["rt_first"])
        assert rt_range[1] == pytest.approx(ref["rt_last"])

        assert out["MS:4000202 ! base_peak_intensity_max"][()] == pytest.approx(
            ref["base_peak_intensity_max"]
        )

        density_q = out["MS:4000061 ! MS1_density_quantiles"][()]
        assert list(density_q) == [
            int(np.quantile(ref["ms1_num_peaks"], 0.25)),
            int(np.quantile(ref["ms1_num_peaks"], 0.50)),
            int(np.quantile(ref["ms1_num_peaks"], 0.75)),
        ]


def test_freq_max_matches_naive_On2_reference():
    rng = np.random.default_rng(1)
    rt = np.sort(rng.uniform(0, 500, size=250))

    naive = []
    for i in range(len(rt)):
        naive.append(np.sum(np.logical_and(rt >= rt[i], rt <= rt[i] + 60)))
    expected = max(naive) / 60.0

    assert collect_metrics_from_mzml._freq_max_hz(list(rt)) == pytest.approx(expected)


def test_ms1_map_conserves_total_intensity(small_mzml, tmp_path):
    mzml_path, exp = small_mzml
    ref = _reference_metrics(exp)

    with _run_collect(mzml_path, tmp_path) as out:
        grid_intensity = out["LOCAL:rtMzIntensityMS1 ! MS1_map/intensity"][()]
        assert grid_intensity.sum() == pytest.approx(ref["raw_ms1_peak_sum"], rel=1e-6)
        # bounded by the fixed grid size, regardless of the number of peaks in the run
        assert len(grid_intensity) <= 50 * 50


def test_falls_back_to_full_load_for_unindexed_mzml(small_mzml, tmp_path):
    mzml_path, exp = small_mzml

    # Strip the <indexedmzML> wrapper to simulate an unindexed mzML (e.g.
    # some tdf2mzml-produced Bruker output), which OnDiscMSExperiment can't
    # open for streaming access.
    data = open(mzml_path, "rb").read()
    start = data.find(b"<mzML")
    end = data.find(b"</mzML>") + len(b"</mzML>")
    unindexed_path = tmp_path / "unindexed.mzML"
    unindexed_path.write_bytes(b'<?xml version="1.0" encoding="ISO-8859-1"?>\n' + data[start:end])

    ondisc = pyopenms.OnDiscMSExperiment()
    assert not ondisc.openFile(str(unindexed_path)), "fixture is not actually unindexed"

    with _run_collect(str(unindexed_path), tmp_path) as out:
        assert int(out["MS:4000059 ! nr_MS1"][0]) == 6


# the metrics collected for DIA data (see the DIA metrics of macproqc)
DIA_ACCESSIONS = [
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


def _accessions(out):
    return sorted(key.split(" ! ")[0] for key in out.keys())


def _datasets(out):
    values = {}
    out.visititems(
        lambda name, obj: values.update({name: obj[()]}) if isinstance(obj, h5py.Dataset) else None
    )
    return values


def test_all_metrics_are_written_by_default(small_mzml, tmp_path):
    mzml_path, _exp = small_mzml

    with _run_collect(mzml_path, tmp_path) as out:
        assert _accessions(out) == sorted(collect_metrics_from_mzml.MZML_METRIC_ACCESSIONS)


def test_only_the_selected_metrics_are_written(small_mzml, tmp_path):
    mzml_path, _exp = small_mzml

    (tmp_path / "all").mkdir()
    (tmp_path / "dia").mkdir()
    with _run_collect(mzml_path, tmp_path / "all") as out:
        all_values = _datasets(out)
    with _run_collect(mzml_path, tmp_path / "dia", accessions=DIA_ACCESSIONS) as out:
        assert _accessions(out) == sorted(DIA_ACCESSIONS)
        # the same values as in a complete run
        for name, value in _datasets(out).items():
            np.testing.assert_array_equal(value, all_values[name], err_msg=name)


def test_precursors_are_only_needed_for_the_precursor_charges(tmp_path):
    # a DIA-like MS2 spectrum without a (single) precursor
    exp = pyopenms.MSExperiment()
    exp.addSpectrum(_make_spectrum(0.0, 1, [400.0, 500.0], [10.0, 20.0]))
    ms2 = _make_spectrum(1.0, 2, [200.0, 300.0], [5.0, 6.0], precursor_mz=450.0, precursor_charge=2)
    ms2.setPrecursors([])
    exp.addSpectrum(ms2)
    exp.addSpectrum(_make_spectrum(2.0, 1, [410.0, 510.0], [30.0, 40.0]))
    path = tmp_path / "no_precursor.mzML"
    pyopenms.MzMLFile().store(str(path), exp)

    # every precursor is counted: without any, the fractions are NaN
    with _run_collect(str(path), tmp_path, accessions=["MS:4000063"]) as out:
        fractions = out["MS:4000063 ! MS2_prec_charge_fraction"]["UO:0000191 ! fraction"]
        assert np.isnan(fractions[...]).all()

    with _run_collect(str(path), tmp_path, accessions=DIA_ACCESSIONS) as out:
        # the MS2 spectrum without precursor is used (its TIC)
        ms2_tic = out["MS:4000212 ! MS2_TIC"]["MS:1000285 ! total ion current"]
        assert list(ms2_tic) == pytest.approx([11.0])
        # the TIC area of the two MS1 spectra: 2 s * (30 + 70) / 2
        assert out["MS:4000029 ! accumulated_MS1_TIC"][0] == pytest.approx(100.0)


def test_unknown_accessions_raise():
    with pytest.raises(argparse.ArgumentTypeError, match="MS:9999999"):
        collect_metrics_from_mzml._parse_accessions("MS:4000029,MS:9999999")
    assert collect_metrics_from_mzml._parse_accessions(" MS:4000029, LOCAL:startTime ") == [
        "MS:4000029",
        "LOCAL:startTime",
    ]


MZML_HEADER = b"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <fileDescription>
    <sourceFileList count="1">
      <sourceFile id="RAW1" name="my_run" location="file:///data/my_run.raw">
        <cvParam cvRef="MS" accession="MS:1000768" value="" name="Thermo nativeID format" />
        <cvParam cvRef="MS" accession="MS:1000563" value="" name="Thermo RAW format" />
        <cvParam cvRef="MS" accession="MS:1000569" value="abc123" name="SHA-1" />
      </sourceFile>
    </sourceFileList>
  </fileDescription>
  <softwareList count="4">
    <software id="ThermoRawFileParser" version="1.4.5">
      <cvParam cvRef="MS" accession="MS:1003145" name="ThermoRawFileParser" />
    </software>
    <software id="my_converter" version="0.1">
      <userParam name="my converter" />
    </software>
    <software id="other_tool" version="2.0">
      <cvParam cvRef="MS" accession="MS:1000799" value="other tool" name="custom unreleased software tool" />
    </software>
    <software id="so_default" version="">
      <cvParam cvRef="MS" accession="MS:1000799" value="" name="custom unreleased software tool" />
    </software>
  </softwareList>
  <run id="run1">
    <spectrumList count="0" />
  </run>
</mzML>
"""


def test_mzml_header_is_read(tmp_path):
    path = tmp_path / "header.mzML"
    path.write_bytes(MZML_HEADER)

    source_file, software = collect_metrics_from_mzml.read_mzml_header(str(path))

    assert source_file == {
        "name": "my_run",
        "format_accession": "MS:1000563",
        "format_name": "Thermo RAW format",
        "sha1": "abc123",
    }
    assert software == [
        {"accession": "MS:1003145", "name": "ThermoRawFileParser", "version": "1.4.5"},
        # without own CV term: custom unreleased software tool, named by the value or id
        {"accession": "MS:1000799", "name": "my_converter", "version": "0.1"},
        {"accession": "MS:1000799", "name": "other tool", "version": "2.0"},
        # the entry without version (as written by pyOpenMS) is skipped
    ]


@pytest.mark.parametrize(
    "name, location, expected",
    [
        # tdf2mzml: the files within the .d folder, named the same in every run
        ("analysis.tdf", "medium_bruker.d/analysis.tdf", "medium_bruker.d"),
        ("analysis.tdf", "/tmp/work/ab/run_1.d/analysis.tdf", "run_1.d"),
        # ProteoWizard: the location is the .d folder (as URI)
        ("analysis.tdf", "file:///C:/data/run%201.D", "run 1.D"),
        ("analysis.tdf", "C:\\data\\run_2.d", "run_2.d"),
        # other files keep their name
        ("my_run", "file:///data/my_run.raw", "my_run"),
        ("my_run.raw", "my_run.raw", "my_run.raw"),
        ("analysis.tdf", "", "analysis.tdf"),
    ],
)
def test_source_file_name(name, location, expected):
    assert collect_metrics_from_mzml._source_file_name(name, location) == expected


def test_bruker_source_file_is_named_by_folder(tmp_path):
    """All Bruker runs have an "analysis.tdf": the run's raw data is named by its .d folder."""
    path = tmp_path / "header.mzML"
    path.write_bytes(
        MZML_HEADER.replace(
            b'<sourceFile id="RAW1" name="my_run" location="file:///data/my_run.raw">',
            b'<sourceFile id="sf" name="analysis.tdf" location="medium_bruker.d/analysis.tdf">',
        )
    )

    source_file, _software = collect_metrics_from_mzml.read_mzml_header(str(path))

    assert source_file["name"] == "medium_bruker.d"


def test_provenance_is_stored(small_mzml, tmp_path):
    mzml_path, _exp = small_mzml

    with _run_collect(mzml_path, tmp_path, accessions=["MS:4000029"]) as out:
        software = {s["name"]: s for s in read_software(out)}
        assert software["OpenMS"] == {
            "accession": "MS:1003430",
            "name": "OpenMS",
            "version": pyopenms.VersionInfo.getVersion(),
        }
