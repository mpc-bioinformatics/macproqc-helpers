"""
Tests for the visualization of DIA metrics (HDF5 files converted by `mzqc-to-hdf5` from the
DIAuditor output in tests/data/sample_small_raw.mzQC): metrics are identified by their
accession (the same for DDA and DIA) and named by their `qc_short_name`.

The ontology download is disabled (the bundled PSI-MS OBO is used for the conversion).
"""

import argparse
import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import pytest

import macproqc_helpers.utils.hdf5 as mzhdf5
from macproqc_helpers.helpers import mzqc_to_hdf5, visualization
from macproqc_helpers.helpers.visualization_io import read_single_values
from macproqc_helpers.helpers.visualization_registry import (
    DIA_METRICS,
    get_or_update_metric_registry,
    time_unit_factor,
)
from macproqc_helpers.utils import obo

FIXTURE = Path(__file__).parent / "data" / "sample_small_raw.mzQC"

START_TIMES = [datetime(2026, 11, 27, 16, 7, 29), datetime(2026, 11, 28, 10, 0, 0)]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Use the bundled ontology instead of downloading the current one."""

    def no_download(url):
        raise OSError("offline (test)")

    monkeypatch.setattr(obo, "_download", no_download)


def _dia_hdf5(
    tmp_path: Path, name: str, offset: int = 0, start_time: Optional[datetime] = None
) -> str:
    """Convert (a modified copy of) the DIAuditor fixture: every value + `offset` (so the runs
    differ for the PCA). Optionally, the start time is added directly into the HDF5 file, as
    written by the metrics extraction (collect_metrics_from_mzml)."""
    content = json.loads(FIXTURE.read_text())
    for metric in content["mzQC"]["runQualities"][0]["qualityMetrics"]:
        if isinstance(metric["value"], list):
            metric["value"] = [v + offset for v in metric["value"]]
        else:
            metric["value"] += offset
    mzqc_path = tmp_path / f"{name}.mzQC"
    mzqc_path.write_text(json.dumps(content))

    out_hdf5 = tmp_path / f"{name}.hdf5"
    mzqc_to_hdf5.convert(argparse.Namespace(mzqc=str(mzqc_path), out_hdf5=str(out_hdf5)))
    if start_time is not None:
        with h5py.File(out_hdf5, "a") as f:
            mzhdf5.add_entry_to_hdf5(
                f,
                "LOCAL:startTime",
                "startTime",
                "Start time of MS since epoch",
                "Start time of the MS run, in local time in seconds since the Epoch.",
                [start_time.timestamp()],
                (1,),
                "float64",
                "",
                "",
            )
    return str(out_hdf5)


def _dda_hdf5(tmp_path: Path, name: str) -> str:
    """A small HDF5 file with metrics as written by the DDA metrics extraction."""
    path = tmp_path / f"{name}.hdf5"
    with h5py.File(path, "w") as f:
        for acc, short, value, dtype, unit in [
            ("MS:4000059", "nr_MS1", [500], "int64", "UO:0000189"),
            ("MS:4000060", "nr_MS2", [4000], "int64", "UO:0000189"),
            ("MS:4000070", "RT_range", [0.5, 1800.0], "float64", "UO:0000010"),
        ]:
            mzhdf5.add_entry_to_hdf5(
                f, acc, short, short, "test", value, (len(value),), dtype, unit, "unit"
            )
    return str(path)


def _visualize(hdf5_files, tmp_path: Path, *extra_args: str) -> Path:
    """Run the visualization (with its CLI defaults) and return the output folder."""
    parser = argparse.ArgumentParser()
    visualization.argparse_setup(parser.add_subparsers())
    output = tmp_path / "out"
    args = parser.parse_args(
        ["visualize", "-hdf5_files", *hdf5_files, "-output", str(output)]
        + ["-metric_registry_file", str(tmp_path / "registry.json"), *extra_args]
    )
    args.func(args)
    return output


def _table(output: Path) -> pd.DataFrame:
    return pd.read_csv(output / "00_table_summary.tsv", sep="\t")


def _plotly_values(values) -> np.ndarray:
    """The values of a plotly JSON array (numeric arrays are stored as base64 typed arrays)."""
    if isinstance(values, dict) and "bdata" in values:
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
    return np.asarray(values)


def test_registry_by_accession(tmp_path):
    dia = get_or_update_metric_registry([_dia_hdf5(tmp_path, "dia")], str(tmp_path / "dia.json"))
    dda = get_or_update_metric_registry([_dda_hdf5(tmp_path, "dda")], str(tmp_path / "dda.json"))

    # the same accession, named by the qc_short_name of the files
    assert dia["MS:4000059"]["qc_short_name"] == "number_of_MS1_spectra"
    assert dda["MS:4000059"]["qc_short_name"] == "nr_MS1"
    for registry in (dia, dda):
        assert registry["MS:4000059"]["in_summary_table"]
        assert registry["MS:4000059"]["pca_raw"]
        assert registry["MS:4000070"]["unit_accession"] == "UO:0000010"

    # the DIA metrics are in the summary table and both PCAs
    for accession in DIA_METRICS:
        for flag in ("in_summary_table", "pca_raw", "pca_all"):
            assert dia[accession][flag], (accession, flag)
    # the same name in the ontology, but different accessions
    assert dia["MS:4000194"]["qc_short_name"] == "DIA_isolation_window_count_4000194"
    assert dia["MS:4000196"]["qc_short_name"] == "DIA_isolation_window_count_4000196"


def test_mixed_batch(tmp_path):
    files = [_dda_hdf5(tmp_path, "a_dda"), _dia_hdf5(tmp_path, "b_dia")]
    registry = get_or_update_metric_registry(files, str(tmp_path / "registry.json"))
    single_values = read_single_values(files, registry)
    assert single_values["MS:4000059"].tolist() == [500, 611]


def _rescale_time_metric(hdf5_path: str, accession: str, factor: float, unit: str) -> None:
    """Store a time metric of an HDF5 file in another unit (values * `factor`)."""
    with h5py.File(hdf5_path, "a") as f:
        (key,) = [k for k in f.keys() if k.split(" ! ")[0] == accession]
        f[key][...] = f[key][...] * factor
        f[key].attrs["unit_accession"] = unit


@pytest.mark.parametrize(
    "accession, unit, rt_unit, factor",
    [
        ("MS:4000067", "UO:0000028", "sec", 0.001),  # millisecond
        ("MS:4000067", "UO:0000032", "min", 60.0),  # hour
        ("MS:4000067", "UO:0000010", "ms", 1000.0),  # second
        ("MS:4000067", "UO:0000031", "h", 1 / 60),  # minute
        ("MS:4000070", "", "min", 1 / 60),  # RT range without unit: seconds
        ("MS:4000059", "UO:0000189", "sec", None),  # not a unit of time
    ],
)
def test_time_unit_factor(accession, unit, rt_unit, factor):
    result = time_unit_factor(accession, unit, rt_unit)
    if factor is None:
        assert result is None
    else:
        assert result == pytest.approx(factor)


@pytest.mark.parametrize(
    "rt_unit, to_rt_unit", [("ms", 1000.0), ("sec", 1.0), ("min", 1 / 60), ("h", 1 / 3600)]
)
def test_time_unit_per_file(tmp_path, rt_unit, to_rt_unit):
    """Each file's own unit of time is converted, not only the first file's (in the registry)."""
    files = [_dia_hdf5(tmp_path, f"run_{i}") for i in "abc"]
    # the RT quantiles (array) are given in minutes, the run duration (single) in seconds;
    # the second file has them in seconds and minutes, the third in milliseconds and hours
    _rescale_time_metric(files[1], "MS:4000190", 60.0, "UO:0000010")
    _rescale_time_metric(files[1], "MS:4000067", 1 / 60, "UO:0000031")
    _rescale_time_metric(files[2], "MS:4000190", 60_000.0, "UO:0000028")
    _rescale_time_metric(files[2], "MS:4000067", 1 / 3600, "UO:0000032")

    table = _table(_visualize(files, tmp_path, "-RT_unit", rt_unit))
    with h5py.File(files[0], "r") as f:
        (key,) = [k for k in f.keys() if k.split(" ! ")[0] == "MS:4000067"]
        run_duration = float(f[key][...].ravel()[0])
    for column, value in [
        ("MS1_TIC_quantile_RT_1", 13.7779983218667 * 60),
        ("MS_run_duration", run_duration),
    ]:
        np.testing.assert_allclose(table[column], value * to_rt_unit, rtol=1e-12, err_msg=column)


def test_visualize_dia(tmp_path):
    files = [
        _dia_hdf5(tmp_path, "run_a", start_time=START_TIMES[0]),
        _dia_hdf5(tmp_path, "run_b", offset=1, start_time=START_TIMES[1]),
    ]
    output = _visualize(files, tmp_path)

    table = _table(output)
    assert table["filename"].tolist() == ["run_a", "run_b"]
    assert table["number_of_MS1_spectra"].tolist() == [611, 612]
    np.testing.assert_allclose(
        table["retention_time_acquisition_range_max"], [1862.269251024, 1863.269251024]
    )
    for column in [
        "MS_run_duration",
        "DIA_isolation_window_count_4000194",
        "DIA_isolation_window_count_4000196_1",
        "DIA_isolation_window_count_4000196_2",
    ]:
        assert column in table.columns, column
    # given in minutes, shown in seconds (the default -RT_unit)
    assert table["MS1_TIC_quantile_RT_1"][0] == pytest.approx(13.7779983218667 * 60)
    # the start time is shown in UTC (like for DDA)
    assert table["startTime"].tolist() == [
        datetime.fromtimestamp(t.timestamp(), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for t in START_TIMES
    ]

    # the common metric plot, named by the qc_short_names of the DIA files
    fig01 = json.loads((output / "fig01_barplot_MS1_MS2.plotly.json").read_text())
    assert {trace["name"] for trace in fig01["data"]} == {
        "number_of_MS1_spectra",
        "number_of_MS2_spectra",
    }

    # the PCA uses the DIA metrics, and is colored by the start time (not a feature)
    loadings = pd.read_csv(output / "fig11c_table_loadings_raw.tsv", sep="\t")
    assert "MS_run_duration" in loadings["variable"].tolist()
    assert "startTime" not in loadings["variable"].tolist()
    pca = json.loads((output / "fig11a_PCA_raw.plotly.json").read_text())
    assert sorted(_plotly_values(pca["data"][0]["marker"]["color"]).round()) == [0, 100]

    # no empty placeholder figures for the (DDA) metrics missing in all files
    written = sorted(path.name for path in output.iterdir())
    assert [name for name in written if name.startswith("fig")] == [
        "fig01_barplot_MS1_MS2.plotly.json",
        "fig11a_PCA_raw.plotly.json",
        "fig11b_Loadings_raw.plotly.json",
        "fig11c_table_loadings_raw.tsv",
        "fig12a_PCA_all.plotly.json",
        "fig12b_Loadings_all.plotly.json",
        "fig12c_table_loadings_all.tsv",
        "fig13_MS1_map",
    ]
    # the pipeline expects the MS1 map folder, never empty: without a map a placeholder figure
    assert [path.name for path in (output / "fig13_MS1_map").iterdir()] == [
        "fig13_MS1_map.plotly.json"
    ]


@pytest.mark.parametrize(
    "maps, expected",
    [
        # a map for the file with the metric, none (and no placeholder) for the other one
        ({"run_a": "filled"}, ["fig13_MS1_map_run_a.png"]),
        # an empty map (a run without MS1 spectra) is no map
        ({"run_a": "filled", "run_b": "empty"}, ["fig13_MS1_map_run_a.png"]),
        ({"run_a": "empty", "run_b": "empty"}, ["fig13_MS1_map.plotly.json"]),
        ({}, ["fig13_MS1_map.plotly.json"]),
    ],
)
def test_ms1_map_dia(tmp_path, maps, expected):
    """The MS1 map is plotted for DIA runs too, if it was collected from the mzML file."""
    files = [_dia_hdf5(tmp_path, "run_a"), _dia_hdf5(tmp_path, "run_b", offset=1)]
    for path in files:
        kind = maps.get(Path(path).stem)
        if kind is None:
            continue
        with h5py.File(path, "a") as f:
            mzhdf5.add_table_to_hdf5(
                f,
                "LOCAL:rtMzIntensityMS1",
                "MS1_map",
                "MS1 ion map data",
                "test",
                ["retention_time", "mz", "intensity"],
                [[10.0, 20.0], [400.0, 500.0], [1000.0, 2000.0]] if kind == "filled" else [[]] * 3,
                ["float64", "float64", "float64"],
            )
    output = _visualize(files, tmp_path)
    assert sorted(path.name for path in (output / "fig13_MS1_map").iterdir()) == expected


def test_output_column_order(tmp_path):
    files = [_dia_hdf5(tmp_path, "run_a"), _dia_hdf5(tmp_path, "run_b", offset=1)]
    output = _visualize(
        files,
        tmp_path,
        "-output_column_order",
        # (spaces around the names and empty entries are ignored)
        "filename, number_of_MS1_spectra ,MS:4000070,,MS1_TIC_quantile_RT, ",
        "-RT_unit",
        "min",
    )
    table = _table(output)
    assert table.columns.tolist() == [
        "filename",
        "number_of_MS1_spectra",
        "retention_time_acquisition_range_min",
        "retention_time_acquisition_range_max",
        "MS1_TIC_quantile_RT_1",
        "MS1_TIC_quantile_RT_2",
        "MS1_TIC_quantile_RT_3",
    ]
    assert table["number_of_MS1_spectra"].tolist() == [611, 612]
    # seconds and minutes, both shown in minutes
    assert table["retention_time_acquisition_range_max"][0] == pytest.approx(1862.269251024 / 60)
    assert table["MS1_TIC_quantile_RT_1"][0] == pytest.approx(13.7779983218667)
