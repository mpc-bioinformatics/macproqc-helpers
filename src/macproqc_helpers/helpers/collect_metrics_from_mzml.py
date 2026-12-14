import argparse
import datetime
import gzip
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import unquote

import h5py
import numpy as np
import pyopenms

import macproqc_helpers.utils.hdf5 as mzhdf5
from macproqc_helpers.utils.provenance import CUSTOM_SOFTWARE_ACCESSION, add_software

logger = logging.getLogger(__name__)

# all metrics written by this collector (the accessions selectable with -accessions)
MZML_METRIC_ACCESSIONS = [
    "LOCAL:startTime",
    "MS:4000029",
    "MS:4000030",
    "MS:4000059",
    "MS:4000060",
    "MS:4000063",
    "MS:4000070",
    "MS:4000202",
    "MS:4000204",
    "MS:4000203",
    "MS:4000205",
    "MS:4000211",
    "LOCAL:rtMzIntensityMS1",
    "MS:4000212",
    "MS:4000184",
    "MS:4000185",
    "MS:4000183",
    "MS:4000065",
    "MS:4000066",
    "MS:4000061",
    "MS:4000062",
    "MS:4000186",
    "MS:4000187",
]

OPENMS_ACCESSION = "MS:1003430"
SHA1_ACCESSION = "MS:1000569"
MZML_NAMESPACE = "{http://psi.hupo.org/ms/mzml}"


def argparse_setup(subparsers: argparse._SubParsersAction):
    parser = subparsers.add_parser(
        "collect-metrics-from-mzml", description="Collect metrics from mzML files."
    )
    parser.add_argument("-mzml", help="mzML file to extract data from")
    parser.add_argument("-out_hdf5", help="The Output HDF5 file")
    parser.add_argument(
        "-report_up_to_charge", required=True, type=int, help="Report up to charge (e.g. 5)"
    )
    parser.add_argument(
        "-base_peak_tic_up_to",
        type=int,
        default=9999,
        help="Base peak TIC up to X minutes (default: 9999)",
    )
    parser.add_argument(
        "-ms1_map_rt_bins",
        type=int,
        default=1000,
        help="Number of retention time grid cells for the bilinearly-interpolated MS1 ion map (LOCAL:rtMzIntensityMS1).",
    )
    parser.add_argument(
        "-ms1_map_mz_bins",
        type=int,
        default=1000,
        help="Number of m/z grid cells for the bilinearly-interpolated MS1 ion map (LOCAL:rtMzIntensityMS1).",
    )
    parser.add_argument(
        "-accessions",
        type=_parse_accessions,
        default=None,
        help=(
            "Comma-separated accessions of the metrics to collect (default: all). Only these are "
            f"computed and written. Available: {', '.join(MZML_METRIC_ACCESSIONS)}"
        ),
    )
    parser.set_defaults(func=collect)


def _parse_accessions(value: str) -> List[str]:
    """Parse the comma-separated -accessions argument, raising on unknown accessions."""
    accessions = [a.strip() for a in value.split(",") if a.strip()]
    unknown = [a for a in accessions if a not in MZML_METRIC_ACCESSIONS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown accessions: {', '.join(unknown)} (available: {', '.join(MZML_METRIC_ACCESSIONS)})"
        )
    return accessions


def _wanted(accessions: Optional[List[str]]) -> Callable[[str], bool]:
    """Whether a metric should be computed and written (all, if no accessions are given)."""
    if accessions is None:
        return lambda accession: True
    selected = set(accessions)
    return lambda accession: accession in selected


def tic_area(rts: List[float], tics: List[float]) -> float:
    """
    The area under a total ion current chromatogram: the TIC integrated over the retention time
    (in seconds) with the trapezoidal rule. With less than two spectra, there is no area (0).
    """
    if len(rts) < 2:
        return 0.0
    order = np.argsort(rts, kind="stable")  # the spectra are usually already sorted by RT
    return float(
        np.trapezoid(
            np.asarray(tics, dtype=np.float64)[order], np.asarray(rts, dtype=np.float64)[order]
        )
    )


def _cv_params(element: ET.Element) -> List[Tuple[str, str, str]]:
    """The (accession, name, value) of all cvParams directly below an mzML element."""
    return [
        (cv.get("accession", ""), cv.get("name", ""), cv.get("value", ""))
        for cv in element.findall(f"{MZML_NAMESPACE}cvParam")
    ]


def _source_file_name(name: str, location: str) -> str:
    """
    The name of a source file. A file within a ".d" folder (e.g. Bruker's "analysis.tdf", named
    the same in every run) is named by its folder ("sample.d"), the raw data of the run. Only the
    name of the folder is taken from the location, not the path.
    """
    parts = [part for part in re.split(r"[/\\]", unquote(location)) if part]
    if parts and parts[-1] == name:
        parts = parts[:-1]  # the location of the file itself, not of its folder
    if parts and parts[-1].lower().endswith(".d"):
        return parts[-1]
    return name


def read_mzml_header(path: str) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """
    Read the source file (the first <sourceFile>: name, file format, SHA-1) and the software
    (<softwareList>) from the header of an mzML file. Only the header is parsed (up to <run>).
    The location of the source file is used only for the name of a ".d" folder (see
    `_source_file_name`): it is the (temporary) path of the conversion, which also would make
    the HDF5 files differ between machines.
    """
    source_file: Dict[str, str] = {}
    software: List[Dict[str, str]] = []

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as mzml:
        for event, element in ET.iterparse(mzml, events=("start", "end")):
            tag = element.tag.replace(MZML_NAMESPACE, "")
            if event == "start":
                if tag == "run":
                    break
                continue

            if tag == "sourceFile" and not source_file:
                source_file["name"] = _source_file_name(
                    element.get("name", ""), element.get("location", "")
                )
                for accession, name, value in _cv_params(element):
                    if accession == SHA1_ACCESSION:
                        source_file["sha1"] = value
                    elif name.endswith("format") and "nativeID" not in name:
                        # the file format (and not the nativeID format) of the source file
                        source_file["format_accession"] = accession
                        source_file["format_name"] = name
            elif tag == "software":
                cv_params = _cv_params(element)
                accession, name, value = cv_params[0] if cv_params else ("", "", "")
                if not accession or accession == CUSTOM_SOFTWARE_ACCESSION:
                    # no own CV term: the tool is named by the value or the software id
                    accession, name = CUSTOM_SOFTWARE_ACCESSION, value or element.get("id", "")
                version = element.get("version", "")
                # without a version (e.g. the default entry of pyOpenMS), it is no useful information
                if name and version:
                    software.append({"accession": accession, "name": name, "version": version})

    return source_file, software


def add_provenance_to_hdf5(f: h5py.File, mzml_path: str) -> None:
    """
    Store the source file of the mzML and the used software (from the mzML header, and
    pyOpenMS used for the metrics) as root attributes of the HDF5 file.
    """
    try:
        source_file, software = read_mzml_header(mzml_path)
    except Exception as e:  # the provenance is optional, the metrics are the important part
        logger.warning("Could not read the header of '%s' (%s), no provenance.", mzml_path, e)
        source_file, software = {}, []

    for key, value in source_file.items():
        f.attrs[f"source_file_{key}"] = value
    for entry in software:
        add_software(f, entry["accession"], entry["name"], entry["version"])
    add_software(f, OPENMS_ACCESSION, "OpenMS", pyopenms.VersionInfo.getVersion())


def _open_experiment(path: str):
    """Open an mzML file for indexed, on-demand per-spectrum access.

    OnDiscMSExperiment reads one spectrum at a time from disk to avoid out of memory errors.
    It requires the mzML to carry a valid <indexList> (true for ThermoRawFileParser output);
    if that's not the case (e.g. some tdf2mzml-produced Bruker mzML), fall
    back to the old full in-memory load rather than failing outright.
    """
    ondisc = pyopenms.OnDiscMSExperiment()
    if ondisc.openFile(path):
        return ondisc
    logger.warning(
        "mzML file '%s' has no usable index for streaming access; falling "
        "back to loading it fully into memory. This may use significantly "
        "more memory for large files.",
        path,
    )
    exp = pyopenms.MSExperiment()
    pyopenms.MzMLFile().load(path, exp)
    return exp


def _freq_max_hz(rt_list, window_seconds: float = 60.0) -> float:
    """Fastest acquisition frequency: the largest number of entries whose RT
    falls within any `window_seconds`-wide window, divided by that window.

    Equivalent to, for every i, counting entries with rt[i] <= rt <=
    rt[i]+window and taking the max.
    """
    if not rt_list:
        return 0.0
    rt = np.sort(np.asarray(rt_list, dtype=np.float64))
    left = np.searchsorted(rt, rt, side="left")
    right = np.searchsorted(rt, rt + window_seconds, side="right")
    counts = right - left
    return counts.max() / window_seconds


def collect(args: argparse.Namespace) -> None:
    base_peak_tic_up_to = args.base_peak_tic_up_to
    report_up_to_charge = args.report_up_to_charge
    ms1_map_rt_bins = args.ms1_map_rt_bins
    ms1_map_mz_bins = args.ms1_map_mz_bins
    # only the selected metrics are computed and written (all, if none are selected)
    want = _wanted(getattr(args, "accessions", None))

    # Load MZML for indexed, on-demand per-spectrum access (falls back to a
    # full in-memory load if the file isn't indexed)
    exp = _open_experiment(args.mzml)
    n_spectra = exp.getNrSpectra()
    is_ondisc = isinstance(exp, pyopenms.OnDiscMSExperiment)

    # Open HDF5 file in write mode
    with h5py.File(args.out_hdf5, "w") as out_h5:
        # the source file and the used software (independent of the selected metrics)
        add_provenance_to_hdf5(out_h5, args.mzml)

        if want("LOCAL:startTime"):
            try:
                # Get Date and Time of measurement
                date_time = (
                    exp.getExperimentalSettings().getDateTime() if is_ondisc else exp.getDateTime()
                )
                hh_mm_ss_str = date_time.getTime()
                yy_mm_dd_str = date_time.getDate()  # could also be yy_mm_dd
                start_time = time.mktime(
                    datetime.datetime.strptime(
                        yy_mm_dd_str + "|" + hh_mm_ss_str, "%Y-%m-%d|%H:%M:%S"
                    ).timetuple()
                )
            except Exception:
                start_time = -1

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="LOCAL:startTime",
                qc_short_name="startTime",
                qc_name="Start time of MS since epoch",
                qc_description="Start time of the MS run, in local time in seconds since the Epoch. It is set to -1 if no data is available.",
                value=start_time,
                value_shape=(1,),
                value_type="float64",
                unit_accession="",
                unit_name="",
            )

        # the precursors are only needed for the precursor charges (and DIA MS2 spectra
        # may not have exactly one precursor)
        want_precursors = want("MS:4000063")

        # Single streaming pass over all spectra (read once from disk, one
        # spectrum's peak data in memory at a time), replacing the five
        # separate full scans the previous implementation did over a fully
        # in-memory-loaded MSExperiment.
        num_ms1_spectra = 0
        num_ms2_spectra = 0
        num_ms2_prec_charges = defaultdict(lambda: 0)

        ms1_ms2_rt = []
        ms1_ms2_tic = []
        ms1_ms2_basepeaks = []

        ms1_rt = []  # This is the MS1-RT-BLOB
        ms1_tic = []  # This is the MS1-TIC-BLOB
        ms1_num_peaks = []
        ms1_indices = []  # spectrum indices with MS level 1, for the ion-map pass below

        ms2_rt = []  # This is the MS2-RT-BLOB
        ms2_tic = []  # This is the MS2-TIC-BLOB
        ms2_num_peaks = []
        ms2_mz = []  # This is the MS2-MZ-BLOB (needed or the Ion-Map)

        mz_min = math.inf
        mz_max = -math.inf
        last_rt: float | None = None

        for i in range(n_spectra):
            spectrum = exp.getSpectrum(i)
            level = spectrum.getMSLevel()
            rt = spectrum.getRT()
            mz, intens = spectrum.get_peaks()
            npeaks = len(intens)
            tic_i = float(np.sum(intens, dtype=np.float64))
            basepeak_i = max(intens) if npeaks != 0 else 0

            ms1_ms2_rt.append(rt)
            ms1_ms2_tic.append(tic_i)
            ms1_ms2_basepeaks.append(basepeak_i)
            last_rt = rt

            if level == 1:
                num_ms1_spectra += 1
                ms1_indices.append(i)
                ms1_rt.append(rt)
                ms1_tic.append(tic_i)
                ms1_num_peaks.append(npeaks)
                if npeaks != 0:
                    mz_min = min(mz_min, mz.min())
                    mz_max = max(mz_max, mz.max())
            elif level == 2:
                num_ms2_spectra += 1
                ms2_rt.append(rt)
                ms2_tic.append(tic_i)
                ms2_num_peaks.append(npeaks)
                if want_precursors:
                    precs = spectrum.getPrecursors()
                    if len(precs) != 1:
                        raise Exception("Unexpected number of precursors in a MS2-Spectrum")
                    ms2_mz.append(precs[0].getMZ())
                    num_ms2_prec_charges[precs[0].getCharge()] += 1

        # the areas under the TIC chromatograms of MS1 and MS2 (the short names are kept for
        # compatibility with earlier HDF5 files, in which these were the plain sums of the TICs)
        if want("MS:4000029"):
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000029",
                qc_short_name="accumulated_MS1_TIC",
                qc_name="area under TIC in MS1",
                qc_description="The area under the total ion current chromatogram (MS:1000235) of all MS1 spectra.",
                value=tic_area(ms1_rt, ms1_tic),
                value_shape=(1,),
                value_type="float64",
                unit_accession="",
                unit_name="",
            )

        if want("MS:4000030"):
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000030",
                qc_short_name="accumulated_MS2_TIC",
                qc_name="area under TIC in MS2",
                qc_description="The area under the total ion current chromatogram (MS:1000235) of all MS2 spectra.",
                value=tic_area(ms2_rt, ms2_tic),
                value_shape=(1,),
                value_type="float64",
                unit_accession="",
                unit_name="",
            )

        if want("MS:4000059"):
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000059",
                qc_short_name="nr_MS1",
                qc_name="number of MS1 spectra",
                qc_description="The number of MS1 events in the run.",
                value=num_ms1_spectra,
                value_shape=(1,),
                value_type="uint64",
                unit_accession="UO:0000189",
                unit_name="count unit",
            )

        if want("MS:4000060"):
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000060",
                qc_short_name="nr_MS2",
                qc_name="number of MS2 spectra",
                qc_description="The number of MS2 events in the run.",
                value=num_ms2_spectra,
                value_shape=(1,),
                value_type="uint64",
                unit_accession="UO:0000189",
                unit_name="count unit",
            )

        if want("MS:4000063"):
            prec_unknown = (
                0.0 if 0 not in num_ms2_prec_charges else num_ms2_prec_charges[0] / num_ms2_spectra
            )
            precz_more = 0
            for key in num_ms2_prec_charges.keys():
                if key > report_up_to_charge:
                    precz_more += num_ms2_prec_charges[key]
            prec_charge_list = [
                num_ms2_prec_charges[i] / num_ms2_spectra for i in range(1, report_up_to_charge + 1)
            ]
            ### for now, unknown charge states are reported as 0 (although it is not mentioned in the ontology)
            prec_charge_list = [prec_unknown] + prec_charge_list + [precz_more / num_ms2_spectra]
            mzhdf5.add_table_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000063",
                qc_short_name="MS2_prec_charge_fraction",
                qc_name="MS2 known precursor charges fractions",
                qc_description=(
                    "The fraction of MS/MS precursors of the corresponding charge. "
                    "The fractions [0,1] are given in the 'Fraction' column, corresponding charges in the 'Charge state' column. "
                    "The highest charge state is to be interpreted as that charge state or higher."
                ),
                column_names=["MS:1000041 ! charge state", "UO:0000191 ! fraction"],
                column_data=[
                    [int(i) for i in range(0, report_up_to_charge + 2)],
                    prec_charge_list,
                ],
                column_types=["uint32", "float64"],
            )

        # Range of the retention time (first and last spectrum)
        RT_first = exp.getSpectrum(0).getRT()
        # last_RT can only be None if no spectrum with RT was read in
        RT_last: float = last_rt if last_rt is not None else 0.0
        RT_range = [RT_first, RT_last]
        rt_duration = RT_last - RT_first

        if want("MS:4000070"):
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000070",
                qc_short_name="RT_range",
                qc_name="retention time acquisition range",
                qc_description="Upper and lower limit of retention time at which spectra are recorded.",
                value=RT_range,
                value_shape=(2,),
                value_type="float64",
                unit_accession="UO:0000010",
                unit_name="second",
            )

        base_peak_intensity_max = max(ms1_ms2_basepeaks)
        total_ion_current_max = max(ms1_ms2_tic)

        if want("MS:4000202"):
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000202",
                qc_short_name="base_peak_intensity_max",
                qc_name="base peak intensity maximum",
                qc_description="The maximum base peak intensity (MS:1000505) of all spectra in a single run.",
                value=base_peak_intensity_max,
                value_shape=(1,),
                value_type="float64",
                unit_accession="MS:1000043",
                unit_name="intensity unit",
            )

        if want("MS:4000204"):
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000204",
                qc_short_name="total_ion_current_max",
                qc_name="total ion current maximum",
                qc_description="The maximum total ion current (MS:1000285) of all spectra in a single run.",
                value=total_ion_current_max,
                value_shape=(1,),
                value_type="float64",
                unit_accession="MS:1000043",
                unit_name="intensity unit",
            )

        # ... and in the time range from the start of the run up to the set RT
        range_duration = base_peak_tic_up_to * 60
        if range_duration > 0:
            in_range = np.asarray(ms1_ms2_rt) <= range_duration
        else:  # the whole run, given by the duration -1
            in_range = np.ones(len(ms1_ms2_rt), dtype=bool)
            range_duration = -1
        basepeaks_in_range = np.asarray(ms1_ms2_basepeaks, dtype=np.float64)[in_range]
        tics_in_range = np.asarray(ms1_ms2_tic, dtype=np.float64)[in_range]
        # NaN, if no spectrum is recorded in the time range
        base_peak_intensity_range_max = basepeaks_in_range.max() if in_range.any() else np.nan
        total_ion_current_range_max = tics_in_range.max() if in_range.any() else np.nan

        if want("MS:4000203"):
            mzhdf5.add_table_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000203",
                qc_short_name="base_peak_intensity_maxima_per_time_range",
                qc_name="base peak intensity maxima per time ranges",
                qc_description=(
                    "The maximum base peak intensity (MS:1000505) of all spectra in a single run in the given retention time ranges. "
                    "The time windows are specified by the 2nd column defining the start time in seconds and the 3rd column defining the duration in seconds. "
                    "To define a range from a starting time until the run's end, -1 may be used for the duration with 0 for the start."
                ),
                column_names=[
                    "MS:1000505 ! base peak intensity",
                    "UO:0000010 ! second",
                    "NCIT:C25330 ! Duration",
                ],
                column_data=[[base_peak_intensity_range_max], [0], [range_duration]],
                column_types=["float64", "float64", "float64"],
            )

        if want("MS:4000205"):
            mzhdf5.add_table_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000205",
                qc_short_name="total_ion_current_maxima_per_time_ranges",
                qc_name="total ion current maxima per time ranges",
                qc_description=(
                    "The maximum total ion current (MS:1000285) of all spectra in a single run in the given retention time ranges. "
                    "The time windows are specified by the 2nd column defining the start time in seconds and the 3rd column defining the duration in seconds. "
                    "To define a range from a starting time until the run's end, -1 may be used for the duration with 0 for the start."
                ),
                column_names=[
                    "MS:1000285 ! total ion current",
                    "UO:0000010 ! second",
                    "NCIT:C25330 ! Duration",
                ],
                column_data=[[total_ion_current_range_max], [0], [range_duration]],
                column_types=["float64", "float64", "float64"],
            )

        if want("MS:4000211"):
            mzhdf5.add_table_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000211",
                qc_short_name="MS1_TIC",
                qc_name="MS1 total ion current",
                qc_description=(
                    "Tabular representation of the total ion current (TIC) of the MS1 spectra. "
                    "It is a tabular representation of the total ion current detected in each of a series of mass spectra versus time (similar to the MS:1000235, but a mzQC valid table), using only the MS1 spectra."
                ),
                column_names=["MS:1000285 ! total ion current", "UO:0000010 ! second"],
                column_data=[ms1_tic, ms1_rt],
                column_types=["float64", "float64"],
            )

        if want("LOCAL:rtMzIntensityMS1"):
            # MS1 ion map: spread each peak's intensity across a small,
            # fixed-size RT x m/z grid via pyopenms's BilinearInterpolation
            # utility and store only the populated grid cells
            ms1_map_rt = []
            ms1_map_mz = []
            ms1_map_intens = []

            if num_ms1_spectra > 0 and mz_max > mz_min and RT_last > RT_first:
                bilip = pyopenms.BilinearInterpolation()
                grid = bilip.getData()
                # NOTE: grid.resize(...) leaves the matrix uninitialized (garbage
                # memory, not zeros); set_matrix with an explicit zero array is
                # required so untouched cells read back as 0, not noise.
                grid.set_matrix(np.zeros((ms1_map_rt_bins, ms1_map_mz_bins), dtype=np.float64))
                bilip.setData(grid)
                bilip.setMapping_0(0.0, RT_first, float(ms1_map_rt_bins - 1), RT_last)
                bilip.setMapping_1(0.0, mz_min, float(ms1_map_mz_bins - 1), mz_max)

                for i in ms1_indices:
                    spectrum = exp.getSpectrum(i)
                    rt = spectrum.getRT()
                    mz, intens = spectrum.get_peaks()
                    for m, val in zip(mz, intens):
                        bilip.addValue(rt, m, val)

                # get_matrix() returns an ndarray but is typed as `object` in the pyopenms stubs -> asarray (no copy) gives it a usable type
                grid_np = np.asarray(bilip.getData().get_matrix())
                rt_step = (RT_last - RT_first) / (ms1_map_rt_bins - 1)
                mz_step = (mz_max - mz_min) / (ms1_map_mz_bins - 1)
                row_idx, col_idx = np.nonzero(grid_np)
                ms1_map_rt = (RT_first + row_idx * rt_step).tolist()
                ms1_map_mz = (mz_min + col_idx * mz_step).tolist()
                ms1_map_intens = grid_np[row_idx, col_idx].tolist()

            mzhdf5.add_table_to_hdf5(
                f=out_h5,
                qc_acc="LOCAL:rtMzIntensityMS1",
                qc_short_name="MS1_map",
                qc_name="MS1 ion map data",
                qc_description=(
                    "MS1 intensity, m/z and retention time, bilinearly interpolated onto a fixed-size "
                    "retention time x m/z grid (see -ms1_map_rt_bins/-ms1_map_mz_bins) and reported as one "
                    "row per populated grid cell. This table can be used to plot the MS1 ion map. "
                ),
                column_names=["retention_time", "mz", "intensity"],
                column_data=[ms1_map_rt, ms1_map_mz, ms1_map_intens],
                column_types=["float64", "float64", "float64"],
            )

        if want("MS:4000212"):
            mzhdf5.add_table_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000212",
                qc_short_name="MS2_TIC",
                qc_name="MS2 total ion current",
                qc_description=(
                    "Tabular representation of the total ion current (TIC) of the MS2 spectra. "
                    "It is a tabular representation of the total ion current detected in each of a series of mass spectra versus time (similar to the MS:1000235, but a mzQC valid table), using only the MS2 spectra."
                ),
                column_names=["MS:1000285 ! total ion current", "UO:0000010 ! second"],
                column_data=[ms2_tic, ms2_rt],
                column_types=["float64", "float64"],
            )

        if want("MS:4000184"):
            ### Calculate the difference in RT between 25%, 50%, 75% and 100% of data (relative) (RT-MS1_Q1-4)
            # Normalize data between 0 and 1
            rt_ms1_q25_temp = np.quantile(ms1_rt, 0.25)
            rt_ms1_q50_temp = np.quantile(ms1_rt, 0.50)
            rt_ms1_q75_temp = np.quantile(ms1_rt, 0.75)

            rt_ms1_q025 = (rt_ms1_q25_temp - RT_first) / rt_duration
            rt_ms1_q050 = (rt_ms1_q50_temp - rt_ms1_q25_temp) / rt_duration
            rt_ms1_q075 = (rt_ms1_q75_temp - rt_ms1_q50_temp) / rt_duration
            rt_ms1_q100 = (RT_last - rt_ms1_q75_temp) / rt_duration

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000184",
                qc_short_name="RT_MS1_quantiles",
                qc_name="MS1 quantile RT fraction",
                qc_description=(
                    "The interval used for acquisition of quantiles of all MS1 events divided by retention time duration. "
                    "The number of values in the tuple implies the quantile mode."
                ),
                value=(rt_ms1_q025, rt_ms1_q050, rt_ms1_q075, rt_ms1_q100),
                value_shape=(4,),
                value_type="float64",
                unit_accession="UO:0000191",
                unit_name="fraction",
            )

        if want("MS:4000185"):
            ### Calculate the difference in RT between 25%, 50%, 75% and 100% of data (relative) (RT-MS2_Q1-4)
            rt_ms2_q25_temp = np.quantile(ms2_rt, 0.25)
            rt_ms2_q50_temp = np.quantile(ms2_rt, 0.50)
            rt_ms2_q75_temp = np.quantile(ms2_rt, 0.75)

            rt_ms2_q025 = (rt_ms2_q25_temp - RT_first) / rt_duration
            rt_ms2_q050 = (rt_ms2_q50_temp - rt_ms2_q25_temp) / rt_duration
            rt_ms2_q075 = (rt_ms2_q75_temp - rt_ms2_q50_temp) / rt_duration
            rt_ms2_q100 = (RT_last - rt_ms2_q75_temp) / rt_duration

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000185",
                qc_short_name="RT_MS2_quantiles",
                qc_name="MS2 quantile RT fraction",
                qc_description=(
                    "The interval used for acquisition of quantiles of all MS2 events divided by retention time duration. "
                    "The number of values in the tuple implies the quantile mode."
                ),
                value=(rt_ms2_q025, rt_ms2_q050, rt_ms2_q075, rt_ms2_q100),
                value_shape=(4,),
                value_type="float64",
                unit_accession="UO:0000191",
                unit_name="fraction",
            )

        if want("MS:4000183"):
            ### Calculate the difference in RT between 25%, 50%, 75% and 100% of data (relative) (RT-TIC_Q1-4)
            ms1_ms2_rt_tic = sorted(zip(ms1_rt + ms2_rt, ms1_tic + ms2_tic), key=lambda x: x[0])
            ms1_ms2_rt = [x[0] for x in ms1_ms2_rt_tic]
            ms1_ms2_tic = [x[1] for x in ms1_ms2_rt_tic]
            cummulative_tics_up_to_ms1_ms2 = []
            for i in range(1, len(ms1_ms2_rt)):
                cummulative_tics_up_to_ms1_ms2.append(
                    sum(ms1_ms2_tic[0:i])  # Get the sum of tics up to a point
                )

            # Normalize data between 0 and 1
            np_cummulative_tics_up_to_ms1_ms2 = np.array(cummulative_tics_up_to_ms1_ms2)
            np_cummulative_tics_up_to_ms1_ms2_relative = (
                np_cummulative_tics_up_to_ms1_ms2 / cummulative_tics_up_to_ms1_ms2[-1]
            )

            # Create Masks to bin data in 25% of TIC
            mask_025 = np_cummulative_tics_up_to_ms1_ms2_relative < 0.25
            mask_050 = np_cummulative_tics_up_to_ms1_ms2_relative < 0.5
            mask_075 = np_cummulative_tics_up_to_ms1_ms2_relative < 0.75

            rt_ms1_ms2_part_025 = (
                ms1_ms2_rt[np.where(~mask_025)[0][0] - 1] - ms1_ms2_rt[0]
            ) / rt_duration  # Get RT-Difference from first and last entry in first 25%
            rt_ms1_ms2_part_050 = (
                ms1_ms2_rt[np.where(~mask_050)[0][0] - 1] - ms1_ms2_rt[np.where(~mask_025)[0][0]]
            ) / rt_duration  # Get RT-Difference from first and last entry in 25% - 50%
            rt_ms1_ms2_part_075 = (
                ms1_ms2_rt[np.where(~mask_075)[0][0] - 1] - ms1_ms2_rt[np.where(~mask_050)[0][0]]
            ) / rt_duration  # Get RT-Difference from first and last entry in 50% - 75%
            rt_ms1_ms2_part_100 = (
                ms1_ms2_rt[-1] - ms1_ms2_rt[np.where(~mask_075)[0][0]]
            ) / rt_duration  # Get RT-Difference from first and last entry in 75% - 100%

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000183",
                qc_short_name="RT_TIC_quantiles",
                qc_name="TIC quantile RT fraction",
                qc_description=(
                    "The interval when the respective quantile of the TIC accumulates divided by retention time duration. "
                    "The number of values in the tuple implies the quantile mode."
                ),
                value=(
                    rt_ms1_ms2_part_025,
                    rt_ms1_ms2_part_050,
                    rt_ms1_ms2_part_075,
                    rt_ms1_ms2_part_100,
                ),
                value_shape=(4,),
                value_type="float64",
                unit_accession="UO:0000191",
                unit_name="fraction",
            )

        if want("MS:4000065"):
            # Get MS1-Freq-Max (in Hz)
            ms1_freq_max = _freq_max_hz(ms1_rt)

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000065",
                qc_short_name="MS1_freq_max",
                qc_name="fastest frequency for MS level 1 collection",
                qc_description="Fastest frequency for MS level 1 collection.",
                value=ms1_freq_max,
                value_shape=(1,),
                value_type="float64",
                unit_accession="UO:0000106",
                unit_name="hertz",
            )

        if want("MS:4000066"):
            # Get MS2-Freq-Max (in Hz)
            ms2_freq_max = _freq_max_hz(ms2_rt)
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000066",
                qc_short_name="MS2_freq_max",
                qc_name="fastest frequency for MS level 2 collection",
                qc_description="Fastest frequency for MS level 2 collection.",
                value=ms2_freq_max,
                value_shape=(1,),
                value_type="float64",
                unit_accession="UO:0000106",
                unit_name="hertz",
            )

        # MS1-Density-Q1-4 MS2-Density-Q1-4
        if want("MS:4000061"):
            ms1_num_peaks = sorted(ms1_num_peaks)
            ms1_density_q25 = np.quantile(ms1_num_peaks, 0.25)
            ms1_density_q50 = np.quantile(ms1_num_peaks, 0.50)
            ms1_density_q75 = np.quantile(ms1_num_peaks, 0.75)

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000061",
                qc_short_name="MS1_density_quantiles",
                qc_name="MS1 density quantiles",
                qc_description=(
                    "The first to n-th quantile of MS1 peak density (scan peak counts). "
                    "A value triplet represents the original QuaMeter metrics, the quartiles of MS1 density. "
                    "The number of values in the tuple implies the quantile mode."
                ),
                value=(ms1_density_q25, ms1_density_q50, ms1_density_q75),
                value_shape=(3,),
                value_type="uint64",
                unit_accession="UO:0000189",
                unit_name="count unit",
            )

        if want("MS:4000062"):
            ms2_num_peaks = sorted(ms2_num_peaks)
            ms2_density_q25 = np.quantile(ms2_num_peaks, 0.25)
            ms2_density_q50 = np.quantile(ms2_num_peaks, 0.50)
            ms2_density_q75 = np.quantile(ms2_num_peaks, 0.75)

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000062",
                qc_short_name="MS2_density_quantiles",
                qc_name="MS2 density quantiles",
                qc_description=(
                    "The first to n-th quantile of MS2 peak density (scan peak counts). "
                    "A value triplet represents the original QuaMeter metrics, the quartiles of MS2 density. "
                    "The number of values in the tuple implies the quantile mode."
                ),
                value=(ms2_density_q25, ms2_density_q50, ms2_density_q75),
                value_shape=(3,),
                value_type="uint64",
                unit_accession="UO:0000189",
                unit_name="count unit",
            )

        if want("MS:4000186"):
            # MS1-TIC-Change-Q1-4, see paper for explanation (https://doi.org/10.1021/acs.jproteome.6b00028)
            ms1_tic_change = []
            for i in range(1, len(ms1_rt)):
                ms1_tic_change.append(abs(ms1_tic[i - 1] - ms1_tic[i]))

            ms1_tic_change = sorted(ms1_tic_change)

            ms1_change_max = max(ms1_tic_change)
            ms1_change_q25 = np.quantile(ms1_tic_change, 0.25)
            ms1_change_q50 = np.quantile(ms1_tic_change, 0.50)
            ms1_change_q75 = np.quantile(ms1_tic_change, 0.75)

            ms1_change_q2 = math.log(ms1_change_q50 / ms1_change_q25, 2)
            ms1_change_q3 = math.log(ms1_change_q75 / ms1_change_q50, 2)
            ms1_change_q4 = math.log(ms1_change_max / ms1_change_q75, 2)

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000186",
                qc_short_name="MS1_TIC_change_quantiles",
                qc_name="MS1 TIC-change quantile ratios",
                qc_description=(
                    "The log ratios of successive TIC-change quantiles. "
                    "The TIC changes are the list of MS1 total ion current (TIC) value changes from one to the next scan, produced when each MS1 TIC is subtracted from the preceding MS1 TIC. "
                    "A value triplet represents the original QuaMeter metrics, the log ratio of the TIC-change Q2 to Q1, Q3 to Q2, TIC-change-max to Q3. "
                    "The number of values in the tuple implies the quantile mode."
                ),
                value=(ms1_change_q2, ms1_change_q3, ms1_change_q4),
                value_shape=(3,),
                value_type="float64",
                unit_accession="UO:0000191",
                unit_name="fraction",
            )

        if want("MS:4000187"):
            # MS1-TIC-Q1-4, see paper for explanation (https://doi.org/10.1021/acs.jproteome.6b00028)
            ms1_tic_q25 = np.quantile(ms1_tic, 0.25)
            ms1_tic_q50 = np.quantile(ms1_tic, 0.50)
            ms1_tic_q75 = np.quantile(ms1_tic, 0.75)

            ms1_tic_q2 = math.log(ms1_tic_q50 / ms1_tic_q25, 2)
            ms1_tic_q3 = math.log(ms1_tic_q75 / ms1_tic_q50, 2)
            ms1_tic_q4 = math.log(max(ms1_tic) / ms1_tic_q75, 2)

            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000187",
                qc_short_name="MS1_TIC_quantiles",
                qc_name="MS1 TIC quantile ratios",
                qc_description=(
                    "The log ratios of successive TIC quantiles. A value triplet represents the original QuaMeter metrics, the log ratios of TIC-Q2 to TIC-Q1, TIC-Q3 to TIC-Q2, TIC-max to TIC-Q3. "
                    "The number of values in the tuple implies the quantile mode."
                ),
                value=(ms1_tic_q2, ms1_tic_q3, ms1_tic_q4),
                value_shape=(3,),
                value_type="float64",
                unit_accession="UO:0000191",
                unit_name="fraction",
            )
