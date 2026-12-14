"""
Convert the per-run HDF5 file of macproqc into an mzQC file.

All entries with a PSI-MS accession become quality metrics. The metadata is taken from the
HDF5 file instead of fixed values:
- the root attribute "mzqc_template" (written by `mzqc_to_hdf5`, e.g. for DIAuditor's
  metrics): the original mzQC metadata (input file, software, CV) is kept
- otherwise, the input file is described by the "source_file_*" root attributes (the raw
  file given in the mzML), the CV version by "obo_version" (or the bundled ontology)
- the "software:*" root attributes (e.g. ThermoRawFileParser, OpenMS, Comet, PIA) and
  macproqc-helpers itself are added as analysis software
- "LOCAL:startTime" becomes the input file property MS:1002435 (data processing start time)
"""

import argparse
import json
import os
import re
from datetime import datetime
from importlib import resources
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import h5py
from mzqc import MZQCFile as qc

from macproqc_helpers.helpers.mzqc_to_hdf5 import MZQC_TEMPLATE_ATTR
from macproqc_helpers.utils.provenance import (
    CUSTOM_SOFTWARE_ACCESSION,
    helpers_software,
    read_software,
)

PSI_ACCESSION_REGEX = r"(MS:[A-Z0-9]+).*"  # regular expression for a PSI-MS accession
ACCESSION_REGEX = (
    r"([A-Z0-9]+:[A-Z0-9]+) ! .+"  # regular expression for an accession ONTOLOGY:ACCESSION
)

PSI_MS_CV_NAME = "Proteomics Standards Initiative Mass Spectrometry Ontology"
PSI_MS_RELEASE_URL = "https://github.com/HUPO-PSI/psi-ms-CV/releases/download/v{version}/psi-ms.obo"
GENERIC_FILE_FORMAT = ("MS:1000560", "mass spectrometer file format")
SHA1_PROPERTY = ("MS:1000569", "SHA-1")
START_TIME_PROPERTY = ("MS:1002435", "data processing start time")

# the URIs of the known software (mzQC requires one), others link to their PSI-MS term
SOFTWARE_URIS = {
    "Comet": "https://uwpr.github.io/Comet/",
    "PIA": "https://github.com/medbioinf/pia",
    "OpenMS": "https://www.openms.de",
    "ThermoRawFileParser": "https://github.com/compomics/ThermoRawFileParser",
    "tdf2mzml": "https://github.com/mafreitas/tdf2mzml",
    "macproqc-helpers": "https://github.com/mpc-bioinformatics/macproqc-helpers",
}
TERM_URI = "https://www.ebi.ac.uk/ols4/ontologies/ms/classes?obo_id={accession}"


def argparse_setup(subparsers: argparse._SubParsersAction):
    parser = subparsers.add_parser(
        "hdf5-to-mzqc",
        description="Convert HDF5 files to mzQC format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-hdf5", help="Path to the hdf5 file created by macproqc", required=True)
    parser.add_argument("-mzqc_out", help="Output path for the generated mzQC file", required=True)
    parser.set_defaults(func=convert)


def hdf5_entry_to_mzqc_metric(hdf5_file: h5py.File, key: str) -> qc.QualityMetric:
    """Convert an entry from the hdf5 file to an mzQC element"""

    # split the key (i.e. name of table in hdf) to get the basic accession and short name
    split_key = key.split("!")

    metric_accession = split_key[0].strip()
    # possible attributes: 'qc_description', 'qc_name', 'qc_short_name', 'unit_accession', 'unit_name'
    metric_name = hdf5_file[key].attrs.get("qc_name", split_key[1].strip())

    metric_unit = None
    unit_accession = hdf5_file[key].attrs.get("unit_accession")
    if (unit_accession is not None) and len(unit_accession) > 0:
        unit_name = hdf5_file[key].attrs.get("unit_name")
        # a unit is a CV parameter in mzQC, i.e. an object with "accession" and "name"
        metric_unit = {"accession": unit_accession, "name": unit_name}

    if isinstance(hdf5_file[key], h5py.Dataset):
        if hdf5_file[key].shape[0] == 1:
            metric_value = hdf5_file[key][0]
        else:
            metric_value = list(hdf5_file[key])
    elif isinstance(hdf5_file[key], h5py.Group):
        # check, if all column names are an accession, defined by the ACCESSION_REGEX
        key_list = list(hdf5_file[key].keys())

        if all(re.fullmatch(ACCESSION_REGEX, key) for key in key_list):
            metric_value = table_from_hdf5_group(hdf5_file[key])
        else:
            metric_value = None

    qm = qc.QualityMetric(
        accession=metric_accession,
        name=metric_name,
        value=metric_value,
        # pymzqc types `unit` as `str`, but the library actually stores whatever is
        # passed (a dict with accession/name, or None) verbatim; see CvParameter.unit.
        unit=metric_unit,  # ty: ignore[invalid-argument-type]
    )
    return qm


def table_from_hdf5_group(group: h5py.Group) -> Dict[str, List[Any]]:
    """
    Creates an mzQC table from an HDF5 group, assuming that the group contains a table structure.
    Returned is a dictionary with the column names as keys and the values as lists.
    """
    column_names = list(group.keys())

    ret_dict = {}

    for k in column_names:
        match = re.match(ACCESSION_REGEX, k)
        # callers only pass groups whose keys were already verified against ACCESSION_REGEX
        assert match is not None, f"Column name '{k}' does not match {ACCESSION_REGEX}"
        dict_key = match.group(1)
        # Convert bytestrings to normal strings if needed
        dict_val = [val.decode("utf-8") if isinstance(val, bytes) else val for val in group[k]]
        ret_dict[dict_key] = dict_val

    return ret_dict


def read_quality_metrics(hdf5_file: h5py.File) -> Tuple[List[qc.QualityMetric], float]:
    """The quality metrics (all PSI-MS accessions) and the start time (epoch, -1 if unknown)."""
    start_time_epoch = -1.0
    quality_metrics = []
    for key in hdf5_file.keys():
        if re.fullmatch(PSI_ACCESSION_REGEX, key):
            # only try to parse PSI-MS accessions
            qm = hdf5_entry_to_mzqc_metric(hdf5_file, key)

            # only use "valid" metrics for now
            if qm.accession.startswith("MS"):
                quality_metrics.append(qm)
        elif str(key).startswith("LOCAL:startTime"):
            # get start time of raw file creation (in timestamp)
            start_time_epoch = float(hdf5_file[key][0])
    return quality_metrics, start_time_epoch


def start_time_property(start_time_epoch: float) -> Optional[qc.CvParameter]:
    """The start time of the run as input file property (None, if unknown)."""
    if start_time_epoch <= 0:
        return None
    readable_time = datetime.fromtimestamp(start_time_epoch).strftime("%Y-%m-%d %H:%M:%S")
    return qc.CvParameter(
        accession=START_TIME_PROPERTY[0], name=START_TIME_PROPERTY[1], value=readable_time
    )


def analysis_software(software: Dict[str, str]) -> qc.AnalysisSoftware:
    """
    A software entry (see `utils/provenance.py`) as mzQC analysis software. Software without
    an own PSI-MS term is given as "custom unreleased software tool" with its name as value.
    """
    accession = software["accession"]
    name = software["name"]
    uri = SOFTWARE_URIS.get(name, TERM_URI.format(accession=accession))
    if accession == CUSTOM_SOFTWARE_ACCESSION:
        return qc.AnalysisSoftware(
            accession=accession,
            name="custom unreleased software tool",
            value=name,
            version=software["version"],
            uri=uri,
        )
    return qc.AnalysisSoftware(accession=accession, name=name, version=software["version"], uri=uri)


def _software_key(software: qc.AnalysisSoftware) -> Tuple[str, str, str, str]:
    return (software.accession, software.name, str(software.value or ""), software.version)


def input_file_from_attributes(hdf5_file: h5py.File, hdf5_path: str) -> qc.InputFile:
    """The input file, described by the "source_file_*" root attributes (if available)."""
    attrs = hdf5_file.attrs
    name = attrs.get("source_file_name") or os.path.splitext(os.path.basename(hdf5_path))[0]
    if attrs.get("source_file_format_accession"):
        file_format = qc.CvParameter(
            accession=attrs["source_file_format_accession"],
            name=attrs.get("source_file_format_name", ""),
        )
    else:
        file_format = qc.CvParameter(accession=GENERIC_FILE_FORMAT[0], name=GENERIC_FILE_FORMAT[1])

    file_properties = []
    if attrs.get("source_file_sha1"):
        file_properties.append(
            qc.CvParameter(
                accession=SHA1_PROPERTY[0], name=SHA1_PROPERTY[1], value=attrs["source_file_sha1"]
            )
        )
    # the location is required by mzQC (as URI), but the original path of the file is not
    # known: a file URI with only the (percent-encoded) name
    return qc.InputFile(
        name=str(name),
        location="file:" + quote(str(name)),
        fileFormat=file_format,
        fileProperties=file_properties,
    )


def bundled_obo_version() -> str:
    """The data-version of the PSI-MS ontology bundled with this package (header only)."""
    bundled = resources.files("macproqc_helpers").joinpath("data", "psi-ms.obo")
    with bundled.open("r") as obo:
        for line in obo:
            if line.startswith("data-version:"):
                return line.split(":", 1)[1].strip()
            if line.startswith("["):  # end of the header
                break
    return ""


def build_mzqc(hdf5_path: str) -> qc.MzQcFile:
    """Create the mzQC file (one run) for the metrics and metadata of an HDF5 file."""
    with h5py.File(hdf5_path, "r") as hdf5_file:
        quality_metrics, start_time_epoch = read_quality_metrics(hdf5_file)
        software = read_software(hdf5_file) + [helpers_software()]
        template = hdf5_file.attrs.get(MZQC_TEMPLATE_ATTR)

        if template:
            # keep the metadata of the original mzQC file (e.g. from DIAuditor)
            mzqc = qc.JsonSerialisable.from_json(str(template))
            run = mzqc.runQualities[0]
        else:
            obo_version = str(hdf5_file.attrs.get("obo_version") or bundled_obo_version())
            run = qc.RunQuality(
                metadata=qc.MetaDataParameters(
                    # the run's label (required by mzQC) is the name of the HDF5 (the sample)
                    label=os.path.splitext(os.path.basename(hdf5_path))[0],
                    inputFiles=[input_file_from_attributes(hdf5_file, hdf5_path)],
                    analysisSoftware=[],
                ),
                qualityMetrics=[],
            )
            mzqc = qc.MzQcFile(
                version="1.0.0",
                runQualities=[run],
                setQualities=[],
                controlledVocabularies=[
                    qc.ControlledVocabulary(
                        name=PSI_MS_CV_NAME,
                        version=obo_version,
                        uri=PSI_MS_RELEASE_URL.format(version=obo_version),
                    )
                ],
            )

    meta = run.metadata

    # the start time as property of the (first) input file, if not yet given
    start_time = start_time_property(start_time_epoch)
    if start_time is not None and meta.inputFiles:
        input_file = meta.inputFiles[0]
        properties = list(input_file.fileProperties or [])
        if not any(p.accession == start_time.accession for p in properties):
            input_file.fileProperties = properties + [start_time]

    # all software used for the metrics (without duplicates)
    all_software = list(meta.analysisSoftware or [])
    known = {_software_key(s) for s in all_software}
    for entry in software:
        mzqc_software = analysis_software(entry)
        if _software_key(mzqc_software) not in known:
            known.add(_software_key(mzqc_software))
            all_software.append(mzqc_software)
    meta.analysisSoftware = all_software

    run.qualityMetrics = quality_metrics
    mzqc.creationDate = datetime.now().replace(microsecond=0)
    return mzqc


def convert(args: argparse.Namespace) -> None:
    # create one mzQC file per HDF5 file
    mzqc = build_mzqc(args.hdf5)

    with open(args.mzqc_out, "w") as mzqc_file:
        mzqc_file.write(json.dumps(json.loads(qc.JsonSerialisable.to_json(mzqc)), indent=2))
