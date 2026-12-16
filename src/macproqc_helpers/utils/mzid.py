"""
Reading of the PSMs exported by PIA in mzIdentML format.

The mzIdentML is used instead of PIA's mzTab export, as it contains every PSM once and the
correct m/z values (PIA's mzTab export up to version 1.5.9 adds the mass difference to the m/z
without dividing it by the charge).
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ACC_COMET_EXPECTATION_VALUE = "MS:1002257"
ACC_PSM_FDR_SCORE = "MS:1002355"
ACC_RETENTION_TIME = "MS:1000894"

# columns (and their types) of the PSM table
PSM_COLUMNS = {
    "spectrum_id": "str",
    "sequence": "str",
    "modifications": "str",  # e.g. "3-UNIMOD:35,7-UNIMOD:21", empty if unmodified
    "accessions": "str",  # comma separated
    "charge": "int64",
    "exp_mass_to_charge": "float64",
    "calc_mass_to_charge": "float64",
    "retention_time": "float64",  # in seconds
    "missed_cleavages": "int64",  # -1 if not known
    "comet_expectation_value": "float64",  # NaN, if not searched with Comet
    "psm_level_fdrscore": "float64",
    "pass_threshold": "bool",  # passed all PSM filters of the PIA analysis
    "decoy": "bool",
}


def read_pia_psms(mzid: str) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """
    Read the PSMs and the used software from an mzIdentML file written by PIA on PSM level.

    Returns the table of all PSMs (one row per SpectrumIdentificationItem, see PSM_COLUMNS) and
    the software as list of {"accession", "name", "version"}. The table has no rows for a file
    without PSMs and for a completely empty file (used for runs without any identification).
    """
    rows: List[Dict[str, Any]] = []
    software: List[Dict[str, str]] = []

    if Path(mzid).stat().st_size > 0:
        accessions: Dict[str, str] = {}  # DBSequence id -> accession
        peptides: Dict[str, Tuple[str, str]] = {}  # Peptide id -> sequence, modifications
        evidences: Dict[str, Tuple[str, bool]] = {}  # PeptideEvidence id -> accession, is decoy
        site_regexps: List[Optional[str]] = []  # one per enzyme

        # the file is read in document order and the processed elements are removed, to not keep
        # the whole file in memory
        container = None
        for event, elem in ET.iterparse(mzid, events=("start", "end")):
            tag = _local_name(elem)

            if event == "start":
                if tag in ("SequenceCollection", "SpectrumIdentificationList"):
                    container = elem
                continue

            if tag == "AnalysisSoftware":
                name = elem.find("{*}SoftwareName/{*}cvParam")
                software.append(
                    {
                        "accession": name.get("accession", "") if name is not None else "",
                        "name": elem.get("name", ""),
                        "version": elem.get("version", ""),
                    }
                )
            elif tag == "Enzyme":
                site_regexps.append(elem.findtext("{*}SiteRegexp"))
            elif tag == "DBSequence":
                accessions[elem.attrib["id"]] = elem.attrib["accession"]
            elif tag == "Peptide":
                peptides[elem.attrib["id"]] = (
                    elem.findtext("{*}PeptideSequence", default=""),
                    _modifications(elem),
                )
            elif tag == "PeptideEvidence":
                evidences[elem.attrib["id"]] = (
                    accessions[elem.attrib["dBSequence_ref"]],
                    elem.get("isDecoy") == "true",
                )
            elif tag == "SpectrumIdentificationResult":
                for item in elem:
                    if _local_name(item) == "SpectrumIdentificationItem":
                        # the ids of the items are not used, as PIA does not write them uniquely
                        rows.append(
                            {
                                "spectrum_id": elem.attrib["spectrumID"],
                                **_parse_item(item, peptides, evidences),
                            }
                        )

            if container is not None and tag in (
                "DBSequence",
                "Peptide",
                "PeptideEvidence",
                "SpectrumIdentificationResult",
            ):
                container.clear()

        missed_cleavages = {
            sequence: _count_missed_cleavages(sequence, site_regexps)
            for sequence in {row["sequence"] for row in rows}
        }
        for row in rows:
            row["missed_cleavages"] = missed_cleavages[row["sequence"]]

    return pd.DataFrame(rows, columns=list(PSM_COLUMNS)).astype(PSM_COLUMNS), software


def _local_name(elem: ET.Element) -> str:
    """The tag without the namespace, which differs between the mzIdentML versions."""
    return elem.tag.rpartition("}")[2]


def _parse_item(
    item: ET.Element, peptides: Dict[str, Tuple[str, str]], evidences: Dict[str, Tuple[str, bool]]
) -> Dict[str, Any]:
    """The columns of the PSM table given by a SpectrumIdentificationItem."""
    # If an accession occurs twice, the last value is used: after the PSM pre-filtering, the score
    # of the pre-filtering is given first, followed by the actual one.
    cv_params = {}
    item_evidences = []
    for child in item:
        tag = _local_name(child)
        if tag == "cvParam":
            cv_params[child.attrib["accession"]] = child.get("value")
        elif tag == "PeptideEvidenceRef":
            item_evidences.append(evidences[child.attrib["peptideEvidence_ref"]])

    sequence, modifications = peptides[item.attrib["peptide_ref"]]
    return {
        "sequence": sequence,
        "modifications": modifications,
        "accessions": ",".join(sorted({accession for accession, _ in item_evidences})),
        "charge": int(item.attrib["chargeState"]),
        "exp_mass_to_charge": float(item.attrib["experimentalMassToCharge"]),
        "calc_mass_to_charge": float(item.attrib["calculatedMassToCharge"]),
        "retention_time": float(cv_params.get(ACC_RETENTION_TIME) or "nan"),
        "comet_expectation_value": float(cv_params.get(ACC_COMET_EXPECTATION_VALUE) or "nan"),
        "psm_level_fdrscore": float(cv_params.get(ACC_PSM_FDR_SCORE) or "nan"),
        "pass_threshold": item.get("passThreshold") == "true",
        # also matching a target protein -> no decoy
        "decoy": bool(item_evidences) and all(is_decoy for _, is_decoy in item_evidences),
    }


def _modifications(peptide: ET.Element) -> str:
    """The modifications of a Peptide element as "<location>-<accession>", comma separated."""
    modifications = []
    for modification in peptide.iterfind("{*}Modification"):
        name = modification.find("{*}cvParam")
        modifications.append(
            f"{modification.get('location')}-"
            + (
                name.attrib["accession"]
                if name is not None
                else modification.get("monoisotopicMassDelta", "unknown")
            )
        )
    return ",".join(modifications)


def _count_missed_cleavages(sequence: str, site_regexps: List[Optional[str]]) -> int:
    """
    The number of cleavage sites within the sequence (same definition as in PIA), or -1 if the
    cleavage rule of any enzyme is not given.
    """
    missed = 0
    for site_regexp in site_regexps:
        if not site_regexp:
            return -1
        missed += sum(
            1 for match in re.finditer(site_regexp, sequence) if 0 < match.start() < len(sequence)
        )
    return missed if site_regexps else -1
