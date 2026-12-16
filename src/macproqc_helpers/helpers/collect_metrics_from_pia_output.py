import argparse
import io
import math

import h5py
import numpy as np
import pandas as pd

import macproqc_helpers.utils.hdf5 as mzhdf5
from macproqc_helpers.utils.mzid import read_pia_psms
from macproqc_helpers.utils.provenance import add_software

# mass difference of neighbouring isotopes (13C - 12C) in Dalton
ISOTOPE_MASS_DIFFERENCE = 1.00335483


def argparse_setup(subparsers: argparse._SubParsersAction):
    parser = subparsers.add_parser(
        "collect-pia-metrics",
        description="Collect metrics from PIA output files and write them into an HDF5 file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pia_peptides", help="peptides.txt from PIA output")
    parser.add_argument("--pia_proteins", help="Proteins.mzTab from PIA output")
    parser.add_argument(
        "--pia_PSMs", help="PSMs.mzid from PIA output (filtered by FDR and without decoys)"
    )
    parser.add_argument("--out_hdf5", help="The HDF5 containing the extracted metrics")
    parser.add_argument(
        "--store_all_infos",
        help="Store all PSMs, peptides and proteins in the HDF5 file",
        default=False,
        type=bool,
    )

    parser.set_defaults(func=collect)


def collect(args: argparse.Namespace) -> None:

    # Open HDF5 file in write mode
    with h5py.File(args.out_hdf5, "w") as out_h5:
        parse_protein_infos(args.pia_proteins, out_h5)
        parse_peptide_infos(args.pia_peptides, out_h5)

        psms, used_software = read_pia_psms(args.pia_PSMs)
        parse_psm_infos(psms, out_h5, args.store_all_infos)

        # the software used for the identification (search engine and PIA), as provenance
        for software in used_software:
            add_software(out_h5, software["accession"], software["name"], software["version"])


def parse_peptide_infos(pia_peptide_csv: str, out_hdf5: h5py.File) -> None:
    # needs the PIA peptides.csv output file and counts PEPTIDE occurrences
    # peptides are already filtered for FDR and decoys by the PIA export
    with open(pia_peptide_csv) as f:
        text = "\n".join(
            [
                line
                for line in f
                if line.startswith("PEPTIDE")
                or line.startswith("COLS_PEPTIDE")
                or line.startswith('"COLS_PEPTIDE"')
            ]
        )

    if text:
        peptide_df = pd.read_csv(io.StringIO(text), sep=",")
        number_filtered_peptides = peptide_df.shape[0]
    else:
        number_filtered_peptides = 0

    mzhdf5.add_entry_to_hdf5(
        out_hdf5,
        "MS:1003250",
        "nr_peptides",
        "count of identified peptidoforms",
        "The number of peptidoforms that pass the threshold to be considered identified with sufficient confidence.",
        number_filtered_peptides,
        (1,),
        "uint64",
        "UO:0000189",
        "count unit",
    )


def parse_protein_infos(pia_proteins_mztab: str, out_hdf5: h5py.File):
    # read in proteins
    with open(pia_proteins_mztab) as f:
        text = "\n".join([line for line in f if line.startswith("PRH") or line.startswith("PRT")])

    if text:
        protein_df = pd.read_csv(io.StringIO(text), sep="\t")

        # proteins are already FDR and decoy filtered by PIA settings
        number_proteins = protein_df.shape[0]

        # the ambiguity members are the further accessions of the group, separated by commas
        ungrouped_proteins = set(protein_df["accession"])
        for members in protein_df["ambiguity_members"].dropna():
            ungrouped_proteins.update(member.strip() for member in members.split(","))
        number_ungrouped_proteins = len(ungrouped_proteins)
    else:
        number_proteins = 0
        number_ungrouped_proteins = 0

    mzhdf5.add_entry_to_hdf5(
        out_hdf5,
        "MS:1003327",
        "nr_protein_groups",
        "number of identified protein groups",
        "The number of protein groups that pass the threshold to be considered identified with sufficient confidence.",
        number_proteins,
        (1,),
        "uint64",
        "UO:0000189",
        "count unit",
    )

    mzhdf5.add_entry_to_hdf5(
        out_hdf5,
        "MS:4000214",
        "nr_accessions",
        "number of all identified accessions in all ambiguity groups",
        (
            "The number of accessions in identified protein ambiguity groups that have been identified. "
            "This is the number of accessions in the groups, which were counted in 'MS:1002404 ! count of identified proteins', which hence must be greater or equal to this number."
        ),
        number_ungrouped_proteins,
        (1,),
        "uint64",
        "UO:0000189",
        "count unit",
    )


def stable_mean_std(values):
    """Caclulates the mean/std, independent of value order and platform. The used functions should take care of numerical stability issues."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return np.nan, np.nan
    mean = math.fsum(vals) / n
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in vals) / n)
    return mean, std


def calculate_ppm_errors(psms: pd.DataFrame) -> pd.Series:
    """
    The precursor mass errors of the PSMs in ppm. If the search engine matched another isotope than
    the monoisotopic peak, the mass difference of the isotopes is removed.
    """
    mass_diff = (psms["exp_mass_to_charge"] - psms["calc_mass_to_charge"]) * psms["charge"]
    isotope_offset = (mass_diff / ISOTOPE_MASS_DIFFERENCE).round()
    calc_mass = psms["calc_mass_to_charge"] * psms["charge"]
    return (mass_diff - isotope_offset * ISOTOPE_MASS_DIFFERENCE) / calc_mass * 1e6


def parse_psm_infos(psms: pd.DataFrame, out_hdf5: h5py.File, store_all_infos: bool = False):
    """Writes the PSM metrics, given the PSMs as read by `read_pia_psms`."""
    # only PSMs, which passed the filters (e.g. FDR) of the PIA analysis
    target_psms = psms[~psms["decoy"]]
    psm_df = target_psms[target_psms["pass_threshold"]]

    PSM_count = psm_df.shape[0]
    nr_psms = PSM_count if PSM_count != 0 else 1

    charges = psm_df["charge"]
    charge_fractions = [(charges == z).sum() / nr_psms for z in range(1, 6)]
    charge_fractions.append((charges > 5).sum() / nr_psms)

    missed_cleavages = psm_df["missed_cleavages"]
    miss_counts = np.array(
        [(missed_cleavages == n).sum() for n in range(4)] + [(missed_cleavages > 3).sum()],
        dtype=np.float64,
    )

    # no PSMs passing the filters, e.g. empty file -> NaN
    ppm_error = calculate_ppm_errors(psm_df).to_list() if PSM_count > 0 else [np.nan]

    mzhdf5.add_entry_to_hdf5(
        f=out_hdf5,
        qc_acc="MS:1003251",
        qc_short_name="nr_PSMs",
        qc_name="count of identified spectra",
        qc_description="The number of spectra that pass the threshold to be considered identified with sufficient confidence.",
        value=PSM_count,
        value_shape=(1,),
        value_type="uint64",
        unit_accession="UO:0000189",
        unit_name="count unit",
    )

    mzhdf5.add_table_to_hdf5(
        f=out_hdf5,
        qc_acc="MS:4000209",
        qc_short_name="PSM_charge_fractions",
        qc_name="peptide spectrum matches charges fractions",
        qc_description=(
            "The fraction of filtered peptide spectrum matches (PSMs) within the run for each specified charge state. "
            "The fractions [0,1] are given in the 'fraction' column, corresponding charges in the 'charge state' column. "
            "The highest charge state is to be interpreted as that charge state or higher. "
            "The numbers here are recorded after any filtering for PSM level quality (e.g. FDR filtering)."
        ),
        column_names=["MS:1000041 ! charge state", "UO:0000191 ! fraction"],
        column_data=[[1, 2, 3, 4, 5, 6], charge_fractions],
        column_types=["uint16", "float64"],
    )

    miss_fractions = miss_counts / miss_counts.sum() if miss_counts.sum() > 0 else miss_counts
    mzhdf5.add_table_to_hdf5(
        f=out_hdf5,
        qc_acc="MS:4000215",
        qc_short_name="PSM_missed_cleavages_fractions",
        qc_name="missed cleavages fractions",
        qc_description=(
            "The fraction of identified peptides with corresponding number of missed cleavages after user-defined acceptance criteria are applied. "
            "The number of missed cleavages per peptide is given in the 'number of missed cleavages' column, the respective fraction of such peptides identified in the 'fraction' column. "
            "The highest 'missed cleavages' row is to be interpreted as that number of missed cleavages or higher."
        ),
        column_names=[
            "MS:1003044 ! number of missed cleavages",
            "UO:0000191 ! fraction",
        ],
        column_data=[[0, 1, 2, 3, 4], miss_fractions],
        column_types=["uint16", "float64"],
    )

    mzhdf5.add_entry_to_hdf5(
        f=out_hdf5,
        qc_acc="MS:4000206",
        qc_short_name="filtered_psms_ppm_error_quartiles",
        qc_name="precursor ppm deviation distribution",
        qc_description=(
            "The quantiles of the distribution of observed precursor mass accuracies (MS:4000072) [in ppm] of identified MS2 spectra after user-defined acceptance criteria (FDR) are applied. "
            "E.g. one value triplet represents the quartiles Q1, Q2, Q3."
        ),
        value=np.percentile(
            ppm_error, [25, 50, 75]
        ),  # calculate 1st, 2nd and 3rd quartile of ppm deviations
        value_shape=(3,),
        value_type="float64",
        unit_accession="UO:0000169",
        unit_name="parts per million",
    )

    stable_mean, stable_std = stable_mean_std(ppm_error)

    mzhdf5.add_entry_to_hdf5(
        f=out_hdf5,
        qc_acc="MS:4000178",
        qc_short_name="filtered_psms_ppm_error_mean",
        qc_name="precursor ppm deviation mean",
        qc_description=(
            "The mean of the distribution of observed precursor mass accuracies (MS:4000072) [in ppm] of identified MS2 spectra after user-defined acceptance criteria (FDR) are applied."
        ),
        value=stable_mean,
        value_shape=(1,),
        value_type="float64",
        unit_accession="UO:0000169",
        unit_name="parts per million",
    )

    mzhdf5.add_entry_to_hdf5(
        f=out_hdf5,
        qc_acc="MS:4000179",
        qc_short_name="filtered_psms_ppm_error_sigma",
        qc_name="precursor ppm deviation sigma",
        qc_description=(
            "The standard deviation of the distribution of observed precursor mass accuracies (MS:4000072) [in ppm] of identified MS2 spectra after user-defined acceptance criteria (FDR) are applied."
        ),
        value=stable_std,
        value_shape=(1,),
        value_type="float64",
        unit_accession="UO:0000169",
        unit_name="parts per million",
    )

    if store_all_infos and not target_psms.empty:
        column_names = target_psms.columns.tolist()
        psms_data = [target_psms[x].astype("str") for x in column_names]
        column_types = target_psms.dtypes.astype("str").tolist()

        mzhdf5.add_table_to_hdf5(
            f=out_hdf5,
            qc_acc="LOCAL:identified_psms_table",
            qc_short_name="identified_psms_table",
            qc_name="table of all unfiltered identified PSMs",
            qc_description="All identified PSM as reported by PIA",
            column_names=column_names,
            column_data=psms_data,
            column_types=column_types,
        )
