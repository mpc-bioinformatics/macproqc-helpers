import argparse
import math
from collections import defaultdict
from typing import Dict, List

import h5py
import pyopenms

import macproqc_helpers.utils.hdf5 as mzhdf5


def argparse_setup(subparsers: argparse._SubParsersAction):
    parser = subparsers.add_parser(
        "collect-metrics-from-featurexml",
        description="Collect quality metrics from a FeatureXML file and write them into an HDF5 file. The FeatureXML should have already annotated identifications, unless -skip_ident_metrics is set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-featurexml", help="FeatureXML (with already annotated identifications)")
    parser.add_argument("-out_hdf5", help="The HDF5 containing the extracted metrics")
    parser.add_argument(
        "-report_up_to_charge",
        type=int,
        default=5,
        help="Upper limit of range to be reported in a csv table for the charge",
    )
    parser.add_argument(
        "-skip_ident_metrics",
        action="store_true",
        help="Do not write the metrics of the identified features, e.g. if no identification was performed",
    )

    parser.set_defaults(func=collect_metrics_from_featurexml)


def _charge_fractions(charge_counts: Dict[int, int], report_up_to_charge: int) -> List[float]:
    """
    The fractions of the features with the charge states 1 to `report_up_to_charge`, followed by
    the fraction of all higher charge states. All fractions are NaN without any features.
    """
    num_features = sum(charge_counts.values())
    counts = [charge_counts.get(z, 0) for z in range(1, report_up_to_charge + 1)]
    counts.append(sum(n for z, n in charge_counts.items() if z > report_up_to_charge))
    return [n / num_features if num_features else math.nan for n in counts]


def collect_metrics_from_featurexml(args: argparse.Namespace) -> None:

    # Count features
    features = pyopenms.FeatureMap()
    pyopenms.FeatureXMLFile().load(args.featurexml, features)

    total_num_features = 0
    num_features_charge = defaultdict(lambda: 0)
    total_num_ident_features = 0
    num_ident_features_charge = defaultdict(lambda: 0)  # Identified by charge state
    for f in features:
        # Get data to be able to count
        charge = f.getCharge()
        idents_of_f = f.getPeptideIdentifications()
        is_identified = len(idents_of_f) > 0

        # Count accordingly
        # Count features with charge
        total_num_features += 1
        num_features_charge[charge] += 1

        # Count identified, if any
        if is_identified:
            total_num_ident_features += 1
            num_ident_features_charge[charge] += 1

    with h5py.File(args.out_hdf5, "w") as out_h5:
        mzhdf5.add_entry_to_hdf5(
            f=out_h5,
            qc_acc="MS:4000102",
            qc_short_name="nr_features",
            qc_name="number of detected quantification data points",
            qc_description=(
                "The number of data points detected for quantification purposes within the run. "
                "These data points may be for example XIC profiles, isotopic pattern areas, or reporter ions (see MS:1001805). "
                "The used type should be noted in the metadata or analysis methods section of the recording file for the respective run."
            ),
            value=total_num_features,
            value_shape=(1,),
            value_type="uint64",
            unit_accession="UO:0000189",
            unit_name="count unit",
        )

        report_up_to_charge = args.report_up_to_charge

        mzhdf5.add_table_to_hdf5(
            f=out_h5,
            qc_acc="MS:4000207",
            qc_short_name="features_charges",
            qc_name="detected quantification data points charges fractions",
            qc_description=(
                "The fraction of all data points detected for quantification purposes within the run for each specified charge state. "
                "The fractions [0,1] are given in the 'fraction' column, corresponding charges in the 'charge state' column. "
                "The highest charge state is to be interpreted as that charge state or higher."
            ),
            column_names=["MS:1000041 ! charge state", "UO:0000191 ! fraction"],
            column_data=[
                [int(i) for i in range(1, int(report_up_to_charge) + 2)],
                _charge_fractions(num_features_charge, report_up_to_charge),
            ],
            column_types=["uint64", "float64"],
        )

        if not args.skip_ident_metrics:
            mzhdf5.add_entry_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000103",
                qc_short_name="nr_ident_features",
                qc_name="number of identified quantification data points",
                qc_description=(
                    "The number of identified data points for quantification purposes within the run after user defined acceptance criteria are applied. "
                    "These data points may be for example XIC profiles, isotopic pattern areas, or reporter ions (see MS:1001805). "
                    "The used type should be noted in the metadata or analysis methods section of the recording file for the respective run. "
                    "In case of multiple acceptance criteria (FDR) available in proteomics, PSM-level FDR should be used for better comparability."
                ),
                value=total_num_ident_features,
                value_shape=(1,),
                value_type="uint64",
                unit_accession="UO:0000189",
                unit_name="count unit",
            )

            mzhdf5.add_table_to_hdf5(
                f=out_h5,
                qc_acc="MS:4000208",
                qc_short_name="ident_features_charge",
                qc_name="identified quantification data points charges fractions",
                qc_description=(
                    "The fraction of all data points detected and identified for quantification purposes within the run for each specified charge state. "
                    "The fractions [0,1] are given in the 'fraction' column, corresponding charges in the 'charge state' column. "
                    "The highest charge state is to be interpreted as that charge state or higher."
                ),
                column_names=["MS:1000041 ! charge state", "UO:0000191 ! fraction"],
                column_data=[
                    [int(i) for i in range(1, int(report_up_to_charge) + 2)],
                    _charge_fractions(num_ident_features_charge, report_up_to_charge),
                ],
                column_types=["uint64", "float64"],
            )
