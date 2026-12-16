import argparse

import h5py
import numpy as np
import pyopenms
import pytest

from macproqc_helpers.helpers.collect_metrics_from_featurexml import (
    collect_metrics_from_featurexml,
)

REPORT_UP_TO_CHARGE = 3

# (charge, is identified) of each feature
FEATURES_WITH_IDS = [(1, False), (2, True), (2, True), (2, False), (3, True), (4, False), (5, True)]
FEATURES_WITHOUT_IDS = [(charge, False) for charge, _ in FEATURES_WITH_IDS]


def _write_featurexml(path, features):
    feature_map = pyopenms.FeatureMap()
    for i, (charge, is_identified) in enumerate(features):
        feature = pyopenms.Feature()
        feature.setUniqueId(i + 1)
        feature.setCharge(charge)
        feature.setRT(100.0 + i)
        feature.setMZ(500.0 + i)
        if is_identified:
            hit = pyopenms.PeptideHit()
            hit.setSequence(pyopenms.AASequence.fromString("PEPTIDEK"))
            hit.setCharge(charge)
            identification = pyopenms.PeptideIdentification()
            identification.setIdentifier("search")
            identification.setHits([hit])
            identifications = pyopenms.PeptideIdentificationList()
            identifications.push_back(identification)
            feature.setPeptideIdentifications(identifications)
        feature_map.push_back(feature)

    protein_identification = pyopenms.ProteinIdentification()
    protein_identification.setIdentifier("search")
    feature_map.setProteinIdentifications([protein_identification])
    pyopenms.FeatureXMLFile().store(str(path), feature_map)


@pytest.mark.parametrize(
    "features, nr_features, nr_ident_features, fractions, ident_fractions",
    [
        (FEATURES_WITH_IDS, 7, 4, [1 / 7, 3 / 7, 1 / 7, 2 / 7], [0, 2 / 4, 1 / 4, 1 / 4]),
        (FEATURES_WITHOUT_IDS, 7, 0, [1 / 7, 3 / 7, 1 / 7, 2 / 7], [np.nan] * 4),
        ([], 0, 0, [np.nan] * 4, [np.nan] * 4),
    ],
    ids=["with_ids", "without_ids", "without_features"],
)
def test_feature_metrics(
    tmp_path, monkeypatch, features, nr_features, nr_ident_features, fractions, ident_fractions
):
    """The fractions are NaN, if there are no (identified) features."""
    monkeypatch.chdir(tmp_path)
    _write_featurexml("run.featureXML", features)

    collect_metrics_from_featurexml(
        argparse.Namespace(
            featurexml="run.featureXML",
            out_hdf5="out.hdf5",
            report_up_to_charge=REPORT_UP_TO_CHARGE,
            skip_ident_metrics=False,
        )
    )

    with h5py.File("out.hdf5", "r") as f:
        assert f["MS:4000102 ! nr_features"][0] == nr_features
        assert f["MS:4000103 ! nr_ident_features"][0] == nr_ident_features
        for key, expected in (
            ("MS:4000207 ! features_charges", fractions),
            ("MS:4000208 ! ident_features_charge", ident_fractions),
        ):
            assert f[key]["MS:1000041 ! charge state"][()].tolist() == [1, 2, 3, 4]
            np.testing.assert_allclose(f[key]["UO:0000191 ! fraction"][()], expected)

    # nothing else is written into the working directory
    assert {p.name for p in tmp_path.iterdir()} == {"run.featureXML", "out.hdf5"}


def test_skip_ident_metrics(tmp_path):
    """Without an identification, the metrics of the identified features are not written."""
    featurexml = tmp_path / "run.featureXML"
    out_hdf5 = tmp_path / "out.hdf5"
    _write_featurexml(featurexml, FEATURES_WITHOUT_IDS)

    collect_metrics_from_featurexml(
        argparse.Namespace(
            featurexml=str(featurexml),
            out_hdf5=str(out_hdf5),
            report_up_to_charge=REPORT_UP_TO_CHARGE,
            skip_ident_metrics=True,
        )
    )

    with h5py.File(out_hdf5, "r") as f:
        assert set(f.keys()) == {"MS:4000102 ! nr_features", "MS:4000207 ! features_charges"}
        assert f["MS:4000102 ! nr_features"][0] == 7
