import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from macproqc_helpers.helpers.collect_metrics_from_pia_output import calculate_ppm_errors, collect
from macproqc_helpers.utils.provenance import read_software

RESOURCES = Path(__file__).parent / "data"


def _collect(
    tmp_path,
    psms=RESOURCES / "pia_small-PSMs.mzid",
    proteins=RESOURCES / "pia_small-proteins.mzTab",
    peptides=RESOURCES / "pia_empty-peptides.csv",
    store_all_infos=False,
):
    """Collect the metrics of the given PIA files and return the path of the created HDF5."""
    out_hdf5 = tmp_path / "out.hdf5"
    collect(
        argparse.Namespace(
            pia_peptides=str(peptides),
            pia_proteins=str(proteins),
            pia_PSMs=str(psms),
            out_hdf5=str(out_hdf5),
            store_all_infos=store_all_infos,
        )
    )
    return out_hdf5


@pytest.mark.parametrize("store_all_infos", [False, True])
@pytest.mark.parametrize("completely_empty", [False, True])
def test_pia_files_without_identifications(tmp_path, store_all_infos, completely_empty):
    """PIA output files without any identification (only headers), and completely empty files (used
    for runs without PIA results) give 0 identifications instead of raising."""
    files = {
        "psms": RESOURCES / "pia_empty-PSMs.mzid",
        "proteins": RESOURCES / "pia_empty-proteins.mzTab",
        "peptides": RESOURCES / "pia_empty-peptides.csv",
    }
    if completely_empty:
        files = {name: tmp_path / path.name for name, path in files.items()}
        for path in files.values():
            path.touch()

    with h5py.File(_collect(tmp_path, **files, store_all_infos=store_all_infos), "r") as f:
        assert f["MS:1003250 ! nr_peptides"][0] == 0
        assert f["MS:1003251 ! nr_PSMs"][0] == 0
        assert f["MS:1003327 ! nr_protein_groups"][0] == 0
        assert f["MS:4000214 ! nr_accessions"][0] == 0
        assert np.all(f["MS:4000209 ! PSM_charge_fractions/UO:0000191 ! fraction"][()] == 0)
        assert np.all(
            f["MS:4000215 ! PSM_missed_cleavages_fractions/UO:0000191 ! fraction"][()] == 0
        )
        assert np.all(np.isnan(f["MS:4000206 ! filtered_psms_ppm_error_quartiles"][()]))
        assert np.isnan(f["MS:4000178 ! filtered_psms_ppm_error_mean"][0])
        assert np.isnan(f["MS:4000179 ! filtered_psms_ppm_error_sigma"][0])


def test_psm_metrics(tmp_path):
    with h5py.File(_collect(tmp_path), "r") as f:
        assert f["MS:1003251 ! nr_PSMs"][0] == 7
        np.testing.assert_allclose(
            f["MS:4000209 ! PSM_charge_fractions/UO:0000191 ! fraction"][()],
            [0, 4 / 7, 3 / 7, 0, 0, 0],
        )
        np.testing.assert_allclose(
            f["MS:4000215 ! PSM_missed_cleavages_fractions/UO:0000191 ! fraction"][()],
            [3 / 7, 3 / 7, 1 / 7, 0, 0],
        )


def test_only_valid_psms_are_counted(tmp_path):
    """Decoys and PSMs not passing the filters of PIA are not counted."""
    text = (RESOURCES / "pia_small-PSMs.mzid").read_text("utf-8")
    text = text.replace('passThreshold="true"', 'passThreshold="false"', 2)
    text = text.replace('isDecoy="false"', 'isDecoy="true"')
    mzid = tmp_path / "psms.mzid"

    mzid.write_text(text, encoding="utf-8")
    with h5py.File(_collect(tmp_path, psms=mzid), "r") as f:
        assert f["MS:1003251 ! nr_PSMs"][0] == 0

    mzid.write_text(text.replace('isDecoy="true"', 'isDecoy="false"'), encoding="utf-8")
    with h5py.File(_collect(tmp_path, psms=mzid), "r") as f:
        assert f["MS:1003251 ! nr_PSMs"][0] == 5


def test_ppm_errors():
    """The errors are independent of the charge and of the matched isotope."""
    cases = pd.DataFrame(
        [
            (charge, isotope, ppm)
            for charge in (1, 2, 3, 4, 5)
            for isotope in (-1, 0, 1, 2, 3)
            for ppm in (-12.5, -1.0, 0.0, 4.0, 20.0)
        ],
        columns=["charge", "isotope", "ppm"],
    )
    calc_mass = 2000.0
    exp_mass = calc_mass * (1 + cases["ppm"] * 1e-6) + cases["isotope"] * 1.00335483
    psms = pd.DataFrame(
        {
            "charge": cases["charge"],
            # the mass of the charge carriers cancels out, so it is not needed here
            "exp_mass_to_charge": exp_mass / cases["charge"],
            "calc_mass_to_charge": calc_mass / cases["charge"],
        }
    )

    np.testing.assert_allclose(calculate_ppm_errors(psms), cases["ppm"], atol=1e-6)


def test_accessions_of_protein_groups(tmp_path):
    """All accessions of the groups are counted: the 4 groups have 0, 0, 1 and 3 further members."""
    with h5py.File(_collect(tmp_path), "r") as f:
        assert f["MS:1003327 ! nr_protein_groups"][0] == 4
        assert f["MS:4000214 ! nr_accessions"][0] == 8


def test_store_all_infos(tmp_path):
    with h5py.File(_collect(tmp_path, store_all_infos=True), "r") as f:
        table = f["LOCAL:identified_psms_table ! identified_psms_table"]
        assert len(table["sequence"]) == 7
        assert b"YDLTVPFAR" in table["sequence"][()]


def test_identification_software_is_stored(tmp_path):
    """The search engine and PIA (with versions) of the PSM mzid are stored as provenance."""
    with h5py.File(_collect(tmp_path), "r") as f:
        assert read_software(f) == [
            {"accession": "MS:1002251", "name": "Comet", "version": "2026.01 rev. 1 (e4f767c)"},
            {"accession": "MS:1002387", "name": "PIA", "version": "1.5.9"},
        ]
