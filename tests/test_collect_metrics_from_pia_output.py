import argparse
from pathlib import Path

import h5py
import numpy as np
import pytest

from macproqc_helpers.helpers.collect_metrics_from_pia_output import collect
from macproqc_helpers.utils.provenance import read_software

RESOURCES = Path(__file__).parent / "data"


@pytest.mark.parametrize("store_all_infos", [False, True])
def test_header_only_pia_files_give_zero_identifications(tmp_path, store_all_infos):
    """PIA output files which only contain headers (no identifications) must be
    handled like empty files instead of raising."""
    out_hdf5 = tmp_path / "out.hdf5"
    args = argparse.Namespace(
        pia_peptides=str(RESOURCES / "pia_empty-peptides.csv"),
        pia_proteins=str(RESOURCES / "pia_empty-proteins.mzTab"),
        pia_PSMs=str(RESOURCES / "pia_empty-PSMs.mzTab"),
        out_hdf5=str(out_hdf5),
        store_all_infos=store_all_infos,
    )

    collect(args)

    with h5py.File(out_hdf5, "r") as f:
        assert f["MS:1003250 ! nr_peptides"][0] == 0
        assert f["MS:1003251 ! nr_PSMs"][0] == 0
        assert f["MS:1003327 ! nr_protein_groups"][0] == 0
        assert f["MS:4000214 ! nr_accessions"][0] == 0
        assert np.all(np.isnan(f["MS:4000206 ! filtered_psms_ppm_error_quartiles"][()]))
        assert np.isnan(f["MS:4000178 ! filtered_psms_ppm_error_mean"][0])
        assert np.isnan(f["MS:4000179 ! filtered_psms_ppm_error_sigma"][0])


def test_identification_software_is_stored(tmp_path):
    """The search engine and PIA (with versions) of the PSM mzTab are stored as provenance."""
    out_hdf5 = tmp_path / "out.hdf5"
    args = argparse.Namespace(
        pia_peptides=str(RESOURCES / "pia_empty-peptides.csv"),
        pia_proteins=str(RESOURCES / "pia_empty-proteins.mzTab"),
        pia_PSMs=str(RESOURCES / "pia_empty-PSMs.mzTab"),
        out_hdf5=str(out_hdf5),
        store_all_infos=False,
    )

    collect(args)

    with h5py.File(out_hdf5, "r") as f:
        assert read_software(f) == [
            {"accession": "MS:1002251", "name": "Comet", "version": "2026.01 rev. 1 (e4f767c)"},
            {"accession": "MS:1002387", "name": "PIA", "version": "1.5.9"},
        ]
