import re
from pathlib import Path

import pytest

from macproqc_helpers.utils.mzid import PSM_COLUMNS, read_pia_psms

RESOURCES = Path(__file__).parent / "data"
SMALL_MZID = RESOURCES / "pia_small-PSMs.mzid"
EMPTY_MZID = RESOURCES / "pia_empty-PSMs.mzid"

SOFTWARE = [
    {"accession": "MS:1002387", "name": "PIA", "version": "1.5.9"},
    {"accession": "MS:1002251", "name": "Comet", "version": "2026.01 rev. 1 (e4f767c)"},
]


def _read_modified(tmp_path, pattern, replacement, count=0):
    """Read the small mzid after replacing the pattern in its text."""
    text, replaced = re.subn(pattern, replacement, SMALL_MZID.read_text("utf-8"), count=count)
    assert replaced > 0
    path = tmp_path / "modified.mzid"
    path.write_text(text, encoding="utf-8")
    return read_pia_psms(str(path))[0]


def test_read_psms():
    psms, software = read_pia_psms(str(SMALL_MZID))

    assert software == SOFTWARE
    assert psms.dtypes.astype(str).to_dict() == PSM_COLUMNS

    columns = ["sequence", "modifications", "accessions", "charge", "missed_cleavages"]
    assert psms.set_index("spectrum_id")[columns].T.to_dict("list") == {
        "108": ["TKENVVQSVTSVAEK", "", "O76070ups", 3, 1],
        "141": ["KQGGLGPMNIPLVSDPKR", "8-UNIMOD:35", "Q06830ups", 3, 2],
        "186": ["NGSDCPDKFCLFQSETK", "", "P02788ups", 3, 1],
        "212": ["YDLTVPFAR", "", "P07263,P12081ups", 2, 0],
        "217": ["MSPILGYWK", "1-UNIMOD:35", "P63165ups", 2, 0],
        "262": ["LLVVYPWTQR", "", "P68871ups", 2, 0],
        "289": ["RALAGTVLVHK", "", "P54838", 2, 1],
    }

    psm = psms.set_index("spectrum_id").loc["108"]
    assert psm["exp_mass_to_charge"] == 540.2933
    assert psm["calc_mass_to_charge"] == 540.293065
    assert psm["retention_time"] == 28.6975
    assert psm["comet_expectation_value"] == 1.13e-6
    assert psm["psm_level_fdrscore"] == 8.123652048885695e-8
    assert psms["pass_threshold"].all()
    assert not psms["decoy"].any()


def test_item_ids_are_not_used(tmp_path):
    """PIA writes the same id for several PSMs, these must all be kept."""
    psms = _read_modified(tmp_path, r'(<SpectrumIdentificationItem .*) id="[^"]*"', r'\1 id="same"')
    assert len(psms) == 7


def test_pass_threshold(tmp_path):
    psms = _read_modified(tmp_path, 'passThreshold="true"', 'passThreshold="false"', count=2)
    assert psms["pass_threshold"].sum() == 5


@pytest.mark.parametrize(
    "decoy_accessions, nr_decoys",
    [("P68871ups", 1), ("P07263", 0), ("P07263|P12081ups", 1)],
    ids=["only_decoy", "target_and_decoy", "two_decoys"],
)
def test_decoys(tmp_path, decoy_accessions, nr_decoys):
    """A PSM is only a decoy, if it does not match any target protein."""
    psms = _read_modified(
        tmp_path,
        rf'(<PeptideEvidence dBSequence_ref="DBSeq_(?:{decoy_accessions})".*)isDecoy="false"',
        r'\1isDecoy="true"',
    )
    assert psms["decoy"].sum() == nr_decoys


def test_last_fdr_score_is_used(tmp_path):
    """With a pre-filtering, the old score is given before the actual one."""
    psms = _read_modified(
        tmp_path,
        r'(<cvParam [^>]*accession="MS:1002355"[^>]*value=")([^"]*)("[^>]*/>)',
        r"\g<1>0.04\g<3>\g<0>",
    )
    assert psms.set_index("spectrum_id").loc["108", "psm_level_fdrscore"] == 8.123652048885695e-8


def test_missed_cleavages_without_rule(tmp_path):
    psms = _read_modified(tmp_path, r"<SiteRegexp>.*</SiteRegexp>", "")
    assert (psms["missed_cleavages"] == -1).all()


def test_without_psms():
    psms, software = read_pia_psms(str(EMPTY_MZID))
    assert len(psms) == 0
    assert psms.dtypes.astype(str).to_dict() == PSM_COLUMNS
    assert software == SOFTWARE


def test_empty_file(tmp_path):
    """A completely empty file is used for runs without any identification."""
    path = tmp_path / "empty.mzid"
    path.touch()

    psms, software = read_pia_psms(str(path))
    assert len(psms) == 0
    assert psms.dtypes.astype(str).to_dict() == PSM_COLUMNS
    assert software == []
