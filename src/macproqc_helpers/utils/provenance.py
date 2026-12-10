"""
Provenance information (the software used) stored as root attributes of the HDF5 files.

Every software that produced data of a metric is stored as root attribute
"software:<name>", with a JSON string {"accession", "name", "version"} (the accession is the
PSI-MS term of the software, or MS:1000799 "custom unreleased software tool"). These
attributes are kept by `combine-hdf5` and written into the mzQC metadata by `hdf5-to-mzqc`.
"""

import json
import os
from importlib.metadata import PackageNotFoundError, version
from typing import Dict, List

import h5py

SOFTWARE_ATTR_PREFIX = "software:"
CUSTOM_SOFTWARE_ACCESSION = "MS:1000799"  # custom unreleased software tool


def helpers_version() -> str:
    """The version of macproqc-helpers, with the git commit SHA baked into the Docker image."""
    try:
        package_version = version("macproqc_helpers")
    except PackageNotFoundError:
        package_version = "unknown"
    git_sha = os.environ.get("MACPROQC_GIT_SHA", "unknown")
    return f"{package_version} (commit {git_sha})"


def helpers_software() -> Dict[str, str]:
    """macproqc-helpers itself as software entry (it has no own PSI-MS term)."""
    return {
        "accession": CUSTOM_SOFTWARE_ACCESSION,
        "name": "macproqc-helpers",
        "version": helpers_version(),
    }


def add_software(f: h5py.File, accession: str, name: str, version: str) -> None:
    """Store a software as root attribute "software:<name>" of the HDF5 file."""
    f.attrs[f"{SOFTWARE_ATTR_PREFIX}{name}"] = json.dumps(
        {"accession": accession or CUSTOM_SOFTWARE_ACCESSION, "name": name, "version": version}
    )


def read_software(f: h5py.File) -> List[Dict[str, str]]:
    """All software entries stored as root attributes of the HDF5 file (sorted by name)."""
    software = []
    for key in sorted(f.attrs.keys()):
        if key.startswith(SOFTWARE_ATTR_PREFIX):
            software.append(json.loads(f.attrs[key]))
    return software
