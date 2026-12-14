"""
Metric registry for `visualization.py`: type detection (single/array/dataframe)
plus an editable, persisted config (`pca_raw` / `pca_all` / `in_summary_table`
flags per metric) controlling which metrics feed the PCA plots and the
summary table. See the `visualization` module docstring for the overall
architecture.

Metrics are identified by their accession (the part of the HDF5 key before
"!"), which is the same in the files of all producers, e.g. "MS:4000059" for
"MS:4000059 ! nr_MS1" (DDA metrics extraction) and "MS:4000059 !
number_of_MS1_spectra" (mzqc-to-hdf5, DIA). Tables and plots name a metric by
the `qc_short_name` attribute of the HDF5 entry.
"""

import json
import logging
import os
from typing import Dict, List, Optional

import h5py

logger = logging.getLogger(__name__)

HDF5_ACCESSION_SEPARATOR = "!"

# Metric "type" values used in the metric registry
TYPE_SINGLE = "single"
TYPE_ARRAY = "array"
TYPE_DATAFRAME = "dataframe"

# Metrics whose per-file column set is not fixed/enumerable (it differs by
# instrument vendor, e.g. Thermo vs. Bruker headers). Tracked as opaque
# registry entries - the actual columns are discovered dynamically from the
# data every run (see `plot_additional_headers`), not enumerated here. These
# are the accessions of the 'Extracted_Headers'/'Extracted_Log_Headers' keys.
DYNAMIC_COLUMN_METRICS = {"THERMO", "BRUKER", "THERMO_LOG"}

# Metrics of DIA data (mzqc-to-hdf5 of the DIAuditor output) without a
# counterpart in the DDA metrics; all of them are ID free metrics.
DIA_METRICS = [
    "MS:4000067",  # MS_run_duration
    "MS:4000069",  # m_z_acquisition_range
    "MS:4000190",  # MS1_TIC_quantile_RT
    "MS:4000191",  # MS2_TIC_quantile_RT
    "MS:4000192",  # MS1_median_cycle_time
    "MS:4000193",  # DIA_isolation_window_median_cycle_time
    "MS:4000194",  # DIA_isolation_window_count_4000194
    "MS:4000195",  # DIA_isolation_window_m_z_widths
    "MS:4000196",  # DIA_isolation_window_count_4000196
    "MS:4000197",  # DIA_isolation_window_half_TIC_RT
    "MS:4000198",  # DIA_isolation_window_TIC
    "MS:4000199",  # DIA_isolation_window_peak_count
]

# Default metric order/columns for 00_table_summary.csv (by accession, with
# the short name of the DDA metrics extraction). Only used to seed the
# `in_summary_table` flag for metrics the very first time they are seen in a
# brand-new (or not-yet-edited) metric registry file.
DEFAULT_SUMMARY_TABLE_METRICS = [
    "filename",
    "LOCAL:startTime",  # startTime
    "MS:4000070",  # RT_range
    "MS:4000059",  # nr_MS1
    "MS:4000060",  # nr_MS2
    "MS:4000029",  # accumulated_MS1_TIC
    "MS:4000030",  # accumulated_MS2_TIC
    "MS:4000202",  # base_peak_intensity_max
    "MS:4000204",  # total_ion_current_max
    "MS:4000203",  # base_peak_intensity_maxima_per_time_range
    "MS:4000205",  # total_ion_current_maxima_per_time_ranges
    "MS:4000063",  # MS2_prec_charge_fraction
    "MS:4000184",  # RT_MS1_quantiles
    "MS:4000185",  # RT_MS2_quantiles
    "MS:4000183",  # RT_TIC_quantiles
    "MS:4000065",  # MS1_freq_max
    "MS:4000066",  # MS2_freq_max
    "MS:4000061",  # MS1_density_quantiles
    "MS:4000062",  # MS2_density_quantiles
    "MS:4000186",  # MS1_TIC_change_quantiles
    "MS:4000187",  # MS1_TIC_quantiles
    "MS:1003251",  # nr_PSMs
    "MS:1003250",  # nr_peptides
    "MS:1003327",  # nr_protein_groups
    "MS:4000214",  # nr_accessions
    "MS:4000209",  # PSM_charge_fractions
    "MS:4000215",  # PSM_missed_cleavages_fractions
    "MS:4000102",  # nr_features
    "MS:4000103",  # nr_ident_features
    "MS:4000207",  # features_charges
    "MS:4000208",  # ident_features_charge
    "MS:4000213",  # spike_in_metrics
] + DIA_METRICS

# Default metrics used for the PCA on raw (pre-identification) data. Only
# used to seed the `pca_raw` flag for newly-discovered metrics.
DEFAULT_PCA_RAW_METRICS = [
    "MS:4000070",  # RT_range
    "MS:4000059",  # nr_MS1
    "MS:4000060",  # nr_MS2
    "MS:4000029",  # accumulated_MS1_TIC
    "MS:4000030",  # accumulated_MS2_TIC
    "MS:4000202",  # base_peak_intensity_max
    "MS:4000204",  # total_ion_current_max
    "MS:4000063",  # MS2_prec_charge_fraction
    "MS:4000184",  # RT_MS1_quantiles
    "MS:4000185",  # RT_MS2_quantiles
    "MS:4000183",  # RT_TIC_quantiles
    "MS:4000065",  # MS1_freq_max
    "MS:4000066",  # MS2_freq_max
    "MS:4000061",  # MS1_density_quantiles
    "MS:4000062",  # MS2_density_quantiles
    "MS:4000186",  # MS1_TIC_change_quantiles
    "MS:4000187",  # MS1_TIC_quantiles
] + DIA_METRICS

# Additional metrics used for the PCA on all (post-identification) data (on
# top of DEFAULT_PCA_RAW_METRICS). Only used to seed the `pca_all` flag for
# newly-discovered metrics.
DEFAULT_PCA_ALL_EXTRA_METRICS = [
    "MS:1003251",  # nr_PSMs
    "MS:1003250",  # nr_peptides
    "MS:1003327",  # nr_protein_groups
    "MS:4000214",  # nr_accessions
    "MS:4000209",  # PSM_charge_fractions
    "MS:4000215",  # PSM_missed_cleavages_fractions
    "MS:4000102",  # nr_features
    "MS:4000103",  # nr_ident_features
    "MS:4000207",  # features_charges
    "MS:4000208",  # ident_features_charge
]

# Units of time (UO), in seconds
_SECONDS_PER_TIME_UNIT = {
    "UO:0000028": 0.001,  # millisecond
    "UO:0000010": 1.0,  # second
    "UO:0000031": 60.0,  # minute
    "UO:0000032": 3600.0,  # hour
}

# The units of time for the output (-RT_unit), in seconds
RT_UNITS = {"ms": 0.001, "sec": 1.0, "min": 60.0, "h": 3600.0}


def _short_name(full_key: str) -> str:
    """Extract the short metric name from a full HDF5 key like 'ACC ! short_name'."""
    return full_key.split(HDF5_ACCESSION_SEPARATOR)[-1].strip()


def _accession(full_key: str) -> str:
    """Extract the accession from a full HDF5 key like 'ACC ! short_name' (the
    whole key, if it has no separator)."""
    return full_key.split(HDF5_ACCESSION_SEPARATOR)[0].strip()


def _attr_str(attrs: h5py.AttributeManager, name: str) -> str:
    """A string attribute (empty string if missing or not a string)."""
    value = attrs.get(name)
    if isinstance(value, bytes):
        return value.decode("utf8", errors="replace")
    return value if isinstance(value, str) else ""


def build_metric_registry(hdf5_paths: List[str]) -> Dict[str, dict]:
    """
    Scan all hdf5 files (metadata only - no data is read) and determine, for
    every metric key, whether it is a single value, an array or a dataframe
    (HDF5 group).

    A metric is classified as "array" if it has length != 1 (including 0) in
    ANY of the provided files, and "single" only if it consistently has
    length 1 in every file that contains it. Groups are always "dataframe".
    This avoids misclassifying a metric as "single" just because one
    specific file happens to only have a single entry (e.g. a raw file with
    only one PSM), or because it happens to be empty in every file (e.g. an
    error-quartile array for a file with 0 relevant PSMs).

    Returns
    -------
    Dict[str, dict]
        Mapping of metric accession -> {"type", "example_full_key",
        "dynamic_columns", "qc_short_name", "unit_accession"} (short name and
        unit as given in the first file containing the metric; the unit is
        informational only, time values are converted by the unit of each
        file when read, see `visualization_io`). Only metrics
        actually present in at least one of `hdf5_paths` are included.
        PCA/summary-table flags are not set here, see `seed_default_flags`.
    """
    non_single: Dict[str, bool] = {}
    example_full_key: Dict[str, str] = {}
    is_group: Dict[str, bool] = {}
    short_names: Dict[str, str] = {}
    units: Dict[str, str] = {}

    for path in hdf5_paths:
        with h5py.File(path, "r") as hdf:
            # the first key of each accession in this file (the one read, see `visualization_io`)
            first_key: Dict[str, str] = {}
            for key in hdf.keys():
                accession = _accession(key)
                if accession in first_key:
                    # should not happen (e.g. the same metric from two producers in one file)
                    logger.warning(
                        "Metric '%s' is contained more than once in file '%s' ('%s' and '%s'); "
                        "only '%s' is used.",
                        accession,
                        os.path.basename(path),
                        first_key[accession],
                        key,
                        first_key[accession],
                    )
                else:
                    first_key[accession] = key
                item = hdf[key]
                if accession not in example_full_key:
                    example_full_key[accession] = key
                    short_names[accession] = _attr_str(item.attrs, "qc_short_name") or (
                        _short_name(key)
                    )
                    units[accession] = _attr_str(item.attrs, "unit_accession")
                if isinstance(item, h5py.Group):
                    is_group[accession] = True
                elif isinstance(item, h5py.Dataset):
                    is_group.setdefault(accession, False)
                    length = item.shape[0] if len(item.shape) > 0 else 1
                    if length != 1:
                        non_single[accession] = True

    registry: Dict[str, dict] = {}
    for accession in sorted(example_full_key.keys()):
        if is_group.get(accession, False):
            metric_type = TYPE_DATAFRAME
        elif non_single.get(accession, False):
            metric_type = TYPE_ARRAY
        else:
            metric_type = TYPE_SINGLE
        registry[accession] = {
            "type": metric_type,
            "example_full_key": example_full_key[accession],
            "dynamic_columns": accession in DYNAMIC_COLUMN_METRICS,
            "qc_short_name": short_names[accession],
            "unit_accession": units[accession],
        }
    return registry


def merge_metric_registry(fresh: Dict[str, dict], existing: Dict[str, dict]) -> Dict[str, dict]:
    """
    Combine freshly-scanned type info (`fresh`, current batch of hdf5 files)
    with previously saved user flags (`existing`, loaded from the registry
    file). Only contains keys present in `fresh` (i.e. relevant to the
    current batch of files) - `type`/`example_full_key`/`dynamic_columns`
    are always taken from `fresh` (data-derived facts), while `pca_raw` /
    `pca_all` / `in_summary_table` are carried over from `existing` when
    present there, so user edits stick across runs.
    """
    merged: Dict[str, dict] = {}
    for short, entry in fresh.items():
        merged_entry = dict(entry)
        if short in existing:
            for flag in ("pca_raw", "pca_all", "in_summary_table"):
                if flag in existing[short]:
                    merged_entry[flag] = existing[short][flag]
        merged[short] = merged_entry
    return merged


def seed_default_flags(registry: Dict[str, dict]) -> Dict[str, dict]:
    """Fill in `pca_raw` / `pca_all` / `in_summary_table` for any entry that
    doesn't already have them (i.e. metrics seen for the very first time),
    mirroring today's hard-coded default metric lists so behavior is
    unchanged out of the box. Modifies `registry` in place and returns it."""
    pca_all_metrics = set(DEFAULT_PCA_RAW_METRICS) | set(DEFAULT_PCA_ALL_EXTRA_METRICS)
    for short, entry in registry.items():
        entry.setdefault("pca_raw", short in DEFAULT_PCA_RAW_METRICS)
        entry.setdefault("pca_all", short in pca_all_metrics)
        entry.setdefault("in_summary_table", short in DEFAULT_SUMMARY_TABLE_METRICS)
    return registry


def load_metric_registry(path: str) -> Dict[str, dict]:
    with open(path) as f:
        return json.load(f)


def save_metric_registry(registry: Dict[str, dict], path: str) -> None:
    with open(path, "w") as f:
        json.dump(registry, f, indent=2, sort_keys=True)


def get_or_update_metric_registry(hdf5_paths: List[str], registry_path: str) -> Dict[str, dict]:
    """
    Build the metric registry for the current run, merging in any existing
    registry file (preserving user-edited pca_raw/pca_all/in_summary_table
    flags for metrics still relevant to this batch of files) and persisting
    the (possibly extended) result back to disk. Metrics only known from a
    previous, differently-instrumented run are kept in the persisted file
    for future reference, but are not part of the registry used during this
    run (they are irrelevant to the current hdf5 files anyway).
    """
    fresh = build_metric_registry(hdf5_paths)
    fresh.setdefault(
        "filename",
        {
            "type": TYPE_SINGLE,
            "example_full_key": "",
            "dynamic_columns": False,
            "qc_short_name": "filename",
            "unit_accession": "",
        },
    )

    existing: Dict[str, dict] = {}
    if os.path.isfile(registry_path):
        try:
            existing = load_metric_registry(registry_path)
        except (OSError, ValueError) as exc:
            logger.warning(
                "Could not read metric registry file '%s' (%s); regenerating it.",
                registry_path,
                exc,
            )

    active = merge_metric_registry(fresh, existing)
    seed_default_flags(active)

    persisted = dict(existing)
    persisted.update(active)

    try:
        save_metric_registry(persisted, registry_path)
    except OSError as exc:
        logger.warning("Could not write metric registry file '%s' (%s).", registry_path, exc)

    return active


def metrics_with_flag(
    registry: Dict[str, dict], flag: str, preferred_order: List[str]
) -> List[str]:
    """Return metric accessions for which `registry[accession][flag]` is truthy,
    ordered by `preferred_order` first, then any remaining flagged metrics
    (e.g. user-added ones) alphabetically."""
    selected = {acc for acc, entry in registry.items() if entry.get(flag)}
    ordered = [acc for acc in preferred_order if acc in selected]
    remaining = sorted(selected - set(ordered))
    return ordered + remaining


def find_metric(registry: Dict[str, dict], token: str) -> str:
    """The accession of a metric given by its accession or its `qc_short_name`
    (e.g. in `-output_column_order`); unknown tokens are returned unchanged."""
    if token in registry:
        return token
    for accession, entry in registry.items():
        if entry.get("qc_short_name") == token:
            return accession
    return token


def rt_unit_factor(seconds_per_unit: float, rt_unit: str) -> float:
    """The factor converting values given in a unit of `seconds_per_unit`
    seconds into `rt_unit` (one of `RT_UNITS`)."""
    return seconds_per_unit / RT_UNITS[rt_unit]


def time_unit_factor(accession: str, unit: str, rt_unit: str) -> Optional[float]:
    """The factor converting a metric given in a unit of time (millisecond,
    second, minute or hour, by its `unit_accession` in the file) into `rt_unit`
    (one of `RT_UNITS`); None if the metric is not given in a unit of time. The retention time range
    (MS:4000070) is in seconds, also if written without unit. The unit is
    taken per file, as files of different producers may differ in it."""
    if not unit and accession == "MS:4000070":
        unit = "UO:0000010"
    seconds = _SECONDS_PER_TIME_UNIT.get(unit)
    if seconds is None:
        return None
    return rt_unit_factor(seconds, rt_unit)
