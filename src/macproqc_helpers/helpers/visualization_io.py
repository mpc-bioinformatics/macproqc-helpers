"""
Lazy per-metric HDF5 readers for `visualization.py` - each opens/closes files
one at a time and only materializes the one metric requested, so peak memory
does not scale with (number of files) x (number of metrics). See the
`visualization` module docstring for the overall architecture.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np
import pandas as pd

from macproqc_helpers.helpers.visualization_registry import (
    TYPE_SINGLE,
    _accession,
    _attr_str,
    _short_name,
    time_unit_factor,
)

logger = logging.getLogger(__name__)


def _find_key(hdf: h5py.File, accession: str) -> Optional[str]:
    """The full key ('ACC ! short_name') of the metric `accession` in an opened
    file, or None if absent. The short name may differ between the files of
    different producers (e.g. DDA vs. DIA), the accession does not."""
    for key in hdf.keys():
        if _accession(key) == accession:
            return key
    return None


def _time_factor(dataset: h5py.Dataset, accession: str, rt_unit: Optional[str]) -> Optional[float]:
    """The factor converting the values of `dataset` into `rt_unit` by the unit
    of time given in this very file (None: no conversion; also if `rt_unit` is
    None)."""
    if rt_unit is None:
        return None
    factor = time_unit_factor(accession, _attr_str(dataset.attrs, "unit_accession"), rt_unit)
    return None if factor == 1.0 else factor


def read_single_values(
    hdf5_paths: List[str], registry: Dict[str, dict], rt_unit: Optional[str] = None
) -> pd.DataFrame:
    """Read all "single" metrics for every file into one small DataFrame
    (one row per file, in the same order as `hdf5_paths`, one column per
    metric accession). Single values are cheap (scalars), so unlike
    arrays/dataframes they are all read once up front rather than lazily per
    plot. If `rt_unit` (one of `RT_UNITS`) is given, values in a unit of time are
    converted into it, by the unit given in each file."""
    single_accessions = [
        accession
        for accession, entry in registry.items()
        if accession != "filename"
        and entry.get("type") == TYPE_SINGLE
        and entry.get("example_full_key")
    ]

    data: Dict[str, List[Any]] = {"filename": []}
    for accession in single_accessions:
        data[accession] = []

    for path in hdf5_paths:
        fname = Path(path).stem
        data["filename"].append(fname)
        with h5py.File(path, "r") as hdf:
            # the first key of each accession, like `_find_key` (duplicates are
            # warned about when building the registry)
            keys: Dict[str, str] = {}
            for key in hdf.keys():
                keys.setdefault(_accession(key), key)
            for accession in single_accessions:
                full_key = keys.get(accession)
                if full_key is None:
                    logger.warning("Metric '%s' missing in file '%s'.", accession, fname)
                    data[accession].append(np.nan)
                    continue
                dataset = hdf[full_key]
                length = dataset.shape[0] if len(dataset.shape) > 0 else 1
                if length == 0:
                    logger.warning(
                        "Metric '%s' in file '%s' is an empty array; treating as missing.",
                        accession,
                        fname,
                    )
                    data[accession].append(np.nan)
                else:
                    value = dataset[0] if len(dataset.shape) > 0 else dataset[()]
                    factor = _time_factor(dataset, accession, rt_unit)
                    if factor is not None:
                        value = pd.to_numeric(value, errors="coerce") * factor
                    data[accession].append(value)

    return pd.DataFrame(data)


def read_array_metric(
    hdf5_paths: List[str], accession: str, rt_unit: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """Read one array-type metric for every file, opening/closing each file
    one at a time. Files missing the metric are omitted (with a warning). If
    `rt_unit` (one of `RT_UNITS`) is given, values in a unit of time are
    converted into it, by the unit given in each file."""
    result: Dict[str, np.ndarray] = {}
    for path in hdf5_paths:
        fname = Path(path).stem
        with h5py.File(path, "r") as hdf:
            full_key = _find_key(hdf, accession)
            if full_key is None:
                logger.warning("Metric '%s' missing in file '%s'.", accession, fname)
                continue
            dataset = hdf[full_key]
            values = dataset[:]
            factor = _time_factor(dataset, accession, rt_unit)
            if factor is not None:
                values = np.asarray(values, dtype=float) * factor
            result[fname] = values
    return result


def _dataframe_from_group(group: h5py.Group) -> pd.DataFrame:
    """Materialize an HDF5 group (table) into a pandas DataFrame with short
    column names, honoring the `column_order` attribute if present. Values
    are explicitly sliced (`[:]`) so the resulting DataFrame is safe to use
    after the owning HDF5 file has been closed."""
    column_order = group.attrs.get("column_order")
    df = pd.DataFrame({col: group[col][:] for col in group.keys()})
    if column_order:
        columns = [c for c in column_order.split("|") if c in df.columns]
        if columns:
            df = df[columns]
    df.columns = [_short_name(col) for col in df.columns]
    return df


def read_dataframe_metric(hdf5_paths: List[str], accession: str) -> Dict[str, pd.DataFrame]:
    """Read one dataframe-type metric (an HDF5 group) for every file. Files
    missing the metric are omitted (with a warning)."""
    result: Dict[str, pd.DataFrame] = {}
    for path in hdf5_paths:
        fname = Path(path).stem
        with h5py.File(path, "r") as hdf:
            full_key = _find_key(hdf, accession)
            if full_key is None:
                logger.warning("Metric '%s' missing in file '%s'.", accession, fname)
                continue
            result[fname] = _dataframe_from_group(hdf[full_key])
    return result


def read_dataframe_metric_single_file(hdf5_path: str, accession: str) -> Optional[pd.DataFrame]:
    """Same as `read_dataframe_metric` but scoped to a single file - used by
    figures that process one file at a time (e.g. MS1 ion maps) to avoid
    holding more than one file's data in memory at once."""
    fname = Path(hdf5_path).stem
    with h5py.File(hdf5_path, "r") as hdf:
        full_key = _find_key(hdf, accession)
        if full_key is None:
            logger.warning("Metric '%s' missing in file '%s'.", accession, fname)
            return None
        return _dataframe_from_group(hdf[full_key])


def find_full_key(hdf5_path: str, accession: str) -> Optional[str]:
    """Return the full HDF5 key ('ACC ! short_name') of the metric `accession`
    in a single file, or None if absent."""
    with h5py.File(hdf5_path, "r") as hdf:
        return _find_key(hdf, accession)


def list_group_columns(hdf5_path: str, full_key: str) -> List[str]:
    """Return the short column names available in a dataframe/group metric
    for a single file, without reading any actual data."""
    with h5py.File(hdf5_path, "r") as hdf:
        if full_key not in hdf:
            return []
        group = hdf[full_key]
        column_order = group.attrs.get("column_order")
        full_cols = column_order.split("|") if column_order else list(group.keys())
        return [_short_name(c) for c in full_cols]


def read_group_columns(
    hdf5_path: str, full_key: str, short_col_names: List[str]
) -> Dict[str, Optional[np.ndarray]]:
    """Read only the requested columns of a dataframe/group metric for a
    single file (opening it only once), leaving the rest untouched. Used by
    `plot_additional_headers`, where a group may have many columns but only
    one or two are needed for a given plot."""
    result: Dict[str, Optional[np.ndarray]] = {name: None for name in short_col_names}
    wanted = set(short_col_names)
    with h5py.File(hdf5_path, "r") as hdf:
        if full_key not in hdf:
            return result
        group = hdf[full_key]
        for col in group.keys():
            short = _short_name(col)
            if short in wanted:
                result[short] = group[col][:]
    return result
