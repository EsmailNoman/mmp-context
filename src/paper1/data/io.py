"""
Raw data I/O for the DeepDelta ADMET benchmark datasets.

Each dataset is a two-column CSV: SMILES, Y (log-transformed property).
This module loads raw files and returns DataFrames with a standardized schema.
All downstream code uses the schema defined here.
"""

from __future__ import annotations
import os
import logging
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)

# ── Canonical column names used throughout the project ──────────────────────
COL_SMILES   = "smiles"       # raw input SMILES
COL_PROPERTY = "property"     # raw property value (float)
COL_DATASET  = "dataset"      # dataset name label
COL_MOL_ID   = "mol_id"       # unique integer molecule index (assigned at load)

# Original column names in the DeepDelta CSV files
_RAW_SMILES_COL    = "SMILES"
_RAW_PROPERTY_COL  = "Y"


def load_raw_dataset(
    path: Union[str, Path],
    dataset_name: str,
    smiles_col: str = _RAW_SMILES_COL,
    property_col: str = _RAW_PROPERTY_COL,
) -> pd.DataFrame:
    """
    Load a single raw dataset CSV and return a standardised DataFrame.

    Columns in the returned DataFrame:
        mol_id   : int    — row index assigned at load time (0-based)
        smiles   : str    — raw SMILES string (not yet standardised)
        property : float  — property value (log-transformed in source)
        dataset  : str    — dataset name

    Parameters
    ----------
    path:
        Path to the CSV file.
    dataset_name:
        Short name of the dataset (e.g. "FreeSolv").
    smiles_col:
        Column name for SMILES in the raw file (default "SMILES").
    property_col:
        Column name for property in the raw file (default "Y").

    Returns
    -------
    pd.DataFrame with columns [mol_id, smiles, property, dataset].

    Raises
    ------
    FileNotFoundError:
        If the CSV does not exist.
    ValueError:
        If required columns are missing or the file is empty.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            "Download data using instructions in data/README.md"
        )

    logger.debug(f"Loading {dataset_name} from {path}")
    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Dataset file is empty: {path}")

    # ── Column validation ─────────────────────────────────────────────────────
    missing = {smiles_col, property_col} - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )

    # ── Select and rename ──────────────────────────────────────────────────────
    out = pd.DataFrame({
        COL_SMILES:   df[smiles_col].astype(str),
        COL_PROPERTY: pd.to_numeric(df[property_col], errors="coerce"),
        COL_DATASET:  dataset_name,
    })

    # ── Assign molecule IDs ───────────────────────────────────────────────────
    out.insert(0, COL_MOL_ID, range(len(out)))

    logger.info(
        f"Loaded {dataset_name}: {len(out)} rows, "
        f"{out[COL_PROPERTY].isna().sum()} missing property values"
    )
    return out


def load_multiple_datasets(
    raw_dir: Union[str, Path],
    dataset_names: List[str],
    smiles_col: str = _RAW_SMILES_COL,
    property_col: str = _RAW_PROPERTY_COL,
) -> dict[str, pd.DataFrame]:
    """
    Load multiple datasets from a directory.

    Returns
    -------
    Dict mapping dataset_name → DataFrame.
    Missing files raise FileNotFoundError immediately.
    """
    raw_dir = Path(raw_dir)
    datasets = {}
    for name in dataset_names:
        path = raw_dir / f"{name}.csv"
        datasets[name] = load_raw_dataset(
            path, name, smiles_col=smiles_col, property_col=property_col
        )
    return datasets


def save_processed_dataset(
    df: pd.DataFrame,
    path: Union[str, Path],
) -> None:
    """
    Save a processed DataFrame to CSV.

    The file is written atomically (temp file then rename) to avoid
    partial writes if the process is interrupted.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_suffix(".tmp.csv")
    df.to_csv(tmp_path, index=False)
    if path.exists():
        path.unlink()
    import os
    if path.exists():
        path.unlink()
    tmp_path.rename(path)
    logger.debug(f"Saved {len(df)} rows to {path}")


def load_processed_dataset(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a previously processed dataset CSV.

    Raises FileNotFoundError if the file does not exist.
    Raises ValueError if the file lacks expected columns.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}\n"
            "Run: python scripts/02_prepare_dataset.py"
        )
    df = pd.read_csv(path)
    expected = {COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(
            f"Processed file {path} missing columns: {missing}"
        )
    return df
