"""
Deduplication of molecules after standardization.

Rules:
    1. Duplicates are identified by canonical SMILES (after standardization).
    2. When duplicates exist with identical properties, keep one arbitrarily
       (lowest mol_id for determinism).
    3. When duplicates exist with DIFFERENT properties, this is a measurement
       conflict. Log a warning and keep the entry with the median property
       value (or mean if even count). This case should be rare in curated data.
    4. Deduplication is performed BEFORE splitting to prevent the same molecule
       appearing in both train and test via different representations.

Note: This is distinct from MMP-pair deduplication, which is handled in mmp.py.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

from .io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET
from .standardization import COL_CANON_SMILES

logger = logging.getLogger(__name__)

# Threshold: if duplicate molecules have property values differing by more
# than this amount, warn (this suggests measurement inconsistency)
PROPERTY_CONFLICT_THRESHOLD = 0.5


def deduplicate_dataset(
    df: pd.DataFrame,
    conflict_strategy: str = "median",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove duplicate molecules (by canonical SMILES) from a standardized DataFrame.

    Parameters
    ----------
    df:
        Standardized DataFrame with column `canon_smiles`.
    conflict_strategy:
        How to handle property conflicts among duplicates:
        "median": keep row with median property value
        "mean":   replace with mean property value
        "first":  keep first occurrence (lowest mol_id)

    Returns
    -------
    (deduped_df, duplicate_df)
        deduped_df:   one row per unique canonical SMILES
        duplicate_df: all rows that were identified as duplicates and removed
    """
    if COL_CANON_SMILES not in df.columns:
        raise ValueError(
            f"Column '{COL_CANON_SMILES}' not found. "
            "Run standardization before deduplication."
        )

    # Group by canonical SMILES
    groups = df.groupby(COL_CANON_SMILES)

    kept_rows = []
    dup_rows  = []

    for canon_smi, group in groups:
        if len(group) == 1:
            kept_rows.append(group.iloc[0])
            continue

        # Multiple molecules with same canonical SMILES
        prop_values = group[COL_PROPERTY].dropna()

        if len(prop_values) == 0:
            # All missing — keep first, flag rest
            kept_rows.append(group.iloc[0])
            dup_rows.extend(group.iloc[1:].to_dict("records"))
            continue

        prop_range = prop_values.max() - prop_values.min()

        if prop_range > PROPERTY_CONFLICT_THRESHOLD:
            logger.warning(
                f"Property conflict for SMILES '{canon_smi[:40]}...': "
                f"values span {prop_range:.3f} (threshold {PROPERTY_CONFLICT_THRESHOLD})"
            )

        # Choose representative row
        if conflict_strategy == "first":
            representative = group.sort_values(COL_MOL_ID).iloc[0]
        elif conflict_strategy == "median":
            median_val = prop_values.median()
            closest_idx = (group[COL_PROPERTY] - median_val).abs().idxmin()
            representative = group.loc[closest_idx]
        elif conflict_strategy == "mean":
            representative = group.sort_values(COL_MOL_ID).iloc[0].copy()
            representative[COL_PROPERTY] = prop_values.mean()
        else:
            raise ValueError(f"Unknown conflict_strategy: {conflict_strategy!r}")

        kept_rows.append(representative)
        # All others are duplicates
        dup_ids = set(group.index) - {representative.name}
        dup_rows.extend(group.loc[list(dup_ids)].to_dict("records"))

    deduped_df = pd.DataFrame(kept_rows).reset_index(drop=True)
    # Re-assign sequential mol_ids after deduplication
    deduped_df[COL_MOL_ID] = range(len(deduped_df))

    duplicate_df = pd.DataFrame(dup_rows).reset_index(drop=True) if dup_rows else pd.DataFrame(columns=df.columns)

    dataset_name = df[COL_DATASET].iloc[0] if len(df) > 0 else "unknown"
    logger.info(
        f"{dataset_name}: {len(df)} → {len(deduped_df)} after deduplication "
        f"({len(duplicate_df)} duplicates removed)"
    )

    return deduped_df, duplicate_df
