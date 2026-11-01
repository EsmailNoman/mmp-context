"""
Transformation-OOD split.

Holds out entire transformation CLASSES from the test set.
Molecules themselves may appear in both train and test — it is the
TRANSFORMATION that is unseen, not the molecule.

This evaluates: can the model predict the effect of a chemical transformation
it has never seen applied during training?

Algorithm:
    1. Collect all unique transformation_ids from the MMP DataFrame.
    2. Sort transformations by frequency (rare → test).
    3. Assign bottom test_frac% of transformation classes to test,
       next val_frac% to val, remainder to train.
    4. For each partition: include MMP pairs where BOTH molecules are in
       mol_split AND the transformation is in the allowed set.

Note: mol_split is the base molecule-level split (usually random).
The transformation split is applied ON TOP of the molecule split.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from paper1.data.mmp import (
    COL_MOL_ID_A, COL_MOL_ID_B, COL_TRANSFORM_ID,
    COL_DIRECTION, COL_DELTA,
)
from .base import SplitResult, TRAIN, VAL, TEST, derive_pairs_for_partition

logger = logging.getLogger(__name__)


def transformation_split(
    mmp_df: pd.DataFrame,
    test_frac: float = 0.20,
    val_frac: float = 0.10,
    seed: int = 42,
    min_train_examples: int = 5,
) -> Tuple[Dict[str, Set[str]], dict]:
    """
    Assign transformation classes to train/val/test.

    Parameters
    ----------
    mmp_df:
        Full MMP DataFrame with all forward pairs.
    test_frac:
        Fraction of transformation classes to hold out for test.
    val_frac:
        Fraction of transformation classes to hold out for val.
    seed:
        Random seed for tie-breaking.
    min_train_examples:
        Transformation classes with fewer than this many forward pairs
        are always assigned to train (too rare to evaluate OOD on).

    Returns
    -------
    (transform_partition, metadata)
        transform_partition: dict mapping partition → set of transform_ids
        metadata: dict of split statistics
    """
    rng = np.random.default_rng(seed)

    # Use only forward pairs for counting (avoids double-counting)
    fwd = mmp_df[mmp_df[COL_DIRECTION] == "forward"]

    # Count frequency of each transformation
    freq = fwd[COL_TRANSFORM_ID].value_counts()
    all_transforms = freq.index.tolist()
    n_transforms = len(all_transforms)

    logger.info(
        f"Transformation split: {n_transforms} unique transformations, "
        f"test_frac={test_frac}, val_frac={val_frac}"
    )

    # Sort by frequency ascending (rarest → test first)
    # Break ties with random shuffle for reproducibility
    sorted_transforms = freq.sort_values(ascending=True).index.tolist()

    # Rare transformations always go to train
    rare_mask = freq < min_train_examples
    rare_transforms = set(freq[rare_mask].index.tolist())
    eligible = [t for t in sorted_transforms if t not in rare_transforms]

    n_eligible = len(eligible)
    n_test  = max(1, round(n_eligible * test_frac))
    n_val   = max(1, round(n_eligible * val_frac))
    n_train = n_eligible - n_val - n_test

    if n_train < 1:
        logger.warning("Very few transformations — reducing test/val sizes")
        n_test  = max(0, n_eligible - 2)
        n_val   = min(1, n_eligible - n_test)
        n_train = n_eligible - n_val - n_test

    test_transforms  = set(eligible[:n_test])
    val_transforms   = set(eligible[n_test:n_test + n_val])
    train_transforms = set(eligible[n_test + n_val:]) | rare_transforms

    transform_partition = {
        TRAIN: train_transforms,
        VAL:   val_transforms,
        TEST:  test_transforms,
    }

    metadata = {
        "split_type": "transformation",
        "seed": seed,
        "n_transforms_total": n_transforms,
        "n_transforms_train": len(train_transforms),
        "n_transforms_val":   len(val_transforms),
        "n_transforms_test":  len(test_transforms),
        "n_rare_to_train":    len(rare_transforms),
        "min_train_examples": min_train_examples,
        "requested_fracs": {
            TRAIN: 1.0 - test_frac - val_frac,
            VAL:   val_frac,
            TEST:  test_frac,
        },
    }

    logger.info(
        f"  Train: {len(train_transforms)} transforms, "
        f"Val: {len(val_transforms)}, "
        f"Test: {len(test_transforms)} "
        f"({len(rare_transforms)} rare → train)"
    )

    return transform_partition, metadata


def filter_mmps_by_transformation(
    mmp_df: pd.DataFrame,
    allowed_transform_ids: Set[str],
) -> pd.DataFrame:
    """
    Return MMP rows where the transformation_id is in allowed_transform_ids.
    """
    mask = mmp_df[COL_TRANSFORM_ID].isin(allowed_transform_ids)
    return mmp_df[mask].reset_index(drop=True)


def get_transformation_ood_partitions(
    mmp_df: pd.DataFrame,
    mol_split: SplitResult,
    transform_partition: Dict[str, Set[str]],
) -> Dict[str, pd.DataFrame]:
    """
    Build the transformation-OOD MMP DataFrames for each partition.

    For each partition:
        1. Keep only pairs where both molecules are in the mol_split partition.
        2. Keep only pairs with the allowed transformation class for that partition.

    Parameters
    ----------
    mmp_df:
        Full MMP DataFrame.
    mol_split:
        Molecule-level split (e.g. random split) — ensures no molecule leakage.
    transform_partition:
        Dict mapping partition → set of allowed transform_ids.

    Returns
    -------
    Dict mapping partition → filtered MMP DataFrame.
    """
    result = {}
    for partition in [TRAIN, VAL, TEST]:
        # Step 1: molecule-level containment
        mol_restricted = derive_pairs_for_partition(
            mmp_df, mol_split.mol_ids[partition]
        )
        # Step 2: transformation restriction
        transform_restricted = filter_mmps_by_transformation(
            mol_restricted, transform_partition[partition]
        )
        result[partition] = transform_restricted
        logger.info(
            f"  Transformation OOD {partition}: "
            f"{len(transform_restricted)} pairs "
            f"({len(transform_partition[partition])} transforms)"
        )

    return result


def verify_transformation_separation(
    train_mmp: pd.DataFrame,
    test_mmp: pd.DataFrame,
) -> dict:
    """
    Verify that no transformation class appears in both train and test.
    """
    train_transforms = set(train_mmp[COL_TRANSFORM_ID].unique())
    test_transforms  = set(test_mmp[COL_TRANSFORM_ID].unique())
    overlap = train_transforms & test_transforms

    return {
        "ok": len(overlap) == 0,
        "n_train_transforms": len(train_transforms),
        "n_test_transforms":  len(test_transforms),
        "n_overlapping":      len(overlap),
    }
