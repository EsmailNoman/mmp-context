"""
Rare-transformation evaluation split.

Not a train/val/test split — instead, partitions the TEST set into:
    - rare_test:   pairs where the transformation was seen ≤ rare_threshold
                   times in the TRAINING set
    - common_test: pairs where the transformation was seen > rare_threshold
                   times in the TRAINING set

This evaluates: does uncertainty increase and performance decrease for
rare transformations? (Hypothesis H4)

Usage:
    Train on train_mmp (from random or scaffold split).
    Evaluate on rare_test and common_test separately.
"""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd

from paper1.data.mmp import COL_TRANSFORM_ID, COL_DIRECTION

logger = logging.getLogger(__name__)


def split_rare_transformations(
    train_mmp: pd.DataFrame,
    test_mmp: pd.DataFrame,
    rare_threshold: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Partition the test MMP DataFrame into rare and common transformation subsets.

    Rarity is defined relative to the training set: a transformation is "rare"
    if it appears <= rare_threshold times in the FORWARD training pairs.

    Parameters
    ----------
    train_mmp:
        Training MMP DataFrame (used to count transformation frequencies).
    test_mmp:
        Test MMP DataFrame to partition.
    rare_threshold:
        Maximum number of training appearances to be considered "rare".

    Returns
    -------
    (rare_test_df, common_test_df, metadata)
    """
    # Count forward training appearances per transformation
    train_fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"]
    train_freq = train_fwd[COL_TRANSFORM_ID].value_counts().to_dict()

    # Classify test pairs by training frequency of their transformation
    def get_freq(tid):
        return train_freq.get(tid, 0)

    test_mmp = test_mmp.copy()
    test_mmp["_train_freq"] = test_mmp[COL_TRANSFORM_ID].map(get_freq).fillna(0).astype(int)

    rare_mask   = test_mmp["_train_freq"] <= rare_threshold
    common_mask = ~rare_mask

    rare_test   = test_mmp[rare_mask].drop(columns=["_train_freq"]).reset_index(drop=True)
    common_test = test_mmp[common_mask].drop(columns=["_train_freq"]).reset_index(drop=True)

    # Count distinct transform IDs in each subset (forward only)
    n_rare_transforms = (
        rare_test[rare_test[COL_DIRECTION]=="forward"][COL_TRANSFORM_ID].nunique()
        if len(rare_test) > 0 else 0
    )
    n_common_transforms = (
        common_test[common_test[COL_DIRECTION]=="forward"][COL_TRANSFORM_ID].nunique()
        if len(common_test) > 0 else 0
    )

    # How many test transforms were NEVER seen in training?
    test_fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"]
    unseen_transforms = {
        tid for tid in test_fwd[COL_TRANSFORM_ID].unique()
        if get_freq(tid) == 0
    }

    metadata = {
        "rare_threshold": rare_threshold,
        "n_test_total": len(test_mmp),
        "n_rare_test": len(rare_test),
        "n_common_test": len(common_test),
        "n_rare_transforms": n_rare_transforms,
        "n_common_transforms": n_common_transforms,
        "n_unseen_transforms": len(unseen_transforms),
        "frac_rare": round(len(rare_test) / max(1, len(test_mmp)), 4),
    }

    logger.info(
        f"Rare transformation split (threshold={rare_threshold}): "
        f"rare={len(rare_test)} pairs ({n_rare_transforms} transforms), "
        f"common={len(common_test)} pairs ({n_common_transforms} transforms), "
        f"unseen={len(unseen_transforms)} transforms"
    )

    return rare_test, common_test, metadata
