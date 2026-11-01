"""
Low-data regime split.

Subsamples the training molecules to simulate limited data availability.
The val/test sets are kept fixed (from the base random split).

Evaluates data efficiency: how quickly does performance improve as
training data increases? (Relevant to H1: MMP-constrained learning
should be more data-efficient than DDL's all-pairs approach.)
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from .base import SplitResult, TRAIN, VAL, TEST

logger = logging.getLogger(__name__)

DEFAULT_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]


def low_data_split(
    base_split: SplitResult,
    fraction: float,
    seed: int = 42,
) -> SplitResult:
    """
    Create a low-data split by subsampling training molecules.

    Val and test are kept IDENTICAL to the base split.
    Only train is subsampled.

    Parameters
    ----------
    base_split:
        A complete random split (train/val/test at full data).
    fraction:
        Fraction of training molecules to use (0 < fraction <= 1.0).
    seed:
        Random seed for subsampling.

    Returns
    -------
    SplitResult with subsampled train, and original val/test.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    train_ids = base_split.train_ids()
    n_train = len(train_ids)
    n_sub   = max(1, round(n_train * fraction))

    rng = np.random.default_rng(seed)
    sub_train_ids = rng.choice(train_ids, size=n_sub, replace=False).tolist()

    split = SplitResult(
        mol_ids={
            TRAIN: sub_train_ids,
            VAL:   base_split.val_ids(),
            TEST:  base_split.test_ids(),
        },
        metadata={
            "split_type": "low_data",
            "base_split_type": base_split.metadata.get("split_type", "unknown"),
            "fraction": fraction,
            "seed": seed,
            "n_train_full": n_train,
            "n_train_sub": n_sub,
            "n_val": len(base_split.val_ids()),
            "n_test": len(base_split.test_ids()),
        },
    )

    logger.info(
        f"Low-data split (fraction={fraction}, seed={seed}): "
        f"train={n_sub}/{n_train}, "
        f"val={len(base_split.val_ids())}, "
        f"test={len(base_split.test_ids())}"
    )
    return split


def build_all_low_data_splits(
    base_split: SplitResult,
    fractions: List[float] = DEFAULT_FRACTIONS,
    seed: int = 42,
) -> dict:
    """
    Build low-data splits for all requested fractions.

    Returns dict mapping fraction → SplitResult.
    """
    return {
        frac: low_data_split(base_split, fraction=frac, seed=seed)
        for frac in fractions
    }
