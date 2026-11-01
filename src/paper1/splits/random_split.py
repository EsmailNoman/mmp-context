"""
Random (IID) split at the molecule level.

Molecules are randomly assigned to train/val/test.
MMP pairs are derived WITHIN each partition after splitting.
This is the standard baseline split and matches the DeepDelta methodology.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd

from paper1.data.io import COL_MOL_ID
from .base import SplitResult, TRAIN, VAL, TEST

logger = logging.getLogger(__name__)


def random_split(
    mol_df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> SplitResult:
    """
    Randomly assign molecules to train/val/test partitions.

    Parameters
    ----------
    mol_df:
        Processed molecule DataFrame with column `mol_id`.
    train_frac, val_frac, test_frac:
        Partition fractions (must sum to 1.0).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    SplitResult with mol_ids for each partition.
    """
    total = train_frac + val_frac + test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"train_frac + val_frac + test_frac must equal 1.0, got {total}"
        )

    mol_ids = mol_df[COL_MOL_ID].tolist()
    n = len(mol_ids)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(mol_ids).tolist()

    n_test  = max(1, round(n * test_frac))
    n_val   = max(1, round(n * val_frac))
    n_train = n - n_val - n_test

    if n_train <= 0:
        raise ValueError(
            f"Not enough molecules ({n}) for requested split fractions "
            f"({train_frac}/{val_frac}/{test_frac})"
        )

    train_ids = shuffled[:n_train]
    val_ids   = shuffled[n_train:n_train + n_val]
    test_ids  = shuffled[n_train + n_val:]

    split = SplitResult(
        mol_ids={TRAIN: train_ids, VAL: val_ids, TEST: test_ids},
        metadata={
            "split_type": "random",
            "seed": seed,
            "requested_fracs": {
                TRAIN: train_frac, VAL: val_frac, TEST: test_frac
            },
            "actual_fracs": {
                TRAIN: round(len(train_ids) / n, 4),
                VAL:   round(len(val_ids) / n, 4),
                TEST:  round(len(test_ids) / n, 4),
            },
            "n_total": n,
        },
    )

    logger.info(
        f"Random split (seed={seed}): "
        f"train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}"
    )
    return split
