"""
B1: MMP Lookup Baseline.

Predicts ΔProperty as the mean observed delta for the same transformation
in the training set.  No learning — purely a retrieval/lookup approach.

This baseline establishes the performance ceiling achievable by
memorising historical transformation effects, without any molecular
context information.

Fallback behaviour (when transformation is unseen):
    "global_mean": predict the mean ΔProperty across all training pairs
    "zero":        predict 0.0 (no change)
    "nan":         return np.nan (marks as unpredictable)

Coverage is reported: the fraction of test pairs whose transformation
was seen at least once in training.
"""

from __future__ import annotations

import logging
from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd

from paper1.data.mmp import COL_TRANSFORM_ID, COL_DELTA, COL_DIRECTION
from .base import BaseDeltaModel

logger = logging.getLogger(__name__)

FallbackStrategy = Literal["global_mean", "zero", "nan"]


class MMPLookup(BaseDeltaModel):
    """
    Predict ΔProperty as the mean training delta for the same transformation.

    Parameters
    ----------
    fallback:
        Strategy when transformation is unseen in training.
    min_observations:
        Minimum number of training observations to use the lookup.
        Transformations with fewer are treated as unseen.
    """

    def __init__(
        self,
        fallback: FallbackStrategy = "global_mean",
        min_observations: int = 1,
    ):
        self.fallback = fallback
        self.min_observations = min_observations
        self._lookup: Dict[str, float] = {}
        self._global_mean: float = 0.0
        self._fitted = False

    @property
    def name(self) -> str:
        return "MMPLookup"

    def fit(self, train_mmp: pd.DataFrame) -> "MMPLookup":
        # Use only forward pairs to avoid double-counting
        fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"].copy()

        if len(fwd) == 0:
            logger.warning("MMPLookup.fit: empty training set")
            self._fitted = True
            return self

        self._global_mean = float(fwd[COL_DELTA].mean())

        # Build lookup: transform_id → mean delta (forward direction only)
        grp = fwd.groupby(COL_TRANSFORM_ID)[COL_DELTA]
        counts = grp.count()
        means  = grp.mean()

        self._lookup = {
            tid: float(means[tid])
            for tid in counts.index
            if counts[tid] >= self.min_observations
        }

        n_transforms = len(self._lookup)
        logger.info(
            f"MMPLookup fitted: {n_transforms} transformations, "
            f"global_mean={self._global_mean:.4f}"
        )
        self._fitted = True
        return self

    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("MMPLookup.predict called before fit()")

        preds = np.full(len(test_mmp), np.nan)

        for i, (_, row) in enumerate(test_mmp.iterrows()):
            tid = row[COL_TRANSFORM_ID]
            direction = row.get(COL_DIRECTION, "forward")

            if tid in self._lookup:
                delta = self._lookup[tid]
                # Flip sign for reverse-direction pairs
                preds[i] = delta if direction == "forward" else -delta
            else:
                # Fallback
                if self.fallback == "global_mean":
                    delta = self._global_mean
                    preds[i] = delta if direction == "forward" else -delta
                elif self.fallback == "zero":
                    preds[i] = 0.0
                else:  # "nan"
                    preds[i] = np.nan

        n_covered = np.sum(
            test_mmp[COL_TRANSFORM_ID].isin(self._lookup)
        )
        coverage = n_covered / max(1, len(test_mmp))
        logger.debug(
            f"MMPLookup.predict: coverage={coverage:.3f} "
            f"({n_covered}/{len(test_mmp)})"
        )
        return preds

    def get_coverage(self, test_mmp: pd.DataFrame) -> dict:
        """Return coverage statistics for the test set."""
        n_total   = len(test_mmp)
        n_covered = int(test_mmp[COL_TRANSFORM_ID].isin(self._lookup).sum())
        return {
            "n_total":   n_total,
            "n_covered": n_covered,
            "coverage":  round(n_covered / max(1, n_total), 4),
            "fallback":  self.fallback,
        }

    def get_config(self) -> dict:
        return {
            "model": self.name,
            "fallback": self.fallback,
            "min_observations": self.min_observations,
        }
