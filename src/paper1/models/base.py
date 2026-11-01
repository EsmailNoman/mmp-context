"""
Abstract base class for all models in the paper1 benchmark.

Every model must implement fit() and predict().
The interface is intentionally minimal so classical and deep models
can share the same evaluation loop.
"""

from __future__ import annotations

import abc
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BaseDeltaModel(abc.ABC):
    """
    Abstract interface for all delta-prediction models.

    Input to fit/predict: MMP DataFrame rows (or arrays derived from them).
    Output of predict: numpy array of predicted ΔProperty values.
    """

    @abc.abstractmethod
    def fit(self, train_mmp: pd.DataFrame) -> "BaseDeltaModel":
        """
        Fit the model on training MMP pairs.

        Parameters
        ----------
        train_mmp:
            DataFrame of training MMP pairs (from derive_pairs_for_partition).
            Must contain at minimum: smiles_a, smiles_b, variable_a, variable_b,
            context, transformation, transform_id, delta.

        Returns
        -------
        self (for chaining)
        """

    @abc.abstractmethod
    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        """
        Predict ΔProperty for test MMP pairs.

        Parameters
        ----------
        test_mmp:
            DataFrame of test MMP pairs.

        Returns
        -------
        np.ndarray of shape (n,) with predicted delta values.
        Rows that cannot be predicted (e.g. unknown transformation) should
        return np.nan — NEVER silently skip them.
        """

    def fit_predict(
        self,
        train_mmp: pd.DataFrame,
        test_mmp: pd.DataFrame,
    ) -> np.ndarray:
        """Convenience method: fit then predict."""
        self.fit(train_mmp)
        return self.predict(test_mmp)

    @property
    def name(self) -> str:
        """Short model name for logging and file naming."""
        return self.__class__.__name__

    def get_config(self) -> Dict[str, Any]:
        """Return model configuration as a serialisable dict."""
        return {"model": self.name}

    def save_config(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.get_config(), f, indent=2)

    def __repr__(self) -> str:
        return f"{self.name}()"
