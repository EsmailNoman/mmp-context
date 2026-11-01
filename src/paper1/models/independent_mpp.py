"""
B2: Independent Molecular Property Prediction (Independent MPP).

Trains a standard single-molecule QSAR model on absolute property values.
At prediction time, predicts Y(A) and Y(B) independently, then computes:
    ΔŷAB = ŷ(B) - ŷ(A)

This baseline represents the standard QSAR approach and is the primary
comparison for showing whether pairwise/delta-learning provides benefit.

Key limitation: errors in ŷ(A) and ŷ(B) are independent, so errors
in ΔŷAB accumulate. Pairwise models should outperform this when the
absolute-property prediction error is large relative to ΔProperty.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from paper1.data.mmp import (
    COL_SMILES_A, COL_SMILES_B, COL_DELTA, COL_DIRECTION,
    COL_PROPERTY_A, COL_PROPERTY_B,
)
from paper1.data.transformations import smiles_to_morgan_fp
from .base import BaseDeltaModel

logger = logging.getLogger(__name__)


class IndependentMPP(BaseDeltaModel):
    """
    Predict ΔProperty = ŷ(B) - ŷ(A) using a single-molecule QSAR model.

    Parameters
    ----------
    fp_radius:   Morgan fingerprint radius (2 = ECFP4).
    fp_bits:     Number of fingerprint bits.
    n_estimators: Random Forest ensemble size.
    random_state: Seed for RF.
    """

    def __init__(
        self,
        fp_radius: int = 2,
        fp_bits: int = 2048,
        n_estimators: int = 500,
        random_state: int = 42,
    ):
        self.fp_radius    = fp_radius
        self.fp_bits      = fp_bits
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._model       = RandomForestRegressor(
            n_estimators=n_estimators,
            n_jobs=-1,
            random_state=random_state,
        )
        self._fitted = False

    @property
    def name(self) -> str:
        return "IndependentMPP_RF"

    def _smiles_to_fp(self, smiles_list) -> np.ndarray:
        """Convert a list of SMILES to a fingerprint matrix. Raises on failure."""
        fps = []
        for smi in smiles_list:
            fp = smiles_to_morgan_fp(smi, self.fp_radius, self.fp_bits)
            if fp is None:
                raise ValueError(f"Cannot compute fingerprint for SMILES: {smi!r}")
            fps.append(fp)
        return np.vstack(fps)

    def fit(self, train_mmp: pd.DataFrame) -> "IndependentMPP":
        """
        Fit on absolute property values extracted from MMP training pairs.

        Since each MMP has (smiles_a, property_a) and (smiles_b, property_b),
        we collect all unique (smiles, property) pairs and train on them.
        Using only forward pairs avoids double-counting.
        """
        fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"]

        # Collect unique single-molecule training points
        mol_a = fwd[[COL_SMILES_A, COL_PROPERTY_A]].rename(
            columns={COL_SMILES_A: "smiles", COL_PROPERTY_A: "property"}
        )
        mol_b = fwd[[COL_SMILES_B, COL_PROPERTY_B]].rename(
            columns={COL_SMILES_B: "smiles", COL_PROPERTY_B: "property"}
        )
        all_mols = pd.concat([mol_a, mol_b], ignore_index=True)
        all_mols = all_mols.drop_duplicates(subset=["smiles"])

        X = self._smiles_to_fp(all_mols["smiles"].tolist())
        y = all_mols["property"].to_numpy()

        logger.info(
            f"IndependentMPP fitting on {len(all_mols)} unique molecules..."
        )
        self._model.fit(X, y)
        self._fitted = True
        logger.info("IndependentMPP fitted.")
        return self

    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("IndependentMPP.predict called before fit()")

        smiles_a = test_mmp[COL_SMILES_A].tolist()
        smiles_b = test_mmp[COL_SMILES_B].tolist()

        fp_a = self._smiles_to_fp(smiles_a)
        fp_b = self._smiles_to_fp(smiles_b)

        y_a = self._model.predict(fp_a)
        y_b = self._model.predict(fp_b)

        return y_b - y_a   # ΔŷAB = ŷ(B) - ŷ(A)

    def get_config(self) -> dict:
        return {
            "model":        self.name,
            "fp_radius":    self.fp_radius,
            "fp_bits":      self.fp_bits,
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
        }
