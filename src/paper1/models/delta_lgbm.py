"""
B4: Delta-LGBM — the DDL fingerprint-based baseline.

This is a faithful reproduction of the Delta_LGBM class from DeepDelta
(Fralish et al. 2023), translated to the paper1 MMP DataFrame interface.

Original implementation:
    https://github.com/RekerLab/DeepDelta/blob/main/Code/models.py

Key differences from our proposed model:
    1. Uses ALL molecule pairs (cross-merge), NOT just MMP pairs.
       Here we adapt it to train on MMP pairs for fair comparison.
    2. No explicit transformation or context representation.
       Input: concatenated fingerprints [FP(A) ‖ FP(B)].
    3. Directly predicts ΔProperty (delta-learning).
    4. No uncertainty estimation.

The DDL paper also uses a Chemprop 2-molecule D-MPNN backbone (the full DDL),
which is in ddl.py. This class implements the LGBM variant only.

Citation:
    Fralish, Z., Chen, A., Skaluba, P., & Reker, D. (2023).
    DeepDelta: predicting ADMET improvements of molecular derivatives
    with deep learning. Journal of Cheminformatics, 15(1), 101.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from paper1.data.mmp import (
    COL_SMILES_A, COL_SMILES_B, COL_DELTA, COL_DIRECTION,
)
from paper1.data.transformations import smiles_to_morgan_fp
from .base import BaseDeltaModel

logger = logging.getLogger(__name__)


class DeltaLGBM(BaseDeltaModel):
    """
    Delta-LGBM: LGBM trained on concatenated fingerprint pairs to predict ΔY.

    Reproduces the Delta_LGBM class from DeepDelta.
    Input:  [FP(A) ‖ FP(B)]  (concatenated Morgan fingerprints)
    Target: ΔY = Y(B) − Y(A)

    Parameters
    ----------
    fp_radius:        Morgan fingerprint radius (default 2 = ECFP4).
    fp_bits:          Number of fingerprint bits (default 2048).
    subsample:        LightGBM row subsampling ratio (default 0.1, from DDL).
    subsample_freq:   Subsampling frequency (default 1, from DDL).
    n_estimators:     Number of boosting rounds.
    random_state:     Random seed.
    """

    def __init__(
        self,
        fp_radius: int = 2,
        fp_bits: int = 2048,
        subsample: float = 0.1,
        subsample_freq: int = 1,
        n_estimators: int = 1000,
        random_state: int = 42,
    ):
        self.fp_radius    = fp_radius
        self.fp_bits      = fp_bits
        self.subsample    = subsample
        self.subsample_freq = subsample_freq
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._model = LGBMRegressor(
            subsample=subsample,
            subsample_freq=subsample_freq,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self._fitted = False

    @property
    def name(self) -> str:
        return "DeltaLGBM"

    def _smiles_pair_to_fp(
        self,
        smiles_a_list: list,
        smiles_b_list: list,
    ) -> tuple[np.ndarray, list]:
        """
        Compute concatenated [FP(A) ‖ FP(B)] for each pair.
        Returns (X, valid_indices).
        """
        rows = []
        valid_idx = []
        for i, (smi_a, smi_b) in enumerate(zip(smiles_a_list, smiles_b_list)):
            fp_a = smiles_to_morgan_fp(smi_a, self.fp_radius, self.fp_bits)
            fp_b = smiles_to_morgan_fp(smi_b, self.fp_radius, self.fp_bits)
            if fp_a is None or fp_b is None:
                continue
            rows.append(np.concatenate([fp_a, fp_b]))
            valid_idx.append(i)
        if not rows:
            return np.empty((0, self.fp_bits * 2)), []
        return np.vstack(rows), valid_idx

    def fit(self, train_mmp: pd.DataFrame) -> "DeltaLGBM":
        """
        Fit on forward MMP pairs.

        Note: the original DDL uses ALL cross-merged pairs, not just MMPs.
        Here we use MMP pairs for a fair apples-to-apples comparison.
        The pair_strategy difference (MMP vs cross-merge) is documented in
        ddl.py and in docs/decision_log.md.
        """
        fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)

        if len(fwd) == 0:
            raise ValueError("No forward training pairs for DeltaLGBM")

        X, valid_idx = self._smiles_pair_to_fp(
            fwd[COL_SMILES_A].tolist(),
            fwd[COL_SMILES_B].tolist(),
        )
        y = fwd.iloc[valid_idx][COL_DELTA].to_numpy()

        n_skip = len(fwd) - len(valid_idx)
        if n_skip > 0:
            logger.warning(f"DeltaLGBM: skipped {n_skip} pairs with invalid SMILES")

        logger.info(f"DeltaLGBM: fitting on {len(valid_idx)} pairs, X.shape={X.shape}")
        self._model.fit(X, y)
        self._fitted = True
        logger.info("DeltaLGBM: fitted.")
        return self

    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("DeltaLGBM.predict called before fit()")

        test_reset = test_mmp.reset_index(drop=True)
        X, valid_idx = self._smiles_pair_to_fp(
            test_reset[COL_SMILES_A].tolist(),
            test_reset[COL_SMILES_B].tolist(),
        )

        preds = np.full(len(test_mmp), np.nan)
        if len(valid_idx) == 0:
            return preds

        raw_preds = self._model.predict(X)

        # Flip sign for reverse-direction pairs
        directions = (
            test_reset[COL_DIRECTION].tolist()
            if COL_DIRECTION in test_reset.columns
            else ["forward"] * len(test_reset)
        )
        for local_i, orig_i in enumerate(valid_idx):
            pred = raw_preds[local_i]
            preds[orig_i] = pred if directions[orig_i] == "forward" else -pred

        return preds

    def get_config(self) -> dict:
        return {
            "model":          self.name,
            "fp_radius":      self.fp_radius,
            "fp_bits":        self.fp_bits,
            "subsample":      self.subsample,
            "subsample_freq": self.subsample_freq,
            "n_estimators":   self.n_estimators,
            "random_state":   self.random_state,
            "note": (
                "Reproduces Delta_LGBM from Fralish et al. 2023 (DeepDelta). "
                "Input: [FP(A)||FP(B)]. Trained on MMP pairs (not full cross-merge)."
            ),
        }
